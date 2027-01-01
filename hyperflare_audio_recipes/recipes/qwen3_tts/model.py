# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe PyTorch implementation of Qwen3-TTS-12Hz (Talker, CodePredictor, 12Hz Codec)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from ignition.preparation.rebuild_manifest import declare_module_buffers
from safetensors import safe_open
from torch import nn

from .config import (
    CodePredictorConfig,
    Qwen3TtsConfig,
    SpeechDecoderConfig,
    SpeechEncoderConfig,
)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (q * cos + _rotate_half(q) * sin), (k * cos + _rotate_half(k) * sin)


def _build_rope_cache(
    max_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight, self.eps)


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        qk_norm: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim, rms_norm_eps) if qk_norm else None
        self.k_norm = RMSNorm(head_dim, rms_norm_eps) if qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
        causal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        c = cos[pos_offset : pos_offset + seqlen].unsqueeze(0).unsqueeze(0)
        s = sin[pos_offset : pos_offset + seqlen].unsqueeze(0).unsqueeze(0)
        q, k = _apply_rope(q, k, c, s)

        if kv_cache is not None:
            k_buf, v_buf = kv_cache
            k_buf[:, :, pos_offset : pos_offset + seqlen, :] = k
            v_buf[:, :, pos_offset : pos_offset + seqlen, :] = v
            k = k_buf[:, :, : pos_offset + seqlen, :]
            v = v_buf[:, :, : pos_offset + seqlen, :]

        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=causal_mask,
            is_causal=(causal_mask is None and seqlen > 1 and kv_cache is None)
            or (causal_mask is None and seqlen > 1 and pos_offset == 0),
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float,
    ):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, rms_norm_eps)
        self.self_attn = Qwen3Attention(hidden_size, num_heads, num_kv_heads, head_dim, rms_norm_eps, qk_norm=True)
        self.post_attention_layernorm = RMSNorm(hidden_size, rms_norm_eps)
        self.mlp = SwiGLUMLP(hidden_size, intermediate_size)

    def forward(self, x, cos, sin, kv_cache=None, pos_offset=0):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache=kv_cache, pos_offset=pos_offset)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class CodePredictor(nn.Module):
    """5-layer autoregressive predictor for the 15 residual RVQ codes per frame."""

    def __init__(self, cfg: CodePredictorConfig, talker_hidden_size: int | None = None):
        super().__init__()
        self.cfg = cfg
        embed_dim = cfg.hidden_size if talker_hidden_size is None else talker_hidden_size
        self.talker_hidden_size = embed_dim
        num_residual = cfg.num_code_groups - 1
        self.codec_embedding = nn.ModuleList(
            [nn.Embedding(cfg.vocab_size, embed_dim) for _ in range(num_residual)]
        )
        if embed_dim != cfg.hidden_size:
            self.small_to_mtp_projection: nn.Module = nn.Linear(embed_dim, cfg.hidden_size, bias=True)
        else:
            self.small_to_mtp_projection = nn.Identity()
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )
                for _ in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.ModuleList(
            [nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False) for _ in range(num_residual)]
        )

    @torch.no_grad()
    def embed_codes_sum(self, talker_codec_embedding: nn.Embedding, codes: torch.Tensor) -> torch.Tensor:
        """Sum primary + 15 residual RVQ embeddings for `codes` `[B, 16, T]` -> `[B, T, H_talker]`."""
        total = talker_codec_embedding(codes[:, 0, :])
        for i in range(self.cfg.num_code_groups - 1):
            total = total + self.codec_embedding[i](codes[:, i + 1, :])
        return total

    @torch.no_grad()
    def predict_residual(
        self,
        talker_hidden: torch.Tensor,
        first_code_embed: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict 15 residual RVQ codes [B, 15] and return their summed embedding [B, 1, H_talker]."""
        bsz = talker_hidden.shape[0]
        device = talker_hidden.device
        dtype = talker_hidden.dtype
        num_res = self.cfg.num_code_groups - 1
        max_len = num_res + 2
        kv = [
            (
                torch.zeros(bsz, self.cfg.num_key_value_heads, max_len, self.cfg.head_dim, device=device, dtype=dtype),
                torch.zeros(bsz, self.cfg.num_key_value_heads, max_len, self.cfg.head_dim, device=device, dtype=dtype),
            )
            for _ in self.layers
        ]
        # Prefill 2 tokens: [talker_hidden, first_code_embed] projected into code_predictor space.
        x = self.small_to_mtp_projection(torch.cat([talker_hidden, first_code_embed], dim=1))
        for layer, cache in zip(self.layers, kv):
            x = layer(x, cos, sin, kv_cache=cache, pos_offset=0)
        h = self.norm(x[:, -1:, :])
        codes = []
        embed_sum = torch.zeros_like(first_code_embed)
        pos = 2
        for i in range(num_res):
            logits = self.lm_head[i](h[:, 0, :])
            code = logits.argmax(dim=-1)
            codes.append(code)
            emb = self.codec_embedding[i](code).unsqueeze(1)
            embed_sum = embed_sum + emb
            if i + 1 < num_res:
                x = self.small_to_mtp_projection(emb)
                for layer, cache in zip(self.layers, kv):
                    x = layer(x, cos, sin, kv_cache=cache, pos_offset=pos)
                h = self.norm(x)
                pos += 1
        return torch.stack(codes, dim=-1), embed_sum


class TalkerModel(nn.Module):
    """28-layer Qwen3-TTS Talker backbone + text projection + codec head."""

    def __init__(self, cfg: Qwen3TtsConfig):
        super().__init__()
        self.cfg = cfg
        self.text_embedding = nn.Embedding(cfg.text_vocab_size, cfg.text_hidden_size)
        self.text_projection = nn.Sequential(
            nn.Linear(cfg.text_hidden_size, cfg.text_hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(cfg.text_hidden_size, cfg.hidden_size, bias=True),
        )
        self.codec_embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )
                for _ in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.codec_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.code_predictor = CodePredictor(cfg.code_predictor, talker_hidden_size=cfg.hidden_size)

    def load_weights(self, safetensors_path: str | Path) -> None:
        sd = {}
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            for k in f.keys():  # noqa: SIM118
                if not k.startswith("talker."):
                    continue
                t = f.get_tensor(k)
                if k.startswith("talker.model."):
                    sd[k[len("talker.model.") :]] = t
                elif k == "talker.codec_head.weight":
                    sd["codec_head.weight"] = t
                elif k == "talker.text_projection.linear_fc1.weight":
                    sd["text_projection.0.weight"] = t
                elif k == "talker.text_projection.linear_fc1.bias":
                    sd["text_projection.0.bias"] = t
                elif k == "talker.text_projection.linear_fc2.weight":
                    sd["text_projection.2.weight"] = t
                elif k == "talker.text_projection.linear_fc2.bias":
                    sd["text_projection.2.bias"] = t
                elif k.startswith("talker.code_predictor.model."):
                    sd["code_predictor." + k[len("talker.code_predictor.model.") :]] = t
                elif k.startswith(("talker.code_predictor.lm_head.", "talker.code_predictor.small_to_mtp_projection.")):
                    sd["code_predictor." + k[len("talker.code_predictor.") :]] = t
        missing, unexpected = self.load_state_dict(sd, strict=True)
        assert not missing and not unexpected

    @torch.no_grad()
    def prefill(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_k: torch.Tensor,
        kv_v: torch.Tensor,
        valid_prefill_len: torch.Tensor,
        *,
        slot: torch.Tensor | None = None,
        active: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run `[1, seqlen, H]` causal Talker prefill for `slot`, returning `(logits, h_last)`."""
        seqlen = hidden.shape[1]
        max_ctx = kv_k.shape[3]
        s_idx = torch.zeros((1,), device=hidden.device, dtype=torch.int64) if slot is None else slot.view(1).long()
        c_q = cos[:seqlen].unsqueeze(0).unsqueeze(0)
        s_q = sin[:seqlen].unsqueeze(0).unsqueeze(0)
        rep = self.cfg.num_attention_heads // self.cfg.num_key_value_heads

        x = hidden
        for i, layer in enumerate(self.layers):
            xn = layer.input_layernorm(x)
            q = layer.self_attn.q_proj(xn).view(1, seqlen, self.cfg.num_attention_heads, self.cfg.head_dim)
            k = layer.self_attn.k_proj(xn).view(1, seqlen, self.cfg.num_key_value_heads, self.cfg.head_dim)
            v = layer.self_attn.v_proj(xn).view(1, seqlen, self.cfg.num_key_value_heads, self.cfg.head_dim)
            if layer.self_attn.q_norm is not None:
                q = layer.self_attn.q_norm(q)
            if layer.self_attn.k_norm is not None:
                k = layer.self_attn.k_norm(k)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            q, k = _apply_rope(q, k, c_q, s_q)

            prev_k = kv_k[i].index_select(0, s_idx)
            prev_v = kv_v[i].index_select(0, s_idx)
            if seqlen < max_ctx:
                new_k = torch.cat([k, prev_k[:, :, seqlen:, :]], dim=2)
                new_v = torch.cat([v, prev_v[:, :, seqlen:, :]], dim=2)
            else:
                new_k = k[:, :, :max_ctx, :]
                new_v = v[:, :, :max_ctx, :]
            if active is not None:
                act_4d = active.view(1, 1, 1, 1)
                new_k = torch.where(act_4d, new_k, prev_k)
                new_v = torch.where(act_4d, new_v, prev_v)
            kv_k[i].index_copy_(0, s_idx, new_k)
            kv_v[i].index_copy_(0, s_idx, new_v)

            k_rep = k.repeat_interleave(rep, dim=1) if rep != 1 else k
            v_rep = v.repeat_interleave(rep, dim=1) if rep != 1 else v
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=(seqlen > 1))
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, seqlen, self.cfg.num_attention_heads * self.cfg.head_dim)
            x = x + layer.self_attn.o_proj(attn_out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))

        last_pos = (valid_prefill_len.view(1) - 1).clamp(0, seqlen - 1)
        h_last = self.norm(x.index_select(1, last_pos))
        logits = self.codec_head(h_last[:, 0, :]).float()
        return logits, h_last

    @torch.no_grad()
    def decode(
        self,
        last_embed_sum: torch.Tensor,
        trailing_text_ids: torch.Tensor,
        decode_step: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_k: torch.Tensor,
        kv_v: torch.Tensor,
        pos_cursor: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
        slot_active: torch.Tensor | None = None,
        slot_row_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run batched `[B, 1, H]` Talker decode across `B` rows, returning `(logits, h)`."""
        s_ids = (
            torch.zeros((1,), device=last_embed_sum.device, dtype=torch.int64)
            if slots is None
            else slots.long().view(-1)
        )
        bsz = s_ids.numel()
        max_ctx = kv_k.shape[3]
        rec_slots = kv_k.shape[1]

        step_b = decode_step.index_select(0, s_ids).clamp(0, trailing_text_ids.shape[1] - 1)
        slot_trailing = trailing_text_ids.index_select(0, s_ids)
        t_next_id = torch.gather(slot_trailing, 1, step_b.unsqueeze(1)).squeeze(1)
        t_next_emb = self.text_projection(self.text_embedding(t_next_id)).view(bsz, 1, self.cfg.hidden_size)
        x = last_embed_sum.index_select(0, s_ids) + t_next_emb

        pos_b = pos_cursor.index_select(0, s_ids).clamp(0, max_ctx - 1)
        c_step = cos.index_select(0, pos_b).view(bsz, 1, 1, self.cfg.head_dim)
        s_step = sin.index_select(0, pos_b).view(bsz, 1, 1, self.cfg.head_dim)
        kv_idx = torch.arange(max_ctx, device=x.device, dtype=torch.int64)
        mask = (kv_idx.unsqueeze(0) <= pos_b.unsqueeze(1)).view(bsz, 1, 1, max_ctx)
        rep = self.cfg.num_attention_heads // self.cfg.num_key_value_heads

        for i, layer in enumerate(self.layers):
            xn = layer.input_layernorm(x)
            q = layer.self_attn.q_proj(xn).view(bsz, 1, self.cfg.num_attention_heads, self.cfg.head_dim)
            k = layer.self_attn.k_proj(xn).view(bsz, 1, self.cfg.num_key_value_heads, self.cfg.head_dim)
            v = layer.self_attn.v_proj(xn).view(bsz, 1, self.cfg.num_key_value_heads, self.cfg.head_dim)
            if layer.self_attn.q_norm is not None:
                q = layer.self_attn.q_norm(q)
            if layer.self_attn.k_norm is not None:
                k = layer.self_attn.k_norm(k)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            q, k = _apply_rope(q, k, c_step, s_step)

            k_batch = kv_k[i].index_select(0, s_ids)
            v_batch = kv_v[i].index_select(0, s_ids)
            wp_idx = pos_b.view(bsz, 1, 1, 1).expand(bsz, self.cfg.num_key_value_heads, 1, self.cfg.head_dim)
            k_batch = k_batch.scatter(2, wp_idx, k)
            v_batch = v_batch.scatter(2, wp_idx, v)
            if slot_active is not None and slot_row_idx is not None:
                m4 = slot_active.view(rec_slots, 1, 1, 1)
                kv_k[i].copy_(torch.where(m4, k_batch.index_select(0, slot_row_idx), kv_k[i]))
                kv_v[i].copy_(torch.where(m4, v_batch.index_select(0, slot_row_idx), kv_v[i]))
            else:
                kv_k[i].index_copy_(0, s_ids, k_batch)
                kv_v[i].index_copy_(0, s_ids, v_batch)

            k_all = k_batch[:, :, :max_ctx, :].repeat_interleave(rep, dim=1) if rep != 1 else k_batch[:, :, :max_ctx, :]
            v_all = v_batch[:, :, :max_ctx, :].repeat_interleave(rep, dim=1) if rep != 1 else v_batch[:, :, :max_ctx, :]
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 1, self.cfg.num_attention_heads * self.cfg.head_dim)
            x = x + layer.self_attn.o_proj(attn_out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))

        h = self.norm(x)
        logits = self.codec_head(h[:, 0, :]).float()
        return logits, h

    @torch.no_grad()
    def decode_audio_step(
        self,
        h: torch.Tensor,
        c0: torch.Tensor,
        cp_cos: torch.Tensor,
        cp_sin: torch.Tensor,
        decoder: SpeechTokenizer12HzDecoder,
        code_ring: torch.Tensor,
        ring_len: torch.Tensor,
        last_embed_sum: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
        slot_active: torch.Tensor | None = None,
        slot_row_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict 15 residual RVQ codes for `[B]` frames, update per-slot ring state, and decode `[B, 1, upsample_rate]` PCM."""
        bsz = h.shape[0]
        s_ids = torch.zeros((bsz,), device=h.device, dtype=torch.int64) if slots is None else slots.long().view(bsz)
        c0_clamped = c0.view(bsz).clamp(0, self.cfg.code_predictor.vocab_size - 1)
        c0_emb = self.codec_embedding(c0_clamped).unsqueeze(1)
        c_res, emb_sum = self.code_predictor.predict_residual(h, c0_emb, cp_cos, cp_sin)
        new_embed_sum = c0_emb + emb_sum
        frame_codes = torch.cat([c0_clamped.unsqueeze(1), c_res], dim=-1)

        vocoder_window = code_ring.shape[2]
        ring_b = code_ring.index_select(0, s_ids)
        next_ring_b = torch.cat([ring_b[:, :, 1:], frame_codes.unsqueeze(2)], dim=2)
        next_ring_len_b = (ring_len.index_select(0, s_ids) + 1).clamp(max=vocoder_window)

        rec_slots = code_ring.shape[0]
        if slot_active is not None and slot_row_idx is not None:
            m3 = slot_active.view(rec_slots, 1, 1)
            last_embed_sum.copy_(torch.where(m3, new_embed_sum.index_select(0, slot_row_idx), last_embed_sum))
            code_ring.copy_(torch.where(m3, next_ring_b.index_select(0, slot_row_idx), code_ring))
            ring_len.copy_(torch.where(slot_active, next_ring_len_b.index_select(0, slot_row_idx), ring_len))
        else:
            last_embed_sum.index_copy_(0, s_ids, new_embed_sum)
            code_ring.index_copy_(0, s_ids, next_ring_b)
            ring_len.index_copy_(0, s_ids, next_ring_len_b)

        samples_per_step = decoder.cfg.upsample_rate
        return decoder(next_ring_b, valid_len=next_ring_len_b)[:, :, -samples_per_step:]


class SnakeBeta(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.alpha.exp().view(1, -1, 1)
        b = self.beta.exp().view(1, -1, 1)
        return x + (1.0 / (b + 1e-9)) * torch.sin(a * x).pow(2)


class CausalConv1d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        dilation: int = 1,
        stride: int = 1,
        groups: int = 1,
        bias: bool = True,
        pad_mode: str = "constant",
    ):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation + 1 - stride
        self.pad_mode = pad_mode
        self.conv = nn.Conv1d(
            in_ch,
            out_ch,
            kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0), mode=self.pad_mode)
        return self.conv(x)


class CausalConvTranspose1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int):
        super().__init__()
        self.trim = kernel_size - stride
        self.conv = nn.ConvTranspose1d(in_ch, out_ch, kernel_size, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.trim > 0:
            y = y[..., :-self.trim]
        return y


class DecoderResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int):
        super().__init__()
        self.act1 = SnakeBeta(dim)
        self.conv1 = CausalConv1d(dim, dim, kernel_size=7, dilation=dilation)
        self.act2 = SnakeBeta(dim)
        self.conv2 = CausalConv1d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act2(self.conv1(self.act1(x))))


class DecoderStage(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, upsample_rate: int):
        super().__init__()
        self.block = nn.Sequential(
            SnakeBeta(in_dim),
            CausalConvTranspose1d(in_dim, out_dim, kernel_size=2 * upsample_rate, stride=upsample_rate),
            DecoderResidualUnit(out_dim, dilation=1),
            DecoderResidualUnit(out_dim, dilation=3),
            DecoderResidualUnit(out_dim, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = CausalConv1d(dim, dim, kernel_size=7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x).transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv2(F.gelu(self.pwconv1(x)))
        x = (self.gamma * x).transpose(1, 2)
        return residual + x


class PreTransformerLayer(nn.Module):
    def __init__(self, cfg: SpeechDecoderConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Qwen3Attention(
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.rms_norm_eps,
            qk_norm=False,
        )
        self.self_attn_layer_scale = nn.Parameter(torch.ones(cfg.hidden_size))
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size)
        self.mlp_layer_scale = nn.Parameter(torch.ones(cfg.hidden_size))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn_layer_scale * self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp_layer_scale * self.mlp(self.post_attention_layernorm(x))
        return x


class SpeechTokenizer12HzDecoder(nn.Module):
    """Qwen3-TTS 12Hz neural audio codec decoder mapping [B, 16, T] codes -> [B, 1, T * 1920] PCM."""

    def __init__(self, cfg: SpeechDecoderConfig):
        super().__init__()
        self.cfg = cfg
        # Pre-normalized codebooks [num_q, 2048, 256]
        self.register_buffer("rvq_first_codebook", torch.zeros(cfg.codebook_size, 256))
        self.rvq_first_out = nn.Conv1d(256, cfg.codebook_dim, kernel_size=1, bias=False)
        self.register_buffer("rvq_rest_codebooks", torch.zeros(cfg.num_quantizers - 1, cfg.codebook_size, 256))
        self.rvq_rest_out = nn.Conv1d(256, cfg.codebook_dim, kernel_size=1, bias=False)

        self.pre_conv = CausalConv1d(cfg.codebook_dim, cfg.latent_dim, kernel_size=3)
        self.pre_in = nn.Linear(cfg.latent_dim, cfg.hidden_size)
        self.pre_layers = nn.ModuleList([PreTransformerLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.pre_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.pre_out = nn.Linear(cfg.hidden_size, cfg.latent_dim)

        self.upsample = nn.ModuleList(
            [
                nn.Sequential(
                    CausalConvTranspose1d(cfg.latent_dim, cfg.latent_dim, kernel_size=r, stride=r),
                    ConvNeXtBlock(cfg.latent_dim),
                )
                for r in cfg.upsampling_ratios
            ]
        )

        dec_layers: list[nn.Module] = [CausalConv1d(cfg.latent_dim, cfg.decoder_dim, kernel_size=7)]
        dim = cfg.decoder_dim
        for rate in cfg.upsample_rates:
            dec_layers.append(DecoderStage(dim, dim // 2, rate))
            dim //= 2
        dec_layers.append(SnakeBeta(dim))
        dec_layers.append(CausalConv1d(dim, 1, kernel_size=7))
        self.decoder = nn.ModuleList(dec_layers)
        dec_cos, dec_sin = _build_rope_cache(64, cfg.head_dim, cfg.rope_theta, torch.device("cpu"), torch.float32)
        self.register_buffer("rope_cos", dec_cos, persistent=False)
        self.register_buffer("rope_sin", dec_sin, persistent=False)

    def load_weights(self, safetensors_path: str | Path) -> None:
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            # RVQ codebooks: embedding_sum / cluster_usage.clamp(min=1e-5)
            u0 = f.get_tensor("decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage").clamp(min=1e-5)
            e0 = f.get_tensor("decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum")
            self.rvq_first_codebook.copy_(e0 / u0.unsqueeze(-1))
            self.rvq_first_out.weight.data.copy_(f.get_tensor("decoder.quantizer.rvq_first.output_proj.weight"))

            for i in range(self.cfg.num_quantizers - 1):
                ui = f.get_tensor(f"decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage").clamp(min=1e-5)
                ei = f.get_tensor(f"decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum")
                self.rvq_rest_codebooks[i].copy_(ei / ui.unsqueeze(-1))
            self.rvq_rest_out.weight.data.copy_(f.get_tensor("decoder.quantizer.rvq_rest.output_proj.weight"))

            sd = {}
            for k in f.keys():  # noqa: SIM118
                if not k.startswith("decoder.") or k.startswith("decoder.quantizer."):
                    continue
                sub = k[len("decoder.") :]
                if sub.startswith("pre_transformer.input_proj."):
                    sd["pre_in." + sub[len("pre_transformer.input_proj.") :]] = f.get_tensor(k)
                elif sub.startswith("pre_transformer.output_proj."):
                    sd["pre_out." + sub[len("pre_transformer.output_proj.") :]] = f.get_tensor(k)
                elif sub.startswith("pre_transformer.norm."):
                    sd["pre_norm." + sub[len("pre_transformer.norm.") :]] = f.get_tensor(k)
                elif sub.startswith("pre_transformer.layers."):
                    sub2 = sub[len("pre_transformer.layers.") :]
                    sub2 = sub2.replace("self_attn_layer_scale.scale", "self_attn_layer_scale")
                    sub2 = sub2.replace("mlp_layer_scale.scale", "mlp_layer_scale")
                    sd["pre_layers." + sub2] = f.get_tensor(k)
                else:
                    sd[sub] = f.get_tensor(k)
            missing, unexpected = self.load_state_dict(sd, strict=False)
            missing = [m for m in missing if not m.startswith("rvq_") and not m.startswith("rope_")]
            assert not missing and not unexpected, f"missing={missing}, unexpected={unexpected}"

    @torch.no_grad()
    def forward(self, codes: torch.Tensor, valid_len: torch.Tensor | None = None) -> torch.Tensor:
        """Decode [B, 16, T] int64 codes -> [B, 1, T * 1920] float32 PCM in [-1, 1]."""
        c0 = F.embedding(codes[:, 0, :], self.rvq_first_codebook).transpose(1, 2)  # [B, 256, T]
        q_first = self.rvq_first_out(c0)
        q_rest = torch.zeros_like(c0)
        for i in range(self.cfg.num_quantizers - 1):
            q_rest = q_rest + F.embedding(codes[:, i + 1, :], self.rvq_rest_codebooks[i]).transpose(1, 2)
        x = q_first + self.rvq_rest_out(q_rest)  # [B, 512, T]
        if valid_len is not None:
            t_idx = torch.arange(x.shape[2], device=x.device).unsqueeze(0)
            valid_mask = (t_idx >= (x.shape[2] - valid_len.view(-1, 1))).to(x.dtype).unsqueeze(1)
            x = x * valid_mask
        x = self.pre_conv(x).transpose(1, 2)  # [B, T, 1024]
        x = self.pre_in(x)
        seqlen = x.shape[1]
        if seqlen <= self.rope_cos.shape[0] and self.rope_cos.device == x.device and self.rope_cos.dtype == x.dtype:
            cos, sin = self.rope_cos[:seqlen], self.rope_sin[:seqlen]
        else:
            cos, sin = _build_rope_cache(seqlen, self.cfg.head_dim, self.cfg.rope_theta, x.device, x.dtype)
        for layer in self.pre_layers:
            x = layer(x, cos, sin)
        x = self.pre_out(self.pre_norm(x)).transpose(1, 2)  # [B, 1024, T]
        for up in self.upsample:
            x = up(x)
        for layer in self.decoder:
            x = layer(x)
        return x.clamp(-1.0, 1.0)


declare_module_buffers(
    f"{SpeechTokenizer12HzDecoder.__module__}.{SpeechTokenizer12HzDecoder.__qualname__}",
    ("rvq_first_codebook", "rvq_rest_codebooks"),
)


class _EncoderResnetBlock(nn.Module):
    """Causal SEANet encoder residual block (`ELU -> k=3 Conv1d -> ELU -> k=1 Conv1d + skip`)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.conv1 = CausalConv1d(dim, hidden, kernel_size=3)
        self.conv2 = CausalConv1d(hidden, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.elu(self.conv1(F.elu(x))))


class _EncoderTransformerLayer(nn.Module):
    """Causal sliding-window Mimi encoder Transformer layer (`LayerNorm + GELU + LayerScale`)."""

    def __init__(self, cfg: SpeechEncoderConfig):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.input_layernorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.self_attn_layer_scale = nn.Parameter(torch.full((cfg.hidden_size,), 0.01))
        self.post_attention_layernorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.fc2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
        self.mlp_layer_scale = nn.Parameter(torch.full((cfg.hidden_size,), 0.01))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        c = cos[:seqlen].unsqueeze(0).unsqueeze(0)
        s = sin[:seqlen].unsqueeze(0).unsqueeze(0)
        q, k = _apply_rope(q, k, c, s)
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask[:, :, :seqlen, :seqlen])
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        x = x + self.o_proj(attn_out) * self.self_attn_layer_scale
        ff = self.fc2(F.gelu(self.fc1(self.post_attention_layernorm(x))))
        return x + ff * self.mlp_layer_scale


class SpeechTokenizer12HzEncoder(nn.Module):
    """CUDA-graph-safe Mimi 12.5 Hz reference-audio encoder for Qwen3-TTS ICL voice cloning.

    Encodes `[B, 1, N * 1920]` 24 kHz PCM into `[B, 16, N]` int64 RVQ codes using strictly
    causal convolutions and a `250`-frame sliding-window causal Transformer so zero-padded
    trailing audio never perturbs earlier reference frames.
    """

    def __init__(self, cfg: SpeechEncoderConfig, max_frames_25hz: int = 1024):
        super().__init__()
        self.cfg = cfg
        enc_ratios = tuple(reversed(cfg.upsampling_ratios))  # (4, 5, 6, 8)
        ch = cfg.num_filters
        self.init_conv = CausalConv1d(1, ch, kernel_size=7)
        self.res_blocks = nn.ModuleList()
        self.down_convs = nn.ModuleList()
        for ratio in enc_ratios:
            self.res_blocks.append(_EncoderResnetBlock(ch, ch // cfg.compress))
            self.down_convs.append(CausalConv1d(ch, ch * 2, kernel_size=ratio * 2, stride=ratio))
            ch *= 2
        self.final_conv = CausalConv1d(ch, cfg.hidden_size, kernel_size=3)
        self.layers = nn.ModuleList([_EncoderTransformerLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.downsample = CausalConv1d(
            cfg.hidden_size,
            cfg.hidden_size,
            kernel_size=4,
            stride=2,
            bias=False,
            pad_mode="replicate",
        )

        num_acous = cfg.valid_num_quantizers - 1
        self.sem_in = nn.Conv1d(cfg.hidden_size, cfg.codebook_dim, kernel_size=1, bias=False)
        self.acous_in = nn.Conv1d(cfg.hidden_size, cfg.codebook_dim, kernel_size=1, bias=False)
        self.register_buffer("sem_embed", torch.zeros(cfg.codebook_size, cfg.codebook_dim))
        self.register_buffer("acous_embeds", torch.zeros(num_acous, cfg.codebook_size, cfg.codebook_dim))

        cos, sin = _build_rope_cache(max_frames_25hz, cfg.head_dim, cfg.rope_theta, torch.device("cpu"), torch.float32)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        q_pos = torch.arange(max_frames_25hz, dtype=torch.long).unsqueeze(1)
        k_pos = torch.arange(max_frames_25hz, dtype=torch.long).unsqueeze(0)
        diff = q_pos - k_pos
        mask = (diff >= 0) & (diff < cfg.sliding_window)
        self.register_buffer("attn_mask", mask.view(1, 1, max_frames_25hz, max_frames_25hz), persistent=False)

    @staticmethod
    def has_weights(safetensors_path: str | Path) -> bool:
        path = Path(safetensors_path)
        if not path.is_file():
            return False
        with safe_open(str(path), framework="pt", device="cpu") as f:
            return any(k.startswith("encoder.") for k in f.keys())  # noqa: SIM118

    def load_weights(self, safetensors_path: str | Path) -> None:
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            u_sem = f.get_tensor(
                "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.cluster_usage"
            ).clamp(min=1e-5)
            e_sem = f.get_tensor("encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.embed_sum")
            self.sem_embed.copy_(e_sem / u_sem.unsqueeze(-1))
            self.sem_in.weight.data.copy_(
                f.get_tensor("encoder.quantizer.semantic_residual_vector_quantizer.input_proj.weight")
            )

            num_acous = self.cfg.valid_num_quantizers - 1
            for i in range(num_acous):
                ui = f.get_tensor(
                    f"encoder.quantizer.acoustic_residual_vector_quantizer.layers.{i}.codebook.cluster_usage"
                ).clamp(min=1e-5)
                ei = f.get_tensor(
                    f"encoder.quantizer.acoustic_residual_vector_quantizer.layers.{i}.codebook.embed_sum"
                )
                self.acous_embeds[i].copy_(ei / ui.unsqueeze(-1))
            self.acous_in.weight.data.copy_(
                f.get_tensor("encoder.quantizer.acoustic_residual_vector_quantizer.input_proj.weight")
            )

            sd = {
                "init_conv.conv.weight": f.get_tensor("encoder.encoder.layers.0.conv.weight"),
                "init_conv.conv.bias": f.get_tensor("encoder.encoder.layers.0.conv.bias"),
                "final_conv.conv.weight": f.get_tensor("encoder.encoder.layers.14.conv.weight"),
                "final_conv.conv.bias": f.get_tensor("encoder.encoder.layers.14.conv.bias"),
                "downsample.conv.weight": f.get_tensor("encoder.downsample.conv.weight"),
            }
            # SEANet stage layer indices in speech_tokenizer/model.safetensors: (1, 3), (4, 6), (7, 9), (10, 12)
            for stage_idx, (res_idx, down_idx) in enumerate(((1, 3), (4, 6), (7, 9), (10, 12))):
                sd[f"res_blocks.{stage_idx}.conv1.conv.weight"] = f.get_tensor(
                    f"encoder.encoder.layers.{res_idx}.block.1.conv.weight"
                )
                sd[f"res_blocks.{stage_idx}.conv1.conv.bias"] = f.get_tensor(
                    f"encoder.encoder.layers.{res_idx}.block.1.conv.bias"
                )
                sd[f"res_blocks.{stage_idx}.conv2.conv.weight"] = f.get_tensor(
                    f"encoder.encoder.layers.{res_idx}.block.3.conv.weight"
                )
                sd[f"res_blocks.{stage_idx}.conv2.conv.bias"] = f.get_tensor(
                    f"encoder.encoder.layers.{res_idx}.block.3.conv.bias"
                )
                sd[f"down_convs.{stage_idx}.conv.weight"] = f.get_tensor(
                    f"encoder.encoder.layers.{down_idx}.conv.weight"
                )
                sd[f"down_convs.{stage_idx}.conv.bias"] = f.get_tensor(
                    f"encoder.encoder.layers.{down_idx}.conv.bias"
                )

            for layer_idx in range(self.cfg.num_hidden_layers):
                pfx = f"encoder.encoder_transformer.layers.{layer_idx}."
                dst = f"layers.{layer_idx}."
                for norm_name in ("input_layernorm", "post_attention_layernorm"):
                    sd[f"{dst}{norm_name}.weight"] = f.get_tensor(f"{pfx}{norm_name}.weight")
                    sd[f"{dst}{norm_name}.bias"] = f.get_tensor(f"{pfx}{norm_name}.bias")
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    sd[f"{dst}{proj}.weight"] = f.get_tensor(f"{pfx}self_attn.{proj}.weight")
                sd[f"{dst}self_attn_layer_scale"] = f.get_tensor(f"{pfx}self_attn_layer_scale.scale")
                sd[f"{dst}fc1.weight"] = f.get_tensor(f"{pfx}mlp.fc1.weight")
                sd[f"{dst}fc2.weight"] = f.get_tensor(f"{pfx}mlp.fc2.weight")
                sd[f"{dst}mlp_layer_scale"] = f.get_tensor(f"{pfx}mlp_layer_scale.scale")

            missing, unexpected = self.load_state_dict(sd, strict=False)
            missing = [
                m
                for m in missing
                if m not in ("sem_embed", "acous_embeds", "rope_cos", "rope_sin", "attn_mask")
                and not m.startswith(("sem_in.", "acous_in."))
            ]
            assert not missing and not unexpected, f"missing={missing}, unexpected={unexpected}"

    @staticmethod
    def _nearest_code(vec_bt_d: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
        flat = vec_bt_d.reshape(-1, vec_bt_d.shape[-1]).float()
        dists = torch.cdist(flat.unsqueeze(0), codebook.float().unsqueeze(0), p=2).squeeze(0)
        return dists.argmin(dim=-1).view(vec_bt_d.shape[0], vec_bt_d.shape[1])

    @torch.no_grad()
    def forward(self, pcm: torch.Tensor) -> torch.Tensor:
        """Encode `[B, 1, N * 1920]` float32 PCM -> `[B, 16, N]` int64 RVQ codes."""
        x = self.init_conv(pcm.float())
        for res_blk, down_conv in zip(self.res_blocks, self.down_convs):
            x = res_blk(x)
            x = down_conv(F.elu(x))
        x = self.final_conv(F.elu(x)).transpose(1, 2)  # [B, T_25hz, 512]
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin, self.attn_mask)
        latents = self.downsample(x.transpose(1, 2))  # [B, 512, T_12hz]

        sem_z = self.sem_in(latents).transpose(1, 2)
        codes = [self._nearest_code(sem_z, self.sem_embed)]
        residual = self.acous_in(latents).transpose(1, 2)
        for idx in range(self.cfg.valid_num_quantizers - 1):
            cb = self.acous_embeds[idx]
            c_idx = self._nearest_code(residual, cb)
            residual = residual - F.embedding(c_idx, cb)
            codes.append(c_idx)
        return torch.stack(codes, dim=1)


declare_module_buffers(
    f"{SpeechTokenizer12HzEncoder.__module__}.{SpeechTokenizer12HzEncoder.__qualname__}",
    ("sem_embed", "acous_embeds"),
)


def _slaney_mel_filterbank(
    sample_rate: int = 24_000,
    n_fft: int = 1024,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float = 12_000.0,
) -> torch.Tensor:
    """Exact Slaney mel filterbank [n_mels, n_fft // 2 + 1] matching librosa.filters.mel."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz: float) -> float:
        if hz >= min_log_hz:
            return min_log_mel + math.log(hz / min_log_hz) / logstep
        return hz / f_sp

    def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
        return torch.where(
            mel >= min_log_mel,
            min_log_hz * torch.exp(logstep * (mel - min_log_mel)),
            f_sp * mel,
        )

    mels = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2, dtype=torch.float64)
    mel_f = mel_to_hz(mels)
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1, dtype=torch.float64)
    fdiff = mel_f[1:] - mel_f[:-1]
    ramps = mel_f.unsqueeze(1) - fft_freqs.unsqueeze(0)
    weights = torch.zeros((n_mels, n_fft // 2 + 1), dtype=torch.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = torch.clamp(torch.minimum(lower, upper), min=0.0)
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm.unsqueeze(1)
    return weights.to(torch.float32)


class _ReflectConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, self.pad), mode="reflect")
        return self.conv(x)


class _TimeDelayNetBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, self.pad), mode="reflect")
        return F.relu(self.conv(x))


class _Res2NetBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, scale: int = 8):
        super().__init__()
        self.scale = scale
        width = channels // scale
        self.blocks = nn.ModuleList(
            [_TimeDelayNetBlock(width, width, kernel_size, dilation) for _ in range(scale - 1)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = x.chunk(self.scale, dim=1)
        outputs = [chunks[0]]
        for i in range(1, self.scale):
            inp = chunks[i] if i == 1 else chunks[i] + outputs[-1]
            outputs.append(self.blocks[i - 1](inp))
        return torch.cat(outputs, dim=1)


class _SqueezeExcitationBlock(nn.Module):
    def __init__(self, channels: int, se_channels: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, se_channels, 1)
        self.conv2 = nn.Conv1d(se_channels, channels, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        denom = mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        s = (x * mask).sum(dim=2, keepdim=True) / denom
        s = torch.sigmoid(self.conv2(F.relu(self.conv1(s))))
        return x * s


class _SERes2NetBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, scale: int = 8, se_channels: int = 128):
        super().__init__()
        self.tdnn1 = _TimeDelayNetBlock(channels, channels, 1, 1)
        self.res2net_block = _Res2NetBlock(channels, kernel_size, dilation, scale)
        self.tdnn2 = _TimeDelayNetBlock(channels, channels, 1, 1)
        self.se_block = _SqueezeExcitationBlock(channels, se_channels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.tdnn1(x)
        x = self.res2net_block(x)
        x = self.tdnn2(x)
        x = self.se_block(x, mask)
        return (x + residual) * mask


class _AttentiveStatisticsPooling(nn.Module):
    def __init__(self, channels: int, attention_channels: int = 128):
        super().__init__()
        self.tdnn = _TimeDelayNetBlock(channels * 3, attention_channels, 1, 1)
        self.conv = nn.Conv1d(attention_channels, channels, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        denom = mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        mean = (x * mask).sum(dim=2, keepdim=True) / denom
        var = (((x - mean) * mask).pow(2)).sum(dim=2, keepdim=True) / denom
        std = torch.sqrt(var.clamp(min=1e-12))
        attn_in = torch.cat([x, mean.expand_as(x), std.expand_as(x)], dim=1)
        attn = self.conv(torch.tanh(self.tdnn(attn_in)))
        attn = attn.masked_fill(mask == 0, -1e9)
        weights = F.softmax(attn, dim=2)
        w_mean = (weights * x).sum(dim=2, keepdim=True)
        w_var = (weights * (x - w_mean).pow(2)).sum(dim=2, keepdim=True)
        w_std = torch.sqrt(w_var.clamp(min=1e-12))
        return torch.cat([w_mean, w_std], dim=1)


class SpeakerEncoder(nn.Module):
    """ECAPA-TDNN reference-audio speaker encoder from Qwen3-TTS-12Hz-Base.

    Computes a 128-bin Slaney log-mel spectrogram via static Hann-windowed DFT
    Conv1d kernels (zero cuFFT workspace; CUDA-graph-safe) and pools valid frames
    up to `audio_length` into a [B, enc_dim] speaker embedding.
    """

    def __init__(self, enc_dim: int = 1024, sample_rate: int = 24_000):
        super().__init__()
        self.enc_dim = enc_dim
        self.sample_rate = sample_rate
        self.n_fft = 1024
        self.hop_size = 256
        self.n_mels = 128

        window = torch.hann_window(self.n_fft, periodic=True, dtype=torch.float64)
        n = torch.arange(self.n_fft, dtype=torch.float64)
        k = torch.arange(self.n_fft // 2 + 1, dtype=torch.float64).unsqueeze(1)
        angles = 2.0 * math.pi * k * n.unsqueeze(0) / self.n_fft
        dft_cos = (torch.cos(angles) * window.unsqueeze(0)).unsqueeze(1).to(torch.float32)
        dft_sin = (-torch.sin(angles) * window.unsqueeze(0)).unsqueeze(1).to(torch.float32)
        self.register_buffer("dft_cos", dft_cos, persistent=False)
        self.register_buffer("dft_sin", dft_sin, persistent=False)
        self.register_buffer(
            "mel_basis",
            _slaney_mel_filterbank(sample_rate, self.n_fft, self.n_mels, 0.0, sample_rate / 2.0),
            persistent=False,
        )

        self.blocks = nn.ModuleList(
            [
                _TimeDelayNetBlock(128, 512, kernel_size=5, dilation=1),
                _SERes2NetBlock(512, kernel_size=3, dilation=2, scale=8, se_channels=128),
                _SERes2NetBlock(512, kernel_size=3, dilation=3, scale=8, se_channels=128),
                _SERes2NetBlock(512, kernel_size=3, dilation=4, scale=8, se_channels=128),
            ]
        )
        self.mfa = _TimeDelayNetBlock(1536, 1536, kernel_size=1, dilation=1)
        self.asp = _AttentiveStatisticsPooling(1536, attention_channels=128)
        self.fc = nn.Conv1d(3072, enc_dim, kernel_size=1)

    def load_weights(self, safetensors_path: str | Path) -> None:
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            sd = {
                k[len("speaker_encoder.") :]: f.get_tensor(k)
                for k in f.keys()  # noqa: SIM118
                if k.startswith("speaker_encoder.")
            }
        missing, unexpected = self.load_state_dict(sd, strict=False)
        missing = [m for m in missing if m not in ("dft_cos", "dft_sin", "mel_basis")]
        assert not missing and not unexpected, f"missing={missing}, unexpected={unexpected}"

    @torch.no_grad()
    def mel_spectrogram(self, pcm: torch.Tensor) -> torch.Tensor:
        """Compute [B, 128, T_mel] float32 log-mel spectrogram from [B, 1, S] float32 PCM."""
        pad = (self.n_fft - self.hop_size) // 2
        x = F.pad(pcm.float(), (pad, pad), mode="reflect")
        real = F.conv1d(x, self.dft_cos, stride=self.hop_size)
        imag = F.conv1d(x, self.dft_sin, stride=self.hop_size)
        mag = torch.sqrt(real * real + imag * imag + 1e-9)
        mel = torch.matmul(self.mel_basis, mag)
        return torch.log(mel.clamp(min=1e-5))

    @torch.no_grad()
    def forward(self, pcm: torch.Tensor, audio_length: torch.Tensor) -> torch.Tensor:
        """Encode [B, 1, S_max] float32 PCM (valid up to `audio_length`) -> [B, enc_dim]."""
        mel = self.mel_spectrogram(pcm)
        t_mel = mel.shape[2]
        valid_frames = (audio_length.long() // self.hop_size).clamp(min=1, max=t_mel)
        t_idx = torch.arange(t_mel, device=pcm.device).view(1, 1, t_mel)
        dtype = self.fc.weight.dtype
        mask = (t_idx < valid_frames.view(-1, 1, 1)).to(dtype)

        x = mel.to(dtype) * mask
        h0 = self.blocks[0](x) * mask
        h1 = self.blocks[1](h0, mask)
        h2 = self.blocks[2](h1, mask)
        h3 = self.blocks[3](h2, mask)
        cat = torch.cat([h1, h2, h3], dim=1)
        mfa_out = self.mfa(cat) * mask
        pooled = self.asp(mfa_out, mask)
        return self.fc(pooled).squeeze(-1)
