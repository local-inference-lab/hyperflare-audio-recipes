# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static-shape CUDA-graph-safe Chatterbox `T3` paired batch-2 `[cond, uncond]` Llama-3 model.

Implements the 30-layer 1024-dim Llama-3 speech-token generator (`t3_cfg.safetensors`),
32-query Perceiver reference resampler, runtime `exaggeration` emotion projection, and
paired classifier-free guidance (`guided = cond + cfg_weight * (cond - uncond)`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn

from .quantization import ChatterboxMxfp8Linear, is_mxfp8_eligible_linear
from .recipe import (
    MAX_COND_PROMPT_TOKENS,
    PERCEIVER_QUERIES,
    SPEECH_VOCAB_SIZE,
    START_SPEECH_TOKEN,
    START_TEXT_TOKEN,
    STOP_SPEECH_TOKEN,
    STOP_TEXT_TOKEN,
    TEXT_VOCAB_SIZE,
)
from .tokenizer import PERIOD_TOKEN_ID, SENTENCE_ENDER_TOKEN_IDS

ORIGINAL_TEXT_POSITIONS = 2_050
ORIGINAL_SPEECH_POSITIONS = 4_100
T3_HIDDEN_SIZE = 1_024
T3_INTERMEDIATE_SIZE = 4_096
T3_NUM_LAYERS = 30
T3_NUM_HEADS = 16
T3_HEAD_DIM = T3_HIDDEN_SIZE // T3_NUM_HEADS  # 64
T3_RMS_NORM_EPS = 1e-5


def build_llama3_rope_cache(
    max_seq_len: int,
    *,
    head_dim: int = T3_HEAD_DIM,
    rope_theta: float = 500_000.0,
    factor: float = 8.0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    original_max_pos: int = 8_192,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Tensor, Tensor]:
    """Compute `(cos, sin)` `[1, 1, max_seq_len, head_dim]` with Llama-3 smooth wavelength scaling."""
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / float(head_dim)))
    low_wavelen = float(original_max_pos) / low_freq_factor
    high_wavelen = float(original_max_pos) / high_freq_factor
    wavelen = 2.0 * math.pi / inv_freq

    inv_freq_llama = torch.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
    smooth = (float(original_max_pos) / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1.0 - smooth) * inv_freq_llama / factor + smooth * inv_freq_llama
    is_medium = (~(wavelen < high_wavelen)) & (~(wavelen > low_wavelen))
    inv_freq_llama = torch.where(is_medium, smoothed, inv_freq_llama)

    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq_llama)
    emb = torch.cat([angles, angles], dim=-1)
    cos = emb.cos().to(device=device, dtype=dtype).view(1, 1, max_seq_len, head_dim)
    sin = emb.sin().to(device=device, dtype=dtype).view(1, 1, max_seq_len, head_dim)
    return cos, sin


def _apply_half_split_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    x_rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + x_rot * sin


class _LlamaRMSNorm(nn.Module):
    def __init__(self, dim: int = T3_HIDDEN_SIZE, eps: float = T3_RMS_NORM_EPS) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class _T3PerceiverAttention(nn.Module):
    def __init__(self, hidden_size: int = T3_HIDDEN_SIZE, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.norm = nn.LayerNorm(hidden_size)
        self.to_q: nn.Module = nn.Linear(hidden_size, hidden_size)
        self.to_k: nn.Module = nn.Linear(hidden_size, hidden_size)
        self.to_v: nn.Module = nn.Linear(hidden_size, hidden_size)
        self.proj_out: nn.Module = nn.Linear(hidden_size, hidden_size)

    def _layer_norm(self, x: Tensor) -> Tensor:
        return F.layer_norm(
            x.float(), self.norm.normalized_shape, self.norm.weight.float(), self.norm.bias.float(), self.norm.eps
        ).to(x.dtype)

    def forward(self, queries: Tensor, context: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        bsz = queries.shape[0]
        qn = self._layer_norm(queries)
        cn = self._layer_norm(context)
        q = self.to_q(qn).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.to_k(cn).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(cn).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        merged = attended.transpose(1, 2).contiguous().flatten(2)
        return queries + self.proj_out(merged)


class _T3Perceiver(nn.Module):
    def __init__(self, hidden_size: int = T3_HIDDEN_SIZE) -> None:
        super().__init__()
        self.pre_attention_query = nn.Parameter(torch.empty((1, PERCEIVER_QUERIES, hidden_size)))
        self.attn = _T3PerceiverAttention(hidden_size)

    def forward(self, context: Tensor, valid_context_len: Tensor | None = None) -> Tensor:
        queries = self.pre_attention_query.expand(context.shape[0], -1, -1)
        attn_mask: Tensor | None = None
        if valid_context_len is not None:
            c_cap = context.shape[1]
            k_valid = torch.arange(c_cap, device=context.device).view(1, 1, 1, c_cap) < valid_context_len.long().view(
                -1, 1, 1, 1
            )
            attn_mask = torch.where(
                k_valid,
                torch.zeros(1, device=context.device, dtype=context.dtype),
                torch.full((1,), torch.finfo(context.dtype).min, device=context.device, dtype=context.dtype),
            )
        attended = self.attn(queries, context, attn_mask=attn_mask)
        return self.attn(attended, attended, attn_mask=None)


class _T3Conditioning(nn.Module):
    def __init__(self, hidden_size: int = T3_HIDDEN_SIZE, speaker_embed_size: int = 256) -> None:
        super().__init__()
        self.spkr_enc: nn.Module = nn.Linear(speaker_embed_size, hidden_size)
        self.emotion_adv_fc = nn.Linear(1, hidden_size, bias=False)
        self.perceiver = _T3Perceiver(hidden_size)


class _T3Positions(nn.Module):
    def __init__(self, length: int, hidden_size: int = T3_HIDDEN_SIZE) -> None:
        super().__init__()
        self.emb = nn.Embedding(length, hidden_size)


class _LlamaAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj: nn.Module = nn.Linear(T3_HIDDEN_SIZE, T3_HIDDEN_SIZE, bias=False)
        self.k_proj: nn.Module = nn.Linear(T3_HIDDEN_SIZE, T3_HIDDEN_SIZE, bias=False)
        self.v_proj: nn.Module = nn.Linear(T3_HIDDEN_SIZE, T3_HIDDEN_SIZE, bias=False)
        self.o_proj: nn.Module = nn.Linear(T3_HIDDEN_SIZE, T3_HIDDEN_SIZE, bias=False)


class _LlamaMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj: nn.Module = nn.Linear(T3_HIDDEN_SIZE, T3_INTERMEDIATE_SIZE, bias=False)
        self.up_proj: nn.Module = nn.Linear(T3_HIDDEN_SIZE, T3_INTERMEDIATE_SIZE, bias=False)
        self.down_proj: nn.Module = nn.Linear(T3_INTERMEDIATE_SIZE, T3_HIDDEN_SIZE, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _LlamaDecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_layernorm = _LlamaRMSNorm()
        self.self_attn = _LlamaAttention()
        self.post_attention_layernorm = _LlamaRMSNorm()
        self.mlp = _LlamaMLP()

    def forward_prefill(
        self,
        x: Tensor,
        cos_seq: Tensor,
        sin_seq: Tensor,
        attn_bias: Tensor,
        kv_k_layer: Tensor,
        kv_v_layer: Tensor,
        write_mask: Tensor,
    ) -> Tensor:
        bsz, seq_len, _ = x.shape
        h = self.input_layernorm(x)
        q = self.self_attn.q_proj(h).view(bsz, seq_len, T3_NUM_HEADS, T3_HEAD_DIM).transpose(1, 2)
        k = self.self_attn.k_proj(h).view(bsz, seq_len, T3_NUM_HEADS, T3_HEAD_DIM).transpose(1, 2)
        v = self.self_attn.v_proj(h).view(bsz, seq_len, T3_NUM_HEADS, T3_HEAD_DIM).transpose(1, 2)
        q = _apply_half_split_rope(q, cos_seq, sin_seq)
        k = _apply_half_split_rope(k, cos_seq, sin_seq)
        wm = write_mask.view(1, 1, 1, 1)
        kv_k_layer[:, :, :seq_len, :].copy_(torch.where(wm, k, kv_k_layer[:, :, :seq_len, :]))
        kv_v_layer[:, :, :seq_len, :].copy_(torch.where(wm, v, kv_v_layer[:, :, :seq_len, :]))
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, T3_HIDDEN_SIZE)
        x = x + self.self_attn.o_proj(attn_out)
        return x + self.mlp(self.post_attention_layernorm(x))

    def forward_decode(
        self,
        x: Tensor,
        cos_step: Tensor,
        sin_step: Tensor,
        scatter_idx: Tensor,
        attn_bias: Tensor,
        kv_k_layer: Tensor,
        kv_v_layer: Tensor,
        write_mask: Tensor,
    ) -> Tensor:
        bsz = x.shape[0]
        h = self.input_layernorm(x)
        q = self.self_attn.q_proj(h).view(bsz, 1, T3_NUM_HEADS, T3_HEAD_DIM).transpose(1, 2)
        k = self.self_attn.k_proj(h).view(bsz, 1, T3_NUM_HEADS, T3_HEAD_DIM).transpose(1, 2)
        v = self.self_attn.v_proj(h).view(bsz, 1, T3_NUM_HEADS, T3_HEAD_DIM).transpose(1, 2)
        q = _apply_half_split_rope(q, cos_step, sin_step)
        k = _apply_half_split_rope(k, cos_step, sin_step)
        wm = write_mask.view(1, 1, 1, 1)
        old_k = kv_k_layer.gather(2, scatter_idx)
        old_v = kv_v_layer.gather(2, scatter_idx)
        kv_k_layer.scatter_(2, scatter_idx, torch.where(wm, k, old_k))
        kv_v_layer.scatter_(2, scatter_idx, torch.where(wm, v, old_v))
        attn_out = F.scaled_dot_product_attention(q, kv_k_layer, kv_v_layer, attn_mask=attn_bias)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 1, T3_HIDDEN_SIZE)
        x = x + self.self_attn.o_proj(attn_out)
        return x + self.mlp(self.post_attention_layernorm(x))


class _LlamaBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_LlamaDecoderLayer() for _ in range(T3_NUM_LAYERS)])
        self.norm = _LlamaRMSNorm()


class ChatterboxT3(nn.Module):
    """Paired batch-2 `[cond, uncond]` Chatterbox Original `T3` speech-token generator."""

    UNUSED_CHECKPOINT_KEYS = frozenset({"text_head.weight", "tfmr.embed_tokens.weight"})

    def __init__(self) -> None:
        super().__init__()
        self.text_emb = nn.Embedding(TEXT_VOCAB_SIZE, T3_HIDDEN_SIZE)
        self.speech_emb = nn.Embedding(SPEECH_VOCAB_SIZE, T3_HIDDEN_SIZE)
        self.speech_head = nn.Linear(T3_HIDDEN_SIZE, SPEECH_VOCAB_SIZE, bias=False)
        self.text_pos_emb = _T3Positions(ORIGINAL_TEXT_POSITIONS, T3_HIDDEN_SIZE)
        self.speech_pos_emb = _T3Positions(ORIGINAL_SPEECH_POSITIONS, T3_HIDDEN_SIZE)
        self.cond_enc = _T3Conditioning(T3_HIDDEN_SIZE, 256)
        self.tfmr = _LlamaBackbone()

    @classmethod
    def from_safetensors_streaming(
        cls,
        t3_safetensors_path: str | Path,
        *,
        device: torch.device,
        quantization: str = "bf16",
        allocate: Callable[..., Tensor],
    ) -> tuple[ChatterboxT3, int]:
        """Stream `t3_cfg.safetensors` onto `device` in BF16 or `b12x` MXFP8 without duplicating copies."""
        with torch.device("meta"):
            model = cls()

        weights_bytes = 0
        submodules = dict(model.named_modules())
        with safe_open(str(t3_safetensors_path), framework="pt", device="cpu") as handle:
            all_keys = handle.keys()
            keys = [k for k in all_keys if k not in cls.UNUSED_CHECKPOINT_KEYS]
            key_set = set(keys)
            consumed: set[str] = set()

            for mod_name, submod in list(submodules.items()):
                if not isinstance(submod, nn.Linear):
                    continue
                w_key = f"{mod_name}.weight"
                b_key = f"{mod_name}.bias"
                if w_key not in key_set:
                    raise KeyError(f"missing T3 linear weight {w_key}")
                w_cpu = handle.get_tensor(w_key)
                b_cpu = handle.get_tensor(b_key) if b_key in key_set else None
                consumed.add(w_key)
                if b_key in key_set:
                    consumed.add(b_key)
                if quantization == "mxfp8" and is_mxfp8_eligible_linear(submod):
                    w_tmp = w_cpu.to(device=device, dtype=torch.bfloat16)
                    b_tmp = b_cpu.to(device=device, dtype=torch.bfloat16) if b_cpu is not None else None
                    mx_mod, nb = ChatterboxMxfp8Linear.from_bf16_weight(w_tmp, b_tmp, allocate=allocate)
                    del w_tmp, b_tmp
                    parent_path, _, attr = mod_name.rpartition(".")
                    setattr(submodules[parent_path], attr, mx_mod)
                    weights_bytes += nb
                else:
                    w_dst = allocate(w_cpu.shape, torch.bfloat16, device)
                    w_dst.copy_(w_cpu)
                    submod._parameters["weight"] = nn.Parameter(w_dst, requires_grad=False)
                    weights_bytes += w_dst.numel() * w_dst.element_size()
                    if b_cpu is not None:
                        b_dst = allocate(b_cpu.shape, torch.bfloat16, device)
                        b_dst.copy_(b_cpu)
                        submod._parameters["bias"] = nn.Parameter(b_dst, requires_grad=False)
                        weights_bytes += b_dst.numel() * b_dst.element_size()

            for key in keys:
                if key in consumed:
                    continue
                mod_path, _, param_name = key.rpartition(".")
                submod = submodules[mod_path]
                t_cpu = handle.get_tensor(key)
                dst = allocate(t_cpu.shape, torch.bfloat16, device)
                dst.copy_(t_cpu)
                submod._parameters[param_name] = nn.Parameter(dst, requires_grad=False)
                weights_bytes += dst.numel() * dst.element_size()
                consumed.add(key)

        for pname, param in model.named_parameters():
            if param.is_meta:
                raise RuntimeError(f"uninitialized T3 parameter: {pname}")
        model.eval().requires_grad_(False)
        return model, weights_bytes

    def project_voice_conditioning(
        self,
        speaker_emb: Tensor,
        cond_tokens: Tensor,
        cond_len: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Project `[1, 256]` speaker vector and `[1, <=150]` S3 tokens into `[1, 1, 1024]` and `[1, 32, 1024]`."""
        dtype = self.text_emb.weight.dtype
        spkr_proj = self.cond_enc.spkr_enc(speaker_emb.to(dtype)).unsqueeze(1)  # [1, 1, 1024]
        c_cap = cond_tokens.shape[1]
        if c_cap < MAX_COND_PROMPT_TOKENS:
            cond_tokens = F.pad(cond_tokens, (0, MAX_COND_PROMPT_TOKENS - c_cap))
            c_cap = MAX_COND_PROMPT_TOKENS
        pos_ids = torch.arange(c_cap, device=cond_tokens.device, dtype=torch.long)
        safe_codes = cond_tokens.clamp(0, SPEECH_VOCAB_SIZE - 1)
        ref_embeds = self.speech_emb(safe_codes) + self.speech_pos_emb.emb(pos_ids).unsqueeze(0)
        valid_len = cond_len.long().clamp(1, c_cap)
        perceiver_out = self.cond_enc.perceiver(ref_embeds, valid_context_len=valid_len)
        return spkr_proj, perceiver_out

    def prefill_paired(
        self,
        token_ids: Tensor,
        query_len: Tensor,
        spkr_proj: Tensor,
        perceiver_embs: Tensor,
        exaggeration: Tensor,
        cos: Tensor,
        sin: Tensor,
        kv_k: Tensor,
        kv_v: Tensor,
        *,
        active_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run paired `[cond, uncond]` prefill and return `(raw_logits_2, prompt_len)`."""
        device = token_ids.device
        dtype = self.text_emb.weight.dtype
        prefill_chunk = token_ids.shape[0]
        n_tok = query_len.long().view(-1).clamp(1, prefill_chunk)
        t_clamped = token_ids.long().clamp(0, TEXT_VOCAB_SIZE - 1)

        # Match `punc_norm`: append '.' (id=9) if the final text token is not a sentence ender.
        last_tok = t_clamped.index_select(0, n_tok - 1)
        has_ender = torch.zeros_like(last_tok, dtype=torch.bool)
        for ender_id in SENTENCE_ENDER_TOKEN_IDS:
            has_ender = has_ender | (last_tok == ender_id)
        append_period = (~has_ender).long()
        eff_text_body = n_tok + append_period  # in [1, prefill_chunk + 1]
        l_text = eff_text_body + 2  # includes [START] and [STOP], in [3, prefill_chunk + 3]

        text_cap = prefill_chunk + 3
        t_idx = torch.arange(text_cap, device=device, dtype=torch.long)
        body_pos = (t_idx - 1).clamp(0, prefill_chunk - 1)
        body_tok = t_clamped.index_select(0, body_pos)
        framed_ids = torch.where(
            t_idx == 0,
            torch.full_like(t_idx, START_TEXT_TOKEN),
            torch.where(
                t_idx <= n_tok,
                body_tok,
                torch.where(
                    (append_period > 0) & (t_idx == (n_tok + 1)),
                    torch.full_like(t_idx, PERIOD_TOKEN_ID),
                    torch.full_like(t_idx, STOP_TEXT_TOKEN),
                ),
            ),
        )
        text_pos = self.text_pos_emb.emb(t_idx)  # [text_cap, 1024]
        cond_text = self.text_emb(framed_ids) + text_pos
        uncond_text = text_pos
        paired_text = torch.stack([cond_text, uncond_text], dim=0)  # [2, text_cap, 1024]

        bos_single = self.speech_emb.weight[START_SPEECH_TOKEN] + self.speech_pos_emb.emb.weight[0]  # [1024]
        tail_cap = text_cap + 2
        tail_idx = torch.arange(tail_cap, device=device, dtype=torch.long)
        text_gather = tail_idx.clamp(max=text_cap - 1).view(1, tail_cap, 1).expand(2, tail_cap, T3_HIDDEN_SIZE)
        tail_from_text = paired_text.gather(1, text_gather)
        is_text = tail_idx.view(1, tail_cap, 1) < l_text.view(1, 1, 1)
        is_bos = (tail_idx.view(1, tail_cap, 1) == l_text.view(1, 1, 1)) | (
            tail_idx.view(1, tail_cap, 1) == (l_text + 1).view(1, 1, 1)
        )
        tail_embeds = torch.where(
            is_text,
            tail_from_text,
            torch.where(is_bos, bos_single.view(1, 1, T3_HIDDEN_SIZE), torch.zeros_like(tail_from_text)),
        )

        emo_vec = self.cond_enc.emotion_adv_fc(exaggeration.view(1, 1, 1).to(dtype))  # [1, 1, 1024]
        prefix = torch.cat([spkr_proj.to(dtype), perceiver_embs.to(dtype), emo_vec], dim=1).expand(2, -1, -1)
        x = torch.cat([prefix, tail_embeds], dim=1)  # [2, 34 + prefill_chunk + 5, 1024]
        seq_cap = x.shape[1]
        prompt_len = (34 + l_text + 2).clamp(max=seq_cap)  # [1]

        q_pos = torch.arange(seq_cap, device=device).view(1, 1, seq_cap, 1)
        k_pos = torch.arange(seq_cap, device=device).view(1, 1, 1, seq_cap)
        valid_causal = (k_pos <= q_pos) & (k_pos < prompt_len.view(1, 1, 1, 1))
        attn_bias = torch.where(
            valid_causal,
            torch.zeros(1, device=device, dtype=dtype),
            torch.full((1,), torch.finfo(dtype).min, device=device, dtype=dtype),
        )
        cos_seq = cos[:, :, :seq_cap, :]
        sin_seq = sin[:, :, :seq_cap, :]
        for layer_idx, layer in enumerate(self.tfmr.layers):
            x = layer.forward_prefill(
                x, cos_seq, sin_seq, attn_bias, kv_k[layer_idx], kv_v[layer_idx], active_mask
            )
        x = self.tfmr.norm(x)
        last_hidden = x.index_select(1, (prompt_len - 1).view(1))[:, 0, :]  # [2, 1024]
        return self.speech_head(last_hidden).float(), prompt_len

    def decode_step_paired(
        self,
        speech_token: Tensor,
        speech_pos: Tensor,
        t3_pos: Tensor,
        cos: Tensor,
        sin: Tensor,
        kv_k: Tensor,
        kv_v: Tensor,
        *,
        active_mask: Tensor,
    ) -> Tensor:
        """Run one paired `[cond, uncond]` decode step and return raw speech logits `[2, 8194]`."""
        device = speech_token.device
        dtype = self.text_emb.weight.dtype
        max_ctx = kv_k.shape[3]
        safe_tok = speech_token.long().view(1).clamp(0, SPEECH_VOCAB_SIZE - 1)
        safe_spos = speech_pos.long().view(1).clamp(0, ORIGINAL_SPEECH_POSITIONS - 1)
        safe_tpos = t3_pos.long().view(1).clamp(0, max_ctx - 1)

        tok_emb = (self.speech_emb(safe_tok) + self.speech_pos_emb.emb(safe_spos)).view(1, 1, T3_HIDDEN_SIZE)
        x = tok_emb.expand(2, 1, T3_HIDDEN_SIZE).contiguous()

        cos_step = cos.index_select(2, safe_tpos)
        sin_step = sin.index_select(2, safe_tpos)
        scatter_idx = safe_tpos.view(1, 1, 1, 1).expand(2, T3_NUM_HEADS, 1, T3_HEAD_DIM)
        k_idx = torch.arange(max_ctx, device=device, dtype=torch.long).view(1, 1, 1, max_ctx)
        attn_bias = torch.where(
            k_idx <= safe_tpos.view(1, 1, 1, 1),
            torch.zeros(1, device=device, dtype=dtype),
            torch.full((1,), torch.finfo(dtype).min, device=device, dtype=dtype),
        )
        for layer_idx, layer in enumerate(self.tfmr.layers):
            x = layer.forward_decode(
                x, cos_step, sin_step, scatter_idx, attn_bias, kv_k[layer_idx], kv_v[layer_idx], active_mask
            )
        h = self.tfmr.norm(x)[:, 0, :]  # [2, 1024]
        return self.speech_head(h).float()

    @staticmethod
    def apply_cfg_and_mask(raw_logits_2: Tensor, cfg_weight: Tensor) -> Tensor:
        """Combine `[cond, uncond]` logits with `cfg_weight` and mask reserved control tokens."""
        cond = raw_logits_2[0:1]
        uncond = raw_logits_2[1:2]
        w = cfg_weight.float().view(1, 1)
        guided = cond + w * (cond - uncond)
        guided[:, START_SPEECH_TOKEN] = -torch.inf
        guided[:, STOP_SPEECH_TOKEN + 1 :] = -torch.inf
        return guided
