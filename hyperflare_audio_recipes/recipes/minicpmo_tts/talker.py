# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe 20-layer Llama talker (``MiniCPMTTS``) for MiniCPM-o 5.5 speech synthesis."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn


@dataclass(frozen=True)
class MiniCPMTtsConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    max_position_embeddings: int
    num_audio_tokens: int
    num_text_tokens: int
    audio_bos_token_id: int
    text_eos_token_id: int
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    input_vocab_size: int = 248168

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def codec_eos_token_id(self) -> int:
        return self.num_audio_tokens - 1  # 6561

    @classmethod
    def from_checkpoint(cls, snapshot: str | Path) -> MiniCPMTtsConfig:
        snap = Path(snapshot)
        raw = json.loads((snap / "config.json").read_text())
        tts = raw.get("tts_config")
        if not isinstance(tts, dict) or tts.get("model_type") != "minicpmtts":
            raise ValueError(f"checkpoint {snap} does not contain a MiniCPMTTS tts_config")
        text_cfg = raw.get("text_config", raw)
        return cls(
            hidden_size=int(tts["hidden_size"]),
            intermediate_size=int(tts["intermediate_size"]),
            num_attention_heads=int(tts["num_attention_heads"]),
            num_key_value_heads=int(tts["num_key_value_heads"]),
            num_hidden_layers=int(tts["num_hidden_layers"]),
            max_position_embeddings=int(tts["max_position_embeddings"]),
            num_audio_tokens=int(tts["num_audio_tokens"]),
            num_text_tokens=int(tts["num_text_tokens"]),
            audio_bos_token_id=int(tts["audio_bos_token_id"]),
            text_eos_token_id=int(tts["text_eos_token_id"]),
            rope_theta=float(tts.get("rope_theta", 10000.0)),
            rms_norm_eps=float(tts.get("rms_norm_eps", 1e-6)),
            input_vocab_size=int(text_cfg.get("vocab_size", 248168)),
        )


def build_llama_rope_cache(
    max_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_llama_rope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    return (q * cos + _rotate_half(q) * sin), (k * cos + _rotate_half(k) * sin)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class _LlamaAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)


class _LlamaMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _LlamaLayer(nn.Module):
    def __init__(self, cfg: MiniCPMTtsConfig) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = _LlamaAttention(
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )
        self.post_attention_layernorm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = _LlamaMLP(cfg.hidden_size, cfg.intermediate_size)


class MiniCPMTtsTalker(nn.Module):
    """20-layer 768-dim Llama talker predicting 25 Hz S3 speech tokens (`0..6560`, EOS `6561`).

    Drops unused checkpoint tensors (`tts.model.embed_tokens`, `tts.projector_spk*`,
    `tts.projector_semantic*`) and folds `tts.head_code.0` weight normalization into a single
    contiguous matrix at load time.
    """

    def __init__(self, cfg: MiniCPMTtsConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb_text = nn.Embedding(cfg.num_text_tokens, cfg.hidden_size)
        self.emb_code = nn.Embedding(cfg.num_audio_tokens, cfg.hidden_size)
        self.layers = nn.ModuleList([_LlamaLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.head_code = nn.Linear(cfg.hidden_size, cfg.num_audio_tokens, bias=False)

    def load_weights(self, snapshot: str | Path) -> None:
        snap = Path(snapshot)
        index_path = snap / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text())["weight_map"]
            shard_to_keys: dict[str, list[str]] = {}
            for k, shard in weight_map.items():
                if k.startswith("tts."):
                    shard_to_keys.setdefault(shard, []).append(k)
        else:
            shard_to_keys = {"model.safetensors": []}

        raw: dict[str, Tensor] = {}
        for shard, keys in sorted(shard_to_keys.items()):
            with safe_open(str(snap / shard), framework="pt", device="cpu") as f:
                iter_keys = keys if keys else [k for k in f.keys() if k.startswith("tts.")]  # noqa: SIM118
                for k in iter_keys:
                    if k.startswith(("tts.model.embed_tokens.", "tts.projector_")):
                        continue
                    raw[k] = f.get_tensor(k)

        g = raw.pop("tts.head_code.0.parametrizations.weight.original0").float()
        v = raw.pop("tts.head_code.0.parametrizations.weight.original1").float()
        head_w = (g * F.normalize(v, p=2, dim=1)).to(torch.bfloat16)

        sd: dict[str, Tensor] = {
            "emb_text.weight": raw.pop("tts.emb_text.weight"),
            "emb_code.weight": raw.pop("tts.emb_code.0.weight"),
            "norm.weight": raw.pop("tts.model.norm.weight"),
            "head_code.weight": head_w,
        }
        for k, tensor in raw.items():
            if k.startswith("tts.model.layers."):
                sd[k[len("tts.model.") :]] = tensor
        missing, unexpected = self.load_state_dict(sd, strict=True)
        assert not missing and not unexpected

    def prefill_static(
        self,
        x: Tensor,
        valid_len: Tensor,
        cos: Tensor,
        sin: Tensor,
        kv_k: Tensor,
        kv_v: Tensor,
        *,
        slot: Tensor | None = None,
        pos_offset: Tensor | None = None,
        active: Tensor | None = None,
    ) -> Tensor:
        """Run static-length `[1, L_max, H]` causal prefill for `slot` and return normalized `[1, 1, H]`."""
        _, seqlen, hidden = x.shape
        n_heads = self.cfg.num_attention_heads
        n_kv = self.cfg.num_key_value_heads
        head_dim = self.cfg.head_dim
        max_ctx = kv_k.shape[3]
        s_idx = torch.zeros((1,), device=x.device, dtype=torch.int64) if slot is None else slot.view(1).long()
        act = torch.ones((1,), device=x.device, dtype=torch.bool) if active is None else active.view(1).bool()
        base_pos = (
            torch.zeros((1,), device=x.device, dtype=torch.int64)
            if pos_offset is None
            else pos_offset.view(1).long()
        )
        safe_len = valid_len.view(1).long().clamp(1, seqlen)

        q_idx = torch.arange(seqlen, device=x.device, dtype=torch.int64)
        q_pos = (base_pos + q_idx).clamp(0, max_ctx - 1)
        c = cos.index_select(0, q_pos).view(1, 1, seqlen, head_dim)
        s = sin.index_select(0, q_pos).view(1, 1, seqlen, head_dim)
        valid_q = q_idx < safe_len  # [seqlen]

        kv_idx = torch.arange(max_ctx, device=x.device, dtype=torch.int64)
        src_q = (kv_idx - base_pos).clamp(0, seqlen - 1)
        in_write = (kv_idx >= base_pos) & (kv_idx < (base_pos + safe_len))
        keep_prefix = kv_idx < base_pos

        if pos_offset is None:
            causal = q_idx.view(seqlen, 1) >= q_idx.view(1, seqlen)
            mask = causal.unsqueeze(0).unsqueeze(0) & valid_q.view(1, 1, 1, seqlen)
        else:
            max_valid_pos = (base_pos + safe_len - 1).clamp(0, max_ctx - 1)
            causal_kv = (kv_idx.unsqueeze(0) <= q_pos.unsqueeze(1)) & (
                kv_idx.unsqueeze(0) <= max_valid_pos.unsqueeze(1)
            )
            fallback_row = kv_idx.unsqueeze(0) == 0
            mask = torch.where(valid_q.unsqueeze(1), causal_kv, fallback_row).view(1, 1, seqlen, max_ctx)

        for i, layer in enumerate(self.layers):
            xn = layer.input_layernorm(x)
            q = layer.self_attn.q_proj(xn).view(1, seqlen, n_heads, head_dim).transpose(1, 2)
            k = layer.self_attn.k_proj(xn).view(1, seqlen, n_kv, head_dim).transpose(1, 2)
            v = layer.self_attn.v_proj(xn).view(1, seqlen, n_kv, head_dim).transpose(1, 2)
            q, k = apply_llama_rope(q, k, c, s)

            cur_k = kv_k[i].index_select(0, s_idx)[0]
            cur_v = kv_v[i].index_select(0, s_idx)[0]
            k_gathered = k[0].index_select(1, src_q)
            v_gathered = v[0].index_select(1, src_q)
            cand_k = torch.where(
                in_write.view(1, max_ctx, 1),
                k_gathered,
                torch.where(keep_prefix.view(1, max_ctx, 1), cur_k, torch.zeros_like(cur_k)),
            )
            cand_v = torch.where(
                in_write.view(1, max_ctx, 1),
                v_gathered,
                torch.where(keep_prefix.view(1, max_ctx, 1), cur_v, torch.zeros_like(cur_v)),
            )
            next_k = torch.where(act.view(1, 1, 1), cand_k, cur_k)
            next_v = torch.where(act.view(1, 1, 1), cand_v, cur_v)
            kv_k[i].index_copy_(0, s_idx, next_k.unsqueeze(0))
            kv_v[i].index_copy_(0, s_idx, next_v.unsqueeze(0))

            if pos_offset is None:
                k_mask = valid_q.view(1, 1, seqlen, 1).to(k.dtype)
                k_attn = k * k_mask
                v_attn = v * k_mask
            else:
                k_attn = cand_k.unsqueeze(0)
                v_attn = cand_v.unsqueeze(0)

            if n_kv != n_heads:
                rep = n_heads // n_kv
                k_attn = k_attn.repeat_interleave(rep, dim=1)
                v_attn = v_attn.repeat_interleave(rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=mask)
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, seqlen, hidden)
            x = x + layer.self_attn.o_proj(attn_out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))

        last_idx = (safe_len - 1).clamp(0, seqlen - 1).view(1, 1, 1).expand(1, 1, hidden)
        h_last = self.norm(x.gather(1, last_idx))
        return h_last

    def decode_step(
        self,
        x: Tensor,
        pos: Tensor,
        cos: Tensor,
        sin: Tensor,
        kv_k: Tensor,
        kv_v: Tensor,
        *,
        slots: Tensor | None = None,
        slot_active: Tensor | None = None,
        slot_row_idx: Tensor | None = None,
        active: Tensor | None = None,
    ) -> Tensor:
        """Run one batched `[B, 1, H]` decode step across `B` rows against per-slot `kv_k` and `kv_v`."""
        bsz = x.shape[0]
        n_heads = self.cfg.num_attention_heads
        n_kv = self.cfg.num_key_value_heads
        head_dim = self.cfg.head_dim
        rec_slots = kv_k.shape[1]
        max_ctx = kv_k.shape[3]

        if slots is None:
            s_ids = torch.arange(bsz, device=x.device, dtype=torch.int64).clamp(max=rec_slots - 1)
        else:
            s_ids = slots.view(bsz).long().clamp(0, rec_slots - 1)

        if pos.numel() == bsz:
            pos_b = pos.view(bsz).long().clamp(0, max_ctx - 1)
        else:
            pos_b = pos.index_select(0, s_ids).long().clamp(0, max_ctx - 1)

        eff_act = torch.ones((bsz,), device=x.device, dtype=torch.bool) if active is None else active.view(bsz).bool()
        slot_ids_all = torch.arange(rec_slots, device=x.device, dtype=torch.int64)
        match_bs = eff_act.unsqueeze(1) & (s_ids.unsqueeze(1) == slot_ids_all.unsqueeze(0))
        eff_slot_active = (
            match_bs.any(dim=0)
            if slot_active is None
            else (slot_active.view(rec_slots).bool() & match_bs.any(dim=0))
        )
        eff_slot_row_idx = (
            match_bs.to(torch.int64).argmax(dim=0)
            if slot_row_idx is None
            else slot_row_idx.view(rec_slots).long()
        )
        slot_pos = pos_b.index_select(0, eff_slot_row_idx)
        sp_idx = slot_pos.view(rec_slots, 1, 1, 1).expand(rec_slots, n_kv, 1, head_dim)
        m4 = eff_slot_active.view(rec_slots, 1, 1, 1)

        c_step = cos.index_select(0, pos_b).view(bsz, 1, 1, head_dim)
        s_step = sin.index_select(0, pos_b).view(bsz, 1, 1, head_dim)
        valid_mask = (torch.arange(max_ctx, device=x.device).unsqueeze(0) <= pos_b.unsqueeze(1)).view(
            bsz, 1, 1, max_ctx
        )
        scale = head_dim ** (-0.5)

        for i, layer in enumerate(self.layers):
            xn = layer.input_layernorm(x)
            q = layer.self_attn.q_proj(xn).view(bsz, 1, n_heads, head_dim).transpose(1, 2)
            k = layer.self_attn.k_proj(xn).view(bsz, 1, n_kv, head_dim).transpose(1, 2)
            v = layer.self_attn.v_proj(xn).view(bsz, 1, n_kv, head_dim).transpose(1, 2)
            q, k = apply_llama_rope(q, k, c_step, s_step)

            k_for_slot = k.index_select(0, eff_slot_row_idx)
            v_for_slot = v.index_select(0, eff_slot_row_idx)
            old_k = kv_k[i].gather(2, sp_idx)
            old_v = kv_v[i].gather(2, sp_idx)
            kv_k[i].scatter_(2, sp_idx, torch.where(m4, k_for_slot, old_k))
            kv_v[i].scatter_(2, sp_idx, torch.where(m4, v_for_slot, old_v))

            k_all = kv_k[i].index_select(0, s_ids)
            v_all = kv_v[i].index_select(0, s_ids)
            if n_kv != n_heads:
                rep = n_heads // n_kv
                k_all = k_all.repeat_interleave(rep, dim=1)
                v_all = v_all.repeat_interleave(rep, dim=1)
            scores = (torch.matmul(q, k_all.transpose(-2, -1)).float() * scale).masked_fill(~valid_mask, -1e9)
            probs = torch.softmax(scores, dim=-1).to(v_all.dtype)
            attn_out = torch.matmul(probs, v_all).transpose(1, 2).contiguous().view(bsz, 1, n_heads * head_dim)
            x = x + layer.self_attn.o_proj(attn_out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.norm(x)
