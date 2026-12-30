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
    ) -> Tensor:
        """Run static-length [1, L_max, H] prefill masked to `valid_len` and return last valid hidden [1, 1, H]."""
        _, seqlen, hidden = x.shape
        n_heads = self.cfg.num_attention_heads
        n_kv = self.cfg.num_key_value_heads
        head_dim = self.cfg.head_dim
        c = cos[:seqlen].view(1, 1, seqlen, head_dim)
        s = sin[:seqlen].view(1, 1, seqlen, head_dim)
        idx = torch.arange(seqlen, device=x.device)
        valid_q = idx < valid_len.view(-1, 1)  # [1, L]
        causal = idx.view(seqlen, 1) >= idx.view(1, seqlen)
        mask = causal.unsqueeze(0).unsqueeze(0) & valid_q.view(1, 1, 1, seqlen)

        for i, layer in enumerate(self.layers):
            xn = layer.input_layernorm(x)
            q = layer.self_attn.q_proj(xn).view(1, seqlen, n_heads, head_dim).transpose(1, 2)
            k = layer.self_attn.k_proj(xn).view(1, seqlen, n_kv, head_dim).transpose(1, 2)
            v = layer.self_attn.v_proj(xn).view(1, seqlen, n_kv, head_dim).transpose(1, 2)
            q, k = apply_llama_rope(q, k, c, s)
            k_mask = valid_q.view(1, 1, seqlen, 1).to(k.dtype)
            kv_k[i, 0, :, :seqlen, :].copy_((k * k_mask)[0])
            kv_v[i, 0, :, :seqlen, :].copy_((v * k_mask)[0])
            if n_kv != n_heads:
                rep = n_heads // n_kv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, seqlen, hidden)
            x = x + layer.self_attn.o_proj(attn_out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))

        last_idx = (valid_len - 1).clamp(0, seqlen - 1).view(1, 1, 1).expand(1, 1, hidden)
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
    ) -> Tensor:
        """Run one [1, 1, H] decode step at position `pos` ([1] int64) and return normalized [1, 1, H]."""
        n_heads = self.cfg.num_attention_heads
        n_kv = self.cfg.num_key_value_heads
        head_dim = self.cfg.head_dim
        max_ctx = kv_k.shape[3]
        pos_clamped = pos.clamp(0, max_ctx - 1)
        c_step = cos.index_select(0, pos_clamped).view(1, 1, 1, head_dim)
        s_step = sin.index_select(0, pos_clamped).view(1, 1, 1, head_dim)
        valid_mask = (torch.arange(max_ctx, device=x.device) <= pos_clamped).view(1, 1, 1, max_ctx)
        scale = head_dim ** (-0.5)

        for i, layer in enumerate(self.layers):
            xn = layer.input_layernorm(x)
            q = layer.self_attn.q_proj(xn).view(1, 1, n_heads, head_dim).transpose(1, 2)
            k = layer.self_attn.k_proj(xn).view(1, 1, n_kv, head_dim).transpose(1, 2)
            v = layer.self_attn.v_proj(xn).view(1, 1, n_kv, head_dim).transpose(1, 2)
            q, k = apply_llama_rope(q, k, c_step, s_step)
            kv_k[i, 0].index_copy_(1, pos_clamped, k[0])
            kv_v[i, 0].index_copy_(1, pos_clamped, v[0])
            k_all = kv_k[i]
            v_all = kv_v[i]
            if n_kv != n_heads:
                rep = n_heads // n_kv
                k_all = k_all.repeat_interleave(rep, dim=1)
                v_all = v_all.repeat_interleave(rep, dim=1)
            scores = (torch.matmul(q, k_all.transpose(-2, -1)).float() * scale).masked_fill(~valid_mask, -1e9)
            probs = torch.softmax(scores, dim=-1).to(v_all.dtype)
            attn_out = torch.matmul(probs, v_all).transpose(1, 2).contiguous().view(1, 1, n_heads * head_dim)
            x = x + layer.self_attn.o_proj(attn_out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.norm(x)
