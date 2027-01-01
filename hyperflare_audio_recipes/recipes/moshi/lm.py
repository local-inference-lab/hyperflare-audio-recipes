# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch CUDA-graph-capturable Moshi Temporal + Depth Transformer LM.

Executes the 32-layer 4,096-dim causal RoPE Temporal Transformer (in checkpoint
BF16 or online `b12x` blockscaled MXFP8) and the 8-step unrolled 6-layer
1,024-dim intra-frame DepFormer with zero Python control flow or host-device
synchronization, preserving inactive batch rows (`active_mask`) and deterministic
request-seeded audio codebook sampling.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .mimi import apply_interleaved_rope
from .recipe import (
    ACTIVE_AUDIO_CODEBOOKS,
    AUDIO_CARDINALITY,
    DELAYS,
    MAX_CONTEXT_FRAMES,
    TEXT_VOCAB_SIZE,
    TOTAL_AUDIO_STREAMS,
)


class RMSNormF32(nn.Module):
    """FP32 variance RMSNorm (`eps = 1e-8`, matching Moshi `rms_norm_f32`)."""

    def __init__(self, dim: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones((1, 1, dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = self.eps + xf.pow(2).mean(dim=-1, keepdim=True)
        return (xf * (self.alpha.float() * torch.rsqrt(var))).to(x.dtype)


class ZeroSafeEmbedding(nn.Module):
    """Embedding table returning exact zeros when input token equals `zero_idx` (`-1`)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, zero_idx: int = -1) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim)))
        self.zero_idx = zero_idx

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        is_zero = (tokens == self.zero_idx).unsqueeze(-1)
        clamped = tokens.clamp(0, self.weight.shape[0] - 1)
        out = F.embedding(clamped, self.weight)
        return torch.where(is_zero, torch.zeros_like(out), out)


class MoshiMxfp8Linear(nn.Module):
    """Blockscaled `b12x` MXFP8 linear projection storing `values` and `scale_mma` as module buffers."""

    def __init__(
        self,
        values: torch.Tensor,
        scale_mma: torch.Tensor,
        in_features: int,
        padded_in_features: int,
        out_features: int,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.padded_in_features = padded_in_features
        self.out_features = out_features
        self.register_buffer("values", values)
        self.register_buffer("scale_mma", scale_mma)
        self._packed_cache: Any = None
        self._packed_ptrs: tuple[int, int] | None = None

    def _packed(self) -> Any:
        ptrs = (self.values.data_ptr(), self.scale_mma.data_ptr())
        if self._packed_cache is None or self._packed_ptrs != ptrs:
            from b12x.gemm.blockscaled import MXFP8LinearWeight
            from b12x.quantization.mxfp8 import MXFP8Rows

            self._packed_cache = MXFP8LinearWeight(
                MXFP8Rows(values=self.values, scale_rows=None, scale_mma=self.scale_mma),
                self.in_features,
                self.padded_in_features,
                self.out_features,
            )
            self._packed_ptrs = ptrs
        return self._packed_cache

    @classmethod
    def from_bf16_weight(
        cls,
        weight_bf16_cuda: torch.Tensor,
        *,
        allocate: Callable[..., torch.Tensor] | None = None,
    ) -> tuple[MoshiMxfp8Linear, int]:
        """Quantize a 2D BF16 CUDA projection online into MXFP8 buffers."""
        from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

        if weight_bf16_cuda.ndim != 2 or weight_bf16_cuda.dtype != torch.bfloat16:
            raise ValueError("MXFP8 conversion expects a 2D BF16 tensor")
        rows, cols = weight_bf16_cuda.shape
        padded = ((cols + 127) // 128) * 128
        src = weight_bf16_cuda if cols == padded else F.pad(weight_bf16_cuda, (0, padded - cols))
        mx_rows = quantize_mxfp8_rows_torch(src, retain_scale_rows=False, allocate=allocate)
        nbytes = (
            mx_rows.values.numel() * mx_rows.values.element_size()
            + mx_rows.scale_mma.numel() * mx_rows.scale_mma.element_size()
        )
        mod = cls(
            values=mx_rows.values,
            scale_mma=mx_rows.scale_mma,
            in_features=cols,
            padded_in_features=padded,
            out_features=rows,
        )
        return mod, nbytes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from b12x.gemm import mxfp8_linear

        orig_prefix = x.shape[:-1]
        y = mxfp8_linear.mm(x.reshape(-1, self.in_features), self._packed())
        return y.reshape(*orig_prefix, self.out_features)


class MoshiSwiGLU(nn.Module):
    """Moshi 2-way split SwiGLU FFN (`view(B, T, 2, hidden) -> silu(x0) * x1 -> linear_out`)."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.hidden = hidden
        self.linear_in: nn.Module = nn.Linear(dim, 2 * hidden, bias=False)
        self.linear_out: nn.Module = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = self.linear_in(x)
        bsz, seq_len, _ = proj.shape
        pair = proj.view(bsz, seq_len, 2, self.hidden)
        gated = F.silu(pair[:, :, 0]) * pair[:, :, 1]
        return self.linear_out(gated)


def _resolve_slot_mapping(
    slots: torch.Tensor | None,
    active_mask: torch.Tensor,
    num_slots: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map `[B]` batch rows onto `[S]` physical state slots without duplicate-slot clobbering."""
    bsz = active_mask.shape[0]
    device = active_mask.device
    if slots is None:
        if bsz != num_slots:
            raise ValueError(f"slots is required when batch size {bsz} != state capacity {num_slots}")
        s_ids = torch.arange(num_slots, device=device, dtype=torch.int64)
        return s_ids, active_mask, s_ids
    s_ids = slots.to(torch.int64).clamp(0, num_slots - 1)
    slot_arange = torch.arange(num_slots, device=device, dtype=torch.int64)
    match_bs = active_mask.unsqueeze(1) & (s_ids.unsqueeze(1) == slot_arange.unsqueeze(0))
    slot_active = match_bs.to(torch.int64).sum(dim=0) == 1
    slot_row_idx = match_bs.to(torch.int64).argmax(dim=0)
    return s_ids, slot_active, slot_row_idx


class MoshiTemporalLayer(nn.Module):
    """Single 4,096-dim causal RoPE Temporal Transformer layer with ring KV cache."""

    def __init__(
        self,
        dim: int = 4_096,
        num_heads: int = 32,
        ffn_hidden: int = 11_264,
        context: int = 3_000,
        max_period: float = 10_000.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.context = context
        self.max_period = max_period

        self.norm1 = RMSNormF32(dim)
        self.in_proj: nn.Module = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj: nn.Module = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNormF32(dim)
        self.gating = MoshiSwiGLU(dim, ffn_hidden)

    def forward_stream(
        self,
        x: torch.Tensor,
        kv_cache: torch.Tensor,
        end_offset: torch.Tensor,
        active_mask: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
        slot_active: torch.Tensor | None = None,
        slot_row_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        capacity = kv_cache.shape[3]
        h = self.norm1(x)
        qkv = self.in_proj(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q, k = apply_interleaved_rope(q, k, end_offset, max_period=self.max_period)

        t_idx = torch.arange(seq_len, device=x.device, dtype=torch.int64).view(1, seq_len)
        write_slots = (end_offset.view(bsz, 1) + t_idx) % capacity
        if slots is None:
            scatter_idx = write_slots.view(bsz, 1, seq_len, 1).expand(bsz, self.num_heads, seq_len, self.head_dim)
            mask_kv = active_mask.view(bsz, 1, 1, 1)
            old_k = kv_cache[0].gather(2, scatter_idx)
            old_v = kv_cache[1].gather(2, scatter_idx)
            kv_cache[0].scatter_(2, scatter_idx, torch.where(mask_kv, k, old_k))
            kv_cache[1].scatter_(2, scatter_idx, torch.where(mask_kv, v, old_v))
            k_attn = kv_cache[0]
            v_attn = kv_cache[1]
        else:
            assert slot_active is not None and slot_row_idx is not None
            num_slots = kv_cache.shape[1]
            ws_slot = write_slots.index_select(0, slot_row_idx)
            scatter_idx = ws_slot.view(num_slots, 1, seq_len, 1).expand(
                num_slots, self.num_heads, seq_len, self.head_dim
            )
            k_slot = k.index_select(0, slot_row_idx)
            v_slot = v.index_select(0, slot_row_idx)
            mask_kv = slot_active.view(num_slots, 1, 1, 1)
            old_k = kv_cache[0].gather(2, scatter_idx)
            old_v = kv_cache[1].gather(2, scatter_idx)
            kv_cache[0].scatter_(2, scatter_idx, torch.where(mask_kv, k_slot, old_k))
            kv_cache[1].scatter_(2, scatter_idx, torch.where(mask_kv, v_slot, old_v))
            k_attn = kv_cache[0].index_select(0, slots)
            v_attn = kv_cache[1].index_select(0, slots)

        new_end = end_offset + seq_len
        cap_idx = torch.arange(capacity, device=x.device, dtype=torch.int64).view(1, capacity)
        last_offset = new_end.view(bsz, 1) - 1
        end_index = last_offset % capacity
        delta_ring = cap_idx - end_index
        pos_k = torch.where(delta_ring <= 0, last_offset + delta_ring, last_offset + delta_ring - capacity)
        pos_k = torch.where(cap_idx >= new_end.view(bsz, 1), torch.full_like(pos_k, -1), pos_k)

        pos_q = end_offset.view(bsz, 1, 1) + t_idx.view(1, seq_len, 1)
        diff = pos_q - pos_k.unsqueeze(1)
        attn_mask = (pos_k.unsqueeze(1) >= 0) & (diff >= 0) & (diff < self.context)
        attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask.unsqueeze(1))
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.dim)
        x = x + self.out_proj(attn_out)
        return x + self.gating(self.norm2(x))


class MoshiDepFormerLayer(nn.Module):
    """Single 1,024-dim intra-frame DepFormer layer with per-step weights (`dep_q = 8`, no RoPE)."""

    def __init__(
        self,
        dim: int = 1_024,
        num_heads: int = 16,
        ffn_hidden: int = 2_816,
        dep_q: int = ACTIVE_AUDIO_CODEBOOKS,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dep_q = dep_q

        self.norm1 = RMSNormF32(dim)
        self.in_projs = nn.ModuleList([nn.Linear(dim, 3 * dim, bias=False) for _ in range(dep_q)])
        self.out_projs = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(dep_q)])
        self.norm2 = RMSNormF32(dim)
        self.gating = nn.ModuleList([MoshiSwiGLU(dim, ffn_hidden) for _ in range(dep_q)])

    def forward_step(
        self,
        x: torch.Tensor,
        step_idx: int,
        kv_scratch: torch.Tensor,
    ) -> torch.Tensor:
        bsz = x.shape[0]
        h = self.norm1(x)
        qkv = self.in_projs[step_idx](h).view(bsz, 1, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        kv_scratch[0, :bsz, :, step_idx : step_idx + 1, :] = k
        kv_scratch[1, :bsz, :, step_idx : step_idx + 1, :] = v

        k_valid = kv_scratch[0, :bsz, :, : step_idx + 1, :]
        v_valid = kv_scratch[1, :bsz, :, : step_idx + 1, :]
        attn_out = F.scaled_dot_product_attention(q, k_valid, v_valid)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 1, self.dim)
        x = x + self.out_projs[step_idx](attn_out)
        return x + self.gating[step_idx](self.norm2(x))


@dataclass
class MoshiLMConfig:
    """Structural dimensions of Kyutai Moshi 7B (`kyutai/moshiko-pytorch-bf16`)."""

    dim: int = 4_096
    num_heads: int = 32
    num_layers: int = 32
    ffn_hidden: int = 11_264
    context: int = 3_000
    kv_capacity: int = MAX_CONTEXT_FRAMES
    text_card: int = TEXT_VOCAB_SIZE
    audio_card: int = AUDIO_CARDINALITY
    n_q: int = TOTAL_AUDIO_STREAMS
    dep_q: int = ACTIVE_AUDIO_CODEBOOKS
    depformer_dim: int = 1_024
    depformer_heads: int = 16
    depformer_layers: int = 6
    depformer_ffn_hidden: int = 2_816
    delays: tuple[int, ...] = DELAYS


@dataclass
class MoshiLMState:
    """Device-resident Temporal KV cache and 17-stream acoustic delay ring."""

    temporal_kv: torch.Tensor  # [num_layers, 2, B, num_heads, kv_capacity, head_dim]
    offsets: torch.Tensor  # [B] int64
    delay_cache: torch.Tensor  # [B, 17, max_delay + 2] int64
    dep_kv_scratch: torch.Tensor  # [depformer_layers, 2, B, depformer_heads, dep_q, dep_head_dim]

    def reset_rows(self, reset_mask: torch.Tensor, ungenerated_id: int = -2) -> None:
        m1 = reset_mask
        m_kv = reset_mask.view(1, 1, -1, 1, 1, 1)
        self.temporal_kv.copy_(torch.where(m_kv, torch.zeros_like(self.temporal_kv), self.temporal_kv))
        self.offsets.copy_(torch.where(m1, torch.zeros_like(self.offsets), self.offsets))
        m_delay = reset_mask.view(-1, 1, 1)
        init_cache = torch.full_like(self.delay_cache, ungenerated_id)
        self.delay_cache.copy_(torch.where(m_delay, init_cache, self.delay_cache))


def greedy_or_topk_sample(
    logits: torch.Tensor,
    *,
    use_sampling: bool,
    temp: float,
    top_k: int,
) -> torch.Tensor:
    """Sample `[B]` int64 token IDs from `[B, V]` float32 logits with zero host sync."""
    if not use_sampling or temp <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits / temp
    if 0 < top_k < scaled.shape[-1]:
        vals, idx = torch.topk(scaled, top_k, dim=-1)
        probs = F.softmax(vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1)
        return idx.gather(-1, choice).squeeze(-1)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def seeded_topk_sample(
    logits: torch.Tensor,
    *,
    seed_u64: torch.Tensor,
    step_counter_u64: torch.Tensor,
    codebook_idx: int,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
) -> torch.Tensor:
    """Deterministic CUDA-graph-safe SplitMix64 Gumbel-top-k sampler keyed by request seed.

    Args:
        logits: `[B, V]` float32 unnormalized log-probabilities.
        seed_u64: `[B]` uint64 or int64 request seed tensor (`DeviceRequestState.seed`).
        step_counter_u64: `[B]` uint64 or int64 step counter (`DeviceRequestState.rng_counter`).
        codebook_idx: Intra-frame DepFormer codebook index (`0..7`).
        temperature: `[B]` float32 temperature (`DeviceRequestState.parameters[:, 0]`).
        top_k: `[B]` int32 top-k cutoff (`DeviceRequestState.top_k`; `<= 0` or `>= V` disables cutoff).
    """
    bsz, vocab = logits.shape
    greedy = logits.argmax(dim=-1)

    # Signed 64-bit two's-complement constants matching SplitMix64 unsigned constants.
    c_golden = -7046029254386353131  # 0x9E3779B97F4A7C15
    c_mul1 = -4658895280553007687  # 0xBF58476D1CE4E5B9
    c_mul2 = -7723592293110705685  # 0x94D049BB133111EB

    seed_i64 = seed_u64.view(torch.int64).view(bsz, 1)
    step_i64 = step_counter_u64.view(torch.int64).view(bsz, 1)
    bins = torch.arange(vocab, device=logits.device, dtype=torch.int64).view(1, vocab)
    cb_u64 = ((codebook_idx + 1) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    cb_mix = cb_u64 - (1 << 64) if cb_u64 >= (1 << 63) else cb_u64
    z = (seed_i64 ^ (step_i64 * c_golden) ^ cb_mix) + (bins * c_golden)
    z = (z ^ ((z >> 30) & 0x3FFFFFFFF)) * c_mul1
    z = (z ^ ((z >> 27) & 0x1FFFFFFFFF)) * c_mul2
    z = z ^ ((z >> 31) & 0x1FFFFFFFF)
    # Map top 24 positive bits into open interval (2^-25, 1 - 2^-25) -> Gumbel(0, 1).
    mantissa = ((z >> 39) & 0xFFFFFF).to(torch.float32)
    uniform = (mantissa + 0.5) * (1.0 / 16_777_216.0)
    gumbel = -torch.log(-torch.log(uniform))

    safe_temp = temperature.view(bsz, 1).clamp_min(1e-5)
    scaled = logits / safe_temp

    sorted_vals, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
    ranks = bins  # [1, V]
    k_eff = torch.where(
        (top_k.view(bsz, 1) > 0) & (top_k.view(bsz, 1) < vocab),
        top_k.view(bsz, 1).to(torch.int64),
        torch.full((bsz, 1), vocab, device=logits.device, dtype=torch.int64),
    )
    masked_sorted = torch.where(
        ranks < k_eff,
        sorted_vals,
        torch.full_like(sorted_vals, -float("inf")),
    )
    filtered = torch.empty_like(scaled)
    filtered.scatter_(1, sorted_idx, masked_sorted)

    sampled = (filtered + gumbel).argmax(dim=-1)
    is_greedy = (temperature.view(bsz) <= 1e-5) | (top_k.view(bsz) == 1)
    return torch.where(is_greedy, greedy, sampled)


class PreparedMoshiLM(nn.Module):
    """CUDA-graph-capturable Moshi Temporal + 8-step unrolled DepFormer LM."""

    UNGENERATED_ID = -2
    ZERO_ID = -1

    def __init__(self, cfg: MoshiLMConfig | None = None, *, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.cfg = cfg or MoshiLMConfig()
        c = self.cfg

        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            self.emb = nn.ModuleList([ZeroSafeEmbedding(c.audio_card + 1, c.dim) for _ in range(c.n_q)])
            self.text_emb = ZeroSafeEmbedding(c.text_card + 1, c.dim)
            self.layers = nn.ModuleList(
                [
                    MoshiTemporalLayer(
                        dim=c.dim,
                        num_heads=c.num_heads,
                        ffn_hidden=c.ffn_hidden,
                        context=c.context,
                    )
                    for _ in range(c.num_layers)
                ]
            )
            self.out_norm = RMSNormF32(c.dim)
            self.text_linear = nn.Linear(c.dim, c.text_card, bias=False)

            self.depformer_in = nn.ModuleList([nn.Linear(c.dim, c.depformer_dim, bias=False) for _ in range(c.dep_q)])
            self.depformer_text_emb = ZeroSafeEmbedding(c.text_card + 1, c.depformer_dim)
            self.depformer_emb = nn.ModuleList(
                [ZeroSafeEmbedding(c.audio_card + 1, c.depformer_dim) for _ in range(c.dep_q - 1)]
            )
            self.depformer_layers = nn.ModuleList(
                [
                    MoshiDepFormerLayer(
                        dim=c.depformer_dim,
                        num_heads=c.depformer_heads,
                        ffn_hidden=c.depformer_ffn_hidden,
                        dep_q=c.dep_q,
                    )
                    for _ in range(c.depformer_layers)
                ]
            )
            self.linears = nn.ModuleList([nn.Linear(c.depformer_dim, c.audio_card, bias=False) for _ in range(c.dep_q)])
        finally:
            torch.set_default_dtype(prev_dtype)

        self.max_delay = max(c.delays)
        self.register_buffer("delays_tensor", torch.tensor(c.delays, dtype=torch.int64), persistent=False)
        init_tok = torch.tensor(
            [c.text_card] + [c.audio_card] * c.n_q,
            dtype=torch.int64,
        ).view(1, 1 + c.n_q, 1)
        self.register_buffer("initial_tokens", init_tok, persistent=False)

    @classmethod
    def from_safetensors_streaming(
        cls,
        safetensors_path: str | Path,
        *,
        cfg: MoshiLMConfig | None = None,
        device: torch.device,
        quantization: str = "bf16",
        allocate: Callable[..., torch.Tensor] | None = None,
    ) -> tuple[PreparedMoshiLM, int]:
        """Stream Moshi LM weights onto `device` (optionally quantizing Temporal linears to MXFP8).

        Constructs module shells on `"meta"` first so full-precision BF16 Temporal
        projections are never duplicated in CPU or GPU memory during loading.
        """
        if quantization not in ("bf16", "mxfp8"):
            raise ValueError(f"unsupported quantization {quantization!r}")
        cfg = cfg or MoshiLMConfig()
        alloc = torch.empty if allocate is None else allocate
        weights_bytes = 0

        def make_bf16_param(cpu_tensor: torch.Tensor) -> nn.Parameter:
            nonlocal weights_bytes
            dst = alloc(cpu_tensor.shape, dtype=torch.bfloat16, device=device)
            dst.copy_(cpu_tensor)
            weights_bytes += dst.numel() * dst.element_size()
            return nn.Parameter(dst, requires_grad=False)

        with torch.device("meta"):
            lm = cls(cfg, dtype=torch.bfloat16)

        dep_q = cfg.dep_q
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            for idx in range(cfg.n_q):
                lm.emb[idx].weight = make_bf16_param(f.get_tensor(f"emb.{idx}.weight"))
            lm.text_emb.weight = make_bf16_param(f.get_tensor("text_emb.weight"))
            lm.out_norm.alpha = make_bf16_param(f.get_tensor("out_norm.alpha"))
            lm.text_linear.weight = make_bf16_param(f.get_tensor("text_linear.weight"))

            for l_idx, layer in enumerate(lm.layers):
                p = f"transformer.layers.{l_idx}"
                layer.norm1.alpha = make_bf16_param(f.get_tensor(f"{p}.norm1.alpha"))
                layer.norm2.alpha = make_bf16_param(f.get_tensor(f"{p}.norm2.alpha"))
                if quantization == "mxfp8":
                    for target_obj, attr, key in (
                        (layer, "in_proj", "self_attn.in_proj_weight"),
                        (layer, "out_proj", "self_attn.out_proj.weight"),
                        (layer.gating, "linear_in", "gating.linear_in.weight"),
                        (layer.gating, "linear_out", "gating.linear_out.weight"),
                    ):
                        tmp_gpu = f.get_tensor(f"{p}.{key}").to(device=device, dtype=torch.bfloat16)
                        mx_mod, nb = MoshiMxfp8Linear.from_bf16_weight(tmp_gpu, allocate=allocate)
                        del tmp_gpu
                        weights_bytes += nb
                        setattr(target_obj, attr, mx_mod)
                else:
                    layer.in_proj.weight = make_bf16_param(f.get_tensor(f"{p}.self_attn.in_proj_weight"))
                    layer.out_proj.weight = make_bf16_param(f.get_tensor(f"{p}.self_attn.out_proj.weight"))
                    layer.gating.linear_in.weight = make_bf16_param(f.get_tensor(f"{p}.gating.linear_in.weight"))
                    layer.gating.linear_out.weight = make_bf16_param(f.get_tensor(f"{p}.gating.linear_out.weight"))

            for idx in range(dep_q):
                lm.depformer_in[idx].weight = make_bf16_param(f.get_tensor(f"depformer_in.{idx}.weight"))
                lm.linears[idx].weight = make_bf16_param(f.get_tensor(f"linears.{idx}.weight"))
            lm.depformer_text_emb.weight = make_bf16_param(f.get_tensor("depformer_text_emb.weight"))
            for idx in range(dep_q - 1):
                lm.depformer_emb[idx].weight = make_bf16_param(f.get_tensor(f"depformer_emb.{idx}.weight"))

            for l_idx, dlayer in enumerate(lm.depformer_layers):
                p = f"depformer.layers.{l_idx}"
                dlayer.norm1.alpha = make_bf16_param(f.get_tensor(f"{p}.norm1.alpha"))
                dlayer.norm2.alpha = make_bf16_param(f.get_tensor(f"{p}.norm2.alpha"))
                stacked_in = f.get_tensor(f"{p}.self_attn.in_proj_weight").view(
                    dep_q, 3 * cfg.depformer_dim, cfg.depformer_dim
                )
                stacked_out = f.get_tensor(f"{p}.self_attn.out_proj.weight").view(
                    dep_q, cfg.depformer_dim, cfg.depformer_dim
                )
                for s_idx in range(dep_q):
                    dlayer.in_projs[s_idx].weight = make_bf16_param(stacked_in[s_idx])
                    dlayer.out_projs[s_idx].weight = make_bf16_param(stacked_out[s_idx])
                    dlayer.gating[s_idx].linear_in.weight = make_bf16_param(
                        f.get_tensor(f"{p}.gating.{s_idx}.linear_in.weight")
                    )
                    dlayer.gating[s_idx].linear_out.weight = make_bf16_param(
                        f.get_tensor(f"{p}.gating.{s_idx}.linear_out.weight")
                    )

        delays_buf = alloc((len(cfg.delays),), dtype=torch.int64, device=device)
        delays_buf.copy_(torch.tensor(cfg.delays, dtype=torch.int64))
        lm.register_buffer("delays_tensor", delays_buf, persistent=False)

        init_buf = alloc((1, 1 + cfg.n_q, 1), dtype=torch.int64, device=device)
        init_buf.copy_(
            torch.tensor([cfg.text_card] + [cfg.audio_card] * cfg.n_q, dtype=torch.int64).view(1, 1 + cfg.n_q, 1)
        )
        lm.register_buffer("initial_tokens", init_buf, persistent=False)
        lm.eval().requires_grad_(False)
        return lm, weights_bytes

    def warm_mxfp8_capacities(self, row_counts: tuple[int, ...], device: torch.device) -> None:
        """Warm heuristic `b12x` MXFP8 GEMM plans for all required batch/sequence row capacities."""
        seen: set[tuple[int, int, int]] = set()
        for layer in self.layers:
            for mod in (layer.in_proj, layer.out_proj, layer.gating.linear_in, layer.gating.linear_out):
                if isinstance(mod, MoshiMxfp8Linear):
                    for m in row_counts:
                        key = (m, mod.in_features, mod.out_features)
                        if key not in seen:
                            seen.add(key)
                            dummy = torch.zeros((m, mod.in_features), device=device, dtype=torch.bfloat16)
                            _ = mod(dummy)

    def allocate_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> MoshiLMState:
        c = self.cfg
        head_dim = c.dim // c.num_heads
        dep_head_dim = c.depformer_dim // c.depformer_heads
        return MoshiLMState(
            temporal_kv=torch.zeros(
                (c.num_layers, 2, batch_size, c.num_heads, c.kv_capacity, head_dim),
                device=device,
                dtype=dtype,
            ),
            offsets=torch.zeros((batch_size,), device=device, dtype=torch.int64),
            delay_cache=torch.full(
                (batch_size, 1 + c.n_q, self.max_delay + 2),
                self.UNGENERATED_ID,
                device=device,
                dtype=torch.int64,
            ),
            dep_kv_scratch=torch.zeros(
                (c.depformer_layers, 2, batch_size, c.depformer_heads, c.dep_q, dep_head_dim),
                device=device,
                dtype=dtype,
            ),
        )

    def forward_temporal_sequence(
        self,
        sequence_tokens: torch.Tensor,
        state: MoshiLMState,
        active_mask: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run `T` causal Temporal steps in parallel on `[B, 17, T]` tokens -> `[B, T, D]` pre-norm output."""
        s_ids, slot_active, slot_row_idx = _resolve_slot_mapping(slots, active_mask, state.offsets.shape[0])
        batch_offsets = state.offsets if slots is None else state.offsets.index_select(0, s_ids)
        eff_active = active_mask if slots is None else (active_mask & slot_active.index_select(0, s_ids))
        x = self.text_emb(sequence_tokens[:, 0])
        for cb_idx in range(self.cfg.n_q):
            x = x + self.emb[cb_idx](sequence_tokens[:, cb_idx + 1])
        for l_idx, layer in enumerate(self.layers):
            x = layer.forward_stream(
                x,
                state.temporal_kv[l_idx],
                batch_offsets,
                eff_active,
                slots=None if slots is None else s_ids,
                slot_active=slot_active,
                slot_row_idx=slot_row_idx,
            )
        return self.out_norm(x)

    def forward_temporal_step(
        self,
        sequence_tokens: torch.Tensor,
        state: MoshiLMState,
        active_mask: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run 1 Temporal step on `[B, 17, 1]` delayed tokens -> `(transformer_out [B, 1, D], text_logits [B, V])`."""
        h = self.forward_temporal_sequence(sequence_tokens, state, active_mask, slots=slots)
        text_logits = self.text_linear(h[:, 0, :])
        return h, text_logits

    def forward_depformer_unrolled(
        self,
        text_token: torch.Tensor,
        transformer_out: torch.Tensor,
        state: MoshiLMState,
        *,
        sample_fn: Callable[[torch.Tensor, int], torch.Tensor],
        forced_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unroll all `dep_q = 8` intra-frame DepFormer steps -> `(audio_tokens [B, 8], all_logits [B, 8, card])`."""
        prev_tok = text_token
        sampled_codes: list[torch.Tensor] = []
        step_logits: list[torch.Tensor] = []

        for cb_idx in range(self.cfg.dep_q):
            proj = self.depformer_in[cb_idx](transformer_out)
            if cb_idx == 0:
                tok_emb = self.depformer_text_emb(prev_tok.unsqueeze(1))
            else:
                tok_emb = self.depformer_emb[cb_idx - 1](prev_tok.unsqueeze(1))
            h = proj + tok_emb
            for l_idx, layer in enumerate(self.depformer_layers):
                h = layer.forward_step(h, cb_idx, state.dep_kv_scratch[l_idx])
            logits = self.linears[cb_idx](h[:, 0, :])
            step_logits.append(logits)
            next_tok = forced_tokens[:, cb_idx] if forced_tokens is not None else sample_fn(logits.float(), cb_idx)
            sampled_codes.append(next_tok)
            prev_tok = next_tok

        return torch.stack(sampled_codes, dim=1), torch.stack(step_logits, dim=1)

    def prepare_step_input(
        self,
        user_codes: torch.Tensor,
        state: MoshiLMState,
        active_mask: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Write `user_codes` (`[B, 8, 1]`) into `delay_cache` and gather `[B, 17, 1]` delayed Temporal input."""
        bsz = active_mask.shape[0]
        codes_b = user_codes.expand(bsz, -1, -1) if user_codes.shape[0] == 1 and bsz > 1 else user_codes
        num_slots = state.offsets.shape[0]
        s_ids, slot_active, slot_row_idx = _resolve_slot_mapping(slots, active_mask, num_slots)
        eff_active = active_mask if slots is None else (active_mask & slot_active.index_select(0, s_ids))

        ct = state.delay_cache.shape[2]
        dep_q = self.cfg.dep_q
        user_delays = self.delays_tensor[dep_q + 1 :]
        write_pos = (state.offsets[:, None, None] + user_delays[None, :, None]) % ct
        user_slice = state.delay_cache[:, dep_q + 1 :, :]
        old_user = user_slice.gather(2, write_pos)
        codes_by_slot = codes_b[:, :8, :] if slots is None else codes_b[:, :8, :].index_select(0, slot_row_idx)
        new_user = torch.where(slot_active[:, None, None], codes_by_slot, old_user)
        user_slice.scatter_(2, write_pos, new_user)

        batch_offsets = state.offsets if slots is None else state.offsets.index_select(0, s_ids)
        batch_delay = state.delay_cache if slots is None else state.delay_cache.index_select(0, s_ids)
        is_init = (batch_offsets[:, None, None] <= self.delays_tensor[None, :, None]) | (~eff_active[:, None, None])
        read_pos = (batch_offsets % ct)[:, None, None].expand(bsz, 1 + self.cfg.n_q, 1)
        delayed_in = batch_delay.gather(2, read_pos)
        return torch.where(is_init, self.initial_tokens.expand(bsz, -1, -1), delayed_in)

    def commit_and_undelay(
        self,
        text_token: torch.Tensor,
        audio_tokens: torch.Tensor,
        state: MoshiLMState,
        active_mask: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance `offsets`, write generated `(text_token, audio_tokens)` to `delay_cache`, and gather undelayed output."""
        num_slots = state.offsets.shape[0]
        s_ids, slot_active, slot_row_idx = _resolve_slot_mapping(slots, active_mask, num_slots)
        eff_active = active_mask if slots is None else (active_mask & slot_active.index_select(0, s_ids))
        ct = state.delay_cache.shape[2]
        dep_q = self.cfg.dep_q

        new_offsets = torch.where(slot_active, state.offsets + 1, state.offsets)
        state.offsets.copy_(new_offsets)

        txt_by_slot = text_token if slots is None else text_token.index_select(0, slot_row_idx)
        aud_by_slot = audio_tokens if slots is None else audio_tokens.index_select(0, slot_row_idx)

        commit_pos = (state.offsets % ct)[:, None, None]
        old_txt = state.delay_cache[:, :1, :].gather(2, commit_pos)
        state.delay_cache[:, :1, :].scatter_(
            2,
            commit_pos,
            torch.where(slot_active[:, None, None], txt_by_slot[:, None, None], old_txt),
        )
        commit_audio_pos = commit_pos.expand(num_slots, dep_q, 1)
        old_aud = state.delay_cache[:, 1 : dep_q + 1, :].gather(2, commit_audio_pos)
        state.delay_cache[:, 1 : dep_q + 1, :].scatter_(
            2,
            commit_audio_pos,
            torch.where(slot_active[:, None, None], aud_by_slot.unsqueeze(-1), old_aud),
        )

        batch_offsets = state.offsets if slots is None else state.offsets.index_select(0, s_ids)
        batch_gen_delay = (
            state.delay_cache[:, : dep_q + 1, :]
            if slots is None
            else state.delay_cache[:, : dep_q + 1, :].index_select(0, s_ids)
        )
        gen_delays = self.delays_tensor[: dep_q + 1]
        out_idx = (batch_offsets[:, None, None] - self.max_delay + gen_delays[None, :, None]) % ct
        out = batch_gen_delay.gather(2, out_idx)
        ready_mask = (batch_offsets > self.max_delay) & eff_active
        out = torch.where(
            ready_mask[:, None, None],
            out,
            torch.full_like(out, self.UNGENERATED_ID),
        )
        return out, ready_mask

    def step_frame(
        self,
        user_codes: torch.Tensor,
        state: MoshiLMState,
        *,
        active_mask: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
        use_sampling: bool = False,
        temp_text: float = 0.7,
        top_k_text: int = 25,
        temp_audio: float = 0.8,
        top_k_audio: int = 250,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute one `80 ms` dual-stream Moshi step matching `LMGen._step`."""
        bsz = user_codes.shape[0]
        if active_mask is None:
            active_mask = torch.ones((bsz,), device=user_codes.device, dtype=torch.bool)

        delayed_in = self.prepare_step_input(user_codes, state, active_mask, slots=slots)
        transformer_out, text_logits = self.forward_temporal_step(delayed_in, state, active_mask, slots=slots)
        text_token = greedy_or_topk_sample(
            text_logits.float(),
            use_sampling=use_sampling,
            temp=temp_text,
            top_k=top_k_text,
        )
        audio_tokens, _ = self.forward_depformer_unrolled(
            text_token,
            transformer_out,
            state,
            sample_fn=lambda l, _cb: greedy_or_topk_sample(
                l,
                use_sampling=use_sampling,
                temp=temp_audio,
                top_k=top_k_audio,
            ),
        )
        return self.commit_and_undelay(text_token, audio_tokens, state, active_mask, slots=slots)

    def load_weights(self, safetensors_path: str | Path) -> None:
        """Load Moshi LM BF16 weights into an existing CPU/GPU module instance."""
        dep_q = self.cfg.dep_q
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            for idx in range(self.cfg.n_q):
                self.emb[idx].weight.data.copy_(f.get_tensor(f"emb.{idx}.weight"))
            self.text_emb.weight.data.copy_(f.get_tensor("text_emb.weight"))
            self.out_norm.alpha.data.copy_(f.get_tensor("out_norm.alpha"))
            self.text_linear.weight.data.copy_(f.get_tensor("text_linear.weight"))

            for l_idx, layer in enumerate(self.layers):
                p = f"transformer.layers.{l_idx}"
                layer.norm1.alpha.data.copy_(f.get_tensor(f"{p}.norm1.alpha"))
                layer.in_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.in_proj_weight"))
                layer.out_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.out_proj.weight"))
                layer.norm2.alpha.data.copy_(f.get_tensor(f"{p}.norm2.alpha"))
                layer.gating.linear_in.weight.data.copy_(f.get_tensor(f"{p}.gating.linear_in.weight"))
                layer.gating.linear_out.weight.data.copy_(f.get_tensor(f"{p}.gating.linear_out.weight"))

            for idx in range(dep_q):
                self.depformer_in[idx].weight.data.copy_(f.get_tensor(f"depformer_in.{idx}.weight"))
                self.linears[idx].weight.data.copy_(f.get_tensor(f"linears.{idx}.weight"))
            self.depformer_text_emb.weight.data.copy_(f.get_tensor("depformer_text_emb.weight"))
            for idx in range(dep_q - 1):
                self.depformer_emb[idx].weight.data.copy_(f.get_tensor(f"depformer_emb.{idx}.weight"))

            for l_idx, dlayer in enumerate(self.depformer_layers):
                p = f"depformer.layers.{l_idx}"
                dlayer.norm1.alpha.data.copy_(f.get_tensor(f"{p}.norm1.alpha"))
                dlayer.norm2.alpha.data.copy_(f.get_tensor(f"{p}.norm2.alpha"))
                stacked_in = f.get_tensor(f"{p}.self_attn.in_proj_weight").view(
                    dep_q, 3 * self.cfg.depformer_dim, self.cfg.depformer_dim
                )
                stacked_out = f.get_tensor(f"{p}.self_attn.out_proj.weight").view(
                    dep_q, self.cfg.depformer_dim, self.cfg.depformer_dim
                )
                for s_idx in range(dep_q):
                    dlayer.in_projs[s_idx].weight.data.copy_(stacked_in[s_idx])
                    dlayer.out_projs[s_idx].weight.data.copy_(stacked_out[s_idx])
                    dlayer.gating[s_idx].linear_in.weight.data.copy_(f.get_tensor(f"{p}.gating.{s_idx}.linear_in.weight"))
                    dlayer.gating[s_idx].linear_out.weight.data.copy_(f.get_tensor(f"{p}.gating.{s_idx}.linear_out.weight"))
        self.eval().requires_grad_(False)
