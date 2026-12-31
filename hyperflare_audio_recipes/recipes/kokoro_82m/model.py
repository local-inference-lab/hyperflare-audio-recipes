# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-host-sync static-shape Kokoro-82M (StyleTTS 2 + ISTFTNet) 24 kHz model.

Replaces upstream Kokoro's host-synchronizing `pack_padded_sequence`,
`torch.repeat_interleave(pred_dur)`, dynamic `InstanceNorm1d`, and complex
`torch.stft`/`torch.istft` calls with static-shape GPU primitives that capture
cleanly inside a single `torch.cuda.CUDAGraph`:

1. `StaticBiLSTM` runs forward and prefix-reversed unidirectional LSTMs so the
   reverse pass starts from exact zero state at `valid_len - 1` without moving
   lengths to CPU.
2. Cumulative-duration comparison `(frame_pos >= cum_start) & (frame_pos < cum_end)`
   constructs the `[B, T_tok, T_mel]` alignment matrix directly on GPU.
3. `MaskedAdaIN1d` computes per-channel mean and population variance strictly
   over `0 .. valid_len - 1` so trailing padding never skews style statistics.
4. `ExactConvSTFT` executes 20-point Hann STFT and COLA-normalized inverse STFT
   through real `F.conv1d` and `F.conv_transpose1d` kernels without complex
   tensors or cuFFT workspaces.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from ignition.preparation.rebuild_manifest import declare_module_buffers
from torch import nn

from .config import IstftNetConfig, KokoroConfig, PlbertConfig

SAMPLE_RATE = 24_000
SAMPLES_PER_MEL_FRAME = 600  # 25 ms @ 24 kHz (40 Hz duration grid)
VOICE_CONTEXT_LEN = 510


class KokoroMxfp8Linear(nn.Module):
    """Blockscaled `b12x` MXFP8 linear projection with optional BF16 bias."""

    def __init__(
        self,
        values: torch.Tensor,
        scale_mma: torch.Tensor,
        in_features: int,
        padded_in_features: int,
        out_features: int,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.padded_in_features = padded_in_features
        self.out_features = out_features
        self.register_buffer("values", values)
        self.register_buffer("scale_mma", scale_mma)
        if bias is not None:
            self.bias = nn.Parameter(bias, requires_grad=False)
        else:
            self.register_parameter("bias", None)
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
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        device: torch.device,
        allocate: Callable[..., torch.Tensor] | None = None,
    ) -> tuple[KokoroMxfp8Linear, int]:
        """Quantize a 128-aligned `nn.Linear` module online into MXFP8 buffers."""
        from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

        w_bf16 = linear.weight.detach().to(device=device, dtype=torch.bfloat16)
        out_features, in_features = w_bf16.shape
        padded = ((in_features + 127) // 128) * 128
        src = w_bf16 if in_features == padded else F.pad(w_bf16, (0, padded - in_features))
        mx_rows = quantize_mxfp8_rows_torch(src, retain_scale_rows=False, allocate=allocate)
        del w_bf16, src

        nbytes = (
            mx_rows.values.numel() * mx_rows.values.element_size()
            + mx_rows.scale_mma.numel() * mx_rows.scale_mma.element_size()
        )
        bias_t: torch.Tensor | None = None
        if linear.bias is not None:
            if allocate is not None:
                bias_t = allocate(linear.bias.shape, torch.bfloat16, device)
                bias_t.copy_(linear.bias.detach().to(torch.bfloat16))
            else:
                bias_t = linear.bias.detach().to(device=device, dtype=torch.bfloat16)
            nbytes += bias_t.numel() * bias_t.element_size()

        mod = cls(
            values=mx_rows.values,
            scale_mma=mx_rows.scale_mma,
            in_features=in_features,
            padded_in_features=padded,
            out_features=out_features,
            bias=bias_t,
        )
        return mod, nbytes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from b12x.gemm import mxfp8_linear

        orig_dtype = x.dtype
        x_bf16 = x if orig_dtype == torch.bfloat16 else x.to(torch.bfloat16)
        prefix = x_bf16.shape[:-1]
        y = mxfp8_linear.mm(x_bf16.reshape(-1, self.in_features), self._packed())
        y = y.reshape(*prefix, self.out_features)
        if self.bias is not None:
            y = y + self.bias
        return y if orig_dtype == torch.bfloat16 else y.to(orig_dtype)


declare_module_buffers(
    "hyperflare_audio_recipes.recipes.kokoro_82m.model.KokoroMxfp8Linear",
    ("values", "scale_mma"),
)


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("module."): v for k, v in state_dict.items()}


def _fold_weight_norm(sd: dict[str, torch.Tensor], prefix: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fold `(weight_g, weight_v)` into a single static convolution weight tensor."""
    if f"{prefix}.weight" in sd:
        w = sd[f"{prefix}.weight"]
    else:
        g = sd[f"{prefix}.weight_g"]
        v = sd[f"{prefix}.weight_v"]
        w = torch._weight_norm(v.float(), g.float(), 0)
    b = sd.get(f"{prefix}.bias")
    return w, b


def _mask_time_3d(x: torch.Tensor, valid_len: torch.Tensor) -> torch.Tensor:
    """Zero positions `t >= valid_len` along axis 2 of `[B, C, T]`."""
    t_cap = x.shape[2]
    t_idx = torch.arange(t_cap, device=x.device, dtype=torch.int64).view(1, 1, t_cap)
    return torch.where(t_idx < valid_len.view(-1, 1, 1), x, torch.zeros_like(x))


def _stateless_normal_and_phase(
    seed_bits: torch.Tensor,
    num_samples: int,
    num_harmonics: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic `[1, num_harmonics]` uniform phase and `[1, num_samples, num_harmonics]` Gaussian noise.

    Uses 64-bit SplitMix64 mixing + Box-Muller transform keyed by the request's
    `seed_bits` so CUDA-graph replays are bit-exact for equal seeds without
    touching global PyTorch RNG state.
    """
    base = seed_bits.view(1).to(torch.int64)
    # 1. Harmonic initial phases in [0, 1), zeroing fundamental index 0.
    h_idx = torch.arange(num_harmonics, device=device, dtype=torch.int64).unsqueeze(0)
    z = base.unsqueeze(1) + (h_idx + 1) * (-7046029254386353131)  # 0x9E3779B97F4A7C15 signed
    z = (z ^ ((z >> 30) & 0x3FFFFFFFF)) * (-4658895280553007687)  # 0xBF58476D1CE4E5B9 signed
    z = (z ^ ((z >> 27) & 0x1FFFFFFFFF)) * (-7723592293110705685)  # 0x94D049BB133111EB signed
    z = z ^ ((z >> 31) & 0x1FFFFFFFF)
    u_phase = ((z & 0xFFFFFF).to(torch.float32) + 0.5) / float(1 << 24)
    rand_ini = torch.where(h_idx == 0, torch.zeros_like(u_phase), u_phase)

    # 2. Sample-level Gaussian excitation via paired 32-bit Weyl/Murmur3 hashes + Box-Muller.
    total = num_samples * num_harmonics
    idx = torch.arange(total, device=device, dtype=torch.int64)
    s0 = (base & 0xFFFFFFFF) ^ 0x243F6A88
    h1 = (idx + 1) * 2654435761 + s0 * 2246822519
    h1 = ((h1 ^ (h1 >> 15)) * 2246822519) & 0xFFFFFFFF
    h1 = ((h1 ^ (h1 >> 13)) * 3266489917) & 0xFFFFFFFF
    h1 = (h1 ^ (h1 >> 16)) & 0xFFFFFF

    h2 = (idx + 1 + total) * 3266489917 + s0 * 2654435761
    h2 = ((h2 ^ (h2 >> 15)) * 2246822519) & 0xFFFFFFFF
    h2 = ((h2 ^ (h2 >> 13)) * 3266489917) & 0xFFFFFFFF
    h2 = (h2 ^ (h2 >> 16)) & 0xFFFFFF

    u1 = ((h1.to(torch.float32) + 1.0) / float((1 << 24) + 1)).clamp(1e-7, 1.0 - 1e-7)
    u2 = (h2.to(torch.float32) / float(1 << 24)) * (2.0 * math.pi)
    gauss = (torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(u2)).view(1, num_samples, num_harmonics)
    return rand_ini, gauss


class StaticBiLSTM(nn.Module):
    """Zero-host-sync 1-layer bidirectional LSTM over padded sequences `[1, T_cap, D_in]`.

    Reverses the valid prefix `0 .. valid_len - 1` on GPU before running the
    reverse unidirectional LSTM so its initial hidden/cell state is zero at
    `valid_len - 1`, matching `pack_padded_sequence` bit-for-bit without
    transferring sequence lengths to CPU.
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.fwd_lstm = nn.LSTM(input_size, hidden_size, 1, batch_first=True, bidirectional=False)
        self.rev_lstm = nn.LSTM(input_size, hidden_size, 1, batch_first=True, bidirectional=False)

    def load_from_bilstm_dict(self, sd: dict[str, torch.Tensor], prefix: str) -> None:
        p = f"{prefix}." if prefix else ""
        self.fwd_lstm.weight_ih_l0.data.copy_(sd[f"{p}weight_ih_l0"])
        self.fwd_lstm.weight_hh_l0.data.copy_(sd[f"{p}weight_hh_l0"])
        self.fwd_lstm.bias_ih_l0.data.copy_(sd[f"{p}bias_ih_l0"])
        self.fwd_lstm.bias_hh_l0.data.copy_(sd[f"{p}bias_hh_l0"])

        self.rev_lstm.weight_ih_l0.data.copy_(sd[f"{p}weight_ih_l0_reverse"])
        self.rev_lstm.weight_hh_l0.data.copy_(sd[f"{p}weight_hh_l0_reverse"])
        self.rev_lstm.bias_ih_l0.data.copy_(sd[f"{p}bias_ih_l0_reverse"])
        self.rev_lstm.bias_hh_l0.data.copy_(sd[f"{p}bias_hh_l0_reverse"])

    def forward(self, x: torch.Tensor, valid_len: torch.Tensor) -> torch.Tensor:
        t_cap = x.shape[1]
        pos = torch.arange(t_cap, device=x.device, dtype=torch.int64)
        valid_mask = (pos < valid_len.view(1)).view(1, t_cap, 1)
        x_clean = torch.where(valid_mask, x, torch.zeros_like(x))

        rev_idx = (valid_len.view(1) - 1 - pos).clamp(0, t_cap - 1)
        x_rev_in = x_clean.index_select(1, rev_idx)

        y_fwd, _ = self.fwd_lstm(x_clean)
        y_rev_raw, _ = self.rev_lstm(x_rev_in)
        y_rev = y_rev_raw.index_select(1, rev_idx)

        out = torch.cat([y_fwd, y_rev], dim=-1)
        return torch.where(valid_mask, out, torch.zeros_like(out))


class StaticCustomAlbert(nn.Module):
    """Static-shape weight-shared 12-layer ALBERT phoneme encoder (omitting unused `pooler`)."""

    def __init__(self, cfg: PlbertConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads

        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.embedding_size)
        self.position_embeddings = nn.Embedding(cfg.max_position_embeddings, cfg.embedding_size)
        self.token_type_embeddings = nn.Embedding(cfg.type_vocab_size, cfg.embedding_size)
        self.emb_layer_norm = nn.LayerNorm(cfg.embedding_size, eps=cfg.layer_norm_eps)
        self.embedding_hidden_mapping_in: nn.Module = nn.Linear(cfg.embedding_size, cfg.hidden_size)

        self.q_proj: nn.Module = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.k_proj: nn.Module = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.v_proj: nn.Module = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.o_proj: nn.Module = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.attn_layer_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

        self.ffn: nn.Module = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        self.ffn_output: nn.Module = nn.Linear(cfg.intermediate_size, cfg.hidden_size)
        self.full_layer_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

    def load_weights(self, raw_sd: dict[str, torch.Tensor]) -> None:
        sd = _strip_module_prefix(raw_sd)
        self.word_embeddings.weight.data.copy_(sd["embeddings.word_embeddings.weight"])
        self.position_embeddings.weight.data.copy_(sd["embeddings.position_embeddings.weight"])
        self.token_type_embeddings.weight.data.copy_(sd["embeddings.token_type_embeddings.weight"])
        self.emb_layer_norm.weight.data.copy_(sd["embeddings.LayerNorm.weight"])
        self.emb_layer_norm.bias.data.copy_(sd["embeddings.LayerNorm.bias"])
        self.embedding_hidden_mapping_in.weight.data.copy_(sd["encoder.embedding_hidden_mapping_in.weight"])
        self.embedding_hidden_mapping_in.bias.data.copy_(sd["encoder.embedding_hidden_mapping_in.bias"])

        lp = "encoder.albert_layer_groups.0.albert_layers.0"
        self.q_proj.weight.data.copy_(sd[f"{lp}.attention.query.weight"])
        self.q_proj.bias.data.copy_(sd[f"{lp}.attention.query.bias"])
        self.k_proj.weight.data.copy_(sd[f"{lp}.attention.key.weight"])
        self.k_proj.bias.data.copy_(sd[f"{lp}.attention.key.bias"])
        self.v_proj.weight.data.copy_(sd[f"{lp}.attention.value.weight"])
        self.v_proj.bias.data.copy_(sd[f"{lp}.attention.value.bias"])
        self.o_proj.weight.data.copy_(sd[f"{lp}.attention.dense.weight"])
        self.o_proj.bias.data.copy_(sd[f"{lp}.attention.dense.bias"])
        self.attn_layer_norm.weight.data.copy_(sd[f"{lp}.attention.LayerNorm.weight"])
        self.attn_layer_norm.bias.data.copy_(sd[f"{lp}.attention.LayerNorm.bias"])

        self.ffn.weight.data.copy_(sd[f"{lp}.ffn.weight"])
        self.ffn.bias.data.copy_(sd[f"{lp}.ffn.bias"])
        self.ffn_output.weight.data.copy_(sd[f"{lp}.ffn_output.weight"])
        self.ffn_output.bias.data.copy_(sd[f"{lp}.ffn_output.bias"])
        self.full_layer_norm.weight.data.copy_(sd[f"{lp}.full_layer_layer_norm.weight"])
        self.full_layer_norm.bias.data.copy_(sd[f"{lp}.full_layer_layer_norm.bias"])

    def forward(self, input_ids: torch.Tensor, valid_len: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device, dtype=torch.int64).unsqueeze(0)
        tok_types = torch.zeros_like(input_ids)

        emb = (
            self.word_embeddings(input_ids)
            + self.position_embeddings(pos_ids)
            + self.token_type_embeddings(tok_types)
        )
        emb = self.emb_layer_norm(emb)
        hidden = self.embedding_hidden_mapping_in(emb)

        key_valid = pos_ids < valid_len.view(bsz, 1)  # [B, T]
        neg_large = torch.full(
            (bsz, 1, 1, seq_len),
            -1e4 if hidden.dtype == torch.float16 else -1e9,
            device=hidden.device,
            dtype=hidden.dtype,
        )
        attn_bias = torch.where(
            key_valid.view(bsz, 1, 1, seq_len),
            torch.zeros_like(neg_large),
            neg_large,
        )

        n_heads = self.cfg.num_attention_heads
        for _ in range(self.cfg.num_hidden_layers):
            q = self.q_proj(hidden).view(bsz, seq_len, n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(hidden).view(bsz, seq_len, n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(hidden).view(bsz, seq_len, n_heads, self.head_dim).transpose(1, 2)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
            attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, self.cfg.hidden_size)
            attn_out = self.attn_layer_norm(hidden + self.o_proj(attn_out))
            ffn_mid = F.gelu(self.ffn(attn_out), approximate="tanh")
            hidden = self.full_layer_norm(attn_out + self.ffn_output(ffn_mid))

        return torch.where(key_valid.unsqueeze(-1), hidden, torch.zeros_like(hidden))


class ChannelLayerNorm(nn.Module):
    """Per-frame channel LayerNorm matching Kokoro `modules.LayerNorm`."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        yt = F.layer_norm(xt, (self.channels,), self.gamma, self.beta, self.eps)
        return yt.transpose(1, 2)


class StaticTextEncoder(nn.Module):
    """Phoneme embedding + 3-layer masked Conv1d + StaticBiLSTM acoustic feature encoder."""

    def __init__(self, channels: int, kernel_size: int, depth: int, n_symbols: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(n_symbols, channels)
        padding = (kernel_size - 1) // 2
        self.convs = nn.ModuleList(
            [nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding) for _ in range(depth)]
        )
        self.norms = nn.ModuleList([ChannelLayerNorm(channels) for _ in range(depth)])
        self.lstm = StaticBiLSTM(channels, channels // 2)

    def load_weights(self, raw_sd: dict[str, torch.Tensor]) -> None:
        sd = _strip_module_prefix(raw_sd)
        self.embedding.weight.data.copy_(sd["embedding.weight"])
        for idx, (conv, norm) in enumerate(zip(self.convs, self.norms, strict=True)):
            w, b = _fold_weight_norm(sd, f"cnn.{idx}.0")
            conv.weight.data.copy_(w)
            if b is not None and conv.bias is not None:
                conv.bias.data.copy_(b)
            norm.gamma.data.copy_(sd[f"cnn.{idx}.1.gamma"])
            norm.beta.data.copy_(sd[f"cnn.{idx}.1.beta"])
        self.lstm.load_from_bilstm_dict(sd, "lstm")

    def forward(self, input_ids: torch.Tensor, valid_len: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids).transpose(1, 2)  # [B, C, T]
        x = _mask_time_3d(x, valid_len)
        for conv, norm in zip(self.convs, self.norms, strict=True):
            x = F.leaky_relu(norm(conv(x)), negative_slope=0.2)
            x = _mask_time_3d(x, valid_len)
        x = self.lstm(x.transpose(1, 2), valid_len).transpose(1, 2)
        return _mask_time_3d(x, valid_len)


class AdaLayerNorm(nn.Module):
    """Style-conditioned channel LayerNorm (`(1 + gamma(s)) * LN(x) + beta(s)`)."""

    def __init__(self, style_dim: int, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.fc: nn.Module = nn.Linear(style_dim, channels * 2)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], s: [B, style_dim]
        h = self.fc(s).to(x.dtype).unsqueeze(-1)  # [B, 2*C, 1]
        gamma, beta = torch.chunk(h, 2, dim=1)
        x_ln = F.layer_norm(x.transpose(1, 2), (self.channels,), eps=self.eps).transpose(1, 2)
        return (1.0 + gamma) * x_ln + beta


class MaskedAdaIN1d(nn.Module):
    """Length-masked non-affine InstanceNorm1d + style modulation matching `AdaIN1d`."""

    def __init__(self, style_dim: int, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.fc: nn.Module = nn.Linear(style_dim, num_features * 2)

    def load_from_dict(self, sd: dict[str, torch.Tensor], prefix: str) -> None:
        self.fc.weight.data.copy_(sd[f"{prefix}.fc.weight"])
        self.fc.bias.data.copy_(sd[f"{prefix}.fc.bias"])

    def forward(self, x: torch.Tensor, s: torch.Tensor, valid_len: torch.Tensor) -> torch.Tensor:
        bsz, channels, t_cap = x.shape
        t_idx = torch.arange(t_cap, device=x.device, dtype=torch.int64).view(1, 1, t_cap)
        mask = t_idx < valid_len.view(bsz, 1, 1)

        xf = torch.where(mask, x.float(), torch.zeros((bsz, channels, t_cap), device=x.device, dtype=torch.float32))
        denom = valid_len.to(torch.float32).clamp(min=1.0).view(bsz, 1, 1)
        mean = xf.sum(dim=-1, keepdim=True) / denom
        diff = torch.where(mask, xf - mean, torch.zeros_like(xf))
        var = (diff * diff).sum(dim=-1, keepdim=True) / denom
        normed = diff * torch.rsqrt(var + self.eps)

        h = (
            self.fc(s.to(self.fc.weight.dtype)).float().unsqueeze(-1)
            if isinstance(self.fc, nn.Linear)
            else self.fc(s).float().unsqueeze(-1)
        )
        gamma, beta = torch.chunk(h, 2, dim=1)
        out = ((1.0 + gamma) * normed + beta).to(x.dtype)
        return torch.where(mask, out, torch.zeros_like(out))


class MaskedAdainResBlk1d(nn.Module):
    """StyleTTS 2 residual block with optional 2x depthwise ConvTranspose1d upsampling."""

    def __init__(self, dim_in: int, dim_out: int, style_dim: int, *, upsample: bool = False) -> None:
        super().__init__()
        self.upsample = upsample
        self.learned_sc = dim_in != dim_out
        self.conv1 = nn.Conv1d(dim_in, dim_out, 3, 1, 1)
        self.conv2 = nn.Conv1d(dim_out, dim_out, 3, 1, 1)
        self.norm1 = MaskedAdaIN1d(style_dim, dim_in)
        self.norm2 = MaskedAdaIN1d(style_dim, dim_out)
        if upsample:
            self.pool: nn.Module = nn.ConvTranspose1d(
                dim_in, dim_in, kernel_size=3, stride=2, groups=dim_in, padding=1, output_padding=1
            )
        else:
            self.pool = nn.Identity()
        if self.learned_sc:
            self.conv1x1: nn.Conv1d | None = nn.Conv1d(dim_in, dim_out, 1, 1, 0, bias=False)
        else:
            self.conv1x1 = None

    def load_from_dict(self, sd: dict[str, torch.Tensor], prefix: str) -> None:
        for name, conv in (("conv1", self.conv1), ("conv2", self.conv2)):
            w, b = _fold_weight_norm(sd, f"{prefix}.{name}")
            conv.weight.data.copy_(w)
            if b is not None and conv.bias is not None:
                conv.bias.data.copy_(b)
        self.norm1.load_from_dict(sd, f"{prefix}.norm1")
        self.norm2.load_from_dict(sd, f"{prefix}.norm2")
        if self.upsample and isinstance(self.pool, nn.ConvTranspose1d):
            w, b = _fold_weight_norm(sd, f"{prefix}.pool")
            self.pool.weight.data.copy_(w)
            if b is not None and self.pool.bias is not None:
                self.pool.bias.data.copy_(b)
        if self.conv1x1 is not None:
            w, _ = _fold_weight_norm(sd, f"{prefix}.conv1x1")
            self.conv1x1.weight.data.copy_(w)

    def forward(self, x: torch.Tensor, s: torch.Tensor, valid_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out_len = valid_len * 2 if self.upsample else valid_len

        sc = F.interpolate(x, scale_factor=2, mode="nearest") if self.upsample else x
        if self.conv1x1 is not None:
            sc = self.conv1x1(sc)
        sc = _mask_time_3d(sc, out_len)

        h = F.leaky_relu(self.norm1(x, s, valid_len), negative_slope=0.2)
        h = _mask_time_3d(h, valid_len)
        if self.upsample:
            h = self.pool(h)
            h = _mask_time_3d(h, out_len)
        h = self.conv1(h)
        h = F.leaky_relu(self.norm2(h, s, out_len), negative_slope=0.2)
        h = _mask_time_3d(h, out_len)
        h = self.conv2(h)
        h = _mask_time_3d(h, out_len)

        out = (h + sc) * math.sqrt(0.5)
        return out, out_len


class StaticProsodyPredictor(nn.Module):
    """Duration, F0 pitch, and energy predictor with static alignment support."""

    def __init__(self, style_dim: int, d_hid: int, nlayers: int, max_dur: int) -> None:
        super().__init__()
        self.style_dim = style_dim
        self.d_hid = d_hid
        self.dur_lstms = nn.ModuleList([StaticBiLSTM(d_hid + style_dim, d_hid // 2) for _ in range(nlayers)])
        self.dur_norms = nn.ModuleList([AdaLayerNorm(style_dim, d_hid) for _ in range(nlayers)])
        self.lstm = StaticBiLSTM(d_hid + style_dim, d_hid // 2)
        self.duration_proj = nn.Linear(d_hid, max_dur)

        self.shared = StaticBiLSTM(d_hid + style_dim, d_hid // 2)
        self.f0_blocks = nn.ModuleList(
            [
                MaskedAdainResBlk1d(d_hid, d_hid, style_dim, upsample=False),
                MaskedAdainResBlk1d(d_hid, d_hid // 2, style_dim, upsample=True),
                MaskedAdainResBlk1d(d_hid // 2, d_hid // 2, style_dim, upsample=False),
            ]
        )
        self.n_blocks = nn.ModuleList(
            [
                MaskedAdainResBlk1d(d_hid, d_hid, style_dim, upsample=False),
                MaskedAdainResBlk1d(d_hid, d_hid // 2, style_dim, upsample=True),
                MaskedAdainResBlk1d(d_hid // 2, d_hid // 2, style_dim, upsample=False),
            ]
        )
        self.f0_proj = nn.Conv1d(d_hid // 2, 1, 1, 1, 0)
        self.n_proj = nn.Conv1d(d_hid // 2, 1, 1, 1, 0)

    def load_weights(self, raw_sd: dict[str, torch.Tensor]) -> None:
        sd = _strip_module_prefix(raw_sd)
        for idx, (blstm, anorm) in enumerate(zip(self.dur_lstms, self.dur_norms, strict=True)):
            blstm.load_from_bilstm_dict(sd, f"text_encoder.lstms.{2 * idx}")
            anorm.fc.weight.data.copy_(sd[f"text_encoder.lstms.{2 * idx + 1}.fc.weight"])
            anorm.fc.bias.data.copy_(sd[f"text_encoder.lstms.{2 * idx + 1}.fc.bias"])
        self.lstm.load_from_bilstm_dict(sd, "lstm")
        self.duration_proj.weight.data.copy_(sd["duration_proj.linear_layer.weight"])
        self.duration_proj.bias.data.copy_(sd["duration_proj.linear_layer.bias"])
        self.shared.load_from_bilstm_dict(sd, "shared")
        for idx, blk in enumerate(self.f0_blocks):
            blk.load_from_dict(sd, f"F0.{idx}")
        for idx, blk in enumerate(self.n_blocks):
            blk.load_from_dict(sd, f"N.{idx}")
        self.f0_proj.weight.data.copy_(sd["F0_proj.weight"])
        self.f0_proj.bias.data.copy_(sd["F0_proj.bias"])
        self.n_proj.weight.data.copy_(sd["N_proj.weight"])
        self.n_proj.bias.data.copy_(sd["N_proj.bias"])

    def encode_duration(
        self,
        d_en: torch.Tensor,
        s_prosody: torch.Tensor,
        valid_tok_len: torch.Tensor,
        speed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `[B, T_tok, 640]` prosody features `d` and integer `[B, T_tok]` frame durations."""
        bsz, _, t_tok = d_en.shape
        s_exp = s_prosody.unsqueeze(-1).expand(bsz, self.style_dim, t_tok)
        x = _mask_time_3d(torch.cat([d_en, s_exp], dim=1), valid_tok_len)

        for blstm, anorm in zip(self.dur_lstms, self.dur_norms, strict=True):
            h = blstm(x.transpose(1, 2), valid_tok_len).transpose(1, 2)
            h = anorm(h, s_prosody)
            x = _mask_time_3d(torch.cat([h, s_exp], dim=1), valid_tok_len)

        d = x.transpose(1, 2)  # [B, T_tok, 640]
        dur_h = self.lstm(d, valid_tok_len)
        dur_logits = self.duration_proj(dur_h).float()
        speed_clamped = speed.float().clamp(0.5, 2.0).view(bsz, 1)
        dur_frames = torch.sigmoid(dur_logits).sum(dim=-1) / speed_clamped

        pos = torch.arange(t_tok, device=d_en.device, dtype=torch.int64).unsqueeze(0)
        pred_dur = torch.where(
            pos < valid_tok_len.view(bsz, 1),
            torch.round(dur_frames).clamp(min=1.0).to(torch.int64),
            torch.zeros((bsz, t_tok), device=d_en.device, dtype=torch.int64),
        )
        return d, pred_dur

    def predict_f0_n(
        self,
        en: torch.Tensor,
        s_prosody: torch.Tensor,
        valid_mel_len: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict 2x-upsampled F0 and N curves `[B, 2 * T_mel]` over `valid_mel_len`."""
        target_dtype = self.shared.fwd_lstm.weight_ih_l0.dtype
        en_t = en.to(target_dtype)
        s_t = s_prosody.to(target_dtype)
        x = self.shared(en_t.transpose(1, 2), valid_mel_len).transpose(1, 2)
        f0, f0_len = x, valid_mel_len
        for blk in self.f0_blocks:
            f0, f0_len = blk(f0, s_t, f0_len)
        f0_curve = _mask_time_3d(self.f0_proj(f0), f0_len).squeeze(1)

        n_feat, n_len = x, valid_mel_len
        for blk in self.n_blocks:
            n_feat, n_len = blk(n_feat, s_t, n_len)
        n_curve = _mask_time_3d(self.n_proj(n_feat), n_len).squeeze(1)
        return f0_curve, n_curve


class MaskedAdaINResBlock1(nn.Module):
    """ISTFTNet dilated Snake1D + AdaIN residual block."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: tuple[int, ...],
        style_dim: int,
    ) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=d,
                    padding=(kernel_size * d - d) // 2,
                )
                for d in dilation
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=(kernel_size - 1) // 2)
                for _ in dilation
            ]
        )
        self.adain1 = nn.ModuleList([MaskedAdaIN1d(style_dim, channels) for _ in dilation])
        self.adain2 = nn.ModuleList([MaskedAdaIN1d(style_dim, channels) for _ in dilation])
        self.alpha1 = nn.ParameterList([nn.Parameter(torch.ones(1, channels, 1)) for _ in dilation])
        self.alpha2 = nn.ParameterList([nn.Parameter(torch.ones(1, channels, 1)) for _ in dilation])

    def load_from_dict(self, sd: dict[str, torch.Tensor], prefix: str) -> None:
        for idx in range(len(self.convs1)):
            w1, b1 = _fold_weight_norm(sd, f"{prefix}.convs1.{idx}")
            self.convs1[idx].weight.data.copy_(w1)
            if b1 is not None and self.convs1[idx].bias is not None:
                self.convs1[idx].bias.data.copy_(b1)

            w2, b2 = _fold_weight_norm(sd, f"{prefix}.convs2.{idx}")
            self.convs2[idx].weight.data.copy_(w2)
            if b2 is not None and self.convs2[idx].bias is not None:
                self.convs2[idx].bias.data.copy_(b2)

            self.adain1[idx].load_from_dict(sd, f"{prefix}.adain1.{idx}")
            self.adain2[idx].load_from_dict(sd, f"{prefix}.adain2.{idx}")
            self.alpha1[idx].data.copy_(sd[f"{prefix}.alpha1.{idx}"])
            self.alpha2[idx].data.copy_(sd[f"{prefix}.alpha2.{idx}"])

    @staticmethod
    def _snake1d(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        af = alpha.float()
        return (xf + (torch.sin(af * xf) ** 2) / af).to(x.dtype)

    def forward(self, x: torch.Tensor, s: torch.Tensor, valid_len: torch.Tensor) -> torch.Tensor:
        for c1, c2, n1, n2, a1, a2 in zip(
            self.convs1, self.convs2, self.adain1, self.adain2, self.alpha1, self.alpha2, strict=True
        ):
            xt = self._snake1d(n1(x, s, valid_len), a1)
            xt = _mask_time_3d(xt, valid_len)
            xt = c1(xt)
            xt = self._snake1d(n2(xt, s, valid_len), a2)
            xt = _mask_time_3d(xt, valid_len)
            xt = _mask_time_3d(c2(xt), valid_len)
            x = x + xt
        return x


class ExactConvSTFT(nn.Module):
    """Exact 20-point Hann STFT/iSTFT via `F.conv1d` and `F.conv_transpose1d` without complex tensors."""

    def __init__(self, n_fft: int = 20, hop_length: int = 5) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.freq_bins = n_fft // 2 + 1

        win = torch.hann_window(n_fft, periodic=True, dtype=torch.float64)
        n = torch.arange(n_fft, dtype=torch.float64)
        k = torch.arange(self.freq_bins, dtype=torch.float64)
        ang = 2.0 * math.pi * torch.outer(k, n) / float(n_fft)

        fwd_real = (torch.cos(ang) * win).to(torch.float32).unsqueeze(1)
        fwd_imag = (-torch.sin(ang) * win).to(torch.float32).unsqueeze(1)
        fwd_imag[0].zero_()
        if n_fft % 2 == 0:
            fwd_imag[-1].zero_()

        scale = torch.ones((self.freq_bins, 1), dtype=torch.float64)
        scale[1:-1] = 2.0
        bwd_real = (torch.cos(ang) * scale * win / float(n_fft)).to(torch.float32).unsqueeze(1)
        bwd_imag = (torch.sin(ang) * scale * win / float(n_fft)).to(torch.float32).unsqueeze(1)
        bwd_imag[0].zero_()
        if n_fft % 2 == 0:
            bwd_imag[-1].zero_()
        win_sq = (win * win).to(torch.float32).view(1, 1, n_fft)

        self.register_buffer("fwd_real", fwd_real)
        self.register_buffer("fwd_imag", fwd_imag)
        self.register_buffer("bwd_real", bwd_real)
        self.register_buffer("bwd_imag", bwd_imag)
        self.register_buffer("win_sq", win_sq)

    def transform(self, waveform: torch.Tensor, valid_samples: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        pad = self.n_fft // 2
        wf = waveform.float()
        if valid_samples is not None:
            bsz, t_cap = wf.shape
            wf_ext = F.pad(wf, (0, pad))
            r_off = torch.arange(pad, device=wf.device, dtype=torch.int64).unsqueeze(0)
            vs = valid_samples.view(bsz, 1).clamp(pad + 1, t_cap)
            src_idx = (vs - 2 - r_off).clamp(0, t_cap - 1)
            dst_idx = (vs + r_off).clamp(0, t_cap + pad - 1)
            wf_ext = wf_ext.scatter(1, dst_idx, wf.gather(1, src_idx))
            xp = F.pad(wf_ext.unsqueeze(1), (pad, 0), mode="reflect")
        else:
            xp = F.pad(wf.unsqueeze(1), (pad, pad), mode="reflect")
        re = F.conv1d(xp, self.fwd_real, stride=self.hop_length)
        im = F.conv1d(xp, self.fwd_imag, stride=self.hop_length)
        # Canonicalize IEEE -0.0 on real-only DC/Nyquist bins so atan2(-0.0, -x) matches rfft (+pi).
        im = torch.where(im == 0.0, torch.zeros_like(im), im)
        mag = torch.sqrt(re * re + im * im)
        phase = torch.atan2(im, re)
        return mag, phase

    def inverse(self, magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        pad = self.n_fft // 2
        mag_f = magnitude.float()
        ph_f = phase.float()
        re = mag_f * torch.cos(ph_f)
        im = mag_f * torch.sin(ph_f)
        y = F.conv_transpose1d(re, self.bwd_real, stride=self.hop_length) - F.conv_transpose1d(
            im, self.bwd_imag, stride=self.hop_length
        )
        ones = torch.ones((1, 1, mag_f.shape[-1]), device=mag_f.device, dtype=torch.float32)
        env = F.conv_transpose1d(ones, self.win_sq, stride=self.hop_length)
        return y[:, :, pad:-pad] / env[:, :, pad:-pad]


class StatelessSourceModuleHnNSF(nn.Module):
    """Harmonic-plus-noise neural source filter with stateless request-seeded excitation."""

    def __init__(
        self,
        sampling_rate: int,
        upsample_scale: int,
        harmonic_num: int = 8,
        sine_amp: float = 0.1,
        add_noise_std: float = 0.003,
        voiced_threshold: float = 10.0,
    ) -> None:
        super().__init__()
        self.sampling_rate = sampling_rate
        self.upsample_scale = upsample_scale
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.sine_amp = sine_amp
        self.noise_std = add_noise_std
        self.voiced_threshold = voiced_threshold

        self.register_buffer(
            "harmonics",
            torch.arange(1, self.dim + 1, dtype=torch.float32).view(1, 1, self.dim),
        )
        self.l_linear = nn.Linear(self.dim, 1)

    def forward(
        self,
        f0_upsampled: torch.Tensor,
        valid_samples: torch.Tensor,
        seed_bits: torch.Tensor,
        *,
        noise_override: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # f0_upsampled: [B, T_samples, 1] float32
        bsz, t_samp, _ = f0_upsampled.shape
        s_idx = torch.arange(t_samp, device=f0_upsampled.device, dtype=torch.int64).view(1, t_samp, 1)
        valid_mask = s_idx < valid_samples.view(bsz, 1, 1)
        f0_clean = torch.where(valid_mask, f0_upsampled.float(), torch.zeros_like(f0_upsampled, dtype=torch.float32))

        fn = f0_clean * self.harmonics  # [B, T_samples, 9]
        rad_values = torch.remainder(fn / float(self.sampling_rate), 1.0)

        if noise_override is not None:
            rand_ini, gauss_noise = noise_override
        else:
            rand_ini, gauss_noise = _stateless_normal_and_phase(
                seed_bits, t_samp, self.dim, f0_upsampled.device
            )

        # Add initial harmonic phase at sample 0 only, keeping padded region >= valid_samples strictly 0.
        is_first = s_idx == 0
        rad_values = torch.where(is_first & valid_mask, rad_values + rand_ini.unsqueeze(1), rad_values)
        rad_down = F.interpolate(
            rad_values.transpose(1, 2),
            scale_factor=1.0 / float(self.upsample_scale),
            mode="linear",
        ).transpose(1, 2)
        phase_low = torch.cumsum(rad_down, dim=1) * (2.0 * math.pi)
        phase = F.interpolate(
            phase_low.transpose(1, 2) * float(self.upsample_scale),
            scale_factor=float(self.upsample_scale),
            mode="linear",
        ).transpose(1, 2)
        sine_waves = torch.sin(phase) * self.sine_amp

        uv = (f0_clean > self.voiced_threshold).to(torch.float32)
        noise_amp = uv * self.noise_std + (1.0 - uv) * (self.sine_amp / 3.0)
        exc = sine_waves * uv + noise_amp * gauss_noise
        exc = torch.where(valid_mask, exc, torch.zeros_like(exc))

        merged = torch.tanh(F.linear(exc, self.l_linear.weight.float(), self.l_linear.bias.float()))
        return merged.transpose(1, 2).squeeze(1)  # [B, T_samples] float32


class StaticIstftGenerator(nn.Module):
    """Static-shape ISTFTNet waveform generator (`24 kHz` mono PCM)."""

    def __init__(self, style_dim: int, cfg: IstftNetConfig) -> None:
        super().__init__()
        self.num_kernels = len(cfg.resblock_kernel_sizes)
        self.num_upsamples = len(cfg.upsample_rates)
        self.upsample_rates = cfg.upsample_rates
        self.post_n_fft = cfg.gen_istft_n_fft
        self.total_f0_upsample = math.prod(cfg.upsample_rates) * cfg.gen_istft_hop_size  # 300

        self.m_source = StatelessSourceModuleHnNSF(
            sampling_rate=SAMPLE_RATE,
            upsample_scale=self.total_f0_upsample,
            harmonic_num=8,
            voiced_threshold=10.0,
        )
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        self.noise_convs = nn.ModuleList()
        self.noise_res = nn.ModuleList()

        for i, (u, k) in enumerate(zip(cfg.upsample_rates, cfg.upsample_kernel_sizes, strict=True)):
            c_in = cfg.upsample_initial_channel // (2**i)
            c_cur = cfg.upsample_initial_channel // (2 ** (i + 1))
            self.ups.append(nn.ConvTranspose1d(c_in, c_cur, k, u, padding=(k - u) // 2))
            for rk, rd in zip(cfg.resblock_kernel_sizes, cfg.resblock_dilation_sizes, strict=True):
                self.resblocks.append(MaskedAdaINResBlock1(c_cur, rk, rd, style_dim))
            if i + 1 < len(cfg.upsample_rates):
                stride_f0 = math.prod(cfg.upsample_rates[i + 1 :])
                self.noise_convs.append(
                    nn.Conv1d(
                        cfg.gen_istft_n_fft + 2,
                        c_cur,
                        kernel_size=stride_f0 * 2,
                        stride=stride_f0,
                        padding=(stride_f0 + 1) // 2,
                    )
                )
                self.noise_res.append(MaskedAdaINResBlock1(c_cur, 7, (1, 3, 5), style_dim))
            else:
                self.noise_convs.append(nn.Conv1d(cfg.gen_istft_n_fft + 2, c_cur, kernel_size=1))
                self.noise_res.append(MaskedAdaINResBlock1(c_cur, 11, (1, 3, 5), style_dim))

        final_ch = cfg.upsample_initial_channel // (2 ** len(cfg.upsample_rates))
        self.conv_post = nn.Conv1d(final_ch, self.post_n_fft + 2, 7, 1, padding=3)
        self.stft = ExactConvSTFT(n_fft=cfg.gen_istft_n_fft, hop_length=cfg.gen_istft_hop_size)

    def load_from_dict(self, sd: dict[str, torch.Tensor], prefix: str) -> None:
        self.m_source.l_linear.weight.data.copy_(sd[f"{prefix}.m_source.l_linear.weight"])
        self.m_source.l_linear.bias.data.copy_(sd[f"{prefix}.m_source.l_linear.bias"])
        for i, up in enumerate(self.ups):
            w, b = _fold_weight_norm(sd, f"{prefix}.ups.{i}")
            up.weight.data.copy_(w)
            if b is not None and up.bias is not None:
                up.bias.data.copy_(b)
            self.noise_convs[i].weight.data.copy_(sd[f"{prefix}.noise_convs.{i}.weight"])
            self.noise_convs[i].bias.data.copy_(sd[f"{prefix}.noise_convs.{i}.bias"])
            self.noise_res[i].load_from_dict(sd, f"{prefix}.noise_res.{i}")
        for idx, rb in enumerate(self.resblocks):
            rb.load_from_dict(sd, f"{prefix}.resblocks.{idx}")
        wp, bp = _fold_weight_norm(sd, f"{prefix}.conv_post")
        self.conv_post.weight.data.copy_(wp)
        if bp is not None and self.conv_post.bias is not None:
            self.conv_post.bias.data.copy_(bp)

    def forward(
        self,
        x: torch.Tensor,
        s_decoder: torch.Tensor,
        f0_curve: torch.Tensor,
        valid_len_2x: torch.Tensor,
        seed_bits: torch.Tensor,
        *,
        noise_override: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        valid_samples = valid_len_2x * self.total_f0_upsample
        f0_up = F.interpolate(
            f0_curve.float().unsqueeze(1),
            scale_factor=float(self.total_f0_upsample),
            mode="nearest",
        ).transpose(1, 2)
        har_source = self.m_source(f0_up, valid_samples, seed_bits, noise_override=noise_override)
        har_spec, har_phase = self.stft.transform(har_source, valid_samples=valid_samples)
        har = torch.cat([har_spec, har_phase], dim=1).to(x.dtype)

        cur_len = valid_len_2x
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, negative_slope=0.1)
            x = _mask_time_3d(x, cur_len)
            cur_len = cur_len * self.upsample_rates[i]
            stage_len = cur_len + 1 if i == self.num_upsamples - 1 else cur_len

            har_masked = _mask_time_3d(har, valid_len_2x * 60 + 1)
            x_source = _mask_time_3d(self.noise_convs[i](har_masked), stage_len)
            x_source = self.noise_res[i](x_source, s_decoder, stage_len)

            x = self.ups[i](x)
            x = _mask_time_3d(x, cur_len)
            if i == self.num_upsamples - 1:
                x = F.pad(x, (1, 0), mode="reflect")
            x = _mask_time_3d(x + x_source, stage_len)

            xs = self.resblocks[i * self.num_kernels](x, s_decoder, stage_len)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x, s_decoder, stage_len)
            x = xs * (1.0 / float(self.num_kernels))
            cur_len = stage_len

        x = _mask_time_3d(F.leaky_relu(x, negative_slope=0.01), cur_len)
        x_post = _mask_time_3d(self.conv_post(x), cur_len).float()
        n_bins = self.post_n_fft // 2 + 1
        spec = _mask_time_3d(torch.exp(x_post[:, :n_bins, :].clamp(max=20.0)), cur_len)
        phase = _mask_time_3d(torch.sin(x_post[:, n_bins:, :]), cur_len)
        wav = self.stft.inverse(spec, phase).squeeze(1)  # [B, T_samples]
        s_idx = torch.arange(wav.shape[-1], device=wav.device, dtype=torch.int64).unsqueeze(0)
        return torch.where(s_idx < valid_samples.view(-1, 1), wav, torch.zeros_like(wav))


class StaticKokoroDecoder(nn.Module):
    """StyleTTS 2 acoustic decoder + ISTFTNet 24 kHz waveform generator."""

    def __init__(self, dim_in: int, style_dim: int, cfg: IstftNetConfig) -> None:
        super().__init__()
        self.encode = MaskedAdainResBlk1d(dim_in + 2, 1024, style_dim, upsample=False)
        self.decode = nn.ModuleList(
            [
                MaskedAdainResBlk1d(1024 + 2 + 64, 1024, style_dim, upsample=False),
                MaskedAdainResBlk1d(1024 + 2 + 64, 1024, style_dim, upsample=False),
                MaskedAdainResBlk1d(1024 + 2 + 64, 1024, style_dim, upsample=False),
                MaskedAdainResBlk1d(1024 + 2 + 64, 512, style_dim, upsample=True),
            ]
        )
        self.f0_conv = nn.Conv1d(1, 1, kernel_size=3, stride=2, groups=1, padding=1)
        self.n_conv = nn.Conv1d(1, 1, kernel_size=3, stride=2, groups=1, padding=1)
        self.asr_res = nn.Conv1d(512, 64, kernel_size=1)
        self.generator = StaticIstftGenerator(style_dim, cfg)

    def load_weights(self, raw_sd: dict[str, torch.Tensor]) -> None:
        sd = _strip_module_prefix(raw_sd)
        self.encode.load_from_dict(sd, "encode")
        for idx, blk in enumerate(self.decode):
            blk.load_from_dict(sd, f"decode.{idx}")
        for name, conv in (("F0_conv", self.f0_conv), ("N_conv", self.n_conv), ("asr_res.0", self.asr_res)):
            w, b = _fold_weight_norm(sd, name)
            conv.weight.data.copy_(w)
            if b is not None and conv.bias is not None:
                conv.bias.data.copy_(b)
        self.generator.load_from_dict(sd, "generator")

    def forward(
        self,
        asr: torch.Tensor,
        f0_curve: torch.Tensor,
        n_curve: torch.Tensor,
        s_decoder: torch.Tensor,
        valid_mel_len: torch.Tensor,
        seed_bits: torch.Tensor,
        *,
        noise_override: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        dec_dtype = self.f0_conv.weight.dtype
        asr = asr.to(dec_dtype)
        f0_curve = f0_curve.to(dec_dtype)
        n_curve = n_curve.to(dec_dtype)
        s_decoder = s_decoder.to(dec_dtype)
        f0_ds = _mask_time_3d(self.f0_conv(f0_curve.unsqueeze(1)), valid_mel_len)
        n_ds = _mask_time_3d(self.n_conv(n_curve.unsqueeze(1)), valid_mel_len)
        x, cur_len = self.encode(torch.cat([asr, f0_ds, n_ds], dim=1), s_decoder, valid_mel_len)
        asr_r = _mask_time_3d(self.asr_res(asr), valid_mel_len)
        res = True
        for blk in self.decode:
            if res:
                x = torch.cat([x, asr_r, f0_ds, n_ds], dim=1)
            x, cur_len = blk(x, s_decoder, cur_len)
            if blk.upsample:
                res = False
        return self.generator(x, s_decoder, f0_curve, cur_len, seed_bits, noise_override=noise_override)


class PreparedKokoroModel(nn.Module):
    """Complete CUDA-graph-capturable Kokoro-82M TTS module with embedded 54-voice style table."""

    def __init__(
        self,
        cfg: KokoroConfig,
        *,
        num_voices: int,
        max_mel_frames: int = 1_200,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_voices = num_voices
        self.max_tokens = cfg.plbert.max_position_embeddings  # 512
        self.max_mel_frames = max_mel_frames

        self.bert = StaticCustomAlbert(cfg.plbert)
        self.bert_encoder: nn.Module = nn.Linear(cfg.plbert.hidden_size, cfg.hidden_dim)
        self.predictor = StaticProsodyPredictor(
            style_dim=cfg.style_dim,
            d_hid=cfg.hidden_dim,
            nlayers=cfg.n_layer,
            max_dur=cfg.max_dur,
        )
        self.text_encoder = StaticTextEncoder(
            channels=cfg.hidden_dim,
            kernel_size=cfg.text_encoder_kernel_size,
            depth=cfg.n_layer,
            n_symbols=cfg.n_token,
        )
        self.decoder = StaticKokoroDecoder(
            dim_in=cfg.hidden_dim,
            style_dim=cfg.style_dim,
            cfg=cfg.istftnet,
        )
        self.voice_table = nn.Parameter(
            torch.zeros((num_voices, VOICE_CONTEXT_LEN, cfg.style_dim * 2)),
            requires_grad=False,
        )

    def load_checkpoint(
        self,
        snapshot: str | Path,
        voice_names: tuple[str, ...],
    ) -> None:
        """Load `kokoro-v1_0.pth` and all `voices/<name>.pt` style packs on CPU."""
        snap = Path(snapshot)
        pth_path = snap / "kokoro-v1_0.pth"
        if not pth_path.is_file():
            raise FileNotFoundError(f"Kokoro-82M checkpoint {snap} is missing kokoro-v1_0.pth")
        ckpt = torch.load(pth_path, map_location="cpu", weights_only=True)
        self.bert.load_weights(ckpt["bert"])
        be_sd = _strip_module_prefix(ckpt["bert_encoder"])
        self.bert_encoder.weight.data.copy_(be_sd["weight"])
        self.bert_encoder.bias.data.copy_(be_sd["bias"])
        self.predictor.load_weights(ckpt["predictor"])
        self.text_encoder.load_weights(ckpt["text_encoder"])
        self.decoder.load_weights(ckpt["decoder"])
        del ckpt

        if len(voice_names) != self.num_voices:
            raise ValueError(f"expected {self.num_voices} voice names, got {len(voice_names)}")
        voices_dir = snap / "voices"
        for idx, name in enumerate(voice_names):
            vp = voices_dir / f"{name}.pt"
            if not vp.is_file():
                raise FileNotFoundError(f"Kokoro-82M voice pack {vp} not found")
            pack = torch.load(vp, map_location="cpu", weights_only=True)
            if pack.ndim == 3 and pack.shape[1] == 1:
                pack = pack.squeeze(1)
            if tuple(pack.shape) != (VOICE_CONTEXT_LEN, self.cfg.style_dim * 2):
                raise ValueError(f"unexpected shape {tuple(pack.shape)} in {vp}")
            self.voice_table.data[idx].copy_(pack.float())

    def quantize_mxfp8_online(
        self,
        *,
        device: torch.device,
        allocate: Callable[..., torch.Tensor] | None = None,
    ) -> int:
        """Replace every 128-aligned `nn.Linear` (`in % 128 == 0` and `out % 128 == 0`) with `KokoroMxfp8Linear`."""
        total_mxfp8_bytes = 0

        def _convert_children(parent: nn.Module) -> None:
            nonlocal total_mxfp8_bytes
            for child_name, child in list(parent.named_children()):
                if (
                    isinstance(child, nn.Linear)
                    and child.in_features % 128 == 0
                    and child.out_features % 128 == 0
                ):
                    q_mod, q_bytes = KokoroMxfp8Linear.from_linear(
                        child,
                        device=device,
                        allocate=allocate,
                    )
                    setattr(parent, child_name, q_mod)
                    total_mxfp8_bytes += q_bytes
                else:
                    _convert_children(child)

        _convert_children(self)
        return total_mxfp8_bytes

    def materialize_on_device(
        self,
        *,
        device: torch.device,
        quantization: str = "bf16",
        allocate: Callable[..., torch.Tensor] | None = None,
    ) -> int:
        """Move weights and numeric buffers into persistent GPU storage (`bf16` or `mxfp8`).

        Encoder, duration, and 54-voice style embeddings materialize in BF16 (with
        all 128-aligned linears quantized online to `KokoroMxfp8Linear` when
        `quantization == "mxfp8"`), while F0/N pitch-energy and ISTFTNet vocoder
        convolutions materialize in FP32 to preserve harmonic phase fidelity.
        """
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        if quantization not in ("bf16", "mxfp8"):
            raise ValueError(f"unsupported Kokoro quantization {quantization!r}; expected 'bf16' or 'mxfp8'")

        weights_bytes = 0
        if quantization == "mxfp8":
            weights_bytes += self.quantize_mxfp8_online(device=device, allocate=allocate)

        for prefix, param in self.named_parameters():
            if param.device == device and param.dtype == torch.bfloat16 and quantization == "mxfp8":
                # Bias tensor already allocated on `device` during `quantize_mxfp8_online`.
                continue
            is_vocoder = prefix.startswith(
                (
                    "decoder.",
                    "predictor.shared.",
                    "predictor.f0_blocks.",
                    "predictor.n_blocks.",
                    "predictor.f0_proj.",
                    "predictor.n_proj.",
                )
            )
            target_dtype = torch.float32 if is_vocoder else torch.bfloat16
            if allocate is not None:
                dst = allocate(param.shape, target_dtype, device)
                dst.copy_(param.detach().to(target_dtype))
                param.data = dst
            else:
                param.data = param.detach().to(device=device, dtype=target_dtype)
            weights_bytes += param.numel() * param.element_size()

        for submod in self.modules():
            for buf_name, buf in list(submod._buffers.items()):
                if buf is None or buf_name in ("values", "scale_mma"):
                    continue
                target_dtype = torch.float32 if buf.is_floating_point() else buf.dtype
                if allocate is not None:
                    moved = allocate(buf.shape, target_dtype, device)
                    moved.copy_(buf.detach().to(target_dtype))
                else:
                    moved = buf.detach().to(device=device, dtype=target_dtype)
                record_numeric_tensor(moved)
                submod._buffers[buf_name] = moved

        self.eval().requires_grad_(False)
        return weights_bytes

    def warm_mxfp8(self, *, device: torch.device) -> None:
        """Prepare all `b12x` blockscaled MXFP8 GEMM plans (`M = 512` and `M = 1`) before CUDA graph capture."""
        seen_shapes: set[tuple[int, int, int]] = set()
        for prefix, mod in self.named_modules():
            if isinstance(mod, KokoroMxfp8Linear):
                m_rows = self.max_tokens if prefix.startswith(("bert.", "bert_encoder")) else 1
                key = (m_rows, mod.in_features, mod.out_features)
                if key in seen_shapes:
                    continue
                seen_shapes.add(key)
                dummy = torch.zeros((m_rows, mod.in_features), device=device, dtype=torch.bfloat16)
                _ = mod(dummy)

    def synthesize(
        self,
        padded_input_ids: torch.Tensor,
        valid_tok_len: torch.Tensor,
        voice_index: torch.Tensor,
        speed: torch.Tensor,
        seed_bits: torch.Tensor,
        *,
        noise_override: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Synthesize `[1, max_mel_frames * 600]` 24 kHz float32 PCM + `total_samples` + `pred_dur`.

        `padded_input_ids` (`[1, 512]`, int64) holds `[0, *phoneme_ids[:L_p], 0, 0, ...]`
        with `valid_tok_len = L_p + 2` (`3 <= valid_tok_len <= 512`).
        """
        v_idx = voice_index.view(1).long().clamp(0, self.num_voices - 1)
        phoneme_len = (valid_tok_len.view(1).long() - 2).clamp(1, VOICE_CONTEXT_LEN)
        style_pos = (phoneme_len - 1).clamp(0, VOICE_CONTEXT_LEN - 1)
        voice_pack = self.voice_table.index_select(0, v_idx).squeeze(0)  # [510, 256]
        ref_s = voice_pack.index_select(0, style_pos)  # [1, 256]
        s_decoder = ref_s[:, : self.cfg.style_dim]
        s_prosody = ref_s[:, self.cfg.style_dim :]

        bert_h = self.bert(padded_input_ids, valid_tok_len)
        d_en = _mask_time_3d(self.bert_encoder(bert_h).transpose(1, 2), valid_tok_len)

        d, pred_dur = self.predictor.encode_duration(d_en, s_prosody, valid_tok_len, speed)

        # Zero-host-sync cumulative-duration alignment matrix `[1, 512, max_mel_frames]`.
        cum_end = torch.cumsum(pred_dur, dim=-1)  # [1, 512]
        cum_start = cum_end - pred_dur
        total_mel_frames = pred_dur.sum(dim=-1).clamp(1, self.max_mel_frames)  # [1]

        f_pos = torch.arange(self.max_mel_frames, device=padded_input_ids.device, dtype=torch.int64).view(
            1, 1, self.max_mel_frames
        )
        aln = ((f_pos >= cum_start.unsqueeze(-1)) & (f_pos < cum_end.unsqueeze(-1))).to(d.dtype)

        en = _mask_time_3d(torch.bmm(d.transpose(1, 2), aln), total_mel_frames)
        f0_curve, n_curve = self.predictor.predict_f0_n(en, s_prosody, total_mel_frames)

        t_en = self.text_encoder(padded_input_ids, valid_tok_len)
        asr = _mask_time_3d(torch.bmm(t_en, aln), total_mel_frames)

        waveform = self.decoder(
            asr,
            f0_curve,
            n_curve,
            s_decoder,
            total_mel_frames,
            seed_bits,
            noise_override=noise_override,
        )
        total_samples = total_mel_frames * SAMPLES_PER_MEL_FRAME
        return waveform, total_samples, pred_dur
