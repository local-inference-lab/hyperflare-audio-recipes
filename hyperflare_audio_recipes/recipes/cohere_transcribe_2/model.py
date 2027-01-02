# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static, CUDA-graph-safe PyTorch implementation of Cohere Transcribe 2 (2B and Nano).

Implements the cuFFT-free float32 Hann-DFT and Slaney log-mel frontend, masked
three-stage depthwise-separable Conv2d subsampling (`cudnn=False`), FastConformer
encoder blocks with folded BatchNorm affine parameters and per-head QK RMSNorm
before RoPE, encoder-to-decoder bridge projection, pre-projected cross-attention
KV caches, and autoregressive GQA text decoding with tied input/output embeddings.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from ..qwen3_tts.model import _slaney_mel_filterbank
from .config import CohereTranscribe2Config
from .recipe import (
    COHERE_HOP_LENGTH,
    COHERE_MAX_ENCODER_FRAMES,
    COHERE_MAX_MEL_FRAMES,
    COHERE_MAX_SAMPLES,
    COHERE_N_FFT,
    COHERE_NUM_MEL_BINS,
    COHERE_PREEMPHASIS,
    COHERE_SAMPLE_RATE,
    COHERE_WIN_LENGTH,
)

_LOG_ZERO_GUARD = 2.0**-24
_MEL_NORM_EPS = 1e-5
_BATCH_NORM_EPS = 1e-5
_SUBSAMPLING_LEN_1 = (COHERE_MAX_MEL_FRAMES - 1) // 2 + 1
_SUBSAMPLING_LEN_2 = (_SUBSAMPLING_LEN_1 - 1) // 2 + 1
if (_SUBSAMPLING_LEN_2 - 1) // 2 + 1 != COHERE_MAX_ENCODER_FRAMES:
    raise ValueError("subsampling stage lengths must terminate at COHERE_MAX_ENCODER_FRAMES")


def is_ignored_checkpoint_key(key: str) -> bool:
    """Return True for auxiliary alignment head and featurizer checkpoint tensors."""
    return key.startswith(("aux_ctc.", "preprocessor.featurizer."))


def _expected_weight_shapes(cfg: CohereTranscribe2Config) -> dict[str, tuple[int, ...]]:
    """Return the exact checkpoint key-to-shape mapping for core ASR weights."""
    enc = cfg.encoder
    dec = cfg.decoder
    h_enc = enc.hidden_size
    i_enc = enc.intermediate_size
    d_enc = enc.head_dim
    c_sub = enc.subsampling_conv_channels
    k_sub = enc.subsampling_conv_kernel_size
    sub_out = c_sub * (enc.num_mel_bins // enc.subsampling_factor)

    shapes: dict[str, tuple[int, ...]] = {
        "encoder.pre_encode.conv.0.weight": (c_sub, 1, k_sub, k_sub),
        "encoder.pre_encode.conv.0.bias": (c_sub,),
        "encoder.pre_encode.conv.2.weight": (c_sub, 1, k_sub, k_sub),
        "encoder.pre_encode.conv.2.bias": (c_sub,),
        "encoder.pre_encode.conv.3.weight": (c_sub, c_sub, 1, 1),
        "encoder.pre_encode.conv.3.bias": (c_sub,),
        "encoder.pre_encode.conv.5.weight": (c_sub, 1, k_sub, k_sub),
        "encoder.pre_encode.conv.5.bias": (c_sub,),
        "encoder.pre_encode.conv.6.weight": (c_sub, c_sub, 1, 1),
        "encoder.pre_encode.conv.6.bias": (c_sub,),
        "encoder.pre_encode.out.weight": (h_enc, sub_out),
        "encoder.pre_encode.out.bias": (h_enc,),
    }

    for idx in range(enc.num_hidden_layers):
        lp = f"encoder.layers.{idx}"
        shapes[f"{lp}.norm_feed_forward1.weight"] = (h_enc,)
        for proj, shape in (
            ("gate_proj", (i_enc, h_enc)),
            ("up_proj", (i_enc, h_enc)),
            ("down_proj", (h_enc, i_enc)),
        ):
            shapes[f"{lp}.feed_forward1.{proj}.weight"] = shape
            if enc.mlp_bias:
                shapes[f"{lp}.feed_forward1.{proj}.bias"] = (shape[0],)

        shapes[f"{lp}.norm_self_att.weight"] = (h_enc,)
        for proj in ("linear_q", "linear_k", "linear_v"):
            shapes[f"{lp}.self_attn.{proj}.weight"] = (h_enc, h_enc)
            if enc.attention_bias:
                shapes[f"{lp}.self_attn.{proj}.bias"] = (h_enc,)
        if enc.qk_norm:
            shapes[f"{lp}.self_attn.q_norm.weight"] = (d_enc,)
            shapes[f"{lp}.self_attn.k_norm.weight"] = (d_enc,)
        shapes[f"{lp}.self_attn.linear_out.weight"] = (h_enc, h_enc)
        if enc.attention_output_bias:
            shapes[f"{lp}.self_attn.linear_out.bias"] = (h_enc,)

        shapes[f"{lp}.norm_conv.weight"] = (h_enc,)
        shapes[f"{lp}.conv.pointwise_conv1.weight"] = (2 * h_enc, h_enc, 1)
        shapes[f"{lp}.conv.depthwise_conv.weight"] = (h_enc, 1, enc.conv_kernel_size)
        shapes[f"{lp}.conv.pointwise_conv2.weight"] = (h_enc, h_enc, 1)
        if enc.convolution_bias:
            shapes[f"{lp}.conv.pointwise_conv1.bias"] = (2 * h_enc,)
            shapes[f"{lp}.conv.depthwise_conv.bias"] = (h_enc,)
            shapes[f"{lp}.conv.pointwise_conv2.bias"] = (h_enc,)
        shapes[f"{lp}.conv.batch_norm.weight"] = (h_enc,)
        shapes[f"{lp}.conv.batch_norm.bias"] = (h_enc,)
        shapes[f"{lp}.conv.batch_norm.running_mean"] = (h_enc,)
        shapes[f"{lp}.conv.batch_norm.running_var"] = (h_enc,)
        shapes[f"{lp}.conv.batch_norm.num_batches_tracked"] = ()

        shapes[f"{lp}.norm_feed_forward2.weight"] = (h_enc,)
        for proj, shape in (
            ("gate_proj", (i_enc, h_enc)),
            ("up_proj", (i_enc, h_enc)),
            ("down_proj", (h_enc, i_enc)),
        ):
            shapes[f"{lp}.feed_forward2.{proj}.weight"] = shape
            if enc.mlp_bias:
                shapes[f"{lp}.feed_forward2.{proj}.bias"] = (shape[0],)

    shapes["encoder.final_norm.weight"] = (h_enc,)

    h_dec = dec.hidden_size
    i_dec = dec.intermediate_size
    d_dec = dec.head_dim
    kv_dec = dec.num_key_value_heads * d_dec
    q_dec = dec.num_attention_heads * d_dec
    dp = "transf_decoder._decoder"

    shapes[f"{dp}.encoder_bridge.weight"] = (h_dec, h_enc)
    shapes[f"{dp}.embedding.token_embedding.weight"] = (dec.vocab_size, h_dec)
    shapes[f"{dp}.final_norm.weight"] = (h_dec,)

    for idx in range(dec.num_hidden_layers):
        lp = f"{dp}.layers.{idx}"
        shapes[f"{lp}.self_norm.weight"] = (h_dec,)
        for proj, out_dim in (
            ("q_proj", q_dec),
            ("k_proj", kv_dec),
            ("v_proj", kv_dec),
            ("o_proj", h_dec),
        ):
            shapes[f"{lp}.self_attention.{proj}.weight"] = (out_dim, h_dec)
            if dec.attention_bias:
                shapes[f"{lp}.self_attention.{proj}.bias"] = (out_dim,)
        shapes[f"{lp}.self_attention.q_norm.weight"] = (d_dec,)
        shapes[f"{lp}.self_attention.k_norm.weight"] = (d_dec,)

        shapes[f"{lp}.cross_norm.weight"] = (h_dec,)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[f"{lp}.cross_attention.{proj}.weight"] = (q_dec, h_dec)
            if dec.attention_bias:
                shapes[f"{lp}.cross_attention.{proj}.bias"] = (q_dec,)
        shapes[f"{lp}.cross_attention.q_norm.weight"] = (d_dec,)
        shapes[f"{lp}.cross_attention.k_norm.weight"] = (d_dec,)

        shapes[f"{lp}.ffn_norm.weight"] = (h_dec,)
        for proj, shape in (
            ("gate_proj", (i_dec, h_dec)),
            ("up_proj", (i_dec, h_dec)),
            ("down_proj", (h_dec, i_dec)),
        ):
            shapes[f"{lp}.ffn.{proj}.weight"] = shape
            if dec.mlp_bias:
                shapes[f"{lp}.ffn.{proj}.bias"] = (shape[0],)

    return shapes


def expected_core_weight_keys(cfg: CohereTranscribe2Config) -> frozenset[str]:
    """Return the exact set of required core checkpoint tensor keys for `cfg`."""
    return frozenset(_expected_weight_shapes(cfg).keys())


def _build_cohere_stft_basis(
    n_fft: int = COHERE_N_FFT,
    win_length: int = COHERE_WIN_LENGTH,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build `[n_fft, 2 * (n_fft // 2 + 1)]` FP32 symmetric-Hann real/imag DFT matrix."""
    if win_length > n_fft or (n_fft - win_length) % 2 != 0:
        raise ValueError(
            f"n_fft ({n_fft}) must be >= win_length ({win_length}) with an even difference"
        )
    pad_each = (n_fft - win_length) // 2
    win = torch.hann_window(win_length, periodic=False, device=device, dtype=torch.float32)
    win = F.pad(win, (pad_each, pad_each), mode="constant", value=0.0)
    n_freqs = n_fft // 2 + 1
    n_idx = torch.arange(n_fft, device=device, dtype=torch.float64).unsqueeze(1)
    k_idx = torch.arange(n_freqs, device=device, dtype=torch.float64).unsqueeze(0)
    angles = (-2.0 * math.pi / float(n_fft)) * (n_idx * k_idx)
    cos_b = angles.cos().to(torch.float32) * win.unsqueeze(1)
    sin_b = angles.sin().to(torch.float32) * win.unsqueeze(1)
    return torch.cat([cos_b, sin_b], dim=1).contiguous()


def _build_rope_tables(
    max_len: int,
    head_dim: int,
    theta: float,
    *,
    dtype: torch.dtype,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute `[max_len, head_dim]` cosine and sine rotary tables."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype).contiguous(), emb.sin().to(dtype).contiguous()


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


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
        .reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)
    )


def _next_subsampled_len(length: torch.Tensor) -> torch.Tensor:
    return torch.where(length > 0, (length - 1) // 2 + 1, torch.zeros_like(length))


class CohereRMSNorm(nn.Module):
    """FP32 variance RMSNorm matching `CohereAsrV2RMSNorm`."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        normed = (x * torch.rsqrt(variance + self.eps)).to(input_dtype)
        return self.weight * normed


class CohereSwiGLUMLP(nn.Module):
    """SiLU-gated feed-forward network used in encoder and decoder layers."""

    def __init__(self, hidden_size: int, intermediate_size: int, *, bias: bool) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class CohereSubsamplingConv2d(nn.Module):
    """Three-stage masked depthwise-separable Conv2d subsampling stem (`cudnn=False`)."""

    def __init__(self, cfg: CohereTranscribe2Config) -> None:
        super().__init__()
        enc = cfg.encoder
        if enc.subsampling_layers != 3:
            raise ValueError(
                f"Cohere Transcribe 2 subsampling expects 3 stages, got {enc.subsampling_layers}"
            )
        if enc.subsampling_act != "silu":
            raise ValueError(
                f"unsupported encoder subsampling activation {enc.subsampling_act!r}; expected 'silu'"
            )
        c_sub = enc.subsampling_conv_channels
        k_sub = enc.subsampling_conv_kernel_size
        stride = enc.subsampling_conv_stride
        padding = (k_sub - 1) // 2
        out_features = c_sub * (enc.num_mel_bins // enc.subsampling_factor)

        self.conv0 = nn.Conv2d(1, c_sub, kernel_size=k_sub, stride=stride, padding=padding)
        self.conv2 = nn.Conv2d(
            c_sub, c_sub, kernel_size=k_sub, stride=stride, padding=padding, groups=c_sub
        )
        self.conv3 = nn.Conv2d(c_sub, c_sub, kernel_size=1)
        self.conv5 = nn.Conv2d(
            c_sub, c_sub, kernel_size=k_sub, stride=stride, padding=padding, groups=c_sub
        )
        self.conv6 = nn.Conv2d(c_sub, c_sub, kernel_size=1)
        self.out = nn.Linear(out_features, enc.hidden_size, bias=True)

    def forward(
        self,
        mel_norm: torch.Tensor,
        mel_len: torch.Tensor,
        sub_arange_1: torch.Tensor,
        sub_arange_2: torch.Tensor,
        enc_arange: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        len1 = _next_subsampled_len(mel_len)
        len2 = _next_subsampled_len(len1)
        len3 = _next_subsampled_len(len2)

        mask1 = (sub_arange_1 < len1.unsqueeze(1)).view(1, 1, _SUBSAMPLING_LEN_1, 1)
        mask2 = (sub_arange_2 < len2.unsqueeze(1)).view(1, 1, _SUBSAMPLING_LEN_2, 1)
        mask3 = (enc_arange < len3.unsqueeze(1)).view(1, 1, COHERE_MAX_ENCODER_FRAMES, 1)

        # Disable cuDNN plans so CUDA graph capture retains no cuDNN workspace allocation.
        with torch.backends.cudnn.flags(enabled=False):
            h = self.conv0(mel_norm.unsqueeze(1))
            h = torch.where(mask1, h, torch.zeros_like(h))
            h = F.silu(h)

            h = self.conv2(h)
            h = torch.where(mask2, h, torch.zeros_like(h))
            h = self.conv3(h)
            h = torch.where(mask2, h, torch.zeros_like(h))
            h = F.silu(h)

            h = self.conv5(h)
            h = torch.where(mask3, h, torch.zeros_like(h))
            h = self.conv6(h)
            h = torch.where(mask3, h, torch.zeros_like(h))
            h = F.silu(h)

        h = h.transpose(1, 2).reshape(1, COHERE_MAX_ENCODER_FRAMES, -1)
        return self.out(h), len3


class CohereFastConformerSelfAttention(nn.Module):
    """Bidirectional self-attention with per-head QK RMSNorm applied before RoPE."""

    def __init__(self, cfg: CohereTranscribe2Config) -> None:
        super().__init__()
        enc = cfg.encoder
        self.num_heads = enc.num_attention_heads
        self.head_dim = enc.head_dim
        self.use_qk_norm = enc.qk_norm

        self.linear_q = nn.Linear(enc.hidden_size, enc.hidden_size, bias=enc.attention_bias)
        self.linear_k = nn.Linear(enc.hidden_size, enc.hidden_size, bias=enc.attention_bias)
        self.linear_v = nn.Linear(enc.hidden_size, enc.hidden_size, bias=enc.attention_bias)
        self.linear_out = nn.Linear(enc.hidden_size, enc.hidden_size, bias=enc.attention_output_bias)
        self.q_norm = CohereRMSNorm(enc.head_dim, enc.rms_norm_eps) if enc.qk_norm else None
        self.k_norm = CohereRMSNorm(enc.head_dim, enc.rms_norm_eps) if enc.qk_norm else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        q = self.linear_q(hidden_states).view(1, COHERE_MAX_ENCODER_FRAMES, self.num_heads, self.head_dim)
        k = self.linear_k(hidden_states).view(1, COHERE_MAX_ENCODER_FRAMES, self.num_heads, self.head_dim)
        v = self.linear_v(hidden_states).view(1, COHERE_MAX_ENCODER_FRAMES, self.num_heads, self.head_dim)
        if self.use_qk_norm and self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rope(q, k, rope_cos, rope_sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(1, COHERE_MAX_ENCODER_FRAMES, self.num_heads * self.head_dim)
        return self.linear_out(out)


class CohereFastConformerConvModule(nn.Module):
    """FastConformer convolution block with linear pointwise stages and folded BatchNorm."""

    def __init__(self, cfg: CohereTranscribe2Config) -> None:
        super().__init__()
        enc = cfg.encoder
        channels = enc.hidden_size
        padding = (enc.conv_kernel_size - 1) // 2
        # Pointwise kernel_size=1 Conv1d weights load squeezed as Linear weights to avoid layout transposes.
        self.pointwise_conv1 = nn.Linear(channels, 2 * channels, bias=enc.convolution_bias)
        self.depthwise_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=enc.conv_kernel_size,
            stride=1,
            padding=padding,
            groups=channels,
            bias=enc.convolution_bias,
        )
        self.bn_scale = nn.Parameter(torch.ones(channels))
        self.bn_shift = nn.Parameter(torch.zeros(channels))
        self.pointwise_conv2 = nn.Linear(channels, channels, bias=enc.convolution_bias)

    def forward(self, hidden_states: torch.Tensor, enc_valid_mask: torch.Tensor) -> torch.Tensor:
        h = F.glu(self.pointwise_conv1(hidden_states), dim=-1)
        h = torch.where(enc_valid_mask.unsqueeze(-1), h, torch.zeros_like(h))
        h = h.transpose(1, 2)
        with torch.backends.cudnn.flags(enabled=False):
            h = self.depthwise_conv(h)
        h = h * self.bn_scale.view(1, -1, 1) + self.bn_shift.view(1, -1, 1)
        h = F.silu(h)
        return self.pointwise_conv2(h.transpose(1, 2))


class CohereFastConformerBlock(nn.Module):
    """Pre-RMSNorm Macaron FastConformer block."""

    def __init__(self, cfg: CohereTranscribe2Config) -> None:
        super().__init__()
        enc = cfg.encoder
        self.ffn_scale = enc.feed_forward_residual_scale
        self.norm_feed_forward1 = CohereRMSNorm(enc.hidden_size, enc.rms_norm_eps)
        self.feed_forward1 = CohereSwiGLUMLP(enc.hidden_size, enc.intermediate_size, bias=enc.mlp_bias)
        self.norm_self_att = CohereRMSNorm(enc.hidden_size, enc.rms_norm_eps)
        self.self_attn = CohereFastConformerSelfAttention(cfg)
        self.norm_conv = CohereRMSNorm(enc.hidden_size, enc.rms_norm_eps)
        self.conv = CohereFastConformerConvModule(cfg)
        self.norm_feed_forward2 = CohereRMSNorm(enc.hidden_size, enc.rms_norm_eps)
        self.feed_forward2 = CohereSwiGLUMLP(enc.hidden_size, enc.intermediate_size, bias=enc.mlp_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
        enc_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = hidden_states + self.ffn_scale * self.feed_forward1(self.norm_feed_forward1(hidden_states))
        x = x + self.self_attn(self.norm_self_att(x), rope_cos, rope_sin, attn_mask)
        x = x + self.conv(self.norm_conv(x), enc_valid_mask)
        x = x + self.ffn_scale * self.feed_forward2(self.norm_feed_forward2(x))
        return x


class CohereAudioEncoder(nn.Module):
    """Static log-mel frontend, FastConformer encoder, and decoder-width bridge projection."""

    def __init__(self, cfg: CohereTranscribe2Config) -> None:
        super().__init__()
        self.cfg = cfg
        enc = cfg.encoder
        if enc.hidden_act != "silu":
            raise ValueError(f"unsupported encoder hidden_act {enc.hidden_act!r}; expected 'silu'")
        if enc.num_mel_bins != COHERE_NUM_MEL_BINS:
            raise ValueError(
                f"encoder.num_mel_bins must be {COHERE_NUM_MEL_BINS}, got {enc.num_mel_bins}"
            )

        self.subsampler = CohereSubsamplingConv2d(cfg)
        self.layers = nn.ModuleList([CohereFastConformerBlock(cfg) for _ in range(enc.num_hidden_layers)])
        self.final_norm = CohereRMSNorm(enc.hidden_size, enc.rms_norm_eps)
        self.encoder_bridge = nn.Linear(enc.hidden_size, cfg.decoder.hidden_size, bias=False)

        target_dev = self.final_norm.weight.device
        if target_dev.type != "meta":
            self.register_buffer(
                "stft_basis",
                _build_cohere_stft_basis(COHERE_N_FFT, COHERE_WIN_LENGTH, device=target_dev),
                persistent=False,
            )
            self.register_buffer(
                "mel_filters",
                _slaney_mel_filterbank(
                    COHERE_SAMPLE_RATE,
                    COHERE_N_FFT,
                    COHERE_NUM_MEL_BINS,
                    0.0,
                    COHERE_SAMPLE_RATE / 2.0,
                ).to(device=target_dev, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "sample_arange",
                torch.arange(COHERE_MAX_SAMPLES, device=target_dev, dtype=torch.int64).view(1, -1),
                persistent=False,
            )
            self.register_buffer(
                "mel_arange",
                torch.arange(COHERE_MAX_MEL_FRAMES, device=target_dev, dtype=torch.int64).view(1, -1),
                persistent=False,
            )
            self.register_buffer(
                "sub_arange_1",
                torch.arange(_SUBSAMPLING_LEN_1, device=target_dev, dtype=torch.int64).view(1, -1),
                persistent=False,
            )
            self.register_buffer(
                "sub_arange_2",
                torch.arange(_SUBSAMPLING_LEN_2, device=target_dev, dtype=torch.int64).view(1, -1),
                persistent=False,
            )
            self.register_buffer(
                "enc_arange",
                torch.arange(COHERE_MAX_ENCODER_FRAMES, device=target_dev, dtype=torch.int64).view(1, -1),
                persistent=False,
            )
            rope_cos, rope_sin = _build_rope_tables(
                COHERE_MAX_ENCODER_FRAMES,
                enc.head_dim,
                enc.rope_theta,
                dtype=torch.bfloat16,
                device=target_dev,
            )
            self.register_buffer(
                "rope_cos",
                rope_cos.view(1, 1, COHERE_MAX_ENCODER_FRAMES, enc.head_dim),
                persistent=False,
            )
            self.register_buffer(
                "rope_sin",
                rope_sin.view(1, 1, COHERE_MAX_ENCODER_FRAMES, enc.head_dim),
                persistent=False,
            )
        else:
            for name in (
                "stft_basis",
                "mel_filters",
                "sample_arange",
                "mel_arange",
                "sub_arange_1",
                "sub_arange_2",
                "enc_arange",
                "rope_cos",
                "rope_sin",
            ):
                self.register_buffer(name, None, persistent=False)

    def _apply(self, fn):
        # Preserve FP32 precision on STFT and mel filterbank tables across `.to(dtype=...)` calls.
        saved_stft = self._buffers.get("stft_basis")
        saved_mel = self._buffers.get("mel_filters")
        super()._apply(fn)
        target_dev = self.final_norm.weight.device
        if saved_stft is not None and saved_stft.device.type != "meta" and target_dev.type != "meta":
            current = self._buffers.get("stft_basis")
            if current is None or current.dtype != torch.float32 or current.device != target_dev:
                self._buffers["stft_basis"] = saved_stft.to(device=target_dev, dtype=torch.float32).contiguous()
        if saved_mel is not None and saved_mel.device.type != "meta" and target_dev.type != "meta":
            current = self._buffers.get("mel_filters")
            if current is None or current.dtype != torch.float32 or current.device != target_dev:
                self._buffers["mel_filters"] = saved_mel.to(device=target_dev, dtype=torch.float32).contiguous()
        return self

    @torch.no_grad()
    def extract_mel(
        self,
        waveform: torch.Tensor,
        audio_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute normalized `[1, 3500, 128]` float32 log-mel features and `[1]` mel frame count."""
        valid_len = audio_length[0:1].long().clamp(0, COHERE_MAX_SAMPLES)
        sample_mask = self.sample_arange < valid_len.unsqueeze(1)
        x = torch.where(
            sample_mask,
            waveform.to(torch.float32),
            torch.zeros_like(waveform, dtype=torch.float32),
        )
        x = torch.cat([x[:, :1], x[:, 1:] - COHERE_PREEMPHASIS * x[:, :-1]], dim=1)
        x = torch.where(sample_mask, x, torch.zeros_like(x))

        pad = COHERE_N_FFT // 2
        x_pad = F.pad(x, (pad, pad), mode="constant", value=0.0)
        frames = x_pad.unfold(1, COHERE_N_FFT, COHERE_HOP_LENGTH)[:, :COHERE_MAX_MEL_FRAMES, :]
        spec = torch.matmul(frames, self.stft_basis)
        n_freqs = COHERE_N_FFT // 2 + 1
        power = spec[..., :n_freqs].pow(2) + spec[..., n_freqs:].pow(2)
        mel = torch.matmul(power, self.mel_filters.T)
        mel = torch.log(mel + _LOG_ZERO_GUARD)

        mel_len = (valid_len // COHERE_HOP_LENGTH).clamp(0, COHERE_MAX_MEL_FRAMES)
        mel_mask = (self.mel_arange < mel_len.unsqueeze(1)).unsqueeze(-1)
        mel_m = torch.where(mel_mask, mel, torch.zeros_like(mel))
        mean = mel_m.sum(dim=1, keepdim=True) / mel_len.to(torch.float32).clamp(min=1.0).view(1, 1, 1)
        diff = torch.where(mel_mask, mel_m - mean, torch.zeros_like(mel_m))
        var = (diff * diff).sum(dim=1, keepdim=True) / (mel_len - 1).to(torch.float32).clamp(min=1.0).view(1, 1, 1)
        mel_norm = torch.where(
            mel_mask,
            (mel_m - mean) / (torch.sqrt(var) + _MEL_NORM_EPS),
            torch.zeros_like(mel_m),
        )
        return mel_norm, mel_len

    @torch.no_grad()
    def forward(
        self,
        waveform: torch.Tensor,
        audio_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `[1, 560000]` 16 kHz PCM into `([1, 438, H_dec], [1])` memory and valid frame count."""
        model_dtype = self.final_norm.weight.dtype
        mel_norm, mel_len = self.extract_mel(waveform, audio_length)
        x, valid_enc_frames = self.subsampler(
            mel_norm.to(model_dtype),
            mel_len,
            self.sub_arange_1,
            self.sub_arange_2,
            self.enc_arange,
        )
        enc_valid_mask = self.enc_arange < valid_enc_frames.unsqueeze(1)
        # Keep frame 0 unmasked when valid_enc_frames == 0 so softmax in SDPA stays finite.
        safe_enc_mask = (
            enc_valid_mask | ((valid_enc_frames == 0).unsqueeze(1) & (self.enc_arange == 0))
        ).view(1, 1, 1, COHERE_MAX_ENCODER_FRAMES)

        rope_cos = self.rope_cos.to(model_dtype)
        rope_sin = self.rope_sin.to(model_dtype)
        for layer in self.layers:
            x = layer(x, rope_cos, rope_sin, safe_enc_mask, enc_valid_mask)
        x = self.final_norm(x)
        enc_mem = self.encoder_bridge(x)
        return enc_mem, valid_enc_frames


class CohereDecoderSelfAttention(nn.Module):
    """Causal grouped-query self-attention with per-head QK RMSNorm before RoPE."""

    def __init__(self, cfg: CohereTranscribe2Config) -> None:
        super().__init__()
        dec = cfg.decoder
        self.num_heads = dec.num_attention_heads
        self.num_kv_heads = dec.num_key_value_heads
        self.num_kv_groups = dec.num_attention_heads // dec.num_key_value_heads
        self.head_dim = dec.head_dim

        self.q_proj = nn.Linear(dec.hidden_size, self.num_heads * self.head_dim, bias=dec.attention_bias)
        self.k_proj = nn.Linear(dec.hidden_size, self.num_kv_heads * self.head_dim, bias=dec.attention_bias)
        self.v_proj = nn.Linear(dec.hidden_size, self.num_kv_heads * self.head_dim, bias=dec.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, dec.hidden_size, bias=dec.attention_bias)
        self.q_norm = CohereRMSNorm(self.head_dim, dec.rms_norm_eps)
        self.k_norm = CohereRMSNorm(self.head_dim, dec.rms_norm_eps)

    def project_qkv(
        self,
        hidden_states: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        q = self.q_norm(self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, rope_cos, rope_sin)
        return q, k, v


class CohereDecoderCrossAttention(nn.Module):
    """Cross-attention over bridged encoder states with per-head QK RMSNorm and no RoPE."""

    def __init__(self, cfg: CohereTranscribe2Config) -> None:
        super().__init__()
        dec = cfg.decoder
        self.num_heads = dec.num_attention_heads
        self.head_dim = dec.head_dim

        self.q_proj = nn.Linear(dec.hidden_size, self.num_heads * self.head_dim, bias=dec.attention_bias)
        self.k_proj = nn.Linear(dec.hidden_size, self.num_heads * self.head_dim, bias=dec.attention_bias)
        self.v_proj = nn.Linear(dec.hidden_size, self.num_heads * self.head_dim, bias=dec.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, dec.hidden_size, bias=dec.attention_bias)
        self.q_norm = CohereRMSNorm(self.head_dim, dec.rms_norm_eps)
        self.k_norm = CohereRMSNorm(self.head_dim, dec.rms_norm_eps)

    def project_q(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        return self.q_norm(self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim)).transpose(1, 2)

    def project_kv(self, enc_mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_len = enc_mem.shape[1]
        k = self.k_norm(self.k_proj(enc_mem).view(1, src_len, self.num_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(enc_mem).view(1, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        return k, v


class CohereDecoderLayer(nn.Module):
    """Pre-RMSNorm decoder layer combining causal self-attention, cross-attention, and SwiGLU."""

    def __init__(self, cfg: CohereTranscribe2Config) -> None:
        super().__init__()
        dec = cfg.decoder
        self.self_norm = CohereRMSNorm(dec.hidden_size, dec.rms_norm_eps)
        self.self_attention = CohereDecoderSelfAttention(cfg)
        self.cross_norm = CohereRMSNorm(dec.hidden_size, dec.rms_norm_eps)
        self.cross_attention = CohereDecoderCrossAttention(cfg)
        self.ffn_norm = CohereRMSNorm(dec.hidden_size, dec.rms_norm_eps)
        self.ffn = CohereSwiGLUMLP(dec.hidden_size, dec.intermediate_size, bias=dec.mlp_bias)


class CohereTextDecoder(nn.Module):
    """Static autoregressive decoder with sacrificial KV slot and pre-projected cross-KV caches."""

    def __init__(
        self,
        cfg: CohereTranscribe2Config,
        *,
        max_ctx: int,
        prefill_seq_len: int,
    ) -> None:
        super().__init__()
        dec = cfg.decoder
        if dec.hidden_act != "silu":
            raise ValueError(f"unsupported decoder hidden_act {dec.hidden_act!r}; expected 'silu'")
        if max_ctx <= 0 or max_ctx > dec.max_position_embeddings:
            raise ValueError(
                f"max_ctx must be in (0, {dec.max_position_embeddings}], got {max_ctx}"
            )
        if prefill_seq_len <= 0 or prefill_seq_len > max_ctx:
            raise ValueError(f"prefill_seq_len must be in (0, {max_ctx}], got {prefill_seq_len}")

        self.cfg = cfg
        self.max_ctx = max_ctx
        self.prefill_seq_len = prefill_seq_len

        self.embed_tokens = nn.Embedding(dec.vocab_size, dec.hidden_size)
        self.layers = nn.ModuleList([CohereDecoderLayer(cfg) for _ in range(dec.num_hidden_layers)])
        self.final_norm = CohereRMSNorm(dec.hidden_size, dec.rms_norm_eps)

        target_dev = self.final_norm.weight.device
        if target_dev.type != "meta":
            rope_cos, rope_sin = _build_rope_tables(
                max_ctx,
                dec.head_dim,
                dec.rope_theta,
                dtype=torch.bfloat16,
                device=target_dev,
            )
            self.register_buffer("rope_cos", rope_cos, persistent=False)
            self.register_buffer("rope_sin", rope_sin, persistent=False)
            self.register_buffer(
                "prefill_seq_arange",
                torch.arange(prefill_seq_len, device=target_dev, dtype=torch.int64),
                persistent=False,
            )
            self.register_buffer(
                "kv_arange",
                torch.arange(max_ctx, device=target_dev, dtype=torch.int64),
                persistent=False,
            )
            self.register_buffer(
                "enc_arange",
                torch.arange(COHERE_MAX_ENCODER_FRAMES, device=target_dev, dtype=torch.int64),
                persistent=False,
            )
        else:
            for name in ("rope_cos", "rope_sin", "prefill_seq_arange", "kv_arange", "enc_arange"):
                self.register_buffer(name, None, persistent=False)

    def _cross_mask(self, valid_enc_frames: torch.Tensor) -> torch.Tensor:
        valid_len = valid_enc_frames.reshape(-1, 1).long().clamp(0, COHERE_MAX_ENCODER_FRAMES)
        enc_idx = self.enc_arange.unsqueeze(0)
        return ((enc_idx < valid_len) | ((valid_len == 0) & (enc_idx == 0))).view(
            valid_len.shape[0], 1, 1, COHERE_MAX_ENCODER_FRAMES
        )

    def project_logits(self, hidden_2d: torch.Tensor) -> torch.Tensor:
        """Project `[B, H_dec]` states through tied `embed_tokens.weight` to FP32 logits."""
        return F.linear(hidden_2d, self.embed_tokens.weight).float()

    @torch.no_grad()
    def project_cross_kv(self, enc_mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-project `[1, 438, H_dec]` encoder memory into `[1, L, H_q, 438, D]` cross-KV tensors."""
        ks: list[torch.Tensor] = []
        vs: list[torch.Tensor] = []
        for layer in self.layers:
            k_i, v_i = layer.cross_attention.project_kv(enc_mem)
            ks.append(k_i)
            vs.append(v_i)
        return torch.stack(ks, dim=1), torch.stack(vs, dim=1)

    @torch.no_grad()
    def prefill(
        self,
        seq_tokens: torch.Tensor,
        self_kv_k: torch.Tensor,
        self_kv_v: torch.Tensor,
        cross_k_slot: torch.Tensor,
        cross_v_slot: torch.Tensor,
        valid_enc_frames: torch.Tensor,
        pos_cursor: torch.Tensor,
        query_len: torch.Tensor,
        *,
        slot: torch.Tensor | None = None,
        active: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run static `[prefill_seq_len]` causal prefill against pre-projected cross-KV slots."""
        seq_len = self.prefill_seq_len
        dec = self.cfg.decoder
        s_idx = (
            torch.zeros((1,), device=seq_tokens.device, dtype=torch.int64)
            if slot is None
            else slot.view(1).long()
        )
        base_pos = pos_cursor.index_select(0, s_idx).long()
        q_idx = self.prefill_seq_arange
        pos = base_pos + q_idx
        q_len = query_len[0:1].long()
        valid_q = q_idx < q_len
        write_valid = valid_q if active is None else (valid_q & active.reshape(1).bool())
        # Inactive and padded writes target sacrificial slot `max_ctx` to leave live KV intact.
        write_pos = torch.where(
            write_valid,
            pos.clamp(0, self.max_ctx - 1),
            torch.full_like(pos, self.max_ctx),
        )

        pos_rope = pos.clamp(0, self.max_ctx - 1)
        x = self.embed_tokens(seq_tokens).unsqueeze(0)
        rope_cos = self.rope_cos.index_select(0, pos_rope).to(x.dtype).view(1, 1, seq_len, dec.head_dim)
        rope_sin = self.rope_sin.index_select(0, pos_rope).to(x.dtype).view(1, 1, seq_len, dec.head_dim)

        kv_idx = self.kv_arange.unsqueeze(0)
        q_abs = pos.unsqueeze(1)
        max_valid_pos = (base_pos + q_len - 1).clamp(0, self.max_ctx - 1)
        attn_mask = (kv_idx <= q_abs) & (kv_idx <= max_valid_pos.unsqueeze(1))
        fallback_row = kv_idx == 0
        attn_mask = torch.where(valid_q.unsqueeze(1), attn_mask, fallback_row).view(
            1, 1, seq_len, self.max_ctx
        )
        cross_mask = self._cross_mask(valid_enc_frames)

        for i, layer in enumerate(self.layers):
            q_sa, k_sa, v_sa = layer.self_attention.project_qkv(layer.self_norm(x), rope_cos, rope_sin)
            k_orig = self_kv_k[i].index_select(0, s_idx)[0]
            v_orig = self_kv_v[i].index_select(0, s_idx)[0]
            k_slot = k_orig.clone()
            v_slot = v_orig.clone()
            k_slot.index_copy_(1, write_pos, k_sa[0])
            v_slot.index_copy_(1, write_pos, v_sa[0])
            if active is not None:
                act_mask = active.view(1, 1, 1).bool()
                k_commit = torch.where(act_mask, k_slot, k_orig)
                v_commit = torch.where(act_mask, v_slot, v_orig)
            else:
                k_commit = k_slot
                v_commit = v_slot
            self_kv_k[i].index_copy_(0, s_idx, k_commit.unsqueeze(0))
            self_kv_v[i].index_copy_(0, s_idx, v_commit.unsqueeze(0))
            k_all = _repeat_kv(k_slot[:, : self.max_ctx, :].unsqueeze(0), layer.self_attention.num_kv_groups)
            v_all = _repeat_kv(v_slot[:, : self.max_ctx, :].unsqueeze(0), layer.self_attention.num_kv_groups)
            sa_out = F.scaled_dot_product_attention(q_sa, k_all, v_all, attn_mask=attn_mask)
            sa_out = sa_out.transpose(1, 2).reshape(1, seq_len, dec.hidden_size)
            x = x + layer.self_attention.o_proj(sa_out)

            q_ca = layer.cross_attention.project_q(layer.cross_norm(x))
            ca_out = F.scaled_dot_product_attention(
                q_ca,
                cross_k_slot[i : i + 1],
                cross_v_slot[i : i + 1],
                attn_mask=cross_mask,
            )
            ca_out = ca_out.transpose(1, 2).reshape(1, seq_len, dec.hidden_size)
            x = x + layer.cross_attention.o_proj(ca_out)

            x = x + layer.ffn(layer.ffn_norm(x))

        last_q = (q_len - 1).clamp(0, seq_len - 1)
        h_last = self.final_norm(x.index_select(1, last_q))[:, 0, :]
        return self.project_logits(h_last)

    @torch.no_grad()
    def decode(
        self,
        token_id: torch.Tensor,
        self_kv_k: torch.Tensor,
        self_kv_v: torch.Tensor,
        cross_k_slot: torch.Tensor,
        cross_v_slot: torch.Tensor,
        valid_enc_frames: torch.Tensor,
        pos_cursor: torch.Tensor,
        *,
        active: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
        slot_active: torch.Tensor | None = None,
        slot_row_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run a batched single-token autoregressive decode step at per-row ``pos_cursor``."""
        dec = self.cfg.decoder
        bsz = token_id.numel()
        tok = token_id.view(bsz)
        s_ids = (
            torch.zeros((bsz,), device=tok.device, dtype=torch.int64)
            if slots is None
            else slots.view(bsz).long()
        )
        pos_b = pos_cursor.view(bsz).long().clamp(0, self.max_ctx - 1)
        act_b = None if active is None else active.view(bsz).bool()
        write_pos = (
            pos_b
            if act_b is None
            else torch.where(act_b, pos_b, torch.full_like(pos_b, self.max_ctx))
        )
        x = self.embed_tokens(tok).view(bsz, 1, dec.hidden_size)
        rope_cos = self.rope_cos.index_select(0, pos_b).to(x.dtype).view(bsz, 1, 1, dec.head_dim)
        rope_sin = self.rope_sin.index_select(0, pos_b).to(x.dtype).view(bsz, 1, 1, dec.head_dim)
        attn_mask = (self.kv_arange.unsqueeze(0) <= pos_b.unsqueeze(1)).view(
            bsz, 1, 1, self.max_ctx
        )
        cross_mask = self._cross_mask(valid_enc_frames)
        ck_b = cross_k_slot.unsqueeze(0) if cross_k_slot.ndim == 4 else cross_k_slot
        cv_b = cross_v_slot.unsqueeze(0) if cross_v_slot.ndim == 4 else cross_v_slot
        rec_slots = self_kv_k.shape[1]
        if bsz > 1 and (slot_active is None or slot_row_idx is None):
            slot_ids_all = torch.arange(rec_slots, device=tok.device, dtype=torch.int64)
            row_act = (
                torch.ones((bsz,), device=tok.device, dtype=torch.bool)
                if act_b is None
                else act_b
            )
            match_bs = (slot_ids_all.unsqueeze(1) == s_ids.unsqueeze(0)) & row_act.unsqueeze(0)
            slot_active = match_bs.any(dim=1)
            slot_row_idx = match_bs.to(torch.int64).argmax(dim=1)

        for i, layer in enumerate(self.layers):
            q_sa, k_sa, v_sa = layer.self_attention.project_qkv(layer.self_norm(x), rope_cos, rope_sin)
            k_orig = self_kv_k[i].index_select(0, s_ids)
            v_orig = self_kv_v[i].index_select(0, s_ids)
            wp_idx = write_pos.view(bsz, 1, 1, 1).expand(bsz, k_orig.shape[1], 1, k_orig.shape[3])
            k_batch = k_orig.scatter(2, wp_idx, k_sa)
            v_batch = v_orig.scatter(2, wp_idx, v_sa)
            if bsz == 1:
                if act_b is not None:
                    m1 = act_b.view(1, 1, 1, 1)
                    k_commit = torch.where(m1, k_batch, k_orig)
                    v_commit = torch.where(m1, v_batch, v_orig)
                else:
                    k_commit, v_commit = k_batch, v_batch
                self_kv_k[i].index_copy_(0, s_ids, k_commit)
                self_kv_v[i].index_copy_(0, s_ids, v_commit)
            else:
                m4 = slot_active.view(rec_slots, 1, 1, 1)
                self_kv_k[i].copy_(torch.where(m4, k_batch.index_select(0, slot_row_idx), self_kv_k[i]))
                self_kv_v[i].copy_(torch.where(m4, v_batch.index_select(0, slot_row_idx), self_kv_v[i]))
            k_all = _repeat_kv(k_batch[:, :, : self.max_ctx, :], layer.self_attention.num_kv_groups)
            v_all = _repeat_kv(v_batch[:, :, : self.max_ctx, :], layer.self_attention.num_kv_groups)
            sa_out = F.scaled_dot_product_attention(q_sa, k_all, v_all, attn_mask=attn_mask)
            sa_out = sa_out.transpose(1, 2).reshape(bsz, 1, dec.hidden_size)
            x = x + layer.self_attention.o_proj(sa_out)

            q_ca = layer.cross_attention.project_q(layer.cross_norm(x))
            ca_out = F.scaled_dot_product_attention(
                q_ca,
                ck_b[:, i],
                cv_b[:, i],
                attn_mask=cross_mask,
            )
            ca_out = ca_out.transpose(1, 2).reshape(bsz, 1, dec.hidden_size)
            x = x + layer.cross_attention.o_proj(ca_out)

            x = x + layer.ffn(layer.ffn_norm(x))

        return self.project_logits(self.final_norm(x)[:, 0, :])


def _open_checkpoint_tensors(snapshot_dir: Path) -> tuple[list[Any], dict[str, Any]]:
    index_path = snapshot_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        shard_names = sorted(set(weight_map.values()))
    else:
        shard_names = ["model.safetensors"]
    handles = [safe_open(str(snapshot_dir / fn), framework="pt", device="cpu") for fn in shard_names]
    key_to_handle: dict[str, Any] = {}
    for handle in handles:
        for key in handle.keys():  # noqa: SIM118
            key_to_handle[key] = handle
    return handles, key_to_handle


@torch.no_grad()
def load_cohere_transcribe_2_from_safetensors(
    snapshot_dir: str | Path,
    cfg: CohereTranscribe2Config,
    *,
    device: torch.device | str,
    max_ctx: int,
    prefill_seq_len: int,
    dtype: torch.dtype = torch.bfloat16,
    allocate: Callable[..., torch.Tensor] | None = None,
    record_buffer: Callable[[torch.Tensor], None] | None = None,
) -> tuple[CohereAudioEncoder, CohereTextDecoder, int]:
    """Stream Cohere Transcribe 2 weights from safetensors into static encoder and decoder modules."""
    root = Path(snapshot_dir)
    target_device = torch.device(device)
    alloc = torch.empty if allocate is None else allocate
    expected_shapes = _expected_weight_shapes(cfg)
    weights_bytes = 0
    consumed_keys: set[str] = set()

    with torch.device("meta"):
        audio_encoder = CohereAudioEncoder(cfg)
        text_decoder = CohereTextDecoder(cfg, max_ctx=max_ctx, prefill_seq_len=prefill_seq_len)

    handles, key_to_handle = _open_checkpoint_tensors(root)
    try:
        present_core_keys = {k for k in key_to_handle if not is_ignored_checkpoint_key(k)}
        expected_keys = set(expected_shapes.keys())
        missing = sorted(expected_keys - present_core_keys)
        if missing:
            raise ValueError(
                f"missing {len(missing)} Cohere Transcribe 2 checkpoint tensors: {missing[:8]}"
            )
        unexpected = sorted(present_core_keys - expected_keys)
        if unexpected:
            raise ValueError(
                f"unexpected {len(unexpected)} Cohere Transcribe 2 checkpoint tensors: {unexpected[:8]}"
            )

        def fetch_checked(key: str) -> torch.Tensor:
            expected_shape = expected_shapes[key]
            tensor = key_to_handle[key].get_tensor(key)
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"checkpoint tensor {key!r} has shape {tuple(tensor.shape)}, "
                    f"expected {expected_shape}"
                )
            consumed_keys.add(key)
            return tensor

        def alloc_param(tensor: torch.Tensor) -> nn.Parameter:
            nonlocal weights_bytes
            dst = alloc(tensor.shape, dtype=dtype, device=target_device)
            dst.copy_(tensor.to(dtype=dtype))
            weights_bytes += dst.numel() * dst.element_size()
            return nn.Parameter(dst, requires_grad=False)

        def make_param(key: str) -> nn.Parameter:
            return alloc_param(fetch_checked(key))

        def bind_linear(owner: nn.Linear, prefix: str, *, has_bias: bool, squeeze_last: bool = False) -> None:
            weight = fetch_checked(f"{prefix}.weight")
            if squeeze_last:
                weight = weight.squeeze(-1)
            owner.weight = alloc_param(weight)
            if has_bias:
                owner.bias = make_param(f"{prefix}.bias")
            else:
                owner.register_parameter("bias", None)

        def bind_conv(owner: nn.Conv1d | nn.Conv2d, prefix: str, *, has_bias: bool) -> None:
            owner.weight = make_param(f"{prefix}.weight")
            if has_bias:
                owner.bias = make_param(f"{prefix}.bias")
            else:
                owner.register_parameter("bias", None)

        sub = audio_encoder.subsampler
        bind_conv(sub.conv0, "encoder.pre_encode.conv.0", has_bias=True)
        bind_conv(sub.conv2, "encoder.pre_encode.conv.2", has_bias=True)
        bind_conv(sub.conv3, "encoder.pre_encode.conv.3", has_bias=True)
        bind_conv(sub.conv5, "encoder.pre_encode.conv.5", has_bias=True)
        bind_conv(sub.conv6, "encoder.pre_encode.conv.6", has_bias=True)
        bind_linear(sub.out, "encoder.pre_encode.out", has_bias=True)

        enc = cfg.encoder
        for idx, layer in enumerate(audio_encoder.layers):
            lp = f"encoder.layers.{idx}"
            layer.norm_feed_forward1.weight = make_param(f"{lp}.norm_feed_forward1.weight")
            bind_linear(layer.feed_forward1.gate_proj, f"{lp}.feed_forward1.gate_proj", has_bias=enc.mlp_bias)
            bind_linear(layer.feed_forward1.up_proj, f"{lp}.feed_forward1.up_proj", has_bias=enc.mlp_bias)
            bind_linear(layer.feed_forward1.down_proj, f"{lp}.feed_forward1.down_proj", has_bias=enc.mlp_bias)

            layer.norm_self_att.weight = make_param(f"{lp}.norm_self_att.weight")
            bind_linear(layer.self_attn.linear_q, f"{lp}.self_attn.linear_q", has_bias=enc.attention_bias)
            bind_linear(layer.self_attn.linear_k, f"{lp}.self_attn.linear_k", has_bias=enc.attention_bias)
            bind_linear(layer.self_attn.linear_v, f"{lp}.self_attn.linear_v", has_bias=enc.attention_bias)
            if enc.qk_norm and layer.self_attn.q_norm is not None and layer.self_attn.k_norm is not None:
                layer.self_attn.q_norm.weight = make_param(f"{lp}.self_attn.q_norm.weight")
                layer.self_attn.k_norm.weight = make_param(f"{lp}.self_attn.k_norm.weight")
            bind_linear(
                layer.self_attn.linear_out,
                f"{lp}.self_attn.linear_out",
                has_bias=enc.attention_output_bias,
            )

            layer.norm_conv.weight = make_param(f"{lp}.norm_conv.weight")
            bind_linear(
                layer.conv.pointwise_conv1,
                f"{lp}.conv.pointwise_conv1",
                has_bias=enc.convolution_bias,
                squeeze_last=True,
            )
            bind_conv(layer.conv.depthwise_conv, f"{lp}.conv.depthwise_conv", has_bias=enc.convolution_bias)

            bn_w = fetch_checked(f"{lp}.conv.batch_norm.weight").to(torch.float32)
            bn_b = fetch_checked(f"{lp}.conv.batch_norm.bias").to(torch.float32)
            bn_mean = fetch_checked(f"{lp}.conv.batch_norm.running_mean").to(torch.float32)
            bn_var = fetch_checked(f"{lp}.conv.batch_norm.running_var").to(torch.float32)
            fetch_checked(f"{lp}.conv.batch_norm.num_batches_tracked")
            inv_std = torch.rsqrt(bn_var + _BATCH_NORM_EPS)
            layer.conv.bn_scale = alloc_param(bn_w * inv_std)
            layer.conv.bn_shift = alloc_param(bn_b - bn_mean * bn_w * inv_std)

            bind_linear(
                layer.conv.pointwise_conv2,
                f"{lp}.conv.pointwise_conv2",
                has_bias=enc.convolution_bias,
                squeeze_last=True,
            )

            layer.norm_feed_forward2.weight = make_param(f"{lp}.norm_feed_forward2.weight")
            bind_linear(layer.feed_forward2.gate_proj, f"{lp}.feed_forward2.gate_proj", has_bias=enc.mlp_bias)
            bind_linear(layer.feed_forward2.up_proj, f"{lp}.feed_forward2.up_proj", has_bias=enc.mlp_bias)
            bind_linear(layer.feed_forward2.down_proj, f"{lp}.feed_forward2.down_proj", has_bias=enc.mlp_bias)

        audio_encoder.final_norm.weight = make_param("encoder.final_norm.weight")

        dp = "transf_decoder._decoder"
        bind_linear(audio_encoder.encoder_bridge, f"{dp}.encoder_bridge", has_bias=False)
        text_decoder.embed_tokens.weight = make_param(f"{dp}.embedding.token_embedding.weight")
        text_decoder.final_norm.weight = make_param(f"{dp}.final_norm.weight")

        dec = cfg.decoder
        for idx, layer in enumerate(text_decoder.layers):
            lp = f"{dp}.layers.{idx}"
            layer.self_norm.weight = make_param(f"{lp}.self_norm.weight")
            bind_linear(layer.self_attention.q_proj, f"{lp}.self_attention.q_proj", has_bias=dec.attention_bias)
            bind_linear(layer.self_attention.k_proj, f"{lp}.self_attention.k_proj", has_bias=dec.attention_bias)
            bind_linear(layer.self_attention.v_proj, f"{lp}.self_attention.v_proj", has_bias=dec.attention_bias)
            bind_linear(layer.self_attention.o_proj, f"{lp}.self_attention.o_proj", has_bias=dec.attention_bias)
            layer.self_attention.q_norm.weight = make_param(f"{lp}.self_attention.q_norm.weight")
            layer.self_attention.k_norm.weight = make_param(f"{lp}.self_attention.k_norm.weight")

            layer.cross_norm.weight = make_param(f"{lp}.cross_norm.weight")
            bind_linear(layer.cross_attention.q_proj, f"{lp}.cross_attention.q_proj", has_bias=dec.attention_bias)
            bind_linear(layer.cross_attention.k_proj, f"{lp}.cross_attention.k_proj", has_bias=dec.attention_bias)
            bind_linear(layer.cross_attention.v_proj, f"{lp}.cross_attention.v_proj", has_bias=dec.attention_bias)
            bind_linear(layer.cross_attention.o_proj, f"{lp}.cross_attention.o_proj", has_bias=dec.attention_bias)
            layer.cross_attention.q_norm.weight = make_param(f"{lp}.cross_attention.q_norm.weight")
            layer.cross_attention.k_norm.weight = make_param(f"{lp}.cross_attention.k_norm.weight")

            layer.ffn_norm.weight = make_param(f"{lp}.ffn_norm.weight")
            bind_linear(layer.ffn.gate_proj, f"{lp}.ffn.gate_proj", has_bias=dec.mlp_bias)
            bind_linear(layer.ffn.up_proj, f"{lp}.ffn.up_proj", has_bias=dec.mlp_bias)
            bind_linear(layer.ffn.down_proj, f"{lp}.ffn.down_proj", has_bias=dec.mlp_bias)

        unconsumed = sorted(present_core_keys - consumed_keys)
        if unconsumed:
            raise ValueError(
                f"unconsumed Cohere Transcribe 2 checkpoint tensors: {unconsumed[:8]}"
            )
    finally:
        del handles

    def bind_buffer(owner: nn.Module, name: str, val: torch.Tensor) -> None:
        dst = alloc(val.shape, dtype=val.dtype, device=target_device)
        dst.copy_(val)
        if record_buffer is not None:
            record_buffer(dst)
        owner.register_buffer(name, dst, persistent=False)

    bind_buffer(
        audio_encoder,
        "stft_basis",
        _build_cohere_stft_basis(COHERE_N_FFT, COHERE_WIN_LENGTH, device=target_device),
    )
    bind_buffer(
        audio_encoder,
        "mel_filters",
        _slaney_mel_filterbank(
            COHERE_SAMPLE_RATE,
            COHERE_N_FFT,
            COHERE_NUM_MEL_BINS,
            0.0,
            COHERE_SAMPLE_RATE / 2.0,
        ).to(device=target_device, dtype=torch.float32),
    )
    bind_buffer(
        audio_encoder,
        "sample_arange",
        torch.arange(COHERE_MAX_SAMPLES, device=target_device, dtype=torch.int64).view(1, -1),
    )
    bind_buffer(
        audio_encoder,
        "mel_arange",
        torch.arange(COHERE_MAX_MEL_FRAMES, device=target_device, dtype=torch.int64).view(1, -1),
    )
    bind_buffer(
        audio_encoder,
        "sub_arange_1",
        torch.arange(_SUBSAMPLING_LEN_1, device=target_device, dtype=torch.int64).view(1, -1),
    )
    bind_buffer(
        audio_encoder,
        "sub_arange_2",
        torch.arange(_SUBSAMPLING_LEN_2, device=target_device, dtype=torch.int64).view(1, -1),
    )
    bind_buffer(
        audio_encoder,
        "enc_arange",
        torch.arange(COHERE_MAX_ENCODER_FRAMES, device=target_device, dtype=torch.int64).view(1, -1),
    )
    enc_cos, enc_sin = _build_rope_tables(
        COHERE_MAX_ENCODER_FRAMES,
        cfg.encoder.head_dim,
        cfg.encoder.rope_theta,
        dtype=dtype,
        device=target_device,
    )
    bind_buffer(
        audio_encoder,
        "rope_cos",
        enc_cos.view(1, 1, COHERE_MAX_ENCODER_FRAMES, cfg.encoder.head_dim),
    )
    bind_buffer(
        audio_encoder,
        "rope_sin",
        enc_sin.view(1, 1, COHERE_MAX_ENCODER_FRAMES, cfg.encoder.head_dim),
    )

    dec_cos, dec_sin = _build_rope_tables(
        max_ctx,
        cfg.decoder.head_dim,
        cfg.decoder.rope_theta,
        dtype=dtype,
        device=target_device,
    )
    bind_buffer(text_decoder, "rope_cos", dec_cos)
    bind_buffer(text_decoder, "rope_sin", dec_sin)
    bind_buffer(
        text_decoder,
        "prefill_seq_arange",
        torch.arange(prefill_seq_len, device=target_device, dtype=torch.int64),
    )
    bind_buffer(
        text_decoder,
        "kv_arange",
        torch.arange(max_ctx, device=target_device, dtype=torch.int64),
    )
    bind_buffer(
        text_decoder,
        "enc_arange",
        torch.arange(COHERE_MAX_ENCODER_FRAMES, device=target_device, dtype=torch.int64),
    )

    audio_encoder.eval().requires_grad_(False)
    text_decoder.eval().requires_grad_(False)
    return audio_encoder, text_decoder, weights_bytes
