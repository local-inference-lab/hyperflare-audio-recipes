# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe PyTorch implementation of Whisper large-v3-turbo.

Implements bit-exact `WhisperFeatureExtractor` GPU STFT + 128-bin Slaney log-mel
extraction, the `cudnn=False` 2-layer `Conv1d` stem and 32-layer bidirectional
audio encoder, pre-projection of all 4 decoder layers' cross-attention K and V
tensors into persistent per-slot state, 1-token zero-sync in-graph `<|startoftranscript|>`
language identification, and 4-layer causal Whisper decoding in BF16 or `b12x`
blockscaled MXFP8.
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
from .config import WhisperTurboConfig
from .recipe import (
    WHISPER_HOP_LENGTH,
    WHISPER_MAX_SAMPLES,
    WHISPER_N_FFT,
    WHISPER_SAMPLE_RATE,
)


def _build_whisper_stft_basis(
    n_fft: int = WHISPER_N_FFT,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build `[n_fft, 2 * (n_fft // 2 + 1)]` FP32 periodic-Hann real/imag DFT matrix without cuFFT plans."""
    n_freqs = n_fft // 2 + 1
    win = torch.hann_window(n_fft, periodic=True, device=device, dtype=torch.float32)
    n_idx = torch.arange(n_fft, device=device, dtype=torch.float64).unsqueeze(1)
    k_idx = torch.arange(n_freqs, device=device, dtype=torch.float64).unsqueeze(0)
    angles = (-2.0 * math.pi / float(n_fft)) * (n_idx * k_idx)
    cos_b = angles.cos().to(torch.float32) * win.unsqueeze(1)
    sin_b = angles.sin().to(torch.float32) * win.unsqueeze(1)
    return torch.cat([cos_b, sin_b], dim=1).contiguous()


def sinusoidal_position_embedding(length: int, channels: int, max_timescale: float = 10_000.0) -> torch.Tensor:
    """Compute `[length, channels]` float32 Whisper sinusoidal encoder positional embeddings."""
    if channels % 2 != 0:
        raise ValueError("sinusoidal_position_embedding requires an even channel count")
    half = channels // 2
    log_inc = math.log(max_timescale) / max(half - 1, 1)
    inv_timescales = torch.exp(-log_inc * torch.arange(half, dtype=torch.float32))
    scaled = torch.arange(length, dtype=torch.float32).unsqueeze(1) * inv_timescales.unsqueeze(0)
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)


class WhisperMxfp8Linear(nn.Module):
    """Blockscaled `b12x` MXFP8 linear projection storing `values`, `scale_mma`, and optional BF16 `bias`."""

    def __init__(
        self,
        values: torch.Tensor,
        scale_mma: torch.Tensor,
        in_features: int,
        padded_in_features: int,
        out_features: int,
        bias: nn.Parameter | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.padded_in_features = padded_in_features
        self.out_features = out_features
        self.register_buffer("values", values)
        self.register_buffer("scale_mma", scale_mma)
        if bias is not None:
            self.bias = bias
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
    def from_bf16_weight(
        cls,
        weight_bf16_cuda: torch.Tensor,
        bias_param: nn.Parameter | None = None,
        *,
        allocate: Callable[..., torch.Tensor] | None = None,
    ) -> tuple[WhisperMxfp8Linear, int]:
        """Quantize a 2D BF16 CUDA projection online into MXFP8 weight and scale buffers."""
        from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

        if weight_bf16_cuda.ndim != 2 or weight_bf16_cuda.dtype != torch.bfloat16:
            raise ValueError("MXFP8 conversion expects a 2D BF16 weight tensor")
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
            bias=bias_param,
        )
        return mod, nbytes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from b12x.gemm import mxfp8_linear

        orig_prefix = x.shape[:-1]
        y = mxfp8_linear.mm(x.reshape(-1, self.in_features), self._packed(), bias=self.bias)
        return y.reshape(*orig_prefix, self.out_features)


class _WhisperAttentionProjections(nn.Module):
    """Multi-head attention projections matching `WhisperAttention` (`k_proj` has no bias; `q` is pre-scaled)."""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5
        self.q_proj: nn.Module = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj: nn.Module = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj: nn.Module = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj: nn.Module = nn.Linear(embed_dim, embed_dim, bias=True)

    def project_q(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        return (self.q_proj(x) * self.scaling).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def project_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, _ = x.shape
        k = self.k_proj(x).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = self.v_proj(x).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        return k, v

    def forward_unmasked(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.project_q(x)
        k, v = self.project_kv(x)
        attn_out = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.embed_dim)
        return self.out_proj(attn_out)


class _WhisperEncoderLayer(nn.Module):
    """Bidirectional Transformer encoder layer matching `WhisperEncoderLayer`."""

    def __init__(self, cfg: WhisperTurboConfig) -> None:
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(cfg.d_model)
        self.self_attn = _WhisperAttentionProjections(cfg.d_model, cfg.encoder_attention_heads)
        self.final_layer_norm = nn.LayerNorm(cfg.d_model)
        self.fc1: nn.Module = nn.Linear(cfg.d_model, cfg.encoder_ffn_dim, bias=True)
        self.fc2: nn.Module = nn.Linear(cfg.encoder_ffn_dim, cfg.d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn.forward_unmasked(self.self_attn_layer_norm(x))
        x = x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
        return x


class WhisperAudioEncoder(nn.Module):
    """CUDA-graph-safe Whisper 128-mel STFT extractor + `cudnn=False` Conv1d stem + 32-layer encoder."""

    def __init__(self, cfg: WhisperTurboConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.conv1 = nn.Conv1d(cfg.num_mel_bins, cfg.d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(cfg.max_source_positions, cfg.d_model)
        if self.embed_positions.weight.device.type != "meta":
            with torch.no_grad():
                self.embed_positions.weight.copy_(
                    sinusoidal_position_embedding(cfg.max_source_positions, cfg.d_model)
                )
        self.layers = nn.ModuleList([_WhisperEncoderLayer(cfg) for _ in range(cfg.encoder_layers)])
        self.layer_norm = nn.LayerNorm(cfg.d_model)

        self.register_buffer(
            "stft_basis",
            _build_whisper_stft_basis(WHISPER_N_FFT),
            persistent=False,
        )
        # Store `(n_fft // 2 + 1, num_mel_bins)` contiguous layout matching `WhisperFeatureExtractor.mel_filters`
        # so `self.mel_filters.T @ magnitudes` dispatches the identical cuBLAS transpose GEMM.
        self.register_buffer(
            "mel_filters",
            _slaney_mel_filterbank(
                WHISPER_SAMPLE_RATE,
                WHISPER_N_FFT,
                cfg.num_mel_bins,
                0.0,
                WHISPER_SAMPLE_RATE / 2.0,
            ).T.contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "sample_arange",
            torch.arange(WHISPER_MAX_SAMPLES, dtype=torch.int64).view(1, WHISPER_MAX_SAMPLES),
            persistent=False,
        )

    def _apply(self, fn):
        # Preserve full FP32 precision on `stft_basis` and `mel_filters` across `.to(dtype=...)` calls.
        saved_mel = self.mel_filters
        super()._apply(fn)
        target_dev = self.conv1.weight.device
        if target_dev.type != "meta":
            self.stft_basis = _build_whisper_stft_basis(WHISPER_N_FFT, device=target_dev)
        if saved_mel is not None and saved_mel.device.type != "meta" and target_dev.type != "meta":
            self.mel_filters = saved_mel.to(device=target_dev, dtype=torch.float32).contiguous()
        return self

    @torch.no_grad()
    def extract_mel(self, pcm: torch.Tensor, audio_length: torch.Tensor) -> torch.Tensor:
        """Compute `[1, 128, 3000]` float32 Slaney log-mel features via cuBLAS real-DFT without cuFFT allocations."""
        valid_samples = audio_length[0:1].long().clamp(0, WHISPER_MAX_SAMPLES)
        raw = pcm[:, 0, :].float()
        waveform = torch.where(self.sample_arange < valid_samples.unsqueeze(1), raw, torch.zeros_like(raw))

        pad = WHISPER_N_FFT // 2
        padded = F.pad(waveform.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        frames = padded.unfold(-1, WHISPER_N_FFT, WHISPER_HOP_LENGTH)[:, :-1, :]
        spec_ri = frames @ self.stft_basis
        n_freqs = WHISPER_N_FFT // 2 + 1
        real, imag = spec_ri[..., :n_freqs], spec_ri[..., n_freqs:]
        magnitudes = (real.square() + imag.square()).transpose(1, 2).contiguous()
        mel_spec = self.mel_filters.T @ magnitudes

        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        max_val = log_spec.max(dim=2, keepdim=True)[0].max(dim=1, keepdim=True)[0]
        log_spec = torch.maximum(log_spec, max_val - 8.0)
        return (log_spec + 4.0) / 4.0

    @torch.no_grad()
    def encode_mel(self, input_features: torch.Tensor) -> torch.Tensor:
        """Run the `cudnn=False` Conv1d stem and 32-layer bidirectional encoder on `[1, 128, 3000]` mel features."""
        dtype = self.conv1.weight.dtype
        x = input_features.to(dtype)
        with torch.backends.cudnn.flags(enabled=False):
            x = F.gelu(self.conv1(x))
            x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1) + self.embed_positions.weight.unsqueeze(0)
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)

    @torch.no_grad()
    def forward(self, pcm: torch.Tensor, audio_length: torch.Tensor) -> torch.Tensor:
        """Encode `[1, 1, 480000]` 16 kHz PCM into `[1, 1500, d_model]` encoder hidden states."""
        return self.encode_mel(self.extract_mel(pcm, audio_length))


class _WhisperDecoderLayer(nn.Module):
    """Causal self-attention + pre-projected cross-attention + GELU FFN layer matching `WhisperDecoderLayer`."""

    def __init__(self, cfg: WhisperTurboConfig) -> None:
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(cfg.d_model)
        self.self_attn = _WhisperAttentionProjections(cfg.d_model, cfg.decoder_attention_heads)
        self.encoder_attn_layer_norm = nn.LayerNorm(cfg.d_model)
        self.encoder_attn = _WhisperAttentionProjections(cfg.d_model, cfg.decoder_attention_heads)
        self.final_layer_norm = nn.LayerNorm(cfg.d_model)
        self.fc1: nn.Module = nn.Linear(cfg.d_model, cfg.decoder_ffn_dim, bias=True)
        self.fc2: nn.Module = nn.Linear(cfg.decoder_ffn_dim, cfg.d_model, bias=True)


class WhisperTextDecoder(nn.Module):
    """CUDA-graph-safe 4-layer Whisper decoder with tied `embed_tokens` output head and pre-projected cross-KV."""

    def __init__(
        self,
        cfg: WhisperTurboConfig,
        *,
        max_ctx: int,
        prefill_seq_len: int,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.max_ctx = max_ctx
        self.prefill_seq_len = prefill_seq_len

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_positions = nn.Embedding(cfg.max_target_positions, cfg.d_model)
        self.layers = nn.ModuleList([_WhisperDecoderLayer(cfg) for _ in range(cfg.decoder_layers)])
        self.layer_norm = nn.LayerNorm(cfg.d_model)

        self.register_buffer(
            "sot_token",
            torch.tensor([cfg.decoder_start_token_id], dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer("zero_pos", torch.zeros((1,), dtype=torch.int64), persistent=False)
        self.register_buffer(
            "prefill_seq_arange",
            torch.arange(prefill_seq_len, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "kv_arange",
            torch.arange(max_ctx, dtype=torch.int64),
            persistent=False,
        )

    @torch.no_grad()
    def project_cross_kv(self, encoder_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-project `[1, 1500, d_model]` encoder states into `[1, 4, 20, 1500, 64]` cross-attention K and V."""
        ks: list[torch.Tensor] = []
        vs: list[torch.Tensor] = []
        for layer in self.layers:
            k_i, v_i = layer.encoder_attn.project_kv(encoder_hidden)
            ks.append(k_i)
            vs.append(v_i)
        return torch.stack(ks, dim=1), torch.stack(vs, dim=1)

    def project_logits(self, hidden_2d: torch.Tensor) -> torch.Tensor:
        """Project `[B, d_model]` hidden vectors through tied `embed_tokens.weight` into `[B, vocab]` FP32 logits."""
        return F.linear(hidden_2d, self.embed_tokens.weight).float()

    @torch.no_grad()
    def detect_language(
        self,
        cross_k_slot: torch.Tensor,
        cross_v_slot: torch.Tensor,
    ) -> torch.Tensor:
        """Execute a 1-token zero-sync `<|startoftranscript|>` forward returning `[1]` language token ID."""
        d_model = self.cfg.d_model
        x = (self.embed_tokens(self.sot_token) + self.embed_positions(self.zero_pos)).view(1, 1, d_model)
        for i, layer in enumerate(self.layers):
            h_sa = layer.self_attn_layer_norm(x)
            q_sa = layer.self_attn.project_q(h_sa)
            k_sa, v_sa = layer.self_attn.project_kv(h_sa)
            sa_out = F.scaled_dot_product_attention(q_sa, k_sa, v_sa, scale=1.0)
            sa_out = sa_out.transpose(1, 2).contiguous().view(1, 1, d_model)
            x = x + layer.self_attn.out_proj(sa_out)

            h_ca = layer.encoder_attn_layer_norm(x)
            q_ca = layer.encoder_attn.project_q(h_ca)
            ca_out = F.scaled_dot_product_attention(
                q_ca,
                cross_k_slot[i : i + 1],
                cross_v_slot[i : i + 1],
                scale=1.0,
            )
            ca_out = ca_out.transpose(1, 2).contiguous().view(1, 1, d_model)
            x = x + layer.encoder_attn.out_proj(ca_out)

            x = x + layer.fc2(F.gelu(layer.fc1(layer.final_layer_norm(x))))

        logits = self.project_logits(self.layer_norm(x)[:, 0, :])
        lang_logits = logits[:, self.cfg.first_language_token_id : self.cfg.last_language_token_id + 1]
        return lang_logits.argmax(dim=-1) + self.cfg.first_language_token_id

    @torch.no_grad()
    def prefill(
        self,
        seq_tokens: torch.Tensor,
        self_kv_k: torch.Tensor,
        self_kv_v: torch.Tensor,
        cross_k_slot: torch.Tensor,
        cross_v_slot: torch.Tensor,
        pos_cursor: torch.Tensor,
        query_len: torch.Tensor,
        *,
        slot: torch.Tensor | None = None,
        active: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run static `[1, prefill_seq_len]` causal prefill for `slot` against pre-projected `cross_k_slot` and `cross_v_slot`."""
        seq_len = self.prefill_seq_len
        d_model = self.cfg.d_model
        q_idx = self.prefill_seq_arange
        s_idx = torch.zeros((1,), device=seq_tokens.device, dtype=torch.int64) if slot is None else slot.view(1).long()
        base_pos = pos_cursor.index_select(0, s_idx)
        pos = base_pos + q_idx
        valid_q = q_idx < query_len[0:1]
        write_valid = valid_q if active is None else (valid_q & active)
        # Route padded or inactive positions to sacrificial slot `max_ctx` so active KV positions stay clean.
        write_pos = torch.where(write_valid, pos.clamp(0, self.max_ctx - 1), torch.full_like(pos, self.max_ctx))

        pos_emb_idx = pos.clamp(0, self.cfg.max_target_positions - 1)
        x = (self.embed_tokens(seq_tokens) + self.embed_positions(pos_emb_idx)).unsqueeze(0)

        kv_idx = self.kv_arange.unsqueeze(0)
        q_abs = pos.unsqueeze(1)
        max_valid_pos = (base_pos + query_len[0:1] - 1).clamp(0, self.max_ctx - 1)
        attn_mask = (kv_idx <= q_abs) & (kv_idx <= max_valid_pos.unsqueeze(1))
        fallback_row = kv_idx == 0
        attn_mask = torch.where(valid_q.unsqueeze(1), attn_mask, fallback_row).view(1, 1, seq_len, self.max_ctx)

        for i, layer in enumerate(self.layers):
            h_sa = layer.self_attn_layer_norm(x)
            q_sa = layer.self_attn.project_q(h_sa)
            k_sa, v_sa = layer.self_attn.project_kv(h_sa)
            k_slot = self_kv_k[i].index_select(0, s_idx)[0].clone()
            v_slot = self_kv_v[i].index_select(0, s_idx)[0].clone()
            k_slot.index_copy_(1, write_pos, k_sa[0])
            v_slot.index_copy_(1, write_pos, v_sa[0])
            self_kv_k[i].index_copy_(0, s_idx, k_slot.unsqueeze(0))
            self_kv_v[i].index_copy_(0, s_idx, v_slot.unsqueeze(0))
            k_all = k_slot[:, : self.max_ctx, :].unsqueeze(0)
            v_all = v_slot[:, : self.max_ctx, :].unsqueeze(0)
            sa_out = F.scaled_dot_product_attention(q_sa, k_all, v_all, attn_mask=attn_mask, scale=1.0)
            sa_out = sa_out.transpose(1, 2).contiguous().view(1, seq_len, d_model)
            x = x + layer.self_attn.out_proj(sa_out)

            h_ca = layer.encoder_attn_layer_norm(x)
            q_ca = layer.encoder_attn.project_q(h_ca)
            ca_out = F.scaled_dot_product_attention(
                q_ca,
                cross_k_slot[i : i + 1],
                cross_v_slot[i : i + 1],
                scale=1.0,
            )
            ca_out = ca_out.transpose(1, 2).contiguous().view(1, seq_len, d_model)
            x = x + layer.encoder_attn.out_proj(ca_out)

            x = x + layer.fc2(F.gelu(layer.fc1(layer.final_layer_norm(x))))

        last_q = (query_len[0:1] - 1).clamp(0, seq_len - 1)
        h_last = self.layer_norm(x.index_select(1, last_q))[:, 0, :]
        return self.project_logits(h_last)

    @torch.no_grad()
    def decode(
        self,
        token_id: torch.Tensor,
        self_kv_k: torch.Tensor,
        self_kv_v: torch.Tensor,
        cross_k_slot: torch.Tensor,
        cross_v_slot: torch.Tensor,
        pos_cursor: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
        slot_active: torch.Tensor | None = None,
        slot_row_idx: torch.Tensor | None = None,
        active: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run a batched `[B, 1]` autoregressive decode step across `B` active streams."""
        d_model = self.cfg.d_model
        bsz = token_id.numel()
        tok = token_id.view(bsz)
        s_ids = torch.zeros((bsz,), device=tok.device, dtype=torch.int64) if slots is None else slots.view(bsz).long()
        if pos_cursor.numel() == bsz:
            pos_b = pos_cursor.view(bsz).clamp(0, self.max_ctx - 1)
        else:
            pos_b = pos_cursor.index_select(0, s_ids).clamp(0, self.max_ctx - 1)
        act_b = None if active is None else active.view(bsz)
        write_pos = pos_b if act_b is None else torch.where(act_b, pos_b, torch.full_like(pos_b, self.max_ctx))
        pos_emb_idx = pos_b.clamp(0, self.cfg.max_target_positions - 1)
        x = (self.embed_tokens(tok) + self.embed_positions(pos_emb_idx)).view(bsz, 1, d_model)
        attn_mask = (self.kv_arange.unsqueeze(0) <= pos_b.unsqueeze(1)).view(bsz, 1, 1, self.max_ctx)

        ck_b = cross_k_slot.unsqueeze(0) if cross_k_slot.ndim == 4 else cross_k_slot
        cv_b = cross_v_slot.unsqueeze(0) if cross_v_slot.ndim == 4 else cross_v_slot
        rec_slots = self_kv_k.shape[1]

        for i, layer in enumerate(self.layers):
            h_sa = layer.self_attn_layer_norm(x)
            q_sa = layer.self_attn.project_q(h_sa)
            k_sa, v_sa = layer.self_attn.project_kv(h_sa)
            k_batch = self_kv_k[i].index_select(0, s_ids)
            v_batch = self_kv_v[i].index_select(0, s_ids)
            wp_idx = write_pos.view(bsz, 1, 1, 1).expand(bsz, k_batch.shape[1], 1, k_batch.shape[3])
            k_batch = k_batch.scatter(2, wp_idx, k_sa)
            v_batch = v_batch.scatter(2, wp_idx, v_sa)
            if slot_active is not None and slot_row_idx is not None:
                m4 = slot_active.view(rec_slots, 1, 1, 1)
                self_kv_k[i].copy_(torch.where(m4, k_batch.index_select(0, slot_row_idx), self_kv_k[i]))
                self_kv_v[i].copy_(torch.where(m4, v_batch.index_select(0, slot_row_idx), self_kv_v[i]))
            else:
                self_kv_k[i].index_copy_(0, s_ids, k_batch)
                self_kv_v[i].index_copy_(0, s_ids, v_batch)
            k_all = k_batch[:, :, : self.max_ctx, :]
            v_all = v_batch[:, :, : self.max_ctx, :]
            sa_out = F.scaled_dot_product_attention(q_sa, k_all, v_all, attn_mask=attn_mask, scale=1.0)
            sa_out = sa_out.transpose(1, 2).contiguous().view(bsz, 1, d_model)
            x = x + layer.self_attn.out_proj(sa_out)

            h_ca = layer.encoder_attn_layer_norm(x)
            q_ca = layer.encoder_attn.project_q(h_ca)
            ca_out = F.scaled_dot_product_attention(
                q_ca,
                ck_b[:, i],
                cv_b[:, i],
                scale=1.0,
            )
            ca_out = ca_out.transpose(1, 2).contiguous().view(bsz, 1, d_model)
            x = x + layer.encoder_attn.out_proj(ca_out)

            x = x + layer.fc2(F.gelu(layer.fc1(layer.final_layer_norm(x))))

        return self.project_logits(self.layer_norm(x)[:, 0, :])


def warm_whisper_mxfp8_capacities(
    audio_encoder: WhisperAudioEncoder,
    text_decoder: WhisperTextDecoder,
    row_counts: tuple[int, ...],
    device: torch.device,
) -> None:
    """Warm heuristic `b12x` MXFP8 GEMM plans for all distinct `(M, in_features, out_features)` shapes."""
    seen: set[tuple[int, int, int]] = set()
    for root in (audio_encoder, text_decoder):
        for mod in root.modules():
            if isinstance(mod, WhisperMxfp8Linear):
                for m in row_counts:
                    key = (m, mod.in_features, mod.out_features)
                    if key not in seen:
                        seen.add(key)
                        dummy = torch.zeros((m, mod.in_features), device=device, dtype=torch.bfloat16)
                        _ = mod(dummy)


def quantize_whisper_linears_online(
    module: nn.Module,
    *,
    device: torch.device,
    allocate: Callable[..., torch.Tensor] | None = None,
) -> int:
    """Replace all `nn.Linear` submodules inside `layers` of an initialized BF16 Whisper module with MXFP8 linears."""
    alloc = torch.empty if allocate is None else allocate
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            w_bf16 = child.weight.detach().to(device=device, dtype=torch.bfloat16)
            bias_param: nn.Parameter | None = None
            if child.bias is not None:
                b_dst = alloc(child.bias.shape, dtype=torch.bfloat16, device=device)
                b_dst.copy_(child.bias.detach())
                bias_param = nn.Parameter(b_dst, requires_grad=False)
            mx_mod, _ = WhisperMxfp8Linear.from_bf16_weight(w_bf16, bias_param, allocate=allocate)
            setattr(module, name, mx_mod)
        else:
            quantize_whisper_linears_online(child, device=device, allocate=allocate)

    total = sum(p.numel() * p.element_size() for p in module.parameters())
    for sub in module.modules():
        if isinstance(sub, WhisperMxfp8Linear):
            total += sub.values.numel() * sub.values.element_size()
            total += sub.scale_mma.numel() * sub.scale_mma.element_size()
    return total


def _open_checkpoint_tensors(snapshot_dir: Path):
    index_path = snapshot_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        shard_names = sorted(set(weight_map.values()))
    else:
        shard_names = ["model.safetensors"]
    handles = [safe_open(str(snapshot_dir / fn), framework="pt", device="cpu") for fn in shard_names]
    key_to_handle: dict[str, Any] = {}
    for handle in handles:
        for k in handle.keys():  # noqa: SIM118
            key_to_handle[k] = handle
    return handles, key_to_handle


@torch.no_grad()
def load_whisper_from_safetensors_streaming(
    snapshot_dir: str | Path,
    cfg: WhisperTurboConfig,
    *,
    max_ctx: int,
    prefill_seq_len: int,
    device: torch.device,
    quantization: str = "bf16",
    allocate: Callable[..., torch.Tensor] | None = None,
    record_buffer: Callable[[torch.Tensor], None] | None = None,
) -> tuple[WhisperAudioEncoder, WhisperTextDecoder, int]:
    """Stream Whisper encoder and decoder weights onto `device` without duplicating full-precision copies."""
    if quantization not in ("bf16", "mxfp8"):
        raise ValueError(f"unsupported Whisper quantization {quantization!r}")

    root = Path(snapshot_dir)
    alloc = torch.empty if allocate is None else allocate
    weights_bytes = 0
    consumed_keys: set[str] = set()

    with torch.device("meta"):
        audio_encoder = WhisperAudioEncoder(cfg)
        text_decoder = WhisperTextDecoder(cfg, max_ctx=max_ctx, prefill_seq_len=prefill_seq_len)

    handles, key_to_handle = _open_checkpoint_tensors(root)
    try:

        def fetch_cpu(key: str) -> torch.Tensor:
            if key not in key_to_handle:
                raise KeyError(f"missing Whisper checkpoint tensor {key!r}")
            consumed_keys.add(key)
            return key_to_handle[key].get_tensor(key)

        def make_bf16_param(key: str) -> nn.Parameter:
            nonlocal weights_bytes
            cpu_t = fetch_cpu(key)
            dst = alloc(cpu_t.shape, dtype=torch.bfloat16, device=device)
            dst.copy_(cpu_t)
            weights_bytes += dst.numel() * dst.element_size()
            return nn.Parameter(dst, requires_grad=False)

        def bind_linear(owner: nn.Module, attr: str, prefix: str, *, has_bias: bool) -> None:
            nonlocal weights_bytes
            bias_param = make_bf16_param(f"{prefix}.bias") if has_bias else None
            if quantization == "mxfp8":
                tmp_w = fetch_cpu(f"{prefix}.weight").to(device=device, dtype=torch.bfloat16)
                mx_mod, nb = WhisperMxfp8Linear.from_bf16_weight(tmp_w, bias_param, allocate=allocate)
                del tmp_w
                weights_bytes += nb
                setattr(owner, attr, mx_mod)
            else:
                lin = getattr(owner, attr)
                lin.weight = make_bf16_param(f"{prefix}.weight")
                if has_bias:
                    lin.bias = bias_param
                else:
                    lin.register_parameter("bias", None)

        # Encoder stem, sinusoidal positional table, 32 encoder layers, and post-norm.
        audio_encoder.conv1.weight = make_bf16_param("model.encoder.conv1.weight")
        audio_encoder.conv1.bias = make_bf16_param("model.encoder.conv1.bias")
        audio_encoder.conv2.weight = make_bf16_param("model.encoder.conv2.weight")
        audio_encoder.conv2.bias = make_bf16_param("model.encoder.conv2.bias")
        audio_encoder.embed_positions.weight = make_bf16_param("model.encoder.embed_positions.weight")
        audio_encoder.layer_norm.weight = make_bf16_param("model.encoder.layer_norm.weight")
        audio_encoder.layer_norm.bias = make_bf16_param("model.encoder.layer_norm.bias")

        for l_idx, enc_layer in enumerate(audio_encoder.layers):
            lp = f"model.encoder.layers.{l_idx}"
            enc_layer.self_attn_layer_norm.weight = make_bf16_param(f"{lp}.self_attn_layer_norm.weight")
            enc_layer.self_attn_layer_norm.bias = make_bf16_param(f"{lp}.self_attn_layer_norm.bias")
            bind_linear(enc_layer.self_attn, "q_proj", f"{lp}.self_attn.q_proj", has_bias=True)
            bind_linear(enc_layer.self_attn, "k_proj", f"{lp}.self_attn.k_proj", has_bias=False)
            bind_linear(enc_layer.self_attn, "v_proj", f"{lp}.self_attn.v_proj", has_bias=True)
            bind_linear(enc_layer.self_attn, "out_proj", f"{lp}.self_attn.out_proj", has_bias=True)
            enc_layer.final_layer_norm.weight = make_bf16_param(f"{lp}.final_layer_norm.weight")
            enc_layer.final_layer_norm.bias = make_bf16_param(f"{lp}.final_layer_norm.bias")
            bind_linear(enc_layer, "fc1", f"{lp}.fc1", has_bias=True)
            bind_linear(enc_layer, "fc2", f"{lp}.fc2", has_bias=True)

        # Decoder embeddings, 4 decoder layers, and post-norm (`proj_out` is tied to `embed_tokens`).
        text_decoder.embed_tokens.weight = make_bf16_param("model.decoder.embed_tokens.weight")
        text_decoder.embed_positions.weight = make_bf16_param("model.decoder.embed_positions.weight")
        text_decoder.layer_norm.weight = make_bf16_param("model.decoder.layer_norm.weight")
        text_decoder.layer_norm.bias = make_bf16_param("model.decoder.layer_norm.bias")

        if "proj_out.weight" in key_to_handle:
            consumed_keys.add("proj_out.weight")

        for l_idx, dec_layer in enumerate(text_decoder.layers):
            lp = f"model.decoder.layers.{l_idx}"
            dec_layer.self_attn_layer_norm.weight = make_bf16_param(f"{lp}.self_attn_layer_norm.weight")
            dec_layer.self_attn_layer_norm.bias = make_bf16_param(f"{lp}.self_attn_layer_norm.bias")
            bind_linear(dec_layer.self_attn, "q_proj", f"{lp}.self_attn.q_proj", has_bias=True)
            bind_linear(dec_layer.self_attn, "k_proj", f"{lp}.self_attn.k_proj", has_bias=False)
            bind_linear(dec_layer.self_attn, "v_proj", f"{lp}.self_attn.v_proj", has_bias=True)
            bind_linear(dec_layer.self_attn, "out_proj", f"{lp}.self_attn.out_proj", has_bias=True)

            dec_layer.encoder_attn_layer_norm.weight = make_bf16_param(f"{lp}.encoder_attn_layer_norm.weight")
            dec_layer.encoder_attn_layer_norm.bias = make_bf16_param(f"{lp}.encoder_attn_layer_norm.bias")
            bind_linear(dec_layer.encoder_attn, "q_proj", f"{lp}.encoder_attn.q_proj", has_bias=True)
            bind_linear(dec_layer.encoder_attn, "k_proj", f"{lp}.encoder_attn.k_proj", has_bias=False)
            bind_linear(dec_layer.encoder_attn, "v_proj", f"{lp}.encoder_attn.v_proj", has_bias=True)
            bind_linear(dec_layer.encoder_attn, "out_proj", f"{lp}.encoder_attn.out_proj", has_bias=True)

            dec_layer.final_layer_norm.weight = make_bf16_param(f"{lp}.final_layer_norm.weight")
            dec_layer.final_layer_norm.bias = make_bf16_param(f"{lp}.final_layer_norm.bias")
            bind_linear(dec_layer, "fc1", f"{lp}.fc1", has_bias=True)
            bind_linear(dec_layer, "fc2", f"{lp}.fc2", has_bias=True)

        unexpected = sorted(set(key_to_handle) - consumed_keys)
        if unexpected:
            raise ValueError(f"unconsumed Whisper checkpoint tensors: {unexpected[:8]}")
    finally:
        del handles

    def bind_non_weight_buffer(owner: nn.Module, name: str, val: torch.Tensor) -> None:
        dst = alloc(val.shape, dtype=val.dtype, device=device)
        dst.copy_(val)
        if record_buffer is not None:
            record_buffer(dst)
        owner.register_buffer(name, dst, persistent=False)

    bind_non_weight_buffer(
        audio_encoder,
        "stft_basis",
        _build_whisper_stft_basis(WHISPER_N_FFT, device=device),
    )
    bind_non_weight_buffer(
        audio_encoder,
        "mel_filters",
        _slaney_mel_filterbank(
            WHISPER_SAMPLE_RATE,
            WHISPER_N_FFT,
            cfg.num_mel_bins,
            0.0,
            WHISPER_SAMPLE_RATE / 2.0,
        ).T.contiguous(),
    )
    bind_non_weight_buffer(
        audio_encoder,
        "sample_arange",
        torch.arange(WHISPER_MAX_SAMPLES, dtype=torch.int64).view(1, WHISPER_MAX_SAMPLES),
    )
    bind_non_weight_buffer(
        text_decoder,
        "sot_token",
        torch.tensor([cfg.decoder_start_token_id], dtype=torch.int64),
    )
    bind_non_weight_buffer(text_decoder, "zero_pos", torch.zeros((1,), dtype=torch.int64))
    bind_non_weight_buffer(
        text_decoder,
        "prefill_seq_arange",
        torch.arange(prefill_seq_len, dtype=torch.int64),
    )
    bind_non_weight_buffer(
        text_decoder,
        "kv_arange",
        torch.arange(max_ctx, dtype=torch.int64),
    )

    audio_encoder.eval().requires_grad_(False)
    text_decoder.eval().requires_grad_(False)
    return audio_encoder, text_decoder, weights_bytes
