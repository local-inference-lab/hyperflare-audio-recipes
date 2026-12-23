# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe PyTorch implementation of Fun-ASR-Nano-2512 (SANM encoder + adaptor + Qwen3 decoder)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Self

import torch
import torch.nn.functional as F
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from safetensors import safe_open
from torch import nn

from .config import FunAsrNanoConfig
from .recipe import ASR_MAX_SAMPLES, ASR_SAMPLE_RATE

ASR_WIN_SIZE = 400
ASR_HOP_SIZE = 160
ASR_FFT_SIZE = 512
ASR_LFR_N = 6
ASR_MAX_MEL = 1 + (ASR_MAX_SAMPLES - ASR_WIN_SIZE) // ASR_HOP_SIZE  # 2998
ASR_MAX_LFR = (ASR_MAX_MEL + ASR_LFR_N - 1) // ASR_LFR_N  # 500
ASR_MAX_AUDIO_TOKENS = 63


class SafetensorsCheckpoint:
    """Reader for single-file or sharded safetensors checkpoints."""

    def __init__(self, snapshot: Path) -> None:
        root = Path(snapshot)
        single = root / "model.safetensors"
        index = root / "model.safetensors.index.json"
        if single.is_file():
            self._files = [single]
            self._key_to_file: dict[str, Path] | None = None
        elif index.is_file():
            weight_map = json.loads(index.read_text()).get("weight_map", {})
            self._key_to_file = {k: root / v for k, v in weight_map.items()}
            self._files = sorted(set(self._key_to_file.values()))
        else:
            self._files = sorted(root.glob("*.safetensors"))
            if not self._files:
                raise FileNotFoundError(f"no safetensors files found in {root}")
            self._key_to_file = None
        self._handles: dict[Path, object] = {}

    def __enter__(self) -> Self:
        for path in self._files:
            self._handles[path] = safe_open(str(path), framework="pt").__enter__()
        if self._key_to_file is None:
            self._key_to_file = {}
            for path, handle in self._handles.items():
                for key in handle.keys():  # noqa: SIM118 - safetensors handle exposes keys(), not __iter__
                    self._key_to_file[key] = path
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for handle in self._handles.values():
            handle.__exit__(exc_type, exc, tb)
        self._handles.clear()

    def __iter__(self):
        return iter(self._key_to_file)

    def keys(self):
        return self._key_to_file.keys()

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._handles[self._key_to_file[key]].get_tensor(key)


def _persist_module(mod: nn.Module, device: torch.device, param_dtype: torch.dtype) -> None:
    """Move parameters and buffers into persistent storage and register numeric tensors."""
    for sub in mod.modules():
        for name, param in list(sub._parameters.items()):
            if param is not None:
                tensor = persistent_copy(param.data.to(device=device, dtype=param_dtype))
                record_numeric_tensor(tensor)
                sub._parameters[name] = nn.Parameter(tensor, requires_grad=False)
        for name, buf in list(sub._buffers.items()):
            if buf is not None:
                tensor = persistent_copy(buf.data.to(device=device))
                record_numeric_tensor(tensor)
                sub._buffers[name] = tensor
    mod.eval()


def _build_kaldi_mel_banks(
    num_mel_bins: int,
    fft_size: int = ASR_FFT_SIZE,
    sample_freq: float = float(ASR_SAMPLE_RATE),
    low_freq: float = 20.0,
    high_freq: float = 0.0,
) -> torch.Tensor:
    """Build triangular Kaldi mel filterbank matching torchaudio.compliance.kaldi.get_mel_banks."""
    num_fft_bins = fft_size // 2
    nyquist = 0.5 * sample_freq
    hi = nyquist + high_freq if high_freq <= 0.0 else high_freq
    fft_bin_width = sample_freq / fft_size

    def hz_to_mel(freq: float) -> float:
        return 1127.0 * math.log(1.0 + freq / 700.0)

    mel_low = hz_to_mel(low_freq)
    mel_hi = hz_to_mel(hi)
    mel_delta = (mel_hi - mel_low) / (num_mel_bins + 1)

    bins = torch.arange(num_mel_bins, dtype=torch.float64).unsqueeze(1)
    left_mel = mel_low + bins * mel_delta
    center_mel = mel_low + (bins + 1.0) * mel_delta
    right_mel = mel_low + (bins + 2.0) * mel_delta

    freqs = torch.arange(num_fft_bins, dtype=torch.float64).unsqueeze(0) * fft_bin_width
    mel = 1127.0 * torch.log(1.0 + freqs / 700.0)

    up_slope = (mel - left_mel) / (center_mel - left_mel)
    down_slope = (right_mel - mel) / (right_mel - center_mel)
    banks = torch.maximum(torch.zeros_like(up_slope), torch.minimum(up_slope, down_slope))
    banks = F.pad(banks, (0, 1), mode="constant", value=0.0)
    return banks.to(torch.float32)


def _build_kaldi_hamming_window(win_size: int = ASR_WIN_SIZE) -> torch.Tensor:
    step = 2.0 * math.pi / (win_size - 1)
    idx = torch.arange(win_size, dtype=torch.float64)
    return (0.54 - 0.46 * torch.cos(step * idx)).to(torch.float32)


def _apply_time_mask(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return x * mask.transpose(1, 2)


class _SANMLayer(nn.Module):
    def __init__(
        self,
        in_size: int,
        size: int,
        heads: int,
        ffn_units: int,
        kernel_size: int,
        eps: float,
        add_norm: bool,
    ) -> None:
        super().__init__()
        self.in_size = in_size
        self.size = size
        self.heads = heads
        self.d_k = size // heads
        self.input_layernorm = nn.LayerNorm(in_size, eps=eps)
        self.q_proj = nn.Linear(in_size, size)
        self.k_proj = nn.Linear(in_size, size)
        self.v_proj = nn.Linear(in_size, size)
        self.o_proj = nn.Linear(size, size)
        self.fsmn_conv = nn.Conv1d(
            size,
            size,
            kernel_size,
            stride=1,
            padding=(kernel_size - 1) // 2,
            groups=size,
            bias=False,
        )
        self.post_attention_layernorm = nn.LayerNorm(size, eps=eps)
        self.fc1 = nn.Linear(size, ffn_units)
        self.fc2 = nn.Linear(ffn_units, size)
        self.final_layernorm = nn.LayerNorm(size, eps=eps) if add_norm else nn.Identity()

    def forward(self, x: torch.Tensor, mask: torch.Tensor, add_mask: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.input_layernorm(x)
        bsz, seqlen, _ = h.shape
        q = self.q_proj(h).view(bsz, seqlen, self.heads, self.d_k).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seqlen, self.heads, self.d_k).transpose(1, 2)
        v = self.v_proj(h)
        v_h = v.view(bsz, seqlen, self.heads, self.d_k).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v_h, attn_mask=add_mask, dropout_p=0.0, is_causal=False)
        attn = self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seqlen, self.size))

        v_masked = _apply_time_mask(v, mask)
        fsmn = _apply_time_mask(self.fsmn_conv(v_masked.transpose(1, 2)).transpose(1, 2) + v_masked, mask)

        out = _apply_time_mask(attn + fsmn, mask)
        if self.in_size == self.size:
            out = residual + out
        residual = out
        h2 = self.post_attention_layernorm(out)
        out = residual + self.fc2(F.relu(self.fc1(h2)))
        out = _apply_time_mask(out, mask)
        return _apply_time_mask(self.final_layernorm(out), mask)


class _AdaptorLayer(nn.Module):
    def __init__(self, size: int, heads: int, ffn_dim: int, eps: float) -> None:
        super().__init__()
        self.size = size
        self.heads = heads
        self.d_k = size // heads
        self.input_layernorm = nn.LayerNorm(size, eps=eps)
        self.q_proj = nn.Linear(size, size)
        self.k_proj = nn.Linear(size, size)
        self.v_proj = nn.Linear(size, size)
        self.o_proj = nn.Linear(size, size)
        self.post_attention_layernorm = nn.LayerNorm(size, eps=eps)
        self.fc1 = nn.Linear(size, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, add_mask: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.input_layernorm(x)
        bsz, seqlen, _ = h.shape
        q = self.q_proj(h).view(bsz, seqlen, self.heads, self.d_k).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seqlen, self.heads, self.d_k).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seqlen, self.heads, self.d_k).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=add_mask, dropout_p=0.0, is_causal=False)
        attn = self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seqlen, self.size))
        x = _apply_time_mask(residual + attn, mask)
        residual = x
        h2 = self.post_attention_layernorm(x)
        x = residual + self.fc2(F.relu(self.fc1(h2)))
        return _apply_time_mask(x, mask)


class FunAsrAudioEncoder(nn.Module):
    """CUDA-graph-safe Kaldi fbank + LFR + SANM encoder + adaptor projector."""

    def __init__(self, cfg: FunAsrNanoConfig) -> None:
        super().__init__()
        audio = cfg.audio
        adaptor = cfg.adaptor
        self.lfr_m = audio.num_stacked_frames
        self.num_mel_bins = audio.num_mel_bins
        self.audio_hidden = audio.hidden_size
        in_dim = audio.num_stacked_frames * audio.num_mel_bins

        self.register_buffer("mel_banks_T", _build_kaldi_mel_banks(audio.num_mel_bins).t().contiguous())
        self.register_buffer("hamming", _build_kaldi_hamming_window())

        # Fixed 512-point DFT basis applied via GEMM to avoid cuFFT plan allocations during graph capture.
        n = torch.arange(ASR_WIN_SIZE, dtype=torch.float64)[:, None]
        k = torch.arange(ASR_FFT_SIZE // 2 + 1, dtype=torch.float64)[None, :]
        angles = (2.0 * math.pi / ASR_FFT_SIZE) * (n * k)
        self.register_buffer("dft_cos", torch.cos(angles).to(torch.float32).contiguous())
        self.register_buffer("dft_sin", (-torch.sin(angles)).to(torch.float32).contiguous())

        positions = torch.arange(1, ASR_MAX_LFR + 1, dtype=torch.float32)
        log_inc = math.log(10_000.0) / (in_dim / 2 - 1)
        inv = torch.exp(torch.arange(in_dim // 2, dtype=torch.float32) * (-log_inc))
        scaled = positions.view(1, -1, 1) * inv.view(1, 1, -1)
        self.register_buffer("pos_enc", torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=2).to(torch.bfloat16))

        k_grid = torch.arange(ASR_MAX_LFR, dtype=torch.int64)[:, None] * ASR_LFR_N
        j_grid = torch.arange(audio.num_stacked_frames, dtype=torch.int64)[None, :] - (audio.num_stacked_frames - 1) // 2
        self.register_buffer("lfr_base_idx", k_grid + j_grid)
        self.register_buffer("lfr_arange", torch.arange(ASR_MAX_LFR, dtype=torch.int64))

        main_layers = audio.num_hidden_layers - audio.num_timestamp_prediction_layers
        norm_indices = {main_layers - 1, audio.num_hidden_layers - 1}
        self.sanm_layers = nn.ModuleList(
            [
                _SANMLayer(
                    in_dim if i == 0 else audio.hidden_size,
                    audio.hidden_size,
                    audio.num_attention_heads,
                    audio.intermediate_size,
                    audio.fsmn_kernel_size,
                    audio.layer_norm_eps,
                    add_norm=(i in norm_indices),
                )
                for i in range(audio.num_hidden_layers)
            ]
        )
        self.linear_1 = nn.Linear(audio.hidden_size, adaptor.projector_hidden_size)
        self.linear_2 = nn.Linear(adaptor.projector_hidden_size, adaptor.hidden_size)
        self.adaptor_layers = nn.ModuleList(
            [
                _AdaptorLayer(
                    adaptor.hidden_size,
                    adaptor.num_attention_heads,
                    adaptor.intermediate_size,
                    adaptor.layer_norm_eps,
                )
                for _ in range(adaptor.num_hidden_layers)
            ]
        )

    @classmethod
    def from_checkpoint(cls, snapshot: Path, cfg: FunAsrNanoConfig, device: torch.device) -> FunAsrAudioEncoder:
        mod = cls(cfg)
        state_dict: dict[str, torch.Tensor] = {}
        with SafetensorsCheckpoint(snapshot) as ckpt:
            for key in ckpt:
                if key.startswith("model.audio_tower.layers."):
                    rest = key[len("model.audio_tower.layers.") :]
                    rest = (
                        rest.replace(".self_attn.fsmn.conv.", ".fsmn_conv.")
                        .replace(".self_attn.q_proj.", ".q_proj.")
                        .replace(".self_attn.k_proj.", ".k_proj.")
                        .replace(".self_attn.v_proj.", ".v_proj.")
                        .replace(".self_attn.o_proj.", ".o_proj.")
                        .replace(".mlp.fc1.", ".fc1.")
                        .replace(".mlp.fc2.", ".fc2.")
                    )
                    state_dict["sanm_layers." + rest] = ckpt.get_tensor(key)
                elif key.startswith("model.multi_modal_projector.linear_"):
                    state_dict[key[len("model.multi_modal_projector.") :]] = ckpt.get_tensor(key)
                elif key.startswith("model.multi_modal_projector.layers."):
                    rest = key[len("model.multi_modal_projector.layers.") :]
                    rest = (
                        rest.replace(".self_attn.q_proj.", ".q_proj.")
                        .replace(".self_attn.k_proj.", ".k_proj.")
                        .replace(".self_attn.v_proj.", ".v_proj.")
                        .replace(".self_attn.o_proj.", ".o_proj.")
                        .replace(".mlp.fc1.", ".fc1.")
                        .replace(".mlp.fc2.", ".fc2.")
                    )
                    state_dict["adaptor_layers." + rest] = ckpt.get_tensor(key)

        missing, unexpected = mod.load_state_dict(state_dict, strict=False)
        precomputed = {"mel_banks_T", "hamming", "dft_cos", "dft_sin", "pos_enc", "lfr_base_idx", "lfr_arange"}
        real_missing = [m for m in missing if m not in precomputed]
        if real_missing or unexpected:
            raise RuntimeError(
                f"Fun-ASR encoder weight mismatch: missing={real_missing[:5]} unexpected={unexpected[:5]}"
            )
        _persist_module(mod, device, torch.bfloat16)
        return mod

    def forward(self, audio_pcm: torch.Tensor, audio_length_1: torch.Tensor) -> torch.Tensor:
        """Encode planar float32 PCM + [1] int32 sample count -> [ASR_MAX_AUDIO_TOKENS, H] bf16."""
        wav = audio_pcm.reshape(-1)[:ASR_MAX_SAMPLES] * 32768.0
        frames = wav.unfold(0, ASR_WIN_SIZE, ASR_HOP_SIZE)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        prev = torch.cat([frames[:, :1], frames[:, :-1]], dim=-1)
        frames = frames - 0.97 * prev

        windowed = frames * self.hamming.unsqueeze(0)
        dft_re = torch.mm(windowed, self.dft_cos)
        dft_im = torch.mm(windowed, self.dft_sin)
        spec = dft_re * dft_re + dft_im * dft_im
        fbank = torch.mm(spec, self.mel_banks_T).clamp(min=1.1920929e-7).log()

        n_samples = audio_length_1.to(torch.int64).clamp(min=ASR_WIN_SIZE, max=ASR_MAX_SAMPLES)
        t_mel = (1 + (n_samples - ASR_WIN_SIZE) // ASR_HOP_SIZE).clamp(min=1, max=ASR_MAX_MEL)
        t_lfr = ((t_mel + ASR_LFR_N - 1) // ASR_LFR_N).clamp(min=1, max=ASR_MAX_LFR)

        mel_idx = self.lfr_base_idx.clamp(min=0).minimum(t_mel.view(1, 1) - 1)
        lfr = fbank[mel_idx.reshape(-1)].view(1, ASR_MAX_LFR, self.lfr_m * self.num_mel_bins).to(torch.bfloat16)

        valid = self.lfr_arange < t_lfr
        mask = valid.to(torch.bfloat16).view(1, 1, ASR_MAX_LFR)
        add_mask = torch.where(
            valid.view(1, 1, 1, ASR_MAX_LFR),
            torch.zeros((1, 1, 1, ASR_MAX_LFR), dtype=torch.bfloat16, device=lfr.device),
            torch.full((1, 1, 1, ASR_MAX_LFR), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device=lfr.device),
        )

        xs = lfr * (self.audio_hidden**0.5) + self.pos_enc
        xs = _apply_time_mask(xs, mask)
        for layer in self.sanm_layers:
            xs = layer(xs, mask, add_mask)

        h = self.linear_2(F.relu(self.linear_1(xs)))
        h = _apply_time_mask(h, mask)
        for layer in self.adaptor_layers:
            h = layer(h, mask, add_mask)
        return h[0, :ASR_MAX_AUDIO_TOKENS, :].contiguous()


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return (q * cos + _rotate_half(q) * sin), (k * cos + _rotate_half(k) * sin)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight, self.eps)


class _SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Qwen3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kv_repeat = num_heads // num_kv_heads
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = _RMSNorm(head_dim, rms_norm_eps)
        self.k_norm = _RMSNorm(head_dim, rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos_step: torch.Tensor,
        sin_step: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        write_pos: torch.Tensor,
        attn_mask: torch.Tensor,
        max_ctx: int,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(bsz, seqlen, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, cos_step, sin_step)

        k_cache[0].index_copy_(1, write_pos, k[0])
        v_cache[0].index_copy_(1, write_pos, v[0])

        k_all = k_cache[:, :, :max_ctx, :]
        v_all = v_cache[:, :, :max_ctx, :]
        if self.kv_repeat > 1:
            k_all = k_all.repeat_interleave(self.kv_repeat, dim=1)
            v_all = v_all.repeat_interleave(self.kv_repeat, dim=1)

        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        return self.o_proj(out)


class _Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float,
    ) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(hidden_size, rms_norm_eps)
        self.self_attn = _Qwen3Attention(hidden_size, num_heads, num_kv_heads, head_dim, rms_norm_eps)
        self.post_attention_layernorm = _RMSNorm(hidden_size, rms_norm_eps)
        self.mlp = _SwiGLUMLP(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos_step: torch.Tensor,
        sin_step: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        write_pos: torch.Tensor,
        attn_mask: torch.Tensor,
        max_ctx: int,
    ) -> torch.Tensor:
        x = x + self.self_attn(
            self.input_layernorm(x), cos_step, sin_step, k_cache, v_cache, write_pos, attn_mask, max_ctx
        )
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3LanguageModel(nn.Module):
    """CUDA-graph-safe Qwen3-0.6B decoder with static KV cache and precomputed RoPE tables."""

    def __init__(self, cfg: FunAsrNanoConfig, *, max_ctx: int, prefill_chunk: int) -> None:
        super().__init__()
        t = cfg.text
        self.max_ctx = max_ctx
        self.prefill_chunk = prefill_chunk
        self.head_dim = t.head_dim
        self.embed_tokens = nn.Embedding(t.vocab_size, t.hidden_size)
        self.layers = nn.ModuleList(
            [
                _Qwen3DecoderLayer(
                    t.hidden_size,
                    t.intermediate_size,
                    t.num_attention_heads,
                    t.num_key_value_heads,
                    t.head_dim,
                    t.rms_norm_eps,
                )
                for _ in range(t.num_hidden_layers)
            ]
        )
        self.norm = _RMSNorm(t.hidden_size, t.rms_norm_eps)
        self.lm_head = None if t.tie_word_embeddings else nn.Linear(t.hidden_size, t.vocab_size, bias=False)

        inv_freq = 1.0 / (t.rope_theta ** (torch.arange(0, t.head_dim, 2, dtype=torch.float32) / t.head_dim))
        positions = torch.arange(max_ctx + 16, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", emb.cos().to(torch.bfloat16))
        self.register_buffer("rope_sin", emb.sin().to(torch.bfloat16))
        self.register_buffer("prefill_arange", torch.arange(prefill_chunk, dtype=torch.int64))
        self.register_buffer("ctx_arange", torch.arange(max_ctx, dtype=torch.int64))
        self.register_buffer("scratch_pos", torch.full((prefill_chunk,), max_ctx, dtype=torch.int64))

    @classmethod
    def from_checkpoint(
        cls,
        snapshot: Path,
        cfg: FunAsrNanoConfig,
        device: torch.device,
        *,
        max_ctx: int,
        prefill_chunk: int,
    ) -> Qwen3LanguageModel:
        mod = cls(cfg, max_ctx=max_ctx, prefill_chunk=prefill_chunk)
        state_dict: dict[str, torch.Tensor] = {}
        prefix = "model.language_model."
        with SafetensorsCheckpoint(snapshot) as ckpt:
            for key in ckpt:
                if key.startswith(prefix):
                    state_dict[key[len(prefix) :]] = ckpt.get_tensor(key)
                elif key == "lm_head.weight" and mod.lm_head is not None:
                    state_dict[key] = ckpt.get_tensor(key)

        missing, unexpected = mod.load_state_dict(state_dict, strict=False)
        precomputed = {"rope_cos", "rope_sin", "prefill_arange", "ctx_arange", "scratch_pos"}
        real_missing = [m for m in missing if m not in precomputed]
        if real_missing or unexpected:
            raise RuntimeError(
                f"Fun-ASR language model weight mismatch: missing={real_missing[:5]} unexpected={unexpected[:5]}"
            )
        _persist_module(mod, device, torch.bfloat16)
        return mod

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(h).float()
        return F.linear(h, self.embed_tokens.weight).float()

    def prefill(
        self,
        hidden: torch.Tensor,
        kv_k: torch.Tensor,
        kv_v: torch.Tensor,
        pos_cursor: torch.Tensor,
        n_tok: torch.Tensor,
    ) -> torch.Tensor:
        """Run one static prefill chunk [1, prefill_chunk, H] and return [1, vocab] float32 logits."""
        q_pos = (pos_cursor[0:1] + self.prefill_arange).clamp(0, self.max_ctx - 1)
        write_pos = torch.where(self.prefill_arange < n_tok, q_pos, self.scratch_pos)
        c_step = self.rope_cos.index_select(0, q_pos).view(1, 1, self.prefill_chunk, self.head_dim)
        s_step = self.rope_sin.index_select(0, q_pos).view(1, 1, self.prefill_chunk, self.head_dim)
        valid_end = (pos_cursor[0:1] + n_tok).clamp(max=self.max_ctx)
        attn_mask = (
            (self.ctx_arange.unsqueeze(0) <= q_pos.unsqueeze(1))
            & (self.ctx_arange.unsqueeze(0) < valid_end)
        ).view(1, 1, self.prefill_chunk, self.max_ctx)

        x = hidden
        for i, layer in enumerate(self.layers):
            x = layer(x, c_step, s_step, kv_k[i], kv_v[i], write_pos, attn_mask, self.max_ctx)
        h_last = self.norm(x.index_select(1, (n_tok - 1).clamp(0, self.prefill_chunk - 1)))
        return self._project_logits(h_last[:, 0, :])

    def decode(
        self,
        token_id_1: torch.Tensor,
        kv_k: torch.Tensor,
        kv_v: torch.Tensor,
        pos_cursor: torch.Tensor,
    ) -> torch.Tensor:
        """Run one autoregressive decode step for [1] token id and return [1, vocab] float32 logits."""
        x = self.embed_tokens(token_id_1).unsqueeze(1)
        pos = pos_cursor[0:1].clamp(0, self.max_ctx - 1)
        c_step = self.rope_cos.index_select(0, pos).view(1, 1, 1, self.head_dim)
        s_step = self.rope_sin.index_select(0, pos).view(1, 1, 1, self.head_dim)
        attn_mask = (self.ctx_arange <= pos).view(1, 1, 1, self.max_ctx)

        for i, layer in enumerate(self.layers):
            x = layer(x, c_step, s_step, kv_k[i], kv_v[i], pos, attn_mask, self.max_ctx)
        h = self.norm(x)
        return self._project_logits(h[:, 0, :])
