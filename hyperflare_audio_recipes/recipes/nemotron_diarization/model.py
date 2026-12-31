# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe PyTorch implementation of NVIDIA Nemotron 3 Diarization.

Implements centered 512-point matrix-DFT STFT (`0.97` pre-emphasis, `400`-sample
Hann window, `160`-sample hop) + `128`-bin Slaney log-mel extraction (`+ 2^-24`),
`8x` feature stacking (`10 ms -> 80 ms`), the `31`-layer pre-norm NeOX-RoPE
Transformer encoder (`d=512`, `8` heads, `ffn=2048`), and the learned `Conv1d`
subpixel upsampling head (`80 ms -> 10 ms`, `8` arrival-ordered speakers) in
`BF16` or `b12x` hardware blockscaled `MXFP8` (keeping the `2.05 MiB` subpixel
upsampler, classifier, LayerNorms, biases, and silence embedding unquantized).
"""

from __future__ import annotations

import io
import math
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from .config import NemotronDiarizationConfig


def _hz_to_mel_slaney(freq_hz: float | torch.Tensor) -> torch.Tensor:
    f = torch.as_tensor(freq_hz, dtype=torch.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return torch.where(f < min_log_hz, f / f_sp, min_log_mel + torch.log(f.clamp(min=1e-12) / min_log_hz) / logstep)


def _mel_to_hz_slaney(mels: torch.Tensor) -> torch.Tensor:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return torch.where(
        mels < min_log_mel,
        f_sp * mels,
        min_log_hz * torch.exp(logstep * (mels - min_log_mel)),
    )


def build_slaney_mel_filterbank(
    sample_rate: int = 16_000,
    n_fft: int = 512,
    n_mels: int = 128,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build `[n_mels, n_fft // 2 + 1]` FP32 Slaney-normalized mel filterbank matching librosa/NeMo."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=torch.float64)
    min_mel = _hz_to_mel_slaney(0.0)
    max_mel = _hz_to_mel_slaney(sample_rate / 2.0)
    mels = torch.linspace(float(min_mel), float(max_mel), n_mels + 2, dtype=torch.float64)
    mel_f = _mel_to_hz_slaney(mels)
    fdiff = mel_f[1:] - mel_f[:-1]
    ramps = mel_f.unsqueeze(1) - fft_freqs.unsqueeze(0)  # [n_mels + 2, n_freqs]
    lower = -ramps[:-2] / fdiff[:-1].unsqueeze(1)
    upper = ramps[2:] / fdiff[1:].unsqueeze(1)
    weights = torch.maximum(torch.zeros_like(lower), torch.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights = (weights * enorm.unsqueeze(1)).to(torch.float32)
    return weights.to(device=device).contiguous()


def build_centered_hann_dft_basis(
    win_length: int = 400,
    n_fft: int = 512,
    *,
    window_400: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build `[n_fft, 2 * (n_fft // 2 + 1)]` FP32 centered-Hann real/imag DFT matrix."""
    n_freqs = n_fft // 2 + 1
    win = (
        window_400.to(dtype=torch.float32, device=device)
        if window_400 is not None
        else torch.hann_window(win_length, periodic=False, dtype=torch.float32, device=device)
    )
    pad = (n_fft - win_length) // 2
    win_padded = F.pad(win, (pad, n_fft - win_length - pad))
    n_idx = torch.arange(n_fft, device=device, dtype=torch.float64).unsqueeze(1)
    k_idx = torch.arange(n_freqs, device=device, dtype=torch.float64).unsqueeze(0)
    angles = (-2.0 * math.pi / float(n_fft)) * (n_idx * k_idx)
    cos_b = angles.cos().to(torch.float32) * win_padded.unsqueeze(1)
    sin_b = angles.sin().to(torch.float32) * win_padded.unsqueeze(1)
    return torch.cat([cos_b, sin_b], dim=1).contiguous()


def build_neox_rope_tables(
    max_frames: int,
    head_dim: int = 64,
    rope_theta: float = 10_000.0,
    *,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(cos, sin)` `[max_frames, head_dim]` FP32 NeOX half-split rotary tables."""
    freqs = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    angles = torch.outer(torch.arange(max_frames, dtype=torch.float32), freqs)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos().to(device=device).contiguous(), angles.sin().to(device=device).contiguous()


class NemotronMxfp8Linear(nn.Module):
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
    ) -> tuple[NemotronMxfp8Linear, int]:
        from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

        if weight_bf16_cuda.ndim != 2 or weight_bf16_cuda.dtype != torch.bfloat16:
            raise ValueError("MXFP8 conversion expects a 2D BF16 weight tensor")
        rows, cols = weight_bf16_cuda.shape
        padded = ((cols + 127) // 128) * 128
        src = weight_bf16_cuda if cols == padded else F.pad(weight_bf16_cuda, (0, padded - cols))
        mx_rows = quantize_mxfp8_rows_torch(src, retain_scale_rows=False, allocate=allocate)
        assert mx_rows.scale_mma is not None
        mod = cls(
            values=mx_rows.values,
            scale_mma=mx_rows.scale_mma,
            in_features=cols,
            padded_in_features=padded,
            out_features=rows,
            bias=bias_param,
        )
        nbytes = mx_rows.values.nbytes + mx_rows.scale_mma.nbytes + (bias_param.nbytes if bias_param is not None else 0)
        return mod, nbytes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from b12x.gemm import mxfp8_linear

        orig_prefix = x.shape[:-1]
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        out = mxfp8_linear.mm(x_bf16.reshape(-1, self.in_features), self._packed(), bias=self.bias)
        return out.reshape(*orig_prefix, self.out_features)


class NemotronEncoderBlock(nn.Module):
    """Pre-norm NeOX-RoPE bidirectional Transformer block (`d=512`, `8` heads, `ffn=2048`)."""

    def __init__(
        self,
        norm1: nn.LayerNorm,
        qkv_proj: nn.Module,
        out_proj: nn.Module,
        norm2: nn.LayerNorm,
        fc1: nn.Module,
        fc2: nn.Module,
        *,
        num_heads: int = 8,
        head_dim: int = 64,
    ) -> None:
        super().__init__()
        self.norm1 = norm1
        self.qkv_proj = qkv_proj
        self.out_proj = out_proj
        self.norm2 = norm2
        self.fc1 = fc1
        self.fc2 = fc2
        self.num_heads = num_heads
        self.head_dim = head_dim

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, width = hidden_states.shape
        normed = self.norm1(hidden_states)
        qkv = self.qkv_proj(normed).view(bsz, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, L, D_h]

        half = self.head_dim // 2
        q_f, k_f = q.to(torch.float32), k.to(torch.float32)
        c = cos[:seq_len].view(1, 1, seq_len, self.head_dim)
        s = sin[:seq_len].view(1, 1, seq_len, self.head_dim)
        q_rot = (q_f * c + torch.cat([-q_f[..., half:], q_f[..., :half]], dim=-1) * s).to(hidden_states.dtype)
        k_rot = (k_f * c + torch.cat([-k_f[..., half:], k_f[..., :half]], dim=-1) * s).to(hidden_states.dtype)

        attn_out = F.scaled_dot_product_attention(q_rot, k_rot, v, attn_mask=attn_mask)
        attn_flat = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, width)
        hidden_states = hidden_states + self.out_proj(attn_flat)

        mlp_in = self.norm2(hidden_states)
        mlp_out = self.fc2(F.gelu(self.fc1(mlp_in)))
        return hidden_states + mlp_out


class NemotronDiarizationModule(nn.Module):
    """CUDA-graph-safe Nemotron 3 Diarization frontend, 31-layer encoder, and 10-ms subpixel head."""

    def __init__(
        self,
        config: NemotronDiarizationConfig,
        *,
        dft_basis: torch.Tensor,
        mel_fb: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        stack_proj: nn.Module,
        input_norm: nn.LayerNorm,
        layers: list[NemotronEncoderBlock],
        final_norm: nn.LayerNorm,
        head_proj: nn.Linear,
        upsampler_weight: nn.Parameter,
        upsampler_bias: nn.Parameter,
        classifier_dense: nn.Linear,
        classifier_out: nn.Linear,
        silence_embeds: nn.Parameter,
    ) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("dft_basis", dft_basis)
        self.register_buffer("mel_fb", mel_fb)
        self.register_buffer("rope_cos", rope_cos)
        self.register_buffer("rope_sin", rope_sin)
        self.stack_proj = stack_proj
        self.input_norm = input_norm
        self.layers = nn.ModuleList(layers)
        self.final_norm = final_norm
        self.head_proj = head_proj
        self.upsampler_weight = upsampler_weight
        self.upsampler_bias = upsampler_bias
        self.classifier_dense = classifier_dense
        self.classifier_out = classifier_out
        self.silence_embeds = silence_embeds

    def extract_stacked_embeddings(
        self,
        waveform_f32: torch.Tensor,
        sample_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract `80 ms` stacked embeddings `[B, T_80_max, 512]` and valid `(T_10ms, T_80ms)` counts."""
        hop = self.config.hop_length
        n_fft = self.config.n_fft
        n_freqs = n_fft // 2 + 1
        sub = self.config.subsampling_factor

        total_samples = waveform_f32.shape[1]
        max_mel_frames = total_samples // hop
        valid_mel = (sample_lengths // hop).clamp(min=0, max=max_mel_frames)

        pre = self.config.preemphasis
        emph = torch.cat([waveform_f32[:, :1], waveform_f32[:, 1:] - pre * waveform_f32[:, :-1]], dim=1)
        padded = F.pad(emph, (n_fft // 2, n_fft // 2))
        stft_frames = padded.unfold(-1, n_fft, hop)[:, :max_mel_frames, :]  # [B, T_mel_max, 512]
        spec = torch.matmul(stft_frames, self.dft_basis)  # [B, T_mel_max, 514]
        power = spec[..., :n_freqs].pow(2) + spec[..., n_freqs:].pow(2)  # [B, T_mel_max, 257]
        mel_features = torch.log(torch.matmul(power, self.mel_fb.T) + self.config.log_zero_guard)  # [B, T_mel_max, 128]

        mel_mask = (
            torch.arange(max_mel_frames, device=waveform_f32.device, dtype=torch.int64).unsqueeze(0)
            < valid_mel.unsqueeze(1)
        )
        mel_features = torch.where(mel_mask.unsqueeze(-1), mel_features, torch.zeros_like(mel_features))

        rem = (-max_mel_frames) % sub
        if rem:
            mel_features = F.pad(mel_features, (0, 0, 0, rem))
        t_80_max = mel_features.shape[1] // sub
        valid_80 = ((valid_mel + sub - 1) // sub).clamp(min=0, max=t_80_max)
        stacked_in = mel_features.reshape(waveform_f32.shape[0], t_80_max, sub * self.config.num_mel_bins)
        stacked_emb = self.stack_proj(stacked_in.to(torch.bfloat16))  # [B, T_80_max, 512]
        return stacked_emb, valid_mel, valid_80

    def extract_single_80ms_step(
        self,
        emph_window_1632: torch.Tensor,
    ) -> torch.Tensor:
        """Extract `1` `80 ms` stacked embedding `[B, 1, 512]` from `1,632` centered pre-emphasized samples (`7 * 160 + 512`)."""
        hop = self.config.hop_length
        n_fft = self.config.n_fft
        n_freqs = n_fft // 2 + 1
        sub = self.config.subsampling_factor

        stft_frames = emph_window_1632.unfold(-1, n_fft, hop)[:, :sub, :]  # [B, 8, 512]
        spec = torch.matmul(stft_frames, self.dft_basis)  # [B, 8, 514]
        power = spec[..., :n_freqs].pow(2) + spec[..., n_freqs:].pow(2)  # [B, 8, 257]
        mel_features = torch.log(torch.matmul(power, self.mel_fb.T) + self.config.log_zero_guard)  # [B, 8, 128]
        stacked_in = mel_features.reshape(emph_window_1632.shape[0], 1, sub * self.config.num_mel_bins)
        return self.stack_proj(stacked_in.to(torch.bfloat16))  # [B, 1, 512]

    def encode_and_predict_10ms(
        self,
        embeddings_bf16: torch.Tensor,
        valid_80_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Run 31-layer RoPE Transformer + 10-ms subpixel head on `[B, L, 512]`, returning FP32 `[B, 8*L, 8]` probabilities."""
        bsz, seq_len, _ = embeddings_bf16.shape
        pos = torch.arange(seq_len, device=embeddings_bf16.device, dtype=torch.int64).unsqueeze(0)
        key_valid = pos < valid_80_lengths.clamp(min=1).unsqueeze(1)  # [B, L]
        # Boolean SDPA mask `[B, 1, 1, L]`: True allows attending to valid key positions.
        attn_mask = key_valid[:, None, None, :]

        h = self.input_norm(embeddings_bf16)
        for layer in self.layers:
            h = layer(h, self.rope_cos, self.rope_sin, attn_mask)
        z = self.final_norm(h)

        # Unquantized BF16/FP32 subpixel upsampling + 2-layer ReLU + Sigmoid speaker posterior head.
        u0 = self.head_proj(z)  # [B, L, 192]
        with torch.backends.cudnn.flags(enabled=False):
            u1 = F.conv1d(
                u0.transpose(1, 2).contiguous(),
                self.upsampler_weight,
                self.upsampler_bias,
                padding=1,
            ).transpose(1, 2).contiguous()  # [B, L, 1536]
        u2 = u1.reshape(bsz, seq_len * self.config.subsampling_factor, self.config.head_hidden_size)
        u3 = F.relu(self.classifier_dense(F.relu(u2)))
        logits = self.classifier_out(u3.to(torch.float32))  # [B, 8*L, 8] FP32
        probs = torch.sigmoid(logits)
        valid_80_strict = (pos < valid_80_lengths.unsqueeze(1)).repeat_interleave(
            self.config.subsampling_factor,
            dim=1,
        )
        return torch.where(valid_80_strict.unsqueeze(-1), probs, torch.zeros_like(probs))


def _materialize_tensor(
    src: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    allocate: Callable[..., torch.Tensor] | None,
) -> torch.Tensor:
    """Materialize a constant parameter or buffer into persistent core storage when active."""
    cpu_src = src.detach().to(device="cpu", dtype=dtype).contiguous()
    if allocate is not None:
        dst = allocate(tuple(cpu_src.shape), dtype, device)
        dst.copy_(cpu_src)
        return dst
    return cpu_src.to(device=device, dtype=dtype).contiguous()


def _make_tower_linear(
    w_cpu: torch.Tensor,
    b_cpu: torch.Tensor | None,
    *,
    device: torch.device,
    use_mxfp8: bool,
    allocate: Callable[..., torch.Tensor] | None,
) -> nn.Module:
    b_param = (
        nn.Parameter(
            _materialize_tensor(b_cpu, device=device, dtype=torch.bfloat16, allocate=allocate),
            requires_grad=False,
        )
        if b_cpu is not None
        else None
    )
    if use_mxfp8:
        w_bf16 = w_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
        mod, _ = NemotronMxfp8Linear.from_bf16_weight(w_bf16, b_param, allocate=allocate)
        return mod
    lin = nn.Linear(
        w_cpu.shape[1],
        w_cpu.shape[0],
        bias=(b_param is not None),
        device="meta",
        dtype=torch.bfloat16,
    )
    lin.weight = nn.Parameter(
        _materialize_tensor(w_cpu, device=device, dtype=torch.bfloat16, allocate=allocate),
        requires_grad=False,
    )
    if b_param is not None:
        lin.bias = b_param
    return lin


def _make_norm_bf16(
    w_cpu: torch.Tensor,
    b_cpu: torch.Tensor,
    *,
    device: torch.device,
    allocate: Callable[..., torch.Tensor] | None,
) -> nn.LayerNorm:
    ln = nn.LayerNorm(w_cpu.shape[0], eps=1e-5, device="meta", dtype=torch.bfloat16)
    ln.weight = nn.Parameter(
        _materialize_tensor(w_cpu, device=device, dtype=torch.bfloat16, allocate=allocate),
        requires_grad=False,
    )
    ln.bias = nn.Parameter(
        _materialize_tensor(b_cpu, device=device, dtype=torch.bfloat16, allocate=allocate),
        requires_grad=False,
    )
    return ln


def _try_load_nemo_featurizer(snap: Path) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    nemo_file = snap / "Nemotron-3-Diarization.nemo"
    if not nemo_file.is_file():
        return None, None
    with open(nemo_file, "rb") as raw, tarfile.open(fileobj=raw) as archive:
        members = [m for m in archive.getmembers() if m.name in {"model_weights.ckpt", "./model_weights.ckpt"}]
        if len(members) != 1:
            return None, None
        ckpt = torch.load(io.BytesIO(archive.extractfile(members[0]).read()), map_location="cpu", weights_only=True)
    win = ckpt.get("preprocessor.featurizer.window")
    fb = ckpt.get("preprocessor.featurizer.fb")
    if isinstance(win, torch.Tensor) and isinstance(fb, torch.Tensor):
        return win.to(torch.float32), fb[0].to(torch.float32)
    return None, None


def load_nemotron_diarization_from_safetensors(
    snapshot: str | Path,
    config: NemotronDiarizationConfig,
    *,
    device: torch.device,
    quantization: str = "bf16",
    max_rope_frames: int = 1_024,
    allocate: Callable[..., torch.Tensor] | None = None,
) -> NemotronDiarizationModule:
    """Stream `model.safetensors` onto `device` in `BF16` or tower-only `b12x` `MXFP8`."""
    snap = Path(snapshot)
    st_path = snap / "model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Nemotron-3-Diarization snapshot missing model.safetensors at {st_path}")
    use_mxfp8 = quantization == "mxfp8"

    nemo_win, nemo_fb = _try_load_nemo_featurizer(snap)
    dft_basis = _materialize_tensor(
        build_centered_hann_dft_basis(
            config.win_length,
            config.n_fft,
            window_400=nemo_win,
            device=torch.device("cpu"),
        ),
        device=device,
        dtype=torch.float32,
        allocate=allocate,
    )
    mel_fb_cpu = (
        nemo_fb
        if nemo_fb is not None
        else build_slaney_mel_filterbank(
            config.sample_rate,
            config.n_fft,
            config.num_mel_bins,
            device=torch.device("cpu"),
        )
    )
    mel_fb = _materialize_tensor(
        mel_fb_cpu,
        device=device,
        dtype=torch.float32,
        allocate=allocate,
    )
    rope_cos_cpu, rope_sin_cpu = build_neox_rope_tables(
        max_rope_frames,
        config.head_dim,
        config.rope_theta,
        device=torch.device("cpu"),
    )
    rope_cos = _materialize_tensor(rope_cos_cpu, device=device, dtype=torch.float32, allocate=allocate)
    rope_sin = _materialize_tensor(rope_sin_cpu, device=device, dtype=torch.float32, allocate=allocate)

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        stack_proj = _make_tower_linear(
            f.get_tensor("model.audio_tower.embedder.projection.weight"),
            None,
            device=device,
            use_mxfp8=use_mxfp8,
            allocate=allocate,
        )
        input_norm = _make_norm_bf16(
            f.get_tensor("model.audio_tower.input_layer_norm.weight"),
            f.get_tensor("model.audio_tower.input_layer_norm.bias"),
            device=device,
            allocate=allocate,
        )
        layers: list[NemotronEncoderBlock] = []
        for idx in range(config.num_hidden_layers):
            pfx = f"model.audio_tower.layers.{idx}"
            qkv_w = torch.cat(
                [
                    f.get_tensor(f"{pfx}.self_attn.q_proj.weight"),
                    f.get_tensor(f"{pfx}.self_attn.k_proj.weight"),
                    f.get_tensor(f"{pfx}.self_attn.v_proj.weight"),
                ],
                dim=0,
            )
            qkv_proj = _make_tower_linear(qkv_w, None, device=device, use_mxfp8=use_mxfp8, allocate=allocate)
            out_proj = _make_tower_linear(
                f.get_tensor(f"{pfx}.self_attn.o_proj.weight"),
                f.get_tensor(f"{pfx}.self_attn.o_proj.bias"),
                device=device,
                use_mxfp8=use_mxfp8,
                allocate=allocate,
            )
            fc1 = _make_tower_linear(
                f.get_tensor(f"{pfx}.mlp.fc1.weight"),
                f.get_tensor(f"{pfx}.mlp.fc1.bias"),
                device=device,
                use_mxfp8=use_mxfp8,
                allocate=allocate,
            )
            fc2 = _make_tower_linear(
                f.get_tensor(f"{pfx}.mlp.fc2.weight"),
                f.get_tensor(f"{pfx}.mlp.fc2.bias"),
                device=device,
                use_mxfp8=use_mxfp8,
                allocate=allocate,
            )
            n1 = _make_norm_bf16(
                f.get_tensor(f"{pfx}.layer_norm1.weight"),
                f.get_tensor(f"{pfx}.layer_norm1.bias"),
                device=device,
                allocate=allocate,
            )
            n2 = _make_norm_bf16(
                f.get_tensor(f"{pfx}.layer_norm2.weight"),
                f.get_tensor(f"{pfx}.layer_norm2.bias"),
                device=device,
                allocate=allocate,
            )
            layers.append(
                NemotronEncoderBlock(
                    n1,
                    qkv_proj,
                    out_proj,
                    n2,
                    fc1,
                    fc2,
                    num_heads=config.num_attention_heads,
                    head_dim=config.head_dim,
                )
            )

        final_norm = _make_norm_bf16(
            f.get_tensor("model.audio_tower.layer_norm.weight"),
            f.get_tensor("model.audio_tower.layer_norm.bias"),
            device=device,
            allocate=allocate,
        )

        # Keep head_proj, upsampler, classifier, and silence_embeds in BF16/FP32 for 10-ms boundary accuracy.
        head_proj = nn.Linear(
            config.hidden_size,
            config.head_hidden_size,
            bias=True,
            device="meta",
            dtype=torch.bfloat16,
        )
        head_proj.weight = nn.Parameter(
            _materialize_tensor(
                f.get_tensor("model.proj.weight"),
                device=device,
                dtype=torch.bfloat16,
                allocate=allocate,
            ),
            requires_grad=False,
        )
        head_proj.bias = nn.Parameter(
            _materialize_tensor(
                f.get_tensor("model.proj.bias"),
                device=device,
                dtype=torch.bfloat16,
                allocate=allocate,
            ),
            requires_grad=False,
        )
        up_w = nn.Parameter(
            _materialize_tensor(
                f.get_tensor("model.upsampler.conv.weight"),
                device=device,
                dtype=torch.bfloat16,
                allocate=allocate,
            ),
            requires_grad=False,
        )
        up_b = nn.Parameter(
            _materialize_tensor(
                f.get_tensor("model.upsampler.conv.bias"),
                device=device,
                dtype=torch.bfloat16,
                allocate=allocate,
            ),
            requires_grad=False,
        )
        cls_dense = nn.Linear(
            config.head_hidden_size,
            config.head_hidden_size,
            bias=True,
            device="meta",
            dtype=torch.bfloat16,
        )
        cls_dense.weight = nn.Parameter(
            _materialize_tensor(
                f.get_tensor("classifier.dense.weight"),
                device=device,
                dtype=torch.bfloat16,
                allocate=allocate,
            ),
            requires_grad=False,
        )
        cls_dense.bias = nn.Parameter(
            _materialize_tensor(
                f.get_tensor("classifier.dense.bias"),
                device=device,
                dtype=torch.bfloat16,
                allocate=allocate,
            ),
            requires_grad=False,
        )
        cls_out = nn.Linear(
            config.head_hidden_size,
            config.num_speakers,
            bias=True,
            device="meta",
            dtype=torch.float32,
        )
        cls_out.weight = nn.Parameter(
            _materialize_tensor(
                f.get_tensor("classifier.out_proj.weight"),
                device=device,
                dtype=torch.float32,
                allocate=allocate,
            ),
            requires_grad=False,
        )
        cls_out.bias = nn.Parameter(
            _materialize_tensor(
                f.get_tensor("classifier.out_proj.bias"),
                device=device,
                dtype=torch.float32,
                allocate=allocate,
            ),
            requires_grad=False,
        )
        sil_emb = nn.Parameter(
            _materialize_tensor(
                f.get_tensor("silence_embeds"),
                device=device,
                dtype=torch.bfloat16,
                allocate=allocate,
            ),
            requires_grad=False,
        )

    return NemotronDiarizationModule(
        config,
        dft_basis=dft_basis,
        mel_fb=mel_fb,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        stack_proj=stack_proj,
        input_norm=input_norm,
        layers=layers,
        final_norm=final_norm,
        head_proj=head_proj,
        upsampler_weight=up_w,
        upsampler_bias=up_b,
        classifier_dense=cls_dense,
        classifier_out=cls_out,
        silence_embeds=sil_emb,
    ).eval()


def warm_nemotron_mxfp8_capacities(model: NemotronDiarizationModule, *, device: torch.device) -> None:
    """Warm `b12x` MXFP8 blockscaled GEMM workspaces across representative token capacities."""
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, NemotronMxfp8Linear):
                for m_rows in (1, 16, 128, 380, 576, 1520):
                    dummy = torch.zeros((m_rows, mod.in_features), device=device, dtype=torch.bfloat16)
                    _ = mod(dummy)
    torch.cuda.synchronize(device)
