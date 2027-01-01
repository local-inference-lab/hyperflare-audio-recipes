# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static-shape CUDA-graph-safe reference voice encoders for Chatterbox `AUDIO_ENCODE`.

Executes 24 kHz-to-16 kHz polyphase resampling, 20 dB silence trimming, the FP32
3-layer LSTM `VoiceEncoder` (`ve.safetensors`), 80-bin Kaldi fbank + FP32
`CAMPPlus` x-vector encoder (`s3gen.safetensors` `speaker_encoder.*`), 25 Hz
`S3TokenizerV2` (`s3gen.safetensors` `tokenizer.*`), and 24 kHz 80-bin prompt
mel extraction without host synchronization, cuFFT, or cuDNN.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn

from .quantization import ChatterboxMxfp8Linear, is_mxfp8_eligible_linear
from .recipe import (
    MAX_COND_PROMPT_TOKENS,
    MAX_DEC_PROMPT_MELS,
    MAX_DEC_PROMPT_TOKENS,
    S3_SAMPLE_RATE,
    SAMPLE_RATE,
)


def slaney_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> Tensor:
    """Build a `[n_mels, n_fft // 2 + 1]` Slaney-normalized mel filterbank matching `librosa.filters.mel`."""
    fmax_val = float(sample_rate) / 2.0 if fmax is None else float(fmax)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz: float) -> float:
        if hz >= min_log_hz:
            return min_log_mel + math.log(hz / min_log_hz) / logstep
        return hz / f_sp

    def mel_to_hz(mel: Tensor) -> Tensor:
        return torch.where(
            mel >= min_log_mel,
            min_log_hz * torch.exp(logstep * (mel - min_log_mel)),
            f_sp * mel,
        )

    mels = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax_val), n_mels + 2, dtype=torch.float64)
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


def kaldi_mel_filterbank(
    sample_rate: int = S3_SAMPLE_RATE,
    n_fft: int = 512,
    n_mels: int = 80,
    low_freq: float = 20.0,
    high_freq: float = 8_000.0,
) -> Tensor:
    """Build an HTK-scale unnormalized triangular Kaldi mel filterbank `[n_mels, n_fft // 2]`."""

    def hz_to_mel(hz: Tensor | float) -> Tensor | float:
        if isinstance(hz, Tensor):
            return 1127.0 * torch.log(1.0 + hz / 700.0)
        return 1127.0 * math.log(1.0 + hz / 700.0)

    num_fft_bins = n_fft // 2
    fft_bin_width = float(sample_rate) / float(n_fft)
    mel_low = float(hz_to_mel(low_freq))
    mel_high = float(hz_to_mel(high_freq))
    mel_delta = (mel_high - mel_low) / float(n_mels + 1)

    bins = torch.arange(num_fft_bins, dtype=torch.float64)
    mel_bins = hz_to_mel(fft_bin_width * bins)
    weights = torch.zeros((n_mels, num_fft_bins), dtype=torch.float64)
    for i in range(n_mels):
        left = mel_low + i * mel_delta
        center = mel_low + (i + 1) * mel_delta
        right = mel_low + (i + 2) * mel_delta
        up_slope = (mel_bins - left) / (center - left)
        down_slope = (right - mel_bins) / (right - center)
        weights[i] = torch.clamp(torch.minimum(up_slope, down_slope), min=0.0)
    return weights.to(torch.float32)


def hann_dft_basis(n_fft: int) -> tuple[Tensor, Tensor]:
    """Precompute periodic Hann-windowed real/imaginary 1-D convolution kernels for `n_fft`."""
    window = torch.hann_window(n_fft, periodic=True, dtype=torch.float64)
    n = torch.arange(n_fft, dtype=torch.float64)
    k = torch.arange(n_fft // 2 + 1, dtype=torch.float64).unsqueeze(1)
    angles = 2.0 * math.pi * k * n.unsqueeze(0) / float(n_fft)
    dft_cos = (torch.cos(angles) * window.unsqueeze(0)).unsqueeze(1).to(torch.float32)
    dft_sin = (-torch.sin(angles) * window.unsqueeze(0)).unsqueeze(1).to(torch.float32)
    return dft_cos, dft_sin


def reflect_pad_valid_1d(x: Tensor, valid_len: Tensor, pad: int) -> Tensor:
    """Reflect-pad `[1, 1, S]` by `pad` samples around `[0, valid_len)` without reading trailing padding."""
    s_cap = x.shape[-1]
    length = valid_len.long().view(-1).clamp(min=2, max=s_cap)[0]
    pos = torch.arange(-pad, s_cap + pad, device=x.device, dtype=torch.long)
    span = (length - 1).clamp(min=1)
    # Fold arbitrary excursions cleanly into [0, span] via triangle-wave reflection.
    folded = torch.abs(pos)
    period = 2 * span
    rem = folded.remainder(period)
    idx = torch.where(rem <= span, rem, period - rem).clamp(0, s_cap - 1)
    return x.index_select(2, idx)


class Resample24kTo16k(nn.Module):
    """2:3 polyphase sinc resampler matching `torchaudio.functional.resample(..., 24000, 16000)`."""

    def __init__(self, lowpass_filter_width: int = 6, rolloff: float = 0.99) -> None:
        super().__init__()
        orig_freq, new_freq = 3, 2
        base_freq = min(orig_freq, new_freq) * rolloff
        width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
        idx = torch.arange(-width, width + orig_freq, dtype=torch.float64) / float(orig_freq)
        kernels = []
        for phase in range(new_freq):
            t = (idx - phase / float(new_freq)) * base_freq
            clamped = t.clamp(-lowpass_filter_width, lowpass_filter_width)
            window = torch.cos(clamped * math.pi / lowpass_filter_width / 2.0) ** 2
            sinc = torch.where(t == 0, torch.ones_like(t), torch.sin(math.pi * t) / (math.pi * t))
            kernels.append((sinc * window * (base_freq / orig_freq)).to(torch.float32))
        weight = torch.stack(kernels, dim=0).unsqueeze(1)
        self.pad = width
        self.orig_freq = orig_freq
        self.new_freq = new_freq
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, pcm_24k: Tensor, length_24k: Tensor) -> tuple[Tensor, Tensor]:
        """Resample `[1, 1, S_24k]` to `[1, 1, S_16k]` and return `(pcm_16k, length_16k)`."""
        bsz, _, s_in = pcm_24k.shape
        s_out = (s_in * self.new_freq + self.orig_freq - 1) // self.orig_freq
        t_idx = torch.arange(s_in, device=pcm_24k.device).view(1, 1, s_in)
        masked = pcm_24k * (t_idx < length_24k.long().view(-1, 1, 1)).to(pcm_24k.dtype)
        padded = F.pad(masked, (self.pad, self.pad + self.orig_freq))
        y = F.conv1d(padded, self.weight, stride=self.orig_freq)
        y = y.transpose(1, 2).reshape(bsz, 1, -1)[..., :s_out]
        len_16k = ((length_24k.long() * self.new_freq + self.orig_freq - 1) // self.orig_freq).clamp(min=1, max=s_out)
        s16_idx = torch.arange(s_out, device=pcm_24k.device).view(1, 1, s_out)
        y = y * (s16_idx < len_16k.view(-1, 1, 1)).to(y.dtype)
        return y, len_16k


class _ThreeLayerLSTM(nn.Module):
    """Explicit 3-layer unidirectional LSTM matching `nn.LSTM` parameter names without cuDNN."""

    def __init__(self, input_size: int = 40, hidden_size: int = 256) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        for layer in range(3):
            in_dim = input_size if layer == 0 else hidden_size
            self.register_parameter(f"weight_ih_l{layer}", nn.Parameter(torch.empty((4 * hidden_size, in_dim))))
            self.register_parameter(f"weight_hh_l{layer}", nn.Parameter(torch.empty((4 * hidden_size, hidden_size))))
            self.register_parameter(f"bias_ih_l{layer}", nn.Parameter(torch.empty(4 * hidden_size)))
            self.register_parameter(f"bias_hh_l{layer}", nn.Parameter(torch.empty(4 * hidden_size)))

    def forward_last_hidden(self, x: Tensor) -> Tensor:
        """Run all 3 LSTM layers on `[B, T, 40]` and return final-step layer-2 hidden state `[B, 256]`."""
        bsz, seq_len, _ = x.shape
        cur = x
        h_last = x.new_zeros((bsz, self.hidden_size))
        for layer in range(3):
            w_ih = getattr(self, f"weight_ih_l{layer}")
            w_hh = getattr(self, f"weight_hh_l{layer}")
            b_ih = getattr(self, f"bias_ih_l{layer}")
            b_hh = getattr(self, f"bias_hh_l{layer}")
            wx = F.linear(cur, w_ih, b_ih + b_hh)
            h = x.new_zeros((bsz, self.hidden_size))
            c = x.new_zeros((bsz, self.hidden_size))
            steps: list[Tensor] = []
            for t in range(seq_len):
                gates = wx[:, t] + F.linear(h, w_hh)
                i_g, f_g, g_g, o_g = gates.chunk(4, dim=1)
                c = torch.sigmoid(f_g) * c + torch.sigmoid(i_g) * torch.tanh(g_g)
                h = torch.sigmoid(o_g) * torch.tanh(c)
                if layer < 2:
                    steps.append(h)
            if layer < 2:
                cur = torch.stack(steps, dim=1)
            else:
                h_last = h
        return h_last


class VoiceEncoderLSTM(nn.Module):
    """Static-shape FP32 Chatterbox `VoiceEncoder` (`ve.safetensors`, 256-dim L2-normalized embedding)."""

    N_FFT = 400
    HOP_SIZE = 160
    NUM_MELS = 40
    PARTIAL_FRAMES = 160
    FRAME_STEP = 77  # round((16000 / 1.3) / 160)
    MAX_PARTIALS = 12  # covers up to 10.0 s (1,001 mel frames -> 1,007 target span)

    def __init__(self) -> None:
        super().__init__()
        self.lstm = _ThreeLayerLSTM(self.NUM_MELS, 256)
        self.proj = nn.Linear(256, 256)
        dft_cos, dft_sin = hann_dft_basis(self.N_FFT)
        self.register_buffer("dft_cos", dft_cos, persistent=False)
        self.register_buffer("dft_sin", dft_sin, persistent=False)
        self.register_buffer(
            "mel_basis",
            slaney_mel_filterbank(S3_SAMPLE_RATE, self.N_FFT, self.NUM_MELS, 0.0, 8_000.0),
            persistent=False,
        )
        starts = torch.arange(self.MAX_PARTIALS, dtype=torch.long).unsqueeze(1) * self.FRAME_STEP
        offsets = torch.arange(self.PARTIAL_FRAMES, dtype=torch.long).unsqueeze(0)
        self.register_buffer("window_indices", (starts + offsets).reshape(-1), persistent=False)

    def load_weights(self, ve_safetensors_path: str | Path) -> None:
        state: dict[str, Tensor] = {}
        with safe_open(str(ve_safetensors_path), framework="pt", device="cpu") as handle:
            all_keys = handle.keys()
            for key in all_keys:
                if key in ("similarity_weight", "similarity_bias"):
                    continue
                state[key] = handle.get_tensor(key).to(torch.float32)
        self.load_state_dict(state, strict=True)

    @staticmethod
    def _trim_silence_16k(pcm_16k: Tensor, length_16k: Tensor, top_db: float = 20.0) -> tuple[Tensor, Tensor]:
        """Device-only port of `librosa.effects.trim(..., top_db=20.0, frame_length=2048, hop_length=512)`."""
        frame_len, hop_len = 2048, 512
        s_cap = pcm_16k.shape[-1]
        valid = length_16k.long().clamp(min=1, max=s_cap)
        s_idx = torch.arange(s_cap, device=pcm_16k.device, dtype=torch.long)
        clean = pcm_16k.float() * (s_idx.view(1, 1, s_cap) < valid.view(-1, 1, 1)).to(torch.float32)
        padded = F.pad(clean.squeeze(1), (frame_len // 2, frame_len // 2))
        frames_sq = padded.pow(2).unfold(dimension=1, size=frame_len, step=hop_len)
        power = frames_sq.mean(dim=-1)  # [1, T_trim]
        t_trim = power.shape[1]
        valid_trim_frames = (1 + valid // hop_len).clamp(min=1, max=t_trim)
        f_idx = torch.arange(t_trim, device=pcm_16k.device, dtype=torch.long).unsqueeze(0)
        f_valid = f_idx < valid_trim_frames.unsqueeze(1)
        power_masked = torch.where(f_valid, power, torch.zeros_like(power))
        max_pow = power_masked.amax(dim=1, keepdim=True).clamp(min=1e-10)
        db = 10.0 * torch.log10(power_masked.clamp(min=1e-10) / max_pow)
        loud = f_valid & (db > -top_db)
        has_loud = loud.any(dim=1)
        first_loud = torch.where(loud, f_idx, torch.full_like(f_idx, t_trim)).amin(dim=1)
        last_loud = torch.where(loud, f_idx, torch.zeros_like(f_idx)).amax(dim=1)
        start_samp = torch.where(has_loud, first_loud * hop_len, torch.zeros_like(valid))
        end_samp = torch.where(has_loud, ((last_loud + 1) * hop_len).clamp(max=valid), valid)
        trim_len = (end_samp - start_samp).clamp(min=1, max=s_cap)
        gather_idx = (start_samp.view(-1, 1) + s_idx.view(1, s_cap)).clamp(0, s_cap - 1)
        trimmed = clean.gather(2, gather_idx.unsqueeze(1))
        trimmed = trimmed * (s_idx.view(1, 1, s_cap) < trim_len.view(-1, 1, 1)).to(torch.float32)
        return trimmed, trim_len

    def forward(self, pcm_16k: Tensor, length_16k: Tensor) -> Tensor:
        """Compute `[1, 256]` FP32 L2-normalized speaker embedding from 16 kHz mono audio."""
        trimmed, trim_len = self._trim_silence_16k(pcm_16k, length_16k)
        x_pad = reflect_pad_valid_1d(trimmed, trim_len, self.N_FFT // 2)
        real = F.conv1d(x_pad, self.dft_cos, stride=self.HOP_SIZE)
        imag = F.conv1d(x_pad, self.dft_sin, stride=self.HOP_SIZE)
        power = real * real + imag * imag
        mels = torch.matmul(self.mel_basis, power).transpose(1, 2)  # [1, T_mel, 40]
        t_mel = mels.shape[1]
        mel_len = (1 + trim_len // self.HOP_SIZE).clamp(min=1, max=t_mel)
        m_idx = torch.arange(t_mel, device=mels.device, dtype=torch.long).view(1, t_mel, 1)
        mels = mels * (m_idx < mel_len.view(-1, 1, 1)).to(torch.float32)

        target_cap = self.PARTIAL_FRAMES + self.FRAME_STEP * (self.MAX_PARTIALS - 1)  # 1,007
        if t_mel < target_cap:
            mels = F.pad(mels, (0, 0, 0, target_cap - t_mel))
        partials = mels[0].index_select(0, self.window_indices).view(
            self.MAX_PARTIALS, self.PARTIAL_FRAMES, self.NUM_MELS
        )
        h_last = self.lstm.forward_last_hidden(partials)
        raw = F.relu(self.proj(h_last))
        win_embeds = raw / torch.linalg.vector_norm(raw, dim=1, keepdim=True).clamp(min=1e-12)

        span = (mel_len[0] - self.PARTIAL_FRAMES + self.FRAME_STEP).clamp(min=0)
        q = span // self.FRAME_STEP
        rem = span - q * self.FRAME_STEP
        extra = (q == 0) | ((rem + (self.PARTIAL_FRAMES - self.FRAME_STEP)) * 5 >= self.PARTIAL_FRAMES * 4)
        n_wins = (q + extra.long()).clamp(min=1, max=self.MAX_PARTIALS)
        w_mask = (torch.arange(self.MAX_PARTIALS, device=mels.device, dtype=torch.long) < n_wins).to(torch.float32)
        mean_embed = (win_embeds * w_mask.unsqueeze(1)).sum(dim=0, keepdim=True) / n_wins.to(torch.float32)
        return mean_embed / torch.linalg.vector_norm(mean_embed, dim=1, keepdim=True).clamp(min=1e-12)


class KaldiFbank80(nn.Module):
    """Static-shape 80-bin Kaldi fbank matching `torchaudio.compliance.kaldi.fbank(..., dither=0)`."""

    def __init__(self, sample_rate: int = S3_SAMPLE_RATE) -> None:
        super().__init__()
        self.frame_length = 400
        self.frame_shift = 160
        self.n_fft = 512
        self.preemphasis = 0.97

        n = torch.arange(self.frame_length, dtype=torch.float64)
        povey = (0.5 - 0.5 * torch.cos(2.0 * math.pi * n / float(self.frame_length - 1))).pow(0.85)
        k = torch.arange(self.n_fft // 2, dtype=torch.float64).unsqueeze(1)
        n_pad = torch.arange(self.frame_length, dtype=torch.float64).unsqueeze(0)
        angles = 2.0 * math.pi * k * n_pad / float(self.n_fft)
        dft_cos = (povey.unsqueeze(1) * torch.cos(angles).T).to(torch.float32)
        dft_sin = (povey.unsqueeze(1) * (-torch.sin(angles).T)).to(torch.float32)
        self.register_buffer("dft_cos", dft_cos, persistent=False)
        self.register_buffer("dft_sin", dft_sin, persistent=False)
        self.register_buffer(
            "mel_energies",
            kaldi_mel_filterbank(sample_rate, self.n_fft, 80, 20.0, sample_rate / 2.0).T.contiguous(),
            persistent=False,
        )

    def forward(self, pcm_16k: Tensor, length_16k: Tensor) -> tuple[Tensor, Tensor]:
        """Compute mean-subtracted `[1, T_max, 80]` Kaldi fbank and valid frame count `valid_frames`."""
        x = pcm_16k.squeeze(1).float()
        frames = x.unfold(dimension=1, size=self.frame_length, step=self.frame_shift)
        t_max = frames.shape[1]
        valid_frames = ((length_16k.long() - self.frame_length) // self.frame_shift + 1).clamp(min=1, max=t_max)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        first = frames[..., :1] * (1.0 - self.preemphasis)
        rest = frames[..., 1:] - self.preemphasis * frames[..., :-1]
        frames = torch.cat([first, rest], dim=-1)
        real = torch.matmul(frames, self.dft_cos)
        imag = torch.matmul(frames, self.dft_sin)
        power = real * real + imag * imag
        mel = torch.matmul(power, self.mel_energies).clamp(min=1.1920928955078125e-07).log()

        f_idx = torch.arange(t_max, device=mel.device).view(1, t_max, 1)
        mask = (f_idx < valid_frames.view(-1, 1, 1)).to(mel.dtype)
        mean = (mel * mask).sum(dim=1, keepdim=True) / valid_frames.view(-1, 1, 1).to(mel.dtype)
        mel = (mel - mean) * mask
        return mel, valid_frames


class _BatchNormReLU1d(nn.Module):
    """`nonlinear.{batchnorm}` container matching `CAMPPlus` state_dict keys."""

    def __init__(self, channels: int, *, affine: bool = True, relu: bool = True) -> None:
        super().__init__()
        self.batchnorm = nn.BatchNorm1d(channels, affine=affine)
        self.has_relu = relu

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        out = self.batchnorm(x)
        if self.has_relu:
            out = F.relu(out)
        if mask is not None:
            out = out * mask
        return out


class _CampBasicResBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=(stride, 1), padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut: nn.Sequential | None = None
        if stride != 1 or in_planes != planes:
            sc_bn = nn.BatchNorm2d(planes)
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=(stride, 1), bias=False),
                sc_bn,
            )

    def forward(self, x: Tensor, mask_2d: Tensor) -> Tensor:
        xm = x * mask_2d
        out = F.relu(self.bn1(self.conv1(xm))) * mask_2d
        out = self.bn2(self.conv2(out)) * mask_2d
        res = xm if self.shortcut is None else (self.shortcut[1](self.shortcut[0](xm)) * mask_2d)
        return F.relu(out + res) * mask_2d


class _CampFCM(nn.Module):
    def __init__(self, m_channels: int = 32, feat_dim: int = 80) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, m_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = nn.ModuleList(
            [_CampBasicResBlock(m_channels, m_channels, stride=2), _CampBasicResBlock(m_channels, m_channels, stride=1)]
        )
        self.layer2 = nn.ModuleList(
            [_CampBasicResBlock(m_channels, m_channels, stride=2), _CampBasicResBlock(m_channels, m_channels, stride=1)]
        )
        self.conv2 = nn.Conv2d(m_channels, m_channels, kernel_size=3, stride=(2, 1), padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(m_channels)
        self.out_channels = m_channels * (feat_dim // 8)

    def forward(self, x: Tensor, mask_1d: Tensor) -> Tensor:
        mask_2d = mask_1d.unsqueeze(2)  # [B, 1, 1, T]
        h = F.relu(self.bn1(self.conv1(x.unsqueeze(1) * mask_2d))) * mask_2d
        for blk in self.layer1:
            h = blk(h, mask_2d)
        for blk in self.layer2:
            h = blk(h, mask_2d)
        h = F.relu(self.bn2(self.conv2(h))) * mask_2d
        bsz, ch, freq, t_len = h.shape
        return h.reshape(bsz, ch * freq, t_len)


class _CampTDNNLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 2) -> None:
        super().__init__()
        self.linear = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=(kernel_size - 1) // 2, bias=False
        )
        self.nonlinear = _BatchNormReLU1d(out_channels, affine=True, relu=True)

    def forward(self, x: Tensor, in_mask: Tensor, out_mask: Tensor) -> Tensor:
        return self.nonlinear(self.linear(x * in_mask), out_mask)


class _CampCAMLayer(nn.Module):
    def __init__(self, bn_channels: int, out_channels: int, kernel_size: int, dilation: int, seg_len: int = 100) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        self.linear_local = nn.Conv1d(bn_channels, out_channels, kernel_size, padding=padding, dilation=dilation, bias=False)
        self.linear1 = nn.Conv1d(bn_channels, bn_channels // 2, 1, bias=True)
        self.linear2 = nn.Conv1d(bn_channels // 2, out_channels, 1, bias=True)
        self.seg_len = seg_len

    def forward(self, x: Tensor, mask: Tensor, valid_len: Tensor) -> Tensor:
        xm = x * mask
        local = self.linear_local(xm) * mask
        denom = valid_len.view(-1, 1, 1).to(x.dtype).clamp(min=1.0)
        ctx_global = xm.sum(dim=-1, keepdim=True) / denom

        bsz, ch, t_len = xm.shape
        n_segs = (t_len + self.seg_len - 1) // self.seg_len
        pad_t = n_segs * self.seg_len - t_len
        xm_pad = F.pad(xm, (0, pad_t)) if pad_t > 0 else xm
        m_pad = F.pad(mask, (0, pad_t)) if pad_t > 0 else mask
        seg_sum = xm_pad.view(bsz, ch, n_segs, self.seg_len).sum(dim=-1)
        seg_cnt = m_pad.view(bsz, 1, n_segs, self.seg_len).sum(dim=-1).clamp(min=1.0)
        seg_mean = (seg_sum / seg_cnt).repeat_interleave(self.seg_len, dim=-1)[..., :t_len]

        gate = torch.sigmoid(self.linear2(F.relu(self.linear1(ctx_global + seg_mean))))
        return (local * gate) * mask


class _CampDenseTDNNLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bn_channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.nonlinear1 = _BatchNormReLU1d(in_channels, affine=True, relu=True)
        self.linear1 = nn.Conv1d(in_channels, bn_channels, 1, bias=False)
        self.nonlinear2 = _BatchNormReLU1d(bn_channels, affine=True, relu=True)
        self.cam_layer = _CampCAMLayer(bn_channels, out_channels, kernel_size, dilation)

    def forward(self, x: Tensor, mask: Tensor, valid_len: Tensor) -> Tensor:
        h = self.nonlinear1(x, mask)
        h = self.nonlinear2(self.linear1(h), mask)
        return self.cam_layer(h, mask, valid_len)


class _CampDenseTDNNBlock(nn.Module):
    def __init__(self, num_layers: int, in_channels: int, out_channels: int, bn_channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.num_layers = num_layers
        for i in range(num_layers):
            self.add_module(
                f"tdnnd{i + 1}",
                _CampDenseTDNNLayer(in_channels + i * out_channels, out_channels, bn_channels, kernel_size, dilation),
            )

    def forward(self, x: Tensor, mask: Tensor, valid_len: Tensor) -> Tensor:
        for i in range(self.num_layers):
            layer = getattr(self, f"tdnnd{i + 1}")
            x = torch.cat([x, layer(x, mask, valid_len)], dim=1)
        return x


class _CampTransitLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.nonlinear = _BatchNormReLU1d(in_channels, affine=True, relu=True)
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        return self.linear(self.nonlinear(x, mask)) * mask


class _CampDenseHead(nn.Module):
    def __init__(self, in_channels: int = 1024, out_channels: int = 192) -> None:
        super().__init__()
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.nonlinear = _BatchNormReLU1d(out_channels, affine=False, relu=False)

    def forward(self, stats: Tensor) -> Tensor:
        return self.nonlinear(self.linear(stats)).squeeze(-1)


class CampPlusSpeakerEncoder(nn.Module):
    """Static-shape FP32 `CAMPPlus` speaker encoder loading `s3gen.safetensors` `speaker_encoder.*`."""

    def __init__(self, feat_dim: int = 80, embedding_size: int = 192) -> None:
        super().__init__()
        self.head = _CampFCM(m_channels=32, feat_dim=feat_dim)
        self.xvector = nn.Module()
        self.xvector.add_module("tdnn", _CampTDNNLayer(self.head.out_channels, 128, kernel_size=5, stride=2))
        channels = 128
        for idx, (num_layers, dilation) in enumerate(((12, 1), (24, 2), (16, 2)), start=1):
            self.xvector.add_module(
                f"block{idx}",
                _CampDenseTDNNBlock(num_layers, channels, 32, 128, kernel_size=3, dilation=dilation),
            )
            channels += num_layers * 32
            self.xvector.add_module(f"transit{idx}", _CampTransitLayer(channels, channels // 2))
            channels //= 2
        self.xvector.add_module("out_nonlinear", _BatchNormReLU1d(channels, affine=True, relu=True))
        self.xvector.add_module("dense", _CampDenseHead(channels * 2, embedding_size))

    def load_weights(self, s3gen_safetensors_path: str | Path) -> None:
        state: OrderedDict[str, Tensor] = OrderedDict()
        with safe_open(str(s3gen_safetensors_path), framework="pt", device="cpu") as handle:
            all_keys = handle.keys()
            for key in all_keys:
                if not key.startswith("speaker_encoder."):
                    continue
                t = handle.get_tensor(key)
                state[key.removeprefix("speaker_encoder.")] = t if t.dtype == torch.int64 else t.to(torch.float32)
        self.load_state_dict(state, strict=True)
        for mod in self.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                mod._buffers["num_batches_tracked"] = None

    def forward(self, fbank: Tensor, valid_frames: Tensor) -> Tensor:
        """Encode `[1, T_max, 80]` Kaldi fbank up to `valid_frames` into `[1, 192]` FP32 x-vector."""
        x = fbank.transpose(1, 2).float()
        t_max = x.shape[2]
        t_idx = torch.arange(t_max, device=x.device).view(1, 1, t_max)
        mask_full = (t_idx < valid_frames.long().view(-1, 1, 1)).to(x.dtype)
        h = self.head(x, mask_full)

        t_half = (t_max + 1) // 2
        valid_half = ((valid_frames.long() + 1) // 2).clamp(min=1, max=t_half)
        th_idx = torch.arange(t_half, device=x.device).view(1, 1, t_half)
        mask = (th_idx < valid_half.view(-1, 1, 1)).to(x.dtype)

        h = self.xvector.tdnn(h, mask_full, mask)
        h = self.xvector.block1(h, mask, valid_half)
        h = self.xvector.transit1(h, mask)
        h = self.xvector.block2(h, mask, valid_half)
        h = self.xvector.transit2(h, mask)
        h = self.xvector.block3(h, mask, valid_half)
        h = self.xvector.transit3(h, mask)
        h = self.xvector.out_nonlinear(h, mask)

        n_valid = valid_half.view(-1, 1, 1).to(h.dtype)
        mean = h.sum(dim=-1, keepdim=True) / n_valid.clamp(min=1.0)
        diff_sq = ((h - mean) * mask).pow(2).sum(dim=-1, keepdim=True)
        denom = (n_valid - 1.0).clamp(min=1.0)
        std = torch.where(n_valid > 1.0, torch.sqrt((diff_sq / denom).clamp(min=1e-12)), torch.zeros_like(mean))
        stats = torch.cat([mean, std], dim=1)
        return self.xvector.dense(stats)


class _S3LayerNorm(nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps).to(
            x.dtype
        )


class _S3FSMNAttention(nn.Module):
    def __init__(self, n_state: int = 1280, n_head: int = 20, kernel_size: int = 31) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_state // n_head
        self.query: nn.Module = nn.Linear(n_state, n_state)
        self.key: nn.Module = nn.Linear(n_state, n_state, bias=False)
        self.value: nn.Module = nn.Linear(n_state, n_state)
        self.out: nn.Module = nn.Linear(n_state, n_state)
        self.fsmn_block = nn.Conv1d(n_state, n_state, kernel_size, stride=1, padding=0, groups=n_state, bias=False)
        self.left_pad = (kernel_size - 1) // 2
        self.right_pad = kernel_size - 1 - self.left_pad

    def forward(self, x: Tensor, attn_bias: Tensor, mask_pad: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        bsz, seqlen, dim = x.shape
        q = self.query(x).view(bsz, seqlen, self.n_head, self.head_dim)
        k = self.key(x).view(bsz, seqlen, self.n_head, self.head_dim)
        v = self.value(x).view(bsz, seqlen, self.n_head, self.head_dim)

        half = self.head_dim // 2
        q_rot = torch.cat([-q[..., half:], q[..., :half]], dim=-1)
        k_rot = torch.cat([-k[..., half:], k[..., :half]], dim=-1)
        q = q * cos + q_rot * sin
        k = k * cos + k_rot * sin

        v_flat = v.view(bsz, seqlen, dim) * mask_pad
        vf_pad = F.pad(v_flat.transpose(1, 2), (self.left_pad, self.right_pad))
        fsmn_mem = (self.fsmn_block(vf_pad).transpose(1, 2) + v_flat) * mask_pad

        scale = self.head_dim ** (-0.25)
        qh = q.permute(0, 2, 1, 3) * scale
        kh = k.permute(0, 2, 1, 3) * scale
        vh = v.permute(0, 2, 1, 3)
        attn_out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_bias, scale=1.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        return self.out(attn_out) + fsmn_mem


class _S3ResidualBlock(nn.Module):
    def __init__(self, n_state: int = 1280, n_head: int = 20) -> None:
        super().__init__()
        self.attn = _S3FSMNAttention(n_state, n_head)
        self.attn_ln = _S3LayerNorm(n_state, eps=1e-6)
        self.mlp = nn.ModuleList([nn.Linear(n_state, n_state * 4), nn.GELU(), nn.Linear(n_state * 4, n_state)])
        self.mlp_ln = _S3LayerNorm(n_state, eps=1e-5)

    def forward(self, x: Tensor, attn_bias: Tensor, mask_pad: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.attn(self.attn_ln(x), attn_bias, mask_pad, cos, sin)
        h = self.mlp[0](self.mlp_ln(x))
        h = self.mlp[1](h)
        h = self.mlp[2](h)
        return x + h


class _S3AudioEncoderV2(nn.Module):
    def __init__(self, n_mels: int = 128, n_state: int = 1280, n_head: int = 20, n_layer: int = 6) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, n_state, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.blocks = nn.ModuleList([_S3ResidualBlock(n_state, n_head) for _ in range(n_layer)])
        head_dim = n_state // n_head
        freqs = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32)[: head_dim // 2] / head_dim))
        t = torch.arange(512, dtype=torch.float32)
        ang = torch.outer(t, freqs)
        ang = torch.cat([ang, ang], dim=-1)
        self.register_buffer("rope_cos", ang.cos().view(1, 512, 1, head_dim), persistent=False)
        self.register_buffer("rope_sin", ang.sin().view(1, 512, 1, head_dim), persistent=False)

    def forward(self, mel: Tensor, mel_len: Tensor) -> tuple[Tensor, Tensor]:
        t0 = mel.shape[2]
        m0 = (torch.arange(t0, device=mel.device).view(1, 1, t0) < mel_len.view(-1, 1, 1)).to(mel.dtype)
        x = F.gelu(self.conv1(mel * m0))
        len1 = (mel_len - 1) // 2 + 1
        t1 = x.shape[2]
        m1 = (torch.arange(t1, device=x.device).view(1, 1, t1) < len1.view(-1, 1, 1)).to(x.dtype)
        x = F.gelu(self.conv2(x * m1))
        len2 = ((len1 - 1) // 2 + 1).clamp(min=1, max=x.shape[2])
        t2 = x.shape[2]
        m2_bool = torch.arange(t2, device=x.device).view(1, t2) < len2.view(-1, 1)
        mask_pad = m2_bool.unsqueeze(-1).to(x.dtype)
        neg_inf = torch.finfo(x.dtype).min
        attn_bias = torch.where(
            m2_bool.view(-1, 1, 1, t2),
            torch.zeros(1, device=x.device, dtype=x.dtype),
            torch.full((1,), neg_inf, device=x.device, dtype=x.dtype),
        )
        x = x.transpose(1, 2)
        cos = self.rope_cos[:, :t2].to(x.dtype)
        sin = self.rope_sin[:, :t2].to(x.dtype)
        for blk in self.blocks:
            x = blk(x, attn_bias, mask_pad, cos, sin)
        return x, len2


class _S3FSQCodebook(nn.Module):
    def __init__(self, dim: int = 1280, level: int = 3) -> None:
        super().__init__()
        self.project_down = nn.Linear(dim, 8)
        self.level = level
        self.register_buffer("powers", (level ** torch.arange(8, dtype=torch.int64)).view(1, 1, 8), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        h = self.project_down(x).float()
        eps = 1e-6
        h = torch.tanh(h).clamp(-1.0 + eps, 1.0 - eps)
        q = ((h + 1.0) * (self.level - 1) / 2.0).round().to(torch.int64)
        return (q * self.powers).sum(dim=-1)


class _S3FSQQuantizer(nn.Module):
    def __init__(self, dim: int = 1280) -> None:
        super().__init__()
        self._codebook = _S3FSQCodebook(dim, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self._codebook(x)


class S3TokenizerV2GPU(nn.Module):
    """Static-shape CUDA-graph-safe 25 Hz `S3TokenizerV2` loaded from `s3gen.safetensors` `tokenizer.*`."""

    def __init__(self) -> None:
        super().__init__()
        self.n_fft = 400
        self.hop_size = 160
        dft_cos, dft_sin = hann_dft_basis(self.n_fft)
        self.register_buffer("dft_cos", dft_cos, persistent=False)
        self.register_buffer("dft_sin", dft_sin, persistent=False)
        self.register_buffer(
            "mel_basis", slaney_mel_filterbank(S3_SAMPLE_RATE, self.n_fft, 128, 0.0, 8_000.0), persistent=False
        )
        self.encoder = _S3AudioEncoderV2()
        self.quantizer = _S3FSQQuantizer()

    @classmethod
    def from_safetensors_streaming(
        cls,
        s3gen_safetensors_path: str | Path,
        *,
        device: torch.device,
        quantization: str = "bf16",
        allocate: Callable[..., Tensor],
    ) -> tuple[S3TokenizerV2GPU, int]:
        """Stream `tokenizer.*` weights onto `device` in BF16 or `b12x` MXFP8 without duplicating copies."""
        with torch.device("meta"):
            model = cls()

        # Re-initialize small non-weight constant buffers on `device`.
        dft_cos, dft_sin = hann_dft_basis(model.n_fft)
        mel_basis = slaney_mel_filterbank(S3_SAMPLE_RATE, model.n_fft, 128, 0.0, 8_000.0)
        head_dim = 1280 // 20
        freqs = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32)[: head_dim // 2] / head_dim))
        ang = torch.outer(torch.arange(512, dtype=torch.float32), freqs)
        ang = torch.cat([ang, ang], dim=-1)
        powers = (3 ** torch.arange(8, dtype=torch.int64)).view(1, 1, 8)
        for target_mod, name, cpu_buf in (
            (model, "dft_cos", dft_cos),
            (model, "dft_sin", dft_sin),
            (model, "mel_basis", mel_basis),
            (model.encoder, "rope_cos", ang.cos().view(1, 512, 1, head_dim)),
            (model.encoder, "rope_sin", ang.sin().view(1, 512, 1, head_dim)),
            (model.quantizer._codebook, "powers", powers),
        ):
            dst = allocate(cpu_buf.shape, cpu_buf.dtype, device)
            dst.copy_(cpu_buf)
            target_mod._buffers[name] = dst

        weights_bytes = 0
        submodules = dict(model.named_modules())
        with safe_open(str(s3gen_safetensors_path), framework="pt", device="cpu") as handle:
            all_keys = handle.keys()
            tok_keys = [
                k.removeprefix("tokenizer.")
                for k in all_keys
                if k.startswith("tokenizer.") and k not in ("tokenizer._mel_filters", "tokenizer.window")
            ]
            key_set = set(tok_keys)
            consumed: set[str] = set()
            for mod_name, submod in list(submodules.items()):
                if not isinstance(submod, nn.Linear):
                    continue
                w_key = f"{mod_name}.weight" if mod_name else "weight"
                b_key = f"{mod_name}.bias" if mod_name else "bias"
                if w_key not in key_set:
                    raise KeyError(f"missing S3TokenizerV2 linear weight {w_key}")
                w_cpu = handle.get_tensor("tokenizer." + w_key)
                b_cpu = handle.get_tensor("tokenizer." + b_key) if b_key in key_set else None
                consumed.add(w_key)
                if b_key in key_set:
                    consumed.add(b_key)
                if quantization == "mxfp8" and is_mxfp8_eligible_linear(submod):
                    w_tmp = w_cpu.to(device=device, dtype=torch.bfloat16)
                    b_tmp = b_cpu.to(device=device, dtype=torch.bfloat16) if b_cpu is not None else None
                    mx_mod, nb = ChatterboxMxfp8Linear.from_bf16_weight(w_tmp, b_tmp, allocate=allocate)
                    del w_tmp, b_tmp
                    parent_path, _, attr = mod_name.rpartition(".")
                    parent = submodules[parent_path]
                    if isinstance(parent, nn.ModuleList):
                        parent[int(attr)] = mx_mod
                    else:
                        setattr(parent, attr, mx_mod)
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

            for rel_key in tok_keys:
                if rel_key in consumed:
                    continue
                mod_path, _, param_name = rel_key.rpartition(".")
                submod = submodules[mod_path]
                t_cpu = handle.get_tensor("tokenizer." + rel_key)
                dst = allocate(t_cpu.shape, torch.bfloat16, device)
                dst.copy_(t_cpu)
                submod._parameters[param_name] = nn.Parameter(dst, requires_grad=False)
                weights_bytes += dst.numel() * dst.element_size()
                consumed.add(rel_key)

        for pname, param in model.named_parameters():
            if param.is_meta:
                raise RuntimeError(f"uninitialized S3TokenizerV2 parameter: {pname}")
        model.eval().requires_grad_(False)
        return model, weights_bytes

    def log_mel(self, pcm_16k: Tensor, length_16k: Tensor) -> tuple[Tensor, Tensor]:
        pad = self.n_fft // 2
        x_pad = reflect_pad_valid_1d(pcm_16k.float(), length_16k, pad)
        real = F.conv1d(x_pad, self.dft_cos, stride=self.hop_size)[..., :-1]
        imag = F.conv1d(x_pad, self.dft_sin, stride=self.hop_size)[..., :-1]
        mag_sq = real * real + imag * imag
        mel = torch.matmul(self.mel_basis, mag_sq).clamp(min=1e-10).log10()
        mel_len = (length_16k.long() // self.hop_size).clamp(min=1, max=mel.shape[-1])
        f_idx = torch.arange(mel.shape[-1], device=mel.device).view(1, 1, -1)
        valid_mask = f_idx < mel_len.view(-1, 1, 1)
        max_val = torch.where(valid_mask, mel, torch.full_like(mel, -1e9)).amax(dim=(-2, -1), keepdim=True)
        mel = torch.maximum(mel, max_val - 8.0)
        mel = ((mel + 4.0) / 4.0) * valid_mask.to(mel.dtype)
        return mel, mel_len

    def forward(self, pcm_16k: Tensor, length_16k: Tensor) -> tuple[Tensor, Tensor]:
        """Quantize 16 kHz mono audio up to `length_16k` into 25 Hz speech codes `[1, T_25]` and `code_len`."""
        mel, mel_len = self.log_mel(pcm_16k, length_16k)
        hidden, code_len = self.encoder(mel.to(self.encoder.conv1.weight.dtype), mel_len)
        codes = self.quantizer(hidden)
        t_25 = codes.shape[1]
        c_mask = torch.arange(t_25, device=codes.device).view(1, t_25) < code_len.view(-1, 1)
        codes = torch.where(c_mask, codes, torch.zeros_like(codes))
        return codes, code_len


class VocoderPromptMel80(nn.Module):
    """Static-shape 24 kHz 80-bin 50 Hz prompt mel extractor matching `cosyvoice3.utils.mel_spectrogram`."""

    def __init__(self) -> None:
        super().__init__()
        self.n_fft = 1920
        self.hop_size = 480
        self.pad = (self.n_fft - self.hop_size) // 2  # 720
        dft_cos, dft_sin = hann_dft_basis(self.n_fft)
        self.register_buffer("dft_cos", dft_cos, persistent=False)
        self.register_buffer("dft_sin", dft_sin, persistent=False)
        self.register_buffer(
            "mel_basis", slaney_mel_filterbank(SAMPLE_RATE, self.n_fft, 80, 0.0, 8_000.0), persistent=False
        )

    def forward(self, pcm_24k: Tensor, length_24k: Tensor, valid_mel_frames: Tensor) -> Tensor:
        """Compute `[1, 500, 80]` prompt mel masked to `valid_mel_frames = 2 * prompt_token_len`."""
        x_pad = reflect_pad_valid_1d(pcm_24k.float(), length_24k, self.pad)
        real = F.conv1d(x_pad, self.dft_cos, stride=self.hop_size)
        imag = F.conv1d(x_pad, self.dft_sin, stride=self.hop_size)
        mag = torch.sqrt(real * real + imag * imag + 1e-9)
        mel = torch.matmul(self.mel_basis, mag).clamp(min=1e-5).log().transpose(1, 2)
        mel = mel[:, :MAX_DEC_PROMPT_MELS, :]
        if mel.shape[1] < MAX_DEC_PROMPT_MELS:
            mel = F.pad(mel, (0, 0, 0, MAX_DEC_PROMPT_MELS - mel.shape[1]))
        f_idx = torch.arange(MAX_DEC_PROMPT_MELS, device=mel.device).view(1, MAX_DEC_PROMPT_MELS, 1)
        keep = (f_idx < valid_mel_frames.long().view(-1, 1, 1)).to(mel.dtype)
        return mel * keep


class BuiltinVoiceConds(nn.Module):
    """Checkpoint `conds.pt` voice conditioning stored as declared weight buffers."""

    def __init__(
        self,
        speaker_emb: Tensor,
        cond_tokens: Tensor,
        prompt_token: Tensor,
        prompt_token_len: Tensor,
        prompt_feat: Tensor,
        embedding: Tensor,
    ) -> None:
        super().__init__()
        self.register_buffer("speaker_emb", speaker_emb)
        self.register_buffer("cond_tokens", cond_tokens)
        self.register_buffer("prompt_token", prompt_token)
        self.register_buffer("prompt_token_len", prompt_token_len)
        self.register_buffer("prompt_feat", prompt_feat)
        self.register_buffer("embedding", embedding)

    @classmethod
    def from_checkpoint(
        cls,
        conds_path: str | Path,
        *,
        device: torch.device,
        allocate: Callable[..., Tensor],
    ) -> tuple[BuiltinVoiceConds, int]:
        """Load `conds.pt` onto `device` inside `CoreStorage` persistent weight buffers."""
        raw = torch.load(str(conds_path), map_location="cpu", weights_only=True)
        t3_raw, gen_raw = raw["t3"], raw["gen"]
        specs = (
            ("speaker_emb", t3_raw["speaker_emb"].to(torch.float32).reshape(1, 256)),
            ("cond_tokens", t3_raw["cond_prompt_speech_tokens"].to(torch.int64)[:, :MAX_COND_PROMPT_TOKENS]),
            ("prompt_token", gen_raw["prompt_token"].to(torch.int64)[:, :MAX_DEC_PROMPT_TOKENS]),
            ("prompt_token_len", gen_raw["prompt_token_len"].to(torch.int64).reshape(1)),
            ("prompt_feat", gen_raw["prompt_feat"].to(torch.float32)[:, :MAX_DEC_PROMPT_MELS, :]),
            ("embedding", gen_raw["embedding"].to(torch.float32).reshape(1, 192)),
        )
        allocated: dict[str, Tensor] = {}
        nbytes = 0
        for name, cpu_tensor in specs:
            dst = allocate(cpu_tensor.shape, cpu_tensor.dtype, device)
            dst.copy_(cpu_tensor.contiguous())
            allocated[name] = dst
            nbytes += dst.numel() * dst.element_size()
        return cls(**allocated).eval(), nbytes
