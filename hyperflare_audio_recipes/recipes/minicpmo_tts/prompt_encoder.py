# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch, static-shape, CUDA-graph-safe reference prompt encoder for MiniCPM-o 5.5 TTS.

Replaces CPU ``onnxruntime`` (``campplus.onnx`` + ``speech_tokenizer_v2_25hz.onnx``),
``torchaudio.transforms.Resample``, ``kaldi.fbank``, and ``torch.stft`` with static-shape
GPU operators inside ``GraphOperation::AUDIO_ENCODE``.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .onnx_loader import extract_campplus_state_dict, extract_s3_tokenizer_state_dict


def _slaney_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> Tensor:
    """Exact Slaney mel filterbank [n_mels, n_fft // 2 + 1] matching librosa.filters.mel."""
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


def _kaldi_mel_filterbank(
    sample_rate: int = 16_000,
    n_fft: int = 512,
    n_mels: int = 80,
    low_freq: float = 20.0,
    high_freq: float = 8_000.0,
) -> Tensor:
    """Exact Kaldi HTK-scale unnormalized triangular mel filterbank [n_mels, n_fft // 2]."""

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
    mel_bins = hz_to_mel(fft_bin_width * bins)  # [256]
    weights = torch.zeros((n_mels, num_fft_bins), dtype=torch.float64)
    for i in range(n_mels):
        left = mel_low + i * mel_delta
        center = mel_low + (i + 1) * mel_delta
        right = mel_low + (i + 2) * mel_delta
        up_slope = (mel_bins - left) / (center - left)
        down_slope = (right - mel_bins) / (right - center)
        weights[i] = torch.clamp(torch.minimum(up_slope, down_slope), min=0.0)
    return weights.to(torch.float32)


def _hann_dft_basis(n_fft: int) -> tuple[Tensor, Tensor]:
    window = torch.hann_window(n_fft, periodic=True, dtype=torch.float64)
    n = torch.arange(n_fft, dtype=torch.float64)
    k = torch.arange(n_fft // 2 + 1, dtype=torch.float64).unsqueeze(1)
    angles = 2.0 * math.pi * k * n.unsqueeze(0) / float(n_fft)
    dft_cos = (torch.cos(angles) * window.unsqueeze(0)).unsqueeze(1).to(torch.float32)
    dft_sin = (-torch.sin(angles) * window.unsqueeze(0)).unsqueeze(1).to(torch.float32)
    return dft_cos, dft_sin


class Resample24kTo16k(nn.Module):
    """Exact 2:3 polyphase Kaiser-windowed sinc resampler matching torchaudio.transforms.Resample(24000, 16000)."""

    def __init__(self, lowpass_filter_width: int = 6, rolloff: float = 0.99) -> None:
        super().__init__()
        orig_freq, new_freq = 3, 2
        base_freq = min(orig_freq, new_freq) * rolloff
        width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
        idx = torch.arange(-width, width + orig_freq, dtype=torch.float64) / float(orig_freq)
        beta = 14.769656459379492  # torchaudio defaulthann/sinc_interp_hann
        # Match torchaudio's default `sinc_interp_hann` kernel used by Resample(24000, 16000).
        t0 = idx * base_freq
        t1 = idx + 1.0 / float(new_freq)
        kernels = []
        for phase in range(new_freq):
            t = (idx - phase / float(new_freq)) * base_freq
            clamped = t.clamp(-lowpass_filter_width, lowpass_filter_width)
            window = torch.cos(clamped * math.pi / lowpass_filter_width / 2.0) ** 2
            sinc = torch.where(t == 0, torch.ones_like(t), torch.sin(math.pi * t) / (math.pi * t))
            k = (sinc * window * (base_freq / orig_freq)).to(torch.float32)
            kernels.append(k)
        del beta, t0, t1
        weight = torch.stack(kernels, dim=0).unsqueeze(1)  # [2, 1, K]
        self.pad = width
        self.orig_freq = orig_freq
        self.new_freq = new_freq
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, pcm_24k: Tensor, length_24k: Tensor) -> tuple[Tensor, Tensor]:
        """Resample [B, 1, S_24k] -> [B, 1, S_16k] and compute resampled valid sample count."""
        bsz, _, s_in = pcm_24k.shape
        s_out = (s_in * self.new_freq + self.orig_freq - 1) // self.orig_freq
        t_idx = torch.arange(s_in, device=pcm_24k.device).view(1, 1, s_in)
        masked = pcm_24k * (t_idx < length_24k.view(-1, 1, 1)).to(pcm_24k.dtype)
        padded = F.pad(masked, (self.pad, self.pad + self.orig_freq))
        y = F.conv1d(padded, self.weight, stride=self.orig_freq)  # [B, 2, L]
        y = y.transpose(1, 2).reshape(bsz, 1, -1)[..., :s_out]
        len_16k = (length_24k.long() * self.new_freq + self.orig_freq - 1) // self.orig_freq
        return y, len_16k.clamp(min=1, max=s_out)


class KaldiFbank80(nn.Module):
    """CUDA-graph-safe Kaldi 80-bin fbank matching ``torchaudio.compliance.kaldi.fbank(..., dither=0)``."""

    def __init__(self, sample_rate: int = 16_000) -> None:
        super().__init__()
        self.frame_length = 400  # 25 ms @ 16 kHz
        self.frame_shift = 160  # 10 ms @ 16 kHz
        self.n_fft = 512
        self.preemphasis = 0.97

        # Kaldi Povey window = hann_periodic^0.85 with symmetric endpoints: 0.5 - 0.5*cos(2*pi*n/(N-1))
        n = torch.arange(self.frame_length, dtype=torch.float64)
        povey = (0.5 - 0.5 * torch.cos(2.0 * math.pi * n / float(self.frame_length - 1))).pow(0.85)
        k = torch.arange(self.n_fft // 2, dtype=torch.float64).unsqueeze(1)
        n_pad = torch.arange(self.frame_length, dtype=torch.float64).unsqueeze(0)
        angles = 2.0 * math.pi * k * n_pad / float(self.n_fft)
        # Precomputed DFT matrices [400, 256] after Povey windowing
        dft_cos = (povey.unsqueeze(1) * torch.cos(angles).T).to(torch.float32)
        dft_sin = (povey.unsqueeze(1) * (-torch.sin(angles).T)).to(torch.float32)
        self.register_buffer("dft_cos", dft_cos, persistent=False)
        self.register_buffer("dft_sin", dft_sin, persistent=False)
        self.register_buffer(
            "mel_energies",
            _kaldi_mel_filterbank(sample_rate, self.n_fft, 80, 20.0, sample_rate / 2.0).T.contiguous(),
            persistent=False,
        )

    def forward(self, pcm_16k: Tensor, length_16k: Tensor) -> tuple[Tensor, Tensor]:
        """Compute mean-subtracted [B, T_max, 80] Kaldi fbank and valid frame count `valid_frames`."""
        x = pcm_16k.squeeze(1).float()  # [B, S]
        # Unfold into [B, T_max, 400] frames (snip_edges=True)
        frames = x.unfold(dimension=1, size=self.frame_length, step=self.frame_shift)
        t_max = frames.shape[1]
        valid_frames = ((length_16k.long() - self.frame_length) // self.frame_shift + 1).clamp(min=1, max=t_max)
        # Remove per-frame DC offset
        frames = frames - frames.mean(dim=-1, keepdim=True)
        # Preemphasis: frame[0] *= (1 - 0.97), frame[i] -= 0.97 * frame[i - 1]
        first = frames[..., :1] * (1.0 - self.preemphasis)
        rest = frames[..., 1:] - self.preemphasis * frames[..., :-1]
        frames = torch.cat([first, rest], dim=-1)
        real = torch.matmul(frames, self.dft_cos)
        imag = torch.matmul(frames, self.dft_sin)
        power = real * real + imag * imag  # [B, T_max, 256]
        mel = torch.matmul(power, self.mel_energies).clamp(min=1.1920928955078125e-07).log()  # [B, T_max, 80]

        # Masked utterance-level CMVN (mean subtraction over valid_frames only)
        f_idx = torch.arange(t_max, device=mel.device).view(1, t_max, 1)
        mask = (f_idx < valid_frames.view(-1, 1, 1)).to(mel.dtype)
        mean = (mel * mask).sum(dim=1, keepdim=True) / valid_frames.view(-1, 1, 1).to(mel.dtype)
        mel = (mel - mean) * mask
        return mel, valid_frames


class _BasicResBlock2d(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=(stride, 1), padding=1, bias=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.shortcut: nn.Module | None = None
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=(stride, 1), bias=True)
            )

    def forward(self, x: Tensor, mask_2d: Tensor) -> Tensor:
        out = F.relu(self.conv1(x * mask_2d)) * mask_2d
        out = self.conv2(out)
        res = x if self.shortcut is None else self.shortcut(x * mask_2d)
        return F.relu(out + res) * mask_2d


class _FCMHead(nn.Module):
    def __init__(self, m_channels: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, m_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.layer1 = nn.ModuleList([_BasicResBlock2d(m_channels, m_channels, stride=2), _BasicResBlock2d(m_channels, m_channels, stride=1)])
        self.layer2 = nn.ModuleList([_BasicResBlock2d(m_channels, m_channels, stride=2), _BasicResBlock2d(m_channels, m_channels, stride=1)])
        self.conv2 = nn.Conv2d(m_channels, m_channels, kernel_size=3, stride=(2, 1), padding=1, bias=True)

    def forward(self, x: Tensor, mask_1d: Tensor) -> Tensor:
        # x: [B, 80, T], mask_1d: [B, 1, T]
        mask_2d = mask_1d.unsqueeze(2)  # [B, 1, 1, T]
        h = F.relu(self.conv1(x.unsqueeze(1) * mask_2d)) * mask_2d
        for blk in self.layer1:
            h = blk(h, mask_2d)
        for blk in self.layer2:
            h = blk(h, mask_2d)
        h = F.relu(self.conv2(h)) * mask_2d  # [B, 32, 10, T]
        bsz, ch, freq, t_len = h.shape
        return h.reshape(bsz, ch * freq, t_len)


class _CAMLayer(nn.Module):
    def __init__(self, bn_channels: int, out_channels: int, kernel_size: int, dilation: int, seg_len: int = 100) -> None:
        super().__init__()
        self.linear_local = nn.Conv1d(
            bn_channels, out_channels, kernel_size, stride=1, padding=(kernel_size - 1) * dilation // 2, dilation=dilation, bias=False
        )
        self.linear1 = nn.Conv1d(bn_channels, bn_channels // 2, 1, bias=True)
        self.linear2 = nn.Conv1d(bn_channels // 2, out_channels, 1, bias=True)
        self.seg_len = seg_len

    def forward(self, x: Tensor, mask: Tensor, valid_len: Tensor) -> Tensor:
        # x: [B, C, T], mask: [B, 1, T]
        xm = x * mask
        local = self.linear_local(xm) * mask
        denom = valid_len.view(-1, 1, 1).to(x.dtype).clamp(min=1.0)
        ctx_global = xm.sum(dim=-1, keepdim=True) / denom  # [B, C, 1]

        # Masked 100-frame segment pooling matching ONNX AveragePool(kernel=100, stride=100, ceil_mode=1)
        bsz, ch, t_len = xm.shape
        n_segs = (t_len + self.seg_len - 1) // self.seg_len
        pad_t = n_segs * self.seg_len - t_len
        xm_pad = F.pad(xm, (0, pad_t)) if pad_t > 0 else xm
        m_pad = F.pad(mask, (0, pad_t)) if pad_t > 0 else mask
        seg_sum = xm_pad.view(bsz, ch, n_segs, self.seg_len).sum(dim=-1)
        seg_cnt = m_pad.view(bsz, 1, n_segs, self.seg_len).sum(dim=-1).clamp(min=1.0)
        seg_mean = (seg_sum / seg_cnt).repeat_interleave(self.seg_len, dim=-1)[..., :t_len]

        ctx = ctx_global + seg_mean
        gate = torch.sigmoid(self.linear2(F.relu(self.linear1(ctx))))
        return (local * gate) * mask


class _CAMDenseTDNNLayer(nn.Module):
    def __init__(self, in_channels: int, bn_channels: int, out_channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.nonlinear1_bn = nn.BatchNorm1d(in_channels, eps=1e-5)
        self.linear1 = nn.Conv1d(in_channels, bn_channels, 1, bias=True)
        self.cam_layer = _CAMLayer(bn_channels, out_channels, kernel_size, dilation)

    def forward(self, x: Tensor, mask: Tensor, valid_len: Tensor) -> Tensor:
        h = F.relu(self.nonlinear1_bn(x)) * mask
        h = F.relu(self.linear1(h)) * mask
        return self.cam_layer(h, mask, valid_len)


class _TransitLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(in_channels, eps=1e-5)
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=bias)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        h = F.relu(self.bn(x)) * mask
        return self.linear(h) * mask


class CampPlusSpeakerEncoder(nn.Module):
    """Pure-PyTorch CUDA-graph-safe CAM++ speaker x-vector encoder loaded from ``campplus.onnx``."""

    def __init__(self) -> None:
        super().__init__()
        self.head = _FCMHead(32)
        self.tdnn = nn.Conv1d(320, 128, kernel_size=5, stride=2, padding=2, bias=True)
        self.block1 = nn.ModuleList(
            [_CAMDenseTDNNLayer(128 + 32 * i, 128, 32, kernel_size=3, dilation=1) for i in range(12)]
        )
        self.transit1 = _TransitLayer(512, 256, bias=False)
        self.block2 = nn.ModuleList(
            [_CAMDenseTDNNLayer(256 + 32 * i, 128, 32, kernel_size=3, dilation=2) for i in range(24)]
        )
        self.transit2 = _TransitLayer(1024, 512, bias=False)
        self.block3 = nn.ModuleList(
            [_CAMDenseTDNNLayer(512 + 32 * i, 128, 32, kernel_size=3, dilation=2) for i in range(16)]
        )
        self.transit3 = _TransitLayer(1024, 512, bias=True)
        self.dense_linear = nn.Conv1d(1024, 192, 1, bias=False)
        self.register_buffer("dense_bn_mean", torch.zeros(192))
        self.register_buffer("dense_bn_var", torch.ones(192))

    def load_onnx_weights(self, onnx_path: str | Path) -> None:
        raw = extract_campplus_state_dict(onnx_path)
        mapped: dict[str, Tensor] = {}
        for k, v in raw.items():
            if k.startswith("head."):
                mk = k
                if ".shortcut.shortcut.0." in mk:
                    mk = mk.replace(".shortcut.shortcut.0.", ".shortcut.0.")
                elif ".layer1." in mk or ".layer2." in mk:
                    mk = mk.replace("layer1.layer1.", "layer1.").replace("layer2.layer2.", "layer2.")
                mapped[mk] = v
            elif k.startswith("xvector.tdnn.linear."):
                mapped["tdnn." + k[len("xvector.tdnn.linear.") :]] = v
            elif k.startswith("xvector.block"):
                # xvector.block1.tdnnd1.nonlinear1.batchnorm.weight -> block1.0.nonlinear1_bn.weight
                rest = k[len("xvector.") :]
                bname, tdnnd, tail = rest.split(".", 2)
                idx = int(tdnnd[len("tdnnd") :]) - 1
                tail = tail.replace("nonlinear1.batchnorm.", "nonlinear1_bn.")
                mapped[f"{bname}.{idx}.{tail}"] = v
            elif k.startswith("xvector.transit"):
                rest = k[len("xvector.") :]
                tname, tail = rest.split(".", 1)
                tail = tail.replace("nonlinear.batchnorm.", "bn.")
                mapped[f"{tname}.{tail}"] = v
            elif k == "xvector.dense.linear.weight":
                mapped["dense_linear.weight"] = v
            elif k == "xvector.dense.nonlinear.batchnorm.running_mean":
                mapped["dense_bn_mean"] = v
            elif k == "xvector.dense.nonlinear.batchnorm.running_var":
                mapped["dense_bn_var"] = v
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        missing = [m for m in missing if not m.endswith("num_batches_tracked")]
        if missing or unexpected:
            raise ValueError(f"CampPlus weight mismatch: missing={missing}, unexpected={unexpected}")

    def forward(self, fbank: Tensor, valid_frames: Tensor) -> Tensor:
        """Encode [B, T_max, 80] Kaldi fbank (valid up to `valid_frames`) -> [B, 192] speaker embedding."""
        x = fbank.transpose(1, 2)  # [B, 80, T]
        t_max = x.shape[2]
        t_idx = torch.arange(t_max, device=x.device).view(1, 1, t_max)
        mask_full = (t_idx < valid_frames.view(-1, 1, 1)).to(x.dtype)
        h = self.head(x, mask_full)  # [B, 320, T]

        h = F.relu(self.tdnn(h * mask_full))  # [B, 128, T_half]
        t_half = h.shape[2]
        valid_half = ((valid_frames + 1) // 2).clamp(min=1, max=t_half)
        th_idx = torch.arange(t_half, device=x.device).view(1, 1, t_half)
        mask = (th_idx < valid_half.view(-1, 1, 1)).to(x.dtype)
        h = h * mask

        for layer in self.block1:
            h = torch.cat([h, layer(h, mask, valid_half)], dim=1)
        h = self.transit1(h, mask)
        for layer in self.block2:
            h = torch.cat([h, layer(h, mask, valid_half)], dim=1)
        h = self.transit2(h, mask)
        for layer in self.block3:
            h = torch.cat([h, layer(h, mask, valid_half)], dim=1)
        h = F.relu(self.transit3(h, mask)) * mask  # [B, 512, T_half]

        # Masked unbiased statistics pooling [mean, std]
        n_valid = valid_half.view(-1, 1, 1).to(h.dtype).clamp(min=2.0)
        mean = h.sum(dim=-1, keepdim=True) / valid_half.view(-1, 1, 1).to(h.dtype).clamp(min=1.0)
        diff_sq = ((h - mean) * mask).pow(2).sum(dim=-1, keepdim=True)
        std = torch.sqrt((diff_sq / (n_valid - 1.0)).clamp(min=1e-12))
        stats = torch.cat([mean, std], dim=1)  # [B, 1024, 1]
        emb = self.dense_linear(stats).squeeze(-1)  # [B, 192]
        return (emb - self.dense_bn_mean) * torch.rsqrt(self.dense_bn_var + 1e-5)


class _S3LayerNorm(nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.float()).type(x.dtype)


class _S3FSMNAttention(nn.Module):
    def __init__(self, n_state: int = 1280, n_head: int = 20, kernel_size: int = 31) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_state // n_head
        self.query = nn.Linear(n_state, n_state)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state)
        self.out = nn.Linear(n_state, n_state)
        self.fsmn_block = nn.Conv1d(n_state, n_state, kernel_size, stride=1, padding=0, groups=n_state, bias=False)
        self.left_pad = (kernel_size - 1) // 2
        self.right_pad = kernel_size - 1 - self.left_pad

    def forward(self, x: Tensor, attn_bias: Tensor, mask_pad: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        bsz, seqlen, dim = x.shape
        q = self.query(x).view(bsz, seqlen, self.n_head, self.head_dim)
        k = self.key(x).view(bsz, seqlen, self.n_head, self.head_dim)
        v = self.value(x).view(bsz, seqlen, self.n_head, self.head_dim)

        # Rotary embedding matching S3TokenizerV2
        half = self.head_dim // 2
        q_rot = torch.cat([-q[..., half:], q[..., :half]], dim=-1)
        k_rot = torch.cat([-k[..., half:], k[..., :half]], dim=-1)
        q = q * cos + q_rot * sin
        k = k * cos + k_rot * sin

        # FSMN memory branch on v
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
        self.mlp = nn.Sequential(nn.Linear(n_state, n_state * 4), nn.GELU(), nn.Linear(n_state * 4, n_state))
        self.mlp_ln = _S3LayerNorm(n_state, eps=1e-5)

    def forward(self, x: Tensor, attn_bias: Tensor, mask_pad: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.attn(self.attn_ln(x), attn_bias, mask_pad, cos, sin)
        x = x + self.mlp(self.mlp_ln(x))
        return x


class _S3AudioEncoderV2(nn.Module):
    def __init__(self, n_mels: int = 128, n_state: int = 1280, n_head: int = 20, n_layer: int = 6) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, n_state, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.blocks = nn.ModuleList([_S3ResidualBlock(n_state, n_head) for _ in range(n_layer)])
        head_dim = n_state // n_head
        freqs = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32)[: head_dim // 2] / head_dim))
        t = torch.arange(2048, dtype=torch.float32)
        ang = torch.outer(t, freqs)
        ang = torch.cat([ang, ang], dim=-1)
        self.register_buffer("rope_cos", ang.cos().view(1, 2048, 1, head_dim), persistent=False)
        self.register_buffer("rope_sin", ang.sin().view(1, 2048, 1, head_dim), persistent=False)

    def forward(self, mel: Tensor, mel_len: Tensor) -> tuple[Tensor, Tensor]:
        # mel: [B, 128, T_100]
        t0 = mel.shape[2]
        m0 = (torch.arange(t0, device=mel.device).view(1, 1, t0) < mel_len.view(-1, 1, 1)).to(mel.dtype)
        x = F.gelu(self.conv1(mel * m0))
        len1 = (mel_len + 2 - 2 - 1) // 2 + 1
        t1 = x.shape[2]
        m1 = (torch.arange(t1, device=x.device).view(1, 1, t1) < len1.view(-1, 1, 1)).to(x.dtype)
        x = F.gelu(self.conv2(x * m1))
        len2 = (len1 + 2 - 2 - 1) // 2 + 1
        t2 = x.shape[2]
        m2_bool = torch.arange(t2, device=x.device).view(1, t2) < len2.view(-1, 1)
        mask_pad = m2_bool.unsqueeze(-1).to(x.dtype)  # [B, T_25, 1]
        attn_bias = torch.where(m2_bool.view(-1, 1, 1, t2), torch.zeros(1, device=x.device, dtype=x.dtype), torch.full((1,), -1e9, device=x.device, dtype=x.dtype))
        x = x.transpose(1, 2)
        cos = self.rope_cos[:, :t2].to(x.dtype)
        sin = self.rope_sin[:, :t2].to(x.dtype)
        for blk in self.blocks:
            x = blk(x, attn_bias, mask_pad, cos, sin)
        return x, len2.clamp(min=1, max=t2)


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
        self.codebook = _S3FSQCodebook(dim, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.codebook(x)


class S3TokenizerV2GPU(nn.Module):
    """Static-shape CUDA-graph-safe S3 25 Hz speech tokenizer (128-bin log-mel + 6-layer FSMN encoder + FSQ)."""

    def __init__(self) -> None:
        super().__init__()
        self.n_fft = 400
        self.hop_size = 160
        dft_cos, dft_sin = _hann_dft_basis(self.n_fft)
        self.register_buffer("dft_cos", dft_cos, persistent=False)
        self.register_buffer("dft_sin", dft_sin, persistent=False)
        self.register_buffer("mel_basis", _slaney_mel_filterbank(16_000, self.n_fft, 128, 0.0, 8_000.0), persistent=False)
        self.encoder = _S3AudioEncoderV2()
        self.quantizer = _S3FSQQuantizer()

    def load_onnx_weights(self, onnx_path: str | Path) -> None:
        sd = extract_s3_tokenizer_state_dict(onnx_path)
        missing, unexpected = self.load_state_dict(sd, strict=False)
        missing = [m for m in missing if m not in ("dft_cos", "dft_sin", "mel_basis", "encoder.rope_cos", "encoder.rope_sin", "quantizer.codebook.powers")]
        if missing or unexpected:
            raise ValueError(f"S3TokenizerV2 weight mismatch: missing={missing}, unexpected={unexpected}")

    def log_mel(self, pcm_16k: Tensor, length_16k: Tensor) -> tuple[Tensor, Tensor]:
        pad = self.n_fft // 2
        s_max = pcm_16k.shape[-1]
        # Zero samples past length_16k and reflect-pad left; clamp right boundary cleanly
        idx = torch.arange(s_max, device=pcm_16k.device).view(1, 1, s_max)
        x = pcm_16k.float() * (idx < length_16k.view(-1, 1, 1)).to(torch.float32)
        x_pad = F.pad(x, (pad, pad), mode="reflect")
        # s3tokenizer drops the final STFT frame: magnitudes[..., :-1]
        real = F.conv1d(x_pad, self.dft_cos, stride=self.hop_size)[..., :-1]
        imag = F.conv1d(x_pad, self.dft_sin, stride=self.hop_size)[..., :-1]
        mag_sq = real * real + imag * imag
        mel = torch.matmul(self.mel_basis, mag_sq).clamp(min=1e-10).log10()
        mel_len = (length_16k.long() // self.hop_size).clamp(min=1, max=mel.shape[-1])
        f_idx = torch.arange(mel.shape[-1], device=mel.device).view(1, 1, -1)
        valid_mask = f_idx < mel_len.view(-1, 1, 1)
        # Dynamic-range clamp over valid frames only so padded silence never depresses max()
        max_val = torch.where(valid_mask, mel, torch.full_like(mel, -1e9)).amax(dim=(-2, -1), keepdim=True)
        mel = torch.maximum(mel, max_val - 8.0)
        mel = ((mel + 4.0) / 4.0) * valid_mask.to(mel.dtype)
        return mel, mel_len

    def forward(self, pcm_16k: Tensor, length_16k: Tensor) -> tuple[Tensor, Tensor]:
        mel, mel_len = self.log_mel(pcm_16k, length_16k)
        hidden, code_len = self.encoder(mel.to(self.encoder.conv1.weight.dtype), mel_len)
        codes = self.quantizer(hidden)  # [B, T_25] int64
        t_25 = codes.shape[1]
        c_mask = torch.arange(t_25, device=codes.device).view(1, t_25) < code_len.view(-1, 1)
        codes = torch.where(c_mask, codes, torch.zeros_like(codes))
        return codes, code_len


class VocoderPromptMel80(nn.Module):
    """Static-shape 24 kHz 80-bin 50 Hz prompt mel extractor matching ``matcha.utils.audio.mel_spectrogram``."""

    def __init__(self) -> None:
        super().__init__()
        self.n_fft = 1920
        self.hop_size = 480
        self.pad = (self.n_fft - self.hop_size) // 2  # 720
        dft_cos, dft_sin = _hann_dft_basis(self.n_fft)
        self.register_buffer("dft_cos", dft_cos, persistent=False)
        self.register_buffer("dft_sin", dft_sin, persistent=False)
        self.register_buffer("mel_basis", _slaney_mel_filterbank(24_000, self.n_fft, 80, 0.0, 8_000.0), persistent=False)

    def forward(self, pcm_24k: Tensor, length_24k: Tensor, target_mel_len: Tensor) -> Tensor:
        """Compute [B, T_50, 80] prompt mel replicated to `target_mel_len = 2 * prompt_token_len`."""
        s_max = pcm_24k.shape[-1]
        idx = torch.arange(s_max, device=pcm_24k.device).view(1, 1, s_max)
        x = pcm_24k.float() * (idx < length_24k.view(-1, 1, 1)).to(torch.float32)
        x_pad = F.pad(x, (self.pad, self.pad), mode="reflect")
        real = F.conv1d(x_pad, self.dft_cos, stride=self.hop_size)
        imag = F.conv1d(x_pad, self.dft_sin, stride=self.hop_size)
        mag = torch.sqrt(real * real + imag * imag + 1e-9)
        mel = torch.matmul(self.mel_basis, mag).clamp(min=1e-5).log().transpose(1, 2)  # [B, T_50, 80]
        t_50 = mel.shape[1]
        raw_mel_len = (length_24k.long() // self.hop_size).clamp(min=1, max=t_50)
        # Replicate last valid frame out to target_mel_len (matching Token2wav._prepare_prompt replicate pad)
        f_idx = torch.arange(t_50, device=mel.device).view(1, t_50)
        src_idx = torch.minimum(f_idx, (raw_mel_len - 1).view(-1, 1)).clamp(min=0)
        replicated = mel.gather(1, src_idx.unsqueeze(-1).expand(-1, -1, 80))
        keep_mask = (f_idx < target_mel_len.view(-1, 1)).unsqueeze(-1).to(mel.dtype)
        return replicated * keep_mask
