# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static-shape CUDA-graph-safe Causal HiFT 24 kHz vocoder for MiniCPM-o 5.5 TTS.

Loads ``assets/token2wav_causal_vocoder/{config.yaml,hift.pt}`` with a restricted ``yaml.SafeLoader``,
folds weight normalization at load time, replaces 16-point ``torch.stft`` / ``torch.istft`` with
exact ``F.conv1d`` / ``F.conv_transpose1d`` Hann kernels (zero ``cuFFT`` inside captured graphs),
and maintains finite-history streaming state in static ring buffers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch import Tensor, nn

HIFT_NOISE_SEED = 123
SAMPLE_RATE = 24_000
HOP_SAMPLES = 480
MEL_RING_FRAMES = 72
SRC_RING_FRAMES = 72
MAX_NEW_MELS = 24
MAX_SRC_MELS = 28
MAX_OUT_MELS = 32
MAX_OUT_SAMPLES = MAX_OUT_MELS * HOP_SAMPLES  # 15_360
NOISE_TABLE_SAMPLES = 15 * SAMPLE_RATE  # 15 s periodic uniform excitation table (12.96 MiB)


class _HiftSafeLoader(yaml.SafeLoader):
    """Restricted YAML loader resolving ``!new:``, ``!name:``, and ``!ref`` tags safely."""


def _construct_hift_tagged(loader: yaml.SafeLoader, tag_suffix: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.MappingNode):
        data = loader.construct_mapping(node, deep=True)
        data["__target__"] = tag_suffix
        return data
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


def _construct_hift_ref(loader: yaml.SafeLoader, node: yaml.Node) -> str:
    return f"__ref__:{loader.construct_scalar(node)}"


_HiftSafeLoader.add_multi_constructor("!new:", _construct_hift_tagged)
_HiftSafeLoader.add_multi_constructor("!name:", _construct_hift_tagged)
_HiftSafeLoader.add_constructor("!ref", _construct_hift_ref)


def _fold_weight_norm_state_dict(sd: dict[str, Tensor]) -> dict[str, Tensor]:
    """Fold ``*.parametrizations.weight.original{0,1}`` pairs into single ``*.weight`` tensors."""
    out: dict[str, Tensor] = {}
    g_keys = [k for k in sd if k.endswith(".parametrizations.weight.original0")]
    consumed: set[str] = set()
    for gk in g_keys:
        prefix = gk[: -len(".parametrizations.weight.original0")]
        vk = f"{prefix}.parametrizations.weight.original1"
        g = sd[gk].float()
        v = sd[vk].float()
        norm_dims = tuple(range(1, v.ndim))
        denom = torch.linalg.vector_norm(v, dim=norm_dims, keepdim=True).clamp_min(1e-12)
        out[f"{prefix}.weight"] = g * (v / denom)
        consumed.add(gk)
        consumed.add(vk)
    for k, val in sd.items():
        if k not in consumed:
            out[k] = val
    return out


class _Snake(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(channels))

    def forward(self, x: Tensor) -> Tensor:
        a = self.alpha.view(1, -1, 1)
        return x + (1.0 / (a + 1e-9)) * torch.sin(x * a).pow(2)


class _LeftCausalConv1d(nn.Conv1d):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=dilation)
        self.causal_padding = ((kernel_size * dilation - dilation) // 2) * 2 + (kernel_size + 1) % 2

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(F.pad(x, (self.causal_padding, 0)))


class _RightCausalConv1d(nn.Conv1d):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=1, padding=0)
        self.causal_padding = kernel_size - 1

    def forward_unpadded(self, x: Tensor) -> Tensor:
        return super().forward(x)


class _CausalConv1dDownSample(nn.Conv1d):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=0)
        self.causal_padding = stride - 1

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(F.pad(x, (self.causal_padding, 0)))


class _CausalConv1dUpsample(nn.Conv1d):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=1, padding=0)
        self.stride_factor = stride
        self.causal_padding = kernel_size - 1

    def forward(self, x: Tensor) -> Tensor:
        up = x.repeat_interleave(self.stride_factor, dim=2)
        return super().forward(F.pad(up, (self.causal_padding, 0)))


class _CausalResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilations: list[int] | tuple[int, ...]) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList([_LeftCausalConv1d(channels, channels, kernel_size, d) for d in dilations])
        self.convs2 = nn.ModuleList([_LeftCausalConv1d(channels, channels, kernel_size, 1) for _ in dilations])
        self.activations1 = nn.ModuleList([_Snake(channels) for _ in dilations])
        self.activations2 = nn.ModuleList([_Snake(channels) for _ in dilations])

    def forward(self, x: Tensor) -> Tensor:
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, self.activations1, self.activations2, strict=True):
            xt = c1(a1(x))
            xt = c2(a2(xt))
            x = x + xt
        return x


class CausalConvRNNF0Predictor(nn.Module):
    """5-layer causal Conv1d pitch predictor operating in float64 for streaming phase stability."""

    def __init__(self, num_class: int = 1, in_channels: int = 80, cond_channels: int = 512) -> None:
        super().__init__()
        self.condnet = nn.Sequential(
            _RightCausalConv1d(in_channels, cond_channels, kernel_size=4),
            nn.ELU(),
            _LeftCausalConv1d(cond_channels, cond_channels, kernel_size=3),
            nn.ELU(),
            _LeftCausalConv1d(cond_channels, cond_channels, kernel_size=3),
            nn.ELU(),
            _LeftCausalConv1d(cond_channels, cond_channels, kernel_size=3),
            nn.ELU(),
            _LeftCausalConv1d(cond_channels, cond_channels, kernel_size=3),
            nn.ELU(),
        )
        self.classifier = nn.Linear(cond_channels, num_class)

    def forward_window(self, x_39: Tensor) -> Tensor:
        """Predict F0 `[1, 36]` from `[1, 80, 39]` (where 3 right lookahead frames are already present)."""
        h = self.condnet[0].forward_unpadded(x_39)
        for layer in list(self.condnet)[1:]:
            h = layer(h)
        return torch.abs(self.classifier(h.transpose(1, 2)).squeeze(-1))


class _SourceModuleHnNSF(nn.Module):
    def __init__(self, harmonic_num: int = 8, sine_amp: float = 0.1, noise_std: float = 0.003, voiced_threshold: float = 10.0) -> None:
        super().__init__()
        self.harmonic_num = harmonic_num
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.voiced_threshold = voiced_threshold
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()
        gen = torch.Generator().manual_seed(HIFT_NOISE_SEED)
        self.register_buffer(
            "noise_table",
            torch.rand((1, NOISE_TABLE_SAMPLES, harmonic_num + 1), generator=gen, dtype=torch.float32),
            persistent=False,
        )


@dataclass
class VocoderStreamState:
    """Per-slot static ring buffers and GPU frame cursors (`S` physical request slots) for `CausalHiFTGenerator`."""

    mel_ring: Tensor  # [S, 80, MEL_RING_FRAMES] float32
    src_ring: Tensor  # [S, 1, SRC_RING_FRAMES * HOP_SAMPLES] float32
    phase: Tensor  # [S, 1, 9] float64
    received: Tensor  # [S] int64
    source_end: Tensor  # [S] int64
    emitted: Tensor  # [S] int64

    @classmethod
    def allocate(
        cls,
        n_harmonics: int,
        device: torch.device,
        *,
        slots: int = 1,
        in_channels: int = 80,
    ) -> VocoderStreamState:
        return cls(
            mel_ring=torch.zeros((slots, in_channels, MEL_RING_FRAMES), device=device, dtype=torch.float32),
            src_ring=torch.zeros((slots, 1, SRC_RING_FRAMES * HOP_SAMPLES), device=device, dtype=torch.float32),
            phase=torch.zeros((slots, 1, n_harmonics + 1), device=device, dtype=torch.float64),
            received=torch.zeros((slots,), device=device, dtype=torch.long),
            source_end=torch.zeros((slots,), device=device, dtype=torch.long),
            emitted=torch.zeros((slots,), device=device, dtype=torch.long),
        )

    def reset(self) -> None:
        self.mel_ring.zero_()
        self.src_ring.zero_()
        self.phase.zero_()
        self.received.zero_()
        self.source_end.zero_()
        self.emitted.zero_()

    def reset_slots(self, reset_mask: Tensor) -> None:
        """Zero vocoder ring buffers and cursors only for physical slots marked in boolean `reset_mask` `[S]`."""
        s = reset_mask.shape[0]
        self.mel_ring.masked_fill_(reset_mask.view(s, 1, 1), 0.0)
        self.src_ring.masked_fill_(reset_mask.view(s, 1, 1), 0.0)
        self.phase.masked_fill_(reset_mask.view(s, 1, 1), 0.0)
        self.received.masked_fill_(reset_mask, 0)
        self.source_end.masked_fill_(reset_mask, 0)
        self.emitted.masked_fill_(reset_mask, 0)

    def reset_slot(self, req_slot: Tensor, *, active: Tensor | None = None) -> None:
        """Zero vocoder ring buffers and cursors for `req_slot` when `active` is true."""
        dev = self.received.device
        s_idx = req_slot.view(1).long()
        act = torch.ones((1,), device=dev, dtype=torch.bool) if active is None else active.view(1).bool()
        cur_mel = self.mel_ring.index_select(0, s_idx)
        cur_src = self.src_ring.index_select(0, s_idx)
        cur_ph = self.phase.index_select(0, s_idx)
        cur_rec = self.received.index_select(0, s_idx)
        cur_se = self.source_end.index_select(0, s_idx)
        cur_em = self.emitted.index_select(0, s_idx)
        self.mel_ring.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1), torch.zeros_like(cur_mel), cur_mel))
        self.src_ring.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1), torch.zeros_like(cur_src), cur_src))
        self.phase.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1), torch.zeros_like(cur_ph), cur_ph))
        self.received.index_copy_(0, s_idx, torch.where(act, torch.zeros_like(cur_rec), cur_rec))
        self.source_end.index_copy_(0, s_idx, torch.where(act, torch.zeros_like(cur_se), cur_se))
        self.emitted.index_copy_(0, s_idx, torch.where(act, torch.zeros_like(cur_em), cur_em))


class CausalHiFTGenerator(nn.Module):
    """24 kHz Causal HiFT neural source-filter vocoder with Conv1d STFT/iSTFT."""

    def __init__(
        self,
        in_channels: int = 80,
        base_channels: int = 512,
        nb_harmonics: int = 8,
        sampling_rate: int = 24_000,
        nsf_alpha: float = 0.1,
        nsf_sigma: float = 0.003,
        nsf_voiced_threshold: float = 10.0,
        upsample_rates: tuple[int, ...] = (8, 5, 3),
        upsample_kernel_sizes: tuple[int, ...] = (16, 11, 7),
        n_fft: int = 16,
        hop_len: int = 4,
        resblock_kernel_sizes: tuple[int, ...] = (3, 7, 11),
        resblock_dilation_sizes: tuple[tuple[int, ...], ...] = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        source_resblock_kernel_sizes: tuple[int, ...] = (7, 7, 11),
        source_resblock_dilation_sizes: tuple[tuple[int, ...], ...] = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        lrelu_slope: float = 0.1,
        audio_limit: float = 0.99,
        conv_pre_look_right: int = 4,
        f0_predictor: CausalConvRNNF0Predictor | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.nb_harmonics = nb_harmonics
        self.sampling_rate = sampling_rate
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.lrelu_slope = lrelu_slope
        self.audio_limit = audio_limit
        self.conv_pre_look_right = conv_pre_look_right
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.upsample_rates = upsample_rates

        self.m_source = _SourceModuleHnNSF(nb_harmonics, nsf_alpha, nsf_sigma, nsf_voiced_threshold)
        self.conv_pre = _RightCausalConv1d(in_channels, base_channels, conv_pre_look_right + 1)
        self.ups = nn.ModuleList(
            [
                _CausalConv1dUpsample(base_channels // (2**i), base_channels // (2 ** (i + 1)), k, u)
                for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes, strict=True))
            ]
        )

        self.source_downs = nn.ModuleList()
        self.source_resblocks = nn.ModuleList()
        downsample_rates = [1] + list(upsample_rates[::-1][:-1])
        cum = 1
        cum_rates = []
        for r in downsample_rates:
            cum *= r
            cum_rates.append(cum)
        for i, (u, k, d) in enumerate(
            zip(cum_rates[::-1], source_resblock_kernel_sizes, source_resblock_dilation_sizes, strict=True)
        ):
            ch = base_channels // (2 ** (i + 1))
            if u == 1:
                self.source_downs.append(_LeftCausalConv1d(n_fft + 2, ch, 1))
            else:
                self.source_downs.append(_CausalConv1dDownSample(n_fft + 2, ch, u * 2, u))
            self.source_resblocks.append(_CausalResBlock(ch, k, d))

        self.resblocks = nn.ModuleList()
        ch = base_channels
        for i in range(len(upsample_rates)):
            ch = base_channels // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes, strict=True):
                self.resblocks.append(_CausalResBlock(ch, k, d))

        self.conv_post = _LeftCausalConv1d(ch, n_fft + 2, 7)
        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        self.f0_predictor = f0_predictor or CausalConvRNNF0Predictor()

        # Precompute exact 16-point periodic Hann DFT / iDFT conv1d kernels (< 1e-6 vs torch.stft/istft).
        win = torch.hann_window(n_fft, periodic=True, dtype=torch.float64)
        n = torch.arange(n_fft, dtype=torch.float64)
        k = torch.arange(n_fft // 2 + 1, dtype=torch.float64).unsqueeze(1)
        ang = 2.0 * math.pi * k * n.unsqueeze(0) / float(n_fft)
        stft_cos = (torch.cos(ang) * win.unsqueeze(0)).float().unsqueeze(1)
        stft_sin = (-torch.sin(ang) * win.unsqueeze(0)).float().unsqueeze(1)
        freq_scale = torch.tensor([1.0] + [2.0] * (n_fft // 2 - 1) + [1.0], dtype=torch.float64).view(-1, 1)
        istft_cos = ((freq_scale * torch.cos(ang) / float(n_fft)) * win.unsqueeze(0)).float().unsqueeze(1)
        istft_sin = ((-freq_scale * torch.sin(ang) / float(n_fft)) * win.unsqueeze(0)).float().unsqueeze(1)
        win_sq = (win**2).float().view(1, 1, n_fft)

        self.register_buffer("stft_cos", stft_cos, persistent=False)
        self.register_buffer("stft_sin", stft_sin, persistent=False)
        self.register_buffer("istft_cos", istft_cos, persistent=False)
        self.register_buffer("istft_sin", istft_sin, persistent=False)
        self.register_buffer("istft_win_sq", win_sq, persistent=False)

    @classmethod
    def from_vocoder_dir(cls, vocoder_dir: str | Path) -> CausalHiFTGenerator:
        vdir = Path(vocoder_dir)
        raw = yaml.load((vdir / "config.yaml").read_text(), Loader=_HiftSafeLoader)
        sample_rate = int(raw["sample_rate"])
        hc = raw["hift"]
        fc = hc["f0_predictor"]
        f0 = CausalConvRNNF0Predictor(
            num_class=int(fc["num_class"]),
            in_channels=int(fc["in_channels"]),
            cond_channels=int(fc["cond_channels"]),
        )
        sr_val = sample_rate if hc["sampling_rate"] == "__ref__:<sample_rate>" else int(hc["sampling_rate"])
        istft_p = hc["istft_params"]
        model = cls(
            in_channels=int(hc["in_channels"]),
            base_channels=int(hc["base_channels"]),
            nb_harmonics=int(hc["nb_harmonics"]),
            sampling_rate=sr_val,
            nsf_alpha=float(hc["nsf_alpha"]),
            nsf_sigma=float(hc["nsf_sigma"]),
            nsf_voiced_threshold=float(hc["nsf_voiced_threshold"]),
            upsample_rates=tuple(int(x) for x in hc["upsample_rates"]),
            upsample_kernel_sizes=tuple(int(x) for x in hc["upsample_kernel_sizes"]),
            n_fft=int(istft_p["n_fft"]),
            hop_len=int(istft_p["hop_len"]),
            resblock_kernel_sizes=tuple(int(x) for x in hc["resblock_kernel_sizes"]),
            resblock_dilation_sizes=tuple(tuple(int(d) for d in row) for row in hc["resblock_dilation_sizes"]),
            source_resblock_kernel_sizes=tuple(int(x) for x in hc["source_resblock_kernel_sizes"]),
            source_resblock_dilation_sizes=tuple(
                tuple(int(d) for d in row) for row in hc["source_resblock_dilation_sizes"]
            ),
            lrelu_slope=float(hc["lrelu_slope"]),
            audio_limit=float(hc["audio_limit"]),
            conv_pre_look_right=int(hc["conv_pre_look_right"]),
            f0_predictor=f0,
        )
        raw_sd = torch.load(vdir / "hift.pt", map_location="cpu", weights_only=True)
        sd = _fold_weight_norm_state_dict(raw_sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        non_buffers = {"m_source.noise_table", "stft_cos", "stft_sin", "istft_cos", "istft_sin", "istft_win_sq"}
        missing = [m for m in missing if m not in non_buffers]
        if missing or unexpected:
            raise ValueError(f"hift.pt weight mismatch: missing={missing}, unexpected={unexpected}")
        model.float()
        model.f0_predictor.double()
        return model

    def _stft_conv(self, s: Tensor) -> Tensor:
        pad = self.n_fft // 2
        s_pad = F.pad(s, (pad, pad), mode="reflect")
        real = F.conv1d(s_pad, self.stft_cos, stride=self.hop_len)
        imag = F.conv1d(s_pad, self.stft_sin, stride=self.hop_len)
        return torch.cat([real, imag], dim=1)

    def _istft_conv(self, magnitude: Tensor, phase: Tensor) -> Tensor:
        mag = torch.clamp(magnitude, max=100.0)
        real = mag * torch.cos(phase)
        imag = mag * torch.sin(phase)
        pad = self.n_fft // 2
        raw = F.conv_transpose1d(real, self.istft_cos, stride=self.hop_len, padding=pad) + F.conv_transpose1d(
            imag, self.istft_sin, stride=self.hop_len, padding=pad
        )
        ones = torch.ones((1, 1, real.shape[-1]), device=real.device, dtype=real.dtype)
        env = F.conv_transpose1d(ones, self.istft_win_sq, stride=self.hop_len, padding=pad)
        return raw / env.clamp_min(1e-11)

    def stream_step_static(
        self,
        new_mel_24: Tensor,
        n_new_mels: Tensor,
        is_final: Tensor,
        state: VocoderStreamState,
        *,
        req_slot: Tensor | None = None,
        active: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Consume up to 24 fresh mel frames for `req_slot` and emit `[1, 1, 15360]` PCM + `out_samples` (`[1]` int64)."""
        device = new_mel_24.device
        s_idx = torch.zeros((1,), device=device, dtype=torch.int64) if req_slot is None else req_slot.view(1).long()
        act = torch.ones((1,), device=device, dtype=torch.bool) if active is None else active.view(1).bool()

        cur_mel_ring = state.mel_ring.index_select(0, s_idx)
        cur_src_ring = state.src_ring.index_select(0, s_idx)
        cur_phase = state.phase.index_select(0, s_idx)
        cur_received = state.received.index_select(0, s_idx)
        cur_source_end = state.source_end.index_select(0, s_idx)
        cur_emitted = state.emitted.index_select(0, s_idx)

        n_new = n_new_mels.long().clamp(0, MAX_NEW_MELS)
        final_flag = is_final > 0

        # 1. Shift `n_new` valid mel frames into right-aligned `mel_ring` [1, C, 72]
        idx_new = torch.arange(MAX_NEW_MELS, device=device).view(1, 1, MAX_NEW_MELS)
        clean_new = torch.where(
            idx_new < n_new.view(1, 1, 1),
            new_mel_24.float(),
            torch.zeros_like(new_mel_24, dtype=torch.float32),
        )
        comb_mel = torch.cat([cur_mel_ring, clean_new], dim=2)
        gather_mel = (
            torch.arange(MEL_RING_FRAMES, device=device).view(1, 1, MEL_RING_FRAMES) + n_new.view(1, 1, 1)
        ).expand(1, self.in_channels, MEL_RING_FRAMES)
        next_mel_ring = comb_mel.gather(2, gather_mel)
        next_received = cur_received + n_new
        mel_ext = F.pad(next_mel_ring, (0, 16))  # [1, C, 88]; indices >= 72 are 0.0

        # 2. Float64 F0 + harmonic excitation on static 39 -> 28 window starting at `start_f0`
        f0_hold = torch.where(final_flag, torch.zeros_like(next_received), torch.full_like(next_received, 3))
        avail_src = (next_received - f0_hold).clamp(min=0)
        n_src = (avail_src - cur_source_end).clamp(min=0, max=MAX_SRC_MELS)

        start_f0 = (cur_source_end - 8).clamp(min=0)
        g_f0 = start_f0 + torch.arange(8 + MAX_SRC_MELS + 3, device=device)  # [39]
        idx_f0 = (MEL_RING_FRAMES + g_f0 - next_received).clamp(0, MEL_RING_FRAMES + 15)
        f0_in = mel_ext.index_select(2, idx_f0).double()
        f0_all = self.f0_predictor.forward_window(f0_in).float()  # [1, 36]
        f0_off = (cur_source_end - start_f0) + torch.arange(MAX_SRC_MELS, device=device)
        f0_28 = f0_all.index_select(1, f0_off)  # [1, 28]

        harmonics = torch.arange(1, self.nb_harmonics + 2, device=device, dtype=torch.float32)
        inc = (f0_28[:, :, None] * harmonics / float(self.sampling_rate)).remainder(1.0)
        src_mask = torch.arange(MAX_SRC_MELS, device=device).view(1, MAX_SRC_MELS, 1) < n_src.view(1, 1, 1)
        inc_masked = torch.where(src_mask, inc, torch.zeros_like(inc))
        cycles = inc_masked.double().cumsum(dim=1) * HOP_SAMPLES + cur_phase
        next_phase = cycles[:, -1:].remainder(1.0)

        sine = (cycles.remainder(1.0) * (2.0 * math.pi)).sin().float().repeat_interleave(HOP_SAMPLES, dim=1)
        voiced = (f0_28[:, :, None] > self.m_source.voiced_threshold).float().repeat_interleave(HOP_SAMPLES, dim=1)
        noise_amp = voiced * self.m_source.noise_std + (1.0 - voiced) * (self.m_source.sine_amp / 3.0)
        pos = (cur_source_end * HOP_SAMPLES + torch.arange(MAX_SRC_MELS * HOP_SAMPLES, device=device)).remainder(
            self.m_source.noise_table.shape[1]
        )
        noise = self.m_source.noise_table.index_select(1, pos)
        excit = sine * self.m_source.sine_amp * voiced + noise_amp * noise
        new_src = self.m_source.l_tanh(self.m_source.l_linear(excit)).transpose(1, 2)  # [1, 1, 28*480]

        src_sample_mask = torch.arange(MAX_SRC_MELS * HOP_SAMPLES, device=device).view(1, 1, -1) < (
            n_src * HOP_SAMPLES
        ).view(1, 1, 1)
        clean_src = torch.where(src_sample_mask, new_src, torch.zeros_like(new_src))
        comb_src = torch.cat([cur_src_ring, clean_src], dim=2)
        gather_src = (torch.arange(SRC_RING_FRAMES * HOP_SAMPLES, device=device) + n_src * HOP_SAMPLES).view(1, 1, -1)
        next_src_ring = comb_src.gather(2, gather_src)
        next_source_end = cur_source_end + n_src

        # 3. Static 68-frame HiFT decode starting at `start_dec = max(0, emitted - 31)`
        dec_hold = torch.where(final_flag, torch.zeros_like(next_source_end), torch.full_like(next_source_end, 5))
        avail_out = (next_source_end - dec_hold).clamp(min=0)
        n_out = (avail_out - cur_emitted).clamp(min=0, max=MAX_OUT_MELS)

        start_dec = (cur_emitted - 31).clamp(min=0)
        g_dec = start_dec + torch.arange(68, device=device)
        idx_dec_mel = (MEL_RING_FRAMES + g_dec - next_received).clamp(0, MEL_RING_FRAMES + 15)
        dec_mel = mel_ext.index_select(2, idx_dec_mel)  # [1, C, 68]

        src_ext = F.pad(next_src_ring, (0, 36 * HOP_SAMPLES))
        g_src_samples = (start_dec * HOP_SAMPLES) + torch.arange(64 * HOP_SAMPLES, device=device)
        idx_dec_src = (SRC_RING_FRAMES * HOP_SAMPLES + g_src_samples - next_source_end * HOP_SAMPLES).clamp(
            0, (SRC_RING_FRAMES + 36) * HOP_SAMPLES - 1
        )
        dec_src = src_ext.index_select(2, idx_dec_src)  # [1, 1, 64*480]

        s_stft = self._stft_conv(dec_src)
        x = self.conv_pre.forward_unpadded(dec_mel)  # [1, 512, 64]
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, self.lrelu_slope)
            x = self.ups[i](x)
            if i == self.num_upsamples - 1:
                x = self.reflection_pad(x)
            si = self.source_resblocks[i](self.source_downs[i](s_stft))
            x = x + si
            xs = self.resblocks[i * self.num_kernels](x)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs / float(self.num_kernels)
        x = self.conv_post(F.leaky_relu(x))
        half_bins = self.n_fft // 2 + 1
        mag = torch.exp(x[:, :half_bins, :])
        ph = torch.sin(x[:, half_bins:, :])
        wav_64 = torch.clamp(self._istft_conv(mag, ph), -self.audio_limit, self.audio_limit)  # [1, 1, 64*480]

        out_off = ((cur_emitted - start_dec) * HOP_SAMPLES) + torch.arange(MAX_OUT_SAMPLES, device=device)
        wav_32 = wav_64.index_select(2, out_off.clamp(max=64 * HOP_SAMPLES - 1))
        out_samples = n_out * HOP_SAMPLES
        valid_out_mask = torch.arange(MAX_OUT_SAMPLES, device=device).view(1, 1, MAX_OUT_SAMPLES) < out_samples.view(
            1, 1, 1
        )
        wav_32 = torch.where(valid_out_mask, wav_32, torch.zeros_like(wav_32))
        next_emitted = cur_emitted + n_out

        state.mel_ring.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1), next_mel_ring, cur_mel_ring))
        state.src_ring.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1), next_src_ring, cur_src_ring))
        state.phase.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1), next_phase, cur_phase))
        state.received.index_copy_(0, s_idx, torch.where(act, next_received, cur_received))
        state.source_end.index_copy_(0, s_idx, torch.where(act, next_source_end, cur_source_end))
        state.emitted.index_copy_(0, s_idx, torch.where(act, next_emitted, cur_emitted))

        out_wav = torch.where(act.view(1, 1, 1), wav_32, torch.zeros_like(wav_32))
        out_cnt = torch.where(act, out_samples, torch.zeros_like(out_samples))
        return out_wav, out_cnt
