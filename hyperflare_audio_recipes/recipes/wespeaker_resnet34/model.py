# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe PyTorch implementation of WeSpeaker VoxCeleb ResNet34-LM.

Implements zero-cuFFT matrix-DFT Kaldi 80-mel filterbank extraction, masked
utterance Cepstral Mean Normalization (CMN), FP64-folded BatchNorm2d ResNet34
with per-stage valid-length masking (`cudnn=False`), masked unbiased temporal
statistics pooling (`TSTP`), and optional `b12x` hardware blockscaled `MXFP8`
quantization on `seg_1` (`[256, 5120]`) and lowered `3x3` convolutions in
`layer3` and `layer4`.
"""

from __future__ import annotations

import io
import math
import pickle
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .config import WeSpeakerResNet34Config


def _load_torch_zip_state_dict(ckpt_path: Path) -> dict[str, torch.Tensor]:
    """Read `state_dict` from a PyTorch Lightning ZIP archive without importing `pyannote`."""
    with zipfile.ZipFile(ckpt_path, "r") as zf:
        names = zf.namelist()
        pkl_name = next((n for n in names if n.endswith("/data.pkl")), None)
        if pkl_name is None:
            raise ValueError(f"PyTorch ZIP archive {ckpt_path} is missing data.pkl")
        prefix = pkl_name[: -len("data.pkl")]
        storages: dict[str, Any] = {}

        def persistent_load(saved_id: Any) -> Any:
            if not isinstance(saved_id, tuple) or saved_id[0] != "storage":
                raise ValueError(f"Unsupported persistent_load entry in {ckpt_path}: {saved_id!r}")
            storage_type, key, _location, numel = saved_id[1], saved_id[2], saved_id[3], saved_id[4]
            if key not in storages:
                dtype = storage_type.dtype
                raw_bytes = bytearray(zf.read(f"{prefix}data/{key}"))
                tensor = torch.frombuffer(raw_bytes, dtype=dtype, count=int(numel)).clone()
                storages[key] = torch.storage.TypedStorage(
                    wrap_storage=tensor.untyped_storage(),
                    dtype=dtype,
                    _internal=True,
                )
            return storages[key]

        class _IgnoredMetadataObject:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __setstate__(self, state: Any) -> None:
                pass

        class _StateDictZipUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                if module.startswith(
                    ("pyannote", "pytorch_lightning", "lightning", "torchmetrics", "omegaconf")
                ):
                    return _IgnoredMetadataObject
                return super().find_class(module, name)

        unpickler = _StateDictZipUnpickler(io.BytesIO(zf.read(pkl_name)))
        unpickler.persistent_load = persistent_load
        payload = unpickler.load()

    sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    if not isinstance(sd, dict):
        raise TypeError(f"Expected dict state_dict in {ckpt_path}, got {type(sd)!r}")
    return {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)}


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


def _kaldi_mel_scale(freq: torch.Tensor) -> torch.Tensor:
    return 1127.0 * torch.log(1.0 + freq / 700.0)


def build_kaldi_mel_filterbank(
    num_bins: int = 80,
    window_length_padded: int = 512,
    sample_freq: float = 16_000.0,
    low_freq: float = 20.0,
    high_freq: float = 0.0,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build `[num_bins, window_length_padded // 2 + 1]` FP32 Kaldi HTK mel filterbank without torchaudio."""
    num_fft_bins = window_length_padded // 2
    nyquist = 0.5 * sample_freq
    hi = high_freq if high_freq > 0.0 else nyquist + high_freq
    fft_bin_width = sample_freq / float(window_length_padded)
    mel_low = _kaldi_mel_scale(torch.tensor(low_freq, dtype=torch.float64))
    mel_high = _kaldi_mel_scale(torch.tensor(hi, dtype=torch.float64))
    mel_freq_delta = (mel_high - mel_low) / float(num_bins + 1)

    bins = torch.arange(num_bins, dtype=torch.float64).unsqueeze(1)
    left_mel = mel_low + bins * mel_freq_delta
    center_mel = mel_low + (bins + 1.0) * mel_freq_delta
    right_mel = mel_low + (bins + 2.0) * mel_freq_delta

    fft_freqs = fft_bin_width * torch.arange(num_fft_bins, dtype=torch.float64).unsqueeze(0)
    mel = _kaldi_mel_scale(fft_freqs)
    up_slope = (mel - left_mel) / (center_mel - left_mel)
    down_slope = (right_mel - mel) / (right_mel - center_mel)
    bins_mat = torch.maximum(torch.zeros_like(up_slope), torch.minimum(up_slope, down_slope)).to(torch.float32)
    # Pad Nyquist bin (weight 0.0 in Kaldi get_mel_banks) to width 257.
    padded = F.pad(bins_mat, (0, 1))
    return padded.to(device=device).contiguous()


def build_kaldi_hamming_dft_basis(
    frame_length: int = 400,
    n_fft: int = 512,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build `[frame_length, 2 * (n_fft // 2 + 1)]` FP32 Hamming-windowed real/imag DFT matrix."""
    n_freqs = n_fft // 2 + 1
    n = torch.arange(frame_length, device=device, dtype=torch.float64)
    hamming = (0.54 - 0.46 * torch.cos(2.0 * math.pi * n / float(frame_length - 1))).to(torch.float32)
    k = torch.arange(n_freqs, device=device, dtype=torch.float64).unsqueeze(0)
    angles = (-2.0 * math.pi / float(n_fft)) * (n.unsqueeze(1) * k)
    cos_b = angles.cos().to(torch.float32) * hamming.unsqueeze(1)
    sin_b = angles.sin().to(torch.float32) * hamming.unsqueeze(1)
    return torch.cat([cos_b, sin_b], dim=1).contiguous()


def fold_conv_bn_fp64(
    conv_w: torch.Tensor,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    bn_mean: torch.Tensor,
    bn_var: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold `BatchNorm2d` parameters into preceding bias-free `Conv2d` weights in FP64."""
    w64 = conv_w.to(torch.float64)
    scale = bn_w.to(torch.float64) / torch.sqrt(bn_var.to(torch.float64) + eps)
    view_shape = [-1] + [1] * (w64.ndim - 1)
    fused_w = (w64 * scale.view(*view_shape)).to(torch.float32).contiguous()
    fused_b = (bn_b.to(torch.float64) - bn_mean.to(torch.float64) * scale).to(torch.float32).contiguous()
    return fused_w, fused_b


class WeSpeakerMxfp8Linear(nn.Module):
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
    ) -> tuple[WeSpeakerMxfp8Linear, int]:
        """Quantize a 2D BF16 CUDA projection online into MXFP8 weight and scale buffers."""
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


class FoldedConv2d(nn.Module):
    """CUDA-graph-safe `cudnn=False` Conv2d or lowered `b12x` MXFP8 3x3 Conv2d."""

    def __init__(
        self,
        weight: nn.Parameter | None,
        bias: nn.Parameter,
        *,
        stride: int = 1,
        padding: int = 1,
        kernel_size: int = 3,
        out_channels: int,
        mxfp8_proj: WeSpeakerMxfp8Linear | None = None,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size
        self.out_channels = out_channels
        self.mxfp8_proj = mxfp8_proj
        if weight is not None:
            self.weight = weight
        else:
            self.register_parameter("weight", None)
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mxfp8_proj is not None:
            bsz, _, h, w = x.shape
            out_h = (h + 2 * self.padding - self.kernel_size) // self.stride + 1
            out_w = (w + 2 * self.padding - self.kernel_size) // self.stride + 1
            patches = F.unfold(
                x,
                kernel_size=self.kernel_size,
                padding=self.padding,
                stride=self.stride,
            ).transpose(1, 2).contiguous()  # [B, out_h * out_w, C_in * K * K]
            proj = self.mxfp8_proj(patches)  # [B, out_h * out_w, C_out]
            return proj.transpose(1, 2).reshape(bsz, self.out_channels, out_h, out_w).contiguous()
        assert self.weight is not None
        with torch.backends.cudnn.flags(enabled=False):
            return F.conv2d(x, self.weight, self.bias, stride=self.stride, padding=self.padding)


def _mask_time_2d(x: torch.Tensor, valid_lengths: torch.Tensor) -> torch.Tensor:
    t_idx = torch.arange(x.shape[-1], device=x.device, dtype=torch.int64).unsqueeze(0)
    mask = (t_idx < valid_lengths.unsqueeze(1)).view(-1, 1, 1, x.shape[-1])
    return torch.where(mask, x, torch.zeros_like(x))


class FoldedBasicBlock(nn.Module):
    """BN-folded ResNet34 BasicBlock with per-step valid-frame masking."""

    def __init__(
        self,
        conv1: FoldedConv2d,
        conv2: FoldedConv2d,
        shortcut: FoldedConv2d | None,
        stride: int,
    ) -> None:
        super().__init__()
        self.conv1 = conv1
        self.conv2 = conv2
        self.shortcut = shortcut
        self.stride = stride

    def forward(self, x: torch.Tensor, cur_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        next_len = (cur_len + self.stride - 1) // self.stride
        h = _mask_time_2d(F.relu(self.conv1(x)), next_len)
        h = self.conv2(h)
        sc = self.shortcut(x) if self.shortcut is not None else x
        out = _mask_time_2d(F.relu(h + sc), next_len)
        return out, next_len


class WeSpeakerResNet34Module(nn.Module):
    """End-to-end CUDA-graph-safe Kaldi 80-mel + ResNet34 + TSTP speaker embedding module."""

    def __init__(
        self,
        config: WeSpeakerResNet34Config,
        *,
        dft_basis: torch.Tensor,
        mel_fb: torch.Tensor,
        conv1: FoldedConv2d,
        blocks: list[FoldedBasicBlock],
        seg_1: nn.Module,
    ) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("dft_basis", dft_basis)
        self.register_buffer("mel_fb", mel_fb)
        self.conv1 = conv1
        self.blocks = nn.ModuleList(blocks)
        self.seg_1 = seg_1

    def forward_pcm_scaled(self, pcm_scaled: torch.Tensor, sample_lengths: torch.Tensor) -> torch.Tensor:
        """Compute `[B, 256]` FP32 speaker embeddings from `[-32768, 32767]` float32 waveforms."""
        frame_len = self.config.frame_length_samples
        frame_shift = self.config.frame_shift_samples
        n_freqs = self.config.n_fft // 2 + 1

        # 1. Kaldi fbank extraction (snip_edges=True, remove_dc_offset=True, preemphasis=0.97, Hamming).
        frames = pcm_scaled.unfold(-1, frame_len, frame_shift)  # [B, T_max, 400]
        t_max = frames.shape[1]
        t_valid = ((sample_lengths - frame_len).clamp(min=0) // frame_shift + 1).clamp(min=2, max=t_max)

        frames = frames - frames.mean(dim=-1, keepdim=True)
        pre = self.config.preemphasis
        frames = torch.cat(
            [frames[..., :1] * (1.0 - pre), frames[..., 1:] - pre * frames[..., :-1]],
            dim=-1,
        )
        spec = torch.matmul(frames, self.dft_basis)  # [B, T_max, 514]
        power = spec[..., :n_freqs].pow(2) + spec[..., n_freqs:].pow(2)
        fbank = torch.log(torch.clamp(torch.matmul(power, self.mel_fb.T), min=1.1920928955078125e-07))

        # 2. Masked utterance-level CMN (`features - mean(valid_frames)`).
        t_mask = torch.arange(t_max, device=pcm_scaled.device, dtype=torch.int64).unsqueeze(0) < t_valid.unsqueeze(1)
        fbank = torch.where(t_mask.unsqueeze(-1), fbank, torch.zeros_like(fbank))
        mean = fbank.sum(dim=1, keepdim=True) / t_valid.to(torch.float32).view(-1, 1, 1)
        fbank = torch.where(t_mask.unsqueeze(-1), fbank - mean, torch.zeros_like(fbank))

        # 3. BN-folded ResNet34 backbone in BF16.
        x = fbank.permute(0, 2, 1).unsqueeze(1).to(torch.bfloat16).contiguous()  # [B, 1, 80, T_max]
        cur_len = t_valid
        x = _mask_time_2d(F.relu(self.conv1(x)), cur_len)
        for blk in self.blocks:
            x, cur_len = blk(x, cur_len)

        # 4. Masked unbiased temporal statistics pooling (`TSTP`, `correction=1`) in FP32.
        xf = x.to(torch.float32).reshape(x.shape[0], -1, x.shape[-1])  # [B, 2560, T4]
        m4 = (
            torch.arange(xf.shape[-1], device=xf.device, dtype=torch.int64).unsqueeze(0)
            < cur_len.unsqueeze(1)
        ).unsqueeze(1)
        denom = cur_len.to(torch.float32).clamp(min=2.0).unsqueeze(-1)  # [B, 1]
        mu = torch.where(m4, xf, torch.zeros_like(xf)).sum(dim=-1) / denom  # [B, 2560]
        var = torch.where(m4, (xf - mu.unsqueeze(-1)).pow(2), torch.zeros_like(xf)).sum(dim=-1) / (denom - 1.0)
        sigma = torch.sqrt(var.clamp(min=1e-12))
        stats = torch.cat([mu, sigma], dim=-1)  # [B, 5120]

        # 5. Linear projection `seg_1` (`5120 -> 256`) returning FP32 `[B, 256]`.
        if isinstance(self.seg_1, WeSpeakerMxfp8Linear):
            return self.seg_1(stats.to(torch.bfloat16)).to(torch.float32)
        return self.seg_1(stats).to(torch.float32)


def _make_folded_conv(
    sd: dict[str, torch.Tensor],
    conv_key: str,
    bn_prefix: str,
    *,
    stride: int,
    padding: int,
    device: torch.device,
    quantize_mxfp8: bool,
    allocate: Callable[..., torch.Tensor] | None,
) -> FoldedConv2d:
    w_f32, b_f32 = fold_conv_bn_fp64(
        sd[conv_key],
        sd[f"{bn_prefix}.weight"],
        sd[f"{bn_prefix}.bias"],
        sd[f"{bn_prefix}.running_mean"],
        sd[f"{bn_prefix}.running_var"],
    )
    out_ch, in_ch, kh, kw = w_f32.shape
    assert kh == kw
    in_feat = in_ch * kh * kw
    if quantize_mxfp8 and kh == 3 and in_feat >= 1152:
        w_2d = w_f32.reshape(out_ch, in_feat).to(device=device, dtype=torch.bfloat16).contiguous()
        b_bf16 = nn.Parameter(
            _materialize_tensor(b_f32, device=device, dtype=torch.bfloat16, allocate=allocate),
            requires_grad=False,
        )
        mx_proj, _ = WeSpeakerMxfp8Linear.from_bf16_weight(w_2d, b_bf16, allocate=allocate)
        return FoldedConv2d(
            None,
            b_bf16,
            stride=stride,
            padding=padding,
            kernel_size=kh,
            out_channels=out_ch,
            mxfp8_proj=mx_proj,
        )
    w_param = nn.Parameter(
        _materialize_tensor(w_f32, device=device, dtype=torch.bfloat16, allocate=allocate),
        requires_grad=False,
    )
    b_param = nn.Parameter(
        _materialize_tensor(b_f32, device=device, dtype=torch.bfloat16, allocate=allocate),
        requires_grad=False,
    )
    return FoldedConv2d(
        w_param,
        b_param,
        stride=stride,
        padding=padding,
        kernel_size=kh,
        out_channels=out_ch,
    )


def load_wespeaker_from_checkpoint(
    snapshot: str | Path,
    config: WeSpeakerResNet34Config,
    *,
    device: torch.device,
    quantization: str = "bf16",
    allocate: Callable[..., torch.Tensor] | None = None,
) -> WeSpeakerResNet34Module:
    """Load `pytorch_model.bin`, fold BatchNorm2d layers in FP64, and materialize on `device`."""
    snap = Path(snapshot)
    ckpt_path = snap / "pytorch_model.bin"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"WeSpeaker checkpoint missing pytorch_model.bin at {ckpt_path}")
    sd = _load_torch_zip_state_dict(ckpt_path)
    use_mxfp8 = quantization == "mxfp8"

    dft_basis = _materialize_tensor(
        build_kaldi_hamming_dft_basis(
            config.frame_length_samples,
            config.n_fft,
            device=torch.device("cpu"),
        ),
        device=device,
        dtype=torch.float32,
        allocate=allocate,
    )
    mel_fb = _materialize_tensor(
        build_kaldi_mel_filterbank(
            config.num_mel_bins,
            config.n_fft,
            float(config.sample_rate),
            device=torch.device("cpu"),
        ),
        device=device,
        dtype=torch.float32,
        allocate=allocate,
    )

    conv1 = _make_folded_conv(
        sd,
        "resnet.conv1.weight",
        "resnet.bn1",
        stride=1,
        padding=1,
        device=device,
        quantize_mxfp8=False,
        allocate=allocate,
    )
    blocks: list[FoldedBasicBlock] = []
    for layer_idx, n_blocks in enumerate(config.block_counts, start=1):
        for blk_idx in range(n_blocks):
            pfx = f"resnet.layer{layer_idx}.{blk_idx}"
            stride = 2 if (layer_idx > 1 and blk_idx == 0) else 1
            c1 = _make_folded_conv(
                sd,
                f"{pfx}.conv1.weight",
                f"{pfx}.bn1",
                stride=stride,
                padding=1,
                device=device,
                quantize_mxfp8=use_mxfp8,
                allocate=allocate,
            )
            c2 = _make_folded_conv(
                sd,
                f"{pfx}.conv2.weight",
                f"{pfx}.bn2",
                stride=1,
                padding=1,
                device=device,
                quantize_mxfp8=use_mxfp8,
                allocate=allocate,
            )
            shortcut: FoldedConv2d | None = None
            if f"{pfx}.shortcut.0.weight" in sd:
                shortcut = _make_folded_conv(
                    sd,
                    f"{pfx}.shortcut.0.weight",
                    f"{pfx}.shortcut.1",
                    stride=stride,
                    padding=0,
                    device=device,
                    quantize_mxfp8=False,
                    allocate=allocate,
                )
            blocks.append(FoldedBasicBlock(c1, c2, shortcut, stride))

    seg_w = sd["resnet.seg_1.weight"]
    seg_b = sd["resnet.seg_1.bias"]
    seg_1: nn.Module
    if use_mxfp8:
        seg_w_bf16 = seg_w.to(device=device, dtype=torch.bfloat16).contiguous()
        seg_b_bf16 = nn.Parameter(
            _materialize_tensor(seg_b, device=device, dtype=torch.bfloat16, allocate=allocate),
            requires_grad=False,
        )
        seg_1, _ = WeSpeakerMxfp8Linear.from_bf16_weight(seg_w_bf16, seg_b_bf16, allocate=allocate)
    else:
        lin = nn.Linear(seg_w.shape[1], seg_w.shape[0], bias=True, device="meta", dtype=torch.float32)
        lin.weight = nn.Parameter(
            _materialize_tensor(seg_w, device=device, dtype=torch.float32, allocate=allocate),
            requires_grad=False,
        )
        lin.bias = nn.Parameter(
            _materialize_tensor(seg_b, device=device, dtype=torch.float32, allocate=allocate),
            requires_grad=False,
        )
        seg_1 = lin

    return WeSpeakerResNet34Module(
        config,
        dft_basis=dft_basis,
        mel_fb=mel_fb,
        conv1=conv1,
        blocks=blocks,
        seg_1=seg_1,
    ).eval()


def warm_wespeaker_mxfp8_capacities(model: WeSpeakerResNet34Module, *, device: torch.device) -> None:
    """Warm `b12x` MXFP8 blockscaled GEMM workspaces across representative shapes prior to graph capture."""
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, WeSpeakerMxfp8Linear):
                for m_rows in (1, 16, 128, 1024, 4096):
                    dummy = torch.zeros((m_rows, mod.in_features), device=device, dtype=torch.bfloat16)
                    _ = mod(dummy)
    torch.cuda.synchronize(device)
