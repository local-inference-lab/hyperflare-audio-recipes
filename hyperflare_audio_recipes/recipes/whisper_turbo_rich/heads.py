# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe AudioSet 527-class TL-TR-512, 7-class SER/VAD, and signal prosody heads for Rich Whisper.

All auxiliary inference executes inside the captured `AUDIO_ENCODE` CUDA graph
with static shapes and zero host-device synchronization, writing `META_STEPS`
(`16`) structured `special: true` metadata token IDs into per-slot device state
before zero-KV-pollution transcript decoding.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..whisper_turbo.recipe import WHISPER_MAX_SAMPLES
from .ontology import AUDIOSET_527_LABELS, SER_7_LABELS, SER_7_VAD_ANCHORS

BASE_WHISPER_VOCAB_SIZE = 51_866
META_STEPS = 16
META_NOOP_TOKEN_ID = BASE_WHISPER_VOCAB_SIZE  # 51866: <|meta_noop|>

EMOTION_CONF_BINS: tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.93, 0.98)
VAD_GRID_BINS: tuple[float, ...] = (0.15, 0.28, 0.40, 0.52, 0.65, 0.78, 0.90)
LOUDNESS_MEAN_BINS: tuple[float, ...] = tuple(float(v) for v in range(-50, 2, 2))  # 26 bins: -50..0 dBFS
LOUDNESS_RANGE_BINS: tuple[float, ...] = tuple(float(v) for v in range(0, 42, 2))  # 21 bins: 0..40 dB
PITCH_MEDIAN_BINS: tuple[float, ...] = (0.0,) + tuple(float(v) for v in range(60, 370, 10))  # 32 bins
PITCH_IQR_BINS: tuple[float, ...] = tuple(float(v) for v in range(0, 160, 10))  # 16 bins
VOICED_RATIO_BINS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(21))  # 21 bins: 0.00..1.00

AUDIOSET_NUM_WINDOWS = 6  # Six 5.0-second windows per 30.0-second Whisper chunk
AUDIOSET_WINDOW_SECONDS = 5.0
AUDIOSET_CONF_BINS: tuple[float, ...] = (0.35, 0.55, 0.75, 0.92)
AUDIOSET_ACTIVE_THRESHOLD = 0.28
AUDIOSET_TOPK_EVENTS = 8


@dataclass(frozen=True)
class RichTokenLayout:
    """Deterministic contiguous token ID layout for `<|...|>` structured audio metadata tokens."""

    noop_id: int
    emotion_base: int
    vad_base: int
    loudness_mean_base: int
    loudness_range_base: int
    pitch_median_base: int
    pitch_iqr_base: int
    voiced_ratio_base: int
    audioset_base: int
    raw_vocab_size: int
    padded_vocab_size: int
    added_tokens: tuple[tuple[int, str], ...]


def build_rich_token_layout() -> RichTokenLayout:
    """Enumerate all structured `special: true` metadata tokens starting at `51,866`."""
    tokens: list[tuple[int, str]] = []
    cur = BASE_WHISPER_VOCAB_SIZE

    noop_id = cur
    tokens.append((cur, "<|meta_noop|>"))
    cur += 1

    emotion_base = cur
    for label in SER_7_LABELS:
        for conf in EMOTION_CONF_BINS:
            tokens.append((cur, f"<|emotion:{label}:{conf:.2f}|>"))
            cur += 1

    vad_base = cur
    for a in VAD_GRID_BINS:
        for v in VAD_GRID_BINS:
            for d in VAD_GRID_BINS:
                tokens.append((cur, f"<|vad:{a:.2f}:{v:.2f}:{d:.2f}|>"))
                cur += 1

    loudness_mean_base = cur
    for db in LOUDNESS_MEAN_BINS:
        tokens.append((cur, f"<|prosody:loudness_dbfs_mean={db:.1f}|>"))
        cur += 1

    loudness_range_base = cur
    for db in LOUDNESS_RANGE_BINS:
        tokens.append((cur, f"<|prosody:loudness_dbfs_range={db:.1f}|>"))
        cur += 1

    pitch_median_base = cur
    for hz in PITCH_MEDIAN_BINS:
        tokens.append((cur, f"<|prosody:pitch_hz_median={hz:.1f}|>"))
        cur += 1

    pitch_iqr_base = cur
    for hz in PITCH_IQR_BINS:
        tokens.append((cur, f"<|prosody:pitch_hz_iqr={hz:.1f}|>"))
        cur += 1

    voiced_ratio_base = cur
    for vr in VOICED_RATIO_BINS:
        tokens.append((cur, f"<|prosody:voiced_ratio={vr:.2f}|>"))
        cur += 1

    audioset_base = cur
    for win_idx in range(AUDIOSET_NUM_WINDOWS):
        w_start = win_idx * AUDIOSET_WINDOW_SECONDS
        w_end = (win_idx + 1) * AUDIOSET_WINDOW_SECONDS
        for cls_idx, raw_label in enumerate(AUDIOSET_527_LABELS):
            safe_label = raw_label.replace(":", " -")
            for conf in AUDIOSET_CONF_BINS:
                tokens.append((cur, f"<|event:{cls_idx}::{safe_label}:{conf:.2f}:{w_start:.1f}:{w_end:.1f}|>"))
                cur += 1

    raw_vocab = cur
    padded_vocab = ((raw_vocab + 127) // 128) * 128
    while cur < padded_vocab:
        tokens.append((cur, f"<|meta_pad_{cur - raw_vocab}|>"))
        cur += 1

    return RichTokenLayout(
        noop_id=noop_id,
        emotion_base=emotion_base,
        vad_base=vad_base,
        loudness_mean_base=loudness_mean_base,
        loudness_range_base=loudness_range_base,
        pitch_median_base=pitch_median_base,
        pitch_iqr_base=pitch_iqr_base,
        voiced_ratio_base=voiced_ratio_base,
        audioset_base=audioset_base,
        raw_vocab_size=raw_vocab,
        padded_vocab_size=padded_vocab,
        added_tokens=tuple(tokens),
    )


RICH_TOKEN_LAYOUT = build_rich_token_layout()
RICH_VOCAB_SIZE = RICH_TOKEN_LAYOUT.padded_vocab_size


def build_extended_whisper_tokenizer_json(snapshot: str | Path) -> str:
    """Append `RICH_TOKEN_LAYOUT` `special: true` tokens to the full Whisper `tokenizer.json` (including Whisper control/timestamp tokens)."""
    snap = Path(snapshot)
    tok_obj: dict[str, Any] | None = None
    if (snap / "tokenizer_config.json").is_file() or ((snap / "vocab.json").is_file() and (snap / "merges.txt").is_file()):
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, use_fast=True)
            tok_obj = json.loads(tok.backend_tokenizer.to_str())
        except Exception:
            tok_obj = None
    if tok_obj is None:
        tok_obj = json.loads((snap / "tokenizer.json").read_text(encoding="utf-8"))

    added_list = tok_obj.setdefault("added_tokens", [])
    for tid, content in RICH_TOKEN_LAYOUT.added_tokens:
        added_list.append(
            {
                "id": tid,
                "content": content,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
    return json.dumps(tok_obj, ensure_ascii=False)


class _TransformerBlock512(nn.Module):
    """Single pre-norm Transformer block (`d=512`, `8` heads, `2048` GELU FFN) for `TL-TR-512`."""

    def __init__(self, dim: int = 512, heads: int = 8, ffn_dim: int = 2048) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seqlen, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2).contiguous()
        k = qkv[:, :, 1].transpose(1, 2).contiguous()
        v = qkv[:, :, 2].transpose(1, 2).contiguous()
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, self.dim)
        x = x + self.proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class WhisperATTimeLayerHead(nn.Module):
    """Whisper-AT (`BSD-2-Clause`) `TL-TR-512` time-layer Transformer head over 32 encoder layers (`527` classes)."""

    def __init__(self, num_layers: int = 32, d_model: int = 1280, hidden_dim: int = 512, num_classes: int = 527) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.num_windows = AUDIOSET_NUM_WINDOWS
        self.frames_per_window = 1500 // AUDIOSET_NUM_WINDOWS  # 250 frames = 5.0 s
        self.layer_proj = nn.Linear(d_model, hidden_dim, bias=True)
        self.layer_pos = nn.Parameter(torch.zeros(1, num_layers, hidden_dim))
        self.layer_tr = _TransformerBlock512(dim=hidden_dim, heads=8, ffn_dim=4 * hidden_dim)
        self.layer_attn = nn.Linear(hidden_dim, 1, bias=True)
        self.time_pos = nn.Parameter(torch.zeros(1, AUDIOSET_NUM_WINDOWS, hidden_dim))
        self.time_tr = _TransformerBlock512(dim=hidden_dim, heads=8, ffn_dim=4 * hidden_dim)
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes, bias=True)

    def forward_logits(self, layer_pooled_windows: torch.Tensor) -> torch.Tensor:
        """Map `[B, 32, 6, 1280]` pooled layer-window states to `[B, 6, 527]` AudioSet logits."""
        bsz, n_layers, n_win, d_in = layer_pooled_windows.shape
        # Cross-layer Transformer per time window: `[B * 6, 32, 512]`.
        xw = layer_pooled_windows.permute(0, 2, 1, 3).reshape(bsz * n_win, n_layers, d_in)
        h_l = self.layer_proj(xw) + self.layer_pos.to(xw.dtype)
        h_l = self.layer_tr(h_l)
        w_l = torch.softmax(self.layer_attn(h_l).float(), dim=1).to(h_l.dtype)
        h_t = (h_l * w_l).sum(dim=1).view(bsz, n_win, -1)
        # Cross-window temporal Transformer: `[B, 6, 512]`.
        h_t = self.time_tr(h_t + self.time_pos.to(h_t.dtype))
        return self.classifier(self.norm_out(h_t)).float()


class WhisperEmotionVadHead(nn.Module):
    """32-layer softmax-mixed SER (`7` classes) and continuous `[arousal, valence, dominance]` head."""

    def __init__(self, num_layers: int = 32, d_model: int = 1280, hidden_dim: int = 256, num_emotions: int = 7) -> None:
        super().__init__()
        self.layer_mix_logits = nn.Parameter(torch.zeros(num_layers))
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, hidden_dim, bias=True)
        self.classifier = nn.Linear(hidden_dim, num_emotions, bias=True)
        self.vad_residual = nn.Linear(hidden_dim, 3, bias=True)
        anchors = torch.tensor(SER_7_VAD_ANCHORS, dtype=torch.float32)
        self.register_buffer("vad_anchors", anchors, persistent=False)

    def _apply(self, fn):
        super()._apply(fn)
        dev = self.proj.weight.device
        if dev.type != "meta":
            self.vad_anchors = torch.tensor(SER_7_VAD_ANCHORS, device=dev, dtype=torch.float32)
        return self

    def forward_logits_and_vad(
        self,
        layer_pooled_windows: torch.Tensor,
        valid_window_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `[B, 7]` emotion logits and `[B, 3]` continuous `[A, V, D]` from `[B, 32, 6, 1280]`."""
        mix = torch.softmax(self.layer_mix_logits.float(), dim=0).to(layer_pooled_windows.dtype)
        # `[B, 6, 1280]` weighted across the 32 encoder layers.
        mixed_win = (layer_pooled_windows * mix.view(1, -1, 1, 1)).sum(dim=1)
        w_mask = valid_window_mask.to(mixed_win.dtype).unsqueeze(-1)
        denom = w_mask.sum(dim=1).clamp(min=1.0)
        utt_vec = (mixed_win * w_mask).sum(dim=1) / denom
        h = F.gelu(self.proj(self.norm(utt_vec)))
        emo_logits = self.classifier(h).float()
        emo_probs = torch.softmax(emo_logits, dim=-1)
        vad_base = emo_probs @ self.vad_anchors
        vad_res = 0.12 * torch.tanh(self.vad_residual(h).float())
        vad = (vad_base + vad_res).clamp(0.05, 0.95)
        return emo_logits, vad


class WhisperRichMetadataHeads(nn.Module):
    """Combined GPU AudioSet `TL-TR-512` + SER/VAD + cuFFT-free prosody extractor and token packer."""

    def __init__(self, num_layers: int = 32, d_model: int = 1280) -> None:
        super().__init__()
        self.audioset_head = WhisperATTimeLayerHead(num_layers=num_layers, d_model=d_model)
        self.emotion_head = WhisperEmotionVadHead(num_layers=num_layers, d_model=d_model)

        self.register_buffer(
            "sample_arange",
            torch.arange(WHISPER_MAX_SAMPLES, dtype=torch.int64).view(1, WHISPER_MAX_SAMPLES),
            persistent=False,
        )
        self.register_buffer(
            "frame_20ms_arange",
            torch.arange(1500, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "win_6_arange",
            torch.arange(AUDIOSET_NUM_WINDOWS, dtype=torch.int64),
            persistent=False,
        )
        # Pitch lags `44..268` step `4` (`57` lags @ `16 kHz` -> `59.7 Hz .. 363.6 Hz`).
        lags = torch.arange(44, 272, 4, dtype=torch.float32)
        self.register_buffer("lag_hz", 16000.0 / lags, persistent=False)

        # Quantizer bin centers on device for zero-sync nearest-bin lookup.
        self.register_buffer("emo_conf_bins", torch.tensor(EMOTION_CONF_BINS, dtype=torch.float32), persistent=False)
        self.register_buffer("vad_bins", torch.tensor(VAD_GRID_BINS, dtype=torch.float32), persistent=False)
        self.register_buffer("loud_mean_bins", torch.tensor(LOUDNESS_MEAN_BINS, dtype=torch.float32), persistent=False)
        self.register_buffer("loud_range_bins", torch.tensor(LOUDNESS_RANGE_BINS, dtype=torch.float32), persistent=False)
        self.register_buffer("pitch_med_bins", torch.tensor(PITCH_MEDIAN_BINS, dtype=torch.float32), persistent=False)
        self.register_buffer("pitch_iqr_bins", torch.tensor(PITCH_IQR_BINS, dtype=torch.float32), persistent=False)
        self.register_buffer("voiced_bins", torch.tensor(VOICED_RATIO_BINS, dtype=torch.float32), persistent=False)
        self.register_buffer("as_conf_bins", torch.tensor(AUDIOSET_CONF_BINS, dtype=torch.float32), persistent=False)

    def _apply(self, fn):
        super()._apply(fn)
        dev = self.audioset_head.layer_proj.weight.device
        if dev.type != "meta":
            self.sample_arange = torch.arange(WHISPER_MAX_SAMPLES, device=dev, dtype=torch.int64).view(1, WHISPER_MAX_SAMPLES)
            self.frame_20ms_arange = torch.arange(1500, device=dev, dtype=torch.int64)
            self.win_6_arange = torch.arange(AUDIOSET_NUM_WINDOWS, device=dev, dtype=torch.int64)
            lags = torch.arange(44, 272, 4, device=dev, dtype=torch.float32)
            self.lag_hz = 16000.0 / lags
            self.emo_conf_bins = torch.tensor(EMOTION_CONF_BINS, device=dev, dtype=torch.float32)
            self.vad_bins = torch.tensor(VAD_GRID_BINS, device=dev, dtype=torch.float32)
            self.loud_mean_bins = torch.tensor(LOUDNESS_MEAN_BINS, device=dev, dtype=torch.float32)
            self.loud_range_bins = torch.tensor(LOUDNESS_RANGE_BINS, device=dev, dtype=torch.float32)
            self.pitch_med_bins = torch.tensor(PITCH_MEDIAN_BINS, device=dev, dtype=torch.float32)
            self.pitch_iqr_bins = torch.tensor(PITCH_IQR_BINS, device=dev, dtype=torch.float32)
            self.voiced_bins = torch.tensor(VOICED_RATIO_BINS, device=dev, dtype=torch.float32)
            self.as_conf_bins = torch.tensor(AUDIOSET_CONF_BINS, device=dev, dtype=torch.float32)
        return self

    @staticmethod
    def _nearest_bin(val: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        return (val.unsqueeze(-1) - centers).abs().argmin(dim=-1)

    @torch.no_grad()
    def extract_prosody(self, pcm: torch.Tensor, audio_length: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Compute `(loud_mean_db, loud_range_db, f0_med_hz, f0_iqr_hz, voiced_ratio)` on GPU without cuFFT."""
        valid_samples = audio_length[0:1].long().clamp(320, WHISPER_MAX_SAMPLES)
        raw = pcm[:, 0, :].float()
        wav = torch.where(self.sample_arange < valid_samples.unsqueeze(1), raw, torch.zeros_like(raw))

        # 1,500 frames of 20 ms (`320` samples @ 16 kHz).
        frames_20 = wav.view(1500, 320)
        valid_f20 = self.frame_20ms_arange < ((valid_samples[0] + 319) // 320).clamp(min=1, max=1500)
        rms = torch.sqrt(frames_20.square().mean(dim=-1) + 1e-10)
        dbfs = (20.0 * torch.log10(rms)).clamp(-60.0, 0.0)

        active_db_mask = valid_f20 & (dbfs > -52.0)
        has_active_db = active_db_mask.any()
        use_db_mask = torch.where(has_active_db, active_db_mask, valid_f20)
        db_count = use_db_mask.float().sum().clamp(min=1.0)
        loud_mean = (torch.where(use_db_mask, dbfs, torch.zeros_like(dbfs)).sum() / db_count).clamp(-50.0, 0.0)

        # Robust dynamic range via sorted valid dBFS (90th - 10th percentile).
        sorted_hi, _ = torch.where(use_db_mask, dbfs, torch.full_like(dbfs, -1e4)).sort(descending=True)
        sorted_lo, _ = torch.where(use_db_mask, dbfs, torch.full_like(dbfs, 1e4)).sort(descending=False)
        n_db = use_db_mask.long().sum().clamp(min=1)
        idx_10 = ((n_db - 1) * 10 // 100).clamp(0, 1499)
        p90 = sorted_hi.index_select(0, idx_10.view(1))[0]
        p10 = sorted_lo.index_select(0, idx_10.view(1))[0]
        loud_range = (p90 - p10).clamp(0.0, 40.0)

        # 750 windows of 40 ms (`640` samples) for normalized autocorrelation pitch (`60..364 Hz`).
        win_40 = wav.view(750, 640)
        valid_w40 = torch.arange(750, device=wav.device, dtype=torch.int64) < ((valid_samples[0] + 639) // 640).clamp(min=1, max=750)
        x0 = win_40[:, :320]
        x0 = x0 - x0.mean(dim=-1, keepdim=True)
        shifted = win_40.unfold(1, 320, 4)[:, 11:68, :]  # [750, 57, 320] for lags 44..268
        shifted = shifted - shifted.mean(dim=-1, keepdim=True)
        denom = (x0.norm(dim=-1, keepdim=True) * shifted.norm(dim=-1) + 1e-7)
        corr = (x0.unsqueeze(1) * shifted).sum(dim=-1) / denom  # [750, 57]
        peak_corr, best_lag_idx = corr.max(dim=-1)
        frame_hz = self.lag_hz.index_select(0, best_lag_idx)

        rms_40 = torch.sqrt(win_40.square().mean(dim=-1) + 1e-10)
        dbfs_40 = 20.0 * torch.log10(rms_40)
        voiced_mask = valid_w40 & (dbfs_40 > -45.0) & (peak_corr > 0.45)
        n_valid_40 = valid_w40.float().sum().clamp(min=1.0)
        n_voiced = voiced_mask.long().sum()
        voiced_ratio = (n_voiced.float() / n_valid_40).clamp(0.0, 1.0)

        has_voiced = n_voiced > 0
        f0_sorted_asc, _ = torch.where(voiced_mask, frame_hz, torch.full_like(frame_hz, 1e6)).sort(descending=False)
        safe_nv = n_voiced.clamp(min=1)
        q25_idx = ((safe_nv - 1) * 25 // 100).clamp(0, 749).view(1)
        q50_idx = ((safe_nv - 1) * 50 // 100).clamp(0, 749).view(1)
        q75_idx = ((safe_nv - 1) * 75 // 100).clamp(0, 749).view(1)
        f0_med = torch.where(has_voiced, f0_sorted_asc.index_select(0, q50_idx)[0], torch.zeros((), device=wav.device))
        f0_iqr = torch.where(
            has_voiced,
            (f0_sorted_asc.index_select(0, q75_idx)[0] - f0_sorted_asc.index_select(0, q25_idx)[0]).clamp(0.0, 150.0),
            torch.zeros((), device=wav.device),
        )
        return loud_mean, loud_range, f0_med, f0_iqr, voiced_ratio

    @torch.no_grad()
    def predict_and_pack_tokens(
        self,
        layer_pooled_windows: torch.Tensor,
        pcm: torch.Tensor,
        audio_length: torch.Tensor,
        detected_lang_token: torch.Tensor,
    ) -> torch.Tensor:
        """Run all GPU auxiliary heads and pack `META_STEPS` (`16`) token IDs `[16]` (`int64`)."""
        valid_samples = audio_length[0].long().clamp(16, WHISPER_MAX_SAMPLES)
        # Each 5.0-s window covers `80,000` samples at 16 kHz.
        num_valid_win = ((valid_samples + 79_999) // 80_000).clamp(min=1, max=AUDIOSET_NUM_WINDOWS)
        valid_win_mask = (self.win_6_arange < num_valid_win).unsqueeze(0)  # [1, 6]

        as_logits = self.audioset_head.forward_logits(layer_pooled_windows)  # [1, 6, 527]
        as_probs = torch.sigmoid(as_logits)[0]  # [6, 527]
        as_probs = torch.where(valid_win_mask[0].unsqueeze(1), as_probs, torch.zeros_like(as_probs))

        emo_logits, vad = self.emotion_head.forward_logits_and_vad(layer_pooled_windows, valid_win_mask)
        emo_probs = torch.softmax(emo_logits[0], dim=-1)  # [7]
        dom_conf, dom_idx = emo_probs.max(dim=-1)
        emo_conf_bin = self._nearest_bin(dom_conf, self.emo_conf_bins)
        emo_tok = RICH_TOKEN_LAYOUT.emotion_base + dom_idx * len(EMOTION_CONF_BINS) + emo_conf_bin

        a_bin = self._nearest_bin(vad[0, 0], self.vad_bins)
        v_bin = self._nearest_bin(vad[0, 1], self.vad_bins)
        d_bin = self._nearest_bin(vad[0, 2], self.vad_bins)
        n_vb = len(VAD_GRID_BINS)
        vad_tok = RICH_TOKEN_LAYOUT.vad_base + (a_bin * n_vb + v_bin) * n_vb + d_bin

        loud_mean, loud_range, f0_med, f0_iqr, voiced_ratio = self.extract_prosody(pcm, audio_length)
        t_lmean = RICH_TOKEN_LAYOUT.loudness_mean_base + self._nearest_bin(loud_mean, self.loud_mean_bins)
        t_lrange = RICH_TOKEN_LAYOUT.loudness_range_base + self._nearest_bin(loud_range, self.loud_range_bins)
        t_pmed = RICH_TOKEN_LAYOUT.pitch_median_base + self._nearest_bin(f0_med, self.pitch_med_bins)
        t_piqr = RICH_TOKEN_LAYOUT.pitch_iqr_base + self._nearest_bin(f0_iqr, self.pitch_iqr_bins)
        t_vrat = RICH_TOKEN_LAYOUT.voiced_ratio_base + self._nearest_bin(voiced_ratio, self.voiced_bins)

        # Select top-8 `(window, class)` AudioSet detections across `[6, 527]` (`3,162` candidates).
        flat_probs = as_probs.reshape(-1)
        top_vals, top_flat_idx = torch.topk(flat_probs, k=AUDIOSET_TOPK_EVENTS, largest=True, sorted=True)
        win_idx = top_flat_idx // len(AUDIOSET_527_LABELS)
        cls_idx = top_flat_idx % len(AUDIOSET_527_LABELS)
        conf_bin = self._nearest_bin(top_vals, self.as_conf_bins)
        n_cb = len(AUDIOSET_CONF_BINS)
        raw_as_tok = (
            RICH_TOKEN_LAYOUT.audioset_base
            + (win_idx * len(AUDIOSET_527_LABELS) + cls_idx) * n_cb
            + conf_bin
        )
        noop = torch.full_like(raw_as_tok, RICH_TOKEN_LAYOUT.noop_id)
        as_tokens = torch.where(top_vals >= AUDIOSET_ACTIVE_THRESHOLD, raw_as_tok, noop)

        header = torch.stack(
            [
                detected_lang_token.reshape(()).to(torch.int64),
                emo_tok.to(torch.int64),
                vad_tok.to(torch.int64),
                t_lmean.to(torch.int64),
                t_lrange.to(torch.int64),
                t_pmed.to(torch.int64),
                t_piqr.to(torch.int64),
                t_vrat.to(torch.int64),
            ],
            dim=0,
        )
        return torch.cat([header, as_tokens.to(torch.int64)], dim=0)
