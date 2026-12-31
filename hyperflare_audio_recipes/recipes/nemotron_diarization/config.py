# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration dataclass for NVIDIA Nemotron 3 Diarization (`nvidia/Nemotron-3-Diarization`)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NemotronDiarizationConfig:
    """Validated STFT, 31-layer RoPE Transformer, subpixel head, and AOSC parameters."""

    sample_rate: int = 16_000
    num_mel_bins: int = 128
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160  # 10 ms @ 16 kHz
    preemphasis: float = 0.97
    log_zero_guard: float = 2.0**-24
    subsampling_factor: int = 8  # 8 x 10 ms = 80 ms encoder frame (1,280 samples)
    hidden_size: int = 512
    num_hidden_layers: int = 31
    num_attention_heads: int = 8
    head_dim: int = 64
    intermediate_size: int = 2048
    rope_theta: float = 10_000.0
    head_hidden_size: int = 192
    num_speakers: int = 8
    spkcache_len: int = 264
    fifo_len_streaming: int = 264
    update_period_streaming: int = 222
    pred_score_threshold: float = 0.25
    scores_boost_latest: float = 0.05
    strong_boost_rate: float = 0.75
    weak_boost_rate: float = 1.5
    min_pos_scores_rate: float = 0.5
    max_encode_samples: int = 486_400  # 30.40 s @ 16 kHz = 3,040 10-ms frames = 380 80-ms frames
    max_stream_lookahead_frames: int = 16  # up to 1.28 s right context in streaming mode

    @property
    def samples_per_encoder_frame(self) -> int:
        return self.hop_length * self.subsampling_factor  # 1,280 samples (80 ms)

    @property
    def max_encode_frames_10ms(self) -> int:
        return self.max_encode_samples // self.hop_length  # 3,040

    @property
    def max_encode_output_floats(self) -> int:
        return self.max_encode_frames_10ms * self.num_speakers  # 24,320

    @property
    def stream_max_seq_frames(self) -> int:
        return self.spkcache_len + self.fifo_len_streaming + 1 + self.max_stream_lookahead_frames
