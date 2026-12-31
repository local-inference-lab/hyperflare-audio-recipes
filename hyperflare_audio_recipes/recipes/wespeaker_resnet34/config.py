# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration dataclass for WeSpeaker VoxCeleb ResNet34-LM speaker embeddings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WeSpeakerResNet34Config:
    """Validated acoustic frontend and ResNet34 architecture parameters."""

    sample_rate: int = 16_000
    num_channels: int = 1
    num_mel_bins: int = 80
    frame_length_samples: int = 400  # 25.0 ms @ 16 kHz
    frame_shift_samples: int = 160  # 10.0 ms @ 16 kHz
    n_fft: int = 512
    preemphasis: float = 0.97
    embedding_dim: int = 256
    base_channels: int = 32
    block_counts: tuple[int, int, int, int] = (3, 4, 6, 3)

    def __post_init__(self) -> None:
        if self.sample_rate != 16_000 or self.num_channels != 1:
            raise ValueError("WeSpeakerResNet34 requires 16 kHz mono audio")
        if self.num_mel_bins != 80 or self.n_fft != 512:
            raise ValueError("WeSpeakerResNet34 requires 80 mel bins with n_fft == 512")
        if self.embedding_dim != 256:
            raise ValueError("WeSpeakerResNet34 requires embedding_dim == 256")
