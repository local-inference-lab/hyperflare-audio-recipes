# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable audio parameter helpers for Hyperflare audio recipes."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AudioStreamSpec:
    """Canonical planar float32 PCM stream geometry for an audio recipe."""

    sample_rate: int
    channels: int
    samples_per_step: int

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if not 1 <= self.channels <= 8:
            raise ValueError("channels must be in [1, 8]")
        if self.samples_per_step < 16:
            raise ValueError("samples_per_step must be at least 16")
