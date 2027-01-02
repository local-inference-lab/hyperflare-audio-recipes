# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable Cohere Transcribe 2 recipe declarations and config."""

from .config import (
    CohereDecoderConfig,
    CohereEncoderConfig,
    CohereTranscribe2Config,
)
from .recipe import RECIPE_2B, RECIPE_NANO

__all__ = [
    "RECIPE_2B",
    "RECIPE_NANO",
    "CohereDecoderConfig",
    "CohereEncoderConfig",
    "CohereTranscribe2Config",
]
