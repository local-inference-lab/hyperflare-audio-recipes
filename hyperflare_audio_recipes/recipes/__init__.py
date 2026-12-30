# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio and speech model recipe registry."""

from .moshi import RECIPE as MOSHIKO_PYTORCH_BF16
from .qwen3_tts import RECIPE as QWEN3_TTS_0B6_BASE


def recipes() -> dict:
    """Return the registered audio/speech recipes keyed by alias."""
    return {
        "moshiko-pytorch-bf16": MOSHIKO_PYTORCH_BF16,
        "qwen3-tts-0.6b-base": QWEN3_TTS_0B6_BASE,
    }
