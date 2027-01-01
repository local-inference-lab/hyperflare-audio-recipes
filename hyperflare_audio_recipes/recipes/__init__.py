# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio and speech model recipe registry."""

from .qwen3_asr import RECIPE as QWEN3_ASR_1B7
from .qwen3_tts import RECIPE_0B6 as QWEN3_TTS_0B6_BASE
from .qwen3_tts import RECIPE_1B7 as QWEN3_TTS_1B7_BASE


def recipes() -> dict:
    """Return the registered audio/speech recipes keyed by alias."""
    return {
        "qwen3-tts-0.6b-base": QWEN3_TTS_0B6_BASE,
        "qwen3-tts-1.7b-base": QWEN3_TTS_1B7_BASE,
        "qwen3-asr-1.7b": QWEN3_ASR_1B7,
    }
