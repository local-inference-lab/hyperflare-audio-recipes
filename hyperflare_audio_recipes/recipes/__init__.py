# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio and speech model recipe registry."""

from .cohere_transcribe_2 import RECIPE_2B as COHERE_TRANSCRIBE_2_2B
from .cohere_transcribe_2 import RECIPE_NANO as COHERE_TRANSCRIBE_2_NANO
from .qwen3_tts import RECIPE as QWEN3_TTS_0B6_BASE


def recipes() -> dict:
    """Return the registered audio/speech recipes keyed by alias."""
    return {
        "qwen3-tts-0.6b-base": QWEN3_TTS_0B6_BASE,
        "cohere-transcribe-2-2b": COHERE_TRANSCRIBE_2_2B,
        "cohere-transcribe-2-nano": COHERE_TRANSCRIBE_2_NANO,
    }
