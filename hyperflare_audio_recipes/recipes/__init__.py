# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio and speech model recipe registry."""

from .minicpmo_tts import RECIPE as MINICPMO_5_5_SPEECH
from .qwen3_tts import RECIPE as QWEN3_TTS_0B6_BASE


def recipes() -> dict:
    """Return the registered audio/speech recipes keyed by alias."""
    return {
        "qwen3-tts-0.6b-base": QWEN3_TTS_0B6_BASE,
        "minicpm-o-5.5-speech": MINICPMO_5_5_SPEECH,
    }
