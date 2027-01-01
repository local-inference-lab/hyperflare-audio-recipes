# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio and speech model recipe registry."""

from .qwen3_tts import RECIPE as QWEN3_TTS_0B6_BASE
from .whisper_turbo import RECIPE as WHISPER_LARGE_V3_TURBO


def recipes() -> dict:
    """Return the registered audio/speech recipes keyed by alias."""
    return {
        "qwen3-tts-0.6b-base": QWEN3_TTS_0B6_BASE,
        "whisper-large-v3-turbo": WHISPER_LARGE_V3_TURBO,
    }
