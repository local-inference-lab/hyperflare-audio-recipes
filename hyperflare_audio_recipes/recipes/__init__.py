# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio and speech model recipe registry."""

from .qwen3_tts import RECIPE as QWEN3_TTS_0B6_CUSTOM_VOICE


def recipes() -> dict:
    """Return the registered audio/speech recipes keyed by alias."""
    return {
        "qwen3-tts-0.6b-custom-voice": QWEN3_TTS_0B6_CUSTOM_VOICE,
    }
