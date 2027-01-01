# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio and speech model recipe registry."""

from .kokoro_82m import RECIPE as KOKORO_82M
from .qwen3_tts import RECIPE as QWEN3_TTS_0B6_BASE


def recipes() -> dict:
    """Return the registered audio/speech recipes keyed by alias."""
    return {
        "kokoro-82m": KOKORO_82M,
        "qwen3-tts-0.6b-base": QWEN3_TTS_0B6_BASE,
    }
