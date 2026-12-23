# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio and speech model recipe registry."""

from .fun_asr_nano import RECIPE as FUN_ASR_NANO_2512
from .qwen3_tts import RECIPE as QWEN3_TTS_0B6_BASE


def recipes() -> dict:
    """Return the registered audio/speech recipes keyed by alias."""
    return {
        "fun-asr-nano-2512": FUN_ASR_NANO_2512,
        "qwen3-tts-0.6b-base": QWEN3_TTS_0B6_BASE,
    }
