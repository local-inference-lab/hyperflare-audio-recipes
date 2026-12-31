# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio and speech model recipe registry."""

from .nemotron_diarization import RECIPE as NEMOTRON_3_DIARIZATION
from .qwen3_tts import RECIPE as QWEN3_TTS_0B6_BASE
from .wespeaker_resnet34 import RECIPE as WESPEAKER_RESNET34_LM


def recipes() -> dict:
    """Return the registered audio/speech recipes keyed by alias."""
    return {
        "nemotron-3-diarization": NEMOTRON_3_DIARIZATION,
        "qwen3-tts-0.6b-base": QWEN3_TTS_0B6_BASE,
        "wespeaker-voxceleb-resnet34-lm": WESPEAKER_RESNET34_LM,
    }
