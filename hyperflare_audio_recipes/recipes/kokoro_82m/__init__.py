# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kokoro-82M (`hexgrad/Kokoro-82M`) 24 kHz neural TTS recipe."""

from .g2p import is_phoneme_string, phonemize_text
from .recipe import (
    DEFAULT_LANGUAGE,
    DEFAULT_VOICE,
    DEFAULT_VOICE_INDEX,
    LANGUAGES,
    PRESET_VOICES,
    RECIPE,
    KokoroParameters,
    preset_signature_i16,
    preset_voice_wav_bytes,
    resolve_preset_voice_index,
)

__all__ = [
    "DEFAULT_LANGUAGE",
    "DEFAULT_VOICE",
    "DEFAULT_VOICE_INDEX",
    "LANGUAGES",
    "PRESET_VOICES",
    "RECIPE",
    "KokoroParameters",
    "is_phoneme_string",
    "phonemize_text",
    "preset_signature_i16",
    "preset_voice_wav_bytes",
    "resolve_preset_voice_index",
]
