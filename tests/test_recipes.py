# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for the hyperflare-audio-recipes package."""

import pytest

from hyperflare_audio_recipes.parameters import AudioStreamSpec
from hyperflare_audio_recipes.recipes import recipes


def test_recipe_registry_is_dict():
    reg = recipes()
    assert isinstance(reg, dict)
    assert "qwen3-tts-0.6b-base" in reg
    assert "cohere-transcribe-2-2b" in reg
    assert "cohere-transcribe-2-nano" in reg


def test_audio_stream_spec_validation():
    spec = AudioStreamSpec(sample_rate=24_000, channels=1, samples_per_step=1_920)
    assert spec.sample_rate == 24_000
    assert spec.channels == 1
    assert spec.samples_per_step == 1_920

    with pytest.raises(ValueError):
        AudioStreamSpec(sample_rate=0, channels=1, samples_per_step=1_920)
    with pytest.raises(ValueError):
        AudioStreamSpec(sample_rate=24_000, channels=0, samples_per_step=1_920)
    with pytest.raises(ValueError):
        AudioStreamSpec(sample_rate=24_000, channels=1, samples_per_step=8)
