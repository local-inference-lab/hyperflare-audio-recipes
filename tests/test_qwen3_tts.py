# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for the Qwen3-TTS-12Hz recipe."""

from pathlib import Path

import pytest

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.qwen3_tts.config import Qwen3TtsConfig
from hyperflare_audio_recipes.recipes.qwen3_tts.recipe import (
    LANGUAGES,
    MAX_REF_AUDIO_SAMPLES,
    STREAM_SPEC,
)


def test_qwen3_tts_registered_and_offline_importable():
    reg = recipes()
    assert "qwen3-tts-0.6b-base" in reg
    recipe = reg["qwen3-tts-0.6b-base"]
    assert recipe.name == "qwen3_tts_0b6_base"
    assert recipe.page_tokens == 64
    assert STREAM_SPEC.sample_rate == 24_000
    assert STREAM_SPEC.channels == 1
    assert STREAM_SPEC.samples_per_step == 1_920
    assert MAX_REF_AUDIO_SAMPLES == 240_000
    assert len(LANGUAGES) == 10


def test_qwen3_tts_config_parses_cached_snapshot():
    hub_root = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-Base/snapshots"
    if not hub_root.is_dir():
        pytest.skip("Qwen3-TTS-12Hz-0.6B-Base snapshot not cached locally")
    snapshots = [p for p in hub_root.iterdir() if p.is_dir()]
    if not snapshots:
        pytest.skip("no cached snapshot directory")
    cfg = Qwen3TtsConfig.from_checkpoint(snapshots[0])
    assert cfg.tts_model_type == "base"
    assert cfg.hidden_size == 1024
    assert cfg.num_hidden_layers == 28
    assert cfg.vocab_size == 3072
    assert cfg.text_vocab_size == 151936
    assert cfg.codec_eos_token_id == 2150
    assert cfg.speaker_enc_dim == 1024
    assert cfg.speaker_sample_rate == 24000
    assert cfg.code_predictor.num_hidden_layers == 5
    assert cfg.code_predictor.num_code_groups == 16
    assert cfg.speech_decoder.sample_rate == 24000
    assert cfg.speech_decoder.upsample_rate == 1920
    assert tuple(name for name, _ in cfg.languages) == LANGUAGES
