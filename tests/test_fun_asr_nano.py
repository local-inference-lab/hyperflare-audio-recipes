# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for the Fun-ASR-Nano-2512 recipe."""

import json
import subprocess
import sys
from pathlib import Path

from ignition.preparation import contract as c

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.fun_asr_nano.config import FunAsrNanoConfig
from hyperflare_audio_recipes.recipes.fun_asr_nano.recipe import (
    ASR_CHANNELS,
    ASR_MAX_SAMPLES,
    ASR_SAMPLE_RATE,
    FUNASR_PROMPT_TEMPLATE,
)


def test_fun_asr_nano_registered_and_offline_importable():
    reg = recipes()
    assert "fun-asr-nano-2512" in reg
    recipe = reg["fun-asr-nano-2512"]
    assert recipe.name == "fun_asr_nano"
    assert recipe.served_model_name == "FunAudioLLM/Fun-ASR-Nano-2512-hf"
    assert recipe.page_tokens == 64
    assert ASR_SAMPLE_RATE == 16_000
    assert ASR_CHANNELS == 1
    assert ASR_MAX_SAMPLES == 480_000
    assert "audio_samples" in FUNASR_PROMPT_TEMPLATE
    assert "sample_rate" in FUNASR_PROMPT_TEMPLATE
    assert "language" in FUNASR_PROMPT_TEMPLATE


def test_fun_asr_nano_recipe_module_imports_without_torch():
    code = (
        "import sys; "
        "import hyperflare_audio_recipes.recipes.fun_asr_nano.recipe as r; "
        "assert 'torch' not in sys.modules; "
        "assert r.RECIPE.name == 'fun_asr_nano'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_fun_asr_nano_dedicated_transcription_contract_validates():
    tf = c.transcription_frontend(
        prompt_template=FUNASR_PROMPT_TEMPLATE,
        default_max_tokens_per_second=7,
        default_max_tokens_offset=32,
    )
    frontend = {
        "tools": None,
        "reasoning": None,
        "image_preparation": None,
        "image_layout": None,
        "position_dimensions": 0,
        "rejected_tokens": [],
        "assistant_marker": "",
        "message_end_markers": ["<|im_end|>"],
        "prefix_boundary": None,
        "image_tokens": None,
        "transcription": tf,
    }
    audio_input = c.audio_input_capacity(
        sample_rate=ASR_SAMPLE_RATE,
        channels=ASR_CHANNELS,
        max_samples=ASR_MAX_SAMPLES,
        feature_slots=1,
        supports_ref_text=False,
    )
    assert frontend["assistant_marker"] == ""
    assert frontend["transcription"]["prompt_template"] == FUNASR_PROMPT_TEMPLATE
    assert frontend["transcription"]["translation_prompt_template"] == ""
    assert audio_input["sample_rate"] == 16_000
    assert audio_input["max_samples"] == 480_000


def test_fun_asr_nano_config_parses_checkpoint_json(tmp_path: Path):
    cfg_payload = {
        "audio_token_id": 151646,
        "audio_config": {
            "hidden_size": 512,
            "intermediate_size": 2048,
            "num_hidden_layers": 70,
            "num_attention_heads": 4,
            "fsmn_kernel_size": 11,
            "layer_norm_eps": 1e-5,
            "num_mel_bins": 80,
            "num_stacked_frames": 7,
            "num_timestamp_prediction_layers": 20,
        },
        "adaptor_config": {
            "hidden_size": 1024,
            "intermediate_size": 256,
            "projector_hidden_size": 2048,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "layer_norm_eps": 1e-5,
        },
        "text_config": {
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 1000000},
            "max_position_embeddings": 40960,
            "tie_word_embeddings": True,
            "eos_token_id": 151645,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg_payload))
    cfg = FunAsrNanoConfig.from_checkpoint(tmp_path)
    assert cfg.audio_token_id == 151646
    assert cfg.audio.num_hidden_layers == 70
    assert cfg.audio.num_mel_bins == 80
    assert cfg.audio.num_stacked_frames == 7
    assert cfg.adaptor.hidden_size == 1024
    assert cfg.adaptor.num_hidden_layers == 2
    assert cfg.text.num_hidden_layers == 28
    assert cfg.text.vocab_size == 151936
    assert cfg.text.eos_token_ids == (151645,)
    assert cfg.text.tie_word_embeddings is True
