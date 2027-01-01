# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, config, prompt, audio geometry, and loader tests for Cohere Transcribe 2."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import jinja2
import pytest
import torch
from google.protobuf import json_format
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import PromptEncoder
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.cohere_transcribe_2.bootstrap import (
    AUDIO_ENCODE_INPUTS,
    DECODE_INPUTS,
    PREFILL_INPUTS,
    PreparationConfig,
    build_audio_input_capacity,
    build_frontend_contract,
    build_frontend_settings,
    build_model_contract,
    build_server_names,
    runtime_assets,
)
from hyperflare_audio_recipes.recipes.cohere_transcribe_2.config import (
    CohereDecoderConfig,
    CohereEncoderConfig,
    CohereTranscribe2Config,
)
from hyperflare_audio_recipes.recipes.cohere_transcribe_2.model import (
    _expected_weight_shapes,
    expected_core_weight_keys,
    is_ignored_checkpoint_key,
    load_cohere_transcribe_2_from_safetensors,
)
from hyperflare_audio_recipes.recipes.cohere_transcribe_2.recipe import (
    COHERE_DEFAULT_LANGUAGE,
    COHERE_HOP_LENGTH,
    COHERE_LANGUAGES,
    COHERE_MAX_ENCODER_FRAMES,
    COHERE_MAX_MEL_FRAMES,
    COHERE_MAX_SAMPLES,
    COHERE_MIN_SAMPLES,
    COHERE_N_FFT,
    COHERE_NUM_MEL_BINS,
    COHERE_PROMPT_TEMPLATE,
    COHERE_SAMPLE_RATE,
    COHERE_SUBSAMPLING_FACTOR,
    COHERE_WIN_LENGTH,
    DECODER_START_TOKEN_ID,
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MAX_TOKENS_OFFSET,
    DEFAULT_MAX_TOKENS_PER_SECOND,
    EOS_TOKEN_ID,
    MAX_CONCURRENCY_LIMIT,
    MAX_CONTEXT_TOKENS,
    MAX_GENERATION_TOKENS,
    PAGE_TOKENS,
    PREFILL_CHUNK_TOKENS,
    CohereTranscribe2Parameters,
    decode_batch_capacities,
    max_generated_tokens_for_duration,
    mel_frame_count,
    subsampled_frame_count,
)

_PINNED_REV_2B = "e7a14c47621a0b2f905fe22e42f601ac0e218201"
_PINNED_REV_NANO = "d99838e261282b5198596c33d7a106ca66230ff0"
_EXPECTED_LANGUAGES = (
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)


def _cached_snapshot(hub_name: str) -> Path | None:
    root = Path.home() / ".cache/huggingface/hub" / hub_name / "snapshots"
    if not root.is_dir():
        return None
    snapshots = sorted(path for path in root.iterdir() if path.is_dir())
    return snapshots[0] if snapshots else None


def _write_synthetic_checkpoint_meta(
    target: Path,
    cfg: CohereTranscribe2Config,
    *,
    config_overrides: dict | None = None,
    encoder_overrides: dict | None = None,
    decoder_overrides: dict | None = None,
    processor_overrides: dict | None = None,
    include_alignment_head: bool = True,
) -> Path:
    enc = cfg.encoder
    dec = cfg.decoder
    enc_dict = {
        "model_type": "cohere_asr_v2_encoder",
        "hidden_size": enc.hidden_size,
        "num_hidden_layers": enc.num_hidden_layers,
        "num_attention_heads": enc.num_attention_heads,
        "intermediate_size": enc.intermediate_size,
        "hidden_act": enc.hidden_act,
        "attention_bias": enc.attention_bias,
        "attention_output_bias": enc.attention_output_bias,
        "mlp_bias": enc.mlp_bias,
        "convolution_bias": enc.convolution_bias,
        "conv_kernel_size": enc.conv_kernel_size,
        "subsampling_factor": enc.subsampling_factor,
        "subsampling_conv_channels": enc.subsampling_conv_channels,
        "subsampling_conv_kernel_size": enc.subsampling_conv_kernel_size,
        "subsampling_conv_stride": enc.subsampling_conv_stride,
        "subsampling_act": enc.subsampling_act,
        "num_mel_bins": enc.num_mel_bins,
        "rms_norm_eps": enc.rms_norm_eps,
        "rope_parameters": {"rope_type": "default", "rope_theta": enc.rope_theta},
        "feed_forward_residual_scale": enc.feed_forward_residual_scale,
        "qk_norm": enc.qk_norm,
    }
    if encoder_overrides:
        enc_dict.update(encoder_overrides)

    dec_dict = {
        "model_type": "cohere_asr_v2_decoder",
        "vocab_size": dec.vocab_size,
        "hidden_size": dec.hidden_size,
        "num_hidden_layers": dec.num_hidden_layers,
        "num_attention_heads": dec.num_attention_heads,
        "num_key_value_heads": dec.num_key_value_heads,
        "head_dim": dec.head_dim,
        "intermediate_size": dec.intermediate_size,
        "hidden_act": dec.hidden_act,
        "rms_norm_eps": dec.rms_norm_eps,
        "rope_parameters": {"rope_type": "default", "rope_theta": dec.rope_theta},
        "attention_bias": dec.attention_bias,
        "mlp_bias": dec.mlp_bias,
        "max_position_embeddings": dec.max_position_embeddings,
        "encoder_hidden_size": dec.encoder_hidden_size,
        "pad_token_id": dec.pad_token_id,
        "bos_token_id": dec.bos_token_id,
        "eos_token_id": dec.eos_token_id,
    }
    if decoder_overrides:
        dec_dict.update(decoder_overrides)

    config_dict = {
        "architectures": ["CohereAsrV2ForConditionalGeneration"],
        "model_type": "cohere_asr_v2",
        "encoder_config": enc_dict,
        "decoder_config": dec_dict,
        "vocab_size": cfg.vocab_size,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "pad_token_id": cfg.pad_token_id,
        "bos_token_id": cfg.bos_token_id,
        "eos_token_id": cfg.eos_token_id,
        "decoder_start_token_id": cfg.decoder_start_token_id,
    }
    if include_alignment_head:
        config_dict["alignment_head_config"] = {
            "model_type": "cohere_asr_v2_alignment_head",
            "word_timestamp_layer": 8,
            "vocab_size": 14_965,
            "word_boundary_layer": 24,
            "hidden_size": 256,
            "kernel_size": 5,
            "word_boundary_dilations": [1, 2, 4, 8],
        }
    if config_overrides:
        config_dict.update(config_overrides)

    gen_dict = {
        "bos_token_id": cfg.bos_token_id,
        "eos_token_id": cfg.eos_token_id,
        "pad_token_id": cfg.pad_token_id,
        "decoder_start_token_id": cfg.decoder_start_token_id,
        "max_length": cfg.max_length,
    }
    fe_dict = {
        "feature_size": enc.num_mel_bins,
        "sampling_rate": COHERE_SAMPLE_RATE,
        "n_fft": COHERE_N_FFT,
        "win_length": COHERE_WIN_LENGTH,
        "hop_length": COHERE_HOP_LENGTH,
    }
    proc_dict = {
        "feature_extractor": fe_dict,
        "subsampling_factor": COHERE_SUBSAMPLING_FACTOR,
    }
    if processor_overrides:
        if "feature_extractor" in processor_overrides:
            fe_dict.update(processor_overrides["feature_extractor"])
        for key, value in processor_overrides.items():
            if key != "feature_extractor":
                proc_dict[key] = value

    target.mkdir(parents=True, exist_ok=True)
    (target / "config.json").write_text(json.dumps(config_dict))
    (target / "generation_config.json").write_text(json.dumps(gen_dict))
    (target / "processor_config.json").write_text(json.dumps(proc_dict))
    return target


def _write_minimal_tokenizer(target: Path) -> Path:
    vocab = {"<unk>": 0, "<pad>": 2, "</s>": EOS_TOKEN_ID, "<s>": 4, "hello": 5}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    path = target / "tokenizer.json"
    tok.save(str(path))
    return path


def _tiny_config() -> CohereTranscribe2Config:
    return CohereTranscribe2Config(
        encoder=CohereEncoderConfig(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
            subsampling_conv_channels=8,
        ),
        decoder=CohereDecoderConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=64,
            encoder_hidden_size=32,
            pad_token_id=2,
            bos_token_id=4,
            eos_token_id=3,
        ),
        vocab_size=64,
        pad_token_id=2,
        bos_token_id=4,
        eos_token_id=3,
        decoder_start_token_id=1,
        max_length=64,
    )


def _save_synthetic_safetensors(
    target: Path,
    cfg: CohereTranscribe2Config,
    *,
    drop_key: str | None = None,
    extra_tensors: dict[str, torch.Tensor] | None = None,
    override_shapes: dict[str, tuple[int, ...]] | None = None,
) -> Path:
    gen = torch.Generator().manual_seed(17)
    tensors: dict[str, torch.Tensor] = {}
    for key, shape in _expected_weight_shapes(cfg).items():
        if key == drop_key:
            continue
        actual_shape = (
            override_shapes[key]
            if override_shapes and key in override_shapes
            else shape
        )
        if key.endswith(".batch_norm.num_batches_tracked"):
            tensors[key] = torch.zeros(actual_shape, dtype=torch.int64)
        elif key.endswith(".batch_norm.running_var"):
            tensors[key] = torch.ones(actual_shape, dtype=torch.float32)
        elif key.endswith(".batch_norm.running_mean"):
            tensors[key] = torch.zeros(actual_shape, dtype=torch.float32)
        elif key.endswith(".weight") and key.endswith("norm.weight"):
            tensors[key] = torch.ones(actual_shape, dtype=torch.float32)
        elif len(actual_shape) == 0:
            tensors[key] = torch.zeros((), dtype=torch.float32)
        else:
            tensors[key] = (
                torch.randn(actual_shape, generator=gen, dtype=torch.float32) * 0.05
            )
    tensors["aux_ctc.heads.8.net.1.weight"] = torch.zeros((4, 4), dtype=torch.float32)
    tensors["preprocessor.featurizer.window"] = torch.zeros((16,), dtype=torch.float32)
    if extra_tensors:
        tensors.update(extra_tensors)
    target.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(target / "model.safetensors"))
    return target


def _make_signatures(max_active: int = DEFAULT_MAX_CONCURRENCY) -> dict[str, GraphSignature]:
    init_inputs = ("row_slot_ids", "row_generations", "live_rows")
    prefill_name = f"prefill_{PREFILL_CHUNK_TOKENS}"
    signatures: dict[str, GraphSignature] = {
        "audio_encode": GraphSignature(
            kind="audio_encode",
            batch_capacity=1,
            token_capacity=1,
            inputs=AUDIO_ENCODE_INPUTS,
        ),
        prefill_name: GraphSignature(
            kind="prefill",
            batch_capacity=1,
            token_capacity=PREFILL_CHUNK_TOKENS,
            inputs=PREFILL_INPUTS,
        ),
    }
    for b in decode_batch_capacities(max_active):
        signatures[f"init_{b}"] = GraphSignature(
            kind="init", batch_capacity=b, token_capacity=1, inputs=init_inputs
        )
        signatures[f"restore_{b}"] = GraphSignature(
            kind="restore", batch_capacity=b, token_capacity=1, inputs=init_inputs
        )
        signatures[f"snapshot_{b}"] = GraphSignature(
            kind="snapshot", batch_capacity=b, token_capacity=1, inputs=init_inputs
        )
        signatures[f"resume_{b}"] = GraphSignature(
            kind="resume", batch_capacity=b, token_capacity=1, inputs=init_inputs
        )
        signatures[f"decode_{b}"] = GraphSignature(
            kind="decode", batch_capacity=b, token_capacity=1, inputs=DECODE_INPUTS
        )
    return signatures


def test_offline_import_isolation():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    script = (
        "import sys\n"
        "import hyperflare_audio_recipes.recipes\n"
        "import hyperflare_audio_recipes.recipes.cohere_transcribe_2\n"
        "import hyperflare_audio_recipes.recipes.cohere_transcribe_2.recipe\n"
        "import hyperflare_audio_recipes.recipes.cohere_transcribe_2.config\n"
        "forbidden = ('torch', 'transformers', 'triton', 'b12x', 'safetensors')\n"
        "loaded = [name for name in forbidden if name in sys.modules]\n"
        "assert not loaded, f'unexpected heavy imports: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_registry_aliases_revisions_and_rank_costs():
    reg = recipes()
    assert "qwen3-tts-0.6b-base" in reg
    assert "cohere-transcribe-2-2b" in reg
    assert "cohere-transcribe-2-nano" in reg

    recipe_2b = reg["cohere-transcribe-2-2b"]
    recipe_nano = reg["cohere-transcribe-2-nano"]

    assert recipe_2b.served_model_name == "Cohere Transcribe 2"
    assert recipe_nano.served_model_name == "Cohere Transcribe 2 Nano"
    assert recipe_2b.page_tokens == 64
    assert recipe_nano.page_tokens == 64
    assert recipe_2b.context == 576
    assert recipe_nano.context == 576

    ckpt_2b = recipe_2b.checkpoints[0]
    ckpt_nano = recipe_nano.checkpoints[0]
    assert ckpt_2b.revision == _PINNED_REV_2B
    assert ckpt_nano.revision == _PINNED_REV_NANO
    assert ckpt_2b.revision != "main"
    assert ckpt_nano.revision != "main"
    assert ckpt_2b.architecture == "CohereAsrV2ForConditionalGeneration"
    assert ckpt_nano.architecture == "CohereAsrV2ForConditionalGeneration"

    costs_2b = recipe_2b.ranks[1]
    costs_nano = recipe_nano.ranks[1]
    assert costs_2b.state_row_bytes > costs_nano.state_row_bytes
    assert costs_2b.page_bytes > costs_nano.page_bytes


def test_config_defaults_and_synthetic_checkpoint_parsing(tmp_path: Path):
    cfg_2b = CohereTranscribe2Config.default_2b()
    assert cfg_2b.variant_name == "cohere-transcribe-2-2b"
    assert cfg_2b.served_model_name == "Cohere Transcribe 2"
    assert cfg_2b.encoder.hidden_size == 1_280
    assert cfg_2b.encoder.num_hidden_layers == 48
    assert cfg_2b.encoder.num_attention_heads == 8
    assert cfg_2b.encoder.intermediate_size == 3_840
    assert cfg_2b.decoder.num_hidden_layers == 8
    assert cfg_2b.decoder.encoder_hidden_size == 1_280

    cfg_nano = CohereTranscribe2Config.default_nano()
    assert cfg_nano.variant_name == "cohere-transcribe-2-nano"
    assert cfg_nano.served_model_name == "Cohere Transcribe 2 Nano"
    assert cfg_nano.encoder.hidden_size == 768
    assert cfg_nano.encoder.num_hidden_layers == 24
    assert cfg_nano.encoder.num_attention_heads == 8
    assert cfg_nano.encoder.intermediate_size == 2_304
    assert cfg_nano.decoder.num_hidden_layers == 4
    assert cfg_nano.decoder.encoder_hidden_size == 768

    dir_2b = _write_synthetic_checkpoint_meta(
        tmp_path / "ckpt_2b", cfg_2b, include_alignment_head=True
    )
    dir_nano = _write_synthetic_checkpoint_meta(
        tmp_path / "ckpt_nano", cfg_nano, include_alignment_head=True
    )
    assert CohereTranscribe2Config.from_checkpoint(dir_2b) == cfg_2b
    assert CohereTranscribe2Config.from_checkpoint(dir_nano) == cfg_nano


def test_config_negative_controls(tmp_path: Path):
    base = CohereTranscribe2Config.default_nano()
    cases = [
        ("wrong_model_type", {"config_overrides": {"model_type": "whisper"}}),
        (
            "wrong_encoder_type",
            {"encoder_overrides": {"model_type": "whisper_encoder"}},
        ),
        (
            "wrong_decoder_type",
            {"decoder_overrides": {"model_type": "whisper_decoder"}},
        ),
        (
            "non_divisible_encoder_heads",
            {"encoder_overrides": {"hidden_size": 770, "num_attention_heads": 8}},
        ),
        ("even_conv_kernel", {"encoder_overrides": {"conv_kernel_size": 8}}),
        ("untied_embeddings", {"config_overrides": {"tie_word_embeddings": False}}),
        (
            "mismatched_encoder_hidden_size",
            {"decoder_overrides": {"encoder_hidden_size": 1_024}},
        ),
        (
            "invalid_hop_length",
            {"processor_overrides": {"feature_extractor": {"hop_length": 320}}},
        ),
        (
            "invalid_sampling_rate",
            {"processor_overrides": {"feature_extractor": {"sampling_rate": 24_000}}},
        ),
    ]
    for label, kwargs in cases:
        snap = _write_synthetic_checkpoint_meta(tmp_path / label, base, **kwargs)
        with pytest.raises(ValueError):
            CohereTranscribe2Config.from_checkpoint(snap)

    missing_dir = _write_synthetic_checkpoint_meta(tmp_path / "missing_key", base)
    raw = json.loads((missing_dir / "config.json").read_text())
    del raw["decoder_start_token_id"]
    (missing_dir / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        CohereTranscribe2Config.from_checkpoint(missing_dir)


@pytest.mark.parametrize(
    ("hub_name", "expected_fn"),
    [
        ("models--CohereLabs--cohere-transcribe-2.0", CohereTranscribe2Config.default_2b),
        (
            "models--CohereLabs--cohere-transcribe-2.0-nano",
            CohereTranscribe2Config.default_nano,
        ),
    ],
)
def test_config_matches_cached_snapshots(hub_name: str, expected_fn):
    snap = _cached_snapshot(hub_name)
    if snap is None:
        pytest.skip(f"{hub_name} snapshot not cached locally")
    assert CohereTranscribe2Config.from_checkpoint(snap) == expected_fn()


def test_prompt_template_rendering_and_unsupported_prompt_probe():
    assert COHERE_LANGUAGES == _EXPECTED_LANGUAGES
    tmpl = jinja2.Environment().from_string(COHERE_PROMPT_TEMPLATE)

    for lang in COHERE_LANGUAGES:
        expected_verbatim = (
            f"<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|{lang}|>"
        )
        expected_clean = (
            f"<|startofcontext|><|startoftranscript|><|pnc|><|clean|><|{lang}|>"
        )
        assert tmpl.render(language=lang, prompt=None) == expected_verbatim
        assert tmpl.render(language=lang, prompt="clean") == expected_clean
        assert tmpl.render(language=lang, prompt="CLEAN") == expected_clean
        assert tmpl.render(language=lang, prompt="custom text") == expected_verbatim

    assert (
        tmpl.render(language=None, prompt=None)
        == "<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|unklang|>"
    )
    assert (
        tmpl.render(language=None, prompt="clean")
        == "<|startofcontext|><|startoftranscript|><|pnc|><|clean|><|unklang|>"
    )
    # Helios prompt-probe sentinel must render identically to omitted prompt,
    # whereas "clean" produces a distinct mode token.
    probe = "__flare_transcription_prompt_probe_a__"
    assert tmpl.render(language="en", prompt=probe) == tmpl.render(
        language="en", prompt=None
    )
    assert tmpl.render(language="en", prompt="clean") != tmpl.render(
        language="en", prompt=None
    )
    assert tmpl.render(language=None, prompt=probe) == tmpl.render(
        language=None, prompt=None
    )
    assert tmpl.render(language=None, prompt="clean") != tmpl.render(
        language=None, prompt=None
    )
    contract_languages = build_frontend_contract()["transcription"]["languages"]
    for bad_lang in ("xx", "en-US"):
        assert bad_lang not in COHERE_LANGUAGES
        assert bad_lang not in contract_languages


def test_prompt_token_ids_match_cached_samples():
    snap = _cached_snapshot("models--CohereLabs--cohere-transcribe-2.0")
    if snap is None:
        pytest.skip("cohere-transcribe-2.0 snapshot not cached locally")
    tokenizer_path = snap / "tokenizer.json"
    samples_path = snap / "tests" / "samples.json"
    if not tokenizer_path.is_file() or not samples_path.is_file():
        pytest.skip("cached snapshot missing tokenizer.json or tests/samples.json")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tmpl = jinja2.Environment().from_string(COHERE_PROMPT_TEMPLATE)
    samples = json.loads(samples_path.read_text())["samples"]

    seen_languages: set[str] = set()
    for sample in samples:
        lang = sample["language"]
        seen_languages.add(lang)
        for mode, prompt_arg in (("verbatim", None), ("clean", "clean")):
            rendered = tmpl.render(language=lang, prompt=prompt_arg)
            encoded = tokenizer.encode(rendered, add_special_tokens=False).ids
            expected = sample["outputs"][mode]["decoder_prompt_ids"]
            assert [DECODER_START_TOKEN_ID, *encoded] == expected

    assert seen_languages == set(COHERE_LANGUAGES)


def test_dedicated_asr_contract_and_protobuf_round_trip(tmp_path: Path):
    frontend = build_frontend_contract()
    assert frontend["position_dimensions"] == 0
    assert frontend["image_preparation"] is None
    assert frontend["image_layout"] is None
    assert frontend["image_tokens"] is None
    assert frontend["rejected_tokens"] == []
    assert frontend["assistant_marker"] == ""
    assert frontend["tools"] is None
    assert frontend["reasoning"] is None
    assert frontend["prefix_boundary"] is None

    transcription = frontend["transcription"]
    assert transcription["prompt_template"] == COHERE_PROMPT_TEMPLATE
    assert transcription["translation_prompt_template"] == ""
    assert transcription["default_language"] == COHERE_DEFAULT_LANGUAGE == ""
    assert transcription["languages"] == list(COHERE_LANGUAGES)
    assert transcription["default_max_tokens_per_second"] == DEFAULT_MAX_TOKENS_PER_SECOND == 14
    assert transcription["default_max_tokens_offset"] == DEFAULT_MAX_TOKENS_OFFSET == 16

    audio_cap = build_audio_input_capacity()
    assert DEFAULT_FEATURE_SLOTS == 16
    assert audio_cap == {
        "feature_slots": DEFAULT_FEATURE_SLOTS,
        "sample_rate": 16_000,
        "channels": 1,
        "max_samples": 560_000,
        "supports_ref_text": False,
    }
    assert build_audio_input_capacity(feature_slots=4)["feature_slots"] == 4

    model_id_2b, aliases_2b = build_server_names(CohereTranscribe2Config.default_2b())
    assert model_id_2b == "CohereLabs/cohere-transcribe-2.0"
    assert "Cohere Transcribe 2" in aliases_2b
    assert "cohere-transcribe-2-2b" in aliases_2b

    model_id_nano, aliases_nano = build_server_names(CohereTranscribe2Config.default_nano())
    assert model_id_nano == "CohereLabs/cohere-transcribe-2.0-nano"
    assert "Cohere Transcribe 2 Nano" in aliases_nano
    assert "cohere-transcribe-2-nano" in aliases_nano

    missing_assets_dir = tmp_path / "no_tokenizer"
    missing_assets_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        runtime_assets(missing_assets_dir)

    tok_dir = tmp_path / "with_tokenizer"
    tok_dir.mkdir()
    _write_minimal_tokenizer(tok_dir)
    assets = runtime_assets(tok_dir)
    assert set(assets.keys()) == {"tokenizer"}
    fe_settings = build_frontend_settings(tok_dir)
    assert fe_settings["prompt_encoder"] == PromptEncoder.PROMPT_RAW_TEXT
    assert fe_settings["eos_token_ids"] == [EOS_TOKEN_ID]
    assert 1 <= len(set(fe_settings["eos_token_ids"])) <= 8

    default_params = CohereTranscribe2Parameters()
    assert default_params.max_concurrency == 8
    assert default_params.max_concurrency_limit == 16 == MAX_CONCURRENCY_LIMIT
    for valid_concurrency in (1, 4, 16):
        assert CohereTranscribe2Parameters(max_concurrency=valid_concurrency).max_concurrency == valid_concurrency
    for bad_concurrency in (0, 17, True):
        with pytest.raises(ValueError):
            CohereTranscribe2Parameters(max_concurrency=bad_concurrency)
    for bad_limit in (0, 17):
        with pytest.raises(ValueError):
            CohereTranscribe2Parameters(max_concurrency_limit=bad_limit)
    with pytest.raises(ValueError):
        CohereTranscribe2Parameters(prefill_chunk=0)

    default_prep = PreparationConfig()
    assert default_prep.max_active == 8
    assert default_prep.feature_slots == 16
    assert PreparationConfig(max_active=1).max_active == 1
    assert PreparationConfig(max_active=16).max_active == 16
    for bad_active in (0, 17, True):
        with pytest.raises(ValueError):
            PreparationConfig(max_active=bad_active)
    with pytest.raises(ValueError):
        PreparationConfig(feature_slots=0)
    with pytest.raises(ValueError):
        PreparationConfig(prefill_chunk=0)
    with pytest.raises(ValueError):
        PreparationConfig(max_context=100)
    with pytest.raises(ValueError):
        PreparationConfig(prefill_chunk=MAX_CONTEXT_TOKENS + 1)

    assert decode_batch_capacities(1) == (1,)
    assert decode_batch_capacities(3) == (1, 2, 3)
    assert decode_batch_capacities(8) == (1, 2, 4, 6, 8)
    assert decode_batch_capacities(16) == (1, 2, 4, 6, 8, 16)
    for bad_cap in (0, 17, True):
        with pytest.raises(ValueError):
            decode_batch_capacities(bad_cap)

    signatures = _make_signatures()
    for cfg in (
        CohereTranscribe2Config.default_2b(),
        CohereTranscribe2Config.default_nano(),
    ):
        pages = MAX_CONTEXT_TOKENS // PAGE_TOKENS
        kv_pages = torch.zeros((pages, 1024), dtype=torch.uint8)
        buffers = {
            "state_pool": torch.zeros((2, 512), dtype=torch.uint8),
            "request_pending_token": torch.zeros((1,), dtype=torch.int32),
        }
        contract_dict = build_model_contract(
            cfg,
            signatures=signatures,
            buffers=buffers,
            kv_pages=kv_pages,
        )
        msg = json_format.ParseDict(
            contract_dict, p.ModelContract(), ignore_unknown_fields=False
        )
        assert msg.audio_input.sample_rate == 16_000
        assert msg.audio_input.channels == 1
        assert msg.audio_input.max_samples == 560_000
        assert msg.audio_input.feature_slots == 16
        assert msg.audio_input.supports_ref_text is False
        assert msg.frontend.position_dimensions == 0
        assert len(msg.frontend.rejected_tokens) == 0
        assert len(msg.frontend.message_end_markers) == 0
        assert msg.frontend.assistant_marker == ""
        assert not msg.frontend.HasField("tools")
        assert not msg.frontend.HasField("reasoning")
        assert not msg.frontend.HasField("prefix_boundary")
        assert not msg.frontend.HasField("speech")
        assert not msg.frontend.HasField("reasoning_effort")
        assert not msg.frontend.HasField("image_preparation")
        assert not msg.frontend.HasField("image_layout")
        assert not msg.frontend.HasField("image_tokens")
        assert not msg.frontend.HasField("encode")
        assert msg.frontend.transcription.translation_prompt_template == ""
        assert msg.frontend.transcription.default_language == ""
        assert list(msg.frontend.transcription.languages) == list(COHERE_LANGUAGES)
        assert msg.frontend.transcription.default_max_tokens_per_second == 14
        assert msg.frontend.transcription.default_max_tokens_offset == 16
        expected_batches = decode_batch_capacities(DEFAULT_MAX_CONCURRENCY)
        assert len(msg.graphs) == 5 * len(expected_batches) + 2
        kinds = {graph.kind for graph in msg.graphs}
        assert {
            p.INIT,
            p.RESTORE,
            p.SNAPSHOT,
            p.RESUME,
            p.AUDIO_ENCODE,
            p.PREFILL,
            p.DECODE,
        }.issubset(kinds)
        prefill_graphs = [g for g in msg.graphs if g.kind == p.PREFILL]
        assert len(prefill_graphs) == 1
        assert prefill_graphs[0].graph == f"prefill_{PREFILL_CHUNK_TOKENS}"
        assert signatures[prefill_graphs[0].graph].batch_capacity == 1
        decode_graphs = [g for g in msg.graphs if g.kind == p.DECODE]
        assert {g.graph for g in decode_graphs} == {
            f"decode_{b}" for b in expected_batches
        }
        assert {signatures[g.graph].batch_capacity for g in decode_graphs} == set(
            expected_batches
        )
        for b in expected_batches:
            batch_kinds = {
                g.kind for g in msg.graphs if signatures[g.graph].batch_capacity == b
            }
            assert {p.INIT, p.RESTORE, p.SNAPSHOT, p.RESUME, p.DECODE}.issubset(
                batch_kinds
            )

    # Verify alternate concurrency settings emit all five lifecycle/decode graphs per batch.
    cfg_nano = CohereTranscribe2Config.default_nano()
    for max_active, expected_graphs in ((1, 7), (8, 27), (16, 32)):
        pages = MAX_CONTEXT_TOKENS // PAGE_TOKENS
        alt_signatures = _make_signatures(max_active)
        contract_dict = build_model_contract(
            cfg_nano,
            signatures=alt_signatures,
            buffers={
                "state_pool": torch.zeros((2, 512), dtype=torch.uint8),
                "request_pending_token": torch.zeros((1,), dtype=torch.int32),
            },
            kv_pages=torch.zeros((pages, 1024), dtype=torch.uint8),
        )
        msg = json_format.ParseDict(
            contract_dict, p.ModelContract(), ignore_unknown_fields=False
        )
        batches = decode_batch_capacities(max_active)
        assert len(msg.graphs) == expected_graphs == 5 * len(batches) + 2
        for b in batches:
            batch_kinds = {
                g.kind for g in msg.graphs if alt_signatures[g.graph].batch_capacity == b
            }
            assert {p.INIT, p.RESTORE, p.SNAPSHOT, p.RESUME, p.DECODE}.issubset(
                batch_kinds
            )


def test_audio_geometry_and_output_token_bounds():
    expected_geometry = [
        (0, 0, 0),
        (16, 0, 0),
        (160, 1, 1),
        (400, 2, 1),
        (16_000, 100, 13),
        (160_320, 1_002, 126),
        (560_000, COHERE_MAX_MEL_FRAMES, COHERE_MAX_ENCODER_FRAMES),
    ]
    for num_samples, expected_mel, expected_enc in expected_geometry:
        mel = mel_frame_count(num_samples)
        assert mel == expected_mel
        assert subsampled_frame_count(mel) == expected_enc

    assert COHERE_MIN_SAMPLES == 16
    assert COHERE_MAX_SAMPLES == 560_000
    assert COHERE_NUM_MEL_BINS == 128
    assert COHERE_MAX_MEL_FRAMES == 3_500
    assert COHERE_MAX_ENCODER_FRAMES == 438
    with pytest.raises(ValueError):
        mel_frame_count(-1)
    with pytest.raises(ValueError):
        subsampled_frame_count(10, stride=0)

    assert max_generated_tokens_for_duration(16 / 16_000) == 17
    assert max_generated_tokens_for_duration(1.0) == 30
    assert max_generated_tokens_for_duration(10.0) == 156
    assert max_generated_tokens_for_duration(35.0) == 506
    assert 6 + max_generated_tokens_for_duration(35.0) <= MAX_GENERATION_TOKENS
    assert 6 + max_generated_tokens_for_duration(35.0) <= MAX_CONTEXT_TOKENS


def test_weight_key_mapping_and_ignored_keys():
    assert len(expected_core_weight_keys(CohereTranscribe2Config.default_2b())) == 1_792
    assert len(expected_core_weight_keys(CohereTranscribe2Config.default_nano())) == 904

    assert is_ignored_checkpoint_key("aux_ctc.heads.8.net.1.weight")
    assert is_ignored_checkpoint_key("preprocessor.featurizer.window")
    assert not is_ignored_checkpoint_key("encoder.final_norm.weight")
    assert not is_ignored_checkpoint_key("transf_decoder._decoder.final_norm.weight")


def test_synthetic_loader_negative_controls_and_forward_smoke(tmp_path: Path):
    cfg = _tiny_config()
    good_dir = _save_synthetic_safetensors(tmp_path / "good", cfg)
    max_ctx = 64
    prefill_seq_len = 9

    encoder, decoder, weights_bytes = load_cohere_transcribe_2_from_safetensors(
        good_dir,
        cfg,
        device="cpu",
        max_ctx=max_ctx,
        prefill_seq_len=prefill_seq_len,
        dtype=torch.float32,
    )
    assert weights_bytes > 0

    dropped_dir = _save_synthetic_safetensors(
        tmp_path / "missing", cfg, drop_key="encoder.final_norm.weight"
    )
    with pytest.raises(ValueError, match="missing"):
        load_cohere_transcribe_2_from_safetensors(
            dropped_dir,
            cfg,
            device="cpu",
            max_ctx=max_ctx,
            prefill_seq_len=prefill_seq_len,
            dtype=torch.float32,
        )

    extra_dir = _save_synthetic_safetensors(
        tmp_path / "extra",
        cfg,
        extra_tensors={"encoder.unexpected.weight": torch.zeros((4,), dtype=torch.float32)},
    )
    with pytest.raises(ValueError, match="unexpected"):
        load_cohere_transcribe_2_from_safetensors(
            extra_dir,
            cfg,
            device="cpu",
            max_ctx=max_ctx,
            prefill_seq_len=prefill_seq_len,
            dtype=torch.float32,
        )

    bad_shape_dir = _save_synthetic_safetensors(
        tmp_path / "bad_shape",
        cfg,
        override_shapes={"encoder.final_norm.weight": (cfg.encoder.hidden_size + 1,)},
    )
    with pytest.raises(ValueError, match="shape"):
        load_cohere_transcribe_2_from_safetensors(
            bad_shape_dir,
            cfg,
            device="cpu",
            max_ctx=max_ctx,
            prefill_seq_len=prefill_seq_len,
            dtype=torch.float32,
        )

    # Edge 16-sample clip yields finite outputs despite 0 mel frames.
    short_wave = torch.randn((1, COHERE_MAX_SAMPLES), dtype=torch.float32) * 0.1
    short_len = torch.tensor([16], dtype=torch.int32)
    short_mem, short_enc_len = encoder(short_wave, short_len)
    assert short_mem.shape == (1, COHERE_MAX_ENCODER_FRAMES, cfg.decoder.hidden_size)
    assert int(short_enc_len.item()) == 0
    assert torch.isfinite(short_mem).all()

    # Tail samples beyond audio_length must not influence encoder memory or cross-KV.
    valid_samples = 1_600
    wave_a = torch.randn((1, COHERE_MAX_SAMPLES), dtype=torch.float32) * 0.1
    wave_b = wave_a.clone()
    wave_b[:, valid_samples:] = 999.0
    audio_len = torch.tensor([valid_samples], dtype=torch.int32)
    mem_a, enc_len_a = encoder(wave_a, audio_len)
    mem_b, enc_len_b = encoder(wave_b, audio_len)
    assert int(enc_len_a.item()) == int(enc_len_b.item()) == subsampled_frame_count(
        mel_frame_count(valid_samples)
    )
    assert torch.equal(mem_a, mem_b)

    cross_k, cross_v = decoder.project_cross_kv(mem_a)
    assert cross_k.shape == (
        1,
        cfg.decoder.num_hidden_layers,
        cfg.decoder.num_attention_heads,
        COHERE_MAX_ENCODER_FRAMES,
        cfg.decoder.head_dim,
    )
    assert cross_v.shape == cross_k.shape
    assert torch.isfinite(cross_k).all()
    assert torch.isfinite(cross_v).all()

    self_k = torch.zeros(
        (
            cfg.decoder.num_hidden_layers,
            1,
            cfg.decoder.num_key_value_heads,
            max_ctx + 1,
            cfg.decoder.head_dim,
        ),
        dtype=torch.float32,
    )
    self_v = torch.zeros_like(self_k)
    seq_tokens = torch.tensor([1, 7, 4, 5, 10, 12, 0, 0, 0], dtype=torch.int64)
    prefill_logits = decoder.prefill(
        seq_tokens,
        self_k,
        self_v,
        cross_k[0],
        cross_v[0],
        enc_len_a,
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([6], dtype=torch.int64),
        active=torch.tensor([True]),
    )
    assert prefill_logits.shape == (1, cfg.vocab_size)
    assert torch.isfinite(prefill_logits).all()

    decode_logits = decoder.decode(
        torch.tensor([12], dtype=torch.int64),
        self_k,
        self_v,
        cross_k[0],
        cross_v[0],
        enc_len_a,
        torch.tensor([6], dtype=torch.int64),
        active=torch.tensor([True]),
    )
    assert decode_logits.shape == (1, cfg.vocab_size)
    assert torch.isfinite(decode_logits).all()

    # Inactive prefill and decode must leave all live KV slots [0, max_ctx) bit-identical.
    live_k_before = self_k[:, :, :, :max_ctx, :].clone()
    live_v_before = self_v[:, :, :, :max_ctx, :].clone()
    decoder.prefill(
        seq_tokens,
        self_k,
        self_v,
        cross_k[0],
        cross_v[0],
        enc_len_a,
        torch.tensor([7], dtype=torch.int64),
        torch.tensor([4], dtype=torch.int64),
        active=torch.tensor([False]),
    )
    assert torch.equal(self_k[:, :, :, :max_ctx, :], live_k_before)
    assert torch.equal(self_v[:, :, :, :max_ctx, :], live_v_before)

    decoder.decode(
        torch.tensor([15], dtype=torch.int64),
        self_k,
        self_v,
        cross_k[0],
        cross_v[0],
        enc_len_a,
        torch.tensor([7], dtype=torch.int64),
        active=torch.tensor([False]),
    )
    assert torch.equal(self_k[:, :, :, :max_ctx, :], live_k_before)
    assert torch.equal(self_v[:, :, :, :max_ctx, :], live_v_before)


def test_batched_multi_slot_prefill_and_decode_parity_and_isolation(tmp_path: Path):
    cfg = _tiny_config()
    ckpt_dir = _save_synthetic_safetensors(tmp_path / "multi_slot", cfg)
    max_ctx = 64
    prefill_seq_len = 10

    encoder, decoder, _ = load_cohere_transcribe_2_from_safetensors(
        ckpt_dir,
        cfg,
        device="cpu",
        max_ctx=max_ctx,
        prefill_seq_len=prefill_seq_len,
        dtype=torch.float32,
    )

    gen = torch.Generator().manual_seed(23)
    valid_samples_a = 1_600
    valid_samples_b = 4_800
    wave_a = torch.randn((1, COHERE_MAX_SAMPLES), generator=gen, dtype=torch.float32) * 0.1
    wave_b = torch.randn((1, COHERE_MAX_SAMPLES), generator=gen, dtype=torch.float32) * 0.1
    mem_a, enc_len_a = encoder(wave_a, torch.tensor([valid_samples_a], dtype=torch.int32))
    mem_b, enc_len_b = encoder(wave_b, torch.tensor([valid_samples_b], dtype=torch.int32))
    assert int(enc_len_a.item()) == 2
    assert int(enc_len_b.item()) == 4
    assert int(enc_len_a.item()) != int(enc_len_b.item())
    ck_a, cv_a = decoder.project_cross_kv(mem_a)
    ck_b, cv_b = decoder.project_cross_kv(mem_b)

    prompt_a = torch.tensor([1, 7, 4, 5, 11, 0, 0, 0, 0, 0], dtype=torch.int64)
    prompt_len_a = 5
    steps_a = (13, 17, 19)

    prompt_b = torch.tensor([1, 8, 6, 9, 10, 12, 14, 15, 0, 0], dtype=torch.int64)
    prompt_len_b = 8
    steps_b = (21, 23, 25)

    def _run_single_slot_ref(
        prompt: torch.Tensor,
        prompt_len: int,
        decode_tokens: tuple[int, ...],
        ck: torch.Tensor,
        cv: torch.Tensor,
        enc_len: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        ref_k = torch.zeros(
            (
                cfg.decoder.num_hidden_layers,
                1,
                cfg.decoder.num_key_value_heads,
                max_ctx + 1,
                cfg.decoder.head_dim,
            ),
            dtype=torch.float32,
        )
        ref_v = torch.zeros_like(ref_k)
        ref_pos = torch.zeros((1,), dtype=torch.int64)
        p_logits = decoder.prefill(
            prompt,
            ref_k,
            ref_v,
            ck[0],
            cv[0],
            enc_len,
            ref_pos,
            torch.tensor([prompt_len], dtype=torch.int64),
            active=torch.tensor([True]),
        )
        ref_pos[0] = prompt_len
        d_logits: list[torch.Tensor] = []
        for tok in decode_tokens:
            logits = decoder.decode(
                torch.tensor([tok], dtype=torch.int64),
                ref_k,
                ref_v,
                ck[0],
                cv[0],
                enc_len,
                ref_pos,
                active=torch.tensor([True]),
            )
            d_logits.append(logits)
            ref_pos[0] += 1
        return p_logits, d_logits

    ref_prefill_a, ref_decode_a = _run_single_slot_ref(
        prompt_a, prompt_len_a, steps_a, ck_a, cv_a, enc_len_a
    )
    ref_prefill_b, ref_decode_b = _run_single_slot_ref(
        prompt_b, prompt_len_b, steps_b, ck_b, cv_b, enc_len_b
    )

    record_slots = 4
    slot_arange = torch.arange(record_slots, dtype=torch.int64)
    self_k = torch.zeros(
        (
            cfg.decoder.num_hidden_layers,
            record_slots,
            cfg.decoder.num_key_value_heads,
            max_ctx + 1,
            cfg.decoder.head_dim,
        ),
        dtype=torch.float32,
    )
    self_v = torch.zeros_like(self_k)
    pos_cursor = torch.zeros((record_slots,), dtype=torch.int64)

    batched_prefill_a = decoder.prefill(
        prompt_a,
        self_k,
        self_v,
        ck_a[0],
        cv_a[0],
        enc_len_a,
        pos_cursor,
        torch.tensor([prompt_len_a], dtype=torch.int64),
        slot=torch.tensor([0], dtype=torch.int64),
        active=torch.tensor([True]),
    )
    pos_cursor[0] = prompt_len_a
    assert torch.allclose(batched_prefill_a, ref_prefill_a, atol=1e-5)

    batched_prefill_b = decoder.prefill(
        prompt_b,
        self_k,
        self_v,
        ck_b[0],
        cv_b[0],
        enc_len_b,
        pos_cursor,
        torch.tensor([prompt_len_b], dtype=torch.int64),
        slot=torch.tensor([2], dtype=torch.int64),
        active=torch.tensor([True]),
    )
    pos_cursor[2] = prompt_len_b
    assert torch.allclose(batched_prefill_b, ref_prefill_b, atol=1e-5)

    # Inactive prefill targeting a live slot must leave both live and sacrificial KV bit-identical.
    slot0_k_before = self_k[:, 0].clone()
    slot0_v_before = self_v[:, 0].clone()
    decoder.prefill(
        prompt_b,
        self_k,
        self_v,
        ck_b[0],
        cv_b[0],
        enc_len_b,
        pos_cursor,
        torch.tensor([prompt_len_b], dtype=torch.int64),
        slot=torch.tensor([0], dtype=torch.int64),
        active=torch.tensor([False]),
    )
    assert torch.equal(self_k[:, 0], slot0_k_before)
    assert torch.equal(self_v[:, 0], slot0_v_before)

    # Rows 0 and 1 run permuted slots 2 and 0 while inactive padding rows 2 and 3 alias slot 0.
    slots = torch.tensor([2, 0, 0, 0], dtype=torch.int64)
    active = torch.tensor([True, True, False, False], dtype=torch.bool)
    batch_ck = torch.cat([ck_b, ck_a, ck_a, ck_a], dim=0)
    batch_cv = torch.cat([cv_b, cv_a, cv_a, cv_a], dim=0)
    batch_enc_len = torch.cat([enc_len_b, enc_len_a, enc_len_a, enc_len_a], dim=0)

    for step_idx in range(3):
        match_bs = (slot_arange.unsqueeze(1) == slots.unsqueeze(0)) & active.unsqueeze(0)
        slot_active = match_bs.any(dim=1)
        slot_row_idx = match_bs.to(torch.int64).argmax(dim=1)
        tok = torch.tensor([steps_b[step_idx], steps_a[step_idx], 0, 0], dtype=torch.int64)
        cur_pos = pos_cursor.index_select(0, slots)

        logits = decoder.decode(
            tok,
            self_k,
            self_v,
            batch_ck,
            batch_cv,
            batch_enc_len,
            cur_pos,
            slots=slots,
            slot_active=slot_active,
            slot_row_idx=slot_row_idx,
            active=active,
        )
        assert torch.allclose(logits[0:1], ref_decode_b[step_idx], atol=1e-5)
        assert torch.allclose(logits[1:2], ref_decode_a[step_idx], atol=1e-5)
        for unused_slot in (1, 3):
            assert self_k[:, unused_slot].abs().max().item() == 0.0
            assert self_v[:, unused_slot].abs().max().item() == 0.0
        pos_cursor = torch.where(slot_active, pos_cursor + 1, pos_cursor)

    # Inactive padding rows targeting live slot 0 must not mutate slot 0 when only slot 2 is active.
    slot0_k_before = self_k[:, 0].clone()
    slot0_v_before = self_v[:, 0].clone()
    only_slot2_active = torch.tensor([True, False, False, False], dtype=torch.bool)
    match_bs = (slot_arange.unsqueeze(1) == slots.unsqueeze(0)) & only_slot2_active.unsqueeze(0)
    slot_active = match_bs.any(dim=1)
    slot_row_idx = match_bs.to(torch.int64).argmax(dim=1)
    decoder.decode(
        torch.tensor([29, 31, 33, 35], dtype=torch.int64),
        self_k,
        self_v,
        batch_ck,
        batch_cv,
        batch_enc_len,
        pos_cursor.index_select(0, slots),
        slots=slots,
        slot_active=slot_active,
        slot_row_idx=slot_row_idx,
        active=only_slot2_active,
    )
    assert torch.equal(self_k[:, 0], slot0_k_before)
    assert torch.equal(self_v[:, 0], slot0_v_before)
