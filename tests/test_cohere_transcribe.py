# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, config, prompt, audio geometry, and loader tests for Cohere Transcribe 2."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import jinja2
import pytest
import torch
from google.protobuf import json_format
from ignition.components.capacity import request_capacity
from ignition.components.state import StateStorage
from ignition.declaration import RankCosts
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, plan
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
    _commit_audio_encode_state,
    _run_prefill_step,
    _run_restore_step,
    _run_resume_step,
    _run_snapshot_step,
    build_audio_input_capacity,
    build_frontend_contract,
    build_frontend_settings,
    build_model_contract,
    build_server_names,
    cohere_state_layout,
    expected_input_buffer_shapes,
    expected_kv_page_maximum,
    expected_state_row_capacity,
    runtime_assets,
)
from hyperflare_audio_recipes.recipes.cohere_transcribe_2.config import (
    CohereDecoderConfig,
    CohereEncoderConfig,
    CohereTranscribe2Config,
)
from hyperflare_audio_recipes.recipes.cohere_transcribe_2.model import (
    CohereAudioEncoder,
    CohereTextDecoder,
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
    COHERE_MIN_SIGNAL_SAMPLES,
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
    KV_PAGE_BYTES,
    MAX_CONCURRENCY_LIMIT,
    MAX_CONTEXT_TOKENS,
    MAX_GENERATION_TOKENS,
    PAGE_TOKENS,
    PREFILL_CHUNK_TOKENS,
    RECIPE_2B,
    RECIPE_NANO,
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


def _cached_snapshot(hub_name: str, revision: str) -> Path | None:
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        base = Path(hub_cache)
    else:
        hf_home = os.environ.get("HF_HOME")
        base = Path(hf_home) / "hub" if hf_home else Path.home() / ".cache/huggingface/hub"
    candidate = base / hub_name / "snapshots" / revision
    return candidate if candidate.is_dir() else None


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


def _make_signatures(
    max_active: int = DEFAULT_MAX_CONCURRENCY,
    *,
    prefill_chunk: int = PREFILL_CHUNK_TOKENS,
) -> dict[str, GraphSignature]:
    init_inputs = ("row_slot_ids", "row_generations", "live_rows")
    state_cmd_inputs = (
        "state_request_slots",
        "state_source_slots",
        "state_destination_slots",
        "state_operation",
        "state_expected_consumed",
        "state_num_ops",
    )
    restore_inputs = state_cmd_inputs
    snapshot_inputs = (*init_inputs, *state_cmd_inputs)
    prefill_name = f"prefill_{prefill_chunk}"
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
            token_capacity=prefill_chunk,
            inputs=PREFILL_INPUTS,
        ),
    }
    for b in decode_batch_capacities(max_active):
        signatures[f"init_{b}"] = GraphSignature(
            kind="init", batch_capacity=b, token_capacity=1, inputs=init_inputs
        )
        signatures[f"restore_{b}"] = GraphSignature(
            kind="restore", batch_capacity=b, token_capacity=1, inputs=restore_inputs
        )
        signatures[f"snapshot_{b}"] = GraphSignature(
            kind="snapshot", batch_capacity=b, token_capacity=1, inputs=snapshot_inputs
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
    assert costs_2b.graph_bytes > costs_nano.graph_bytes
    assert costs_2b.page_bytes == costs_nano.page_bytes == KV_PAGE_BYTES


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
        (
            "even_subsampling_kernel",
            {"encoder_overrides": {"subsampling_conv_kernel_size": 2}},
        ),
        (
            "unsupported_subsampling_factor",
            {"encoder_overrides": {"subsampling_factor": 4}},
        ),
        (
            "unsupported_encoder_act",
            {"encoder_overrides": {"hidden_act": "gelu"}},
        ),
        (
            "unsupported_subsampling_act",
            {"encoder_overrides": {"subsampling_act": "relu"}},
        ),
        (
            "unsupported_decoder_act",
            {"decoder_overrides": {"hidden_act": "gelu"}},
        ),
        (
            "unsupported_num_mel_bins",
            {"encoder_overrides": {"num_mel_bins": 80}},
        ),
    ]
    for label, kwargs in cases:
        snap = _write_synthetic_checkpoint_meta(tmp_path / label, base, **kwargs)
        with pytest.raises(ValueError):
            CohereTranscribe2Config.from_checkpoint(snap)

    for bad_name, bad_val in (("nan", float("nan")), ("inf", float("inf"))):
        for field_name in ("rms_norm_eps", "feed_forward_residual_scale"):
            snap = _write_synthetic_checkpoint_meta(
                tmp_path / f"enc_{field_name}_{bad_name}",
                base,
                encoder_overrides={field_name: bad_val},
            )
            with pytest.raises(ValueError):
                CohereTranscribe2Config.from_checkpoint(snap)
        snap = _write_synthetic_checkpoint_meta(
            tmp_path / f"enc_rope_{bad_name}",
            base,
            encoder_overrides={"rope_parameters": {"rope_type": "default", "rope_theta": bad_val}},
        )
        with pytest.raises(ValueError):
            CohereTranscribe2Config.from_checkpoint(snap)
        snap = _write_synthetic_checkpoint_meta(
            tmp_path / f"dec_eps_{bad_name}",
            base,
            decoder_overrides={"rms_norm_eps": bad_val},
        )
        with pytest.raises(ValueError):
            CohereTranscribe2Config.from_checkpoint(snap)
        snap = _write_synthetic_checkpoint_meta(
            tmp_path / f"dec_rope_{bad_name}",
            base,
            decoder_overrides={"rope_parameters": {"rope_type": "default", "rope_theta": bad_val}},
        )
        with pytest.raises(ValueError):
            CohereTranscribe2Config.from_checkpoint(snap)

        for kw in (
            {"rms_norm_eps": bad_val},
            {"rope_theta": bad_val},
            {"feed_forward_residual_scale": bad_val},
        ):
            with pytest.raises(ValueError):
                CohereEncoderConfig(
                    hidden_size=128,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    intermediate_size=256,
                    **kw,
                )
        for kw in ({"rms_norm_eps": bad_val}, {"rope_theta": bad_val}):
            with pytest.raises(ValueError):
                CohereDecoderConfig(
                    hidden_size=128,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=32,
                    intermediate_size=256,
                    encoder_hidden_size=128,
                    **kw,
                )

    missing_dir = _write_synthetic_checkpoint_meta(tmp_path / "missing_key", base)
    raw = json.loads((missing_dir / "config.json").read_text())
    del raw["decoder_start_token_id"]
    (missing_dir / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        CohereTranscribe2Config.from_checkpoint(missing_dir)


def test_cached_snapshot_selects_pinned_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    hub_name = "models--CohereLabs--cohere-transcribe-2.0-nano"
    snapshots_root = tmp_path / hub_name / "snapshots"
    earlier = snapshots_root / "0000_earlier"
    pinned = snapshots_root / _PINNED_REV_NANO
    earlier.mkdir(parents=True)
    pinned.mkdir(parents=True)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert _cached_snapshot(hub_name, _PINNED_REV_NANO) == pinned

    other_cache = tmp_path / "unpinned_only"
    (other_cache / hub_name / "snapshots" / "0000_earlier").mkdir(parents=True)
    monkeypatch.setenv("HF_HUB_CACHE", str(other_cache))
    assert _cached_snapshot(hub_name, _PINNED_REV_NANO) is None


@pytest.mark.parametrize(
    ("hub_name", "revision", "expected_fn"),
    [
        (
            "models--CohereLabs--cohere-transcribe-2.0",
            _PINNED_REV_2B,
            CohereTranscribe2Config.default_2b,
        ),
        (
            "models--CohereLabs--cohere-transcribe-2.0-nano",
            _PINNED_REV_NANO,
            CohereTranscribe2Config.default_nano,
        ),
    ],
)
def test_config_matches_cached_snapshots(hub_name: str, revision: str, expected_fn):
    snap = _cached_snapshot(hub_name, revision)
    if snap is None:
        pytest.skip(f"{hub_name} revision {revision} snapshot not cached locally")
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
    snap = _cached_snapshot("models--CohereLabs--cohere-transcribe-2.0", _PINNED_REV_2B)
    if snap is None:
        pytest.skip("cohere-transcribe-2.0 pinned snapshot not cached locally")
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
    for valid_chunk in (64, 512):
        assert CohereTranscribe2Parameters(prefill_chunk=valid_chunk).prefill_chunk == valid_chunk
        assert PreparationConfig(prefill_chunk=valid_chunk).prefill_chunk == valid_chunk
    for bad_chunk in (0, 32, 96, 576, True):
        with pytest.raises(ValueError):
            CohereTranscribe2Parameters(prefill_chunk=bad_chunk)
        with pytest.raises(ValueError):
            PreparationConfig(prefill_chunk=bad_chunk)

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
        state_row_bytes = cohere_state_layout(cfg).row_bytes
        kv_pages = torch.zeros((pages, KV_PAGE_BYTES), dtype=torch.uint8)
        buffers = {
            "state_pool": torch.zeros((2, state_row_bytes), dtype=torch.uint8),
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
        assert msg.cache.regions[0].storage.nbytes == state_row_bytes
        assert msg.cache.regions[0].storage.stride == state_row_bytes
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
        state_row_bytes = cohere_state_layout(cfg_nano).row_bytes
        contract_dict = build_model_contract(
            cfg_nano,
            signatures=alt_signatures,
            buffers={
                "state_pool": torch.zeros((2, state_row_bytes), dtype=torch.uint8),
                "request_pending_token": torch.zeros((1,), dtype=torch.int32),
            },
            kv_pages=torch.zeros((pages, KV_PAGE_BYTES), dtype=torch.uint8),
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


def test_input_buffer_geometry_covers_all_concurrency_settings():
    cfg_nano = CohereTranscribe2Config.default_nano()
    pages_per_seq = MAX_CONTEXT_TOKENS // PAGE_TOKENS
    dtypes = {
        "row_slot_ids": torch.int32,
        "row_generations": torch.int64,
        "live_rows": torch.int32,
        "query_lengths": torch.int32,
        "sample_enabled": torch.int32,
        "token_ids": torch.int32,
        "audio_feature_slots": torch.int32,
        "page_tables": torch.int32,
        "audio_tensor": torch.float32,
        "audio_length": torch.int32,
        "audio_feature_slot": torch.int32,
        "audio_slot": torch.int32,
        "audio_generation": torch.int64,
        "state_request_slots": torch.int64,
        "state_source_slots": torch.int64,
        "state_destination_slots": torch.int64,
        "state_operation": torch.int32,
        "state_expected_consumed": torch.int64,
        "state_num_ops": torch.int32,
    }
    for cfg in (
        CohereTranscribe2Config.default_2b(),
        CohereTranscribe2Config.default_nano(),
    ):
        for max_active in range(1, MAX_CONCURRENCY_LIMIT + 1):
            required_alias_bytes = (
                expected_state_row_capacity(max_active) * cohere_state_layout(cfg).row_bytes
                + 8 * 1024 * 1024
            )
            kv_page_max = expected_kv_page_maximum(cfg, max_active)
            assert kv_page_max * KV_PAGE_BYTES >= required_alias_bytes
            assert kv_page_max >= max_active * math.ceil(8192 / PAGE_TOKENS)
            assert kv_page_max >= 4096
    for prefill_chunk in (64, 512):
        for max_active in range(1, MAX_CONCURRENCY_LIMIT + 1):
            rec_slots = request_capacity(max_active)
            state_row_capacity = expected_state_row_capacity(max_active)
            assert state_row_capacity == max_active + 1
            assert state_row_capacity - (max_active + 1) == 0
            shapes = expected_input_buffer_shapes(
                max_active,
                prefill_chunk=prefill_chunk,
            )
            buffers = {
                name: torch.zeros(shape, dtype=dtypes[name])
                for name, shape in shapes.items()
            }
            buffers["state_pool"] = torch.zeros(
                (state_row_capacity, cohere_state_layout(cfg_nano).row_bytes),
                dtype=torch.uint8,
            )
            buffers["request_pending_token"] = torch.zeros((rec_slots,), dtype=torch.int32)
            kv_pages = torch.zeros((max_active * pages_per_seq, KV_PAGE_BYTES), dtype=torch.uint8)
            signatures = _make_signatures(max_active, prefill_chunk=prefill_chunk)
            contract_dict = build_model_contract(
                cfg_nano,
                signatures=signatures,
                buffers=buffers,
                kv_pages=kv_pages,
            )
            msg = json_format.ParseDict(
                contract_dict, p.ModelContract(), ignore_unknown_fields=False
            )
            for graph in msg.graphs:
                for binding in graph.inputs:
                    assert binding.buffer in buffers, (
                        f"missing buffer {binding.buffer!r} for max_active={max_active} "
                        f"prefill_chunk={prefill_chunk}"
                    )
                    tensor = buffers[binding.buffer]
                    elements = tensor.numel()
                    width = tensor.shape[-1] if tensor.ndim >= 2 else 1
                    if binding.indexing in (p.SUBMISSION_ROW, p.REQUEST_ROW, p.ACTIVE_ROW):
                        assert elements >= rec_slots * width, (
                            f"max_active={max_active} prefill_chunk={prefill_chunk} "
                            f"graph={graph.graph} buffer={binding.buffer} "
                            f"elements={elements} < {rec_slots} * {width}"
                        )
                    if binding.source == p.PAGE_TABLE:
                        assert width >= pages_per_seq, (
                            f"max_active={max_active} prefill_chunk={prefill_chunk} "
                            f"graph={graph.graph} buffer={binding.buffer} "
                            f"width={width} < {pages_per_seq}"
                        )


def test_decode_duplicate_slots_without_explicit_slot_maps(tmp_path: Path):
    cfg = _tiny_config()
    ckpt_dir = _save_synthetic_safetensors(tmp_path / "dup_decode", cfg)
    max_ctx = 64
    _, decoder, _ = load_cohere_transcribe_2_from_safetensors(
        ckpt_dir,
        cfg,
        device="cpu",
        max_ctx=max_ctx,
        prefill_seq_len=16,
        dtype=torch.float32,
    )
    gen = torch.Generator().manual_seed(41)
    cross_k = torch.randn(
        (2, cfg.decoder.num_hidden_layers, cfg.decoder.num_attention_heads, COHERE_MAX_ENCODER_FRAMES, cfg.decoder.head_dim),
        generator=gen,
        dtype=torch.float32,
    )
    cross_v = torch.randn_like(cross_k)
    enc_len = torch.tensor([8, 8], dtype=torch.int64)
    tok = torch.tensor([5, 9], dtype=torch.int64)
    pos = torch.tensor([3, 3], dtype=torch.int64)
    slots = torch.tensor([0, 0], dtype=torch.int64)
    active = torch.tensor([True, False], dtype=torch.bool)

    rec_slots = 4
    slot_arange = torch.arange(rec_slots, dtype=torch.int64)
    match_bs = (slot_arange.unsqueeze(1) == slots.unsqueeze(0)) & active.unsqueeze(0)
    explicit_slot_active = match_bs.any(dim=1)
    explicit_slot_row_idx = match_bs.to(torch.int64).argmax(dim=1)

    base_k = torch.zeros(
        (cfg.decoder.num_hidden_layers, rec_slots, cfg.decoder.num_key_value_heads, max_ctx + 1, cfg.decoder.head_dim),
        dtype=torch.float32,
    )
    base_v = torch.zeros_like(base_k)
    ref_k, ref_v = base_k.clone(), base_v.clone()
    out_k, out_v = base_k.clone(), base_v.clone()

    ref_logits = decoder.decode(
        tok,
        ref_k,
        ref_v,
        cross_k,
        cross_v,
        enc_len,
        pos,
        slots=slots,
        slot_active=explicit_slot_active,
        slot_row_idx=explicit_slot_row_idx,
        active=active,
    )
    out_logits = decoder.decode(
        tok,
        out_k,
        out_v,
        cross_k,
        cross_v,
        enc_len,
        pos,
        slots=slots,
        active=active,
    )
    assert torch.equal(out_logits, ref_logits)
    assert torch.equal(out_k[:, :, :, :max_ctx, :], ref_k[:, :, :, :max_ctx, :])
    assert torch.equal(out_v[:, :, :, :max_ctx, :], ref_v[:, :, :, :max_ctx, :])
    assert out_k[:, 0, :, 3, :].abs().max().item() > 0.0
    assert out_k[:, 1:, :, :max_ctx, :].abs().max().item() == 0.0


@pytest.mark.parametrize(
    "alias",
    ("cohere-transcribe-2-nano", "cohere-transcribe-2-2b"),
)
def test_cli_export_help_prefill_chunk_range(alias: str):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-m", "hyperflare_audio_recipes.cli", "export", alias, "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "64..512" in proc.stdout
    assert "64..576" not in proc.stdout


def test_meta_model_folded_bf16_device_bytes_and_planner():
    from dataclasses import dataclass

    mib = 1024**2
    gpu = Gpu(
        index=0,
        name="synthetic",
        uuid="GPU-0",
        total_bytes=32 * 1024**3,
        free_bytes=32 * 1024**3,
        capability=(12, 0),
    )
    # Measured allocations from planner_vs_measured_v5.json keyed by (max_concurrency, prefill_chunk).
    cases = (
        (
            CohereTranscribe2Config.default_2b(),
            RECIPE_2B,
            1_648,
            4_251_808_768,
            8,
            {
                (8, 64): (4_638.0, 447.0),
                (16, 64): (4_936.0, 667.0),
                (16, 512): (4_936.0, 667.0),
            },
        ),
        (
            CohereTranscribe2Config.default_nano(),
            RECIPE_NANO,
            832,
            885_000_192,
            4,
            {
                (3, 64): (1_244.0, 327.5),
                (8, 64): (1_272.0, 327.5),
                (16, 64): (1_332.0, 345.5),
            },
        ),
    )
    for (
        cfg,
        recipe,
        expected_params,
        expected_bytes,
        dec_layers,
        measured_v5,
    ) in cases:
        with torch.device("meta"):
            encoder = CohereAudioEncoder(cfg)
            decoder = CohereTextDecoder(
                cfg,
                max_ctx=MAX_CONTEXT_TOKENS,
                prefill_seq_len=PREFILL_CHUNK_TOKENS,
            )
        params = list(encoder.parameters()) + list(decoder.parameters())
        assert len(params) == expected_params
        total_bf16_bytes = sum(param.numel() * 2 for param in params)
        assert total_bf16_bytes == expected_bytes
        assert recipe.checkpoints[0].device_bytes == expected_bytes

        expected_self_kv = 2 * dec_layers * 4 * (MAX_CONTEXT_TOKENS + 1) * 128 * 2
        expected_cross_kv = (
            DEFAULT_FEATURE_SLOTS * 2 * dec_layers * 8 * COHERE_MAX_ENCODER_FRAMES * 128 * 2
        )
        costs = recipe.ranks[1]
        # Covers both live self-KV and one cohere_state_layout StateStorage row.
        assert costs.state_row_bytes >= expected_self_kv + cohere_state_layout(cfg).row_bytes
        assert costs.graph_bytes >= expected_cross_kv
        assert costs.page_bytes == KV_PAGE_BYTES

        for prefill_chunk in (64, 512):
            for max_conc in (1, 3, 8, 16):
                planned = plan(
                    recipe,
                    recipe.checkpoints[0],
                    (gpu,),
                    parameters=CohereTranscribe2Parameters(
                        max_concurrency=max_conc,
                        prefill_chunk=prefill_chunk,
                    ),
                )
                assert planned.weights_bytes == expected_bytes
                assert planned.graph_bytes >= expected_cross_kv
                if (max_conc, prefill_chunk) in measured_v5:
                    meas_fixed_mib, meas_graph_mib = measured_v5[(max_conc, prefill_chunk)]
                    assert planned.fixed_bytes > meas_fixed_mib * mib, (
                        recipe.name,
                        max_conc,
                        prefill_chunk,
                        planned.fixed_bytes / mib,
                        meas_fixed_mib,
                    )
                    assert planned.graph_bytes > meas_graph_mib * mib, (
                        recipe.name,
                        max_conc,
                        prefill_chunk,
                        planned.graph_bytes / mib,
                        meas_graph_mib,
                    )

    @dataclass(frozen=True)
    class _Reduced2BPoolParams(CohereTranscribe2Parameters):
        def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
            is_2b = context.recipe is not None and context.recipe.name == "cohere_transcribe_2_2b"
            per_stream_pool = (0 if is_2b else 12) * mib
            prefill_extra = ((self.prefill_chunk - PAGE_TOKENS) // PAGE_TOKENS) * 32 * mib
            return replace(
                costs,
                graph_bytes=costs.graph_bytes + self.max_concurrency * per_stream_pool + prefill_extra,
            )

    underestimated = plan(
        RECIPE_2B,
        RECIPE_2B.checkpoints[0],
        (gpu,),
        parameters=_Reduced2BPoolParams(max_concurrency=16, prefill_chunk=64),
    )
    assert underestimated.fixed_bytes / mib < 4_936.0
    assert underestimated.graph_bytes / mib < 667.0


def test_commit_audio_encode_state_isolation():
    record_slots = 4
    feature_slots = 3
    layers, heads, frames, head_dim = 1, 2, 4, 4

    def _make_state():
        return (
            torch.full((feature_slots, layers, heads, frames, head_dim), -7.0, dtype=torch.float32),
            torch.full((feature_slots, layers, heads, frames, head_dim), -9.0, dtype=torch.float32),
            torch.full((feature_slots,), 13, dtype=torch.int64),
            torch.tensor([True, False, True], dtype=torch.bool),
            torch.full((feature_slots,), -1, dtype=torch.int64),
            torch.full((feature_slots,), -1, dtype=torch.int64),
            torch.full((record_slots,), -2, dtype=torch.int64),
            torch.tensor([True, False, False, False], dtype=torch.bool),
        )

    ck = torch.full((1, layers, heads, frames, head_dim), 3.0, dtype=torch.float32)
    cv = torch.full((1, layers, heads, frames, head_dim), 5.0, dtype=torch.float32)
    enc_frames = torch.tensor([2], dtype=torch.int64)

    invalid_cases = [
        {"audio_slot": torch.tensor([record_slots], dtype=torch.int32)},
        {"audio_slot": torch.tensor([-1], dtype=torch.int32)},
        {"audio_generation": torch.tensor([99], dtype=torch.int64)},
        {"req_status": torch.tensor([0, 0, 0, 0], dtype=torch.int32)},
        {"req_status": torch.tensor([2, 2, 2, 2], dtype=torch.int32)},
        {"audio_feature_slot": torch.tensor([-1], dtype=torch.int32)},
        {"audio_feature_slot": torch.tensor([feature_slots], dtype=torch.int32)},
        {"audio_live_rows": torch.tensor([0], dtype=torch.int32)},
    ]
    for overrides in invalid_cases:
        (
            cross_k,
            cross_v,
            cross_len,
            cross_valid,
            owner_slot,
            owner_gen,
            active_audio_slot,
            has_audio_slot,
        ) = _make_state()
        orig = (
            cross_k.clone(),
            cross_v.clone(),
            cross_len.clone(),
            cross_valid.clone(),
            owner_slot.clone(),
            owner_gen.clone(),
            active_audio_slot.clone(),
            has_audio_slot.clone(),
        )
        kwargs = {
            "ck": ck,
            "cv": cv,
            "valid_enc_frames": enc_frames,
            "audio_length": torch.tensor([16_000], dtype=torch.int32),
            "audio_slot": torch.tensor([1], dtype=torch.int32),
            "audio_generation": torch.tensor([7], dtype=torch.int64),
            "audio_feature_slot": torch.tensor([1], dtype=torch.int32),
            "audio_live_rows": torch.tensor([1], dtype=torch.int32),
            "req_status": torch.tensor([0, 1, 0, 0], dtype=torch.int32),
            "req_generation": torch.tensor([0, 7, 0, 0], dtype=torch.int64),
            "req_error_code": torch.zeros(record_slots, dtype=torch.int32),
            "cross_kv_k": cross_k,
            "cross_kv_v": cross_v,
            "cross_enc_lengths": cross_len,
            "cross_audio_valid": cross_valid,
            "cross_owner_slot": owner_slot,
            "cross_owner_gen": owner_gen,
            "active_audio_slot": active_audio_slot,
            "has_audio_slot": has_audio_slot,
            "record_slots": record_slots,
            "feature_slots": feature_slots,
        }
        kwargs.update(overrides)
        orig_status = kwargs["req_status"].clone()
        orig_err = kwargs["req_error_code"].clone()
        _commit_audio_encode_state(**kwargs)
        assert torch.equal(cross_k, orig[0]), overrides
        assert torch.equal(cross_v, orig[1]), overrides
        assert torch.equal(cross_len, orig[2]), overrides
        assert torch.equal(cross_valid, orig[3]), overrides
        assert torch.equal(owner_slot, orig[4]), overrides
        assert torch.equal(owner_gen, orig[5]), overrides
        assert torch.equal(active_audio_slot, orig[6]), overrides
        assert torch.equal(has_audio_slot, orig[7]), overrides
        if "audio_feature_slot" in overrides:
            assert int(kwargs["req_status"][1].item()) == 3, overrides
            assert int(kwargs["req_error_code"][1].item()) == 5, overrides
        else:
            assert torch.equal(kwargs["req_status"], orig_status), overrides
            assert torch.equal(kwargs["req_error_code"], orig_err), overrides

    for length, expected_flag in ((319, False), (320, True)):
        (
            cross_k,
            cross_v,
            cross_len,
            cross_valid,
            owner_slot,
            owner_gen,
            active_audio_slot,
            has_audio_slot,
        ) = _make_state()
        orig = (
            cross_k.clone(),
            cross_v.clone(),
            cross_len.clone(),
            cross_valid.clone(),
            owner_slot.clone(),
            owner_gen.clone(),
            active_audio_slot.clone(),
            has_audio_slot.clone(),
        )
        req_status = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
        req_error_code = torch.zeros(record_slots, dtype=torch.int32)
        _commit_audio_encode_state(
            ck=ck,
            cv=cv,
            valid_enc_frames=enc_frames,
            audio_length=torch.tensor([length], dtype=torch.int32),
            audio_slot=torch.tensor([1], dtype=torch.int32),
            audio_generation=torch.tensor([7], dtype=torch.int64),
            audio_feature_slot=torch.tensor([1], dtype=torch.int32),
            audio_live_rows=torch.tensor([1], dtype=torch.int32),
            req_status=req_status,
            req_generation=torch.tensor([0, 7, 0, 0], dtype=torch.int64),
            req_error_code=req_error_code,
            cross_kv_k=cross_k,
            cross_kv_v=cross_v,
            cross_enc_lengths=cross_len,
            cross_audio_valid=cross_valid,
            cross_owner_slot=owner_slot,
            cross_owner_gen=owner_gen,
            active_audio_slot=active_audio_slot,
            has_audio_slot=has_audio_slot,
            record_slots=record_slots,
            feature_slots=feature_slots,
        )
        assert int(req_status[1].item()) == 1
        assert int(req_error_code[1].item()) == 0
        assert torch.equal(cross_k[1], ck[0])
        assert torch.equal(cross_v[1], cv[0])
        assert int(cross_len[1].item()) == 2
        assert bool(cross_valid[1].item()) is expected_flag
        assert int(owner_slot[1].item()) == 1
        assert int(owner_gen[1].item()) == 7
        assert int(active_audio_slot[1].item()) == 1
        assert bool(has_audio_slot[1].item()) is True
        for untouched in (0, 2):
            assert torch.equal(cross_k[untouched], orig[0][untouched])
            assert torch.equal(cross_v[untouched], orig[1][untouched])
            assert int(cross_len[untouched].item()) == int(orig[2][untouched].item())
            assert bool(cross_valid[untouched].item()) is bool(orig[3][untouched].item())
            assert int(owner_slot[untouched].item()) == int(orig[4][untouched].item())
            assert int(owner_gen[untouched].item()) == int(orig[5][untouched].item())
        for untouched_req in (0, 2, 3):
            assert int(active_audio_slot[untouched_req].item()) == int(orig[6][untouched_req].item())
            assert bool(has_audio_slot[untouched_req].item()) is bool(orig[7][untouched_req].item())

    # Active-owner conflict rejects the second live request without mutating slot 0;
    # retirement via status=2 or generation bump allows legitimate reuse.
    (
        cross_k,
        cross_v,
        cross_len,
        cross_valid,
        owner_slot,
        owner_gen,
        active_audio_slot,
        has_audio_slot,
    ) = _make_state()
    req_status = torch.tensor([1, 1, 0, 0], dtype=torch.int32)
    req_generation = torch.tensor([1, 2, 0, 0], dtype=torch.int64)
    req_error_code = torch.zeros(record_slots, dtype=torch.int32)
    ck_other = torch.full_like(ck, 11.0)
    cv_other = torch.full_like(cv, 13.0)
    _commit_audio_encode_state(
        ck=ck,
        cv=cv,
        valid_enc_frames=enc_frames,
        audio_length=torch.tensor([16_000], dtype=torch.int32),
        audio_slot=torch.tensor([0], dtype=torch.int32),
        audio_generation=torch.tensor([1], dtype=torch.int64),
        audio_feature_slot=torch.tensor([0], dtype=torch.int32),
        audio_live_rows=torch.tensor([1], dtype=torch.int32),
        req_status=req_status,
        req_generation=req_generation,
        req_error_code=req_error_code,
        cross_kv_k=cross_k,
        cross_kv_v=cross_v,
        cross_enc_lengths=cross_len,
        cross_audio_valid=cross_valid,
        cross_owner_slot=owner_slot,
        cross_owner_gen=owner_gen,
        active_audio_slot=active_audio_slot,
        has_audio_slot=has_audio_slot,
        record_slots=record_slots,
        feature_slots=feature_slots,
    )
    slot0_snapshot = (
        cross_k[0].clone(),
        cross_v[0].clone(),
        cross_len[0].clone(),
        cross_valid[0].clone(),
        owner_slot[0].clone(),
        owner_gen[0].clone(),
    )
    _commit_audio_encode_state(
        ck=ck_other,
        cv=cv_other,
        valid_enc_frames=torch.tensor([3], dtype=torch.int64),
        audio_length=torch.tensor([16_000], dtype=torch.int32),
        audio_slot=torch.tensor([1], dtype=torch.int32),
        audio_generation=torch.tensor([2], dtype=torch.int64),
        audio_feature_slot=torch.tensor([0], dtype=torch.int32),
        audio_live_rows=torch.tensor([1], dtype=torch.int32),
        req_status=req_status,
        req_generation=req_generation,
        req_error_code=req_error_code,
        cross_kv_k=cross_k,
        cross_kv_v=cross_v,
        cross_enc_lengths=cross_len,
        cross_audio_valid=cross_valid,
        cross_owner_slot=owner_slot,
        cross_owner_gen=owner_gen,
        active_audio_slot=active_audio_slot,
        has_audio_slot=has_audio_slot,
        record_slots=record_slots,
        feature_slots=feature_slots,
    )
    assert int(req_status[1].item()) == 3
    assert int(req_error_code[1].item()) == 5
    assert int(req_status[0].item()) == 1
    assert int(req_error_code[0].item()) == 0
    assert torch.equal(cross_k[0], slot0_snapshot[0])
    assert torch.equal(cross_v[0], slot0_snapshot[1])
    assert int(cross_len[0].item()) == int(slot0_snapshot[2].item())
    assert bool(cross_valid[0].item()) is bool(slot0_snapshot[3].item())
    assert int(owner_slot[0].item()) == 0
    assert int(owner_gen[0].item()) == 1

    # Retire slot 0 as finished (status=2) -> slot 1 can reuse feature slot 0.
    req_status[0] = 2
    req_status[1] = 1
    req_error_code[1] = 0
    _commit_audio_encode_state(
        ck=ck_other,
        cv=cv_other,
        valid_enc_frames=torch.tensor([3], dtype=torch.int64),
        audio_length=torch.tensor([16_000], dtype=torch.int32),
        audio_slot=torch.tensor([1], dtype=torch.int32),
        audio_generation=torch.tensor([2], dtype=torch.int64),
        audio_feature_slot=torch.tensor([0], dtype=torch.int32),
        audio_live_rows=torch.tensor([1], dtype=torch.int32),
        req_status=req_status,
        req_generation=req_generation,
        req_error_code=req_error_code,
        cross_kv_k=cross_k,
        cross_kv_v=cross_v,
        cross_enc_lengths=cross_len,
        cross_audio_valid=cross_valid,
        cross_owner_slot=owner_slot,
        cross_owner_gen=owner_gen,
        active_audio_slot=active_audio_slot,
        has_audio_slot=has_audio_slot,
        record_slots=record_slots,
        feature_slots=feature_slots,
    )
    assert int(req_status[1].item()) == 1
    assert int(req_error_code[1].item()) == 0
    assert int(owner_slot[0].item()) == 1
    assert int(owner_gen[0].item()) == 2
    assert torch.equal(cross_k[0], ck_other[0])

    # Retire slot 1 via cancellation + generation bump (status stays 1, generation advances).
    req_generation[1] = 5
    req_status[2] = 1
    req_generation[2] = 9
    req_error_code[2] = 0
    _commit_audio_encode_state(
        ck=ck,
        cv=cv,
        valid_enc_frames=enc_frames,
        audio_length=torch.tensor([16_000], dtype=torch.int32),
        audio_slot=torch.tensor([2], dtype=torch.int32),
        audio_generation=torch.tensor([9], dtype=torch.int64),
        audio_feature_slot=torch.tensor([0], dtype=torch.int32),
        audio_live_rows=torch.tensor([1], dtype=torch.int32),
        req_status=req_status,
        req_generation=req_generation,
        req_error_code=req_error_code,
        cross_kv_k=cross_k,
        cross_kv_v=cross_v,
        cross_enc_lengths=cross_len,
        cross_audio_valid=cross_valid,
        cross_owner_slot=owner_slot,
        cross_owner_gen=owner_gen,
        active_audio_slot=active_audio_slot,
        has_audio_slot=has_audio_slot,
        record_slots=record_slots,
        feature_slots=feature_slots,
    )
    assert int(req_status[2].item()) == 1
    assert int(req_error_code[2].item()) == 0
    assert int(owner_slot[0].item()) == 2
    assert int(owner_gen[0].item()) == 9
    assert torch.equal(cross_k[0], ck[0])


def test_run_prefill_step_isolation_short_clip_overflow_and_multichunk(tmp_path: Path):
    cfg = _tiny_config()
    ckpt_dir = _save_synthetic_safetensors(tmp_path / "prefill_guards", cfg)
    max_ctx = 64
    prefill_chunk = 16
    record_slots = 4
    feature_slots = 4
    encoder, decoder, _ = load_cohere_transcribe_2_from_safetensors(
        ckpt_dir,
        cfg,
        device="cpu",
        max_ctx=max_ctx,
        prefill_seq_len=prefill_chunk,
        dtype=torch.float32,
    )
    gen = torch.Generator().manual_seed(53)
    wave = torch.randn((1, COHERE_MAX_SAMPLES), generator=gen, dtype=torch.float32) * 0.1
    mem, enc_len = encoder(wave, torch.tensor([1_600], dtype=torch.int32))
    ck, cv = decoder.project_cross_kv(mem)
    eos_only_logits = torch.full((record_slots, cfg.vocab_size), -float("inf"), dtype=torch.float32)
    eos_only_logits[:, cfg.eos_token_id] = 0.0
    decoder_start_token = torch.tensor([cfg.decoder_start_token_id], dtype=torch.int64)

    def _new_state():
        cross_k = torch.zeros(
            (feature_slots, cfg.decoder.num_hidden_layers, cfg.decoder.num_attention_heads, COHERE_MAX_ENCODER_FRAMES, cfg.decoder.head_dim),
            dtype=torch.float32,
        )
        cross_v = torch.zeros_like(cross_k)
        cross_k[0] = ck[0] * 10.0
        cross_v[0] = cv[0] * 10.0
        cross_k[1] = ck[0]
        cross_v[1] = cv[0]
        return {
            "req_status": torch.tensor([0, 1, 0, 0], dtype=torch.int32),
            "req_generation": torch.tensor([0, 3, 0, 0], dtype=torch.int64),
            "req_error_code": torch.zeros(record_slots, dtype=torch.int32),
            "req_consumed_tokens": torch.zeros(record_slots, dtype=torch.int64),
            "request_pending_token": torch.full((record_slots,), 11, dtype=torch.int64),
            "pos_cursor": torch.zeros(record_slots, dtype=torch.int64),
            "active_audio_slot": torch.zeros(record_slots, dtype=torch.int64),
            "has_audio_slot": torch.zeros(record_slots, dtype=torch.bool),
            "cross_kv_k": cross_k,
            "cross_kv_v": cross_v,
            "cross_enc_lengths": torch.tensor([enc_len.item(), enc_len.item(), 0, 0], dtype=torch.int64),
            "cross_audio_valid": torch.tensor([True, True, False, False], dtype=torch.bool),
            "cross_owner_slot": torch.tensor([0, 1, -1, -1], dtype=torch.int64),
            "cross_owner_gen": torch.tensor([1, 3, -1, -1], dtype=torch.int64),
            "self_kv_k": torch.zeros(
                (cfg.decoder.num_hidden_layers, record_slots, cfg.decoder.num_key_value_heads, max_ctx + 1, cfg.decoder.head_dim),
                dtype=torch.float32,
            ),
            "self_kv_v": torch.zeros(
                (cfg.decoder.num_hidden_layers, record_slots, cfg.decoder.num_key_value_heads, max_ctx + 1, cfg.decoder.head_dim),
                dtype=torch.float32,
            ),
            "logits_buf": torch.zeros((record_slots, cfg.vocab_size), dtype=torch.float32),
            "last_step_logits": torch.zeros((record_slots, cfg.vocab_size), dtype=torch.float32),
            "last_step_force_eos": torch.zeros(record_slots, dtype=torch.bool),
            "prefill_sample_enabled": torch.zeros((1,), dtype=torch.int32),
        }

    def _invoke(state, *, tok_list, n_tok, feat_slot, sample_enabled_val=1):
        t = torch.zeros(prefill_chunk, dtype=torch.int32)
        t[: len(tok_list)] = torch.tensor(tok_list, dtype=torch.int32)
        _run_prefill_step(
            text_decoder=decoder,
            decoder_start_token=decoder_start_token,
            decoder_start_token_id=cfg.decoder_start_token_id,
            max_length=cfg.max_length,
            max_ctx=max_ctx,
            prefill_chunk=prefill_chunk,
            prefill_seq_len=prefill_chunk,
            vocab=cfg.vocab_size,
            record_slots=record_slots,
            feature_slots=feature_slots,
            row_slot_ids=torch.tensor([1, 0, 0, 0], dtype=torch.int32),
            row_generations=torch.tensor([3, 0, 0, 0], dtype=torch.int64),
            live_rows=torch.tensor([1], dtype=torch.int32),
            token_ids=t,
            query_lengths=torch.tensor([n_tok, 1, 1, 1], dtype=torch.int32),
            audio_feature_slots=torch.tensor([feat_slot, 0, 0, 0], dtype=torch.int32),
            sample_enabled=torch.tensor([sample_enabled_val, 0, 0, 0], dtype=torch.int32),
            eos_only_logits=eos_only_logits,
            **state,
        )

    # 1. Invalid initial feature slots fail closed with zero state mutation and no slot-0 leak.
    for bad_feat in (-1, feature_slots):
        s1 = _new_state()
        snap = {k: v.clone() for k, v in s1.items()}
        _invoke(s1, tok_list=[7, 4, 5], n_tok=3, feat_slot=bad_feat)
        assert torch.equal(s1["logits_buf"][0:1], eos_only_logits[0:1])
        assert int(s1["prefill_sample_enabled"][0].item()) == 0
        assert int(s1["req_status"][1].item()) == 3
        assert int(s1["req_error_code"][1].item()) == 5
        for key in (
            "pos_cursor",
            "req_consumed_tokens",
            "active_audio_slot",
            "has_audio_slot",
            "request_pending_token",
            "self_kv_k",
            "self_kv_v",
            "last_step_logits",
            "last_step_force_eos",
        ):
            assert torch.equal(s1[key], snap[key]), (bad_feat, key)

        s2 = _new_state()
        s2["cross_kv_k"][0].fill_(999.0)
        s2["cross_kv_v"][0].fill_(-999.0)
        _invoke(s2, tok_list=[7, 4, 5], n_tok=3, feat_slot=bad_feat)
        assert torch.equal(s2["logits_buf"][0:1], eos_only_logits[0:1])
        assert int(s2["prefill_sample_enabled"][0].item()) == 0

    # 2. Short clip (cross_audio_valid == False) forces EOS logits and keeps sampling enabled.
    s_short = _new_state()
    s_short["cross_audio_valid"][1] = False
    _invoke(s_short, tok_list=[7, 4, 5], n_tok=3, feat_slot=1)
    assert torch.equal(s_short["logits_buf"][0:1], eos_only_logits[0:1])
    assert int(s_short["prefill_sample_enabled"][0].item()) == 1
    assert int(s_short["req_status"][1].item()) == 1
    assert int(s_short["req_error_code"][1].item()) == 0
    assert bool(s_short["last_step_force_eos"][1].item()) is True

    # 3. Prompt overflow (cur_pos == 0, missing start token, n_tok == prefill_chunk) fails closed.
    s_ovf = _new_state()
    snap_ovf = {k: v.clone() for k, v in s_ovf.items()}
    _invoke(s_ovf, tok_list=list(range(2, 2 + prefill_chunk)), n_tok=prefill_chunk, feat_slot=1)
    assert torch.equal(s_ovf["logits_buf"][0:1], eos_only_logits[0:1])
    assert int(s_ovf["prefill_sample_enabled"][0].item()) == 0
    assert int(s_ovf["req_status"][1].item()) == 3
    assert int(s_ovf["req_error_code"][1].item()) == 5
    for key in (
        "pos_cursor",
        "req_consumed_tokens",
        "active_audio_slot",
        "has_audio_slot",
        "request_pending_token",
        "self_kv_k",
        "self_kv_v",
        "last_step_logits",
        "last_step_force_eos",
    ):
        assert torch.equal(s_ovf[key], snap_ovf[key]), key

    # 4. Multi-chunk prefill parity with chunk 2 passing audio_feature_slots=[-1].
    prompt = [7, 4, 5, 10, 12, 13, 14, 15]
    s_single = _new_state()
    _invoke(s_single, tok_list=prompt, n_tok=len(prompt), feat_slot=1)

    s_split = _new_state()
    _invoke(s_split, tok_list=prompt[:5], n_tok=5, feat_slot=1)
    assert bool(s_split["has_audio_slot"][1].item()) is True
    assert int(s_split["pos_cursor"][1].item()) == 6
    assert int(s_split["prefill_sample_enabled"][0].item()) == 1
    _invoke(s_split, tok_list=prompt[5:], n_tok=3, feat_slot=-1)
    assert int(s_split["pos_cursor"][1].item()) == 9
    assert int(s_split["req_consumed_tokens"][1].item()) == len(prompt)
    assert torch.allclose(s_split["logits_buf"][0:1], s_single["logits_buf"][0:1], atol=1e-5)
    assert torch.allclose(s_split["last_step_logits"][1:2], s_single["logits_buf"][0:1], atol=1e-5)


def test_feature_slot_ownership_and_prefill_sampler_gating(tmp_path: Path):
    cfg = _tiny_config()
    ckpt_dir = _save_synthetic_safetensors(tmp_path / "ownership_gate", cfg)
    max_ctx = 64
    prefill_chunk = 16
    record_slots = 4
    feature_slots = 4
    encoder, decoder, _ = load_cohere_transcribe_2_from_safetensors(
        ckpt_dir,
        cfg,
        device="cpu",
        max_ctx=max_ctx,
        prefill_seq_len=prefill_chunk,
        dtype=torch.float32,
    )
    gen = torch.Generator().manual_seed(71)
    wave_0 = torch.randn((1, COHERE_MAX_SAMPLES), generator=gen, dtype=torch.float32) * 0.1
    wave_1 = torch.randn((1, COHERE_MAX_SAMPLES), generator=gen, dtype=torch.float32) * 0.2
    mem_0, enc_len_0 = encoder(wave_0, torch.tensor([1_600], dtype=torch.int32))
    mem_1, enc_len_1 = encoder(wave_1, torch.tensor([3_200], dtype=torch.int32))
    ck_0, cv_0 = decoder.project_cross_kv(mem_0)
    ck_1, cv_1 = decoder.project_cross_kv(mem_1)

    eos_only_logits = torch.full((record_slots, cfg.vocab_size), -float("inf"), dtype=torch.float32)
    eos_only_logits[:, cfg.eos_token_id] = 0.0
    decoder_start_token = torch.tensor([cfg.decoder_start_token_id], dtype=torch.int64)

    def _make_committed_state():
        state = {
            "req_status": torch.tensor([1, 1, 0, 0], dtype=torch.int32),
            "req_generation": torch.tensor([1, 2, 0, 0], dtype=torch.int64),
            "req_error_code": torch.zeros(record_slots, dtype=torch.int32),
            "req_consumed_tokens": torch.zeros(record_slots, dtype=torch.int64),
            "request_pending_token": torch.full((record_slots,), -1, dtype=torch.int64),
            "pos_cursor": torch.zeros(record_slots, dtype=torch.int64),
            "active_audio_slot": torch.zeros(record_slots, dtype=torch.int64),
            "has_audio_slot": torch.zeros(record_slots, dtype=torch.bool),
            "cross_kv_k": torch.zeros(
                (feature_slots, cfg.decoder.num_hidden_layers, cfg.decoder.num_attention_heads, COHERE_MAX_ENCODER_FRAMES, cfg.decoder.head_dim),
                dtype=torch.float32,
            ),
            "cross_kv_v": torch.zeros(
                (feature_slots, cfg.decoder.num_hidden_layers, cfg.decoder.num_attention_heads, COHERE_MAX_ENCODER_FRAMES, cfg.decoder.head_dim),
                dtype=torch.float32,
            ),
            "cross_enc_lengths": torch.zeros(feature_slots, dtype=torch.int64),
            "cross_audio_valid": torch.zeros(feature_slots, dtype=torch.bool),
            "cross_owner_slot": torch.full((feature_slots,), -1, dtype=torch.int64),
            "cross_owner_gen": torch.full((feature_slots,), -1, dtype=torch.int64),
            "self_kv_k": torch.zeros(
                (cfg.decoder.num_hidden_layers, record_slots, cfg.decoder.num_key_value_heads, max_ctx + 1, cfg.decoder.head_dim),
                dtype=torch.float32,
            ),
            "self_kv_v": torch.zeros(
                (cfg.decoder.num_hidden_layers, record_slots, cfg.decoder.num_key_value_heads, max_ctx + 1, cfg.decoder.head_dim),
                dtype=torch.float32,
            ),
            "logits_buf": torch.zeros((record_slots, cfg.vocab_size), dtype=torch.float32),
            "last_step_logits": torch.zeros((record_slots, cfg.vocab_size), dtype=torch.float32),
            "last_step_force_eos": torch.zeros(record_slots, dtype=torch.bool),
            "prefill_sample_enabled": torch.ones((1,), dtype=torch.int32),
        }
        for req_slot, req_gen, feat_slot, ck, cv, enc_len in (
            (0, 1, 0, ck_0, cv_0, enc_len_0),
            (1, 2, 1, ck_1, cv_1, enc_len_1),
        ):
            _commit_audio_encode_state(
                ck=ck,
                cv=cv,
                valid_enc_frames=enc_len,
                audio_length=torch.tensor([16_000], dtype=torch.int32),
                audio_slot=torch.tensor([req_slot], dtype=torch.int32),
                audio_generation=torch.tensor([req_gen], dtype=torch.int64),
                audio_feature_slot=torch.tensor([feat_slot], dtype=torch.int32),
                audio_live_rows=torch.tensor([1], dtype=torch.int32),
                req_status=state["req_status"],
                req_generation=state["req_generation"],
                req_error_code=state["req_error_code"],
                cross_kv_k=state["cross_kv_k"],
                cross_kv_v=state["cross_kv_v"],
                cross_enc_lengths=state["cross_enc_lengths"],
                cross_audio_valid=state["cross_audio_valid"],
                cross_owner_slot=state["cross_owner_slot"],
                cross_owner_gen=state["cross_owner_gen"],
                active_audio_slot=state["active_audio_slot"],
                has_audio_slot=state["has_audio_slot"],
                record_slots=record_slots,
                feature_slots=feature_slots,
            )
        return state

    def _prefill_req1(state, *, tok_list, n_tok, feat_slot, row_gen=2, live_rows_val=1):
        t = torch.zeros(prefill_chunk, dtype=torch.int32)
        t[: len(tok_list)] = torch.tensor(tok_list, dtype=torch.int32)
        _run_prefill_step(
            text_decoder=decoder,
            decoder_start_token=decoder_start_token,
            decoder_start_token_id=cfg.decoder_start_token_id,
            max_length=cfg.max_length,
            max_ctx=max_ctx,
            prefill_chunk=prefill_chunk,
            prefill_seq_len=prefill_chunk,
            vocab=cfg.vocab_size,
            record_slots=record_slots,
            feature_slots=feature_slots,
            row_slot_ids=torch.tensor([1, 0, 0, 0], dtype=torch.int32),
            row_generations=torch.tensor([row_gen, 0, 0, 0], dtype=torch.int64),
            live_rows=torch.tensor([live_rows_val], dtype=torch.int32),
            token_ids=t,
            query_lengths=torch.tensor([n_tok, 1, 1, 1], dtype=torch.int32),
            audio_feature_slots=torch.tensor([feat_slot, 0, 0, 0], dtype=torch.int32),
            sample_enabled=torch.tensor([1, 0, 0, 0], dtype=torch.int32),
            eos_only_logits=eos_only_logits,
            **state,
        )

    # Foreign feature slot 0, invalid -1, and out-of-range mark live request error=5;
    # stale generation and inactive rows leave resident owner status untouched.
    for feat_slot, row_gen, live_rows_val, expect_live_reject in (
        (0, 2, 1, True),
        (-1, 2, 1, True),
        (feature_slots, 2, 1, True),
        (1, 99, 1, False),
        (1, 2, 0, False),
    ):
        st = _make_committed_state()
        snap = {k: v.clone() for k, v in st.items()}
        _prefill_req1(
            st,
            tok_list=[7, 4, 5, 10, 12],
            n_tok=5,
            feat_slot=feat_slot,
            row_gen=row_gen,
            live_rows_val=live_rows_val,
        )
        assert int(st["prefill_sample_enabled"][0].item()) == 0
        if expect_live_reject:
            assert torch.equal(st["logits_buf"][0:1], eos_only_logits[0:1])
            assert int(st["req_status"][1].item()) == 3
            assert int(st["req_error_code"][1].item()) == 5
        else:
            if row_gen != 2:
                assert torch.equal(st["logits_buf"][0:1], eos_only_logits[0:1])
            assert int(st["req_status"][1].item()) == 1
            assert int(st["req_error_code"][1].item()) == 0
        for key in (
            "pos_cursor",
            "req_consumed_tokens",
            "self_kv_k",
            "self_kv_v",
            "last_step_logits",
            "last_step_force_eos",
        ):
            assert torch.equal(st[key], snap[key]), (feat_slot, row_gen, live_rows_val, key)

        if feat_slot == 0:
            st_mod = _make_committed_state()
            st_mod["cross_kv_k"][0].fill_(777.0)
            st_mod["cross_kv_v"][0].fill_(-777.0)
            _prefill_req1(st_mod, tok_list=[7, 4, 5, 10, 12], n_tok=5, feat_slot=0, row_gen=2)
            assert torch.equal(st_mod["logits_buf"][0:1], st["logits_buf"][0:1])

    # Valid feature slot 1 enables sampling and matches reference logits.
    st_valid = _make_committed_state()
    _prefill_req1(st_valid, tok_list=[7, 4, 5, 10, 12], n_tok=5, feat_slot=1, row_gen=2)
    assert int(st_valid["prefill_sample_enabled"][0].item()) == 1
    assert int(st_valid["req_status"][1].item()) == 1
    assert int(st_valid["req_error_code"][1].item()) == 0
    assert int(st_valid["pos_cursor"][1].item()) == 6
    assert int(st_valid["req_consumed_tokens"][1].item()) == 5
    ref_k = torch.zeros(
        (cfg.decoder.num_hidden_layers, 1, cfg.decoder.num_key_value_heads, max_ctx + 1, cfg.decoder.head_dim),
        dtype=torch.float32,
    )
    ref_v = torch.zeros_like(ref_k)
    ref_seq = torch.zeros(prefill_chunk, dtype=torch.int64)
    ref_seq[:6] = torch.tensor([cfg.decoder_start_token_id, 7, 4, 5, 10, 12], dtype=torch.int64)
    ref_logits = decoder.prefill(
        ref_seq,
        ref_k,
        ref_v,
        ck_1[0],
        cv_1[0],
        enc_len_1,
        torch.zeros((1,), dtype=torch.int64),
        torch.tensor([6], dtype=torch.int64),
        active=torch.tensor([True]),
    )
    assert torch.allclose(st_valid["logits_buf"][0:1], ref_logits, atol=1e-5)

    # Continuation rejects foreign (0), out-of-range, and -2 indices without mutating state.
    for bad_cont_feat in (0, feature_slots, -2):
        st_bad_cont = {k: v.clone() for k, v in st_valid.items()}
        _prefill_req1(
            st_bad_cont,
            tok_list=[13, 14, 15],
            n_tok=3,
            feat_slot=bad_cont_feat,
            row_gen=2,
        )
        assert int(st_bad_cont["prefill_sample_enabled"][0].item()) == 0
        assert int(st_bad_cont["req_status"][1].item()) == 3
        assert int(st_bad_cont["req_error_code"][1].item()) == 5
        assert int(st_bad_cont["pos_cursor"][1].item()) == 6
        assert int(st_bad_cont["req_consumed_tokens"][1].item()) == 5
        assert torch.equal(st_bad_cont["self_kv_k"], st_valid["self_kv_k"])
        assert torch.equal(st_bad_cont["self_kv_v"], st_valid["self_kv_v"])

    # Continuation accepts sentinel -1 and explicit owned slot 1 with identical logits.
    st_cont_neg1 = {k: v.clone() for k, v in st_valid.items()}
    _prefill_req1(st_cont_neg1, tok_list=[13, 14, 15], n_tok=3, feat_slot=-1, row_gen=2)
    assert int(st_cont_neg1["prefill_sample_enabled"][0].item()) == 1
    assert int(st_cont_neg1["req_status"][1].item()) == 1
    assert int(st_cont_neg1["req_error_code"][1].item()) == 0
    assert int(st_cont_neg1["pos_cursor"][1].item()) == 9
    assert int(st_cont_neg1["req_consumed_tokens"][1].item()) == 8

    st_cont_owned = {k: v.clone() for k, v in st_valid.items()}
    _prefill_req1(st_cont_owned, tok_list=[13, 14, 15], n_tok=3, feat_slot=1, row_gen=2)
    assert int(st_cont_owned["prefill_sample_enabled"][0].item()) == 1
    assert int(st_cont_owned["req_status"][1].item()) == 1
    assert int(st_cont_owned["req_error_code"][1].item()) == 0
    assert torch.equal(st_cont_owned["logits_buf"][0:1], st_cont_neg1["logits_buf"][0:1])


def test_snapshot_restore_audio_encode_resume_lifecycle(tmp_path: Path):
    cfg = _tiny_config()
    ckpt_dir = _save_synthetic_safetensors(tmp_path / "snapshot_lifecycle", cfg)
    max_ctx = 64
    prefill_chunk = 16
    record_slots = 4
    state_row_capacity = 6
    feature_slots = 4
    b = 2
    encoder, decoder, _ = load_cohere_transcribe_2_from_safetensors(
        ckpt_dir,
        cfg,
        device="cpu",
        max_ctx=max_ctx,
        prefill_seq_len=prefill_chunk,
        dtype=torch.bfloat16,
    )
    gen = torch.Generator().manual_seed(89)
    wave = torch.randn((1, COHERE_MAX_SAMPLES), generator=gen, dtype=torch.float32) * 0.15
    mem, enc_len = encoder(wave, torch.tensor([2_400], dtype=torch.int32))
    ck, cv = decoder.project_cross_kv(mem)
    eos_only_logits = torch.full((record_slots, cfg.vocab_size), -float("inf"), dtype=torch.float32)
    eos_only_logits[:, cfg.eos_token_id] = 0.0
    decoder_start_token = torch.tensor([cfg.decoder_start_token_id], dtype=torch.int64)

    req_status = torch.tensor([1, 0, 1, 0], dtype=torch.int32)
    req_generation = torch.tensor([1, 0, 7, 0], dtype=torch.int64)
    req_error_code = torch.zeros(record_slots, dtype=torch.int32)
    req_consumed_tokens = torch.zeros(record_slots, dtype=torch.int64)
    request_pending_token = torch.full((record_slots,), -1, dtype=torch.int64)
    pos_cursor = torch.zeros(record_slots, dtype=torch.int64)
    active_audio_slot = torch.zeros(record_slots, dtype=torch.int64)
    has_audio_slot = torch.zeros(record_slots, dtype=torch.bool)
    cross_kv_k = torch.zeros(
        (feature_slots, cfg.decoder.num_hidden_layers, cfg.decoder.num_attention_heads, COHERE_MAX_ENCODER_FRAMES, cfg.decoder.head_dim),
        dtype=torch.bfloat16,
    )
    cross_kv_v = torch.zeros_like(cross_kv_k)
    cross_enc_lengths = torch.zeros(feature_slots, dtype=torch.int64)
    cross_audio_valid = torch.zeros(feature_slots, dtype=torch.bool)
    cross_owner_slot = torch.full((feature_slots,), -1, dtype=torch.int64)
    cross_owner_gen = torch.full((feature_slots,), -1, dtype=torch.int64)
    self_kv_k = torch.zeros(
        (cfg.decoder.num_hidden_layers, record_slots, cfg.decoder.num_key_value_heads, max_ctx + 1, cfg.decoder.head_dim),
        dtype=torch.bfloat16,
    )
    self_kv_v = torch.zeros_like(self_kv_k)
    logits_buf = torch.zeros((record_slots, cfg.vocab_size), dtype=torch.float32)
    last_step_logits = torch.zeros((record_slots, cfg.vocab_size), dtype=torch.float32)
    last_step_force_eos = torch.zeros(record_slots, dtype=torch.bool)
    prefill_sample_enabled = torch.zeros((1,), dtype=torch.int32)

    state_storage = StateStorage.allocate(
        cohere_state_layout(cfg, max_ctx=max_ctx),
        state_row_capacity,
        torch.device("cpu"),
    )
    # Sentinel-fill null row 0 and sibling row 3; leave row 5 uncaptured (zeroed) for invalid-source check.
    state_storage.backing[0].fill_(0x5A)
    state_storage.backing[3].fill_(0x5A)
    row0_before = state_storage.backing[0].clone()
    row3_before = state_storage.backing[3].clone()
    row5_before = state_storage.backing[5].clone()
    memory_capacity = state_storage.memory_capacity
    snap_self_kv_k = state_storage.region("self_kv_k")
    snap_self_kv_v = state_storage.region("self_kv_v")
    snap_pos_cursor = state_storage.region("pos_cursor").squeeze(1)
    snap_consumed_tokens = state_storage.region("consumed_tokens").squeeze(1)
    snap_logits = state_storage.region("last_step_logits")
    snap_force_eos = state_storage.region("last_step_force_eos").squeeze(1)
    snap_valid = state_storage.region("valid").squeeze(1)
    slot_arange = torch.arange(record_slots, dtype=torch.int64)
    row_arange_b = torch.arange(b, dtype=torch.int64)

    # 1. AudioEncode + Prefill on slot 0 (gen=1, feature slot=0).
    _commit_audio_encode_state(
        ck=ck,
        cv=cv,
        valid_enc_frames=enc_len,
        audio_length=torch.tensor([16_000], dtype=torch.int32),
        audio_slot=torch.tensor([0], dtype=torch.int32),
        audio_generation=torch.tensor([1], dtype=torch.int64),
        audio_feature_slot=torch.tensor([0], dtype=torch.int32),
        audio_live_rows=torch.tensor([1], dtype=torch.int32),
        req_status=req_status,
        req_generation=req_generation,
        req_error_code=req_error_code,
        cross_kv_k=cross_kv_k,
        cross_kv_v=cross_kv_v,
        cross_enc_lengths=cross_enc_lengths,
        cross_audio_valid=cross_audio_valid,
        cross_owner_slot=cross_owner_slot,
        cross_owner_gen=cross_owner_gen,
        active_audio_slot=active_audio_slot,
        has_audio_slot=has_audio_slot,
        record_slots=record_slots,
        feature_slots=feature_slots,
    )
    tok = torch.zeros(prefill_chunk, dtype=torch.int32)
    tok[:5] = torch.tensor([7, 4, 5, 10, 12], dtype=torch.int32)
    _run_prefill_step(
        text_decoder=decoder,
        decoder_start_token=decoder_start_token,
        decoder_start_token_id=cfg.decoder_start_token_id,
        max_length=cfg.max_length,
        max_ctx=max_ctx,
        prefill_chunk=prefill_chunk,
        prefill_seq_len=prefill_chunk,
        vocab=cfg.vocab_size,
        record_slots=record_slots,
        feature_slots=feature_slots,
        row_slot_ids=torch.tensor([0, 0, 0, 0], dtype=torch.int32),
        row_generations=torch.tensor([1, 0, 0, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        token_ids=tok,
        query_lengths=torch.tensor([5, 1, 1, 1], dtype=torch.int32),
        audio_feature_slots=torch.tensor([0, 0, 0, 0], dtype=torch.int32),
        sample_enabled=torch.tensor([1, 0, 0, 0], dtype=torch.int32),
        prefill_sample_enabled=prefill_sample_enabled,
        req_status=req_status,
        req_generation=req_generation,
        req_error_code=req_error_code,
        req_consumed_tokens=req_consumed_tokens,
        request_pending_token=request_pending_token,
        pos_cursor=pos_cursor,
        active_audio_slot=active_audio_slot,
        has_audio_slot=has_audio_slot,
        cross_kv_k=cross_kv_k,
        cross_kv_v=cross_kv_v,
        cross_enc_lengths=cross_enc_lengths,
        cross_audio_valid=cross_audio_valid,
        cross_owner_slot=cross_owner_slot,
        cross_owner_gen=cross_owner_gen,
        self_kv_k=self_kv_k,
        self_kv_v=self_kv_v,
        eos_only_logits=eos_only_logits,
        logits_buf=logits_buf,
        last_step_logits=last_step_logits,
        last_step_force_eos=last_step_force_eos,
    )
    prefill_logits_0 = logits_buf[0:1].clone()
    assert int(pos_cursor[0].item()) == 6
    assert int(req_consumed_tokens[0].item()) == 5
    assert int(prefill_sample_enabled[0].item()) == 1

    # 2. Snapshot slot 0 into snapshot row 4.
    _run_snapshot_step(
        b=b,
        record_slots=record_slots,
        state_row_capacity=state_row_capacity,
        row_arange_b=row_arange_b,
        slot_arange=slot_arange,
        row_slot_ids_b=torch.tensor([0, -1], dtype=torch.int32),
        row_generations_b=torch.tensor([1, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        state_request_slots_b=torch.tensor([0, -1], dtype=torch.int64),
        state_destination_slots_b=torch.tensor([4, -1], dtype=torch.int64),
        state_operation_b=torch.tensor([0, 0], dtype=torch.int32),
        state_expected_consumed_b=torch.tensor([5, -1], dtype=torch.int64),
        state_num_ops=torch.tensor([1], dtype=torch.int32),
        req_status=req_status,
        req_generation=req_generation,
        req_error_code=req_error_code,
        req_consumed_tokens=req_consumed_tokens,
        self_kv_k=self_kv_k,
        self_kv_v=self_kv_v,
        pos_cursor=pos_cursor,
        last_step_logits=last_step_logits,
        last_step_force_eos=last_step_force_eos,
        snap_self_kv_k=snap_self_kv_k,
        snap_self_kv_v=snap_self_kv_v,
        snap_pos_cursor=snap_pos_cursor,
        snap_consumed_tokens=snap_consumed_tokens,
        snap_logits=snap_logits,
        snap_force_eos=snap_force_eos,
        snap_valid=snap_valid,
        memory_capacity=memory_capacity,
    )
    assert bool(snap_valid[4].item()) is True
    assert int(snap_consumed_tokens[4].item()) == 5
    assert int(snap_pos_cursor[4].item()) == 6
    assert torch.equal(snap_self_kv_k[4], self_kv_k[:, 0])
    assert torch.equal(snap_self_kv_v[4], self_kv_v[:, 0])
    assert torch.equal(snap_logits[4:5], prefill_logits_0)
    assert torch.equal(state_storage.backing[0], row0_before)
    assert torch.equal(state_storage.backing[3], row3_before)
    assert torch.equal(state_storage.backing[5], row5_before)

    # 2b. Rejected snapshots preserve existing row 4 and report 64 + transfer_err.
    row4_before = state_storage.backing[4].clone()
    req_consumed_tokens[2] = 5
    req_status[2] = 1
    req_error_code[2] = 0
    for snap_rows, snap_gens, snap_live, snap_reqs, snap_dsts, snap_ops, snap_exp, snap_n, expected_code in (
        ([2, -1], [7, 0], 1, [2, -1], [4, -1], [0, 0], [99, -1], 1, 67),
        ([2, -1], [7, 0], 1, [2, -1], [4, -1], [1, 0], [5, -1], 1, 65),
        ([0, 2], [1, 7], 2, [0, 2], [4, 4], [0, 0], [5, 5], 2, 68),
        ([2, -1], [7, 0], 1, [2, -1], [4, -1], [0, 0], [5, -1], 0, 69),
    ):
        req_status[0] = 1
        req_error_code[0] = 0
        req_status[2] = 1
        req_error_code[2] = 0
        _run_snapshot_step(
            b=b,
            record_slots=record_slots,
            state_row_capacity=state_row_capacity,
            row_arange_b=row_arange_b,
            slot_arange=slot_arange,
            row_slot_ids_b=torch.tensor(snap_rows, dtype=torch.int32),
            row_generations_b=torch.tensor(snap_gens, dtype=torch.int64),
            live_rows=torch.tensor([snap_live], dtype=torch.int32),
            state_request_slots_b=torch.tensor(snap_reqs, dtype=torch.int64),
            state_destination_slots_b=torch.tensor(snap_dsts, dtype=torch.int64),
            state_operation_b=torch.tensor(snap_ops, dtype=torch.int32),
            state_expected_consumed_b=torch.tensor(snap_exp, dtype=torch.int64),
            state_num_ops=torch.tensor([snap_n], dtype=torch.int32),
            req_status=req_status,
            req_generation=req_generation,
            req_error_code=req_error_code,
            req_consumed_tokens=req_consumed_tokens,
            self_kv_k=self_kv_k,
            self_kv_v=self_kv_v,
            pos_cursor=pos_cursor,
            last_step_logits=last_step_logits,
            last_step_force_eos=last_step_force_eos,
            snap_self_kv_k=snap_self_kv_k,
            snap_self_kv_v=snap_self_kv_v,
            snap_pos_cursor=snap_pos_cursor,
            snap_consumed_tokens=snap_consumed_tokens,
            snap_logits=snap_logits,
            snap_force_eos=snap_force_eos,
            snap_valid=snap_valid,
            memory_capacity=memory_capacity,
        )
        assert torch.equal(state_storage.backing[4], row4_before), expected_code
        assert torch.equal(state_storage.backing[0], row0_before), expected_code
        assert torch.equal(state_storage.backing[3], row3_before), expected_code
        assert torch.equal(state_storage.backing[5], row5_before), expected_code
        assert int(req_status[2].item()) == 3, expected_code
        assert int(req_error_code[2].item()) == expected_code, expected_code
        if expected_code == 68:
            assert int(req_status[0].item()) == 3
            assert int(req_error_code[0].item()) == 68
    req_status[0] = 1
    req_error_code[0] = 0
    req_status[2] = 1
    req_error_code[2] = 0
    req_consumed_tokens[2] = 0

    # 3. Restore snapshot row 4 into live slot 2 (gen=7).
    errors_ok = torch.zeros(b, dtype=torch.int32)
    _run_restore_step(
        b=b,
        record_slots=record_slots,
        state_row_capacity=state_row_capacity,
        row_arange_b=row_arange_b,
        slot_arange=slot_arange,
        admission_count=torch.tensor([1], dtype=torch.int32),
        admission_slots_b=torch.tensor([2, -1], dtype=torch.int32),
        errors_b=errors_ok,
        state_request_slots_b=torch.tensor([2, -1], dtype=torch.int64),
        state_source_slots_b=torch.tensor([4, -1], dtype=torch.int64),
        state_operation_b=torch.tensor([0, 0], dtype=torch.int32),
        state_expected_consumed_b=torch.tensor([5, -1], dtype=torch.int64),
        state_num_ops=torch.tensor([1], dtype=torch.int32),
        req_consumed_tokens=req_consumed_tokens,
        self_kv_k=self_kv_k,
        self_kv_v=self_kv_v,
        pos_cursor=pos_cursor,
        active_audio_slot=active_audio_slot,
        has_audio_slot=has_audio_slot,
        last_step_logits=last_step_logits,
        last_step_force_eos=last_step_force_eos,
        snap_self_kv_k=snap_self_kv_k,
        snap_self_kv_v=snap_self_kv_v,
        snap_pos_cursor=snap_pos_cursor,
        snap_consumed_tokens=snap_consumed_tokens,
        snap_logits=snap_logits,
        snap_force_eos=snap_force_eos,
        snap_valid=snap_valid,
        memory_capacity=memory_capacity,
    )
    assert int(errors_ok[0].item()) == 0
    assert torch.equal(state_storage.backing[0], row0_before)
    assert torch.equal(state_storage.backing[3], row3_before)
    assert torch.equal(state_storage.backing[5], row5_before)
    assert torch.equal(self_kv_k[:, 2], self_kv_k[:, 0])
    assert torch.equal(self_kv_v[:, 2], self_kv_v[:, 0])
    assert int(pos_cursor[2].item()) == 6
    assert int(req_consumed_tokens[2].item()) == 5
    assert torch.equal(last_step_logits[2:3], prefill_logits_0)
    assert bool(has_audio_slot[2].item()) is False

    # 4. Invalid restores encode transfer errors in bits 8.. (64 + (err >> 8)) without mutating slot 2.
    slot2_k_before = self_kv_k[:, 2].clone()
    slot2_v_before = self_kv_v[:, 2].clone()
    slot2_logits_before = last_step_logits[2].clone()
    for adm_n, adm_slots, req_slots, srcs, ops, exps, cmd_n, expected_shift_err in (
        (1, [2, -1], [2, -1], [4, -1], [0, 0], [99, -1], 1, 3),
        (1, [2, -1], [2, -1], [4, -1], [1, 0], [5, -1], 1, 1),
        (1, [2, -1], [2, -1], [5, -1], [0, 0], [5, -1], 1, 2),
        (2, [2, 2], [2, 2], [4, 4], [0, 0], [5, 5], 2, 4),
    ):
        errors_bad = torch.zeros(b, dtype=torch.int32)
        _run_restore_step(
            b=b,
            record_slots=record_slots,
            state_row_capacity=state_row_capacity,
            row_arange_b=row_arange_b,
            slot_arange=slot_arange,
            admission_count=torch.tensor([adm_n], dtype=torch.int32),
            admission_slots_b=torch.tensor(adm_slots, dtype=torch.int32),
            errors_b=errors_bad,
            state_request_slots_b=torch.tensor(req_slots, dtype=torch.int64),
            state_source_slots_b=torch.tensor(srcs, dtype=torch.int64),
            state_operation_b=torch.tensor(ops, dtype=torch.int32),
            state_expected_consumed_b=torch.tensor(exps, dtype=torch.int64),
            state_num_ops=torch.tensor([cmd_n], dtype=torch.int32),
            req_consumed_tokens=req_consumed_tokens,
            self_kv_k=self_kv_k,
            self_kv_v=self_kv_v,
            pos_cursor=pos_cursor,
            active_audio_slot=active_audio_slot,
            has_audio_slot=has_audio_slot,
            last_step_logits=last_step_logits,
            last_step_force_eos=last_step_force_eos,
            snap_self_kv_k=snap_self_kv_k,
            snap_self_kv_v=snap_self_kv_v,
            snap_pos_cursor=snap_pos_cursor,
            snap_consumed_tokens=snap_consumed_tokens,
            snap_logits=snap_logits,
            snap_force_eos=snap_force_eos,
            snap_valid=snap_valid,
            memory_capacity=memory_capacity,
        )
        assert int(errors_bad[0].item()) == (expected_shift_err << 8), expected_shift_err
        assert 64 + (int(errors_bad[0].item()) >> 8) == 64 + expected_shift_err
        assert torch.equal(state_storage.backing[0], row0_before)
        assert torch.equal(state_storage.backing[5], row5_before)
        assert torch.equal(self_kv_k[:, 2], slot2_k_before)
        assert torch.equal(self_kv_v[:, 2], slot2_v_before)
        assert torch.equal(last_step_logits[2], slot2_logits_before)
        assert int(pos_cursor[2].item()) == 6
        assert int(req_consumed_tokens[2].item()) == 5

    # 5. AudioEncode before Resume binds slot 2 (gen=7) to feature slot 3; Resume without binding forces EOS.
    logits_b = torch.zeros((b, cfg.vocab_size), dtype=torch.float32)
    sample_enabled_b = torch.zeros(b, dtype=torch.int32)
    _run_resume_step(
        b=b,
        record_slots=record_slots,
        feature_slots=feature_slots,
        rows_idx=row_arange_b,
        row_slot_ids_b=torch.tensor([2, -1], dtype=torch.int32),
        row_generations_b=torch.tensor([7, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        req_status=req_status,
        req_generation=req_generation,
        active_audio_slot=active_audio_slot,
        has_audio_slot=has_audio_slot,
        cross_owner_slot=cross_owner_slot,
        cross_owner_gen=cross_owner_gen,
        cross_audio_valid=cross_audio_valid,
        last_step_logits=last_step_logits,
        last_step_force_eos=last_step_force_eos,
        eos_only_logits_b=eos_only_logits[:b],
        logits_b=logits_b,
        sample_enabled_b=sample_enabled_b,
    )
    assert torch.equal(logits_b[0:1], eos_only_logits[0:1])

    _commit_audio_encode_state(
        ck=ck,
        cv=cv,
        valid_enc_frames=enc_len,
        audio_length=torch.tensor([16_000], dtype=torch.int32),
        audio_slot=torch.tensor([2], dtype=torch.int32),
        audio_generation=torch.tensor([7], dtype=torch.int64),
        audio_feature_slot=torch.tensor([3], dtype=torch.int32),
        audio_live_rows=torch.tensor([1], dtype=torch.int32),
        req_status=req_status,
        req_generation=req_generation,
        req_error_code=req_error_code,
        cross_kv_k=cross_kv_k,
        cross_kv_v=cross_kv_v,
        cross_enc_lengths=cross_enc_lengths,
        cross_audio_valid=cross_audio_valid,
        cross_owner_slot=cross_owner_slot,
        cross_owner_gen=cross_owner_gen,
        active_audio_slot=active_audio_slot,
        has_audio_slot=has_audio_slot,
        record_slots=record_slots,
        feature_slots=feature_slots,
    )
    _run_resume_step(
        b=b,
        record_slots=record_slots,
        feature_slots=feature_slots,
        rows_idx=row_arange_b,
        row_slot_ids_b=torch.tensor([2, -1], dtype=torch.int32),
        row_generations_b=torch.tensor([7, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        req_status=req_status,
        req_generation=req_generation,
        active_audio_slot=active_audio_slot,
        has_audio_slot=has_audio_slot,
        cross_owner_slot=cross_owner_slot,
        cross_owner_gen=cross_owner_gen,
        cross_audio_valid=cross_audio_valid,
        last_step_logits=last_step_logits,
        last_step_force_eos=last_step_force_eos,
        eos_only_logits_b=eos_only_logits[:b],
        logits_b=logits_b,
        sample_enabled_b=sample_enabled_b,
    )
    assert torch.equal(logits_b[0:1], prefill_logits_0)
    assert int(sample_enabled_b[0].item()) == 1
    assert int(sample_enabled_b[1].item()) == 0
    assert int(pos_cursor[2].item()) == 6
    assert int(req_consumed_tokens[2].item()) == 5


@pytest.mark.parametrize(
    ("max_ctx", "prefill_chunk", "prompt_chunks", "expected_consumed"),
    [
        (64, 16, [[7, 4, 5, 10, 12]], 5),
        (128, 64, [list(range(2, 34)), list(range(34, 66))], 64),
    ],
)
def test_state_pool_transferable_offload_and_relocation(
    tmp_path: Path,
    max_ctx: int,
    prefill_chunk: int,
    prompt_chunks: list[list[int]],
    expected_consumed: int,
):
    cfg = replace(_tiny_config(), max_length=max_ctx)
    ckpt_dir = _save_synthetic_safetensors(tmp_path / f"transfer_{max_ctx}", cfg)
    record_slots = 4
    state_row_capacity = 7
    feature_slots = 4
    b = 2
    encoder, decoder, _ = load_cohere_transcribe_2_from_safetensors(
        ckpt_dir,
        cfg,
        device="cpu",
        max_ctx=max_ctx,
        prefill_seq_len=prefill_chunk,
        dtype=torch.bfloat16,
    )
    gen_a = torch.Generator().manual_seed(101)
    gen_b = torch.Generator().manual_seed(202)
    wave_a = torch.randn((1, COHERE_MAX_SAMPLES), generator=gen_a, dtype=torch.float32) * 0.15
    wave_b = torch.randn((1, COHERE_MAX_SAMPLES), generator=gen_b, dtype=torch.float32) * 0.25
    mem_a, enc_len_a = encoder(wave_a, torch.tensor([1_600], dtype=torch.int32))
    mem_b, enc_len_b = encoder(wave_b, torch.tensor([3_200], dtype=torch.int32))
    ck_a, cv_a = decoder.project_cross_kv(mem_a)
    ck_b, cv_b = decoder.project_cross_kv(mem_b)

    eos_only_logits = torch.full((record_slots, cfg.vocab_size), -float("inf"), dtype=torch.float32)
    eos_only_logits[:, cfg.eos_token_id] = 0.0
    decoder_start_token = torch.tensor([cfg.decoder_start_token_id], dtype=torch.int64)

    req_status = torch.tensor([1, 1, 1, 1], dtype=torch.int32)
    req_generation = torch.tensor([1, 11, 2, 13], dtype=torch.int64)
    req_error_code = torch.zeros(record_slots, dtype=torch.int32)
    req_consumed_tokens = torch.zeros(record_slots, dtype=torch.int64)
    request_pending_token = torch.full((record_slots,), -1, dtype=torch.int64)
    pos_cursor = torch.zeros(record_slots, dtype=torch.int64)
    active_audio_slot = torch.zeros(record_slots, dtype=torch.int64)
    has_audio_slot = torch.zeros(record_slots, dtype=torch.bool)
    cross_kv_k = torch.zeros(
        (feature_slots, cfg.decoder.num_hidden_layers, cfg.decoder.num_attention_heads, COHERE_MAX_ENCODER_FRAMES, cfg.decoder.head_dim),
        dtype=torch.bfloat16,
    )
    cross_kv_v = torch.zeros_like(cross_kv_k)
    cross_enc_lengths = torch.zeros(feature_slots, dtype=torch.int64)
    cross_audio_valid = torch.zeros(feature_slots, dtype=torch.bool)
    cross_owner_slot = torch.full((feature_slots,), -1, dtype=torch.int64)
    cross_owner_gen = torch.full((feature_slots,), -1, dtype=torch.int64)
    self_kv_k = torch.zeros(
        (cfg.decoder.num_hidden_layers, record_slots, cfg.decoder.num_key_value_heads, max_ctx + 1, cfg.decoder.head_dim),
        dtype=torch.bfloat16,
    )
    self_kv_v = torch.zeros_like(self_kv_k)
    logits_buf = torch.zeros((record_slots, cfg.vocab_size), dtype=torch.float32)
    last_step_logits = torch.zeros((record_slots, cfg.vocab_size), dtype=torch.float32)
    last_step_force_eos = torch.zeros(record_slots, dtype=torch.bool)
    prefill_sample_enabled = torch.zeros((1,), dtype=torch.int32)

    state_storage = StateStorage.allocate(
        cohere_state_layout(cfg, max_ctx=max_ctx),
        state_row_capacity,
        torch.device("cpu"),
    )
    # Seed null row 0 and unrelated snapshot row 5 with sentinel bytes to verify isolation.
    state_storage.backing[0].fill_(0x5A)
    state_storage.backing[5].fill_(0x5A)
    row0_before = state_storage.backing[0].clone()
    row5_before = state_storage.backing[5].clone()
    memory_capacity = state_storage.memory_capacity

    snap_self_kv_k = state_storage.region("self_kv_k")
    snap_self_kv_v = state_storage.region("self_kv_v")
    snap_pos_cursor = state_storage.region("pos_cursor").squeeze(1)
    snap_consumed_tokens = state_storage.region("consumed_tokens").squeeze(1)
    snap_logits = state_storage.region("last_step_logits")
    snap_force_eos = state_storage.region("last_step_force_eos").squeeze(1)
    snap_valid = state_storage.region("valid").squeeze(1)
    slot_arange = torch.arange(record_slots, dtype=torch.int64)
    row_arange_b = torch.arange(b, dtype=torch.int64)

    def _prefill_clip(
        req_slot: int,
        req_gen: int,
        feat_slot: int,
        ck,
        cv,
        enc_len,
        chunks: list[list[int]],
    ) -> torch.Tensor:
        _commit_audio_encode_state(
            ck=ck,
            cv=cv,
            valid_enc_frames=enc_len,
            audio_length=torch.tensor([16_000], dtype=torch.int32),
            audio_slot=torch.tensor([req_slot], dtype=torch.int32),
            audio_generation=torch.tensor([req_gen], dtype=torch.int64),
            audio_feature_slot=torch.tensor([feat_slot], dtype=torch.int32),
            audio_live_rows=torch.tensor([1], dtype=torch.int32),
            req_status=req_status,
            req_generation=req_generation,
            req_error_code=req_error_code,
            cross_kv_k=cross_kv_k,
            cross_kv_v=cross_kv_v,
            cross_enc_lengths=cross_enc_lengths,
            cross_audio_valid=cross_audio_valid,
            cross_owner_slot=cross_owner_slot,
            cross_owner_gen=cross_owner_gen,
            active_audio_slot=active_audio_slot,
            has_audio_slot=has_audio_slot,
            record_slots=record_slots,
            feature_slots=feature_slots,
        )
        for chunk_idx, chunk in enumerate(chunks):
            t = torch.zeros(prefill_chunk, dtype=torch.int32)
            t[: len(chunk)] = torch.tensor(chunk, dtype=torch.int32)
            _run_prefill_step(
                text_decoder=decoder,
                decoder_start_token=decoder_start_token,
                decoder_start_token_id=cfg.decoder_start_token_id,
                max_length=cfg.max_length,
                max_ctx=max_ctx,
                prefill_chunk=prefill_chunk,
                prefill_seq_len=prefill_chunk,
                vocab=cfg.vocab_size,
                record_slots=record_slots,
                feature_slots=feature_slots,
                row_slot_ids=torch.tensor([req_slot, 0, 0, 0], dtype=torch.int32),
                row_generations=torch.tensor([req_gen, 0, 0, 0], dtype=torch.int64),
                live_rows=torch.tensor([1], dtype=torch.int32),
                token_ids=t,
                query_lengths=torch.tensor([len(chunk), 1, 1, 1], dtype=torch.int32),
                audio_feature_slots=torch.tensor(
                    [feat_slot if chunk_idx == 0 else -1, 0, 0, 0],
                    dtype=torch.int32,
                ),
                sample_enabled=torch.tensor([1, 0, 0, 0], dtype=torch.int32),
                prefill_sample_enabled=prefill_sample_enabled,
                req_status=req_status,
                req_generation=req_generation,
                req_error_code=req_error_code,
                req_consumed_tokens=req_consumed_tokens,
                request_pending_token=request_pending_token,
                pos_cursor=pos_cursor,
                active_audio_slot=active_audio_slot,
                has_audio_slot=has_audio_slot,
                cross_kv_k=cross_kv_k,
                cross_kv_v=cross_kv_v,
                cross_enc_lengths=cross_enc_lengths,
                cross_audio_valid=cross_audio_valid,
                cross_owner_slot=cross_owner_slot,
                cross_owner_gen=cross_owner_gen,
                self_kv_k=self_kv_k,
                self_kv_v=self_kv_v,
                eos_only_logits=eos_only_logits,
                logits_buf=logits_buf,
                last_step_logits=last_step_logits,
                last_step_force_eos=last_step_force_eos,
            )
            assert int(prefill_sample_enabled[0].item()) == 1
        return logits_buf[0:1].clone()

    # Use distinct prompt tokens of identical length so self-KV and logits both differ.
    prompt_chunks_b = [
        [2 + ((tok + 7) % (cfg.vocab_size - 2)) for tok in chunk]
        for chunk in prompt_chunks
    ]
    logits_a = _prefill_clip(0, 1, 0, ck_a, cv_a, enc_len_a, prompt_chunks)
    logits_b = _prefill_clip(2, 2, 1, ck_b, cv_b, enc_len_b, prompt_chunks_b)
    assert not torch.equal(logits_a, logits_b)
    k_a = self_kv_k[:, 0].clone()
    v_a = self_kv_v[:, 0].clone()
    assert not torch.equal(k_a, self_kv_k[:, 2])
    assert int(req_consumed_tokens[0].item()) == expected_consumed
    assert int(req_consumed_tokens[2].item()) == expected_consumed

    # Snapshot Clip A into row 4 and copy only the declared raw uint8 row bytes.
    _run_snapshot_step(
        b=b,
        record_slots=record_slots,
        state_row_capacity=state_row_capacity,
        row_arange_b=row_arange_b,
        slot_arange=slot_arange,
        row_slot_ids_b=torch.tensor([0, -1], dtype=torch.int32),
        row_generations_b=torch.tensor([1, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        state_request_slots_b=torch.tensor([0, -1], dtype=torch.int64),
        state_destination_slots_b=torch.tensor([4, -1], dtype=torch.int64),
        state_operation_b=torch.tensor([0, 0], dtype=torch.int32),
        state_expected_consumed_b=torch.tensor([expected_consumed, -1], dtype=torch.int64),
        state_num_ops=torch.tensor([1], dtype=torch.int32),
        req_status=req_status,
        req_generation=req_generation,
        req_error_code=req_error_code,
        req_consumed_tokens=req_consumed_tokens,
        self_kv_k=self_kv_k,
        self_kv_v=self_kv_v,
        pos_cursor=pos_cursor,
        last_step_logits=last_step_logits,
        last_step_force_eos=last_step_force_eos,
        snap_self_kv_k=snap_self_kv_k,
        snap_self_kv_v=snap_self_kv_v,
        snap_pos_cursor=snap_pos_cursor,
        snap_consumed_tokens=snap_consumed_tokens,
        snap_logits=snap_logits,
        snap_force_eos=snap_force_eos,
        snap_valid=snap_valid,
        memory_capacity=memory_capacity,
    )
    saved_a_bytes = state_storage.backing[4].clone()

    # Evict row 4 by overwriting it with Clip B.
    _run_snapshot_step(
        b=b,
        record_slots=record_slots,
        state_row_capacity=state_row_capacity,
        row_arange_b=row_arange_b,
        slot_arange=slot_arange,
        row_slot_ids_b=torch.tensor([2, -1], dtype=torch.int32),
        row_generations_b=torch.tensor([2, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        state_request_slots_b=torch.tensor([2, -1], dtype=torch.int64),
        state_destination_slots_b=torch.tensor([4, -1], dtype=torch.int64),
        state_operation_b=torch.tensor([0, 0], dtype=torch.int32),
        state_expected_consumed_b=torch.tensor([expected_consumed, -1], dtype=torch.int64),
        state_num_ops=torch.tensor([1], dtype=torch.int32),
        req_status=req_status,
        req_generation=req_generation,
        req_error_code=req_error_code,
        req_consumed_tokens=req_consumed_tokens,
        self_kv_k=self_kv_k,
        self_kv_v=self_kv_v,
        pos_cursor=pos_cursor,
        last_step_logits=last_step_logits,
        last_step_force_eos=last_step_force_eos,
        snap_self_kv_k=snap_self_kv_k,
        snap_self_kv_v=snap_self_kv_v,
        snap_pos_cursor=snap_pos_cursor,
        snap_consumed_tokens=snap_consumed_tokens,
        snap_logits=snap_logits,
        snap_force_eos=snap_force_eos,
        snap_valid=snap_valid,
        memory_capacity=memory_capacity,
    )
    assert not torch.equal(state_storage.backing[4], saved_a_bytes)

    # Restore from both (a) reused slot 4 and (b) relocated slot 6 after clearing all live state.
    for dst_snap_row, target_slot, target_gen, feat_slot in (
        (4, 1, 11, 2),
        (6, 3, 13, 3),
    ):
        state_storage.backing[dst_snap_row].copy_(saved_a_bytes)
        self_kv_k.zero_()
        self_kv_v.zero_()
        pos_cursor.zero_()
        req_consumed_tokens.zero_()
        last_step_logits.zero_()
        last_step_force_eos.zero_()
        active_audio_slot.zero_()
        has_audio_slot.zero_()

        errors = torch.zeros(b, dtype=torch.int32)
        _run_restore_step(
            b=b,
            record_slots=record_slots,
            state_row_capacity=state_row_capacity,
            row_arange_b=row_arange_b,
            slot_arange=slot_arange,
            admission_count=torch.tensor([1], dtype=torch.int32),
            admission_slots_b=torch.tensor([target_slot, -1], dtype=torch.int32),
            errors_b=errors,
            state_request_slots_b=torch.tensor([target_slot, -1], dtype=torch.int64),
            state_source_slots_b=torch.tensor([dst_snap_row, -1], dtype=torch.int64),
            state_operation_b=torch.tensor([0, 0], dtype=torch.int32),
            state_expected_consumed_b=torch.tensor([expected_consumed, -1], dtype=torch.int64),
            state_num_ops=torch.tensor([1], dtype=torch.int32),
            req_consumed_tokens=req_consumed_tokens,
            self_kv_k=self_kv_k,
            self_kv_v=self_kv_v,
            pos_cursor=pos_cursor,
            active_audio_slot=active_audio_slot,
            has_audio_slot=has_audio_slot,
            last_step_logits=last_step_logits,
            last_step_force_eos=last_step_force_eos,
            snap_self_kv_k=snap_self_kv_k,
            snap_self_kv_v=snap_self_kv_v,
            snap_pos_cursor=snap_pos_cursor,
            snap_consumed_tokens=snap_consumed_tokens,
            snap_logits=snap_logits,
            snap_force_eos=snap_force_eos,
            snap_valid=snap_valid,
            memory_capacity=memory_capacity,
        )
        assert int(errors[0].item()) == 0
        assert torch.equal(self_kv_k[:, target_slot], k_a)
        assert torch.equal(self_kv_v[:, target_slot], v_a)
        assert int(pos_cursor[target_slot].item()) == expected_consumed + 1
        assert int(req_consumed_tokens[target_slot].item()) == expected_consumed
        assert torch.equal(last_step_logits[target_slot : target_slot + 1], logits_a)

        _commit_audio_encode_state(
            ck=ck_a,
            cv=cv_a,
            valid_enc_frames=enc_len_a,
            audio_length=torch.tensor([16_000], dtype=torch.int32),
            audio_slot=torch.tensor([target_slot], dtype=torch.int32),
            audio_generation=torch.tensor([target_gen], dtype=torch.int64),
            audio_feature_slot=torch.tensor([feat_slot], dtype=torch.int32),
            audio_live_rows=torch.tensor([1], dtype=torch.int32),
            req_status=req_status,
            req_generation=req_generation,
            req_error_code=req_error_code,
            cross_kv_k=cross_kv_k,
            cross_kv_v=cross_kv_v,
            cross_enc_lengths=cross_enc_lengths,
            cross_audio_valid=cross_audio_valid,
            cross_owner_slot=cross_owner_slot,
            cross_owner_gen=cross_owner_gen,
            active_audio_slot=active_audio_slot,
            has_audio_slot=has_audio_slot,
            record_slots=record_slots,
            feature_slots=feature_slots,
        )
        logits_out = torch.zeros((b, cfg.vocab_size), dtype=torch.float32)
        sample_enabled_out = torch.zeros(b, dtype=torch.int32)
        _run_resume_step(
            b=b,
            record_slots=record_slots,
            feature_slots=feature_slots,
            rows_idx=row_arange_b,
            row_slot_ids_b=torch.tensor([target_slot, -1], dtype=torch.int32),
            row_generations_b=torch.tensor([target_gen, 0], dtype=torch.int64),
            live_rows=torch.tensor([1], dtype=torch.int32),
            req_status=req_status,
            req_generation=req_generation,
            active_audio_slot=active_audio_slot,
            has_audio_slot=has_audio_slot,
            cross_owner_slot=cross_owner_slot,
            cross_owner_gen=cross_owner_gen,
            cross_audio_valid=cross_audio_valid,
            last_step_logits=last_step_logits,
            last_step_force_eos=last_step_force_eos,
            eos_only_logits_b=eos_only_logits[:b],
            logits_b=logits_out,
            sample_enabled_b=sample_enabled_out,
        )
        assert int(sample_enabled_out[0].item()) == 1
        assert torch.equal(logits_out[0:1], logits_a)
        assert not torch.equal(logits_out[0:1], logits_b)
        assert torch.equal(state_storage.backing[0], row0_before)
        assert torch.equal(state_storage.backing[5], row5_before)

    # Reduced runtime memory_capacity (5 backed rows out of 7 declared) rejects row 5
    # on both snapshot (error 66) and restore (2 << 8) while leaving rows 0, 5, and 6 untouched.
    limited_capacity = torch.tensor([5, 64], dtype=torch.int64)
    row6_before = state_storage.backing[6].clone()
    req_status[0] = 1
    req_error_code[0] = 0
    req_consumed_tokens[0] = expected_consumed
    _run_snapshot_step(
        b=b,
        record_slots=record_slots,
        state_row_capacity=state_row_capacity,
        row_arange_b=row_arange_b,
        slot_arange=slot_arange,
        row_slot_ids_b=torch.tensor([0, -1], dtype=torch.int32),
        row_generations_b=torch.tensor([1, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        state_request_slots_b=torch.tensor([0, -1], dtype=torch.int64),
        state_destination_slots_b=torch.tensor([5, -1], dtype=torch.int64),
        state_operation_b=torch.tensor([0, 0], dtype=torch.int32),
        state_expected_consumed_b=torch.tensor([expected_consumed, -1], dtype=torch.int64),
        state_num_ops=torch.tensor([1], dtype=torch.int32),
        req_status=req_status,
        req_generation=req_generation,
        req_error_code=req_error_code,
        req_consumed_tokens=req_consumed_tokens,
        self_kv_k=self_kv_k,
        self_kv_v=self_kv_v,
        pos_cursor=pos_cursor,
        last_step_logits=last_step_logits,
        last_step_force_eos=last_step_force_eos,
        snap_self_kv_k=snap_self_kv_k,
        snap_self_kv_v=snap_self_kv_v,
        snap_pos_cursor=snap_pos_cursor,
        snap_consumed_tokens=snap_consumed_tokens,
        snap_logits=snap_logits,
        snap_force_eos=snap_force_eos,
        snap_valid=snap_valid,
        memory_capacity=limited_capacity,
    )
    assert int(req_status[0].item()) == 3
    assert int(req_error_code[0].item()) == 66
    assert torch.equal(state_storage.backing[0], row0_before)
    assert torch.equal(state_storage.backing[5], row5_before)
    assert torch.equal(state_storage.backing[6], row6_before)

    errors_limited = torch.zeros(b, dtype=torch.int32)
    _run_restore_step(
        b=b,
        record_slots=record_slots,
        state_row_capacity=state_row_capacity,
        row_arange_b=row_arange_b,
        slot_arange=slot_arange,
        admission_count=torch.tensor([1], dtype=torch.int32),
        admission_slots_b=torch.tensor([1, -1], dtype=torch.int32),
        errors_b=errors_limited,
        state_request_slots_b=torch.tensor([1, -1], dtype=torch.int64),
        state_source_slots_b=torch.tensor([5, -1], dtype=torch.int64),
        state_operation_b=torch.tensor([0, 0], dtype=torch.int32),
        state_expected_consumed_b=torch.tensor([expected_consumed, -1], dtype=torch.int64),
        state_num_ops=torch.tensor([1], dtype=torch.int32),
        req_consumed_tokens=req_consumed_tokens,
        self_kv_k=self_kv_k,
        self_kv_v=self_kv_v,
        pos_cursor=pos_cursor,
        active_audio_slot=active_audio_slot,
        has_audio_slot=has_audio_slot,
        last_step_logits=last_step_logits,
        last_step_force_eos=last_step_force_eos,
        snap_self_kv_k=snap_self_kv_k,
        snap_self_kv_v=snap_self_kv_v,
        snap_pos_cursor=snap_pos_cursor,
        snap_consumed_tokens=snap_consumed_tokens,
        snap_logits=snap_logits,
        snap_force_eos=snap_force_eos,
        snap_valid=snap_valid,
        memory_capacity=limited_capacity,
    )
    assert int(errors_limited[0].item()) == (2 << 8)
    assert torch.equal(state_storage.backing[0], row0_before)
    assert torch.equal(state_storage.backing[5], row5_before)
    assert torch.equal(state_storage.backing[6], row6_before)


def test_extract_mel_short_audio_signal_threshold(tmp_path: Path):
    cfg = _tiny_config()
    ckpt_dir = _save_synthetic_safetensors(tmp_path / "short_mel", cfg)
    encoder, _, _ = load_cohere_transcribe_2_from_safetensors(
        ckpt_dir,
        cfg,
        device="cpu",
        max_ctx=64,
        prefill_seq_len=16,
        dtype=torch.float32,
    )
    assert COHERE_MIN_SIGNAL_SAMPLES == 320
    assert mel_frame_count(319) == 1
    assert mel_frame_count(320) == 2

    gen = torch.Generator().manual_seed(61)
    wave = torch.randn((1, COHERE_MAX_SAMPLES), generator=gen, dtype=torch.float32) * 0.2
    for length in (16, 159, 160, 319):
        mel_norm, _ = encoder.extract_mel(wave, torch.tensor([length], dtype=torch.int32))
        assert mel_norm.abs().max().item() == 0.0, length

    mel_norm_320, mel_len_320 = encoder.extract_mel(wave, torch.tensor([320], dtype=torch.int32))
    assert int(mel_len_320.item()) == 2
    assert mel_norm_320.abs().max().item() > 0.0
