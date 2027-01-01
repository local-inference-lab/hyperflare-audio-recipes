# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and SM120 CoreStorage export tests for the Qwen3-TTS-12Hz recipe."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.qwen3_tts.config import Qwen3TtsConfig
from hyperflare_audio_recipes.recipes.qwen3_tts.recipe import (
    DEFAULT_MAX_TOKENS_OFFSET,
    DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN,
    LANGUAGES,
    MAX_REF_AUDIO_SAMPLES,
    STREAM_SPEC,
)


def _cached_qwen3_tts_snapshot() -> Path | None:
    from huggingface_hub.constants import HF_HUB_CACHE

    hub_root = Path(HF_HUB_CACHE) / "models--Qwen--Qwen3-TTS-12Hz-0.6B-Base" / "snapshots"
    if not hub_root.is_dir():
        return None
    snapshots = sorted(p for p in hub_root.iterdir() if p.is_dir() and (p / "config.json").is_file())
    return snapshots[0] if snapshots else None


def test_qwen3_tts_registered_and_offline_importable():
    reg = recipes()
    assert "qwen3-tts-0.6b-base" in reg
    recipe = reg["qwen3-tts-0.6b-base"]
    assert recipe.name == "qwen3_tts_0b6_base"
    assert recipe.page_tokens == 64
    ckpt = recipe.checkpoints[0]
    assert ckpt.revision == "5d83992436eae1d760afd27aff78a71d676296fc"
    assert ckpt.stored_bytes == 2_511_637_364
    assert ckpt.device_bytes == 2_285_398_916
    assert STREAM_SPEC.sample_rate == 24_000
    assert STREAM_SPEC.channels == 1
    assert STREAM_SPEC.samples_per_step == 1_920
    assert MAX_REF_AUDIO_SAMPLES == 240_000
    assert DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN == 16
    assert DEFAULT_MAX_TOKENS_OFFSET == 32
    assert len(LANGUAGES) == 10


def test_qwen3_tts_config_parses_cached_snapshot():
    snap = _cached_qwen3_tts_snapshot()
    if snap is None:
        pytest.skip("Qwen3-TTS-12Hz-0.6B-Base snapshot not cached locally")
    cfg = Qwen3TtsConfig.from_checkpoint(snap)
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


def test_qwen3_tts_runtime_assets_without_snapshot_tokenizer_json(tmp_path: Path):
    snap = _cached_qwen3_tts_snapshot()
    if snap is None:
        pytest.skip("Qwen3-TTS-12Hz-0.6B-Base snapshot not cached locally")
    from hyperflare_audio_recipes.recipes.qwen3_tts.bootstrap import runtime_assets

    # Simulate a clean upstream HF snapshot containing only vocab.json, merges.txt, and tokenizer_config.json.
    for filename in ("vocab.json", "merges.txt", "tokenizer_config.json"):
        (tmp_path / filename).symlink_to(snap / filename)
    assets = runtime_assets(tmp_path)
    assert set(assets) == {"tokenizer", "chat_template"}
    assert "text" in assets["tokenizer"] and len(assets["tokenizer"]["sha256"]) == 64
    assert "text" in assets["chat_template"] and len(assets["chat_template"]["sha256"]) == 64
    parsed = json.loads(assets["tokenizer"]["text"])
    assert "model" in parsed and "added_tokens" in parsed


def test_qwen3_tts_preparation_config_validation():
    from hyperflare_audio_recipes.recipes.qwen3_tts.bootstrap import PreparationConfig

    cfg = PreparationConfig()
    assert cfg.prefill_chunk == 512
    assert cfg.max_context == 512
    with pytest.raises(ValueError, match="prefill_chunk must not exceed max_context"):
        PreparationConfig(prefill_chunk=1024, max_context=512)
    with pytest.raises(ValueError, match="max_active == 1"):
        PreparationConfig(max_active=2)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)
def test_qwen3_tts_tiny_44bit_core_storage_export(tmp_path: Path):
    snap = _cached_qwen3_tts_snapshot()
    if snap is None:
        pytest.skip("Qwen3-TTS-12Hz-0.6B-Base snapshot not cached locally")
    import torch
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.module_images import ModuleImages
    from safetensors.torch import save_file

    from hyperflare_audio_recipes.recipes.qwen3_tts.bootstrap import (
        PreparationConfig,
        prepare,
    )
    from hyperflare_audio_recipes.recipes.qwen3_tts.config import Qwen3TtsConfig
    from hyperflare_audio_recipes.recipes.qwen3_tts.model import (
        SpeakerEncoder,
        SpeechTokenizer12HzDecoder,
        TalkerModel,
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")

    # Build a miniature 2-layer checkpoint sharing the exact Qwen3-TTS tokenizer/config schema.
    raw_cfg = json.loads((snap / "config.json").read_text())
    raw_cfg["talker_config"]["num_hidden_layers"] = 2
    raw_cfg["talker_config"]["hidden_size"] = 128
    raw_cfg["talker_config"]["intermediate_size"] = 256
    raw_cfg["talker_config"]["num_attention_heads"] = 4
    raw_cfg["talker_config"]["num_key_value_heads"] = 2
    raw_cfg["talker_config"]["head_dim"] = 32
    raw_cfg["talker_config"]["text_hidden_size"] = 128
    raw_cfg["talker_config"]["code_predictor_config"]["num_hidden_layers"] = 1
    raw_cfg["talker_config"]["code_predictor_config"]["hidden_size"] = 128
    raw_cfg["talker_config"]["code_predictor_config"]["intermediate_size"] = 256
    raw_cfg["talker_config"]["code_predictor_config"]["num_attention_heads"] = 4
    raw_cfg["talker_config"]["code_predictor_config"]["num_key_value_heads"] = 2
    raw_cfg["talker_config"]["code_predictor_config"]["head_dim"] = 32
    raw_cfg["speaker_encoder_config"]["enc_dim"] = 128

    tiny_dir = tmp_path / "tiny_ckpt"
    (tiny_dir / "speech_tokenizer").mkdir(parents=True)
    (tiny_dir / "config.json").write_text(json.dumps(raw_cfg))
    for fn in ("vocab.json", "merges.txt", "tokenizer_config.json"):
        (tiny_dir / fn).symlink_to(snap / fn)

    st_cfg = json.loads((snap / "speech_tokenizer" / "config.json").read_text())
    st_cfg["decoder_config"]["num_hidden_layers"] = 1
    st_cfg["decoder_config"]["hidden_size"] = 128
    st_cfg["decoder_config"]["intermediate_size"] = 256
    st_cfg["decoder_config"]["num_attention_heads"] = 4
    st_cfg["decoder_config"]["num_key_value_heads"] = 4
    st_cfg["decoder_config"]["head_dim"] = 32
    st_cfg["decoder_config"]["latent_dim"] = 128
    st_cfg["decoder_config"]["decoder_dim"] = 128
    (tiny_dir / "speech_tokenizer" / "config.json").write_text(json.dumps(st_cfg))

    cfg = Qwen3TtsConfig.from_checkpoint(tiny_dir)
    talker = TalkerModel(cfg)
    spk = SpeakerEncoder(enc_dim=cfg.speaker_enc_dim, sample_rate=cfg.speaker_sample_rate)
    main_sd = {}
    for k, v in talker.state_dict().items():
        if k == "codec_head.weight":
            main_sd["talker.codec_head.weight"] = v.to(torch.bfloat16)
        elif k.startswith("text_projection.0."):
            main_sd["talker.text_projection.linear_fc1." + k.split(".", 2)[2]] = v.to(torch.bfloat16)
        elif k.startswith("text_projection.2."):
            main_sd["talker.text_projection.linear_fc2." + k.split(".", 2)[2]] = v.to(torch.bfloat16)
        elif k.startswith("code_predictor.lm_head."):
            main_sd["talker." + k] = v.to(torch.bfloat16)
        elif k.startswith("code_predictor."):
            main_sd["talker.code_predictor.model." + k[len("code_predictor.") :]] = v.to(torch.bfloat16)
        else:
            main_sd["talker.model." + k] = v.to(torch.bfloat16)
    for k, v in spk.state_dict().items():
        main_sd["speaker_encoder." + k] = v.to(torch.bfloat16)
    save_file(main_sd, str(tiny_dir / "model.safetensors"))

    dec = SpeechTokenizer12HzDecoder(cfg.speech_decoder)
    dec_sd = {
        "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage": torch.ones(cfg.speech_decoder.codebook_size),
        "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum": torch.zeros(cfg.speech_decoder.codebook_size, 256),
        "decoder.quantizer.rvq_first.output_proj.weight": dec.rvq_first_out.weight.detach().clone(),
        "decoder.quantizer.rvq_rest.output_proj.weight": dec.rvq_rest_out.weight.detach().clone(),
    }
    for i in range(cfg.speech_decoder.num_quantizers - 1):
        dec_sd[f"decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage"] = torch.ones(cfg.speech_decoder.codebook_size)
        dec_sd[f"decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum"] = torch.zeros(cfg.speech_decoder.codebook_size, 256)
    for k, v in dec.state_dict().items():
        if k.startswith(("rvq_", "rope_")):
            continue
        if k.startswith("pre_in."):
            dec_sd["decoder.pre_transformer.input_proj." + k[len("pre_in.") :]] = v.clone()
        elif k.startswith("pre_out."):
            dec_sd["decoder.pre_transformer.output_proj." + k[len("pre_out.") :]] = v.clone()
        elif k.startswith("pre_norm."):
            dec_sd["decoder.pre_transformer.norm." + k[len("pre_norm.") :]] = v.clone()
        elif k.startswith("pre_layers."):
            mapped = k[len("pre_layers.") :]
            mapped = mapped.replace("self_attn_layer_scale", "self_attn_layer_scale.scale")
            mapped = mapped.replace("mlp_layer_scale", "mlp_layer_scale.scale")
            dec_sd["decoder.pre_transformer.layers." + mapped] = v.clone()
        else:
            dec_sd["decoder." + k] = v.clone()
    save_file(dec_sd, str(tiny_dir / "speech_tokenizer" / "model.safetensors"))

    import shutil
    import struct
    import subprocess

    out_core = tmp_path / "exported_core"
    cache_dir = tmp_path / "export_cache"
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from ignition.preparation.core_snapshot import export_options
    from ignition.preparation.model_core import export_core
    from ignition.preparation.protection import Publisher
    from ignition.preparation.rebuild_manifest import rebuild_weights_metadata

    pub = Publisher(
        Ed25519PrivateKey.from_private_bytes(bytes([19]) * 32),
        "local-development",
        "local-development",
        development=True,
    )
    options = {
        "model_id": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "served_names": ["Qwen3-TTS-12Hz-0.6B-Base"],
        "reserve_bytes": 0,
        "queue_capacity": 8,
        "frontend_workers": 2,
        "max_body_bytes": 32 << 20,
        "context_hint": "miniature test speech core",
        "capacity_hint": "single-stream speech core",
    }
    recorder = ModuleImages()
    with export_options(cache_dir), recorder:
        torch.cuda.set_device(0)
        storage = CoreStorage(rank=0, world=1, device=0)
        with storage:
            prepared = prepare(
                tiny_dir,
                PreparationConfig(device=0, prefill_chunk=64, max_context=64, retain_graphs=True),
                core_storage=storage,
            )
            catalog = rebuild_weights_metadata(prepared.rebuild_weights)
            assert catalog["unavailable"] == [], catalog["unavailable"]
            export_core(
                prepared,
                recorder,
                storage,
                out_core,
                options=options,
                publisher=pub,
                staging=staging_dir,
            )

    primary = out_core / "model.safetensors"
    assert primary.is_file()
    with primary.open("rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        primary_header = json.loads(fh.read(hlen))
    tensor_keys = [k for k in primary_header if k != "__metadata__"]
    assert "flare.manifest" in tensor_keys, tensor_keys
    assert all(k.startswith(("flare.", "frontend.", "align.")) for k in tensor_keys), tensor_keys
    weight_files = sorted((out_core / "weights").glob("*.safetensors"))
    assert [p.name for p in weight_files] == ["misc.safetensors"]

    flare_bin = shutil.which("flare")
    if flare_bin is not None:
        pub_keys_path = tmp_path / "publisher-keys.json"
        pub_keys_path.write_text(
            json.dumps(
                [
                    {
                        "public_key": list(pub.public_key),
                        "name": "Local development signer",
                        "namespace": "local-development",
                        "development": True,
                    }
                ]
            )
        )
        trust_path = tmp_path / "trust.toml"
        trust_path.write_text(
            f'[[trusted]]\nfingerprint = "{pub.fingerprint.hex()}"\n'
            f'namespace = "local-development"\npublic_key = "{pub.public_key.hex()}"\n'
            f'name = "Local development signer"\nidentity = "profile"\n'
        )
        inspected = json.loads(
            subprocess.check_output(
                [
                    flare_bin,
                    "inspect",
                    str(out_core),
                    "--json",
                    "--graphs",
                    "--memory-map",
                    "--publisher-keys",
                    str(pub_keys_path),
                    "--trust-store",
                    str(trust_path),
                ],
                text=True,
            )
        )
        assert inspected["core"]["signatures_verified"] is True
        rank0 = inspected["ranks"][0]
        assert rank0["external_extents"] == [], rank0["external_extents"]
        allocations = rank0["memory_map"]["allocations"]
        assert all(not a["name"].startswith("external-") for a in allocations), [a["name"] for a in allocations]
        assert all(a["address"] + a["nbytes"] <= (1 << 44) for a in allocations if a["memory"] == "DEVICE")
        graph_names = {g["name"] for g in rank0["execution_graphs"]}
        assert {"audio_encode", "prefill_64", "decode_1"}.issubset(graph_names), graph_names
