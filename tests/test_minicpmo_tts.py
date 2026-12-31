# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, pure-Python ONNX loader, and SM120 CoreStorage export tests for MiniCPM-o 5.5 speech."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.minicpmo_tts.onnx_loader import (
    extract_campplus_state_dict,
    extract_s3_tokenizer_state_dict,
)
from hyperflare_audio_recipes.recipes.minicpmo_tts.recipe import (
    CHUNK_SPEECH_TOKENS,
    DEFAULT_MAX_TOKENS_OFFSET,
    DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN,
    DEFAULT_SPEECH_LANGUAGE,
    MAX_REF_AUDIO_SAMPLES,
    SPEECH_LANGUAGES,
    STREAM_SPEC,
)
from hyperflare_audio_recipes.recipes.minicpmo_tts.talker import MiniCPMTtsConfig


def _cached_minicpmo_snapshot() -> Path | None:
    from huggingface_hub.constants import HF_HUB_CACHE

    hub_root = Path(HF_HUB_CACHE) / "models--openbmb--MiniCPM-o-5_5" / "snapshots"
    if not hub_root.is_dir():
        return None
    snapshots = sorted(p for p in hub_root.iterdir() if p.is_dir() and (p / "config.json").is_file())
    return snapshots[0] if snapshots else None


def test_minicpmo_tts_registered_and_offline_importable():
    reg = recipes()
    assert "minicpm-o-5.5-speech" in reg
    recipe = reg["minicpm-o-5.5-speech"]
    assert recipe.name == "minicpm_o_5_5_speech"
    assert recipe.served_model_name == "MiniCPM-o-5_5-Speech"
    assert recipe.page_tokens == 64
    ckpt = recipe.checkpoints[0]
    assert ckpt.repository == "openbmb/MiniCPM-o-5_5"
    assert ckpt.revision == "b2edea784972888c43d42ce5c76d97ea5814d4b9"
    assert ckpt.stored_bytes == 71_889_658_276
    assert ckpt.device_bytes == 1_709_505_400
    assert STREAM_SPEC.sample_rate == 24_000
    assert STREAM_SPEC.channels == 1
    assert STREAM_SPEC.samples_per_step == 15_360
    assert MAX_REF_AUDIO_SAMPLES == 360_000
    assert CHUNK_SPEECH_TOKENS == 8
    assert DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN == 4
    assert DEFAULT_MAX_TOKENS_OFFSET == 8
    assert SPEECH_LANGUAGES == ("en", "zh")
    assert DEFAULT_SPEECH_LANGUAGE == "en"


def test_minicpmo_tts_config_and_pure_python_onnx_extractors():
    snap = _cached_minicpmo_snapshot()
    if snap is None:
        pytest.skip("openbmb/MiniCPM-o-5_5 snapshot not cached locally")
    cfg = MiniCPMTtsConfig.from_checkpoint(snap)
    assert cfg.hidden_size == 768
    assert cfg.num_hidden_layers == 20
    assert cfg.num_attention_heads == 12
    assert cfg.num_audio_tokens == 6562
    assert cfg.codec_eos_token_id == 6561
    assert cfg.audio_bos_token_id == 248100
    assert cfg.text_eos_token_id == 248101
    assert cfg.num_text_tokens == 248144
    assert cfg.input_vocab_size == 248168

    voc_dir = snap / "assets" / "token2wav_causal_vocoder"
    camp_sd = extract_campplus_state_dict(voc_dir / "campplus.onnx")
    assert "head.conv1.weight" in camp_sd
    assert "xvector.dense.linear.weight" in camp_sd

    s3_sd = extract_s3_tokenizer_state_dict(voc_dir / "speech_tokenizer_v2_25hz.onnx")
    assert "encoder.conv1.weight" in s3_sd
    assert "quantizer.codebook.project_down.weight" in s3_sd


def test_minicpmo_tts_preparation_config_validation():
    from hyperflare_audio_recipes.recipes.minicpmo_tts.bootstrap import (
        PreparationConfig,
    )

    cfg = PreparationConfig()
    assert cfg.prefill_chunk == 512
    assert cfg.max_context == 2_048
    assert cfg.feature_slots == 2
    with pytest.raises(ValueError, match="prefill_chunk must not exceed max_context"):
        PreparationConfig(prefill_chunk=1024, max_context=512)
    with pytest.raises(ValueError, match="max_active == 1"):
        PreparationConfig(max_active=2)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)
def test_minicpmo_tts_tiny_44bit_core_storage_export(tmp_path: Path):
    import sys

    import torch

    snap = _cached_minicpmo_snapshot()
    if snap is None:
        pytest.skip("openbmb/MiniCPM-o-5_5 snapshot not cached locally")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from ignition.preparation.protection import Publisher
    from safetensors.torch import save_file

    from hyperflare_audio_recipes.recipes.minicpmo_tts.talker import MiniCPMTtsTalker

    # Build a miniature 2-layer talker checkpoint symlinked to the real vocoder assets.
    raw_cfg = json.loads((snap / "config.json").read_text())
    raw_cfg["tts_config"]["num_hidden_layers"] = 2
    raw_cfg["tts_config"]["hidden_size"] = 192
    raw_cfg["tts_config"]["intermediate_size"] = 384
    raw_cfg["tts_config"]["num_attention_heads"] = 3
    raw_cfg["tts_config"]["num_key_value_heads"] = 3

    tiny_dir = tmp_path / "tiny_minicpmo"
    (tiny_dir / "assets").mkdir(parents=True)
    (tiny_dir / "config.json").write_text(json.dumps(raw_cfg))
    for fn in ("tokenizer.json", "tokenizer_config.json"):
        if (snap / fn).is_file():
            (tiny_dir / fn).symlink_to(snap / fn)
    (tiny_dir / "assets" / "token2wav_causal_vocoder").symlink_to(snap / "assets" / "token2wav_causal_vocoder")

    t_cfg = MiniCPMTtsConfig.from_checkpoint(tiny_dir)
    tiny_talker = MiniCPMTtsTalker(t_cfg)
    sd = {
        "tts.emb_text.weight": tiny_talker.emb_text.weight.detach().to(torch.bfloat16),
        "tts.emb_code.0.weight": tiny_talker.emb_code.weight.detach().to(torch.bfloat16),
        "tts.model.norm.weight": tiny_talker.norm.weight.detach().to(torch.bfloat16),
        "tts.head_code.0.parametrizations.weight.original0": torch.ones((t_cfg.num_audio_tokens, 1), dtype=torch.bfloat16),
        "tts.head_code.0.parametrizations.weight.original1": tiny_talker.head_code.weight.detach().to(torch.bfloat16),
    }
    for k, v in tiny_talker.state_dict().items():
        if k.startswith("layers."):
            sd[f"tts.model.{k}"] = v.detach().to(torch.bfloat16)
    save_file(sd, str(tiny_dir / "model.safetensors"))

    out_core = tmp_path / "exported_core"
    cache_dir = tmp_path / "export_cache"
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Run CoreStorage export in an isolated process so the process-singleton VMM allocator
    # does not collide with other CoreStorage tests in the same pytest session.
    worker_code = """
import sys
from pathlib import Path
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
from ignition.preparation.rebuild_manifest import rebuild_weights_metadata
from hyperflare_audio_recipes.recipes.minicpmo_tts.bootstrap import PreparationConfig, prepare

tiny_dir, out_core, cache_dir, staging_dir = (Path(p) for p in sys.argv[1:5])
pub = Publisher(
    Ed25519PrivateKey.from_private_bytes(bytes([23]) * 32),
    "local-development",
    "local-development",
    development=True,
)
options = {
    "model_id": "openbmb/MiniCPM-o-5_5",
    "served_names": ["MiniCPM-o-5_5-Speech", "minicpm-o-5.5-speech"],
    "reserve_bytes": 0,
    "queue_capacity": 8,
    "frontend_workers": 2,
    "max_body_bytes": 32 << 20,
    "context_hint": "miniature test MiniCPM-o speech core",
    "capacity_hint": "single-stream speech core",
}
recorder = ModuleImages()
with export_options(cache_dir), recorder:
    torch.cuda.set_device(0)
    storage = CoreStorage(rank=0, world=1, device=0)
    with storage:
        prepared = prepare(
            tiny_dir,
            PreparationConfig(device=0, prefill_chunk=64, max_context=64, feature_slots=1, retain_graphs=True),
            core_storage=storage,
        )
        catalog = rebuild_weights_metadata(prepared.rebuild_weights)
        assert catalog["unavailable"] == [], catalog["unavailable"]
        speech_fe = prepared.server_config["model_contract"]["frontend"]["speech"]
        assert list(speech_fe["languages"]) == ["en", "zh"], speech_fe
        assert speech_fe["default_language"] == "en", speech_fe
        # Verify built-in default voice replay when audio_feature_slots[0] == -1 (omitted ref_audio),
        # then reset mutable request/cursor state via init before exporting.
        prepared.buffers["audio_feature_slots"].fill_(-1)
        prepared.buffers["query_lengths"].fill_(4)
        prepared.buffers["token_ids"][:4].copy_(torch.tensor([10, 20, 30, 40], device="cuda:0", dtype=torch.int32))
        prepared.graphs["prefill_64"].replay()
        torch.cuda.synchronize(0)
        assert torch.isfinite(prepared.buffers["audio_pcm"]).all()
        prepared.graphs["init"].replay()
        torch.cuda.synchronize(0)
        export_core(
            prepared,
            recorder,
            storage,
            out_core,
            options=options,
            publisher=pub,
            staging=staging_dir,
        )
"""
    subprocess.run(
        [sys.executable, "-c", worker_code, str(tiny_dir), str(out_core), str(cache_dir), str(staging_dir)],
        check=True,
    )

    pub = Publisher(
        Ed25519PrivateKey.from_private_bytes(bytes([23]) * 32),
        "local-development",
        "local-development",
        development=True,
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
