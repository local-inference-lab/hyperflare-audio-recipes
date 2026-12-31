# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, Jinja audio-length parity, and asset tests for the Qwen3-ASR-1.7B recipe."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.qwen3_asr.config import Qwen3AsrConfig
from hyperflare_audio_recipes.recipes.qwen3_asr.recipe import (
    ASR_CHANNELS,
    ASR_MAX_SAMPLES,
    ASR_SAMPLE_RATE,
    CANONICAL_LANGUAGES,
    TRANSCRIPTION_LANGUAGES,
)


def _cached_qwen3_asr_snapshot() -> Path | None:
    candidates = [
        Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-ASR-1.7B" / "snapshots",
        Path("/home/jl_fs/flare-cache/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots"),
    ]
    for root in candidates:
        if root.is_dir():
            snaps = sorted(p for p in root.iterdir() if p.is_dir() and (p / "config.json").is_file())
            if snaps:
                return snaps[0]
    return None


def _upstream_feat_extract_output_length(mel_len: int) -> int:
    leave = mel_len % 100
    feat = (leave - 1) // 2 + 1
    return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (mel_len // 100) * 13


def test_qwen3_asr_registered_and_offline_importable():
    reg = recipes()
    assert "qwen3-asr-1.7b" in reg
    recipe = reg["qwen3-asr-1.7b"]
    assert recipe.name == "qwen3_asr_1b7"
    assert recipe.page_tokens == 64
    ckpt = recipe.checkpoints[0]
    assert ckpt.repository == "Qwen/Qwen3-ASR-1.7B"
    assert ckpt.revision == "7278e1e70fe206f11671096ffdd38061171dd6e5"
    assert ckpt.stored_bytes == 4_698_521_512
    assert ckpt.device_bytes == 4_076_104_960
    assert ASR_SAMPLE_RATE == 16_000
    assert ASR_CHANNELS == 1
    assert ASR_MAX_SAMPLES == 480_000
    assert len(CANONICAL_LANGUAGES) == 30
    assert len(TRANSCRIPTION_LANGUAGES) == 60


def test_qwen3_asr_token_length_matches_upstream_for_all_mel_lengths():
    import torch

    from hyperflare_audio_recipes.recipes.qwen3_asr.model import compute_audio_token_length

    mels = torch.arange(1, 3001, dtype=torch.long)
    actual = compute_audio_token_length(mels).tolist()
    expected = [_upstream_feat_extract_output_length(m) for m in range(1, 3001)]
    assert actual == expected


def test_qwen3_asr_config_and_assets_from_cached_snapshot(tmp_path: Path):
    snap = _cached_qwen3_asr_snapshot()
    if snap is None:
        pytest.skip("Qwen3-ASR-1.7B snapshot not cached locally")
    from hyperflare_audio_recipes.recipes.qwen3_asr.bootstrap import runtime_assets

    cfg = Qwen3AsrConfig.from_checkpoint(snap)
    assert cfg.audio_start_token_id == 151669
    assert cfg.audio_end_token_id == 151670
    assert cfg.audio_token_id == 151676
    assert cfg.audio.num_mel_bins == 128
    assert cfg.audio.encoder_layers == 24
    assert cfg.audio.output_dim == 2048
    assert cfg.text.hidden_size == 2048
    assert cfg.text.num_hidden_layers == 28
    assert cfg.text.tie_word_embeddings is True

    for filename in ("vocab.json", "merges.txt", "tokenizer_config.json"):
        (tmp_path / filename).symlink_to(snap / filename)
    assets = runtime_assets(tmp_path)
    assert set(assets) == {"tokenizer", "chat_template"}
    parsed = json.loads(assets["tokenizer"]["text"])
    assert "model" in parsed and "added_tokens" in parsed
    assert "<|audio_pad|>" in assets["chat_template"]["text"]
