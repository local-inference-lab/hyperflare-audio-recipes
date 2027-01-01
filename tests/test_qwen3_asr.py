# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, Jinja audio-length parity, multi-slot batched decode parity, and asset tests for Qwen3-ASR-1.7B."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.qwen3_asr.config import (
    Qwen3AsrConfig,
    Qwen3AsrTextConfig,
)
from hyperflare_audio_recipes.recipes.qwen3_asr.recipe import (
    ASR_CHANNELS,
    ASR_MAX_SAMPLES,
    ASR_SAMPLE_RATE,
    CANONICAL_LANGUAGES,
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_CONCURRENCY,
    MAX_CONCURRENCY_LIMIT,
    MAX_CONTEXT_TOKENS,
    PAGE_TOKENS,
    PREFILL_CHUNK_TOKENS,
    TRANSCRIPTION_LANGUAGES,
    Qwen3AsrParameters,
)
from tests._paths import REPO_ROOT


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


def test_qwen3_asr_declaration_imports_without_gpu_or_torch():
    code = (
        "import sys\n"
        "from hyperflare_audio_recipes.recipes import recipes\n"
        "from hyperflare_audio_recipes.recipes.qwen3_asr import config, recipe\n"
        "forbidden = {'torch', 'transformers', 'safetensors', 'triton', 'b12x'}\n"
        "loaded = sorted(forbidden & set(sys.modules))\n"
        "assert not loaded, f'unexpected runtime imports: {loaded}'\n"
        "assert 'qwen3-asr-1.7b' in recipes()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_qwen3_asr_registered_and_offline_importable():
    reg = recipes()
    assert "qwen3-asr-1.7b" in reg
    recipe = reg["qwen3-asr-1.7b"]
    assert recipe.name == "qwen3_asr_1b7"
    assert recipe.context == MAX_CONTEXT_TOKENS == 2_048
    assert recipe.page_tokens == PAGE_TOKENS == 64
    assert recipe.parameters.max_concurrency == DEFAULT_MAX_CONCURRENCY == 8
    assert recipe.parameters.max_concurrency_limit == MAX_CONCURRENCY_LIMIT == 16
    assert recipe.parameters.prefill_chunk == PREFILL_CHUNK_TOKENS == 1_024
    assert DEFAULT_FEATURE_SLOTS == 16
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


def test_qwen3_asr_parameters_and_preparation_config_validation():
    from hyperflare_audio_recipes.recipes.qwen3_asr.bootstrap import PreparationConfig

    assert Qwen3AsrParameters().max_concurrency == 8
    assert Qwen3AsrParameters(max_concurrency=1).max_concurrency == 1
    assert Qwen3AsrParameters(max_concurrency=16).max_concurrency == 16
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        Qwen3AsrParameters(max_concurrency=0)
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        Qwen3AsrParameters(max_concurrency=17)
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        Qwen3AsrParameters(max_concurrency=True)  # type: ignore[arg-type]

    prep_cfg = PreparationConfig()
    assert prep_cfg.max_active == 8
    assert prep_cfg.feature_slots == 16
    assert prep_cfg.prefill_chunk == 1_024
    assert prep_cfg.max_context == 2_048
    assert PreparationConfig(max_active=16).max_active == 16
    with pytest.raises(ValueError, match="max_active in"):
        PreparationConfig(max_active=0)
    with pytest.raises(ValueError, match="max_active in"):
        PreparationConfig(max_active=17)
    with pytest.raises(ValueError, match="feature_slots must be positive"):
        PreparationConfig(feature_slots=0)
    with pytest.raises(ValueError, match="prefill_chunk must not exceed max_context"):
        PreparationConfig(prefill_chunk=4_096, max_context=2_048)


def test_qwen3_asr_text_decoder_multi_slot_and_batched_decode_parity_on_cpu():
    import torch

    from hyperflare_audio_recipes.recipes.qwen3_asr.model import Qwen3AsrTextDecoder

    torch.manual_seed(2026)
    cfg = Qwen3AsrTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        tie_word_embeddings=True,
    )
    max_ctx = 32
    prefill_chunk = 8
    dec = Qwen3AsrTextDecoder(cfg, max_ctx=max_ctx, prefill_chunk=prefill_chunk).float().eval()
    dec.rope_cos = dec.rope_cos.float()
    dec.rope_sin = dec.rope_sin.float()

    # Build two distinct prefill hidden sequences (simulating spliced audio + ChatML prompt tokens).
    hidden_a = torch.randn(1, prefill_chunk, cfg.hidden_size)
    hidden_b = torch.randn(1, prefill_chunk, cfg.hidden_size)
    q_len_a = 5
    q_len_b = 7
    step_toks_a = [17, 29, 43]
    step_toks_b = [31, 52, 68]

    def _run_single(hidden_1: torch.Tensor, q_len_val: int, step_toks: list[int]) -> list[torch.Tensor]:
        kv_k = torch.zeros((cfg.num_hidden_layers, 1, cfg.num_key_value_heads, max_ctx + 1, cfg.head_dim))
        kv_v = torch.zeros_like(kv_k)
        pc = torch.zeros(1, dtype=torch.int64)
        p_logits = dec.prefill(hidden_1, kv_k, kv_v, pc, torch.tensor([q_len_val]))
        pc += q_len_val
        outs = [p_logits[0]]
        for t_id in step_toks:
            d_logits = dec.decode(torch.tensor([t_id], dtype=torch.int64), kv_k, kv_v, pc)
            pc += 1
            outs.append(d_logits[0])
        return outs

    ref_a = _run_single(hidden_a, q_len_a, step_toks_a)
    ref_b = _run_single(hidden_b, q_len_b, step_toks_b)

    # Multi-slot execution in a 4-slot arena (active slots 0 and 2; unused slots 1 and 3).
    record_slots = 4
    kv_k_multi = torch.zeros((cfg.num_hidden_layers, record_slots, cfg.num_key_value_heads, max_ctx + 1, cfg.head_dim))
    kv_v_multi = torch.zeros_like(kv_k_multi)
    pc_multi = torch.zeros(record_slots, dtype=torch.int64)

    p_a = dec.prefill(
        hidden_a,
        kv_k_multi,
        kv_v_multi,
        pc_multi,
        torch.tensor([q_len_a]),
        slot=torch.tensor([0]),
        active=torch.tensor([True]),
    )
    pc_multi[0] = q_len_a
    slot0_kv_snapshot = kv_k_multi[:, 0].clone()

    # An inactive prefill with row_slot_ids == 0 must leave slot 0 KV state completely untouched.
    _ = dec.prefill(
        torch.randn_like(hidden_a),
        kv_k_multi,
        kv_v_multi,
        pc_multi,
        torch.tensor([prefill_chunk]),
        slot=torch.tensor([0]),
        active=torch.tensor([False]),
    )
    assert torch.equal(kv_k_multi[:, 0], slot0_kv_snapshot)

    p_b = dec.prefill(
        hidden_b,
        kv_k_multi,
        kv_v_multi,
        pc_multi,
        torch.tensor([q_len_b]),
        slot=torch.tensor([2]),
        active=torch.tensor([True]),
    )
    pc_multi[2] = q_len_b

    assert torch.allclose(p_a[0], ref_a[0], atol=1e-5)
    assert torch.allclose(p_b[0], ref_b[0], atol=1e-5)

    slot_arange = torch.arange(record_slots, dtype=torch.int64)

    # Step 1: advance ONLY slot 2 while slot 0 is paused and 3 inactive rows carry slot == 0.
    slots_step1 = torch.tensor([2, 0, 0, 0], dtype=torch.int64)
    active_step1 = torch.tensor([True, False, False, False])
    match_1 = active_step1.unsqueeze(1) & (slots_step1.unsqueeze(1) == slot_arange.unsqueeze(0))
    slot_active_1 = match_1.any(dim=0)
    slot_row_1 = match_1.to(torch.int64).argmax(dim=0)
    d_step1 = dec.decode(
        torch.tensor([step_toks_b[0], 99, 99, 99], dtype=torch.int64),
        kv_k_multi,
        kv_v_multi,
        pc_multi,
        slots=slots_step1,
        slot_active=slot_active_1,
        slot_row_idx=slot_row_1,
        active=active_step1,
    )
    assert torch.allclose(d_step1[0], ref_b[1], atol=1e-5)
    assert torch.equal(kv_k_multi[:, 0], slot0_kv_snapshot)
    pc_multi = torch.where(slot_active_1, pc_multi + 1, pc_multi)

    # Next 2 batched steps: advance BOTH slot 2 (steps 2, 3) and slot 0 (steps 1, 2) with 2 inactive slot-0 rows.
    slots_both = torch.tensor([2, 0, 0, 0], dtype=torch.int64)
    active_both = torch.tensor([True, True, False, False])
    match_both = active_both.unsqueeze(1) & (slots_both.unsqueeze(1) == slot_arange.unsqueeze(0))
    slot_active_both = match_both.any(dim=0)
    slot_row_both = match_both.to(torch.int64).argmax(dim=0)

    for idx_b, idx_a in ((1, 0), (2, 1)):
        d_batch = dec.decode(
            torch.tensor([step_toks_b[idx_b], step_toks_a[idx_a], 111, 122], dtype=torch.int64),
            kv_k_multi,
            kv_v_multi,
            pc_multi,
            slots=slots_both,
            slot_active=slot_active_both,
            slot_row_idx=slot_row_both,
            active=active_both,
        )
        assert torch.allclose(d_batch[0], ref_b[idx_b + 1], atol=1e-5)
        assert torch.allclose(d_batch[1], ref_a[idx_a + 1], atol=1e-5)
        assert float(kv_k_multi[:, 1].abs().max().item()) == 0.0
        assert float(kv_k_multi[:, 3].abs().max().item()) == 0.0
        pc_multi = torch.where(slot_active_both, pc_multi + 1, pc_multi)

    # Final step for slot 0 alone while slot 2 has finished.
    slots_end = torch.tensor([0, 0, 0, 0], dtype=torch.int64)
    active_end = torch.tensor([False, True, False, False])
    match_end = active_end.unsqueeze(1) & (slots_end.unsqueeze(1) == slot_arange.unsqueeze(0))
    d_end = dec.decode(
        torch.tensor([88, step_toks_a[2], 77, 66], dtype=torch.int64),
        kv_k_multi,
        kv_v_multi,
        pc_multi,
        slots=slots_end,
        slot_active=match_end.any(dim=0),
        slot_row_idx=match_end.to(torch.int64).argmax(dim=0),
        active=active_end,
    )
    assert torch.allclose(d_end[1], ref_a[3], atol=1e-5)


def test_qwen3_asr_token_length_matches_upstream_for_all_mel_lengths():
    import torch

    from hyperflare_audio_recipes.recipes.qwen3_asr.model import (
        compute_audio_token_length,
    )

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
