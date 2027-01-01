# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU contract tests and opt-in SM120 GPU parity/CUDA-graph tests for Moshi."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.moshi import (
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_CONCURRENCY,
    MAX_CONCURRENCY_LIMIT,
    RECIPE,
    STREAM_SPEC,
    MoshiParameters,
)

MOSHI_SNAPSHOT = Path(
    "/home/jl_fs/flare-cache/hub/models--kyutai--moshiko-pytorch-bf16/snapshots/2bfc9ae6e89079a5cc7ed2a68436010d91a3d289"
)
MOSHI_REF_SRC = Path("/home/jl_fs/moshi/moshi")


def test_moshi_recipe_declaration_is_offline_importable():
    """Verify recipe declaration imports no GPU, PyTorch, Safetensors, or b12x modules."""
    code = (
        "import sys\n"
        "import hyperflare_audio_recipes.recipes.moshi.recipe as r\n"
        "forbidden = {'torch', 'safetensors', 'b12x', 'transformers', 'triton'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports: {loaded}'\n"
        "assert r.RECIPE.name == 'moshiko_pytorch_bf16'\n"
        "assert r.DEFAULT_MAX_CONCURRENCY == 4\n"
        "assert r.MAX_CONCURRENCY_LIMIT == 8\n"
        "assert r.DEFAULT_FEATURE_SLOTS == 8\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_moshi_recipe_registration_parameter_validation_and_memory_planning():
    from ignition.planning import Gpu, fit

    reg = recipes()
    assert "moshiko-pytorch-bf16" in reg
    assert reg["moshiko-pytorch-bf16"] is RECIPE
    assert STREAM_SPEC.sample_rate == 24_000
    assert STREAM_SPEC.channels == 1
    assert STREAM_SPEC.samples_per_step == 1_920
    assert DEFAULT_MAX_CONCURRENCY == 4
    assert MAX_CONCURRENCY_LIMIT == 8
    assert DEFAULT_FEATURE_SLOTS == 8

    default_params = MoshiParameters()
    assert default_params.max_concurrency == 4
    assert default_params.max_concurrency_limit == 8
    assert default_params.quantization == "bf16"
    assert MoshiParameters(max_concurrency=1, quantization="bf16").max_concurrency == 1
    assert MoshiParameters(max_concurrency=8, quantization="mxfp8").max_concurrency == 8

    ckpt = RECIPE.checkpoints[0]
    assert ckpt.revision == "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289"
    bf16_bytes = RECIPE.weights_bytes(ckpt, 1, default_params)
    mxfp8_bytes = RECIPE.weights_bytes(ckpt, 1, MoshiParameters(quantization="mxfp8"))
    assert bf16_bytes == ckpt.device_bytes
    assert mxfp8_bytes == ckpt.online_quantized_device_bytes["mxfp8"]
    assert mxfp8_bytes < bf16_bytes

    for bad_concurrency in (0, -1, 9, True, False):
        with pytest.raises(ValueError, match="max_concurrency"):
            MoshiParameters(max_concurrency=bad_concurrency)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported Moshi quantization"):
        MoshiParameters(quantization="int4")

    # Verify default max_concurrency=4 memory planning fits 32 GB (MXFP8) and 96 GB (BF16) GPUs.
    gpu_32g = Gpu(
        index=0,
        name="32GB SM120",
        uuid="GPU-0",
        total_bytes=32 * (1 << 30),
        free_bytes=30 * (1 << 30),
        capability=(12, 0),
    )
    gpu_96g = Gpu(
        index=0,
        name="96GB SM120",
        uuid="GPU-0",
        total_bytes=96 * (1 << 30),
        free_bytes=94 * (1 << 30),
        capability=(12, 0),
    )
    plan_32g_mxfp8 = fit(
        RECIPE,
        ckpt,
        (gpu_32g,),
        parameters=MoshiParameters(quantization="mxfp8", max_concurrency=4),
    )
    plan_96g_bf16 = fit(
        RECIPE,
        ckpt,
        (gpu_96g,),
        parameters=MoshiParameters(quantization="bf16", max_concurrency=4),
    )
    plan_96g_bf16_8 = fit(
        RECIPE,
        ckpt,
        (gpu_96g,),
        parameters=MoshiParameters(quantization="bf16", max_concurrency=8),
    )
    assert plan_32g_mxfp8.fits
    assert plan_96g_bf16.fits
    assert plan_96g_bf16_8.fits


def test_moshi_preparation_config_and_tokenizer_conversion(tmp_path: Path):
    """Verify PreparationConfig bounds, session identity, and SentencePiece `.model` -> `tokenizer.json` conversion."""
    torch = pytest.importorskip("torch")
    from hyperflare_audio_recipes.recipes.moshi.bootstrap import (
        PreparationConfig,
        _session_identity,
        runtime_assets,
    )
    from hyperflare_audio_recipes.recipes.moshi.lm import seeded_topk_sample

    cfg = PreparationConfig()
    assert cfg.max_active == 4
    assert cfg.feature_slots == 8
    assert cfg.max_context == 3_008
    assert PreparationConfig(max_active=1).max_active == 1
    assert PreparationConfig(max_active=8).max_active == 8
    for bad_active in (0, 9, True):
        with pytest.raises(ValueError, match="max_active"):
            PreparationConfig(max_active=bad_active)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PreparationConfig(max_context=128)

    (tmp_path / "tokenizer_spm_32k_3.model").write_bytes(b"synthetic-spm")
    id_mc4_bf16 = _session_identity(tmp_path, PreparationConfig(max_active=4))
    id_mc1_bf16 = _session_identity(tmp_path, PreparationConfig(max_active=1))
    id_mc4_mxfp8 = _session_identity(
        tmp_path,
        PreparationConfig(parameters=MoshiParameters(quantization="mxfp8"), max_active=4),
    )
    assert len({id_mc4_bf16, id_mc1_bf16, id_mc4_mxfp8}) == 3

    # Deterministic SplitMix64 Gumbel-top-k sampler reproducibility & greedy fallback.
    logits = torch.tensor([[1.0, 4.0, 2.0, -1.0], [0.5, -0.5, 3.5, 1.5]], dtype=torch.float32)
    seeds = torch.tensor([12345, 67890], dtype=torch.uint64)
    steps = torch.tensor([7, 7], dtype=torch.uint64)
    s1 = seeded_topk_sample(
        logits,
        seed_u64=seeds,
        step_counter_u64=steps,
        codebook_idx=3,
        temperature=torch.tensor([0.8, 0.8]),
        top_k=torch.tensor([2, 2], dtype=torch.int32),
    )
    s2 = seeded_topk_sample(
        logits,
        seed_u64=seeds,
        step_counter_u64=steps,
        codebook_idx=3,
        temperature=torch.tensor([0.8, 0.8]),
        top_k=torch.tensor([2, 2], dtype=torch.int32),
    )
    assert torch.equal(s1, s2)
    greedy = seeded_topk_sample(
        logits,
        seed_u64=seeds,
        step_counter_u64=steps,
        codebook_idx=3,
        temperature=torch.tensor([0.0, 0.8]),
        top_k=torch.tensor([250, 1], dtype=torch.int32),
    )
    assert greedy.tolist() == [1, 2]

    if MOSHI_SNAPSHOT.is_dir():
        from tokenizers import Tokenizer

        assets = runtime_assets(MOSHI_SNAPSHOT)
        tok = Tokenizer.from_str(assets["tokenizer"]["text"])
        assert tok.get_vocab_size() == 32_000
        ids = tok.encode("Hello, how can I help you today?", add_special_tokens=False).ids
        assert ids == [11725, 261, 452, 314, 293, 618, 304, 1497, 330]
        assert tok.decode(ids) == "Hello, how can I help you today?"


def test_moshi_synthetic_inactive_row_isolation_cpu():
    """Verify inactive batch rows perform zero state mutation across Mimi and MoshiLM."""
    torch = pytest.importorskip("torch")
    from hyperflare_audio_recipes.recipes.moshi.lm import MoshiLMConfig, PreparedMoshiLM
    from hyperflare_audio_recipes.recipes.moshi.mimi import PreparedMimiCodec

    prev_mkldnn = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = False
    try:
        torch.manual_seed(7)
        codec = PreparedMimiCodec(num_layers=2).eval()
        mimi_state = codec.allocate_state(batch_size=2, device=torch.device("cpu"), dtype=torch.float32)

        # Snapshot row 1 initial state, then step with active_mask=[True, False].
        row1_prev_before = mimi_state.enc_conv_prevs[0][1].clone()
        pcm = torch.randn(2, 1, 1_920)
        active = torch.tensor([True, False])
        codes = codec.encode_step(pcm, mimi_state, active_mask=active)
        assert codes.shape == (2, 8, 1)
        assert int(mimi_state.enc_tr_offset[0].item()) == 2
        assert int(mimi_state.enc_tr_offset[1].item()) == 0
        assert torch.equal(mimi_state.enc_conv_prevs[0][1], row1_prev_before)
        assert int(mimi_state.downsample_first[0].item()) == 0
        assert int(mimi_state.downsample_first[1].item()) == 1

        wav_out = codec.decode_step(codes, mimi_state, active_mask=active)
        assert wav_out.shape == (2, 1, 1_920)
        assert int(mimi_state.dec_tr_offset[0].item()) == 2
        assert int(mimi_state.dec_tr_offset[1].item()) == 0

        tiny_cfg = MoshiLMConfig(
            dim=64,
            num_heads=4,
            num_layers=2,
            ffn_hidden=128,
            context=32,
            kv_capacity=64,
            text_card=128,
            audio_card=64,
            depformer_dim=32,
            depformer_heads=4,
            depformer_layers=2,
            depformer_ffn_hidden=64,
        )
        lm = PreparedMoshiLM(tiny_cfg, dtype=torch.float32).eval()
        for p in lm.parameters():
            torch.nn.init.normal_(p, mean=0.0, std=0.02)
        lm_state = lm.allocate_state(batch_size=2, device=torch.device("cpu"), dtype=torch.float32)
        row1_kv_before = lm_state.temporal_kv[:, :, 1].clone()
        row1_delay_before = lm_state.delay_cache[1].clone()

        user_codes = torch.randint(0, 64, (2, 8, 1))
        _out0, ready0 = lm.step_frame(user_codes, lm_state, active_mask=active, use_sampling=False)
        assert not bool(ready0[0].item())  # step 0 fills delay=1 pipeline
        out1, ready1 = lm.step_frame(user_codes, lm_state, active_mask=active, use_sampling=False)
        assert bool(ready1[0].item()) and not bool(ready1[1].item())
        assert out1.shape == (2, 9, 1)
        assert int(lm_state.offsets[0].item()) == 2
        assert int(lm_state.offsets[1].item()) == 0
        assert torch.equal(lm_state.temporal_kv[:, :, 1], row1_kv_before)
        assert torch.equal(lm_state.delay_cache[1], row1_delay_before)
    finally:
        torch.backends.mkldnn.enabled = prev_mkldnn


def test_moshi_multislot_batched_prefill_and_decode_parity_cpu():
    """Verify two concurrent streams + inactive slot-0 padding rows match single-stream outputs bit-for-bit."""
    torch = pytest.importorskip("torch")
    from hyperflare_audio_recipes.recipes.moshi.lm import (
        MoshiLMConfig,
        PreparedMoshiLM,
        seeded_topk_sample,
    )
    from hyperflare_audio_recipes.recipes.moshi.mimi import PreparedMimiCodec
    from hyperflare_audio_recipes.recipes.moshi.recipe import (
        ACTIVE_AUDIO_CODEBOOKS,
        TEXT_EOS_TOKEN_ID,
        TEXT_PAD_TOKEN_ID,
    )

    prev_mkldnn = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = False
    try:
        torch.manual_seed(2026)
        cpu = torch.device("cpu")
        tiny_cfg = MoshiLMConfig(
            dim=64,
            num_heads=4,
            num_layers=2,
            ffn_hidden=128,
            context=32,
            kv_capacity=64,
            text_card=128,
            audio_card=64,
            depformer_dim=32,
            depformer_heads=4,
            depformer_layers=2,
            depformer_ffn_hidden=64,
        )
        lm = PreparedMoshiLM(tiny_cfg, dtype=torch.float32).eval()
        for param in lm.parameters():
            torch.nn.init.normal_(param, mean=0.0, std=0.02)
        codec = PreparedMimiCodec(num_layers=2).eval()

        prefill_frames = 12
        silence_codes = torch.full((1, ACTIVE_AUDIO_CODEBOOKS, 1), 3, dtype=torch.int64)
        u_codes_a = torch.randint(0, tiny_cfg.audio_card, (1, ACTIVE_AUDIO_CODEBOOKS, prefill_frames))
        u_codes_b = torch.randint(0, tiny_cfg.audio_card, (1, ACTIVE_AUDIO_CODEBOOKS, prefill_frames))
        u_codes_c = torch.randint(0, tiny_cfg.audio_card, (1, ACTIVE_AUDIO_CODEBOOKS, prefill_frames))
        t_pre_a = torch.tensor([5], dtype=torch.int64)
        t_pre_b = torch.tensor([8], dtype=torch.int64)
        t_pre_c = torch.tensor([6], dtype=torch.int64)

        seed_a = 111_111
        seed_b = 222_222
        seed_c = 333_333
        temp_a, topk_a = 0.8, 16
        temp_b, topk_b = 0.65, 8
        decode_steps = 4

        def _prefill_one_slot(
            lm_state,
            mimi_state,
            slot_tensor,
            u_codes,
            t_pre,
            seed_val: int,
            temp_val: float,
            topk_val: int,
        ):
            num_slots = lm_state.offsets.shape[0]
            slot_arange = torch.arange(num_slots, dtype=torch.int64)
            active_1 = torch.tensor([True])
            slot_mask = slot_arange == slot_tensor[0]

            lm_state.reset_rows(slot_mask, lm.UNGENERATED_ID)
            mimi_state.reset_rows(slot_mask)

            seq = torch.zeros((1, 1 + tiny_cfg.n_q, prefill_frames), dtype=torch.int64)
            seq[:, :, 0] = lm.initial_tokens[:, :, 0]
            seq[:, 0, 1:] = TEXT_PAD_TOKEN_ID
            seq[:, 1, 1:] = silence_codes[:, 0, 0]
            seq[:, 2:9, 1] = tiny_cfg.audio_card
            seq[:, 2:9, 2:] = silence_codes[:, 1:8, :]
            seq[:, 9, 1:] = u_codes[:, 0, : prefill_frames - 1]
            seq[:, 10:17, 1] = tiny_cfg.audio_card
            seq[:, 10:17, 2:] = u_codes[:, 1:8, : prefill_frames - 2]

            _ = lm.forward_temporal_sequence(seq, lm_state, active_1, slots=slot_tensor)
            lm_state.offsets.copy_(torch.where(slot_mask, t_pre, lm_state.offsets))

            slot_delay = lm_state.delay_cache.index_select(0, slot_tensor).clone()
            ct = slot_delay.shape[2]
            p_prev = ((t_pre - 1) % ct).view(1, 1, 1)
            p_curr = (t_pre % ct).view(1, 1, 1)
            slot_delay[:, :1, :].scatter_(2, p_curr, torch.full((1, 1, 1), TEXT_PAD_TOKEN_ID, dtype=torch.int64))
            slot_delay[:, 1:9, :].scatter_(2, p_curr.expand(1, 8, 1), silence_codes)
            slot_delay[:, 2:9, :].scatter_(2, p_prev.expand(1, 7, 1), silence_codes[:, 1:8, :])
            u_prev_idx = (t_pre - 2).clamp(0, prefill_frames - 1).view(1, 1, 1).expand(1, 7, 1)
            slot_delay[:, 10:17, :].scatter_(2, p_curr.expand(1, 7, 1), u_codes[:, 1:8, :].gather(2, u_prev_idx))
            lm_state.delay_cache.index_copy_(0, slot_tensor, slot_delay)

            u_last_idx = (t_pre - 1).clamp(0, prefill_frames - 1).view(1, 1, 1).expand(1, 8, 1)
            u_last = u_codes.gather(2, u_last_idx)
            delayed_in = lm.prepare_step_input(u_last, lm_state, active_1, slots=slot_tensor)
            h_last, text_logits = lm.forward_temporal_step(delayed_in, lm_state, active_1, slots=slot_tensor)
            logits_f32 = text_logits.float()
            logits_f32[:, TEXT_EOS_TOKEN_ID] = -1e9
            sampled_text = seeded_topk_sample(
                logits_f32,
                seed_u64=torch.tensor([seed_val], dtype=torch.uint64),
                step_counter_u64=torch.tensor([1], dtype=torch.uint64),
                codebook_idx=99,
                temperature=torch.tensor([temp_val], dtype=torch.float32),
                top_k=torch.tensor([topk_val], dtype=torch.int32),
            )
            audio_tokens, _ = lm.forward_depformer_unrolled(
                sampled_text,
                h_last,
                lm_state,
                sample_fn=lambda l, cb: seeded_topk_sample(
                    l,
                    seed_u64=torch.tensor([seed_val], dtype=torch.uint64),
                    step_counter_u64=torch.tensor([1], dtype=torch.uint64),
                    codebook_idx=cb,
                    temperature=torch.tensor([temp_val], dtype=torch.float32),
                    top_k=torch.tensor([topk_val], dtype=torch.int32),
                ),
            )
            undelayed, ready = lm.commit_and_undelay(
                sampled_text,
                audio_tokens,
                lm_state,
                active_1,
                slots=slot_tensor,
            )
            dec_codes = torch.where(
                ready[:, None, None],
                undelayed[:, 1 : ACTIVE_AUDIO_CODEBOOKS + 1, :].clamp(0, tiny_cfg.audio_card - 1),
                silence_codes,
            )
            pcm = codec.decode_step(dec_codes, mimi_state, active_mask=active_1 & ready, slots=slot_tensor)
            return undelayed, ready, pcm

        def _run_single_stream(u_codes, t_pre, seed_val: int, temp_val: float, topk_val: int):
            s_lm = lm.allocate_state(1, device=cpu, dtype=torch.float32)
            s_mimi = codec.allocate_state(1, device=cpu, dtype=torch.float32)
            slot_0 = torch.tensor([0], dtype=torch.int64)
            und0, rdy0, pcm0 = _prefill_one_slot(s_lm, s_mimi, slot_0, u_codes, t_pre, seed_val, temp_val, topk_val)
            outs_und = [und0[0]]
            outs_rdy = [rdy0[0]]
            outs_pcm = [pcm0[0]]
            act_1 = torch.tensor([True])
            for step in range(decode_steps):
                ctr = torch.tensor([step + 2], dtype=torch.uint64)
                d_in = lm.prepare_step_input(silence_codes, s_lm, act_1)
                h_last, t_logits = lm.forward_temporal_step(d_in, s_lm, act_1)
                s_txt = seeded_topk_sample(
                    t_logits.float(),
                    seed_u64=torch.tensor([seed_val], dtype=torch.uint64),
                    step_counter_u64=ctr,
                    codebook_idx=99,
                    temperature=torch.tensor([temp_val], dtype=torch.float32),
                    top_k=torch.tensor([topk_val], dtype=torch.int32),
                )
                a_toks, _ = lm.forward_depformer_unrolled(
                    s_txt,
                    h_last,
                    s_lm,
                    sample_fn=lambda l, cb, c=ctr: seeded_topk_sample(
                        l,
                        seed_u64=torch.tensor([seed_val], dtype=torch.uint64),
                        step_counter_u64=c,
                        codebook_idx=cb,
                        temperature=torch.tensor([temp_val], dtype=torch.float32),
                        top_k=torch.tensor([topk_val], dtype=torch.int32),
                    ),
                )
                und, rdy = lm.commit_and_undelay(s_txt, a_toks, s_lm, act_1)
                d_codes = torch.where(
                    rdy[:, None, None],
                    und[:, 1 : ACTIVE_AUDIO_CODEBOOKS + 1, :].clamp(0, tiny_cfg.audio_card - 1),
                    silence_codes,
                )
                pcm = codec.decode_step(d_codes, s_mimi, active_mask=act_1 & rdy)
                outs_und.append(und[0])
                outs_rdy.append(rdy[0])
                outs_pcm.append(pcm[0])
            return outs_und, outs_rdy, outs_pcm

        ref_a_und, ref_a_rdy, ref_a_pcm = _run_single_stream(u_codes_a, t_pre_a, seed_a, temp_a, topk_a)
        ref_b_und, ref_b_rdy, ref_b_pcm = _run_single_stream(u_codes_b, t_pre_b, seed_b, temp_b, topk_b)

        # Multi-slot arena (`record_slots = 4`, `max_active = 4`):
        # - Slot 0 holds a paused prefilled stream C (must stay untouched while inactive rows have slot == 0!).
        # - Slot 3 holds active stream A; Slot 1 holds active stream B; Slot 2 stays unused.
        record_slots = 4
        max_active = 4
        multi_lm = lm.allocate_state(record_slots, device=cpu, dtype=torch.float32)
        multi_mimi = codec.allocate_state(record_slots, device=cpu, dtype=torch.float32)

        _ = _prefill_one_slot(
            multi_lm, multi_mimi, torch.tensor([0]), u_codes_c, t_pre_c, seed_c, 0.8, 16
        )
        slot0_kv_snap = multi_lm.temporal_kv[:, :, 0].clone()
        slot0_off_snap = multi_lm.offsets[0].clone()
        slot0_delay_snap = multi_lm.delay_cache[0].clone()
        slot0_mimi_kv_snap = multi_mimi.dec_tr_kv[:, :, 0].clone()
        slot0_mimi_off_snap = multi_mimi.dec_tr_offset[0].clone()
        slot0_mimi_final_snap = multi_mimi.dec_final_prev[0].clone()
        slot2_kv_snap = multi_lm.temporal_kv[:, :, 2].clone()

        und_a0, rdy_a0, pcm_a0 = _prefill_one_slot(
            multi_lm, multi_mimi, torch.tensor([3]), u_codes_a, t_pre_a, seed_a, temp_a, topk_a
        )
        und_b0, rdy_b0, pcm_b0 = _prefill_one_slot(
            multi_lm, multi_mimi, torch.tensor([1]), u_codes_b, t_pre_b, seed_b, temp_b, topk_b
        )
        assert torch.equal(und_a0[0], ref_a_und[0])
        assert torch.equal(rdy_a0[0], ref_a_rdy[0])
        assert torch.equal(pcm_a0[0], ref_a_pcm[0])
        assert torch.equal(und_b0[0], ref_b_und[0])
        assert torch.equal(rdy_b0[0], ref_b_rdy[0])
        assert torch.equal(pcm_b0[0], ref_b_pcm[0])

        slot_seeds = torch.tensor([seed_c, seed_b, 0, seed_a], dtype=torch.int64)
        slot_temps = torch.tensor([0.8, temp_b, 1.0, temp_a], dtype=torch.float32)
        slot_topks = torch.tensor([16, topk_b, 1, topk_a], dtype=torch.int32)
        slot_ctrs = torch.tensor([1, 1, 0, 1], dtype=torch.int64)

        for step in range(decode_steps):
            # Alternate row packing ([3, 1, 0, 0] vs [1, 3, 0, 0]) while inactive rows 2..3 point to slot 0!
            if step % 2 == 0:
                slots = torch.tensor([3, 1, 0, 0], dtype=torch.int64)
                row_a, row_b = 0, 1
            else:
                slots = torch.tensor([1, 3, 0, 0], dtype=torch.int64)
                row_a, row_b = 1, 0
            active = torch.tensor([True, True, False, False])
            slot_arange = torch.arange(record_slots, dtype=torch.int64)
            match_bs = active.unsqueeze(1) & (slots.unsqueeze(1) == slot_arange.unsqueeze(0))
            slot_active = match_bs.to(torch.int64).sum(dim=0) == 1
            slot_ctrs = torch.where(slot_active, slot_ctrs + 1, slot_ctrs)

            sil_batch = silence_codes.expand(max_active, -1, -1)
            d_in = lm.prepare_step_input(sil_batch, multi_lm, active, slots=slots)
            h_last, t_logits = lm.forward_temporal_step(d_in, multi_lm, active, slots=slots)

            row_seeds = slot_seeds.index_select(0, slots)
            row_ctrs = slot_ctrs.index_select(0, slots)
            row_temps = slot_temps.index_select(0, slots)
            row_topks = slot_topks.index_select(0, slots)

            s_txt = seeded_topk_sample(
                t_logits.float(),
                seed_u64=row_seeds,
                step_counter_u64=row_ctrs,
                codebook_idx=99,
                temperature=row_temps,
                top_k=row_topks,
            )
            a_toks, _ = lm.forward_depformer_unrolled(
                s_txt,
                h_last,
                multi_lm,
                sample_fn=lambda l, cb, rs=row_seeds, rc=row_ctrs, rt=row_temps, rk=row_topks: seeded_topk_sample(
                    l,
                    seed_u64=rs,
                    step_counter_u64=rc,
                    codebook_idx=cb,
                    temperature=rt,
                    top_k=rk,
                ),
            )
            und, rdy = lm.commit_and_undelay(s_txt, a_toks, multi_lm, active, slots=slots)
            d_codes = torch.where(
                rdy[:, None, None],
                und[:, 1 : ACTIVE_AUDIO_CODEBOOKS + 1, :].clamp(0, tiny_cfg.audio_card - 1),
                sil_batch,
            )
            pcm = codec.decode_step(d_codes, multi_mimi, active_mask=active & rdy, slots=slots)

            assert torch.equal(und[row_a], ref_a_und[step + 1])
            assert torch.equal(rdy[row_a], ref_a_rdy[step + 1])
            assert torch.equal(pcm[row_a], ref_a_pcm[step + 1])

            assert torch.equal(und[row_b], ref_b_und[step + 1])
            assert torch.equal(rdy[row_b], ref_b_rdy[step + 1])
            assert torch.equal(pcm[row_b], ref_b_pcm[step + 1])

        # Verify zero clobber on paused slot 0 (despite inactive rows holding slot 0) and unused slot 2.
        assert torch.equal(multi_lm.temporal_kv[:, :, 0], slot0_kv_snap)
        assert torch.equal(multi_lm.offsets[0], slot0_off_snap)
        assert torch.equal(multi_lm.delay_cache[0], slot0_delay_snap)
        assert torch.equal(multi_mimi.dec_tr_kv[:, :, 0], slot0_mimi_kv_snap)
        assert torch.equal(multi_mimi.dec_tr_offset[0], slot0_mimi_off_snap)
        assert torch.equal(multi_mimi.dec_final_prev[0], slot0_mimi_final_snap)
        assert torch.equal(multi_lm.temporal_kv[:, :, 2], slot2_kv_snap)
    finally:
        torch.backends.mkldnn.enabled = prev_mkldnn


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_MOSHI_GPU_TESTS") != "1" or not MOSHI_SNAPSHOT.is_dir(),
    reason="requires FLARE_RUN_MOSHI_GPU_TESTS=1 and local moshiko-pytorch-bf16 snapshot",
)
def test_mimi_and_moshi_lm_sm120_parity_and_cudagraph_capture():
    """Verify multi-frame numerical parity and multi-slot CUDA-graph capture against upstream Kyutai Moshi on SM120."""
    import gc

    import torch

    assert torch.cuda.is_available()
    moshi_venv_sp = Path("/home/jl_fs/venvs/moshi/lib/python3.12/site-packages")
    if moshi_venv_sp.is_dir() and str(moshi_venv_sp) not in sys.path:
        sys.path.append(str(moshi_venv_sp))
    if str(MOSHI_REF_SRC) not in sys.path:
        sys.path.insert(0, str(MOSHI_REF_SRC))
    from moshi.models import loaders as ref_loaders
    from moshi.models.lm import LMGen as RefLMGen

    from hyperflare_audio_recipes.recipes.moshi.lm import MoshiLMConfig, PreparedMoshiLM
    from hyperflare_audio_recipes.recipes.moshi.mimi import PreparedMimiCodec

    device = torch.device("cuda:0")
    mimi_path = MOSHI_SNAPSHOT / "tokenizer-e351c8d8-checkpoint125.safetensors"
    lm_path = MOSHI_SNAPSHOT / "model.safetensors"
    max_active = DEFAULT_MAX_CONCURRENCY

    # 1. Mimi 6-frame streaming encode + multi-slot decode parity & CUDA graph capture (`max_active = 4`).
    torch.manual_seed(1234)
    test_frames = [torch.randn(1, 1, 1_920, device=device, dtype=torch.float32) * 0.2 for _ in range(6)]

    ref_mimi = ref_loaders.get_mimi(str(mimi_path), device=device, num_codebooks=8)
    ref_codes_list = []
    ref_pcm_list = []
    with torch.no_grad(), ref_mimi.streaming(1):
        for frame in test_frames:
            c_ref = ref_mimi.encode(frame)
            w_ref = ref_mimi.decode(c_ref)
            ref_codes_list.append(c_ref.cpu())
            ref_pcm_list.append(w_ref.cpu())
    del ref_mimi
    torch.cuda.empty_cache()

    prep_mimi = PreparedMimiCodec().to(device=device, dtype=torch.float32)
    prep_mimi.load_weights(mimi_path)
    enc_state = prep_mimi.allocate_state(1, device=device, dtype=torch.float32)
    dec_state = prep_mimi.allocate_state(max_active, device=device, dtype=torch.float32)

    static_pcm_in = torch.zeros((1, 1, 1_920), device=device, dtype=torch.float32)
    static_codes_out = torch.zeros((1, 8, 1), device=device, dtype=torch.int64)
    static_batch_codes = torch.zeros((max_active, 8, 1), device=device, dtype=torch.int64)
    static_slots = torch.tensor([2, 0, 0, 0][:max_active], device=device, dtype=torch.int64)
    static_active = torch.tensor([True] + [False] * (max_active - 1), device=device, dtype=torch.bool)
    static_pcm_out = torch.zeros((max_active, 1, 1_920), device=device, dtype=torch.float32)
    all_dec_rows = torch.ones((max_active,), device=device, dtype=torch.bool)

    with torch.no_grad():
        for _ in range(2):
            c_w = prep_mimi.encode_step(static_pcm_in, enc_state)
            static_batch_codes[0:1].copy_(c_w)
            _ = prep_mimi.decode_step(static_batch_codes, dec_state, active_mask=static_active, slots=static_slots)
        enc_state.reset_rows(torch.tensor([True], device=device))
        dec_state.reset_rows(all_dec_rows)

        g_mimi = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_mimi):
            c_g = prep_mimi.encode_step(static_pcm_in, enc_state)
            static_codes_out.copy_(c_g)
            static_batch_codes[0:1].copy_(c_g)
            w_g = prep_mimi.decode_step(static_batch_codes, dec_state, active_mask=static_active, slots=static_slots)
            static_pcm_out.copy_(w_g)

        enc_state.reset_rows(torch.tensor([True], device=device))
        dec_state.reset_rows(all_dec_rows)
        for idx, frame in enumerate(test_frames):
            static_pcm_in.copy_(frame)
            g_mimi.replay()
            assert torch.equal(static_codes_out.cpu(), ref_codes_list[idx]), f"Mimi code mismatch at frame {idx}"
            cos = torch.nn.functional.cosine_similarity(
                static_pcm_out[0:1].cpu().flatten(), ref_pcm_list[idx].flatten(), dim=0
            ).item()
            max_abs = (static_pcm_out[0:1].cpu() - ref_pcm_list[idx]).abs().max().item()
            assert cos > 0.99999 and max_abs < 1e-3, f"Mimi PCM drift at frame {idx}: cos={cos} max_abs={max_abs}"
        assert int(dec_state.dec_tr_offset[0].item()) == 0

    del prep_mimi, enc_state, dec_state, g_mimi
    torch.cuda.empty_cache()

    # 2. Full 7B MoshiLM (32-layer Temporal + 8-step unrolled 6-layer DepFormer) multi-slot greedy parity & CUDA graph capture.
    user_seq = [c.to(device=device) for c in ref_codes_list]
    ref_lm = ref_loaders.get_moshi_lm(str(lm_path), device=device, dtype=torch.bfloat16)
    ref_gen = RefLMGen(ref_lm, use_sampling=False, temp=0.0, temp_text=0.0)
    ref_steps_out = []
    with torch.no_grad(), ref_gen.streaming(1):
        for u_codes in user_seq:
            out_ref = ref_gen.step(u_codes)
            ref_steps_out.append(None if out_ref is None else out_ref.cpu())
    del ref_gen, ref_lm
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()

    prep_lm = PreparedMoshiLM(MoshiLMConfig(kv_capacity=64), dtype=torch.bfloat16)
    prep_lm.load_weights(lm_path)
    prep_lm.to(device=device)
    lm_state = prep_lm.allocate_state(max_active, device=device, dtype=torch.bfloat16)

    static_u_in = torch.zeros((max_active, 8, 1), device=device, dtype=torch.int64)
    static_lm_out = torch.zeros((max_active, 9, 1), device=device, dtype=torch.int64)
    static_ready = torch.zeros((max_active,), device=device, dtype=torch.bool)

    with torch.no_grad():
        for _ in range(2):
            o_w, r_w = prep_lm.step_frame(
                static_u_in, lm_state, active_mask=static_active, slots=static_slots, use_sampling=False
            )
            static_lm_out.copy_(o_w)
            static_ready.copy_(r_w)
        lm_state.reset_rows(all_dec_rows)

        g_lm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_lm):
            o_g, r_g = prep_lm.step_frame(
                static_u_in, lm_state, active_mask=static_active, slots=static_slots, use_sampling=False
            )
            static_lm_out.copy_(o_g)
            static_ready.copy_(r_g)

        lm_state.reset_rows(all_dec_rows)
        for idx, u_codes in enumerate(user_seq):
            static_u_in[0:1].copy_(u_codes)
            g_lm.replay()
            if ref_steps_out[idx] is None:
                assert not bool(static_ready[0].item())
            else:
                assert bool(static_ready[0].item())
                assert torch.equal(
                    static_lm_out[0:1].cpu(), ref_steps_out[idx]
                ), f"MoshiLM greedy token mismatch at frame {idx}: got {static_lm_out[0:1].cpu().flatten().tolist()} vs {ref_steps_out[idx].flatten().tolist()}"
        assert int(lm_state.offsets[0].item()) == 0
