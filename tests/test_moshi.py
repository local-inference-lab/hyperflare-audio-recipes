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
from hyperflare_audio_recipes.recipes.moshi import RECIPE, STREAM_SPEC, MoshiParameters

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
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_moshi_recipe_registration_and_parameter_validation():
    reg = recipes()
    assert "moshiko-pytorch-bf16" in reg
    assert reg["moshiko-pytorch-bf16"] is RECIPE
    assert STREAM_SPEC.sample_rate == 24_000
    assert STREAM_SPEC.channels == 1
    assert STREAM_SPEC.samples_per_step == 1_920
    assert RECIPE.checkpoints[0].revision == "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289"
    assert MoshiParameters(quantization="bf16").quantization == "bf16"
    assert MoshiParameters(quantization="mxfp8").quantization == "mxfp8"
    with pytest.raises(ValueError):
        MoshiParameters(quantization="int4")


def test_moshi_preparation_config_and_tokenizer_conversion():
    """Verify PreparationConfig bounds and offline SentencePiece `.model` -> `tokenizer.json` conversion."""
    torch = pytest.importorskip("torch")
    from hyperflare_audio_recipes.recipes.moshi.bootstrap import (
        PreparationConfig,
        runtime_assets,
    )
    from hyperflare_audio_recipes.recipes.moshi.lm import seeded_topk_sample

    cfg = PreparationConfig()
    assert cfg.max_active == 1
    assert cfg.max_context == 3_008
    with pytest.raises(ValueError):
        PreparationConfig(max_active=2)
    with pytest.raises(ValueError):
        PreparationConfig(max_context=128)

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


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_MOSHI_GPU_TESTS") != "1" or not MOSHI_SNAPSHOT.is_dir(),
    reason="requires FLARE_RUN_MOSHI_GPU_TESTS=1 and local moshiko-pytorch-bf16 snapshot",
)
def test_mimi_and_moshi_lm_sm120_parity_and_cudagraph_capture():
    """Verify multi-frame numerical parity and CUDA-graph capture against upstream Kyutai Moshi on SM120."""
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

    # 1. Mimi 6-frame streaming encode + decode parity & CUDA graph capture.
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
    mimi_state = prep_mimi.allocate_state(1, device=device, dtype=torch.float32)

    static_pcm_in = torch.zeros((1, 1, 1_920), device=device, dtype=torch.float32)
    static_codes_out = torch.zeros((1, 8, 1), device=device, dtype=torch.int64)
    static_pcm_out = torch.zeros((1, 1, 1_920), device=device, dtype=torch.float32)

    # Warmup before CUDA graph capture, then reset state cleanly.
    with torch.no_grad():
        for _ in range(2):
            c_w = prep_mimi.encode_step(static_pcm_in, mimi_state)
            _ = prep_mimi.decode_step(c_w, mimi_state)
        mimi_state.reset_rows(torch.tensor([True], device=device))

        g_mimi = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_mimi):
            c_g = prep_mimi.encode_step(static_pcm_in, mimi_state)
            static_codes_out.copy_(c_g)
            w_g = prep_mimi.decode_step(static_codes_out, mimi_state)
            static_pcm_out.copy_(w_g)

        mimi_state.reset_rows(torch.tensor([True], device=device))
        for idx, frame in enumerate(test_frames):
            static_pcm_in.copy_(frame)
            g_mimi.replay()
            assert torch.equal(static_codes_out.cpu(), ref_codes_list[idx]), f"Mimi code mismatch at frame {idx}"
            cos = torch.nn.functional.cosine_similarity(
                static_pcm_out.cpu().flatten(), ref_pcm_list[idx].flatten(), dim=0
            ).item()
            max_abs = (static_pcm_out.cpu() - ref_pcm_list[idx]).abs().max().item()
            assert cos > 0.99999 and max_abs < 1e-3, f"Mimi PCM drift at frame {idx}: cos={cos} max_abs={max_abs}"

    del prep_mimi, mimi_state, g_mimi
    torch.cuda.empty_cache()

    # 2. Full 7B MoshiLM (32-layer Temporal + 8-step unrolled 6-layer DepFormer) greedy parity & CUDA graph capture.
    # Run reference first and release before loading PreparedMoshiLM so peak additional VRAM stays < 16 GiB.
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
    lm_state = prep_lm.allocate_state(1, device=device, dtype=torch.bfloat16)

    static_u_in = torch.zeros((1, 8, 1), device=device, dtype=torch.int64)
    static_lm_out = torch.zeros((1, 9, 1), device=device, dtype=torch.int64)
    static_ready = torch.zeros((1,), device=device, dtype=torch.bool)

    with torch.no_grad():
        for _ in range(2):
            o_w, r_w = prep_lm.step_frame(static_u_in, lm_state, use_sampling=False)
            static_lm_out.copy_(o_w)
            static_ready.copy_(r_w)
        lm_state.reset_rows(torch.tensor([True], device=device))

        g_lm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_lm):
            o_g, r_g = prep_lm.step_frame(static_u_in, lm_state, use_sampling=False)
            static_lm_out.copy_(o_g)
            static_ready.copy_(r_g)

        lm_state.reset_rows(torch.tensor([True], device=device))
        for idx, u_codes in enumerate(user_seq):
            static_u_in.copy_(u_codes)
            g_lm.replay()
            if ref_steps_out[idx] is None:
                assert not bool(static_ready.item())
            else:
                assert bool(static_ready.item())
                assert torch.equal(
                    static_lm_out.cpu(), ref_steps_out[idx]
                ), f"MoshiLM greedy token mismatch at frame {idx}: got {static_lm_out.cpu().flatten().tolist()} vs {ref_steps_out[idx].flatten().tolist()}"
