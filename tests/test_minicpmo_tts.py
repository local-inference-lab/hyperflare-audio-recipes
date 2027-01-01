# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, pure-Python ONNX loader, and SM120 CoreStorage export tests for MiniCPM-o 5.5 speech."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.minicpmo_tts.onnx_loader import (
    extract_campplus_state_dict,
    extract_s3_tokenizer_state_dict,
)
from hyperflare_audio_recipes.recipes.minicpmo_tts.recipe import (
    CHUNK_SPEECH_TOKENS,
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MAX_TOKENS_OFFSET,
    DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN,
    DEFAULT_SPEECH_LANGUAGE,
    MAX_CONCURRENCY_LIMIT,
    MAX_REF_AUDIO_SAMPLES,
    SPEECH_LANGUAGES,
    STREAM_SPEC,
    MiniCPMTtsParameters,
)
from hyperflare_audio_recipes.recipes.minicpmo_tts.talker import MiniCPMTtsConfig
from tests._paths import REPO_ROOT


def _cached_minicpmo_snapshot() -> Path | None:
    from huggingface_hub.constants import HF_HUB_CACHE

    candidates = [
        Path(HF_HUB_CACHE) / "models--openbmb--MiniCPM-o-5_5" / "snapshots",
        Path("/home/jl_fs/flare-cache/hub/models--openbmb--MiniCPM-o-5_5/snapshots"),
    ]
    for hub_root in candidates:
        if hub_root.is_dir():
            snapshots = sorted(p for p in hub_root.iterdir() if p.is_dir() and (p / "config.json").is_file())
            if snapshots:
                return snapshots[0]
    return None


def test_minicpmo_tts_declaration_imports_without_gpu_or_torch():
    code = (
        "import sys\n"
        "from hyperflare_audio_recipes.recipes import recipes\n"
        "from hyperflare_audio_recipes.recipes.minicpmo_tts import recipe\n"
        "forbidden = {'torch', 'transformers', 'safetensors', 'triton', 'b12x'}\n"
        "loaded = sorted(forbidden & set(sys.modules))\n"
        "assert not loaded, f'unexpected runtime imports: {loaded}'\n"
        "assert 'minicpm-o-5.5-speech' in recipes()\n"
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
    assert DEFAULT_FEATURE_SLOTS == 8
    assert DEFAULT_MAX_CONCURRENCY == 4
    assert MAX_CONCURRENCY_LIMIT == 8
    assert SPEECH_LANGUAGES == ("en", "zh")
    assert DEFAULT_SPEECH_LANGUAGE == "en"

    assert recipe.parameters.max_concurrency == 4
    assert recipe.parameters.max_concurrency_limit == 8
    assert recipe.parameters.prefill_chunk == 512
    assert "ignition_param_spec" in MiniCPMTtsParameters.__dataclass_fields__["max_concurrency"].metadata
    assert "ignition_param_spec" in MiniCPMTtsParameters.__dataclass_fields__["prefill_chunk"].metadata
    assert MiniCPMTtsParameters(max_concurrency=1).max_concurrency == 1
    assert MiniCPMTtsParameters(max_concurrency=8).max_concurrency == 8
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        MiniCPMTtsParameters(max_concurrency=0)
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        MiniCPMTtsParameters(max_concurrency=9)
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        MiniCPMTtsParameters(max_concurrency=True)  # type: ignore[arg-type]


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


def test_minicpmo_tts_session_identity_and_runtime_assets_on_cpu():
    from hyperflare_audio_recipes.recipes.minicpmo_tts.bootstrap import (
        PreparationConfig,
        _session_identity,
        runtime_assets,
    )

    snap = _cached_minicpmo_snapshot()
    if snap is None:
        pytest.skip("openbmb/MiniCPM-o-5_5 snapshot not cached locally")

    assets = runtime_assets(snap)
    assert set(assets) == {"tokenizer", "chat_template"}
    assert len(assets["tokenizer"]["sha256"]) == 64
    assert len(assets["chat_template"]["sha256"]) == 64

    id_mc4_fs8 = _session_identity(snap, PreparationConfig(max_active=4, feature_slots=8))
    id_mc8_fs8 = _session_identity(snap, PreparationConfig(max_active=8, feature_slots=8))
    id_mc8_fs2 = _session_identity(snap, PreparationConfig(max_active=8, feature_slots=2))
    assert len(id_mc4_fs8) == 64
    assert id_mc4_fs8 != id_mc8_fs8
    # `feature_slots` promotes to `max(config.feature_slots, request_capacity(max_active))` == 8.
    assert id_mc8_fs2 == id_mc8_fs8


def test_minicpmo_tts_preparation_config_validation():
    from hyperflare_audio_recipes.recipes.minicpmo_tts.bootstrap import (
        PreparationConfig,
    )

    cfg = PreparationConfig()
    assert cfg.prefill_chunk == 512
    assert cfg.max_context == 2_048
    assert cfg.max_active == 4
    assert cfg.feature_slots == 8
    assert PreparationConfig(max_active=1).max_active == 1
    assert PreparationConfig(max_active=8).max_active == 8
    with pytest.raises(ValueError, match="prefill_chunk must not exceed max_context"):
        PreparationConfig(prefill_chunk=1024, max_context=512)
    with pytest.raises(ValueError, match="requires max_active in"):
        PreparationConfig(max_active=0)
    with pytest.raises(ValueError, match="requires max_active in"):
        PreparationConfig(max_active=9)
    with pytest.raises(ValueError, match="requires max_active in"):
        PreparationConfig(max_active=True)  # type: ignore[arg-type]


def test_minicpmo_tts_talker_batched_multi_slot_parity_on_cpu():
    import torch

    from hyperflare_audio_recipes.recipes.minicpmo_tts.talker import (
        MiniCPMTtsTalker,
        build_llama_rope_cache,
    )

    torch.manual_seed(17)
    cfg = MiniCPMTtsConfig(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        max_position_embeddings=64,
        num_audio_tokens=128,
        num_text_tokens=256,
        audio_bos_token_id=250,
        text_eos_token_id=251,
        input_vocab_size=256,
    )
    talker = MiniCPMTtsTalker(cfg).eval()
    max_ctx = 32
    cos, sin = build_llama_rope_cache(max_ctx, cfg.head_dim, cfg.rope_theta, torch.device("cpu"), torch.float32)

    prompt_a = torch.tensor([[10, 11, 12, 251, 250, 0, 0, 0, 0, 0]], dtype=torch.int64)
    prompt_b = torch.tensor([[20, 21, 22, 23, 24, 25, 251, 250, 0, 0]], dtype=torch.int64)
    codes_a = [31, 32, 33, 34]
    codes_b = [61, 62, 63, 64]

    def _run_single(prompt_ids: torch.Tensor, valid_len_val: int, step_codes: list[int]) -> list[torch.Tensor]:
        kv_k_1 = torch.zeros((cfg.num_hidden_layers, 1, cfg.num_key_value_heads, max_ctx, cfg.head_dim))
        kv_v_1 = torch.zeros_like(kv_k_1)
        h0 = talker.prefill_static(
            talker.emb_text(prompt_ids),
            torch.tensor([valid_len_val], dtype=torch.int64),
            cos,
            sin,
            kv_k_1,
            kv_v_1,
        )
        outs = [talker.head_code(h0[:, 0, :])[0]]
        pos = torch.tensor([valid_len_val], dtype=torch.int64)
        for code in step_codes:
            x_step = talker.emb_code(torch.tensor([code], dtype=torch.int64)).unsqueeze(1)
            h_step = talker.decode_step(x_step, pos, cos, sin, kv_k_1, kv_v_1)
            outs.append(talker.head_code(h_step[:, 0, :])[0])
            pos = pos + 1
        return outs

    ref_a = _run_single(prompt_a, 5, codes_a)
    ref_b = _run_single(prompt_b, 8, codes_b)

    # Verify two-chunk prefill (`pos_offset`) matches single-chunk prefill on Utterance B.
    kv_k_chunked = torch.zeros((cfg.num_hidden_layers, 1, cfg.num_key_value_heads, max_ctx, cfg.head_dim))
    kv_v_chunked = torch.zeros_like(kv_k_chunked)
    _ = talker.prefill_static(
        talker.emb_text(prompt_b[:, :4]),
        torch.tensor([4], dtype=torch.int64),
        cos,
        sin,
        kv_k_chunked,
        kv_v_chunked,
        slot=torch.tensor([0]),
        pos_offset=torch.tensor([0]),
    )
    h_b_chunk2 = talker.prefill_static(
        talker.emb_text(prompt_b[:, 4:]),
        torch.tensor([4], dtype=torch.int64),
        cos,
        sin,
        kv_k_chunked,
        kv_v_chunked,
        slot=torch.tensor([0]),
        pos_offset=torch.tensor([4]),
    )
    assert torch.allclose(talker.head_code(h_b_chunk2[:, 0, :])[0], ref_b[0], atol=1e-5)

    # Multi-slot arena (`record_slots = 4`): prefill Utterance A on slot 0 and Utterance B on slot 2.
    record_slots = 4
    kv_k_m = torch.zeros((cfg.num_hidden_layers, record_slots, cfg.num_key_value_heads, max_ctx, cfg.head_dim))
    kv_v_m = torch.zeros_like(kv_k_m)
    pos_cursor = torch.zeros(record_slots, dtype=torch.int64)

    h_a0 = talker.prefill_static(
        talker.emb_text(prompt_a),
        torch.tensor([5], dtype=torch.int64),
        cos,
        sin,
        kv_k_m,
        kv_v_m,
        slot=torch.tensor([0]),
        pos_offset=torch.tensor([0]),
        active=torch.tensor([True]),
    )
    pos_cursor[0] = 5
    h_b0 = talker.prefill_static(
        talker.emb_text(prompt_b),
        torch.tensor([8], dtype=torch.int64),
        cos,
        sin,
        kv_k_m,
        kv_v_m,
        slot=torch.tensor([2]),
        pos_offset=torch.tensor([0]),
        active=torch.tensor([True]),
    )
    pos_cursor[2] = 8
    assert torch.allclose(talker.head_code(h_a0[:, 0, :])[0], ref_a[0], atol=1e-5)
    assert torch.allclose(talker.head_code(h_b0[:, 0, :])[0], ref_b[0], atol=1e-5)

    # Inactive prefill replay pointing at active slot 0 must perform zero KV mutation.
    saved_slot0_k = kv_k_m[:, 0].clone()
    _ = talker.prefill_static(
        talker.emb_text(prompt_b),
        torch.tensor([8], dtype=torch.int64),
        cos,
        sin,
        kv_k_m,
        kv_v_m,
        slot=torch.tensor([0]),
        pos_offset=torch.tensor([0]),
        active=torch.tensor([False]),
    )
    assert torch.equal(kv_k_m[:, 0], saved_slot0_k)

    # Batched B=4 decode: row 0 -> slot 2 (B), row 1 -> slot 0 (A), rows 2 & 3 inactive with duplicate slot=0!
    slots = torch.tensor([2, 0, 0, 0], dtype=torch.int64)
    slot_arange = torch.arange(record_slots, dtype=torch.int64)

    for step_idx in range(3):
        active = torch.tensor([True, True, False, False])
        match_bs = active.unsqueeze(1) & (slots.unsqueeze(1) == slot_arange.unsqueeze(0))
        slot_active = match_bs.any(dim=0)
        slot_row_idx = match_bs.to(torch.int64).argmax(dim=0)

        batch_codes = torch.tensor([codes_b[step_idx], codes_a[step_idx], 99, 101], dtype=torch.int64)
        x_batch = talker.emb_code(batch_codes).unsqueeze(1)
        row_pos = pos_cursor.index_select(0, slots)
        h_batch = talker.decode_step(
            x_batch,
            row_pos,
            cos,
            sin,
            kv_k_m,
            kv_v_m,
            slots=slots,
            slot_active=slot_active,
            slot_row_idx=slot_row_idx,
            active=active,
        )
        logits_batch = talker.head_code(h_batch[:, 0, :])
        assert torch.allclose(logits_batch[0], ref_b[step_idx + 1], atol=1e-5)
        assert torch.allclose(logits_batch[1], ref_a[step_idx + 1], atol=1e-5)
        assert float(kv_k_m[:, 1].abs().max().item()) == 0.0
        assert float(kv_k_m[:, 3].abs().max().item()) == 0.0
        pos_cursor = torch.where(slot_active, pos_cursor + 1, pos_cursor)

    # Step 4: simulate Utterance A (row 1, slot 0) having finished early so only row 0 (slot 2) stays active.
    saved_slot0_after_3 = kv_k_m[:, 0].clone()
    active_last = torch.tensor([True, False, False, False])
    match_last = active_last.unsqueeze(1) & (slots.unsqueeze(1) == slot_arange.unsqueeze(0))
    slot_active_last = match_last.any(dim=0)
    slot_row_last = match_last.to(torch.int64).argmax(dim=0)

    x_last = talker.emb_code(torch.tensor([codes_b[3], codes_a[3], 7, 9], dtype=torch.int64)).unsqueeze(1)
    h_last = talker.decode_step(
        x_last,
        pos_cursor.index_select(0, slots),
        cos,
        sin,
        kv_k_m,
        kv_v_m,
        slots=slots,
        slot_active=slot_active_last,
        slot_row_idx=slot_row_last,
        active=active_last,
    )
    logits_last = talker.head_code(h_last[:, 0, :])
    assert torch.allclose(logits_last[0], ref_b[4], atol=1e-5)
    assert torch.equal(kv_k_m[:, 0], saved_slot0_after_3)
    assert float(kv_k_m[:, 1].abs().max().item()) == 0.0
    assert float(kv_k_m[:, 3].abs().max().item()) == 0.0


def test_minicpmo_tts_flow_and_vocoder_multi_slot_isolation_on_cpu():
    import torch

    from hyperflare_audio_recipes.recipes.minicpmo_tts.flow import (
        MAX_CHUNK_IN_TOKENS,
        MAX_PROMPT_MELS,
        MAX_PROMPT_TOKENS,
        CausalConditionalCFM,
        CausalMaskedDiffWithXvec,
        DiT,
        FlowPromptState,
        FlowStreamState,
        UpsampleConformerEncoderV2,
    )
    from hyperflare_audio_recipes.recipes.minicpmo_tts.hift import (
        CausalConvRNNF0Predictor,
        CausalHiFTGenerator,
        VocoderStreamState,
    )

    torch.manual_seed(29)
    prev_mkldnn = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = False
    try:
        dev = torch.device("cpu")
        mel_ch = 16
        enc_dim = 32
        dit_dim = 32
        flow = CausalMaskedDiffWithXvec(
            encoder=UpsampleConformerEncoderV2(
                input_size=enc_dim,
                output_size=enc_dim,
                pre_lookahead_len=3,
                num_blocks=1,
                num_up_blocks=1,
                up_stride=2,
                attention_heads=2,
                linear_units=64,
            ),
            decoder=CausalConditionalCFM(
                estimator=DiT(
                    in_channels=mel_ch * 4,
                    out_channels=mel_ch,
                    mlp_ratio=2.0,
                    depth=1,
                    num_heads=2,
                    head_dim=16,
                    hidden_size=dit_dim,
                ),
                n_timesteps=2,
            ),
            input_size=enc_dim,
            output_size=mel_ch,
            spk_embed_dim=32,
            vocab_size=64,
        ).eval()

        hift = CausalHiFTGenerator(
            in_channels=mel_ch,
            base_channels=32,
            nb_harmonics=4,
            f0_predictor=CausalConvRNNF0Predictor(num_class=1, in_channels=mel_ch, cond_channels=32).double(),
        ).eval()

        prompt_state = FlowPromptState.allocate(
            3,
            n_timesteps=2,
            enc_layers=1,
            up_layers=1,
            enc_heads=2,
            enc_dim=enc_dim,
            dit_depth=1,
            dit_heads=2,
            dit_dim=dit_dim,
            out_channels=mel_ch,
            device=dev,
            dtype=torch.float32,
        )
        for v_idx, p_len_val in ((0, 12), (2, 18)):
            p_toks = torch.randint(0, 64, (1, MAX_PROMPT_TOKENS))
            p_mel = torch.randn(1, MAX_PROMPT_MELS, mel_ch)
            spk = torch.randn(1, 32)
            flow.setup_prompt_cache(
                p_toks,
                torch.tensor([p_len_val]),
                p_mel,
                spk,
                prompt_state,
                torch.tensor([v_idx]),
                active=torch.tensor([True]),
            )

        chunk_a0 = torch.randint(0, 64, (1, MAX_CHUNK_IN_TOKENS))
        chunk_a1 = torch.randint(0, 64, (1, MAX_CHUNK_IN_TOKENS))
        chunk_b0 = torch.randint(0, 64, (1, MAX_CHUNK_IN_TOKENS))
        chunk_b1 = torch.randint(0, 64, (1, MAX_CHUNK_IN_TOKENS))

        def _run_single_utterance(v_idx: int, chunks: list[tuple[torch.Tensor, int, int]]):
            fs = FlowStreamState.allocate(
                1,
                n_timesteps=2,
                enc_layers=1,
                up_layers=1,
                enc_heads=2,
                enc_dim=enc_dim,
                dit_depth=1,
                dit_heads=2,
                dit_dim=dit_dim,
                device=dev,
                dtype=torch.float32,
            )
            vs = VocoderStreamState.allocate(4, dev, slots=1, in_channels=mel_ch)
            fs.reset_from_prompt(prompt_state, torch.tensor([v_idx]))
            vs.reset()
            wavs, counts = [], []
            for c_tok, n_in, is_fin in chunks:
                m24, cm = flow.forward_chunk_static(
                    c_tok, torch.tensor([n_in]), torch.tensor([is_fin]), prompt_state, torch.tensor([v_idx]), fs
                )
                w32, osamp = hift.stream_step_static(m24, cm, torch.tensor([is_fin]), vs)
                wavs.append(w32)
                counts.append(int(osamp.item()))
            return wavs, counts

        ref_wav_a, ref_cnt_a = _run_single_utterance(0, [(chunk_a0, 9, 0), (chunk_a1, 7, 1)])
        ref_wav_b, ref_cnt_b = _run_single_utterance(2, [(chunk_b0, 11, 0), (chunk_b1, 11, 0)])

        # Interleaved 4-slot execution with inactive rows holding duplicate `req_slot = 0`.
        fs_multi = FlowStreamState.allocate(
            4,
            n_timesteps=2,
            enc_layers=1,
            up_layers=1,
            enc_heads=2,
            enc_dim=enc_dim,
            dit_depth=1,
            dit_heads=2,
            dit_dim=dit_dim,
            device=dev,
            dtype=torch.float32,
        )
        vs_multi = VocoderStreamState.allocate(4, dev, slots=4, in_channels=mel_ch)
        fs_multi.reset_from_prompt(
            prompt_state, torch.tensor([0]), req_slot=torch.tensor([0]), active=torch.tensor([True])
        )
        vs_multi.reset_slot(torch.tensor([0]), active=torch.tensor([True]))
        fs_multi.reset_from_prompt(
            prompt_state, torch.tensor([2]), req_slot=torch.tensor([2]), active=torch.tensor([True])
        )
        vs_multi.reset_slot(torch.tensor([2]), active=torch.tensor([True]))

        slots = torch.tensor([2, 0, 0, 0], dtype=torch.int64)
        v_slots = torch.tensor([2, 0, 0, 0], dtype=torch.int64)
        active = torch.tensor([True, True, False, False])
        dummy_chunk = torch.randint(0, 64, (1, MAX_CHUNK_IN_TOKENS))

        for step_i, (row_chunks, row_ns, row_fins) in enumerate(
            (
                ([chunk_b0, chunk_a0, dummy_chunk, dummy_chunk], [11, 9, 10, 10], [0, 0, 1, 1]),
                ([chunk_b1, chunk_a1, dummy_chunk, dummy_chunk], [11, 7, 10, 10], [0, 1, 1, 1]),
            )
        ):
            step_wavs, step_cnts = [], []
            for r in range(4):
                m24, cm = flow.forward_chunk_static(
                    row_chunks[r],
                    torch.tensor([row_ns[r]]),
                    torch.tensor([row_fins[r]]),
                    prompt_state,
                    v_slots[r : r + 1],
                    fs_multi,
                    req_slot=slots[r : r + 1],
                    active=active[r : r + 1],
                )
                w32, osamp = hift.stream_step_static(
                    m24,
                    cm,
                    torch.tensor([row_fins[r]]),
                    vs_multi,
                    req_slot=slots[r : r + 1],
                    active=active[r : r + 1],
                )
                step_wavs.append(w32)
                step_cnts.append(int(osamp.item()))

            assert step_cnts[0] == ref_cnt_b[step_i]
            assert step_cnts[1] == ref_cnt_a[step_i]
            assert step_cnts[2] == 0 and step_cnts[3] == 0
            assert torch.allclose(step_wavs[0], ref_wav_b[step_i], atol=1e-5)
            assert torch.allclose(step_wavs[1], ref_wav_a[step_i], atol=1e-5)
            assert float(step_wavs[2].abs().max().item()) == 0.0
            assert float(step_wavs[3].abs().max().item()) == 0.0

        # `reset_slots` resets only slot 0 while preserving active slot 2 state.
        saved_slot2_len = int(fs_multi.tail_len2[2].item())
        assert saved_slot2_len > 0
        reset_mask = torch.tensor([True, False, False, False])
        fs_multi.reset_slots(reset_mask)
        vs_multi.reset_slots(reset_mask)
        assert int(fs_multi.tail_len2[0].item()) == 0
        assert int(vs_multi.received[0].item()) == 0
        assert int(fs_multi.tail_len2[2].item()) == saved_slot2_len
    finally:
        torch.backends.mkldnn.enabled = prev_mkldnn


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
    "capacity_hint": "multi-stream speech core",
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
        assert prepared.max_active == 4
        assert prepared.server_config["state_rows"] == 4
        assert tuple(prepared.buffers["audio_pcm"].shape) == (4, 1, 15_360)
        assert tuple(prepared.buffers["audio_pcm_prefill"].shape) == (1, 1, 15_360)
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
        assert torch.isfinite(prepared.buffers["audio_pcm_prefill"]).all()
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
