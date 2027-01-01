# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, tokenizer, and CUDA graph tests for the ResembleAI Chatterbox recipe."""

from __future__ import annotations

import contextlib
import gc
import io
import math
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import pytest
from ignition.cli.config import Configuration
from ignition.errors import FlareError
from ignition.parameters import ParameterContext
from ignition.registry import resolve

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.chatterbox import RECIPE, default_voice_wav_bytes
from hyperflare_audio_recipes.recipes.chatterbox.recipe import (
    CHUNK_SPEECH_TOKENS,
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_VOICE_MAGIC_I16,
    MAX_CONCURRENCY_LIMIT,
    MAX_OUT_SAMPLES,
    MAX_REF_AUDIO_SAMPLES,
    SAMPLE_RATE,
    SPACE_TEXT_TOKEN,
    SPEECH_CODE_VOCAB_SIZE,
    STEADY_SAMPLES_PER_STEP,
    STOP_SPEECH_TOKEN,
    STREAM_SPEC,
    ChatterboxParameters,
)
from hyperflare_audio_recipes.recipes.chatterbox.tokenizer import (
    build_chatterbox_tokenizer_json,
)

from ._paths import REPO_ROOT

_SNAPSHOT_COMMIT = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"


def _find_chatterbox_snapshot() -> Path | None:
    candidates: list[Path] = []
    with contextlib.suppress(FlareError, OSError, ValueError):
        hub_cache = Configuration.load(None).directory("hub_cache")
        if hub_cache is not None:
            resolved = resolve("chatterbox", hub_cache, recipes=(RECIPE,))
            candidates.append(resolved.snapshot(hub_cache))
    candidates.extend(
        [
            Path(
                f"/home/jl_fs/flare-cache/hub/models--ResembleAI--chatterbox/snapshots/{_SNAPSHOT_COMMIT}"
            ),
            Path.home()
            / f".cache/huggingface/hub/models--ResembleAI--chatterbox/snapshots/{_SNAPSHOT_COMMIT}",
        ]
    )
    for path in candidates:
        if (
            path.is_dir()
            and (path / "t3_cfg.safetensors").is_file()
            and (path / "s3gen.safetensors").is_file()
        ):
            return path
    return None


def test_chatterbox_offline_import_and_registry():
    script = (
        "import sys\n"
        "from hyperflare_audio_recipes.recipes import recipes\n"
        "from hyperflare_audio_recipes.recipes.chatterbox import RECIPE, default_voice_wav_bytes\n"
        "forbidden = {'torch', 'b12x', 'safetensors', 'transformers', 'diffusers'}\n"
        "loaded = forbidden & set(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports: {loaded}'\n"
        "assert recipes()['chatterbox'] is RECIPE\n"
        "assert len(default_voice_wav_bytes()) > 44\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(REPO_ROOT)}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    reg = recipes()
    assert reg["chatterbox"] is RECIPE
    assert RECIPE.name == "chatterbox"
    assert RECIPE.served_model_name == "Chatterbox"
    assert RECIPE.page_tokens == 64
    assert STREAM_SPEC.sample_rate == 24_000
    assert STREAM_SPEC.channels == 1
    assert STREAM_SPEC.samples_per_step == 7_680
    assert CHUNK_SPEECH_TOKENS == 8
    assert STEADY_SAMPLES_PER_STEP == 7_680
    assert MAX_REF_AUDIO_SAMPLES == 240_000
    assert DEFAULT_FEATURE_SLOTS == 8
    assert DEFAULT_MAX_CONCURRENCY == 4
    assert MAX_CONCURRENCY_LIMIT == 8
    assert RECIPE.parameters.max_concurrency == 4
    assert RECIPE.parameters.max_concurrency_limit == 8

    bf16_params = ChatterboxParameters(quantization="bf16")
    mxfp8_params = ChatterboxParameters(quantization="mxfp8", max_concurrency=8)
    assert bf16_params.max_concurrency == 4
    assert mxfp8_params.max_concurrency == 8
    assert ChatterboxParameters(max_concurrency=1).max_concurrency == 1
    checkpoint = RECIPE.checkpoints[0]
    bf16_bytes = RECIPE.weights_bytes(checkpoint, 1, bf16_params)
    mxfp8_bytes = RECIPE.weights_bytes(checkpoint, 1, mxfp8_params)
    assert bf16_bytes == 1_652_628_484
    assert mxfp8_bytes == 951_467_012
    assert mxfp8_bytes < bf16_bytes

    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=checkpoint,
        root=mxfp8_params,
        defaults=RECIPE.parameters,
    )
    assert "--quantization" in mxfp8_params.reproduction_args(ctx)

    with pytest.raises(ValueError, match="quantization"):
        ChatterboxParameters(quantization="int4")
    with pytest.raises(ValueError, match="max_concurrency"):
        ChatterboxParameters(max_concurrency=0)
    with pytest.raises(ValueError, match="max_concurrency"):
        ChatterboxParameters(max_concurrency=9)
    with pytest.raises(ValueError, match="max_concurrency"):
        ChatterboxParameters(max_concurrency=True)  # type: ignore[arg-type]


def test_default_voice_wav_bytes_roundtrip():
    wav_bytes = default_voice_wav_bytes()
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == SAMPLE_RATE
        assert wav_file.getnframes() == 16
        samples = struct.unpack("<16h", wav_file.readframes(16))
    assert samples == DEFAULT_VOICE_MAGIC_I16


def test_chatterbox_tokenizer_normalization_and_space_preservation():
    snap = _find_chatterbox_snapshot()
    if snap is None:
        pytest.skip("Chatterbox checkpoint snapshot is not cached locally")
    from tokenizers import Tokenizer

    rendered = build_chatterbox_tokenizer_json(snap / "tokenizer.json")
    tok = Tokenizer.from_str(rendered)
    orig = Tokenizer.from_file(str(snap / "tokenizer.json"))

    utterance = "Ezreal and Jinx... teamed up - really; yes: “quote” — [laughter] nice!"
    encoded = tok.encode(utterance)
    assert SPACE_TEXT_TOKEN in encoded.ids
    assert "[SPACE]" in encoded.tokens
    assert "[laughter]" in encoded.tokens

    # Compare against reference punc_norm followed by space-to-[SPACE] replacement.
    expected_norm = (
        'Ezreal and Jinx, teamed up, really, yes, "quote" - [laughter] nice!'
    )
    expected_ids = orig.encode(expected_norm.replace(" ", "[SPACE]")).ids
    assert encoded.ids == expected_ids

    spaced = tok.encode("   Hello\t\tworld\nagain   ")
    assert spaced.ids.count(SPACE_TEXT_TOKEN) == 2


def test_preparation_config_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import types

    from hyperflare_audio_recipes.recipes.chatterbox import bootstrap as cb_bootstrap
    from hyperflare_audio_recipes.recipes.chatterbox import recipe as cb_recipe
    from hyperflare_audio_recipes.recipes.chatterbox.bootstrap import (
        PreparationConfig,
        _session_identity,
    )

    cfg = PreparationConfig()
    assert cfg.prefill_chunk == 256
    assert cfg.max_context == 1_024
    assert cfg.max_active == 4
    assert cfg.feature_slots == 8
    assert PreparationConfig(max_active=1).max_active == 1
    assert PreparationConfig(max_active=2).max_active == 2
    assert PreparationConfig(max_active=8).max_active == 8

    with pytest.raises(ValueError):
        PreparationConfig(prefill_chunk=0)
    with pytest.raises(ValueError):
        PreparationConfig(prefill_chunk=2_048, max_context=1_024)
    with pytest.raises(ValueError):
        PreparationConfig(max_context=100)
    with pytest.raises(ValueError):
        PreparationConfig(max_active=0)
    with pytest.raises(ValueError):
        PreparationConfig(max_active=9)
    with pytest.raises(ValueError):
        PreparationConfig(max_active=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PreparationConfig(feature_slots=0)

    # Verify session identity incorporates max_active and enforces request_capacity(max_active) floor on feature_slots.
    tok_stub = tmp_path / "tokenizer.json"
    tok_stub.write_text('{"stub": true}', encoding="utf-8")
    id_4 = _session_identity(tmp_path, PreparationConfig(max_active=4, feature_slots=8))
    id_5_low_slots = _session_identity(tmp_path, PreparationConfig(max_active=5, feature_slots=4))
    id_5_cap_slots = _session_identity(tmp_path, PreparationConfig(max_active=5, feature_slots=8))
    assert id_4 != id_5_cap_slots
    assert id_5_low_slots == id_5_cap_slots

    # Verify recipe.prepare forwards params.max_concurrency as PreparationConfig.max_active.
    captured_cfg: list[PreparationConfig] = []

    def _fake_prepare(snapshot, config, *, progress=None, core_storage=None):
        del snapshot, progress, core_storage
        captured_cfg.append(config)
        return "sentinel_prepared"

    monkeypatch.setattr(cb_bootstrap, "prepare", _fake_prepare)
    plan = types.SimpleNamespace(
        world_size=1,
        parameters=ChatterboxParameters(max_concurrency=6, quantization="mxfp8"),
    )
    out = cb_recipe.prepare(
        tmp_path,
        plan,
        compile_forwards=False,
        kernel_cache=None,
        progress=None,
        retain_graphs=True,
    )
    assert out == "sentinel_prepared"
    assert len(captured_cfg) == 1
    assert captured_cfg[0].max_active == 6
    assert captured_cfg[0].parameters.quantization == "mxfp8"
    assert captured_cfg[0].retain_graphs is True


def test_chatterbox_default_architecture_matches_checkpoint_headers_cpu():
    """Verify default production ChatterboxT3 and S3Gen parameter shapes match cached safetensors headers on CPU."""
    snap = _find_chatterbox_snapshot()
    if snap is None:
        pytest.skip("Chatterbox checkpoint snapshot is not cached locally")
    import torch
    from safetensors import safe_open

    from hyperflare_audio_recipes.recipes.chatterbox.s3gen import (
        CausalMaskedDiffWithXvec,
    )
    from hyperflare_audio_recipes.recipes.chatterbox.t3 import ChatterboxT3

    with torch.device("meta"):
        t3_meta = ChatterboxT3()
        flow_meta = CausalMaskedDiffWithXvec()

    t3_params = {k: tuple(v.shape) for k, v in t3_meta.named_parameters()}
    with safe_open(str(snap / "t3_cfg.safetensors"), framework="pt", device="cpu") as h:
        t3_keys = h.keys()
        t3_ckpt = {
            k: tuple(h.get_slice(k).get_shape())
            for k in t3_keys
            if k not in ChatterboxT3.UNUSED_CHECKPOINT_KEYS
        }
    assert t3_params == t3_ckpt

    flow_params = {k: tuple(v.shape) for k, v in flow_meta.named_parameters()}
    with safe_open(str(snap / "s3gen.safetensors"), framework="pt", device="cpu") as h:
        s3_keys = h.keys()
        flow_ckpt = {
            k.removeprefix("flow."): tuple(h.get_slice(k).get_shape())
            for k in s3_keys
            if k.startswith("flow.")
        }
    assert flow_params == flow_ckpt


def test_chatterbox_multi_slot_batched_t3_and_s3gen_parity_cpu():
    """Verify two concurrent streams with staggered chunks, mid-chunk EOS, and inactive slot-0 rows match single-stream outputs."""
    import torch

    from hyperflare_audio_recipes.recipes.chatterbox.recipe import (
        MAX_COND_PROMPT_TOKENS,
        MAX_DEC_PROMPT_MELS,
        MAX_DEC_PROMPT_TOKENS,
    )
    from hyperflare_audio_recipes.recipes.chatterbox.s3gen import (
        CausalMaskedDiffWithXvec,
        ChatterboxHiFTGenerator,
        S3GenStreamState,
    )
    from hyperflare_audio_recipes.recipes.chatterbox.t3 import (
        ChatterboxT3,
        build_llama3_rope_cache,
    )

    prev_mkldnn = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = False
    try:
        torch.manual_seed(2026)
        dev = torch.device("cpu")
        prefill_chunk = 32
        t3_max_ctx = 128

        t3 = ChatterboxT3(
            hidden_size=64,
            intermediate_size=128,
            num_layers=2,
            num_heads=4,
        ).eval()
        flow = CausalMaskedDiffWithXvec(
            encoder_dim=64,
            encoder_heads=4,
            encoder_ffn_dim=128,
            encoder_layers=1,
            up_encoder_layers=1,
            decoder_dim=64,
            decoder_heads=4,
            decoder_head_dim=16,
            time_emb_dim=128,
            mid_blocks=1,
            blocks_per_stage=1,
            timesteps=2,
        ).eval()
        mel2wav = ChatterboxHiFTGenerator(base_channels=64, f0_channels=64).eval()
        with torch.no_grad():
            t3.cond_enc.perceiver.pre_attention_query.normal_(0.0, 0.02)
            for mod in flow.modules():
                if hasattr(mod, "pos_bias_u"):
                    mod.pos_bias_u.normal_(0.0, 0.02)
                    mod.pos_bias_v.normal_(0.0, 0.02)
        cos, sin = build_llama3_rope_cache(t3_max_ctx, head_dim=16, device=dev, dtype=torch.float32)

        def _make_voice(seed_val: int, cond_len: int, dec_len: int):
            g = torch.Generator().manual_seed(seed_val)
            spkr_emb = torch.randn((1, 256), generator=g)
            cond_toks = torch.randint(0, SPEECH_CODE_VOCAB_SIZE, (1, MAX_COND_PROMPT_TOKENS), generator=g)
            spkr_proj, perc_embs = t3.project_voice_conditioning(
                spkr_emb, cond_toks, torch.tensor([cond_len], dtype=torch.long)
            )
            p_toks = torch.randint(0, SPEECH_CODE_VOCAB_SIZE, (1, MAX_DEC_PROMPT_TOKENS), generator=g)
            p_len = torch.tensor([dec_len], dtype=torch.long)
            p_feat = torch.randn((1, MAX_DEC_PROMPT_MELS, 80), generator=g) * 0.2
            s3_spk = flow.project_speaker(torch.randn((1, 192), generator=g))
            return spkr_proj, perc_embs, p_toks, p_len, p_feat, s3_spk

        with torch.no_grad():
            voice_a = _make_voice(101, cond_len=14, dec_len=18)
            voice_b = _make_voice(202, cond_len=27, dec_len=34)

            # Utterance A has 6 tokens without a sentence-ender ('.' is appended) and stops mid-chunk on chunk 2 sub-step 4.
            toks_a = torch.zeros(prefill_chunk, dtype=torch.int32)
            toks_a[:6] = torch.tensor([15, 2, 44, 2, 88, 120], dtype=torch.int32)
            qlen_a = torch.tensor([6], dtype=torch.int32)
            exag_a = torch.tensor([0.35], dtype=torch.float32)
            cfg_a = torch.tensor([0.65], dtype=torch.float32)

            # Utterance B has 11 tokens ending with '!' (id=7, no '.' appended) and completes 3 full 8-token decode chunks.
            toks_b = torch.zeros(prefill_chunk, dtype=torch.int32)
            toks_b[:11] = torch.tensor([31, 2, 52, 63, 2, 74, 85, 2, 96, 107, 7], dtype=torch.int32)
            qlen_b = torch.tensor([11], dtype=torch.int32)
            exag_b = torch.tensor([1.35], dtype=torch.float32)
            cfg_b = torch.tensor([0.25], dtype=torch.float32)

            def _pick_speech_code(guided_row: torch.Tensor) -> torch.Tensor:
                return guided_row[:, :SPEECH_CODE_VOCAB_SIZE].argmax(dim=-1)

            def _run_single_reference(
                toks: torch.Tensor,
                qlen: torch.Tensor,
                exag: torch.Tensor,
                cfg_w: torch.Tensor,
                voice: tuple[torch.Tensor, ...],
                *,
                eos_at: tuple[int, int] | None,
            ):
                spkr_proj, perc_embs, p_toks, p_len, p_feat, s3_spk = voice
                kv_k = torch.zeros((2, 1, 2, 4, t3_max_ctx, 16), dtype=torch.float32)
                kv_v = torch.zeros_like(kv_k)
                s3_st = S3GenStreamState.allocate(dev, capacity=1)

                raw_p, prompt_len = t3.prefill_paired(
                    toks, qlen, spkr_proj, perc_embs, exag, cos, sin, kv_k, kv_v, active_mask=torch.tensor([True])
                )
                g_p = t3.apply_cfg_and_mask(raw_p, cfg_w)
                c0 = _pick_speech_code(g_p)
                s3_st.utterance_tokens[0, 0] = c0[0]
                s3_st.utterance_len[0] = 1
                last_code = c0.clone()
                t3_pos = prompt_len.clone()
                s_pos = torch.ones((1,), dtype=torch.long)

                all_logits = [g_p[0].clone()]
                all_codes = [int(c0[0].item())]
                chunk_counts: list[int] = []
                pcm_chunks: list[torch.Tensor] = []
                hit_eos = False

                for chunk_idx in range(3):
                    for sub_idx in range(CHUNK_SPEECH_TOKENS):
                        running = torch.tensor([not hit_eos])
                        raw_d = t3.decode_step_paired(
                            last_code, s_pos, t3_pos, cos, sin, kv_k, kv_v, active_mask=running
                        )
                        g_d = t3.apply_cfg_and_mask(raw_d, cfg_w)
                        if not hit_eos:
                            all_logits.append(g_d[0].clone())
                            t3_pos = t3_pos + 1
                            s_pos = s_pos + 1
                            if eos_at == (chunk_idx, sub_idx):
                                hit_eos = True
                            else:
                                nxt = _pick_speech_code(g_d)
                                s3_st.utterance_tokens[0, s3_st.utterance_len[0]] = nxt[0]
                                s3_st.utterance_len[0] += 1
                                last_code = nxt
                                all_codes.append(int(nxt[0].item()))

                    is_fin = torch.tensor([1 if (chunk_idx == 2 or hit_eos) else 0], dtype=torch.long)
                    new_mel, n_mels, next_dec = flow.decode_chunk_mels(
                        p_toks,
                        p_len,
                        p_feat,
                        s3_spk,
                        s3_st.utterance_tokens,
                        s3_st.utterance_len,
                        s3_st.decoded_tokens,
                        is_fin,
                    )
                    pcm_step, out_n = mel2wav.vocode_streaming_step(new_mel, n_mels, is_fin, s3_st)
                    s3_st.decoded_tokens.copy_(next_dec)
                    cnt = int(out_n[0].item())
                    chunk_counts.append(cnt)
                    pcm_chunks.append(pcm_step[0, 0, :cnt].clone())

                return all_logits, all_codes, chunk_counts, torch.cat(pcm_chunks, dim=0)

            ref_logits_a, ref_codes_a, ref_counts_a, ref_wav_a = _run_single_reference(
                toks_a, qlen_a, exag_a, cfg_a, voice_a, eos_at=(2, 4)
            )
            ref_logits_b, ref_codes_b, ref_counts_b, ref_wav_b = _run_single_reference(
                toks_b, qlen_b, exag_b, cfg_b, voice_b, eos_at=None
            )
            assert ref_counts_a == [1_920, STEADY_SAMPLES_PER_STEP, 10_560]
            assert ref_counts_b == [1_920, STEADY_SAMPLES_PER_STEP, 14_400]

            # Multi-slot arena (record_slots=4, batch_capacity=4) with sentinels on non-participating slots 1 and 3.
            record_slots = 4
            slot_arange = torch.arange(record_slots, dtype=torch.long)
            kv_k_m = torch.zeros((2, record_slots, 2, 4, t3_max_ctx, 16), dtype=torch.float32)
            kv_v_m = torch.zeros_like(kv_k_m)
            s3_m = S3GenStreamState.allocate(dev, capacity=record_slots)

            kv_k_m[:, 1].fill_(3.25)
            kv_v_m[:, 1].fill_(-1.75)
            kv_k_m[:, 3].fill_(-2.5)
            kv_v_m[:, 3].fill_(4.125)
            s3_m.utterance_tokens.fill_(99)
            s3_m.mel_cache.fill_(1.25)
            s3_m.source_cache.fill_(-0.5)
            s3_m.speech_cache.fill_(0.75)
            s3_m.is_first_chunk.zero_()
            # Masked reset of slots 0 and 2 must reinitialize only slots 0 and 2 while preserving slots 1 and 3.
            s3_m.reset_masked(torch.tensor([True, False, True, False]))
            assert s3_m.is_first_chunk.tolist() == [1, 0, 1, 0]
            assert float(s3_m.mel_cache[0].abs().max().item()) == 0.0
            assert float(s3_m.mel_cache[2].abs().max().item()) == 0.0
            assert torch.all(s3_m.mel_cache[1] == 1.25)
            assert torch.all(s3_m.utterance_tokens[3] == 99)

            sent_k1, sent_v1 = kv_k_m[:, 1].clone(), kv_v_m[:, 1].clone()
            sent_k3, sent_v3 = kv_k_m[:, 3].clone(), kv_v_m[:, 3].clone()
            sent_mel1, sent_utok3 = s3_m.mel_cache[1].clone(), s3_m.utterance_tokens[3].clone()

            t3_pos_m = torch.zeros(record_slots, dtype=torch.long)
            s_pos_m = torch.ones(record_slots, dtype=torch.long)
            last_code_m = torch.zeros(record_slots, dtype=torch.long)

            got_logits: dict[int, list[torch.Tensor]] = {0: [], 2: []}
            got_codes: dict[int, list[int]] = {0: [], 2: []}
            got_counts: dict[int, list[int]] = {0: [], 2: []}
            got_pcm: dict[int, list[torch.Tensor]] = {0: [], 2: []}
            slot_hit_eos = {0: False, 2: False}
            slot_chunk_idx = {0: 0, 2: 0}

            # 1. Prefill Utterance A into slot 0.
            raw_pa, plen_a = t3.prefill_paired(
                toks_a,
                qlen_a,
                voice_a[0],
                voice_a[1],
                exag_a,
                cos,
                sin,
                kv_k_m,
                kv_v_m,
                slot=torch.tensor([0]),
                active_mask=torch.tensor([True]),
            )
            g_pa = t3.apply_cfg_and_mask(raw_pa, cfg_a)
            c0_a = _pick_speech_code(g_pa)
            t3_pos_m[0] = plen_a[0]
            last_code_m[0] = c0_a[0]
            s3_m.utterance_tokens[0, 0] = c0_a[0]
            s3_m.utterance_len[0] = 1
            got_logits[0].append(g_pa[0].clone())
            got_codes[0].append(int(c0_a[0].item()))

            def _run_batched_chunk(slots_vec: list[int], active_vec: list[bool]) -> None:
                slots_t = torch.tensor(slots_vec, dtype=torch.long)
                row_act = torch.tensor(active_vec, dtype=torch.bool)
                match_bs = row_act.unsqueeze(1) & (slots_t.unsqueeze(1) == slot_arange.unsqueeze(0))
                slot_act = match_bs.any(dim=0)
                slot_row = match_bs.to(torch.long).argmax(dim=0)
                cfg_b = torch.tensor(
                    [float(cfg_a[0]) if s == 0 else float(cfg_b_val) for s in slots_vec],
                    dtype=torch.float32,
                )

                for sub_idx in range(CHUNK_SPEECH_TOKENS):
                    was_run = torch.tensor(
                        [act and not slot_hit_eos.get(s, True) for s, act in zip(slots_vec, active_vec, strict=True)],
                        dtype=torch.bool,
                    )
                    sub_slot_run = (was_run.unsqueeze(1) & (slots_t.unsqueeze(1) == slot_arange.unsqueeze(0))).any(dim=0)
                    raw_2b = t3.decode_step_paired(
                        last_code_m.index_select(0, slots_t),
                        s_pos_m.index_select(0, slots_t),
                        t3_pos_m.index_select(0, slots_t),
                        cos,
                        sin,
                        kv_k_m,
                        kv_v_m,
                        slots=slots_t,
                        slot_active=sub_slot_run,
                        slot_row_idx=slot_row,
                        active_mask=was_run,
                    )
                    t3_pos_m.copy_(torch.where(sub_slot_run, t3_pos_m + 1, t3_pos_m))
                    s_pos_m.copy_(torch.where(sub_slot_run, s_pos_m + 1, s_pos_m))
                    guided_b = t3.apply_cfg_and_mask(raw_2b, cfg_b)

                    for r_i, (s_id, r_running) in enumerate(zip(slots_vec, was_run.tolist(), strict=True)):
                        if not r_running:
                            continue
                        got_logits[s_id].append(guided_b[r_i].clone())
                        if s_id == 0 and (slot_chunk_idx[0], sub_idx) == (2, 4):
                            slot_hit_eos[0] = True
                        else:
                            nxt = int(_pick_speech_code(guided_b[r_i : r_i + 1])[0].item())
                            s3_m.utterance_tokens[s_id, s3_m.utterance_len[s_id]] = nxt
                            s3_m.utterance_len[s_id] += 1
                            last_code_m[s_id] = nxt
                            got_codes[s_id].append(nxt)

                p_toks_b = torch.cat([voice_a[2] if s == 0 else voice_b[2] for s in slots_vec], dim=0)
                p_len_b = torch.cat([voice_a[3] if s == 0 else voice_b[3] for s in slots_vec], dim=0)
                p_feat_b = torch.cat([voice_a[4] if s == 0 else voice_b[4] for s in slots_vec], dim=0)
                s3_spk_b = torch.cat([voice_a[5] if s == 0 else voice_b[5] for s in slots_vec], dim=0)
                is_fin_b = torch.tensor(
                    [
                        1 if (act and (slot_chunk_idx[s] == 2 or slot_hit_eos[s])) else 0
                        for s, act in zip(slots_vec, active_vec, strict=True)
                    ],
                    dtype=torch.long,
                )
                new_mel_b, n_mels_b, next_dec_b = flow.decode_chunk_mels(
                    p_toks_b,
                    p_len_b,
                    p_feat_b,
                    s3_spk_b,
                    s3_m.utterance_tokens.index_select(0, slots_t),
                    s3_m.utterance_len.index_select(0, slots_t),
                    s3_m.decoded_tokens.index_select(0, slots_t),
                    is_fin_b,
                )
                pcm_b, out_n_b = mel2wav.vocode_streaming_step(
                    new_mel_b,
                    n_mels_b,
                    is_fin_b,
                    s3_m,
                    slots=slots_t,
                    slot_active=slot_act,
                    slot_row_idx=slot_row,
                )
                s3_m.decoded_tokens.copy_(
                    torch.where(slot_act, next_dec_b.index_select(0, slot_row), s3_m.decoded_tokens)
                )
                for r_i, (s_id, act) in enumerate(zip(slots_vec, active_vec, strict=True)):
                    if act:
                        cnt = int(out_n_b[r_i].item())
                        got_counts[s_id].append(cnt)
                        got_pcm[s_id].append(pcm_b[r_i, 0, :cnt].clone())
                        slot_chunk_idx[s_id] += 1

            cfg_b_val = float(cfg_b[0].item())
            # 2. Run Chunk 0 of Utterance A on slot 0 while inactive rows 1..3 also point to slot 0.
            _run_batched_chunk([0, 0, 0, 0], [True, False, False, False])

            # 3. Prefill Utterance B into slot 2 while slot 0 is mid-stream (is_first_chunk == 0).
            raw_pb, plen_b = t3.prefill_paired(
                toks_b,
                qlen_b,
                voice_b[0],
                voice_b[1],
                exag_b,
                cos,
                sin,
                kv_k_m,
                kv_v_m,
                slot=torch.tensor([2]),
                active_mask=torch.tensor([True]),
            )
            g_pb = t3.apply_cfg_and_mask(raw_pb, cfg_b)
            c0_b = _pick_speech_code(g_pb)
            t3_pos_m[2] = plen_b[0]
            last_code_m[2] = c0_b[0]
            s3_m.utterance_tokens[2, 0] = c0_b[0]
            s3_m.utterance_len[2] = 1
            got_logits[2].append(g_pb[0].clone())
            got_codes[2].append(int(c0_b[0].item()))

            # 4. Non-power-of-two batch (B=3 < record_slots=4): Row 0 -> slot 2 (first chunk), Row 1 -> slot 0 (continuation), Row 2 -> inactive slot 0.
            _run_batched_chunk([2, 0, 0], [True, True, False])
            # 5. Power-of-two batch (B=4 == record_slots=4): Row 0 -> slot 2 (continuation, non-final), Row 1 -> slot 0 (mid-chunk EOS, final), Rows 2..3 -> inactive slot 0.
            _run_batched_chunk([2, 0, 0, 0], [True, True, False, False])

            # 6. All-inactive batch must perform zero state mutation across every slot.
            snap_kv_k = kv_k_m.clone()
            snap_mel_cache = s3_m.mel_cache.clone()
            snap_dec_tok = s3_m.decoded_tokens.clone()
            _run_batched_chunk([2, 0, 0, 0], [False, False, False, False])
            assert torch.equal(kv_k_m, snap_kv_k)
            assert torch.equal(s3_m.mel_cache, snap_mel_cache)
            assert torch.equal(s3_m.decoded_tokens, snap_dec_tok)

            # 7. Final chunk of Utterance B on slot 2 while finished slot 0 stays inactive.
            _run_batched_chunk([2, 0, 0, 0], [True, False, False, False])

            assert got_codes[0] == ref_codes_a
            assert got_codes[2] == ref_codes_b
            assert got_counts[0] == ref_counts_a
            assert got_counts[2] == ref_counts_b

            for l_got, l_ref in zip(got_logits[0], ref_logits_a, strict=True):
                finite = torch.isfinite(l_ref)
                assert torch.equal(torch.isfinite(l_got), finite)
                assert torch.allclose(l_got[finite], l_ref[finite], atol=1e-5, rtol=1e-5)
            for l_got, l_ref in zip(got_logits[2], ref_logits_b, strict=True):
                finite = torch.isfinite(l_ref)
                assert torch.equal(torch.isfinite(l_got), finite)
                assert torch.allclose(l_got[finite], l_ref[finite], atol=1e-5, rtol=1e-5)

            wav_got_a = torch.cat(got_pcm[0], dim=0)
            wav_got_b = torch.cat(got_pcm[2], dim=0)
            assert torch.allclose(wav_got_a, ref_wav_a, atol=1e-5, rtol=1e-5)
            assert torch.allclose(wav_got_b, ref_wav_b, atol=1e-5, rtol=1e-5)

            # Non-participating slots 1 and 3 must remain bit-identical to their initial sentinels.
            assert torch.equal(kv_k_m[:, 1], sent_k1)
            assert torch.equal(kv_v_m[:, 1], sent_v1)
            assert torch.equal(kv_k_m[:, 3], sent_k3)
            assert torch.equal(kv_v_m[:, 3], sent_v3)
            assert torch.equal(s3_m.mel_cache[1], sent_mel1)
            assert torch.equal(s3_m.utterance_tokens[3], sent_utok3)
    finally:
        torch.backends.mkldnn.enabled = prev_mkldnn


def test_lstm_and_campplus_padding_invariance_cpu():
    import torch

    from hyperflare_audio_recipes.recipes.chatterbox.voice_encoder import (
        CampPlusSpeakerEncoder,
        KaldiFbank80,
        _ThreeLayerLSTM,
    )

    prev_mkldnn = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = False
    try:
        torch.manual_seed(7)
        ref_lstm = torch.nn.LSTM(40, 256, num_layers=3, batch_first=True).eval()
        custom_lstm = _ThreeLayerLSTM(40, 256).eval()
        custom_lstm.load_state_dict(ref_lstm.state_dict(), strict=True)
        x = torch.randn(4, 32, 40)
        with torch.no_grad():
            _, (h_ref, _) = ref_lstm(x)
            h_custom = custom_lstm.forward_last_hidden(x)
        assert torch.allclose(h_ref[-1], h_custom, atol=1e-5, rtol=1e-5)

        fbank = KaldiFbank80().eval()
        camp = CampPlusSpeakerEncoder().eval()
        clip_len = 16_000  # 1.0 s @ 16 kHz
        wav_short = (
            torch.sin(torch.linspace(0.0, 200.0 * math.pi, clip_len)).view(
                1, 1, clip_len
            )
            * 0.25
        )
        wav_padded = torch.cat([wav_short, torch.randn(1, 1, 16_000)], dim=2)
        with torch.no_grad():
            fb_short, len_short = fbank(wav_short, torch.tensor([clip_len]))
            emb_short = camp(fb_short, len_short)
            fb_pad, len_pad = fbank(wav_padded, torch.tensor([clip_len]))
            emb_pad = camp(fb_pad, len_pad)
        assert torch.allclose(emb_short, emb_pad, atol=1e-5, rtol=1e-5)
    finally:
        torch.backends.mkldnn.enabled = prev_mkldnn


@contextlib.contextmanager
def _no_cuda_sync():
    import torch

    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


def _admit_and_prefill(
    prepared,
    token_seq: list[int],
    *,
    stream,
    generation: int,
    voice_slot: int,
    exaggeration: float,
    cfg_weight: float,
    max_new_tokens: int,
    seed: int = 1234,
    slot: int = 0,
) -> None:
    import torch

    b = prepared.buffers
    dev = b["audio_pcm"].device
    sampling_row = torch.tensor(
        [0.8, 1.0, 0.05, 1.2, 0.0, 0.0],
        device=dev,
        dtype=torch.float32,
    )
    tok_dev = torch.tensor(token_seq, device=dev, dtype=torch.int32)
    with torch.cuda.stream(stream):
        b["frame_index"].fill_(0)
        b["submission_sequence"].fill_(generation * 10)
        b["live_rows"].fill_(1)
        b["row_slot_ids"].zero_()
        b["row_slot_ids"][0] = slot
        b["row_generations"].zero_()
        b["row_generations"][0] = generation
        b["admission_count"].fill_(1)
        b["admission_slots"].fill_(-1)
        b["admission_slots"][0] = slot
        b["admission_generations"].zero_()
        b["admission_generations"][0] = generation
        b["admission_seed_bits"].zero_()
        b["admission_seed_bits"][0] = seed
        # Sampling parameters row: [temperature, top_p, min_p, rep_pen, pres_pen, freq_pen]
        b["admission_parameters"].zero_()
        b["admission_parameters"][0].copy_(sampling_row)
        b["admission_top_k"].fill_(-1)
        b["admission_max_new_tokens"].zero_()
        b["admission_max_new_tokens"][0] = max_new_tokens
        b["admission_eos_token_ids"].fill_(-1)
        b["admission_eos_token_ids"][0, 0] = STOP_SPEECH_TOKEN
        b["admission_eos_count"].zero_()
        b["admission_eos_count"][0] = 1
        b["admission_histogram"].zero_()
        b["admission_grammar_enabled"].zero_()
        with _no_cuda_sync():
            prepared.graphs["init"].replay()

        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(generation * 10 + 1)
        b["query_lengths"].fill_(1)
        b["query_lengths"][0] = len(token_seq)
        b["sample_enabled"].fill_(1)
        b["token_ids"].zero_()
        b["token_ids"][: len(token_seq)].copy_(tok_dev)
        b["audio_feature_slots"].fill_(-1)
        b["audio_feature_slots"][0] = voice_slot
        b["exaggeration"].fill_(exaggeration)
        b["cfg_weight"].fill_(cfg_weight)
        with _no_cuda_sync():
            prepared.graphs["prefill_256"].replay()


def _run_decode_step(
    prepared,
    *,
    stream,
    step_idx: int,
    exaggeration: float,
    cfg_weight: float,
    live_rows: int = 1,
    graph_name: str = "decode_1",
    slot: int = 0,
) -> tuple[int, int, Any]:
    import torch

    b = prepared.buffers
    frame = step_idx & 1
    with torch.cuda.stream(stream):
        b["frame_index"].fill_(frame)
        b["submission_sequence"].fill_(step_idx + 10)
        b["live_rows"].fill_(live_rows)
        b["row_slot_ids"].zero_()
        b["row_slot_ids"][0] = slot
        b["query_lengths"].fill_(1)
        b["sample_enabled"].fill_(1)
        b["exaggeration"].fill_(exaggeration)
        b["cfg_weight"].fill_(cfg_weight)
        with _no_cuda_sync():
            prepared.graphs[graph_name].replay()
    stream.synchronize()
    rec = b["completion_records"][frame, slot].cpu()
    status = int(rec[5].item())
    out_samples = int(rec[7].item())
    pcm = b["audio_pcm"][0, 0, :out_samples].detach().cpu().clone()
    return status, out_samples, pcm


@pytest.mark.parametrize("quantization", ["bf16", "mxfp8"])
def test_chatterbox_cudagraph_capture_sync_free_and_weights(quantization: str):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for Chatterbox CUDAGraph qualification")
    snap = _find_chatterbox_snapshot()
    if snap is None:
        pytest.skip("Chatterbox checkpoint snapshot is not cached locally")

    from ignition.direct.scheduler import Layout
    from ignition.preparation.rebuild_manifest import rebuild_weights_metadata
    from tokenizers import Tokenizer

    from hyperflare_audio_recipes.recipes.chatterbox.bootstrap import PreparationConfig
    from hyperflare_audio_recipes.recipes.chatterbox.bootstrap import (
        prepare as prepare_chatterbox,
    )

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    params = ChatterboxParameters(quantization=quantization)
    cfg = PreparationConfig(parameters=params, retain_graphs=True)
    prepared = prepare_chatterbox(snap, cfg, core_storage=None)
    try:
        peak_bytes = torch.cuda.max_memory_allocated()
        assert peak_bytes < (4 << 30), (
            f"GPU memory {peak_bytes / (1 << 30):.2f} GiB exceeded 4 GiB cap"
        )

        # 1. Verify Layout contract, multi-stream capacities, core_parameters, and 100% WeightDeclaration completeness.
        from ignition.preparation import runtime_core_pb2 as p

        assert prepared.max_active == DEFAULT_MAX_CONCURRENCY == 4
        assert prepared.server_config["state_rows"] == 4
        assert prepared.buffers["audio_pcm"].shape == (4, 1, MAX_OUT_SAMPLES)
        assert prepared.buffers["audio_pcm_prefill"].shape == (1, 1, MAX_OUT_SAMPLES)
        assert prepared.signatures["prefill_256"].batch_capacity == 1
        assert prepared.signatures["decode_1"].batch_capacity == 4
        assert prepared.signatures["resume"].batch_capacity == 4

        layout = Layout.of(prepared)
        assert [cp["name"] for cp in layout.core_parameters] == [
            "exaggeration",
            "cfg_weight",
        ]
        contract_graphs = {
            g["graph"]: g for g in prepared.server_config["model_contract"]["graphs"]
        }
        assert contract_graphs["prefill_256"]["outputs"][0]["buffer"] == "audio_pcm_prefill"
        assert not contract_graphs["prefill_256"]["outputs"][0]["default_variant"]
        assert contract_graphs["resume"]["outputs"][0]["buffer"] == "audio_pcm"
        assert not contract_graphs["resume"]["outputs"][0]["default_variant"]
        assert contract_graphs["decode_1"]["outputs"][0]["buffer"] == "audio_pcm"
        assert contract_graphs["decode_1"]["outputs"][0]["default_variant"]
        for text_forward_graph in ("prefill_256", "resume", "decode_1"):
            bound_core_params = {
                inp["parameter"]: inp
                for inp in contract_graphs[text_forward_graph]["inputs"]
                if inp["source"] == p.CORE_PARAMETER
            }
            assert set(bound_core_params) == {"exaggeration", "cfg_weight"}
        meta = rebuild_weights_metadata(prepared.rebuild_weights)
        assert meta["unavailable"] == []
        declared_bytes = sum(t["extent"] for t in meta["tensors"])
        expected_bytes = RECIPE.weights_bytes(RECIPE.checkpoints[0], 1, params)
        assert declared_bytes == expected_bytes

        tok = Tokenizer.from_str(prepared.server_config["assets"]["tokenizer"]["text"])
        token_seq = tok.encode(
            "Hello world, testing Chatterbox zero-shot voice synthesis."
        ).ids
        assert SPACE_TEXT_TOKEN in token_seq

        stream = torch.cuda.Stream(device=0)
        b = prepared.buffers

        # 2. Zero-sync AUDIO_ENCODE: slot 0 = built-in conds.pt marker WAV; slot 1 = zero-shot 24 kHz WAV.
        with wave.open(io.BytesIO(default_voice_wav_bytes()), "rb") as wf:
            marker_i16 = struct.unpack("<16h", wf.readframes(16))
        marker_f32 = torch.tensor(
            [s / 32768.0 for s in marker_i16], dtype=torch.float32, device="cuda"
        )

        t_axis = torch.arange(
            2 * SAMPLE_RATE, device="cuda", dtype=torch.float32
        ) / float(SAMPLE_RATE)
        ref_wav = (
            0.25 * torch.sin(2.0 * math.pi * 185.0 * t_axis)
            + 0.12 * torch.sin(2.0 * math.pi * 370.0 * t_axis)
            + 0.06 * torch.sin(2.0 * math.pi * 555.0 * t_axis)
        ) * (0.5 + 0.5 * torch.sin(2.0 * math.pi * 3.0 * t_axis))

        with torch.cuda.stream(stream):
            b["frame_index"].fill_(0)
            b["submission_sequence"].fill_(1)
            b["audio_slot"].fill_(0)
            b["audio_generation"].fill_(1)
            b["audio_feature_slot"].fill_(0)
            b["audio_length"].fill_(16)
            b["audio_tensor"].zero_()
            b["audio_tensor"][0, 0, :16].copy_(marker_f32)
            with _no_cuda_sync():
                prepared.graphs["audio_encode"].replay()

            b["frame_index"].fill_(1)
            b["submission_sequence"].fill_(2)
            b["audio_feature_slot"].fill_(1)
            b["audio_length"].fill_(ref_wav.numel())
            b["audio_tensor"].zero_()
            b["audio_tensor"][0, 0, : ref_wav.numel()].copy_(ref_wav)
            with _no_cuda_sync():
                prepared.graphs["audio_encode"].replay()
        stream.synchronize()

        if quantization == "bf16":
            # 3. Built-in voice (slot 0) vs zero-shot voice (slot 1) + exaggeration & cfg_weight effects.
            _admit_and_prefill(
                prepared,
                token_seq,
                stream=stream,
                generation=1,
                voice_slot=0,
                exaggeration=0.5,
                cfg_weight=0.5,
                max_new_tokens=4,
                seed=77,
            )
            stream.synchronize()
            with torch.cuda.stream(stream), _no_cuda_sync():
                prepared.graphs["snapshot"].replay()
            stream.synchronize()
            st1, n1, pcm1 = _run_decode_step(
                prepared,
                stream=stream,
                step_idx=2,
                exaggeration=0.5,
                cfg_weight=0.5,
                graph_name="resume",
            )
            st2, n2, pcm2 = _run_decode_step(
                prepared, stream=stream, step_idx=3, exaggeration=0.5, cfg_weight=0.5
            )
            # Inactive-row check (`live_rows == 0`) between active decode steps: zero mutation, STATUS_INACTIVE.
            st_idle, n_idle, _ = _run_decode_step(
                prepared,
                stream=stream,
                step_idx=4,
                exaggeration=0.5,
                cfg_weight=0.5,
                live_rows=0,
            )
            assert st_idle == 0 and n_idle == 0
            st3, n3, pcm3 = _run_decode_step(
                prepared, stream=stream, step_idx=5, exaggeration=0.5, cfg_weight=0.5
            )

            assert st1 == 1 and n1 == 1_920
            assert st2 == 1 and n2 == STEADY_SAMPLES_PER_STEP
            assert st3 == 2 and n3 == 14_400
            wav_builtin_default = torch.cat([pcm1, pcm2, pcm3], dim=0)
            assert torch.isfinite(wav_builtin_default).all()
            assert wav_builtin_default.abs().max().item() > 1e-3

            # Replay determinism with identical seed, voice, exaggeration, and cfg_weight.
            _admit_and_prefill(
                prepared,
                token_seq,
                stream=stream,
                generation=2,
                voice_slot=0,
                exaggeration=0.5,
                cfg_weight=0.5,
                max_new_tokens=4,
                seed=77,
            )
            stream.synchronize()
            _, _, r1 = _run_decode_step(
                prepared, stream=stream, step_idx=2, exaggeration=0.5, cfg_weight=0.5
            )
            _, _, r2 = _run_decode_step(
                prepared, stream=stream, step_idx=3, exaggeration=0.5, cfg_weight=0.5
            )
            _, _, r3 = _run_decode_step(
                prepared, stream=stream, step_idx=4, exaggeration=0.5, cfg_weight=0.5
            )
            assert torch.equal(wav_builtin_default, torch.cat([r1, r2, r3], dim=0))

            # Changing exaggeration + cfg_weight changes guided T3 trajectory and waveform.
            _admit_and_prefill(
                prepared,
                token_seq,
                stream=stream,
                generation=3,
                voice_slot=0,
                exaggeration=1.6,
                cfg_weight=0.0,
                max_new_tokens=4,
                seed=77,
            )
            stream.synchronize()
            _, _, e1 = _run_decode_step(
                prepared, stream=stream, step_idx=2, exaggeration=1.6, cfg_weight=0.0
            )
            _, _, e2 = _run_decode_step(
                prepared, stream=stream, step_idx=3, exaggeration=1.6, cfg_weight=0.0
            )
            _, _, e3 = _run_decode_step(
                prepared, stream=stream, step_idx=4, exaggeration=1.6, cfg_weight=0.0
            )
            wav_exag_nocfg = torch.cat([e1, e2, e3], dim=0)
            assert torch.isfinite(wav_exag_nocfg).all()
            assert not torch.allclose(
                wav_builtin_default[
                    : min(len(wav_builtin_default), len(wav_exag_nocfg))
                ],
                wav_exag_nocfg[: min(len(wav_builtin_default), len(wav_exag_nocfg))],
            )

            # Zero-shot reference voice (slot 1) produces distinct waveform from built-in voice (slot 0).
            _admit_and_prefill(
                prepared,
                token_seq,
                stream=stream,
                generation=4,
                voice_slot=1,
                exaggeration=0.5,
                cfg_weight=0.5,
                max_new_tokens=4,
                seed=77,
            )
            stream.synchronize()
            _, _, z1 = _run_decode_step(
                prepared, stream=stream, step_idx=2, exaggeration=0.5, cfg_weight=0.5
            )
            _, _, z2 = _run_decode_step(
                prepared, stream=stream, step_idx=3, exaggeration=0.5, cfg_weight=0.5
            )
            _, _, z3 = _run_decode_step(
                prepared, stream=stream, step_idx=4, exaggeration=0.5, cfg_weight=0.5
            )
            wav_zeroshot = torch.cat([z1, z2, z3], dim=0)
            assert torch.isfinite(wav_zeroshot).all()
            assert wav_zeroshot.abs().max().item() > 1e-3
            min_len = min(len(wav_builtin_default), len(wav_zeroshot))
            assert (
                wav_builtin_default[:min_len] - wav_zeroshot[:min_len]
            ).abs().mean().item() > 1e-3

            # Concurrent 2-stream replay on slots 2 and 0 (with inactive rows 2,3 holding slot 0) matches single-stream waveforms.
            _admit_and_prefill(
                prepared,
                token_seq,
                stream=stream,
                generation=5,
                voice_slot=0,
                exaggeration=0.5,
                cfg_weight=0.5,
                max_new_tokens=4,
                seed=77,
                slot=0,
            )
            _admit_and_prefill(
                prepared,
                token_seq,
                stream=stream,
                generation=6,
                voice_slot=1,
                exaggeration=0.5,
                cfg_weight=0.5,
                max_new_tokens=4,
                seed=77,
                slot=2,
            )
            stream.synchronize()
            concurrent_slot0: list[Any] = []
            concurrent_slot2: list[Any] = []
            for c_step in range(3):
                frame = c_step & 1
                with torch.cuda.stream(stream):
                    b["frame_index"].fill_(frame)
                    b["submission_sequence"].fill_(100 + c_step)
                    b["live_rows"].fill_(2)
                    b["row_slot_ids"].zero_()
                    b["row_slot_ids"][0] = 2
                    b["row_slot_ids"][1] = 0
                    b["row_generations"].zero_()
                    b["row_generations"][0] = 6
                    b["row_generations"][1] = 5
                    b["query_lengths"].fill_(1)
                    b["sample_enabled"].fill_(1)
                    b["exaggeration"].fill_(0.5)
                    b["cfg_weight"].fill_(0.5)
                    with _no_cuda_sync():
                        prepared.graphs["decode_1"].replay()
                stream.synchronize()
                n_s2 = int(b["completion_records"][frame, 2, 7].item())
                n_s0 = int(b["completion_records"][frame, 0, 7].item())
                assert int(b["completion_records"][frame, 1, 7].item()) == 0
                assert int(b["completion_records"][frame, 3, 7].item()) == 0
                concurrent_slot2.append(b["audio_pcm"][0, 0, :n_s2].detach().cpu().clone())
                concurrent_slot0.append(b["audio_pcm"][1, 0, :n_s0].detach().cpu().clone())
            assert torch.allclose(torch.cat(concurrent_slot0, dim=0), wav_builtin_default, atol=1e-3, rtol=1e-3)
            assert torch.allclose(torch.cat(concurrent_slot2, dim=0), wav_zeroshot, atol=1e-3, rtol=1e-3)
        else:
            # MXFP8 path: verify zero-sync prefill + decode execution and finite non-silent 24 kHz audio.
            _admit_and_prefill(
                prepared,
                token_seq,
                stream=stream,
                generation=1,
                voice_slot=1,
                exaggeration=0.7,
                cfg_weight=0.4,
                max_new_tokens=3,
                seed=77,
            )
            stream.synchronize()
            st1, n1, pcm1 = _run_decode_step(
                prepared, stream=stream, step_idx=2, exaggeration=0.7, cfg_weight=0.4
            )
            st2, n2, pcm2 = _run_decode_step(
                prepared, stream=stream, step_idx=3, exaggeration=0.7, cfg_weight=0.4
            )
            assert st1 == 1 and n1 == 1_920
            assert st2 == 2 and n2 == 14_400
            wav_mx = torch.cat([pcm1, pcm2], dim=0)
            assert torch.isfinite(wav_mx).all()
            assert wav_mx.abs().max().item() > 1e-3
    finally:
        prepared.close()
        del prepared
    gc.collect()
    torch.cuda.empty_cache()
