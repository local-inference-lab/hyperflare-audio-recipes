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
    DEFAULT_VOICE_MAGIC_I16,
    MAX_REF_AUDIO_SAMPLES,
    SAMPLE_RATE,
    SPACE_TEXT_TOKEN,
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

    bf16_params = ChatterboxParameters(quantization="bf16")
    mxfp8_params = ChatterboxParameters(quantization="mxfp8")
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


def test_preparation_config_validation():
    from hyperflare_audio_recipes.recipes.chatterbox.bootstrap import PreparationConfig

    cfg = PreparationConfig()
    assert cfg.prefill_chunk == 256
    assert cfg.max_context == 1_024

    with pytest.raises(ValueError):
        PreparationConfig(prefill_chunk=0)
    with pytest.raises(ValueError):
        PreparationConfig(prefill_chunk=2_048, max_context=1_024)
    with pytest.raises(ValueError):
        PreparationConfig(max_context=100)
    with pytest.raises(ValueError):
        PreparationConfig(max_active=2)
    with pytest.raises(ValueError):
        PreparationConfig(feature_slots=0)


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
        b["row_slot_ids"].fill_(0)
        b["row_generations"].fill_(generation)
        b["admission_count"].fill_(1)
        b["admission_slots"].fill_(0)
        b["admission_generations"].fill_(generation)
        b["admission_seed_bits"].fill_(seed)
        # Sampling parameters row: [temperature, top_p, min_p, rep_pen, pres_pen, freq_pen]
        b["admission_parameters"][0].copy_(sampling_row)
        b["admission_top_k"].fill_(-1)
        b["admission_max_new_tokens"].fill_(max_new_tokens)
        b["admission_eos_token_ids"].zero_()
        b["admission_eos_token_ids"][0, 0] = STOP_SPEECH_TOKEN
        b["admission_eos_count"].fill_(1)
        b["admission_histogram"].zero_()
        b["admission_grammar_enabled"].zero_()
        with _no_cuda_sync():
            prepared.graphs["init"].replay()

        b["frame_index"].fill_(1)
        b["submission_sequence"].fill_(2)
        b["query_lengths"].fill_(len(token_seq))
        b["sample_enabled"].fill_(1)
        b["token_ids"].zero_()
        b["token_ids"][: len(token_seq)].copy_(tok_dev)
        b["audio_feature_slots"].fill_(voice_slot)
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
) -> tuple[int, int, Any]:
    import torch

    b = prepared.buffers
    frame = step_idx & 1
    with torch.cuda.stream(stream):
        b["frame_index"].fill_(frame)
        b["submission_sequence"].fill_(step_idx + 10)
        b["live_rows"].fill_(live_rows)
        b["query_lengths"].fill_(1)
        b["sample_enabled"].fill_(1)
        b["exaggeration"].fill_(exaggeration)
        b["cfg_weight"].fill_(cfg_weight)
        with _no_cuda_sync():
            prepared.graphs[graph_name].replay()
    stream.synchronize()
    rec = b["completion_records"][frame, 0].cpu()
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

        # 1. Verify Layout contract, core_parameters on prefill/resume/decode, and 100% WeightDeclaration completeness.
        from ignition.preparation import runtime_core_pb2 as p

        layout = Layout.of(prepared)
        assert [cp["name"] for cp in layout.core_parameters] == [
            "exaggeration",
            "cfg_weight",
        ]
        contract_graphs = {
            g["graph"]: g for g in prepared.server_config["model_contract"]["graphs"]
        }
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
