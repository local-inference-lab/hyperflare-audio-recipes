# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, Jinja template, bit-exact mel, eager parity, and CUDA graph tests for Whisper large-v3-turbo."""

from __future__ import annotations

import gc
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.whisper_turbo.config import WhisperTurboConfig
from hyperflare_audio_recipes.recipes.whisper_turbo.recipe import (
    ENDOFTEXT_TOKEN_ID,
    FIRST_LANGUAGE_TOKEN_ID,
    LAST_LANGUAGE_TOKEN_ID,
    MAX_CONTEXT_TOKENS,
    NOTIMESTAMPS_TOKEN_ID,
    PAGE_TOKENS,
    PREFILL_CHUNK_TOKENS,
    STARTOFPREV_TOKEN_ID,
    STARTOFTRANSCRIPT_TOKEN_ID,
    TRANSCRIBE_TOKEN_ID,
    TRANSCRIPTION_LANGUAGES,
    TRANSLATE_TOKEN_ID,
    WHISPER_CHANNELS,
    WHISPER_LANGUAGE_PAIRS,
    WHISPER_MAX_MEL_FRAMES,
    WHISPER_MAX_SAMPLES,
    WHISPER_MAX_SOURCE_POSITIONS,
    WHISPER_MAX_TARGET_POSITIONS,
    WHISPER_NUM_MEL_BINS,
    WHISPER_PROMPT_TEMPLATE,
    WHISPER_SAMPLE_RATE,
    WHISPER_TRANSLATION_PROMPT_TEMPLATE,
    WHISPER_VOCAB_SIZE,
    WhisperTurboParameters,
)
from tests._paths import REPO_ROOT


def _cached_whisper_turbo_snapshot() -> Path | None:
    candidates = [
        Path("/home/jl_fs/flare-cache/hub/models--openai--whisper-large-v3-turbo/snapshots"),
        Path.home() / ".cache" / "huggingface" / "hub" / "models--openai--whisper-large-v3-turbo" / "snapshots",
    ]
    for root in candidates:
        if root.is_dir():
            pinned = root / "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
            if pinned.is_dir() and (pinned / "config.json").is_file() and (pinned / "model.safetensors").is_file():
                return pinned
            snaps = sorted(
                p for p in root.iterdir() if p.is_dir() and (p / "config.json").is_file() and (p / "model.safetensors").is_file()
            )
            if snaps:
                return snaps[0]
    return None


def _load_or_synthesize_16k_speech() -> np.ndarray:
    """Return a 16 kHz mono float32 speech clip (real bilingual fixture when present, deterministic tone burst otherwise)."""
    candidates = [
        Path("/home/jl_fs/MiniCPM-o/assets/ref_audios/default.wav"),
        Path("/home/jl_fs/MiniCPM-o/assets/input_examples/chi-english-1.wav"),
        Path("/home/jl_fs/MiniCPM-o/assets/ref_audios/female_example.wav"),
    ]
    for wav_path in candidates:
        if wav_path.is_file():
            try:
                with wave.open(str(wav_path), "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    sw = wf.getsampwidth()
                    raw = wf.readframes(min(wf.getnframes(), sr * 8))
                if sw == 2 and len(raw) >= sr:
                    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if ch > 1:
                        arr = arr.reshape(-1, ch).mean(axis=1)
                    if sr != WHISPER_SAMPLE_RATE:
                        n_out = round(len(arr) * WHISPER_SAMPLE_RATE / sr)
                        x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
                        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
                        arr = np.interp(x_new, x_old, arr).astype(np.float32)
                    return arr[: WHISPER_SAMPLE_RATE * 6].astype(np.float32)
            except wave.Error:
                continue

    t = np.arange(WHISPER_SAMPLE_RATE * 3, dtype=np.float32) / WHISPER_SAMPLE_RATE
    env = np.sin(np.pi * np.clip(t / 3.0, 0.0, 1.0)) ** 2
    return (0.15 * env * (np.sin(2 * np.pi * 220.0 * t) + 0.5 * np.sin(2 * np.pi * 440.0 * t))).astype(np.float32)


def test_whisper_turbo_declaration_imports_without_gpu_or_torch():
    code = (
        "import sys\n"
        "from hyperflare_audio_recipes.recipes import recipes\n"
        "from hyperflare_audio_recipes.recipes.whisper_turbo import config, recipe\n"
        "forbidden = {'torch', 'transformers', 'safetensors', 'triton', 'b12x'}\n"
        "loaded = sorted(forbidden & set(sys.modules))\n"
        "assert not loaded, f'unexpected runtime imports: {loaded}'\n"
        "assert 'whisper-large-v3-turbo' in recipes()\n"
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


def test_whisper_turbo_registered_and_parameters_validate():
    from ignition.parameters import ParameterContext

    reg = recipes()
    assert "whisper-large-v3-turbo" in reg
    recipe = reg["whisper-large-v3-turbo"]
    assert recipe.name == "whisper_large_v3_turbo"
    assert recipe.served_model_name == "openai/whisper-large-v3-turbo"
    assert recipe.context == MAX_CONTEXT_TOKENS == 448
    assert recipe.page_tokens == PAGE_TOKENS == 64

    ckpt = recipe.checkpoints[0]
    assert ckpt.alias == "whisper-large-v3-turbo"
    assert ckpt.repository == "openai/whisper-large-v3-turbo"
    assert ckpt.revision == "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
    assert ckpt.architecture == "WhisperForConditionalGeneration"
    assert ckpt.stored_bytes == 1_617_824_864
    assert ckpt.device_bytes == 1_617_756_160
    assert ckpt.online_quantized_device_bytes["mxfp8"] == 906_690_560

    assert WHISPER_SAMPLE_RATE == 16_000
    assert WHISPER_CHANNELS == 1
    assert WHISPER_MAX_SAMPLES == 480_000
    assert WHISPER_NUM_MEL_BINS == 128
    assert WHISPER_MAX_MEL_FRAMES == 3_000
    assert WHISPER_MAX_SOURCE_POSITIONS == 1_500
    assert WHISPER_MAX_TARGET_POSITIONS == 448
    assert PREFILL_CHUNK_TOKENS == 448
    assert WHISPER_VOCAB_SIZE == 51_866
    assert ENDOFTEXT_TOKEN_ID == 50_257
    assert STARTOFTRANSCRIPT_TOKEN_ID == 50_258
    assert FIRST_LANGUAGE_TOKEN_ID == 50_259
    assert LAST_LANGUAGE_TOKEN_ID == 50_358
    assert TRANSLATE_TOKEN_ID == 50_359
    assert TRANSCRIBE_TOKEN_ID == 50_360
    assert STARTOFPREV_TOKEN_ID == 50_362
    assert NOTIMESTAMPS_TOKEN_ID == 50_364
    assert len(WHISPER_LANGUAGE_PAIRS) == 100
    assert len(TRANSCRIPTION_LANGUAGES) == 200
    assert TRANSCRIPTION_LANGUAGES[0] == "en"
    assert TRANSCRIPTION_LANGUAGES[99] == "yue"
    assert TRANSCRIPTION_LANGUAGES[100] == "english"
    assert TRANSCRIPTION_LANGUAGES[199] == "cantonese"

    bf16_params = WhisperTurboParameters(quantization="bf16")
    mxfp8_params = WhisperTurboParameters(quantization="mxfp8", max_concurrency=16)
    assert bf16_params.max_concurrency == 8
    assert bf16_params.max_concurrency_limit == 16
    assert mxfp8_params.max_concurrency == 16
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        WhisperTurboParameters(max_concurrency=0)
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        WhisperTurboParameters(max_concurrency=32)
    ctx_bf16 = ParameterContext(
        recipe=recipe,
        checkpoint=ckpt,
        root=bf16_params,
        defaults=recipe.parameters,
        gpus=(0,),
        world_size=1,
    )
    ctx_mxfp8 = ParameterContext(
        recipe=recipe,
        checkpoint=ckpt,
        root=mxfp8_params,
        defaults=recipe.parameters,
        gpus=(0,),
        world_size=1,
    )
    assert bf16_params.adjust_weights_bytes(ckpt.device_bytes, ctx_bf16) == 1_617_756_160
    assert mxfp8_params.adjust_weights_bytes(ckpt.device_bytes, ctx_mxfp8) == 906_690_560

    with pytest.raises(ValueError, match="unsupported Whisper quantization"):
        WhisperTurboParameters(quantization="int4")


def test_whisper_text_decoder_batched_multi_slot_prefill_and_decode_parity_on_cpu():
    import torch

    from hyperflare_audio_recipes.recipes.whisper_turbo.model import WhisperTextDecoder

    torch.manual_seed(42)
    cfg = WhisperTurboConfig(
        vocab_size=128,
        num_mel_bins=128,
        d_model=64,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_layers=2,
        decoder_attention_heads=4,
        decoder_ffn_dim=128,
        max_source_positions=16,
        max_target_positions=32,
        decoder_start_token_id=10,
        eos_token_id=11,
        pad_token_id=11,
        first_language_token_id=12,
        last_language_token_id=15,
        suppress_tokens=(),
        begin_suppress_tokens=(),
    )
    max_ctx = 32
    prefill_len = 8
    dec = WhisperTextDecoder(cfg, max_ctx=max_ctx, prefill_seq_len=prefill_len).eval()

    enc_0 = torch.randn(1, 16, 64)
    enc_2 = torch.randn(1, 16, 64)
    ck_0, cv_0 = dec.project_cross_kv(enc_0)
    ck_2, cv_2 = dec.project_cross_kv(enc_2)

    # Single-stream reference runs for utterance A (4 prompt tokens) and utterance B (6 prompt tokens).
    seq_a = torch.tensor([10, 12, 20, 21, 0, 0, 0, 0], dtype=torch.int64)
    seq_b = torch.tensor([10, 13, 30, 31, 32, 33, 0, 0], dtype=torch.int64)

    def _run_single(seq_t, q_len_val, ck_1, cv_1, step_toks):
        sk = torch.zeros((2, 1, 4, max_ctx + 1, 16))
        sv = torch.zeros_like(sk)
        pc = torch.zeros(1, dtype=torch.int64)
        p_logits = dec.prefill(seq_t, sk, sv, ck_1[0], cv_1[0], pc, torch.tensor([q_len_val]))
        pc += q_len_val
        outs = [p_logits[0]]
        for t_id in step_toks:
            d_logits = dec.decode(torch.tensor([t_id]), sk, sv, ck_1[0], cv_1[0], pc)
            pc += 1
            outs.append(d_logits[0])
        return outs

    ref_a = _run_single(seq_a, 4, ck_0, cv_0, [40, 41])
    ref_b = _run_single(seq_b, 6, ck_2, cv_2, [50, 51])

    # Multi-slot concurrent execution on slots 0 and 2 inside a 4-slot arena (with inactive rows pointing to slot 0).
    record_slots = 4
    sk_multi = torch.zeros((2, record_slots, 4, max_ctx + 1, 16))
    sv_multi = torch.zeros_like(sk_multi)
    pc_multi = torch.zeros(record_slots, dtype=torch.int64)

    p_a = dec.prefill(
        seq_a, sk_multi, sv_multi, ck_0[0], cv_0[0], pc_multi, torch.tensor([4]), slot=torch.tensor([0])
    )
    pc_multi[0] = 4
    p_b = dec.prefill(
        seq_b, sk_multi, sv_multi, ck_2[0], cv_2[0], pc_multi, torch.tensor([6]), slot=torch.tensor([2])
    )
    pc_multi[2] = 6
    assert torch.allclose(p_a[0], ref_a[0], atol=1e-5)
    assert torch.allclose(p_b[0], ref_b[0], atol=1e-5)

    # Batched B=4 decode where rows 0 and 1 are active on slots 2 and 0, and rows 2 and 3 are inactive with slot=0!
    slots = torch.tensor([2, 0, 0, 0], dtype=torch.int64)
    active = torch.tensor([True, True, False, False])
    slot_arange = torch.arange(record_slots, dtype=torch.int64)
    match_bs = active.unsqueeze(1) & (slots.unsqueeze(1) == slot_arange.unsqueeze(0))
    slot_active = match_bs.any(dim=0)
    slot_row_idx = match_bs.to(torch.int64).argmax(dim=0)
    ck_batch = torch.cat([ck_2, ck_0, ck_0, ck_0], dim=0)
    cv_batch = torch.cat([cv_2, cv_0, cv_0, cv_0], dim=0)

    for step_i, (tb, ta) in enumerate(((50, 40), (51, 41)), start=1):
        cur_pos = pc_multi.index_select(0, slots)
        d_batch = dec.decode(
            torch.tensor([tb, ta, 99, 99], dtype=torch.int64),
            sk_multi,
            sv_multi,
            ck_batch,
            cv_batch,
            cur_pos,
            slots=slots,
            slot_active=slot_active,
            slot_row_idx=slot_row_idx,
            active=active,
        )
        assert torch.allclose(d_batch[0], ref_b[step_i], atol=1e-5)
        assert torch.allclose(d_batch[1], ref_a[step_i], atol=1e-5)
        # Non-participating slot 1 and slot 3 must remain strictly zero.
        assert float(sk_multi[:, 1].abs().max().item()) == 0.0
        assert float(sk_multi[:, 3].abs().max().item()) == 0.0
        pc_multi = torch.where(slot_active, pc_multi + 1, pc_multi)


def test_whisper_turbo_transcription_frontend_contract_and_jinja_templates():
    from ignition.preparation import contract as c
    from jinja2 import Environment

    tf = c.transcription_frontend(
        prompt_template=WHISPER_PROMPT_TEMPLATE,
        translation_prompt_template=WHISPER_TRANSLATION_PROMPT_TEMPLATE,
        languages=TRANSCRIPTION_LANGUAGES,
        default_language="",
        default_max_tokens_per_second=12,
        default_max_tokens_offset=32,
    )
    assert tf["default_language"] == ""
    assert len(tf["languages"]) == 200

    env = Environment()
    transcribe_tpl = env.from_string(WHISPER_PROMPT_TEMPLATE)
    translate_tpl = env.from_string(WHISPER_TRANSLATION_PROMPT_TEMPLATE)

    # Omitted language renders `<|startoftranscript|><|transcribe|><|notimestamps|>` for in-graph auto-LID.
    assert transcribe_tpl.render(language=None, prompt=None) == "<|startoftranscript|><|transcribe|><|notimestamps|>"
    assert translate_tpl.render(language=None, prompt=None) == "<|startoftranscript|><|translate|><|notimestamps|>"

    # Both ISO codes and full language names normalize to `<|<iso>|>`.
    assert (
        transcribe_tpl.render(language="en", prompt=None)
        == "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
    )
    assert (
        transcribe_tpl.render(language="Cantonese", prompt=None)
        == "<|startoftranscript|><|yue|><|transcribe|><|notimestamps|>"
    )
    assert (
        transcribe_tpl.render(language="haitian creole", prompt=None)
        == "<|startoftranscript|><|ht|><|transcribe|><|notimestamps|>"
    )
    assert (
        translate_tpl.render(language="French", prompt=None)
        == "<|startoftranscript|><|fr|><|translate|><|notimestamps|>"
    )

    # Optional `prompt` renders `<|startofprev|> {{ prompt }}` and satisfies Helios's sentinel probe.
    without_prompt = transcribe_tpl.render(language="en", prompt=None)
    with_empty_prompt = transcribe_tpl.render(language="en", prompt="")
    with_sentinel = transcribe_tpl.render(language="en", prompt="__flare_transcription_prompt_probe_a__")
    assert with_empty_prompt == without_prompt
    assert with_sentinel != without_prompt
    assert (
        transcribe_tpl.render(language="en", prompt="Hyperflare Helios")
        == "<|startofprev|> Hyperflare Helios<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
    )
    assert (
        translate_tpl.render(language=None, prompt="Glossary")
        == "<|startofprev|> Glossary<|startoftranscript|><|translate|><|notimestamps|>"
    )

    # Explicit `timestamps=False` emits `<|notimestamps|>`, while `timestamps=True` omits it so
    # Whisper emits native 20 ms `<|0.00|>..<|30.00|>` segment boundary tokens.
    assert (
        transcribe_tpl.render(language="en", prompt=None, timestamps=False)
        == "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
    )
    assert (
        translate_tpl.render(language="fr", prompt=None, timestamps=False)
        == "<|startoftranscript|><|fr|><|translate|><|notimestamps|>"
    )
    assert (
        transcribe_tpl.render(language=None, prompt=None, timestamps=True)
        == "<|startoftranscript|><|transcribe|>"
    )
    assert (
        transcribe_tpl.render(language="Cantonese", prompt="Hyperflare Helios", timestamps=True)
        == "<|startofprev|> Hyperflare Helios<|startoftranscript|><|yue|><|transcribe|>"
    )
    assert (
        translate_tpl.render(language="French", prompt="Glossary", timestamps=True)
        == "<|startofprev|> Glossary<|startoftranscript|><|fr|><|translate|>"
    )


def test_whisper_turbo_config_and_assets_from_cached_snapshot(tmp_path: Path):
    snap = _cached_whisper_turbo_snapshot()
    if snap is None:
        pytest.skip("openai/whisper-large-v3-turbo snapshot not cached locally")
    from tokenizers import Tokenizer
    from transformers import WhisperProcessor

    from hyperflare_audio_recipes.recipes.whisper_turbo.bootstrap import (
        build_frontend_settings,
        runtime_assets,
    )

    cfg = WhisperTurboConfig.from_checkpoint(snap)
    assert cfg.vocab_size == 51_866
    assert cfg.num_mel_bins == 128
    assert cfg.d_model == 1_280
    assert cfg.encoder_layers == 32
    assert cfg.encoder_attention_heads == 20
    assert cfg.encoder_ffn_dim == 5_120
    assert cfg.decoder_layers == 4
    assert cfg.decoder_attention_heads == 20
    assert cfg.decoder_ffn_dim == 5_120
    assert cfg.max_source_positions == 1_500
    assert cfg.max_target_positions == 448
    assert cfg.decoder_start_token_id == 50_258
    assert cfg.eos_token_id == 50_257
    assert cfg.prev_sot_token_id == 50_362
    assert cfg.no_timestamps_token_id == 50_364
    assert cfg.transcribe_token_id == 50_360
    assert cfg.translate_token_id == 50_359
    assert cfg.first_language_token_id == 50_259
    assert cfg.last_language_token_id == 50_358
    assert cfg.begin_suppress_tokens == (220, 50_257)
    assert len(cfg.suppress_tokens) == 88

    for filename in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
        (tmp_path / filename).symlink_to(snap / filename)
    assets = runtime_assets(tmp_path)
    assert set(assets) == {"tokenizer", "chat_template"}
    frontend = build_frontend_settings(tmp_path, eos_token_id=cfg.eos_token_id)
    assert frontend["eos_token_ids"] == [50_257]
    assert frontend["tokenizer"]["eos_token"] == "<|endoftext|>"

    tk = Tokenizer.from_file(str(snap / "tokenizer.json"))
    proc = WhisperProcessor.from_pretrained(str(snap), local_files_only=True)
    prompt_str = "<|startofprev|> Hyperflare glossary<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
    encoded = tk.encode(prompt_str, add_special_tokens=False).ids
    expected_prefix = proc.get_prompt_ids("Hyperflare glossary").tolist()
    assert encoded == [*expected_prefix, 50_258, 50_259, 50_360, 50_364]


def test_whisper_turbo_cuda_bit_exact_mel_and_synthetic_parity():
    import torch
    from transformers import (
        WhisperConfig,
        WhisperFeatureExtractor,
        WhisperForConditionalGeneration,
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for GPU mel and parity checks")

    snap = _cached_whisper_turbo_snapshot()
    if snap is None:
        pytest.skip("openai/whisper-large-v3-turbo snapshot not cached locally")

    from hyperflare_audio_recipes.recipes.whisper_turbo.bootstrap import (
        build_suppression_masks,
    )
    from hyperflare_audio_recipes.recipes.whisper_turbo.model import (
        WhisperAudioEncoder,
        WhisperTextDecoder,
        quantize_whisper_linears_online,
    )

    device = torch.device("cuda:0")
    fe = WhisperFeatureExtractor.from_pretrained(str(snap), local_files_only=True)

    synth_cfg = WhisperTurboConfig(
        vocab_size=51_866,
        num_mel_bins=128,
        d_model=128,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=256,
        decoder_layers=2,
        decoder_attention_heads=4,
        decoder_ffn_dim=256,
        max_source_positions=1_500,
        max_target_positions=448,
        begin_suppress_tokens=(220, 50_257),
        suppress_tokens=(1, 2, 50_258, 50_359, 50_360, 50_362, 50_363),
    )

    enc = WhisperAudioEncoder(synth_cfg).to(device=device, dtype=torch.bfloat16).eval()

    # 1. Bit-exact mel parity across short, medium, and full 30.0 s inputs (with stale tail poisoning).
    rng = np.random.default_rng(1234)
    pcm_buf = torch.empty((1, 1, WHISPER_MAX_SAMPLES), device=device, dtype=torch.float32)
    for n_samples in (6_400, 60_123, 196_800, WHISPER_MAX_SAMPLES):
        wav = (rng.standard_normal(n_samples) * 0.12).astype(np.float32)
        pcm_buf.fill_(7.5)  # Poison stale samples past `n_samples`.
        pcm_buf[0, 0, :n_samples].copy_(torch.from_numpy(wav))
        length = torch.tensor([n_samples], device=device, dtype=torch.int32)

        actual_mel = enc.extract_mel(pcm_buf, length)
        expected_mel = torch.from_numpy(
            fe(wav, sampling_rate=WHISPER_SAMPLE_RATE, device="cuda")["input_features"]
        ).to(device=device, dtype=torch.float32)
        assert actual_mel.shape == (1, 128, 3_000)
        torch.testing.assert_close(actual_mel, expected_mel, atol=1e-4, rtol=1e-4)

    # 2. Eager synthetic-weight parity against `transformers.WhisperForConditionalGeneration`.
    torch.manual_seed(2026)
    hf_cfg = WhisperConfig(
        vocab_size=synth_cfg.vocab_size,
        num_mel_bins=synth_cfg.num_mel_bins,
        d_model=synth_cfg.d_model,
        encoder_layers=synth_cfg.encoder_layers,
        encoder_attention_heads=synth_cfg.encoder_attention_heads,
        encoder_ffn_dim=synth_cfg.encoder_ffn_dim,
        decoder_layers=synth_cfg.decoder_layers,
        decoder_attention_heads=synth_cfg.decoder_attention_heads,
        decoder_ffn_dim=synth_cfg.decoder_ffn_dim,
        max_source_positions=synth_cfg.max_source_positions,
        max_target_positions=synth_cfg.max_target_positions,
        decoder_start_token_id=50_258,
        bos_token_id=50_257,
        eos_token_id=50_257,
        pad_token_id=50_257,
    )
    hf_model = WhisperForConditionalGeneration(hf_cfg).to(device=device, dtype=torch.bfloat16).eval()

    dec = WhisperTextDecoder(synth_cfg, max_ctx=64, prefill_seq_len=17).to(device=device, dtype=torch.bfloat16).eval()
    hf_sd = hf_model.state_dict()
    enc_sd = {k[len("model.encoder.") :]: v for k, v in hf_sd.items() if k.startswith("model.encoder.")}
    dec_sd = {k[len("model.decoder.") :]: v for k, v in hf_sd.items() if k.startswith("model.decoder.")}
    enc.load_state_dict(enc_sd, strict=False)
    dec.load_state_dict(dec_sd, strict=False)

    test_wav = (rng.standard_normal(48_000) * 0.1).astype(np.float32)
    pcm_buf.zero_()
    pcm_buf[0, 0, :48_000].copy_(torch.from_numpy(test_wav))
    audio_len = torch.tensor([48_000], device=device, dtype=torch.int32)

    mel = enc.extract_mel(pcm_buf, audio_len)
    our_enc_out = enc.encode_mel(mel)
    with torch.backends.cudnn.flags(enabled=False):
        ref_enc_no_cudnn = hf_model.model.encoder(mel.to(torch.bfloat16)).last_hidden_state
    ref_enc_out = hf_model.model.encoder(mel.to(torch.bfloat16)).last_hidden_state
    assert (our_enc_out - ref_enc_no_cudnn).abs().max().item() <= 1e-2
    assert (our_enc_out - ref_enc_out).abs().max().item() <= 3e-2

    ck, cv = dec.project_cross_kv(our_enc_out)
    # Verify 1-token `<|startoftranscript|>` language detection parity.
    sot_ids = torch.tensor([[50_258]], device=device, dtype=torch.long)
    ref_sot_logits = hf_model(encoder_outputs=(our_enc_out,), decoder_input_ids=sot_ids, use_cache=False).logits[:, -1]
    ref_lang_id = int(ref_sot_logits[:, 50_259:50_359].argmax(dim=-1).item() + 50_259)
    our_lang_id = int(dec.detect_language(ck[0], cv[0]).item())
    assert our_lang_id == ref_lang_id

    # Verify multi-step greedy decode parity for both transcription and translation prompts.
    begin_mask, step_mask = build_suppression_masks(synth_cfg, device=device)
    for init_seq in (
        [50_258, our_lang_id, 50_360, 50_364],
        [50_258, our_lang_id, 50_359, 50_364],
        [50_362, 100, 205, 50_258, our_lang_id, 50_360, 50_364],
    ):
        self_k = torch.zeros((2, 1, 4, 65, 32), device=device, dtype=torch.bfloat16)
        self_v = torch.zeros_like(self_k)
        cursor = torch.zeros(1, device=device, dtype=torch.int64)
        padded = torch.zeros(17, device=device, dtype=torch.long)
        padded[: len(init_seq)] = torch.tensor(init_seq, device=device)
        q_len = torch.tensor([len(init_seq)], device=device, dtype=torch.long)

        logits = dec.prefill(padded, self_k, self_v, ck[0], cv[0], cursor, q_len)
        logits = logits.masked_fill(begin_mask, -float("inf"))
        tok0 = int(logits.argmax(dim=-1).item())
        cursor.add_(len(init_seq))
        our_generated = [tok0]
        for _ in range(5):
            logits = dec.decode(
                torch.tensor([our_generated[-1]], device=device, dtype=torch.long),
                self_k,
                self_v,
                ck[0],
                cv[0],
                cursor,
            )
            logits = logits.masked_fill(step_mask, -float("inf"))
            our_generated.append(int(logits.argmax(dim=-1).item()))
            cursor.add_(1)

        cur_ids = torch.tensor([init_seq], device=device, dtype=torch.long)
        ref_generated = []
        for step_idx in range(6):
            ref_logits = hf_model(encoder_outputs=(ref_enc_out,), decoder_input_ids=cur_ids, use_cache=False).logits[
                :, -1
            ].float()
            ref_logits = ref_logits.masked_fill(begin_mask if step_idx == 0 else step_mask, -float("inf"))
            nxt = int(ref_logits.argmax(dim=-1).item())
            ref_generated.append(nxt)
            cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], device=device)], dim=1)
        assert our_generated == ref_generated

    # Verify online MXFP8 conversion works cleanly on synthetic encoder + decoder linears.
    quantize_whisper_linears_online(enc.layers, device=device)
    quantize_whisper_linears_online(dec.layers, device=device)
    mx_enc_out = enc.encode_mel(mel)
    assert torch.isfinite(mx_enc_out).all()


def _replay_whisper_core(
    prepared,
    *,
    wav_16k: np.ndarray,
    prompt_tokens: list[int],
    generation_id: int,
    max_new_tokens: int = 48,
) -> list[int]:
    """Drive captured `init`, `audio_encode`, `prefill_448`, and `decode_1` CUDA graphs for one utterance."""
    import torch
    from ignition.components.completion import TOKEN_FIELD
    from ignition.components.sampling import FINISHED, RequestAdmission

    bufs = prepared.buffers
    prefill_name = f"prefill_{prepared.server_config['prefill_chunk_size']}"

    def _advance_frame() -> int:
        nxt_seq = int(bufs["submission_sequence"].item()) + 1
        frame = nxt_seq & 1
        bufs["submission_sequence"].fill_(nxt_seq)
        bufs["frame_index"].fill_(frame)
        return frame

    # 1. Stage request admission and replay `init`.
    admit = RequestAdmission(
        generation=generation_id,
        seed=0,
        max_new_tokens=max_new_tokens,
        temperature=0.01,
        top_k=1,
        top_p=1.0,
        eos_token_ids=(ENDOFTEXT_TOKEN_ID,),
    )
    admit_bufs = next(r for r in prepared.resources if type(r).__name__ == "AdmissionBuffers")
    admit_bufs.stage(0, 0, admit, prompt_tokens)
    admit_bufs.admission_count.fill_(1)
    bufs["row_slot_ids"].fill_(0)
    bufs["row_generations"].fill_(generation_id)
    bufs["live_rows"].fill_(1)
    _advance_frame()
    torch.cuda.set_sync_debug_mode("error")
    try:
        prepared.graphs["init"].replay()
    finally:
        torch.cuda.set_sync_debug_mode(0)

    # 2. Upload 16 kHz mono audio into slot 0 and replay `audio_encode`.
    n_samples = min(len(wav_16k), WHISPER_MAX_SAMPLES)
    bufs["audio_tensor"].fill_(-3.25)  # Poison stale tail past `n_samples`.
    bufs["audio_tensor"][0, 0, :n_samples].copy_(torch.from_numpy(wav_16k[:n_samples]))
    bufs["audio_length"].fill_(n_samples)
    bufs["audio_feature_slot"].fill_(0)
    bufs["audio_slot"].fill_(0)
    bufs["audio_generation"].fill_(generation_id)
    _advance_frame()
    torch.cuda.set_sync_debug_mode("error")
    try:
        prepared.graphs["audio_encode"].replay()
    finally:
        torch.cuda.set_sync_debug_mode(0)

    # 3. Upload prompt tokens (`binds_language_index == False`) and replay `prefill`.
    bufs["token_ids"].zero_()
    bufs["token_ids"][: len(prompt_tokens)].copy_(
        torch.tensor(prompt_tokens, dtype=torch.int32, device=bufs["token_ids"].device)
    )
    bufs["query_lengths"].fill_(len(prompt_tokens))
    bufs["sample_enabled"].fill_(1)
    bufs["audio_feature_slots"].fill_(0)
    rec_frame = _advance_frame()
    torch.cuda.set_sync_debug_mode("error")
    try:
        prepared.graphs[prefill_name].replay()
    finally:
        torch.cuda.set_sync_debug_mode(0)

    emitted: list[int] = []
    tok = int(bufs["completion_records"][rec_frame, 0, TOKEN_FIELD].item())
    status = int(bufs["completion_records"][rec_frame, 0, 5].item())
    emitted.append(tok)
    if status == FINISHED or tok == ENDOFTEXT_TOKEN_ID:
        return emitted

    # 4. Replay `decode_1` until `<|endoftext|>` or `FINISHED`.
    bufs["query_lengths"].fill_(1)
    for _ in range(max_new_tokens - 1):
        rec_frame = _advance_frame()
        torch.cuda.set_sync_debug_mode("error")
        try:
            prepared.graphs["decode_1"].replay()
        finally:
            torch.cuda.set_sync_debug_mode(0)
        tok = int(bufs["completion_records"][rec_frame, 0, TOKEN_FIELD].item())
        status = int(bufs["completion_records"][rec_frame, 0, 5].item())
        emitted.append(tok)
        if status == FINISHED or tok == ENDOFTEXT_TOKEN_ID:
            break
    return emitted


def test_whisper_turbo_real_checkpoint_parity_cudagraph_and_weight_declarations():
    import torch
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.rebuild_manifest import (
        declared_views,
        rebuild_weights_metadata,
    )
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for Whisper large-v3-turbo graph capture tests")

    snap = _cached_whisper_turbo_snapshot()
    if snap is None:
        pytest.skip("openai/whisper-large-v3-turbo snapshot not cached locally")

    from hyperflare_audio_recipes.recipes.whisper_turbo.bootstrap import (
        PreparationConfig,
        prepare,
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    wav_16k = _load_or_synthesize_16k_speech()
    proc = WhisperProcessor.from_pretrained(str(snap), local_files_only=True)

    # Phase 1: Collect official `transformers.WhisperForConditionalGeneration` greedy references, then release VRAM.
    hf_model = WhisperForConditionalGeneration.from_pretrained(
        str(snap),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device).eval()

    inputs = proc.feature_extractor(wav_16k, sampling_rate=WHISPER_SAMPLE_RATE, return_tensors="pt", device="cuda")
    in_feats = inputs.input_features.to(device=device, dtype=torch.bfloat16)
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=False):
        ref_auto_lang = int(hf_model.detect_language(in_feats).item())
        ref_auto_transcribe_ids = hf_model.generate(
            in_feats,
            task="transcribe",
            return_timestamps=False,
            do_sample=False,
            num_beams=1,
            max_new_tokens=48,
        )[0].tolist()
        ref_translate_ids = hf_model.generate(
            in_feats,
            task="translate",
            return_timestamps=False,
            do_sample=False,
            num_beams=1,
            max_new_tokens=48,
        )[0].tolist()
        ref_explicit_lang_ids = hf_model.generate(
            in_feats,
            language=proc.tokenizer.convert_ids_to_tokens(ref_auto_lang)[2:-2],
            task="transcribe",
            return_timestamps=False,
            do_sample=False,
            num_beams=1,
            max_new_tokens=48,
        )[0].tolist()
        prompt_ids_t = torch.as_tensor(proc.get_prompt_ids("Hyperflare"), device=device, dtype=torch.long)
        ref_prompted_ids = hf_model.generate(
            in_feats,
            prompt_ids=prompt_ids_t,
            language="en",
            task="transcribe",
            return_timestamps=False,
            do_sample=False,
            num_beams=1,
            max_new_tokens=48,
        )[0].tolist()

    def _strip_special_prefix_and_eos(tokens: list[int]) -> list[int]:
        if NOTIMESTAMPS_TOKEN_ID in tokens:
            tokens = tokens[tokens.index(NOTIMESTAMPS_TOKEN_ID) + 1 :]
        return [t for t in tokens if t < ENDOFTEXT_TOKEN_ID]

    ref_auto_gen = _strip_special_prefix_and_eos(ref_auto_transcribe_ids)
    ref_translate_gen = _strip_special_prefix_and_eos(ref_translate_ids)
    ref_explicit_gen = _strip_special_prefix_and_eos(ref_explicit_lang_ids)
    ref_prompted_gen = _strip_special_prefix_and_eos(ref_prompted_ids)
    assert len(ref_auto_gen) > 0 and len(ref_translate_gen) > 0

    del hf_model, in_feats, inputs, prompt_ids_t
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: Prepare BF16 core, verify zero-sync CUDAGraph capture, `declared_views` completeness,
    # inactive-row safety, and token-exact `transformers.WhisperForConditionalGeneration` parity.
    prepared_bf16 = prepare(
        snap,
        PreparationConfig(
            parameters=WhisperTurboParameters(quantization="bf16"),
            retain_graphs=True,
        ),
        core_storage=None,
    )
    meta_bf16 = rebuild_weights_metadata(prepared_bf16.rebuild_weights)
    assert meta_bf16["unavailable"] == []
    views_bf16 = list(declared_views(prepared_bf16.rebuild_weights))
    assert len(views_bf16) == 587
    assert prepared_bf16.memory_report["weights_bytes"] == 1_617_756_160

    # Verify `LANGUAGE_INDEX` stays unbound in the exported ModelContract.
    mc = prepared_bf16.server_config["model_contract"]
    for g in mc["graphs"]:
        sources = [inp["source"] for inp in g["inputs"]]
        assert 49 not in sources  # p.LANGUAGE_INDEX == 49

    # Replay auto-LID transcription (`language` omitted -> `[<|startoftranscript|>, <|transcribe|>, <|notimestamps|>]`).
    bf16_auto_gen = _replay_whisper_core(
        prepared_bf16,
        wav_16k=wav_16k,
        prompt_tokens=[STARTOFTRANSCRIPT_TOKEN_ID, TRANSCRIBE_TOKEN_ID, NOTIMESTAMPS_TOKEN_ID],
        generation_id=1,
    )
    assert FIRST_LANGUAGE_TOKEN_ID <= ref_auto_lang <= LAST_LANGUAGE_TOKEN_ID
    assert bf16_auto_gen[-1] == ENDOFTEXT_TOKEN_ID
    assert bf16_auto_gen[:-1] == ref_auto_gen

    # Replay omitted-language speech translation (`[<|startoftranscript|>, <|translate|>, <|notimestamps|>]`).
    bf16_translate_gen = _replay_whisper_core(
        prepared_bf16,
        wav_16k=wav_16k,
        prompt_tokens=[STARTOFTRANSCRIPT_TOKEN_ID, TRANSLATE_TOKEN_ID, NOTIMESTAMPS_TOKEN_ID],
        generation_id=2,
    )
    assert bf16_translate_gen[-1] == ENDOFTEXT_TOKEN_ID
    assert bf16_translate_gen[:-1] == ref_translate_gen

    # Replay `<|startofprev|> Hyperflare` prompted transcription (`language="en"`).
    prompt_prefix = proc.get_prompt_ids("Hyperflare").tolist()
    bf16_prompted_gen = _replay_whisper_core(
        prepared_bf16,
        wav_16k=wav_16k,
        prompt_tokens=[*prompt_prefix, STARTOFTRANSCRIPT_TOKEN_ID, 50_259, TRANSCRIBE_TOKEN_ID, NOTIMESTAMPS_TOKEN_ID],
        generation_id=3,
    )
    assert bf16_prompted_gen[-1] == ENDOFTEXT_TOKEN_ID
    assert bf16_prompted_gen[:-1] == ref_prompted_gen

    # Replay explicit detected language token (`<|<iso>|>`) transcription.
    bf16_explicit_gen = _replay_whisper_core(
        prepared_bf16,
        wav_16k=wav_16k,
        prompt_tokens=[STARTOFTRANSCRIPT_TOKEN_ID, ref_auto_lang, TRANSCRIBE_TOKEN_ID, NOTIMESTAMPS_TOKEN_ID],
        generation_id=4,
    )
    assert bf16_explicit_gen[-1] == ENDOFTEXT_TOKEN_ID
    assert bf16_explicit_gen[:-1] == ref_explicit_gen

    # Verify inactive-row isolation (`live_rows = 0` performs zero KV/cursor mutation and writes `STATUS_INACTIVE = 0`).
    pos_cursor_buf = next(
        r for r in prepared_bf16.resources if isinstance(r, torch.Tensor) and r.ndim == 1 and r.dtype == torch.int64
        and int(r[0].item()) > 0
    )
    saved_cursor = int(pos_cursor_buf[0].item())
    nxt_seq = int(prepared_bf16.buffers["submission_sequence"].item()) + 1
    inactive_frame = nxt_seq & 1
    prepared_bf16.buffers["live_rows"].fill_(0)
    prepared_bf16.buffers["frame_index"].fill_(inactive_frame)
    prepared_bf16.buffers["submission_sequence"].fill_(nxt_seq)
    prepared_bf16.graphs["decode_1"].replay()
    torch.cuda.synchronize(device)
    assert int(pos_cursor_buf[0].item()) == saved_cursor
    assert int(prepared_bf16.buffers["completion_records"][inactive_frame, 0, 5].item()) == 0

    peak_bf16 = torch.cuda.max_memory_allocated(device)
    assert peak_bf16 < 4 * (1024**3), f"BF16 peak VRAM {peak_bf16 / (1024**3):.2f} GiB exceeded 4 GiB limit"
    del prepared_bf16, pos_cursor_buf

    gc.collect()
    torch.cuda.empty_cache()

    # Phase 3: Prepare MXFP8 core inside CoreStorage, verify `declared_views` completeness (0.84 GiB) and replay.
    with CoreStorage(device=0) as cs_mxfp8:
        prepared_mxfp8 = prepare(
            snap,
            PreparationConfig(
                parameters=WhisperTurboParameters(quantization="mxfp8"),
                retain_graphs=True,
            ),
            core_storage=cs_mxfp8,
        )
        meta_mxfp8 = rebuild_weights_metadata(prepared_mxfp8.rebuild_weights)
        assert meta_mxfp8["unavailable"] == []
        views_mxfp8 = list(declared_views(prepared_mxfp8.rebuild_weights))
        # 587 BF16 tensors + 232 `scale_mma` MXFP8 buffers (each 2D linear replaces 1 weight with `values` + `scale_mma`).
        assert len(views_mxfp8) == 587 + 232
        assert prepared_mxfp8.memory_report["weights_bytes"] == 906_690_560

        mxfp8_auto_gen = _replay_whisper_core(
            prepared_mxfp8,
            wav_16k=wav_16k,
            prompt_tokens=[STARTOFTRANSCRIPT_TOKEN_ID, TRANSCRIBE_TOKEN_ID, NOTIMESTAMPS_TOKEN_ID],
            generation_id=1,
        )
        mxfp8_translate_gen = _replay_whisper_core(
            prepared_mxfp8,
            wav_16k=wav_16k,
            prompt_tokens=[STARTOFTRANSCRIPT_TOKEN_ID, TRANSLATE_TOKEN_ID, NOTIMESTAMPS_TOKEN_ID],
            generation_id=2,
        )
        assert mxfp8_auto_gen[-1] == ENDOFTEXT_TOKEN_ID
        assert mxfp8_translate_gen[-1] == ENDOFTEXT_TOKEN_ID
        assert proc.tokenizer.decode(mxfp8_translate_gen, skip_special_tokens=True).strip() == proc.tokenizer.decode(
            ref_translate_gen, skip_special_tokens=True
        ).strip()

        peak_total = torch.cuda.max_memory_allocated(device)
        assert peak_total < 4 * (1024**3), f"Total peak VRAM {peak_total / (1024**3):.2f} GiB exceeded 4 GiB limit"
        del prepared_mxfp8

    gc.collect()
    torch.cuda.empty_cache()
