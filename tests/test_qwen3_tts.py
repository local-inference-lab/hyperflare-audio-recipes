# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, multi-slot batched decode/vocoder parity, and SM120 CoreStorage export tests for Qwen3-TTS-12Hz."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.qwen3_tts.config import (
    CodePredictorConfig,
    Qwen3TtsConfig,
    SpeechDecoderConfig,
)
from hyperflare_audio_recipes.recipes.qwen3_tts.recipe import (
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MAX_TOKENS_OFFSET,
    DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN,
    LANGUAGES,
    MAX_CONCURRENCY_LIMIT,
    MAX_REF_AUDIO_SAMPLES,
    MAX_REF_AUDIO_SAMPLES_1B7,
    PRESET_SPEAKERS,
    STREAM_SPEC,
    Qwen3TtsParameters,
)
from tests._paths import REPO_ROOT


def _cached_qwen3_tts_snapshot() -> Path | None:
    from huggingface_hub.constants import HF_HUB_CACHE

    candidates = [
        Path(HF_HUB_CACHE) / "models--Qwen--Qwen3-TTS-12Hz-0.6B-Base" / "snapshots",
        Path("/home/jl_fs/flare-cache/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-Base/snapshots"),
    ]
    for hub_root in candidates:
        if hub_root.is_dir():
            snapshots = sorted(p for p in hub_root.iterdir() if p.is_dir() and (p / "config.json").is_file())
            if snapshots:
                return snapshots[0]
    return None


def test_qwen3_tts_declaration_imports_without_gpu_or_torch():
    code = (
        "import sys\n"
        "from hyperflare_audio_recipes.recipes import recipes\n"
        "from hyperflare_audio_recipes.recipes.qwen3_tts import config, recipe\n"
        "forbidden = {'torch', 'transformers', 'safetensors', 'triton', 'b12x'}\n"
        "loaded = sorted(forbidden & set(sys.modules))\n"
        "assert not loaded, f'unexpected runtime imports: {loaded}'\n"
        "assert {'qwen3-tts-0.6b-base', 'qwen3-tts-1.7b-base'}.issubset(recipes())\n"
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


def test_qwen3_tts_registered_and_offline_importable():
    reg = recipes()
    assert "qwen3-tts-0.6b-base" in reg
    assert "qwen3-tts-1.7b-base" in reg

    recipe_0b6 = reg["qwen3-tts-0.6b-base"]
    assert recipe_0b6.name == "qwen3_tts_0b6_base"
    assert recipe_0b6.page_tokens == 64
    assert recipe_0b6.parameters.max_concurrency == DEFAULT_MAX_CONCURRENCY == 4
    assert recipe_0b6.parameters.max_concurrency_limit == MAX_CONCURRENCY_LIMIT == 8
    assert recipe_0b6.parameters.prefill_chunk == 512
    ckpt_0b6 = recipe_0b6.checkpoints[0]
    assert ckpt_0b6.revision == "5d83992436eae1d760afd27aff78a71d676296fc"
    assert ckpt_0b6.stored_bytes == 2_511_637_364
    assert ckpt_0b6.device_bytes == 2_285_398_916

    recipe_1b7 = reg["qwen3-tts-1.7b-base"]
    assert recipe_1b7.name == "qwen3_tts_1b7_base"
    assert recipe_1b7.page_tokens == 64
    assert recipe_1b7.parameters.max_concurrency == DEFAULT_MAX_CONCURRENCY == 4
    assert recipe_1b7.parameters.max_concurrency_limit == MAX_CONCURRENCY_LIMIT == 8
    assert recipe_1b7.parameters.prefill_chunk == 512
    ckpt_1b7 = recipe_1b7.checkpoints[0]
    assert ckpt_1b7.revision == "fd4b254389122332181a7c3db7f27e918eec64e3"
    assert ckpt_1b7.stored_bytes == 4_539_706_836
    assert ckpt_1b7.device_bytes == 4_503_539_716

    assert DEFAULT_FEATURE_SLOTS == 16 > len(PRESET_SPEAKERS) == 9
    assert STREAM_SPEC.sample_rate == 24_000
    assert STREAM_SPEC.channels == 1
    assert STREAM_SPEC.samples_per_step == 1_920
    assert MAX_REF_AUDIO_SAMPLES == 240_000
    assert MAX_REF_AUDIO_SAMPLES_1B7 == 720_000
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

    assert Qwen3TtsParameters().max_concurrency == 4
    assert Qwen3TtsParameters(max_concurrency=1).max_concurrency == 1
    assert Qwen3TtsParameters(max_concurrency=8).max_concurrency == 8
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        Qwen3TtsParameters(max_concurrency=0)
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        Qwen3TtsParameters(max_concurrency=9)
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        Qwen3TtsParameters(max_concurrency=True)  # type: ignore[arg-type]

    cfg = PreparationConfig()
    assert cfg.prefill_chunk == 512
    assert cfg.max_context == 512
    assert cfg.max_active == 4
    assert cfg.feature_slots == 16
    assert PreparationConfig(max_active=8).max_active == 8
    with pytest.raises(ValueError, match="prefill_chunk must not exceed max_context"):
        PreparationConfig(prefill_chunk=1024, max_context=512)
    with pytest.raises(ValueError, match="max_active in"):
        PreparationConfig(max_active=0)
    with pytest.raises(ValueError, match="max_active in"):
        PreparationConfig(max_active=9)
    with pytest.raises(ValueError, match="feature_slots must be positive"):
        PreparationConfig(feature_slots=0)


def test_qwen3_tts_multi_slot_batched_decode_and_vocoder_parity_on_cpu(monkeypatch: pytest.MonkeyPatch):
    import torch

    from hyperflare_audio_recipes.recipes.qwen3_tts.model import (
        SpeechTokenizer12HzDecoder,
        TalkerModel,
        _build_rope_cache,
    )

    monkeypatch.setattr(torch.backends.mkldnn, "enabled", False)
    torch.manual_seed(1234)
    cfg = Qwen3TtsConfig(
        tts_model_type="base",
        tts_model_size="0b6",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=96,
        text_vocab_size=256,
        text_hidden_size=64,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        num_code_groups=16,
        codec_bos_id=65,
        codec_eos_token_id=66,
        codec_pad_id=64,
        codec_think_id=67,
        codec_nothink_id=68,
        codec_think_bos_id=69,
        codec_think_eos_id=70,
        languages=(("english", 71), ("chinese", 72)),
        speaker_enc_dim=64,
        speaker_sample_rate=24_000,
        code_predictor=CodePredictorConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=64,
            num_code_groups=16,
            rms_norm_eps=1e-6,
            rope_theta=10_000.0,
        ),
        speech_decoder=SpeechDecoderConfig(
            sample_rate=24_000,
            upsample_rate=48,
            latent_dim=64,
            codebook_dim=64,
            codebook_size=64,
            decoder_dim=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=16,
            num_quantizers=16,
            num_semantic_quantizers=1,
            rms_norm_eps=1e-6,
            rope_theta=10_000.0,
            sliding_window=16,
            upsample_rates=(4, 3),
            upsampling_ratios=(2, 2),
        ),
    )

    max_ctx = 32
    prefill_len = 12
    vocoder_window = 16
    talker = TalkerModel(cfg).float().eval()
    decoder = SpeechTokenizer12HzDecoder(cfg.speech_decoder).float().eval()
    with torch.no_grad():
        decoder.rvq_first_codebook.normal_(0.0, 0.25)
        decoder.rvq_rest_codebooks.normal_(0.0, 0.25)

    cos, sin = _build_rope_cache(max_ctx + 16, cfg.head_dim, cfg.rope_theta, torch.device("cpu"), torch.float32)
    cp_cos, cp_sin = _build_rope_cache(
        32, cfg.code_predictor.head_dim, cfg.code_predictor.rope_theta, torch.device("cpu"), torch.float32
    )

    hidden_a = torch.randn(1, prefill_len, cfg.hidden_size)
    hidden_b = torch.randn(1, prefill_len, cfg.hidden_size)
    vlen_a = 6
    vlen_b = 10
    trailing_a = torch.tensor([11, 12, 13, 14] + [200] * (max_ctx - 4), dtype=torch.int64)
    trailing_b = torch.tensor([51, 52, 53, 54] + [200] * (max_ctx - 4), dtype=torch.int64)
    c0_seq_a = [5, 19, 33, 41]
    c0_seq_b = [12, 27, 48]

    def _run_single_utterance(
        prefill_h: torch.Tensor,
        vlen: int,
        trail_1d: torch.Tensor,
        c0_seq: list[int],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        kv_k = torch.zeros((cfg.num_hidden_layers, 1, cfg.num_key_value_heads, max_ctx, cfg.head_dim))
        kv_v = torch.zeros_like(kv_k)
        pos_c = torch.zeros(1, dtype=torch.int64)
        dec_step = torch.zeros(1, dtype=torch.int64)
        trail_2d = trail_1d.unsqueeze(0).clone()
        ring = torch.zeros((1, 16, vocoder_window), dtype=torch.int64)
        r_len = torch.zeros(1, dtype=torch.int64)
        last_emb = torch.zeros((1, 1, cfg.hidden_size))

        p_logits, h_last = talker.prefill(prefill_h, cos, sin, kv_k, kv_v, torch.tensor([vlen]))
        pos_c[0] = vlen
        pcm0 = talker.decode_audio_step(
            h_last,
            torch.tensor([c0_seq[0]], dtype=torch.int64),
            cp_cos,
            cp_sin,
            decoder,
            ring,
            r_len,
            last_emb,
        )
        logits_out = [p_logits[0]]
        pcm_out = [pcm0[0]]

        for c0_val in c0_seq[1:]:
            d_logits, h_step = talker.decode(last_emb, trail_2d, dec_step, cos, sin, kv_k, kv_v, pos_c)
            pos_c += 1
            dec_step += 1
            pcm_i = talker.decode_audio_step(
                h_step,
                torch.tensor([c0_val], dtype=torch.int64),
                cp_cos,
                cp_sin,
                decoder,
                ring,
                r_len,
                last_emb,
            )
            logits_out.append(d_logits[0])
            pcm_out.append(pcm_i[0])
        return logits_out, pcm_out

    ref_logits_a, ref_pcm_a = _run_single_utterance(hidden_a, vlen_a, trailing_a, c0_seq_a)
    ref_logits_b, ref_pcm_b = _run_single_utterance(hidden_b, vlen_b, trailing_b, c0_seq_b)

    # Multi-slot concurrent execution in a 4-slot arena (active slots 0 and 2, staggered so ring_len differs!).
    record_slots = 4
    kv_k_m = torch.zeros((cfg.num_hidden_layers, record_slots, cfg.num_key_value_heads, max_ctx, cfg.head_dim))
    kv_v_m = torch.zeros_like(kv_k_m)
    pos_c_m = torch.zeros(record_slots, dtype=torch.int64)
    dec_step_m = torch.zeros(record_slots, dtype=torch.int64)
    trailing_m = torch.full((record_slots, max_ctx), 200, dtype=torch.int64)
    ring_m = torch.zeros((record_slots, 16, vocoder_window), dtype=torch.int64)
    r_len_m = torch.zeros(record_slots, dtype=torch.int64)
    last_emb_m = torch.zeros((record_slots, 1, cfg.hidden_size))
    slot_arange = torch.arange(record_slots, dtype=torch.int64)
    slot_zero = torch.zeros(record_slots, dtype=torch.int64)

    # 1. Prefill Stream A into slot 0, then verify an inactive prefill on slot 0 does not mutate slot 0.
    trailing_m[0].copy_(trailing_a)
    pa_logits, ha_last = talker.prefill(
        hidden_a,
        cos,
        sin,
        kv_k_m,
        kv_v_m,
        torch.tensor([vlen_a]),
        slot=torch.tensor([0]),
        active=torch.tensor([True]),
    )
    pos_c_m[0] = vlen_a
    pa_pcm = talker.decode_audio_step(
        ha_last,
        torch.tensor([c0_seq_a[0]], dtype=torch.int64),
        cp_cos,
        cp_sin,
        decoder,
        ring_m,
        r_len_m,
        last_emb_m,
        slots=torch.tensor([0]),
        slot_active=(slot_arange == 0),
        slot_row_idx=slot_zero,
    )
    assert torch.allclose(pa_logits[0], ref_logits_a[0], atol=1e-5)
    assert torch.allclose(pa_pcm[0], ref_pcm_a[0], atol=1e-5)

    kv0_snap = kv_k_m[:, 0].clone()
    _ = talker.prefill(
        torch.randn_like(hidden_a),
        cos,
        sin,
        kv_k_m,
        kv_v_m,
        torch.tensor([prefill_len]),
        slot=torch.tensor([0]),
        active=torch.tensor([False]),
    )
    assert torch.equal(kv_k_m[:, 0], kv0_snap)

    # 2. Advance Stream A by 1 decode step BEFORE Stream B arrives (staggering ring_len[0]==2 vs ring_len[2]==1).
    slots_a_only = torch.tensor([0, 0, 0, 0], dtype=torch.int64)
    active_a_only = torch.tensor([False, True, False, False])
    m_a = active_a_only.unsqueeze(1) & (slots_a_only.unsqueeze(1) == slot_arange.unsqueeze(0))
    sa_1 = m_a.any(dim=0)
    sr_1 = m_a.to(torch.int64).argmax(dim=0)
    da1_logits, ha1 = talker.decode(
        last_emb_m,
        trailing_m,
        dec_step_m,
        cos,
        sin,
        kv_k_m,
        kv_v_m,
        pos_c_m,
        slots=slots_a_only,
        slot_active=sa_1,
        slot_row_idx=sr_1,
    )
    pos_c_m = torch.where(sa_1, pos_c_m + 1, pos_c_m)
    dec_step_m = torch.where(sa_1, dec_step_m + 1, dec_step_m)
    da1_pcm = talker.decode_audio_step(
        ha1,
        torch.tensor([60, c0_seq_a[1], 61, 62], dtype=torch.int64),
        cp_cos,
        cp_sin,
        decoder,
        ring_m,
        r_len_m,
        last_emb_m,
        slots=slots_a_only,
        slot_active=sa_1,
        slot_row_idx=sr_1,
    )
    assert torch.allclose(da1_logits[1], ref_logits_a[1], atol=1e-5)
    assert torch.allclose(da1_pcm[1], ref_pcm_a[1], atol=1e-5)

    # 3. Prefill Stream B into slot 2; 2D `trailing_m[0]` must stay completely intact.
    trailing_m[2].copy_(trailing_b)
    assert torch.equal(trailing_m[0], trailing_a)
    pb_logits, hb_last = talker.prefill(
        hidden_b,
        cos,
        sin,
        kv_k_m,
        kv_v_m,
        torch.tensor([vlen_b]),
        slot=torch.tensor([2]),
        active=torch.tensor([True]),
    )
    pos_c_m[2] = vlen_b
    pb_pcm = talker.decode_audio_step(
        hb_last,
        torch.tensor([c0_seq_b[0]], dtype=torch.int64),
        cp_cos,
        cp_sin,
        decoder,
        ring_m,
        r_len_m,
        last_emb_m,
        slots=torch.tensor([2]),
        slot_active=(slot_arange == 2),
        slot_row_idx=slot_zero,
    )
    assert torch.allclose(pb_logits[0], ref_logits_b[0], atol=1e-5)
    assert torch.allclose(pb_pcm[0], ref_pcm_b[0], atol=1e-5)
    assert int(r_len_m[0].item()) == 2 and int(r_len_m[2].item()) == 1

    # 4. Run 2 concurrent B=4 decode steps with Stream B on row 0 (slot 2), Stream A on row 1 (slot 0),
    # and two inactive padding rows pointing at slot 0.
    slots_both = torch.tensor([2, 0, 0, 0], dtype=torch.int64)
    active_both = torch.tensor([True, True, False, False])
    m_both = active_both.unsqueeze(1) & (slots_both.unsqueeze(1) == slot_arange.unsqueeze(0))
    sa_both = m_both.any(dim=0)
    sr_both = m_both.to(torch.int64).argmax(dim=0)

    for step_b_idx, step_a_idx in ((1, 2), (2, 3)):
        d_logits_b, h_b = talker.decode(
            last_emb_m,
            trailing_m,
            dec_step_m,
            cos,
            sin,
            kv_k_m,
            kv_v_m,
            pos_c_m,
            slots=slots_both,
            slot_active=sa_both,
            slot_row_idx=sr_both,
        )
        pos_c_m = torch.where(sa_both, pos_c_m + 1, pos_c_m)
        dec_step_m = torch.where(sa_both, dec_step_m + 1, dec_step_m)
        d_pcm_b = talker.decode_audio_step(
            h_b,
            torch.tensor([c0_seq_b[step_b_idx], c0_seq_a[step_a_idx], 7, 9], dtype=torch.int64),
            cp_cos,
            cp_sin,
            decoder,
            ring_m,
            r_len_m,
            last_emb_m,
            slots=slots_both,
            slot_active=sa_both,
            slot_row_idx=sr_both,
        )
        assert torch.allclose(d_logits_b[0], ref_logits_b[step_b_idx], atol=1e-5)
        assert torch.allclose(d_logits_b[1], ref_logits_a[step_a_idx], atol=1e-5)
        assert torch.allclose(d_pcm_b[0], ref_pcm_b[step_b_idx], atol=1e-5)
        assert torch.allclose(d_pcm_b[1], ref_pcm_a[step_a_idx], atol=1e-5)
        # Unused slots 1 and 3 must stay strictly untouched.
        assert float(kv_k_m[:, 1].abs().max().item()) == 0.0
        assert float(kv_k_m[:, 3].abs().max().item()) == 0.0
        assert int(r_len_m[1].item()) == 0 and int(r_len_m[3].item()) == 0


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
        "capacity_hint": "multi-stream speech core",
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
            assert prepared.max_active == 4
            assert prepared.server_config["state_rows"] == 4
            assert prepared.server_config["pages"] == 4
            assert prepared.signatures["prefill_64"].batch_capacity == 1
            assert prepared.signatures["decode_1"].batch_capacity == 4
            assert prepared.buffers["audio_pcm_prefill"].shape == (1, 1, 1920)
            assert prepared.buffers["audio_pcm"].shape == (4, 1, 1920)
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
