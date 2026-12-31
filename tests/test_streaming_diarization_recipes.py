# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU contract, offline-import, and mathematical parity tests for WeSpeaker and Nemotron 3 Diarization recipes."""

from __future__ import annotations

import subprocess
import sys

import pytest

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.nemotron_diarization.config import (
    NemotronDiarizationConfig,
)
from hyperflare_audio_recipes.recipes.nemotron_diarization.recipe import (
    NEMOTRON_ENCODE_OUTPUT_FLOATS,
    NEMOTRON_INPUT_VOCABULARY,
    NEMOTRON_MAX_ENCODE_SAMPLES,
    RECIPE as NEMOTRON_RECIPE,
    NemotronDiarizationParameters,
)
from hyperflare_audio_recipes.recipes.wespeaker_resnet34.config import (
    WeSpeakerResNet34Config,
)
from hyperflare_audio_recipes.recipes.wespeaker_resnet34.recipe import (
    DEFAULT_MAX_SAMPLES,
    MIN_BUCKET_SAMPLES,
    RECIPE as WESPEAKER_RECIPE,
    WESPEAKER_EMBEDDING_DIM,
    WESPEAKER_INPUT_VOCABULARY,
    WeSpeakerParameters,
)


def test_diarization_recipes_registered_and_offline_importable() -> None:
    reg = recipes()
    assert "wespeaker-voxceleb-resnet34-lm" in reg
    assert "nemotron-3-diarization" in reg
    assert reg["wespeaker-voxceleb-resnet34-lm"] is WESPEAKER_RECIPE
    assert reg["nemotron-3-diarization"] is NEMOTRON_RECIPE

    # Subprocess import verify: recipe declarations must not import torch, b12x, triton, or safetensors.
    code = (
        "import sys; "
        "import hyperflare_audio_recipes.recipes as r; "
        "reg = r.recipes(); "
        "assert 'wespeaker-voxceleb-resnet34-lm' in reg and 'nemotron-3-diarization' in reg; "
        "forbidden = {'torch', 'triton', 'b12x', 'safetensors'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'unexpected heavy imports: {loaded}'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_wespeaker_recipe_metadata_and_parameter_bounds() -> None:
    assert WESPEAKER_RECIPE.served_model_name == "pyannote/wespeaker-voxceleb-resnet34-LM"
    assert WESPEAKER_RECIPE.sampling_defaults is None
    assert WESPEAKER_RECIPE.page_tokens == 0
    assert WESPEAKER_RECIPE.context == DEFAULT_MAX_SAMPLES
    assert WESPEAKER_INPUT_VOCABULARY == 65_536
    assert WESPEAKER_EMBEDDING_DIM == 256

    ckpt = WESPEAKER_RECIPE.checkpoints[0]
    assert ckpt.repository == "pyannote/wespeaker-voxceleb-resnet34-LM"
    assert ckpt.revision == "837717ddb9ff5507820346191109dc79c958d614"
    assert "mxfp8" in ckpt.online_quantized_device_bytes

    p_default = WESPEAKER_RECIPE.parameters
    assert p_default.quantization == "bf16"
    assert p_default.max_concurrency == 16
    assert p_default.max_samples == 256_000

    p_mx = WeSpeakerParameters(quantization="mxfp8", max_concurrency=8, max_samples=163_840)
    assert p_mx.quantization == "mxfp8"
    assert p_mx.max_samples == 163_840

    with pytest.raises(ValueError, match="quantization"):
        WeSpeakerParameters(quantization="fp4")
    with pytest.raises(ValueError, match="max_samples"):
        WeSpeakerParameters(max_samples=MIN_BUCKET_SAMPLES - 1)
    with pytest.raises(ValueError, match="max_samples"):
        WeSpeakerParameters(max_samples=600_000)


def test_nemotron_diarization_recipe_metadata_and_parameter_bounds() -> None:
    assert NEMOTRON_RECIPE.served_model_name == "nvidia/Nemotron-3-Diarization"
    assert NEMOTRON_INPUT_VOCABULARY == 65_536
    assert NEMOTRON_MAX_ENCODE_SAMPLES == 486_400
    assert NEMOTRON_ENCODE_OUTPUT_FLOATS == 24_320

    ckpt = NEMOTRON_RECIPE.checkpoints[0]
    assert ckpt.repository == "nvidia/Nemotron-3-Diarization"
    assert ckpt.revision == "52a432672732425e4c19765b9fec9b5810e6f4ba"
    assert "mxfp8" in ckpt.online_quantized_device_bytes

    cfg = NemotronDiarizationConfig()
    assert cfg.samples_per_encoder_frame == 1_280
    assert cfg.max_encode_frames_10ms == 3_040
    assert cfg.max_encode_output_floats == 24_320

    p_stream = NemotronDiarizationParameters(quantization="mxfp8", mode="stream", max_concurrency=4)
    assert p_stream.mode == "stream"
    assert p_stream.quantization == "mxfp8"

    with pytest.raises(ValueError, match="quantization"):
        NemotronDiarizationParameters(quantization="int8")
    with pytest.raises(ValueError, match="mode"):
        NemotronDiarizationParameters(mode="invalid")


def test_pcm16_unpack_kaldi_fbank_bn_fold_and_aosc_cpu_tensors() -> None:
    torch = pytest.importorskip("torch")
    from hyperflare_audio_recipes.recipes.nemotron_diarization.bootstrap import (
        build_encode_bucket_catalog,
    )
    from hyperflare_audio_recipes.recipes.nemotron_diarization.model import (
        build_centered_hann_dft_basis,
        build_neox_rope_tables,
        build_slaney_mel_filterbank,
    )
    from hyperflare_audio_recipes.recipes.nemotron_diarization.speaker_cache import (
        compress_aosc_batch,
    )
    from hyperflare_audio_recipes.recipes.wespeaker_resnet34.bootstrap import (
        build_bucket_catalog,
        unpack_packed_u16_pcm_scaled,
        write_encode_completion_records,
    )
    from hyperflare_audio_recipes.recipes.wespeaker_resnet34.model import (
        FoldedBasicBlock,
        FoldedConv2d,
        WeSpeakerResNet34Module,
        build_kaldi_hamming_dft_basis,
        build_kaldi_mel_filterbank,
        fold_conv_bn_fp64,
    )

    # 1. Bucket catalogs sort monotonically by (packed_tokens, batch_capacity, token_capacity) without duplicates.
    ws_buckets = build_bucket_catalog(256_000, 16)
    assert len(ws_buckets) == len(set(ws_buckets))
    assert ws_buckets == sorted(ws_buckets, key=lambda b: (b[2], b[0], b[1]))

    nm_buckets = build_encode_bucket_catalog(8)
    assert len(nm_buckets) == len(set(nm_buckets))
    assert nm_buckets == sorted(nm_buckets, key=lambda b: (b[2], b[0], b[1]))

    # 2. Lossless signed int16 <-> uint16 token ID unpacking across packed variable-length rows + inactive rows.
    row0_i16 = torch.tensor([-32768, -1, 0, 1, 32767], dtype=torch.int16)
    row1_i16 = torch.tensor([1024, -2048, 4096], dtype=torch.int16)
    packed_u16 = torch.cat([row0_i16, row1_i16]).numpy().view("uint16").astype("int32")
    token_ids = torch.zeros(32, dtype=torch.int32)
    token_ids[: len(packed_u16)] = torch.from_numpy(packed_u16)
    query_lengths = torch.tensor([5, 3, 7, 4], dtype=torch.int32)
    live_rows = torch.tensor([2], dtype=torch.int32)

    unpacked, lengths = unpack_packed_u16_pcm_scaled(
        token_ids,
        query_lengths,
        live_rows,
        batch_capacity=4,
        token_capacity=8,
        packed_capacity=32,
    )
    assert lengths.tolist() == [5, 3, 0, 0]
    assert unpacked[0, :5].tolist() == [-32768.0, -1.0, 0.0, 1.0, 32767.0]
    assert unpacked[1, :3].tolist() == [1024.0, -2048.0, 4096.0]
    assert torch.all(unpacked[2:] == 0.0)

    # 3. Encode completion records mark active lanes status=2 and inactive lanes status=0.
    records = torch.zeros((2, 4, 24), dtype=torch.int64)
    write_encode_completion_records(
        records,
        frame_index=torch.tensor([1], dtype=torch.int32),
        submission_sequence=torch.tensor([42], dtype=torch.int64),
        row_generations=torch.tensor([10, 11, 12, 13], dtype=torch.int64),
        query_lengths=query_lengths,
        live_rows=live_rows,
        batch_capacity=4,
        max_active=4,
    )
    assert records[1, 0, 5].item() == 2 and records[1, 0, 2].item() == 5
    assert records[1, 1, 5].item() == 2 and records[1, 1, 2].item() == 3
    assert records[1, 2, 5].item() == 0 and records[1, 3, 5].item() == 0

    # 4. FP64 BatchNorm2d folding matches eager Conv2d + BatchNorm2d to < 1e-5.
    torch.manual_seed(7)
    conv = torch.nn.Conv2d(4, 8, kernel_size=3, padding=1, bias=False)
    bn = torch.nn.BatchNorm2d(8).eval()
    bn.running_mean.normal_()
    bn.running_var.uniform_(0.2, 2.0)
    bn.weight.data.normal_(1.0, 0.2)
    bn.bias.data.normal_(0.0, 0.2)
    x = torch.randn(2, 4, 10, 16)
    with torch.no_grad(), torch.backends.mkldnn.flags(enabled=False):
        expected = bn(conv(x))
        fw, fb = fold_conv_bn_fp64(conv.weight, bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps)
        actual = torch.nn.functional.conv2d(x, fw, fb, padding=1)
    assert torch.max(torch.abs(expected - actual)).item() < 1e-5

    # 5. Padded WeSpeaker forward invariance: padded batch row equals unpadded single-utterance forward.
    ws_cfg = WeSpeakerResNet34Config(block_counts=(1, 1, 1, 1))
    dft = build_kaldi_hamming_dft_basis(400, 512)
    mel = build_kaldi_mel_filterbank(80, 512, 16_000.0)

    def _tiny_conv(in_c: int, out_c: int, stride: int = 1, k: int = 3, pad: int = 1) -> FoldedConv2d:
        w = torch.nn.Parameter(torch.randn(out_c, in_c, k, k, dtype=torch.bfloat16) * 0.05, requires_grad=False)
        b = torch.nn.Parameter(torch.zeros(out_c, dtype=torch.bfloat16), requires_grad=False)
        return FoldedConv2d(w, b, stride=stride, padding=pad, kernel_size=k, out_channels=out_c)

    blocks = [
        FoldedBasicBlock(_tiny_conv(8, 8, 1), _tiny_conv(8, 8, 1), None, 1),
        FoldedBasicBlock(_tiny_conv(8, 16, 2), _tiny_conv(16, 16, 1), _tiny_conv(8, 16, 2, k=1, pad=0), 2),
        FoldedBasicBlock(_tiny_conv(16, 32, 2), _tiny_conv(32, 32, 1), _tiny_conv(16, 32, 2, k=1, pad=0), 2),
        FoldedBasicBlock(_tiny_conv(32, 64, 2), _tiny_conv(64, 64, 1), _tiny_conv(32, 64, 2, k=1, pad=0), 2),
    ]
    seg_1 = torch.nn.Linear(64 * 10 * 2, 256)
    tiny_ws = WeSpeakerResNet34Module(ws_cfg, dft_basis=dft, mel_fb=mel, conv1=_tiny_conv(1, 8, 1), blocks=blocks, seg_1=seg_1).eval()

    wav_short = torch.randn(1, 16_000) * 5000.0
    wav_padded = torch.cat([wav_short, torch.randn(1, 16_000) * 20000.0], dim=1)
    with torch.no_grad(), torch.backends.mkldnn.flags(enabled=False):
        emb_unpadded = tiny_ws.forward_pcm_scaled(wav_short, torch.tensor([16_000]))
        emb_padded = tiny_ws.forward_pcm_scaled(wav_padded, torch.tensor([16_000]))
    cos = torch.nn.functional.cosine_similarity(emb_unpadded, emb_padded).item()
    assert cos > 0.9999

    # 6. Slaney mel filterbank, centered Hann DFT, NeOX RoPE, and AOSC speaker-major compression shapes & invariants.
    slaney_fb = build_slaney_mel_filterbank(16_000, 512, 128)
    hann_dft = build_centered_hann_dft_basis(400, 512)
    cos_t, sin_t = build_neox_rope_tables(64, 64)
    assert slaney_fb.shape == (128, 257)
    assert hann_dft.shape == (512, 514)
    assert cos_t.shape == (64, 64) and sin_t.shape == (64, 64)

    cand_emb = torch.randn(2, 300, 512, dtype=torch.bfloat16)
    cand_preds = torch.zeros(2, 300, 8, dtype=torch.float32)
    # Speaker 0 dominates frames 0..80, Speaker 1 dominates frames 100..180.
    cand_preds[:, 0:80, 0] = 0.95
    cand_preds[:, 100:180, 1] = 0.92
    sil_emb = torch.zeros(512, dtype=torch.bfloat16)
    new_cache, new_preds = compress_aosc_batch(
        cand_emb,
        cand_preds,
        torch.tensor([240, 120], dtype=torch.int64),
        sil_emb,
        cache_size=264,
        speakers=8,
    )
    assert new_cache.shape == (2, 264, 512)
    assert new_preds.shape == (2, 264, 8)
    # Speaker 0 active frames precede Speaker 1 active frames in arrival-order cache on batch item 0.
    spk0_positions = torch.nonzero(new_preds[0, :, 0] > 0.5, as_tuple=False).squeeze(-1)
    spk1_positions = torch.nonzero(new_preds[0, :, 1] > 0.5, as_tuple=False).squeeze(-1)
    assert len(spk0_positions) > 0 and len(spk1_positions) > 0
    assert int(spk0_positions.max()) < int(spk1_positions.min())
