# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, numerical parity, and CUDA graph tests for Kokoro-82M 24 kHz TTS."""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from hyperflare_audio_recipes.recipes import recipes
from hyperflare_audio_recipes.recipes.kokoro_82m import (
    DEFAULT_LANGUAGE,
    DEFAULT_VOICE,
    DEFAULT_VOICE_INDEX,
    LANGUAGES,
    PRESET_VOICES,
    RECIPE,
    KokoroParameters,
    is_phoneme_string,
    phonemize_text,
    preset_signature_i16,
    preset_voice_wav_bytes,
    resolve_preset_voice_index,
)
from hyperflare_audio_recipes.recipes.kokoro_82m.config import KokoroConfig
from hyperflare_audio_recipes.recipes.kokoro_82m.recipe import (
    EOS_TOKEN_ID,
    MAX_CONTEXT_TOKENS,
    MAX_MEL_FRAMES,
    MAX_PHONEME_TOKENS,
    MAX_TOTAL_WAVEFORM_SAMPLES,
    MAX_WAVEFORM_SAMPLES,
    PAD_TOKEN_ID,
    PAGE_TOKENS,
    PREFILL_CHUNK_TOKENS,
    PRESET_BASE_I16,
    PRESET_MAGIC_I16,
    PRESET_STEP_I16,
    SAMPLE_RATE,
    SAMPLES_PER_STEP,
    SPEED_DEFAULT,
    SPEED_MAX,
    SPEED_MIN,
    STREAM_SPEC,
    UNK_TOKEN_ID,
    VOCAB_SIZE,
)
from hyperflare_audio_recipes.recipes.kokoro_82m.tokenizer import (
    build_kokoro_tokenizer_json,
)

# Minimal 178-token vocabulary dictionary matching Kokoro-82M's single-character IPA contract.
_MINI_VOCAB: dict[str, int] = {
    ";": 1,
    ":": 2,
    ",": 3,
    ".": 4,
    "!": 5,
    "?": 6,
    "—": 9,
    " ": 16,
    "A": 24,
    "I": 25,
    "O": 31,
    "T": 36,
    "W": 39,
    "Y": 41,
    "a": 43,
    "b": 44,
    "c": 45,
    "d": 46,
    "e": 47,
    "f": 48,
    "h": 50,
    "i": 51,
    "j": 52,
    "k": 53,
    "l": 54,
    "m": 55,
    "n": 56,
    "o": 57,
    "p": 58,
    "q": 59,
    "r": 60,
    "s": 61,
    "t": 62,
    "u": 63,
    "v": 64,
    "w": 65,
    "x": 66,
    "y": 67,
    "z": 68,
    "ɑ": 69,
    "æ": 72,
    "ɔ": 76,
    "ð": 81,
    "ʤ": 82,
    "ə": 83,
    "ɚ": 85,
    "ɛ": 86,
    "ɜ": 87,
    "ɡ": 92,
    "ɪ": 102,
    "ŋ": 112,
    "θ": 119,
    "ɹ": 123,
    "ʃ": 131,
    "ʧ": 133,
    "ʊ": 135,
    "ʌ": 138,
    "ʒ": 147,
    "ˈ": 156,
    "ˌ": 157,
    "ː": 158,
}


def _cuda_available() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except (ImportError, RuntimeError):
        return False


def _cached_kokoro_snapshot() -> Path | None:
    roots: list[Path] = []
    if env_hub := os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(env_hub))
    if env_home := os.environ.get("HF_HOME"):
        roots.append(Path(env_home) / "hub")
    roots.extend(
        [
            Path("/home/jl_fs/flare-cache/hub"),
            Path.home() / ".cache" / "huggingface" / "hub",
        ]
    )
    rev = RECIPE.checkpoints[0].revision
    for root in roots:
        candidate = root / "models--hexgrad--Kokoro-82M" / "snapshots" / rev
        if (candidate / "kokoro-v1_0.pth").is_file() and (candidate / "config.json").is_file():
            return candidate
    return None


def _flare_binary() -> str | None:
    env_bin = os.environ.get("FLARE_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("flare")
    if found is not None:
        return found
    local_release = Path("/home/jl_fs/flare/flare-cli/target/release/flare")
    if local_release.is_file():
        return str(local_release)
    return None


def _write_synthetic_kokoro_snapshot(target_dir: Path) -> Path:
    """Create a miniature deterministic Kokoro-82M checkpoint with 128-aligned projections."""
    import torch

    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "voices").mkdir(parents=True, exist_ok=True)
    cfg_dict = {
        "istftnet": {
            "upsample_kernel_sizes": [20, 12],
            "upsample_rates": [10, 6],
            "gen_istft_hop_size": 5,
            "gen_istft_n_fft": 20,
            "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            "resblock_kernel_sizes": [3, 7, 11],
            "upsample_initial_channel": 512,
        },
        "dim_in": 64,
        "dropout": 0.2,
        "hidden_dim": 512,
        "max_conv_dim": 512,
        "max_dur": 50,
        "multispeaker": True,
        "n_layer": 1,
        "n_mels": 80,
        "n_token": 178,
        "style_dim": 128,
        "text_encoder_kernel_size": 5,
        "plbert": {
            "embedding_size": 128,
            "hidden_size": 256,
            "num_attention_heads": 4,
            "intermediate_size": 512,
            "max_position_embeddings": 512,
            "num_hidden_layers": 2,
            "dropout": 0.1,
        },
        "vocab": _MINI_VOCAB,
    }
    (target_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    gen = torch.Generator(device="cpu").manual_seed(12345)

    def _randn(*shape: int, scale: float = 0.02) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32) * scale

    def _bilstm_dict(prefix: str, in_dim: int, hid_dim: int) -> dict[str, torch.Tensor]:
        p = f"module.{prefix}." if prefix else "module."
        return {
            f"{p}weight_ih_l0": _randn(4 * hid_dim, in_dim),
            f"{p}weight_hh_l0": _randn(4 * hid_dim, hid_dim),
            f"{p}bias_ih_l0": _randn(4 * hid_dim),
            f"{p}bias_hh_l0": _randn(4 * hid_dim),
            f"{p}weight_ih_l0_reverse": _randn(4 * hid_dim, in_dim),
            f"{p}weight_hh_l0_reverse": _randn(4 * hid_dim, hid_dim),
            f"{p}bias_ih_l0_reverse": _randn(4 * hid_dim),
            f"{p}bias_hh_l0_reverse": _randn(4 * hid_dim),
        }

    def _wn_conv_dict(
        prefix: str,
        out_c: int,
        in_c: int,
        k: int,
        *,
        bias: bool = True,
    ) -> dict[str, torch.Tensor]:
        d = {
            f"module.{prefix}.weight_g": torch.ones((out_c, 1, 1), dtype=torch.float32) * 0.1,
            f"module.{prefix}.weight_v": _randn(out_c, in_c, k, scale=0.05),
        }
        if bias:
            d[f"module.{prefix}.bias"] = _randn(out_c, scale=0.01)
        return d

    def _adain_resblk_dict(
        prefix: str,
        dim_in: int,
        dim_out: int,
        style_dim: int,
        *,
        upsample: bool = False,
    ) -> dict[str, torch.Tensor]:
        d: dict[str, torch.Tensor] = {}
        d.update(_wn_conv_dict(f"{prefix}.conv1", dim_out, dim_in, 3))
        d.update(_wn_conv_dict(f"{prefix}.conv2", dim_out, dim_out, 3))
        d[f"module.{prefix}.norm1.fc.weight"] = _randn(2 * dim_in, style_dim)
        d[f"module.{prefix}.norm1.fc.bias"] = _randn(2 * dim_in)
        d[f"module.{prefix}.norm2.fc.weight"] = _randn(2 * dim_out, style_dim)
        d[f"module.{prefix}.norm2.fc.bias"] = _randn(2 * dim_out)
        if upsample:
            d.update(_wn_conv_dict(f"{prefix}.pool", dim_in, 1, 3))
        if dim_in != dim_out:
            d.update(_wn_conv_dict(f"{prefix}.conv1x1", dim_out, dim_in, 1, bias=False))
        return d

    def _istft_resblk_dict(prefix: str, ch: int, k: int, style_dim: int) -> dict[str, torch.Tensor]:
        d: dict[str, torch.Tensor] = {}
        for idx in range(3):
            d.update(_wn_conv_dict(f"{prefix}.convs1.{idx}", ch, ch, k))
            d.update(_wn_conv_dict(f"{prefix}.convs2.{idx}", ch, ch, k))
            d[f"module.{prefix}.adain1.{idx}.fc.weight"] = _randn(2 * ch, style_dim)
            d[f"module.{prefix}.adain1.{idx}.fc.bias"] = _randn(2 * ch)
            d[f"module.{prefix}.adain2.{idx}.fc.weight"] = _randn(2 * ch, style_dim)
            d[f"module.{prefix}.adain2.{idx}.fc.bias"] = _randn(2 * ch)
            d[f"module.{prefix}.alpha1.{idx}"] = torch.ones((1, ch, 1), dtype=torch.float32)
            d[f"module.{prefix}.alpha2.{idx}"] = torch.ones((1, ch, 1), dtype=torch.float32)
        return d

    lp = "module.encoder.albert_layer_groups.0.albert_layers.0"
    bert_sd = {
        "module.embeddings.word_embeddings.weight": _randn(178, 128),
        "module.embeddings.position_embeddings.weight": _randn(512, 128),
        "module.embeddings.token_type_embeddings.weight": _randn(2, 128),
        "module.embeddings.LayerNorm.weight": torch.ones(128),
        "module.embeddings.LayerNorm.bias": torch.zeros(128),
        "module.encoder.embedding_hidden_mapping_in.weight": _randn(256, 128),
        "module.encoder.embedding_hidden_mapping_in.bias": _randn(256),
        f"{lp}.attention.query.weight": _randn(256, 256),
        f"{lp}.attention.query.bias": _randn(256),
        f"{lp}.attention.key.weight": _randn(256, 256),
        f"{lp}.attention.key.bias": _randn(256),
        f"{lp}.attention.value.weight": _randn(256, 256),
        f"{lp}.attention.value.bias": _randn(256),
        f"{lp}.attention.dense.weight": _randn(256, 256),
        f"{lp}.attention.dense.bias": _randn(256),
        f"{lp}.attention.LayerNorm.weight": torch.ones(256),
        f"{lp}.attention.LayerNorm.bias": torch.zeros(256),
        f"{lp}.ffn.weight": _randn(512, 256),
        f"{lp}.ffn.bias": _randn(512),
        f"{lp}.ffn_output.weight": _randn(256, 512),
        f"{lp}.ffn_output.bias": _randn(256),
        f"{lp}.full_layer_layer_norm.weight": torch.ones(256),
        f"{lp}.full_layer_layer_norm.bias": torch.zeros(256),
        # Unused pooler present in real checkpoints; loader drops it intentionally.
        "module.pooler.weight": _randn(256, 256),
        "module.pooler.bias": _randn(256),
    }
    bert_enc_sd = {
        "module.weight": _randn(512, 256),
        "module.bias": _randn(512),
    }

    pred_sd: dict[str, torch.Tensor] = {}
    pred_sd.update(_bilstm_dict("text_encoder.lstms.0", 640, 256))
    pred_sd["module.text_encoder.lstms.1.fc.weight"] = _randn(1024, 128)
    pred_sd["module.text_encoder.lstms.1.fc.bias"] = _randn(1024)
    pred_sd.update(_bilstm_dict("lstm", 640, 256))
    # Bias duration logits negative so synthetic utterances predict ~2-4 frames/token.
    pred_sd["module.duration_proj.linear_layer.weight"] = _randn(50, 512)
    pred_sd["module.duration_proj.linear_layer.bias"] = torch.full((50,), -3.0, dtype=torch.float32)
    pred_sd.update(_bilstm_dict("shared", 640, 256))
    for branch in ("F0", "N"):
        pred_sd.update(_adain_resblk_dict(f"{branch}.0", 512, 512, 128, upsample=False))
        pred_sd.update(_adain_resblk_dict(f"{branch}.1", 512, 256, 128, upsample=True))
        pred_sd.update(_adain_resblk_dict(f"{branch}.2", 256, 256, 128, upsample=False))
    pred_sd["module.F0_proj.weight"] = _randn(1, 256, 1)
    pred_sd["module.F0_proj.bias"] = torch.tensor([140.0], dtype=torch.float32)
    pred_sd["module.N_proj.weight"] = _randn(1, 256, 1)
    pred_sd["module.N_proj.bias"] = torch.zeros(1, dtype=torch.float32)

    te_sd: dict[str, torch.Tensor] = {
        "module.embedding.weight": _randn(178, 512),
    }
    te_sd.update(_wn_conv_dict("cnn.0.0", 512, 512, 5))
    te_sd["module.cnn.0.1.gamma"] = torch.ones(512)
    te_sd["module.cnn.0.1.beta"] = torch.zeros(512)
    te_sd.update(_bilstm_dict("lstm", 512, 256))

    dec_sd: dict[str, torch.Tensor] = {}
    dec_sd.update(_adain_resblk_dict("encode", 514, 1024, 128, upsample=False))
    for idx in range(3):
        dec_sd.update(_adain_resblk_dict(f"decode.{idx}", 1090, 1024, 128, upsample=False))
    dec_sd.update(_adain_resblk_dict("decode.3", 1090, 512, 128, upsample=True))
    dec_sd.update(_wn_conv_dict("F0_conv", 1, 1, 3))
    dec_sd.update(_wn_conv_dict("N_conv", 1, 1, 3))
    dec_sd.update(_wn_conv_dict("asr_res.0", 64, 512, 1))

    dec_sd["module.generator.m_source.l_linear.weight"] = _randn(1, 9, scale=0.1)
    dec_sd["module.generator.m_source.l_linear.bias"] = torch.zeros(1)
    # ConvTranspose1d weight_v shape is [in_channels, out_channels, kernel_size].
    dec_sd.update(_wn_conv_dict("generator.ups.0", 512, 256, 20))
    dec_sd["module.generator.ups.0.bias"] = _randn(256, scale=0.01)
    dec_sd.update(_wn_conv_dict("generator.ups.1", 256, 128, 12))
    dec_sd["module.generator.ups.1.bias"] = _randn(128, scale=0.01)

    dec_sd["module.generator.noise_convs.0.weight"] = _randn(256, 22, 12)
    dec_sd["module.generator.noise_convs.0.bias"] = _randn(256, scale=0.01)
    dec_sd.update(_istft_resblk_dict("generator.noise_res.0", 256, 7, 128))

    dec_sd["module.generator.noise_convs.1.weight"] = _randn(128, 22, 1)
    dec_sd["module.generator.noise_convs.1.bias"] = _randn(128, scale=0.01)
    dec_sd.update(_istft_resblk_dict("generator.noise_res.1", 128, 11, 128))

    for stage, ch in ((0, 256), (1, 128)):
        for j, rk in enumerate((3, 7, 11)):
            dec_sd.update(_istft_resblk_dict(f"generator.resblocks.{stage * 3 + j}", ch, rk, 128))
    dec_sd.update(_wn_conv_dict("generator.conv_post", 22, 128, 7))

    torch.save(
        {
            "bert": bert_sd,
            "bert_encoder": bert_enc_sd,
            "predictor": pred_sd,
            "decoder": dec_sd,
            "text_encoder": te_sd,
        },
        target_dir / "kokoro-v1_0.pth",
    )

    for v_idx, name in enumerate(PRESET_VOICES):
        # Give each voice distinct style and duration modulation offsets.
        base_vec = torch.linspace(-0.5, 0.5, 256, dtype=torch.float32) + (v_idx - 20) * 0.08
        pack = base_vec.view(1, 1, 256).repeat(510, 1, 1)
        torch.save(pack, target_dir / "voices" / f"{name}.pt")

    return target_dir


def _eager_dynamic_kokoro_forward(
    model,
    dyn_input_ids,
    ref_s,
    speed: float,
    *,
    noise_override: tuple | None = None,
):
    """Reference dynamic-shape eager PyTorch Kokoro forward pass.

    Uses `pack_padded_sequence` bidirectional LSTMs, `torch.repeat_interleave`
    dynamic duration expansion, dynamic-length `F.instance_norm`, and complex
    `torch.stft` / `torch.istft` (with zeroed stochastic excitation noise) to
    verify mathematical equivalence of the static-shape CUDA-graph modules.
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    device = dyn_input_ids.device
    seq_len = dyn_input_ids.shape[1]
    lengths_cpu = torch.tensor([seq_len], dtype=torch.int64, device="cpu")

    def _run_packed_bilstm(static_bilstm, x_3d, lengths_1d_cpu):
        in_dim = static_bilstm.fwd_lstm.input_size
        hid_dim = static_bilstm.fwd_lstm.hidden_size
        bi = nn.LSTM(in_dim, hid_dim, 1, batch_first=True, bidirectional=True).to(
            device=device, dtype=torch.float32
        )
        bi.weight_ih_l0.data.copy_(static_bilstm.fwd_lstm.weight_ih_l0.float())
        bi.weight_hh_l0.data.copy_(static_bilstm.fwd_lstm.weight_hh_l0.float())
        bi.bias_ih_l0.data.copy_(static_bilstm.fwd_lstm.bias_ih_l0.float())
        bi.bias_hh_l0.data.copy_(static_bilstm.fwd_lstm.bias_hh_l0.float())
        bi.weight_ih_l0_reverse.data.copy_(static_bilstm.rev_lstm.weight_ih_l0.float())
        bi.weight_hh_l0_reverse.data.copy_(static_bilstm.rev_lstm.weight_hh_l0.float())
        bi.bias_ih_l0_reverse.data.copy_(static_bilstm.rev_lstm.bias_ih_l0.float())
        bi.bias_hh_l0_reverse.data.copy_(static_bilstm.rev_lstm.bias_hh_l0.float())
        packed = nn.utils.rnn.pack_padded_sequence(x_3d, lengths_1d_cpu, batch_first=True, enforce_sorted=False)
        out_p, _ = bi(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True)
        return out

    def _dyn_adain(mod, x, s):
        normed = F.instance_norm(x, eps=mod.eps)
        h = F.linear(s, mod.fc.weight.float(), mod.fc.bias.float()).unsqueeze(-1)
        gamma, beta = torch.chunk(h, 2, dim=1)
        return (1.0 + gamma) * normed + beta

    def _dyn_resblk(blk, x, s):
        sc = F.interpolate(x, scale_factor=2, mode="nearest") if blk.upsample else x
        if blk.conv1x1 is not None:
            sc = F.conv1d(sc, blk.conv1x1.weight.float())
        h = F.leaky_relu(_dyn_adain(blk.norm1, x, s), negative_slope=0.2)
        if blk.upsample:
            h = F.conv_transpose1d(
                h,
                blk.pool.weight.float(),
                blk.pool.bias.float(),
                stride=2,
                padding=1,
                output_padding=1,
                groups=h.shape[1],
            )
        h = F.conv1d(h, blk.conv1.weight.float(), blk.conv1.bias.float(), padding=1)
        h = F.leaky_relu(_dyn_adain(blk.norm2, h, s), negative_slope=0.2)
        h = F.conv1d(h, blk.conv2.weight.float(), blk.conv2.bias.float(), padding=1)
        return (h + sc) * math.sqrt(0.5)

    def _dyn_istft_resblk(rb, x, s):
        for c1, c2, n1, n2, a1, a2 in zip(
            rb.convs1, rb.convs2, rb.adain1, rb.adain2, rb.alpha1, rb.alpha2, strict=True
        ):
            xt = _dyn_adain(n1, x, s)
            af1 = a1.float()
            xt = xt + (torch.sin(af1 * xt) ** 2) / af1
            xt = F.conv1d(xt, c1.weight.float(), c1.bias.float(), padding=c1.padding[0], dilation=c1.dilation[0])
            xt = _dyn_adain(n2, xt, s)
            af2 = a2.float()
            xt = xt + (torch.sin(af2 * xt) ** 2) / af2
            xt = F.conv1d(xt, c2.weight.float(), c2.bias.float(), padding=c2.padding[0], dilation=c2.dilation[0])
            x = x + xt
        return x

    # 1. ALBERT encoder on dynamic [1, L]
    pos_ids = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(0)
    b = model.bert
    emb = (
        F.embedding(dyn_input_ids, b.word_embeddings.weight.float())
        + F.embedding(pos_ids, b.position_embeddings.weight.float())
        + F.embedding(torch.zeros_like(dyn_input_ids), b.token_type_embeddings.weight.float())
    )
    emb = F.layer_norm(emb, (b.cfg.embedding_size,), b.emb_layer_norm.weight.float(), b.emb_layer_norm.bias.float(), b.cfg.layer_norm_eps)
    hidden = F.linear(emb, b.embedding_hidden_mapping_in.weight.float(), b.embedding_hidden_mapping_in.bias.float())
    n_heads = b.cfg.num_attention_heads
    for _ in range(b.cfg.num_hidden_layers):
        q = F.linear(hidden, b.q_proj.weight.float(), b.q_proj.bias.float()).view(1, seq_len, n_heads, b.head_dim).transpose(1, 2)
        k = F.linear(hidden, b.k_proj.weight.float(), b.k_proj.bias.float()).view(1, seq_len, n_heads, b.head_dim).transpose(1, 2)
        v = F.linear(hidden, b.v_proj.weight.float(), b.v_proj.bias.float()).view(1, seq_len, n_heads, b.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, seq_len, b.cfg.hidden_size)
        attn = F.layer_norm(
            hidden + F.linear(attn, b.o_proj.weight.float(), b.o_proj.bias.float()),
            (b.cfg.hidden_size,),
            b.attn_layer_norm.weight.float(),
            b.attn_layer_norm.bias.float(),
            b.cfg.layer_norm_eps,
        )
        ffn_mid = F.gelu(F.linear(attn, b.ffn.weight.float(), b.ffn.bias.float()), approximate="tanh")
        hidden = F.layer_norm(
            attn + F.linear(ffn_mid, b.ffn_output.weight.float(), b.ffn_output.bias.float()),
            (b.cfg.hidden_size,),
            b.full_layer_norm.weight.float(),
            b.full_layer_norm.bias.float(),
            b.cfg.layer_norm_eps,
        )

    d_en = F.linear(hidden, model.bert_encoder.weight.float(), model.bert_encoder.bias.float()).transpose(1, 2)
    s_dec = ref_s[:, :128].float()
    s_pro = ref_s[:, 128:].float()

    # 2. Prosody duration + dynamic repeat_interleave alignment
    s_exp = s_pro.unsqueeze(-1).expand(1, 128, seq_len)
    x = torch.cat([d_en, s_exp], dim=1)
    for blstm, anorm in zip(model.predictor.dur_lstms, model.predictor.dur_norms, strict=True):
        h = _run_packed_bilstm(blstm, x.transpose(1, 2), lengths_cpu).transpose(1, 2)
        gh = F.linear(s_pro, anorm.fc.weight.float(), anorm.fc.bias.float()).unsqueeze(-1)
        gamma, beta = torch.chunk(gh, 2, dim=1)
        h = (1.0 + gamma) * F.layer_norm(h.transpose(1, 2), (anorm.channels,), eps=anorm.eps).transpose(1, 2) + beta
        x = torch.cat([h, s_exp], dim=1)
    d = x.transpose(1, 2)
    dur_h = _run_packed_bilstm(model.predictor.lstm, d, lengths_cpu)
    dur_logits = F.linear(dur_h, model.predictor.duration_proj.weight.float(), model.predictor.duration_proj.bias.float())
    pred_dur = torch.round(torch.sigmoid(dur_logits).sum(dim=-1) / speed).clamp(min=1).long().squeeze(0)

    indices = torch.repeat_interleave(torch.arange(seq_len, device=device), pred_dur)
    mel_len = int(indices.numel())
    pred_aln_trg = torch.zeros((1, seq_len, mel_len), device=device, dtype=torch.float32)
    pred_aln_trg[0, indices, torch.arange(mel_len, device=device)] = 1.0

    en = d.transpose(1, 2) @ pred_aln_trg
    mel_lengths_cpu = torch.tensor([mel_len], dtype=torch.int64, device="cpu")
    shared_x = _run_packed_bilstm(model.predictor.shared, en.transpose(1, 2), mel_lengths_cpu).transpose(1, 2)
    f0 = shared_x
    for blk in model.predictor.f0_blocks:
        f0 = _dyn_resblk(blk, f0, s_pro)
    f0_curve = F.conv1d(f0, model.predictor.f0_proj.weight.float(), model.predictor.f0_proj.bias.float()).squeeze(1)

    n_feat = shared_x
    for blk in model.predictor.n_blocks:
        n_feat = _dyn_resblk(blk, n_feat, s_pro)
    n_curve = F.conv1d(n_feat, model.predictor.n_proj.weight.float(), model.predictor.n_proj.bias.float()).squeeze(1)

    # 3. TextEncoder + dynamic alignment
    te = F.embedding(dyn_input_ids, model.text_encoder.embedding.weight.float()).transpose(1, 2)
    for conv, norm in zip(model.text_encoder.convs, model.text_encoder.norms, strict=True):
        te = F.conv1d(te, conv.weight.float(), conv.bias.float(), padding=conv.padding[0])
        te = F.layer_norm(te.transpose(1, 2), (norm.channels,), norm.gamma.float(), norm.beta.float(), norm.eps).transpose(1, 2)
        te = F.leaky_relu(te, negative_slope=0.2)
    t_en = _run_packed_bilstm(model.text_encoder.lstm, te.transpose(1, 2), lengths_cpu).transpose(1, 2)
    asr = t_en @ pred_aln_trg

    # 4. Decoder + complex torch.stft / torch.istft ISTFTNet
    dec = model.decoder
    f0_ds = F.conv1d(f0_curve.unsqueeze(1), dec.f0_conv.weight.float(), dec.f0_conv.bias.float(), stride=2, padding=1)
    n_ds = F.conv1d(n_curve.unsqueeze(1), dec.n_conv.weight.float(), dec.n_conv.bias.float(), stride=2, padding=1)
    dx = _dyn_resblk(dec.encode, torch.cat([asr, f0_ds, n_ds], dim=1), s_dec)
    asr_r = F.conv1d(asr, dec.asr_res.weight.float(), dec.asr_res.bias.float())
    res = True
    for blk in dec.decode:
        if res:
            dx = torch.cat([dx, asr_r, f0_ds, n_ds], dim=1)
        dx = _dyn_resblk(blk, dx, s_dec)
        if blk.upsample:
            res = False

    gen = dec.generator
    f0_up = F.interpolate(f0_curve.unsqueeze(1), scale_factor=float(gen.total_f0_upsample), mode="nearest").transpose(1, 2)
    fn = f0_up * torch.arange(1, 10, device=device, dtype=torch.float32).view(1, 1, 9)
    rad = torch.remainder(fn / float(SAMPLE_RATE), 1.0)
    if noise_override is not None:
        rand_ini, gauss_full = noise_override
        rad[:, 0, :] = rad[:, 0, :] + rand_ini
        gauss_slice = gauss_full[:, : f0_up.shape[1], :]
    else:
        gauss_slice = torch.zeros_like(fn)
    rad_down = F.interpolate(rad.transpose(1, 2), scale_factor=1.0 / float(gen.total_f0_upsample), mode="linear").transpose(1, 2)
    phase = F.interpolate(
        (torch.cumsum(rad_down, dim=1) * (2.0 * math.pi)).transpose(1, 2) * float(gen.total_f0_upsample),
        scale_factor=float(gen.total_f0_upsample),
        mode="linear",
    ).transpose(1, 2)
    uv = (f0_up > 10.0).float()
    noise_amp = uv * 0.003 + (1.0 - uv) * (0.1 / 3.0)
    sine_waves = torch.sin(phase) * 0.1 * uv + noise_amp * gauss_slice
    har_source = torch.tanh(
        F.linear(sine_waves, gen.m_source.l_linear.weight.float(), gen.m_source.l_linear.bias.float())
    ).transpose(1, 2).squeeze(1)

    n_fft = gen.post_n_fft
    hop = model.cfg.istftnet.gen_istft_hop_size
    win = torch.hann_window(n_fft, periodic=True, device=device, dtype=torch.float32)
    stft_c = torch.stft(har_source, n_fft, hop, n_fft, window=win, return_complex=True)
    har = torch.cat([torch.abs(stft_c), torch.angle(stft_c)], dim=1)

    gx = dx
    for i in range(gen.num_upsamples):
        gx = F.leaky_relu(gx, negative_slope=0.1)
        nc = gen.noise_convs[i]
        x_src = F.conv1d(har, nc.weight.float(), nc.bias.float(), stride=nc.stride[0], padding=nc.padding[0])
        x_src = _dyn_istft_resblk(gen.noise_res[i], x_src, s_dec)
        up = gen.ups[i]
        gx = F.conv_transpose1d(gx, up.weight.float(), up.bias.float(), stride=up.stride[0], padding=up.padding[0])
        if i == gen.num_upsamples - 1:
            gx = F.pad(gx, (1, 0), mode="reflect")
        gx = gx + x_src
        xs = _dyn_istft_resblk(gen.resblocks[i * gen.num_kernels], gx, s_dec)
        for j in range(1, gen.num_kernels):
            xs = xs + _dyn_istft_resblk(gen.resblocks[i * gen.num_kernels + j], gx, s_dec)
        gx = xs / float(gen.num_kernels)

    gx = F.leaky_relu(gx, negative_slope=0.01)
    gx = F.conv1d(gx, gen.conv_post.weight.float(), gen.conv_post.bias.float(), padding=3)
    spec = torch.exp(gx[:, : n_fft // 2 + 1, :])
    ph = torch.sin(gx[:, n_fft // 2 + 1 :, :])
    wav = torch.istft(spec * torch.exp(ph * 1j), n_fft, hop, n_fft, window=win).squeeze(0)
    return wav, pred_dur


def test_kokoro_82m_registered_and_offline_importable():
    check_code = (
        "import sys\n"
        "from hyperflare_audio_recipes.recipes import recipes\n"
        "from hyperflare_audio_recipes.recipes.kokoro_82m import (\n"
        "    PRESET_VOICES, RECIPE, KokoroParameters, phonemize_text, preset_voice_wav_bytes,\n"
        ")\n"
        "for mod in ('torch', 'b12x', 'triton', 'transformers'):\n"
        "    assert mod not in sys.modules, f'offline import loaded {mod}'\n"
        "assert recipes()['kokoro-82m'] is RECIPE\n"
        "assert len(PRESET_VOICES) == 54\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([sys.executable, "-c", check_code], check=True, env=env)

    reg = recipes()
    assert "kokoro-82m" in reg
    assert reg["kokoro-82m"] is RECIPE
    assert RECIPE.name == "kokoro_82m"
    assert RECIPE.served_model_name == "Kokoro-82M"
    assert RECIPE.context == MAX_CONTEXT_TOKENS
    assert RECIPE.page_tokens == PAGE_TOKENS
    assert STREAM_SPEC.sample_rate == SAMPLE_RATE == 24_000
    assert STREAM_SPEC.channels == 1
    assert STREAM_SPEC.samples_per_step == SAMPLES_PER_STEP == 2_400
    assert PREFILL_CHUNK_TOKENS == 512
    assert MAX_MEL_FRAMES == 2_400
    assert MAX_WAVEFORM_SAMPLES == 1_440_000
    assert MAX_TOTAL_WAVEFORM_SAMPLES == 2_880_000
    assert MAX_CONTEXT_TOKENS == 2_560
    assert MAX_CONTEXT_TOKENS % PAGE_TOKENS == 0
    assert RECIPE.ranks[1].state_row_bytes == 12 * 1024 * 1024
    assert RECIPE.ranks[1].graph_bytes == 768 * 1024 * 1024
    assert DEFAULT_VOICE == "af_heart"
    assert PRESET_VOICES[DEFAULT_VOICE_INDEX] == "af_heart"
    assert DEFAULT_LANGUAGE == "en-us"
    assert len(LANGUAGES) == 9


def test_kokoro_parameters_and_quantization_validation():
    default_params = KokoroParameters()
    assert default_params.quantization == "bf16"
    assert default_params.max_concurrency == 8
    assert default_params.max_concurrency_limit == 32
    mxfp8_params = KokoroParameters(quantization="mxfp8", max_concurrency=16)
    assert mxfp8_params.quantization == "mxfp8"
    assert mxfp8_params.max_concurrency == 16

    ckpt = RECIPE.checkpoints[0]
    bf16_bytes = RECIPE.weights_bytes(ckpt, 1, default_params)
    mxfp8_bytes = RECIPE.weights_bytes(ckpt, 1, mxfp8_params)
    assert bf16_bytes == ckpt.device_bytes
    assert mxfp8_bytes == ckpt.online_quantized_device_bytes["mxfp8"]
    assert mxfp8_bytes < bf16_bytes

    with pytest.raises(ValueError, match="unsupported Kokoro quantization"):
        KokoroParameters(quantization="fp4")
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        KokoroParameters(max_concurrency=0)
    with pytest.raises(ValueError, match="max_concurrency must lie in"):
        KokoroParameters(max_concurrency=64)


def test_kokoro_preset_voice_wav_markers_roundtrip():
    required_voices = {
        "af_heart",
        "af_alloy",
        "af_aoede",
        "af_bella",
        "af_jessica",
        "af_kore",
        "af_nicole",
        "af_nova",
        "af_river",
        "af_sarah",
        "af_sky",
        "am_adam",
        "am_echo",
        "am_eric",
        "am_fenrir",
        "am_liam",
        "am_michael",
        "am_onyx",
        "am_puck",
        "bf_alice",
        "bf_emma",
        "bf_isabella",
        "bf_lily",
        "bm_daniel",
        "bm_fable",
        "bm_george",
        "bm_lewis",
    }
    assert required_voices.issubset(set(PRESET_VOICES))

    for expected_idx, name in enumerate(PRESET_VOICES):
        assert resolve_preset_voice_index(name) == expected_idx
        wav_bytes = preset_voice_wav_bytes(name)
        assert wav_bytes[:4] == b"RIFF"
        assert wav_bytes[8:12] == b"WAVE"
        samples = struct.unpack("<16h", wav_bytes[44 : 44 + 32])
        assert samples[:7] == PRESET_MAGIC_I16
        assert samples[:8] == preset_signature_i16(expected_idx)
        # Simulate Helios float32 conversion (`s16 / 32768.0` -> `round(f32 * 32768.0)`).
        roundtrip_s7 = round((samples[7] / 32768.0) * 32768.0)
        decoded_idx = (-roundtrip_s7 - PRESET_BASE_I16 + (PRESET_STEP_I16 // 2)) // PRESET_STEP_I16
        assert decoded_idx == expected_idx

    with pytest.raises(ValueError, match="unknown Kokoro-82M preset voice"):
        resolve_preset_voice_index("nonexistent_voice")
    with pytest.raises(ValueError, match="at least 16 samples"):
        preset_voice_wav_bytes("af_heart", num_samples=8)


def test_kokoro_tokenizer_1to1_ipa_and_ascii_g2p_fallback():
    from tokenizers import Tokenizer

    snap = _cached_kokoro_snapshot()
    if snap is not None:
        cfg_input: dict | Path = snap
        vocab = dict(KokoroConfig.from_checkpoint(snap).vocab)
    else:
        cfg_input = {"n_token": VOCAB_SIZE, "vocab": _MINI_VOCAB}
        vocab = dict(_MINI_VOCAB)

    tok_json = build_kokoro_tokenizer_json(cfg_input)
    tok = Tokenizer.from_str(tok_json)
    assert tok.get_vocab_size() == VOCAB_SIZE == 178

    # 1. Exact 1-to-1 character tokenization across every symbol in `vocab`.
    ordered = sorted(vocab.items(), key=lambda kv: kv[1])
    full_ipa_str = "".join(ch for ch, _ in ordered)
    expected_ids = [idx for _, idx in ordered]
    assert tok.encode(full_ipa_str, add_special_tokens=True).ids == expected_ids

    # 2. Realistic IPA utterance with uppercase diphthong symbols A/I/O/T/W/Y and stress marks.
    ipa_utterance = "kˈOkəɹO ɪz ən ˈOpən wˈAt nˈʊɹəl spˈiʧ mˈɑdəl!"
    assert is_phoneme_string(ipa_utterance)
    assert phonemize_text(ipa_utterance) == ipa_utterance
    assert tok.encode(ipa_utterance, add_special_tokens=True).ids == [vocab[c] for c in ipa_utterance]

    # 3. Markdown `[Kokoro](/kˈOkəɹO/)` override + English G2P fallback.
    g2p_out = phonemize_text("[Kokoro](/kˈOkəɹO/) is an open weight model!")
    assert g2p_out.startswith("kˈOkəɹO ")
    g2p_ids = tok.encode(g2p_out, add_special_tokens=True).ids
    assert len(g2p_ids) > 10
    assert all(0 < tid < VOCAB_SIZE and tid not in (UNK_TOKEN_ID, EOS_TOKEN_ID) for tid in g2p_ids)

    # 4. Raw unphonemized ASCII text with uppercase letters, 'g', digits, hyphens, and emoji never fails.
    raw_ascii = "Good morning - testing 82M 😊"
    raw_ids = tok.encode(raw_ascii, add_special_tokens=True).ids
    valid_after_filter = [tid for tid in raw_ids if tid not in (PAD_TOKEN_ID, UNK_TOKEN_ID, EOS_TOKEN_ID)]
    assert len(valid_after_filter) >= 15
    assert vocab["ɡ"] in valid_after_filter


def test_kokoro_multi_chunk_prefill_folding_and_memory_planning_cpu(tmp_path: Path):
    import torch
    from ignition import planning

    from hyperflare_audio_recipes.recipes.kokoro_82m.bootstrap import (
        PreparationConfig,
        fold_prefill_phoneme_chunk,
    )
    from hyperflare_audio_recipes.recipes.kokoro_82m.model import PreparedKokoroModel

    # 1. Verify 32 GiB MXFP8 and 96 GiB BF16 memory plans fit cleanly at default and maximum concurrency.
    ckpt = RECIPE.checkpoints[0]
    sm120_32gb = (planning.Gpu(0, "NVIDIA RTX 5090", "GPU-0000", 32 << 30, 31 << 30, (12, 0)),)
    sm120_96gb = (planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0001", 96 << 30, 95 << 30, (12, 0)),)

    mxfp8_plan_8 = planning.fit(
        RECIPE,
        ckpt,
        sm120_32gb,
        parameters=KokoroParameters(quantization="mxfp8", max_concurrency=8),
    )
    mxfp8_plan_32 = planning.fit(
        RECIPE,
        ckpt,
        sm120_32gb,
        parameters=KokoroParameters(quantization="mxfp8", max_concurrency=32),
    )
    bf16_plan_8 = planning.fit(
        RECIPE,
        ckpt,
        sm120_96gb,
        parameters=KokoroParameters(quantization="bf16", max_concurrency=8),
    )
    bf16_plan_32 = planning.fit(
        RECIPE,
        ckpt,
        sm120_96gb,
        parameters=KokoroParameters(quantization="bf16", max_concurrency=32),
    )
    assert mxfp8_plan_8.fits is True
    assert mxfp8_plan_32.fits is True
    assert bf16_plan_8.fits is True
    assert bf16_plan_32.fits is True
    assert mxfp8_plan_8.declared_context == MAX_CONTEXT_TOKENS == 2_560
    assert bf16_plan_8.declared_context == MAX_CONTEXT_TOKENS == 2_560
    assert PreparationConfig().resolved_total_waveform_samples() == MAX_TOTAL_WAVEFORM_SAMPLES == 2_880_000

    # 2. Verify multi-chunk (> 510 phoneme) accumulation, overflow synthesis, and terminal concatenation on CPU.
    synth_dir = _write_synthetic_kokoro_snapshot(tmp_path / "synthetic_kokoro_cpu")
    cfg = KokoroConfig.from_checkpoint(synth_dir)
    max_mel_per_pass = 64
    max_total_samples = 3 * max_mel_per_pass * 600
    cpu_model = PreparedKokoroModel(cfg, num_voices=len(PRESET_VOICES), max_mel_frames=max_mel_per_pass)
    cpu_model.load_checkpoint(synth_dir, PRESET_VOICES)
    cpu_model.eval()

    phrase = [cfg.vocab[c] for c in "kˈOkəɹO spˈiʧ! "]
    chunk0_valid = (phrase * 25)[:340]  # 340 IPA tokens
    chunk1_valid = (phrase * 25)[:320]  # 320 IPA tokens (340 + 320 = 660 > 510 -> flushes chunk0)
    chunk2_valid = (phrase * 20)[:230]  # 230 IPA tokens (320 + 230 = 550 > 510 -> flushes chunk1 + synthesizes chunk2)
    assert len(chunk0_valid) + len(chunk1_valid) > MAX_PHONEME_TOKENS
    assert len(chunk1_valid) + len(chunk2_valid) > MAX_PHONEME_TOKENS

    record_slots = 4
    accum_phonemes = torch.zeros((record_slots, MAX_PHONEME_TOKENS), dtype=torch.int64)
    accum_len = torch.zeros(record_slots, dtype=torch.int64)
    waveform_cache = torch.zeros((record_slots, max_total_samples), dtype=torch.float32)
    total_audio_samples = torch.zeros(record_slots, dtype=torch.int64)
    chunk_cursor = torch.zeros(record_slots, dtype=torch.int64)

    # Seed non-participating slot 1 with sentinels to verify strict slot isolation.
    accum_phonemes[1].fill_(43)
    accum_len[1] = 17
    waveform_cache[1].fill_(0.25)
    total_audio_samples[1] = 4_800
    chunk_cursor[1] = 2

    slot = torch.tensor([2], dtype=torch.int64)
    voice_idx = torch.tensor([DEFAULT_VOICE_INDEX], dtype=torch.int64)
    speed_row = torch.tensor([1.0], dtype=torch.float32)
    seed_i64 = torch.tensor([901], dtype=torch.int64)

    def _pack_chunk(valid_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        buf = torch.zeros(PREFILL_CHUNK_TOKENS, dtype=torch.int32)
        with_filtered = [UNK_TOKEN_ID, *valid_ids, PAD_TOKEN_ID, EOS_TOKEN_ID]
        buf[: len(with_filtered)] = torch.tensor(with_filtered, dtype=torch.int32)
        return buf, torch.tensor([len(with_filtered)], dtype=torch.int32)

    with torch.backends.mkldnn.flags(enabled=False), torch.no_grad():
        # Chunk 0 (non-terminal, 340 <= 510): stages 340 tokens without synthesizing audio yet.
        tok0, qlen0 = _pack_chunk(chunk0_valid)
        _, tot0 = fold_prefill_phoneme_chunk(
            slot=slot,
            active=torch.tensor([True]),
            do_sample=torch.tensor([False]),
            token_ids=tok0,
            query_length=qlen0,
            voice_idx=voice_idx,
            speed_row=speed_row,
            seed_i64=seed_i64,
            accum_phonemes=accum_phonemes,
            accum_len=accum_len,
            waveform_cache=waveform_cache,
            total_audio_samples=total_audio_samples,
            chunk_cursor=chunk_cursor,
            synthesize_fn=cpu_model.synthesize,
        )
        assert int(tot0.item()) == 0
        assert int(total_audio_samples[2].item()) == 0
        assert int(accum_len[2].item()) == len(chunk0_valid) == 340
        assert accum_phonemes[2, :340].tolist() == chunk0_valid
        assert int(chunk_cursor[2].item()) == 0

        # Inactive replay on slot 2 must perform zero state mutation.
        _, _ = fold_prefill_phoneme_chunk(
            slot=slot,
            active=torch.tensor([False]),
            do_sample=torch.tensor([False]),
            token_ids=tok0,
            query_length=qlen0,
            voice_idx=voice_idx,
            speed_row=speed_row,
            seed_i64=seed_i64,
            accum_phonemes=accum_phonemes,
            accum_len=accum_len,
            waveform_cache=waveform_cache,
            total_audio_samples=total_audio_samples,
            chunk_cursor=chunk_cursor,
            synthesize_fn=cpu_model.synthesize,
        )
        assert int(accum_len[2].item()) == 340
        assert int(total_audio_samples[2].item()) == 0

        # Chunk 1 (non-terminal, 340 + 320 = 660 > 510): flushes chunk 0 into waveform_cache and stages chunk 1.
        tok1, qlen1 = _pack_chunk(chunk1_valid)
        _, tot1 = fold_prefill_phoneme_chunk(
            slot=slot,
            active=torch.tensor([True]),
            do_sample=torch.tensor([False]),
            token_ids=tok1,
            query_length=qlen1,
            voice_idx=voice_idx,
            speed_row=speed_row,
            seed_i64=seed_i64,
            accum_phonemes=accum_phonemes,
            accum_len=accum_len,
            waveform_cache=waveform_cache,
            total_audio_samples=total_audio_samples,
            chunk_cursor=chunk_cursor,
            synthesize_fn=cpu_model.synthesize,
        )
        n_seg0 = int(tot1.item())
        assert n_seg0 > 0
        assert int(total_audio_samples[2].item()) == n_seg0
        assert int(accum_len[2].item()) == len(chunk1_valid) == 320
        assert accum_phonemes[2, :320].tolist() == chunk1_valid
        assert int(chunk_cursor[2].item()) == 0

        # Chunk 2 (terminal, 320 + 230 = 550 > 510): flushes chunk 1, synthesizes chunk 2, sets cursor=1, emits chunk 0.
        tok2, qlen2 = _pack_chunk(chunk2_valid)
        head_wav, tot2 = fold_prefill_phoneme_chunk(
            slot=slot,
            active=torch.tensor([True]),
            do_sample=torch.tensor([True]),
            token_ids=tok2,
            query_length=qlen2,
            voice_idx=voice_idx,
            speed_row=speed_row,
            seed_i64=seed_i64,
            accum_phonemes=accum_phonemes,
            accum_len=accum_len,
            waveform_cache=waveform_cache,
            total_audio_samples=total_audio_samples,
            chunk_cursor=chunk_cursor,
            synthesize_fn=cpu_model.synthesize,
        )
        n_all = int(tot2.item())
        assert n_all > n_seg0
        assert int(total_audio_samples[2].item()) == n_all
        assert int(accum_len[2].item()) == 0
        assert int(accum_phonemes[2].abs().max().item()) == 0
        assert int(chunk_cursor[2].item()) == 1
        assert torch.equal(head_wav[0], waveform_cache[2, :SAMPLES_PER_STEP])

        # Reference concatenation across the three <= 510-phoneme segments must match bit-for-bit.
        expected_segments = []
        offset_cursor = 0
        for seg_ids in (chunk0_valid, chunk1_valid, chunk2_valid):
            p_ids = torch.zeros((1, 512), dtype=torch.int64)
            p_ids[0, 1 : 1 + len(seg_ids)] = torch.tensor(seg_ids, dtype=torch.int64)
            w_ref, n_ref, _ = cpu_model.synthesize(
                p_ids,
                torch.tensor([len(seg_ids) + 2], dtype=torch.int64),
                voice_idx,
                speed_row,
                seed_i64 ^ offset_cursor,
            )
            seg_n = int(n_ref.item())
            expected_segments.append(w_ref[0, :seg_n])
            offset_cursor += seg_n

        expected_full = torch.cat(expected_segments, dim=0)
        assert n_all == expected_full.numel()
        assert torch.equal(waveform_cache[2, :n_all], expected_full)

        # Non-participating slot 1 must remain completely untouched.
        assert int(accum_len[1].item()) == 17
        assert torch.all(accum_phonemes[1] == 43)
        assert torch.all(waveform_cache[1] == 0.25)
        assert int(total_audio_samples[1].item()) == 4_800
        assert int(chunk_cursor[1].item()) == 2


@pytest.mark.skipif(not _cuda_available(), reason="CUDA device required")
def test_kokoro_cuda_zero_sync_eager_parity_voices_speed_and_export(tmp_path: Path):
    import torch
    import torch.nn.functional as F
    from ignition.components.sampling import RequestAdmission
    from ignition.preparation.rebuild_manifest import (
        declared_views,
        rebuild_weights_metadata,
    )

    from hyperflare_audio_recipes.recipes.kokoro_82m.bootstrap import (
        PreparationConfig,
        prepare,
    )
    from hyperflare_audio_recipes.recipes.kokoro_82m.model import (
        PreparedKokoroModel,
        _stateless_normal_and_phase,
    )

    synth_dir = _write_synthetic_kokoro_snapshot(tmp_path / "synthetic_kokoro")
    cfg = KokoroConfig.from_checkpoint(synth_dir)
    device = torch.device("cuda:0")

    # 1. Numerical parity against eager dynamic-shape PyTorch Kokoro forward + zero-sync CUDAGraph capture.
    fp32_model = PreparedKokoroModel(cfg, num_voices=len(PRESET_VOICES), max_mel_frames=96)
    fp32_model.load_checkpoint(synth_dir, PRESET_VOICES)
    fp32_model = fp32_model.to(device=device, dtype=torch.float32).eval()

    ipa_sample = "kˈOkəɹO spˈiʧ!"
    tok_list = [cfg.vocab[c] for c in ipa_sample]
    dyn_ids = torch.tensor([[0, *tok_list, 0]], device=device, dtype=torch.int64)
    padded_ids = torch.zeros((1, 512), device=device, dtype=torch.int64)
    padded_ids[0, : dyn_ids.shape[1]] = dyn_ids[0]
    valid_len = torch.tensor([dyn_ids.shape[1]], device=device, dtype=torch.int64)
    v_idx = torch.tensor([DEFAULT_VOICE_INDEX], device=device, dtype=torch.int64)
    speed_1 = torch.tensor([1.0], device=device, dtype=torch.float32)
    seed_bits = torch.tensor([77], device=device, dtype=torch.int64)
    shared_noise = _stateless_normal_and_phase(seed_bits, 96 * 600, 9, device)

    ref_pack = torch.load(synth_dir / "voices" / "af_heart.pt", map_location=device, weights_only=True)
    ref_s = ref_pack[len(ipa_sample) - 1]
    with torch.backends.cudnn.flags(enabled=False), torch.no_grad():
        eager_wav, eager_dur = _eager_dynamic_kokoro_forward(
            fp32_model, dyn_ids, ref_s, speed=1.0, noise_override=shared_noise
        )
        static_wav, static_samples, static_dur = fp32_model.synthesize(
            padded_ids,
            valid_len,
            v_idx,
            speed_1,
            seed_bits,
            noise_override=shared_noise,
        )

    n_valid = int(static_samples.item())
    assert torch.equal(eager_dur, static_dur[0, : dyn_ids.shape[1]])
    assert n_valid == eager_wav.numel()
    cos_sim = F.cosine_similarity(eager_wav.float(), static_wav[0, :n_valid].float(), dim=0).item()
    assert cos_sim > 0.998, f"expected >0.998 cosine parity vs dynamic eager forward, got {cos_sim}"

    # Verify zero host-device synchronization during raw CUDAGraph capture & replay.
    capture_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(capture_stream), torch.backends.cudnn.flags(enabled=False), torch.no_grad():
        _ = fp32_model.synthesize(padded_ids, valid_len, v_idx, speed_1, seed_bits)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.cuda.graph(graph, stream=capture_stream), torch.backends.cudnn.flags(enabled=False), torch.no_grad():
            g_wav, g_samples, _ = fp32_model.synthesize(padded_ids, valid_len, v_idx, speed_1, seed_bits)
        graph.replay()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    torch.cuda.synchronize(device)
    w_replay_1 = g_wav[0, : int(g_samples.item())].clone()
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(w_replay_1, g_wav[0, : int(g_samples.item())])
    del fp32_model, graph

    # 2. Full captured 7-graph pipeline (`bf16` and `mxfp8`): streaming chunks, preset voice switching,
    # runtime `speed` scaling, inactive-row isolation, and `declared_views` completeness.
    for quant in ("bf16", "mxfp8"):
        prepared = prepare(
            synth_dir,
            PreparationConfig(
                parameters=KokoroParameters(quantization=quant),
                max_mel_frames=96,
                retain_graphs=True,
            ),
        )
        dviews = list(declared_views(prepared.rebuild_weights))
        catalog = rebuild_weights_metadata(prepared.rebuild_weights)
        assert catalog["unavailable"] == [], catalog["unavailable"]
        assert sum(t["extent"] for t in catalog["tensors"]) == prepared.memory_report["weights_bytes"]
        assert any("voice_table" in name for name, *_ in dviews)
        if quant == "mxfp8":
            assert any(name.endswith(".values") for name, *_ in dviews)
            assert any(name.endswith(".scale_mma") for name, *_ in dviews)

        bufs = prepared.buffers
        graphs = prepared.graphs

        def _encode_preset_voice(
            voice_name: str,
            slot: int = 0,
            *,
            b: dict = bufs,
            g: dict = graphs,
        ) -> None:
            wav_b = preset_voice_wav_bytes(voice_name)
            pcm_i16 = struct.unpack("<16h", wav_b[44 : 44 + 32])
            pcm_f32 = torch.tensor(pcm_i16, device=device, dtype=torch.float32) / 32768.0
            b["audio_tensor"].zero_()
            b["audio_tensor"][0, 0, :16].copy_(pcm_f32)
            b["audio_length"].fill_(16)
            b["audio_feature_slot"].fill_(slot)
            b["audio_slot"].fill_(0)
            b["audio_generation"].fill_(1)
            b["frame_index"].fill_(0)
            b["submission_sequence"].fill_(1)
            g["audio_encode"].replay()

        def _run_utterance(
            prompt_ids: list[int],
            *,
            voice_slot: int,
            speed_val: float,
            generation: int,
            b: dict = bufs,
            g: dict = graphs,
        ) -> torch.Tensor:
            adm = RequestAdmission(
                generation=generation,
                seed=1234,
                max_new_tokens=256,
                temperature=1.0,
                top_k=1,
                top_p=1.0,
                eos_token_ids=(EOS_TOKEN_ID,),
            )
            b["row_slot_ids"].fill_(0)
            b["row_generations"].fill_(generation)
            b["live_rows"].fill_(1)
            b["admission_count"].fill_(1)
            b["admission_slots"].fill_(0)
            b["admission_generations"].fill_(generation)
            b["admission_seed_bits"].fill_(adm.seed)
            b["admission_parameters"][0].copy_(
                torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device, dtype=torch.float32)
            )
            b["admission_top_k"].fill_(1)
            b["admission_max_new_tokens"].fill_(adm.max_new_tokens)
            b["admission_eos_token_ids"].fill_(-1)
            b["admission_eos_token_ids"][0, 0] = EOS_TOKEN_ID
            b["admission_eos_count"].fill_(1)
            b["admission_histogram"].zero_()
            b["admission_grammar_mask"].fill_(-1)
            b["admission_grammar_enabled"].fill_(0)
            b["frame_index"].fill_(0)
            b["submission_sequence"].fill_(1)
            g["init"].replay()

            b["token_ids"].zero_()
            b["token_ids"][: len(prompt_ids)].copy_(
                torch.tensor(prompt_ids, device=device, dtype=torch.int32)
            )
            b["query_lengths"].fill_(len(prompt_ids))
            b["sample_enabled"].fill_(1)
            b["audio_feature_slots"].fill_(voice_slot)
            b["language_indices"].fill_(0)
            b["speed"].fill_(speed_val)
            b["frame_index"].fill_(1)
            b["submission_sequence"].fill_(2)
            g["prefill_512"].replay()

            rec = b["completion_records"][1, 0].cpu().tolist()
            status, out_count = int(rec[5]), int(rec[7])
            assert status in (1, 2)
            chunks = [b["audio_pcm"][0, 0, :out_count].detach().cpu().clone()]

            step_seq = 3
            while status == 1:
                f_bit = step_seq & 1
                b["query_lengths"].fill_(1)
                b["sample_enabled"].fill_(1)
                b["frame_index"].fill_(f_bit)
                b["submission_sequence"].fill_(step_seq)
                g["decode_1"].replay()
                rec = b["completion_records"][f_bit, 0].cpu().tolist()
                status, out_count = int(rec[5]), int(rec[7])
                assert status in (1, 2)
                if out_count > 0:
                    chunks.append(b["audio_pcm"][0, 0, :out_count].detach().cpu().clone())
                step_seq += 1
                assert step_seq < 200

            return torch.cat(chunks, dim=0)

        _encode_preset_voice("af_heart", slot=0)
        _encode_preset_voice("am_fenrir", slot=1)
        _encode_preset_voice("zm_yunyang", slot=2)

        wav_heart_1x = _run_utterance(tok_list, voice_slot=0, speed_val=SPEED_DEFAULT, generation=10)
        wav_fenrir_1x = _run_utterance(tok_list, voice_slot=1, speed_val=SPEED_DEFAULT, generation=11)
        wav_yunyang_1x = _run_utterance(tok_list, voice_slot=2, speed_val=SPEED_DEFAULT, generation=12)

        # Distinct preset voices produce distinct acoustic waveforms.
        assert not torch.allclose(wav_heart_1x[:2400], wav_fenrir_1x[:2400])
        assert not torch.allclose(wav_heart_1x[:2400], wav_yunyang_1x[:2400])

        # Runtime `speed` (`0.5` slow vs `1.0` default vs `2.0` fast) scales total audio duration monotonically.
        wav_slow = _run_utterance(tok_list, voice_slot=0, speed_val=SPEED_MIN, generation=13)
        wav_fast = _run_utterance(tok_list, voice_slot=0, speed_val=SPEED_MAX, generation=14)
        assert wav_slow.numel() > wav_heart_1x.numel() > wav_fast.numel()

        # Multi-stream concurrent decode (`slot 0` = `af_heart`, `slot 1` = `am_fenrir` simultaneously)
        # must preserve bit-exact per-stream waveforms and zero non-participating slots.
        bufs["admission_count"].fill_(2)
        bufs["admission_slots"].fill_(-1)
        bufs["admission_slots"][0] = 0
        bufs["admission_slots"][1] = 1
        bufs["admission_generations"].fill_(0)
        bufs["admission_generations"][0] = 20
        bufs["admission_generations"][1] = 21
        bufs["admission_seed_bits"].fill_(1234)
        for r in (0, 1):
            bufs["admission_parameters"][r].copy_(
                torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device, dtype=torch.float32)
            )
            bufs["admission_top_k"][r] = 1
            bufs["admission_max_new_tokens"][r] = 256
            bufs["admission_eos_token_ids"][r].fill_(-1)
            bufs["admission_eos_token_ids"][r, 0] = EOS_TOKEN_ID
            bufs["admission_eos_count"][r] = 1
        bufs["admission_histogram"].zero_()
        bufs["admission_grammar_mask"].fill_(-1)
        bufs["admission_grammar_enabled"].fill_(0)
        bufs["frame_index"].fill_(0)
        bufs["submission_sequence"].fill_(200)
        graphs["init"].replay()

        concurrent_chunks: dict[int, list[torch.Tensor]] = {0: [], 1: []}
        for s_idx, v_slot, gen_val, seq_no in ((0, 0, 20, 201), (1, 1, 21, 202)):
            f_bit = seq_no & 1
            bufs["row_slot_ids"].fill_(0)
            bufs["row_slot_ids"][0] = s_idx
            bufs["row_generations"].fill_(0)
            bufs["row_generations"][0] = gen_val
            bufs["live_rows"].fill_(1)
            bufs["token_ids"].zero_()
            bufs["token_ids"][: len(tok_list)].copy_(
                torch.tensor(tok_list, device=device, dtype=torch.int32)
            )
            bufs["query_lengths"].fill_(len(tok_list))
            bufs["sample_enabled"].fill_(1)
            bufs["audio_feature_slots"].fill_(v_slot)
            bufs["language_indices"].fill_(0)
            bufs["speed"].fill_(SPEED_DEFAULT)
            bufs["frame_index"].fill_(f_bit)
            bufs["submission_sequence"].fill_(seq_no)
            graphs["prefill_512"].replay()
            rec_s = bufs["completion_records"][f_bit, s_idx].cpu().tolist()
            assert int(rec_s[5]) in (1, 2)
            c_n = int(rec_s[7])
            concurrent_chunks[s_idx].append(bufs["audio_pcm_prefill"][0, 0, :c_n].detach().cpu().clone())

        active_slots = [(0, 20), (1, 21)]
        step_seq = 203
        while active_slots:
            f_bit = step_seq & 1
            bufs["row_slot_ids"].fill_(0)
            bufs["row_generations"].fill_(0)
            for r_i, (s_id, g_id) in enumerate(active_slots):
                bufs["row_slot_ids"][r_i] = s_id
                bufs["row_generations"][r_i] = g_id
            bufs["live_rows"].fill_(len(active_slots))
            bufs["query_lengths"].fill_(1)
            bufs["sample_enabled"].fill_(1)
            bufs["frame_index"].fill_(f_bit)
            bufs["submission_sequence"].fill_(step_seq)
            graphs["decode_1"].replay()
            next_active = []
            for r_i, (s_id, g_id) in enumerate(active_slots):
                rec_s = bufs["completion_records"][f_bit, s_id].cpu().tolist()
                st_s, out_s = int(rec_s[5]), int(rec_s[7])
                assert st_s in (1, 2)
                if out_s > 0:
                    concurrent_chunks[s_id].append(bufs["audio_pcm"][r_i, 0, :out_s].detach().cpu().clone())
                if st_s == 1:
                    next_active.append((s_id, g_id))
            # Non-participating slot 2 must always report 0 output samples.
            assert int(bufs["completion_records"][f_bit, 2, 7].item()) == 0
            active_slots = next_active
            step_seq += 1
            assert step_seq < 400

        assert torch.equal(torch.cat(concurrent_chunks[0], dim=0), wav_heart_1x)
        assert torch.equal(torch.cat(concurrent_chunks[1], dim=0), wav_fenrir_1x)

        # Inactive row (`live_rows == 0`) performs zero mutation and emits STATUS_INACTIVE (`0`) with `0` samples.
        bufs["live_rows"].fill_(0)
        bufs["frame_index"].fill_(0)
        bufs["submission_sequence"].fill_(99)
        graphs["decode_1"].replay()
        inactive_rec = bufs["completion_records"][0, 0].cpu().tolist()
        assert int(inactive_rec[5]) == 0
        assert int(inactive_rec[7]) == 0
        prepared.session.close()

    # 3. 44-bit CoreStorage export and `flare inspect` verification in an isolated child process.
    flare_bin = _flare_binary()
    export_script = f"""
import json, pathlib, subprocess, torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
from ignition.preparation.rebuild_manifest import rebuild_weights_metadata
from safetensors import safe_open
from hyperflare_audio_recipes.recipes.kokoro_82m.bootstrap import PreparationConfig, prepare
from hyperflare_audio_recipes.recipes.kokoro_82m.recipe import KokoroParameters

tmp = pathlib.Path({str(tmp_path)!r})
synth_dir = pathlib.Path({str(synth_dir)!r})
out_core = tmp / "exported_mxfp8_core"
cache_dir = tmp / "export_cache"
pub = Publisher(
    Ed25519PrivateKey.from_private_bytes(bytes([19]) * 32),
    "local-development",
    "local-development",
    development=True,
)
options = {{
    "model_id": "hexgrad/Kokoro-82M",
    "served_names": ["Kokoro-82M", "kokoro-82m"],
    "reserve_bytes": 0,
    "queue_capacity": 8,
    "frontend_workers": 2,
    "max_body_bytes": 32 << 20,
    "context_hint": "Kokoro-82M test speech core",
    "capacity_hint": "single-stream speech core",
}}
recorder = ModuleImages()
with export_options(cache_dir), recorder:
    torch.cuda.set_device(0)
    storage = CoreStorage(rank=0, world=1, device=0)
    with storage:
        prepared = prepare(
            synth_dir,
            PreparationConfig(
                parameters=KokoroParameters(quantization="mxfp8"),
                max_mel_frames=96,
                retain_graphs=True,
            ),
            core_storage=storage,
        )
        catalog = rebuild_weights_metadata(prepared.rebuild_weights)
        assert catalog["unavailable"] == [], catalog["unavailable"]
        export_core(prepared, recorder, storage, out_core, options=options, publisher=pub)

weight_files = sorted((out_core / "weights").glob("*.safetensors"))
assert [p.name for p in weight_files] == ["misc.safetensors"]
init_states = list(out_core.glob("deployments/*/rank-0/initial-state.safetensors"))
assert len(init_states) == 1
assert init_states[0].stat().st_size < 4 * 1024 * 1024
with safe_open(str(out_core / "model.safetensors"), framework="pt", device="cpu") as f:
    keys = list(f.keys())
assert all(k.startswith(("flare.", "frontend.", "align.")) for k in keys), keys

flare_bin = {flare_bin!r}
if flare_bin is not None:
    pub_keys_path = tmp / "publisher-keys.json"
    pub_keys_path.write_text(json.dumps([{{
        "public_key": list(pub.public_key),
        "name": "Local development signer",
        "namespace": "local-development",
        "development": True,
    }}]))
    trust_path = tmp / "trust.toml"
    trust_path.write_text(
        f'[[trusted]]\\nfingerprint = "{{pub.fingerprint.hex()}}"\\n'
        f'namespace = "local-development"\\npublic_key = "{{pub.public_key.hex()}}"\\n'
        f'name = "Local development signer"\\nidentity = "profile"\\n'
    )
    inspected = json.loads(subprocess.check_output([
        flare_bin, "inspect", str(out_core),
        "--json", "--graphs", "--memory-map",
        "--publisher-keys", str(pub_keys_path),
        "--trust-store", str(trust_path),
    ], text=True))
    assert inspected["core"]["signatures_verified"] is True
    rank0 = inspected["ranks"][0]
    assert rank0["external_extents"] == [], rank0["external_extents"]
    allocs = rank0["memory_map"]["allocations"]
    assert all(not a["name"].startswith("external-") for a in allocs)
    assert all(a["address"] + a["nbytes"] <= (1 << 44) for a in allocs if a["memory"] == "DEVICE")
    g_names = {{g["name"] for g in rank0["execution_graphs"]}}
    assert {{"init", "restore", "snapshot", "resume", "audio_encode", "prefill_512", "decode_1"}} == g_names
"""
    subprocess.run([sys.executable, "-c", export_script], check=True)


@pytest.mark.skipif(not _cuda_available(), reason="CUDA device required")
def test_kokoro_82m_real_checkpoint_parity_voices_and_speed():
    import torch
    import torch.nn.functional as F

    snap = _cached_kokoro_snapshot()
    if snap is None:
        pytest.skip("hexgrad/Kokoro-82M snapshot not cached locally")

    from hyperflare_audio_recipes.recipes.kokoro_82m.model import (
        PreparedKokoroModel,
        _stateless_normal_and_phase,
    )

    cfg = KokoroConfig.from_checkpoint(snap)
    device = torch.device("cuda:0")
    model = PreparedKokoroModel(cfg, num_voices=len(PRESET_VOICES), max_mel_frames=400)
    model.load_checkpoint(snap, PRESET_VOICES)
    model = model.to(device=device, dtype=torch.float32).eval()

    phonemes = "kˈOkəɹO ɪz ən ˈOpən wˈAt nˈʊɹəl spˈiʧ mˈɑdəl!"
    tok_ids = [cfg.vocab[c] for c in phonemes]
    dyn_ids = torch.tensor([[0, *tok_ids, 0]], device=device, dtype=torch.int64)
    padded_ids = torch.zeros((1, 512), device=device, dtype=torch.int64)
    padded_ids[0, : dyn_ids.shape[1]] = dyn_ids[0]
    valid_len = torch.tensor([dyn_ids.shape[1]], device=device, dtype=torch.int64)
    seed_bits = torch.tensor([42], device=device, dtype=torch.int64)
    shared_noise = _stateless_normal_and_phase(seed_bits, 400 * 600, 9, device)

    af_heart = torch.load(snap / "voices" / "af_heart.pt", map_location=device, weights_only=True)
    ref_s = af_heart[len(phonemes) - 1]

    with torch.backends.cudnn.flags(enabled=False), torch.no_grad():
        eager_wav, eager_dur = _eager_dynamic_kokoro_forward(
            model, dyn_ids, ref_s, speed=1.0, noise_override=shared_noise
        )
        our_wav, our_samples, our_dur = model.synthesize(
            padded_ids,
            valid_len,
            torch.tensor([DEFAULT_VOICE_INDEX], device=device, dtype=torch.int64),
            torch.tensor([1.0], device=device, dtype=torch.float32),
            seed_bits,
            noise_override=shared_noise,
        )
        n_s = int(our_samples.item())
        assert torch.equal(eager_dur, our_dur[0, : dyn_ids.shape[1]])
        assert n_s == eager_wav.numel()
        cos = F.cosine_similarity(eager_wav.float(), our_wav[0, :n_s].float(), dim=0).item()
        assert cos > 0.999, f"real Kokoro-82M FP32 static vs eager cosine {cos} <= 0.999"

        # Verify voice switching (`af_heart` vs `am_fenrir` vs `bf_emma`) and `speed` scaling on real weights.
        _, samp_slow, _ = model.synthesize(
            padded_ids,
            valid_len,
            torch.tensor([DEFAULT_VOICE_INDEX], device=device, dtype=torch.int64),
            torch.tensor([0.75], device=device, dtype=torch.float32),
            seed_bits,
        )
        wav_fenrir, samp_fenrir, _ = model.synthesize(
            padded_ids,
            valid_len,
            torch.tensor([resolve_preset_voice_index("am_fenrir")], device=device, dtype=torch.int64),
            torch.tensor([1.0], device=device, dtype=torch.float32),
            seed_bits,
        )
        _, samp_fast, _ = model.synthesize(
            padded_ids,
            valid_len,
            torch.tensor([DEFAULT_VOICE_INDEX], device=device, dtype=torch.int64),
            torch.tensor([1.5], device=device, dtype=torch.float32),
            seed_bits,
        )
        assert int(samp_slow.item()) > n_s > int(samp_fast.item())
        common = min(n_s, int(samp_fenrir.item()))
        voice_cos = F.cosine_similarity(our_wav[0, :common], wav_fenrir[0, :common], dim=0).item()
        assert voice_cos < 0.85
