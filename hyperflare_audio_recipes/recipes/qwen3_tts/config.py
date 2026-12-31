# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration parsed from Qwen3-TTS-12Hz checkpoint metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CodePredictorConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    num_code_groups: int
    rms_norm_eps: float
    rope_theta: float


@dataclass(frozen=True)
class SpeechDecoderConfig:
    sample_rate: int
    upsample_rate: int
    latent_dim: int
    codebook_dim: int
    codebook_size: int
    decoder_dim: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_quantizers: int
    num_semantic_quantizers: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int
    upsample_rates: tuple[int, ...]
    upsampling_ratios: tuple[int, ...]


@dataclass(frozen=True)
class SpeechEncoderConfig:
    sample_rate: int
    downsample_rate: int
    valid_num_quantizers: int
    num_filters: int
    upsampling_ratios: tuple[int, ...]
    compress: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    norm_eps: float
    rope_theta: float
    sliding_window: int
    codebook_dim: int
    codebook_size: int


@dataclass(frozen=True)
class Qwen3TtsConfig:
    tts_model_type: str
    tts_model_size: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    text_vocab_size: int
    text_hidden_size: int
    rms_norm_eps: float
    rope_theta: float
    num_code_groups: int
    codec_bos_id: int
    codec_eos_token_id: int
    codec_pad_id: int
    codec_think_id: int
    codec_nothink_id: int
    codec_think_bos_id: int
    codec_think_eos_id: int
    languages: tuple[tuple[str, int], ...]
    speaker_enc_dim: int
    speaker_sample_rate: int
    code_predictor: CodePredictorConfig
    speech_decoder: SpeechDecoderConfig
    speech_encoder: SpeechEncoderConfig | None = None

    @classmethod
    def from_checkpoint(cls, snapshot_dir: str | Path) -> Qwen3TtsConfig:
        root = Path(snapshot_dir)
        with (root / "config.json").open() as f:
            raw = json.load(f)
        with (root / "speech_tokenizer" / "config.json").open() as f:
            st = json.load(f)

        t = raw["talker_config"]
        cp = t["code_predictor_config"]
        dec = st["decoder_config"]
        enc = st.get("encoder_config")
        spk_cfg = raw.get("speaker_encoder_config") or {}

        speech_encoder = None
        if isinstance(enc, dict):
            speech_encoder = SpeechEncoderConfig(
                sample_rate=int(st.get("input_sample_rate", enc.get("sampling_rate", 24_000))),
                downsample_rate=int(st.get("encode_downsample_rate", 1_920)),
                valid_num_quantizers=int(st.get("encoder_valid_num_quantizers", 16)),
                num_filters=int(enc.get("num_filters", 64)),
                upsampling_ratios=tuple(int(x) for x in enc.get("upsampling_ratios", (8, 6, 5, 4))),
                compress=int(enc.get("compress", 2)),
                hidden_size=int(enc["hidden_size"]),
                intermediate_size=int(enc["intermediate_size"]),
                num_hidden_layers=int(enc["num_hidden_layers"]),
                num_attention_heads=int(enc["num_attention_heads"]),
                num_key_value_heads=int(enc["num_key_value_heads"]),
                head_dim=int(enc["head_dim"]),
                norm_eps=float(enc.get("norm_eps", 1e-5)),
                rope_theta=float(enc.get("rope_theta", 10_000.0)),
                sliding_window=int(enc.get("sliding_window", 250)),
                codebook_dim=int(enc.get("codebook_dim", 256)),
                codebook_size=int(enc.get("codebook_size", 2048)),
            )

        return cls(
            tts_model_type=raw.get("tts_model_type", "base"),
            tts_model_size=str(raw.get("tts_model_size", "0b6")),
            hidden_size=int(t["hidden_size"]),
            intermediate_size=int(t["intermediate_size"]),
            num_hidden_layers=int(t["num_hidden_layers"]),
            num_attention_heads=int(t["num_attention_heads"]),
            num_key_value_heads=int(t["num_key_value_heads"]),
            head_dim=int(t["head_dim"]),
            vocab_size=int(t["vocab_size"]),
            text_vocab_size=int(t["text_vocab_size"]),
            text_hidden_size=int(t["text_hidden_size"]),
            rms_norm_eps=float(t["rms_norm_eps"]),
            rope_theta=float(t["rope_theta"]),
            num_code_groups=int(t["num_code_groups"]),
            codec_bos_id=int(t["codec_bos_id"]),
            codec_eos_token_id=int(t["codec_eos_token_id"]),
            codec_pad_id=int(t["codec_pad_id"]),
            codec_think_id=int(t["codec_think_id"]),
            codec_nothink_id=int(t["codec_nothink_id"]),
            codec_think_bos_id=int(t["codec_think_bos_id"]),
            codec_think_eos_id=int(t["codec_think_eos_id"]),
            languages=tuple((k, int(v)) for k, v in t.get("codec_language_id", {}).items()),
            speaker_enc_dim=int(spk_cfg.get("enc_dim", t["hidden_size"])),
            speaker_sample_rate=int(spk_cfg.get("sample_rate", st["output_sample_rate"])),
            code_predictor=CodePredictorConfig(
                hidden_size=int(cp["hidden_size"]),
                intermediate_size=int(cp["intermediate_size"]),
                num_hidden_layers=int(cp["num_hidden_layers"]),
                num_attention_heads=int(cp["num_attention_heads"]),
                num_key_value_heads=int(cp["num_key_value_heads"]),
                head_dim=int(cp["head_dim"]),
                vocab_size=int(cp["vocab_size"]),
                num_code_groups=int(cp["num_code_groups"]),
                rms_norm_eps=float(cp["rms_norm_eps"]),
                rope_theta=float(cp["rope_theta"]),
            ),
            speech_decoder=SpeechDecoderConfig(
                sample_rate=int(st["output_sample_rate"]),
                upsample_rate=int(st["decode_upsample_rate"]),
                latent_dim=int(dec["latent_dim"]),
                codebook_dim=int(dec["codebook_dim"]),
                codebook_size=int(dec["codebook_size"]),
                decoder_dim=int(dec["decoder_dim"]),
                hidden_size=int(dec["hidden_size"]),
                intermediate_size=int(dec["intermediate_size"]),
                num_hidden_layers=int(dec["num_hidden_layers"]),
                num_attention_heads=int(dec["num_attention_heads"]),
                num_key_value_heads=int(dec["num_key_value_heads"]),
                head_dim=int(dec["head_dim"]),
                num_quantizers=int(dec["num_quantizers"]),
                num_semantic_quantizers=int(dec["num_semantic_quantizers"]),
                rms_norm_eps=float(dec["rms_norm_eps"]),
                rope_theta=float(dec["rope_theta"]),
                sliding_window=int(dec["sliding_window"]),
                upsample_rates=tuple(int(x) for x in dec["upsample_rates"]),
                upsampling_ratios=tuple(int(x) for x in dec["upsampling_ratios"]),
            ),
            speech_encoder=speech_encoder,
        )
