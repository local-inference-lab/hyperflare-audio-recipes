# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable configuration parsed from Cohere Transcribe 2 metadata."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .recipe import (
    BOS_TOKEN_ID,
    COHERE_HOP_LENGTH,
    COHERE_N_FFT,
    COHERE_NUM_MEL_BINS,
    COHERE_SAMPLE_RATE,
    COHERE_SUBSAMPLING_FACTOR,
    COHERE_VOCAB_SIZE,
    COHERE_WIN_LENGTH,
    DECODER_START_TOKEN_ID,
    EOS_TOKEN_ID,
    MAX_GENERATION_TOKENS,
    PAD_TOKEN_ID,
)


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _require_key(mapping: dict[str, Any], key: str, label: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{label} is missing required field {key!r}")
    return mapping[key]


def _require_int(mapping: dict[str, Any], key: str, label: str) -> int:
    value = _require_key(mapping, key, label)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label}.{key} must be an integer, got {value!r}")
    return value


def _optional_int(mapping: dict[str, Any], key: str, default: int, label: str) -> int:
    if key not in mapping:
        return default
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label}.{key} must be an integer, got {value!r}")
    return value


def _require_float(mapping: dict[str, Any], key: str, label: str) -> float:
    value = _require_key(mapping, key, label)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}.{key} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label}.{key} must be finite, got {value!r}")
    return result


def _optional_float(mapping: dict[str, Any], key: str, default: float, label: str) -> float:
    if key not in mapping:
        return default
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}.{key} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label}.{key} must be finite, got {value!r}")
    return result


def _optional_bool(mapping: dict[str, Any], key: str, default: bool, label: str) -> bool:
    if key not in mapping:
        return default
    value = mapping[key]
    if not isinstance(value, bool):
        raise ValueError(f"{label}.{key} must be a boolean, got {value!r}")
    return value


def _optional_str(mapping: dict[str, Any], key: str, default: str, label: str) -> str:
    if key not in mapping:
        return default
    value = mapping[key]
    if not isinstance(value, str):
        raise ValueError(f"{label}.{key} must be a string, got {value!r}")
    return value


def _extract_rope_theta(mapping: dict[str, Any], label: str) -> float:
    if "rope_parameters" in mapping:
        rope_params = _require_mapping(mapping["rope_parameters"], f"{label}.rope_parameters")
        return _require_float(rope_params, "rope_theta", f"{label}.rope_parameters")
    return _optional_float(mapping, "rope_theta", 10_000.0, label)


@dataclass(frozen=True)
class CohereEncoderConfig:
    """Structural configuration for the Cohere Transcribe 2 Conformer encoder."""

    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    hidden_act: str = "silu"
    attention_bias: bool = False
    attention_output_bias: bool = True
    mlp_bias: bool = True
    convolution_bias: bool = True
    conv_kernel_size: int = 9
    subsampling_factor: int = COHERE_SUBSAMPLING_FACTOR
    subsampling_conv_channels: int = 256
    subsampling_conv_kernel_size: int = 3
    subsampling_conv_stride: int = 2
    subsampling_act: str = "silu"
    num_mel_bins: int = COHERE_NUM_MEL_BINS
    rms_norm_eps: float = 2.44140625e-10
    rope_theta: float = 10_000.0
    feed_forward_residual_scale: float = 0.5
    qk_norm: bool = True

    def __post_init__(self) -> None:
        for field_name in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "intermediate_size",
            "subsampling_conv_channels",
            "subsampling_conv_kernel_size",
            "num_mel_bins",
        ):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"encoder.{field_name} must be positive")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                "encoder.hidden_size must be divisible by encoder.num_attention_heads"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"encoder head_dim must be even, got {self.head_dim}")
        if self.conv_kernel_size < 1 or self.conv_kernel_size % 2 != 1:
            raise ValueError(
                f"encoder.conv_kernel_size must be a positive odd integer, got {self.conv_kernel_size}"
            )
        if self.subsampling_conv_kernel_size < 1 or self.subsampling_conv_kernel_size % 2 != 1:
            raise ValueError(
                "encoder.subsampling_conv_kernel_size must be a positive odd integer, got "
                f"{self.subsampling_conv_kernel_size}"
            )
        if self.subsampling_factor != COHERE_SUBSAMPLING_FACTOR:
            raise ValueError(
                f"encoder.subsampling_factor must be {COHERE_SUBSAMPLING_FACTOR}, "
                f"got {self.subsampling_factor}"
            )
        if self.subsampling_conv_stride != 2:
            raise ValueError(
                f"encoder.subsampling_conv_stride must be 2, got {self.subsampling_conv_stride}"
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"unsupported encoder.hidden_act {self.hidden_act!r}; expected 'silu'"
            )
        if self.subsampling_act != "silu":
            raise ValueError(
                f"unsupported encoder.subsampling_act {self.subsampling_act!r}; expected 'silu'"
            )
        if self.num_mel_bins != COHERE_NUM_MEL_BINS:
            raise ValueError(
                f"encoder.num_mel_bins must be {COHERE_NUM_MEL_BINS}, got {self.num_mel_bins}"
            )
        if not math.isfinite(self.rms_norm_eps):
            raise ValueError(
                f"encoder.rms_norm_eps must be finite, got {self.rms_norm_eps!r}"
            )
        if self.rms_norm_eps <= 0:
            raise ValueError(f"encoder.rms_norm_eps must be positive, got {self.rms_norm_eps}")
        if not math.isfinite(self.rope_theta):
            raise ValueError(f"encoder.rope_theta must be finite, got {self.rope_theta!r}")
        if self.rope_theta <= 0:
            raise ValueError(f"encoder.rope_theta must be positive, got {self.rope_theta}")
        if not math.isfinite(self.feed_forward_residual_scale):
            raise ValueError(
                "encoder.feed_forward_residual_scale must be finite, got "
                f"{self.feed_forward_residual_scale!r}"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def subsampling_layers(self) -> int:
        return int(math.log2(self.subsampling_factor))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CohereEncoderConfig:
        label = "config.encoder_config"
        data = _require_mapping(raw, label)
        model_type = data.get("model_type")
        if model_type != "cohere_asr_v2_encoder":
            raise ValueError(
                f"unsupported {label}.model_type {model_type!r}; expected 'cohere_asr_v2_encoder'"
            )
        return cls(
            hidden_size=_require_int(data, "hidden_size", label),
            num_hidden_layers=_require_int(data, "num_hidden_layers", label),
            num_attention_heads=_require_int(data, "num_attention_heads", label),
            intermediate_size=_require_int(data, "intermediate_size", label),
            hidden_act=_optional_str(data, "hidden_act", "silu", label),
            attention_bias=_optional_bool(data, "attention_bias", False, label),
            attention_output_bias=_optional_bool(data, "attention_output_bias", True, label),
            mlp_bias=_optional_bool(data, "mlp_bias", True, label),
            convolution_bias=_optional_bool(data, "convolution_bias", True, label),
            conv_kernel_size=_optional_int(data, "conv_kernel_size", 9, label),
            subsampling_factor=_optional_int(
                data, "subsampling_factor", COHERE_SUBSAMPLING_FACTOR, label
            ),
            subsampling_conv_channels=_optional_int(
                data, "subsampling_conv_channels", 256, label
            ),
            subsampling_conv_kernel_size=_optional_int(
                data, "subsampling_conv_kernel_size", 3, label
            ),
            subsampling_conv_stride=_optional_int(data, "subsampling_conv_stride", 2, label),
            subsampling_act=_optional_str(data, "subsampling_act", "silu", label),
            num_mel_bins=_optional_int(data, "num_mel_bins", COHERE_NUM_MEL_BINS, label),
            rms_norm_eps=_optional_float(data, "rms_norm_eps", 2.44140625e-10, label),
            rope_theta=_extract_rope_theta(data, label),
            feed_forward_residual_scale=_optional_float(
                data, "feed_forward_residual_scale", 0.5, label
            ),
            qk_norm=_optional_bool(data, "qk_norm", True, label),
        )


@dataclass(frozen=True)
class CohereDecoderConfig:
    """Structural configuration for the Cohere Transcribe 2 autoregressive decoder."""

    vocab_size: int = COHERE_VOCAB_SIZE
    hidden_size: int = 1_024
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int = 128
    intermediate_size: int = 3_072
    hidden_act: str = "silu"
    rms_norm_eps: float = 2.44140625e-10
    rope_theta: float = 10_000.0
    attention_bias: bool = False
    mlp_bias: bool = False
    max_position_embeddings: int = 4_096
    encoder_hidden_size: int = 1_280
    pad_token_id: int = PAD_TOKEN_ID
    bos_token_id: int = BOS_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID

    def __post_init__(self) -> None:
        for field_name in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "intermediate_size",
            "max_position_embeddings",
            "encoder_hidden_size",
        ):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"decoder.{field_name} must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "decoder.num_attention_heads must be divisible by decoder.num_key_value_heads"
            )
        if self.head_dim * self.num_attention_heads != self.hidden_size:
            raise ValueError(
                "decoder.head_dim * decoder.num_attention_heads must equal decoder.hidden_size"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"decoder.head_dim must be even, got {self.head_dim}")
        if self.hidden_act != "silu":
            raise ValueError(
                f"unsupported decoder.hidden_act {self.hidden_act!r}; expected 'silu'"
            )
        if not math.isfinite(self.rms_norm_eps):
            raise ValueError(
                f"decoder.rms_norm_eps must be finite, got {self.rms_norm_eps!r}"
            )
        if self.rms_norm_eps <= 0:
            raise ValueError(f"decoder.rms_norm_eps must be positive, got {self.rms_norm_eps}")
        if not math.isfinite(self.rope_theta):
            raise ValueError(f"decoder.rope_theta must be finite, got {self.rope_theta!r}")
        if self.rope_theta <= 0:
            raise ValueError(f"decoder.rope_theta must be positive, got {self.rope_theta}")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CohereDecoderConfig:
        label = "config.decoder_config"
        data = _require_mapping(raw, label)
        model_type = data.get("model_type")
        if model_type != "cohere_asr_v2_decoder":
            raise ValueError(
                f"unsupported {label}.model_type {model_type!r}; expected 'cohere_asr_v2_decoder'"
            )
        return cls(
            vocab_size=_require_int(data, "vocab_size", label),
            hidden_size=_require_int(data, "hidden_size", label),
            num_hidden_layers=_require_int(data, "num_hidden_layers", label),
            num_attention_heads=_require_int(data, "num_attention_heads", label),
            num_key_value_heads=_require_int(data, "num_key_value_heads", label),
            head_dim=_require_int(data, "head_dim", label),
            intermediate_size=_require_int(data, "intermediate_size", label),
            hidden_act=_optional_str(data, "hidden_act", "silu", label),
            rms_norm_eps=_optional_float(data, "rms_norm_eps", 2.44140625e-10, label),
            rope_theta=_extract_rope_theta(data, label),
            attention_bias=_optional_bool(data, "attention_bias", False, label),
            mlp_bias=_optional_bool(data, "mlp_bias", False, label),
            max_position_embeddings=_optional_int(data, "max_position_embeddings", 4_096, label),
            encoder_hidden_size=_require_int(data, "encoder_hidden_size", label),
            pad_token_id=_optional_int(data, "pad_token_id", PAD_TOKEN_ID, label),
            bos_token_id=_optional_int(data, "bos_token_id", BOS_TOKEN_ID, label),
            eos_token_id=_optional_int(data, "eos_token_id", EOS_TOKEN_ID, label),
        )


def _validate_processor_config(path: Path, encoder: CohereEncoderConfig) -> None:
    proc = _require_mapping(json.loads(path.read_text()), "processor_config")
    feature_extractor = _require_mapping(
        _require_key(proc, "feature_extractor", "processor_config"),
        "processor_config.feature_extractor",
    )
    expected_fe = {
        "feature_size": encoder.num_mel_bins,
        "sampling_rate": COHERE_SAMPLE_RATE,
        "n_fft": COHERE_N_FFT,
        "win_length": COHERE_WIN_LENGTH,
        "hop_length": COHERE_HOP_LENGTH,
    }
    for key, expected in expected_fe.items():
        actual = _require_int(feature_extractor, key, "processor_config.feature_extractor")
        if actual != expected:
            raise ValueError(
                f"processor_config.feature_extractor.{key} must be {expected}, got {actual}"
            )
    actual_subsampling = _require_int(proc, "subsampling_factor", "processor_config")
    if actual_subsampling != encoder.subsampling_factor:
        raise ValueError(
            f"processor_config.subsampling_factor ({actual_subsampling}) must match "
            f"encoder.subsampling_factor ({encoder.subsampling_factor})"
        )


@dataclass(frozen=True)
class CohereTranscribe2Config:
    """Combined checkpoint configuration for Cohere Transcribe 2 models."""

    encoder: CohereEncoderConfig
    decoder: CohereDecoderConfig
    vocab_size: int = COHERE_VOCAB_SIZE
    tie_word_embeddings: bool = True
    pad_token_id: int = PAD_TOKEN_ID
    bos_token_id: int = BOS_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID
    decoder_start_token_id: int = DECODER_START_TOKEN_ID
    max_length: int = MAX_GENERATION_TOKENS

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.decoder.vocab_size != self.vocab_size:
            raise ValueError(
                f"decoder.vocab_size ({self.decoder.vocab_size}) must match "
                f"vocab_size ({self.vocab_size})"
            )
        if self.decoder.encoder_hidden_size != self.encoder.hidden_size:
            raise ValueError(
                f"decoder.encoder_hidden_size ({self.decoder.encoder_hidden_size}) must match "
                f"encoder.hidden_size ({self.encoder.hidden_size})"
            )
        if self.tie_word_embeddings is not True:
            raise ValueError("Cohere Transcribe 2 requires tie_word_embeddings to be True")
        for token_field in (
            "pad_token_id",
            "bos_token_id",
            "eos_token_id",
            "decoder_start_token_id",
        ):
            token_id = getattr(self, token_field)
            if not (0 <= token_id < self.vocab_size):
                raise ValueError(
                    f"{token_field} ({token_id}) must be in [0, {self.vocab_size})"
                )
        if self.max_length <= 0:
            raise ValueError(f"max_length must be positive, got {self.max_length}")

    @property
    def variant_name(self) -> str:
        if (
            self.encoder.num_hidden_layers == 48
            and self.encoder.hidden_size == 1_280
            and self.decoder.num_hidden_layers == 8
        ):
            return "cohere-transcribe-2-2b"
        if (
            self.encoder.num_hidden_layers == 24
            and self.encoder.hidden_size == 768
            and self.decoder.num_hidden_layers == 4
        ):
            return "cohere-transcribe-2-nano"
        return "cohere-transcribe-2-custom"

    @property
    def served_model_name(self) -> str:
        if self.variant_name == "cohere-transcribe-2-nano":
            return "Cohere Transcribe 2 Nano"
        return "Cohere Transcribe 2"

    @classmethod
    def default_2b(cls) -> CohereTranscribe2Config:
        """Return the structural configuration for CohereLabs/cohere-transcribe-2.0."""
        return cls(
            encoder=CohereEncoderConfig(
                hidden_size=1_280,
                num_hidden_layers=48,
                num_attention_heads=8,
                intermediate_size=3_840,
            ),
            decoder=CohereDecoderConfig(
                num_hidden_layers=8,
                encoder_hidden_size=1_280,
            ),
        )

    @classmethod
    def default_nano(cls) -> CohereTranscribe2Config:
        """Return the structural configuration for CohereLabs/cohere-transcribe-2.0-nano."""
        return cls(
            encoder=CohereEncoderConfig(
                hidden_size=768,
                num_hidden_layers=24,
                num_attention_heads=8,
                intermediate_size=2_304,
            ),
            decoder=CohereDecoderConfig(
                num_hidden_layers=4,
                encoder_hidden_size=768,
            ),
        )

    @classmethod
    def from_checkpoint(cls, snapshot_dir: str | Path) -> CohereTranscribe2Config:
        """Parse and validate Cohere Transcribe 2 metadata from a snapshot directory."""
        root = Path(snapshot_dir)
        raw = _require_mapping(json.loads((root / "config.json").read_text()), "config")
        model_type = raw.get("model_type")
        if model_type != "cohere_asr_v2":
            raise ValueError(
                f"unsupported config.model_type {model_type!r}; expected 'cohere_asr_v2'"
            )

        encoder = CohereEncoderConfig.from_dict(
            _require_key(raw, "encoder_config", "config")
        )
        decoder = CohereDecoderConfig.from_dict(
            _require_key(raw, "decoder_config", "config")
        )

        # alignment_head_config is ignored because the recipe prepares ASR decoding without it.
        gen_path = root / "generation_config.json"
        if gen_path.is_file():
            gen = _require_mapping(json.loads(gen_path.read_text()), "generation_config")
            max_length = _optional_int(gen, "max_length", MAX_GENERATION_TOKENS, "generation_config")
        else:
            max_length = MAX_GENERATION_TOKENS

        proc_path = root / "processor_config.json"
        if proc_path.is_file():
            _validate_processor_config(proc_path, encoder)

        return cls(
            encoder=encoder,
            decoder=decoder,
            vocab_size=_require_int(raw, "vocab_size", "config"),
            tie_word_embeddings=_optional_bool(raw, "tie_word_embeddings", True, "config"),
            pad_token_id=_require_int(raw, "pad_token_id", "config"),
            bos_token_id=_require_int(raw, "bos_token_id", "config"),
            eos_token_id=_require_int(raw, "eos_token_id", "config"),
            decoder_start_token_id=_require_int(raw, "decoder_start_token_id", "config"),
            max_length=max_length,
        )
