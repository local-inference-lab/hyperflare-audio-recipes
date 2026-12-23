# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration parsed from Fun-ASR-Nano-2512 checkpoint metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AudioEncoderConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    fsmn_kernel_size: int
    layer_norm_eps: float
    num_mel_bins: int
    num_stacked_frames: int
    num_timestamp_prediction_layers: int


@dataclass(frozen=True)
class AdaptorConfig:
    hidden_size: int
    intermediate_size: int
    projector_hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    layer_norm_eps: float


@dataclass(frozen=True)
class TextDecoderConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    eos_token_ids: tuple[int, ...]


@dataclass(frozen=True)
class FunAsrNanoConfig:
    audio_token_id: int
    audio: AudioEncoderConfig
    adaptor: AdaptorConfig
    text: TextDecoderConfig

    @classmethod
    def from_checkpoint(cls, snapshot_dir: str | Path) -> FunAsrNanoConfig:
        root = Path(snapshot_dir)
        with (root / "config.json").open() as f:
            raw = json.load(f)

        audio = raw["audio_config"]
        adaptor = raw["adaptor_config"]
        text = raw["text_config"]
        rope = text.get("rope_parameters") or {}
        rope_theta = float(rope.get("rope_theta", text.get("rope_theta", 1_000_000.0)))
        eos = text.get("eos_token_id", (151645, 151643))
        if isinstance(eos, int):
            eos_ids = (eos,)
        elif isinstance(eos, (list, tuple)):
            eos_ids = tuple(int(x) for x in eos)
        else:
            eos_ids = (151645, 151643)

        return cls(
            audio_token_id=int(raw.get("audio_token_id", 151646)),
            audio=AudioEncoderConfig(
                hidden_size=int(audio["hidden_size"]),
                intermediate_size=int(audio["intermediate_size"]),
                num_hidden_layers=int(audio["num_hidden_layers"]),
                num_attention_heads=int(audio["num_attention_heads"]),
                fsmn_kernel_size=int(audio["fsmn_kernel_size"]),
                layer_norm_eps=float(audio.get("layer_norm_eps", 1e-5)),
                num_mel_bins=int(audio["num_mel_bins"]),
                num_stacked_frames=int(audio["num_stacked_frames"]),
                num_timestamp_prediction_layers=int(audio.get("num_timestamp_prediction_layers", 20)),
            ),
            adaptor=AdaptorConfig(
                hidden_size=int(adaptor["hidden_size"]),
                intermediate_size=int(adaptor["intermediate_size"]),
                projector_hidden_size=int(adaptor["projector_hidden_size"]),
                num_hidden_layers=int(adaptor["num_hidden_layers"]),
                num_attention_heads=int(adaptor["num_attention_heads"]),
                layer_norm_eps=float(adaptor.get("layer_norm_eps", 1e-5)),
            ),
            text=TextDecoderConfig(
                hidden_size=int(text["hidden_size"]),
                intermediate_size=int(text["intermediate_size"]),
                num_hidden_layers=int(text["num_hidden_layers"]),
                num_attention_heads=int(text["num_attention_heads"]),
                num_key_value_heads=int(text["num_key_value_heads"]),
                head_dim=int(text["head_dim"]),
                vocab_size=int(text["vocab_size"]),
                rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
                rope_theta=rope_theta,
                max_position_embeddings=int(text.get("max_position_embeddings", 40_960)),
                tie_word_embeddings=bool(text.get("tie_word_embeddings", True)),
                eos_token_ids=eos_ids,
            ),
        )
