# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration parsed from Qwen3-ASR checkpoint metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Qwen3AsrAudioConfig:
    num_mel_bins: int
    d_model: int
    encoder_layers: int
    encoder_attention_heads: int
    encoder_ffn_dim: int
    downsample_hidden_size: int
    max_source_positions: int
    n_window: int
    n_window_infer: int
    output_dim: int


@dataclass(frozen=True)
class Qwen3AsrTextConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool


@dataclass(frozen=True)
class Qwen3AsrConfig:
    support_languages: tuple[str, ...]
    audio_start_token_id: int
    audio_end_token_id: int
    audio_token_id: int
    audio: Qwen3AsrAudioConfig
    text: Qwen3AsrTextConfig

    @classmethod
    def from_checkpoint(cls, snapshot_dir: str | Path) -> Qwen3AsrConfig:
        root = Path(snapshot_dir)
        with (root / "config.json").open() as f:
            raw = json.load(f)

        thinker = raw["thinker_config"]
        ac = thinker["audio_config"]
        tc = thinker["text_config"]

        return cls(
            support_languages=tuple(str(x) for x in raw.get("support_languages", ())),
            audio_start_token_id=int(thinker["audio_start_token_id"]),
            audio_end_token_id=int(thinker["audio_end_token_id"]),
            audio_token_id=int(thinker["audio_token_id"]),
            audio=Qwen3AsrAudioConfig(
                num_mel_bins=int(ac["num_mel_bins"]),
                d_model=int(ac["d_model"]),
                encoder_layers=int(ac["encoder_layers"]),
                encoder_attention_heads=int(ac["encoder_attention_heads"]),
                encoder_ffn_dim=int(ac["encoder_ffn_dim"]),
                downsample_hidden_size=int(ac["downsample_hidden_size"]),
                max_source_positions=int(ac["max_source_positions"]),
                n_window=int(ac["n_window"]),
                n_window_infer=int(ac["n_window_infer"]),
                output_dim=int(ac["output_dim"]),
            ),
            text=Qwen3AsrTextConfig(
                vocab_size=int(tc["vocab_size"]),
                hidden_size=int(tc["hidden_size"]),
                intermediate_size=int(tc["intermediate_size"]),
                num_hidden_layers=int(tc["num_hidden_layers"]),
                num_attention_heads=int(tc["num_attention_heads"]),
                num_key_value_heads=int(tc["num_key_value_heads"]),
                head_dim=int(tc.get("head_dim", tc["hidden_size"] // tc["num_attention_heads"])),
                rms_norm_eps=float(tc["rms_norm_eps"]),
                rope_theta=float(tc["rope_theta"]),
                tie_word_embeddings=bool(tc.get("tie_word_embeddings", True)),
            ),
        )
