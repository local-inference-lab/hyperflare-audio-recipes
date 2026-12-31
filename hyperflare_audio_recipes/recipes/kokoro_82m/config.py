# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint configuration loader for Kokoro-82M 24 kHz neural speech synthesis."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class PlbertConfig:
    """CustomAlbert phoneme-level BERT encoder geometry."""

    vocab_size: int
    embedding_size: int
    hidden_size: int
    num_attention_heads: int
    intermediate_size: int
    max_position_embeddings: int
    num_hidden_layers: int
    type_vocab_size: int = 2
    layer_norm_eps: float = 1e-12


@dataclass(frozen=True, slots=True)
class IstftNetConfig:
    """ISTFTNet 24 kHz harmonic-plus-noise neural vocoder geometry."""

    upsample_rates: tuple[int, ...]
    upsample_kernel_sizes: tuple[int, ...]
    upsample_initial_channel: int
    resblock_kernel_sizes: tuple[int, ...]
    resblock_dilation_sizes: tuple[tuple[int, ...], ...]
    gen_istft_n_fft: int
    gen_istft_hop_size: int


@dataclass(frozen=True, slots=True)
class KokoroConfig:
    """Validated architecture parameters and 178-token IPA vocabulary for Kokoro-82M."""

    dim_in: int
    hidden_dim: int
    max_conv_dim: int
    max_dur: int
    n_layer: int
    n_mels: int
    n_token: int
    style_dim: int
    text_encoder_kernel_size: int
    dropout: float
    multispeaker: bool
    plbert: PlbertConfig
    istftnet: IstftNetConfig
    vocab: Mapping[str, int]

    @classmethod
    def from_checkpoint(cls, snapshot: str | Path) -> KokoroConfig:
        """Parse and validate `config.json` from a Kokoro-82M checkpoint directory."""
        config_path = Path(snapshot) / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Kokoro-82M checkpoint {snapshot} is missing config.json")
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError(f"{config_path} must contain a JSON object")

        pl_raw = raw["plbert"]
        n_token = int(raw["n_token"])
        plbert = PlbertConfig(
            vocab_size=n_token,
            embedding_size=int(pl_raw.get("embedding_size", 128)),
            hidden_size=int(pl_raw["hidden_size"]),
            num_attention_heads=int(pl_raw["num_attention_heads"]),
            intermediate_size=int(pl_raw["intermediate_size"]),
            max_position_embeddings=int(pl_raw["max_position_embeddings"]),
            num_hidden_layers=int(pl_raw["num_hidden_layers"]),
            type_vocab_size=int(pl_raw.get("type_vocab_size", 2)),
            layer_norm_eps=float(pl_raw.get("layer_norm_eps", 1e-12)),
        )

        istft_raw = raw["istftnet"]
        istftnet = IstftNetConfig(
            upsample_rates=tuple(int(x) for x in istft_raw["upsample_rates"]),
            upsample_kernel_sizes=tuple(int(x) for x in istft_raw["upsample_kernel_sizes"]),
            upsample_initial_channel=int(istft_raw["upsample_initial_channel"]),
            resblock_kernel_sizes=tuple(int(x) for x in istft_raw["resblock_kernel_sizes"]),
            resblock_dilation_sizes=tuple(
                tuple(int(d) for d in row) for row in istft_raw["resblock_dilation_sizes"]
            ),
            gen_istft_n_fft=int(istft_raw["gen_istft_n_fft"]),
            gen_istft_hop_size=int(istft_raw["gen_istft_hop_size"]),
        )

        raw_vocab = raw["vocab"]
        if not isinstance(raw_vocab, dict) or not raw_vocab:
            raise ValueError(f"{config_path} requires a non-empty 'vocab' mapping")
        vocab: dict[str, int] = {}
        for symbol, idx in raw_vocab.items():
            if not isinstance(symbol, str) or len(symbol) != 1:
                raise ValueError(f"Kokoro vocabulary keys must be single characters, got {symbol!r}")
            idx_int = int(idx)
            if not 0 < idx_int < n_token:
                raise ValueError(f"Kokoro symbol {symbol!r} index {idx_int} outside 1..{n_token - 1}")
            vocab[symbol] = idx_int

        if n_token != 178:
            raise ValueError(f"Kokoro-82M expects n_token == 178, got {n_token}")
        if plbert.max_position_embeddings != 512:
            raise ValueError(
                f"Kokoro-82M expects plbert.max_position_embeddings == 512, got {plbert.max_position_embeddings}"
            )
        return cls(
            dim_in=int(raw["dim_in"]),
            hidden_dim=int(raw["hidden_dim"]),
            max_conv_dim=int(raw["max_conv_dim"]),
            max_dur=int(raw["max_dur"]),
            n_layer=int(raw["n_layer"]),
            n_mels=int(raw["n_mels"]),
            n_token=n_token,
            style_dim=int(raw["style_dim"]),
            text_encoder_kernel_size=int(raw["text_encoder_kernel_size"]),
            dropout=float(raw["dropout"]),
            multispeaker=bool(raw["multispeaker"]),
            plbert=plbert,
            istftnet=istftnet,
            vocab=MappingProxyType(vocab),
        )
