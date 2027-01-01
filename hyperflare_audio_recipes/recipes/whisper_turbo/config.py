# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable configuration parsed from Whisper large-v3-turbo metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .recipe import (
    ENDOFTEXT_TOKEN_ID,
    FIRST_LANGUAGE_TOKEN_ID,
    LAST_LANGUAGE_TOKEN_ID,
    NOTIMESTAMPS_TOKEN_ID,
    STARTOFPREV_TOKEN_ID,
    STARTOFTRANSCRIPT_TOKEN_ID,
    TRANSCRIBE_TOKEN_ID,
    TRANSLATE_TOKEN_ID,
    WHISPER_LANGUAGE_PAIRS,
    WHISPER_MAX_SOURCE_POSITIONS,
    WHISPER_MAX_TARGET_POSITIONS,
    WHISPER_NUM_MEL_BINS,
    WHISPER_VOCAB_SIZE,
)


@dataclass(frozen=True)
class WhisperTurboConfig:
    """Structural dimensions and token-suppression rules for Whisper encoder-decoder execution."""

    vocab_size: int = WHISPER_VOCAB_SIZE
    num_mel_bins: int = WHISPER_NUM_MEL_BINS
    d_model: int = 1_280
    encoder_layers: int = 32
    encoder_attention_heads: int = 20
    encoder_ffn_dim: int = 5_120
    decoder_layers: int = 4
    decoder_attention_heads: int = 20
    decoder_ffn_dim: int = 5_120
    max_source_positions: int = WHISPER_MAX_SOURCE_POSITIONS
    max_target_positions: int = WHISPER_MAX_TARGET_POSITIONS
    decoder_start_token_id: int = STARTOFTRANSCRIPT_TOKEN_ID
    eos_token_id: int = ENDOFTEXT_TOKEN_ID
    pad_token_id: int = ENDOFTEXT_TOKEN_ID
    prev_sot_token_id: int = STARTOFPREV_TOKEN_ID
    no_timestamps_token_id: int = NOTIMESTAMPS_TOKEN_ID
    transcribe_token_id: int = TRANSCRIBE_TOKEN_ID
    translate_token_id: int = TRANSLATE_TOKEN_ID
    first_language_token_id: int = FIRST_LANGUAGE_TOKEN_ID
    last_language_token_id: int = LAST_LANGUAGE_TOKEN_ID
    begin_suppress_tokens: tuple[int, ...] = (220, ENDOFTEXT_TOKEN_ID)
    suppress_tokens: tuple[int, ...] = ()

    @property
    def encoder_head_dim(self) -> int:
        return self.d_model // self.encoder_attention_heads

    @property
    def decoder_head_dim(self) -> int:
        return self.d_model // self.decoder_attention_heads

    @classmethod
    def from_checkpoint(cls, snapshot_dir: str | Path) -> WhisperTurboConfig:
        """Parse `config.json` and `generation_config.json` from a Whisper snapshot directory."""
        root = Path(snapshot_dir)
        with (root / "config.json").open() as f:
            raw = json.load(f)

        gen_path = root / "generation_config.json"
        gen = json.loads(gen_path.read_text()) if gen_path.is_file() else {}

        task_to_id = gen.get("task_to_id", {})
        transcribe_id = int(task_to_id.get("transcribe", TRANSCRIBE_TOKEN_ID))
        translate_id = int(task_to_id.get("translate", TRANSLATE_TOKEN_ID))

        lang_to_id = gen.get("lang_to_id")
        if isinstance(lang_to_id, dict) and lang_to_id:
            expected_map = {
                f"<|{code}|>": FIRST_LANGUAGE_TOKEN_ID + idx
                for idx, (code, _) in enumerate(WHISPER_LANGUAGE_PAIRS)
            }
            actual_map = {str(k): int(v) for k, v in lang_to_id.items()}
            if actual_map != expected_map:
                raise ValueError(
                    "Whisper generation_config.json lang_to_id does not match the declared 100-language token table"
                )
            lang_ids = sorted(actual_map.values())
            first_lang = lang_ids[0]
            last_lang = lang_ids[-1]
        else:
            first_lang = FIRST_LANGUAGE_TOKEN_ID
            last_lang = LAST_LANGUAGE_TOKEN_ID

        begin_suppress_raw = gen.get("begin_suppress_tokens", raw.get("begin_suppress_tokens", ()))
        suppress_raw = gen.get("suppress_tokens", raw.get("suppress_tokens", ()))

        d_model = int(raw["d_model"])
        enc_heads = int(raw["encoder_attention_heads"])
        dec_heads = int(raw["decoder_attention_heads"])
        if d_model <= 0 or d_model % enc_heads != 0 or d_model % dec_heads != 0:
            raise ValueError("Whisper d_model must be divisible by encoder and decoder attention head counts")

        return cls(
            vocab_size=int(raw["vocab_size"]),
            num_mel_bins=int(raw["num_mel_bins"]),
            d_model=d_model,
            encoder_layers=int(raw["encoder_layers"]),
            encoder_attention_heads=enc_heads,
            encoder_ffn_dim=int(raw["encoder_ffn_dim"]),
            decoder_layers=int(raw["decoder_layers"]),
            decoder_attention_heads=dec_heads,
            decoder_ffn_dim=int(raw["decoder_ffn_dim"]),
            max_source_positions=int(raw["max_source_positions"]),
            max_target_positions=int(raw["max_target_positions"]),
            decoder_start_token_id=int(gen.get("decoder_start_token_id", raw["decoder_start_token_id"])),
            eos_token_id=int(gen.get("eos_token_id", raw["eos_token_id"])),
            pad_token_id=int(gen.get("pad_token_id", raw["pad_token_id"])),
            prev_sot_token_id=int(gen.get("prev_sot_token_id", STARTOFPREV_TOKEN_ID)),
            no_timestamps_token_id=int(gen.get("no_timestamps_token_id", NOTIMESTAMPS_TOKEN_ID)),
            transcribe_token_id=transcribe_id,
            translate_token_id=translate_id,
            first_language_token_id=first_lang,
            last_language_token_id=last_lang,
            begin_suppress_tokens=tuple(int(t) for t in begin_suppress_raw),
            suppress_tokens=tuple(int(t) for t in suppress_raw),
        )
