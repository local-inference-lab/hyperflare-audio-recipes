# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic 178-token Hugging Face `tokenizer.json` builder for Kokoro-82M.

Maps every symbol in Kokoro-82M's `config.json["vocab"]` 1-to-1 to its exact
token ID (`1..177`), reserves `<pad>` (`0`), `<unk>` (`7`), and `<eos>` (`8`) on
unused vocabulary slots, and normalizes non-IPA ASCII characters (`g`/`G` ->
`ɡ`, uppercase letters outside `{A, I, O, Q, S, T, W, Y}`, ASCII digits, and
whitespace/hyphens) so both exact IPA phoneme strings and raw ASCII inputs
tokenize cleanly in Helios's Rust `Frontend`.
"""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, models, normalizers, pre_tokenizers

PAD_TOKEN = "<pad>"
PAD_TOKEN_ID = 0
UNK_TOKEN = "<unk>"
UNK_TOKEN_ID = 7
EOS_TOKEN = "<eos>"
EOS_TOKEN_ID = 8

# ASCII uppercase letters NOT used as IPA symbols in Kokoro's `config.json["vocab"]`
# (`A`, `I`, `O`, `Q`, `S`, `T`, `W`, `Y` ARE Kokoro IPA symbols and must remain untouched).
_NON_IPA_UPPERCASE = "BCDEFHJKLMNPRUVXZ"

_DIGIT_NORMALIZATIONS: tuple[tuple[str, str], ...] = (
    ("0", " zˈɪɹO "),
    ("1", " wˈʌn "),
    ("2", " tˈu "),
    ("3", " θɹˈi "),
    ("4", " fˈɔɹ "),
    ("5", " fˈIv "),
    ("6", " sˈɪks "),
    ("7", " sˈɛvən "),
    ("8", " ˈAt "),
    ("9", " nˈIn "),
)


def build_kokoro_tokenizer_json(config_or_snapshot: str | Path | dict) -> str:
    """Build a deterministic 178-token `tokenizer.json` string from Kokoro `config.json`."""
    if isinstance(config_or_snapshot, dict):
        raw = config_or_snapshot
    else:
        path = Path(config_or_snapshot)
        cfg_path = path / "config.json" if path.is_dir() else path
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    n_token = int(raw["n_token"])
    raw_vocab: dict[str, int] = {str(k): int(v) for k, v in raw["vocab"].items()}
    used_ids = set(raw_vocab.values())
    for reserved_name, reserved_id in (
        (PAD_TOKEN, PAD_TOKEN_ID),
        (UNK_TOKEN, UNK_TOKEN_ID),
        (EOS_TOKEN, EOS_TOKEN_ID),
    ):
        if reserved_id in used_ids:
            raise ValueError(f"reserved special token {reserved_name} ID {reserved_id} collides with vocab")

    full_vocab: dict[str, int] = {
        PAD_TOKEN: PAD_TOKEN_ID,
        UNK_TOKEN: UNK_TOKEN_ID,
        EOS_TOKEN: EOS_TOKEN_ID,
    }
    for ch, idx in sorted(raw_vocab.items(), key=lambda kv: kv[1]):
        full_vocab[ch] = idx
    for idx in range(n_token):
        if idx not in used_ids and idx not in (PAD_TOKEN_ID, UNK_TOKEN_ID, EOS_TOKEN_ID):
            full_vocab[f"<unused_{idx}>"] = idx

    if len(full_vocab) != n_token or set(full_vocab.values()) != set(range(n_token)):
        raise ValueError(f"incomplete Kokoro tokenizer vocabulary: {len(full_vocab)} != {n_token}")

    tok = Tokenizer(models.WordLevel(vocab=full_vocab, unk_token=UNK_TOKEN))

    # Normalizer touches ONLY characters absent from Kokoro's 114-symbol IPA table,
    # guaranteeing 1-to-1 bit-exact round-trip encoding for all valid IPA strings.
    rep_rules: list[normalizers.Normalizer] = [
        normalizers.Replace("g", "ɡ"),
        normalizers.Replace("G", "ɡ"),
    ]
    for uc in _NON_IPA_UPPERCASE:
        rep_rules.append(normalizers.Replace(uc, uc.lower()))
    for digit, ipa in _DIGIT_NORMALIZATIONS:
        rep_rules.append(normalizers.Replace(digit, ipa))
    rep_rules.extend(
        [
            normalizers.Replace("-", " "),
            normalizers.Replace("\n", " "),
            normalizers.Replace("\r", " "),
            normalizers.Replace("\t", " "),
            normalizers.Replace("'", ""),
        ]
    )
    tok.normalizer = normalizers.Sequence(rep_rules)
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok.add_special_tokens(
        [
            AddedToken(PAD_TOKEN, special=True),
            AddedToken(UNK_TOKEN, special=True),
            AddedToken(EOS_TOKEN, special=True),
        ]
    )
    return tok.to_str()
