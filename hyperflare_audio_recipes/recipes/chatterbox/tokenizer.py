# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tokenizer normalization asset construction for Chatterbox speech synthesis.

Installs a Hugging Face `tokenizers` `Sequence` normalizer on the released 704-token
BPE `tokenizer.json` so punctuation normalization matches Chatterbox `punc_norm`
and whitespace collapses to `"[SPACE]"` (`id = 2`) before the `Whitespace`
pre-tokenizer splits word tokens.
"""

from __future__ import annotations

import json
from pathlib import Path

from .recipe import (
    SPACE_TEXT_TOKEN,
    START_TEXT_TOKEN,
    STOP_TEXT_TOKEN,
    TEXT_VOCAB_SIZE,
    UNK_TEXT_TOKEN,
)

# Ordered punctuation replacements matching Chatterbox `punc_norm`.
PUNCTUATION_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("...", ", "),
    (" - ", ", "),
    (";", ", "),
    ("…", ", "),
    (":", ","),
    ("—", "-"),
    ("–", "-"),
    (" ,", ","),
    ("“", '"'),
    ("”", '"'),
    ("‘", "'"),
    ("’", "'"),
)

# All five tokens in the 704-entry BPE vocabulary ending with ('.', '!', '?', '-', ',').
SENTENCE_ENDER_TOKEN_IDS: tuple[int, ...] = (3, 7, 8, 9, 13)
PERIOD_TOKEN_ID = 9


def build_chatterbox_tokenizer_json(tokenizer_path: str | Path) -> str:
    """Build a verified `tokenizer.json` string preserving `[SPACE]` (`id = 2`) word boundaries."""
    path = Path(tokenizer_path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or not isinstance(spec.get("model"), dict):
        raise TypeError(f"{path} is not a valid Hugging Face tokenizer JSON object")

    vocab = spec["model"].get("vocab")
    if not isinstance(vocab, dict) or len(vocab) != TEXT_VOCAB_SIZE:
        raise ValueError(
            f"{path} vocabulary size must be {TEXT_VOCAB_SIZE}, got {len(vocab) if isinstance(vocab, dict) else None}"
        )
    expected_specials = {
        "[STOP]": STOP_TEXT_TOKEN,
        "[UNK]": UNK_TEXT_TOKEN,
        "[SPACE]": SPACE_TEXT_TOKEN,
        "[START]": START_TEXT_TOKEN,
    }
    for token_str, expected_id in expected_specials.items():
        if vocab.get(token_str) != expected_id:
            raise ValueError(f"{path} token {token_str!r} has id {vocab.get(token_str)!r}, expected {expected_id}")

    # Run the normalizer once across the full utterance before matching added tokens
    # so whitespace surrounding `[laughter]`, `[sigh]`, and `[SPACE]` is preserved.
    added_tokens = spec.get("added_tokens")
    if not isinstance(added_tokens, list):
        raise TypeError(f"{path} lacks an added_tokens list")
    for entry in added_tokens:
        if isinstance(entry, dict):
            entry["normalized"] = True

    normalizers: list[dict[str, object]] = [
        {"type": "Strip", "strip_left": True, "strip_right": True},
        {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "},
    ]
    for old, new in PUNCTUATION_REPLACEMENTS:
        normalizers.append({"type": "Replace", "pattern": {"String": old}, "content": new})
    normalizers.extend(
        [
            {"type": "Strip", "strip_left": False, "strip_right": True},
            {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": "[SPACE]"},
        ]
    )
    spec["normalizer"] = {"type": "Sequence", "normalizers": normalizers}

    rendered = json.dumps(spec, ensure_ascii=False)
    from tokenizers import Tokenizer

    verified = Tokenizer.from_str(rendered)
    probe_ids = verified.encode("Hello world.").ids
    if SPACE_TEXT_TOKEN not in probe_ids:
        raise ValueError("normalized Chatterbox tokenizer failed to emit [SPACE] (id=2) on multi-word probe")
    return rendered
