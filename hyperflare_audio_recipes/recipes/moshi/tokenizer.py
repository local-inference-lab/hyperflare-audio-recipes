# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python SentencePiece `.model` to Hugging Face `tokenizer.json` converter for Moshi.

Parses the protobuf wire records of `tokenizer_spm_32k_3.model` (`32,000`-piece
identity-normalized Unigram vocabulary with `<0x00>..<0xFF>` byte fallback) and
serializes a fast `tokenizers.Tokenizer` JSON asset without requiring the
`sentencepiece` C++ extension at preparation time.
"""

from __future__ import annotations

import struct
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

_TYPE_NORMAL = 1
_TYPE_UNKNOWN = 2
_TYPE_CONTROL = 3
_TYPE_USER_DEFINED = 4
_TYPE_UNUSED = 5
_TYPE_BYTE = 6


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7


def _skip_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"unsupported SentencePiece protobuf wire type {wire_type}")


def parse_sentencepiece_pieces(model_path: str | Path) -> list[tuple[str, float, int]]:
    """Extract `(piece, score, piece_type)` records from a SentencePiece `.model` file."""
    data = Path(model_path).read_bytes()
    pos = 0
    pieces: list[tuple[str, float, int]] = []
    while pos < len(data):
        tag, pos = _read_varint(data, pos)
        field_num, wire_type = tag >> 3, tag & 7
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(data, pos)
            sub = data[pos : pos + length]
            pos += length
            spos = 0
            piece_str = ""
            score = 0.0
            ptype = _TYPE_NORMAL
            while spos < len(sub):
                stag, spos = _read_varint(sub, spos)
                sfield, swire = stag >> 3, stag & 7
                if sfield == 1 and swire == 2:
                    slen, spos = _read_varint(sub, spos)
                    piece_str = sub[spos : spos + slen].decode("utf-8")
                    spos += slen
                elif sfield == 2 and swire == 5:
                    score = struct.unpack("<f", sub[spos : spos + 4])[0]
                    spos += 4
                elif sfield == 3 and swire == 0:
                    ptype, spos = _read_varint(sub, spos)
                else:
                    spos = _skip_field(sub, spos, swire)
            pieces.append((piece_str, float(score), int(ptype)))
        else:
            pos = _skip_field(data, pos, wire_type)
    if not pieces:
        raise ValueError(f"no SentencePiece vocabulary entries found in {model_path}")
    return pieces


def build_moshi_tokenizer_json(model_path: str | Path) -> str:
    """Build a Hugging Face `tokenizer.json` string from Moshi's `tokenizer_spm_32k_3.model`."""
    pieces = parse_sentencepiece_pieces(model_path)
    unk_id = 0
    has_byte_fallback = False
    vocab: list[tuple[str, float]] = []
    special_tokens: list[tuple[int, str]] = []

    for idx, (piece, score, ptype) in enumerate(pieces):
        if ptype == _TYPE_UNKNOWN:
            unk_id = idx
            vocab.append((piece, 0.0))
            special_tokens.append((idx, piece))
        elif ptype in (_TYPE_CONTROL, _TYPE_USER_DEFINED):
            vocab.append((piece, 0.0))
            special_tokens.append((idx, piece))
        elif ptype == _TYPE_BYTE:
            has_byte_fallback = True
            vocab.append((piece, 0.0))
        elif ptype == _TYPE_UNUSED:
            vocab.append((piece, 0.0))
        else:
            vocab.append((piece, score))

    tok = Tokenizer(models.Unigram(vocab, unk_id=unk_id, byte_fallback=has_byte_fallback))
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    dec_steps = [decoders.Replace("▁", " ")]
    if has_byte_fallback:
        dec_steps.append(decoders.ByteFallback())
    dec_steps.extend([decoders.Fuse(), decoders.Strip(content=" ", left=1, right=0)])
    tok.decoder = decoders.Sequence(dec_steps)

    # Register control/unknown tokens at their exact vocabulary indices without shifting IDs.
    for _idx, content in special_tokens:
        tok.add_special_tokens([AddedToken(content, special=True)])
    return tok.to_str()
