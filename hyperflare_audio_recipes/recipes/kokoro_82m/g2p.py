# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable grapheme-to-phoneme helper for Kokoro-82M IPA phoneme input.

Kokoro-82M consumes Misaki/IPA phoneme strings drawn from its 178-symbol
vocabulary (`config.json["vocab"]`), including uppercase diphthong and flap
codes (`A` = eɪ, `I` = aɪ, `O` = oʊ, `Q` = əʊ, `T` = ɾ, `W` = aʊ, `Y` = ɔɪ)
and primary/secondary stress prefixes (`ˈ`, `ˌ`). This module converts
markdown pronunciation overrides (`[Kokoro](/kˈOkəɹO/)`) and plain ASCII English
prose into Kokoro IPA symbols without requiring `misaki` or `espeak-ng` on the
host, while preserving already-phonemized IPA strings verbatim.
"""

from __future__ import annotations

import re

# Symbols present strictly in phonemized Kokoro IPA input rather than plain ASCII English prose.
_IPA_MARKER_CHARS = frozenset(
    "ˈˌːɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔʰʲ↓→↗↘ᵻᵊᵝʣʥʦʨ\u0303\uab67"
)

_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(/([^/]+)/\)")
_TOKEN_RE = re.compile(r"[A-Za-z']+|\d+|[^\w\s]", re.UNICODE)

# High-frequency English lexicon mapped directly to American English Kokoro/Misaki IPA.
_EN_US_LEXICON: dict[str, str] = {
    "a": "ə",
    "about": "əbˈWt",
    "across": "əkɹˈɔs",
    "after": "ˈæftɚ",
    "again": "əɡˈɛn",
    "ai": "ˌAˈI",
    "all": "ˈɔl",
    "also": "ˈɔlsO",
    "always": "ˈɔlwAz",
    "am": "æm",
    "an": "ən",
    "and": "ænd",
    "any": "ˈɛni",
    "apache": "əpˈæʧi",
    "api": "ˌApˌiˈI",
    "architecture": "ˈɑɹkɪtˌɛkʧɚ",
    "are": "ɑɹ",
    "around": "əɹˈWnd",
    "as": "æz",
    "at": "æt",
    "audio": "ˈɔdiO",
    "back": "bˈæk",
    "be": "bi",
    "because": "bɪkˈɔz",
    "been": "bˈɪn",
    "before": "bɪfˈɔɹ",
    "being": "bˈiɪŋ",
    "benchmark": "bˈɛnʧmˌɑɹk",
    "best": "bˈɛst",
    "better": "bˈɛTɚ",
    "between": "bɪtwˈin",
    "both": "bˈOθ",
    "but": "bʌt",
    "by": "bI",
    "can": "kæn",
    "capital": "kˈæpɪTəl",
    "captured": "kˈæpʧɚd",
    "cloud": "klˈWd",
    "code": "kˈOd",
    "comparable": "kˈɑmpəɹəbəl",
    "compute": "kəmpjˈut",
    "core": "kˈɔɹ",
    "cost": "kˈɔst",
    "could": "kʊd",
    "cuda": "kˈudə",
    "data": "dˈATə",
    "day": "dˈA",
    "decode": "dɪkˈOd",
    "delivers": "dɪlˈɪvɚz",
    "deployed": "dɪplˈYd",
    "despite": "dɪspˈIt",
    "did": "dɪd",
    "do": "du",
    "does": "dʌz",
    "down": "dˈWn",
    "each": "ˈiʧ",
    "edge": "ˈɛʤ",
    "efficient": "ɪfˈɪʃənt",
    "eight": "ˈAt",
    "eighty": "ˈATi",
    "engine": "ˈɛnʤɪn",
    "english": "ˈɪŋɡlɪʃ",
    "environments": "ɪnvˈIɹənmənts",
    "even": "ˈivən",
    "every": "ˈɛvɹi",
    "example": "ɪɡzˈæmpəl",
    "fast": "fˈæst",
    "faster": "fˈæstɚ",
    "find": "fˈInd",
    "first": "fˈɜɹst",
    "five": "fˈIv",
    "flare": "flˈɛɹ",
    "for": "fɔɹ",
    "four": "fˈɔɹ",
    "france": "fɹˈæns",
    "from": "fɹʌm",
    "full": "fˈʊl",
    "generation": "ʤˌɛnɚˈAʃən",
    "get": "ɡˈɛt",
    "give": "ɡˈɪv",
    "go": "ɡˈO",
    "good": "ɡˈʊd",
    "gpu": "ʤˌipˌiˈu",
    "graph": "ɡɹˈæf",
    "graphs": "ɡɹˈæfs",
    "great": "ɡɹˈAt",
    "had": "hæd",
    "has": "hæz",
    "have": "hæv",
    "he": "hi",
    "heart": "hˈɑɹt",
    "helios": "hˈiliˌOs",
    "hello": "həlˈO",
    "help": "hˈɛlp",
    "her": "hɚ",
    "here": "hˈɪɹ",
    "high": "hˈI",
    "him": "hɪm",
    "his": "hɪz",
    "home": "hˈOm",
    "hour": "ˈWɚ",
    "how": "hˈW",
    "hundred": "hˈʌndɹəd",
    "hyperflare": "hˈIpɚflˌɛɹ",
    "i": "ˈI",
    "if": "ɪf",
    "in": "ɪn",
    "inference": "ˈɪnfɚəns",
    "into": "ˈɪntu",
    "is": "ɪz",
    "it": "ɪt",
    "its": "ɪts",
    "just": "ʤˈʌst",
    "kilohertz": "kˈɪləhˌɜɹts",
    "know": "nˈO",
    "kokoro": "kˈOkəɹO",
    "language": "lˈæŋɡwɪʤ",
    "large": "lˈɑɹʤ",
    "larger": "lˈɑɹʤɚ",
    "latency": "lˈATənsi",
    "licensed": "lˈIsənst",
    "life": "lˈIf",
    "light": "lˈIt",
    "lightweight": "lˈItwˌAt",
    "like": "lˈIk",
    "live": "lˈIv",
    "local": "lˈOkəl",
    "long": "lˈɔŋ",
    "look": "lˈʊk",
    "low": "lˈO",
    "made": "mˈAd",
    "make": "mˈAk",
    "many": "mˈɛni",
    "may": "mˈA",
    "me": "mi",
    "memory": "mˈɛməɹi",
    "million": "mˈɪljən",
    "model": "mˈɑdəl",
    "models": "mˈɑdəlz",
    "more": "mˈɔɹ",
    "morning": "mˈɔɹnɪŋ",
    "most": "mˈOst",
    "much": "mˈʌʧ",
    "must": "mˈʌst",
    "my": "mI",
    "name": "nˈAm",
    "native": "nˈATɪv",
    "natural": "nˈæʧɚəl",
    "need": "nˈid",
    "neural": "nˈʊɹəl",
    "never": "nˈɛvɚ",
    "nine": "nˈIn",
    "no": "nˈO",
    "not": "nˈɑt",
    "now": "nˈW",
    "number": "nˈʌmbɚ",
    "of": "ʌv",
    "off": "ˈɔf",
    "on": "ɑn",
    "one": "wˈʌn",
    "only": "ˈOnli",
    "open": "ˈOpən",
    "or": "ɔɹ",
    "other": "ˈʌðɚ",
    "our": "ˈWɚ",
    "out": "ˈWt",
    "over": "ˈOvɚ",
    "own": "ˈOn",
    "parameters": "pəɹˈæmɪTɚz",
    "paris": "pˈæɹɪs",
    "part": "pˈɑɹt",
    "people": "pˈipəl",
    "personal": "pˈɜɹsənəl",
    "place": "plˈAs",
    "plus": "plˈʌs",
    "point": "pˈYnt",
    "power": "pˈWɚ",
    "prefill": "pɹˈifɪl",
    "production": "pɹədˈʌkʃən",
    "projects": "pɹˈɑʤɛkts",
    "quality": "kwˈɑləTi",
    "quick": "kwˈɪk",
    "rate": "ɹˈAt",
    "read": "ɹˈid",
    "real": "ɹˈil",
    "right": "ɹˈIt",
    "run": "ɹˈʌn",
    "running": "ɹˈʌnɪŋ",
    "runtime": "ɹˈʌntˌIm",
    "said": "sˈɛd",
    "same": "sˈAm",
    "sample": "sˈæmpəl",
    "say": "sˈA",
    "second": "sˈɛkənd",
    "seconds": "sˈɛkəndz",
    "see": "sˈi",
    "server": "sˈɜɹvɚ",
    "serving": "sˈɜɹvɪŋ",
    "seven": "sˈɛvən",
    "she": "ʃi",
    "should": "ʃʊd",
    "significantly": "sɪɡnˈɪfɪkəntli",
    "six": "sˈɪks",
    "small": "smˈɔl",
    "so": "sO",
    "some": "sʌm",
    "sound": "sˈWnd",
    "speech": "spˈiʧ",
    "speed": "spˈid",
    "state": "stˈAt",
    "static": "stˈæTɪk",
    "still": "stˈɪl",
    "stream": "stɹˈim",
    "streaming": "stɹˈimɪŋ",
    "such": "sˈʌʧ",
    "sum": "sˈʌm",
    "synthesis": "sˈɪnθəsɪs",
    "system": "sˈɪstəm",
    "take": "tˈAk",
    "ten": "tˈɛn",
    "tensor": "tˈɛnsɚ",
    "test": "tˈɛst",
    "testing": "tˈɛstɪŋ",
    "text": "tˈɛkst",
    "than": "ðæn",
    "thank": "θˈæŋk",
    "that": "ðæt",
    "the": "ðə",
    "their": "ðɛɹ",
    "them": "ðɛm",
    "then": "ðɛn",
    "there": "ðɛɹ",
    "these": "ðiz",
    "they": "ðA",
    "thing": "θˈɪŋ",
    "think": "θˈɪŋk",
    "this": "ðɪs",
    "those": "ðOz",
    "three": "θɹˈi",
    "through": "θɹˈu",
    "time": "tˈIm",
    "to": "tu",
    "today": "tədˈA",
    "token": "tˈOkən",
    "tokens": "tˈOkənz",
    "too": "tˈu",
    "tts": "tˌiːtˌiːˈɛs",
    "turn": "tˈɜɹn",
    "twenty": "twˈɛnti",
    "two": "tˈu",
    "under": "ˈʌndɚ",
    "up": "ˈʌp",
    "us": "ʌs",
    "use": "jˈuz",
    "used": "jˈuzd",
    "using": "jˈuzɪŋ",
    "very": "vˈɛɹi",
    "voice": "vˈYs",
    "voices": "vˈYsɪz",
    "want": "wˈɑnt",
    "was": "wʌz",
    "water": "wˈɔTɚ",
    "way": "wˈA",
    "we": "wi",
    "weight": "wˈAt",
    "weights": "wˈAts",
    "welcome": "wˈɛlkəm",
    "well": "wˈɛl",
    "were": "wɜɹ",
    "what": "wˈʌt",
    "when": "wˈɛn",
    "where": "wˈɛɹ",
    "which": "wˈɪʧ",
    "while": "wˈIl",
    "who": "hˈu",
    "will": "wɪl",
    "with": "wɪð",
    "without": "wɪðˈWt",
    "word": "wˈɜɹd",
    "words": "wˈɜɹdz",
    "work": "wˈɜɹk",
    "world": "wˈɜɹld",
    "would": "wʊd",
    "year": "jˈɪɹ",
    "yes": "jˈɛs",
    "you": "ju",
    "your": "jɔɹ",
    "zero": "zˈɪɹO",
}

_DIGIT_WORDS = (
    "zˈɪɹO",
    "wˈʌn",
    "tˈu",
    "θɹˈi",
    "fˈɔɹ",
    "fˈIv",
    "sˈɪks",
    "sˈɛvən",
    "ˈAt",
    "nˈIn",
)

_ORTHO_RULES: tuple[tuple[str, str], ...] = (
    ("tion", "ʃən"),
    ("sion", "ʒən"),
    ("ture", "ʧɚ"),
    ("ough", "O"),
    ("igh", "I"),
    ("tch", "ʧ"),
    ("dge", "ʤ"),
    ("ch", "ʧ"),
    ("sh", "ʃ"),
    ("th", "θ"),
    ("ph", "f"),
    ("wh", "w"),
    ("ck", "k"),
    ("ng", "ŋ"),
    ("qu", "kw"),
    ("ee", "i"),
    ("ea", "i"),
    ("oo", "u"),
    ("ou", "W"),
    ("ow", "O"),
    ("oi", "Y"),
    ("oy", "Y"),
    ("ai", "A"),
    ("ay", "A"),
    ("au", "ɔ"),
    ("aw", "ɔ"),
    ("er", "ɚ"),
    ("ir", "ɜɹ"),
    ("ur", "ɜɹ"),
    ("ar", "ɑɹ"),
    ("or", "ɔɹ"),
)

_CHAR_TO_IPA: dict[str, str] = {
    "a": "æ",
    "b": "b",
    "c": "k",
    "d": "d",
    "e": "ɛ",
    "f": "f",
    "g": "ɡ",
    "h": "h",
    "i": "ɪ",
    "j": "ʤ",
    "k": "k",
    "l": "l",
    "m": "m",
    "n": "n",
    "o": "ɑ",
    "p": "p",
    "q": "k",
    "r": "ɹ",
    "s": "s",
    "t": "t",
    "u": "ʌ",
    "v": "v",
    "w": "w",
    "x": "ks",
    "y": "j",
    "z": "z",
}

_VOWELS_IPA = frozenset("AEIOQWYɑɐɒæɔəɚɛɜɨɪɯøœʊʌaeiouy")


def is_phoneme_string(text: str) -> bool:
    """Return True when `text` already contains Kokoro IPA stress or phoneme symbols."""
    return any(ch in _IPA_MARKER_CHARS for ch in text)


def _fallback_word_to_ipa(word: str) -> str:
    w = word.lower().strip("'")
    if not w:
        return ""
    if w in _EN_US_LEXICON:
        return _EN_US_LEXICON[w]
    # Silent terminal 'e' in CVCe words (e.g. "rate", "mode", "line").
    silent_e = (
        len(w) >= 4
        and w.endswith("e")
        and w[-2] not in "aeiouy"
        and w[-3] in "aeiou"
        and not w.endswith(("le", "re", "ce", "ge", "se", "ve", "ze"))
    )
    long_map = {"a": "A", "e": "i", "i": "I", "o": "O", "u": "u"}
    body = w[:-1] if silent_e else w

    out: list[str] = []
    idx = 0
    n = len(body)
    while idx < n:
        if silent_e and idx == n - 2 and body[idx] in long_map:
            out.append(long_map[body[idx]])
            idx += 1
            continue
        matched = False
        for pat, rep in _ORTHO_RULES:
            if body.startswith(pat, idx):
                out.append(rep)
                idx += len(pat)
                matched = True
                break
        if matched:
            continue
        ch = body[idx]
        if idx + 1 < n and body[idx + 1] == ch and ch not in "aeiou":
            out.append(_CHAR_TO_IPA.get(ch, ""))
            idx += 2
            continue
        if ch == "y" and idx == n - 1 and n > 2:
            out.append("i")
        elif ch == "c" and idx + 1 < n and body[idx + 1] in "eiy":
            out.append("s")
        else:
            out.append(_CHAR_TO_IPA.get(ch, ""))
        idx += 1

    joined = "".join(out)
    # Place primary stress `ˈ` before the first vowel nucleus when absent.
    for pos, ch in enumerate(joined):
        if ch in _VOWELS_IPA:
            return joined[:pos] + "ˈ" + joined[pos:]
    return joined


def phonemize_text(text: str, *, language: str = "en-us") -> str:
    """Convert English text or `[word](/ipa/)` annotations into Kokoro IPA symbols.

    Strings that already contain Kokoro IPA phoneme or stress characters are
    returned unchanged after expanding any `[word](/ipa/)` markdown spans.
    """
    del language  # Rule-based fallback targets Kokoro's primary English IPA inventory.
    if not text:
        return ""

    # Preserve explicit `[word](/ipa/)` overrides by replacing them with placeholders first.
    overrides: list[str] = []

    def _stash(match: re.Match[str]) -> str:
        overrides.append(match.group(2))
        return f" __IPAOVR{len(overrides) - 1}__ "

    staged = _MARKDOWN_LINK_RE.sub(_stash, text)
    raw_without_placeholders = re.sub(r"__IPAOVR\d+__", "", staged)
    if is_phoneme_string(raw_without_placeholders):
        for idx, ipa in enumerate(overrides):
            staged = staged.replace(f" __IPAOVR{idx}__ ", ipa).replace(f"__IPAOVR{idx}__", ipa)
        return re.sub(r"\s+", " ", staged).strip()

    # Tokenize words, numbers, and punctuation into Kokoro's IPA inventory.
    parts: list[str] = []
    pos = 0
    placeholder_re = re.compile(r"__IPAOVR(\d+)__")
    for seg in re.split(r"(__IPAOVR\d+__)", staged):
        m = placeholder_re.fullmatch(seg)
        if m is not None:
            parts.append(overrides[int(m.group(1))])
            continue
        for tok_match in _TOKEN_RE.finditer(seg):
            tok = tok_match.group(0)
            if tok.isdigit():
                parts.append(" ".join(_DIGIT_WORDS[int(d)] for d in tok))
            elif tok[0].isalpha() or tok[0] == "'":
                ipa_word = _fallback_word_to_ipa(tok)
                if ipa_word:
                    parts.append(ipa_word)
            elif tok in ";:,.!?—…\"()“”":
                if parts and parts[-1] not in ("(", "“", "\""):
                    parts[-1] = parts[-1] + tok
                else:
                    parts.append(tok)
            elif tok == "-" and parts:
                parts[-1] = parts[-1] + "—"
    del pos
    return " ".join(p for p in parts if p).strip()
