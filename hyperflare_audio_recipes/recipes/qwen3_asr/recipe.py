# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-ASR-1.7B recipe declaration.

Imports no GPU or PyTorch modules so CLI help, resolution, and memory planning
run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
)
from ignition.parameters import RecipeParameters

ASR_SAMPLE_RATE = 16_000
ASR_CHANNELS = 1
ASR_MAX_DURATION_S = 30
ASR_MAX_SAMPLES = ASR_SAMPLE_RATE * ASR_MAX_DURATION_S  # 480,000
PAGE_TOKENS = 64
MAX_CONTEXT_TOKENS = 2_048
PREFILL_CHUNK_TOKENS = 1_024
DEFAULT_FEATURE_SLOTS = 16
DEFAULT_MAX_CONCURRENCY = 8
MAX_CONCURRENCY_LIMIT = 16

CANONICAL_LANGUAGES = (
    "Chinese",
    "English",
    "Cantonese",
    "Arabic",
    "German",
    "French",
    "Spanish",
    "Portuguese",
    "Indonesian",
    "Italian",
    "Korean",
    "Russian",
    "Thai",
    "Vietnamese",
    "Japanese",
    "Turkish",
    "Hindi",
    "Malay",
    "Dutch",
    "Swedish",
    "Danish",
    "Finnish",
    "Polish",
    "Czech",
    "Filipino",
    "Persian",
    "Greek",
    "Romanian",
    "Hungarian",
    "Macedonian",
)

ISO_LANGUAGE_ALIASES = (
    ("zh", "Chinese"),
    ("en", "English"),
    ("yue", "Cantonese"),
    ("ar", "Arabic"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("pt", "Portuguese"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
    ("ja", "Japanese"),
    ("tr", "Turkish"),
    ("hi", "Hindi"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("sv", "Swedish"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("pl", "Polish"),
    ("cs", "Czech"),
    ("tl", "Filipino"),
    ("fa", "Persian"),
    ("el", "Greek"),
    ("ro", "Romanian"),
    ("hu", "Hungarian"),
    ("mk", "Macedonian"),
)

TRANSCRIPTION_LANGUAGES = (*CANONICAL_LANGUAGES, *(code for code, _ in ISO_LANGUAGE_ALIASES))

_JINJA_AUDIO_COUNT = (
    "{%- set mel_raw = audio_samples // 160 -%}"
    "{%- set mel = 1 if mel_raw < 1 else (3000 if mel_raw > 3000 else mel_raw) -%}"
    "{%- set full = mel // 100 -%}"
    "{%- set rem = mel % 100 -%}"
    "{%- if rem > 0 -%}"
    "{%- set f1 = (rem - 1) // 2 + 1 -%}"
    "{%- set f2 = (f1 - 1) // 2 + 1 -%}"
    "{%- set tail = (f2 - 1) // 2 + 1 -%}"
    "{%- else -%}"
    "{%- set tail = 0 -%}"
    "{%- endif -%}"
    "{%- set n = full * 13 + tail -%}"
    "{%- set n = 1 if n < 1 else n -%}"
)

_JINJA_LANG_MAP = (
    "{%- set lang_map = {"
    + ", ".join(
        [*(f"'{name.lower()}': '{name}'" for name in CANONICAL_LANGUAGES), *(f"'{k}': '{v}'" for k, v in ISO_LANGUAGE_ALIASES)]
    )
    + "} -%}"
    "{%- set raw_l = (language | lower) if language else '' -%}"
    "{%- set canon_l = lang_map[raw_l] if raw_l in lang_map else '' -%}"
)

QWEN3_ASR_PROMPT_TEMPLATE = (
    _JINJA_AUDIO_COUNT
    + _JINJA_LANG_MAP
    + "<|im_start|>system\n{{ prompt if prompt else '' }}<|im_end|>\n"
    + "<|im_start|>user\n<|audio_start|>{{ '<|audio_pad|>' * n }}<|audio_end|><|im_end|>\n"
    + "<|im_start|>assistant\n"
    + "{% if canon_l %}language {{ canon_l }}<asr_text>{% endif %}"
)

QWEN3_ASR_TRANSLATION_PROMPT_TEMPLATE = (
    _JINJA_AUDIO_COUNT
    + "<|im_start|>system\n{{ prompt if prompt else '' }}<|im_end|>\n"
    + "<|im_start|>user\n<|audio_start|>{{ '<|audio_pad|>' * n }}<|audio_end|><|im_end|>\n"
    + "<|im_start|>assistant\nlanguage English<asr_text>"
)

# Exact safetensors bytes in Qwen/Qwen3-ASR-1.7B (2 shards = 4,698,521,512 B) and retained
# BF16 device weight bytes after tying `lm_head` to `embed_tokens` (4,075,268,992 B).
_STORED_BYTES = 4_698_521_512
_DEVICE_BYTES = 4_076_104_960


@dataclass(frozen=True)
class Qwen3AsrParameters(RecipeParameters):
    """Preparation parameters for single-GPU multi-stream Qwen3-ASR-1.7B runtime cores."""

    max_concurrency: int = field(
        default=DEFAULT_MAX_CONCURRENCY,
        metadata=RecipeParameters.__dataclass_fields__["max_concurrency"].metadata,
    )
    prefill_chunk: int = field(
        default=PREFILL_CHUNK_TOKENS,
        metadata=RecipeParameters.__dataclass_fields__["prefill_chunk"].metadata,
    )
    max_concurrency_limit: int = MAX_CONCURRENCY_LIMIT

    def __post_init__(self) -> None:
        if type(self.max_concurrency) is not int or not 1 <= self.max_concurrency <= self.max_concurrency_limit:
            raise ValueError(
                f"Qwen3-ASR max_concurrency must lie in [1, {self.max_concurrency_limit}], got {self.max_concurrency!r}"
            )


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    """Prepare captured AUDIO_ENCODE, INIT, PREFILL, and DECODE graphs for Qwen3-ASR-1.7B."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Qwen3-ASR preparation supports one local GPU")
    del compile_forwards
    params = getattr(plan, "parameters", None)
    if not isinstance(params, Qwen3AsrParameters):
        params = RECIPE.parameters
    return prepare_model(
        snapshot,
        PreparationConfig(
            parameters=params,
            prefill_chunk=params.prefill_chunk,
            max_active=params.max_concurrency,
            kernel_cache=kernel_cache,
            retain_graphs=bool(retain_graphs),
        ),
        progress=progress,
        core_storage=core_storage,
    )


def usage(prepared):
    """Report single-rank device memory usage after preparation."""
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="qwen3_asr_1b7",
    served_model_name="Qwen/Qwen3-ASR-1.7B",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=0.01,
        top_p=1.0,
        top_k=1,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        ranges={
            "temperature": SamplingRange(0.01, 2.0),
            "top_p": SamplingRange(0.1, 1.0),
            "top_k": SamplingRange(-1, 1024),
            "repetition_penalty": SamplingRange(1.0, 1.2),
        },
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3-asr-1.7b",
            repository="Qwen/Qwen3-ASR-1.7B",
            revision="7278e1e70fe206f11671096ffdd38061171dd6e5",
            architecture="Qwen3ASRForConditionalGeneration",
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES,
            served_model_name="Qwen/Qwen3-ASR-1.7B",
        ),
    ),
    context=MAX_CONTEXT_TOKENS,
    page_tokens=PAGE_TOKENS,
    parameters=Qwen3AsrParameters(),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=64 * 1024,
                page_bytes=28 * 2 * 8 * 128 * PAGE_TOKENS * 2,
            )
        }
    ),
)
