# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Whisper large-v3-turbo multilingual ASR and speech-translation recipe declaration.

Imports no GPU, PyTorch, Transformers, Triton, or b12x modules so CLI help,
checkpoint resolution, and memory planning run offline without a CUDA runtime.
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
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    param,
)

WHISPER_SAMPLE_RATE = 16_000
WHISPER_CHANNELS = 1
WHISPER_MAX_DURATION_S = 30
WHISPER_MAX_SAMPLES = WHISPER_SAMPLE_RATE * WHISPER_MAX_DURATION_S  # 480,000
WHISPER_N_FFT = 400
WHISPER_HOP_LENGTH = 160
WHISPER_NUM_MEL_BINS = 128
WHISPER_MAX_MEL_FRAMES = WHISPER_MAX_SAMPLES // WHISPER_HOP_LENGTH  # 3,000
WHISPER_MAX_SOURCE_POSITIONS = 1_500
WHISPER_MAX_TARGET_POSITIONS = 448

PAGE_TOKENS = 64
MAX_CONTEXT_TOKENS = 448  # 7 * 64, matching Whisper max_target_positions
PREFILL_CHUNK_TOKENS = 448
DEFAULT_FEATURE_SLOTS = 16
DEFAULT_MAX_CONCURRENCY = 8
MAX_CONCURRENCY_LIMIT = 16

WHISPER_VOCAB_SIZE = 51_866
ENDOFTEXT_TOKEN_ID = 50_257
STARTOFTRANSCRIPT_TOKEN_ID = 50_258
FIRST_LANGUAGE_TOKEN_ID = 50_259
LAST_LANGUAGE_TOKEN_ID = 50_358
TRANSLATE_TOKEN_ID = 50_359
TRANSCRIBE_TOKEN_ID = 50_360
STARTOFLM_TOKEN_ID = 50_361
STARTOFPREV_TOKEN_ID = 50_362
NOSPEECH_TOKEN_ID = 50_363
NOTIMESTAMPS_TOKEN_ID = 50_364

# All 100 language codes and full names in exact Whisper token ID order 50259..50358.
WHISPER_LANGUAGE_PAIRS: tuple[tuple[str, str], ...] = (
    ("en", "english"),
    ("zh", "chinese"),
    ("de", "german"),
    ("es", "spanish"),
    ("ru", "russian"),
    ("ko", "korean"),
    ("fr", "french"),
    ("ja", "japanese"),
    ("pt", "portuguese"),
    ("tr", "turkish"),
    ("pl", "polish"),
    ("ca", "catalan"),
    ("nl", "dutch"),
    ("ar", "arabic"),
    ("sv", "swedish"),
    ("it", "italian"),
    ("id", "indonesian"),
    ("hi", "hindi"),
    ("fi", "finnish"),
    ("vi", "vietnamese"),
    ("he", "hebrew"),
    ("uk", "ukrainian"),
    ("el", "greek"),
    ("ms", "malay"),
    ("cs", "czech"),
    ("ro", "romanian"),
    ("da", "danish"),
    ("hu", "hungarian"),
    ("ta", "tamil"),
    ("no", "norwegian"),
    ("th", "thai"),
    ("ur", "urdu"),
    ("hr", "croatian"),
    ("bg", "bulgarian"),
    ("lt", "lithuanian"),
    ("la", "latin"),
    ("mi", "maori"),
    ("ml", "malayalam"),
    ("cy", "welsh"),
    ("sk", "slovak"),
    ("te", "telugu"),
    ("fa", "persian"),
    ("lv", "latvian"),
    ("bn", "bengali"),
    ("sr", "serbian"),
    ("az", "azerbaijani"),
    ("sl", "slovenian"),
    ("kn", "kannada"),
    ("et", "estonian"),
    ("mk", "macedonian"),
    ("br", "breton"),
    ("eu", "basque"),
    ("is", "icelandic"),
    ("hy", "armenian"),
    ("ne", "nepali"),
    ("mn", "mongolian"),
    ("bs", "bosnian"),
    ("kk", "kazakh"),
    ("sq", "albanian"),
    ("sw", "swahili"),
    ("gl", "galician"),
    ("mr", "marathi"),
    ("pa", "punjabi"),
    ("si", "sinhala"),
    ("km", "khmer"),
    ("sn", "shona"),
    ("yo", "yoruba"),
    ("so", "somali"),
    ("af", "afrikaans"),
    ("oc", "occitan"),
    ("ka", "georgian"),
    ("be", "belarusian"),
    ("tg", "tajik"),
    ("sd", "sindhi"),
    ("gu", "gujarati"),
    ("am", "amharic"),
    ("yi", "yiddish"),
    ("lo", "lao"),
    ("uz", "uzbek"),
    ("fo", "faroese"),
    ("ht", "haitian creole"),
    ("ps", "pashto"),
    ("tk", "turkmen"),
    ("nn", "nynorsk"),
    ("mt", "maltese"),
    ("sa", "sanskrit"),
    ("lb", "luxembourgish"),
    ("my", "myanmar"),
    ("bo", "tibetan"),
    ("tl", "tagalog"),
    ("mg", "malagasy"),
    ("as", "assamese"),
    ("tt", "tatar"),
    ("haw", "hawaiian"),
    ("ln", "lingala"),
    ("ha", "hausa"),
    ("ba", "bashkir"),
    ("jw", "javanese"),
    ("su", "sundanese"),
    ("yue", "cantonese"),
)

TRANSCRIPTION_LANGUAGES: tuple[str, ...] = (
    *(code for code, _ in WHISPER_LANGUAGE_PAIRS),
    *(name for _, name in WHISPER_LANGUAGE_PAIRS),
)

_JINJA_ISO_MAP = (
    "{%- set iso_map = {"
    + ", ".join(
        [
            *(f"'{code}': '{code}'" for code, _ in WHISPER_LANGUAGE_PAIRS),
            *(f"'{name}': '{code}'" for code, name in WHISPER_LANGUAGE_PAIRS),
        ]
    )
    + "} -%}"
    "{%- set raw_l = (language | lower) if language else '' -%}"
    "{%- set iso = iso_map[raw_l] if raw_l in iso_map else '' -%}"
)

WHISPER_PROMPT_TEMPLATE = (
    _JINJA_ISO_MAP
    + "{%- if prompt -%}<|startofprev|> {{ prompt }}{%- endif -%}"
    + "<|startoftranscript|>{%- if iso -%}<|{{ iso }}|>{%- endif -%}<|transcribe|>"
    + "{%- if not timestamps -%}<|notimestamps|>{%- endif -%}"
)

WHISPER_TRANSLATION_PROMPT_TEMPLATE = (
    _JINJA_ISO_MAP
    + "{%- if prompt -%}<|startofprev|> {{ prompt }}{%- endif -%}"
    + "<|startoftranscript|>{%- if iso -%}<|{{ iso }}|>{%- endif -%}<|translate|>"
    + "{%- if not timestamps -%}<|notimestamps|>{%- endif -%}"
)

# Exact model.safetensors byte count in openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9
# (1,617,824,864 B), resident BF16 weight bytes (1,617,756,160 B = 1.51 GiB), and resident weight bytes
# when all 32 encoder + 4 decoder 2D linear weights are quantized to blockscaled MXFP8 (906,690,560 B = 0.84 GiB).
_STORED_BYTES = 1_617_824_864
_DEVICE_BYTES_BF16 = 1_617_756_160
_DEVICE_BYTES_MXFP8 = 906_690_560
_VALID_QUANTIZATIONS = ("bf16", "mxfp8")


@dataclass(frozen=True)
class WhisperTurboParameters(RecipeParameters):
    """Preparation parameters for single-GPU multi-stream Whisper large-v3-turbo runtime cores."""

    max_concurrency: int = field(
        default=DEFAULT_MAX_CONCURRENCY,
        metadata=RecipeParameters.__dataclass_fields__["max_concurrency"].metadata,
    )
    max_concurrency_limit: int = MAX_CONCURRENCY_LIMIT
    prefill_chunk: int = field(
        default=PREFILL_CHUNK_TOKENS,
        metadata=RecipeParameters.__dataclass_fields__["prefill_chunk"].metadata,
    )
    quantization: str = param(
        "bf16",
        flag="--quantization",
        choices=_VALID_QUANTIZATIONS,
        scope=ParameterScope.TARGET_WEIGHT,
        group="capacity and compression",
        help="Precision for encoder and decoder 2D linear projection weights",
    )

    def __post_init__(self) -> None:
        if type(self.max_concurrency) is not int or not 1 <= self.max_concurrency <= self.max_concurrency_limit:
            raise ValueError(
                f"Whisper max_concurrency must lie in [1, {self.max_concurrency_limit}], got {self.max_concurrency!r}"
            )
        if self.quantization not in _VALID_QUANTIZATIONS:
            raise ValueError(
                f"unsupported Whisper quantization {self.quantization!r}; expected one of {_VALID_QUANTIZATIONS}"
            )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        base = super().adjust_weights_bytes(weights_bytes, context)
        if self.quantization == "mxfp8":
            return _DEVICE_BYTES_MXFP8
        return base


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
    """Prepare captured AUDIO_ENCODE, INIT, PREFILL, and DECODE graphs for Whisper large-v3-turbo."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Whisper large-v3-turbo preparation supports one local GPU")
    del compile_forwards
    params = getattr(plan, "parameters", None)
    if not isinstance(params, WhisperTurboParameters):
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
    name="whisper_large_v3_turbo",
    served_model_name="openai/whisper-large-v3-turbo",
    prepare=prepare,
    usage=usage,
    # Verified against openai/whisper-large-v3-turbo model card and generation_config.json (greedy decoding default).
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
            alias="whisper-large-v3-turbo",
            repository="openai/whisper-large-v3-turbo",
            revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
            architecture="WhisperForConditionalGeneration",
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES_BF16,
            online_quantized_device_bytes={"mxfp8": _DEVICE_BYTES_MXFP8},
            served_model_name="openai/whisper-large-v3-turbo",
        ),
    ),
    context=MAX_CONTEXT_TOKENS,
    page_tokens=PAGE_TOKENS,
    parameters=WhisperTurboParameters(),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                # Per-slot pre-projected 4-layer cross-attention K and V ([4, 20, 1500, 64] BF16 each) + request state.
                state_row_bytes=2 * 4 * 20 * WHISPER_MAX_SOURCE_POSITIONS * 64 * 2 + 64 * 1024,
                # 4 decoder layers * 2 (self K, V) * 20 heads * 64 head_dim * 64 page_tokens * 2 B (BF16).
                page_bytes=4 * 2 * 20 * 64 * PAGE_TOKENS * 2,
            )
        }
    ),
)
