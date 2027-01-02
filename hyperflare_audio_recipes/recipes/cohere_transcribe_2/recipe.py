# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Cohere Transcribe 2 (2B and Nano) multilingual ASR recipe declarations.

Imports no GPU, PyTorch, Transformers, Triton, b12x, or safetensors modules so
CLI help, checkpoint resolution, and memory planning run offline without a CUDA
runtime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from ignition.components.capacity import batch_capacities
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

COHERE_SAMPLE_RATE = 16_000
COHERE_CHANNELS = 1
COHERE_MAX_DURATION_S = 35
COHERE_MIN_SAMPLES = 16
COHERE_MAX_SAMPLES = COHERE_SAMPLE_RATE * COHERE_MAX_DURATION_S
COHERE_N_FFT = 512
COHERE_WIN_LENGTH = 400
COHERE_HOP_LENGTH = 160
COHERE_MIN_SIGNAL_MEL_FRAMES = 2
COHERE_MIN_SIGNAL_SAMPLES = COHERE_MIN_SIGNAL_MEL_FRAMES * COHERE_HOP_LENGTH
COHERE_NUM_MEL_BINS = 128
COHERE_PREEMPHASIS = 0.97
COHERE_SUBSAMPLING_FACTOR = 8
COHERE_MAX_MEL_FRAMES = COHERE_MAX_SAMPLES // COHERE_HOP_LENGTH
# Three stride-2, kernel-3, padding-1 convolution stages map 3,500 mel frames
# as 3500 -> 1750 -> 875 -> 438 encoder frames.
COHERE_MAX_ENCODER_FRAMES = 438

PAGE_TOKENS = 64
# 64 KiB slabs allow Helios to alias all STATE_ROWS slots onto KV_PAGES backing
# and align Selene host-cache offload transfers.
KV_PAGE_BYTES = 64 * 1024
# Matches generation_config.json max_length across both checkpoint sizes.
MAX_GENERATION_TOKENS = 512
# Nine 64-token pages hold 5 host prompt tokens, 1 in-graph prepended
# decoder_start_token_id, and up to 512 generated tokens.
MAX_CONTEXT_TOKENS = 576
PREFILL_CHUNK_TOKENS = 64
MAX_PREFILL_CHUNK_TOKENS = MAX_CONTEXT_TOKENS - PAGE_TOKENS
DEFAULT_MAX_CONCURRENCY = 8
MAX_CONCURRENCY_LIMIT = 16
DEFAULT_FEATURE_SLOTS = 16
# At 35 s, ceil(35 * 14) + 16 = 506 generated tokens, so 6 prefix + 506 = 512.
DEFAULT_MAX_TOKENS_PER_SECOND = 14
DEFAULT_MAX_TOKENS_OFFSET = 16

COHERE_VOCAB_SIZE = 16_384
PAD_TOKEN_ID = 2
EOS_TOKEN_ID = 3
BOS_TOKEN_ID = 4
PNC_TOKEN_ID = 5
STARTOFCONTEXT_TOKEN_ID = 7
UNKLANG_TOKEN_ID = 21
VERBATIM_TOKEN_ID = 221
CLEAN_TOKEN_ID = 222
DECODER_START_TOKEN_ID = 13_764

COHERE_LANGUAGES: tuple[str, ...] = (
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)
# Empty default selects <|unklang|> (auto language detection) when the request
# omits a language, matching processor_config.json.
COHERE_DEFAULT_LANGUAGE = ""

COHERE_PROMPT_TEMPLATE = (
    "{%- set mode = (prompt | lower) if prompt else 'verbatim' -%}"
    "<|startofcontext|><|startoftranscript|><|pnc|>"
    "{%- if mode == 'clean' -%}<|clean|>{%- else -%}<|verbatim|>{%- endif -%}"
    "{%- if language -%}<|{{ language | lower }}|>{%- else -%}<|unklang|>{%- endif -%}"
)

_STORED_BYTES_2B = 4_294_823_566
# Post-BatchNorm-folding BF16 bytes across all 1,648 resident 2B parameters.
_DEVICE_BYTES_2B = 4_251_808_768
_STORED_BYTES_NANO = 912_147_414
# Post-BatchNorm-folding BF16 bytes across all 832 resident Nano parameters.
_DEVICE_BYTES_NANO = 885_000_192


def mel_frame_count(num_samples: int) -> int:
    """Return the number of hop-aligned mel frames for a 16 kHz waveform length."""
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}")
    return num_samples // COHERE_HOP_LENGTH


def subsampled_frame_count(
    mel_frames: int,
    *,
    kernel_size: int = 3,
    stride: int = 2,
    num_layers: int = 3,
) -> int:
    """Return encoder frame count after symmetric-padded strided convolutions."""
    if mel_frames <= 0:
        return 0
    if kernel_size <= 0 or stride <= 0 or num_layers < 0:
        raise ValueError(
            "kernel_size and stride must be positive and num_layers must be non-negative"
        )
    padding = (kernel_size - 1) // 2
    frames = mel_frames
    for _ in range(num_layers):
        frames = (frames + 2 * padding - kernel_size) // stride + 1
        if frames <= 0:
            return 0
    return frames


def max_generated_tokens_for_duration(duration_s: float, *, prompt_tokens: int = 5) -> int:
    """Return the Helios default transcription token budget for a clip duration."""
    remaining = min(max(MAX_CONTEXT_TOKENS - max(prompt_tokens, 0), 1), 4096)
    if DEFAULT_MAX_TOKENS_PER_SECOND == 0 and DEFAULT_MAX_TOKENS_OFFSET == 0:
        return remaining
    scaled = max(math.ceil(duration_s * DEFAULT_MAX_TOKENS_PER_SECOND), 0)
    return min(max(scaled + DEFAULT_MAX_TOKENS_OFFSET, 1), remaining)


def decode_batch_capacities(max_active: int) -> tuple[int, ...]:
    """Return sorted decode graph batch capacities covering ``1`` through ``max_active``."""
    if type(max_active) is not int or not 1 <= max_active <= MAX_CONCURRENCY_LIMIT:
        raise ValueError(
            f"max_active must be an integer in [1, {MAX_CONCURRENCY_LIMIT}], got {max_active!r}"
        )
    batches = [b for b in batch_capacities(max_active) if b <= max_active]
    if max_active not in batches:
        batches.append(max_active)
    return tuple(sorted(batches))


@dataclass(frozen=True)
class CohereTranscribe2Parameters(RecipeParameters):
    """Preparation parameters for single-GPU Cohere Transcribe 2 runtime cores."""

    max_concurrency: int = field(
        default=DEFAULT_MAX_CONCURRENCY,
        metadata=RecipeParameters.__dataclass_fields__["max_concurrency"].metadata,
    )
    max_concurrency_limit: int = MAX_CONCURRENCY_LIMIT
    prefill_chunk: int = param(
        PREFILL_CHUNK_TOKENS,
        flag="--prefill-chunk-size",
        group="capacity and compression",
        metavar="N",
        value_type=int,
        min_value=PAGE_TOKENS,
        max_value=MAX_PREFILL_CHUNK_TOKENS,
        multiple_of=PAGE_TOKENS,
        manifest_key="prefill_chunk",
        scope=ParameterScope.DEPLOYMENT,
        repro_always=True,
        bare_default_label="see MODEL --help",
        help="most prompt tokens per prefill step",
    )

    def __post_init__(self) -> None:
        if (
            type(self.max_concurrency_limit) is not int
            or not 1 <= self.max_concurrency_limit <= MAX_CONCURRENCY_LIMIT
        ):
            raise ValueError(
                "Cohere Transcribe 2 requires max_concurrency_limit in "
                f"[1, {MAX_CONCURRENCY_LIMIT}], got {self.max_concurrency_limit!r}"
            )
        if (
            type(self.max_concurrency) is not int
            or not 1 <= self.max_concurrency <= self.max_concurrency_limit
        ):
            raise ValueError(
                "Cohere Transcribe 2 requires max_concurrency in "
                f"[1, {self.max_concurrency_limit}], got {self.max_concurrency!r}"
            )
        if (
            type(self.prefill_chunk) is not int
            or not (PAGE_TOKENS <= self.prefill_chunk <= MAX_PREFILL_CHUNK_TOKENS)
            or self.prefill_chunk % PAGE_TOKENS != 0
        ):
            raise ValueError(
                f"prefill_chunk must be a multiple of {PAGE_TOKENS} in "
                f"[{PAGE_TOKENS}, {MAX_PREFILL_CHUNK_TOKENS}], got {self.prefill_chunk!r}"
            )

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        """Scale graph capture pool estimate with concurrency, prefill chunk, and variant."""
        is_2b = context.recipe is not None and context.recipe.name == "cohere_transcribe_2_2b"
        per_stream_pool = (24 if is_2b else 12) * 1024 * 1024
        prefill_extra = ((self.prefill_chunk - PAGE_TOKENS) // PAGE_TOKENS) * 32 * 1024 * 1024
        return replace(
            costs,
            graph_bytes=costs.graph_bytes + self.max_concurrency * per_stream_pool + prefill_extra,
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
    """Prepare captured graphs for a single-GPU Cohere Transcribe 2 runtime core."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Cohere Transcribe 2 preparation supports one local GPU")
    del compile_forwards
    params = getattr(plan, "parameters", None)
    if not isinstance(params, CohereTranscribe2Parameters):
        params = CohereTranscribe2Parameters()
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


SAMPLING_DEFAULTS = SamplingDefaults(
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
)


def _make_recipe(
    *,
    name: str,
    served_model_name: str,
    alias: str,
    repository: str,
    revision: str,
    stored_bytes: int,
    device_bytes: int,
    decoder_layers: int,
) -> Recipe:
    # Per-slot fixed BF16 self-attention K/V cache (with sacrificial position) plus request state.
    self_kv_slot_bytes = 2 * decoder_layers * 4 * (MAX_CONTEXT_TOKENS + 1) * 128 * 2
    # Fixed DEFAULT_FEATURE_SLOTS BF16 cross-attention K/V cache across encoder frames.
    cross_kv_fixed_bytes = (
        DEFAULT_FEATURE_SLOTS * 2 * decoder_layers * 8 * COHERE_MAX_ENCODER_FRAMES * 128 * 2
    )
    return Recipe(
        name=name,
        served_model_name=served_model_name,
        prepare=prepare,
        usage=usage,
        sampling_defaults=SAMPLING_DEFAULTS,
        checkpoints=(
            Checkpoint(
                alias=alias,
                repository=repository,
                revision=revision,
                architecture="CohereAsrV2ForConditionalGeneration",
                stored_bytes=stored_bytes,
                device_bytes=device_bytes,
                served_model_name=served_model_name,
            ),
        ),
        context=MAX_CONTEXT_TOKENS,
        page_tokens=PAGE_TOKENS,
        parameters=CohereTranscribe2Parameters(),
        ranks=MappingProxyType(
            {
                1: RankCosts(
                    # Live self-KV plus one cohere_state_layout StateStorage row (self-KV, cursor,
                    # consumed count, FP32 logits, flags, and 256-byte alignment padding).
                    state_row_bytes=2 * self_kv_slot_bytes + 512 * 1024,
                    # Exact nominal kv_pages allocation stride in bootstrap.py.
                    page_bytes=KV_PAGE_BYTES,
                    # Fixed cross-KV cache plus base CUDA graph capture pool and static audio buffers.
                    graph_bytes=cross_kv_fixed_bytes + 320 * 1024 * 1024,
                )
            }
        ),
    )


RECIPE_2B = _make_recipe(
    name="cohere_transcribe_2_2b",
    served_model_name="Cohere Transcribe 2",
    alias="cohere-transcribe-2-2b",
    repository="CohereLabs/cohere-transcribe-2.0",
    revision="e7a14c47621a0b2f905fe22e42f601ac0e218201",
    stored_bytes=_STORED_BYTES_2B,
    device_bytes=_DEVICE_BYTES_2B,
    decoder_layers=8,
)

RECIPE_NANO = _make_recipe(
    name="cohere_transcribe_2_nano",
    served_model_name="Cohere Transcribe 2 Nano",
    alias="cohere-transcribe-2-nano",
    repository="CohereLabs/cohere-transcribe-2.0-nano",
    revision="d99838e261282b5198596c33d7a106ca66230ff0",
    stored_bytes=_STORED_BYTES_NANO,
    device_bytes=_DEVICE_BYTES_NANO,
    decoder_layers=4,
)
