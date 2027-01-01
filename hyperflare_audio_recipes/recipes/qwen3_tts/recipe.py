# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-TTS-12Hz-0.6B-Base and Qwen3-TTS-12Hz-1.7B-Base recipe declarations.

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
)
from ignition.parameters import RecipeParameters

from hyperflare_audio_recipes.parameters import AudioStreamSpec

STREAM_SPEC = AudioStreamSpec(sample_rate=24_000, channels=1, samples_per_step=1_920)
PAGE_TOKENS = 64
MAX_CONTEXT_TOKENS = 4_096
PREFILL_CHUNK_TOKENS = 512
MAX_REF_AUDIO_SECONDS = 10
MAX_REF_AUDIO_SAMPLES = STREAM_SPEC.sample_rate * MAX_REF_AUDIO_SECONDS

MAX_CONTEXT_TOKENS_1B7 = 2_048
PREFILL_CHUNK_TOKENS_1B7 = 512
MAX_REF_AUDIO_SECONDS_1B7 = 30
MAX_REF_AUDIO_SAMPLES_1B7 = STREAM_SPEC.sample_rate * MAX_REF_AUDIO_SECONDS_1B7

DEFAULT_FEATURE_SLOTS = 16
DEFAULT_MAX_CONCURRENCY = 4
MAX_CONCURRENCY_LIMIT = 8

DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN = 16
DEFAULT_MAX_TOKENS_OFFSET = 32

LANGUAGES = (
    "chinese",
    "english",
    "german",
    "italian",
    "portuguese",
    "spanish",
    "japanese",
    "korean",
    "french",
    "russian",
)

# Canonical 9 preset speakers from Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice.
PRESET_SPEAKERS = (
    "aiden",
    "dylan",
    "eric",
    "ono_anna",
    "ryan",
    "serena",
    "sohee",
    "uncle_fu",
    "vivian",
)
# Dialect overrides when synthesizing Chinese with Beijing/Sichuan preset speakers.
PRESET_DIALECT_IDS = (
    0,     # aiden
    2074,  # dylan -> beijing_dialect
    2062,  # eric -> sichuan_dialect
    0,     # ono_anna
    0,     # ryan
    0,     # serena
    0,     # sohee
    0,     # uncle_fu
    0,     # vivian
)
# Sub-audible 8-sample (-48 dBFS, 0.33 ms) signed-16-bit WAV header tag identifying
# seeded preset voice WAVs across 16-bit PCM round-trips in Helios VoiceStore.
PRESET_MAGIC_I16 = (17, -29, 43, -59, 71, -83, 97)


def preset_signature_i16(preset_index: int) -> tuple[int, ...]:
    """Return the 8 signed-16-bit PCM prefix samples encoding `preset_index` (`0..8`)."""
    if not 0 <= preset_index < len(PRESET_SPEAKERS):
        raise ValueError(f"preset_index {preset_index} out of range 0..{len(PRESET_SPEAKERS) - 1}")
    return (*PRESET_MAGIC_I16, -(101 + preset_index * 4))


# Exact safetensors bytes in Qwen/Qwen3-TTS-12Hz-0.6B-Base (1,829,344,272 B model.safetensors +
# 682,293,092 B speech_tokenizer/model.safetensors) and retained GPU weight bytes.
_STORED_BYTES_0B6 = 2_511_637_364
_DEVICE_BYTES_0B6 = 2_285_398_916

# Exact safetensors bytes in Qwen/Qwen3-TTS-12Hz-1.7B-Base (3,857,413,744 B model.safetensors +
# 682,293,092 B speech_tokenizer/model.safetensors) and retained GPU weight bytes including
# the 16-codebook Mimi speech-tokenizer encoder for full ICL voice cloning.
_STORED_BYTES_1B7 = 4_539_706_836
_DEVICE_BYTES_1B7 = 4_503_539_716


@dataclass(frozen=True)
class Qwen3TtsParameters(RecipeParameters):
    """Preparation parameters for single-GPU multi-stream Qwen3-TTS-12Hz runtime cores."""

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
                f"Qwen3-TTS max_concurrency must lie in [1, {self.max_concurrency_limit}], got {self.max_concurrency!r}"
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
    """Prepare captured AUDIO_ENCODE, INIT, PREFILL, and DECODE graphs for Qwen3-TTS-12Hz-0.6B-Base."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Qwen3-TTS preparation supports one local GPU")
    del compile_forwards
    params = getattr(plan, "parameters", None)
    if not isinstance(params, Qwen3TtsParameters):
        params = RECIPE_0B6.parameters
    return prepare_model(
        snapshot,
        PreparationConfig(
            parameters=params,
            prefill_chunk=params.prefill_chunk,
            max_context=max(512, params.prefill_chunk),
            max_active=params.max_concurrency,
            kernel_cache=kernel_cache,
            retain_graphs=bool(retain_graphs),
            enable_icl=False,
        ),
        progress=progress,
        core_storage=core_storage,
    )


def prepare_1b7(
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
    """Prepare captured AUDIO_ENCODE (ECAPA + Mimi ICL), INIT, PREFILL, and DECODE graphs for Qwen3-TTS-12Hz-1.7B-Base."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Qwen3-TTS preparation supports one local GPU")
    del compile_forwards
    params = getattr(plan, "parameters", None)
    if not isinstance(params, Qwen3TtsParameters):
        params = RECIPE_1B7.parameters
    return prepare_model(
        snapshot,
        PreparationConfig(
            parameters=params,
            prefill_chunk=params.prefill_chunk,
            max_context=max(MAX_CONTEXT_TOKENS_1B7, params.prefill_chunk),
            max_active=params.max_concurrency,
            max_ref_audio_samples=MAX_REF_AUDIO_SAMPLES_1B7,
            enable_icl=True,
            model_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            served_model_name=RECIPE_1B7.served_model_name,
            kernel_cache=kernel_cache,
            retain_graphs=bool(retain_graphs),
        ),
        progress=progress,
        core_storage=core_storage,
    )


def usage(prepared):
    """Report single-rank device memory usage after preparation."""
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE_0B6 = Recipe(
    name="qwen3_tts_0b6_base",
    served_model_name="Qwen3-TTS-12Hz-0.6B-Base",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=0.9,
        top_k=50,
        top_p=1.0,
        repetition_penalty=1.05,
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3-tts-0.6b-base",
            repository="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            revision="5d83992436eae1d760afd27aff78a71d676296fc",
            architecture="Qwen3TTSForConditionalGeneration",
            stored_bytes=_STORED_BYTES_0B6,
            device_bytes=_DEVICE_BYTES_0B6,
        ),
    ),
    context=MAX_CONTEXT_TOKENS,
    page_tokens=PAGE_TOKENS,
    parameters=Qwen3TtsParameters(),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=64 * 1024,
                page_bytes=28 * 2 * 8 * 128 * PAGE_TOKENS * 2,
            )
        }
    ),
)

RECIPE_1B7 = Recipe(
    name="qwen3_tts_1b7_base",
    served_model_name="Qwen3-TTS-12Hz-1.7B-Base",
    prepare=prepare_1b7,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=0.9,
        top_k=50,
        top_p=1.0,
        repetition_penalty=1.05,
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3-tts-1.7b-base",
            repository="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            revision="fd4b254389122332181a7c3db7f27e918eec64e3",
            architecture="Qwen3TTSForConditionalGeneration",
            stored_bytes=_STORED_BYTES_1B7,
            device_bytes=_DEVICE_BYTES_1B7,
        ),
    ),
    context=MAX_CONTEXT_TOKENS_1B7,
    page_tokens=PAGE_TOKENS,
    parameters=Qwen3TtsParameters(prefill_chunk=PREFILL_CHUNK_TOKENS_1B7),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=64 * 1024,
                page_bytes=28 * 2 * 8 * 128 * PAGE_TOKENS * 2,
            )
        }
    ),
)

RECIPE = RECIPE_0B6
