# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-TTS-12Hz-0.6B-Base recipe declaration.

Imports no GPU or PyTorch modules so CLI help, resolution, and memory planning
run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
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
MAX_REF_AUDIO_SECONDS = 10
MAX_REF_AUDIO_SAMPLES = STREAM_SPEC.sample_rate * MAX_REF_AUDIO_SECONDS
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

# Exact safetensors bytes in Qwen/Qwen3-TTS-12Hz-0.6B-Base (1,829,344,272 B model.safetensors +
# 682,293,092 B speech_tokenizer/model.safetensors) and retained GPU weight bytes after dropping
# the unused speech-tokenizer encoder.
_STORED_BYTES = 2_511_637_364
_DEVICE_BYTES = 2_285_398_916


@dataclass(frozen=True)
class Qwen3TtsParameters(RecipeParameters):
    """Preparation parameters for single-GPU Qwen3-TTS-12Hz-0.6B-Base."""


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
    """Prepare captured INIT, PREFILL, and DECODE graphs for Qwen3-TTS-12Hz."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Qwen3-TTS preparation supports one local GPU")
    del compile_forwards, kernel_cache
    return prepare_model(
        snapshot,
        PreparationConfig(retain_graphs=bool(retain_graphs)),
        progress=progress,
        core_storage=core_storage,
    )


def usage(prepared):
    """Report single-rank device memory usage after preparation."""
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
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
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES,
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
