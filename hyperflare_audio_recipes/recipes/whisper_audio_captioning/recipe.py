# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable recipe declaration for `cahya/whisper-large-turbo-audio-captioning-v1.0` (`Apache-2.0`).

Reuses the CUDA-graph-safe 32-encoder / 4-decoder `whisper_turbo` execution
pipeline (`AUDIO_ENCODE`, `INIT`, `PREFILL`, `DECODE`) with default language
set to `"english"` (`generation_config.json` `"language": "english"`) for
non-speech environmental audio scene captioning over `POST /v1/audio/transcriptions`.
"""

from __future__ import annotations

from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    Recipe,
    SamplingDefaults,
    SamplingRange,
)

from ..whisper_turbo.recipe import (
    MAX_CONTEXT_TOKENS,
    PAGE_TOKENS,
    WHISPER_MAX_SOURCE_POSITIONS,
    WhisperTurboParameters,
    usage,
)

# Exact model.safetensors bytes in cahya/whisper-large-turbo-audio-captioning-v1.0@87506c6c32008eea7041a35fe30fefdafb8e65fe
# (3,235,581,408 B FP32; 1,617,756,160 B resident BF16; 906,690,560 B resident b12x blockscaled MXFP8).
_CAPTIONING_STORED_BYTES = 3_235_581_408
_CAPTIONING_DEVICE_BYTES_BF16 = 1_617_756_160
_CAPTIONING_DEVICE_BYTES_MXFP8 = 906_690_560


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
    """Prepare captured AUDIO_ENCODE, INIT, PREFILL, and DECODE graphs for Whisper audio captioning."""
    from ..whisper_turbo.bootstrap import PreparationConfig
    from ..whisper_turbo.bootstrap import prepare as prepare_whisper

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Whisper audio captioning preparation supports one local GPU")
    del compile_forwards
    params = getattr(plan, "parameters", None)
    if not isinstance(params, WhisperTurboParameters):
        params = RECIPE.parameters
    return prepare_whisper(
        snapshot,
        PreparationConfig(
            parameters=params,
            prefill_chunk=params.prefill_chunk,
            max_active=params.max_concurrency,
            kernel_cache=kernel_cache,
            retain_graphs=bool(retain_graphs),
            model_id="cahya/whisper-large-turbo-audio-captioning-v1.0",
            served_model_name=RECIPE.served_model_name,
            alias_prefix="whisper-large-turbo-audio-captioning-v1.0",
            default_language="english",
        ),
        progress=progress,
        core_storage=core_storage,
    )


RECIPE = Recipe(
    name="whisper_large_turbo_audio_captioning_v1_0",
    served_model_name="cahya/whisper-large-turbo-audio-captioning-v1.0",
    prepare=prepare,
    usage=usage,
    # Verified against cahya/whisper-large-turbo-audio-captioning-v1.0 generation_config.json (greedy English captioning).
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
            alias="whisper-large-turbo-audio-captioning-v1.0",
            repository="cahya/whisper-large-turbo-audio-captioning-v1.0",
            revision="87506c6c32008eea7041a35fe30fefdafb8e65fe",
            architecture="WhisperForAudioCaptioning",
            stored_bytes=_CAPTIONING_STORED_BYTES,
            device_bytes=_CAPTIONING_DEVICE_BYTES_BF16,
            online_quantized_device_bytes={"mxfp8": _CAPTIONING_DEVICE_BYTES_MXFP8},
            served_model_name="cahya/whisper-large-turbo-audio-captioning-v1.0",
        ),
    ),
    context=MAX_CONTEXT_TOKENS,
    page_tokens=PAGE_TOKENS,
    parameters=WhisperTurboParameters(),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=2 * 4 * 20 * WHISPER_MAX_SOURCE_POSITIONS * 64 * 2 + 64 * 1024,
                page_bytes=4 * 2 * 20 * 64 * PAGE_TOKENS * 2,
            )
        }
    ),
)
