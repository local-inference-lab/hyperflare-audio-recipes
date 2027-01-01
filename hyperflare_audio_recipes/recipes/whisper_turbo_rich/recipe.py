# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable recipe declaration for Rich Whisper (`whisper-large-v3-turbo-rich`).

Pairs frozen `openai/whisper-large-v3-turbo` (`MIT`) with distilled GPU auxiliary
heads inside `AUDIO_ENCODE`:
- `TL-TR-512` (`7.23M` params, `BSD-2-Clause` Whisper-AT architecture distilled from
  `MIT`-licensed `Scicom-intl/Melati-AudioSet-EAT-Large`) over 32 encoder layers for
  527-class timed AudioSet event tagging (`6 x 5.0 s` windows per `30 s` chunk);
- 32-layer softmax-mixed SER/VAD head (`0.42M` params distilled from `Apache-2.0`
  `firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3`) for 7-class
  speech emotion recognition and continuous `[arousal, valence, dominance]`;
- Zero-parameter GPU signal prosody extraction (RMS loudness dBFS mean/range,
  autocorrelation F0 median/IQR Hz, voiced activity ratio); and
- Zero-KV-pollution `saved_prefill_logits` structured metadata token readout so ASR
  transcription preserves bit-identical `openai/whisper-large-v3-turbo` greedy/sampled
  outputs across `/v1/audio/transcriptions` and `/v1/audio/translations`.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    Recipe,
    SamplingDefaults,
    SamplingRange,
)
from ignition.parameters import ParameterScope, param

from ..whisper_turbo.recipe import (
    MAX_CONTEXT_TOKENS,
    PAGE_TOKENS,
    WHISPER_MAX_SOURCE_POSITIONS,
    WhisperTurboParameters,
    usage,
)

RICH_HEADS_REPO = "malaiwah/whisper-large-v3-turbo-rich-FLARE"
RICH_HEADS_REVISION = "6a7c673bcdaad8ddb5c930dbe3ad43d5387e2e48"
RICH_HEADS_FILENAME = "heads/rich_heads.safetensors"

# Frozen openai/whisper-large-v3-turbo (1,617,756,160 B BF16) + 7.65M BF16 auxiliary heads (15,234,676 B).
_RICH_STORED_BYTES = 1_633_059_540
_RICH_DEVICE_BYTES_BF16 = 1_632_990_836
_RICH_DEVICE_BYTES_MXFP8 = 921_925_236


@dataclass(frozen=True)
class WhisperRichParameters(WhisperTurboParameters):
    """Preparation parameters for Rich Whisper runtime cores (`bf16` or `b12x mxfp8` + optional head weights path)."""

    heads_safetensors: str = param(
        "",
        flag="--heads-safetensors",
        scope=ParameterScope.TARGET_WEIGHT,
        group="capacity and compression",
        help="Optional local path to BF16 auxiliary head weights (.safetensors); defaults to pinned HF artifact",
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
    """Prepare captured AUDIO_ENCODE (with auxiliary heads), INIT, PREFILL, and DECODE graphs."""
    from .bootstrap import RichPreparationConfig
    from .bootstrap import prepare as prepare_rich

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Whisper large-v3-turbo-rich preparation supports one local GPU")
    del compile_forwards
    params = getattr(plan, "parameters", None)
    if not isinstance(params, WhisperRichParameters):
        if isinstance(params, WhisperTurboParameters):
            params = WhisperRichParameters(
                max_concurrency=params.max_concurrency,
                quantization=params.quantization,
                prefill_chunk=params.prefill_chunk,
            )
        else:
            params = RECIPE.parameters
    return prepare_rich(
        snapshot,
        RichPreparationConfig(
            parameters=params,
            prefill_chunk=params.prefill_chunk,
            max_active=params.max_concurrency,
            kernel_cache=kernel_cache,
            retain_graphs=bool(retain_graphs),
        ),
        progress=progress,
        core_storage=core_storage,
    )


RECIPE = Recipe(
    name="whisper_large_v3_turbo_rich",
    served_model_name="openai/whisper-large-v3-turbo-rich",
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
            alias="whisper-large-v3-turbo-rich",
            repository="openai/whisper-large-v3-turbo",
            revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
            architecture="WhisperForConditionalGeneration",
            stored_bytes=_RICH_STORED_BYTES,
            device_bytes=_RICH_DEVICE_BYTES_BF16,
            online_quantized_device_bytes={"mxfp8": _RICH_DEVICE_BYTES_MXFP8},
            served_model_name="openai/whisper-large-v3-turbo-rich",
        ),
    ),
    context=MAX_CONTEXT_TOKENS,
    page_tokens=PAGE_TOKENS,
    parameters=WhisperRichParameters(),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=2 * 4 * 20 * WHISPER_MAX_SOURCE_POSITIONS * 64 * 2 + 320 * 1024,
                page_bytes=4 * 2 * 20 * 64 * PAGE_TOKENS * 2,
            )
        }
    ),
)
