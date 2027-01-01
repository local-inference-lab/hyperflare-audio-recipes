# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniCPM-o 5.5 24 kHz zero-shot voice-cloning speech synthesis recipe declaration.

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
from ignition.parameters import ParameterScope, RecipeParameters, param

from hyperflare_audio_recipes.parameters import AudioStreamSpec

SAMPLE_RATE = 24_000
MAX_OUT_SAMPLES = 32 * 480  # 15_360 samples (up to 32 mel frames @ 480 samples/frame)
STREAM_SPEC = AudioStreamSpec(sample_rate=SAMPLE_RATE, channels=1, samples_per_step=MAX_OUT_SAMPLES)
PAGE_TOKENS = 64
MAX_CONTEXT_TOKENS = 4_096
PREFILL_CHUNK_TOKENS = 512
MAX_REF_AUDIO_SECONDS = 15
MAX_REF_AUDIO_SAMPLES = SAMPLE_RATE * MAX_REF_AUDIO_SECONDS  # 360_000 samples (covers 14.52 s ref_audio_en.wav)
CHUNK_SPEECH_TOKENS = 8  # 8 S3 tokens (320 ms) synthesized per decode_1 step
# Each decode_1 step commits 1 logical chunk (= 8 S3 speech tokens = 320 ms);
# 4 chunks/input token + 8 chunks offset = 1.28 s/input token + 2.56 s headroom.
DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN = 4
DEFAULT_MAX_TOKENS_OFFSET = 8
DEFAULT_FEATURE_SLOTS = 8
DEFAULT_MAX_CONCURRENCY = 4
MAX_CONCURRENCY_LIMIT = 8
SPEECH_LANGUAGES = ("en", "zh")
DEFAULT_SPEECH_LANGUAGE = "en"
PINNED_DEFAULT_VOICE_REPO = "malaiwah/MiniCPM-o-5_5-FLARE"
PINNED_DEFAULT_VOICE_REVISION = "a63490f57e09a42cf13aa1d173b6f3fd6fbb2883"
PINNED_DEFAULT_VOICE_FILENAME = "assets/default_ref_24k.wav"

# Indexed safetensors bytes across all 16 shards of openbmb/MiniCPM-o-5_5 and retained GPU weight
# bytes for the speech synthesis subsystem (BF16 MiniCPMTtsTalker + FP32 CampPlusSpeakerEncoder +
# FP32 S3TokenizerV2GPU + BF16 CausalMaskedDiffWithXvec + FP32/FP64 CausalHiFTGenerator +
# FP32 built-in default reference voice prompt conditioning).
_STORED_BYTES = 71_889_658_276
_DEVICE_BYTES = 1_709_505_400


@dataclass(frozen=True)
class MiniCPMTtsParameters(RecipeParameters):
    """Preparation parameters for single-GPU multi-stream MiniCPM-o 5.5 speech synthesis."""

    max_concurrency: int = field(
        default=DEFAULT_MAX_CONCURRENCY,
        metadata=RecipeParameters.__dataclass_fields__["max_concurrency"].metadata,
    )
    max_concurrency_limit: int = MAX_CONCURRENCY_LIMIT
    prefill_chunk: int = field(
        default=PREFILL_CHUNK_TOKENS,
        metadata=RecipeParameters.__dataclass_fields__["prefill_chunk"].metadata,
    )
    default_voice_wav: str = param(
        "",
        flag="--default-voice-wav",
        group="speech conditioning",
        metavar="PATH",
        manifest_key="default_voice_wav",
        dict_key="default_voice_wav",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="pinned MiniCPM-o 5.5 default reference WAV",
        help="optional path to a custom 24 kHz/16 kHz mono WAV baked in as the built-in default voice when ref_audio is omitted",
        status_label=lambda v: f"default voice {v}" if v else None,
    )

    def __post_init__(self) -> None:
        if type(self.max_concurrency) is not int or not 1 <= self.max_concurrency <= self.max_concurrency_limit:
            raise ValueError(
                f"MiniCPM-o 5.5 max_concurrency must lie in [1, {self.max_concurrency_limit}], got {self.max_concurrency!r}"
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
    """Prepare captured INIT, AUDIO_ENCODE, PREFILL, and DECODE graphs for MiniCPM-o 5.5 TTS."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("MiniCPM-o 5.5 speech preparation supports one local GPU")
    del compile_forwards, kernel_cache
    params = getattr(plan, "parameters", None)
    if not isinstance(params, MiniCPMTtsParameters):
        params = RECIPE.parameters
    return prepare_model(
        snapshot,
        PreparationConfig(
            parameters=params,
            prefill_chunk=params.prefill_chunk,
            max_active=params.max_concurrency,
            retain_graphs=bool(retain_graphs),
        ),
        progress=progress,
        core_storage=core_storage,
    )


def usage(prepared):
    """Report single-rank device memory usage after preparation."""
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="minicpm_o_5_5_speech",
    served_model_name="MiniCPM-o-5_5-Speech",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=0.7,
        top_k=20,
        top_p=0.8,
        repetition_penalty=1.05,
    ),
    checkpoints=(
        Checkpoint(
            alias="minicpm-o-5.5-speech",
            repository="openbmb/MiniCPM-o-5_5",
            revision="b2edea784972888c43d42ce5c76d97ea5814d4b9",
            architecture="MiniCPMO",
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES,
        ),
    ),
    context=MAX_CONTEXT_TOKENS,
    page_tokens=PAGE_TOKENS,
    parameters=MiniCPMTtsParameters(),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                # Per-slot rolling Conformer + 10-step DiT streaming caches, HiFT ring state, and request metadata.
                state_row_bytes=66 * 1024 * 1024,
                page_bytes=20 * 2 * 12 * 64 * PAGE_TOKENS * 2,
            )
        }
    ),
)
