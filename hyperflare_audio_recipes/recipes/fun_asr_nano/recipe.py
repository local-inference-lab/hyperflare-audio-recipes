# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fun-ASR-Nano-2512 recipe declaration.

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
    SamplingRange,
)
from ignition.parameters import RecipeParameters

ASR_SAMPLE_RATE = 16_000
ASR_CHANNELS = 1
ASR_MAX_DURATION_S = 30
ASR_MAX_SAMPLES = ASR_SAMPLE_RATE * ASR_MAX_DURATION_S
PAGE_TOKENS = 64
MAX_CONTEXT_TOKENS = 1_024
PREFILL_CHUNK_TOKENS = 512

# Deterministic Fun-ASR-Nano-2512 prompt template for /v1/audio/transcriptions.
# Computes exact SANM + LFR (m=7, n=6) + 3x downsampling audio token count from
# post-resample audio_samples and sample_rate, and maps optional language hints
# to the model's trained prompt suffix.
FUNASR_PROMPT_TEMPLATE = (
    "{%- set win_raw = (sample_rate * 25) // 1000 -%}"
    "{%- set win = audio_samples if audio_samples < win_raw else win_raw -%}"
    "{%- set win = 2 if win < 2 else win -%}"
    "{%- set shift_raw = (sample_rate * 10) // 1000 -%}"
    "{%- set shift = 1 if shift_raw < 1 else shift_raw -%}"
    "{%- set mel = (1 + (audio_samples - win) // shift) if audio_samples >= win else 1 -%}"
    "{%- set n = (mel + 5) // 6 -%}"
    "{%- set n = 1 if n < 1 else n -%}"
    "{%- set n = (n + 1) // 2 -%}"
    "{%- set n = (n + 1) // 2 -%}"
    "{%- set n = (n + 1) // 2 -%}"
    "{%- set n = 1 if n < 1 else n -%}"
    "{%- set lang = (language | lower) if language else '' -%}"
    "{%- if lang == '' or lang == 'zh' or lang == 'cn' or lang == 'chinese' -%}"
    "{%- set lang_suffix = '' -%}"
    "{%- elif lang == 'en' or lang == 'english' -%}"
    "{%- set lang_suffix = '成英文' -%}"
    "{%- elif lang == 'ja' or lang == 'jp' or lang == 'japanese' -%}"
    "{%- set lang_suffix = '成日文' -%}"
    "{%- else -%}"
    "{%- set lang_suffix = '成' + language -%}"
    "{%- endif -%}"
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n语音转写{{ lang_suffix }}：{{ '<|object_ref_start|>' * n }}<|im_end|>\n"
    "<|im_start|>assistant{{ '\n' }}"
)

# Checkpoint safetensors (~1.6 GB BF16: 70-layer SANM encoder + 2-layer adaptor + Qwen3-0.6B decoder).
_STORED_BYTES = 1_600_000_000
_DEVICE_BYTES = 1_650_000_000


@dataclass(frozen=True)
class FunAsrNanoParameters(RecipeParameters):
    """Preparation parameters for single-GPU Fun-ASR-Nano-2512."""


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
    """Prepare captured AUDIO_ENCODE, INIT, PREFILL, and DECODE graphs for Fun-ASR-Nano-2512."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Fun-ASR-Nano preparation supports one local GPU")
    del compile_forwards, kernel_cache, retain_graphs
    return prepare_model(snapshot, PreparationConfig(), progress=progress, core_storage=core_storage)


def usage(prepared):
    """Report single-rank device memory usage after preparation."""
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="fun_asr_nano",
    served_model_name="FunAudioLLM/Fun-ASR-Nano-2512-hf",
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
        },
    ),
    checkpoints=(
        Checkpoint(
            alias="fun-asr-nano-2512",
            repository="FunAudioLLM/Fun-ASR-Nano-2512-hf",
            revision="main",
            architecture="FunAsrNanoForConditionalGeneration",
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES,
            served_model_name="FunAudioLLM/Fun-ASR-Nano-2512-hf",
        ),
    ),
    context=MAX_CONTEXT_TOKENS,
    page_tokens=PAGE_TOKENS,
    parameters=FunAsrNanoParameters(
        max_concurrency=1,
        max_concurrency_limit=1,
        prefill_chunk=PREFILL_CHUNK_TOKENS,
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    speculation_study=False,
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=64 * 1024,
                page_bytes=28 * 2 * 8 * 128 * PAGE_TOKENS * 2,
                graph_bytes=256 << 20,
            )
        }
    ),
    plain_ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=64 * 1024,
                page_bytes=28 * 2 * 8 * 128 * PAGE_TOKENS * 2,
                graph_bytes=256 << 20,
            )
        }
    ),
)
