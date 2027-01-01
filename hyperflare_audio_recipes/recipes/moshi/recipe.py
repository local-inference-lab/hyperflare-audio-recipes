# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kyutai Moshi (moshiko-pytorch-bf16) 24 kHz 12.5 Hz speech/duplex recipe declaration.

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
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    param,
)

from hyperflare_audio_recipes.parameters import AudioStreamSpec

SAMPLE_RATE = 24_000
FRAME_RATE_HZ = 12.5
SAMPLES_PER_FRAME = 1_920  # 80 ms @ 24 kHz
STREAM_SPEC = AudioStreamSpec(
    sample_rate=SAMPLE_RATE,
    channels=1,
    samples_per_step=SAMPLES_PER_FRAME,
)

PAGE_TOKENS = 64
# 3,000-frame model sliding window rounded up to 47 * 64 = 3,008 paged KV slots (~240.6 s @ 12.5 Hz).
MAX_CONTEXT_FRAMES = 3_008
MIMI_CONTEXT_FRAMES = 250  # 25 Hz internal Mimi transformer context (20 s)
MAX_REF_AUDIO_SAMPLES = 15 * SAMPLE_RATE  # 15.0 s @ 24 kHz = 360,000 samples
MAX_USER_FRAMES = 188  # ceil(360,000 / 1,920) + 1 = 15.04 s @ 12.5 Hz
DEFAULT_FEATURE_SLOTS = 8
DEFAULT_MAX_CONCURRENCY = 4
MAX_CONCURRENCY_LIMIT = 8
DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN = 8
DEFAULT_MAX_TOKENS_OFFSET = 96
TEXT_EOS_TOKEN_ID = 2  # </s>
TEXT_PAD_TOKEN_ID = 3  # <pad>
TEXT_EPD_TOKEN_ID = 0  # <unk>/epd
ACTIVE_AUDIO_CODEBOOKS = 8  # 1 semantic + 7 acoustic Mimi RVQ codebooks per stream
TOTAL_AUDIO_STREAMS = 16  # 8 assistant + 8 user codebooks
TEXT_VOCAB_SIZE = 32_000
AUDIO_CARDINALITY = 2_048
DELAYS = (0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1)

# Exact safetensors bytes in kyutai/moshiko-pytorch-bf16@2bfc9ae6e89079a5cc7ed2a68436010d91a3d289
# (model.safetensors 15,375,500,136 B + tokenizer-e351c8d8-checkpoint125.safetensors 384,644,900 B).
_STORED_BYTES = 15_760_145_036
# Retained GPU weight bytes after dropping unused Mimi RVQ codebooks 8..31 (BF16 default; ~8.84 GiB under mxfp8).
_DEVICE_BYTES_BF16 = 15_705_421_824
_DEVICE_BYTES_MXFP8 = 9_487_613_952
_VALID_QUANTIZATIONS = ("bf16", "mxfp8")


@dataclass(frozen=True)
class MoshiParameters(RecipeParameters):
    """Preparation parameters for single-GPU multi-stream Moshi 24 kHz speech and duplex cores."""

    max_concurrency: int = field(
        default=DEFAULT_MAX_CONCURRENCY,
        metadata=RecipeParameters.__dataclass_fields__["max_concurrency"].metadata,
    )
    max_concurrency_limit: int = MAX_CONCURRENCY_LIMIT
    prefill_chunk: int = field(
        default=64,
        metadata=RecipeParameters.__dataclass_fields__["prefill_chunk"].metadata,
    )
    quantization: str = param(
        "bf16",
        flag="--quantization",
        choices=_VALID_QUANTIZATIONS,
        scope=ParameterScope.TARGET_WEIGHT,
        group="capacity and compression",
        help="Temporal Transformer linear weight precision",
    )

    def __post_init__(self) -> None:
        if type(self.max_concurrency) is not int or not 1 <= self.max_concurrency <= self.max_concurrency_limit:
            raise ValueError(
                f"Moshi max_concurrency must lie in [1, {self.max_concurrency_limit}], got {self.max_concurrency!r}"
            )
        if self.quantization not in _VALID_QUANTIZATIONS:
            raise ValueError(
                f"unsupported Moshi quantization {self.quantization!r}; expected one of {_VALID_QUANTIZATIONS}"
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
    """Prepare CUDA-graph-captured Mimi + Temporal + DepFormer runtime modules."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Moshi preparation supports one local GPU")
    del compile_forwards
    params = getattr(plan, "parameters", None)
    if not isinstance(params, MoshiParameters):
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
    name="moshiko_pytorch_bf16",
    served_model_name="Moshiko-BF16",
    prepare=prepare,
    usage=usage,
    # Verified from Kyutai Moshi model card and LMGen defaults (audio temp=0.8, top_k=250, no top_p cutoff).
    sampling_defaults=SamplingDefaults(
        temperature=0.8,
        top_p=1.0,
        top_k=250,
    ),
    checkpoints=(
        Checkpoint(
            alias="moshiko-pytorch-bf16",
            repository="kyutai/moshiko-pytorch-bf16",
            revision="2bfc9ae6e89079a5cc7ed2a68436010d91a3d289",
            architecture="MoshiLM",
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES_BF16,
            online_quantized_device_bytes=MappingProxyType({"mxfp8": _DEVICE_BYTES_MXFP8}),
        ),
    ),
    context=MAX_CONTEXT_FRAMES,
    page_tokens=PAGE_TOKENS,
    parameters=MoshiParameters(),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                # Per-slot 32-layer 3,008-frame BF16 Temporal ring KV (1,504 MiB) + Mimi FP32 streaming conv/KV + scratch.
                state_row_bytes=32 * 2 * 32 * MAX_CONTEXT_FRAMES * 128 * 2 + 20 * 1024 * 1024,
                page_bytes=1024,
                graph_bytes=2 * (1 << 30),
            )
        }
    ),
)
