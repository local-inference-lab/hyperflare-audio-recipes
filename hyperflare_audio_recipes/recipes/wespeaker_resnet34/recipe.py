# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""WeSpeaker VoxCeleb ResNet34-LM (`pyannote/wespeaker-voxceleb-resnet34-LM`) recipe declaration.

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
)
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    param,
)

WESPEAKER_SAMPLE_RATE = 16_000
WESPEAKER_INPUT_VOCABULARY = 65_536  # 16-bit PCM sample -> unsigned uint16 token ID 0..65535
WESPEAKER_EMBEDDING_DIM = 256
DEFAULT_MAX_SAMPLES = 256_000  # 16.0 s @ 16 kHz
MIN_BUCKET_SAMPLES = 16_384  # 1.024 s @ 16 kHz

# Exact stored bytes of pyannote/wespeaker-voxceleb-resnet34-LM@837717ddb9ff5507820346191109dc79c958d614
# (pytorch_model.bin 26,645,418 B; 6,642,848 float parameters and BatchNorm2d buffers).
_STORED_BYTES = 26_645_418
# Resident GPU weight bytes after folding all 36 BatchNorm2d layers into Conv2d in FP64:
# BF16 backbone + FP32 seg_1/fbank (~15.2 MiB); MXFP8 seg_1 + lowered layer3/layer4 convs (~7.4 MiB).
_DEVICE_BYTES_BF16 = 15_960_064
_DEVICE_BYTES_MXFP8 = 7_757_824
_VALID_QUANTIZATIONS = ("bf16", "mxfp8")


def encode_pcm16_to_token_ids(pcm16_samples: list[int] | tuple[int, ...]) -> list[int]:
    """Map signed 16-bit mono 16 kHz PCM samples `[-32768, 32767]` to unsigned token IDs `[0, 65535]`."""
    return [int(s) & 0xFFFF for s in pcm16_samples]


@dataclass(frozen=True)
class WeSpeakerParameters(RecipeParameters):
    """Preparation parameters for single-GPU WeSpeaker ResNet34-LM ENCODE cores."""

    max_concurrency_limit: int = 64
    quantization: str = param(
        "bf16",
        flag="--quantization",
        choices=_VALID_QUANTIZATIONS,
        scope=ParameterScope.TARGET_WEIGHT,
        group="capacity and compression",
        help="Weight precision: bf16 or b12x blockscaled mxfp8",
    )
    max_samples: int = param(
        DEFAULT_MAX_SAMPLES,
        flag="--max-samples",
        value_type=int,
        min_value=MIN_BUCKET_SAMPLES,
        max_value=512_000,
        scope=ParameterScope.DEPLOYMENT,
        group="capacity and compression",
        help="Maximum mono 16 kHz PCM samples per item (default 256000 = 16.0 s)",
    )

    def __post_init__(self) -> None:
        if self.quantization not in _VALID_QUANTIZATIONS:
            raise ValueError(
                f"unsupported WeSpeaker quantization {self.quantization!r}; expected one of {_VALID_QUANTIZATIONS}"
            )
        if type(self.max_samples) is not int or not MIN_BUCKET_SAMPLES <= self.max_samples <= 512_000:
            raise ValueError(
                f"max_samples must be an integer in [{MIN_BUCKET_SAMPLES}, 512000], got {self.max_samples!r}"
            )
        if type(self.max_concurrency) is not int or not 1 <= self.max_concurrency <= self.max_concurrency_limit:
            raise ValueError(
                f"max_concurrency must lie in [1, {self.max_concurrency_limit}], got {self.max_concurrency!r}"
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
    """Prepare CUDA-graph-captured stateless ENCODE graphs for WeSpeaker ResNet34-LM."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("WeSpeaker ResNet34-LM preparation supports one local GPU")
    del compile_forwards, kernel_cache
    params = getattr(plan, "parameters", None)
    if not isinstance(params, WeSpeakerParameters):
        params = RECIPE.parameters
    return prepare_model(
        snapshot,
        PreparationConfig(
            parameters=params,
            max_active=params.max_concurrency,
            retain_graphs=bool(retain_graphs),
        ),
        progress=progress,
        core_storage=core_storage,
    )


def usage(prepared):
    """Report single-rank device memory usage after preparation."""
    return (RankUsage(0, prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="wespeaker_voxceleb_resnet34_lm",
    served_model_name="pyannote/wespeaker-voxceleb-resnet34-LM",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="wespeaker-voxceleb-resnet34-lm",
            repository="pyannote/wespeaker-voxceleb-resnet34-LM",
            revision="837717ddb9ff5507820346191109dc79c958d614",
            architecture="WeSpeakerResNet34",
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES_BF16,
            online_quantized_device_bytes=MappingProxyType({"mxfp8": _DEVICE_BYTES_MXFP8}),
        ),
    ),
    context=DEFAULT_MAX_SAMPLES,
    page_tokens=0,
    parameters=WeSpeakerParameters(max_concurrency=16),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=0,
                page_bytes=0,
            )
        }
    ),
)
