# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA Nemotron 3 Diarization (`nvidia/Nemotron-3-Diarization`) recipe declaration.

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
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    param,
)

from hyperflare_audio_recipes.parameters import AudioStreamSpec

NEMOTRON_SAMPLE_RATE = 16_000
NEMOTRON_STEP_SAMPLES = 1_280  # 80 ms @ 16 kHz = 1 Sortformer encoder frame = 8 x 10 ms output frames
NEMOTRON_INPUT_VOCABULARY = 65_536  # 16-bit PCM sample -> unsigned uint16 token ID 0..65535
NEMOTRON_NUM_SPEAKERS = 8
NEMOTRON_MAX_ENCODE_SAMPLES = 486_400  # 30.40 s @ 16 kHz = 3,040 10-ms frames
NEMOTRON_ENCODE_OUTPUT_FLOATS = 24_320  # 3,040 x 8 speakers
NEMOTRON_STREAM_RATE_HZ = 100  # 10 ms frame rate
NEMOTRON_STREAM_SAMPLES_PER_STEP = 8  # 8 x 10 ms = 80 ms per DECODE step
STREAM_SPEC = AudioStreamSpec(
    sample_rate=NEMOTRON_SAMPLE_RATE,
    channels=1,
    samples_per_step=NEMOTRON_STEP_SAMPLES,
)

STREAM_PAGE_TOKENS = 64
STREAM_MAX_CONTEXT_STEPS = 4_096  # ~327.7 s per response segment (unbounded under ignore_eos / multi-turn)

# Exact model.safetensors bytes in nvidia/Nemotron-3-Diarization@52a432672732425e4c19765b9fec9b5810e6f4ba
# (396,954,592 B FP32; 99,226,504 parameters across 417 tensors).
_STORED_BYTES = 396_954_592
_DEVICE_BYTES_BF16 = 198_453_008
_DEVICE_BYTES_MXFP8 = 103_474_960
_VALID_QUANTIZATIONS = ("bf16", "mxfp8")
_VALID_MODES = ("encode", "stream")


@dataclass(frozen=True)
class NemotronDiarizationParameters(RecipeParameters):
    """Preparation parameters for single-GPU Nemotron 3 Diarization runtime cores."""

    max_concurrency_limit: int = 32
    quantization: str = param(
        "bf16",
        flag="--quantization",
        choices=_VALID_QUANTIZATIONS,
        scope=ParameterScope.TARGET_WEIGHT,
        group="capacity and compression",
        help="Weight precision: bf16 or tower-only b12x blockscaled mxfp8 (keeping subpixel/classifier head in bf16/fp32)",
    )
    mode: str = param(
        "encode",
        flag="--mode",
        choices=_VALID_MODES,
        scope=ParameterScope.TARGET_WEIGHT,
        group="capacity and compression",
        help="Serving contract: 'encode' (/v1/embeddings 30.4 s 10-ms posteriors on flare v0.8.1) or 'stream' (/v1/realtime stateful AOSC streaming)",
    )

    def __post_init__(self) -> None:
        if self.quantization not in _VALID_QUANTIZATIONS:
            raise ValueError(
                f"unsupported Nemotron Diarization quantization {self.quantization!r}; expected one of {_VALID_QUANTIZATIONS}"
            )
        if self.mode not in _VALID_MODES:
            raise ValueError(
                f"unsupported Nemotron Diarization mode {self.mode!r}; expected one of {_VALID_MODES}"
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
    """Prepare CUDA-graph-captured ENCODE or stateful /v1/realtime DECODE graphs for Nemotron 3 Diarization."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Nemotron 3 Diarization preparation supports one local GPU")
    del compile_forwards, kernel_cache
    params = getattr(plan, "parameters", None)
    if not isinstance(params, NemotronDiarizationParameters):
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
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="nemotron_3_diarization",
    served_model_name="nvidia/Nemotron-3-Diarization",
    prepare=prepare,
    usage=usage,
    # Deterministic status/bitmask token progression in `--mode stream`; unused (`None` in server_config) in `--mode encode`.
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=1.0,
        top_k=1,
    ),
    checkpoints=(
        Checkpoint(
            alias="nemotron-3-diarization",
            repository="nvidia/Nemotron-3-Diarization",
            revision="52a432672732425e4c19765b9fec9b5810e6f4ba",
            architecture="Nemotron3DiarizationForAudioFrameClassification",
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES_BF16,
            online_quantized_device_bytes=MappingProxyType({"mxfp8": _DEVICE_BYTES_MXFP8}),
        ),
    ),
    context=NEMOTRON_MAX_ENCODE_SAMPLES,
    page_tokens=STREAM_PAGE_TOKENS,
    parameters=NemotronDiarizationParameters(max_concurrency=8),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                # ~640 KiB per active session in `--mode stream` (AOSC 264x512 + FIFO 264x512 + STFT/lookahead rings).
                state_row_bytes=1 * 1024 * 1024,
                page_bytes=1024,
            )
        }
    ),
)
