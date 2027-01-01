# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""ResembleAI Chatterbox 24 kHz zero-shot voice-cloning TTS recipe declaration.

Imports no GPU or PyTorch modules so CLI help, checkpoint resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

import io
import struct
import wave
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
S3_SAMPLE_RATE = 16_000
TOKEN_RATE_HZ = 25
TOKEN_MEL_RATIO = 2
SAMPLES_PER_MEL_FRAME = 480  # 20 ms @ 24 kHz
CHUNK_SPEECH_TOKENS = 8  # 320 ms @ 25 Hz = 16 mel frames
STEADY_SAMPLES_PER_STEP = CHUNK_SPEECH_TOKENS * TOKEN_MEL_RATIO * SAMPLES_PER_MEL_FRAME  # 7,680
MAX_OUT_MEL_FRAMES = 32
MAX_OUT_SAMPLES = MAX_OUT_MEL_FRAMES * SAMPLES_PER_MEL_FRAME  # 15,360

STREAM_SPEC = AudioStreamSpec(
    sample_rate=SAMPLE_RATE,
    channels=1,
    samples_per_step=STEADY_SAMPLES_PER_STEP,
)

PAGE_TOKENS = 64
MAX_CONTEXT_TOKENS = 1_024
PREFILL_CHUNK_TOKENS = 256
MAX_UTTERANCE_SPEECH_TOKENS = 1_024

MAX_REF_AUDIO_SECONDS = 10
MAX_REF_AUDIO_SAMPLES = SAMPLE_RATE * MAX_REF_AUDIO_SECONDS  # 240,000 samples @ 24 kHz
ENC_COND_SECONDS = 6
MAX_COND_PROMPT_TOKENS = ENC_COND_SECONDS * TOKEN_RATE_HZ  # 150 tokens @ 25 Hz
MAX_DEC_PROMPT_TOKENS = MAX_REF_AUDIO_SECONDS * TOKEN_RATE_HZ  # 250 tokens @ 25 Hz
MAX_DEC_PROMPT_MELS = MAX_DEC_PROMPT_TOKENS * TOKEN_MEL_RATIO  # 500 frames @ 50 Hz
DEFAULT_FEATURE_SLOTS = 8
DEFAULT_MAX_CONCURRENCY = 4
MAX_CONCURRENCY_LIMIT = 8

DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN = 2
DEFAULT_MAX_TOKENS_OFFSET = 32

TEXT_VOCAB_SIZE = 704
SPEECH_VOCAB_SIZE = 8_194
SPEECH_CODE_VOCAB_SIZE = 6_561
STOP_TEXT_TOKEN = 0
UNK_TEXT_TOKEN = 1
SPACE_TEXT_TOKEN = 2
START_TEXT_TOKEN = 255
START_SPEECH_TOKEN = 6_561
STOP_SPEECH_TOKEN = 6_562

PERCEIVER_QUERIES = 32
PRE_LOOKAHEAD_TOKENS = 3
FLOW_LEFT_CONTEXT_TOKENS = 50
FLOW_TIMESTEPS = 10
FLOW_CFG_RATE = 0.7
MEL_CACHE_FRAMES = 8
SOURCE_CACHE_SAMPLES = MEL_CACHE_FRAMES * SAMPLES_PER_MEL_FRAME  # 3,840

DEFAULT_EXAGGERATION = 0.5
MIN_EXAGGERATION = 0.0
MAX_EXAGGERATION = 2.0

DEFAULT_CFG_WEIGHT = 0.5
MIN_CFG_WEIGHT = 0.0
MAX_CFG_WEIGHT = 2.0

# 16-sample signed-16-bit PCM signature identifying the built-in conds.pt voice
# across 16-bit WAV encoding and float32 decoding in Helios VoiceStore.
DEFAULT_VOICE_MAGIC_I16 = (
    19,
    -31,
    47,
    -61,
    73,
    -89,
    103,
    -113,
    127,
    -139,
    151,
    -163,
    179,
    -191,
    211,
    -223,
)


def default_voice_wav_bytes() -> bytes:
    """Return a 16-sample 24 kHz mono PCM16 marker WAV selecting the built-in `conds.pt` voice."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(struct.pack("<16h", *DEFAULT_VOICE_MAGIC_I16))
    return buffer.getvalue()


# Exact bytes of retained weight files in ResembleAI/chatterbox@5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18
# (ve.safetensors 5,695,784 B + t3_cfg.safetensors 2,129,653,744 B + s3gen.safetensors 1,056,484,620 B
# + conds.pt 107,374 B).
_STORED_BYTES = 3_191_941_522
# Resident GPU weight bytes: FP32 VoiceEncoder + CAMPPlus + HiFTGenerator, built-in conds.pt,
# and BF16 (1.54 GiB total) or b12x blockscaled MXFP8 (0.89 GiB total) T3 + S3Gen modules.
_DEVICE_BYTES_BF16 = 1_652_628_484
_DEVICE_BYTES_MXFP8 = 951_467_012
_VALID_QUANTIZATIONS = ("bf16", "mxfp8")


@dataclass(frozen=True)
class ChatterboxParameters(RecipeParameters):
    """Preparation parameters for single-GPU multi-stream Chatterbox 24 kHz speech synthesis cores."""

    max_concurrency: int = field(
        default=DEFAULT_MAX_CONCURRENCY,
        metadata=RecipeParameters.__dataclass_fields__["max_concurrency"].metadata,
    )
    max_concurrency_limit: int = MAX_CONCURRENCY_LIMIT
    prefill_chunk: int = field(
        default=PREFILL_CHUNK_TOKENS,
        metadata=RecipeParameters.__dataclass_fields__["prefill_chunk"].metadata,
    )
    quantization: str = param(
        "bf16",
        flag="--quantization",
        choices=_VALID_QUANTIZATIONS,
        scope=ParameterScope.TARGET_WEIGHT,
        group="capacity and compression",
        help="precision for 128-aligned 2-D linear projections in T3 and S3Gen",
    )

    def __post_init__(self) -> None:
        if type(self.max_concurrency) is not int or not 1 <= self.max_concurrency <= self.max_concurrency_limit:
            raise ValueError(
                f"Chatterbox max_concurrency must lie in [1, {self.max_concurrency_limit}], got {self.max_concurrency!r}"
            )
        if self.quantization not in _VALID_QUANTIZATIONS:
            raise ValueError(
                f"unsupported Chatterbox quantization {self.quantization!r}; expected one of {_VALID_QUANTIZATIONS}"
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
    """Prepare captured AUDIO_ENCODE, INIT, PREFILL, and DECODE graphs for Chatterbox."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Chatterbox preparation supports one local GPU")
    del compile_forwards
    params = getattr(plan, "parameters", None)
    if not isinstance(params, ChatterboxParameters):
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
    name="chatterbox",
    served_model_name="Chatterbox",
    prepare=prepare,
    usage=usage,
    # Verified from ResembleAI Chatterbox T3 inference defaults (temperature=0.8, min_p=0.05, repetition_penalty=1.2).
    sampling_defaults=SamplingDefaults(
        temperature=0.8,
        top_p=1.0,
        top_k=-1,
        min_p=0.05,
        repetition_penalty=1.2,
    ),
    checkpoints=(
        Checkpoint(
            alias="chatterbox",
            repository="ResembleAI/chatterbox",
            revision="5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
            architecture="ChatterboxTTS",
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES_BF16,
            online_quantized_device_bytes={"mxfp8": _DEVICE_BYTES_MXFP8},
        ),
    ),
    context=MAX_CONTEXT_TOKENS,
    page_tokens=PAGE_TOKENS,
    parameters=ChatterboxParameters(),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=64 * 1024,
                page_bytes=30 * 2 * 2 * 16 * 64 * PAGE_TOKENS * 2,
                graph_bytes=384 * 1024 * 1024,
            )
        }
    ),
)
