# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kokoro-82M (`hexgrad/Kokoro-82M`) 24 kHz neural TTS recipe declaration.

Imports no GPU or PyTorch modules so CLI help, resolution, and memory planning
run offline without a CUDA runtime.
"""

from __future__ import annotations

import struct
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
SAMPLES_PER_MEL_FRAME = 600  # 25 ms @ 24 kHz (40 Hz duration grid)
SAMPLES_PER_STEP = 2_400  # 100 ms @ 24 kHz (4 mel frames per decode step)
STREAM_SPEC = AudioStreamSpec(
    sample_rate=SAMPLE_RATE,
    channels=1,
    samples_per_step=SAMPLES_PER_STEP,
)

VOCAB_SIZE = 178
PAD_TOKEN_ID = 0
UNK_TOKEN_ID = 7
EOS_TOKEN_ID = 8

MAX_PHONEME_TOKENS = 510
MAX_MODEL_TOKENS = 512  # [0, *phonemes[:510], 0]
PREFILL_CHUNK_TOKENS = 512
MAX_MEL_FRAMES = 2_400  # 60.0 s @ 40 Hz = 1,440,000 samples per acoustic pass (600 chunks of 100 ms)
MAX_WAVEFORM_SAMPLES = MAX_MEL_FRAMES * SAMPLES_PER_MEL_FRAME
MAX_TOTAL_WAVEFORM_SAMPLES = 2 * MAX_WAVEFORM_SAMPLES  # 120.0 s @ 24 kHz = 2,880,000 samples per slot

PAGE_TOKENS = 64
# 2,560 tokens (40 pages of 64) supports multi-chunk prefill_512 prompts plus >= 1,200 100 ms decode chunks (120.0 s).
MAX_CONTEXT_TOKENS = 2_560
MAX_REF_AUDIO_SAMPLES = SAMPLE_RATE  # 1.0 s @ 24 kHz marker/reference audio window
DEFAULT_FEATURE_SLOTS = 64
DEFAULT_MAX_CONCURRENCY = 8
MAX_CONCURRENCY_LIMIT = 32

SPEED_DEFAULT = 1.0
SPEED_MIN = 0.5
SPEED_MAX = 2.0

LANGUAGES: tuple[str, ...] = (
    "en-us",
    "en-gb",
    "es",
    "fr",
    "hi",
    "it",
    "ja",
    "pt-br",
    "zh",
)
DEFAULT_LANGUAGE = "en-us"

# Complete 54-voice style inventory shipped in hexgrad/Kokoro-82M/voices/*.pt.
PRESET_VOICES: tuple[str, ...] = (
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_heart",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
    "ef_dora",
    "em_alex",
    "em_santa",
    "ff_siwis",
    "hf_alpha",
    "hf_beta",
    "hm_omega",
    "hm_psi",
    "if_sara",
    "im_nicola",
    "jf_alpha",
    "jf_gongitsune",
    "jf_nezumi",
    "jf_tebukuro",
    "jm_kumo",
    "pf_dora",
    "pm_alex",
    "pm_santa",
    "zf_xiaobei",
    "zf_xiaoni",
    "zf_xiaoxiao",
    "zf_xiaoyi",
    "zm_yunjian",
    "zm_yunxi",
    "zm_yunxia",
    "zm_yunyang",
)
DEFAULT_VOICE = "af_heart"
DEFAULT_VOICE_INDEX = PRESET_VOICES.index(DEFAULT_VOICE)

LANGUAGE_DEFAULT_VOICES: MappingProxyType[str, str] = MappingProxyType(
    {
        "en-us": "af_heart",
        "en-gb": "bf_emma",
        "es": "ef_dora",
        "fr": "ff_siwis",
        "hi": "hf_alpha",
        "it": "if_sara",
        "ja": "jf_alpha",
        "pt-br": "pf_dora",
        "zh": "zf_xiaobei",
    }
)
LANGUAGE_DEFAULT_VOICE_INDICES: tuple[int, ...] = tuple(
    PRESET_VOICES.index(LANGUAGE_DEFAULT_VOICES[lang]) for lang in LANGUAGES
)

# Sub-audible 8-sample (-48 dBFS, 0.33 ms) signed-16-bit WAV prefix encoding
# preset voice indices 0..53 losslessly across Helios VoiceStore 16-bit WAV storage.
PRESET_MAGIC_I16: tuple[int, ...] = (17, -29, 43, -59, 71, -83, 97)
PRESET_STEP_I16 = 16
PRESET_BASE_I16 = 101


def resolve_preset_voice_index(voice: str | int) -> int:
    """Resolve a preset voice name (such as `'af_heart'`) or integer index (`0..53`)."""
    if isinstance(voice, bool):
        raise TypeError("voice must be a preset name or integer index, not bool")
    if isinstance(voice, int):
        if not 0 <= voice < len(PRESET_VOICES):
            raise ValueError(f"preset voice index {voice} out of range 0..{len(PRESET_VOICES) - 1}")
        return voice
    key = voice.strip().lower()
    try:
        return PRESET_VOICES.index(key)
    except ValueError as exc:
        raise ValueError(f"unknown Kokoro-82M preset voice {voice!r}") from exc


def preset_signature_i16(voice: str | int) -> tuple[int, ...]:
    """Return the 8 signed-16-bit PCM prefix samples encoding `voice` (`0..53`)."""
    idx = resolve_preset_voice_index(voice)
    return (*PRESET_MAGIC_I16, -(PRESET_BASE_I16 + idx * PRESET_STEP_I16))


def preset_voice_wav_bytes(
    voice: str | int,
    *,
    sample_rate: int = SAMPLE_RATE,
    num_samples: int = 16,
) -> bytes:
    """Encode a 16-sample 24 kHz mono PCM16 WAV marker for Helios `/v1/audio/voices` registration."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if num_samples < 16:
        raise ValueError("Helios VoiceStore requires at least 16 samples per WAV")
    sig = preset_signature_i16(voice)
    samples = list(sig) + [0] * (num_samples - len(sig))
    pcm_bytes = struct.pack(f"<{len(samples)}h", *samples)
    data_size = len(pcm_bytes)
    byte_rate = sample_rate * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM integer
        1,  # mono
        sample_rate,
        byte_rate,
        2,  # block align
        16,  # bits per sample
        b"data",
        data_size,
    )
    return header + pcm_bytes


# Exact stored tensor bytes in hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987
# (kokoro-v1_0.pth 327,212,226 B + 54 voices/*.pt files 28,264,709 B) and retained GPU weight bytes
# after folding weight_norm pairs and dropping unused bert.pooler.
_STORED_BYTES = 355_476_935
_DEVICE_BYTES_BF16 = 299_705_468
_DEVICE_BYTES_MXFP8 = 279_433_340
_VALID_QUANTIZATIONS = ("bf16", "mxfp8")


@dataclass(frozen=True)
class KokoroParameters(RecipeParameters):
    """Preparation parameters for single-GPU multi-stream Kokoro-82M 24 kHz TTS cores."""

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
        help="Linear projection weight precision (bf16 or b12x blockscaled mxfp8)",
    )

    def __post_init__(self) -> None:
        if type(self.max_concurrency) is not int or not 1 <= self.max_concurrency <= self.max_concurrency_limit:
            raise ValueError(
                f"Kokoro-82M max_concurrency must lie in [1, {self.max_concurrency_limit}], got {self.max_concurrency!r}"
            )
        if self.quantization not in _VALID_QUANTIZATIONS:
            raise ValueError(
                f"unsupported Kokoro quantization {self.quantization!r}; expected one of {_VALID_QUANTIZATIONS}"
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
    """Prepare CUDA-graph-captured AUDIO_ENCODE, INIT, PREFILL, and DECODE graphs for Kokoro-82M."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Kokoro-82M preparation supports one local GPU")
    del compile_forwards
    params = getattr(plan, "parameters", None)
    if not isinstance(params, KokoroParameters):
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
    name="kokoro_82m",
    served_model_name="Kokoro-82M",
    prepare=prepare,
    usage=usage,
    # Deterministic chunk-progression token selection; acoustic excitation uses request `seed`.
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=1.0,
        top_k=1,
    ),
    checkpoints=(
        Checkpoint(
            alias="kokoro-82m",
            repository="hexgrad/Kokoro-82M",
            revision="f3ff3571791e39611d31c381e3a41a3af07b4987",
            architecture="KModel",
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES_BF16,
            online_quantized_device_bytes=MappingProxyType({"mxfp8": _DEVICE_BYTES_MXFP8}),
        ),
    ),
    context=MAX_CONTEXT_TOKENS,
    page_tokens=PAGE_TOKENS,
    parameters=KokoroParameters(),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=12 * 1024 * 1024,
                page_bytes=1024,
                graph_bytes=768 * 1024 * 1024,
            )
        }
    ),
)
