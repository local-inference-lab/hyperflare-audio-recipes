# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU ResembleAI Chatterbox 24 kHz TTS cores."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from ignition.components.completion import CompletionOutputs
from ignition.components.sampling import (
    AdmissionBuffers,
    DeviceRequestState,
    PreparedAdmission,
    PreparedCompletion,
    PreparedSampling,
)
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import tokenizer_settings, verified_text_asset
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import (
    declare_module_buffers,
    declare_weights,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor
from torch import Tensor, nn

from .quantization import ChatterboxMxfp8Linear
from .recipe import (
    CHUNK_SPEECH_TOKENS,
    DEFAULT_CFG_WEIGHT,
    DEFAULT_EXAGGERATION,
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_TOKENS_OFFSET,
    DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN,
    DEFAULT_VOICE_MAGIC_I16,
    ENC_COND_SECONDS,
    MAX_CFG_WEIGHT,
    MAX_COND_PROMPT_TOKENS,
    MAX_CONTEXT_TOKENS,
    MAX_DEC_PROMPT_MELS,
    MAX_DEC_PROMPT_TOKENS,
    MAX_EXAGGERATION,
    MAX_OUT_SAMPLES,
    MAX_REF_AUDIO_SAMPLES,
    MAX_UTTERANCE_SPEECH_TOKENS,
    MIN_CFG_WEIGHT,
    MIN_EXAGGERATION,
    PAGE_TOKENS,
    PERCEIVER_QUERIES,
    PREFILL_CHUNK_TOKENS,
    RECIPE,
    S3_SAMPLE_RATE,
    SAMPLE_RATE,
    SPEECH_CODE_VOCAB_SIZE,
    SPEECH_VOCAB_SIZE,
    STOP_SPEECH_TOKEN,
    ChatterboxParameters,
)
from .s3gen import (
    CausalMaskedDiffWithXvec,
    ChatterboxHiFTGenerator,
    S3GenStreamState,
)
from .t3 import (
    T3_HEAD_DIM,
    T3_HIDDEN_SIZE,
    T3_NUM_HEADS,
    T3_NUM_LAYERS,
    ChatterboxT3,
    build_llama3_rope_cache,
)
from .tokenizer import build_chatterbox_tokenizer_json
from .voice_encoder import (
    BuiltinVoiceConds,
    CampPlusSpeakerEncoder,
    KaldiFbank80,
    Resample24kTo16k,
    S3TokenizerV2GPU,
    VocoderPromptMel80,
    VoiceEncoderLSTM,
)

_SPEECH_CHAT_TEMPLATE = "{{- messages[0].content if messages else '' -}}"

declare_module_buffers("torch.nn.modules.batchnorm.BatchNorm1d", ("running_mean", "running_var"))
declare_module_buffers("torch.nn.modules.batchnorm.BatchNorm2d", ("running_mean", "running_var"))
declare_module_buffers(
    "hyperflare_audio_recipes.recipes.chatterbox.quantization.ChatterboxMxfp8Linear",
    ("values", "scale_mma"),
)
declare_module_buffers(
    "hyperflare_audio_recipes.recipes.chatterbox.voice_encoder.BuiltinVoiceConds",
    ("speaker_emb", "cond_tokens", "prompt_token", "prompt_token_len", "prompt_feat", "embedding"),
)

_DECLARED_WEIGHT_BUFFER_TYPES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    ChatterboxMxfp8Linear,
    BuiltinVoiceConds,
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU Chatterbox 24 kHz graph capture."""

    parameters: ChatterboxParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    prefill_chunk: int = PREFILL_CHUNK_TOKENS
    max_context: int = MAX_CONTEXT_TOKENS
    max_active: int = 1
    feature_slots: int = DEFAULT_FEATURE_SLOTS

    def __post_init__(self) -> None:
        if self.prefill_chunk <= 0 or self.max_context < PAGE_TOKENS or self.max_context % PAGE_TOKENS != 0:
            raise ValueError("max_context must be a positive multiple of PAGE_TOKENS and prefill_chunk positive")
        if self.prefill_chunk > self.max_context:
            raise ValueError("prefill_chunk must not exceed max_context")
        if self.max_active != 1:
            raise ValueError("Chatterbox preparation requires max_active == 1")
        if self.feature_slots < 1:
            raise ValueError("feature_slots must be positive")


@dataclass
class VoiceFeatureArena:
    """Device voice-conditioning slots populated by `AUDIO_ENCODE` and read by `PREFILL` / `DECODE`."""

    slot_populated: Tensor  # [feature_slots] int64
    t3_spkr_proj: Tensor  # [feature_slots, 1, 1024] bfloat16
    t3_perceiver: Tensor  # [feature_slots, 32, 1024] bfloat16
    s3_prompt_tokens: Tensor  # [feature_slots, 250] int64
    s3_prompt_token_len: Tensor  # [feature_slots] int64
    s3_prompt_feat: Tensor  # [feature_slots, 500, 80] float32
    s3_spk_proj: Tensor  # [feature_slots, 80] bfloat16

    @classmethod
    def allocate(cls, feature_slots: int, device: torch.device) -> VoiceFeatureArena:
        return cls(
            slot_populated=torch.zeros((feature_slots,), device=device, dtype=torch.int64),
            t3_spkr_proj=torch.zeros((feature_slots, 1, T3_HIDDEN_SIZE), device=device, dtype=torch.bfloat16),
            t3_perceiver=torch.zeros(
                (feature_slots, PERCEIVER_QUERIES, T3_HIDDEN_SIZE), device=device, dtype=torch.bfloat16
            ),
            s3_prompt_tokens=torch.zeros((feature_slots, MAX_DEC_PROMPT_TOKENS), device=device, dtype=torch.int64),
            s3_prompt_token_len=torch.ones((feature_slots,), device=device, dtype=torch.int64),
            s3_prompt_feat=torch.zeros((feature_slots, MAX_DEC_PROMPT_MELS, 80), device=device, dtype=torch.float32),
            s3_spk_proj=torch.zeros((feature_slots, 80), device=device, dtype=torch.bfloat16),
        )

    def reset(self) -> None:
        self.slot_populated.zero_()
        self.t3_spkr_proj.zero_()
        self.t3_perceiver.zero_()
        self.s3_prompt_tokens.zero_()
        self.s3_prompt_token_len.fill_(1)
        self.s3_prompt_feat.zero_()
        self.s3_spk_proj.zero_()


def runtime_assets(snapshot: str | Path) -> dict[str, dict[str, str]]:
    """Build verified normalized `tokenizer.json` and speech chat-template assets from `snapshot`."""
    snap = Path(snapshot)
    tok_path = snap / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"Chatterbox snapshot {snap} requires tokenizer.json")
    normalized_tok_json = build_chatterbox_tokenizer_json(tok_path)
    return {
        "tokenizer": verified_text_asset(normalized_tok_json),
        "chat_template": verified_text_asset(_SPEECH_CHAT_TEMPLATE),
    }


def _materialize_fp32_module_on_device(
    module: nn.Module,
    *,
    device: torch.device,
) -> int:
    """Copy CPU FP32 parameters and buffers into `CoreStorage` persistent device memory."""
    allocated = 0
    for param in module.parameters():
        dst = persistent_empty(param.shape, torch.float32, device)
        dst.copy_(param.data)
        param.data = dst
        allocated += dst.numel() * dst.element_size()
    for submod in module.modules():
        is_weight_owner = isinstance(submod, _DECLARED_WEIGHT_BUFFER_TYPES)
        for buf_name, buf in list(submod._buffers.items()):
            if buf is None:
                continue
            dst = persistent_empty(buf.shape, buf.dtype, device)
            dst.copy_(buf)
            if is_weight_owner:
                allocated += dst.numel() * dst.element_size()
            else:
                record_numeric_tensor(dst)
            submod._buffers[buf_name] = dst
    module.eval().requires_grad_(False)
    return allocated


def _record_non_weight_module_buffers(*modules: nn.Module) -> None:
    """Register derived non-weight module buffers with `CoreStorage` numeric metadata."""
    for root in modules:
        for submod in root.modules():
            if isinstance(submod, _DECLARED_WEIGHT_BUFFER_TYPES):
                continue
            for buf in submod._buffers.values():
                if buf is not None:
                    record_numeric_tensor(buf)


def _record_numeric_buffers(*items: Any) -> None:
    """Register non-weight numeric tensors so scalar/state values are preserved across export."""
    for item in items:
        if isinstance(item, torch.Tensor):
            record_numeric_tensor(item)
        elif hasattr(item, "__dataclass_fields__"):
            for f in fields(item):
                val = getattr(item, f.name)
                if isinstance(val, torch.Tensor):
                    record_numeric_tensor(val)


def _session_identity(snap: Path, config: PreparationConfig) -> str:
    tok_sha = hashlib.file_digest((snap / "tokenizer.json").open("rb"), "sha256").hexdigest()
    payload = {
        "tokenizer_sha256": tok_sha,
        "quantization": config.parameters.quantization,
        "prefill_chunk": config.prefill_chunk,
        "max_context": config.max_context,
        "max_active": config.max_active,
        "feature_slots": config.feature_slots,
        "contract": "chatterbox.v1",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@torch.no_grad()
def prepare(
    snapshot: str | Path,
    config: PreparationConfig | None = None,
    *,
    progress=None,
    core_storage: Any = None,
) -> PreparedModel:
    """Load Chatterbox inside `CoreStorage`, capture CUDA graphs, and return a `PreparedModel`."""
    config = config or PreparationConfig()
    snap = Path(snapshot).resolve()
    for required in ("ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "conds.pt", "tokenizer.json"):
        if not (snap / required).is_file():
            raise FileNotFoundError(f"Chatterbox snapshot {snap} is missing required file {required}")

    device = torch.device(f"cuda:{config.device}")
    torch.cuda.set_device(device)

    max_active = config.max_active
    prefill_chunk = config.prefill_chunk
    max_ctx = config.max_context
    feature_slots = config.feature_slots
    quantization = config.parameters.quantization
    vocab = SPEECH_VOCAB_SIZE
    t3_max_ctx = prefill_chunk + 40 + MAX_UTTERANCE_SPEECH_TOKENS  # 1,320 for prefill_chunk == 256

    if core_storage is not None:
        state_pool = core_storage.device_allocate(
            "continuations",
            (max_active + 1, 512),
            torch.uint8,
            group="STATE_ROWS",
            maximum=max_active + 1,
            units=max_active + 1,
        )
        kv_pages = core_storage.device_allocate(
            "kv_pages",
            (max_ctx // PAGE_TOKENS, 1024),
            torch.uint8,
            group="KV_PAGES",
            maximum=4096,
            units=max_ctx // PAGE_TOKENS,
        )
    else:
        state_pool = torch.zeros((max_active + 1, 512), device=device, dtype=torch.uint8)
        kv_pages = torch.zeros((max_ctx // PAGE_TOKENS, 1024), device=device, dtype=torch.uint8)

    transient_ctx = core_storage.transient if core_storage is not None else nullcontext
    weights_bytes = 0
    with transient_ctx():
        resampler = Resample24kTo16k()
        _materialize_fp32_module_on_device(resampler, device=device)

        ve = VoiceEncoderLSTM()
        ve.load_weights(snap / "ve.safetensors")
        weights_bytes += _materialize_fp32_module_on_device(ve, device=device)

        kaldi_fbank = KaldiFbank80()
        _materialize_fp32_module_on_device(kaldi_fbank, device=device)

        campplus = CampPlusSpeakerEncoder()
        campplus.load_weights(snap / "s3gen.safetensors")
        weights_bytes += _materialize_fp32_module_on_device(campplus, device=device)

        prompt_mel_extractor = VocoderPromptMel80()
        _materialize_fp32_module_on_device(prompt_mel_extractor, device=device)

        s3_tokenizer, tok_bytes = S3TokenizerV2GPU.from_safetensors_streaming(
            snap / "s3gen.safetensors",
            device=device,
            quantization=quantization,
            allocate=persistent_empty,
        )
        weights_bytes += tok_bytes

        t3, t3_bytes = ChatterboxT3.from_safetensors_streaming(
            snap / "t3_cfg.safetensors",
            device=device,
            quantization=quantization,
            allocate=persistent_empty,
        )
        weights_bytes += t3_bytes

        flow, flow_bytes = CausalMaskedDiffWithXvec.from_safetensors_streaming(
            snap / "s3gen.safetensors",
            device=device,
            quantization=quantization,
            allocate=persistent_empty,
        )
        weights_bytes += flow_bytes

        mel2wav = ChatterboxHiFTGenerator()
        mel2wav.load_weights(snap / "s3gen.safetensors")
        weights_bytes += _materialize_fp32_module_on_device(mel2wav, device=device)

        builtin_voice, builtin_bytes = BuiltinVoiceConds.from_checkpoint(
            snap / "conds.pt",
            device=device,
            allocate=persistent_empty,
        )
        weights_bytes += builtin_bytes
    release_unused()

    _record_non_weight_module_buffers(s3_tokenizer, t3, flow)

    cos, sin = build_llama3_rope_cache(t3_max_ctx, device=device, dtype=torch.bfloat16)
    eos_only_logits = torch.full((max_active, vocab), -float("inf"), device=device, dtype=torch.float32)
    eos_only_logits[:, STOP_SPEECH_TOKEN] = 0.0
    default_voice_magic = torch.tensor(DEFAULT_VOICE_MAGIC_I16, device=device, dtype=torch.int64)

    # Pre-project built-in `conds.pt` fallback tensors for requests referencing an unpopulated slot.
    with torch.backends.cudnn.flags(enabled=False):
        b_spkr, b_perc = t3.project_voice_conditioning(
            builtin_voice.speaker_emb,
            builtin_voice.cond_tokens,
            torch.full((1,), builtin_voice.cond_tokens.shape[1], device=device, dtype=torch.int64),
        )
        b_s3_spk = flow.project_speaker(builtin_voice.embedding)
    builtin_t3_spkr = persistent_empty(b_spkr.shape, torch.bfloat16, device)
    builtin_t3_spkr.copy_(b_spkr)
    builtin_t3_perc = persistent_empty(b_perc.shape, torch.bfloat16, device)
    builtin_t3_perc.copy_(b_perc)
    builtin_s3_tokens = persistent_empty((1, MAX_DEC_PROMPT_TOKENS), torch.int64, device)
    builtin_s3_tokens.copy_(
        F.pad(builtin_voice.prompt_token, (0, MAX_DEC_PROMPT_TOKENS - builtin_voice.prompt_token.shape[1]))
    )
    builtin_s3_len = persistent_empty((1,), torch.int64, device)
    builtin_s3_len.copy_(builtin_voice.prompt_token_len)
    builtin_s3_feat = persistent_empty((1, MAX_DEC_PROMPT_MELS, 80), torch.float32, device)
    builtin_s3_feat.copy_(
        F.pad(builtin_voice.prompt_feat, (0, 0, 0, MAX_DEC_PROMPT_MELS - builtin_voice.prompt_feat.shape[1]))
    )
    builtin_s3_spk = persistent_empty(b_s3_spk.shape, torch.bfloat16, device)
    builtin_s3_spk.copy_(b_s3_spk)
    del b_spkr, b_perc, b_s3_spk

    # Standard Helios autoregressive runtime buffers.
    completion = CompletionOutputs.allocate((2, max_active, 24), device=device)
    req_state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=max_active)
    admit_bufs = AdmissionBuffers.allocate(device, vocab_size=vocab, capacity=max_active)
    frame_index = torch.zeros(1, device=device, dtype=torch.int32)
    submission_sequence = torch.zeros(1, device=device, dtype=torch.int64)

    row_slot_ids = torch.zeros(max_active, device=device, dtype=torch.int32)
    row_generations = torch.zeros(max_active, device=device, dtype=torch.int64)
    live_rows = torch.ones(1, device=device, dtype=torch.int32)
    query_lengths = torch.ones(max_active, device=device, dtype=torch.int32)
    sample_enabled = torch.ones(max_active, device=device, dtype=torch.int32)
    token_ids = torch.zeros(prefill_chunk, device=device, dtype=torch.int32)
    audio_feature_slots = torch.zeros(max_active, device=device, dtype=torch.int32)
    page_tables = torch.zeros((max_active, max_ctx // PAGE_TOKENS), device=device, dtype=torch.int32)
    request_pending_token = req_state.pending_token

    # Per-request runtime core parameters (`exaggeration`, `cfg_weight`).
    exaggeration_buf = torch.full((max_active,), DEFAULT_EXAGGERATION, device=device, dtype=torch.float32)
    cfg_weight_buf = torch.full((max_active,), DEFAULT_CFG_WEIGHT, device=device, dtype=torch.float32)

    # Reference audio encoder inputs (`AUDIO_ENCODE`).
    audio_tensor = torch.zeros((1, 1, MAX_REF_AUDIO_SAMPLES), device=device, dtype=torch.float32)
    audio_length = torch.full((1,), SAMPLE_RATE, device=device, dtype=torch.int32)
    audio_feature_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_generation = torch.zeros(1, device=device, dtype=torch.int64)
    audio_live_rows = torch.ones(1, device=device, dtype=torch.int32)

    # Audio output readback buffer `[1, 1, 15360]` float32 @ 24 kHz.
    audio_pcm = torch.zeros((max_active, 1, MAX_OUT_SAMPLES), device=device, dtype=torch.float32)

    # Persistent paired `[cond, uncond]` T3 KV cache and S3Gen streaming state.
    kv_k = torch.zeros(
        (T3_NUM_LAYERS, 2, T3_NUM_HEADS, t3_max_ctx, T3_HEAD_DIM),
        device=device,
        dtype=torch.bfloat16,
    )
    kv_v = torch.zeros(
        (T3_NUM_LAYERS, 2, T3_NUM_HEADS, t3_max_ctx, T3_HEAD_DIM),
        device=device,
        dtype=torch.bfloat16,
    )
    t3_pos_cursor = torch.zeros(max_active, device=device, dtype=torch.int64)
    speech_step_pos = torch.ones(max_active, device=device, dtype=torch.int64)
    last_sampled_code = torch.zeros(max_active, device=device, dtype=torch.int64)
    active_voice_slot = torch.zeros(max_active, device=device, dtype=torch.int64)
    logits_buf = torch.zeros((max_active, vocab), device=device, dtype=torch.float32)

    voice_arena = VoiceFeatureArena.allocate(feature_slots, device)
    s3_stream = S3GenStreamState.allocate(device)

    prepared_admission = PreparedAdmission(
        req_state,
        admit_bufs,
        completion,
        frame_index,
        submission_sequence,
        capacity=max_active,
    )
    prepared_admission.prepare()

    prepared_sampling = PreparedSampling(
        logits_buf,
        req_state,
        row_slot_ids,
        row_generations,
        live_rows,
        completion,
        frame_index,
        submission_sequence,
        sample_enabled=sample_enabled,
    )
    prepared_sampling.prepare()

    prepared_audio_completion = PreparedCompletion(
        req_state,
        audio_slot,
        audio_generation,
        audio_live_rows,
        completion,
        frame_index,
        submission_sequence,
    )
    prepared_audio_completion.prepare()

    prepared_snapshot = PreparedCompletion(
        req_state,
        row_slot_ids,
        row_generations,
        live_rows,
        completion,
        frame_index,
        submission_sequence,
    )
    prepared_snapshot.prepare()

    _record_numeric_buffers(
        cos,
        sin,
        eos_only_logits,
        default_voice_magic,
        builtin_t3_spkr,
        builtin_t3_perc,
        builtin_s3_tokens,
        builtin_s3_len,
        builtin_s3_feat,
        builtin_s3_spk,
        exaggeration_buf,
        cfg_weight_buf,
        req_state,
        admit_bufs,
        prepared_admission.errors,
        audio_live_rows,
        t3_pos_cursor,
        speech_step_pos,
        last_sampled_code,
        active_voice_slot,
        voice_arena,
        s3_stream,
    )

    def _select_voice_slot(v_slot: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        pop = voice_arena.slot_populated.index_select(0, v_slot) > 0
        spkr = torch.where(pop.view(1, 1, 1), voice_arena.t3_spkr_proj.index_select(0, v_slot), builtin_t3_spkr)
        perc = torch.where(pop.view(1, 1, 1), voice_arena.t3_perceiver.index_select(0, v_slot), builtin_t3_perc)
        ptok = torch.where(pop.view(1, 1), voice_arena.s3_prompt_tokens.index_select(0, v_slot), builtin_s3_tokens)
        plen = torch.where(pop, voice_arena.s3_prompt_token_len.index_select(0, v_slot), builtin_s3_len)
        pfeat = torch.where(pop.view(1, 1, 1), voice_arena.s3_prompt_feat.index_select(0, v_slot), builtin_s3_feat)
        s3spk = torch.where(pop.view(1, 1), voice_arena.s3_spk_proj.index_select(0, v_slot), builtin_s3_spk)
        return spkr, perc, ptok, plen, pfeat, s3spk

    def run_init() -> None:
        req_state.consumed_tokens.zero_()
        req_state.generated_tokens.zero_()
        prepared_admission()
        t3_pos_cursor.zero_()
        speech_step_pos.fill_(1)
        last_sampled_code.zero_()
        active_voice_slot.zero_()
        s3_stream.reset()
        kv_k.zero_()
        kv_v.zero_()
        audio_pcm.zero_()

    def run_audio_encode() -> None:
        with torch.backends.cudnn.flags(enabled=False):
            slot = audio_feature_slot[0:1].long().clamp(0, feature_slots - 1)
            s16 = (audio_tensor[0, 0, :16] * 32768.0).round().long()
            is_default = ((audio_length[0].long() == 16) & ((s16 - default_voice_magic).abs() <= 1).all()).view(1)

            pcm16, len16 = resampler(audio_tensor, audio_length)
            ve_live = ve(pcm16, len16)
            cond_codes_live, cond_len_live = s3_tokenizer(
                pcm16, len16.clamp(max=ENC_COND_SECONDS * S3_SAMPLE_RATE)
            )
            dec_codes_live, dec_len_raw = s3_tokenizer(pcm16, len16)
            dec_len_live = torch.minimum(
                audio_length.long().clamp(min=960) // 960,
                dec_len_raw,
            ).clamp(min=1, max=MAX_DEC_PROMPT_TOKENS)
            p_mel_live = prompt_mel_extractor(audio_tensor, audio_length, dec_len_live * 2)
            fb, fb_len = kaldi_fbank(pcm16, len16)
            camp_live = campplus(fb, fb_len)

            cond_live_trunc = cond_codes_live[:, :MAX_COND_PROMPT_TOKENS]
            if cond_live_trunc.shape[1] < MAX_COND_PROMPT_TOKENS:
                cond_live_trunc = F.pad(cond_live_trunc, (0, MAX_COND_PROMPT_TOKENS - cond_live_trunc.shape[1]))
            dec_live_trunc = dec_codes_live[:, :MAX_DEC_PROMPT_TOKENS]
            if dec_live_trunc.shape[1] < MAX_DEC_PROMPT_TOKENS:
                dec_live_trunc = F.pad(dec_live_trunc, (0, MAX_DEC_PROMPT_TOKENS - dec_live_trunc.shape[1]))

            ve_sel = torch.where(is_default.view(1, 1), builtin_voice.speaker_emb, ve_live)
            cond_codes_sel = torch.where(is_default.view(1, 1), builtin_voice.cond_tokens, cond_live_trunc)
            cond_len_sel = torch.where(
                is_default,
                torch.full_like(cond_len_live, MAX_COND_PROMPT_TOKENS),
                cond_len_live.clamp(1, MAX_COND_PROMPT_TOKENS),
            )
            t3_spkr, t3_perc = t3.project_voice_conditioning(ve_sel, cond_codes_sel, cond_len_sel)

            dec_codes_sel = torch.where(is_default.view(1, 1), builtin_s3_tokens, dec_live_trunc)
            dec_len_sel = torch.where(is_default, builtin_s3_len, dec_len_live)
            p_mel_sel = torch.where(is_default.view(1, 1, 1), builtin_s3_feat, p_mel_live)
            camp_sel = torch.where(is_default.view(1, 1), builtin_voice.embedding, camp_live)
            s3_spk = flow.project_speaker(camp_sel)

            voice_arena.t3_spkr_proj.index_copy_(0, slot, t3_spkr)
            voice_arena.t3_perceiver.index_copy_(0, slot, t3_perc)
            voice_arena.s3_prompt_tokens.index_copy_(0, slot, dec_codes_sel)
            voice_arena.s3_prompt_token_len.index_copy_(0, slot, dec_len_sel)
            voice_arena.s3_prompt_feat.index_copy_(0, slot, p_mel_sel)
            voice_arena.s3_spk_proj.index_copy_(0, slot, s3_spk)
            voice_arena.slot_populated.index_copy_(0, slot, torch.ones_like(slot))
            prepared_audio_completion()

    def run_prefill() -> None:
        with torch.backends.cudnn.flags(enabled=False):
            row_active = (live_rows[0:1].long() > 0) & (row_slot_ids[0:1].long() >= 0)
            v_slot = torch.where(
                audio_feature_slots[0:1].long() >= 0,
                audio_feature_slots[0:1].long().clamp(0, feature_slots - 1),
                torch.zeros((1,), device=device, dtype=torch.int64),
            )
            active_voice_slot.copy_(torch.where(row_active, v_slot, active_voice_slot))
            spkr_proj, perc_embs, _, _, _, _ = _select_voice_slot(v_slot)

            raw_logits_2, prompt_len = t3.prefill_paired(
                token_ids,
                query_lengths[0:1],
                spkr_proj,
                perc_embs,
                exaggeration_buf[0:1],
                cos,
                sin,
                kv_k,
                kv_v,
                active_mask=row_active,
            )
            t3_pos_cursor.copy_(torch.where(row_active, prompt_len, t3_pos_cursor))
            logits_buf.copy_(t3.apply_cfg_and_mask(raw_logits_2, cfg_weight_buf[0:1]))

            req_state.consumed_tokens[0:1].add_(
                torch.where(row_active, query_lengths[0:1].long(), torch.zeros_like(req_state.consumed_tokens[0:1]))
            )
            prepared_sampling()

            c0 = request_pending_token[0:1]
            is_speech = row_active & (c0 >= 0) & (c0 < SPEECH_CODE_VOCAB_SIZE)
            safe_c0 = c0.clamp(0, SPEECH_CODE_VOCAB_SIZE - 1)

            # Reset S3Gen streaming buffers only when `row_active` is true.
            z_toks = torch.zeros_like(s3_stream.utterance_tokens)
            z_toks[:, 0:1] = torch.where(is_speech.view(1, 1), safe_c0.view(1, 1), z_toks[:, 0:1])
            s3_stream.utterance_tokens.copy_(torch.where(row_active.view(1, 1), z_toks, s3_stream.utterance_tokens))
            s3_stream.utterance_len.copy_(torch.where(row_active, is_speech.long(), s3_stream.utterance_len))
            s3_stream.decoded_tokens.copy_(
                torch.where(row_active, torch.zeros_like(s3_stream.decoded_tokens), s3_stream.decoded_tokens)
            )
            s3_stream.source_sample_cursor.copy_(
                torch.where(
                    row_active, torch.zeros_like(s3_stream.source_sample_cursor), s3_stream.source_sample_cursor
                )
            )
            s3_stream.is_first_chunk.copy_(
                torch.where(row_active, torch.ones_like(s3_stream.is_first_chunk), s3_stream.is_first_chunk)
            )
            s3_stream.mel_cache.copy_(
                torch.where(row_active.view(1, 1, 1), torch.zeros_like(s3_stream.mel_cache), s3_stream.mel_cache)
            )
            s3_stream.source_cache.copy_(
                torch.where(row_active.view(1, 1, 1), torch.zeros_like(s3_stream.source_cache), s3_stream.source_cache)
            )
            s3_stream.speech_cache.copy_(
                torch.where(row_active.view(1, 1), torch.zeros_like(s3_stream.speech_cache), s3_stream.speech_cache)
            )

            last_sampled_code.copy_(torch.where(row_active, safe_c0, last_sampled_code))
            speech_step_pos.copy_(torch.where(row_active, torch.ones_like(speech_step_pos), speech_step_pos))
            audio_pcm.copy_(torch.where(row_active.view(1, 1, 1), torch.zeros_like(audio_pcm), audio_pcm))

            frame_idx = (frame_index & 1).long()
            completion.records[:, 0, 7].index_copy_(0, frame_idx, torch.zeros((1,), device=device, dtype=torch.int64))

    def run_decode() -> None:
        with torch.backends.cudnn.flags(enabled=False):
            row_active = (live_rows[0:1].long() > 0) & (row_slot_ids[0:1].long() >= 0)
            saved_gen = req_state.generated_tokens[0:1].clone()
            saved_budget = req_state.max_new_tokens[0:1].clone()
            saved_pending = request_pending_token[0:1].clone()

            req_state.max_new_tokens[0:1].copy_(
                torch.where(row_active, torch.full_like(saved_budget, 1 << 30), saved_budget)
            )

            for _ in range(CHUNK_SPEECH_TOKENS - 1):
                was_running = row_active & (req_state.status[0:1] == 1)
                raw_2 = t3.decode_step_paired(
                    last_sampled_code,
                    speech_step_pos,
                    t3_pos_cursor,
                    cos,
                    sin,
                    kv_k,
                    kv_v,
                    active_mask=was_running,
                )
                t3_pos_cursor.copy_(torch.where(was_running, (t3_pos_cursor + 1).clamp(max=t3_max_ctx - 1), t3_pos_cursor))
                speech_step_pos.copy_(
                    torch.where(was_running, (speech_step_pos + 1).clamp(max=4099), speech_step_pos)
                )

                logits_buf.copy_(t3.apply_cfg_and_mask(raw_2, cfg_weight_buf[0:1]))
                request_pending_token[0:1].copy_(
                    torch.where(row_active, torch.full_like(saved_pending, -1), saved_pending)
                )
                prepared_sampling()

                tok = request_pending_token[0:1]
                is_speech = was_running & (tok >= 0) & (tok < SPEECH_CODE_VOCAB_SIZE)
                safe_tok = tok.clamp(0, SPEECH_CODE_VOCAB_SIZE - 1)
                write_idx = s3_stream.utterance_len.clamp(0, MAX_UTTERANCE_SPEECH_TOKENS - 1).view(1, 1)
                cur_val = s3_stream.utterance_tokens.gather(1, write_idx)
                s3_stream.utterance_tokens.scatter_(
                    1, write_idx, torch.where(is_speech.view(1, 1), safe_tok.view(1, 1), cur_val)
                )
                s3_stream.utterance_len.copy_(
                    (s3_stream.utterance_len + is_speech.long()).clamp(max=MAX_UTTERANCE_SPEECH_TOKENS)
                )
                last_sampled_code.copy_(torch.where(is_speech, safe_tok, last_sampled_code))

            # Final sub-step 7 commits 1 logical progress unit (`emitted == 1`) to Helios.
            already_eos = row_active & (req_state.status[0:1] == 2)
            was_running_7 = row_active & (req_state.status[0:1] == 1)
            raw_2_7 = t3.decode_step_paired(
                last_sampled_code,
                speech_step_pos,
                t3_pos_cursor,
                cos,
                sin,
                kv_k,
                kv_v,
                active_mask=was_running_7,
            )
            t3_pos_cursor.copy_(torch.where(was_running_7, (t3_pos_cursor + 1).clamp(max=t3_max_ctx - 1), t3_pos_cursor))
            speech_step_pos.copy_(
                torch.where(was_running_7, (speech_step_pos + 1).clamp(max=4099), speech_step_pos)
            )
            step7_logits = t3.apply_cfg_and_mask(raw_2_7, cfg_weight_buf[0:1])
            logits_buf.copy_(torch.where(already_eos.unsqueeze(1), eos_only_logits, step7_logits))

            req_state.generated_tokens[0:1].copy_(torch.where(row_active, saved_gen, req_state.generated_tokens[0:1]))
            req_state.max_new_tokens[0:1].copy_(torch.where(row_active, saved_budget, req_state.max_new_tokens[0:1]))
            req_state.consumed_tokens[0:1].add_(
                torch.where(row_active, torch.ones_like(saved_gen), torch.zeros_like(saved_gen))
            )
            req_state.status[0:1].copy_(
                torch.where(already_eos, torch.ones_like(req_state.status[0:1]), req_state.status[0:1])
            )
            request_pending_token[0:1].copy_(
                torch.where(row_active, torch.full_like(saved_pending, -1), saved_pending)
            )
            prepared_sampling()

            tok7 = request_pending_token[0:1]
            is_speech_7 = (~already_eos) & was_running_7 & (tok7 >= 0) & (tok7 < SPEECH_CODE_VOCAB_SIZE)
            safe_tok7 = tok7.clamp(0, SPEECH_CODE_VOCAB_SIZE - 1)
            write_idx7 = s3_stream.utterance_len.clamp(0, MAX_UTTERANCE_SPEECH_TOKENS - 1).view(1, 1)
            cur_val7 = s3_stream.utterance_tokens.gather(1, write_idx7)
            s3_stream.utterance_tokens.scatter_(
                1, write_idx7, torch.where(is_speech_7.view(1, 1), safe_tok7.view(1, 1), cur_val7)
            )
            s3_stream.utterance_len.copy_(
                (s3_stream.utterance_len + is_speech_7.long()).clamp(max=MAX_UTTERANCE_SPEECH_TOKENS)
            )
            last_sampled_code.copy_(torch.where(is_speech_7, safe_tok7, last_sampled_code))

            # Snapshot S3Gen stream state before vocoding so inactive decode rows perform zero mutation.
            prev_mel_cache = s3_stream.mel_cache.clone()
            prev_src_cache = s3_stream.source_cache.clone()
            prev_speech_cache = s3_stream.speech_cache.clone()
            prev_first = s3_stream.is_first_chunk.clone()
            prev_cursor = s3_stream.source_sample_cursor.clone()
            prev_decoded = s3_stream.decoded_tokens.clone()

            _, _, p_tokens, p_len, p_feat, s3_spk = _select_voice_slot(active_voice_slot)
            is_finished = (row_active & (req_state.status[0:1] == 2)).long()
            new_mel_22, n_new_mels, next_decoded = flow.decode_chunk_mels(
                p_tokens,
                p_len,
                p_feat,
                s3_spk,
                s3_stream.utterance_tokens,
                s3_stream.utterance_len,
                s3_stream.decoded_tokens,
                is_finished,
            )
            pcm_step, out_samples_raw = mel2wav.vocode_streaming_step(
                new_mel_22,
                n_new_mels,
                is_finished,
                s3_stream,
            )
            s3_stream.decoded_tokens.copy_(torch.where(row_active, next_decoded, prev_decoded))
            s3_stream.mel_cache.copy_(torch.where(row_active.view(1, 1, 1), s3_stream.mel_cache, prev_mel_cache))
            s3_stream.source_cache.copy_(torch.where(row_active.view(1, 1, 1), s3_stream.source_cache, prev_src_cache))
            s3_stream.speech_cache.copy_(torch.where(row_active.view(1, 1), s3_stream.speech_cache, prev_speech_cache))
            s3_stream.is_first_chunk.copy_(torch.where(row_active, s3_stream.is_first_chunk, prev_first))
            s3_stream.source_sample_cursor.copy_(torch.where(row_active, s3_stream.source_sample_cursor, prev_cursor))

            audio_pcm.copy_(torch.where(row_active.view(1, 1, 1), pcm_step, audio_pcm))
            out_samples = torch.where(row_active, out_samples_raw, torch.zeros_like(out_samples_raw))
            frame_idx = (frame_index & 1).long()
            completion.records[:, 0, 7].index_copy_(0, frame_idx, out_samples.view(1))

    def run_snapshot() -> None:
        prepared_snapshot()

    admit_map = {f.name: getattr(admit_bufs, f.name) for f in fields(admit_bufs)}
    memory_capacity = torch.tensor([max_active + 1, max_ctx // PAGE_TOKENS], device=device, dtype=torch.int64)
    record_numeric_tensor(memory_capacity)
    buffers = {
        **completion.buffers(),
        **admit_map,
        "memory_capacity": memory_capacity,
        "frame_index": frame_index,
        "submission_sequence": submission_sequence,
        "row_slot_ids": row_slot_ids,
        "row_generations": row_generations,
        "live_rows": live_rows,
        "query_lengths": query_lengths,
        "sample_enabled": sample_enabled,
        "token_ids": token_ids,
        "audio_feature_slots": audio_feature_slots,
        "exaggeration": exaggeration_buf,
        "cfg_weight": cfg_weight_buf,
        "audio_tensor": audio_tensor,
        "audio_length": audio_length,
        "audio_feature_slot": audio_feature_slot,
        "audio_slot": audio_slot,
        "audio_generation": audio_generation,
        "page_tables": page_tables,
        "state_pool": state_pool,
        "kv_pages": kv_pages,
        "request_pending_token": request_pending_token,
        "audio_pcm": audio_pcm,
    }

    core_param_names = ("exaggeration", "cfg_weight")
    init_inputs = ("row_slot_ids", "row_generations", "live_rows", *admit_map.keys())
    audio_encode_inputs = (
        "audio_slot",
        "audio_generation",
        "audio_feature_slot",
        "audio_length",
        "audio_tensor",
    )
    prefill_inputs = (
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "sample_enabled",
        "token_ids",
        "audio_feature_slots",
        "page_tables",
        *core_param_names,
    )
    decode_inputs = (
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "sample_enabled",
        "page_tables",
        *core_param_names,
    )
    resume_inputs = (
        "row_slot_ids",
        "row_generations",
        "live_rows",
        *core_param_names,
    )
    audio_rb = (OutputReadback("audio_pcm", rank_zero_only=True),)
    prefill_name = f"prefill_{prefill_chunk}"
    signatures = {
        "init": GraphSignature(kind="init", batch_capacity=max_active, token_capacity=1, inputs=init_inputs),
        "restore": GraphSignature(kind="restore", batch_capacity=max_active, token_capacity=1, inputs=init_inputs),
        "snapshot": GraphSignature(
            kind="snapshot",
            batch_capacity=max_active,
            token_capacity=1,
            inputs=("row_slot_ids", "row_generations", "live_rows"),
        ),
        "resume": GraphSignature(
            kind="resume",
            batch_capacity=max_active,
            token_capacity=1,
            inputs=resume_inputs,
            output_bindings=audio_rb,
        ),
        "audio_encode": GraphSignature(
            kind="audio_encode",
            batch_capacity=1,
            token_capacity=1,
            inputs=audio_encode_inputs,
        ),
        prefill_name: GraphSignature(
            kind="prefill",
            batch_capacity=max_active,
            token_capacity=prefill_chunk,
            inputs=prefill_inputs,
            output_bindings=audio_rb,
        ),
        "decode_1": GraphSignature(
            kind="decode",
            batch_capacity=max_active,
            token_capacity=1,
            inputs=decode_inputs,
            output_bindings=audio_rb,
        ),
    }
    forwards = {
        "init": run_init,
        "restore": run_init,
        "snapshot": run_snapshot,
        "resume": run_decode,
        "audio_encode": run_audio_encode,
        prefill_name: run_prefill,
        "decode_1": run_decode,
    }

    identity = _session_identity(snap, config)

    class _PreparationSession:
        @staticmethod
        def capture():
            return nullcontext()

        def close(self) -> None:
            pass

    session = _PreparationSession()
    if quantization == "mxfp8":
        for warm_fn in (run_init, run_audio_encode, run_prefill, run_decode, run_snapshot):
            warm_fn()
        run_init()
        voice_arena.reset()
        torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device=device)
    graph_pool = core_storage.graph_pool.id if core_storage is not None else torch.cuda.graph_pool_handle()
    graphs_map, _ = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        compile_decoder=False,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        warmup_storage=core_storage,
    )

    run_init()
    voice_arena.reset()
    exaggeration_buf.fill_(DEFAULT_EXAGGERATION)
    cfg_weight_buf.fill_(DEFAULT_CFG_WEIGHT)
    audio_tensor.zero_()
    audio_length.fill_(SAMPLE_RATE)
    torch.cuda.synchronize(device)
    release_unused()

    inputs_map = {kind: c.text_inputs(kind) for kind in ("init", "restore", "snapshot", "resume", "prefill", "decode")}
    for kind in ("prefill", "decode", "resume"):
        for pname in core_param_names:
            inputs_map[kind][pname] = c.binding(pname, p.CORE_PARAMETER, p.SUBMISSION_ROW, parameter=pname)
    inputs_map["audio_encode"] = c.audio_encode_inputs(audio_encode_inputs)

    continuation = c.state_view("state_pool", 64 * 8)
    pending = c.state_view("request_pending_token", 8)
    audio_out_prefill = [c.output_binding("audio_pcm", p.AUDIO_PCM_F32, rate_hz=SAMPLE_RATE, default_variant=False)]
    audio_out_decode = [c.output_binding("audio_pcm", p.AUDIO_PCM_F32, rate_hz=SAMPLE_RATE, default_variant=True)]
    graphs = c.graph_contracts(
        signatures,
        inputs_map,
        continuation=continuation,
        pending=pending,
        outputs={prefill_name: audio_out_prefill, "resume": audio_out_prefill, "decode_1": audio_out_decode},
    )
    regions = [
        {"kind": p.CONTINUATION_STATE, "storage": continuation, "tokens_per_record": 1, "window_tokens": 0},
        c.history_region(buffers, "kv_pages", kv_pages, p.PAGED_KEY_VALUE),
    ]
    declared_core_parameters = [
        c.core_parameter("exaggeration", DEFAULT_EXAGGERATION, minimum=MIN_EXAGGERATION, maximum=MAX_EXAGGERATION),
        c.core_parameter("cfg_weight", DEFAULT_CFG_WEIGHT, minimum=MIN_CFG_WEIGHT, maximum=MAX_CFG_WEIGHT),
    ]
    model_contract = c.model_contract(
        vocabulary=vocab,
        input_vocabulary=vocab,
        page_tokens=PAGE_TOKENS,
        page_tables=[{"buffer": "page_tables", "page_offset": 0}],
        regions=regions,
        graphs=graphs,
        core_parameters=declared_core_parameters,
        audio_input=c.audio_input_capacity(
            sample_rate=SAMPLE_RATE,
            channels=1,
            max_samples=MAX_REF_AUDIO_SAMPLES,
            feature_slots=feature_slots,
            supports_ref_text=False,
        ),
        frontend={
            "tools": None,
            "reasoning": None,
            "image_preparation": None,
            "image_layout": None,
            "position_dimensions": 0,
            "rejected_tokens": [],
            "assistant_marker": "",
            "message_end_markers": [],
            "prefix_boundary": None,
            "image_tokens": None,
            "speech": c.speech_frontend(
                languages=("english",),
                default_language="english",
                supports_instructions=False,
                default_max_tokens_per_input_token=DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN,
                default_max_tokens_offset=DEFAULT_MAX_TOKENS_OFFSET,
            ),
        },
    )

    frontend = {
        "tokenizer": tokenizer_settings(
            {
                "bos_token": "[START]",
                "eos_token": "[STOP]",
                "unk_token": "[UNK]",
                "pad_token": "[STOP]",
            },
            encode_only=False,
        ),
        "eos_token_ids": [STOP_SPEECH_TOKEN],
    }
    assets = runtime_assets(snap)
    served_names = [RECIPE.served_model_name, "chatterbox"]
    if quantization == "mxfp8":
        served_names.append("chatterbox-mxfp8")

    server_config = {
        "model_id": "ResembleAI/chatterbox",
        "served_names": served_names,
        "identity": identity,
        "model_contract": model_contract,
        "max_sequence_tokens": max_ctx,
        "prefill_chunk_size": prefill_chunk,
        "pages": max_ctx // PAGE_TOKENS,
        "state_rows": max_active,
        "snapshots": 0,
        "page_tokens": PAGE_TOKENS,
        "frontend": frontend,
        "assets": assets,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
    }

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    weights_roots = {
        "ve": ve,
        "t3": t3,
        "speaker_encoder": campplus,
        "speech_tokenizer": s3_tokenizer,
        "flow": flow,
        "mel2wav": mel2wav,
        "builtin_voice": builtin_voice,
    }
    zero_tensors = [
        kv_k,
        kv_v,
        audio_tensor,
        audio_pcm,
        logits_buf,
        voice_arena.slot_populated,
        voice_arena.t3_spkr_proj,
        voice_arena.t3_perceiver,
        voice_arena.s3_prompt_tokens,
        voice_arena.s3_prompt_feat,
        voice_arena.s3_spk_proj,
        s3_stream.utterance_tokens,
        s3_stream.mel_cache,
        s3_stream.source_cache,
        s3_stream.speech_cache,
    ]
    return PreparedModel(
        rebuild_weights=declare_weights(
            weights_roots,
            components=("ve", "t3", "speaker_encoder", "speech_tokenizer", "flow", "mel2wav", "builtin_voice"),
            layers=(),
        ),
        device=config.device,
        graphs=graphs_map,
        buffers=buffers,
        signatures=signatures,
        max_active=max_active,
        server_config=server_config,
        memory_report={
            "pages": max_ctx // PAGE_TOKENS,
            "weights_bytes": weights_bytes,
            "free_device_bytes": free_bytes,
            "total_device_bytes": total_bytes,
        },
        session=session,
        export_zero_ranges=(
            *storage_ranges(zero_tensors),
            *completion.zero_ranges(),
        ),
        resources=(
            resampler,
            ve,
            kaldi_fbank,
            campplus,
            prompt_mel_extractor,
            s3_tokenizer,
            t3,
            flow,
            mel2wav,
            builtin_voice,
            builtin_t3_spkr,
            builtin_t3_perc,
            builtin_s3_tokens,
            builtin_s3_len,
            builtin_s3_feat,
            builtin_s3_spk,
            default_voice_magic,
            req_state,
            admit_bufs,
            completion,
            prepared_admission,
            prepared_sampling,
            prepared_snapshot,
            prepared_audio_completion,
            kv_k,
            kv_v,
            t3_pos_cursor,
            speech_step_pos,
            last_sampled_code,
            active_voice_slot,
            logits_buf,
            voice_arena,
            s3_stream,
            cos,
            sin,
            eos_only_logits,
            audio_live_rows,
            stream,
        ),
    )
