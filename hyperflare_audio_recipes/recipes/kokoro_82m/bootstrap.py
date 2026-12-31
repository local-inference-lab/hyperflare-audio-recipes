# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Kokoro-82M 24 kHz neural TTS runtime cores."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import b12x
import torch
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
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import KokoroConfig
from .model import SAMPLES_PER_MEL_FRAME, PreparedKokoroModel
from .recipe import (
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_LANGUAGE,
    DEFAULT_VOICE_INDEX,
    EOS_TOKEN_ID,
    LANGUAGE_DEFAULT_VOICE_INDICES,
    LANGUAGES,
    MAX_CONTEXT_TOKENS,
    MAX_MEL_FRAMES,
    MAX_MODEL_TOKENS,
    MAX_PHONEME_TOKENS,
    MAX_REF_AUDIO_SAMPLES,
    PAD_TOKEN_ID,
    PAGE_TOKENS,
    PREFILL_CHUNK_TOKENS,
    PRESET_BASE_I16,
    PRESET_MAGIC_I16,
    PRESET_STEP_I16,
    PRESET_VOICES,
    RECIPE,
    SAMPLE_RATE,
    SAMPLES_PER_STEP,
    SPEED_DEFAULT,
    SPEED_MAX,
    SPEED_MIN,
    UNK_TOKEN_ID,
    VOCAB_SIZE,
    KokoroParameters,
)
from .tokenizer import EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, build_kokoro_tokenizer_json

_SPEECH_CHAT_TEMPLATE = "{{- messages[0].content if messages else '' -}}"
_SPACE_TOKEN_ID = 16  # " " in config.json["vocab"]


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU Kokoro-82M 24 kHz graph capture."""

    parameters: KokoroParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    prefill_chunk: int = PREFILL_CHUNK_TOKENS
    max_context: int = MAX_CONTEXT_TOKENS
    max_mel_frames: int = MAX_MEL_FRAMES
    max_active: int = 1
    feature_slots: int = DEFAULT_FEATURE_SLOTS
    max_ref_audio_samples: int = MAX_REF_AUDIO_SAMPLES
    model_id: str = "hexgrad/Kokoro-82M"
    served_model_name: str = RECIPE.served_model_name

    def __post_init__(self) -> None:
        if self.prefill_chunk <= 0 or self.max_context < PAGE_TOKENS or self.max_context % PAGE_TOKENS != 0:
            raise ValueError("max_context must be a positive multiple of PAGE_TOKENS and prefill_chunk positive")
        if self.prefill_chunk > self.max_context:
            raise ValueError("prefill_chunk must not exceed max_context")
        if self.max_active != 1:
            raise ValueError("Kokoro-82M preparation requires max_active == 1")
        if self.max_mel_frames < 16:
            raise ValueError("max_mel_frames must be at least 16")
        if self.feature_slots < 1:
            raise ValueError("feature_slots must be positive")
        if self.max_ref_audio_samples < 16:
            raise ValueError("max_ref_audio_samples must be at least 16")


def runtime_assets(snapshot: str | Path) -> dict[str, dict[str, str]]:
    """Build verified deterministic 178-token `tokenizer.json` and chat-template assets."""
    snap = Path(snapshot)
    cfg_path = snap / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Kokoro-82M snapshot {snap} requires config.json")
    tok_json = build_kokoro_tokenizer_json(cfg_path)
    return {
        "tokenizer": verified_text_asset(tok_json),
        "chat_template": verified_text_asset(_SPEECH_CHAT_TEMPLATE),
    }


def _record_numeric_buffers(*items: Any) -> None:
    """Register non-weight numeric tensors so integer/float state values are never treated as pointers."""
    for item in items:
        if isinstance(item, torch.Tensor):
            record_numeric_tensor(item)
        elif hasattr(item, "__dataclass_fields__"):
            for f in fields(item):
                val = getattr(item, f.name)
                if isinstance(val, torch.Tensor):
                    record_numeric_tensor(val)


def _session_identity(snap: Path, config: PreparationConfig) -> str:
    cfg_bytes = (snap / "config.json").read_bytes()
    payload = {
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "quantization": config.parameters.quantization,
        "prefill_chunk": config.prefill_chunk,
        "max_context": config.max_context,
        "max_mel_frames": config.max_mel_frames,
        "max_active": config.max_active,
        "feature_slots": config.feature_slots,
        "contract": "kokoro_82m.v1",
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
    """Load Kokoro-82M inside `CoreStorage`, capture CUDA graphs, and return a `PreparedModel`."""
    config = config or PreparationConfig()
    snap = Path(snapshot).resolve()
    cfg = KokoroConfig.from_checkpoint(snap)
    quantization = config.parameters.quantization

    device = torch.device(f"cuda:{config.device}")
    torch.cuda.set_device(device)

    max_active = config.max_active
    prefill_chunk = config.prefill_chunk
    max_ctx = config.max_context
    max_mel_frames = config.max_mel_frames
    max_waveform_samples = max_mel_frames * SAMPLES_PER_MEL_FRAME
    feature_slots = config.feature_slots
    max_ref_samples = config.max_ref_audio_samples
    vocab = VOCAB_SIZE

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
    alloc_fn = persistent_empty if core_storage is not None else None
    with transient_ctx():
        kokoro = PreparedKokoroModel(
            cfg,
            num_voices=len(PRESET_VOICES),
            max_mel_frames=max_mel_frames,
        )
        kokoro.load_checkpoint(snap, PRESET_VOICES)
        weights_bytes = kokoro.materialize_on_device(
            device=device,
            quantization=quantization,
            allocate=alloc_fn,
        )
    release_unused()

    if quantization == "mxfp8":
        kokoro.warm_mxfp8(device=device)
        torch.cuda.synchronize(device)

    def _const_long(values: tuple[int, ...] | list[int]) -> torch.Tensor:
        t = torch.tensor(values, dtype=torch.int64)
        if alloc_fn is not None:
            dst = alloc_fn(t.shape, torch.int64, device)
            dst.copy_(t)
        else:
            dst = t.to(device=device)
        record_numeric_tensor(dst)
        return dst

    preset_magic = _const_long(PRESET_MAGIC_I16)
    lang_default_voices = _const_long(LANGUAGE_DEFAULT_VOICE_INDICES)

    eos_only_logits = torch.full((max_active, vocab), -1e9, device=device, dtype=torch.float32)
    eos_only_logits[:, EOS_TOKEN_ID] = 0.0
    continue_only_logits = torch.full((max_active, vocab), -1e9, device=device, dtype=torch.float32)
    continue_only_logits[:, PAD_TOKEN_ID] = 0.0
    record_numeric_tensor(eos_only_logits)
    record_numeric_tensor(continue_only_logits)

    # Standard Helios AR streaming speech runtime buffers.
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
    language_indices = torch.full((max_active,), -1, device=device, dtype=torch.int32)
    audio_feature_slots = torch.full((max_active,), -1, device=device, dtype=torch.int32)
    speed = torch.full((max_active,), SPEED_DEFAULT, device=device, dtype=torch.float32)
    page_tables = torch.zeros((max_active, max_ctx // PAGE_TOKENS), device=device, dtype=torch.int32)
    request_pending_token = req_state.pending_token

    # `AUDIO_ENCODE` inputs and preset-voice feature arena (`slot_voice_index[slot]` in `-1..53`).
    audio_tensor = torch.zeros((1, 1, max_ref_samples), device=device, dtype=torch.float32)
    audio_length = torch.full((1,), 16, device=device, dtype=torch.int32)
    audio_feature_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_generation = torch.zeros(1, device=device, dtype=torch.int64)
    audio_live_rows = torch.ones(1, device=device, dtype=torch.int32)
    slot_voice_index = torch.full((feature_slots,), -1, device=device, dtype=torch.int64)

    # Audio output readback buffer: [max_active, 1, SAMPLES_PER_STEP] = [1, 1, 2400] float32 (100 ms @ 24 kHz).
    audio_pcm = torch.zeros((max_active, 1, SAMPLES_PER_STEP), device=device, dtype=torch.float32)

    # Per-request synthesis state: accumulated phoneme buffer, synthesized 24 kHz waveform, and chunk cursor.
    accum_phonemes = torch.zeros((max_active, MAX_PHONEME_TOKENS), device=device, dtype=torch.int64)
    accum_len = torch.zeros(max_active, device=device, dtype=torch.int64)
    waveform_cache = torch.zeros((max_active, max_waveform_samples), device=device, dtype=torch.float32)
    total_audio_samples = torch.zeros(max_active, device=device, dtype=torch.int64)
    chunk_cursor = torch.zeros(max_active, device=device, dtype=torch.int64)
    logits_buf = torch.zeros((max_active, vocab), device=device, dtype=torch.float32)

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
        req_state,
        admit_bufs,
        prepared_admission.errors,
        frame_index,
        submission_sequence,
        row_slot_ids,
        row_generations,
        live_rows,
        query_lengths,
        sample_enabled,
        token_ids,
        language_indices,
        audio_feature_slots,
        speed,
        page_tables,
        audio_tensor,
        audio_length,
        audio_feature_slot,
        audio_slot,
        audio_generation,
        audio_live_rows,
        slot_voice_index,
        audio_pcm,
        accum_phonemes,
        accum_len,
        waveform_cache,
        total_audio_samples,
        chunk_cursor,
        logits_buf,
    )

    def _active_row() -> torch.Tensor:
        return (live_rows[0:1] > 0) & (row_slot_ids[0:1] >= 0) & (row_slot_ids[0:1] < max_active)

    def _write_output_samples(requested_samples: torch.Tensor, active: torch.Tensor) -> None:
        frame_idx = (frame_index & 1).long()
        status = completion.records.index_select(0, frame_idx)[0, 0, 5]
        valid_emit = active[0] & ((status == 1) | (status == 2))
        out_samples = torch.where(
            valid_emit,
            requested_samples[0].to(status.dtype),
            torch.zeros_like(status),
        ).view(1)
        completion.records[:, 0, 7].index_copy_(0, frame_idx, out_samples)

    def run_init() -> None:
        req_state.consumed_tokens.zero_()
        req_state.generated_tokens.zero_()
        prepared_admission()
        accum_phonemes.zero_()
        accum_len.zero_()
        waveform_cache.zero_()
        total_audio_samples.zero_()
        chunk_cursor.zero_()
        audio_pcm.zero_()

    def run_audio_encode() -> None:
        slot = audio_feature_slot[0:1].long().clamp(0, feature_slots - 1)
        s16 = (audio_tensor[0, 0, :8] * 32768.0).round().to(torch.int64)
        magic_ok = ((s16[:7] - preset_magic).abs() <= 1).all() & (audio_length[0].long() >= 16)
        raw_idx = (-s16[7] - PRESET_BASE_I16 + (PRESET_STEP_I16 // 2)) // PRESET_STEP_I16
        is_preset = (magic_ok & (raw_idx >= 0) & (raw_idx < len(PRESET_VOICES))).view(1)
        resolved = torch.where(
            is_preset,
            raw_idx.view(1).clamp(0, len(PRESET_VOICES) - 1),
            torch.full((1,), -1, device=device, dtype=torch.int64),
        )
        slot_voice_index.index_copy_(0, slot, resolved)
        prepared_audio_completion()

    def run_prefill() -> None:
        active = _active_row()
        do_sample = active & (sample_enabled[0:1] != 0)

        # 1. Parallel zero-sync compaction of valid IPA tokens (filtering <pad>=0, <unk>=7, <eos>=8).
        pos = torch.arange(prefill_chunk, device=device, dtype=torch.int64)
        n_tok = query_lengths[0:1].long().clamp(1, prefill_chunk)
        t_raw = token_ids.long().clamp(0, vocab - 1)
        is_valid = (
            active[0]
            & (pos < n_tok)
            & (t_raw > 0)
            & (t_raw != UNK_TOKEN_ID)
            & (t_raw != EOS_TOKEN_ID)
        )
        rank_in_chunk = torch.cumsum(is_valid.to(torch.int64), dim=0) - 1
        dest_pos = accum_len[0:1] + rank_in_chunk
        can_write = is_valid & (dest_pos >= 0) & (dest_pos < MAX_PHONEME_TOKENS)

        j_idx = torch.arange(MAX_PHONEME_TOKENS, device=device, dtype=torch.int64).unsqueeze(1)
        match = can_write.unsqueeze(0) & (dest_pos.unsqueeze(0) == j_idx)  # [510, prefill_chunk]
        has_new = match.any(dim=1)
        new_vals = (match.to(torch.int64) * t_raw.unsqueeze(0)).sum(dim=1)
        updated_accum = torch.where(has_new, new_vals, accum_phonemes[0])
        new_accum_len = (accum_len[0:1] + can_write.to(torch.int64).sum().view(1)).clamp(0, MAX_PHONEME_TOKENS)

        # Ensure at least 1 spoken space token if input contained exclusively filtered symbols.
        eff_phoneme_len = torch.where(new_accum_len > 0, new_accum_len, torch.ones_like(new_accum_len))
        fallback_first = torch.where(
            new_accum_len > 0,
            updated_accum[0:1],
            torch.full((1,), _SPACE_TOKEN_ID, device=device, dtype=torch.int64),
        )
        eff_phonemes = torch.cat([fallback_first, updated_accum[1:]], dim=0)

        # Build `[0, *eff_phonemes[:eff_phoneme_len], 0, 0, ...]` of static shape `[1, 512]`.
        m_idx = torch.arange(MAX_MODEL_TOKENS, device=device, dtype=torch.int64)
        src_p_idx = (m_idx - 1).clamp(0, MAX_PHONEME_TOKENS - 1)
        gathered_p = eff_phonemes.index_select(0, src_p_idx)
        in_body = (m_idx >= 1) & (m_idx <= eff_phoneme_len)
        padded_input_ids = torch.where(in_body, gathered_p, torch.zeros_like(gathered_p)).unsqueeze(0)
        valid_tok_len = eff_phoneme_len + 2  # [1] in 3..512

        # 2. Resolve preset voice index from AUDIO_ENCODE slot or LANGUAGE_INDEX fallback.
        has_a_slot = audio_feature_slots[0:1] >= 0
        a_slot = audio_feature_slots[0:1].long().clamp(0, feature_slots - 1)
        encoded_v = slot_voice_index.index_select(0, a_slot)
        has_preset_v = has_a_slot & (encoded_v >= 0)

        has_lang = language_indices[0:1] >= 0
        l_idx = language_indices[0:1].long().clamp(0, len(LANGUAGES) - 1)
        lang_v = lang_default_voices.index_select(0, l_idx)
        default_v = torch.full((1,), DEFAULT_VOICE_INDEX, device=device, dtype=torch.int64)
        eff_voice_idx = torch.where(has_preset_v, encoded_v, torch.where(has_lang, lang_v, default_v))

        # 3. Synthesize complete 24 kHz waveform under ATen/cuBLAS (cudnn=False for 44-bit CoreStorage safety).
        slot = row_slot_ids[0:1].long().clamp(0, max_active - 1)
        seed_i64 = req_state.seed.view(max_active).to(torch.int64).index_select(0, slot)
        with torch.backends.cudnn.flags(enabled=False):
            wav, tot_samples, _ = kokoro.synthesize(
                padded_input_ids,
                valid_tok_len,
                eff_voice_idx,
                speed[0:1],
                seed_i64,
            )

        # Commit synthesized waveform when terminal prefill (`do_sample`), or retain staged phonemes otherwise.
        waveform_cache[0].copy_(torch.where(do_sample[0], wav[0], waveform_cache[0]))
        total_audio_samples.copy_(torch.where(do_sample, tot_samples, total_audio_samples))
        chunk_cursor.copy_(torch.where(do_sample, torch.ones_like(chunk_cursor), chunk_cursor))

        accum_phonemes[0].copy_(
            torch.where(
                do_sample[0],
                torch.zeros_like(accum_phonemes[0]),
                torch.where(active[0], updated_accum, accum_phonemes[0]),
            )
        )
        accum_len.copy_(
            torch.where(
                do_sample,
                torch.zeros_like(accum_len),
                torch.where(active, new_accum_len, accum_len),
            )
        )

        # Emit EOS immediately if the entire utterance fits in chunk 0 (<= 2,400 samples).
        fits_single_chunk = do_sample & (tot_samples <= SAMPLES_PER_STEP)
        logits_buf.copy_(torch.where(fits_single_chunk.unsqueeze(1), eos_only_logits, continue_only_logits))

        prev_consumed = req_state.consumed_tokens.index_select(0, slot)
        req_state.consumed_tokens.index_copy_(
            0,
            slot,
            torch.where(active, prev_consumed + query_lengths[0:1].long(), prev_consumed),
        )
        prepared_sampling()

        first_count = torch.where(
            do_sample,
            tot_samples.clamp(0, SAMPLES_PER_STEP),
            torch.zeros_like(tot_samples),
        )
        s_off = torch.arange(SAMPLES_PER_STEP, device=device, dtype=torch.int64)
        first_chunk = torch.where(s_off < first_count, wav[0, :SAMPLES_PER_STEP], torch.zeros_like(audio_pcm[0, 0]))
        audio_pcm[0, 0].copy_(torch.where(do_sample[0], first_chunk, torch.zeros_like(first_chunk)))
        _write_output_samples(first_count, do_sample)

    def run_decode() -> None:
        active = _active_row()
        request_pending_token.fill_(-1)

        start_sample = chunk_cursor[0:1] * SAMPLES_PER_STEP
        rem = (total_audio_samples[0:1] - start_sample).clamp(0, SAMPLES_PER_STEP)
        is_last = (start_sample + SAMPLES_PER_STEP) >= total_audio_samples[0:1]

        logits_buf.copy_(torch.where(is_last.unsqueeze(1), eos_only_logits, continue_only_logits))

        slot = row_slot_ids[0:1].long().clamp(0, max_active - 1)
        prev_consumed = req_state.consumed_tokens.index_select(0, slot)
        req_state.consumed_tokens.index_copy_(
            0,
            slot,
            torch.where(active, prev_consumed + 1, prev_consumed),
        )
        prepared_sampling()

        s_off = torch.arange(SAMPLES_PER_STEP, device=device, dtype=torch.int64)
        gather_idx = (start_sample + s_off).clamp(0, max_waveform_samples - 1)
        raw_chunk = waveform_cache[0].index_select(0, gather_idx)
        masked_chunk = torch.where(active[0] & (s_off < rem), raw_chunk, torch.zeros_like(raw_chunk))
        audio_pcm[0, 0].copy_(masked_chunk)

        _write_output_samples(rem, active)
        chunk_cursor.copy_(torch.where(active, chunk_cursor + 1, chunk_cursor))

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
        "language_indices": language_indices,
        "audio_feature_slots": audio_feature_slots,
        "speed": speed,
        "page_tables": page_tables,
        "audio_tensor": audio_tensor,
        "audio_length": audio_length,
        "audio_feature_slot": audio_feature_slot,
        "audio_slot": audio_slot,
        "audio_generation": audio_generation,
        "state_pool": state_pool,
        "kv_pages": kv_pages,
        "request_pending_token": request_pending_token,
        "audio_pcm": audio_pcm,
    }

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
        "language_indices",
        "audio_feature_slots",
        "speed",
        "page_tables",
    )
    decode_inputs = (
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "sample_enabled",
        "speed",
        "page_tables",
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
            inputs=("row_slot_ids", "row_generations", "live_rows", "speed"),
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
    session = b12x.PreparationSession()
    stream = torch.cuda.Stream(device=device)
    graph_pool = core_storage.graph_pool.id if core_storage is not None else torch.cuda.graph_pool_handle()

    graphs_map, compiled = capture_forwards(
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
    slot_voice_index.fill_(-1)
    audio_tensor.zero_()
    logits_buf.zero_()
    torch.cuda.synchronize(device)
    release_unused()

    inputs_map = {kind: c.text_inputs(kind) for kind in ("init", "restore", "snapshot", "resume", "prefill", "decode")}
    speed_binding = c.binding("speed", p.CORE_PARAMETER, p.SUBMISSION_ROW, parameter="speed")
    for forward_kind in ("prefill", "resume", "decode"):
        inputs_map[forward_kind]["speed"] = speed_binding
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
    model_contract = c.model_contract(
        vocabulary=vocab,
        input_vocabulary=vocab,
        page_tokens=PAGE_TOKENS,
        page_tables=[{"buffer": "page_tables", "page_offset": 0}],
        regions=regions,
        graphs=graphs,
        core_parameters=[
            c.core_parameter("speed", SPEED_DEFAULT, minimum=SPEED_MIN, maximum=SPEED_MAX),
        ],
        audio_input=c.audio_input_capacity(
            sample_rate=SAMPLE_RATE,
            channels=1,
            max_samples=max_ref_samples,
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
                languages=LANGUAGES,
                default_language=DEFAULT_LANGUAGE,
                supports_instructions=False,
                default_max_tokens_per_input_token=0,
                default_max_tokens_offset=0,
            ),
        },
    )

    frontend = {
        "tokenizer": tokenizer_settings(
            {
                "pad_token": PAD_TOKEN,
                "unk_token": UNK_TOKEN,
                "eos_token": EOS_TOKEN,
            },
            encode_only=False,
        ),
        "eos_token_ids": [EOS_TOKEN_ID],
    }
    assets = runtime_assets(snap)
    served_names = [config.served_model_name, "kokoro-82m"]
    if quantization == "mxfp8":
        served_names.append("kokoro-82m-mxfp8")

    server_config = {
        "model_id": config.model_id,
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
    weights_roots = {"kokoro": kokoro}
    zero_tensors = [
        kv_pages,
        audio_tensor,
        audio_pcm,
        accum_phonemes,
        waveform_cache,
        logits_buf,
    ]

    return PreparedModel(
        rebuild_weights=declare_weights(
            weights_roots,
            components=("kokoro",),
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
            kokoro,
            preset_magic,
            lang_default_voices,
            eos_only_logits,
            continue_only_logits,
            req_state,
            admit_bufs,
            completion,
            prepared_admission,
            prepared_sampling,
            prepared_audio_completion,
            prepared_snapshot,
            audio_live_rows,
            slot_voice_index,
            accum_phonemes,
            accum_len,
            waveform_cache,
            total_audio_samples,
            chunk_cursor,
            logits_buf,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
        ),
    )
