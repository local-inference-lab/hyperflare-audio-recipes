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
from ignition.components.capacity import request_capacity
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
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_VOICE_INDEX,
    EOS_TOKEN_ID,
    LANGUAGE_DEFAULT_VOICE_INDICES,
    LANGUAGES,
    MAX_CONCURRENCY_LIMIT,
    MAX_CONTEXT_TOKENS,
    MAX_MEL_FRAMES,
    MAX_MODEL_TOKENS,
    MAX_PHONEME_TOKENS,
    MAX_REF_AUDIO_SAMPLES,
    MAX_TOTAL_WAVEFORM_SAMPLES,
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
    max_total_waveform_samples: int | None = None
    max_active: int = DEFAULT_MAX_CONCURRENCY
    feature_slots: int = DEFAULT_FEATURE_SLOTS
    max_ref_audio_samples: int = MAX_REF_AUDIO_SAMPLES
    model_id: str = "hexgrad/Kokoro-82M"
    served_model_name: str = RECIPE.served_model_name

    def resolved_total_waveform_samples(self) -> int:
        if self.max_total_waveform_samples is not None:
            return self.max_total_waveform_samples
        if self.max_mel_frames == MAX_MEL_FRAMES:
            return MAX_TOTAL_WAVEFORM_SAMPLES
        return 2 * self.max_mel_frames * SAMPLES_PER_MEL_FRAME

    def __post_init__(self) -> None:
        if self.prefill_chunk <= 0 or self.max_context < PAGE_TOKENS or self.max_context % PAGE_TOKENS != 0:
            raise ValueError("max_context must be a positive multiple of PAGE_TOKENS and prefill_chunk positive")
        if self.prefill_chunk > self.max_context:
            raise ValueError("prefill_chunk must not exceed max_context")
        if type(self.max_active) is not int or not 1 <= self.max_active <= MAX_CONCURRENCY_LIMIT:
            raise ValueError(f"Kokoro-82M preparation requires max_active in [1, {MAX_CONCURRENCY_LIMIT}]")
        if self.max_mel_frames < 16:
            raise ValueError("max_mel_frames must be at least 16")
        if (
            self.max_total_waveform_samples is not None
            and self.max_total_waveform_samples < self.max_mel_frames * SAMPLES_PER_MEL_FRAME
        ):
            raise ValueError("max_total_waveform_samples must be at least max_mel_frames * SAMPLES_PER_MEL_FRAME")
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
        "max_total_waveform_samples": config.resolved_total_waveform_samples(),
        "max_active": config.max_active,
        "feature_slots": max(config.feature_slots, request_capacity(config.max_active)),
        "contract": "kokoro_82m.v3",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def fold_prefill_phoneme_chunk(
    *,
    slot: torch.Tensor,
    active: torch.Tensor,
    do_sample: torch.Tensor,
    token_ids: torch.Tensor,
    query_length: torch.Tensor,
    voice_idx: torch.Tensor,
    speed_row: torch.Tensor,
    seed_i64: torch.Tensor,
    accum_phonemes: torch.Tensor,
    accum_len: torch.Tensor,
    waveform_cache: torch.Tensor,
    total_audio_samples: torch.Tensor,
    chunk_cursor: torch.Tensor,
    synthesize_fn: Any,
    prefill_chunk: int = PREFILL_CHUNK_TOKENS,
    vocab: int = VOCAB_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold one `prefill_512` phoneme chunk into per-slot state without host synchronization.

    When `active` is true, `accum_len[slot] > 0`, and `(accum_len[slot] + valid_chunk_count)`
    exceeds `MAX_PHONEME_TOKENS` (`510`), synthesizes the staged `accum_phonemes[slot]`
    (`<= 510` phonemes), scatter-appends its samples into `waveform_cache[slot]` starting at
    `total_audio_samples[slot]` (clamped to `waveform_cache.shape[1]`), advances
    `total_audio_samples[slot]`, and stages the incoming chunk's tokens in `accum_phonemes[slot]`.
    On the terminal chunk (`do_sample`), synthesizes the remaining staged `accum_phonemes[slot]`,
    appends its samples into `waveform_cache[slot]`, advances `total_audio_samples[slot]`, clears
    `accum_phonemes[slot]` and `accum_len[slot]`, sets `chunk_cursor[slot] = 1`, and returns
    `(waveform_cache[slot, :SAMPLES_PER_STEP], total_audio_samples[slot])`.
    """
    device = token_ids.device
    max_total_samples = waveform_cache.shape[1]
    cur_accum = accum_phonemes.index_select(0, slot)[0]
    cur_accum_len = accum_len.index_select(0, slot)
    prev_wav = waveform_cache.index_select(0, slot)
    prev_tot = total_audio_samples.index_select(0, slot)
    prev_cursor = chunk_cursor.index_select(0, slot)

    # 1. Parallel zero-sync compaction of valid IPA tokens (filtering <pad>=0, <unk>=7, <eos>=8).
    pos = torch.arange(prefill_chunk, device=device, dtype=torch.int64)
    n_tok = query_length.long().clamp(1, prefill_chunk)
    t_raw = token_ids.long().clamp(0, vocab - 1)
    is_valid = (
        active[0]
        & (pos < n_tok)
        & (t_raw > 0)
        & (t_raw != UNK_TOKEN_ID)
        & (t_raw != EOS_TOKEN_ID)
    )
    valid_chunk_count = is_valid.to(torch.int64).sum().view(1)
    rank_in_chunk = torch.cumsum(is_valid.to(torch.int64), dim=0) - 1
    j_idx = torch.arange(MAX_PHONEME_TOKENS, device=device, dtype=torch.int64).unsqueeze(1)

    dest_append = cur_accum_len + rank_in_chunk
    can_append = is_valid & (dest_append >= 0) & (dest_append < MAX_PHONEME_TOKENS)
    match_append = can_append.unsqueeze(0) & (dest_append.unsqueeze(0) == j_idx)
    appended_vals = (match_append.to(torch.int64) * t_raw.unsqueeze(0)).sum(dim=1)
    appended_accum = torch.where(match_append.any(dim=1), appended_vals, cur_accum)
    appended_len = (cur_accum_len + can_append.to(torch.int64).sum().view(1)).clamp(0, MAX_PHONEME_TOKENS)

    can_fresh = is_valid & (rank_in_chunk >= 0) & (rank_in_chunk < MAX_PHONEME_TOKENS)
    match_fresh = can_fresh.unsqueeze(0) & (rank_in_chunk.unsqueeze(0) == j_idx)
    fresh_accum = (match_fresh.to(torch.int64) * t_raw.unsqueeze(0)).sum(dim=1)
    fresh_len = can_fresh.to(torch.int64).sum().view(1).clamp(0, MAX_PHONEME_TOKENS)

    m_idx = torch.arange(MAX_MODEL_TOKENS, device=device, dtype=torch.int64)
    src_p_idx = (m_idx - 1).clamp(0, MAX_PHONEME_TOKENS - 1)
    w_idx = torch.arange(max_total_samples, device=device, dtype=torch.int64)

    def _build_padded_model_inputs(phonemes_1d: torch.Tensor, plen_1d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        eff_len = torch.where(plen_1d > 0, plen_1d, torch.ones_like(plen_1d)).clamp(1, MAX_PHONEME_TOKENS)
        fallback_first = torch.where(
            plen_1d > 0,
            phonemes_1d[0:1],
            torch.full((1,), _SPACE_TOKEN_ID, device=device, dtype=torch.int64),
        )
        eff_phonemes = torch.cat([fallback_first, phonemes_1d[1:]], dim=0)
        gathered_p = eff_phonemes.index_select(0, src_p_idx)
        in_body = (m_idx >= 1) & (m_idx <= eff_len)
        padded_ids = torch.where(in_body, gathered_p, torch.zeros_like(gathered_p)).unsqueeze(0)
        return padded_ids, eff_len + 2

    def _scatter_append_waveform(
        cache_row: torch.Tensor,
        cur_total: torch.Tensor,
        seg_wav: torch.Tensor,
        seg_samples: torch.Tensor,
        commit: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seg_cap = seg_wav.shape[1]
        rem_cap = (max_total_samples - cur_total).clamp(min=0)
        add_n = torch.minimum(seg_samples.clamp(0, seg_cap), rem_cap)
        rel = w_idx - cur_total
        in_seg = commit[0] & (rel >= 0) & (rel < add_n)
        gathered_seg = seg_wav.index_select(1, rel.clamp(0, seg_cap - 1))
        next_row = torch.where(in_seg.unsqueeze(0), gathered_seg, cache_row)
        next_tot = torch.where(commit, cur_total + add_n, cur_total)
        return next_row, next_tot

    # 2. Synthesize staged prefix when adding the incoming chunk exceeds MAX_PHONEME_TOKENS (510).
    do_flush = active & (cur_accum_len > 0) & ((cur_accum_len + valid_chunk_count) > MAX_PHONEME_TOKENS)
    flush_ids, flush_tok_len = _build_padded_model_inputs(cur_accum, cur_accum_len)
    wav_flush, tot_flush, _ = synthesize_fn(
        flush_ids,
        flush_tok_len,
        voice_idx,
        speed_row,
        seed_i64 ^ prev_tot,
    )
    mid_wav, mid_tot = _scatter_append_waveform(prev_wav, prev_tot, wav_flush, tot_flush, do_flush)

    staged_accum = torch.where(
        do_flush[0],
        fresh_accum,
        torch.where(active[0], appended_accum, cur_accum),
    )
    staged_len = torch.where(
        do_flush,
        fresh_len,
        torch.where(active, appended_len, cur_accum_len),
    )

    # 3. On the terminal prefill chunk (`do_sample`), synthesize remaining `staged_accum` and append.
    term_ids, term_tok_len = _build_padded_model_inputs(staged_accum, staged_len)
    wav_term, tot_term, _ = synthesize_fn(
        term_ids,
        term_tok_len,
        voice_idx,
        speed_row,
        seed_i64 ^ mid_tot,
    )
    final_wav, final_tot = _scatter_append_waveform(mid_wav, mid_tot, wav_term, tot_term, do_sample)

    waveform_cache.index_copy_(0, slot, final_wav)
    total_audio_samples.index_copy_(0, slot, final_tot)
    chunk_cursor.index_copy_(0, slot, torch.where(do_sample, torch.ones_like(prev_cursor), prev_cursor))

    next_slot_accum = torch.where(do_sample[0], torch.zeros_like(staged_accum), staged_accum)
    next_slot_len = torch.where(do_sample, torch.zeros_like(staged_len), staged_len)
    accum_phonemes.index_copy_(0, slot, next_slot_accum.unsqueeze(0))
    accum_len.index_copy_(0, slot, next_slot_len)

    return final_wav[:, :SAMPLES_PER_STEP], final_tot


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
    record_slots = request_capacity(max_active)
    prefill_chunk = config.prefill_chunk
    max_ctx = config.max_context
    pages = max_active * (max_ctx // PAGE_TOKENS)
    max_mel_frames = config.max_mel_frames
    max_total_waveform_samples = config.resolved_total_waveform_samples()
    feature_slots = max(config.feature_slots, record_slots)
    max_ref_samples = config.max_ref_audio_samples
    vocab = VOCAB_SIZE

    if core_storage is not None:
        state_pool = core_storage.device_allocate(
            "continuations",
            (record_slots + 1, 512),
            torch.uint8,
            group="STATE_ROWS",
            maximum=record_slots + 1,
            units=record_slots + 1,
        )
        kv_pages = core_storage.device_allocate(
            "kv_pages",
            (pages, 1024),
            torch.uint8,
            group="KV_PAGES",
            maximum=max(4096, pages),
            units=pages,
        )
    else:
        state_pool = torch.zeros((record_slots + 1, 512), device=device, dtype=torch.uint8)
        kv_pages = torch.zeros((pages, 1024), device=device, dtype=torch.uint8)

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

    # Standard Helios AR streaming speech runtime buffers (`record_slots` physical slots, `max_active` batch rows).
    completion = CompletionOutputs.allocate((2, record_slots, 24), device=device)
    req_state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=record_slots)
    admit_bufs = AdmissionBuffers.allocate(device, vocab_size=vocab, capacity=record_slots)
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

    # Audio output readback buffers: `[max_active, 1, SAMPLES_PER_STEP]` for decode/resume and `[1, 1, SAMPLES_PER_STEP]` for prefill.
    audio_pcm = torch.zeros((max_active, 1, SAMPLES_PER_STEP), device=device, dtype=torch.float32)
    audio_pcm_prefill = torch.zeros((1, 1, SAMPLES_PER_STEP), device=device, dtype=torch.float32)

    # Per-slot synthesis state: accumulated phoneme buffer, synthesized 24 kHz waveform, and chunk cursor.
    accum_phonemes = torch.zeros((record_slots, MAX_PHONEME_TOKENS), device=device, dtype=torch.int64)
    accum_len = torch.zeros(record_slots, device=device, dtype=torch.int64)
    waveform_cache = torch.zeros((record_slots, max_total_waveform_samples), device=device, dtype=torch.float32)
    total_audio_samples = torch.zeros(record_slots, device=device, dtype=torch.int64)
    chunk_cursor = torch.zeros(record_slots, device=device, dtype=torch.int64)
    logits_buf = torch.zeros((max_active, vocab), device=device, dtype=torch.float32)

    prepared_admission = PreparedAdmission(
        req_state,
        admit_bufs,
        completion,
        frame_index,
        submission_sequence,
        capacity=record_slots,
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

    row_arange = torch.arange(max_active, device=device, dtype=torch.int64)
    slot_arange = torch.arange(record_slots, device=device, dtype=torch.int64)
    sample_arange = torch.arange(SAMPLES_PER_STEP, device=device, dtype=torch.int64)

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
        audio_pcm_prefill,
        accum_phonemes,
        accum_len,
        waveform_cache,
        total_audio_samples,
        chunk_cursor,
        logits_buf,
        row_arange,
        slot_arange,
        sample_arange,
        *completion.buffers().values(),
    )

    def _clear_output_samples() -> None:
        f_idx = (frame_index & 1).long()
        cur_frame = completion.records.index_select(0, f_idx)[0]
        updated = torch.cat(
            [cur_frame[:, :7], torch.zeros_like(cur_frame[:, 7:8]), cur_frame[:, 8:]],
            dim=1,
        )
        completion.records.index_copy_(0, f_idx, updated.unsqueeze(0))

    def _write_slot_output_samples(
        slot_active: torch.Tensor,
        slot_samples: torch.Tensor,
    ) -> None:
        f_idx = (frame_index & 1).long()
        cur_frame = completion.records.index_select(0, f_idx)[0]
        status = cur_frame[:, 5]
        valid_emit = slot_active & ((status == 1) | (status == 2))
        out_col = torch.where(
            valid_emit,
            slot_samples.to(cur_frame.dtype),
            torch.zeros_like(status),
        ).unsqueeze(1)
        updated = torch.cat([cur_frame[:, :7], out_col, cur_frame[:, 8:]], dim=1)
        completion.records.index_copy_(0, f_idx, updated.unsqueeze(0))

    def run_init() -> None:
        prepared_admission.validate()
        cnt = admit_bufs.admission_count[0].to(torch.int64).clamp(0, record_slots)
        adm_idx = slot_arange < cnt
        adm_slots = admit_bufs.admission_slots[:record_slots].to(torch.int64)
        valid_adm = (
            adm_idx
            & (adm_slots >= 0)
            & (adm_slots < record_slots)
            & (prepared_admission.errors[:record_slots] == 0)
        )
        reset_mask = (valid_adm.unsqueeze(1) & (adm_slots.unsqueeze(1) == slot_arange.unsqueeze(0))).any(dim=0)

        req_state.consumed_tokens.masked_fill_(reset_mask, 0)
        prepared_admission.apply()
        _clear_output_samples()

        m2 = reset_mask.unsqueeze(1)
        accum_phonemes.masked_fill_(m2, 0)
        accum_len.masked_fill_(reset_mask, 0)
        waveform_cache.masked_fill_(m2, 0.0)
        total_audio_samples.masked_fill_(reset_mask, 0)
        chunk_cursor.masked_fill_(reset_mask, 0)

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
        _clear_output_samples()

    def run_prefill() -> None:
        slot = row_slot_ids[0:1].long().clamp(0, record_slots - 1)
        st = req_state.status.index_select(0, slot)
        gen = req_state.generation.index_select(0, slot)
        active = (
            (live_rows[0:1] > 0)
            & (row_slot_ids[0:1] >= 0)
            & (row_slot_ids[0:1] < record_slots)
            & (st == 1)
            & (gen == row_generations[0:1])
        )
        do_sample = active & (sample_enabled[0:1] != 0)

        # 1. Resolve preset voice index from AUDIO_ENCODE slot or LANGUAGE_INDEX fallback.
        has_a_slot = audio_feature_slots[0:1] >= 0
        a_slot = audio_feature_slots[0:1].long().clamp(0, feature_slots - 1)
        encoded_v = slot_voice_index.index_select(0, a_slot)
        has_preset_v = has_a_slot & (encoded_v >= 0)

        has_lang = language_indices[0:1] >= 0
        l_idx = language_indices[0:1].long().clamp(0, len(LANGUAGES) - 1)
        lang_v = lang_default_voices.index_select(0, l_idx)
        default_v = torch.full((1,), DEFAULT_VOICE_INDEX, device=device, dtype=torch.int64)
        eff_voice_idx = torch.where(has_preset_v, encoded_v, torch.where(has_lang, lang_v, default_v))

        # 2. Fold incoming prefill_512 phoneme chunk into `waveform_cache[slot]` under ATen/cuBLAS (cudnn=False).
        seed_i64 = req_state.seed.view(record_slots).to(torch.int64).index_select(0, slot)
        with torch.backends.cudnn.flags(enabled=False):
            head_wav, final_tot = fold_prefill_phoneme_chunk(
                slot=slot,
                active=active,
                do_sample=do_sample,
                token_ids=token_ids,
                query_length=query_lengths[0:1],
                voice_idx=eff_voice_idx,
                speed_row=speed[0:1],
                seed_i64=seed_i64,
                accum_phonemes=accum_phonemes,
                accum_len=accum_len,
                waveform_cache=waveform_cache,
                total_audio_samples=total_audio_samples,
                chunk_cursor=chunk_cursor,
                synthesize_fn=kokoro.synthesize,
                prefill_chunk=prefill_chunk,
                vocab=vocab,
            )

        # Emit EOS immediately if the entire utterance fits in chunk 0 (<= 2,400 samples).
        fits_single_chunk = do_sample & (final_tot <= SAMPLES_PER_STEP)
        logits_buf[0:1].copy_(
            torch.where(fits_single_chunk.unsqueeze(1), eos_only_logits[0:1], continue_only_logits[0:1])
        )

        prev_pending = request_pending_token.index_select(0, slot)
        request_pending_token.index_copy_(
            0,
            slot,
            torch.where(active, torch.full_like(prev_pending, -1), prev_pending),
        )
        prev_consumed = req_state.consumed_tokens.index_select(0, slot)
        req_state.consumed_tokens.index_copy_(
            0,
            slot,
            torch.where(active, prev_consumed + query_lengths[0:1].long(), prev_consumed),
        )
        prepared_sampling()

        first_count = torch.where(
            do_sample,
            final_tot.clamp(0, SAMPLES_PER_STEP),
            torch.zeros_like(final_tot),
        )
        first_chunk = torch.where(
            sample_arange < first_count,
            head_wav[0, :SAMPLES_PER_STEP],
            torch.zeros_like(audio_pcm_prefill[0, 0]),
        )
        masked_first = torch.where(do_sample[0], first_chunk, torch.zeros_like(first_chunk))
        audio_pcm_prefill[0, 0].copy_(masked_first)
        audio_pcm[0, 0].copy_(masked_first)

        slot_mask = (slot_arange == slot[0]) & do_sample[0]
        slot_counts = torch.where(slot_mask, first_count[0], torch.zeros_like(slot_arange))
        _write_slot_output_samples(slot_mask, slot_counts)

    def run_decode() -> None:
        slots = row_slot_ids.to(torch.int64).clamp(0, record_slots - 1)
        in_live = (
            (row_arange < live_rows[0].to(torch.int64))
            & (row_slot_ids >= 0)
            & (row_slot_ids < record_slots)
        )
        st = req_state.status.index_select(0, slots)
        gen = req_state.generation.index_select(0, slots)
        active = in_live & (st == 1) & (gen == row_generations)

        match_bs = active.unsqueeze(1) & (slots.unsqueeze(1) == slot_arange.unsqueeze(0))
        slot_active = match_bs.any(dim=0)
        slot_row_idx = match_bs.to(torch.int64).argmax(dim=0)

        request_pending_token.masked_fill_(slot_active, -1)

        cur_cursor = chunk_cursor.index_select(0, slots)
        tot_samp = total_audio_samples.index_select(0, slots)
        start_sample = cur_cursor * SAMPLES_PER_STEP
        rem = (tot_samp - start_sample).clamp(0, SAMPLES_PER_STEP)
        is_last = (start_sample + SAMPLES_PER_STEP) >= tot_samp

        logits_buf.copy_(torch.where(is_last.unsqueeze(1), eos_only_logits, continue_only_logits))

        req_state.consumed_tokens.copy_(
            torch.where(slot_active, req_state.consumed_tokens + 1, req_state.consumed_tokens)
        )
        prepared_sampling()

        s_off = sample_arange.unsqueeze(0)
        gather_idx = (start_sample.unsqueeze(1) + s_off).clamp(0, max_total_waveform_samples - 1)
        slot_wavs = waveform_cache.index_select(0, slots)
        raw_chunks = torch.gather(slot_wavs, 1, gather_idx)
        masked_chunks = torch.where(
            active.unsqueeze(1) & (s_off < rem.unsqueeze(1)),
            raw_chunks,
            torch.zeros_like(raw_chunks),
        )
        audio_pcm[:, 0, :].copy_(masked_chunks)

        rem_by_slot = rem.index_select(0, slot_row_idx)
        _write_slot_output_samples(slot_active, rem_by_slot)
        chunk_cursor.copy_(torch.where(slot_active, chunk_cursor + 1, chunk_cursor))

    def run_snapshot() -> None:
        prepared_snapshot()
        _clear_output_samples()

    admit_map = {f.name: getattr(admit_bufs, f.name) for f in fields(admit_bufs)}
    memory_capacity = torch.tensor([record_slots + 1, pages], device=device, dtype=torch.int64)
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
        "audio_pcm_prefill": audio_pcm_prefill,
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
    audio_rb_prefill = (OutputReadback("audio_pcm_prefill", rank_zero_only=True),)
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
            batch_capacity=1,
            token_capacity=prefill_chunk,
            inputs=prefill_inputs,
            output_bindings=audio_rb_prefill,
        ),
        "decode_1": GraphSignature(
            kind="decode",
            batch_capacity=max_active,
            token_capacity=1,
            inputs=decode_inputs,
            output_bindings=audio_rb,
        ),
    }
    def run_resume() -> None:
        sample_enabled.fill_(1)
        run_decode()

    forwards = {
        "init": run_init,
        "restore": run_init,
        "snapshot": run_snapshot,
        "resume": run_resume,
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
    req_state.generation.zero_()
    req_state.consumed_tokens.zero_()
    req_state.generated_tokens.zero_()
    req_state.pending_token.fill_(-1)
    req_state.status.zero_()
    req_state.error_code.zero_()
    slot_voice_index.fill_(-1)
    accum_phonemes.zero_()
    accum_len.zero_()
    waveform_cache.zero_()
    total_audio_samples.zero_()
    chunk_cursor.zero_()
    audio_tensor.zero_()
    audio_pcm.zero_()
    audio_pcm_prefill.zero_()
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
    audio_out_prefill = [c.output_binding("audio_pcm_prefill", p.AUDIO_PCM_F32, rate_hz=SAMPLE_RATE, default_variant=False)]
    audio_out_resume = [c.output_binding("audio_pcm", p.AUDIO_PCM_F32, rate_hz=SAMPLE_RATE, default_variant=False)]
    audio_out_decode = [c.output_binding("audio_pcm", p.AUDIO_PCM_F32, rate_hz=SAMPLE_RATE, default_variant=True)]
    graphs = c.graph_contracts(
        signatures,
        inputs_map,
        continuation=continuation,
        pending=pending,
        outputs={prefill_name: audio_out_prefill, "resume": audio_out_resume, "decode_1": audio_out_decode},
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
        "pages": pages,
        "state_rows": record_slots,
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
        audio_pcm_prefill,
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
            "pages": pages,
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
