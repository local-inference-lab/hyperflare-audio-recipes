# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios CUDA-graph preparation bootstrap for single-GPU Cohere Transcribe 2 cores.

Supports both the 2B and Nano checkpoint variants through configuration parsed
by ``CohereTranscribe2Config``. Exposes offline contract and frontend builders so
CPU tests and ``prepare()`` share one definition of the exported core contract.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import torch
from ignition.components.capacity import request_capacity
from ignition.components.completion import VECTOR_TOKENS_FIELD, CompletionOutputs
from ignition.components.sampling import (
    AdmissionBuffers,
    DeviceRequestState,
    PreparedAdmission,
    PreparedCompletion,
    PreparedSampling,
)
from ignition.components.state_transfer import StateCommands
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import (
    PromptEncoder,
    prepare_frontend,
    verified_file_asset,
)
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import CohereTranscribe2Config
from .model import load_cohere_transcribe_2_from_safetensors
from .recipe import (
    COHERE_CHANNELS,
    COHERE_DEFAULT_LANGUAGE,
    COHERE_LANGUAGES,
    COHERE_MAX_ENCODER_FRAMES,
    COHERE_MAX_SAMPLES,
    COHERE_MIN_SIGNAL_SAMPLES,
    COHERE_PROMPT_TEMPLATE,
    COHERE_SAMPLE_RATE,
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MAX_TOKENS_OFFSET,
    DEFAULT_MAX_TOKENS_PER_SECOND,
    EOS_TOKEN_ID,
    MAX_CONCURRENCY_LIMIT,
    MAX_CONTEXT_TOKENS,
    MAX_PREFILL_CHUNK_TOKENS,
    PAGE_TOKENS,
    PREFILL_CHUNK_TOKENS,
    SAMPLING_DEFAULTS,
    CohereTranscribe2Parameters,
    decode_batch_capacities,
)

AUDIO_ENCODE_INPUTS: tuple[str, ...] = (
    "audio_slot",
    "audio_generation",
    "audio_feature_slot",
    "audio_length",
    "audio_tensor",
)
# Omit `language_indices` so omitted or `"auto"` request language selects `<|unklang|>`.
PREFILL_INPUTS: tuple[str, ...] = (
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "query_lengths",
    "sample_enabled",
    "token_ids",
    "audio_feature_slots",
    "page_tables",
)
DECODE_INPUTS: tuple[str, ...] = (
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "query_lengths",
    "sample_enabled",
    "page_tables",
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU Cohere Transcribe 2 graph capture."""

    parameters: CohereTranscribe2Parameters = field(default_factory=CohereTranscribe2Parameters)
    device: int = 0
    prefill_chunk: int = PREFILL_CHUNK_TOKENS
    max_context: int = MAX_CONTEXT_TOKENS
    max_active: int = DEFAULT_MAX_CONCURRENCY
    feature_slots: int = DEFAULT_FEATURE_SLOTS

    def __post_init__(self) -> None:
        if (
            type(self.prefill_chunk) is not int
            or not (PAGE_TOKENS <= self.prefill_chunk <= MAX_PREFILL_CHUNK_TOKENS)
            or self.prefill_chunk % PAGE_TOKENS != 0
        ):
            raise ValueError(
                f"prefill_chunk must be a multiple of {PAGE_TOKENS} in "
                f"[{PAGE_TOKENS}, {MAX_PREFILL_CHUNK_TOKENS}], got {self.prefill_chunk!r}"
            )
        if self.max_context < PAGE_TOKENS or self.max_context % PAGE_TOKENS != 0:
            raise ValueError(
                f"max_context must be a positive multiple of {PAGE_TOKENS}, got {self.max_context}"
            )
        if self.prefill_chunk > self.max_context - PAGE_TOKENS:
            raise ValueError(
                f"prefill_chunk ({self.prefill_chunk}) must not exceed "
                f"max_context - {PAGE_TOKENS} ({self.max_context - PAGE_TOKENS})"
            )
        if type(self.max_active) is not int or not 1 <= self.max_active <= MAX_CONCURRENCY_LIMIT:
            raise ValueError(
                "Cohere Transcribe 2 preparation requires max_active in "
                f"[1, {MAX_CONCURRENCY_LIMIT}], got {self.max_active!r}"
            )
        if self.feature_slots < 1:
            raise ValueError(f"feature_slots must be positive, got {self.feature_slots}")


def expected_state_row_capacity(max_active: int) -> int:
    """Return the exact ``STATE_ROWS`` capacity allocated for ``max_active``."""
    if type(max_active) is not int or not 1 <= max_active <= MAX_CONCURRENCY_LIMIT:
        raise ValueError(
            f"max_active must be an integer in [1, {MAX_CONCURRENCY_LIMIT}], got {max_active!r}"
        )
    # Helios reserves max_active + 1 execution STATE_ROWS (width 1); any surplus
    # enables prefix-cache snapshot/restore slots.
    return max_active + 1


def expected_input_buffer_shapes(
    max_active: int,
    *,
    prefill_chunk: int = PREFILL_CHUNK_TOKENS,
    max_context: int = MAX_CONTEXT_TOKENS,
) -> dict[str, tuple[int, ...]]:
    """Return the exact Helios input buffer shapes allocated by ``prepare()``."""
    if type(max_active) is not int or not 1 <= max_active <= MAX_CONCURRENCY_LIMIT:
        raise ValueError(
            f"max_active must be an integer in [1, {MAX_CONCURRENCY_LIMIT}], got {max_active!r}"
        )
    if (
        type(prefill_chunk) is not int
        or not (PAGE_TOKENS <= prefill_chunk <= MAX_PREFILL_CHUNK_TOKENS)
        or prefill_chunk % PAGE_TOKENS != 0
    ):
        raise ValueError(
            f"prefill_chunk must be a multiple of {PAGE_TOKENS} in "
            f"[{PAGE_TOKENS}, {MAX_PREFILL_CHUNK_TOKENS}], got {prefill_chunk!r}"
        )
    if (
        type(max_context) is not int
        or max_context < PAGE_TOKENS
        or max_context % PAGE_TOKENS != 0
    ):
        raise ValueError(
            f"max_context must be a positive multiple of {PAGE_TOKENS}, got {max_context!r}"
        )
    if prefill_chunk > max_context - PAGE_TOKENS:
        raise ValueError(
            f"prefill_chunk ({prefill_chunk}) must not exceed "
            f"max_context - {PAGE_TOKENS} ({max_context - PAGE_TOKENS})"
        )
    record_slots = request_capacity(max_active)
    pages_per_seq = max_context // PAGE_TOKENS
    return {
        "row_slot_ids": (record_slots,),
        "row_generations": (record_slots,),
        "live_rows": (1,),
        "query_lengths": (record_slots,),
        "sample_enabled": (record_slots,),
        "token_ids": (prefill_chunk,),
        "audio_feature_slots": (record_slots,),
        "page_tables": (record_slots, pages_per_seq),
        "audio_tensor": (1, COHERE_CHANNELS, COHERE_MAX_SAMPLES),
        "audio_length": (1,),
        "audio_feature_slot": (1,),
        "audio_slot": (1,),
        "audio_generation": (1,),
        "state_request_slots": (record_slots,),
        "state_source_slots": (record_slots,),
        "state_destination_slots": (record_slots,),
        "state_operation": (record_slots,),
        "state_expected_consumed": (record_slots,),
        "state_num_ops": (1,),
    }


def runtime_assets(snapshot: str | Path) -> dict[str, dict[str, str]]:
    """Return the verified tokenizer asset for a raw-text transcription core."""
    tokenizer_path = Path(snapshot) / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Cohere Transcribe 2 snapshot {Path(snapshot)} requires tokenizer.json"
        )
    return {"tokenizer": verified_file_asset(tokenizer_path)}


def build_frontend_settings(
    snapshot: str | Path,
    *,
    eos_token_id: int = EOS_TOKEN_ID,
) -> dict[str, Any]:
    """Build Helios frontend settings using raw-text prompt encoding and explicit EOS IDs."""
    return prepare_frontend(
        snapshot,
        eos_token_ids=[eos_token_id],
        prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT,
        encode_only=False,
    )


def build_frontend_contract() -> dict[str, Any]:
    """Build the dedicated ASR frontend contract for Cohere Transcribe 2."""
    return {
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
        "transcription": c.transcription_frontend(
            prompt_template=COHERE_PROMPT_TEMPLATE,
            translation_prompt_template="",
            languages=COHERE_LANGUAGES,
            default_language=COHERE_DEFAULT_LANGUAGE,
            default_max_tokens_per_second=DEFAULT_MAX_TOKENS_PER_SECOND,
            default_max_tokens_offset=DEFAULT_MAX_TOKENS_OFFSET,
        ),
    }


def build_audio_input_capacity(
    *,
    feature_slots: int = DEFAULT_FEATURE_SLOTS,
) -> dict[str, Any]:
    """Build the single-channel 16 kHz audio input capacity declaration."""
    return c.audio_input_capacity(
        sample_rate=COHERE_SAMPLE_RATE,
        channels=COHERE_CHANNELS,
        max_samples=COHERE_MAX_SAMPLES,
        feature_slots=feature_slots,
        supports_ref_text=False,
    )


def build_server_names(cfg: CohereTranscribe2Config) -> tuple[str, list[str]]:
    """Return canonical ``model_id`` and served alias names for ``cfg``."""
    if cfg.variant_name == "cohere-transcribe-2-2b":
        return (
            "CohereLabs/cohere-transcribe-2.0",
            [
                "Cohere Transcribe 2",
                "cohere-transcribe-2-2b",
                "CohereLabs/cohere-transcribe-2.0",
            ],
        )
    if cfg.variant_name == "cohere-transcribe-2-nano":
        return (
            "CohereLabs/cohere-transcribe-2.0-nano",
            [
                "Cohere Transcribe 2 Nano",
                "cohere-transcribe-2-nano",
                "CohereLabs/cohere-transcribe-2.0-nano",
            ],
        )
    return (
        "CohereLabs/cohere-transcribe-2.0",
        [cfg.served_model_name, cfg.variant_name],
    )


def build_model_contract(
    cfg: CohereTranscribe2Config,
    *,
    signatures: Mapping[str, GraphSignature],
    buffers: dict[str, torch.Tensor],
    kv_pages: torch.Tensor,
    feature_slots: int = DEFAULT_FEATURE_SLOTS,
) -> dict[str, Any]:
    """Build the version-3 Helios ``ModelContract`` for a Cohere Transcribe 2 core."""
    inputs_map = {
        kind: c.text_inputs(kind)
        for kind in ("init", "restore", "snapshot", "resume", "prefill", "decode")
    }
    audio_sig = signatures.get("audio_encode")
    audio_fields = audio_sig.inputs if audio_sig is not None else AUDIO_ENCODE_INPUTS
    inputs_map["audio_encode"] = c.audio_encode_inputs(audio_fields)
    continuation = c.state_view("state_pool", 64 * 8)
    pending = c.state_view("request_pending_token", 8)
    graphs = c.graph_contracts(
        signatures,
        inputs_map,
        continuation=continuation,
        pending=pending,
        buffers=buffers,
    )
    regions = [
        {
            "kind": p.CONTINUATION_STATE,
            "storage": continuation,
            "tokens_per_record": 1,
            "window_tokens": 0,
        },
        c.history_region(buffers, "kv_pages", kv_pages, p.PAGED_KEY_VALUE),
    ]
    return c.model_contract(
        vocabulary=cfg.vocab_size,
        input_vocabulary=cfg.vocab_size,
        page_tokens=PAGE_TOKENS,
        page_tables=[{"buffer": "page_tables", "page_offset": 0}],
        regions=regions,
        graphs=graphs,
        audio_input=build_audio_input_capacity(feature_slots=feature_slots),
        frontend=build_frontend_contract(),
    )


def _record_numeric_buffers(*items: Any) -> None:
    """Register non-weight numeric tensors so initial integer and float constants persist."""
    for item in items:
        if isinstance(item, torch.Tensor):
            record_numeric_tensor(item)
        elif hasattr(item, "__dataclass_fields__"):
            for f in fields(item):
                val = getattr(item, f.name)
                if isinstance(val, torch.Tensor):
                    record_numeric_tensor(val)


def _commit_audio_encode_state(
    *,
    ck: torch.Tensor,
    cv: torch.Tensor,
    valid_enc_frames: torch.Tensor,
    audio_length: torch.Tensor,
    audio_slot: torch.Tensor,
    audio_generation: torch.Tensor,
    audio_feature_slot: torch.Tensor,
    audio_live_rows: torch.Tensor,
    req_status: torch.Tensor,
    req_generation: torch.Tensor,
    cross_kv_k: torch.Tensor,
    cross_kv_v: torch.Tensor,
    cross_enc_lengths: torch.Tensor,
    cross_audio_valid: torch.Tensor,
    cross_owner_slot: torch.Tensor,
    cross_owner_gen: torch.Tensor,
    active_audio_slot: torch.Tensor,
    has_audio_slot: torch.Tensor,
    record_slots: int,
    feature_slots: int,
) -> None:
    """Commit projected cross-KV and ownership only for live, generation-matched audio slots."""
    raw_req_slot = audio_slot[0:1].long()
    req_in_range = (raw_req_slot >= 0) & (raw_req_slot < record_slots)
    safe_req_slot = raw_req_slot.clamp(0, record_slots - 1)
    req_st = req_status.index_select(0, safe_req_slot)
    req_gen = req_generation.index_select(0, safe_req_slot)
    raw_feat_slot = audio_feature_slot[0:1].long()
    valid_audio = (
        (raw_feat_slot >= 0)
        & (raw_feat_slot < feature_slots)
        & req_in_range
        & (req_st == 1)
        & (req_gen == audio_generation[0:1])
        & (audio_live_rows > 0)
    )
    safe_slot = raw_feat_slot.clamp(0, feature_slots - 1)
    prev_ck = cross_kv_k.index_select(0, safe_slot)
    prev_cv = cross_kv_v.index_select(0, safe_slot)
    prev_len = cross_enc_lengths.index_select(0, safe_slot)
    prev_valid = cross_audio_valid.index_select(0, safe_slot)
    prev_owner_slot = cross_owner_slot.index_select(0, safe_slot)
    prev_owner_gen = cross_owner_gen.index_select(0, safe_slot)
    prev_active_slot = active_audio_slot.index_select(0, safe_req_slot)
    prev_has_slot = has_audio_slot.index_select(0, safe_req_slot)
    audio_has_signal = audio_length[0:1].long() >= COHERE_MIN_SIGNAL_SAMPLES
    mask_5d = valid_audio.view(1, 1, 1, 1, 1)
    cross_kv_k.index_copy_(0, safe_slot, torch.where(mask_5d, ck, prev_ck))
    cross_kv_v.index_copy_(0, safe_slot, torch.where(mask_5d, cv, prev_cv))
    cross_enc_lengths.index_copy_(
        0,
        safe_slot,
        torch.where(valid_audio, valid_enc_frames.long(), prev_len),
    )
    cross_audio_valid.index_copy_(
        0,
        safe_slot,
        torch.where(valid_audio, audio_has_signal, prev_valid),
    )
    cross_owner_slot.index_copy_(
        0,
        safe_slot,
        torch.where(valid_audio, safe_req_slot, prev_owner_slot),
    )
    cross_owner_gen.index_copy_(
        0,
        safe_slot,
        torch.where(valid_audio, audio_generation[0:1], prev_owner_gen),
    )
    active_audio_slot.index_copy_(
        0,
        safe_req_slot,
        torch.where(valid_audio, safe_slot, prev_active_slot),
    )
    has_audio_slot.index_copy_(
        0,
        safe_req_slot,
        torch.where(valid_audio, torch.ones_like(prev_has_slot), prev_has_slot),
    )


def _run_prefill_step(
    *,
    text_decoder: Any,
    decoder_start_token: torch.Tensor,
    decoder_start_token_id: int,
    max_length: int,
    max_ctx: int,
    prefill_chunk: int,
    prefill_seq_len: int,
    vocab: int,
    record_slots: int,
    feature_slots: int,
    row_slot_ids: torch.Tensor,
    row_generations: torch.Tensor,
    live_rows: torch.Tensor,
    token_ids: torch.Tensor,
    query_lengths: torch.Tensor,
    audio_feature_slots: torch.Tensor,
    sample_enabled: torch.Tensor,
    prefill_sample_enabled: torch.Tensor,
    req_status: torch.Tensor,
    req_generation: torch.Tensor,
    req_consumed_tokens: torch.Tensor,
    request_pending_token: torch.Tensor,
    pos_cursor: torch.Tensor,
    active_audio_slot: torch.Tensor,
    has_audio_slot: torch.Tensor,
    cross_kv_k: torch.Tensor,
    cross_kv_v: torch.Tensor,
    cross_enc_lengths: torch.Tensor,
    cross_audio_valid: torch.Tensor,
    cross_owner_slot: torch.Tensor,
    cross_owner_gen: torch.Tensor,
    self_kv_k: torch.Tensor,
    self_kv_v: torch.Tensor,
    eos_only_logits: torch.Tensor,
    logits_buf: torch.Tensor,
    last_step_logits: torch.Tensor,
    last_step_force_eos: torch.Tensor,
) -> None:
    """Execute one CUDA-graph-safe prefill step with ownership, sampler, and overflow guards."""
    raw_slot = row_slot_ids[0:1].long()
    in_range = (raw_slot >= 0) & (raw_slot < record_slots)
    slot = raw_slot.clamp(0, record_slots - 1)
    st = req_status.index_select(0, slot)
    gen = req_generation.index_select(0, slot)

    t_ids = token_ids.clamp(0, vocab - 1).long()
    n_tok = query_lengths[0:1].long().clamp(1, prefill_chunk)

    cur_pos = pos_cursor.index_select(0, slot)
    a_slot = audio_feature_slots[0:1].long()
    valid_slot = (a_slot >= 0) & (a_slot < feature_slots)
    safe_slot = a_slot.clamp(0, feature_slots - 1)
    prev_has_audio = has_audio_slot.index_select(0, slot)
    prev_a_slot = active_audio_slot.index_select(0, slot).clamp(0, feature_slots - 1)
    feat_owner_ok = (
        valid_slot
        & (cross_owner_slot.index_select(0, safe_slot) == slot)
        & (cross_owner_gen.index_select(0, safe_slot) == row_generations[0:1])
    )
    prev_owner_ok = (
        (cur_pos > 0)
        & prev_has_audio
        & (cross_owner_slot.index_select(0, prev_a_slot) == slot)
        & (cross_owner_gen.index_select(0, prev_a_slot) == row_generations[0:1])
    )
    audio_bound = feat_owner_ok | prev_owner_ok
    # Fail closed if prepending decoder_start_token_id would push the chunk past prefill_seq_len.
    needs_start_raw = (cur_pos == 0) & (t_ids[0:1] != decoder_start_token_id)
    prompt_overflow = needs_start_raw & (n_tok >= prefill_seq_len)
    active = (
        (live_rows[0:1] > 0)
        & in_range
        & (st == 1)
        & (gen == row_generations[0:1])
        & audio_bound
        & (~prompt_overflow)
    )

    chosen_a_slot = torch.where(active & feat_owner_ok, safe_slot, prev_a_slot)
    active_audio_slot.index_copy_(0, slot, chosen_a_slot)
    has_audio_slot.index_copy_(0, slot, prev_has_audio | (active & feat_owner_ok))

    slot_ck = cross_kv_k.index_select(0, chosen_a_slot)[0]
    slot_cv = cross_kv_v.index_select(0, chosen_a_slot)[0]
    slot_enc_len = cross_enc_lengths.index_select(0, chosen_a_slot)
    slot_audio_valid = cross_audio_valid.index_select(0, chosen_a_slot)

    # Prepend `decoder_start_token_id` in graph when starting a sequence without it.
    needs_start = active & needs_start_raw
    prepended = torch.cat([decoder_start_token, t_ids[:-1]], dim=0)
    seq_tokens = torch.where(needs_start, prepended, t_ids)
    eff_len = torch.where(needs_start, (n_tok + 1).clamp(max=prefill_seq_len), n_tok)

    raw_logits = text_decoder.prefill(
        seq_tokens,
        self_kv_k,
        self_kv_v,
        slot_ck,
        slot_cv,
        slot_enc_len,
        pos_cursor,
        eff_len,
        slot=slot,
        active=active,
    )
    at_limit = (cur_pos + eff_len) >= max_length
    force_eos = at_limit | (~slot_audio_valid) | (~audio_bound) | prompt_overflow
    step_logits = torch.where(force_eos.unsqueeze(1), eos_only_logits[0:1], raw_logits)
    logits_buf[0:1].copy_(step_logits)

    prev_last_logits = last_step_logits.index_select(0, slot)
    prev_last_force_eos = last_step_force_eos.index_select(0, slot)
    last_step_logits.index_copy_(
        0, slot, torch.where(active.unsqueeze(1), step_logits, prev_last_logits)
    )
    last_step_force_eos.index_copy_(
        0, slot, torch.where(active, force_eos, prev_last_force_eos)
    )
    prefill_sample_enabled[0:1].copy_(
        torch.where(active, sample_enabled[0:1], torch.zeros_like(sample_enabled[0:1]))
    )

    pos_step = torch.where(active, eff_len, torch.zeros_like(eff_len))
    consumed_step = torch.where(active, n_tok, torch.zeros_like(n_tok))
    pos_cursor.index_copy_(0, slot, (cur_pos + pos_step).clamp(max=max_ctx))
    prev_pending = request_pending_token.index_select(0, slot)
    request_pending_token.index_copy_(
        0,
        slot,
        torch.where(active, torch.full_like(prev_pending, -1), prev_pending),
    )
    prev_consumed = req_consumed_tokens.index_select(0, slot)
    req_consumed_tokens.index_copy_(0, slot, prev_consumed + consumed_step)


def _run_snapshot_step(
    *,
    b: int,
    record_slots: int,
    state_row_capacity: int,
    row_arange_b: torch.Tensor,
    snap_arange: torch.Tensor,
    row_slot_ids_b: torch.Tensor,
    row_generations_b: torch.Tensor,
    live_rows: torch.Tensor,
    state_request_slots_b: torch.Tensor,
    state_destination_slots_b: torch.Tensor,
    state_operation_b: torch.Tensor,
    state_expected_consumed_b: torch.Tensor,
    state_num_ops: torch.Tensor,
    req_status: torch.Tensor,
    req_generation: torch.Tensor,
    req_consumed_tokens: torch.Tensor,
    self_kv_k: torch.Tensor,
    self_kv_v: torch.Tensor,
    pos_cursor: torch.Tensor,
    last_step_logits: torch.Tensor,
    last_step_force_eos: torch.Tensor,
    snap_self_kv_k: torch.Tensor,
    snap_self_kv_v: torch.Tensor,
    snap_pos_cursor: torch.Tensor,
    snap_consumed_tokens: torch.Tensor,
    snap_logits: torch.Tensor,
    snap_force_eos: torch.Tensor,
    snap_valid: torch.Tensor,
) -> None:
    """Copy validated live decoder state into immutable snapshot rows without host sync."""
    count = state_num_ops[0:1].long().clamp(0, b)
    live_n = live_rows[0:1].long().clamp(0, b)
    req_slots = state_request_slots_b.long()
    row_slots = row_slot_ids_b.long()
    dsts = state_destination_slots_b.long()
    ops = state_operation_b.long()
    exp_c = state_expected_consumed_b.long()

    req_in_range = (req_slots >= 0) & (req_slots < record_slots)
    safe_req = req_slots.clamp(0, record_slots - 1)
    dst_in_range = (dsts > 0) & (dsts < state_row_capacity)
    safe_dst = dsts.clamp(0, state_row_capacity - 1)
    st = req_status.index_select(0, safe_req)
    gen = req_generation.index_select(0, safe_req)
    cur_c = req_consumed_tokens.index_select(0, safe_req)

    valid = (
        (row_arange_b < count)
        & (row_arange_b < live_n)
        & req_in_range
        & (req_slots == row_slots)
        & dst_in_range
        & (ops == 0)
        & ((st == 1) | (st == 2))
        & (gen == row_generations_b)
        & (exp_c > 0)
        & (cur_c == exp_c)
    )
    match_sb = (snap_arange.unsqueeze(1) == safe_dst.unsqueeze(0)) & valid.unsqueeze(0)
    write_dst = match_sb.any(dim=1) & (match_sb.sum(dim=1) == 1)
    dst_row_idx = match_sb.to(torch.int64).argmax(dim=1)
    src_for_dst = safe_req.index_select(0, dst_row_idx)
    exp_for_dst = exp_c.index_select(0, dst_row_idx)

    mask_kv = write_dst.view(state_row_capacity, 1, 1, 1)
    for layer_idx in range(self_kv_k.shape[0]):
        snap_self_kv_k[layer_idx].copy_(
            torch.where(
                mask_kv,
                self_kv_k[layer_idx].index_select(0, src_for_dst),
                snap_self_kv_k[layer_idx],
            )
        )
        snap_self_kv_v[layer_idx].copy_(
            torch.where(
                mask_kv,
                self_kv_v[layer_idx].index_select(0, src_for_dst),
                snap_self_kv_v[layer_idx],
            )
        )
    snap_pos_cursor.copy_(
        torch.where(write_dst, pos_cursor.index_select(0, src_for_dst), snap_pos_cursor)
    )
    snap_consumed_tokens.copy_(torch.where(write_dst, exp_for_dst, snap_consumed_tokens))
    snap_logits.copy_(
        torch.where(
            write_dst.unsqueeze(1),
            last_step_logits.index_select(0, src_for_dst),
            snap_logits,
        )
    )
    snap_force_eos.copy_(
        torch.where(write_dst, last_step_force_eos.index_select(0, src_for_dst), snap_force_eos)
    )
    snap_valid.copy_(torch.where(write_dst, torch.ones_like(snap_valid), snap_valid))


def _run_restore_step(
    *,
    b: int,
    record_slots: int,
    state_row_capacity: int,
    row_arange_b: torch.Tensor,
    slot_arange: torch.Tensor,
    admission_count: torch.Tensor,
    admission_slots_b: torch.Tensor,
    errors_b: torch.Tensor,
    state_request_slots_b: torch.Tensor,
    state_source_slots_b: torch.Tensor,
    state_operation_b: torch.Tensor,
    state_expected_consumed_b: torch.Tensor,
    state_num_ops: torch.Tensor,
    req_consumed_tokens: torch.Tensor,
    self_kv_k: torch.Tensor,
    self_kv_v: torch.Tensor,
    pos_cursor: torch.Tensor,
    active_audio_slot: torch.Tensor,
    has_audio_slot: torch.Tensor,
    last_step_logits: torch.Tensor,
    last_step_force_eos: torch.Tensor,
    snap_self_kv_k: torch.Tensor,
    snap_self_kv_v: torch.Tensor,
    snap_pos_cursor: torch.Tensor,
    snap_consumed_tokens: torch.Tensor,
    snap_logits: torch.Tensor,
    snap_force_eos: torch.Tensor,
    snap_valid: torch.Tensor,
) -> None:
    """Validate snapshot restore commands, mark invalid rows in ``errors_b``, and restore live slots."""
    adm_count = admission_count[0:1].long().clamp(0, b)
    cmd_count = state_num_ops[0:1].long().clamp(0, b)
    a_slots = admission_slots_b.long()
    req_slots = state_request_slots_b.long()
    srcs = state_source_slots_b.long()
    ops = state_operation_b.long()
    exp_c = state_expected_consumed_b.long()

    live_adm_row = row_arange_b < adm_count
    a_in_range = (a_slots >= 0) & (a_slots < record_slots)
    safe_a = a_slots.clamp(0, record_slots - 1)
    src_in_range = (srcs > 0) & (srcs < state_row_capacity)
    safe_src = srcs.clamp(0, state_row_capacity - 1)
    src_valid = snap_valid.index_select(0, safe_src)
    src_consumed = snap_consumed_tokens.index_select(0, safe_src)

    snap_ok = (
        (row_arange_b < cmd_count)
        & a_in_range
        & (req_slots == a_slots)
        & (ops == 0)
        & src_in_range
        & src_valid
        & (exp_c > 0)
        & (src_consumed == exp_c)
    )
    invalid_snap = live_adm_row & (errors_b == 0) & (~snap_ok)
    errors_b.copy_(torch.where(invalid_snap, torch.full_like(errors_b, 3), errors_b))

    valid_restore = live_adm_row & (errors_b == 0) & snap_ok
    match_bs = (slot_arange.unsqueeze(1) == safe_a.unsqueeze(0)) & valid_restore.unsqueeze(0)
    slot_active = match_bs.any(dim=1) & (match_bs.sum(dim=1) == 1)
    slot_row_idx = match_bs.to(torch.int64).argmax(dim=1)
    src_for_slot = safe_src.index_select(0, slot_row_idx)
    exp_for_slot = exp_c.index_select(0, slot_row_idx)

    mask_kv = slot_active.view(record_slots, 1, 1, 1)
    for layer_idx in range(self_kv_k.shape[0]):
        self_kv_k[layer_idx].copy_(
            torch.where(
                mask_kv,
                snap_self_kv_k[layer_idx].index_select(0, src_for_slot),
                self_kv_k[layer_idx],
            )
        )
        self_kv_v[layer_idx].copy_(
            torch.where(
                mask_kv,
                snap_self_kv_v[layer_idx].index_select(0, src_for_slot),
                self_kv_v[layer_idx],
            )
        )
    pos_cursor.copy_(
        torch.where(slot_active, snap_pos_cursor.index_select(0, src_for_slot), pos_cursor)
    )
    req_consumed_tokens.copy_(torch.where(slot_active, exp_for_slot, req_consumed_tokens))
    last_step_logits.copy_(
        torch.where(
            slot_active.unsqueeze(1),
            snap_logits.index_select(0, src_for_slot),
            last_step_logits,
        )
    )
    last_step_force_eos.copy_(
        torch.where(slot_active, snap_force_eos.index_select(0, src_for_slot), last_step_force_eos)
    )
    # Require a fresh, request-owned AUDIO_ENCODE before resume/decode consumes cross-KV.
    active_audio_slot.masked_fill_(slot_active, 0)
    has_audio_slot.masked_fill_(slot_active, False)


def _run_resume_step(
    *,
    b: int,
    record_slots: int,
    feature_slots: int,
    rows_idx: torch.Tensor,
    row_slot_ids_b: torch.Tensor,
    row_generations_b: torch.Tensor,
    live_rows: torch.Tensor,
    req_status: torch.Tensor,
    req_generation: torch.Tensor,
    active_audio_slot: torch.Tensor,
    has_audio_slot: torch.Tensor,
    cross_owner_slot: torch.Tensor,
    cross_owner_gen: torch.Tensor,
    cross_audio_valid: torch.Tensor,
    last_step_logits: torch.Tensor,
    last_step_force_eos: torch.Tensor,
    eos_only_logits_b: torch.Tensor,
    logits_b: torch.Tensor,
    sample_enabled_b: torch.Tensor,
) -> None:
    """Re-emit restored step logits without advancing KV, position, or consumed token counts."""
    del b
    raw_slots = row_slot_ids_b.long()
    in_range = (raw_slots >= 0) & (raw_slots < record_slots)
    slots = raw_slots.clamp(0, record_slots - 1)
    st = req_status.index_select(0, slots)
    gen = req_generation.index_select(0, slots)
    active = (
        (rows_idx < live_rows[0:1].long())
        & in_range
        & (st == 1)
        & (gen == row_generations_b)
    )
    slot_bound = has_audio_slot.index_select(0, slots)
    a_slots = active_audio_slot.index_select(0, slots).clamp(0, feature_slots - 1)
    owner_ok = (
        (cross_owner_slot.index_select(0, a_slots) == slots)
        & (cross_owner_gen.index_select(0, a_slots) == row_generations_b)
    )
    batch_audio_valid = cross_audio_valid.index_select(0, a_slots)
    force_eos = (
        last_step_force_eos.index_select(0, slots)
        | (~slot_bound)
        | (~owner_ok)
        | (~batch_audio_valid)
    )
    logits_b.copy_(
        torch.where(
            force_eos.unsqueeze(1),
            eos_only_logits_b,
            last_step_logits.index_select(0, slots),
        )
    )
    sample_enabled_b.copy_(active.to(torch.int32))


def _session_identity(
    snap: Path,
    config: PreparationConfig,
    cfg: CohereTranscribe2Config,
) -> str:
    cfg_bytes = (snap / "config.json").read_bytes()
    gen_path = snap / "generation_config.json"
    gen_bytes = gen_path.read_bytes() if gen_path.is_file() else b""
    proc_path = snap / "processor_config.json"
    proc_bytes = proc_path.read_bytes() if proc_path.is_file() else b""
    payload = {
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "generation_config_sha256": hashlib.sha256(gen_bytes).hexdigest(),
        "processor_config_sha256": hashlib.sha256(proc_bytes).hexdigest(),
        "variant_name": cfg.variant_name,
        "prefill_chunk": config.prefill_chunk,
        "max_context": config.max_context,
        "max_active": config.max_active,
        "feature_slots": max(config.feature_slots, request_capacity(config.max_active)),
        "contract": "cohere_transcribe_2.v4",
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
    """Load Cohere Transcribe 2, capture CUDA graphs, and return a ``PreparedModel``."""
    config = config or PreparationConfig()
    snap = Path(snapshot).resolve()
    cfg = CohereTranscribe2Config.from_checkpoint(snap)
    device = torch.device(f"cuda:{config.device}")
    torch.cuda.set_device(device)

    max_active = config.max_active
    record_slots = request_capacity(max_active)
    state_row_capacity = expected_state_row_capacity(max_active)
    prefill_chunk = config.prefill_chunk
    prefill_seq_len = prefill_chunk
    max_ctx = config.max_context
    feature_slots = max(config.feature_slots, record_slots)
    vocab = cfg.vocab_size
    pages_per_seq = max_ctx // PAGE_TOKENS
    pages = max_active * pages_per_seq
    decode_batches = decode_batch_capacities(max_active)
    input_shapes = expected_input_buffer_shapes(
        max_active,
        prefill_chunk=prefill_chunk,
        max_context=max_ctx,
    )

    if core_storage is not None:
        state_pool = core_storage.device_allocate(
            "continuations",
            (state_row_capacity, 512),
            torch.uint8,
            group="STATE_ROWS",
            maximum=state_row_capacity,
            units=state_row_capacity,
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
        state_pool = torch.zeros((state_row_capacity, 512), device=device, dtype=torch.uint8)
        kv_pages = torch.zeros((pages, 1024), device=device, dtype=torch.uint8)

    transient_ctx = core_storage.transient if core_storage is not None else nullcontext
    alloc_fn = persistent_empty if core_storage is not None else None
    record_fn = record_numeric_tensor if core_storage is not None else None

    with transient_ctx():
        audio_encoder, text_decoder, weights_bytes = load_cohere_transcribe_2_from_safetensors(
            snap,
            cfg,
            device=device,
            max_ctx=max_ctx,
            prefill_seq_len=prefill_seq_len,
            dtype=torch.bfloat16,
            allocate=alloc_fn,
            record_buffer=record_fn,
        )
    release_unused()

    if core_storage is None:
        for mod in (audio_encoder, text_decoder):
            for buf in mod.buffers():
                if buf.dtype in (torch.int32, torch.int64, torch.bool, torch.float32):
                    record_numeric_tensor(buf)

    decoder_start_token = torch.tensor(
        [cfg.decoder_start_token_id],
        device=device,
        dtype=torch.int64,
    )
    eos_only_logits = torch.full(
        (record_slots, vocab),
        -float("inf"),
        device=device,
        dtype=torch.float32,
    )
    eos_only_logits[:, cfg.eos_token_id] = 0.0

    completion = CompletionOutputs.allocate(
        (2, record_slots, VECTOR_TOKENS_FIELD + 1),
        device=device,
    )
    req_state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=record_slots)
    admit_bufs = AdmissionBuffers.allocate(device, vocab_size=vocab, capacity=record_slots)
    state_cmds = StateCommands.allocate(device, capacity=record_slots)
    frame_index = torch.zeros(1, device=device, dtype=torch.int32)
    submission_sequence = torch.zeros(1, device=device, dtype=torch.int64)

    row_slot_ids = torch.zeros(input_shapes["row_slot_ids"], device=device, dtype=torch.int32)
    row_generations = torch.zeros(input_shapes["row_generations"], device=device, dtype=torch.int64)
    live_rows = torch.ones(input_shapes["live_rows"], device=device, dtype=torch.int32)
    query_lengths = torch.ones(input_shapes["query_lengths"], device=device, dtype=torch.int32)
    sample_enabled = torch.ones(input_shapes["sample_enabled"], device=device, dtype=torch.int32)
    token_ids = torch.zeros(input_shapes["token_ids"], device=device, dtype=torch.int32)
    audio_feature_slots = torch.zeros(
        input_shapes["audio_feature_slots"], device=device, dtype=torch.int32
    )
    page_tables = torch.zeros(input_shapes["page_tables"], device=device, dtype=torch.int32)
    request_pending_token = req_state.pending_token
    row_arange = torch.arange(record_slots, device=device, dtype=torch.int64)
    slot_arange = torch.arange(record_slots, device=device, dtype=torch.int64)

    audio_tensor = torch.zeros(
        input_shapes["audio_tensor"],
        device=device,
        dtype=torch.float32,
    )
    # Seed warmup with one second of audio so capture exercises a non-empty mel/subsampling path.
    audio_length = torch.full(
        input_shapes["audio_length"], COHERE_SAMPLE_RATE, device=device, dtype=torch.int32
    )
    audio_feature_slot = torch.zeros(
        input_shapes["audio_feature_slot"], device=device, dtype=torch.int32
    )
    audio_slot = torch.zeros(input_shapes["audio_slot"], device=device, dtype=torch.int32)
    audio_generation = torch.zeros(
        input_shapes["audio_generation"], device=device, dtype=torch.int64
    )
    audio_live_rows = torch.ones(1, device=device, dtype=torch.int32)

    # Cross-attention caches use all decoder attention heads (`num_attention_heads`).
    cross_kv_k = torch.zeros(
        (
            feature_slots,
            cfg.decoder.num_hidden_layers,
            cfg.decoder.num_attention_heads,
            COHERE_MAX_ENCODER_FRAMES,
            cfg.decoder.head_dim,
        ),
        device=device,
        dtype=torch.bfloat16,
    )
    cross_kv_v = torch.zeros_like(cross_kv_k)
    cross_enc_lengths = torch.zeros(feature_slots, device=device, dtype=torch.int64)
    cross_audio_valid = torch.zeros(feature_slots, device=device, dtype=torch.bool)
    cross_owner_slot = torch.full((feature_slots,), -1, device=device, dtype=torch.int64)
    cross_owner_gen = torch.full((feature_slots,), -1, device=device, dtype=torch.int64)

    # Self-attention uses grouped-query KV heads and reserves slot `max_ctx` as a sacrificial sink.
    self_kv_k = torch.zeros(
        (
            cfg.decoder.num_hidden_layers,
            record_slots,
            cfg.decoder.num_key_value_heads,
            max_ctx + 1,
            cfg.decoder.head_dim,
        ),
        device=device,
        dtype=torch.bfloat16,
    )
    self_kv_v = torch.zeros_like(self_kv_k)

    snap_self_kv_k = torch.zeros(
        (
            cfg.decoder.num_hidden_layers,
            state_row_capacity,
            cfg.decoder.num_key_value_heads,
            max_ctx + 1,
            cfg.decoder.head_dim,
        ),
        device=device,
        dtype=torch.bfloat16,
    )
    snap_self_kv_v = torch.zeros_like(snap_self_kv_k)
    snap_pos_cursor = torch.zeros(state_row_capacity, device=device, dtype=torch.int64)
    snap_consumed_tokens = torch.zeros(state_row_capacity, device=device, dtype=torch.int64)
    snap_logits = torch.zeros((state_row_capacity, vocab), device=device, dtype=torch.float32)
    snap_force_eos = torch.zeros(state_row_capacity, device=device, dtype=torch.bool)
    snap_valid = torch.zeros(state_row_capacity, device=device, dtype=torch.bool)
    snap_arange = torch.arange(state_row_capacity, device=device, dtype=torch.int64)

    pos_cursor = torch.zeros(record_slots, device=device, dtype=torch.int64)
    active_audio_slot = torch.zeros(record_slots, device=device, dtype=torch.int64)
    has_audio_slot = torch.zeros(record_slots, device=device, dtype=torch.bool)
    logits_buf = torch.zeros((record_slots, vocab), device=device, dtype=torch.float32)
    last_step_logits = torch.zeros((record_slots, vocab), device=device, dtype=torch.float32)
    last_step_force_eos = torch.zeros(record_slots, device=device, dtype=torch.bool)
    prefill_sample_enabled = torch.zeros((1,), device=device, dtype=torch.int32)

    admissions: dict[int, PreparedAdmission] = {}
    for b in decode_batches:
        adm = PreparedAdmission(
            req_state,
            admit_bufs,
            completion,
            frame_index,
            submission_sequence,
            capacity=b,
        )
        adm.prepare()
        admissions[b] = adm

    sampling_workspace = {
        name: torch.empty(shape, dtype=dtype, device=device)
        for name, (shape, dtype) in PreparedSampling.scratch_layout(max_active, vocab).items()
    }
    samplers: dict[int, PreparedSampling] = {}
    for b in decode_batches:
        sampler = PreparedSampling(
            logits_buf[:b],
            req_state,
            row_slot_ids[:b],
            row_generations[:b],
            live_rows,
            completion,
            frame_index,
            submission_sequence,
            sample_enabled=sample_enabled[:b],
            workspace=sampling_workspace,
        )
        sampler.prepare()
        samplers[b] = sampler
    prefill_sampler = PreparedSampling(
        logits_buf[:1],
        req_state,
        row_slot_ids[:1],
        row_generations[:1],
        live_rows,
        completion,
        frame_index,
        submission_sequence,
        sample_enabled=prefill_sample_enabled,
        workspace=sampling_workspace,
    )
    prefill_sampler.prepare()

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

    snapshots: dict[int, PreparedCompletion] = {}
    for b in decode_batches:
        snap_comp = PreparedCompletion(
            req_state,
            row_slot_ids[:b],
            row_generations[:b],
            live_rows,
            completion,
            frame_index,
            submission_sequence,
        )
        snap_comp.prepare()
        snapshots[b] = snap_comp

    memory_capacity = torch.tensor([state_row_capacity, pages], device=device, dtype=torch.int64)
    _record_numeric_buffers(
        decoder_start_token,
        eos_only_logits,
        pos_cursor,
        active_audio_slot,
        has_audio_slot,
        cross_enc_lengths,
        cross_audio_valid,
        cross_owner_slot,
        cross_owner_gen,
        prefill_sample_enabled,
        last_step_logits,
        last_step_force_eos,
        snap_pos_cursor,
        snap_consumed_tokens,
        snap_logits,
        snap_force_eos,
        snap_valid,
        snap_arange,
        audio_live_rows,
        row_arange,
        slot_arange,
        req_state,
        admit_bufs,
        state_cmds,
        *(adm.errors for adm in admissions.values()),
        memory_capacity,
    )

    def _make_init_forward(b: int):
        adm = admissions[b]

        def run_init_b() -> None:
            errors = adm.validate()
            count = admit_bufs.admission_count[0:1].long().clamp(0, b)
            a_slots = admit_bufs.admission_slots.long()
            valid_row = (
                (slot_arange < count)
                & (a_slots >= 0)
                & (a_slots < record_slots)
                & (errors == 0)
            )
            reset_mask = (
                (a_slots.unsqueeze(0) == slot_arange.unsqueeze(1)) & valid_row.unsqueeze(0)
            ).any(dim=1)
            req_state.consumed_tokens.masked_fill_(reset_mask, 0)
            adm.apply(errors)
            pos_cursor.masked_fill_(reset_mask, 0)
            active_audio_slot.masked_fill_(reset_mask, 0)
            has_audio_slot.masked_fill_(reset_mask, False)
            self_kv_k.masked_fill_(reset_mask.view(1, record_slots, 1, 1, 1), 0)
            self_kv_v.masked_fill_(reset_mask.view(1, record_slots, 1, 1, 1), 0)
            last_step_logits.masked_fill_(reset_mask.unsqueeze(1), 0.0)
            last_step_force_eos.masked_fill_(reset_mask, False)

        return run_init_b

    def _make_restore_forward(b: int):
        adm = admissions[b]
        rows_idx = row_arange[:b]
        adm_slots_b = admit_bufs.admission_slots[:b]
        state_req_b = state_cmds.request_slots[:b]
        state_src_b = state_cmds.source_slots[:b]
        state_op_b = state_cmds.operation[:b]
        state_exp_b = state_cmds.expected_consumed[:b]

        def run_restore_b() -> None:
            errors = adm.validate()
            _run_restore_step(
                b=b,
                record_slots=record_slots,
                state_row_capacity=state_row_capacity,
                row_arange_b=rows_idx,
                slot_arange=slot_arange,
                admission_count=admit_bufs.admission_count,
                admission_slots_b=adm_slots_b,
                errors_b=errors[:b],
                state_request_slots_b=state_req_b,
                state_source_slots_b=state_src_b,
                state_operation_b=state_op_b,
                state_expected_consumed_b=state_exp_b,
                state_num_ops=state_cmds.num_ops,
                req_consumed_tokens=req_state.consumed_tokens,
                self_kv_k=self_kv_k,
                self_kv_v=self_kv_v,
                pos_cursor=pos_cursor,
                active_audio_slot=active_audio_slot,
                has_audio_slot=has_audio_slot,
                last_step_logits=last_step_logits,
                last_step_force_eos=last_step_force_eos,
                snap_self_kv_k=snap_self_kv_k,
                snap_self_kv_v=snap_self_kv_v,
                snap_pos_cursor=snap_pos_cursor,
                snap_consumed_tokens=snap_consumed_tokens,
                snap_logits=snap_logits,
                snap_force_eos=snap_force_eos,
                snap_valid=snap_valid,
            )
            adm.apply(errors)

        return run_restore_b

    def _make_snapshot_forward(b: int):
        rows_idx = row_arange[:b]
        row_slots_b = row_slot_ids[:b]
        row_gens_b = row_generations[:b]
        state_req_b = state_cmds.request_slots[:b]
        state_dst_b = state_cmds.destination_slots[:b]
        state_op_b = state_cmds.operation[:b]
        state_exp_b = state_cmds.expected_consumed[:b]
        snap_comp = snapshots[b]

        def run_snapshot_b() -> None:
            _run_snapshot_step(
                b=b,
                record_slots=record_slots,
                state_row_capacity=state_row_capacity,
                row_arange_b=rows_idx,
                snap_arange=snap_arange,
                row_slot_ids_b=row_slots_b,
                row_generations_b=row_gens_b,
                live_rows=live_rows,
                state_request_slots_b=state_req_b,
                state_destination_slots_b=state_dst_b,
                state_operation_b=state_op_b,
                state_expected_consumed_b=state_exp_b,
                state_num_ops=state_cmds.num_ops,
                req_status=req_state.status,
                req_generation=req_state.generation,
                req_consumed_tokens=req_state.consumed_tokens,
                self_kv_k=self_kv_k,
                self_kv_v=self_kv_v,
                pos_cursor=pos_cursor,
                last_step_logits=last_step_logits,
                last_step_force_eos=last_step_force_eos,
                snap_self_kv_k=snap_self_kv_k,
                snap_self_kv_v=snap_self_kv_v,
                snap_pos_cursor=snap_pos_cursor,
                snap_consumed_tokens=snap_consumed_tokens,
                snap_logits=snap_logits,
                snap_force_eos=snap_force_eos,
                snap_valid=snap_valid,
            )
            snap_comp()

        return run_snapshot_b

    init_forwards = {b: _make_init_forward(b) for b in decode_batches}
    restore_forwards = {b: _make_restore_forward(b) for b in decode_batches}
    snapshot_forwards = {b: _make_snapshot_forward(b) for b in decode_batches}

    def run_audio_encode() -> None:
        enc_mem, valid_enc_frames = audio_encoder(audio_tensor[:, 0, :], audio_length)
        ck, cv = text_decoder.project_cross_kv(enc_mem)
        _commit_audio_encode_state(
            ck=ck,
            cv=cv,
            valid_enc_frames=valid_enc_frames,
            audio_length=audio_length,
            audio_slot=audio_slot,
            audio_generation=audio_generation,
            audio_feature_slot=audio_feature_slot,
            audio_live_rows=audio_live_rows,
            req_status=req_state.status,
            req_generation=req_state.generation,
            cross_kv_k=cross_kv_k,
            cross_kv_v=cross_kv_v,
            cross_enc_lengths=cross_enc_lengths,
            cross_audio_valid=cross_audio_valid,
            cross_owner_slot=cross_owner_slot,
            cross_owner_gen=cross_owner_gen,
            active_audio_slot=active_audio_slot,
            has_audio_slot=has_audio_slot,
            record_slots=record_slots,
            feature_slots=feature_slots,
        )
        prepared_audio_completion()

    def run_prefill() -> None:
        _run_prefill_step(
            text_decoder=text_decoder,
            decoder_start_token=decoder_start_token,
            decoder_start_token_id=cfg.decoder_start_token_id,
            max_length=cfg.max_length,
            max_ctx=max_ctx,
            prefill_chunk=prefill_chunk,
            prefill_seq_len=prefill_seq_len,
            vocab=vocab,
            record_slots=record_slots,
            feature_slots=feature_slots,
            row_slot_ids=row_slot_ids,
            row_generations=row_generations,
            live_rows=live_rows,
            token_ids=token_ids,
            query_lengths=query_lengths,
            audio_feature_slots=audio_feature_slots,
            sample_enabled=sample_enabled,
            prefill_sample_enabled=prefill_sample_enabled,
            req_status=req_state.status,
            req_generation=req_state.generation,
            req_consumed_tokens=req_state.consumed_tokens,
            request_pending_token=request_pending_token,
            pos_cursor=pos_cursor,
            active_audio_slot=active_audio_slot,
            has_audio_slot=has_audio_slot,
            cross_kv_k=cross_kv_k,
            cross_kv_v=cross_kv_v,
            cross_enc_lengths=cross_enc_lengths,
            cross_audio_valid=cross_audio_valid,
            cross_owner_slot=cross_owner_slot,
            cross_owner_gen=cross_owner_gen,
            self_kv_k=self_kv_k,
            self_kv_v=self_kv_v,
            eos_only_logits=eos_only_logits,
            logits_buf=logits_buf,
            last_step_logits=last_step_logits,
            last_step_force_eos=last_step_force_eos,
        )
        prefill_sampler()

    def _make_decode_forward(b: int):
        rows_idx = row_arange[:b]
        row_slots_b = row_slot_ids[:b]
        row_gens_b = row_generations[:b]
        eos_b = eos_only_logits[:b]
        logits_b = logits_buf[:b]
        sampler_b = samplers[b]

        def run_decode_b() -> None:
            raw_slots = row_slots_b.long()
            in_range = (raw_slots >= 0) & (raw_slots < record_slots)
            slots = raw_slots.clamp(0, record_slots - 1)
            st = req_state.status.index_select(0, slots)
            gen = req_state.generation.index_select(0, slots)
            active = (
                (rows_idx < live_rows[0:1].long())
                & in_range
                & (st == 1)
                & (gen == row_gens_b)
            )

            match_bs = (slot_arange.unsqueeze(1) == slots.unsqueeze(0)) & active.unsqueeze(0)
            slot_active = match_bs.any(dim=1)

            cur_pos = pos_cursor.index_select(0, slots)
            at_limit = cur_pos >= cfg.max_length
            slot_bound = has_audio_slot.index_select(0, slots)
            a_slots = active_audio_slot.index_select(0, slots).clamp(0, feature_slots - 1)
            owner_ok = (
                (cross_owner_slot.index_select(0, a_slots) == slots)
                & (cross_owner_gen.index_select(0, a_slots) == row_gens_b)
            )
            batch_audio_valid = cross_audio_valid.index_select(0, a_slots)
            force_eos = at_limit | (~slot_bound) | (~owner_ok) | (~batch_audio_valid)
            run_mask = active & (~force_eos)
            kv_match_bs = match_bs & run_mask.unsqueeze(0)
            kv_slot_active = kv_match_bs.any(dim=1)
            kv_slot_row_idx = kv_match_bs.to(torch.int64).argmax(dim=1)

            tok = request_pending_token.index_select(0, slots).clamp(0, vocab - 1).long()
            batch_ck = cross_kv_k.index_select(0, a_slots)
            batch_cv = cross_kv_v.index_select(0, a_slots)
            batch_enc_len = cross_enc_lengths.index_select(0, a_slots)
            request_pending_token.masked_fill_(slot_active, -1)

            raw_logits = text_decoder.decode(
                tok,
                self_kv_k,
                self_kv_v,
                batch_ck,
                batch_cv,
                batch_enc_len,
                cur_pos,
                slots=slots,
                slot_active=kv_slot_active,
                slot_row_idx=kv_slot_row_idx,
                active=run_mask,
            )
            step_logits_b = torch.where(force_eos.unsqueeze(1), eos_b, raw_logits)
            logits_b.copy_(step_logits_b)

            slot_row_idx_all = match_bs.to(torch.int64).argmax(dim=1)
            last_step_logits.copy_(
                torch.where(
                    slot_active.unsqueeze(1),
                    step_logits_b.index_select(0, slot_row_idx_all),
                    last_step_logits,
                )
            )
            last_step_force_eos.copy_(
                torch.where(
                    slot_active,
                    force_eos.index_select(0, slot_row_idx_all),
                    last_step_force_eos,
                )
            )

            pos_cursor.copy_(
                torch.where(slot_active, (pos_cursor + 1).clamp(max=max_ctx), pos_cursor)
            )
            req_state.consumed_tokens.copy_(
                torch.where(
                    slot_active,
                    req_state.consumed_tokens + 1,
                    req_state.consumed_tokens,
                )
            )
            sampler_b()

        return run_decode_b

    decode_forwards = {b: _make_decode_forward(b) for b in decode_batches}

    def _make_resume_forward(b: int):
        rows_idx = row_arange[:b]
        row_slots_b = row_slot_ids[:b]
        row_gens_b = row_generations[:b]
        eos_b = eos_only_logits[:b]
        logits_b = logits_buf[:b]
        sample_enabled_b = sample_enabled[:b]
        sampler_b = samplers[b]

        def run_resume_b() -> None:
            _run_resume_step(
                b=b,
                record_slots=record_slots,
                feature_slots=feature_slots,
                rows_idx=rows_idx,
                row_slot_ids_b=row_slots_b,
                row_generations_b=row_gens_b,
                live_rows=live_rows,
                req_status=req_state.status,
                req_generation=req_state.generation,
                active_audio_slot=active_audio_slot,
                has_audio_slot=has_audio_slot,
                cross_owner_slot=cross_owner_slot,
                cross_owner_gen=cross_owner_gen,
                cross_audio_valid=cross_audio_valid,
                last_step_logits=last_step_logits,
                last_step_force_eos=last_step_force_eos,
                eos_only_logits_b=eos_b,
                logits_b=logits_b,
                sample_enabled_b=sample_enabled_b,
            )
            sampler_b()

        return run_resume_b

    resume_forwards = {b: _make_resume_forward(b) for b in decode_batches}

    admit_map = {f.name: getattr(admit_bufs, f.name) for f in fields(admit_bufs)}
    state_cmd_map = state_cmds.buffers()
    buffers = {
        **completion.buffers(),
        **admit_map,
        **state_cmd_map,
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
        "audio_tensor": audio_tensor,
        "audio_length": audio_length,
        "audio_feature_slot": audio_feature_slot,
        "audio_slot": audio_slot,
        "audio_generation": audio_generation,
        "page_tables": page_tables,
        "state_pool": state_pool,
        "kv_pages": kv_pages,
        "request_pending_token": request_pending_token,
    }

    init_inputs = ("row_slot_ids", "row_generations", "live_rows", *admit_map.keys())
    restore_inputs = (*admit_map.keys(), *state_cmd_map.keys())
    lifecycle_inputs = ("row_slot_ids", "row_generations", "live_rows")
    snapshot_inputs = (*lifecycle_inputs, *state_cmd_map.keys())
    resume_inputs = lifecycle_inputs
    prefill_name = f"prefill_{prefill_chunk}"
    signatures: dict[str, GraphSignature] = {
        "audio_encode": GraphSignature(
            kind="audio_encode",
            batch_capacity=1,
            token_capacity=1,
            inputs=AUDIO_ENCODE_INPUTS,
        ),
        prefill_name: GraphSignature(
            kind="prefill",
            batch_capacity=1,
            token_capacity=prefill_chunk,
            inputs=PREFILL_INPUTS,
        ),
    }
    forwards: dict[str, Any] = {
        "audio_encode": run_audio_encode,
        prefill_name: run_prefill,
    }
    for b in decode_batches:
        signatures[f"init_{b}"] = GraphSignature(
            kind="init",
            batch_capacity=b,
            token_capacity=1,
            inputs=init_inputs,
        )
        signatures[f"restore_{b}"] = GraphSignature(
            kind="restore",
            batch_capacity=b,
            token_capacity=1,
            inputs=restore_inputs,
        )
        signatures[f"snapshot_{b}"] = GraphSignature(
            kind="snapshot",
            batch_capacity=b,
            token_capacity=1,
            inputs=snapshot_inputs,
        )
        signatures[f"resume_{b}"] = GraphSignature(
            kind="resume",
            batch_capacity=b,
            token_capacity=1,
            inputs=resume_inputs,
        )
        signatures[f"decode_{b}"] = GraphSignature(
            kind="decode",
            batch_capacity=b,
            token_capacity=1,
            inputs=DECODE_INPUTS,
        )
        forwards[f"init_{b}"] = init_forwards[b]
        forwards[f"restore_{b}"] = restore_forwards[b]
        forwards[f"snapshot_{b}"] = snapshot_forwards[b]
        forwards[f"resume_{b}"] = resume_forwards[b]
        forwards[f"decode_{b}"] = decode_forwards[b]

    identity = _session_identity(snap, config, cfg)

    class _PreparationSession:
        @staticmethod
        def capture():
            return nullcontext()

        def close(self) -> None:
            pass

    session = _PreparationSession()
    stream = torch.cuda.Stream(device=device)
    graph_pool = (
        core_storage.graph_pool.id
        if core_storage is not None
        else torch.cuda.graph_pool_handle()
    )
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

    # Reset mutable request and cache state after capture so exported initial-state starts clean.
    init_forwards[max_active]()
    req_state.generation.zero_()
    req_state.consumed_tokens.zero_()
    req_state.generated_tokens.zero_()
    req_state.pending_token.fill_(-1)
    req_state.status.zero_()
    req_state.error_code.zero_()
    pos_cursor.zero_()
    active_audio_slot.zero_()
    has_audio_slot.zero_()
    cross_enc_lengths.zero_()
    cross_audio_valid.zero_()
    cross_owner_slot.fill_(-1)
    cross_owner_gen.fill_(-1)
    prefill_sample_enabled.zero_()
    last_step_logits.zero_()
    last_step_force_eos.zero_()
    cross_kv_k.zero_()
    cross_kv_v.zero_()
    self_kv_k.zero_()
    self_kv_v.zero_()
    snap_self_kv_k.zero_()
    snap_self_kv_v.zero_()
    snap_pos_cursor.zero_()
    snap_consumed_tokens.zero_()
    snap_logits.zero_()
    snap_force_eos.zero_()
    snap_valid.zero_()
    torch.cuda.synchronize(device)
    release_unused()

    model_contract = build_model_contract(
        cfg,
        signatures=signatures,
        buffers=buffers,
        kv_pages=kv_pages,
        feature_slots=feature_slots,
    )
    frontend = build_frontend_settings(snap, eos_token_id=cfg.eos_token_id)
    assets = runtime_assets(snap)
    model_id, served_names = build_server_names(cfg)

    server_config = {
        "model_id": model_id,
        "served_names": served_names,
        "identity": identity,
        "model_contract": model_contract,
        "max_sequence_tokens": max_ctx,
        "prefill_chunk_size": prefill_chunk,
        "pages": pages,
        "state_rows": max_active,
        "snapshots": 0,
        "page_tokens": PAGE_TOKENS,
        "frontend": frontend,
        "assets": assets,
        "sampling_defaults": SAMPLING_DEFAULTS.as_dict(),
    }

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    weights_roots = {
        "audio_encoder": audio_encoder,
        "text_decoder": text_decoder,
    }
    return PreparedModel(
        rebuild_weights=declare_weights(
            weights_roots,
            components=("audio_encoder", "text_decoder"),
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
            *storage_ranges(
                [
                    self_kv_k,
                    self_kv_v,
                    snap_self_kv_k,
                    snap_self_kv_v,
                    snap_pos_cursor,
                    snap_consumed_tokens,
                    snap_logits,
                    snap_force_eos,
                    snap_valid,
                    cross_kv_k,
                    cross_kv_v,
                    cross_enc_lengths,
                    cross_audio_valid,
                    audio_tensor,
                    logits_buf,
                    last_step_logits,
                    last_step_force_eos,
                    prefill_sample_enabled,
                    pos_cursor,
                    active_audio_slot,
                    has_audio_slot,
                    token_ids,
                    audio_feature_slots,
                    *sampling_workspace.values(),
                ]
            ),
            *completion.zero_ranges(),
        ),
        resources=(
            audio_encoder,
            text_decoder,
            req_state,
            admit_bufs,
            state_cmds,
            completion,
            *admissions.values(),
            *snapshots.values(),
            *samplers.values(),
            prefill_sampler,
            prefill_sample_enabled,
            sampling_workspace,
            row_arange,
            slot_arange,
            snap_arange,
            prepared_audio_completion,
            self_kv_k,
            self_kv_v,
            snap_self_kv_k,
            snap_self_kv_v,
            snap_pos_cursor,
            snap_consumed_tokens,
            snap_logits,
            snap_force_eos,
            snap_valid,
            cross_kv_k,
            cross_kv_v,
            cross_enc_lengths,
            cross_audio_valid,
            cross_owner_slot,
            cross_owner_gen,
            audio_live_rows,
            decoder_start_token,
            eos_only_logits,
            pos_cursor,
            active_audio_slot,
            has_audio_slot,
            logits_buf,
            last_step_logits,
            last_step_force_eos,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
        ),
    )
