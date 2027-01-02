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
import math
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
from ignition.components.state import (
    StateLayout,
    StateStorage,
    gather_rows,
    scatter_rows,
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
    KV_PAGE_BYTES,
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


def cohere_state_layout(
    cfg: CohereTranscribe2Config,
    *,
    max_ctx: int = MAX_CONTEXT_TOKENS,
) -> StateLayout:
    """Return the aligned ``STATE_ROWS`` byte layout for Cohere Transcribe 2 checkpoints."""
    if max_ctx < PAGE_TOKENS or max_ctx % PAGE_TOKENS != 0:
        raise ValueError(
            f"max_ctx must be a positive multiple of {PAGE_TOKENS}, got {max_ctx}"
        )
    return StateLayout.from_specs(
        [
            (
                "self_kv_k",
                (
                    cfg.decoder.num_hidden_layers,
                    cfg.decoder.num_key_value_heads,
                    max_ctx + 1,
                    cfg.decoder.head_dim,
                ),
                torch.bfloat16,
            ),
            (
                "self_kv_v",
                (
                    cfg.decoder.num_hidden_layers,
                    cfg.decoder.num_key_value_heads,
                    max_ctx + 1,
                    cfg.decoder.head_dim,
                ),
                torch.bfloat16,
            ),
            ("pos_cursor", (1,), torch.int64),
            ("consumed_tokens", (1,), torch.int64),
            ("last_step_logits", (cfg.vocab_size,), torch.float32),
            ("last_step_force_eos", (1,), torch.bool),
            ("valid", (1,), torch.bool),
        ]
    )


def expected_state_row_capacity(max_active: int) -> int:
    """Return the exact ``STATE_ROWS`` capacity allocated for ``max_active``."""
    if type(max_active) is not int or not 1 <= max_active <= MAX_CONCURRENCY_LIMIT:
        raise ValueError(
            f"max_active must be an integer in [1, {MAX_CONCURRENCY_LIMIT}], got {max_active!r}"
        )
    # Helios reserves max_active + 1 execution STATE_ROWS (width 1); any surplus
    # enables prefix-cache snapshot/restore slots.
    return max_active + 1


def expected_kv_page_maximum(
    cfg: CohereTranscribe2Config,
    max_active: int,
    *,
    max_context: int = MAX_CONTEXT_TOKENS,
) -> int:
    """Return the virtual ``KV_PAGES`` page cap covering active KV and aliased ``STATE_ROWS``."""
    state_rows = expected_state_row_capacity(max_active)
    row_bytes = cohere_state_layout(cfg, max_ctx=max_context).row_bytes
    pages = max_active * (max_context // PAGE_TOKENS)
    # Match Helios's minimum_kv_pages floor of 8,192 tokens per active slot.
    min_kv_pages = max_active * math.ceil(8192 / PAGE_TOKENS)
    # Reserve space for all state rows plus 8 MiB of unaliased active KV pages.
    alias_backing_bytes = state_rows * row_bytes + 8 * 1024 * 1024
    return max(4096, pages, min_kv_pages, math.ceil(alias_backing_bytes / KV_PAGE_BYTES))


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
    state_pool = buffers["state_pool"]
    if state_pool.ndim != 2 or int(state_pool.shape[1]) <= 0:
        raise ValueError(
            f"state_pool must be a 2D tensor with positive row width, got {tuple(state_pool.shape)}"
        )
    state_row_bytes = int(state_pool.shape[1])
    continuation = c.state_view("state_pool", state_row_bytes)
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
    req_error_code: torch.Tensor,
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
    """Commit projected cross-KV and ownership only for live, conflict-free audio slots."""
    raw_req_slot = audio_slot[0:1].long()
    req_in_range = (raw_req_slot >= 0) & (raw_req_slot < record_slots)
    safe_req_slot = raw_req_slot.clamp(0, record_slots - 1)
    req_st = req_status.index_select(0, safe_req_slot)
    req_gen = req_generation.index_select(0, safe_req_slot)
    live_req = (
        req_in_range
        & (req_st == 1)
        & (req_gen == audio_generation[0:1])
        & (audio_live_rows > 0)
    )
    raw_feat_slot = audio_feature_slot[0:1].long()
    feat_in_range = (raw_feat_slot >= 0) & (raw_feat_slot < feature_slots)
    safe_slot = raw_feat_slot.clamp(0, feature_slots - 1)
    cur_owner = cross_owner_slot.index_select(0, safe_slot)
    cur_owner_gen = cross_owner_gen.index_select(0, safe_slot)
    has_owner = (cur_owner >= 0) & (cur_owner < record_slots)
    safe_cur_owner = cur_owner.clamp(0, record_slots - 1)
    owner_live = (
        has_owner
        & (req_status.index_select(0, safe_cur_owner) == 1)
        & (req_generation.index_select(0, safe_cur_owner) == cur_owner_gen)
    )
    same_owner = (cur_owner == safe_req_slot) & (cur_owner_gen == audio_generation[0:1])
    slot_conflict = owner_live & (~same_owner)
    valid_audio = live_req & feat_in_range & (~slot_conflict)
    rejected_live = live_req & ((~feat_in_range) | slot_conflict)

    # Mark request-local failure before completion without touching an active owner's feature slot.
    prev_err = req_error_code.index_select(0, safe_req_slot)
    req_status.index_copy_(
        0,
        safe_req_slot,
        torch.where(rejected_live, torch.full_like(req_st, 3), req_st),
    )
    req_error_code.index_copy_(
        0,
        safe_req_slot,
        torch.where(rejected_live, torch.full_like(prev_err, 5), prev_err),
    )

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
    req_error_code: torch.Tensor,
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
    # Continuation chunks may either name the owned feature slot or pass sentinel -1.
    prev_owner_ok = (
        (cur_pos > 0)
        & (a_slot == -1)
        & prev_has_audio
        & (cross_owner_slot.index_select(0, prev_a_slot) == slot)
        & (cross_owner_gen.index_select(0, prev_a_slot) == row_generations[0:1])
    )
    audio_bound = feat_owner_ok | prev_owner_ok
    # Fail closed if prepending decoder_start_token_id would push the chunk past prefill_seq_len.
    needs_start_raw = (cur_pos == 0) & (t_ids[0:1] != decoder_start_token_id)
    prompt_overflow = needs_start_raw & (n_tok >= prefill_seq_len)
    live_req = (
        (live_rows[0:1] > 0)
        & in_range
        & (st == 1)
        & (gen == row_generations[0:1])
    )
    rejected_live = live_req & ((~audio_bound) | prompt_overflow)
    active = live_req & audio_bound & (~prompt_overflow)

    # Mark rejected live requests with status 3 so prefill completion reports a request-local error.
    prev_err = req_error_code.index_select(0, slot)
    req_status.index_copy_(
        0, slot, torch.where(rejected_live, torch.full_like(st, 3), st)
    )
    req_error_code.index_copy_(
        0, slot, torch.where(rejected_live, torch.full_like(prev_err, 5), prev_err)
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
    slot_arange: torch.Tensor,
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
    req_error_code: torch.Tensor,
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
    memory_capacity: torch.Tensor | None = None,
) -> None:
    """Validate and scatter live decoder state into targeted ``STATE_ROWS`` snapshots."""
    raw_count = state_num_ops[0:1].long()
    bad_count = (raw_count < 0) | (raw_count > b)
    count = raw_count.clamp(0, b)
    live_n = live_rows[0:1].long().clamp(0, b)
    req_slots = state_request_slots_b.long()
    row_slots = row_slot_ids_b.long()
    dsts = state_destination_slots_b.long()
    ops = state_operation_b.long()
    exp_c = state_expected_consumed_b.long()

    row_in_range = (row_slots >= 0) & (row_slots < record_slots)
    safe_row = row_slots.clamp(0, record_slots - 1)
    row_st = req_status.index_select(0, safe_row)
    row_gen = req_generation.index_select(0, safe_row)
    live_row = (
        (row_arange_b < live_n)
        & row_in_range
        & ((row_st == 1) | (row_st == 2))
        & (row_gen == row_generations_b)
    )

    row_cap = (
        memory_capacity[0:1].long().clamp(1, state_row_capacity)
        if memory_capacity is not None
        else torch.full((1,), state_row_capacity, device=dsts.device, dtype=torch.int64)
    )
    req_in_range = (req_slots >= 0) & (req_slots < record_slots)
    dst_in_range = (dsts > 0) & (dsts < row_cap)
    safe_dst = torch.where(dst_in_range, dsts, torch.zeros_like(dsts))
    cur_c = req_consumed_tokens.index_select(0, safe_row)

    in_cmd_live = live_row & (row_arange_b < count)
    same_dst_pair = (
        in_cmd_live.unsqueeze(1)
        & in_cmd_live.unsqueeze(0)
        & dst_in_range.unsqueeze(1)
        & dst_in_range.unsqueeze(0)
        & (dsts.unsqueeze(1) == dsts.unsqueeze(0))
        & (row_arange_b.unsqueeze(1) != row_arange_b.unsqueeze(0))
    )
    dup_dst = same_dst_pair.any(dim=1)

    err_code = torch.zeros_like(row_arange_b)
    err_code = torch.where(dup_dst, torch.full_like(err_code, 4), err_code)
    err_code = torch.where(
        (exp_c <= 0) | (cur_c != exp_c), torch.full_like(err_code, 3), err_code
    )
    err_code = torch.where(
        (~req_in_range) | (req_slots != row_slots) | (~dst_in_range),
        torch.full_like(err_code, 2),
        err_code,
    )
    err_code = torch.where(ops != 0, torch.full_like(err_code, 1), err_code)
    err_code = torch.where(
        bad_count | (row_arange_b >= count),
        torch.full_like(err_code, 5),
        err_code,
    )

    # Propagate transfer failures as 64 + err_code so completion rejects publication.
    failed_live = live_row & (err_code != 0)
    fail_match = (
        (slot_arange.unsqueeze(1) == safe_row.unsqueeze(0))
        & failed_live.unsqueeze(0)
    )
    slot_failed = fail_match.any(dim=1)
    fail_row_idx = fail_match.to(torch.int64).argmax(dim=1)
    fail_code = (64 + err_code.index_select(0, fail_row_idx)).to(req_error_code.dtype)
    req_status.copy_(
        torch.where(slot_failed, torch.full_like(req_status, 3), req_status)
    )
    req_error_code.copy_(torch.where(slot_failed, fail_code, req_error_code))

    # Write only validated destination rows so concurrent host-cache transfers and null row 0 are untouched.
    valid = live_row & (err_code == 0)
    for layer_idx in range(self_kv_k.shape[0]):
        scatter_rows(
            self_kv_k[layer_idx].index_select(0, safe_row),
            safe_dst,
            snap_self_kv_k[:, layer_idx],
            valid,
            memory_capacity=memory_capacity,
            allow_zero=False,
        )
        scatter_rows(
            self_kv_v[layer_idx].index_select(0, safe_row),
            safe_dst,
            snap_self_kv_v[:, layer_idx],
            valid,
            memory_capacity=memory_capacity,
            allow_zero=False,
        )
    scatter_rows(
        pos_cursor.index_select(0, safe_row).unsqueeze(1),
        safe_dst,
        snap_pos_cursor.unsqueeze(1),
        valid,
        memory_capacity=memory_capacity,
        allow_zero=False,
    )
    scatter_rows(
        exp_c.unsqueeze(1),
        safe_dst,
        snap_consumed_tokens.unsqueeze(1),
        valid,
        memory_capacity=memory_capacity,
        allow_zero=False,
    )
    scatter_rows(
        last_step_logits.index_select(0, safe_row),
        safe_dst,
        snap_logits,
        valid,
        memory_capacity=memory_capacity,
        allow_zero=False,
    )
    scatter_rows(
        last_step_force_eos.index_select(0, safe_row).to(torch.uint8).unsqueeze(1),
        safe_dst,
        snap_force_eos.view(torch.uint8).unsqueeze(1),
        valid,
        memory_capacity=memory_capacity,
        allow_zero=False,
    )
    scatter_rows(
        torch.ones((b, 1), device=valid.device, dtype=torch.uint8),
        safe_dst,
        snap_valid.view(torch.uint8).unsqueeze(1),
        valid,
        memory_capacity=memory_capacity,
        allow_zero=False,
    )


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
    memory_capacity: torch.Tensor | None = None,
) -> None:
    """Validate snapshot restore commands, mark invalid rows in ``errors_b``, and restore live slots."""
    adm_count = admission_count[0:1].long().clamp(0, b)
    raw_cmd_count = state_num_ops[0:1].long()
    bad_count = (raw_cmd_count < 0) | (raw_cmd_count > b)
    cmd_count = raw_cmd_count.clamp(0, b)
    a_slots = admission_slots_b.long()
    req_slots = state_request_slots_b.long()
    srcs = state_source_slots_b.long()
    ops = state_operation_b.long()
    exp_c = state_expected_consumed_b.long()

    row_cap = (
        memory_capacity[0:1].long().clamp(1, state_row_capacity)
        if memory_capacity is not None
        else torch.full((1,), state_row_capacity, device=srcs.device, dtype=torch.int64)
    )
    live_adm_row = row_arange_b < adm_count
    a_in_range = (a_slots >= 0) & (a_slots < record_slots)
    safe_a = a_slots.clamp(0, record_slots - 1)
    src_in_range = (srcs > 0) & (srcs < row_cap)
    # Route invalid sources to backed null row 0 instead of a potentially unbacked high index.
    safe_src = torch.where(src_in_range, srcs, torch.zeros_like(srcs))
    src_valid = snap_valid.index_select(0, safe_src)
    src_consumed = snap_consumed_tokens.index_select(0, safe_src)

    same_slot_pair = (
        live_adm_row.unsqueeze(1)
        & live_adm_row.unsqueeze(0)
        & a_in_range.unsqueeze(1)
        & a_in_range.unsqueeze(0)
        & (a_slots.unsqueeze(1) == a_slots.unsqueeze(0))
        & (row_arange_b.unsqueeze(1) != row_arange_b.unsqueeze(0))
    )
    dup_slot = same_slot_pair.any(dim=1)

    err_code = torch.zeros_like(row_arange_b)
    err_code = torch.where(dup_slot, torch.full_like(err_code, 4), err_code)
    err_code = torch.where(
        (exp_c <= 0) | (src_consumed != exp_c),
        torch.full_like(err_code, 3),
        err_code,
    )
    err_code = torch.where(
        (~a_in_range) | (req_slots != a_slots) | (~src_in_range) | (~src_valid),
        torch.full_like(err_code, 2),
        err_code,
    )
    err_code = torch.where(ops != 0, torch.full_like(err_code, 1), err_code)
    err_code = torch.where(
        bad_count | (row_arange_b >= cmd_count),
        torch.full_like(err_code, 5),
        err_code,
    )

    # PreparedAdmission reads transfer errors from bits 8.. and maps them to 64 + err_code.
    invalid_snap = live_adm_row & (errors_b == 0) & (err_code != 0)
    errors_b.copy_(
        torch.where(invalid_snap, (err_code << 8).to(errors_b.dtype), errors_b)
    )

    valid_restore = live_adm_row & (errors_b == 0) & (err_code == 0)
    read_src = torch.where(valid_restore, safe_src, torch.zeros_like(safe_src))
    match_bs = (slot_arange.unsqueeze(1) == safe_a.unsqueeze(0)) & valid_restore.unsqueeze(0)
    slot_active = match_bs.any(dim=1) & (match_bs.sum(dim=1) == 1)

    tmp_kv = torch.empty(
        (b, *self_kv_k.shape[2:]),
        device=self_kv_k.device,
        dtype=self_kv_k.dtype,
    )
    for layer_idx in range(self_kv_k.shape[0]):
        gather_rows(snap_self_kv_k[:, layer_idx], read_src, tmp_kv)
        scatter_rows(tmp_kv, safe_a, self_kv_k[layer_idx], valid_restore, allow_zero=True)
        gather_rows(snap_self_kv_v[:, layer_idx], read_src, tmp_kv)
        scatter_rows(tmp_kv, safe_a, self_kv_v[layer_idx], valid_restore, allow_zero=True)
    tmp_scalar = torch.empty((b, 1), device=pos_cursor.device, dtype=pos_cursor.dtype)
    gather_rows(snap_pos_cursor.unsqueeze(1), read_src, tmp_scalar)
    scatter_rows(tmp_scalar, safe_a, pos_cursor.unsqueeze(1), valid_restore, allow_zero=True)
    gather_rows(snap_consumed_tokens.unsqueeze(1), read_src, tmp_scalar)
    scatter_rows(
        tmp_scalar, safe_a, req_consumed_tokens.unsqueeze(1), valid_restore, allow_zero=True
    )
    tmp_logits = torch.empty(
        (b, last_step_logits.shape[1]),
        device=last_step_logits.device,
        dtype=last_step_logits.dtype,
    )
    gather_rows(snap_logits, read_src, tmp_logits)
    scatter_rows(tmp_logits, safe_a, last_step_logits, valid_restore, allow_zero=True)
    tmp_fe = torch.empty((b, 1), device=last_step_force_eos.device, dtype=torch.uint8)
    gather_rows(snap_force_eos.view(torch.uint8).unsqueeze(1), read_src, tmp_fe)
    scatter_rows(
        tmp_fe,
        safe_a,
        last_step_force_eos.view(torch.uint8).unsqueeze(1),
        valid_restore,
        allow_zero=True,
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
        "contract": "cohere_transcribe_2.v6",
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

    state_layout = cohere_state_layout(cfg, max_ctx=max_ctx)
    state_storage = StateStorage.allocate(
        state_layout,
        state_row_capacity,
        device,
        storage=core_storage,
        maximum_slots=state_row_capacity,
        backed_slots=state_row_capacity,
    )
    state_pool = state_storage.backing
    kv_page_maximum = expected_kv_page_maximum(cfg, max_active, max_context=max_ctx)
    if core_storage is not None:
        kv_pages = core_storage.device_allocate(
            "kv_pages",
            (pages, KV_PAGE_BYTES),
            torch.uint8,
            group="KV_PAGES",
            maximum=kv_page_maximum,
            units=pages,
        )
    else:
        kv_pages = torch.zeros((pages, KV_PAGE_BYTES), device=device, dtype=torch.uint8)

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

    # Snapshot regions are zero-copy views into the Helios-managed STATE_ROWS backing.
    snap_self_kv_k = state_storage.region("self_kv_k")
    snap_self_kv_v = state_storage.region("self_kv_v")
    snap_pos_cursor = state_storage.region("pos_cursor").squeeze(1)
    snap_consumed_tokens = state_storage.region("consumed_tokens").squeeze(1)
    snap_logits = state_storage.region("last_step_logits")
    snap_force_eos = state_storage.region("last_step_force_eos").squeeze(1)
    snap_valid = state_storage.region("valid").squeeze(1)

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

    memory_capacity = state_storage.memory_capacity
    memory_capacity[1] = pages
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
                memory_capacity=memory_capacity,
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
                slot_arange=slot_arange,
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
                req_error_code=req_state.error_code,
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
                memory_capacity=memory_capacity,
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
            req_error_code=req_state.error_code,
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
            req_error_code=req_state.error_code,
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
    state_pool.zero_()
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
            prepared_audio_completion,
            self_kv_k,
            self_kv_v,
            state_storage,
            state_pool,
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
