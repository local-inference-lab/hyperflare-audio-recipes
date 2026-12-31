# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Whisper large-v3-turbo runtime cores."""

from __future__ import annotations

import hashlib
import json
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
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import (
    tokenizer_settings,
    verified_file_asset,
    verified_text_asset,
)
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import (
    declare_module_buffers,
    declare_weights,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import WhisperTurboConfig
from .model import (
    load_whisper_from_safetensors_streaming,
    warm_whisper_mxfp8_capacities,
)
from .recipe import (
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_CONCURRENCY,
    MAX_CONCURRENCY_LIMIT,
    MAX_CONTEXT_TOKENS,
    PAGE_TOKENS,
    PREFILL_CHUNK_TOKENS,
    RECIPE,
    TRANSCRIPTION_LANGUAGES,
    WHISPER_CHANNELS,
    WHISPER_MAX_SAMPLES,
    WHISPER_PROMPT_TEMPLATE,
    WHISPER_SAMPLE_RATE,
    WHISPER_TRANSLATION_PROMPT_TEMPLATE,
    WhisperTurboParameters,
)

# Dedicated transcription/translation cores use `TranscriptionFrontendContract` templates;
# `PROMPT_JINJA` asset bundling also expects a valid marked Jinja `chat_template` asset.
_TRANSCRIPTION_CHAT_TEMPLATE = (
    "{%- for m in messages -%}"
    "{{- m.content if m.content is string else '' -}}"
    "{%- mark 0 -%}"
    "{%- endfor -%}"
    "{%- mark 0 -%}"
)

declare_module_buffers(
    "hyperflare_audio_recipes.recipes.whisper_turbo.model.WhisperMxfp8Linear",
    ("values", "scale_mma"),
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU Whisper large-v3-turbo graph capture."""

    parameters: WhisperTurboParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    prefill_chunk: int = PREFILL_CHUNK_TOKENS
    max_context: int = MAX_CONTEXT_TOKENS
    max_active: int = DEFAULT_MAX_CONCURRENCY
    feature_slots: int = DEFAULT_FEATURE_SLOTS
    model_id: str = "openai/whisper-large-v3-turbo"
    served_model_name: str = RECIPE.served_model_name
    alias_prefix: str = "whisper-large-v3-turbo"
    default_language: str = ""

    def __post_init__(self) -> None:
        if self.prefill_chunk <= 0 or self.max_context < PAGE_TOKENS or self.max_context % PAGE_TOKENS != 0:
            raise ValueError("max_context must be a positive multiple of PAGE_TOKENS and prefill_chunk positive")
        if self.prefill_chunk > self.max_context:
            raise ValueError("prefill_chunk must not exceed max_context")
        if type(self.max_active) is not int or not 1 <= self.max_active <= MAX_CONCURRENCY_LIMIT:
            raise ValueError(
                f"Whisper large-v3-turbo preparation requires max_active in [1, {MAX_CONCURRENCY_LIMIT}]"
            )
        if self.feature_slots < 1:
            raise ValueError("feature_slots must be positive")


def runtime_assets(snapshot: str | Path) -> dict[str, dict[str, str]]:
    """Build verified tokenizer and template assets without modifying snapshot files."""
    snap = Path(snapshot)
    tokenizer_asset: dict[str, str] | None = None
    if (snap / "tokenizer_config.json").is_file() or ((snap / "vocab.json").is_file() and (snap / "merges.txt").is_file()):
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, use_fast=True)
            tokenizer_asset = verified_text_asset(tok.backend_tokenizer.to_str())
        except Exception:
            tokenizer_asset = None
    if tokenizer_asset is None:
        if (snap / "tokenizer.json").is_file():
            tokenizer_asset = verified_file_asset(snap / "tokenizer.json")
        else:
            raise FileNotFoundError(
                f"Whisper snapshot {snap} requires tokenizer.json or vocab.json + merges.txt"
            )
    return {
        "tokenizer": tokenizer_asset,
        "chat_template": verified_text_asset(_TRANSCRIPTION_CHAT_TEMPLATE),
    }


def build_frontend_settings(snapshot: str | Path, *, eos_token_id: int) -> dict[str, Any]:
    """Build Helios tokenizer settings while normalizing `clean_up_tokenization_spaces=False` in memory."""
    snap = Path(snapshot)
    tok_cfg_path = snap / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text()) if tok_cfg_path.is_file() else {}
    normalized = {**tok_cfg, "clean_up_tokenization_spaces": False}
    return {
        "tokenizer": tokenizer_settings(normalized, encode_only=False),
        "eos_token_ids": [int(eos_token_id)],
    }


def build_suppression_masks(
    cfg: WhisperTurboConfig,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct `[1, vocab_size]` boolean `begin_suppress_mask` and `step_suppress_mask` tensors."""
    step_mask = torch.zeros((1, cfg.vocab_size), device=device, dtype=torch.bool)
    if cfg.suppress_tokens:
        valid_step = [t for t in cfg.suppress_tokens if 0 <= t < cfg.vocab_size]
        if valid_step:
            step_mask[:, torch.tensor(valid_step, device=device, dtype=torch.long)] = True

    begin_mask = step_mask.clone()
    if cfg.begin_suppress_tokens:
        valid_begin = [t for t in cfg.begin_suppress_tokens if 0 <= t < cfg.vocab_size]
        if valid_begin:
            begin_mask[:, torch.tensor(valid_begin, device=device, dtype=torch.long)] = True
    return begin_mask, step_mask


def _record_numeric_buffers(*items: Any) -> None:
    """Register non-weight numeric tensors so integer and boolean constants preserve exact initial bytes."""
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
    gen_path = snap / "generation_config.json"
    gen_bytes = gen_path.read_bytes() if gen_path.is_file() else b""
    payload = {
        "model_id": config.model_id,
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "generation_config_sha256": hashlib.sha256(gen_bytes).hexdigest(),
        "quantization": config.parameters.quantization,
        "prefill_chunk": config.prefill_chunk,
        "max_context": config.max_context,
        "max_active": config.max_active,
        "feature_slots": config.feature_slots,
        "default_language": config.default_language,
        "contract": "whisper_turbo.v2",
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
    """Load Whisper large-v3-turbo inside CoreStorage, capture CUDA graphs, and return a PreparedModel."""
    config = config or PreparationConfig()
    snap = Path(snapshot).resolve()
    cfg = WhisperTurboConfig.from_checkpoint(snap)
    device = torch.device(f"cuda:{config.device}")
    torch.cuda.set_device(device)

    max_active = config.max_active
    record_slots = request_capacity(max_active)
    prefill_chunk = config.prefill_chunk
    prefill_seq_len = prefill_chunk + 1
    max_ctx = config.max_context
    feature_slots = max(config.feature_slots, record_slots)
    quantization = config.parameters.quantization
    vocab = cfg.vocab_size
    pages_per_seq = max_ctx // PAGE_TOKENS
    pages = max_active * pages_per_seq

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
    record_fn = record_numeric_tensor if core_storage is not None else None

    with transient_ctx():
        audio_encoder, text_decoder, weights_bytes = load_whisper_from_safetensors_streaming(
            snap,
            cfg,
            max_ctx=max_ctx,
            prefill_seq_len=prefill_seq_len,
            device=device,
            quantization=quantization,
            allocate=alloc_fn,
            record_buffer=record_fn,
        )
    release_unused()

    # Warm `b12x` MXFP8 GEMM plans outside `transient_ctx()` so `b12x` plan scratch buffers
    # reside in `CoreStorage` retained storage rather than the ephemeral loading pool.
    if quantization == "mxfp8":
        warm_whisper_mxfp8_capacities(
            audio_encoder,
            text_decoder,
            (1, max_active, prefill_seq_len, cfg.max_source_positions),
            device=device,
        )
        torch.cuda.synchronize(device)

    if core_storage is None:
        for mod in (audio_encoder, text_decoder):
            for buf in mod.buffers():
                if buf.dtype in (torch.int32, torch.int64, torch.bool, torch.float32):
                    record_numeric_tensor(buf)

    begin_suppress_mask, step_suppress_mask = build_suppression_masks(cfg, device=device)
    neg_inf_logits = torch.full((max_active, vocab), -float("inf"), device=device, dtype=torch.float32)
    eos_only_logits = torch.full((max_active, vocab), -float("inf"), device=device, dtype=torch.float32)
    eos_only_logits[:, cfg.eos_token_id] = 0.0
    prefill_arange = torch.arange(prefill_chunk, device=device, dtype=torch.long)
    spliced_arange = torch.arange(prefill_seq_len, device=device, dtype=torch.long)

    completion = CompletionOutputs.allocate((2, record_slots, VECTOR_TOKENS_FIELD + 1), device=device)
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
    audio_feature_slots = torch.zeros(max_active, device=device, dtype=torch.int32)
    page_tables = torch.zeros((max_active, pages_per_seq), device=device, dtype=torch.int32)
    request_pending_token = req_state.pending_token

    audio_tensor = torch.zeros((1, WHISPER_CHANNELS, WHISPER_MAX_SAMPLES), device=device, dtype=torch.float32)
    audio_length = torch.full((1,), WHISPER_SAMPLE_RATE, device=device, dtype=torch.int32)
    audio_feature_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_generation = torch.zeros(1, device=device, dtype=torch.int64)
    audio_live_rows = torch.ones(1, device=device, dtype=torch.int32)

    # Persistent per-slot pre-projected cross-attention K and V: [feature_slots, 4, 20, 1500, 64] BF16.
    cross_kv_k = torch.zeros(
        (
            feature_slots,
            cfg.decoder_layers,
            cfg.decoder_attention_heads,
            cfg.max_source_positions,
            cfg.decoder_head_dim,
        ),
        device=device,
        dtype=torch.bfloat16,
    )
    cross_kv_v = torch.zeros_like(cross_kv_k)

    # Extra slot at index `max_ctx` absorbs padded or inactive tokens during static graph execution.
    self_kv_k = torch.zeros(
        (
            cfg.decoder_layers,
            record_slots,
            cfg.decoder_attention_heads,
            max_ctx + 1,
            cfg.decoder_head_dim,
        ),
        device=device,
        dtype=torch.bfloat16,
    )
    self_kv_v = torch.zeros_like(self_kv_k)

    pos_cursor = torch.zeros(record_slots, device=device, dtype=torch.int64)
    active_audio_slot = torch.zeros(record_slots, device=device, dtype=torch.int64)
    logits_buf = torch.zeros((max_active, vocab), device=device, dtype=torch.float32)
    row_arange = torch.arange(max_active, device=device, dtype=torch.int64)
    slot_arange = torch.arange(record_slots, device=device, dtype=torch.int64)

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

    _record_numeric_buffers(
        req_state,
        admit_bufs,
        prepared_admission.errors,
        audio_live_rows,
        pos_cursor,
        active_audio_slot,
        begin_suppress_mask,
        step_suppress_mask,
        neg_inf_logits,
        eos_only_logits,
        prefill_arange,
        spliced_arange,
        row_arange,
        slot_arange,
    )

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

        pos_cursor.masked_fill_(reset_mask, 0)
        active_audio_slot.masked_fill_(reset_mask, 0)
        m5 = reset_mask.view(1, record_slots, 1, 1, 1)
        self_kv_k.masked_fill_(m5, 0)
        self_kv_v.masked_fill_(m5, 0)

    def run_snapshot() -> None:
        prepared_snapshot()

    def run_audio_encode() -> None:
        enc_hidden = audio_encoder(audio_tensor, audio_length)
        ck, cv = text_decoder.project_cross_kv(enc_hidden)
        raw_slot = audio_feature_slot[0:1].long()
        valid_audio = (raw_slot >= 0) & (raw_slot < feature_slots) & (audio_slot[0:1] >= 0) & (audio_live_rows > 0)
        safe_slot = raw_slot.clamp(0, feature_slots - 1)
        old_ck = cross_kv_k.index_select(0, safe_slot)
        old_cv = cross_kv_v.index_select(0, safe_slot)
        mask_5d = valid_audio.view(1, 1, 1, 1, 1)
        cross_kv_k.index_copy_(0, safe_slot, torch.where(mask_5d, ck, old_ck))
        cross_kv_v.index_copy_(0, safe_slot, torch.where(mask_5d, cv, old_cv))
        prepared_audio_completion()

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
        t_ids = token_ids.clamp(0, vocab - 1).long()
        n_tok = query_lengths[0:1].long().clamp(1, prefill_chunk)

        a_slot = audio_feature_slots[0:1].long()
        valid_slot = (a_slot >= 0) & (a_slot < feature_slots)
        safe_slot = a_slot.clamp(0, feature_slots - 1)
        prev_a_slot = active_audio_slot.index_select(0, slot)
        active_audio_slot.index_copy_(0, slot, torch.where(active & valid_slot, safe_slot, prev_a_slot))

        slot_ck = cross_kv_k.index_select(0, safe_slot)[0]
        slot_cv = cross_kv_v.index_select(0, safe_slot)[0]

        # Detect omitted language token (`<|startoftranscript|>` not immediately followed by `50259..50358`)
        # and splice the 1-token in-graph `<|startoftranscript|>` language-ID prediction with zero host sync.
        valid_in = prefill_arange < n_tok
        is_sot = (t_ids == cfg.decoder_start_token_id) & valid_in
        has_sot = is_sot.any().view(1)
        sot_idx = torch.where(is_sot, prefill_arange, torch.zeros_like(prefill_arange)).amax(dim=0, keepdim=True)
        after_idx = (sot_idx + 1).clamp(max=prefill_chunk - 1)
        has_after = (sot_idx + 1) < n_tok
        tok_after = t_ids.index_select(0, after_idx)
        after_is_lang = has_after & (tok_after >= cfg.first_language_token_id) & (tok_after <= cfg.last_language_token_id)
        needs_auto_lid = active & valid_slot & has_sot & (~after_is_lang)

        detected_lang = text_decoder.detect_language(slot_ck, slot_cv)
        unspliced = torch.cat([t_ids, t_ids[-1:]], dim=0)
        src_idx = torch.where(spliced_arange <= sot_idx, spliced_arange, spliced_arange - 1).clamp(0, prefill_chunk - 1)
        shifted = t_ids.index_select(0, src_idx)
        spliced = torch.where(spliced_arange == (sot_idx + 1), detected_lang.expand_as(shifted), shifted)

        seq_tokens = torch.where(needs_auto_lid, spliced, unspliced)
        eff_len = torch.where(needs_auto_lid, n_tok + 1, n_tok)

        raw_logits = text_decoder.prefill(
            seq_tokens,
            self_kv_k,
            self_kv_v,
            slot_ck,
            slot_cv,
            pos_cursor,
            eff_len,
            slot=slot,
            active=active,
        )
        gen_cnt = req_state.generated_tokens.index_select(0, slot)
        sup_mask = torch.where(
            gen_cnt.unsqueeze(1) == 0,
            begin_suppress_mask,
            step_suppress_mask,
        )
        masked_logits = torch.where(sup_mask, neg_inf_logits[0:1], raw_logits)
        cur_pos = pos_cursor.index_select(0, slot)
        at_limit = (cur_pos + eff_len) >= cfg.max_target_positions
        logits_buf[0:1].copy_(torch.where(at_limit.unsqueeze(1), eos_only_logits[0:1], masked_logits))

        pos_step = torch.where(active, eff_len, torch.zeros_like(eff_len))
        consumed_step = torch.where(active, n_tok, torch.zeros_like(n_tok))
        pos_cursor.index_copy_(0, slot, (cur_pos + pos_step).clamp(max=max_ctx))
        prev_pending = request_pending_token.index_select(0, slot)
        request_pending_token.index_copy_(0, slot, torch.where(active, torch.full_like(prev_pending, -1), prev_pending))
        prev_consumed = req_state.consumed_tokens.index_select(0, slot)
        req_state.consumed_tokens.index_copy_(0, slot, prev_consumed + consumed_step)
        prepared_sampling()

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

        tok = request_pending_token.index_select(0, slots).clamp(0, vocab - 1).long()
        request_pending_token.masked_fill_(slot_active, -1)

        a_slots = active_audio_slot.index_select(0, slots).clamp(0, feature_slots - 1)
        batch_ck = cross_kv_k.index_select(0, a_slots)
        batch_cv = cross_kv_v.index_select(0, a_slots)

        cur_pos = pos_cursor.index_select(0, slots)
        at_limit = cur_pos >= cfg.max_target_positions
        run_mask = active & (~at_limit)
        kv_slot_active = (run_mask.unsqueeze(1) & (slots.unsqueeze(1) == slot_arange.unsqueeze(0))).any(dim=0)

        raw_logits = text_decoder.decode(
            tok,
            self_kv_k,
            self_kv_v,
            batch_ck,
            batch_cv,
            cur_pos,
            slots=slots,
            slot_active=kv_slot_active,
            slot_row_idx=slot_row_idx,
            active=run_mask,
        )
        masked_logits = torch.where(step_suppress_mask, neg_inf_logits, raw_logits)
        logits_buf.copy_(torch.where(at_limit.unsqueeze(1), eos_only_logits, masked_logits))

        pos_cursor.copy_(torch.where(slot_active, (pos_cursor + 1).clamp(max=max_ctx), pos_cursor))
        req_state.consumed_tokens.copy_(
            torch.where(slot_active, req_state.consumed_tokens + 1, req_state.consumed_tokens)
        )
        prepared_sampling()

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
    audio_encode_inputs = (
        "audio_slot",
        "audio_generation",
        "audio_feature_slot",
        "audio_length",
        "audio_tensor",
    )
    # Intentionally omit `language_indices` (`binds_language_index = False`) so omitted / `"auto"`
    # `language` works on both `/v1/audio/transcriptions` and `/v1/audio/translations`.
    prefill_inputs = (
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "sample_enabled",
        "token_ids",
        "audio_feature_slots",
        "page_tables",
    )
    decode_inputs = (
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "sample_enabled",
        "page_tables",
    )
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
            inputs=("row_slot_ids", "row_generations", "live_rows"),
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
        ),
        "decode_1": GraphSignature(
            kind="decode",
            batch_capacity=max_active,
            token_capacity=1,
            inputs=decode_inputs,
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

    class _PreparationSession:
        @staticmethod
        def capture():
            return nullcontext()

        def close(self) -> None:
            pass

    session = _PreparationSession()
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
    pos_cursor.zero_()
    active_audio_slot.zero_()
    cross_kv_k.zero_()
    cross_kv_v.zero_()
    self_kv_k.zero_()
    self_kv_v.zero_()
    torch.cuda.synchronize(device)
    release_unused()

    inputs_map = {kind: c.text_inputs(kind) for kind in ("init", "restore", "snapshot", "resume", "prefill", "decode")}
    inputs_map["audio_encode"] = c.audio_encode_inputs(audio_encode_inputs)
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
        {"kind": p.CONTINUATION_STATE, "storage": continuation, "tokens_per_record": 1, "window_tokens": 0},
        c.history_region(buffers, "kv_pages", kv_pages, p.PAGED_KEY_VALUE),
    ]
    frontend_contract = {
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
            prompt_template=WHISPER_PROMPT_TEMPLATE,
            translation_prompt_template=WHISPER_TRANSLATION_PROMPT_TEMPLATE,
            languages=TRANSCRIPTION_LANGUAGES,
            default_language=config.default_language,
            default_max_tokens_per_second=12,
            default_max_tokens_offset=32,
        ),
    }
    model_contract = c.model_contract(
        vocabulary=vocab,
        input_vocabulary=vocab,
        page_tokens=PAGE_TOKENS,
        page_tables=[{"buffer": "page_tables", "page_offset": 0}],
        regions=regions,
        graphs=graphs,
        audio_input=c.audio_input_capacity(
            sample_rate=WHISPER_SAMPLE_RATE,
            channels=WHISPER_CHANNELS,
            max_samples=WHISPER_MAX_SAMPLES,
            feature_slots=feature_slots,
            supports_ref_text=False,
        ),
        frontend=frontend_contract,
    )

    frontend = build_frontend_settings(snap, eos_token_id=cfg.eos_token_id)
    assets = runtime_assets(snap)
    served_names = [config.served_model_name]
    if config.alias_prefix not in served_names:
        served_names.append(config.alias_prefix)
    if quantization == "mxfp8":
        served_names.append(f"{config.alias_prefix}-mxfp8")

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
                    audio_tensor,
                    logits_buf,
                    pos_cursor,
                    active_audio_slot,
                    token_ids,
                    audio_feature_slots,
                ]
            ),
            *completion.zero_ranges(),
        ),
        resources=(
            audio_encoder,
            text_decoder,
            req_state,
            admit_bufs,
            completion,
            prepared_admission,
            prepared_sampling,
            prepared_snapshot,
            prepared_audio_completion,
            self_kv_k,
            self_kv_v,
            cross_kv_k,
            cross_kv_v,
            audio_live_rows,
            pos_cursor,
            active_audio_slot,
            begin_suppress_mask,
            step_suppress_mask,
            neg_inf_logits,
            eos_only_logits,
            prefill_arange,
            spliced_arange,
            logits_buf,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
        ),
    )
