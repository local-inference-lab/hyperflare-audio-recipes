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
    COHERE_PROMPT_TEMPLATE,
    COHERE_SAMPLE_RATE,
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_TOKENS_OFFSET,
    DEFAULT_MAX_TOKENS_PER_SECOND,
    EOS_TOKEN_ID,
    MAX_CONTEXT_TOKENS,
    PAGE_TOKENS,
    PREFILL_CHUNK_TOKENS,
    SAMPLING_DEFAULTS,
    CohereTranscribe2Parameters,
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
    max_active: int = 1
    feature_slots: int = DEFAULT_FEATURE_SLOTS

    def __post_init__(self) -> None:
        if self.prefill_chunk <= 0:
            raise ValueError(f"prefill_chunk must be positive, got {self.prefill_chunk}")
        if self.max_context < PAGE_TOKENS or self.max_context % PAGE_TOKENS != 0:
            raise ValueError(
                f"max_context must be a positive multiple of {PAGE_TOKENS}, got {self.max_context}"
            )
        if self.prefill_chunk > self.max_context:
            raise ValueError(
                f"prefill_chunk ({self.prefill_chunk}) must not exceed "
                f"max_context ({self.max_context})"
            )
        if self.max_active != 1:
            raise ValueError(
                f"Cohere Transcribe 2 preparation requires max_active == 1, got {self.max_active}"
            )
        if self.feature_slots < 1:
            raise ValueError(f"feature_slots must be positive, got {self.feature_slots}")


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
        "feature_slots": config.feature_slots,
        "contract": "cohere_transcribe_2.v1",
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
    prefill_chunk = config.prefill_chunk
    prefill_seq_len = prefill_chunk + 1
    max_ctx = config.max_context
    feature_slots = max(config.feature_slots, max_active)
    vocab = cfg.vocab_size
    pages = max_ctx // PAGE_TOKENS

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
            (pages, 1024),
            torch.uint8,
            group="KV_PAGES",
            maximum=4096,
            units=pages,
        )
    else:
        state_pool = torch.zeros((max_active + 1, 512), device=device, dtype=torch.uint8)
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
        (max_active, vocab),
        -float("inf"),
        device=device,
        dtype=torch.float32,
    )
    eos_only_logits[:, cfg.eos_token_id] = 0.0

    completion = CompletionOutputs.allocate(
        (2, max_active, VECTOR_TOKENS_FIELD + 1),
        device=device,
    )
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
    page_tables = torch.zeros((max_active, pages), device=device, dtype=torch.int32)
    request_pending_token = req_state.pending_token

    audio_tensor = torch.zeros(
        (1, COHERE_CHANNELS, COHERE_MAX_SAMPLES),
        device=device,
        dtype=torch.float32,
    )
    # Seed warmup with one second of audio so capture exercises a non-empty mel/subsampling path.
    audio_length = torch.full((1,), COHERE_SAMPLE_RATE, device=device, dtype=torch.int32)
    audio_feature_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_generation = torch.zeros(1, device=device, dtype=torch.int64)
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

    # Self-attention uses grouped-query KV heads and reserves slot `max_ctx` as a sacrificial sink.
    self_kv_k = torch.zeros(
        (
            cfg.decoder.num_hidden_layers,
            max_active,
            cfg.decoder.num_key_value_heads,
            max_ctx + 1,
            cfg.decoder.head_dim,
        ),
        device=device,
        dtype=torch.bfloat16,
    )
    self_kv_v = torch.zeros_like(self_kv_k)

    pos_cursor = torch.zeros(max_active, device=device, dtype=torch.int64)
    active_audio_slot = torch.zeros(max_active, device=device, dtype=torch.int64)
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

    memory_capacity = torch.tensor([max_active + 1, pages], device=device, dtype=torch.int64)
    _record_numeric_buffers(
        decoder_start_token,
        eos_only_logits,
        pos_cursor,
        active_audio_slot,
        cross_enc_lengths,
        audio_live_rows,
        req_state,
        admit_bufs,
        prepared_admission.errors,
        memory_capacity,
    )

    def run_init() -> None:
        req_state.consumed_tokens.zero_()
        req_state.generated_tokens.zero_()
        prepared_admission()
        pos_cursor.zero_()
        active_audio_slot.zero_()
        self_kv_k.zero_()
        self_kv_v.zero_()

    def run_snapshot() -> None:
        prepared_snapshot()

    def run_audio_encode() -> None:
        enc_mem, valid_enc_frames = audio_encoder(audio_tensor[:, 0, :], audio_length)
        ck, cv = text_decoder.project_cross_kv(enc_mem)
        raw_slot = audio_feature_slot[0:1].long()
        valid_audio = (
            (raw_slot >= 0)
            & (raw_slot < feature_slots)
            & (audio_slot[0:1] >= 0)
            & (audio_live_rows > 0)
        )
        safe_slot = raw_slot.clamp(0, feature_slots - 1)
        prev_ck = cross_kv_k.index_select(0, safe_slot)
        prev_cv = cross_kv_v.index_select(0, safe_slot)
        prev_len = cross_enc_lengths.index_select(0, safe_slot)
        mask_5d = valid_audio.view(1, 1, 1, 1, 1)
        cross_kv_k.index_copy_(0, safe_slot, torch.where(mask_5d, ck, prev_ck))
        cross_kv_v.index_copy_(0, safe_slot, torch.where(mask_5d, cv, prev_cv))
        cross_enc_lengths.index_copy_(
            0,
            safe_slot,
            torch.where(valid_audio, valid_enc_frames.long(), prev_len),
        )
        prepared_audio_completion()

    def run_prefill() -> None:
        active = (req_state.status[0:1] == 1) & (live_rows > 0)
        t_ids = token_ids.clamp(0, vocab - 1).long()
        n_tok = query_lengths[0:1].long().clamp(1, prefill_chunk)

        a_slot = audio_feature_slots[0:1].long()
        valid_slot = (a_slot >= 0) & (a_slot < feature_slots)
        safe_slot = a_slot.clamp(0, feature_slots - 1)
        active_audio_slot[0:1].copy_(
            torch.where(active & valid_slot, safe_slot, active_audio_slot[0:1])
        )

        slot_ck = cross_kv_k.index_select(0, safe_slot)[0]
        slot_cv = cross_kv_v.index_select(0, safe_slot)[0]
        slot_enc_len = cross_enc_lengths.index_select(0, safe_slot)

        # Prepend `decoder_start_token_id` in graph when starting a sequence without it.
        needs_start = (
            active
            & (pos_cursor[0:1] == 0)
            & (t_ids[0:1] != cfg.decoder_start_token_id)
        )
        unspliced = torch.cat([t_ids, t_ids[-1:]], dim=0)
        prepended = torch.cat([decoder_start_token, t_ids], dim=0)
        seq_tokens = torch.where(needs_start, prepended, unspliced)
        eff_len = torch.where(needs_start, n_tok + 1, n_tok)

        raw_logits = text_decoder.prefill(
            seq_tokens,
            self_kv_k,
            self_kv_v,
            slot_ck,
            slot_cv,
            slot_enc_len,
            pos_cursor,
            eff_len,
            active=active,
        )
        at_limit = (pos_cursor[0:1] + eff_len) >= cfg.max_length
        logits_buf.copy_(torch.where(at_limit.unsqueeze(1), eos_only_logits, raw_logits))

        pos_step = torch.where(active, eff_len, torch.zeros_like(eff_len))
        consumed_step = torch.where(active, n_tok, torch.zeros_like(n_tok))
        pos_cursor[0:1].copy_((pos_cursor[0:1] + pos_step).clamp(max=max_ctx))
        req_state.consumed_tokens[0:1].add_(consumed_step)
        prepared_sampling()

    def run_decode() -> None:
        active = (req_state.status[0:1] == 1) & (live_rows > 0)
        tok = request_pending_token[0:1].clamp(0, vocab - 1).long()
        request_pending_token[0:1].copy_(
            torch.where(
                active,
                torch.full_like(request_pending_token[0:1], -1),
                request_pending_token[0:1],
            )
        )
        slot_ck = cross_kv_k.index_select(0, active_audio_slot[0:1])[0]
        slot_cv = cross_kv_v.index_select(0, active_audio_slot[0:1])[0]
        slot_enc_len = cross_enc_lengths.index_select(0, active_audio_slot[0:1])

        at_limit = pos_cursor[0:1] >= cfg.max_length
        raw_logits = text_decoder.decode(
            tok,
            self_kv_k,
            self_kv_v,
            slot_ck,
            slot_cv,
            slot_enc_len,
            pos_cursor,
            active=active & (~at_limit),
        )
        logits_buf.copy_(torch.where(at_limit.unsqueeze(1), eos_only_logits, raw_logits))

        step = active.long()
        pos_cursor[0:1].copy_((pos_cursor[0:1] + step).clamp(max=max_ctx))
        req_state.consumed_tokens[0:1].add_(step)
        prepared_sampling()

    admit_map = {f.name: getattr(admit_bufs, f.name) for f in fields(admit_bufs)}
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
    prefill_name = f"prefill_{prefill_chunk}"
    signatures = {
        "init": GraphSignature(
            kind="init",
            batch_capacity=max_active,
            token_capacity=1,
            inputs=init_inputs,
        ),
        "restore": GraphSignature(
            kind="restore",
            batch_capacity=max_active,
            token_capacity=1,
            inputs=init_inputs,
        ),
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
            inputs=AUDIO_ENCODE_INPUTS,
        ),
        prefill_name: GraphSignature(
            kind="prefill",
            batch_capacity=max_active,
            token_capacity=prefill_chunk,
            inputs=PREFILL_INPUTS,
        ),
        "decode_1": GraphSignature(
            kind="decode",
            batch_capacity=max_active,
            token_capacity=1,
            inputs=DECODE_INPUTS,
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
    run_init()
    req_state.generation.zero_()
    req_state.consumed_tokens.zero_()
    req_state.generated_tokens.zero_()
    req_state.pending_token.fill_(-1)
    req_state.status.zero_()
    req_state.error_code.zero_()
    pos_cursor.zero_()
    active_audio_slot.zero_()
    cross_enc_lengths.zero_()
    cross_kv_k.zero_()
    cross_kv_v.zero_()
    self_kv_k.zero_()
    self_kv_v.zero_()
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
            cross_enc_lengths,
            audio_live_rows,
            decoder_start_token,
            eos_only_logits,
            pos_cursor,
            active_audio_slot,
            logits_buf,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
        ),
    )
