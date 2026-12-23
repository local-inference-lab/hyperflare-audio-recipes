# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Fun-ASR-Nano-2512 dedicated ASR cores."""

from __future__ import annotations

import hashlib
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
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import (
    PromptEncoder,
    prepare_frontend,
    verified_file_asset,
)
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import FunAsrNanoConfig
from .model import ASR_MAX_AUDIO_TOKENS, FunAsrAudioEncoder, Qwen3LanguageModel
from .recipe import (
    ASR_CHANNELS,
    ASR_MAX_SAMPLES,
    ASR_SAMPLE_RATE,
    FUNASR_PROMPT_TEMPLATE,
    MAX_CONTEXT_TOKENS,
    PAGE_TOKENS,
    PREFILL_CHUNK_TOKENS,
    RECIPE,
    FunAsrNanoParameters,
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for Fun-ASR-Nano-2512 graph capture."""

    parameters: FunAsrNanoParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    prefill_chunk: int = PREFILL_CHUNK_TOKENS
    max_context: int = MAX_CONTEXT_TOKENS
    max_active: int = 1


def prepare(
    snapshot: str | Path,
    config: PreparationConfig | None = None,
    *,
    progress=None,
    core_storage: Any = None,
) -> PreparedModel:
    """Load Fun-ASR-Nano-2512, capture CUDA graphs, and return a PreparedModel."""
    del progress
    config = config or PreparationConfig()
    snap = Path(snapshot).resolve()
    cfg = FunAsrNanoConfig.from_checkpoint(snap)
    device = torch.device(f"cuda:{config.device}")
    torch.cuda.set_device(device)

    max_active = config.max_active
    prefill_chunk = config.prefill_chunk
    max_ctx = config.max_context
    vocab = cfg.text.vocab_size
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

    audio_encoder = FunAsrAudioEncoder.from_checkpoint(snap, cfg, device)
    language_model = Qwen3LanguageModel.from_checkpoint(
        snap, cfg, device, max_ctx=max_ctx, prefill_chunk=prefill_chunk
    )

    completion = CompletionOutputs.allocate((2, max_active, VECTOR_TOKENS_FIELD + 1), device=device)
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
    audio_feature_slots = torch.full((max_active,), -1, device=device, dtype=torch.int32)
    page_tables = torch.zeros((max_active, pages), device=device, dtype=torch.int32)
    request_pending_token = req_state.pending_token

    feature_slots = max_active
    audio_tensor = torch.zeros((1, ASR_CHANNELS, ASR_MAX_SAMPLES), device=device, dtype=torch.float32)
    audio_length = torch.full((1,), ASR_SAMPLE_RATE, device=device, dtype=torch.int32)
    audio_feature_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_generation = torch.zeros(1, device=device, dtype=torch.int64)
    audio_live_rows = persistent_copy(torch.ones(1, device=device, dtype=torch.int32))
    record_numeric_tensor(audio_live_rows)
    audio_features = torch.zeros(
        (feature_slots, ASR_MAX_AUDIO_TOKENS, cfg.adaptor.hidden_size),
        device=device,
        dtype=torch.bfloat16,
    )

    # Extra slot at index max_ctx absorbs inactive padded tokens during static prefill capture.
    kv_k = torch.zeros(
        (cfg.text.num_hidden_layers, max_active, cfg.text.num_key_value_heads, max_ctx + 1, cfg.text.head_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    kv_v = torch.zeros(
        (cfg.text.num_hidden_layers, max_active, cfg.text.num_key_value_heads, max_ctx + 1, cfg.text.head_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    pos_cursor = torch.zeros(max_active, device=device, dtype=torch.int64)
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

    def run_init() -> None:
        req_state.consumed_tokens.zero_()
        req_state.generated_tokens.zero_()
        prepared_admission()
        pos_cursor.zero_()
        kv_k.zero_()
        kv_v.zero_()

    def run_snapshot() -> None:
        prepared_snapshot()

    def run_audio_encode() -> None:
        feats = audio_encoder(audio_tensor, audio_length)  # [63, 1024] bf16
        slot = audio_feature_slot[0:1].long().clamp(0, feature_slots - 1)
        audio_features.index_copy_(0, slot, feats.unsqueeze(0))
        audio_live_rows.fill_(1)
        prepared_audio_completion()

    def run_prefill() -> None:
        active = (req_state.status[0:1] == 1) & (live_rows > 0)
        t_ids = token_ids.clamp(0, vocab - 1).long()
        n_tok = query_lengths[0:1].long().clamp(1, prefill_chunk)
        hidden = language_model.embed_tokens(t_ids)

        a_slot = audio_feature_slots[0:1].long()
        valid_slot = (a_slot >= 0) & (a_slot < feature_slots)
        safe_slot = a_slot.clamp(0, feature_slots - 1)
        slot_feats = audio_features.index_select(0, safe_slot)[0]

        is_audio = (t_ids == cfg.audio_token_id) & (language_model.prefill_arange < n_tok) & valid_slot
        audio_idx = (torch.cumsum(is_audio.long(), dim=0) - 1).clamp(0, ASR_MAX_AUDIO_TOKENS - 1)
        hidden = torch.where(is_audio[:, None], slot_feats[audio_idx], hidden).unsqueeze(0)

        logits = language_model.prefill(hidden, kv_k, kv_v, pos_cursor, n_tok)
        logits_buf.copy_(logits)
        step = torch.where(active, n_tok, torch.zeros_like(n_tok))
        pos_cursor[0:1].copy_((pos_cursor[0:1] + step).clamp(max=max_ctx - 1))
        req_state.consumed_tokens[0:1].add_(step)
        prepared_sampling()

    def run_decode() -> None:
        active = (req_state.status[0:1] == 1) & (live_rows > 0)
        tok = request_pending_token[0:1].clamp(0, vocab - 1).long()
        request_pending_token[0:1].copy_(
            torch.where(active, torch.full_like(request_pending_token[0:1], -1), request_pending_token[0:1])
        )
        logits = language_model.decode(tok, kv_k, kv_v, pos_cursor)
        logits_buf.copy_(logits)
        step = active.long()
        pos_cursor[0:1].copy_((pos_cursor[0:1] + step).clamp(max=max_ctx - 1))
        req_state.consumed_tokens[0:1].add_(step)
        prepared_sampling()

    admit_map = {f.name: getattr(admit_bufs, f.name) for f in fields(admit_bufs)}
    memory_capacity = torch.tensor([max_active + 1, 0], device=device, dtype=torch.int64)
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
            batch_capacity=max_active,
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

    stream = torch.cuda.Stream(device=device)
    graph_pool = core_storage.graph_pool.id if core_storage is not None else torch.cuda.graph_pool_handle()
    graphs_map: dict[str, torch.cuda.CUDAGraph] = {}
    with torch.no_grad(), torch.cuda.stream(stream):
        for name, fn in (
            ("init", run_init),
            ("restore", run_init),
            ("snapshot", run_snapshot),
            ("resume", run_decode),
            ("audio_encode", run_audio_encode),
            (prefill_name, run_prefill),
            ("decode_1", run_decode),
        ):
            fn()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, pool=graph_pool, stream=stream):
                fn()
            graph.instantiate()
            stream.synchronize()
            graphs_map[name] = graph

    # Reset mutable request state after warmup/capture so exported initial-state starts clean.
    req_state.generation.zero_()
    req_state.consumed_tokens.zero_()
    req_state.generated_tokens.zero_()
    req_state.pending_token.fill_(-1)
    req_state.status.zero_()
    req_state.error_code.zero_()
    pos_cursor.zero_()
    torch.cuda.synchronize(device)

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
    model_contract = c.model_contract(
        vocabulary=vocab,
        page_tokens=PAGE_TOKENS,
        page_tables=[{"buffer": "page_tables", "page_offset": 0}],
        regions=regions,
        graphs=graphs,
        audio_input=c.audio_input_capacity(
            sample_rate=ASR_SAMPLE_RATE,
            channels=ASR_CHANNELS,
            max_samples=ASR_MAX_SAMPLES,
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
            "message_end_markers": ["<|im_end|>"],
            "prefix_boundary": None,
            "image_tokens": None,
            "transcription": c.transcription_frontend(
                prompt_template=FUNASR_PROMPT_TEMPLATE,
                default_max_tokens_per_second=7,
                default_max_tokens_offset=32,
            ),
        },
    )

    assets = {
        "tokenizer": verified_file_asset(snap / "tokenizer.json"),
    }
    frontend = prepare_frontend(
        snap,
        eos_token_ids=list(dict.fromkeys([*cfg.text.eos_token_ids, 151645, 151643])),
        prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT,
        encode_only=False,
    )
    identity = hashlib.sha256(
        f"fun-asr-nano-2512:{(snap / 'config.json').read_text()}".encode()
    ).hexdigest()
    server_config = {
        "model_id": "FunAudioLLM/Fun-ASR-Nano-2512-hf",
        "served_names": [RECIPE.served_model_name],
        "identity": identity,
        "model_contract": model_contract,
        "max_sequence_tokens": max_ctx,
        "prefill_chunk_size": prefill_chunk,
        "pages": pages,
        "state_rows": max_active,
        "snapshots": 0,
        "page_tokens": PAGE_TOKENS,
        "frontend": frontend,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": assets,
    }

    free_bytes, _ = torch.cuda.mem_get_info(device)
    roots = {
        "audio_encoder": audio_encoder,
        "language_model": language_model,
        "audio_live_rows": audio_live_rows,
    }
    components = {name: name for name in roots}

    class _Session:
        def close(self) -> None:
            pass

    return PreparedModel(
        rebuild_weights=declare_weights(roots, components=components, layers=()),
        device=config.device,
        graphs=graphs_map,
        buffers=buffers,
        signatures=signatures,
        max_active=max_active,
        grammar_delivery=None,
        server_config=server_config,
        memory_report={"pages": pages, "free_device_bytes": free_bytes},
        session=_Session(),
        export_zero_ranges=storage_ranges(
            [
                kv_k,
                kv_v,
                audio_tensor,
                audio_features,
                logits_buf,
                pos_cursor,
                token_ids,
                audio_feature_slots,
                *completion.zero_ranges(),
            ]
        ),
        resources=(
            audio_encoder,
            language_model,
            req_state,
            admit_bufs,
            completion,
            prepared_admission,
            prepared_sampling,
            prepared_snapshot,
            prepared_audio_completion,
            kv_k,
            kv_v,
            audio_features,
            audio_live_rows,
            pos_cursor,
            logits_buf,
            stream,
            graph_pool,
        ),
    )
