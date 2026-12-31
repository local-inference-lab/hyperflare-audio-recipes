# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Qwen3-ASR-1.7B runtime cores."""

from __future__ import annotations

import hashlib
import json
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
    prepare_frontend,
    verified_file_asset,
    verified_text_asset,
)
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tensor_metadata import record_numeric_tensor

from ..qwen3_tts.bootstrap import _materialize_module_on_device, _record_numeric_buffers
from .config import Qwen3AsrConfig
from .model import ASR_MAX_AUDIO_TOKENS, Qwen3AsrAudioEncoder, Qwen3AsrTextDecoder
from .recipe import (
    ASR_CHANNELS,
    ASR_MAX_SAMPLES,
    ASR_SAMPLE_RATE,
    MAX_CONTEXT_TOKENS,
    PAGE_TOKENS,
    PREFILL_CHUNK_TOKENS,
    QWEN3_ASR_PROMPT_TEMPLATE,
    QWEN3_ASR_TRANSLATION_PROMPT_TEMPLATE,
    RECIPE,
    TRANSCRIPTION_LANGUAGES,
    Qwen3AsrParameters,
)

# Jinja ChatML template supporting both standard text prompts and Helios `input_audio`
# placeholder splicing (`/v1/chat/completions` context-primed ASR).
QWEN3_ASR_CHAT_TEMPLATE = (
    "{%- set ns = namespace(system_text='') -%}"
    "{%- for m in messages -%}"
    "{%- if m.role == 'system' -%}"
    "{%- if m.content is string -%}"
    "{%- set ns.system_text = ns.system_text + m.content -%}"
    "{%- elif m.content is iterable -%}"
    "{%- for c in m.content -%}"
    "{%- if c.type == 'text' and (c.text is defined) -%}"
    "{%- set ns.system_text = ns.system_text + c.text -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{{- '<|im_start|>system\\n' + ns.system_text + '<|im_end|>\\n' -}}{%- mark -%}"
    "{%- for m in messages -%}"
    "{%- if m.role == 'user' -%}"
    "{{- '<|im_start|>user\\n' -}}"
    "{%- if m.content is string -%}"
    "{{- m.content -}}"
    "{%- elif m.content is iterable -%}"
    "{%- for c in m.content -%}"
    "{%- if c.type == 'text' and (c.text is defined) -%}"
    "{{- c.text -}}"
    "{%- elif c.type in ('audio', 'input_audio', 'audio_url') or ('audio' in c) or ('input_audio' in c) or ('audio_url' in c) -%}"
    "{{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{{- '<|im_end|>\\n' -}}{%- mark -%}"
    "{%- elif m.role == 'assistant' -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{%- if m.content is string -%}"
    "{{- m.content -}}"
    "{%- endif -%}"
    "{%- if loop.last and continue_final_message -%}"
    "{%- else -%}"
    "{{- '<|im_end|>\\n' -}}{%- mark -%}"
    "{%- endif -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt and not continue_final_message -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{%- endif -%}"
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for Qwen3-ASR-1.7B graph capture."""

    parameters: Qwen3AsrParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    prefill_chunk: int = PREFILL_CHUNK_TOKENS
    max_context: int = MAX_CONTEXT_TOKENS
    max_active: int = 1

    def __post_init__(self) -> None:
        if self.prefill_chunk <= 0 or self.max_context < PAGE_TOKENS or self.max_context % PAGE_TOKENS != 0:
            raise ValueError("max_context must be a positive multiple of PAGE_TOKENS and prefill_chunk positive")
        if self.prefill_chunk > self.max_context:
            raise ValueError("prefill_chunk must not exceed max_context")
        if self.max_active != 1:
            raise ValueError("Qwen3-ASR preparation requires max_active == 1")


def runtime_assets(snapshot: str | Path) -> dict[str, dict[str, str]]:
    """Build verified tokenizer and chat-template serving assets without modifying snapshot files."""
    snap = Path(snapshot)
    if (snap / "vocab.json").is_file() and (snap / "merges.txt").is_file():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, use_fast=True)
        tokenizer_asset = verified_text_asset(tok.backend_tokenizer.to_str())
    elif (snap / "tokenizer.json").is_file():
        tokenizer_asset = verified_file_asset(snap / "tokenizer.json")
    else:
        raise FileNotFoundError(
            f"Qwen3-ASR snapshot {snap} requires vocab.json + merges.txt or tokenizer.json"
        )
    return {
        "tokenizer": tokenizer_asset,
        "chat_template": verified_text_asset(QWEN3_ASR_CHAT_TEMPLATE),
    }


def _session_identity(snap: Path, config: PreparationConfig) -> str:
    cfg_bytes = (snap / "config.json").read_bytes()
    payload = {
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "prefill_chunk": config.prefill_chunk,
        "max_context": config.max_context,
        "max_active": config.max_active,
        "contract": "qwen3_asr.v1",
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
    """Load Qwen3-ASR-1.7B inside CoreStorage, capture CUDA graphs, and return a PreparedModel."""
    config = config or PreparationConfig()
    snap = Path(snapshot).resolve()
    cfg = Qwen3AsrConfig.from_checkpoint(snap)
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

    transient_ctx = core_storage.transient if core_storage is not None else nullcontext
    weights_bytes = 0
    with transient_ctx():
        audio_encoder = Qwen3AsrAudioEncoder(cfg.audio)
        audio_encoder.load_weights(snap)
        weights_bytes += _materialize_module_on_device(
            audio_encoder,
            device=device,
            dtype=torch.bfloat16,
            float32_buffers=("dft_cos", "dft_sin", "mel_basis", "pos_embed"),
        )

        text_decoder = Qwen3AsrTextDecoder(cfg.text, max_ctx=max_ctx, prefill_chunk=prefill_chunk)
        text_decoder.load_weights(snap)
        weights_bytes += _materialize_module_on_device(
            text_decoder,
            device=device,
            dtype=torch.bfloat16,
        )
    release_unused()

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
    audio_live_rows = torch.ones(1, device=device, dtype=torch.int32)
    audio_features = torch.zeros(
        (feature_slots, ASR_MAX_AUDIO_TOKENS, cfg.audio.output_dim),
        device=device,
        dtype=torch.bfloat16,
    )

    # Extra slot at index `max_ctx` absorbs inactive padded tokens during static prefill capture.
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

    _record_numeric_buffers(
        req_state,
        admit_bufs,
        prepared_admission.errors,
        audio_live_rows,
        pos_cursor,
    )

    prefill_arange = torch.arange(prefill_chunk, device=device, dtype=torch.long)
    record_numeric_tensor(prefill_arange)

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
        feats = audio_encoder(audio_tensor, audio_length)  # [390, 2048] bf16
        slot = audio_feature_slot[0:1].long().clamp(0, feature_slots - 1)
        audio_features.index_copy_(0, slot, feats.unsqueeze(0))
        prepared_audio_completion()

    def run_prefill() -> None:
        active = (req_state.status[0:1] == 1) & (live_rows > 0)
        t_ids = token_ids.clamp(0, vocab - 1).long()
        n_tok = query_lengths[0:1].long().clamp(1, prefill_chunk)
        hidden = text_decoder.embed_tokens(t_ids)

        a_slot = audio_feature_slots[0:1].long()
        valid_slot = (a_slot >= 0) & (a_slot < feature_slots)
        safe_slot = a_slot.clamp(0, feature_slots - 1)
        slot_feats = audio_features.index_select(0, safe_slot)[0]

        is_audio = (t_ids == cfg.audio_token_id) & (prefill_arange < n_tok) & valid_slot
        audio_idx = ((torch.cumsum(is_audio.long(), dim=0) - 1) + pos_cursor[0:1]).clamp(0, ASR_MAX_AUDIO_TOKENS - 1)
        # Note: use cumulative audio index within the chunk (standard single-chunk prefill up to 1024 tokens covers full 30s = 390 audio tokens + ~600 system context tokens).
        chunk_audio_idx = (torch.cumsum(is_audio.long(), dim=0) - 1).clamp(0, ASR_MAX_AUDIO_TOKENS - 1)
        del audio_idx
        hidden = torch.where(is_audio[:, None], slot_feats.index_select(0, chunk_audio_idx), hidden).unsqueeze(0)

        logits = text_decoder.prefill(hidden, kv_k, kv_v, pos_cursor, n_tok)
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
        logits = text_decoder.decode(tok, kv_k, kv_v, pos_cursor)
        logits_buf.copy_(logits)
        step = active.long()
        pos_cursor[0:1].copy_((pos_cursor[0:1] + step).clamp(max=max_ctx - 1))
        req_state.consumed_tokens[0:1].add_(step)
        prepared_sampling()

    admit_map = {f.name: getattr(admit_bufs, f.name) for f in fields(admit_bufs)}
    memory_capacity = torch.tensor([max_active + 1, pages], device=device, dtype=torch.int64)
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
    frontend_contract = c.frontend(
        tools=None,
        assistant_marker="<|im_start|>assistant\n",
        message_end_markers=["<|im_end|>"],
        prefix_boundary=c.prefix_boundary(
            ["system"],
            append_role="user",
            minimum_messages=0,
            required_start="<|im_start|>system\n",
            required_marker="<|im_end|>",
        ),
        transcription=c.transcription_frontend(
            prompt_template=QWEN3_ASR_PROMPT_TEMPLATE,
            translation_prompt_template=QWEN3_ASR_TRANSLATION_PROMPT_TEMPLATE,
            languages=TRANSCRIPTION_LANGUAGES,
            default_max_tokens_per_second=10,
            default_max_tokens_offset=32,
        ),
    )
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
        frontend=frontend_contract,
    )

    frontend = prepare_frontend(snap, eos_token_ids=[151645, 151643])
    assets = runtime_assets(snap)
    server_config = {
        "model_id": "Qwen/Qwen3-ASR-1.7B",
        "served_names": [RECIPE.served_model_name, "Qwen3-ASR-1.7B"],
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
                    kv_k,
                    kv_v,
                    audio_tensor,
                    audio_features,
                    logits_buf,
                    pos_cursor,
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
            kv_k,
            kv_v,
            audio_features,
            audio_live_rows,
            pos_cursor,
            prefill_arange,
            logits_buf,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
        ),
    )
