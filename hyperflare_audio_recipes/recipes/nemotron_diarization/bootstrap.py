# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for NVIDIA Nemotron 3 Diarization ENCODE and /v1/realtime STREAM cores."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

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
from ignition.preparation.encode import encode_server_config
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

from ..wespeaker_resnet34.bootstrap import (
    unpack_packed_u16_pcm_scaled,
    write_encode_completion_records,
)
from .config import NemotronDiarizationConfig
from .model import (
    NemotronDiarizationModule,
    load_nemotron_diarization_from_safetensors,
)
from .recipe import (
    NEMOTRON_ENCODE_OUTPUT_FLOATS,
    NEMOTRON_INPUT_VOCABULARY,
    NEMOTRON_MAX_ENCODE_SAMPLES,
    NEMOTRON_NUM_SPEAKERS,
    NEMOTRON_SAMPLE_RATE,
    NEMOTRON_STEP_SAMPLES,
    NEMOTRON_STREAM_RATE_HZ,
    RECIPE,
    STREAM_MAX_CONTEXT_STEPS,
    STREAM_PAGE_TOKENS,
    NemotronDiarizationParameters,
)
from .speaker_cache import compress_aosc_batch

declare_module_buffers(
    "hyperflare_audio_recipes.recipes.nemotron_diarization.model.NemotronMxfp8Linear",
    ("values", "scale_mma"),
)
declare_module_buffers(
    "hyperflare_audio_recipes.recipes.nemotron_diarization.model.NemotronDiarizationModule",
    ("dft_basis", "mel_fb", "rope_cos", "rope_sin"),
)

_MIN_ENCODE_BUCKET_SAMPLES = 65_280  # 4.08 s = 408 10-ms frames = 51 80-ms frames
_STREAM_VOCAB_SIZE = 260  # 0..255 active-speaker bitmask tokens + 256..259 special tokens
_STREAM_PAD_TOKEN_ID = 256
_STREAM_BOS_TOKEN_ID = 257
_STREAM_EOS_TOKEN_ID = 258
_STREAM_UNK_TOKEN_ID = 259
_STREAM_MAX_CHUNK_FRAMES = 16
_STREAM_MAX_RIGHT_FRAMES = 16
_STREAM_PENDING_CAP = _STREAM_MAX_CHUNK_FRAMES + _STREAM_MAX_RIGHT_FRAMES  # 32
_STREAM_FIFO_CAP = 264 + _STREAM_MAX_CHUNK_FRAMES  # 280
_STREAM_SPKCACHE_CAP = 264
_STREAM_SEQ_CAP = _STREAM_SPKCACHE_CAP + 264 + _STREAM_PENDING_CAP  # 560
_STREAM_CAND_CAP = _STREAM_SPKCACHE_CAP + 222  # 486
_STREAM_MAX_OUT_SAMPLES = _STREAM_MAX_CHUNK_FRAMES * 8  # 128 10-ms frames per emission


def _build_stub_tokenizer_json(*, stream_mode: bool) -> str:
    if not stream_mode:
        vocab = {"<unk>": 0}
        added = []
    else:
        vocab = {f"<s{i:03d}>": i for i in range(256)}
        vocab.update(
            {
                "<pad>": _STREAM_PAD_TOKEN_ID,
                "<s>": _STREAM_BOS_TOKEN_ID,
                "</s>": _STREAM_EOS_TOKEN_ID,
                "<unk>": _STREAM_UNK_TOKEN_ID,
            }
        )
        added = [
            {"id": _STREAM_PAD_TOKEN_ID, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": _STREAM_BOS_TOKEN_ID, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": _STREAM_EOS_TOKEN_ID, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": _STREAM_UNK_TOKEN_ID, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ]
    return json.dumps(
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": added,
            "normalizer": None,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": None,
            "decoder": None,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "<unk>",
            },
        }
    )


_STREAM_CHAT_TEMPLATE = "{%- for m in messages -%}{{- m.content if m.content is string else '' -}}{%- mark 0 -%}{%- endfor -%}{%- mark 0 -%}"


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU Nemotron 3 Diarization ENCODE or STREAM graph capture."""

    parameters: NemotronDiarizationParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    max_active: int = 8
    prefill_chunk: int = 64

    def __post_init__(self) -> None:
        if not 1 <= self.max_active <= 32:
            raise ValueError("Nemotron Diarization max_active must lie in [1, 32]")


def build_encode_bucket_catalog(max_active: int) -> list[tuple[int, int, int]]:
    """Build sorted `(batch_capacity, token_capacity, packed_token_capacity)` ENCODE buckets up to 30.40 s."""
    buckets: list[tuple[int, int, int]] = [
        (1, 65_280, 65_280),
        (1, 163_840, 163_840),
        (1, 327_680, 327_680),
        (1, NEMOTRON_MAX_ENCODE_SAMPLES, NEMOTRON_MAX_ENCODE_SAMPLES),
    ]
    if max_active >= 4:
        buckets.append((4, 163_840, 4 * 163_840))
    if max_active >= 8:
        buckets.append((8, 81_920, 8 * 81_920))
    buckets.sort(key=lambda item: (item[2], item[0], item[1]))
    return buckets


class _NemotronEncodeWrapper(torch.nn.Module):
    """Captured CUDA-graph forward for stateless `GraphOperation::ENCODE` `[B, 24320]` 10-ms posteriors."""

    def __init__(
        self,
        model: NemotronDiarizationModule,
        *,
        batch_capacity: int,
        token_capacity: int,
        packed_capacity: int,
        max_active: int,
        max_frames_10ms: int,
        token_ids: torch.Tensor,
        query_lengths: torch.Tensor,
        row_generations: torch.Tensor,
        live_rows: torch.Tensor,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        completion_records: torch.Tensor,
        output_buffer: torch.Tensor,
    ) -> None:
        super().__init__()
        self.model = model
        self.batch_capacity = batch_capacity
        self.token_capacity = token_capacity
        self.packed_capacity = packed_capacity
        self.max_active = max_active
        self.max_frames_10ms = max_frames_10ms
        self.token_ids = token_ids
        self.query_lengths = query_lengths
        self.row_generations = row_generations
        self.live_rows = live_rows
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.completion_records = completion_records
        self.output_buffer = output_buffer

    def forward(self) -> None:
        pcm_scaled, lengths = unpack_packed_u16_pcm_scaled(
            self.token_ids,
            self.query_lengths,
            self.live_rows,
            batch_capacity=self.batch_capacity,
            token_capacity=self.token_capacity,
            packed_capacity=self.packed_capacity,
        )
        waveform_f32 = pcm_scaled * (1.0 / 32768.0)
        stacked_emb, valid_mel, valid_80 = self.model.extract_stacked_embeddings(waveform_f32, lengths)
        probs_10ms = self.model.encode_and_predict_10ms(stacked_emb, valid_80)  # [B, T_10_bucket, 8]

        t_bucket = probs_10ms.shape[1]
        t_idx = torch.arange(t_bucket, device=probs_10ms.device, dtype=torch.int64).unsqueeze(0)
        strict_mask = (t_idx < valid_mel.unsqueeze(1)).unsqueeze(-1)
        probs_masked = torch.where(strict_mask, probs_10ms, torch.zeros_like(probs_10ms))

        if t_bucket < self.max_frames_10ms:
            pad_frames = self.max_frames_10ms - t_bucket
            probs_full = torch.nn.functional.pad(probs_masked, (0, 0, 0, pad_frames))
        else:
            probs_full = probs_masked[:, : self.max_frames_10ms, :]

        flat = probs_full.reshape(self.batch_capacity, self.max_frames_10ms * NEMOTRON_NUM_SPEAKERS)
        rows = torch.arange(self.batch_capacity, device=flat.device, dtype=torch.int64)
        active = (rows < self.live_rows[0].to(torch.int64)).unsqueeze(1)
        self.output_buffer.copy_(torch.where(active, flat, torch.zeros_like(flat)))

        write_encode_completion_records(
            self.completion_records,
            frame_index=self.frame_index,
            submission_sequence=submission_sequence_or_default(self.submission_sequence),
            row_generations=self.row_generations,
            query_lengths=self.query_lengths,
            live_rows=self.live_rows,
            batch_capacity=self.batch_capacity,
            max_active=self.max_active,
        )


def submission_sequence_or_default(seq: torch.Tensor) -> torch.Tensor:
    return seq


def _prepare_encode(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any,
    core_storage: Any,
) -> PreparedModel:
    params = config.parameters
    device = torch.device(f"cuda:{config.device}")
    max_active = config.max_active
    buckets = build_encode_bucket_catalog(max_active)
    max_packed = max(p_cap for _, _, p_cap in buckets)

    alloc = persistent_empty if core_storage is not None else None
    transient_ctx = core_storage.transient if core_storage is not None else nullcontext
    nm_cfg = NemotronDiarizationConfig()
    with transient_ctx():
        model = load_nemotron_diarization_from_safetensors(
            snapshot,
            nm_cfg,
            device=device,
            quantization=params.quantization,
            max_rope_frames=512,
            allocate=alloc,
        )
    rebuild_weights = declare_weights(
        {"nemotron": model},
        components=("nemotron",),
        layers=(),
    )
    release_unused()

    for t in (*model.parameters(), *model.buffers()):
        if t.dtype in (torch.float32, torch.int32, torch.int64, torch.bool):
            record_numeric_tensor(t)

    record_slots = 1 << (max_active - 1).bit_length()
    completion_records = torch.zeros((2, record_slots, 24), device=device, dtype=torch.int64)
    frame_index = torch.zeros(1, device=device, dtype=torch.int32)
    submission_sequence = torch.zeros(1, device=device, dtype=torch.int64)
    row_slot_ids = torch.zeros(max_active, device=device, dtype=torch.int32)
    row_generations = torch.zeros(max_active, device=device, dtype=torch.int64)
    live_rows = torch.ones(1, device=device, dtype=torch.int32)
    query_lengths = torch.full((max_active,), _MIN_ENCODE_BUCKET_SAMPLES, device=device, dtype=torch.int32)
    token_ids = torch.zeros(max_packed, device=device, dtype=torch.int32)
    positions = torch.zeros(max_packed, device=device, dtype=torch.int32)

    output_buffers: dict[str, torch.Tensor] = {}
    for b_cap, t_cap, p_cap in buckets:
        buf_name = f"posteriors_out_b{b_cap}_t{t_cap}_p{p_cap}"
        output_buffers[buf_name] = torch.zeros(
            (b_cap, NEMOTRON_ENCODE_OUTPUT_FLOATS),
            device=device,
            dtype=torch.float32,
        )

    for buf in (
        frame_index,
        submission_sequence,
        row_slot_ids,
        row_generations,
        live_rows,
        query_lengths,
        token_ids,
        positions,
        completion_records,
        *output_buffers.values(),
    ):
        record_numeric_tensor(buf)

    forwards: dict[str, torch.nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    graph_outputs: dict[str, list[dict[str, Any]]] = {}

    for idx, (b_cap, t_cap, p_cap) in enumerate(buckets):
        gname = f"encode_b{b_cap}_t{t_cap}_p{p_cap}"
        out_name = f"posteriors_out_b{b_cap}_t{t_cap}_p{p_cap}"
        forwards[gname] = _NemotronEncodeWrapper(
            model,
            batch_capacity=b_cap,
            token_capacity=t_cap,
            packed_capacity=p_cap,
            max_active=max_active,
            max_frames_10ms=nm_cfg.max_encode_frames_10ms,
            token_ids=token_ids,
            query_lengths=query_lengths,
            row_generations=row_generations,
            live_rows=live_rows,
            frame_index=frame_index,
            submission_sequence=submission_sequence,
            completion_records=completion_records,
            output_buffer=output_buffers[out_name],
        )
        signatures[gname] = GraphSignature(
            kind="encode",
            batch_capacity=b_cap,
            token_capacity=t_cap,
            packed_token_capacity=p_cap,
            inputs=(
                "row_slot_ids",
                "row_generations",
                "live_rows",
                "query_lengths",
                "token_ids",
                "positions",
            ),
            output_bindings=(OutputReadback(out_name, rank_zero_only=True),),
        )
        graph_outputs[gname] = [
            c.output_binding(out_name, p.EMBEDDING_F32, default_variant=(idx == 0)),
        ]

    with torch.no_grad():
        for wrapper in forwards.values():
            live_rows.fill_(1)
            query_lengths.fill_(_MIN_ENCODE_BUCKET_SAMPLES)
            wrapper()
    torch.cuda.synchronize(device)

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
        cache_root=getattr(config, "kernel_cache", None),
        retain_graphs=config.retain_graphs,
        warmup_storage=core_storage,
    )

    completion_records.zero_()
    token_ids.zero_()
    positions.zero_()
    for out_buf in output_buffers.values():
        out_buf.zero_()
    torch.cuda.synchronize(device)
    release_unused()

    buffers = {
        "frame_index": frame_index,
        "submission_sequence": submission_sequence,
        "row_slot_ids": row_slot_ids,
        "row_generations": row_generations,
        "live_rows": live_rows,
        "query_lengths": query_lengths,
        "token_ids": token_ids,
        "positions": positions,
        "completion_records": completion_records,
        **output_buffers,
    }

    graph_contracts = c.graph_contracts(
        signatures,
        {"encode": c.encode_inputs()},
        continuation=None,
        outputs=graph_outputs,
    )
    model_contract = c.model_contract(
        vocabulary=0,
        input_vocabulary=NEMOTRON_INPUT_VOCABULARY,
        page_tokens=0,
        graphs=graph_contracts,
        frontend=c.encode_frontend(
            single_prefix_tokens=[],
            single_suffix_tokens=[],
            allow_pretokenized=True,
        ),
    )

    assets = {"tokenizer": verified_text_asset(_build_stub_tokenizer_json(stream_mode=False))}
    served_names = [RECIPE.served_model_name, "nemotron-3-diarization"]
    if params.quantization == "mxfp8":
        served_names.append("nemotron-3-diarization-mxfp8")
    identity_seed = f"nemotron-3-diarization:encode:{params.quantization}:{max_active}".encode()
    server_config = encode_server_config(
        model_id="nvidia/Nemotron-3-Diarization",
        identity=hashlib.sha256(identity_seed).hexdigest(),
        model_contract=model_contract,
        max_sequence_tokens=NEMOTRON_MAX_ENCODE_SAMPLES,
        frontend={
            "prompt_encoder": p.PROMPT_RAW_TEXT,
            "eos_token_ids": [],
            "tokenizer": {},
        },
        assets=assets,
        max_active=max_active,
        served_names=tuple(served_names),
    )

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return PreparedModel(
        rebuild_weights=rebuild_weights,
        device=config.device,
        graphs=graphs_map,
        buffers=buffers,
        signatures=signatures,
        max_active=max_active,
        server_config=server_config,
        export_zero_ranges=storage_ranges(
            [completion_records, token_ids, positions, *output_buffers.values()]
        ),
        memory_report={
            "pages": 0,
            "free_device_bytes": int(free_bytes),
            "total_device_bytes": int(total_bytes),
        },
        session=session,
        resources=(
            model,
            completion_records,
            frame_index,
            submission_sequence,
            row_slot_ids,
            row_generations,
            live_rows,
            query_lengths,
            token_ids,
            positions,
            *output_buffers.values(),
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
        ),
    )


def _prepare_stream(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any,
    core_storage: Any,
) -> PreparedModel:
    if not hasattr(c, "step_audio_capacity"):
        raise RuntimeError(
            "Nemotron Diarization --mode stream requires Helios full-duplex step_audio_capacity support"
        )
    params = config.parameters
    device = torch.device(f"cuda:{config.device}")
    max_active = config.max_active
    prefill_chunk = config.prefill_chunk
    max_ctx = STREAM_MAX_CONTEXT_STEPS
    pages = max_ctx // STREAM_PAGE_TOKENS
    vocab = _STREAM_VOCAB_SIZE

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

    alloc = persistent_empty if core_storage is not None else None
    transient_ctx = core_storage.transient if core_storage is not None else nullcontext
    nm_cfg = NemotronDiarizationConfig()
    with transient_ctx():
        model = load_nemotron_diarization_from_safetensors(
            snapshot,
            nm_cfg,
            device=device,
            quantization=params.quantization,
            max_rope_frames=1024,
            allocate=alloc,
        )
    rebuild_weights = declare_weights(
        {"nemotron": model},
        components=("nemotron",),
        layers=(),
    )
    release_unused()

    for t in (*model.parameters(), *model.buffers()):
        if t.dtype in (torch.float32, torch.int32, torch.int64, torch.bool):
            record_numeric_tensor(t)

    record_slots = 1 << (max_active - 1).bit_length()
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
    token_ids = torch.zeros(prefill_chunk * max_active, device=device, dtype=torch.int32)
    page_tables = torch.zeros((max_active, pages), device=device, dtype=torch.int32)
    request_pending_token = req_state.pending_token

    step_audio_pcm = torch.zeros((max_active, 1, NEMOTRON_STEP_SAMPLES), device=device, dtype=torch.float32)
    step_audio_lengths = torch.zeros((max_active,), device=device, dtype=torch.int32)
    chunk_frames_param = torch.full((max_active,), 9.0, device=device, dtype=torch.float32)
    right_context_frames_param = torch.full((max_active,), 4.0, device=device, dtype=torch.float32)

    # Planar `[B, C=8 speakers, S=128 (up to 16 * 8 10-ms frames)]` float32 output readback buffers.
    audio_pcm = torch.zeros(
        (max_active, NEMOTRON_NUM_SPEAKERS, _STREAM_MAX_OUT_SAMPLES),
        device=device,
        dtype=torch.float32,
    )
    audio_pcm_prefill = torch.zeros(
        (1, NEMOTRON_NUM_SPEAKERS, _STREAM_MAX_OUT_SAMPLES),
        device=device,
        dtype=torch.float32,
    )
    logits_buf = torch.zeros((max_active, vocab), device=device, dtype=torch.float32)

    # Persistent per-slot AOSC + FIFO + pending lookahead + STFT overlap state.
    spkcache_emb = torch.zeros((record_slots, _STREAM_SPKCACHE_CAP, nm_cfg.hidden_size), device=device, dtype=torch.bfloat16)
    spkcache_preds = torch.zeros((record_slots, _STREAM_SPKCACHE_CAP, NEMOTRON_NUM_SPEAKERS), device=device, dtype=torch.float32)
    spkcache_len = torch.zeros((record_slots,), device=device, dtype=torch.int64)
    fifo_emb = torch.zeros((record_slots, _STREAM_FIFO_CAP, nm_cfg.hidden_size), device=device, dtype=torch.bfloat16)
    fifo_preds = torch.zeros((record_slots, _STREAM_FIFO_CAP, NEMOTRON_NUM_SPEAKERS), device=device, dtype=torch.float32)
    fifo_len = torch.zeros((record_slots,), device=device, dtype=torch.int64)
    pending_emb = torch.zeros((record_slots, _STREAM_PENDING_CAP, nm_cfg.hidden_size), device=device, dtype=torch.bfloat16)
    pending_len = torch.zeros((record_slots,), device=device, dtype=torch.int64)
    stft_prev_emph = torch.zeros((record_slots, nm_cfg.n_fft // 2), device=device, dtype=torch.float32)
    preemph_prev = torch.zeros((record_slots, 1), device=device, dtype=torch.float32)
    has_started = torch.zeros((record_slots,), device=device, dtype=torch.bool)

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
    record_numeric_tensor(prepared_admission.errors)

    for buf in (
        frame_index,
        submission_sequence,
        row_slot_ids,
        row_generations,
        live_rows,
        query_lengths,
        sample_enabled,
        token_ids,
        page_tables,
        step_audio_pcm,
        step_audio_lengths,
        chunk_frames_param,
        right_context_frames_param,
        audio_pcm,
        audio_pcm_prefill,
        logits_buf,
        spkcache_preds,
        spkcache_len,
        fifo_preds,
        fifo_len,
        pending_len,
        stft_prev_emph,
        preemph_prev,
        has_started,
        *completion.buffers().values(),
    ):
        record_numeric_tensor(buf)

    row_arange = torch.arange(max_active, device=device, dtype=torch.int64)
    slot_arange = torch.arange(record_slots, device=device, dtype=torch.int64)
    seq_arange = torch.arange(_STREAM_SEQ_CAP, device=device, dtype=torch.int64).unsqueeze(0)
    pend_arange = torch.arange(_STREAM_PENDING_CAP, device=device, dtype=torch.int64).unsqueeze(0)
    fifo_arange = torch.arange(_STREAM_FIFO_CAP, device=device, dtype=torch.int64).unsqueeze(0)
    cand_arange = torch.arange(_STREAM_CAND_CAP, device=device, dtype=torch.int64).unsqueeze(0)
    out_arange = torch.arange(_STREAM_MAX_OUT_SAMPLES, device=device, dtype=torch.int64).unsqueeze(0)
    step_samp_arange = torch.arange(NEMOTRON_STEP_SAMPLES, device=device, dtype=torch.int64).view(1, -1)
    spk_weights = (2 ** torch.arange(NEMOTRON_NUM_SPEAKERS, device=device, dtype=torch.int64)).view(1, -1)
    tok_arange = torch.arange(vocab, device=device, dtype=torch.int64).unsqueeze(0)
    for helper_t in (
        row_arange,
        slot_arange,
        seq_arange,
        pend_arange,
        fifo_arange,
        cand_arange,
        out_arange,
        step_samp_arange,
        spk_weights,
        tok_arange,
    ):
        record_numeric_tensor(helper_t)

    def _active_rows() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        slots = row_slot_ids.to(torch.int64).clamp(0, record_slots - 1)
        in_live = row_arange < live_rows[0].to(torch.int64)
        st = req_state.status.index_select(0, slots)
        gen = req_state.generation.index_select(0, slots)
        active = in_live & (st == 1) & (gen == row_generations)
        # Map distinct active `(row -> slot)` pairs onto `[record_slots]` without duplicate
        # scatter indices when inactive rows (`row >= live_rows`) hold `row_slot_ids == 0`.
        match_bs = active.unsqueeze(1) & (slots.unsqueeze(1) == slot_arange.unsqueeze(0))
        slot_active = match_bs.any(dim=0)
        slot_row_idx = match_bs.to(torch.int64).argmax(dim=0)
        return slots, active, slot_active, slot_row_idx

    def _update_slots(
        dest: torch.Tensor,
        row_values: torch.Tensor,
        slot_active: torch.Tensor,
        slot_row_idx: torch.Tensor,
    ) -> None:
        gathered = row_values.index_select(0, slot_row_idx)
        mask = slot_active.view(record_slots, *([1] * (dest.ndim - 1)))
        dest.copy_(torch.where(mask, gathered, dest))

    def _clear_output_samples() -> None:
        f_idx = (frame_index & 1).long()
        cur_frame = completion.records.index_select(0, f_idx)[0]
        cur_frame[:, 7] = 0
        completion.records.index_copy_(0, f_idx, cur_frame.unsqueeze(0))

    def run_init() -> None:
        prepared_admission.validate()
        cnt = admit_bufs.admission_count[0].to(torch.int64).clamp(0, record_slots)
        adm_idx = torch.arange(record_slots, device=device, dtype=torch.int64) < cnt
        adm_slots = admit_bufs.admission_slots[:record_slots].to(torch.int64)
        valid_adm = adm_idx & (adm_slots >= 0) & (adm_slots < record_slots) & (prepared_admission.errors[:record_slots] == 0)
        safe_slots = adm_slots.clamp(0, record_slots - 1)
        reset_mask = torch.zeros((record_slots,), device=device, dtype=torch.bool)
        reset_mask.scatter_(0, safe_slots, valid_adm)

        m3 = reset_mask.view(record_slots, 1, 1)
        m2 = reset_mask.view(record_slots, 1)
        spkcache_emb.masked_fill_(m3, 0)
        spkcache_preds.masked_fill_(m3, 0)
        spkcache_len.masked_fill_(reset_mask, 0)
        fifo_emb.masked_fill_(m3, 0)
        fifo_preds.masked_fill_(m3, 0)
        fifo_len.masked_fill_(reset_mask, 0)
        pending_emb.masked_fill_(m3, 0)
        pending_len.masked_fill_(reset_mask, 0)
        stft_prev_emph.masked_fill_(m2, 0)
        preemph_prev.masked_fill_(m2, 0)
        has_started.masked_fill_(reset_mask, False)
        req_state.consumed_tokens.masked_fill_(reset_mask, 0)
        prepared_admission.apply()

    def run_snapshot() -> None:
        prepared_snapshot()

    def run_prefill() -> None:
        slots, _active, slot_active, slot_row_idx = _active_rows()
        audio_pcm_prefill.zero_()
        logits_buf.fill_(-1e9)
        logits_buf[:, 0] = 0.0
        prev_consumed = req_state.consumed_tokens.index_select(0, slots)
        _update_slots(
            req_state.consumed_tokens,
            prev_consumed + query_lengths.to(torch.int64),
            slot_active,
            slot_row_idx,
        )
        prepared_sampling()
        _clear_output_samples()

    def _run_stream_step() -> None:
        slots, active, slot_active, slot_row_idx = _active_rows()
        _update_slots(
            request_pending_token,
            torch.full((max_active,), -1, device=device, dtype=request_pending_token.dtype),
            slot_active,
            slot_row_idx,
        )

        # 1. Unpack `1,280`-sample 16 kHz PCM step and run incremental pre-emphasis + 1,632-sample centered STFT.
        n_step = step_audio_lengths.to(torch.int64).clamp(0, NEMOTRON_STEP_SAMPLES)
        has_pcm = active & (n_step > 0)
        raw_pcm = torch.where(
            step_samp_arange < n_step.unsqueeze(1),
            step_audio_pcm[:, 0, :],
            torch.zeros_like(step_audio_pcm[:, 0, :]),
        )
        started_b = has_started.index_select(0, slots)
        prev_x = preemph_prev.index_select(0, slots)
        first_emph = torch.where(started_b.unsqueeze(1), raw_pcm[:, :1] - nm_cfg.preemphasis * prev_x, raw_pcm[:, :1])
        emph_1280 = torch.cat([first_emph, raw_pcm[:, 1:] - nm_cfg.preemphasis * raw_pcm[:, :-1]], dim=1)
        prev_stft = stft_prev_emph.index_select(0, slots)
        pad_right = emph_1280[:, -96:]  # Causal right reflection/edge continuation within current 80-ms frame
        window_1632 = torch.cat([prev_stft, emph_1280, pad_right], dim=1)
        step_emb = model.extract_single_80ms_step(window_1632)  # [B, 1, 512] BF16

        # Update STFT overlap state for rows receiving audio.
        new_prev_stft = torch.where(has_pcm.unsqueeze(1), emph_1280[:, -256:], prev_stft)
        new_prev_x = torch.where(has_pcm.unsqueeze(1), raw_pcm[:, -1:], prev_x)
        new_started = started_b | has_pcm
        _update_slots(stft_prev_emph, new_prev_stft, slot_active, slot_row_idx)
        _update_slots(preemph_prev, new_prev_x, slot_active, slot_row_idx)
        _update_slots(has_started, new_started, slot_active, slot_row_idx)

        # 2. Append `step_emb` into per-slot `pending_emb` if `has_pcm`.
        cur_pend = pending_emb.index_select(0, slots)
        cur_plen = pending_len.index_select(0, slots)
        write_pos = cur_plen.clamp(0, _STREAM_PENDING_CAP - 1)
        write_mask = has_pcm.unsqueeze(1) & (pend_arange == write_pos.unsqueeze(1))
        upd_pend = torch.where(write_mask.unsqueeze(-1), step_emb.expand(-1, _STREAM_PENDING_CAP, -1), cur_pend)
        upd_plen = torch.where(has_pcm, (cur_plen + 1).clamp(max=_STREAM_PENDING_CAP), cur_plen)

        chunk_m = chunk_frames_param.round().to(torch.int64).clamp(1, _STREAM_MAX_CHUNK_FRAMES)
        right_r = right_context_frames_param.round().to(torch.int64).clamp(0, _STREAM_MAX_RIGHT_FRAMES)
        ready = has_pcm & (upd_plen >= (chunk_m + right_r))

        # 3. Assemble contiguous `[spkcache (:sc_len) | fifo (:fi_len) | pending (:upd_plen)]` sequence `[B, 560, 512]`.
        cur_sc = spkcache_emb.index_select(0, slots)
        cur_sc_preds = spkcache_preds.index_select(0, slots)
        sc_len = spkcache_len.index_select(0, slots)
        cur_fi = fifo_emb.index_select(0, slots)
        cur_fi_preds = fifo_preds.index_select(0, slots)
        fi_len = fifo_len.index_select(0, slots)

        total_len = (sc_len + fi_len + upd_plen).clamp(max=_STREAM_SEQ_CAP)
        in_sc = seq_arange < sc_len.unsqueeze(1)
        in_fi = (~in_sc) & (seq_arange < (sc_len + fi_len).unsqueeze(1))
        in_pe = (~in_sc) & (~in_fi) & (seq_arange < total_len.unsqueeze(1))

        sc_gather = torch.gather(
            cur_sc,
            1,
            seq_arange.clamp(0, _STREAM_SPKCACHE_CAP - 1).unsqueeze(-1).expand(-1, -1, nm_cfg.hidden_size),
        )
        fi_gather = torch.gather(
            cur_fi,
            1,
            (seq_arange - sc_len.unsqueeze(1)).clamp(0, _STREAM_FIFO_CAP - 1).unsqueeze(-1).expand(-1, -1, nm_cfg.hidden_size),
        )
        pe_gather = torch.gather(
            upd_pend,
            1,
            (seq_arange - (sc_len + fi_len).unsqueeze(1)).clamp(0, _STREAM_PENDING_CAP - 1).unsqueeze(-1).expand(-1, -1, nm_cfg.hidden_size),
        )
        seq_560 = torch.where(
            in_sc.unsqueeze(-1),
            sc_gather,
            torch.where(in_fi.unsqueeze(-1), fi_gather, torch.where(in_pe.unsqueeze(-1), pe_gather, torch.zeros_like(sc_gather))),
        )
        probs_all = model.encode_and_predict_10ms(seq_560, torch.where(ready, total_len, torch.ones_like(total_len)))

        # 4. Slice finalized `chunk_m * 8` 10-ms posteriors starting at `8 * (sc_len + fi_len)`.
        start_10 = (sc_len + fi_len) * 8
        out_idx_10 = (start_10.unsqueeze(1) + out_arange).clamp(0, probs_all.shape[1] - 1)
        chunk_probs = torch.gather(
            probs_all,
            1,
            out_idx_10.unsqueeze(-1).expand(-1, -1, NEMOTRON_NUM_SPEAKERS),
        )  # [B, 128, 8]
        valid_out = ready.unsqueeze(1) & (out_arange < (chunk_m * 8).unsqueeze(1))
        chunk_probs_masked = torch.where(valid_out.unsqueeze(-1), chunk_probs, torch.zeros_like(chunk_probs))
        audio_pcm.copy_(chunk_probs_masked.transpose(1, 2).contiguous())

        # 5. Advance `pending -> fifo` and compress `fifo -> spkcache` via AOSC when `fifo_len > 264`.
        chunk_80_preds = chunk_probs_masked.reshape(max_active, _STREAM_MAX_CHUNK_FRAMES, 8, NEMOTRON_NUM_SPEAKERS).mean(dim=2)
        fi_write_idx = (fifo_arange - fi_len.unsqueeze(1)).clamp(0, _STREAM_MAX_CHUNK_FRAMES - 1)
        fi_append_mask = ready.unsqueeze(1) & (fifo_arange >= fi_len.unsqueeze(1)) & (fifo_arange < (fi_len + chunk_m).unsqueeze(1))
        appended_emb = torch.gather(
            upd_pend[:, :_STREAM_MAX_CHUNK_FRAMES, :],
            1,
            fi_write_idx.unsqueeze(-1).expand(-1, -1, nm_cfg.hidden_size),
        )
        appended_preds = torch.gather(
            chunk_80_preds,
            1,
            fi_write_idx.unsqueeze(-1).expand(-1, -1, NEMOTRON_NUM_SPEAKERS),
        )
        next_fi = torch.where(fi_append_mask.unsqueeze(-1), appended_emb, cur_fi)
        next_fi_preds = torch.where(fi_append_mask.unsqueeze(-1), appended_preds, cur_fi_preds)
        next_fi_len = torch.where(ready, (fi_len + chunk_m).clamp(max=_STREAM_FIFO_CAP), fi_len)

        shift_pend_idx = (pend_arange + chunk_m.unsqueeze(1)).clamp(0, _STREAM_PENDING_CAP - 1)
        shifted_pend = torch.gather(
            upd_pend,
            1,
            shift_pend_idx.unsqueeze(-1).expand(-1, -1, nm_cfg.hidden_size),
        )
        next_plen = torch.where(ready, (upd_plen - chunk_m).clamp(min=0), upd_plen)
        shifted_pend = torch.where((pend_arange < next_plen.unsqueeze(1)).unsqueeze(-1), shifted_pend, torch.zeros_like(shifted_pend))

        need_compress = ready & (next_fi_len > 264)
        pop_n = torch.where(need_compress, torch.minimum(next_fi_len, torch.full_like(next_fi_len, nm_cfg.update_period_streaming)), torch.zeros_like(next_fi_len))
        cand_in_sc = cand_arange < sc_len.unsqueeze(1)
        cand_in_fi = (~cand_in_sc) & (cand_arange < (sc_len + pop_n).unsqueeze(1))
        c_sc_emb = torch.gather(cur_sc, 1, cand_arange.clamp(0, _STREAM_SPKCACHE_CAP - 1).unsqueeze(-1).expand(-1, -1, nm_cfg.hidden_size))
        c_sc_pr = torch.gather(cur_sc_preds, 1, cand_arange.clamp(0, _STREAM_SPKCACHE_CAP - 1).unsqueeze(-1).expand(-1, -1, NEMOTRON_NUM_SPEAKERS))
        c_fi_idx = (cand_arange - sc_len.unsqueeze(1)).clamp(0, _STREAM_FIFO_CAP - 1)
        c_fi_emb = torch.gather(next_fi, 1, c_fi_idx.unsqueeze(-1).expand(-1, -1, nm_cfg.hidden_size))
        c_fi_pr = torch.gather(next_fi_preds, 1, c_fi_idx.unsqueeze(-1).expand(-1, -1, NEMOTRON_NUM_SPEAKERS))
        cand_emb = torch.where(cand_in_sc.unsqueeze(-1), c_sc_emb, torch.where(cand_in_fi.unsqueeze(-1), c_fi_emb, torch.zeros_like(c_sc_emb)))
        cand_preds = torch.where(cand_in_sc.unsqueeze(-1), c_sc_pr, torch.where(cand_in_fi.unsqueeze(-1), c_fi_pr, torch.zeros_like(c_sc_pr)))
        comp_sc_emb, comp_sc_preds = compress_aosc_batch(
            cand_emb,
            cand_preds,
            sc_len + pop_n,
            model.silence_embeds,
            cache_size=_STREAM_SPKCACHE_CAP,
            speakers=NEMOTRON_NUM_SPEAKERS,
        )
        comp_sc_len = (sc_len + pop_n + 1).clamp(max=_STREAM_SPKCACHE_CAP)

        fi_shift_idx = (fifo_arange + pop_n.unsqueeze(1)).clamp(0, _STREAM_FIFO_CAP - 1)
        comp_fi_emb = torch.gather(next_fi, 1, fi_shift_idx.unsqueeze(-1).expand(-1, -1, nm_cfg.hidden_size))
        comp_fi_preds = torch.gather(next_fi_preds, 1, fi_shift_idx.unsqueeze(-1).expand(-1, -1, NEMOTRON_NUM_SPEAKERS))
        comp_fi_len = (next_fi_len - pop_n).clamp(min=0)
        comp_fi_mask = (fifo_arange < comp_fi_len.unsqueeze(1)).unsqueeze(-1)
        comp_fi_emb = torch.where(comp_fi_mask, comp_fi_emb, torch.zeros_like(comp_fi_emb))
        comp_fi_preds = torch.where(comp_fi_mask, comp_fi_preds, torch.zeros_like(comp_fi_preds))

        final_sc_emb = torch.where(need_compress.view(-1, 1, 1), comp_sc_emb, cur_sc)
        final_sc_preds = torch.where(need_compress.view(-1, 1, 1), comp_sc_preds, cur_sc_preds)
        final_sc_len = torch.where(need_compress, comp_sc_len, sc_len)
        final_fi_emb = torch.where(need_compress.view(-1, 1, 1), comp_fi_emb, next_fi)
        final_fi_preds = torch.where(need_compress.view(-1, 1, 1), comp_fi_preds, next_fi_preds)
        final_fi_len = torch.where(need_compress, comp_fi_len, next_fi_len)

        _update_slots(spkcache_emb, final_sc_emb, slot_active, slot_row_idx)
        _update_slots(spkcache_preds, final_sc_preds, slot_active, slot_row_idx)
        _update_slots(spkcache_len, final_sc_len, slot_active, slot_row_idx)
        _update_slots(fifo_emb, final_fi_emb, slot_active, slot_row_idx)
        _update_slots(fifo_preds, final_fi_preds, slot_active, slot_row_idx)
        _update_slots(fifo_len, final_fi_len, slot_active, slot_row_idx)
        _update_slots(pending_emb, shifted_pend, slot_active, slot_row_idx)
        _update_slots(pending_len, next_plen, slot_active, slot_row_idx)

        # 6. Emit deterministic 8-bit active-speaker bitmask token (`0..255`) and set `output_samples`.
        mean_spk = chunk_probs_masked.sum(dim=1) / (chunk_m * 8).to(torch.float32).unsqueeze(1)
        bitmask = torch.where(
            ready,
            ((mean_spk > 0.5).to(torch.int64) * spk_weights).sum(dim=1).clamp(0, 255),
            torch.zeros((max_active,), device=device, dtype=torch.int64),
        )
        logits_buf.copy_(torch.where(tok_arange == bitmask.unsqueeze(1), torch.zeros_like(logits_buf), torch.full_like(logits_buf, -1e9)))

        prev_consumed = req_state.consumed_tokens.index_select(0, slots)
        _update_slots(req_state.consumed_tokens, prev_consumed + 1, slot_active, slot_row_idx)
        prepared_sampling()

        f_idx = (frame_index & 1).long()
        cur_frame = completion.records.index_select(0, f_idx)[0]
        row_out_samples = torch.where(ready, chunk_m * 8, torch.zeros_like(chunk_m))
        slot_out_samples = torch.where(
            slot_active & (cur_frame[:, 5] != 2),
            row_out_samples.index_select(0, slot_row_idx),
            torch.zeros((record_slots,), device=device, dtype=torch.int64),
        )
        cur_frame = torch.cat(
            [cur_frame[:, :7], slot_out_samples.unsqueeze(1), cur_frame[:, 8:]],
            dim=1,
        )
        completion.records.index_copy_(0, f_idx, cur_frame.unsqueeze(0))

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
        "page_tables": page_tables,
        "state_pool": state_pool,
        "kv_pages": kv_pages,
        "request_pending_token": request_pending_token,
        "audio_pcm": audio_pcm,
        "audio_pcm_prefill": audio_pcm_prefill,
        "step_audio_pcm": step_audio_pcm,
        "step_audio_lengths": step_audio_lengths,
        "chunk_frames_param": chunk_frames_param,
        "right_context_frames_param": right_context_frames_param,
    }

    init_inputs = ("row_slot_ids", "row_generations", "live_rows", *admit_map.keys())
    prefill_inputs = (
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "sample_enabled",
        "token_ids",
        "page_tables",
        "chunk_frames_param",
        "right_context_frames_param",
    )
    resume_inputs = (
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "step_audio_pcm",
        "step_audio_lengths",
        "chunk_frames_param",
        "right_context_frames_param",
    )
    decode_inputs = (
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "sample_enabled",
        "page_tables",
        "step_audio_pcm",
        "step_audio_lengths",
        "chunk_frames_param",
        "right_context_frames_param",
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
            inputs=resume_inputs,
            output_bindings=audio_rb,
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
    forwards = {
        "init": run_init,
        "restore": run_init,
        "snapshot": run_snapshot,
        "resume": _run_stream_step,
        prefill_name: run_prefill,
        "decode_1": _run_stream_step,
    }

    class _PreparationSession:
        @staticmethod
        def capture():
            return nullcontext()

        def close(self) -> None:
            pass

    # Warm `b12x` MXFP8 GEMM plan scratch outside `warmup_storage.transient()` prior to capture.
    if params.quantization == "mxfp8":
        with torch.no_grad():
            _run_stream_step()
        torch.cuda.synchronize(device)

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
        cache_root=getattr(config, "kernel_cache", None),
        retain_graphs=config.retain_graphs,
        warmup_storage=core_storage,
    )

    def _reset_all_stream_state() -> None:
        req_state.generation.zero_()
        req_state.consumed_tokens.zero_()
        req_state.generated_tokens.zero_()
        req_state.pending_token.fill_(-1)
        req_state.status.zero_()
        req_state.error_code.zero_()
        spkcache_emb.zero_()
        spkcache_preds.zero_()
        spkcache_len.zero_()
        fifo_emb.zero_()
        fifo_preds.zero_()
        fifo_len.zero_()
        pending_emb.zero_()
        pending_len.zero_()
        stft_prev_emph.zero_()
        preemph_prev.zero_()
        has_started.zero_()
        audio_pcm.zero_()
        audio_pcm_prefill.zero_()
        step_audio_pcm.zero_()
        step_audio_lengths.zero_()
        logits_buf.zero_()

    _reset_all_stream_state()
    torch.cuda.synchronize(device)
    release_unused()

    core_param_bindings = {
        "chunk_frames_param": c.binding(
            "chunk_frames_param",
            p.CORE_PARAMETER,
            p.SUBMISSION_ROW,
            parameter="chunk_frames",
        ),
        "right_context_frames_param": c.binding(
            "right_context_frames_param",
            p.CORE_PARAMETER,
            p.SUBMISSION_ROW,
            parameter="right_context_frames",
        ),
    }
    inputs_map = {
        kind: {
            **c.text_inputs(kind, step_audio=(kind in ("decode", "resume"))),
            **(core_param_bindings if kind in ("prefill", "decode", "resume") else {}),
        }
        for kind in ("init", "restore", "snapshot", "resume", "prefill", "decode")
    }
    continuation = c.state_view("state_pool", 64 * 8)
    pending = c.state_view("request_pending_token", 8)
    out_prefill = [
        *c.text_outputs("prefill", logprobs=True),
        c.output_binding("audio_pcm_prefill", p.AUDIO_PCM_F32, rate_hz=NEMOTRON_STREAM_RATE_HZ, default_variant=False),
    ]
    out_resume = [
        *c.text_outputs("resume", logprobs=True),
        c.output_binding("audio_pcm", p.AUDIO_PCM_F32, rate_hz=NEMOTRON_STREAM_RATE_HZ, default_variant=False),
    ]
    out_decode = [
        *c.text_outputs("decode", logprobs=True),
        c.output_binding("audio_pcm", p.AUDIO_PCM_F32, rate_hz=NEMOTRON_STREAM_RATE_HZ, default_variant=True),
    ]
    graphs = c.graph_contracts(
        signatures,
        inputs_map,
        continuation=continuation,
        pending=pending,
        outputs={prefill_name: out_prefill, "resume": out_resume, "decode_1": out_decode},
    )
    regions = [
        {"kind": p.CONTINUATION_STATE, "storage": continuation, "tokens_per_record": 1, "window_tokens": 0},
        c.history_region(buffers, "kv_pages", kv_pages, p.PAGED_KEY_VALUE),
    ]
    model_contract = c.model_contract(
        vocabulary=vocab,
        input_vocabulary=vocab,
        page_tokens=STREAM_PAGE_TOKENS,
        page_tables=[{"buffer": "page_tables", "page_offset": 0}],
        regions=regions,
        graphs=graphs,
        step_audio_input=c.step_audio_capacity(
            sample_rate=NEMOTRON_SAMPLE_RATE,
            channels=1,
            samples_per_step=NEMOTRON_STEP_SAMPLES,
        ),
        core_parameters=[
            c.core_parameter("chunk_frames", 9.0, minimum=1.0, maximum=float(_STREAM_MAX_CHUNK_FRAMES)),
            c.core_parameter("right_context_frames", 4.0, minimum=0.0, maximum=float(_STREAM_MAX_RIGHT_FRAMES)),
        ],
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
        },
    )

    frontend = {
        "prompt_encoder": p.PROMPT_JINJA,
        "tokenizer": tokenizer_settings(
            {
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
                "pad_token": "<pad>",
            },
            encode_only=False,
        ),
        "eos_token_ids": [_STREAM_EOS_TOKEN_ID],
    }
    assets = {
        "tokenizer": verified_text_asset(_build_stub_tokenizer_json(stream_mode=True)),
        "chat_template": verified_text_asset(_STREAM_CHAT_TEMPLATE),
    }
    served_names = [RECIPE.served_model_name, "nemotron-3-diarization", "nemotron-3-diarization-stream"]
    if params.quantization == "mxfp8":
        served_names.append("nemotron-3-diarization-stream-mxfp8")
    identity_seed = f"nemotron-3-diarization:stream:{params.quantization}:{max_active}".encode()
    server_config = {
        "model_id": "nvidia/Nemotron-3-Diarization",
        "served_names": served_names,
        "identity": hashlib.sha256(identity_seed).hexdigest(),
        "model_contract": model_contract,
        "max_sequence_tokens": max_ctx,
        "prefill_chunk_size": prefill_chunk,
        "pages": pages,
        "state_rows": record_slots,
        "snapshots": 0,
        "page_tokens": STREAM_PAGE_TOKENS,
        "frontend": frontend,
        "assets": assets,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
    }

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    zero_tensors = [
        spkcache_emb,
        spkcache_preds,
        spkcache_len,
        fifo_emb,
        fifo_preds,
        fifo_len,
        pending_emb,
        pending_len,
        stft_prev_emph,
        preemph_prev,
        has_started,
        audio_pcm,
        audio_pcm_prefill,
        step_audio_pcm,
        step_audio_lengths,
        logits_buf,
        token_ids,
    ]
    return PreparedModel(
        rebuild_weights=rebuild_weights,
        device=config.device,
        graphs=graphs_map,
        buffers=buffers,
        signatures=signatures,
        max_active=max_active,
        server_config=server_config,
        export_zero_ranges=(
            *storage_ranges(zero_tensors),
            *completion.zero_ranges(),
        ),
        memory_report={
            "pages": pages,
            "free_device_bytes": int(free_bytes),
            "total_device_bytes": int(total_bytes),
        },
        session=session,
        resources=(
            model,
            completion,
            req_state,
            admit_bufs,
            prepared_admission,
            prepared_sampling,
            prepared_snapshot,
            frame_index,
            submission_sequence,
            row_slot_ids,
            row_generations,
            live_rows,
            query_lengths,
            sample_enabled,
            token_ids,
            page_tables,
            state_pool,
            kv_pages,
            step_audio_pcm,
            step_audio_lengths,
            chunk_frames_param,
            right_context_frames_param,
            audio_pcm,
            audio_pcm_prefill,
            logits_buf,
            spkcache_emb,
            spkcache_preds,
            spkcache_len,
            fifo_emb,
            fifo_preds,
            fifo_len,
            pending_emb,
            pending_len,
            stft_prev_emph,
            preemph_prev,
            has_started,
            row_arange,
            slot_arange,
            seq_arange,
            pend_arange,
            fifo_arange,
            cand_arange,
            out_arange,
            step_samp_arange,
            spk_weights,
            tok_arange,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
        ),
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig | None = None,
    *,
    progress: Any = None,
    core_storage: Any = None,
) -> PreparedModel:
    """Prepare stateless ENCODE (`flare v0.8.1`) or stateful /v1/realtime STREAM (`Helios #1658`) cores."""
    config = config or PreparationConfig()
    torch.cuda.set_device(torch.device(f"cuda:{config.device}"))
    if config.parameters.mode == "stream":
        return _prepare_stream(snapshot, config, progress=progress, core_storage=core_storage)
    return _prepare_encode(snapshot, config, progress=progress, core_storage=core_storage)
