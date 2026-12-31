# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for stateless zero-KV WeSpeaker ResNet34-LM ENCODE cores."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.encode import encode_server_config
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import verified_text_asset
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import (
    declare_module_buffers,
    declare_weights,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import WeSpeakerResNet34Config
from .model import (
    WeSpeakerResNet34Module,
    load_wespeaker_from_checkpoint,
)
from .recipe import (
    DEFAULT_MAX_SAMPLES,
    MIN_BUCKET_SAMPLES,
    RECIPE,
    WESPEAKER_EMBEDDING_DIM,
    WESPEAKER_INPUT_VOCABULARY,
    WeSpeakerParameters,
)

declare_module_buffers(
    "hyperflare_audio_recipes.recipes.wespeaker_resnet34.model.WeSpeakerMxfp8Linear",
    ("values", "scale_mma"),
)
declare_module_buffers(
    "hyperflare_audio_recipes.recipes.wespeaker_resnet34.model.WeSpeakerResNet34Module",
    ("dft_basis", "mel_fb"),
)

_STUB_TOKENIZER_JSON = json.dumps(
    {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": {"<unk>": 0},
            "unk_token": "<unk>",
        },
    }
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU WeSpeaker ResNet34-LM ENCODE graph capture."""

    parameters: WeSpeakerParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    max_active: int = 16

    def __post_init__(self) -> None:
        if not 1 <= self.max_active <= 64:
            raise ValueError("WeSpeaker max_active must lie in [1, 64]")


def build_bucket_catalog(max_samples: int, max_active: int) -> list[tuple[int, int, int]]:
    """Build sorted `(batch_capacity, token_capacity, packed_token_capacity)` ENCODE buckets."""
    base_single = [16_384, 32_768, 52_224, 81_920, 163_840, 256_000]
    singles = sorted({t for t in base_single if MIN_BUCKET_SAMPLES <= t <= max_samples} | {max_samples})
    buckets: list[tuple[int, int, int]] = [(1, t, t) for t in singles]
    for batch_cap, tok_cap in ((4, 81_920), (8, 52_224), (16, 32_768)):
        eff_t = min(tok_cap, max_samples)
        if batch_cap <= max_active and eff_t >= MIN_BUCKET_SAMPLES:
            buckets.append((batch_cap, eff_t, batch_cap * eff_t))
    buckets.sort(key=lambda item: (item[2], item[0], item[1]))
    return buckets


def write_encode_completion_records(
    completion_records: torch.Tensor,
    *,
    frame_index: torch.Tensor,
    submission_sequence: torch.Tensor,
    row_generations: torch.Tensor,
    query_lengths: torch.Tensor,
    live_rows: torch.Tensor,
    batch_capacity: int,
    max_active: int,
) -> None:
    """Populate `completion_records[frame_index]` for active and inactive ENCODE lanes without host sync."""
    device = completion_records.device
    fields = completion_records.shape[2]
    slots = torch.arange(max_active, device=device, dtype=torch.int64)
    active = (slots < batch_capacity) & (slots < live_rows[0].to(torch.int64))
    epoch = torch.where(active, row_generations[:max_active], 0)
    seq = torch.where(active, submission_sequence[0], 0)
    consumed = torch.where(active, query_lengths[:max_active].to(torch.int64), 0)
    status = torch.where(active, 2, 0)

    rec = torch.zeros((max_active, fields), device=device, dtype=torch.int64)
    rec[:, 0] = epoch
    rec[:, 1] = seq
    rec[:, 2] = consumed
    rec[:, 4] = -1
    rec[:, 5] = status
    rec[:, 12] = -1
    rec[:, 13] = torch.where(active, (consumed - 1).clamp(min=0), 0)
    rec[:, 15] = 1
    if fields > 16:
        rec[:, 16:] = -1
    completion_records.index_copy_(0, frame_index.long(), rec.unsqueeze(0))


def unpack_packed_u16_pcm_scaled(
    token_ids: torch.Tensor,
    query_lengths: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    batch_capacity: int,
    token_capacity: int,
    packed_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack contiguously packed `uint16` PCM token IDs into `[B, T]` float32 `[-32768, 32767]` waveforms."""
    device = token_ids.device
    rows = torch.arange(batch_capacity, device=device, dtype=torch.int64)
    active = rows < live_rows[0].to(torch.int64)
    lengths = torch.where(
        active,
        query_lengths[:batch_capacity].to(torch.int64).clamp(min=0, max=token_capacity),
        0,
    )
    starts = torch.cumsum(lengths, dim=0) - lengths
    cols = torch.arange(token_capacity, device=device, dtype=torch.int64).unsqueeze(0)
    valid = cols < lengths.unsqueeze(1)
    flat_idx = (starts.unsqueeze(1) + cols).clamp(min=0, max=packed_capacity - 1)
    raw_u16 = torch.where(valid, token_ids[flat_idx].to(torch.int32), 0)
    signed_i32 = torch.where(raw_u16 >= 32_768, raw_u16 - 65_536, raw_u16)
    return signed_i32.to(torch.float32), lengths


class _WeSpeakerEncodeWrapper(torch.nn.Module):
    def __init__(
        self,
        model: WeSpeakerResNet34Module,
        *,
        batch_capacity: int,
        token_capacity: int,
        packed_capacity: int,
        max_active: int,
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
        safe_lengths = lengths.clamp(min=400)
        embeddings = self.model.forward_pcm_scaled(pcm_scaled, safe_lengths)
        rows = torch.arange(self.batch_capacity, device=embeddings.device, dtype=torch.int64)
        active = (rows < self.live_rows[0].to(torch.int64)).unsqueeze(1)
        self.output_buffer.copy_(torch.where(active, embeddings, torch.zeros_like(embeddings)))
        write_encode_completion_records(
            self.completion_records,
            frame_index=self.frame_index,
            submission_sequence=self.submission_sequence,
            row_generations=self.row_generations,
            query_lengths=self.query_lengths,
            live_rows=self.live_rows,
            batch_capacity=self.batch_capacity,
            max_active=self.max_active,
        )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig | None = None,
    *,
    progress: Any = None,
    core_storage: Any = None,
) -> PreparedModel:
    """Load WeSpeaker ResNet34-LM, capture stateless ENCODE CUDA graphs, and package runtime metadata."""
    config = config or PreparationConfig()
    params = config.parameters
    device = torch.device(f"cuda:{config.device}")
    torch.cuda.set_device(device)

    max_active = config.max_active
    max_samples = params.max_samples
    buckets = build_bucket_catalog(max_samples, max_active)
    max_packed = max(p_cap for _, _, p_cap in buckets)

    alloc = persistent_empty if core_storage is not None else None
    transient_ctx = core_storage.transient if core_storage is not None else nullcontext
    ws_cfg = WeSpeakerResNet34Config()
    with transient_ctx():
        model = load_wespeaker_from_checkpoint(
            snapshot,
            ws_cfg,
            device=device,
            quantization=params.quantization,
            allocate=alloc,
        )
    rebuild_weights = declare_weights(
        {"wespeaker": model},
        components=("wespeaker",),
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
    query_lengths = torch.full((max_active,), MIN_BUCKET_SAMPLES, device=device, dtype=torch.int32)
    token_ids = torch.zeros(max_packed, device=device, dtype=torch.int32)
    positions = torch.zeros(max_packed, device=device, dtype=torch.int32)

    output_buffers: dict[str, torch.Tensor] = {}
    for b_cap, t_cap, p_cap in buckets:
        buf_name = f"embedding_out_b{b_cap}_t{t_cap}_p{p_cap}"
        output_buffers[buf_name] = torch.zeros(
            (b_cap, WESPEAKER_EMBEDDING_DIM),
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
        out_name = f"embedding_out_b{b_cap}_t{t_cap}_p{p_cap}"
        forwards[gname] = _WeSpeakerEncodeWrapper(
            model,
            batch_capacity=b_cap,
            token_capacity=t_cap,
            packed_capacity=p_cap,
            max_active=max_active,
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

    # Warm every wrapper once before capture so cuBLAS/Triton workspaces initialize cleanly.
    with torch.no_grad():
        for wrapper in forwards.values():
            live_rows.fill_(1)
            query_lengths.fill_(MIN_BUCKET_SAMPLES)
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

    enc_inputs = {"encode": c.encode_inputs()}
    graph_contracts = c.graph_contracts(
        signatures,
        enc_inputs,
        continuation=None,
        outputs=graph_outputs,
    )
    model_contract = c.model_contract(
        vocabulary=0,
        input_vocabulary=WESPEAKER_INPUT_VOCABULARY,
        page_tokens=0,
        graphs=graph_contracts,
        frontend=c.encode_frontend(
            single_prefix_tokens=[],
            single_suffix_tokens=[],
            allow_pretokenized=True,
        ),
    )

    assets = {"tokenizer": verified_text_asset(_STUB_TOKENIZER_JSON)}
    identity_seed = f"wespeaker-voxceleb-resnet34-lm:{params.quantization}:{max_samples}:{max_active}".encode()
    server_config = encode_server_config(
        model_id="pyannote/wespeaker-voxceleb-resnet34-LM",
        identity=hashlib.sha256(identity_seed).hexdigest(),
        model_contract=model_contract,
        max_sequence_tokens=max_samples,
        frontend={
            "prompt_encoder": p.PROMPT_RAW_TEXT,
            "eos_token_ids": [],
            "tokenizer": {},
        },
        assets=assets,
        max_active=max_active,
        served_names=(RECIPE.served_model_name, "wespeaker-voxceleb-resnet34-lm"),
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
