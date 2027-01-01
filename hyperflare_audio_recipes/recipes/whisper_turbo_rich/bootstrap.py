# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Rich Whisper (`whisper-large-v3-turbo-rich`) runtime cores.

Runs the frozen 32-layer `openai/whisper-large-v3-turbo` audio encoder while
pooling `[1, 32, 6, 1280]` intermediate layer-window features inside
`AUDIO_ENCODE` for the `TL-TR-512` 527-class AudioSet head, 7-class SER/VAD
head, and cuFFT-free signal prosody extractor. Emits `META_STEPS` (`16`)
structured `special: true` `<|...|>` metadata tokens before restoring
`saved_prefill_logits` with zero self-KV mutation so transcript decoding remains
bit-identical to `openai/whisper-large-v3-turbo`.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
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
from ignition.preparation.frontend import verified_text_asset
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tensor_metadata import record_numeric_tensor
from safetensors import safe_open
from torch import nn

from ..whisper_turbo.bootstrap import (
    _TRANSCRIPTION_CHAT_TEMPLATE,
    _record_numeric_buffers,
    build_frontend_settings,
)
from ..whisper_turbo.config import WhisperTurboConfig
from ..whisper_turbo.model import (
    WhisperAudioEncoder,
    load_whisper_from_safetensors_streaming,
    warm_whisper_mxfp8_capacities,
)
from ..whisper_turbo.recipe import (
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_CONCURRENCY,
    MAX_CONCURRENCY_LIMIT,
    MAX_CONTEXT_TOKENS,
    PAGE_TOKENS,
    PREFILL_CHUNK_TOKENS,
    TRANSCRIPTION_LANGUAGES,
    WHISPER_CHANNELS,
    WHISPER_MAX_SAMPLES,
    WHISPER_PROMPT_TEMPLATE,
    WHISPER_SAMPLE_RATE,
    WHISPER_TRANSLATION_PROMPT_TEMPLATE,
)
from .heads import (
    AUDIOSET_NUM_WINDOWS,
    BASE_WHISPER_VOCAB_SIZE,
    META_NOOP_TOKEN_ID,
    META_STEPS,
    RICH_VOCAB_SIZE,
    WhisperRichMetadataHeads,
    build_extended_whisper_tokenizer_json,
)
from .recipe import (
    RECIPE,
    RICH_HEADS_FILENAME,
    RICH_HEADS_REPO,
    RICH_HEADS_REVISION,
    WhisperRichParameters,
)


def _resolve_heads_path(snap: Path, explicit_path: str, *, num_layers: int, d_model: int) -> Path | None:
    """Resolve auxiliary `rich_heads.safetensors` from `--heads-safetensors`, `snap`, or the pinned HF repo."""
    if explicit_path:
        candidate = Path(explicit_path).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"Rich Whisper auxiliary head weights not found at {candidate}")
        return candidate
    local_in_snap = snap / "rich_heads.safetensors"
    if local_in_snap.is_file():
        return local_in_snap
    if num_layers != 32 or d_model != 1280:
        return None
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=RICH_HEADS_REPO,
            filename=RICH_HEADS_FILENAME,
            revision=RICH_HEADS_REVISION,
        )
        return Path(downloaded)
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


@dataclass(frozen=True)
class RichPreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU Rich Whisper graph capture."""

    parameters: WhisperRichParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    prefill_chunk: int = PREFILL_CHUNK_TOKENS
    max_context: int = MAX_CONTEXT_TOKENS
    max_active: int = DEFAULT_MAX_CONCURRENCY
    feature_slots: int = DEFAULT_FEATURE_SLOTS

    def __post_init__(self) -> None:
        if self.prefill_chunk <= 0 or self.max_context < PAGE_TOKENS or self.max_context % PAGE_TOKENS != 0:
            raise ValueError("max_context must be a positive multiple of PAGE_TOKENS and prefill_chunk positive")
        if self.prefill_chunk > self.max_context:
            raise ValueError("prefill_chunk must not exceed max_context")
        if type(self.max_active) is not int or not 1 <= self.max_active <= MAX_CONCURRENCY_LIMIT:
            raise ValueError(
                f"Rich Whisper preparation requires max_active in [1, {MAX_CONCURRENCY_LIMIT}]"
            )
        if self.feature_slots < 1:
            raise ValueError("feature_slots must be positive")


@torch.no_grad()
def encode_with_layer_windows(
    encoder: WhisperAudioEncoder,
    pcm: torch.Tensor,
    audio_length: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode `[1, 1, 480000]` 16 kHz PCM into `[1, 1500, 1280]` states plus `[1, 32, 6, 1280]` pooled layer windows."""
    mel = encoder.extract_mel(pcm, audio_length)
    dtype = encoder.conv1.weight.dtype
    x = mel.to(dtype)
    with torch.backends.cudnn.flags(enabled=False):
        x = F.gelu(encoder.conv1(x))
        x = F.gelu(encoder.conv2(x))
    x = x.permute(0, 2, 1) + encoder.embed_positions.weight.unsqueeze(0)

    bsz = x.shape[0]
    frames_per_win = 1500 // AUDIOSET_NUM_WINDOWS  # 250 frames = 5.0 s
    pooled_layers: list[torch.Tensor] = []
    for layer in encoder.layers:
        x = layer(x)
        # Temporal mean pool `[1, 1500, 1280] -> [1, 6, 250, 1280] -> [1, 6, 1280]`.
        pooled_layers.append(x.view(bsz, AUDIOSET_NUM_WINDOWS, frames_per_win, -1).mean(dim=2))
    enc_out = encoder.layer_norm(x)
    layer_windows = torch.stack(pooled_layers, dim=1)  # [1, 32, 6, 1280]
    return enc_out, layer_windows


def _load_rich_heads(
    heads_path: Path | None,
    *,
    num_layers: int,
    d_model: int,
    device: torch.device,
    allocate: Any,
) -> tuple[WhisperRichMetadataHeads, int, str]:
    """Materialize `WhisperRichMetadataHeads` in BF16 persistent storage and load distilled weights if present."""
    with torch.device("meta"):
        heads = WhisperRichMetadataHeads(num_layers=num_layers, d_model=d_model)

    total_bytes = 0
    state_tensors: dict[str, torch.Tensor] = {}
    heads_sha = "uninitialized"
    if heads_path is not None and heads_path.is_file():
        heads_sha = hashlib.sha256(heads_path.read_bytes()).hexdigest()
        with safe_open(str(heads_path), framework="pt", device="cpu") as sf:
            for k in list(sf.keys()):
                state_tensors[k] = sf.get_tensor(k)

    for mod_name, mod in heads.named_modules():
        for p_name, param in list(mod.named_parameters(recurse=False)):
            full_key = f"{mod_name}.{p_name}" if mod_name else p_name
            target_dtype = torch.float32 if param.ndim == 1 and "norm" in mod_name else torch.bfloat16
            # Keep all head weights in BF16 for crisp linear execution.
            target_dtype = torch.bfloat16
            if allocate is not None:
                buf = allocate(param.shape, dtype=target_dtype, device=device)
            else:
                buf = torch.empty(param.shape, dtype=target_dtype, device=device)
            if full_key in state_tensors:
                buf.copy_(state_tensors[full_key].to(device=device, dtype=target_dtype))
            else:
                buf.zero_()
                if p_name == "weight" and buf.ndim == 1:
                    buf.fill_(1.0)
            setattr(mod, p_name, nn.Parameter(buf, requires_grad=False))
            total_bytes += buf.numel() * buf.element_size()

    return heads, total_bytes, heads_sha


def build_rich_suppression_masks(
    cfg: WhisperTurboConfig,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Suppress base `suppress_tokens` plus all `51,866..RICH_VOCAB_SIZE-1` metadata tokens during ASR steps."""
    step_mask = torch.zeros((1, RICH_VOCAB_SIZE), device=device, dtype=torch.bool)
    if cfg.suppress_tokens:
        valid_step = [t for t in cfg.suppress_tokens if 0 <= t < BASE_WHISPER_VOCAB_SIZE]
        if valid_step:
            step_mask[:, torch.tensor(valid_step, device=device, dtype=torch.long)] = True
    step_mask[:, BASE_WHISPER_VOCAB_SIZE:] = True

    begin_mask = step_mask.clone()
    if cfg.begin_suppress_tokens:
        valid_begin = [t for t in cfg.begin_suppress_tokens if 0 <= t < BASE_WHISPER_VOCAB_SIZE]
        if valid_begin:
            begin_mask[:, torch.tensor(valid_begin, device=device, dtype=torch.long)] = True
    return begin_mask, step_mask


@torch.no_grad()
def prepare(
    snapshot: str | Path,
    config: RichPreparationConfig | None = None,
    *,
    progress=None,
    core_storage: Any = None,
) -> PreparedModel:
    """Load frozen Whisper large-v3-turbo + distilled rich heads, capture CUDA graphs, and package core."""
    config = config or RichPreparationConfig()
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
    vocab = RICH_VOCAB_SIZE
    pages_per_seq = max_ctx // PAGE_TOKENS
    pages = max_active * pages_per_seq

    heads_file = _resolve_heads_path(
        snap,
        config.parameters.heads_safetensors,
        num_layers=cfg.encoder_layers,
        d_model=cfg.d_model,
    )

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
        audio_encoder, text_decoder, base_weights_bytes = load_whisper_from_safetensors_streaming(
            snap,
            cfg,
            max_ctx=max_ctx,
            prefill_seq_len=prefill_seq_len,
            device=device,
            quantization=quantization,
            allocate=alloc_fn,
            record_buffer=record_fn,
        )
        rich_heads, heads_bytes, heads_sha = _load_rich_heads(
            heads_file,
            num_layers=cfg.encoder_layers,
            d_model=cfg.d_model,
            device=device,
            allocate=alloc_fn,
        )
    weights_bytes = base_weights_bytes + heads_bytes
    release_unused()
    # Materialize non-weight helper buffers in CoreStorage retained storage outside `transient_ctx()`.
    rich_heads._apply(lambda t: t)

    if quantization == "mxfp8":
        warm_whisper_mxfp8_capacities(
            audio_encoder,
            text_decoder,
            (1, max_active, prefill_seq_len, cfg.max_source_positions),
            device=device,
        )
        torch.cuda.synchronize(device)

    mods_to_record = (audio_encoder, text_decoder, rich_heads) if core_storage is None else (rich_heads,)
    for mod in mods_to_record:
        for buf in mod.buffers():
            if buf.dtype in (torch.int32, torch.int64, torch.bool, torch.float32):
                record_numeric_tensor(buf)

    begin_suppress_mask, step_suppress_mask = build_rich_suppression_masks(cfg, device=device)
    neg_inf_logits = torch.full((max_active, vocab), -float("inf"), device=device, dtype=torch.float32)
    eos_only_logits = torch.full((max_active, vocab), -float("inf"), device=device, dtype=torch.float32)
    eos_only_logits[:, cfg.eos_token_id] = 0.0
    vocab_arange = torch.arange(vocab, device=device, dtype=torch.int64).unsqueeze(0)
    meta_step_arange = torch.arange(META_STEPS, device=device, dtype=torch.int64)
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
    slot_meta_tokens = torch.full(
        (feature_slots, META_STEPS),
        META_NOOP_TOKEN_ID,
        device=device,
        dtype=torch.int64,
    )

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
    meta_cursor = torch.zeros(record_slots, device=device, dtype=torch.int64)
    active_audio_slot = torch.zeros(record_slots, device=device, dtype=torch.int64)
    saved_prefill_logits = torch.full((record_slots, vocab), -float("inf"), device=device, dtype=torch.float32)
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
        meta_cursor,
        active_audio_slot,
        slot_meta_tokens,
        saved_prefill_logits,
        begin_suppress_mask,
        step_suppress_mask,
        neg_inf_logits,
        eos_only_logits,
        vocab_arange,
        meta_step_arange,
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
        meta_cursor.masked_fill_(reset_mask, 0)
        active_audio_slot.masked_fill_(reset_mask, 0)
        saved_prefill_logits.masked_fill_(reset_mask.unsqueeze(1), -float("inf"))
        m5 = reset_mask.view(1, record_slots, 1, 1, 1)
        self_kv_k.masked_fill_(m5, 0)
        self_kv_v.masked_fill_(m5, 0)

    def run_snapshot() -> None:
        prepared_snapshot()

    def run_audio_encode() -> None:
        enc_hidden, layer_windows = encode_with_layer_windows(audio_encoder, audio_tensor, audio_length)
        ck, cv = text_decoder.project_cross_kv(enc_hidden)
        detected_lang = text_decoder.detect_language(ck[0], cv[0])  # [1] in 50259..50358
        meta_ids = rich_heads.predict_and_pack_tokens(
            layer_windows,
            audio_tensor,
            audio_length,
            detected_lang,
        ).unsqueeze(0)  # [1, 16]

        raw_slot = audio_feature_slot[0:1].long()
        valid_audio = (raw_slot >= 0) & (raw_slot < feature_slots) & (audio_slot[0:1] >= 0) & (audio_live_rows > 0)
        safe_slot = raw_slot.clamp(0, feature_slots - 1)
        old_ck = cross_kv_k.index_select(0, safe_slot)
        old_cv = cross_kv_v.index_select(0, safe_slot)
        old_meta = slot_meta_tokens.index_select(0, safe_slot)
        mask_5d = valid_audio.view(1, 1, 1, 1, 1)
        cross_kv_k.index_copy_(0, safe_slot, torch.where(mask_5d, ck, old_ck))
        cross_kv_v.index_copy_(0, safe_slot, torch.where(mask_5d, cv, old_cv))
        slot_meta_tokens.index_copy_(0, safe_slot, torch.where(valid_audio.view(1, 1), meta_ids, old_meta))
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
        t_ids = token_ids.clamp(0, BASE_WHISPER_VOCAB_SIZE - 1).long()
        n_tok = query_lengths[0:1].long().clamp(1, prefill_chunk)

        a_slot = audio_feature_slots[0:1].long()
        valid_slot = (a_slot >= 0) & (a_slot < feature_slots)
        safe_slot = a_slot.clamp(0, feature_slots - 1)
        prev_a_slot = active_audio_slot.index_select(0, slot)
        active_audio_slot.index_copy_(0, slot, torch.where(active & valid_slot, safe_slot, prev_a_slot))

        slot_ck = cross_kv_k.index_select(0, safe_slot)[0]
        slot_cv = cross_kv_v.index_select(0, safe_slot)[0]
        slot_meta = slot_meta_tokens.index_select(0, safe_slot)[0]  # [16]

        valid_in = prefill_arange < n_tok
        is_sot = (t_ids == cfg.decoder_start_token_id) & valid_in
        has_sot = is_sot.any().view(1)
        sot_idx = torch.where(is_sot, prefill_arange, torch.zeros_like(prefill_arange)).amax(dim=0, keepdim=True)
        after_idx = (sot_idx + 1).clamp(max=prefill_chunk - 1)
        has_after = (sot_idx + 1) < n_tok
        tok_after = t_ids.index_select(0, after_idx)
        after_is_lang = has_after & (tok_after >= cfg.first_language_token_id) & (tok_after <= cfg.last_language_token_id)
        needs_auto_lid = active & valid_slot & has_sot & (~after_is_lang)

        detected_lang = slot_meta[0:1]
        unspliced = torch.cat([t_ids, t_ids[-1:]], dim=0)
        src_idx = torch.where(spliced_arange <= sot_idx, spliced_arange, spliced_arange - 1).clamp(0, prefill_chunk - 1)
        shifted = t_ids.index_select(0, src_idx)
        spliced = torch.where(spliced_arange == (sot_idx + 1), detected_lang.expand_as(shifted), shifted)

        seq_tokens = torch.where(needs_auto_lid, spliced, unspliced)
        eff_len = torch.where(needs_auto_lid, n_tok + 1, n_tok)

        raw_logits_base = text_decoder.prefill(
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
        raw_logits = F.pad(raw_logits_base, (0, vocab - BASE_WHISPER_VOCAB_SIZE), value=-float("inf"))
        gen_cnt = req_state.generated_tokens.index_select(0, slot)
        sup_mask = torch.where(
            gen_cnt.unsqueeze(1) == 0,
            begin_suppress_mask,
            step_suppress_mask,
        )
        masked_logits = torch.where(sup_mask, neg_inf_logits[0:1], raw_logits)
        cur_pos = pos_cursor.index_select(0, slot)
        at_limit = (cur_pos + eff_len) >= cfg.max_target_positions
        first_asr_logits = torch.where(at_limit.unsqueeze(1), eos_only_logits[0:1], masked_logits)
        prev_saved = saved_prefill_logits.index_select(0, slot)
        saved_prefill_logits.index_copy_(0, slot, torch.where(active.unsqueeze(1), first_asr_logits, prev_saved))

        # Emit `slot_meta[0]` (detected language token) at prefill completion without mutating `self_kv`.
        meta0 = slot_meta[0:1]
        meta0_logits = torch.where(vocab_arange == meta0.unsqueeze(1), torch.zeros_like(logits_buf[0:1]), neg_inf_logits[0:1])
        logits_buf[0:1].copy_(meta0_logits)

        pos_step = torch.where(active, eff_len, torch.zeros_like(eff_len))
        consumed_step = torch.where(active, n_tok, torch.zeros_like(n_tok))
        pos_cursor.index_copy_(0, slot, (cur_pos + pos_step).clamp(max=max_ctx))
        prev_meta_cur = meta_cursor.index_select(0, slot)
        meta_cursor.index_copy_(0, slot, torch.where(active, torch.ones_like(prev_meta_cur), prev_meta_cur))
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

        cur_meta = meta_cursor.index_select(0, slots)
        in_meta = cur_meta < META_STEPS
        is_saved_asr_step = cur_meta == META_STEPS
        run_real_decoder = active & (~in_meta) & (~is_saved_asr_step)

        tok = request_pending_token.index_select(0, slots).clamp(0, BASE_WHISPER_VOCAB_SIZE - 1).long()
        request_pending_token.masked_fill_(slot_active, -1)

        a_slots = active_audio_slot.index_select(0, slots).clamp(0, feature_slots - 1)
        batch_ck = cross_kv_k.index_select(0, a_slots)
        batch_cv = cross_kv_v.index_select(0, a_slots)
        batch_meta = slot_meta_tokens.index_select(0, a_slots)

        cur_pos = pos_cursor.index_select(0, slots)
        at_limit = cur_pos >= cfg.max_target_positions
        kv_run_mask = run_real_decoder & (~at_limit)
        kv_slot_active = (kv_run_mask.unsqueeze(1) & (slots.unsqueeze(1) == slot_arange.unsqueeze(0))).any(dim=0)

        raw_logits_base = text_decoder.decode(
            tok,
            self_kv_k,
            self_kv_v,
            batch_ck,
            batch_cv,
            cur_pos,
            slots=slots,
            slot_active=kv_slot_active,
            slot_row_idx=slot_row_idx,
            active=kv_run_mask,
        )
        raw_logits = F.pad(raw_logits_base, (0, vocab - BASE_WHISPER_VOCAB_SIZE), value=-float("inf"))
        masked_asr_logits = torch.where(step_suppress_mask, neg_inf_logits, raw_logits)
        real_asr_logits = torch.where(at_limit.unsqueeze(1), eos_only_logits, masked_asr_logits)

        meta_idx = cur_meta.clamp(0, META_STEPS - 1).unsqueeze(1)
        target_meta_tok = torch.gather(batch_meta, 1, meta_idx)
        meta_one_hot = torch.where(
            vocab_arange == target_meta_tok,
            torch.zeros_like(logits_buf),
            neg_inf_logits,
        )

        batch_saved = saved_prefill_logits.index_select(0, slots)
        selected_logits = torch.where(
            in_meta.unsqueeze(1),
            meta_one_hot,
            torch.where(is_saved_asr_step.unsqueeze(1), batch_saved, real_asr_logits),
        )
        logits_buf.copy_(selected_logits)

        real_decode_slots = (run_real_decoder.unsqueeze(1) & (slots.unsqueeze(1) == slot_arange.unsqueeze(0))).any(dim=0)
        pos_cursor.copy_(torch.where(real_decode_slots, (pos_cursor + 1).clamp(max=max_ctx), pos_cursor))
        meta_cursor.copy_(torch.where(slot_active, (meta_cursor + 1).clamp(max=META_STEPS + 1), meta_cursor))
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

    id_payload = {
        "model_id": RECIPE.served_model_name,
        "config_sha256": hashlib.sha256((snap / "config.json").read_bytes()).hexdigest(),
        "heads_sha256": heads_sha,
        "quantization": quantization,
        "prefill_chunk": prefill_chunk,
        "max_context": max_ctx,
        "max_active": max_active,
        "feature_slots": feature_slots,
        "rich_vocab": vocab,
        "contract": "whisper_turbo_rich.v2",
    }
    identity = hashlib.sha256(json.dumps(id_payload, sort_keys=True).encode()).hexdigest()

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
    meta_cursor.zero_()
    active_audio_slot.zero_()
    saved_prefill_logits.fill_(-float("inf"))
    slot_meta_tokens.fill_(META_NOOP_TOKEN_ID)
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
            default_language="",
            default_max_tokens_per_second=14,
            default_max_tokens_offset=48,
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
    assets = {
        "tokenizer": verified_text_asset(build_extended_whisper_tokenizer_json(snap)),
        "chat_template": verified_text_asset(_TRANSCRIPTION_CHAT_TEMPLATE),
    }
    served_names = [RECIPE.served_model_name, "whisper-large-v3-turbo-rich"]
    if quantization == "mxfp8":
        served_names.append("whisper-large-v3-turbo-rich-mxfp8")

    server_config = {
        "model_id": RECIPE.served_model_name,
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
        "rich_heads": rich_heads,
    }
    return PreparedModel(
        rebuild_weights=declare_weights(
            weights_roots,
            components=("audio_encoder", "text_decoder", "rich_heads"),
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
                    slot_meta_tokens,
                    saved_prefill_logits,
                    audio_tensor,
                    logits_buf,
                    pos_cursor,
                    meta_cursor,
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
            rich_heads,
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
            slot_meta_tokens,
            saved_prefill_logits,
            audio_live_rows,
            pos_cursor,
            meta_cursor,
            active_audio_slot,
            begin_suppress_mask,
            step_suppress_mask,
            neg_inf_logits,
            eos_only_logits,
            vocab_arange,
            meta_step_arange,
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
