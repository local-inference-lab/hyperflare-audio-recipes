# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU multi-stream Kyutai Moshi 24 kHz 12.5 Hz speech cores."""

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
from ignition.preparation.rebuild_manifest import (
    declare_module_buffers,
    declare_weights,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .lm import MoshiLMConfig, MoshiLMState, PreparedMoshiLM, seeded_topk_sample
from .mimi import MimiStreamState, PreparedMimiCodec
from .recipe import (
    ACTIVE_AUDIO_CODEBOOKS,
    AUDIO_CARDINALITY,
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MAX_TOKENS_OFFSET,
    DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN,
    MAX_CONCURRENCY_LIMIT,
    MAX_CONTEXT_FRAMES,
    MAX_REF_AUDIO_SAMPLES,
    MAX_USER_FRAMES,
    PAGE_TOKENS,
    RECIPE,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    TEXT_EOS_TOKEN_ID,
    TEXT_EPD_TOKEN_ID,
    TEXT_PAD_TOKEN_ID,
    TEXT_VOCAB_SIZE,
    MoshiParameters,
)
from .tokenizer import build_moshi_tokenizer_json

_SPEECH_CHAT_TEMPLATE = "{{- messages[0].content if messages else '' -}}"
_TRAILING_SILENCE_EOS_FRAMES = 12  # 0.96 s post-utterance pause at 12.5 Hz

declare_module_buffers(
    "hyperflare_audio_recipes.recipes.moshi.mimi.MimiSplitRVQ",
    ("sem_embed", "acous_embeds"),
)
declare_module_buffers(
    "hyperflare_audio_recipes.recipes.moshi.lm.MoshiMxfp8Linear",
    ("values", "scale_mma"),
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU multi-stream Moshi 24 kHz graph capture."""

    parameters: MoshiParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    prefill_chunk: int = 64
    max_context: int = MAX_CONTEXT_FRAMES
    max_active: int = DEFAULT_MAX_CONCURRENCY
    feature_slots: int = DEFAULT_FEATURE_SLOTS

    def __post_init__(self) -> None:
        if self.prefill_chunk <= 0 or self.max_context < PAGE_TOKENS or self.max_context % PAGE_TOKENS != 0:
            raise ValueError("max_context must be a positive multiple of PAGE_TOKENS and prefill_chunk positive")
        if self.prefill_chunk > self.max_context:
            raise ValueError("prefill_chunk must not exceed max_context")
        if type(self.max_active) is not int or not 1 <= self.max_active <= MAX_CONCURRENCY_LIMIT:
            raise ValueError(f"Moshi preparation requires max_active in [1, {MAX_CONCURRENCY_LIMIT}]")
        if self.feature_slots < 1:
            raise ValueError("feature_slots must be positive")
        if self.max_context < MAX_USER_FRAMES + 16:
            raise ValueError(f"max_context must be at least {MAX_USER_FRAMES + 16}")


def runtime_assets(snapshot: str | Path) -> dict[str, dict[str, str]]:
    """Convert `tokenizer_spm_32k_3.model` into a verified `tokenizer.json` asset plus speech chat template."""
    snap = Path(snapshot)
    spm_path = snap / "tokenizer_spm_32k_3.model"
    if not spm_path.is_file():
        raise FileNotFoundError(f"Moshi snapshot {snap} requires tokenizer_spm_32k_3.model")
    tok_json = build_moshi_tokenizer_json(spm_path)
    return {
        "tokenizer": verified_text_asset(tok_json),
        "chat_template": verified_text_asset(_SPEECH_CHAT_TEMPLATE),
    }


def _materialize_mimi_on_device(codec: PreparedMimiCodec, *, device: torch.device) -> int:
    """Copy Mimi FP32 parameters and RVQ codebook buffers into `CoreStorage` persistent device memory."""
    allocated = 0
    for param in codec.parameters():
        dst = persistent_empty(param.shape, torch.float32, device)
        dst.copy_(param.data)
        param.data = dst
        allocated += dst.numel() * dst.element_size()
    for submod in codec.modules():
        for buf_name, buf in list(submod._buffers.items()):
            if buf is None:
                continue
            dst = persistent_empty(buf.shape, buf.dtype, device)
            dst.copy_(buf)
            if buf_name in ("sem_embed", "acous_embeds"):
                allocated += dst.numel() * dst.element_size()
            else:
                record_numeric_tensor(dst)
            submod._buffers[buf_name] = dst
    codec.eval().requires_grad_(False)
    return allocated


def _record_state_tensors(*items: Any) -> None:
    """Register numeric non-weight tensors so initial values are preserved across CoreStorage export."""
    for item in items:
        if isinstance(item, torch.Tensor):
            record_numeric_tensor(item)
        elif isinstance(item, (list, tuple)):
            for elem in item:
                _record_state_tensors(elem)
        elif hasattr(item, "__dataclass_fields__"):
            for f in fields(item):
                _record_state_tensors(getattr(item, f.name))


def _state_zero_tensors(*items: Any) -> list[torch.Tensor]:
    """Collect zero-initialized tensor ranges for compact `initial-state` export."""
    out: list[torch.Tensor] = []
    for item in items:
        if isinstance(item, torch.Tensor):
            out.append(item)
        elif isinstance(item, (list, tuple)):
            for elem in item:
                if isinstance(elem, torch.Tensor):
                    out.append(elem)
    return out


def _session_identity(snap: Path, config: PreparationConfig) -> str:
    spm_sha = hashlib.file_digest((snap / "tokenizer_spm_32k_3.model").open("rb"), "sha256").hexdigest()
    payload = {
        "spm_sha256": spm_sha,
        "quantization": config.parameters.quantization,
        "prefill_chunk": config.prefill_chunk,
        "max_context": config.max_context,
        "max_active": config.max_active,
        "feature_slots": max(config.feature_slots, request_capacity(config.max_active)),
        "contract": "moshi.v2",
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
    """Load Mimi + Moshi 7B inside CoreStorage, capture CUDA graphs, and return a PreparedModel."""
    config = config or PreparationConfig()
    snap = Path(snapshot).resolve()
    device = torch.device(f"cuda:{config.device}")
    torch.cuda.set_device(device)

    max_active = config.max_active
    record_slots = request_capacity(max_active)
    prefill_chunk = config.prefill_chunk
    max_ctx = config.max_context
    pages_per_seq = max_ctx // PAGE_TOKENS
    pages = max_active * pages_per_seq
    feature_slots = max(config.feature_slots, record_slots)
    quantization = config.parameters.quantization
    vocab = TEXT_VOCAB_SIZE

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
    weights_bytes = 0

    lm_cfg = MoshiLMConfig(kv_capacity=max_ctx)
    with transient_ctx():
        mimi = PreparedMimiCodec()
        mimi.load_weights(snap / "tokenizer-e351c8d8-checkpoint125.safetensors")
        if core_storage is not None:
            weights_bytes += _materialize_mimi_on_device(mimi, device=device)
        else:
            mimi = mimi.to(device=device, dtype=torch.float32).eval()
            weights_bytes += sum(t.numel() * t.element_size() for t in mimi.parameters())
            weights_bytes += sum(t.numel() * t.element_size() for t in mimi.buffers())

        lm, lm_bytes = PreparedMoshiLM.from_safetensors_streaming(
            snap / "model.safetensors",
            cfg=lm_cfg,
            device=device,
            quantization=quantization,
            allocate=alloc_fn,
        )
        weights_bytes += lm_bytes
    release_unused()

    record_numeric_tensor(lm.delays_tensor)
    record_numeric_tensor(lm.initial_tokens)

    # Precompute steady-state 24 kHz silence Mimi codes once before capture.
    with torch.backends.cudnn.flags(enabled=False):
        tmp_sil_state = mimi.allocate_state(1, device=device, dtype=torch.float32)
        sil_all = mimi.encode_step(torch.zeros((1, 1, 4 * SAMPLES_PER_FRAME), device=device), tmp_sil_state)
        silence_user_codes = persistent_empty((1, ACTIVE_AUDIO_CODEBOOKS, 1), torch.int64, device)
        silence_user_codes.copy_(sil_all[:, :, -1:])
        del tmp_sil_state, sil_all
    record_numeric_tensor(silence_user_codes)

    if quantization == "mxfp8":
        lm.warm_mxfp8_capacities((1, max_active, MAX_USER_FRAMES), device=device)
        torch.cuda.synchronize(device)

    eos_only_logits = torch.full((max_active, vocab), -float("inf"), device=device, dtype=torch.float32)
    eos_only_logits[:, TEXT_EOS_TOKEN_ID] = 0.0
    record_numeric_tensor(eos_only_logits)

    # Standard Helios AR runtime buffers (`record_slots` physical request slots, `max_active` batch rows).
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
    audio_feature_slots = torch.full((max_active,), -1, device=device, dtype=torch.int32)
    page_tables = torch.zeros((record_slots, pages_per_seq), device=device, dtype=torch.int32)
    request_pending_token = req_state.pending_token

    # Reference / user audio encoder inputs (`AUDIO_ENCODE`).
    audio_tensor = torch.zeros((1, 1, MAX_REF_AUDIO_SAMPLES), device=device, dtype=torch.float32)
    audio_length = torch.full((1,), SAMPLE_RATE, device=device, dtype=torch.int32)
    audio_feature_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_generation = torch.zeros(1, device=device, dtype=torch.int64)
    audio_live_rows = torch.ones(1, device=device, dtype=torch.int32)

    # Audio output readback buffers: 1 frame = 80 ms = 1,920 float32 samples @ 24 kHz.
    audio_pcm = torch.zeros((max_active, 1, SAMPLES_PER_FRAME), device=device, dtype=torch.float32)
    audio_pcm_prefill = torch.zeros((1, 1, SAMPLES_PER_FRAME), device=device, dtype=torch.float32)

    # Persistent Mimi encoder/decoder states, encoded user prompt arena, and Moshi LM state.
    enc_mimi_state: MimiStreamState = mimi.allocate_state(1, device=device, dtype=torch.float32)
    dec_mimi_state: MimiStreamState = mimi.allocate_state(record_slots, device=device, dtype=torch.float32)
    lm_state: MoshiLMState = lm.allocate_state(record_slots, device=device, dtype=torch.bfloat16)

    user_prompt_codes = torch.zeros(
        (feature_slots, ACTIVE_AUDIO_CODEBOOKS, MAX_USER_FRAMES),
        device=device,
        dtype=torch.int64,
    )
    user_prompt_frames = torch.full((feature_slots,), 2, device=device, dtype=torch.int64)
    has_spoken_text = torch.zeros(record_slots, device=device, dtype=torch.int64)
    trailing_silence_frames = torch.zeros(record_slots, device=device, dtype=torch.int64)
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

    row_arange = torch.arange(max_active, device=device, dtype=torch.int64)
    slot_arange = torch.arange(record_slots, device=device, dtype=torch.int64)
    zero_slot_row_idx = torch.zeros(record_slots, device=device, dtype=torch.int64)
    all_slots_true = torch.ones((record_slots,), device=device, dtype=torch.bool)
    enc_true = torch.ones((1,), device=device, dtype=torch.bool)

    _record_state_tensors(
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
        audio_feature_slots,
        page_tables,
        audio_tensor,
        audio_length,
        audio_feature_slot,
        audio_slot,
        audio_generation,
        audio_live_rows,
        audio_pcm,
        audio_pcm_prefill,
        enc_mimi_state,
        dec_mimi_state,
        lm_state,
        user_prompt_codes,
        user_prompt_frames,
        has_spoken_text,
        trailing_silence_frames,
        logits_buf,
        row_arange,
        slot_arange,
        zero_slot_row_idx,
        all_slots_true,
        enc_true,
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

    def _write_slot_output_samples(slot_ready: torch.Tensor) -> None:
        f_idx = (frame_index & 1).long()
        cur_frame = completion.records.index_select(0, f_idx)[0]
        status = cur_frame[:, 5]
        emit_slot = slot_ready & (status == 1)
        out_col = torch.where(
            emit_slot,
            torch.full_like(status, SAMPLES_PER_FRAME),
            torch.zeros_like(status),
        ).unsqueeze(1)
        updated = torch.cat([cur_frame[:, :7], out_col, cur_frame[:, 8:]], dim=1)
        completion.records.index_copy_(0, f_idx, updated.unsqueeze(0))

    def _sample_depformer_and_decode_pcm(
        h_last: torch.Tensor,
        *,
        slots: torch.Tensor,
        active: torch.Tensor,
        slot_active: torch.Tensor,
        slot_row_idx: torch.Tensor,
        is_prefill: bool,
    ) -> None:
        bsz = h_last.shape[0]
        sampled_text = request_pending_token.index_select(0, slots).clamp(0, vocab - 1)

        cur_spoken = has_spoken_text.index_select(0, slots)
        cur_trail = trailing_silence_frames.index_select(0, slots)
        is_word = (
            active
            & (sampled_text != TEXT_EPD_TOKEN_ID)
            & (sampled_text != TEXT_PAD_TOKEN_ID)
            & (sampled_text != TEXT_EOS_TOKEN_ID)
        )
        is_sil = active & ((sampled_text == TEXT_EPD_TOKEN_ID) | (sampled_text == TEXT_PAD_TOKEN_ID))
        next_spoken = torch.where(is_word, torch.ones_like(cur_spoken), cur_spoken)
        next_trail = torch.where(
            is_word,
            torch.zeros_like(cur_trail),
            torch.where(
                is_sil & (next_spoken != 0),
                cur_trail + 1,
                cur_trail,
            ),
        )
        has_spoken_text.copy_(
            torch.where(slot_active, next_spoken.index_select(0, slot_row_idx), has_spoken_text)
        )
        trailing_silence_frames.copy_(
            torch.where(slot_active, next_trail.index_select(0, slot_row_idx), trailing_silence_frames)
        )

        seed_rows = req_state.seed.view(torch.int64).index_select(0, slots)
        step_rows = req_state.rng_counter.view(torch.int64).index_select(0, slots)
        temp_rows = req_state.parameters.index_select(0, slots)[:, 0]
        topk_rows = req_state.top_k.index_select(0, slots)

        audio_tokens, _ = lm.forward_depformer_unrolled(
            sampled_text,
            h_last,
            lm_state,
            sample_fn=lambda l, cb: seeded_topk_sample(
                l,
                seed_u64=seed_rows,
                step_counter_u64=step_rows,
                codebook_idx=cb,
                temperature=temp_rows,
                top_k=topk_rows,
            ),
        )
        undelayed, ready = lm.commit_and_undelay(
            sampled_text,
            audio_tokens,
            lm_state,
            active,
            slots=slots,
        )
        dec_codes = torch.where(
            ready[:, None, None],
            undelayed[:, 1 : ACTIVE_AUDIO_CODEBOOKS + 1, :].clamp(0, AUDIO_CARDINALITY - 1),
            silence_user_codes.expand(bsz, -1, -1),
        )
        mimi_run = active & ready
        with torch.backends.cudnn.flags(enabled=False):
            pcm = mimi.decode_step(dec_codes, dec_mimi_state, active_mask=mimi_run, slots=slots)
        masked_pcm = torch.where(mimi_run[:, None, None], pcm, torch.zeros_like(pcm))
        if is_prefill:
            audio_pcm_prefill.copy_(masked_pcm)
            audio_pcm[0:1].copy_(masked_pcm)
        else:
            audio_pcm.copy_(masked_pcm)

        slot_ready = slot_active & mimi_run.index_select(0, slot_row_idx)
        _write_slot_output_samples(slot_ready)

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
        match_adm = valid_adm.unsqueeze(1) & (adm_slots.unsqueeze(1) == slot_arange.unsqueeze(0))
        reset_mask = match_adm.any(dim=0)

        req_state.consumed_tokens.masked_fill_(reset_mask, 0)
        prepared_admission.apply()
        _clear_output_samples()

        lm_state.reset_rows(reset_mask, lm.UNGENERATED_ID)
        dec_mimi_state.reset_rows(reset_mask)
        has_spoken_text.masked_fill_(reset_mask, 0)
        trailing_silence_frames.masked_fill_(reset_mask, 0)

    def run_audio_encode() -> None:
        raw_slot = audio_feature_slot[0:1].long()
        valid_audio = (
            (raw_slot >= 0)
            & (raw_slot < feature_slots)
            & (audio_slot[0:1] >= 0)
            & (audio_live_rows > 0)
        )
        slot = raw_slot.clamp(0, feature_slots - 1)
        enc_mimi_state.reset_rows(enc_true)
        n_samp = audio_length[0:1].long().clamp(1, MAX_REF_AUDIO_SAMPLES)
        s_idx = torch.arange(MAX_REF_AUDIO_SAMPLES, device=device, dtype=torch.int64).view(1, 1, -1)
        masked_pcm = torch.where(s_idx < n_samp.view(1, 1, 1), audio_tensor, torch.zeros_like(audio_tensor))
        total_padded = MAX_USER_FRAMES * SAMPLES_PER_FRAME  # 360,960
        padded_pcm = torch.cat(
            (masked_pcm, torch.zeros((1, 1, total_padded - MAX_REF_AUDIO_SAMPLES), device=device, dtype=torch.float32)),
            dim=-1,
        )
        with torch.backends.cudnn.flags(enabled=False):
            encoded = mimi.encode_step(padded_pcm, enc_mimi_state)  # [1, 8, 188]
        raw_frames = ((n_samp + (SAMPLES_PER_FRAME - 1)) // SAMPLES_PER_FRAME).clamp(1, MAX_USER_FRAMES)
        f_idx = torch.arange(MAX_USER_FRAMES, device=device, dtype=torch.int64).view(1, 1, -1)
        clean_codes = torch.where(
            f_idx < raw_frames.view(1, 1, 1),
            encoded,
            silence_user_codes.expand(1, ACTIVE_AUDIO_CODEBOOKS, MAX_USER_FRAMES),
        )
        # Include 4 trailing silence frames (320 ms) so spoken questions end cleanly before decode.
        eff_frames = (raw_frames + 4).clamp(2, MAX_USER_FRAMES)
        old_codes = user_prompt_codes.index_select(0, slot)
        old_frames = user_prompt_frames.index_select(0, slot)
        user_prompt_codes.index_copy_(0, slot, torch.where(valid_audio.view(1, 1, 1), clean_codes, old_codes))
        user_prompt_frames.index_copy_(0, slot, torch.where(valid_audio, eff_frames, old_frames))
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
        prefill_slot_mask = (slot_arange == slot[0]) & do_sample[0]

        lm_state.reset_rows(prefill_slot_mask, lm.UNGENERATED_ID)
        dec_mimi_state.reset_rows(prefill_slot_mask)
        has_spoken_text.masked_fill_(prefill_slot_mask, 0)
        trailing_silence_frames.masked_fill_(prefill_slot_mask, 0)

        raw_a_slot = audio_feature_slots[0:1].long()
        valid_a_slot = (raw_a_slot >= 0) & (raw_a_slot < feature_slots)
        a_slot = raw_a_slot.clamp(0, feature_slots - 1)
        sil_prompt = silence_user_codes.expand(1, ACTIVE_AUDIO_CODEBOOKS, MAX_USER_FRAMES)
        u_codes = torch.where(
            valid_a_slot.view(1, 1, 1),
            user_prompt_codes.index_select(0, a_slot),
            sil_prompt,
        )
        t_pre = torch.where(
            valid_a_slot,
            user_prompt_frames.index_select(0, a_slot).clamp(2, MAX_USER_FRAMES),
            torch.full((1,), 2, device=device, dtype=torch.int64),
        )

        # Construct static [1, 17, MAX_USER_FRAMES] causal prefill sequence (silent assistant + user speech).
        seq = torch.zeros((1, 1 + lm_cfg.n_q, MAX_USER_FRAMES), device=device, dtype=torch.int64)
        seq[:, :, 0] = lm.initial_tokens[:, :, 0]
        seq[:, 0, 1:] = TEXT_PAD_TOKEN_ID
        seq[:, 1, 1:] = silence_user_codes[:, 0, 0]
        seq[:, 2:9, 1] = AUDIO_CARDINALITY
        seq[:, 2:9, 2:] = silence_user_codes[:, 1:8, :]
        seq[:, 9, 1:] = u_codes[:, 0, : MAX_USER_FRAMES - 1]
        seq[:, 10:17, 1] = AUDIO_CARDINALITY
        seq[:, 10:17, 2:] = u_codes[:, 1:8, : MAX_USER_FRAMES - 2]

        _ = lm.forward_temporal_sequence(seq, lm_state, do_sample, slots=slot)

        # Rewind causal KV offset on `slot` to dynamic prompt frame `t_pre` (positions < t_pre have zero future leakage).
        lm_state.offsets.copy_(torch.where(prefill_slot_mask, t_pre, lm_state.offsets))
        slot_delay = lm_state.delay_cache.index_select(0, slot).clone()
        ct = slot_delay.shape[2]
        p_prev = ((t_pre - 1) % ct).view(1, 1, 1)
        p_curr = (t_pre % ct).view(1, 1, 1)

        slot_delay[:, :1, :].scatter_(
            2,
            p_curr,
            torch.full((1, 1, 1), TEXT_PAD_TOKEN_ID, device=device, dtype=torch.int64),
        )
        slot_delay[:, 1:9, :].scatter_(2, p_curr.expand(1, 8, 1), silence_user_codes)
        slot_delay[:, 2:9, :].scatter_(2, p_prev.expand(1, 7, 1), silence_user_codes[:, 1:8, :])

        u_prev_idx = (t_pre - 2).clamp(0, MAX_USER_FRAMES - 1).view(1, 1, 1).expand(1, 7, 1)
        u_prev_acous = u_codes[:, 1:8, :].gather(2, u_prev_idx)
        slot_delay[:, 10:17, :].scatter_(2, p_curr.expand(1, 7, 1), u_prev_acous)

        old_slot_delay = lm_state.delay_cache.index_select(0, slot)
        lm_state.delay_cache.index_copy_(
            0,
            slot,
            torch.where(do_sample.view(1, 1, 1), slot_delay, old_slot_delay),
        )

        # Execute final prompt frame `t_pre - 1` to sample the first assistant response frame.
        u_last_idx = (t_pre - 1).clamp(0, MAX_USER_FRAMES - 1).view(1, 1, 1).expand(1, 8, 1)
        u_last = u_codes.gather(2, u_last_idx)
        delayed_in = lm.prepare_step_input(u_last, lm_state, do_sample, slots=slot)
        h_last, text_logits = lm.forward_temporal_step(delayed_in, lm_state, do_sample, slots=slot)

        logits_f32 = text_logits.float()
        logits_f32[:, TEXT_EOS_TOKEN_ID] = -1e9
        logits_buf[0:1].copy_(logits_f32)

        prev_pending = request_pending_token.index_select(0, slot)
        request_pending_token.index_copy_(
            0,
            slot,
            torch.where(active, torch.full_like(prev_pending, -1), prev_pending),
        )
        n_tok = query_lengths[0:1].long().clamp_min(0)
        prev_consumed = req_state.consumed_tokens.index_select(0, slot)
        req_state.consumed_tokens.index_copy_(
            0,
            slot,
            torch.where(active, prev_consumed + n_tok, prev_consumed),
        )
        prepared_sampling()
        _sample_depformer_and_decode_pcm(
            h_last,
            slots=slot,
            active=do_sample,
            slot_active=prefill_slot_mask,
            slot_row_idx=zero_slot_row_idx,
            is_prefill=True,
        )

    def run_decode() -> None:
        slots = row_slot_ids.to(torch.int64).clamp(0, record_slots - 1)
        in_live = (
            (row_arange < live_rows[0].to(torch.int64))
            & (row_slot_ids >= 0)
            & (row_slot_ids < record_slots)
        )
        st = req_state.status.index_select(0, slots)
        gen = req_state.generation.index_select(0, slots)
        raw_active = in_live & (st == 1) & (gen == row_generations)

        match_bs = raw_active.unsqueeze(1) & (slots.unsqueeze(1) == slot_arange.unsqueeze(0))
        slot_active = match_bs.to(torch.int64).sum(dim=0) == 1
        slot_row_idx = match_bs.to(torch.int64).argmax(dim=0)
        active = raw_active & slot_active.index_select(0, slots)

        request_pending_token.masked_fill_(slot_active, -1)

        sil_batch = silence_user_codes.expand(max_active, -1, -1)
        delayed_in = lm.prepare_step_input(sil_batch, lm_state, active, slots=slots)
        h_last, text_logits = lm.forward_temporal_step(delayed_in, lm_state, active, slots=slots)

        batch_spoken = has_spoken_text.index_select(0, slots)
        batch_trail = trailing_silence_frames.index_select(0, slots)
        should_stop = active & (batch_spoken != 0) & (batch_trail >= _TRAILING_SILENCE_EOS_FRAMES)
        logits_f32 = torch.where(should_stop.unsqueeze(1), eos_only_logits, text_logits.float())
        logits_buf.copy_(logits_f32)

        req_state.consumed_tokens.copy_(
            torch.where(slot_active, req_state.consumed_tokens + 1, req_state.consumed_tokens)
        )
        prepared_sampling()
        _sample_depformer_and_decode_pcm(
            h_last,
            slots=slots,
            active=active,
            slot_active=slot_active,
            slot_row_idx=slot_row_idx,
            is_prefill=False,
        )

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
            inputs=("row_slot_ids", "row_generations", "live_rows"),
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

    admit_bufs.admission_count.zero_()
    admit_bufs.admission_slots.fill_(-1)
    run_init()
    req_state.generation.zero_()
    req_state.consumed_tokens.zero_()
    req_state.generated_tokens.zero_()
    req_state.pending_token.fill_(-1)
    req_state.status.zero_()
    req_state.error_code.zero_()
    req_state.seed.zero_()
    req_state.rng_counter.zero_()
    req_state.histogram.zero_()
    lm_state.reset_rows(all_slots_true, lm.UNGENERATED_ID)
    lm_state.dep_kv_scratch.zero_()
    dec_mimi_state.reset_rows(all_slots_true)
    enc_mimi_state.reset_rows(enc_true)
    has_spoken_text.zero_()
    trailing_silence_frames.zero_()
    user_prompt_codes.zero_()
    user_prompt_frames.fill_(2)
    audio_feature_slots.fill_(-1)
    audio_tensor.zero_()
    audio_pcm.zero_()
    audio_pcm_prefill.zero_()
    logits_buf.zero_()
    torch.cuda.synchronize(device)
    release_unused()

    inputs_map = {kind: c.text_inputs(kind) for kind in ("init", "restore", "snapshot", "resume", "prefill", "decode")}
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
        audio_input=c.audio_input_capacity(
            sample_rate=SAMPLE_RATE,
            channels=1,
            max_samples=MAX_REF_AUDIO_SAMPLES,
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
                languages=(),
                default_language="",
                supports_instructions=False,
                default_max_tokens_per_input_token=DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN,
                default_max_tokens_offset=DEFAULT_MAX_TOKENS_OFFSET,
            ),
        },
    )

    frontend = {
        "tokenizer": tokenizer_settings(
            {
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
                "pad_token": "<pad>",
            },
            encode_only=False,
        ),
        "eos_token_ids": [TEXT_EOS_TOKEN_ID],
    }
    assets = runtime_assets(snap)
    served_names = [RECIPE.served_model_name, "moshiko-pytorch-bf16"]
    if quantization == "mxfp8":
        served_names.append("moshiko-mxfp8")

    server_config = {
        "model_id": "kyutai/moshiko-pytorch-bf16",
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
        "mimi": mimi,
        "lm": lm,
    }
    zero_tensors = _state_zero_tensors(
        kv_pages,
        lm_state.temporal_kv,
        lm_state.dep_kv_scratch,
        enc_mimi_state.enc_conv_prevs,
        enc_mimi_state.enc_res_prevs,
        enc_mimi_state.enc_tr_kv,
        enc_mimi_state.downsample_prev,
        enc_mimi_state.upsample_partial,
        enc_mimi_state.dec_tr_kv,
        enc_mimi_state.dec_init_prev,
        enc_mimi_state.dec_convtr_partials,
        enc_mimi_state.dec_res_prevs,
        enc_mimi_state.dec_final_prev,
        dec_mimi_state.enc_conv_prevs,
        dec_mimi_state.enc_res_prevs,
        dec_mimi_state.enc_tr_kv,
        dec_mimi_state.downsample_prev,
        dec_mimi_state.upsample_partial,
        dec_mimi_state.dec_tr_kv,
        dec_mimi_state.dec_init_prev,
        dec_mimi_state.dec_convtr_partials,
        dec_mimi_state.dec_res_prevs,
        dec_mimi_state.dec_final_prev,
        user_prompt_codes,
        audio_tensor,
        audio_pcm,
        audio_pcm_prefill,
        logits_buf,
    )
    return PreparedModel(
        rebuild_weights=declare_weights(
            weights_roots,
            components=("mimi", "lm"),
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
            mimi,
            lm,
            req_state,
            admit_bufs,
            completion,
            prepared_admission,
            prepared_sampling,
            prepared_snapshot,
            prepared_audio_completion,
            enc_mimi_state,
            dec_mimi_state,
            lm_state,
            user_prompt_codes,
            user_prompt_frames,
            silence_user_codes,
            has_spoken_text,
            trailing_silence_frames,
            logits_buf,
            eos_only_logits,
            audio_live_rows,
            row_arange,
            slot_arange,
            zero_slot_row_idx,
            all_slots_true,
            enc_true,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
        ),
    )
