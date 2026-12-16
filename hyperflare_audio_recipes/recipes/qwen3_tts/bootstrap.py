# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Qwen3-TTS-12Hz-0.6B-Base cores."""

from __future__ import annotations

import hashlib
import os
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
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.model import PreparedModel

from .config import Qwen3TtsConfig
from .model import SpeakerEncoder, SpeechTokenizer12HzDecoder, TalkerModel, _build_rope_cache
from .recipe import LANGUAGES, MAX_REF_AUDIO_SAMPLES, PAGE_TOKENS, RECIPE, Qwen3TtsParameters


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for Qwen3-TTS-12Hz graph capture."""

    parameters: Qwen3TtsParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    prefill_chunk: int = 64
    max_context: int = 512
    max_active: int = 1


def prepare(
    snapshot: str | Path,
    config: PreparationConfig | None = None,
    *,
    progress=None,
    core_storage: Any = None,
) -> PreparedModel:
    """Load Qwen3-TTS-12Hz-0.6B-Base, capture CUDA graphs, and return a PreparedModel."""
    del progress
    config = config or PreparationConfig()
    snap = Path(snapshot)
    cfg = Qwen3TtsConfig.from_checkpoint(snap)
    device = torch.device(f"cuda:{config.device}")
    torch.cuda.set_device(device)
    max_active = config.max_active
    prefill_chunk = config.prefill_chunk
    max_ctx = config.max_context
    vocab = cfg.vocab_size
    samples_per_step = cfg.speech_decoder.upsample_rate  # 1920

    # Allocate state_pool as a runtime-sized STATE_ROWS allocation when core_storage is provided.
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
            (max_ctx // PAGE_TOKENS, 1024),
            torch.uint8,
            group="KV_PAGES",
            maximum=4096,
            units=max_ctx // PAGE_TOKENS,
        )
    else:
        state_pool = torch.zeros((max_active + 1, 512), device=device, dtype=torch.uint8)
        kv_pages = torch.zeros((max_ctx // PAGE_TOKENS, 1024), device=device, dtype=torch.uint8)

    talker = TalkerModel(cfg)
    talker.load_weights(snap / "model.safetensors")
    talker = talker.to(device=device, dtype=torch.bfloat16).eval()

    speaker_encoder = SpeakerEncoder(enc_dim=cfg.speaker_enc_dim, sample_rate=cfg.speaker_sample_rate)
    speaker_encoder.load_weights(snap / "model.safetensors")
    speaker_encoder = speaker_encoder.to(device=device, dtype=torch.bfloat16).eval()
    # Keep fixed STFT/mel filterbank buffers in float32 for accurate spectral extraction.
    speaker_encoder.dft_cos = speaker_encoder.dft_cos.float()
    speaker_encoder.dft_sin = speaker_encoder.dft_sin.float()
    speaker_encoder.mel_basis = speaker_encoder.mel_basis.float()

    decoder = SpeechTokenizer12HzDecoder(cfg.speech_decoder)
    decoder.load_weights(snap / "speech_tokenizer" / "model.safetensors")
    decoder = decoder.to(device=device, dtype=torch.float32).eval()

    # Precomputed RoPE caches and language lookup table on device.
    cos, sin = _build_rope_cache(max_ctx + 64, cfg.head_dim, cfg.rope_theta, device, torch.bfloat16)
    cp_cos, cp_sin = _build_rope_cache(
        32, cfg.code_predictor.head_dim, cfg.code_predictor.rope_theta, device, torch.bfloat16
    )
    language_ids = torch.tensor([lid for _, lid in cfg.languages], device=device, dtype=torch.long)
    with torch.no_grad():
        role_emb = talker.text_projection(
            talker.text_embedding(torch.tensor([[151644, 77091, 198]], device=device, dtype=torch.long))
        ).detach()  # [1, 3, 1024]
        tts_pad_embed = talker.text_projection(
            talker.text_embedding(torch.tensor([[151671]], device=device, dtype=torch.long))
        ).detach()  # [1, 1, 1024]
        tts_bos_embed = talker.text_projection(
            talker.text_embedding(torch.tensor([[151672]], device=device, dtype=torch.long))
        ).detach()  # [1, 1, 1024]
        codec_think_emb = talker.codec_embedding(
            torch.tensor([[2154, 2156]], device=device, dtype=torch.long)
        ).detach()  # [1, 2, 1024]
        codec_think_eos_emb = talker.codec_embedding(
            torch.tensor([[2157]], device=device, dtype=torch.long)
        ).detach()  # [1, 1, 1024]
        codec_pad_emb = talker.codec_embedding(
            torch.tensor([[2148]], device=device, dtype=torch.long)
        ).detach()  # [1, 1, 1024]
        codec_bos_emb = talker.codec_embedding(
            torch.tensor([[2149]], device=device, dtype=torch.long)
        ).detach()  # [1, 1, 1024]
    suppress_mask = torch.ones((1, vocab), device=device, dtype=torch.bool)
    suppress_mask[:, :2048] = False
    suppress_mask[:, cfg.codec_eos_token_id] = False
    vocoder_window = 16

    # Standard Helios AR runtime buffers.
    completion = CompletionOutputs.allocate((2, max_active, 24), device=device)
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
    language_indices = torch.zeros(max_active, device=device, dtype=torch.int32)
    audio_feature_slots = torch.zeros(max_active, device=device, dtype=torch.int32)
    page_tables = torch.zeros((max_active, max_ctx // PAGE_TOKENS), device=device, dtype=torch.int32)
    request_pending_token = req_state.pending_token

    # Reference audio encoder inputs and persistent speaker feature arena.
    feature_slots = max_active
    audio_tensor = torch.zeros((1, 1, MAX_REF_AUDIO_SAMPLES), device=device, dtype=torch.float32)
    audio_length = torch.full((1,), cfg.speaker_sample_rate, device=device, dtype=torch.int32)
    audio_feature_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_generation = torch.zeros(1, device=device, dtype=torch.int64)
    audio_live_rows = torch.ones(1, device=device, dtype=torch.int32)
    audio_features = torch.zeros((feature_slots, cfg.speaker_enc_dim), device=device, dtype=torch.bfloat16)

    # Audio output readback buffer [B, C, S] = [1, 1, 1920] float32.
    audio_pcm = torch.zeros((max_active, 1, samples_per_step), device=device, dtype=torch.float32)

    # Model-internal persistent state (KV cache, cursor, previous residual code embedding sum).
    kv_k = torch.zeros(
        (cfg.num_hidden_layers, max_active, cfg.num_key_value_heads, max_ctx, cfg.head_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    kv_v = torch.zeros(
        (cfg.num_hidden_layers, max_active, cfg.num_key_value_heads, max_ctx, cfg.head_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    pos_cursor = torch.zeros(max_active, device=device, dtype=torch.int64)
    decode_step = torch.zeros(max_active, device=device, dtype=torch.int64)
    trailing_text_ids = torch.full((max_ctx,), 151671, device=device, dtype=torch.long)
    code_ring = torch.zeros((max_active, 16, vocoder_window), device=device, dtype=torch.long)
    ring_len = torch.zeros(max_active, device=device, dtype=torch.int64)
    last_embed_sum = torch.zeros((max_active, 1, cfg.hidden_size), device=device, dtype=torch.bfloat16)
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

    def _emit_audio_from_hidden(h_last: torch.Tensor) -> None:
        """Predict 15 residual RVQ codes from sampled c0 + hidden state and decode 1920 PCM samples."""
        c0 = request_pending_token[0:1].clamp(0, 2047)
        c0_emb = talker.codec_embedding(c0).unsqueeze(1)
        c_res, emb_sum = talker.code_predictor.predict_residual(h_last, c0_emb, cp_cos, cp_sin)
        last_embed_sum[0:1].copy_(emb_sum)
        frame_codes = torch.cat([c0.unsqueeze(1), c_res], dim=-1)  # [1, 16]
        # Shift 16-frame vocoder ring buffer left by 1 and write new frame at the tail.
        code_ring[:, :, :-1].copy_(code_ring[:, :, 1:].clone())
        code_ring[:, :, -1].copy_(frame_codes)
        ring_len[0:1].copy_((ring_len[0:1] + 1).clamp(max=vocoder_window))
        pcm = decoder(code_ring, valid_len=ring_len[0:1])[:, :, -samples_per_step:]  # [1, 1, 1920]
        audio_pcm.copy_(pcm)
        # Write output_samples into CompletionRecord word 7 (0 if status == 2 EOS, else 1920).
        frame_idx = (frame_index & 1).long()  # [1]
        status = completion.records.index_select(0, frame_idx)[0, 0, 5]
        out_samples = torch.where(
            status == 2,
            torch.zeros_like(status),
            torch.full_like(status, samples_per_step),
        ).view(1)
        completion.records[:, 0, 7].index_copy_(0, frame_idx, out_samples)

    def run_init() -> None:
        req_state.consumed_tokens.zero_()
        req_state.generated_tokens.zero_()
        prepared_admission()
        pos_cursor.zero_()
        decode_step.zero_()
        trailing_text_ids.fill_(151671)
        code_ring.zero_()
        ring_len.zero_()
        last_embed_sum.zero_()
        kv_k.zero_()
        kv_v.zero_()
        audio_pcm.zero_()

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

    def run_audio_encode() -> None:
        emb = speaker_encoder(audio_tensor, audio_length)  # [1, 1024] bf16
        slot = audio_feature_slot[0:1].long().clamp(0, feature_slots - 1)
        audio_features.index_copy_(0, slot, emb)
        prepared_audio_completion()

    def run_prefill() -> None:
        # Build Qwen3-TTS 10-token dual-track prefill sequence and stash trailing text tokens.
        t_ids = token_ids.clamp(0, cfg.text_vocab_size - 1).long()  # [64]
        n_tok = query_lengths[0:1].long().clamp(1, prefill_chunk)  # [1]
        # Populate trailing_text_ids[0..n_tok-2] = t_ids[1..n_tok-1], [n_tok-1] = tts_eos (151673), rest tts_pad (151671).
        trailing_text_ids.fill_(151671)
        slot_idx = torch.arange(prefill_chunk - 1, device=device)
        src_tokens = t_ids[1:]  # [63]
        eos_val = torch.full_like(src_tokens, 151673)
        pad_val = torch.full_like(src_tokens, 151671)
        tr_vals = torch.where(
            slot_idx < (n_tok - 1),
            src_tokens,
            torch.where(slot_idx == (n_tok - 1), eos_val, pad_val),
        )
        trailing_text_ids[: prefill_chunk - 1].copy_(tr_vals)
        trailing_text_ids[prefill_chunk - 1 : prefill_chunk].copy_(
            torch.where(n_tok == prefill_chunk, torch.full((1,), 151673, device=device, dtype=torch.long), torch.full((1,), 151671, device=device, dtype=torch.long))
        )

        a_slot = audio_feature_slots[0:1].long().clamp(0, feature_slots - 1)
        l_idx = language_indices[0:1].clamp(0, len(cfg.languages) - 1).long()
        spk_emb = audio_features.index_select(0, a_slot).view(1, 1, -1)
        lang_emb = talker.codec_embedding(language_ids.index_select(0, l_idx)).view(1, 1, -1)
        first_text_emb = talker.text_projection(talker.text_embedding(t_ids[0:1])).view(1, 1, -1)

        codec_prefix = torch.cat([codec_think_emb, lang_emb, codec_think_eos_emb, spk_emb], dim=1)  # [1, 5, 1024]
        prefix_dual = tts_pad_embed.expand(1, 5, -1) + codec_prefix
        bos_dual = tts_bos_embed + codec_pad_emb
        first_dual = first_text_emb + codec_bos_emb
        x = torch.cat([role_emb, prefix_dual, bos_dual, first_dual], dim=1)  # [1, 10, 1024]

        for i, layer in enumerate(talker.layers):
            x = layer(x, cos, sin, kv_cache=(kv_k[i], kv_v[i]), pos_offset=0)
        h_last = talker.norm(x)[:, -1:, :]
        logits = talker.codec_head(h_last[:, 0, :]).float()
        logits.masked_fill_(suppress_mask, -1e9)
        logits_buf.copy_(logits)
        pos_cursor[0:1].fill_(10)
        decode_step.zero_()
        req_state.consumed_tokens[0:1].add_(query_lengths[0:1].long())
        prepared_sampling()
        _emit_audio_from_hidden(h_last)

    def run_decode() -> None:
        request_pending_token.fill_(-1)
        step = decode_step[0:1].clamp(0, max_ctx - 1)
        t_next_id = trailing_text_ids.index_select(0, step)
        t_next_emb = talker.text_projection(talker.text_embedding(t_next_id)).view(1, 1, -1)
        # last_embed_sum already contains c0_emb + sum(c1..c15); add trailing text embedding.
        x = last_embed_sum[0:1] + t_next_emb
        pos = pos_cursor[0:1].clamp(0, max_ctx - 1)
        c_step = cos.index_select(0, pos).view(1, 1, 1, cfg.head_dim)
        s_step = sin.index_select(0, pos).view(1, 1, 1, cfg.head_dim)
        idx = torch.arange(max_ctx, device=device)
        mask = (idx <= pos).view(1, 1, 1, max_ctx)
        for i, layer in enumerate(talker.layers):
            xn = layer.input_layernorm(x)
            q = layer.self_attn.q_proj(xn).view(1, 1, cfg.num_attention_heads, cfg.head_dim)
            k = layer.self_attn.k_proj(xn).view(1, 1, cfg.num_key_value_heads, cfg.head_dim)
            v = layer.self_attn.v_proj(xn).view(1, 1, cfg.num_key_value_heads, cfg.head_dim)
            q = layer.self_attn.q_norm(q).transpose(1, 2)
            k = layer.self_attn.k_norm(k).transpose(1, 2)
            v = v.transpose(1, 2)
            from .model import _apply_rope
            q, k = _apply_rope(q, k, c_step, s_step)
            kv_k[i, 0].index_copy_(1, pos, k[0])
            kv_v[i, 0].index_copy_(1, pos, v[0])
            k_all = kv_k[i, :, :, :max_ctx, :].repeat_interleave(
                cfg.num_attention_heads // cfg.num_key_value_heads, dim=1
            )
            v_all = kv_v[i, :, :, :max_ctx, :].repeat_interleave(
                cfg.num_attention_heads // cfg.num_key_value_heads, dim=1
            )
            attn_out = torch.nn.functional.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, cfg.num_attention_heads * cfg.head_dim)
            x = x + layer.self_attn.o_proj(attn_out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        h = talker.norm(x)
        logits = talker.codec_head(h[:, 0, :]).float()
        logits.masked_fill_(suppress_mask, -1e9)
        logits_buf.copy_(logits)
        pos_cursor[0:1].copy_((pos + 1).clamp(max=max_ctx - 1))
        decode_step[0:1].copy_((step + 1).clamp(max=max_ctx - 1))
        req_state.consumed_tokens[0:1].add_(1)
        prepared_sampling()
        _emit_audio_from_hidden(h)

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
        "language_indices": language_indices,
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
        "language_indices",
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
    signatures = {
        "init": GraphSignature(kind="init", batch_capacity=max_active, token_capacity=1, inputs=init_inputs),
        "restore": GraphSignature(kind="restore", batch_capacity=max_active, token_capacity=1, inputs=init_inputs),
        "snapshot": GraphSignature(kind="snapshot", batch_capacity=max_active, token_capacity=1, inputs=("row_slot_ids", "row_generations", "live_rows")),
        "resume": GraphSignature(kind="resume", batch_capacity=max_active, token_capacity=1, inputs=("row_slot_ids", "row_generations", "live_rows"), output_bindings=audio_rb),
        "audio_encode": GraphSignature(
            kind="audio_encode",
            batch_capacity=1,
            token_capacity=1,
            inputs=audio_encode_inputs,
        ),
        "prefill_64": GraphSignature(
            kind="prefill",
            batch_capacity=max_active,
            token_capacity=prefill_chunk,
            inputs=prefill_inputs,
            output_bindings=audio_rb,
        ),
        "decode_1": GraphSignature(
            kind="decode",
            batch_capacity=max_active,
            token_capacity=1,
            inputs=decode_inputs,
            output_bindings=audio_rb,
        ),
    }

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

    def run_snapshot() -> None:
        prepared_snapshot()

    stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()
    graphs_map: dict[str, torch.cuda.CUDAGraph] = {}
    with torch.no_grad(), torch.cuda.stream(stream):
        for name, fn in (
            ("init", run_init),
            ("restore", run_init),
            ("snapshot", run_snapshot),
            ("resume", run_decode),
            ("audio_encode", run_audio_encode),
            ("prefill_64", run_prefill),
            ("decode_1", run_decode),
        ):
            # Warmup before capture so cuBLAS/cuDNN/Triton workspaces are allocated.
            fn()
            stream.synchronize()
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(g, pool=pool, stream=stream):
                fn()
            g.instantiate()
            stream.synchronize()
            graphs_map[name] = g

    inputs_map = {kind: c.text_inputs(kind) for kind in ("init", "restore", "snapshot", "resume", "prefill", "decode")}
    inputs_map["audio_encode"] = c.audio_encode_inputs(audio_encode_inputs)
    continuation = c.state_view("state_pool", 64 * 8)
    pending = c.state_view("request_pending_token", 8)
    audio_out_prefill = [dict(buffer="audio_pcm", kind=p.AUDIO_PCM_F32, rate_hz=24000, default_variant=False)]
    audio_out_decode = [dict(buffer="audio_pcm", kind=p.AUDIO_PCM_F32, rate_hz=24000, default_variant=True)]
    graphs = c.graph_contracts(
        signatures,
        inputs_map,
        continuation=continuation,
        pending=pending,
        outputs={"prefill_64": audio_out_prefill, "resume": audio_out_prefill, "decode_1": audio_out_decode},
    )
    regions = [
        dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
        c.history_region(buffers, "kv_pages", kv_pages, p.PAGED_KEY_VALUE),
    ]
    model_contract = c.model_contract(
        vocabulary=vocab,
        input_vocabulary=cfg.text_vocab_size,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        regions=regions,
        graphs=graphs,
        audio_input=dict(
            feature_slots=feature_slots,
            sample_rate=cfg.speaker_sample_rate,
            channels=1,
            max_samples=MAX_REF_AUDIO_SAMPLES,
            supports_ref_text=False,
        ),
        frontend=dict(
            tools=None,
            reasoning=None,
            image_preparation=None,
            image_layout=None,
            position_dimensions=0,
            rejected_tokens=[],
            assistant_marker="",
            message_end_markers=[],
            prefix_boundary=None,
            image_tokens=None,
            speech=c.speech_frontend(
                languages=LANGUAGES,
                default_language="english",
                supports_instructions=False,
            ),
        ),
    )

    server_config = {
        "model_id": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "served_names": [RECIPE.served_model_name],
        "identity": hashlib.sha256(b"qwen3-tts-12hz-0.6b-base").hexdigest(),
        "model_contract": model_contract,
        "max_sequence_tokens": max_ctx,
        "prefill_chunk_size": prefill_chunk,
        "pages": max_ctx // PAGE_TOKENS,
        "state_rows": max_active,
        "snapshots": 0,
        "page_tokens": PAGE_TOKENS,
        "frontend": {
            "prompt_encoder": "PROMPT_JINJA",
            "eos_token_ids": [cfg.codec_eos_token_id],
            "tokenizer": {
                "bos_token": "",
                "eos_token": "",
            },
        },
        "sampling_defaults": {
            "seed": 0,
            "temperature": 0.9,
            "top_k": 50,
            "top_p": 1.0,
            "min_p": 0.0,
            "repetition_penalty": 1.05,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        },
    }

    class _Session:
        def close(self) -> None:
            pass

    return PreparedModel(
        device=config.device,
        graphs=graphs_map,
        buffers=buffers,
        signatures=signatures,
        max_active=max_active,
        server_config=server_config,
        memory_report={"pages": max_ctx // PAGE_TOKENS, "free_device_bytes": 0},
        session=_Session(),
        resources=(
            talker,
            speaker_encoder,
            decoder,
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
            decode_step,
            trailing_text_ids,
            code_ring,
            ring_len,
            last_embed_sum,
            logits_buf,
            cos,
            sin,
            cp_cos,
            cp_sin,
            language_ids,
            role_emb,
            tts_pad_embed,
            tts_bos_embed,
            codec_think_emb,
            codec_think_eos_emb,
            codec_pad_emb,
            codec_bos_emb,
            suppress_mask,
        ),
    )
