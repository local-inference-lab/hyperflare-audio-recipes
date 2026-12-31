# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Qwen3-TTS-12Hz-0.6B-Base and 1.7B-Base cores."""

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
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import (
    prepare_frontend,
    verified_file_asset,
    verified_text_asset,
)
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tensor_metadata import record_numeric_tensor
from safetensors import safe_open

from .config import Qwen3TtsConfig
from .model import (
    SpeakerEncoder,
    SpeechTokenizer12HzDecoder,
    SpeechTokenizer12HzEncoder,
    TalkerModel,
    _build_rope_cache,
)
from .recipe import (
    DEFAULT_MAX_TOKENS_OFFSET,
    DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN,
    LANGUAGES,
    MAX_REF_AUDIO_SAMPLES,
    PAGE_TOKENS,
    PRESET_DIALECT_IDS,
    PRESET_MAGIC_I16,
    PRESET_SPEAKERS,
    RECIPE,
    Qwen3TtsParameters,
)

# Speech endpoints tokenize spoken text directly through the frontend tokenizer;
# PROMPT_JINJA cores still require a valid chat_template asset in core metadata.
_SPEECH_CHAT_TEMPLATE = "{{- messages[0].content if messages else '' -}}"
_PRESET_BUNDLE_PATH = Path(__file__).resolve().parent / "preset_speakers_1b7.safetensors"


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for Qwen3-TTS-12Hz graph capture."""

    parameters: Qwen3TtsParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    prefill_chunk: int = 512
    max_context: int = 512
    max_active: int = 1
    max_ref_audio_samples: int = MAX_REF_AUDIO_SAMPLES
    enable_icl: bool = True
    model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    served_model_name: str = RECIPE.served_model_name

    def __post_init__(self) -> None:
        if self.prefill_chunk <= 0 or self.max_context < PAGE_TOKENS or self.max_context % PAGE_TOKENS != 0:
            raise ValueError("max_context must be a positive multiple of PAGE_TOKENS and prefill_chunk positive")
        if self.prefill_chunk > self.max_context:
            raise ValueError("prefill_chunk must not exceed max_context")
        if self.max_active != 1:
            raise ValueError("Qwen3-TTS preparation requires max_active == 1")
        if self.max_ref_audio_samples < 1_920 or self.max_ref_audio_samples % 1_920 != 0:
            raise ValueError("max_ref_audio_samples must be a positive multiple of 1920")


def runtime_assets(snapshot: str | Path) -> dict[str, dict[str, str]]:
    """Build verified tokenizer and chat-template serving assets without modifying snapshot files.

    Upstream ``Qwen/Qwen3-TTS-12Hz-*-Base`` publishes ``vocab.json``, ``merges.txt``,
    and ``tokenizer_config.json`` without ``tokenizer.json`` or ``chat_template.jinja``.
    Prepending an isolated ``\\n`` pre-tokenizer split keeps ``vocab_size`` unchanged while
    preventing BPE merges across Helios's ``instructions\\nref_text\\ninput`` line boundaries.
    """
    snap = Path(snapshot)
    if (snap / "vocab.json").is_file() and (snap / "merges.txt").is_file():
        from tokenizers import pre_tokenizers
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, use_fast=True)
        bt = tok.backend_tokenizer
        if bt.pre_tokenizer is not None:
            bt.pre_tokenizer = pre_tokenizers.Sequence(
                [pre_tokenizers.Split("\n", behavior="isolated"), bt.pre_tokenizer]
            )
        tokenizer_asset = verified_text_asset(bt.to_str())
    elif (snap / "tokenizer.json").is_file():
        tokenizer_asset = verified_file_asset(snap / "tokenizer.json")
    else:
        raise FileNotFoundError(
            f"Qwen3-TTS snapshot {snap} requires vocab.json + merges.txt or tokenizer.json"
        )
    if (snap / "chat_template.jinja").is_file():
        template_asset = verified_file_asset(snap / "chat_template.jinja")
    else:
        template_asset = verified_text_asset(_SPEECH_CHAT_TEMPLATE)
    return {
        "tokenizer": tokenizer_asset,
        "chat_template": template_asset,
    }


def _materialize_module_on_device(
    module: torch.nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
    weight_buffers: tuple[str, ...] = (),
    float32_buffers: tuple[str, ...] = (),
) -> int:
    """Copy CPU module parameters and declared buffers into persistent device storage."""
    allocated = 0
    weight_buffer_set = frozenset(weight_buffers)
    float32_buffer_set = frozenset(float32_buffers)
    for param in module.parameters():
        dst = persistent_empty(param.shape, dtype, device)
        dst.copy_(param.data)
        param.data = dst
        allocated += dst.numel() * dst.element_size()
    for submod_prefix, submod in module.named_modules():
        for buf_name, buf in list(submod._buffers.items()):
            if buf is None:
                continue
            full_name = f"{submod_prefix}.{buf_name}" if submod_prefix else buf_name
            if full_name in weight_buffer_set:
                dst = persistent_empty(buf.shape, dtype, device)
                dst.copy_(buf)
                submod._buffers[buf_name] = dst
                allocated += dst.numel() * dst.element_size()
            else:
                if buf.dtype in (torch.bool, torch.int32, torch.int64, torch.uint8):
                    target_dtype = buf.dtype
                elif full_name in float32_buffer_set:
                    target_dtype = torch.float32
                else:
                    target_dtype = dtype
                moved = persistent_empty(buf.shape, target_dtype, device)
                moved.copy_(buf)
                record_numeric_tensor(moved)
                submod._buffers[buf_name] = moved
    module.eval().requires_grad_(False)
    return allocated


def _record_numeric_buffers(*items: Any) -> None:
    """Register non-weight numeric tensors so integer/bool values are never treated as opaque pointers."""
    for item in items:
        if isinstance(item, torch.Tensor):
            record_numeric_tensor(item)
        elif hasattr(item, "__dataclass_fields__"):
            for f in fields(item):
                val = getattr(item, f.name)
                if isinstance(val, torch.Tensor):
                    record_numeric_tensor(val)


def _load_preset_speaker_table(enc_dim: int, device: torch.device) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Load the 9 CustomVoice [2048] BF16 preset speaker vectors when preparing a 1.7B core."""
    magic = torch.tensor(PRESET_MAGIC_I16, device=device, dtype=torch.long)
    dialects = torch.tensor(PRESET_DIALECT_IDS, device=device, dtype=torch.long)
    if enc_dim != 2048 or not _PRESET_BUNDLE_PATH.is_file():
        return None, dialects, magic
    rows = []
    with safe_open(str(_PRESET_BUNDLE_PATH), framework="pt", device="cpu") as f:
        if not all(name in f.keys() for name in PRESET_SPEAKERS):  # noqa: SIM118
            return None, dialects, magic
        for name in PRESET_SPEAKERS:
            t = f.get_tensor(name).to(torch.bfloat16).view(1, enc_dim)
            rows.append(t)
    stacked = torch.cat(rows, dim=0)
    dst = persistent_empty(stacked.shape, torch.bfloat16, device)
    dst.copy_(stacked)
    record_numeric_tensor(dst)
    return dst, dialects, magic


def _session_identity(snap: Path, config: PreparationConfig, *, has_icl: bool, has_presets: bool) -> str:
    cfg_bytes = (snap / "config.json").read_bytes()
    payload = {
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "prefill_chunk": config.prefill_chunk,
        "max_context": config.max_context,
        "max_active": config.max_active,
        "max_ref_audio_samples": config.max_ref_audio_samples,
        "has_icl": has_icl,
        "has_presets": has_presets,
        "contract": "qwen3_tts.v3",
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
    """Load Qwen3-TTS-12Hz inside CoreStorage, capture CUDA graphs, and return a PreparedModel."""
    config = config or PreparationConfig()
    snap = Path(snapshot).resolve()
    cfg = Qwen3TtsConfig.from_checkpoint(snap)
    device = torch.device(f"cuda:{config.device}")
    torch.cuda.set_device(device)
    max_active = config.max_active
    prefill_chunk = config.prefill_chunk
    max_ctx = config.max_context
    max_ref_samples = config.max_ref_audio_samples
    vocab = cfg.vocab_size
    samples_per_step = cfg.speech_decoder.upsample_rate  # 1920
    max_ref_frames = max_ref_samples // samples_per_step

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

    st_weights_path = snap / "speech_tokenizer" / "model.safetensors"
    use_icl = (
        bool(config.enable_icl)
        and cfg.speech_encoder is not None
        and SpeechTokenizer12HzEncoder.has_weights(st_weights_path)
        and (prefill_chunk + 16 + max_ref_frames) <= max_ctx
    )

    transient_ctx = core_storage.transient if core_storage is not None else nullcontext
    weights_bytes = 0
    speech_encoder: SpeechTokenizer12HzEncoder | None = None
    with transient_ctx():
        talker = TalkerModel(cfg)
        talker.load_weights(snap / "model.safetensors")
        weights_bytes += _materialize_module_on_device(talker, device=device, dtype=torch.bfloat16)

        speaker_encoder = SpeakerEncoder(enc_dim=cfg.speaker_enc_dim, sample_rate=cfg.speaker_sample_rate)
        speaker_encoder.load_weights(snap / "model.safetensors")
        weights_bytes += _materialize_module_on_device(
            speaker_encoder,
            device=device,
            dtype=torch.bfloat16,
            float32_buffers=("dft_cos", "dft_sin", "mel_basis"),
        )

        decoder = SpeechTokenizer12HzDecoder(cfg.speech_decoder)
        decoder.load_weights(st_weights_path)
        weights_bytes += _materialize_module_on_device(
            decoder,
            device=device,
            dtype=torch.float32,
            weight_buffers=("rvq_first_codebook", "rvq_rest_codebooks"),
            float32_buffers=("rope_cos", "rope_sin"),
        )

        if use_icl and cfg.speech_encoder is not None:
            speech_encoder = SpeechTokenizer12HzEncoder(
                cfg.speech_encoder,
                max_frames_25hz=max(1024, 2 * max_ref_frames + 32),
            )
            speech_encoder.load_weights(st_weights_path)
            weights_bytes += _materialize_module_on_device(
                speech_encoder,
                device=device,
                dtype=torch.float32,
                weight_buffers=("sem_embed", "acous_embeds"),
                float32_buffers=("rope_cos", "rope_sin"),
            )
    release_unused()

    preset_spk_embeds, preset_dialect_ids, preset_magic = _load_preset_speaker_table(cfg.speaker_enc_dim, device)
    has_presets = preset_spk_embeds is not None

    # Precomputed RoPE caches and language lookup table on device.
    cos, sin = _build_rope_cache(max_ctx + 64, cfg.head_dim, cfg.rope_theta, device, torch.bfloat16)
    cp_cos, cp_sin = _build_rope_cache(
        32, cfg.code_predictor.head_dim, cfg.code_predictor.rope_theta, device, torch.bfloat16
    )
    language_ids = torch.tensor([lid for _, lid in cfg.languages], device=device, dtype=torch.long)
    role_emb = talker.text_projection(
        talker.text_embedding(torch.tensor([[151644, 77091, 198]], device=device, dtype=torch.long))
    ).detach().clone()  # [1, 3, H]
    tts_pad_embed = talker.text_projection(
        talker.text_embedding(torch.tensor([[151671]], device=device, dtype=torch.long))
    ).detach().clone()  # [1, 1, H]
    tts_bos_embed = talker.text_projection(
        talker.text_embedding(torch.tensor([[151672]], device=device, dtype=torch.long))
    ).detach().clone()  # [1, 1, H]
    codec_think_emb = talker.codec_embedding(
        torch.tensor([[2154, 2156]], device=device, dtype=torch.long)
    ).detach().clone()  # [1, 2, H]
    codec_think_eos_emb = talker.codec_embedding(
        torch.tensor([[2157]], device=device, dtype=torch.long)
    ).detach().clone()  # [1, 1, H]
    codec_pad_emb = talker.codec_embedding(
        torch.tensor([[2148]], device=device, dtype=torch.long)
    ).detach().clone()  # [1, 1, H]
    codec_bos_emb = talker.codec_embedding(
        torch.tensor([[2149]], device=device, dtype=torch.long)
    ).detach().clone()  # [1, 1, H]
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

    # Reference audio encoder inputs and persistent speaker/prosody feature arenas.
    feature_slots = max_active
    audio_tensor = torch.zeros((1, 1, max_ref_samples), device=device, dtype=torch.float32)
    audio_length = torch.full((1,), cfg.speaker_sample_rate, device=device, dtype=torch.int32)
    audio_feature_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_generation = torch.zeros(1, device=device, dtype=torch.int64)
    audio_live_rows = torch.ones(1, device=device, dtype=torch.int32)
    audio_features = torch.zeros((feature_slots, cfg.speaker_enc_dim), device=device, dtype=torch.bfloat16)
    audio_is_preset = torch.zeros(feature_slots, device=device, dtype=torch.int64)
    audio_dialect_id = torch.zeros(feature_slots, device=device, dtype=torch.int64)

    eff_max_ref_frames = max_ref_frames if speech_encoder is not None else 1
    audio_ref_codes = torch.zeros((feature_slots, 16, eff_max_ref_frames), device=device, dtype=torch.long)
    audio_ref_codec_embeds = torch.zeros(
        (feature_slots, eff_max_ref_frames, cfg.hidden_size), device=device, dtype=torch.bfloat16
    )
    audio_ref_code_len = torch.zeros(feature_slots, device=device, dtype=torch.int64)

    # Audio output readback buffer [B, C, S] = [1, 1, 1920] float32.
    audio_pcm = torch.zeros((max_active, 1, samples_per_step), device=device, dtype=torch.float32)

    # Model-internal persistent state (KV cache, cursor, previous primary + residual code embedding sum).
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
        cos,
        sin,
        cp_cos,
        cp_sin,
        language_ids,
        preset_dialect_ids,
        preset_magic,
        role_emb,
        tts_pad_embed,
        tts_bos_embed,
        codec_think_emb,
        codec_think_eos_emb,
        codec_pad_emb,
        codec_bos_emb,
        suppress_mask,
        req_state,
        admit_bufs,
        prepared_admission.errors,
        audio_live_rows,
        audio_is_preset,
        audio_dialect_id,
        audio_ref_codes,
        audio_ref_code_len,
        pos_cursor,
        decode_step,
        trailing_text_ids,
        code_ring,
        ring_len,
    )

    max_inst_len = min(prefill_chunk + 6, max(16, max_ctx - 10 - (max_ref_frames if speech_encoder is not None else 0)))
    max_talker_prefill = min(
        max_ctx,
        max_inst_len + 10 + (max_ref_frames if speech_encoder is not None else 0),
    )

    def _emit_audio_from_hidden(h_last: torch.Tensor) -> None:
        """Predict 15 residual RVQ codes from sampled c0 + hidden state and decode 1920 PCM samples."""
        c0 = request_pending_token[0:1].clamp(0, 2047)
        c0_emb = talker.codec_embedding(c0).unsqueeze(1)
        c_res, emb_sum = talker.code_predictor.predict_residual(h_last, c0_emb, cp_cos, cp_sin)
        last_embed_sum[0:1].copy_(c0_emb + emb_sum)
        frame_codes = torch.cat([c0.unsqueeze(1), c_res], dim=-1)  # [1, 16]
        # Shift 16-frame vocoder ring buffer left by 1 and write new frame at the tail.
        code_ring[:, :, :-1].copy_(code_ring[:, :, 1:].clone())
        code_ring[:, :, -1].copy_(frame_codes)
        ring_len[0:1].copy_((ring_len[0:1] + 1).clamp(max=vocoder_window))
        pcm = decoder(code_ring, valid_len=ring_len[0:1])[:, :, -samples_per_step:]  # [1, 1, 1920]
        audio_pcm.copy_(pcm)
        # Write output_samples into CompletionRecord word 7 (0 if status == 2 EOS, else 1920).
        frame_idx = (frame_index & 1).long()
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

    def run_audio_encode() -> None:
        slot = audio_feature_slot[0:1].long().clamp(0, feature_slots - 1)
        ecapa_emb = speaker_encoder(audio_tensor, audio_length)  # [1, enc_dim] bf16

        if preset_spk_embeds is not None:
            s16 = (audio_tensor[0, 0, :8] * 32768.0).round().long()
            magic_ok = ((s16[:7] - preset_magic).abs() <= 1).all() & (audio_length[0].long() >= 16)
            raw_idx = (-s16[7] - 101 + 2) // 4
            is_preset = (magic_ok & (raw_idx >= 0) & (raw_idx < len(PRESET_SPEAKERS))).view(1)
            p_idx = raw_idx.clamp(0, len(PRESET_SPEAKERS) - 1).view(1)
            p_emb = preset_spk_embeds.index_select(0, p_idx)
            emb = torch.where(is_preset.view(1, 1), p_emb, ecapa_emb)
            dialect_val = torch.where(is_preset, preset_dialect_ids.index_select(0, p_idx), torch.zeros_like(p_idx))
            audio_is_preset.index_copy_(0, slot, is_preset.long())
            audio_dialect_id.index_copy_(0, slot, dialect_val)
        else:
            is_preset = torch.zeros(1, device=device, dtype=torch.bool)
            emb = ecapa_emb
            audio_is_preset.index_copy_(0, slot, torch.zeros(1, device=device, dtype=torch.long))
            audio_dialect_id.index_copy_(0, slot, torch.zeros(1, device=device, dtype=torch.long))

        audio_features.index_copy_(0, slot, emb)

        if speech_encoder is not None:
            s_idx = torch.arange(max_ref_samples, device=device, dtype=torch.long).view(1, 1, max_ref_samples)
            valid_samples = audio_length[0:1].long().clamp(16, max_ref_samples).view(1, 1, 1)
            pcm_masked = torch.where(s_idx < valid_samples, audio_tensor, torch.zeros_like(audio_tensor))
            codes = speech_encoder(pcm_masked)  # [1, 16, max_ref_frames]
            codec_embs = talker.code_predictor.embed_codes_sum(talker.codec_embedding, codes)
            # Include 6 trailing zero-padded silence frames (~0.48 s) so ICL generation does not
            # continue an unfinished final reference phoneme.
            raw_frames = ((audio_length[0:1].long() + samples_per_step - 1) // samples_per_step + 6).clamp(
                1, max_ref_frames
            )
            ref_len = torch.where(is_preset, torch.zeros_like(raw_frames), raw_frames)
            audio_ref_codes.index_copy_(0, slot, codes)
            audio_ref_codec_embeds.index_copy_(0, slot, codec_embs)
            audio_ref_code_len.index_copy_(0, slot, ref_len)

        prepared_audio_completion()

    def run_prefill() -> None:
        t_ids = token_ids.clamp(0, cfg.text_vocab_size - 1).long()
        n_tok = query_lengths[0:1].long().clamp(1, prefill_chunk)
        t_idx = torch.arange(prefill_chunk, device=device, dtype=torch.long)
        valid_tok = t_idx < n_tok
        zero_1 = torch.zeros(1, device=device, dtype=torch.long)

        a_slot = audio_feature_slots[0:1].long().clamp(0, feature_slots - 1)
        slot_preset = audio_is_preset.index_select(0, a_slot)  # [1]
        slot_dialect = audio_dialect_id.index_select(0, a_slot)  # [1]
        slot_ref_len = audio_ref_code_len.index_select(0, a_slot)  # [1]

        # Parse optional `instructions` and `ref_text` segments from `t_ids[:n_tok]`:
        # 1) Explicit ChatML `<|im_start|>user\n{inst}<|im_end|>\n...` (`t_ids[0] == 151644`).
        is_chatml_inst = t_ids[0:1] == 151644
        im_end_hits = (t_ids == 151645) & valid_tok
        has_im_end = im_end_hits.any().view(1)
        im_end_pos = torch.where(
            has_im_end,
            torch.where(im_end_hits, t_idx, prefill_chunk).amin().view(1),
            zero_1,
        )
        after_im_end_idx = (im_end_pos + 1).clamp(0, prefill_chunk - 1)
        has_nl_after_im_end = (t_ids.index_select(0, after_im_end_idx) == 198) & ((im_end_pos + 1) < n_tok)
        chatml_inst_end = torch.where(has_nl_after_im_end, im_end_pos + 2, im_end_pos + 1)

        rem_nl_hits = (t_ids == 198) & valid_tok & (t_idx >= chatml_inst_end)
        has_rem_nl = rem_nl_hits.any().view(1)
        rem_nl_pos = torch.where(
            has_rem_nl,
            torch.where(rem_nl_hits, t_idx, prefill_chunk).amin().view(1),
            chatml_inst_end,
        )

        # 2) Plain Helios `\n`-joined lines (`{inst}\n{ref_text}\n{input}` or `{prefix}\n{input}`).
        nl_hits = (t_ids == 198) & valid_tok
        nl_count = nl_hits.long().sum().view(1)
        nl1_pos = torch.where(
            nl_count >= 1,
            torch.where(nl_hits, t_idx, prefill_chunk).amin().view(1),
            zero_1,
        )
        nl2_hits = nl_hits & (t_idx > nl1_pos)
        nl2_pos = torch.where(
            nl_count >= 2,
            torch.where(nl2_hits, t_idx, prefill_chunk).amin().view(1),
            zero_1,
        )
        has_plain_inst = (nl_count >= 2) | ((nl_count == 1) & (slot_preset == 1))
        has_plain_ref = (slot_preset == 0) & (slot_ref_len > 0) & (nl_count >= 1)
        plain_ref_start = torch.where(nl_count >= 2, nl1_pos + 1, zero_1)
        plain_ref_end = torch.where(nl_count >= 2, nl2_pos, nl1_pos)
        plain_tgt_start = torch.where(
            nl_count >= 2,
            nl2_pos + 1,
            torch.where(nl_count == 1, nl1_pos + 1, zero_1),
        )

        has_inst = torch.where(is_chatml_inst, has_im_end, has_plain_inst)
        inst_len = torch.where(
            ~has_inst,
            zero_1,
            torch.where(is_chatml_inst, chatml_inst_end, nl1_pos + 5),
        ).clamp(0, max_inst_len)

        has_ref = torch.where(
            is_chatml_inst,
            has_rem_nl & (slot_preset == 0) & (slot_ref_len > 0),
            has_plain_ref,
        )
        if speech_encoder is None:
            has_ref = torch.zeros_like(has_ref)

        ref_start = torch.where(is_chatml_inst, chatml_inst_end, plain_ref_start)
        ref_end = torch.where(is_chatml_inst, rem_nl_pos, plain_ref_end)
        ref_text_len = torch.where(has_ref, (ref_end - ref_start).clamp(min=0), zero_1)

        tgt_start = torch.where(
            is_chatml_inst,
            torch.where(has_rem_nl, rem_nl_pos + 1, chatml_inst_end),
            plain_tgt_start,
        ).clamp(0, prefill_chunk - 1)
        tgt_len = (n_tok - tgt_start).clamp(min=1)

        # Build `inst_tok_ids` [max_inst_len]: `<|im_start|>user\n{inst}<|im_end|>\n`.
        inst_pos = torch.arange(max_inst_len, device=device, dtype=torch.long)
        chatml_tok = t_ids.index_select(0, inst_pos.clamp(0, prefill_chunk - 1))
        plain_body_tok = t_ids.index_select(0, (inst_pos - 3).clamp(0, prefill_chunk - 1))
        plain_wrapped_tok = torch.where(
            inst_pos == 0,
            torch.full_like(inst_pos, 151644),
            torch.where(
                inst_pos == 1,
                torch.full_like(inst_pos, 872),
                torch.where(
                    inst_pos == 2,
                    torch.full_like(inst_pos, 198),
                    torch.where(
                        inst_pos < (nl1_pos + 3),
                        plain_body_tok,
                        torch.where(
                            inst_pos == (nl1_pos + 3),
                            torch.full_like(inst_pos, 151645),
                            torch.full_like(inst_pos, 198),
                        ),
                    ),
                ),
            ),
        )
        inst_tok_ids = torch.where(is_chatml_inst, chatml_tok, plain_wrapped_tok)
        inst_emb = talker.text_projection(talker.text_embedding(inst_tok_ids.unsqueeze(0)))  # [1, max_inst_len, H]

        # Build unified `combined_text_ids` = [ref_text_ids, target_text_ids, tts_eos (151673), tts_pad (151671)...]
        comb_cap = max_ctx + eff_max_ref_frames + 2
        c_idx = torch.arange(comb_cap, device=device, dtype=torch.long)
        ref_gather = t_ids.index_select(0, (ref_start + c_idx).clamp(0, prefill_chunk - 1))
        tgt_gather = t_ids.index_select(0, (tgt_start + (c_idx - ref_text_len)).clamp(0, prefill_chunk - 1))
        total_text = ref_text_len + tgt_len
        combined_text_ids = torch.where(
            c_idx < ref_text_len,
            ref_gather,
            torch.where(
                c_idx < total_text,
                tgt_gather,
                torch.where(
                    c_idx == total_text,
                    torch.full_like(c_idx, 151673),
                    torch.full_like(c_idx, 151671),
                ),
            ),
        )

        eff_ref_code_len = torch.where(has_ref, slot_ref_len, zero_1).clamp(0, eff_max_ref_frames)
        t_codec = 1 + eff_ref_code_len  # [1] in 1 .. 1 + eff_max_ref_frames

        # Populate `trailing_text_ids` [max_ctx] = combined_text_ids[t_codec : t_codec + max_ctx].
        tr_idx = (t_codec + torch.arange(max_ctx, device=device, dtype=torch.long)).clamp(0, comb_cap - 1)
        trailing_text_ids.copy_(combined_text_ids.index_select(0, tr_idx))

        # Build fixed 9-token Talker role + codec header (with dialect override on Chinese presets).
        l_idx = language_indices[0:1].clamp(0, len(cfg.languages) - 1).long()
        base_lang_id = language_ids.index_select(0, l_idx)
        eff_lang_id = torch.where((l_idx == 0) & (slot_dialect > 0), slot_dialect, base_lang_id)
        spk_emb = audio_features.index_select(0, a_slot).view(1, 1, -1)
        lang_emb = talker.codec_embedding(eff_lang_id).view(1, 1, -1)
        codec_prefix = torch.cat([codec_think_emb, lang_emb, codec_think_eos_emb, spk_emb], dim=1)  # [1, 5, H]
        prefix_dual = tts_pad_embed.expand(1, 5, -1) + codec_prefix
        bos_dual = tts_bos_embed + codec_pad_emb
        fixed_header_emb = torch.cat([role_emb, prefix_dual, bos_dual], dim=1)  # [1, 9, H]

        # Build dual-track body [1, 1 + eff_max_ref_frames, H]:
        # combined_text_emb[:1+eff_max_ref_frames] + [codec_bos_emb, slot_ref_codec_embeds]
        body_cap = 1 + eff_max_ref_frames
        body_text_emb = talker.text_projection(
            talker.text_embedding(combined_text_ids[:body_cap].unsqueeze(0))
        )
        slot_ref_embs = audio_ref_codec_embeds.index_select(0, a_slot)  # [1, eff_max_ref_frames, H]
        body_codec_emb = torch.cat([codec_bos_emb, slot_ref_embs], dim=1)  # [1, body_cap, H]
        body_dual_emb = body_text_emb + body_codec_emb

        # Pack [inst_emb[:inst_len], fixed_header_emb[:9], body_dual_emb[:t_codec]] contiguously at 0..valid_len-1.
        staged = torch.cat([inst_emb, fixed_header_emb, body_dual_emb], dim=1)
        p_idx = torch.arange(max_talker_prefill, device=device, dtype=torch.long)
        src_idx = torch.where(p_idx < inst_len, p_idx, max_inst_len + (p_idx - inst_len)).clamp(
            0, staged.shape[1] - 1
        )
        x = staged.index_select(1, src_idx)  # [1, max_talker_prefill, H]

        valid_prefill_len = (inst_len + 9 + t_codec).clamp(10, max_talker_prefill)

        for i, layer in enumerate(talker.layers):
            x = layer(x, cos, sin, kv_cache=(kv_k[i], kv_v[i]), pos_offset=0)
        last_pos = (valid_prefill_len - 1).clamp(0, max_talker_prefill - 1)
        h_last = talker.norm(x.index_select(1, last_pos))  # [1, 1, H]
        logits = talker.codec_head(h_last[:, 0, :]).float()
        logits.masked_fill_(suppress_mask, -1e9)
        logits_buf.copy_(logits)
        pos_cursor[0:1].copy_(valid_prefill_len)
        decode_step.zero_()

        # Pre-warm vocoder ring buffer with trailing `min(eff_ref_code_len, 15)` ICL reference frames
        # so the first generated frame transitions cleanly from reference acoustic context.
        pre_warm = eff_ref_code_len.clamp(0, vocoder_window - 1)  # 0..15
        slot_codes = audio_ref_codes.index_select(0, a_slot)  # [1, 16, eff_max_ref_frames]
        w_idx = torch.arange(vocoder_window, device=device, dtype=torch.long)
        ref_frame_idx = eff_ref_code_len - (vocoder_window - w_idx)
        warm_valid = (ref_frame_idx >= 0) & (w_idx >= (vocoder_window - pre_warm))
        gathered_codes = slot_codes.index_select(2, ref_frame_idx.clamp(0, eff_max_ref_frames - 1))
        code_ring.copy_(torch.where(warm_valid.view(1, 1, vocoder_window), gathered_codes, torch.zeros_like(code_ring)))
        ring_len[0:1].copy_(pre_warm)

        req_state.consumed_tokens[0:1].add_(query_lengths[0:1].long())
        prepared_sampling()
        _emit_audio_from_hidden(h_last)

    def run_decode() -> None:
        request_pending_token.fill_(-1)
        step = decode_step[0:1].clamp(0, max_ctx - 1)
        t_next_id = trailing_text_ids.index_select(0, step)
        t_next_emb = talker.text_projection(talker.text_embedding(t_next_id)).view(1, 1, -1)
        # last_embed_sum holds c0_emb + sum(c1..c15) from the previous frame; add trailing text embedding.
        x = last_embed_sum[0:1] + t_next_emb
        pos = pos_cursor[0:1].clamp(0, max_ctx - 1)
        c_step = cos.index_select(0, pos).view(1, 1, 1, cfg.head_dim)
        s_step = sin.index_select(0, pos).view(1, 1, 1, cfg.head_dim)
        idx = torch.arange(max_ctx, device=device)
        mask = (idx <= pos).view(1, 1, 1, max_ctx)
        from .model import _apply_rope

        for i, layer in enumerate(talker.layers):
            xn = layer.input_layernorm(x)
            q = layer.self_attn.q_proj(xn).view(1, 1, cfg.num_attention_heads, cfg.head_dim)
            k = layer.self_attn.k_proj(xn).view(1, 1, cfg.num_key_value_heads, cfg.head_dim)
            v = layer.self_attn.v_proj(xn).view(1, 1, cfg.num_key_value_heads, cfg.head_dim)
            q = layer.self_attn.q_norm(q).transpose(1, 2)
            k = layer.self_attn.k_norm(k).transpose(1, 2)
            v = v.transpose(1, 2)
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

    def run_snapshot() -> None:
        prepared_snapshot()

    admit_map = {f.name: getattr(admit_bufs, f.name) for f in fields(admit_bufs)}
    memory_capacity = torch.tensor([max_active + 1, max_ctx // PAGE_TOKENS], device=device, dtype=torch.int64)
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
    forwards = {
        "init": run_init,
        "restore": run_init,
        "snapshot": run_snapshot,
        "resume": run_decode,
        "audio_encode": run_audio_encode,
        prefill_name: run_prefill,
        "decode_1": run_decode,
    }

    identity = _session_identity(snap, config, has_icl=speech_encoder is not None, has_presets=has_presets)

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
    torch.cuda.synchronize(device)
    release_unused()

    inputs_map = {kind: c.text_inputs(kind) for kind in ("init", "restore", "snapshot", "resume", "prefill", "decode")}
    inputs_map["audio_encode"] = c.audio_encode_inputs(audio_encode_inputs)
    continuation = c.state_view("state_pool", 64 * 8)
    pending = c.state_view("request_pending_token", 8)
    audio_out_prefill = [c.output_binding("audio_pcm", p.AUDIO_PCM_F32, rate_hz=24000, default_variant=False)]
    audio_out_decode = [c.output_binding("audio_pcm", p.AUDIO_PCM_F32, rate_hz=24000, default_variant=True)]
    graphs = c.graph_contracts(
        signatures,
        inputs_map,
        continuation=continuation,
        pending=pending,
        outputs={prefill_name: audio_out_prefill, "resume": audio_out_prefill, "decode_1": audio_out_decode},
    )
    regions = [
        {"kind": p.CONTINUATION_STATE, "storage": continuation, "tokens_per_record": 1, "window_tokens": 0},
        c.history_region(buffers, "kv_pages", kv_pages, p.PAGED_KEY_VALUE),
    ]
    supports_instructions = cfg.tts_model_size != "0b6"
    model_contract = c.model_contract(
        vocabulary=vocab,
        input_vocabulary=cfg.text_vocab_size,
        page_tokens=PAGE_TOKENS,
        page_tables=[{"buffer": "page_tables", "page_offset": 0}],
        regions=regions,
        graphs=graphs,
        audio_input={
            "feature_slots": feature_slots,
            "sample_rate": cfg.speaker_sample_rate,
            "channels": 1,
            "max_samples": max_ref_samples,
            "supports_ref_text": speech_encoder is not None,
        },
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
                languages=LANGUAGES,
                default_language="english",
                supports_instructions=supports_instructions,
                default_max_tokens_per_input_token=DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN,
                default_max_tokens_offset=DEFAULT_MAX_TOKENS_OFFSET,
            ),
        },
    )

    frontend = prepare_frontend(snap, eos_token_ids=[cfg.codec_eos_token_id])
    assets = runtime_assets(snap)
    server_config = {
        "model_id": config.model_id,
        "served_names": [config.served_model_name],
        "identity": identity,
        "model_contract": model_contract,
        "max_sequence_tokens": max_ctx,
        "prefill_chunk_size": prefill_chunk,
        "pages": max_ctx // PAGE_TOKENS,
        "state_rows": max_active,
        "snapshots": 0,
        "page_tokens": PAGE_TOKENS,
        "frontend": frontend,
        "assets": assets,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
    }

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    weights_roots: dict[str, Any] = {
        "talker": talker,
        "speaker_encoder": speaker_encoder,
        "speech_decoder": decoder,
    }
    component_names: list[str] = ["talker", "speaker_encoder", "speech_decoder"]
    if speech_encoder is not None:
        weights_roots["speech_encoder"] = speech_encoder
        component_names.append("speech_encoder")

    return PreparedModel(
        rebuild_weights=declare_weights(
            weights_roots,
            components=tuple(component_names),
            layers=(),
        ),
        device=config.device,
        graphs=graphs_map,
        buffers=buffers,
        signatures=signatures,
        max_active=max_active,
        server_config=server_config,
        memory_report={
            "pages": max_ctx // PAGE_TOKENS,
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
                    audio_pcm,
                    audio_features,
                    audio_is_preset,
                    audio_dialect_id,
                    audio_ref_codes,
                    audio_ref_codec_embeds,
                    audio_ref_code_len,
                    code_ring,
                    last_embed_sum,
                    logits_buf,
                ]
            ),
            *completion.zero_ranges(),
        ),
        resources=(
            talker,
            speaker_encoder,
            decoder,
            speech_encoder,
            preset_spk_embeds,
            preset_dialect_ids,
            preset_magic,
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
            audio_is_preset,
            audio_dialect_id,
            audio_ref_codes,
            audio_ref_codec_embeds,
            audio_ref_code_len,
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
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
        ),
    )
