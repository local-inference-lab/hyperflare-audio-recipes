# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU MiniCPM-o 5.5 24 kHz voice-cloning speech cores."""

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
from ignition.preparation.rebuild_manifest import (
    declare_module_buffers,
    declare_weights,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .flow import (
    MAX_CHUNK_IN_TOKENS,
    MAX_PROMPT_MELS,
    MAX_PROMPT_TOKENS,
    PRE_LOOKAHEAD_TOKENS,
    CausalMaskedDiffWithXvec,
    FlowPromptState,
    FlowStreamState,
)
from .hift import (
    MAX_OUT_SAMPLES,
    SAMPLE_RATE,
    CausalHiFTGenerator,
    VocoderStreamState,
)
from .prompt_encoder import (
    CampPlusSpeakerEncoder,
    KaldiFbank80,
    Resample24kTo16k,
    S3TokenizerV2GPU,
    VocoderPromptMel80,
)
from .recipe import (
    CHUNK_SPEECH_TOKENS,
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_TOKENS_OFFSET,
    DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN,
    DEFAULT_SPEECH_LANGUAGE,
    MAX_REF_AUDIO_SAMPLES,
    PAGE_TOKENS,
    PINNED_DEFAULT_VOICE_FILENAME,
    PINNED_DEFAULT_VOICE_REPO,
    PINNED_DEFAULT_VOICE_REVISION,
    RECIPE,
    SPEECH_LANGUAGES,
    MiniCPMTtsParameters,
)
from .talker import MiniCPMTtsConfig, MiniCPMTtsTalker, build_llama_rope_cache

_SPEECH_CHAT_TEMPLATE = "{{- messages[0].content if messages else '' -}}"


class DefaultVoicePrompt(torch.nn.Module):
    """Persistent FP32 speaker embedding and mel prompt features for the built-in default voice."""

    def __init__(self, p_mel: torch.Tensor, spk_emb: torch.Tensor) -> None:
        super().__init__()
        self.p_mel = torch.nn.Parameter(p_mel, requires_grad=False)
        self.spk_emb = torch.nn.Parameter(spk_emb, requires_grad=False)


def _load_default_voice_waveform(snap: Path, explicit_wav: str) -> tuple[torch.Tensor, int]:
    """Load and resample the built-in default reference voice to 24 kHz mono ``[1, 1, MAX_REF_AUDIO_SAMPLES]``."""
    import wave

    wav_path: Path | None = None
    if explicit_wav:
        candidate = Path(explicit_wav).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"--default-voice-wav file does not exist: {candidate}")
        wav_path = candidate
    else:
        for rel in ("assets/default_ref_24k.wav", "assets/ref_audios/default.wav"):
            local_cand = snap / rel
            if local_cand.is_file():
                wav_path = local_cand
                break
        if wav_path is None:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                PINNED_DEFAULT_VOICE_REPO,
                PINNED_DEFAULT_VOICE_FILENAME,
                revision=PINNED_DEFAULT_VOICE_REVISION,
            )
            wav_path = Path(downloaded)

    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth == 2:
        pcm_i16 = torch.frombuffer(bytearray(raw), dtype=torch.int16).to(torch.float32) / 32768.0
        mono = pcm_i16.view(-1, channels).mean(dim=1)
    elif sampwidth == 4:
        pcm_i32 = torch.frombuffer(bytearray(raw), dtype=torch.int32).to(torch.float32) / 2147483648.0
        mono = pcm_i32.view(-1, channels).mean(dim=1)
    else:
        raise ValueError(f"unsupported PCM sample width {sampwidth} in {wav_path}")

    if sr != SAMPLE_RATE:
        target_len = max(16, round(mono.numel() * SAMPLE_RATE / sr))
        mono = torch.nn.functional.interpolate(
            mono.view(1, 1, -1),
            size=target_len,
            mode="linear",
            align_corners=False,
        ).view(-1)

    valid = min(int(mono.numel()), MAX_REF_AUDIO_SAMPLES)
    if valid < 16:
        raise ValueError(f"default voice WAV {wav_path} has fewer than 16 samples ({valid})")
    padded = torch.zeros((1, 1, MAX_REF_AUDIO_SAMPLES), dtype=torch.float32)
    padded[0, 0, :valid] = mono[:valid].clamp(-1.0, 1.0)
    return padded, valid

declare_module_buffers("torch.nn.modules.batchnorm.BatchNorm1d", ("running_mean", "running_var"))
declare_module_buffers(
    "hyperflare_audio_recipes.recipes.minicpmo_tts.prompt_encoder.CampPlusSpeakerEncoder",
    ("dense_bn_mean", "dense_bn_var"),
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for MiniCPM-o 5.5 speech graph capture."""

    parameters: MiniCPMTtsParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    prefill_chunk: int = 512
    max_context: int = 2_048
    max_active: int = 1
    feature_slots: int = DEFAULT_FEATURE_SLOTS

    def __post_init__(self) -> None:
        if self.prefill_chunk <= 0 or self.max_context < PAGE_TOKENS or self.max_context % PAGE_TOKENS != 0:
            raise ValueError("max_context must be a positive multiple of PAGE_TOKENS and prefill_chunk positive")
        if self.prefill_chunk > self.max_context:
            raise ValueError("prefill_chunk must not exceed max_context")
        if self.max_active != 1:
            raise ValueError("MiniCPM-o 5.5 speech preparation requires max_active == 1")
        if self.feature_slots < 1:
            raise ValueError("feature_slots must be positive")


def runtime_assets(snapshot: str | Path) -> dict[str, dict[str, str]]:
    """Build verified tokenizer and speech chat-template serving assets from a snapshot."""
    snap = Path(snapshot)
    if (snap / "tokenizer.json").is_file():
        tokenizer_asset = verified_file_asset(snap / "tokenizer.json")
    elif (snap / "vocab.json").is_file() and (snap / "merges.txt").is_file():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, use_fast=True)
        tokenizer_asset = verified_text_asset(tok.backend_tokenizer.to_str())
    else:
        raise FileNotFoundError(
            f"MiniCPM-o 5.5 snapshot {snap} requires tokenizer.json or vocab.json + merges.txt"
        )
    return {
        "tokenizer": tokenizer_asset,
        "chat_template": verified_text_asset(_SPEECH_CHAT_TEMPLATE),
    }


def _materialize_module_on_device(
    module: torch.nn.Module,
    *,
    device: torch.device,
    param_dtype: torch.dtype | None = None,
    weight_buffer_suffixes: tuple[str, ...] = (),
) -> int:
    """Copy CPU module parameters and buffers into CoreStorage persistent device memory."""
    allocated = 0
    for param in module.parameters():
        target_dtype = param.dtype if param_dtype is None else param_dtype
        dst = persistent_empty(param.shape, target_dtype, device)
        dst.copy_(param.data)
        param.data = dst
        allocated += dst.numel() * dst.element_size()
    for submod_prefix, submod in module.named_modules():
        for buf_name, buf in list(submod._buffers.items()):
            if buf is None:
                continue
            full_name = f"{submod_prefix}.{buf_name}" if submod_prefix else buf_name
            is_weight_buf = any(
                buf_name == s or full_name == s or full_name.endswith(f".{s}") for s in weight_buffer_suffixes
            )
            dst = persistent_empty(buf.shape, buf.dtype, device)
            dst.copy_(buf)
            if is_weight_buf:
                allocated += dst.numel() * dst.element_size()
            else:
                record_numeric_tensor(dst)
            submod._buffers[buf_name] = dst
    module.eval().requires_grad_(False)
    return allocated


def _record_numeric_buffers(*items: Any) -> None:
    """Register non-weight numeric tensors so integer/float initial values are never treated as opaque pointers."""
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
    payload = {
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "prefill_chunk": config.prefill_chunk,
        "max_context": config.max_context,
        "max_active": config.max_active,
        "feature_slots": config.feature_slots,
        "default_voice_wav": config.parameters.default_voice_wav,
        "contract": "minicpmo_tts.v2",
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
    """Load MiniCPM-o 5.5 TTS + Token2wav inside CoreStorage, capture CUDA graphs, and return a PreparedModel."""
    config = config or PreparationConfig()
    snap = Path(snapshot).resolve()
    voc_dir = snap / "assets" / "token2wav_causal_vocoder"
    cfg = MiniCPMTtsConfig.from_checkpoint(snap)
    device = torch.device(f"cuda:{config.device}")
    torch.cuda.set_device(device)

    max_active = config.max_active
    prefill_chunk = config.prefill_chunk
    max_ctx = config.max_context
    feature_slots = config.feature_slots
    vocab = cfg.num_audio_tokens  # 6562 (0..6560 S3 speech tokens + 6561 EOS)
    talker_max_ctx = min(cfg.max_position_embeddings, max_ctx * CHUNK_SPEECH_TOKENS + prefill_chunk + 16)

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

    transient_ctx = core_storage.transient if core_storage is not None else nullcontext
    weights_bytes = 0
    with transient_ctx():
        talker = MiniCPMTtsTalker(cfg)
        talker.load_weights(snap)
        weights_bytes += _materialize_module_on_device(
            talker,
            device=device,
            param_dtype=torch.bfloat16,
        )

        resampler = Resample24kTo16k()
        _materialize_module_on_device(resampler, device=device)

        kaldi_fbank = KaldiFbank80()
        _materialize_module_on_device(kaldi_fbank, device=device)

        campplus = CampPlusSpeakerEncoder()
        campplus.load_onnx_weights(voc_dir / "campplus.onnx")
        weights_bytes += _materialize_module_on_device(
            campplus,
            device=device,
            param_dtype=torch.float32,
            weight_buffer_suffixes=("running_mean", "running_var", "dense_bn_mean", "dense_bn_var"),
        )

        s3_tokenizer = S3TokenizerV2GPU()
        s3_tokenizer.load_onnx_weights(voc_dir / "speech_tokenizer_v2_25hz.onnx")
        weights_bytes += _materialize_module_on_device(
            s3_tokenizer,
            device=device,
            param_dtype=torch.float32,
        )

        prompt_mel_extractor = VocoderPromptMel80()
        _materialize_module_on_device(prompt_mel_extractor, device=device)

        flow = CausalMaskedDiffWithXvec.from_vocoder_dir(voc_dir)
        weights_bytes += _materialize_module_on_device(
            flow,
            device=device,
            param_dtype=torch.bfloat16,
        )

        hift = CausalHiFTGenerator.from_vocoder_dir(voc_dir)
        weights_bytes += _materialize_module_on_device(
            hift,
            device=device,
            param_dtype=None,  # preserves float64 f0_predictor and float32 generator body
        )

        def_wav_cpu, def_wav_len = _load_default_voice_waveform(snap, config.parameters.default_voice_wav)
        def_wav_gpu = def_wav_cpu.to(device=device)
        def_len_gpu = torch.tensor([def_wav_len], device=device, dtype=torch.int32)
        def_pcm16, def_len16 = resampler(def_wav_gpu, def_len_gpu)
        def_fb, def_fb_len = kaldi_fbank(def_pcm16, def_len16)
        def_spk = campplus(def_fb, def_fb_len)  # [1, 192] float32
        def_codes, def_code_len = s3_tokenizer(def_pcm16, def_len16)  # [1, 375], [1] int64
        def_mel = prompt_mel_extractor(def_wav_gpu, def_len_gpu, def_code_len * 2)  # [1, 750, 80] float32
        default_voice = DefaultVoicePrompt(def_mel.detach().cpu(), def_spk.detach().cpu())
        weights_bytes += _materialize_module_on_device(
            default_voice,
            device=device,
            param_dtype=torch.float32,
        )
        default_p_codes_cpu = def_codes.detach().cpu().to(torch.int64)
        default_p_code_len_cpu = def_code_len.detach().cpu().to(torch.int64)
        del def_wav_gpu, def_len_gpu, def_pcm16, def_len16, def_fb, def_fb_len, def_spk, def_codes, def_code_len, def_mel
    release_unused()

    default_p_codes = persistent_empty((1, MAX_PROMPT_TOKENS), torch.int64, device)
    default_p_codes.copy_(default_p_codes_cpu)
    default_p_code_len = persistent_empty((1,), torch.int64, device)
    default_p_code_len.copy_(default_p_code_len_cpu)
    default_slot_index = torch.tensor([feature_slots], device=device, dtype=torch.int64)

    cos, sin = build_llama_rope_cache(talker_max_ctx, cfg.head_dim, cfg.rope_theta, device, torch.bfloat16)
    eos_only_logits = torch.full((max_active, vocab), -float("inf"), device=device, dtype=torch.float32)
    eos_only_logits[:, cfg.codec_eos_token_id] = 0.0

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
    audio_feature_slots = torch.zeros(max_active, device=device, dtype=torch.int32)
    page_tables = torch.zeros((max_active, max_ctx // PAGE_TOKENS), device=device, dtype=torch.int32)
    request_pending_token = req_state.pending_token

    # Reference audio encoder inputs (`AUDIO_ENCODE`).
    audio_tensor = torch.zeros((1, 1, MAX_REF_AUDIO_SAMPLES), device=device, dtype=torch.float32)
    audio_length = torch.full((1,), SAMPLE_RATE, device=device, dtype=torch.int32)
    audio_feature_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_slot = torch.zeros(1, device=device, dtype=torch.int32)
    audio_generation = torch.zeros(1, device=device, dtype=torch.int64)
    audio_live_rows = torch.ones(1, device=device, dtype=torch.int32)

    # Audio output readback buffer [1, 1, 15360] float32 @ 24 kHz.
    audio_pcm = torch.zeros((max_active, 1, MAX_OUT_SAMPLES), device=device, dtype=torch.float32)

    # Persistent talker KV cache, lookahead buffer, flow prompt/stream state, and vocoder ring state.
    kv_k = torch.zeros(
        (cfg.num_hidden_layers, max_active, cfg.num_key_value_heads, talker_max_ctx, cfg.head_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    kv_v = torch.zeros(
        (cfg.num_hidden_layers, max_active, cfg.num_key_value_heads, talker_max_ctx, cfg.head_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    pos_cursor = torch.zeros(max_active, device=device, dtype=torch.int64)
    last_sampled_code = torch.zeros(max_active, device=device, dtype=torch.int64)
    active_voice_slot = torch.zeros(max_active, device=device, dtype=torch.int64)
    lookahead_buf = torch.zeros((max_active, PRE_LOOKAHEAD_TOKENS), device=device, dtype=torch.int64)
    lookahead_count = torch.zeros(max_active, device=device, dtype=torch.int64)
    chunk_buf = torch.zeros((max_active, MAX_CHUNK_IN_TOKENS), device=device, dtype=torch.int64)
    logits_buf = torch.zeros((max_active, vocab), device=device, dtype=torch.float32)

    # Allocate `feature_slots + 1` slots: `0..feature_slots - 1` hold runtime `AUDIO_ENCODE`
    # voice-cloning references, and slot `feature_slots` holds the built-in default voice.
    flow_prompt_state = FlowPromptState.allocate(
        feature_slots + 1,
        n_timesteps=flow.decoder.n_timesteps,
        enc_layers=len(flow.encoder.encoders),
        up_layers=len(flow.encoder.up_encoders),
        enc_heads=flow.encoder.encoders[0].self_attn.h,
        enc_dim=flow.encoder.output_dim,
        dit_depth=flow.decoder.estimator.depth,
        dit_heads=flow.decoder.estimator.num_heads,
        dit_dim=flow.decoder.estimator.hidden_size,
        out_channels=flow.output_size,
        device=device,
        dtype=torch.bfloat16,
    )
    flow_stream_state = FlowStreamState.allocate(
        n_timesteps=flow.decoder.n_timesteps,
        enc_layers=len(flow.encoder.encoders),
        up_layers=len(flow.encoder.up_encoders),
        enc_heads=flow.encoder.encoders[0].self_attn.h,
        enc_dim=flow.encoder.output_dim,
        dit_depth=flow.decoder.estimator.depth,
        dit_heads=flow.decoder.estimator.num_heads,
        dit_dim=flow.decoder.estimator.hidden_size,
        device=device,
        dtype=torch.bfloat16,
    )
    voc_state = VocoderStreamState.allocate(hift.nb_harmonics, device)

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
        eos_only_logits,
        default_p_codes,
        default_p_code_len,
        default_slot_index,
        req_state,
        admit_bufs,
        prepared_admission.errors,
        audio_live_rows,
        pos_cursor,
        last_sampled_code,
        active_voice_slot,
        lookahead_buf,
        lookahead_count,
        chunk_buf,
        flow_prompt_state,
        flow_stream_state,
        voc_state,
    )

    def run_init() -> None:
        req_state.consumed_tokens.zero_()
        req_state.generated_tokens.zero_()
        prepared_admission()
        pos_cursor.zero_()
        last_sampled_code.zero_()
        active_voice_slot.zero_()
        lookahead_buf.zero_()
        lookahead_count.zero_()
        chunk_buf.zero_()
        kv_k.zero_()
        kv_v.zero_()
        voc_state.reset()
        audio_pcm.zero_()

    def run_audio_encode() -> None:
        slot = audio_feature_slot[0:1].long().clamp(0, feature_slots - 1)
        is_silent_sentinel = audio_tensor.abs().amax().view(1) < 1e-6
        pcm16, len16 = resampler(audio_tensor, audio_length)
        fb, fb_len = kaldi_fbank(pcm16, len16)
        spk_live = campplus(fb, fb_len)  # [1, 192]
        codes_live, code_len_live = s3_tokenizer(pcm16, len16)  # [1, 375], [1]
        mel_live = prompt_mel_extractor(audio_tensor, audio_length, code_len_live * 2)  # [1, 750, 80]
        p_codes = torch.where(is_silent_sentinel.view(1, 1), default_p_codes, codes_live)
        p_code_len = torch.where(is_silent_sentinel, default_p_code_len, code_len_live)
        p_mel = torch.where(is_silent_sentinel.view(1, 1, 1), default_voice.p_mel, mel_live)
        spk_emb = torch.where(is_silent_sentinel.view(1, 1), default_voice.spk_emb, spk_live)
        flow.setup_prompt_cache(p_codes, p_code_len, p_mel, spk_emb, flow_prompt_state, slot)
        prepared_audio_completion()

    def run_prefill() -> None:
        flow.setup_prompt_cache(
            default_p_codes,
            default_p_code_len,
            default_voice.p_mel,
            default_voice.spk_emb,
            flow_prompt_state,
            default_slot_index,
        )
        raw_slot = audio_feature_slots[0:1].long()
        v_slot = torch.where(
            raw_slot < 0,
            default_slot_index,
            raw_slot.clamp(0, feature_slots - 1),
        )
        active_voice_slot.copy_(v_slot)
        flow_stream_state.reset_from_prompt(flow_prompt_state, v_slot)
        voc_state.reset()
        lookahead_buf.zero_()
        lookahead_count.zero_()

        # Build [t_0 .. t_{N-1}, text_eos_token_id, audio_bos_token_id] of static capacity `prefill_chunk + 2`.
        n_tok = query_lengths[0:1].long().clamp(1, prefill_chunk)
        t_ids = token_ids.clamp(0, cfg.num_text_tokens - 1).long()
        seq_cap = prefill_chunk + 2
        idx = torch.arange(seq_cap, device=device)
        src_t = t_ids.index_select(0, idx.clamp(max=prefill_chunk - 1))
        full_ids = torch.where(
            idx < n_tok,
            src_t,
            torch.where(
                idx == n_tok,
                torch.full_like(idx, cfg.text_eos_token_id),
                torch.where(
                    idx == (n_tok + 1),
                    torch.full_like(idx, cfg.audio_bos_token_id),
                    torch.zeros_like(idx),
                ),
            ),
        ).unsqueeze(0)  # [1, prefill_chunk + 2]

        valid_len = n_tok + 2
        x = talker.emb_text(full_ids)
        h_last = talker.prefill_static(x, valid_len, cos, sin, kv_k, kv_v)
        pos_cursor.copy_(valid_len)

        logits_buf.copy_(talker.head_code(h_last[:, 0, :]).float())
        req_state.consumed_tokens[0:1].add_(query_lengths[0:1].long())
        prepared_sampling()

        c0 = request_pending_token[0:1]
        is_speech = (c0 >= 0) & (c0 < cfg.codec_eos_token_id)
        safe_c0 = c0.clamp(0, cfg.codec_eos_token_id - 1)
        last_sampled_code.copy_(safe_c0)
        lookahead_buf[:, 0:1].copy_(torch.where(is_speech.unsqueeze(1), safe_c0.unsqueeze(1), torch.zeros_like(lookahead_buf[:, 0:1])))
        lookahead_count.copy_(is_speech.long())

        audio_pcm.zero_()
        frame_idx = (frame_index & 1).long()
        completion.records[:, 0, 7].index_copy_(0, frame_idx, torch.zeros((1,), device=device, dtype=torch.int64))

    def run_decode() -> None:
        chunk_buf.zero_()
        chunk_buf[:, :PRE_LOOKAHEAD_TOKENS].copy_(lookahead_buf)
        n_buf = lookahead_count.clone()  # [1]

        saved_gen = req_state.generated_tokens[0:1].clone()
        saved_budget = req_state.max_new_tokens[0:1].clone()
        # Allow sub-steps 0..6 to stop early only on codec_eos_token_id (6561), deferring the
        # Helios chunk budget check (`saved_gen + 1 >= saved_budget`) to final sub-step 7.
        req_state.max_new_tokens[0:1].fill_(1 << 30)

        for _ in range(CHUNK_SPEECH_TOKENS - 1):
            was_running = req_state.status[0:1] == 1
            x = talker.emb_code(last_sampled_code.clamp(0, cfg.codec_eos_token_id - 1)).unsqueeze(1)
            h = talker.decode_step(x, pos_cursor, cos, sin, kv_k, kv_v)
            pos_cursor.copy_(torch.where(was_running, (pos_cursor + 1).clamp(max=talker_max_ctx - 1), pos_cursor))

            logits_buf.copy_(talker.head_code(h[:, 0, :]).float())
            request_pending_token.fill_(-1)
            prepared_sampling()

            tok = request_pending_token[0:1]
            is_speech = was_running & (tok >= 0) & (tok < cfg.codec_eos_token_id)
            safe_tok = tok.clamp(0, cfg.codec_eos_token_id - 1)
            write_idx = n_buf.clamp(0, MAX_CHUNK_IN_TOKENS - 1).view(1, 1)
            cur_val = chunk_buf.gather(1, write_idx)
            new_val = torch.where(is_speech.view(1, 1), safe_tok.view(1, 1), cur_val)
            chunk_buf.scatter_(1, write_idx, new_val)
            n_buf = n_buf + is_speech.long()
            last_sampled_code.copy_(torch.where(is_speech, safe_tok, last_sampled_code))

        # Final sub-step 7 commits exactly 1 logical progress unit (`emitted == 1`) to Helios.
        already_eos = req_state.status[0:1] == 2
        was_running_7 = req_state.status[0:1] == 1
        x7 = talker.emb_code(last_sampled_code.clamp(0, cfg.codec_eos_token_id - 1)).unsqueeze(1)
        h7 = talker.decode_step(x7, pos_cursor, cos, sin, kv_k, kv_v)
        pos_cursor.copy_(torch.where(was_running_7, (pos_cursor + 1).clamp(max=talker_max_ctx - 1), pos_cursor))
        step7_logits = talker.head_code(h7[:, 0, :]).float()
        logits_buf.copy_(torch.where(already_eos.unsqueeze(1), eos_only_logits, step7_logits))

        req_state.generated_tokens[0:1].copy_(saved_gen)
        req_state.max_new_tokens[0:1].copy_(saved_budget)
        req_state.consumed_tokens[0:1].add_(1)
        req_state.status[0:1].copy_(torch.where(already_eos, torch.ones_like(req_state.status[0:1]), req_state.status[0:1]))
        request_pending_token.fill_(-1)
        prepared_sampling()

        tok7 = request_pending_token[0:1]
        is_speech_7 = (~already_eos) & was_running_7 & (tok7 >= 0) & (tok7 < cfg.codec_eos_token_id)
        safe_tok7 = tok7.clamp(0, cfg.codec_eos_token_id - 1)
        write_idx7 = n_buf.clamp(0, MAX_CHUNK_IN_TOKENS - 1).view(1, 1)
        cur_val7 = chunk_buf.gather(1, write_idx7)
        chunk_buf.scatter_(1, write_idx7, torch.where(is_speech_7.view(1, 1), safe_tok7.view(1, 1), cur_val7))
        n_buf = n_buf + is_speech_7.long()
        last_sampled_code.copy_(torch.where(is_speech_7, safe_tok7, last_sampled_code))

        # Run Flow + HiFT on accumulated speech tokens; flush tail + 8-frame vocoder delay when status == 2.
        is_finished = (req_state.status[0:1] == 2).long()
        mel_24, c_mel = flow.forward_chunk_static(
            chunk_buf,
            n_buf,
            is_finished,
            flow_prompt_state,
            active_voice_slot,
            flow_stream_state,
        )
        wav_32, out_samples = hift.stream_step_static(mel_24, c_mel, is_finished, voc_state)
        audio_pcm.copy_(wav_32)

        # Save trailing 3 lookahead speech tokens for the next running step.
        la_idx = (n_buf.view(1, 1) - PRE_LOOKAHEAD_TOKENS + torch.arange(PRE_LOOKAHEAD_TOKENS, device=device).view(1, -1)).clamp(
            0, MAX_CHUNK_IN_TOKENS - 1
        )
        lookahead_buf.copy_(chunk_buf.gather(1, la_idx))
        lookahead_count.copy_(n_buf.clamp(max=PRE_LOOKAHEAD_TOKENS))

        frame_idx = (frame_index & 1).long()
        completion.records[:, 0, 7].index_copy_(0, frame_idx, out_samples.view(1))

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
    graphs_map, _ = capture_forwards(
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
    for f in fields(flow_prompt_state):
        val = getattr(flow_prompt_state, f.name)
        if f.name == "prompt_token_len":
            val.fill_(1)
        else:
            val.zero_()
    for f in fields(flow_stream_state):
        getattr(flow_stream_state, f.name).zero_()
    torch.cuda.synchronize(device)
    release_unused()

    inputs_map = {kind: c.text_inputs(kind) for kind in ("init", "restore", "snapshot", "resume", "prefill", "decode")}
    inputs_map["audio_encode"] = c.audio_encode_inputs(audio_encode_inputs)
    continuation = c.state_view("state_pool", 64 * 8)
    pending = c.state_view("request_pending_token", 8)
    audio_out_prefill = [c.output_binding("audio_pcm", p.AUDIO_PCM_F32, rate_hz=SAMPLE_RATE, default_variant=False)]
    audio_out_decode = [c.output_binding("audio_pcm", p.AUDIO_PCM_F32, rate_hz=SAMPLE_RATE, default_variant=True)]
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
    model_contract = c.model_contract(
        vocabulary=vocab,
        input_vocabulary=cfg.input_vocab_size,
        page_tokens=PAGE_TOKENS,
        page_tables=[{"buffer": "page_tables", "page_offset": 0}],
        regions=regions,
        graphs=graphs,
        audio_input={
            "feature_slots": feature_slots,
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "max_samples": MAX_REF_AUDIO_SAMPLES,
            "supports_ref_text": False,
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
                languages=SPEECH_LANGUAGES,
                default_language=DEFAULT_SPEECH_LANGUAGE,
                supports_instructions=False,
                default_max_tokens_per_input_token=DEFAULT_MAX_TOKENS_PER_INPUT_TOKEN,
                default_max_tokens_offset=DEFAULT_MAX_TOKENS_OFFSET,
            ),
        },
    )

    frontend = prepare_frontend(snap, eos_token_ids=[cfg.codec_eos_token_id])
    assets = runtime_assets(snap)
    server_config = {
        "model_id": "openbmb/MiniCPM-o-5_5",
        "served_names": [RECIPE.served_model_name, "minicpm-o-5.5-speech"],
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
    weights_roots = {
        "talker": talker,
        "speaker_encoder": campplus,
        "speech_tokenizer": s3_tokenizer,
        "flow": flow,
        "hift": hift,
        "default_voice": default_voice,
    }
    zero_tensors = [
        kv_k,
        kv_v,
        audio_tensor,
        audio_pcm,
        logits_buf,
        flow_prompt_state.prompt_tokens,
        flow_prompt_state.spk_proj,
        flow_prompt_state.prompt_kv1,
        flow_prompt_state.prompt_kv2,
        flow_prompt_state.prompt_dit_kv,
        flow_prompt_state.init_lookahead_conv,
        flow_prompt_state.init_upsample_conv,
        flow_prompt_state.init_dit_conv,
        flow_stream_state.lookahead_conv,
        flow_stream_state.upsample_conv,
        flow_stream_state.tail_kv1,
        flow_stream_state.tail_kv2,
        flow_stream_state.dit_conv,
        flow_stream_state.tail_dit_kv,
        voc_state.mel_ring,
        voc_state.src_ring,
    ]
    return PreparedModel(
        rebuild_weights=declare_weights(
            weights_roots,
            components=("talker", "speaker_encoder", "speech_tokenizer", "flow", "hift", "default_voice"),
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
            *storage_ranges(zero_tensors),
            *completion.zero_ranges(),
        ),
        resources=(
            talker,
            resampler,
            kaldi_fbank,
            campplus,
            s3_tokenizer,
            prompt_mel_extractor,
            flow,
            hift,
            default_voice,
            default_p_codes,
            default_p_code_len,
            default_slot_index,
            req_state,
            admit_bufs,
            completion,
            prepared_admission,
            prepared_sampling,
            prepared_snapshot,
            prepared_audio_completion,
            kv_k,
            kv_v,
            pos_cursor,
            last_sampled_code,
            active_voice_slot,
            lookahead_buf,
            lookahead_count,
            chunk_buf,
            logits_buf,
            flow_prompt_state,
            flow_stream_state,
            voc_state,
            cos,
            sin,
            eos_only_logits,
            audio_live_rows,
            stream,
        ),
    )
