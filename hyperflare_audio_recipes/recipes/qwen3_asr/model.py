# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe PyTorch implementation of Qwen3-ASR-1.7B (Whisper 128-mel + AudioTower + Qwen3 Decoder)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from ..qwen3_tts.model import (
    Qwen3DecoderLayer,
    RMSNorm,
    _apply_rope,
    _build_rope_cache,
    _slaney_mel_filterbank,
)
from .config import Qwen3AsrAudioConfig, Qwen3AsrTextConfig

ASR_SAMPLE_RATE = 16_000
ASR_N_FFT = 400
ASR_HOP_LENGTH = 160
ASR_MAX_DURATION_S = 30
ASR_MAX_SAMPLES = ASR_SAMPLE_RATE * ASR_MAX_DURATION_S  # 480,000
ASR_MAX_MEL_FRAMES = ASR_MAX_SAMPLES // ASR_HOP_LENGTH  # 3,000
ASR_MEL_CHUNK_FRAMES = 100  # n_window * 2
ASR_TOKENS_PER_CHUNK = 13   # (((100 - 1)//2)//2)//2 + 1
ASR_MAX_CHUNKS = ASR_MAX_MEL_FRAMES // ASR_MEL_CHUNK_FRAMES  # 30
ASR_MAX_AUDIO_TOKENS = ASR_MAX_CHUNKS * ASR_TOKENS_PER_CHUNK  # 390
ASR_ATTN_WINDOW_TOKENS = 104  # 13 * (800 // 100)


def compute_audio_token_length(mel_frames: torch.Tensor) -> torch.Tensor:
    """Compute exact post-Conv2d audio token count matching `Qwen3ASRProcessor._get_feat_extract_output_lengths`."""
    mel = mel_frames.long().clamp(1, ASR_MAX_MEL_FRAMES)
    full = mel // ASR_MEL_CHUNK_FRAMES
    rem = mel % ASR_MEL_CHUNK_FRAMES
    rem_safe = rem.clamp(min=1)
    f1 = (rem_safe - 1) // 2 + 1
    f2 = (f1 - 1) // 2 + 1
    tail_pos = (f2 - 1) // 2 + 1
    tail = torch.where(rem > 0, tail_pos, torch.zeros_like(tail_pos))
    return full * ASR_TOKENS_PER_CHUNK + tail


def _sinusoidal_position_embedding(length: int, channels: int, max_timescale: float = 10_000.0) -> torch.Tensor:
    log_inc = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_inc * torch.arange(channels // 2, dtype=torch.float32))
    scaled = torch.arange(length, dtype=torch.float32).unsqueeze(1) * inv_timescales.unsqueeze(0)
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)


class _AsrEncoderLayer(nn.Module):
    """Bidirectional Transformer encoder layer from `Qwen3ASRAudioEncoderLayer`."""

    def __init__(self, cfg: Qwen3AsrAudioConfig):
        super().__init__()
        self.embed_dim = cfg.d_model
        self.num_heads = cfg.encoder_attention_heads
        self.head_dim = cfg.d_model // cfg.encoder_attention_heads
        self.self_attn_layer_norm = nn.LayerNorm(cfg.d_model)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.final_layer_norm = nn.LayerNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, cfg.encoder_ffn_dim, bias=True)
        self.fc2 = nn.Linear(cfg.encoder_ffn_dim, cfg.d_model, bias=True)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: [1, T, D], attn_mask: [1, 1, T, T] bool
        bsz, seqlen, _ = x.shape
        h = self.self_attn_layer_norm(x)
        q = self.q_proj(h).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.embed_dim)
        x = x + self.out_proj(attn_out)
        x = x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
        return x


class Qwen3AsrAudioEncoder(nn.Module):
    """CUDA-graph-safe GPU Whisper 128-mel extractor + 24-layer windowed Qwen3-ASR audio tower."""

    def __init__(self, cfg: Qwen3AsrAudioConfig):
        super().__init__()
        self.cfg = cfg

        # Static periodic Hann DFT basis [201, 1, 400] and Slaney 128-mel filterbank [128, 201].
        window = torch.hann_window(ASR_N_FFT, periodic=True, dtype=torch.float64)
        n = torch.arange(ASR_N_FFT, dtype=torch.float64)
        k = torch.arange(ASR_N_FFT // 2 + 1, dtype=torch.float64).unsqueeze(1)
        angles = 2.0 * math.pi * k * n.unsqueeze(0) / ASR_N_FFT
        dft_cos = (torch.cos(angles) * window.unsqueeze(0)).unsqueeze(1).to(torch.float32)
        dft_sin = (-torch.sin(angles) * window.unsqueeze(0)).unsqueeze(1).to(torch.float32)
        self.register_buffer("dft_cos", dft_cos, persistent=False)
        self.register_buffer("dft_sin", dft_sin, persistent=False)
        self.register_buffer(
            "mel_basis",
            _slaney_mel_filterbank(ASR_SAMPLE_RATE, ASR_N_FFT, cfg.num_mel_bins, 0.0, ASR_SAMPLE_RATE / 2.0),
            persistent=False,
        )
        self.register_buffer(
            "pos_embed",
            _sinusoidal_position_embedding(ASR_TOKENS_PER_CHUNK, cfg.d_model),
            persistent=False,
        )

        q_pos = torch.arange(ASR_MAX_AUDIO_TOKENS, dtype=torch.long).unsqueeze(1)
        k_pos = torch.arange(ASR_MAX_AUDIO_TOKENS, dtype=torch.long).unsqueeze(0)
        same_win = (q_pos // ASR_ATTN_WINDOW_TOKENS) == (k_pos // ASR_ATTN_WINDOW_TOKENS)
        diag = q_pos == k_pos
        self.register_buffer("same_win_mask", same_win.view(1, 1, ASR_MAX_AUDIO_TOKENS, ASR_MAX_AUDIO_TOKENS), persistent=False)
        self.register_buffer("diag_mask", diag.view(1, 1, ASR_MAX_AUDIO_TOKENS, ASR_MAX_AUDIO_TOKENS), persistent=False)

        c_hid = cfg.downsample_hidden_size
        freq_out = (((cfg.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2  # 16 for 128 mels
        self.conv2d1 = nn.Conv2d(1, c_hid, kernel_size=3, stride=2, padding=1)
        self.conv2d2 = nn.Conv2d(c_hid, c_hid, kernel_size=3, stride=2, padding=1)
        self.conv2d3 = nn.Conv2d(c_hid, c_hid, kernel_size=3, stride=2, padding=1)
        self.conv_out = nn.Linear(c_hid * freq_out, cfg.d_model, bias=False)
        self.layers = nn.ModuleList([_AsrEncoderLayer(cfg) for _ in range(cfg.encoder_layers)])
        self.ln_post = nn.LayerNorm(cfg.d_model)
        self.proj1 = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.proj2 = nn.Linear(cfg.d_model, cfg.output_dim, bias=True)

    def load_weights(self, snapshot_dir: str | Path) -> None:
        root = Path(snapshot_dir)
        index_path = root / "model.safetensors.index.json"
        if index_path.is_file():
            wmap = json.loads(index_path.read_text())["weight_map"]
            shard_files = sorted({wmap[k] for k in wmap if k.startswith("thinker.audio_tower.")})
        else:
            shard_files = ["model.safetensors"]

        sd: dict[str, torch.Tensor] = {}
        for fn in shard_files:
            with safe_open(str(root / fn), framework="pt", device="cpu") as f:
                for k in f.keys():  # noqa: SIM118
                    if not k.startswith("thinker.audio_tower."):
                        continue
                    sub = k[len("thinker.audio_tower.") :]
                    sub = sub.replace(".self_attn.q_proj.", ".q_proj.")
                    sub = sub.replace(".self_attn.k_proj.", ".k_proj.")
                    sub = sub.replace(".self_attn.v_proj.", ".v_proj.")
                    sub = sub.replace(".self_attn.out_proj.", ".out_proj.")
                    sd[sub] = f.get_tensor(k)

        missing, unexpected = self.load_state_dict(sd, strict=False)
        allowed_buffers = {"dft_cos", "dft_sin", "mel_basis", "pos_embed", "same_win_mask", "diag_mask"}
        missing = [m for m in missing if m not in allowed_buffers]
        assert not missing and not unexpected, f"missing={missing}, unexpected={unexpected}"

    @torch.no_grad()
    def extract_mel(self, pcm: torch.Tensor, audio_length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Whisper 128-bin log-mel spectrogram `[1, 128, 3000]` masked cleanly to `valid_mel`."""
        s_idx = torch.arange(ASR_MAX_SAMPLES, device=pcm.device, dtype=torch.long).view(1, 1, ASR_MAX_SAMPLES)
        valid_samples = audio_length[0:1].long().clamp(16, ASR_MAX_SAMPLES)
        x = torch.where(s_idx < valid_samples.view(1, 1, 1), pcm.float(), torch.zeros_like(pcm.float()))

        pad = ASR_N_FFT // 2  # 200
        x_pad = F.pad(x, (pad, pad), mode="reflect")
        real = F.conv1d(x_pad, self.dft_cos, stride=ASR_HOP_LENGTH)[:, :, :ASR_MAX_MEL_FRAMES]
        imag = F.conv1d(x_pad, self.dft_sin, stride=ASR_HOP_LENGTH)[:, :, :ASR_MAX_MEL_FRAMES]
        power = real * real + imag * imag
        mel = torch.matmul(self.mel_basis, power)  # [1, 128, 3000]
        log_spec = mel.clamp(min=1e-10).log10()

        valid_mel = (valid_samples // ASR_HOP_LENGTH).clamp(1, ASR_MAX_MEL_FRAMES)
        m_idx = torch.arange(ASR_MAX_MEL_FRAMES, device=pcm.device, dtype=torch.long).view(1, 1, ASR_MAX_MEL_FRAMES)
        mel_valid_mask = m_idx < valid_mel.view(1, 1, 1)
        masked_for_max = torch.where(mel_valid_mask, log_spec, torch.full_like(log_spec, -1e9))
        max_val = masked_for_max.amax(dim=(1, 2), keepdim=True)
        norm_spec = (torch.maximum(log_spec, max_val - 8.0) + 4.0) / 4.0
        # Zero frames >= valid_mel to match `nn.utils.rnn.pad_sequence(..., padding_value=0.0)` on tail chunks.
        norm_spec = torch.where(mel_valid_mask, norm_spec, torch.zeros_like(norm_spec))
        return norm_spec, valid_mel

    @torch.no_grad()
    def forward(self, pcm: torch.Tensor, audio_length: torch.Tensor) -> torch.Tensor:
        """Encode `[1, 1, 480000]` 16 kHz PCM -> `[390, 2048]` BF16 audio embeddings."""
        dtype = self.conv_out.weight.dtype
        mel, valid_mel = self.extract_mel(pcm, audio_length)  # [1, 128, 3000] float32
        n_audio = compute_audio_token_length(valid_mel)  # [1] in 1..390

        # Partition 3,000 mel frames into 30 independent 100-frame chunks [30, 1, 128, 100].
        chunks = (
            mel[0]
            .transpose(0, 1)
            .contiguous()
            .view(ASR_MAX_CHUNKS, ASR_MEL_CHUNK_FRAMES, self.cfg.num_mel_bins)
            .transpose(1, 2)
            .unsqueeze(1)
            .to(dtype)
        )
        h = F.gelu(self.conv2d1(chunks))
        h = F.gelu(self.conv2d2(h))
        h = F.gelu(self.conv2d3(h))  # [30, 480, 16, 13]
        bsz_c, ch, freq, t_c = h.shape

        # NOTE: When valid_mel % 100 != 0, `Conv2d(..., padding=1)` in upstream Qwen3ASRAudioEncoder
        # runs on width `rem` when `chunk_num == 1` (`valid_mel < 100`) and width `100` (zero-padded)
        # when `chunk_num >= 2`, which only touches the right boundary of `rem` with zero-padding in both cases!
        h = self.conv_out(h.permute(0, 3, 1, 2).contiguous().view(bsz_c, t_c, ch * freq))
        h = h + self.pos_embed.to(dtype).unsqueeze(0)  # [30, 13, 1024]

        # Wait: when the tail chunk has `tail < 13` valid tokens and there are NO chunks after it,
        # flattening [30, 13, 1024] -> [1, 390, 1024] already places all `n_audio = full*13 + tail`
        # valid tokens contiguously in indices `0 .. n_audio - 1`!
        hidden = h.reshape(1, ASR_MAX_AUDIO_TOKENS, self.cfg.d_model)

        tok_idx = torch.arange(ASR_MAX_AUDIO_TOKENS, device=pcm.device, dtype=torch.long)
        q_valid = (tok_idx < n_audio).view(1, 1, ASR_MAX_AUDIO_TOKENS, 1)
        k_valid = (tok_idx < n_audio).view(1, 1, 1, ASR_MAX_AUDIO_TOKENS)
        attn_mask = (self.same_win_mask & q_valid & k_valid) | ((~q_valid) & self.diag_mask)

        for layer in self.layers:
            hidden = layer(hidden, attn_mask)

        out = self.proj2(F.gelu(self.proj1(self.ln_post(hidden))))  # [1, 390, 2048]
        return out[0]


class Qwen3AsrTextDecoder(nn.Module):
    """CUDA-graph-safe 28-layer Qwen3-1.7B text decoder with tied `embed_tokens` / `lm_head`."""

    def __init__(self, cfg: Qwen3AsrTextConfig, max_ctx: int, prefill_chunk: int):
        super().__init__()
        self.cfg = cfg
        self.max_ctx = max_ctx
        self.prefill_chunk = prefill_chunk
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )
                for _ in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = None if cfg.tie_word_embeddings else nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        cos, sin = _build_rope_cache(max_ctx + prefill_chunk + 16, cfg.head_dim, cfg.rope_theta, torch.device("cpu"), torch.bfloat16)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("prefill_arange", torch.arange(prefill_chunk, dtype=torch.int64), persistent=False)
        self.register_buffer("kv_arange", torch.arange(max_ctx, dtype=torch.int64), persistent=False)

    def load_weights(self, snapshot_dir: str | Path) -> None:
        root = Path(snapshot_dir)
        index_path = root / "model.safetensors.index.json"
        if index_path.is_file():
            wmap = json.loads(index_path.read_text())["weight_map"]
            shard_files = sorted(
                {wmap[k] for k in wmap if k.startswith("thinker.model.") or k == "thinker.lm_head.weight"}
            )
        else:
            shard_files = ["model.safetensors"]

        sd: dict[str, torch.Tensor] = {}
        for fn in shard_files:
            with safe_open(str(root / fn), framework="pt", device="cpu") as f:
                for k in f.keys():  # noqa: SIM118
                    if k.startswith("thinker.model."):
                        sd[k[len("thinker.model.") :]] = f.get_tensor(k)
                    elif k == "thinker.lm_head.weight" and not self.cfg.tie_word_embeddings:
                        sd["lm_head.weight"] = f.get_tensor(k)

        missing, unexpected = self.load_state_dict(sd, strict=False)
        missing = [m for m in missing if m not in ("rope_cos", "rope_sin", "prefill_arange", "kv_arange")]
        assert not missing and not unexpected, f"missing={missing}, unexpected={unexpected}"

    def project_logits(self, hidden_2d: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(hidden_2d).float()
        return F.linear(hidden_2d, self.embed_tokens.weight).float()

    @torch.no_grad()
    def prefill(
        self,
        hidden: torch.Tensor,
        kv_k: torch.Tensor,
        kv_v: torch.Tensor,
        pos_cursor: torch.Tensor,
        query_len: torch.Tensor,
        *,
        slot: torch.Tensor | None = None,
        active: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run static `[1, prefill_chunk, H]` prefill chunk for `slot` at `pos_cursor[slot]`."""
        device = hidden.device
        q_idx = self.prefill_arange
        s_idx = torch.zeros((1,), device=device, dtype=torch.int64) if slot is None else slot.view(1).long()
        base_pos = pos_cursor.index_select(0, s_idx)
        pos = base_pos + q_idx  # [prefill_chunk]
        valid_q = q_idx < query_len[0:1]
        write_valid = valid_q if active is None else (valid_q & active.view(1))
        # Route padded or inactive positions to sacrificial slot `max_ctx` so active KV positions stay clean.
        write_pos = torch.where(write_valid, pos.clamp(0, self.max_ctx - 1), torch.full_like(pos, self.max_ctx))

        c_q = self.rope_cos.index_select(0, pos.clamp(0, self.rope_cos.shape[0] - 1)).view(
            1, 1, self.prefill_chunk, self.cfg.head_dim
        )
        s_q = self.rope_sin.index_select(0, pos.clamp(0, self.rope_sin.shape[0] - 1)).view(
            1, 1, self.prefill_chunk, self.cfg.head_dim
        )

        kv_idx = self.kv_arange.unsqueeze(0)  # [1, max_ctx]
        q_abs = pos.unsqueeze(1)  # [prefill_chunk, 1]
        max_valid_pos = (base_pos + query_len[0:1] - 1).clamp(0, self.max_ctx - 1)
        attn_mask = (kv_idx <= q_abs) & (kv_idx <= max_valid_pos.unsqueeze(1))
        # Ensure padded queries >= query_len attend to position 0 to prevent NaNs.
        fallback_row = kv_idx == 0
        attn_mask = torch.where(valid_q.unsqueeze(1), attn_mask, fallback_row).view(
            1, 1, self.prefill_chunk, self.max_ctx
        )

        x = hidden
        rep = self.cfg.num_attention_heads // self.cfg.num_key_value_heads
        for i, layer in enumerate(self.layers):
            xn = layer.input_layernorm(x)
            q = layer.self_attn.q_proj(xn).view(1, self.prefill_chunk, self.cfg.num_attention_heads, self.cfg.head_dim)
            k = layer.self_attn.k_proj(xn).view(1, self.prefill_chunk, self.cfg.num_key_value_heads, self.cfg.head_dim)
            v = layer.self_attn.v_proj(xn).view(1, self.prefill_chunk, self.cfg.num_key_value_heads, self.cfg.head_dim)
            q = layer.self_attn.q_norm(q).transpose(1, 2)
            k = layer.self_attn.k_norm(k).transpose(1, 2)
            v = v.transpose(1, 2)
            q, k = _apply_rope(q, k, c_q, s_q)
            k_slot = kv_k[i].index_select(0, s_idx)[0].clone()
            v_slot = kv_v[i].index_select(0, s_idx)[0].clone()
            k_slot.index_copy_(1, write_pos, k[0])
            v_slot.index_copy_(1, write_pos, v[0])
            if active is not None:
                act_4d = active.view(1, 1, 1, 1)
                kv_k[i].index_copy_(0, s_idx, torch.where(act_4d, k_slot.unsqueeze(0), kv_k[i].index_select(0, s_idx)))
                kv_v[i].index_copy_(0, s_idx, torch.where(act_4d, v_slot.unsqueeze(0), kv_v[i].index_select(0, s_idx)))
            else:
                kv_k[i].index_copy_(0, s_idx, k_slot.unsqueeze(0))
                kv_v[i].index_copy_(0, s_idx, v_slot.unsqueeze(0))
            k_all = k_slot[:, : self.max_ctx, :].unsqueeze(0).repeat_interleave(rep, dim=1)
            v_all = v_slot[:, : self.max_ctx, :].unsqueeze(0).repeat_interleave(rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, self.prefill_chunk, self.cfg.hidden_size)
            x = x + layer.self_attn.o_proj(attn_out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))

        last_q = (query_len[0:1] - 1).clamp(0, self.prefill_chunk - 1)
        h_last = self.norm(x.index_select(1, last_q))[:, 0, :]
        return self.project_logits(h_last)

    @torch.no_grad()
    def decode(
        self,
        token_id: torch.Tensor,
        kv_k: torch.Tensor,
        kv_v: torch.Tensor,
        pos_cursor: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
        slot_active: torch.Tensor | None = None,
        slot_row_idx: torch.Tensor | None = None,
        active: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run batched `[B, 1, H]` autoregressive decode across `B` rows simultaneously."""
        bsz = token_id.numel()
        tok = token_id.view(bsz)
        s_ids = torch.zeros((bsz,), device=tok.device, dtype=torch.int64) if slots is None else slots.view(bsz).long()
        pos_b = pos_cursor.index_select(0, s_ids).clamp(0, self.max_ctx - 1)
        act_b = None if active is None else active.view(bsz)
        write_pos = pos_b if act_b is None else torch.where(act_b, pos_b, torch.full_like(pos_b, self.max_ctx))

        x = self.embed_tokens(tok).view(bsz, 1, self.cfg.hidden_size)
        c_step = self.rope_cos.index_select(0, pos_b).view(bsz, 1, 1, self.cfg.head_dim)
        s_step = self.rope_sin.index_select(0, pos_b).view(bsz, 1, 1, self.cfg.head_dim)
        mask = (self.kv_arange.unsqueeze(0) <= pos_b.unsqueeze(1)).view(bsz, 1, 1, self.max_ctx)
        rep = self.cfg.num_attention_heads // self.cfg.num_key_value_heads
        rec_slots = kv_k.shape[1]

        for i, layer in enumerate(self.layers):
            xn = layer.input_layernorm(x)
            q = layer.self_attn.q_proj(xn).view(bsz, 1, self.cfg.num_attention_heads, self.cfg.head_dim)
            k = layer.self_attn.k_proj(xn).view(bsz, 1, self.cfg.num_key_value_heads, self.cfg.head_dim)
            v = layer.self_attn.v_proj(xn).view(bsz, 1, self.cfg.num_key_value_heads, self.cfg.head_dim)
            q = layer.self_attn.q_norm(q).transpose(1, 2)
            k = layer.self_attn.k_norm(k).transpose(1, 2)
            v = v.transpose(1, 2)
            q, k = _apply_rope(q, k, c_step, s_step)

            k_batch = kv_k[i].index_select(0, s_ids)
            v_batch = kv_v[i].index_select(0, s_ids)
            wp_idx = write_pos.view(bsz, 1, 1, 1).expand(bsz, self.cfg.num_key_value_heads, 1, self.cfg.head_dim)
            k_batch = k_batch.scatter(2, wp_idx, k)
            v_batch = v_batch.scatter(2, wp_idx, v)
            if slot_active is not None and slot_row_idx is not None:
                m4 = slot_active.view(rec_slots, 1, 1, 1)
                kv_k[i].copy_(torch.where(m4, k_batch.index_select(0, slot_row_idx), kv_k[i]))
                kv_v[i].copy_(torch.where(m4, v_batch.index_select(0, slot_row_idx), kv_v[i]))
            else:
                kv_k[i].index_copy_(0, s_ids, k_batch)
                kv_v[i].index_copy_(0, s_ids, v_batch)

            k_all = k_batch[:, :, : self.max_ctx, :].repeat_interleave(rep, dim=1)
            v_all = v_batch[:, :, : self.max_ctx, :].repeat_interleave(rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 1, self.cfg.hidden_size)
            x = x + layer.self_attn.o_proj(attn_out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))

        h = self.norm(x)[:, 0, :]
        return self.project_logits(h)
