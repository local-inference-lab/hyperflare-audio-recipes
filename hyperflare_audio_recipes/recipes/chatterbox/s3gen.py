# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static-shape CUDA-graph-safe Chatterbox `S3Gen` causal flow and FP32 `HiFTGenerator`.

Implements the 10-step cosine-schedule `CausalMaskedDiffWithXvec` flow decoder
with pre-drawn position-aligned Gaussian `flow_noise` and the FP32 masked
`HiFTGenerator` (`mel2wav`) with Conv1d Hann STFT/iSTFT and Hamming overlap-add
streaming state.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn

from .quantization import ChatterboxMxfp8Linear, is_mxfp8_eligible_linear
from .recipe import (
    CHUNK_SPEECH_TOKENS,
    FLOW_CFG_RATE,
    FLOW_LEFT_CONTEXT_TOKENS,
    FLOW_TIMESTEPS,
    MAX_DEC_PROMPT_MELS,
    MAX_DEC_PROMPT_TOKENS,
    MAX_OUT_SAMPLES,
    MAX_UTTERANCE_SPEECH_TOKENS,
    MEL_CACHE_FRAMES,
    PRE_LOOKAHEAD_TOKENS,
    SAMPLE_RATE,
    SAMPLES_PER_MEL_FRAME,
    SOURCE_CACHE_SAMPLES,
    SPEECH_CODE_VOCAB_SIZE,
    TOKEN_MEL_RATIO,
)

# Bounded static flow token capacity: 250 prompt + 50 left-context + 11 chunk/lookahead -> 320 tokens (640 mels).
FLOW_MAX_TOKENS = 320
FLOW_MAX_MELS = FLOW_MAX_TOKENS * TOKEN_MEL_RATIO  # 640
MAX_NEW_CHUNK_TOKENS = CHUNK_SPEECH_TOKENS + PRE_LOOKAHEAD_TOKENS  # 11
MAX_NEW_CHUNK_MELS = MAX_NEW_CHUNK_TOKENS * TOKEN_MEL_RATIO  # 22
MAX_HIFT_MELS = MEL_CACHE_FRAMES + MAX_NEW_CHUNK_MELS  # 30
MAX_HIFT_SAMPLES = MAX_HIFT_MELS * SAMPLES_PER_MEL_FRAME  # 14,400
FLOW_NOISE_SEED = 0
HIFT_NOISE_SEED = 2_718
HIFT_NOISE_SAMPLES = 2 * SAMPLE_RATE  # 2 s periodic excitation buffer (48,000 samples)


def _fp32_layer_norm(norm: nn.LayerNorm, x: Tensor) -> Tensor:
    return F.layer_norm(x.float(), norm.normalized_shape, norm.weight.float(), norm.bias.float(), norm.eps).to(x.dtype)


class _LeftCausalConv1d(nn.Conv1d):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=1, padding=0)
        self.causal_padding = ((kernel_size - 1) // 2) * 2 + (kernel_size + 1) % 2

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(F.pad(x, (self.causal_padding, 0)))


class _EspnetRelPosEncoding(nn.Module):
    """Static two-sided ESPnet relative positional table covering `FLOW_MAX_MELS`."""

    def __init__(self, d_model: int = 512, max_len: int = FLOW_MAX_MELS) -> None:
        super().__init__()
        self.d_model = d_model
        self.xscale = math.sqrt(d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / d_model))
        pe_pos = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe_neg = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe_pos[:, 0::2] = torch.sin(position * div_term)
        pe_pos[:, 1::2] = torch.cos(position * div_term)
        pe_neg[:, 0::2] = torch.sin(-position * div_term)
        pe_neg[:, 1::2] = torch.cos(-position * div_term)
        pe = torch.cat([torch.flip(pe_pos, [0]).unsqueeze(0), pe_neg[1:].unsqueeze(0)], dim=1)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        seq_len = x.shape[1]
        center = self.pe.shape[1] // 2
        pos_emb = self.pe[:, center - seq_len + 1 : center + seq_len].to(x.dtype)
        return x * self.xscale, pos_emb


class _LinearNoSubsampling(nn.Module):
    def __init__(self, idim: int = 512, odim: int = 512, max_len: int = FLOW_MAX_MELS) -> None:
        super().__init__()
        self.out = nn.ModuleList([nn.Linear(idim, odim), nn.LayerNorm(odim, eps=1e-5)])
        self.pos_enc = _EspnetRelPosEncoding(odim, max_len=max_len)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h = _fp32_layer_norm(self.out[1], self.out[0](x))
        return self.pos_enc(h)


class _PreLookaheadLayer(nn.Module):
    def __init__(self, channels: int = 512, pre_lookahead_len: int = PRE_LOOKAHEAD_TOKENS) -> None:
        super().__init__()
        self.pre_lookahead_len = pre_lookahead_len
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=pre_lookahead_len + 1, stride=1, padding=0)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, stride=1, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        h = F.pad(x.transpose(1, 2), (0, self.pre_lookahead_len))
        h = F.leaky_relu(self.conv1(h))
        h = F.pad(h, (2, 0))
        h = self.conv2(h).transpose(1, 2)
        return x + h


class _EspnetRelPosMHA(nn.Module):
    def __init__(self, n_head: int = 8, n_feat: int = 512) -> None:
        super().__init__()
        self.h = n_head
        self.d_k = n_feat // n_head
        self.linear_q: nn.Module = nn.Linear(n_feat, n_feat)
        self.linear_k: nn.Module = nn.Linear(n_feat, n_feat)
        self.linear_v: nn.Module = nn.Linear(n_feat, n_feat)
        self.linear_out: nn.Module = nn.Linear(n_feat, n_feat)
        self.linear_pos: nn.Module = nn.Linear(n_feat, n_feat, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros((n_head, self.d_k)))
        self.pos_bias_v = nn.Parameter(torch.zeros((n_head, self.d_k)))

    @staticmethod
    def _rel_shift(x: Tensor) -> Tensor:
        bsz, heads, t1, t_rel = x.shape
        zero_pad = torch.zeros((bsz, heads, t1, 1), device=x.device, dtype=x.dtype)
        padded = torch.cat([zero_pad, x], dim=-1).view(bsz, heads, t_rel + 1, t1)
        return padded[:, :, 1:].view_as(x)[:, :, :, : t_rel // 2 + 1]

    def forward(self, x: Tensor, pos_emb: Tensor, key_pad_mask: Tensor) -> Tensor:
        bsz, seq_len, _ = x.shape
        q = self.linear_q(x).view(bsz, seq_len, self.h, self.d_k)
        k = self.linear_k(x).view(bsz, seq_len, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(bsz, seq_len, self.h, self.d_k).transpose(1, 2)
        p = self.linear_pos(pos_emb).view(1, -1, self.h, self.d_k).transpose(1, 2)

        q_u = (q + self.pos_bias_u).transpose(1, 2)
        q_v = (q + self.pos_bias_v).transpose(1, 2)
        matrix_bd = self._rel_shift(torch.matmul(q_v, p.transpose(-2, -1)))

        scale = 1.0 / math.sqrt(self.d_k)
        rel_bias = (matrix_bd * scale).masked_fill(key_pad_mask, torch.finfo(x.dtype).min)
        out = F.scaled_dot_product_attention(q_u, k, v, attn_mask=rel_bias, scale=scale)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.h * self.d_k)
        return self.linear_out(out)


class _PositionwiseFFN(nn.Module):
    def __init__(self, idim: int = 512, hidden_units: int = 2048) -> None:
        super().__init__()
        self.w_1: nn.Module = nn.Linear(idim, hidden_units)
        self.w_2: nn.Module = nn.Linear(hidden_units, idim)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_2(F.silu(self.w_1(x)))


class _WenetConformerLayer(nn.Module):
    def __init__(self, size: int = 512, heads: int = 8, linear_units: int = 2048) -> None:
        super().__init__()
        self.self_attn = _EspnetRelPosMHA(heads, size)
        self.feed_forward = _PositionwiseFFN(size, linear_units)
        self.norm_mha = nn.LayerNorm(size, eps=1e-12)
        self.norm_ff = nn.LayerNorm(size, eps=1e-12)

    def forward(self, x: Tensor, pos_emb: Tensor, key_pad_mask: Tensor) -> Tensor:
        x = x + self.self_attn(_fp32_layer_norm(self.norm_mha, x), pos_emb, key_pad_mask)
        return x + self.feed_forward(_fp32_layer_norm(self.norm_ff, x))


class _Upsample1D(nn.Module):
    def __init__(self, channels: int = 512, stride: int = 2) -> None:
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv1d(channels, channels, stride * 2 + 1, stride=1, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        up = x.repeat_interleave(self.stride, dim=2)
        return self.conv(F.pad(up, (self.stride * 2, 0)))


class _UpsampleConformerEncoder(nn.Module):
    def __init__(
        self,
        dim: int = 512,
        heads: int = 8,
        ffn_dim: int = 2048,
        encoder_layers: int = 6,
        up_encoder_layers: int = 4,
    ) -> None:
        super().__init__()
        self.embed = _LinearNoSubsampling(dim, dim, max_len=FLOW_MAX_TOKENS)
        self.after_norm = nn.LayerNorm(dim, eps=1e-5)
        self.pre_lookahead_layer = _PreLookaheadLayer(dim, PRE_LOOKAHEAD_TOKENS)
        self.encoders = nn.ModuleList([_WenetConformerLayer(dim, heads, ffn_dim) for _ in range(encoder_layers)])
        self.up_layer = _Upsample1D(dim, stride=2)
        self.up_embed = _LinearNoSubsampling(dim, dim, max_len=FLOW_MAX_MELS)
        self.up_encoders = nn.ModuleList(
            [_WenetConformerLayer(dim, heads, ffn_dim) for _ in range(up_encoder_layers)]
        )

    def forward(self, xs: Tensor, xs_lens: Tensor) -> Tensor:
        t_tok = xs.shape[1]
        tok_idx = torch.arange(t_tok, device=xs.device).view(1, t_tok)
        valid_tok = tok_idx < xs_lens.long().view(-1, 1)
        tok_mask_f = valid_tok.unsqueeze(-1).to(xs.dtype)
        tok_pad = (~valid_tok).view(-1, 1, 1, t_tok)

        xs, pos_emb = self.embed(xs)
        xs = self.pre_lookahead_layer(xs * tok_mask_f) * tok_mask_f
        for layer in self.encoders:
            xs = layer(xs, pos_emb, tok_pad) * tok_mask_f

        xs = self.up_layer(xs.transpose(1, 2)).transpose(1, 2)
        t_up = xs.shape[1]
        up_lens = xs_lens.long() * 2
        up_idx = torch.arange(t_up, device=xs.device).view(1, t_up)
        valid_up = up_idx < up_lens.view(-1, 1)
        up_mask_f = valid_up.unsqueeze(-1).to(xs.dtype)
        up_pad = (~valid_up).view(-1, 1, 1, t_up)

        xs, pos_emb_up = self.up_embed(xs * up_mask_f)
        xs = xs * up_mask_f
        for layer in self.up_encoders:
            xs = layer(xs, pos_emb_up, up_pad) * up_mask_f
        return _fp32_layer_norm(self.after_norm, xs) * up_mask_f


class _SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int = 320) -> None:
        super().__init__()
        half_dim = dim // 2
        step = math.log(10000.0) / float(half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -step)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: Tensor, scale: float = 1000.0) -> Tensor:
        emb = scale * t.float().view(-1, 1) * self.freqs.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class _TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int = 320, time_embed_dim: int = 1024) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.linear_2: nn.Module = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class _CausalBlock1D(nn.Module):
    def __init__(self, dim: int, dim_out: int) -> None:
        super().__init__()
        self.block = nn.ModuleList([_LeftCausalConv1d(dim, dim_out, 3), nn.Identity(), nn.LayerNorm(dim_out)])

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        h = self.block[0](x * mask)
        h = _fp32_layer_norm(self.block[2], h.transpose(1, 2)).transpose(1, 2)
        return F.mish(h) * mask


class _CausalResnetBlock1D(nn.Module):
    def __init__(self, dim: int, dim_out: int, time_emb_dim: int = 1024) -> None:
        super().__init__()
        self.mlp = nn.ModuleList([nn.Mish(), nn.Linear(time_emb_dim, dim_out)])
        self.block1 = _CausalBlock1D(dim, dim_out)
        self.block2 = _CausalBlock1D(dim_out, dim_out)
        self.res_conv = nn.Conv1d(dim, dim_out, 1)

    def forward(self, x: Tensor, mask: Tensor, time_emb: Tensor) -> Tensor:
        h = self.block1(x, mask)
        h = h + self.mlp[1](F.mish(time_emb)).unsqueeze(-1)
        h = self.block2(h, mask)
        return h + self.res_conv(x * mask) * mask


class _EstimatorSelfAttn(nn.Module):
    def __init__(self, dim: int = 256, heads: int = 8, head_dim: int = 64) -> None:
        super().__init__()
        inner = heads * head_dim
        self.heads = heads
        self.head_dim = head_dim
        self.to_q: nn.Module = nn.Linear(dim, inner, bias=False)
        self.to_k: nn.Module = nn.Linear(dim, inner, bias=False)
        self.to_v: nn.Module = nn.Linear(dim, inner, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(inner, dim, bias=True)])

    def forward(self, x: Tensor, attn_bias: Tensor) -> Tensor:
        bsz, seq_len, _ = x.shape
        q = self.to_q(x).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = self.to_k(x).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = self.to_v(x).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.heads * self.head_dim)
        return self.to_out[0](out)


class _EstimatorGELUProj(nn.Module):
    def __init__(self, dim_in: int = 256, dim_out: int = 1024) -> None:
        super().__init__()
        self.proj: nn.Module = nn.Linear(dim_in, dim_out, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(self.proj(x))


class _EstimatorFFN(nn.Module):
    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        self.net = nn.ModuleList([_EstimatorGELUProj(dim, dim * 4), nn.Identity(), nn.Linear(dim * 4, dim, bias=True)])

    def forward(self, x: Tensor) -> Tensor:
        return self.net[2](self.net[0](x))


class _EstimatorTransformerBlock(nn.Module):
    def __init__(self, dim: int = 256, heads: int = 8, head_dim: int = 64) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = _EstimatorSelfAttn(dim, heads, head_dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = _EstimatorFFN(dim)

    def forward(self, x: Tensor, attn_bias: Tensor) -> Tensor:
        x = x + self.attn1(_fp32_layer_norm(self.norm1, x), attn_bias)
        return x + self.ff(_fp32_layer_norm(self.norm3, x))


class _ConditionalDecoder(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        heads: int = 8,
        head_dim: int = 64,
        time_emb_dim: int = 1024,
        mid_blocks: int = 12,
        blocks_per_stage: int = 4,
    ) -> None:
        super().__init__()
        self.time_embeddings = _SinusoidalPosEmb(320)
        self.time_mlp = _TimestepEmbedding(320, time_emb_dim)
        self.down_blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _CausalResnetBlock1D(320, dim, time_emb_dim),
                        nn.ModuleList(
                            [_EstimatorTransformerBlock(dim, heads, head_dim) for _ in range(blocks_per_stage)]
                        ),
                        _LeftCausalConv1d(dim, dim, 3),
                    ]
                )
            ]
        )
        self.mid_blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _CausalResnetBlock1D(dim, dim, time_emb_dim),
                        nn.ModuleList(
                            [_EstimatorTransformerBlock(dim, heads, head_dim) for _ in range(blocks_per_stage)]
                        ),
                    ]
                )
                for _ in range(mid_blocks)
            ]
        )
        self.up_blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _CausalResnetBlock1D(2 * dim, dim, time_emb_dim),
                        nn.ModuleList(
                            [_EstimatorTransformerBlock(dim, heads, head_dim) for _ in range(blocks_per_stage)]
                        ),
                        _LeftCausalConv1d(dim, dim, 3),
                    ]
                )
            ]
        )
        self.final_block = _CausalBlock1D(dim, dim)
        self.final_proj = nn.Conv1d(dim, 80, 1)

    def forward(
        self,
        x: Tensor,
        mask: Tensor,
        mu: Tensor,
        t: Tensor,
        spks: Tensor,
        cond: Tensor,
        attn_bias: Tensor,
    ) -> Tensor:
        dtype = self.final_proj.weight.dtype
        t_emb = self.time_mlp(self.time_embeddings(t).to(dtype))
        spks_exp = spks.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        h = torch.cat([x, mu, spks_exp, cond], dim=1)

        skips: list[Tensor] = []
        for resnet, tbs, downsample in self.down_blocks:
            h = resnet(h, mask, t_emb)
            ht = h.transpose(1, 2).contiguous()
            for tb in tbs:
                ht = tb(ht, attn_bias)
            h = ht.transpose(1, 2).contiguous() * mask
            skips.append(h)
            h = downsample(h) * mask

        for resnet, tbs in self.mid_blocks:
            h = resnet(h, mask, t_emb)
            ht = h.transpose(1, 2).contiguous()
            for tb in tbs:
                ht = tb(ht, attn_bias)
            h = ht.transpose(1, 2).contiguous() * mask

        for resnet, tbs, upsample in self.up_blocks:
            skip = skips.pop()
            h = torch.cat([h, skip], dim=1)
            h = resnet(h, mask, t_emb)
            ht = h.transpose(1, 2).contiguous()
            for tb in tbs:
                ht = tb(ht, attn_bias)
            h = ht.transpose(1, 2).contiguous() * mask
            h = upsample(h) * mask

        h = self.final_block(h, mask)
        return self.final_proj(h * mask) * mask


class _CausalConditionalCFM(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        heads: int = 8,
        head_dim: int = 64,
        time_emb_dim: int = 1024,
        mid_blocks: int = 12,
        blocks_per_stage: int = 4,
        timesteps: int = FLOW_TIMESTEPS,
    ) -> None:
        super().__init__()
        self.timesteps = timesteps
        self.estimator = _ConditionalDecoder(dim, heads, head_dim, time_emb_dim, mid_blocks, blocks_per_stage)
        t_lin = torch.linspace(0.0, 1.0, timesteps + 1, dtype=torch.bfloat16)
        t_cos = (1.0 - torch.cos(t_lin * 0.5 * math.pi)).float()
        self.register_buffer("t_span", t_cos, persistent=False)

    def forward(self, mu: Tensor, mask: Tensor, noised_mels: Tensor, spks: Tensor, cond: Tensor) -> Tensor:
        dtype = self.estimator.final_proj.weight.dtype
        bsz, _, seq_len = mu.shape
        x = noised_mels.float()
        mu_in = torch.zeros((2 * bsz, 80, seq_len), device=mu.device, dtype=dtype)
        mu_in[:bsz] = mu.to(dtype)
        spks_in = torch.zeros((2 * bsz, 80), device=mu.device, dtype=dtype)
        spks_in[:bsz] = spks.to(dtype)
        cond_in = torch.zeros((2 * bsz, 80, seq_len), device=mu.device, dtype=dtype)
        cond_in[:bsz] = cond.to(dtype)
        mask_in = torch.cat([mask.to(dtype), mask.to(dtype)], dim=0)

        mask_bool = mask_in > 0.5
        has_any = mask_bool.any(dim=-1, keepdim=True)
        eff_valid = mask_bool | (~has_any)
        attn_bias = torch.where(
            eff_valid.unsqueeze(1),
            torch.zeros(1, device=mu.device, dtype=dtype),
            torch.full((1,), torch.finfo(dtype).min, device=mu.device, dtype=dtype),
        )
        x_in = torch.empty((2 * bsz, 80, seq_len), device=mu.device, dtype=dtype)

        for step in range(self.timesteps):
            t_cur = self.t_span[step]
            dt = self.t_span[step + 1] - t_cur
            x_cast = x.to(dtype)
            x_in[:bsz] = x_cast
            x_in[bsz:] = x_cast
            t_in = t_cur.expand(2 * bsz)
            v_pred = self.estimator(x_in, mask_in, mu_in, t_in, spks_in, cond_in, attn_bias).float()
            v_cond, v_uncond = v_pred[:bsz], v_pred[bsz:]
            dxdt = (1.0 + FLOW_CFG_RATE) * v_cond - FLOW_CFG_RATE * v_uncond
            x = x + dt * dxdt
        return x


class CausalMaskedDiffWithXvec(nn.Module):
    """Static-shape Chatterbox S3Gen `flow` with pre-drawn position-aligned `flow_noise`."""

    PROMPT_NOISE_FRAMES = MAX_DEC_PROMPT_MELS  # 500
    TOTAL_NOISE_FRAMES = PROMPT_NOISE_FRAMES + (MAX_UTTERANCE_SPEECH_TOKENS + 16) * TOKEN_MEL_RATIO  # 2,580

    def __init__(
        self,
        *,
        encoder_dim: int = 512,
        encoder_heads: int = 8,
        encoder_ffn_dim: int = 2048,
        encoder_layers: int = 6,
        up_encoder_layers: int = 4,
        decoder_dim: int = 256,
        decoder_heads: int = 8,
        decoder_head_dim: int = 64,
        time_emb_dim: int = 1024,
        mid_blocks: int = 12,
        blocks_per_stage: int = 4,
        timesteps: int = FLOW_TIMESTEPS,
    ) -> None:
        super().__init__()
        self.input_embedding = nn.Embedding(SPEECH_CODE_VOCAB_SIZE, encoder_dim)
        self.spk_embed_affine_layer = nn.Linear(192, 80)
        self.encoder = _UpsampleConformerEncoder(
            encoder_dim, encoder_heads, encoder_ffn_dim, encoder_layers, up_encoder_layers
        )
        self.encoder_proj = nn.Linear(encoder_dim, 80)
        self.decoder = _CausalConditionalCFM(
            decoder_dim, decoder_heads, decoder_head_dim, time_emb_dim, mid_blocks, blocks_per_stage, timesteps
        )

        gen = torch.Generator().manual_seed(FLOW_NOISE_SEED)
        # Match upstream two-part draw (`1000` default cap + extension) so positions < 1000 match seed 0.
        capped = self.PROMPT_NOISE_FRAMES + 1_000 * TOKEN_MEL_RATIO
        extra = max(0, self.TOTAL_NOISE_FRAMES - capped)
        noise = torch.cat(
            [
                torch.randn((1, 80, capped), generator=gen, dtype=torch.float32),
                torch.randn((1, 80, extra), generator=gen, dtype=torch.float32),
            ],
            dim=2,
        )
        self.register_buffer("flow_noise", noise, persistent=False)

    @classmethod
    def from_safetensors_streaming(
        cls,
        s3gen_safetensors_path: str | Path,
        *,
        device: torch.device,
        quantization: str = "bf16",
        allocate: Callable[..., Tensor],
    ) -> tuple[CausalMaskedDiffWithXvec, int]:
        """Stream `s3gen.safetensors` `flow.*` weights onto `device` in BF16 or `b12x` MXFP8."""
        cpu_proto = cls()
        const_buffers = [(name, buf.detach().clone()) for name, buf in cpu_proto.named_buffers()]
        del cpu_proto

        with torch.device("meta"):
            model = cls()

        submodules = dict(model.named_modules())
        for full_name, cpu_buf in const_buffers:
            mod_path, _, buf_name = full_name.rpartition(".")
            owner = submodules[mod_path]
            dst = allocate(cpu_buf.shape, cpu_buf.dtype, device)
            dst.copy_(cpu_buf)
            owner._buffers[buf_name] = dst

        weights_bytes = 0
        with safe_open(str(s3gen_safetensors_path), framework="pt", device="cpu") as handle:
            all_keys = handle.keys()
            flow_keys = [k.removeprefix("flow.") for k in all_keys if k.startswith("flow.")]
            key_set = set(flow_keys)
            consumed: set[str] = set()

            for mod_name, submod in list(submodules.items()):
                if not isinstance(submod, nn.Linear):
                    continue
                w_key = f"{mod_name}.weight"
                b_key = f"{mod_name}.bias"
                if w_key not in key_set:
                    raise KeyError(f"missing S3Gen flow linear weight {w_key}")
                w_cpu = handle.get_tensor("flow." + w_key)
                b_cpu = handle.get_tensor("flow." + b_key) if b_key in key_set else None
                consumed.add(w_key)
                if b_key in key_set:
                    consumed.add(b_key)
                if quantization == "mxfp8" and is_mxfp8_eligible_linear(submod):
                    w_tmp = w_cpu.to(device=device, dtype=torch.bfloat16)
                    b_tmp = b_cpu.to(device=device, dtype=torch.bfloat16) if b_cpu is not None else None
                    mx_mod, nb = ChatterboxMxfp8Linear.from_bf16_weight(w_tmp, b_tmp, allocate=allocate)
                    del w_tmp, b_tmp
                    parent_path, _, attr = mod_name.rpartition(".")
                    parent = submodules[parent_path]
                    if isinstance(parent, nn.ModuleList):
                        parent[int(attr)] = mx_mod
                    else:
                        setattr(parent, attr, mx_mod)
                    weights_bytes += nb
                else:
                    w_dst = allocate(w_cpu.shape, torch.bfloat16, device)
                    w_dst.copy_(w_cpu)
                    submod._parameters["weight"] = nn.Parameter(w_dst, requires_grad=False)
                    weights_bytes += w_dst.numel() * w_dst.element_size()
                    if b_cpu is not None:
                        b_dst = allocate(b_cpu.shape, torch.bfloat16, device)
                        b_dst.copy_(b_cpu)
                        submod._parameters["bias"] = nn.Parameter(b_dst, requires_grad=False)
                        weights_bytes += b_dst.numel() * b_dst.element_size()

            for rel_key in flow_keys:
                if rel_key in consumed:
                    continue
                mod_path, _, param_name = rel_key.rpartition(".")
                submod = submodules[mod_path]
                t_cpu = handle.get_tensor("flow." + rel_key)
                dst = allocate(t_cpu.shape, torch.bfloat16, device)
                dst.copy_(t_cpu)
                submod._parameters[param_name] = nn.Parameter(dst, requires_grad=False)
                weights_bytes += dst.numel() * dst.element_size()
                consumed.add(rel_key)

        for pname, param in model.named_parameters():
            if param.is_meta:
                raise RuntimeError(f"uninitialized S3Gen flow parameter: {pname}")
        model.eval().requires_grad_(False)
        return model, weights_bytes

    def project_speaker(self, campplus_emb: Tensor) -> Tensor:
        """Normalize `[1, 192]` CAMPPlus x-vector and project to `[1, 80]` flow speaker conditioning."""
        normed = F.normalize(campplus_emb.float(), dim=1).to(self.spk_embed_affine_layer.weight.dtype)
        return self.spk_embed_affine_layer(normed)

    def decode_chunk_mels(
        self,
        prompt_tokens: Tensor,
        prompt_token_len: Tensor,
        prompt_feat: Tensor,
        spk_proj: Tensor,
        utterance_tokens: Tensor,
        utterance_len: Tensor,
        decoded_tokens: Tensor,
        is_finished: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run batched bounded-context flow decoding across `B` streams and return `(new_mel_22, n_new_mels, next_decoded_tokens)`."""
        device = utterance_tokens.device
        bsz = utterance_tokens.shape[0]
        fin = is_finished.long().view(bsz) > 0
        u_len = utterance_len.long().view(bsz).clamp(0, MAX_UTTERANCE_SPEECH_TOKENS)
        dec_cur = decoded_tokens.long().view(bsz).clamp(0, MAX_UTTERANCE_SPEECH_TOKENS)
        p_len = prompt_token_len.long().view(bsz).clamp(1, MAX_DEC_PROMPT_TOKENS)

        holdback = torch.where(fin, torch.zeros_like(u_len), torch.full_like(u_len, PRE_LOOKAHEAD_TOKENS))
        avail_end = (u_len - holdback).clamp(min=0)
        new_tok_count = (avail_end - dec_cur).clamp(0, CHUNK_SPEECH_TOKENS + PRE_LOOKAHEAD_TOKENS)
        target_end = dec_cur + new_tok_count
        flow_end = torch.where(fin, target_end, (target_end + PRE_LOOKAHEAD_TOKENS).clamp(max=u_len))

        left_ctx = torch.minimum(dec_cur, torch.full_like(dec_cur, FLOW_LEFT_CONTEXT_TOKENS))
        start_u = dec_cur - left_ctx
        win_u_len = (flow_end - start_u).clamp(0, FLOW_LEFT_CONTEXT_TOKENS + MAX_NEW_CHUNK_TOKENS)
        total_tok_len = (p_len + win_u_len).clamp(1, FLOW_MAX_TOKENS)

        # Assemble `[prompt_tokens[0..P-1] | utterance_tokens[start_u..flow_end-1] | 0]` statically per stream.
        t_idx = torch.arange(FLOW_MAX_TOKENS, device=device, dtype=torch.long).unsqueeze(0)
        p_gather = prompt_tokens.gather(1, t_idx.clamp(max=MAX_DEC_PROMPT_TOKENS - 1).expand(bsz, -1))
        u_pos = (start_u.unsqueeze(1) + (t_idx - p_len.unsqueeze(1))).clamp(0, MAX_UTTERANCE_SPEECH_TOKENS - 1)
        u_gather = utterance_tokens.gather(1, u_pos)
        combined_tokens = torch.where(
            t_idx < p_len.unsqueeze(1),
            p_gather,
            torch.where(t_idx < total_tok_len.unsqueeze(1), u_gather, torch.zeros_like(u_gather)),
        ).clamp(0, SPEECH_CODE_VOCAB_SIZE - 1)

        enc_in = self.input_embedding(combined_tokens)
        enc_out = self.encoder(enc_in, total_tok_len)
        mu = self.encoder_proj(enc_out).transpose(1, 2).contiguous()  # [B, 80, 640]

        lookahead_mels = torch.where(
            fin, torch.zeros_like(total_tok_len), torch.full_like(total_tok_len, PRE_LOOKAHEAD_TOKENS * TOKEN_MEL_RATIO)
        )
        valid_mels = (total_tok_len * TOKEN_MEL_RATIO - lookahead_mels).clamp(0, FLOW_MAX_MELS)
        f_idx = torch.arange(FLOW_MAX_MELS, device=device, dtype=torch.long).unsqueeze(0)
        mel_mask = (f_idx.unsqueeze(1) < valid_mels.view(bsz, 1, 1)).to(torch.float32)

        p_mels = p_len * TOKEN_MEL_RATIO
        utt_noise_pos = (
            self.PROMPT_NOISE_FRAMES + start_u.unsqueeze(1) * TOKEN_MEL_RATIO + (f_idx - p_mels.unsqueeze(1))
        ).clamp(self.PROMPT_NOISE_FRAMES, self.TOTAL_NOISE_FRAMES - 1)
        noise_idx = torch.where(
            f_idx < p_mels.unsqueeze(1), f_idx.clamp(max=self.PROMPT_NOISE_FRAMES - 1), utt_noise_pos
        )
        noised_mels = self.flow_noise.expand(bsz, 80, -1).gather(2, noise_idx.unsqueeze(1).expand(bsz, 80, -1)) * mel_mask

        cond_pad = F.pad(prompt_feat.transpose(1, 2), (0, FLOW_MAX_MELS - MAX_DEC_PROMPT_MELS))
        cond_mels = torch.where(
            f_idx.unsqueeze(1) < p_mels.view(bsz, 1, 1),
            cond_pad,
            torch.zeros_like(cond_pad),
        )

        feat = self.decoder(mu * mel_mask.to(mu.dtype), mel_mask, noised_mels, spk_proj, cond_mels)  # [B, 80, 640] fp32

        new_mel_start = (p_len + left_ctx) * TOKEN_MEL_RATIO
        n_new_mels = (new_tok_count * TOKEN_MEL_RATIO).clamp(0, MAX_NEW_CHUNK_MELS)
        m22_idx = torch.arange(MAX_NEW_CHUNK_MELS, device=device, dtype=torch.long).unsqueeze(0)
        gather_new = (new_mel_start.unsqueeze(1) + m22_idx).clamp(0, FLOW_MAX_MELS - 1)
        new_mel_22 = feat.gather(2, gather_new.unsqueeze(1).expand(bsz, 80, -1))
        new_mask = (m22_idx.unsqueeze(1) < n_new_mels.view(bsz, 1, 1)).to(torch.float32)
        return new_mel_22 * new_mask, n_new_mels, target_end


class _Snake1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(channels))

    def forward(self, x: Tensor) -> Tensor:
        a = self.alpha.view(1, -1, 1)
        return x + (1.0 / (a + 1e-9)) * torch.sin(a * x).pow(2)


class _HiFTResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilations: tuple[int, ...]) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=(kernel_size * d - d) // 2)
                for d in dilations
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=(kernel_size - 1) // 2)
                for _ in dilations
            ]
        )
        self.activations1 = nn.ModuleList([_Snake1d(channels) for _ in dilations])
        self.activations2 = nn.ModuleList([_Snake1d(channels) for _ in dilations])

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        for a1, c1, a2, c2 in zip(self.activations1, self.convs1, self.activations2, self.convs2, strict=True):
            xt = c1(a1(x) * mask) * mask
            xt = c2(a2(xt) * mask) * mask
            x = x + xt
        return x


class _ConvRNNF0Predictor(nn.Module):
    def __init__(self, channels: int = 512) -> None:
        super().__init__()
        self.condnet = nn.ModuleList(
            [
                nn.Conv1d(80, channels, 3, padding=1),
                nn.ELU(),
                nn.Conv1d(channels, channels, 3, padding=1),
                nn.ELU(),
                nn.Conv1d(channels, channels, 3, padding=1),
                nn.ELU(),
                nn.Conv1d(channels, channels, 3, padding=1),
                nn.ELU(),
                nn.Conv1d(channels, channels, 3, padding=1),
                nn.ELU(),
            ]
        )
        self.classifier = nn.Linear(channels, 1)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        for i in range(0, 10, 2):
            x = self.condnet[i + 1](self.condnet[i](x * mask)) * mask
        return torch.abs(self.classifier(x.transpose(1, 2)).squeeze(-1)) * mask.squeeze(1)


class _SourceModuleHnNSF(nn.Module):
    def __init__(
        self,
        nb_harmonics: int = 8,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 10.0,
    ) -> None:
        super().__init__()
        self.nb_harmonics = nb_harmonics
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.voiced_threshold = voiced_threshold
        self.l_linear = nn.Linear(nb_harmonics + 1, 1)

        gen = torch.Generator().manual_seed(HIFT_NOISE_SEED)
        rand_ini = torch.rand((1, nb_harmonics + 1), generator=gen, dtype=torch.float32)
        rand_ini[:, 0] = 0.0
        self.register_buffer("rand_ini", rand_ini, persistent=False)
        self.register_buffer(
            "harmonic_ids", torch.arange(1, nb_harmonics + 2, dtype=torch.float32).view(1, 1, -1), persistent=False
        )
        self.register_buffer(
            "noise_table",
            torch.randn((1, HIFT_NOISE_SAMPLES, nb_harmonics + 1), generator=gen, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, f0_frames: Tensor, valid_mels: Tensor, sample_cursor: Tensor) -> Tensor:
        """Synthesize `[B, 1, MAX_HIFT_SAMPLES]` harmonic-plus-noise source aligned to `valid_mels`."""
        device = f0_frames.device
        bsz = f0_frames.shape[0]
        f0_up = f0_frames.repeat_interleave(SAMPLES_PER_MEL_FRAME, dim=1).unsqueeze(-1)  # [B, 14400, 1]
        fn = f0_up * self.harmonic_ids  # [B, 14400, 9]
        rad = (fn / float(SAMPLE_RATE)).remainder(1.0)
        rad_head = rad[:, :1, :] + self.rand_ini.unsqueeze(1)
        rad = torch.cat([rad_head, rad[:, 1:, :]], dim=1)

        rad_down = F.interpolate(
            rad.transpose(1, 2), scale_factor=1.0 / float(SAMPLES_PER_MEL_FRAME), mode="linear"
        ).transpose(1, 2)  # [B, 30, 9]
        cum = torch.cumsum(rad_down, dim=1) * (2.0 * math.pi * float(SAMPLES_PER_MEL_FRAME))
        # Clamp frames >= valid_mels to valid_mels - 1 so linear upsampling matches unpadded boundary clamping.
        m_idx = torch.arange(MAX_HIFT_MELS, device=device, dtype=torch.long).unsqueeze(0)
        clamp_idx = torch.minimum(m_idx, (valid_mels.long().view(bsz, 1) - 1).clamp(min=0))
        cum_clamped = cum.gather(1, clamp_idx.unsqueeze(-1).expand(bsz, MAX_HIFT_MELS, cum.shape[-1]))
        phase_up = F.interpolate(
            cum_clamped.transpose(1, 2), scale_factor=float(SAMPLES_PER_MEL_FRAME), mode="linear"
        ).transpose(1, 2)
        sines = torch.sin(phase_up) * self.sine_amp

        uv = (f0_up > self.voiced_threshold).to(torch.float32)
        noise_amp = uv * self.noise_std + (1.0 - uv) * (self.sine_amp / 3.0)
        s_idx = torch.arange(MAX_HIFT_SAMPLES, device=device, dtype=torch.long).unsqueeze(0)
        pos = (sample_cursor.long().view(bsz, 1) + s_idx).remainder(HIFT_NOISE_SAMPLES)
        noise_vals = self.noise_table[0].index_select(0, pos.reshape(-1)).view(bsz, MAX_HIFT_SAMPLES, -1)
        noise = noise_amp * noise_vals
        excit = sines * uv + noise
        merged = torch.tanh(self.l_linear(excit)).transpose(1, 2)  # [B, 1, 14400]
        s_mask = (s_idx.unsqueeze(1) < (valid_mels.long().view(bsz, 1, 1) * SAMPLES_PER_MEL_FRAME)).to(torch.float32)
        return merged * s_mask


@dataclass
class S3GenStreamState:
    """Per-slot device streaming state for bounded-context flow and overlap-add HiFT."""

    utterance_tokens: Tensor  # [record_slots, MAX_UTTERANCE_SPEECH_TOKENS] int64
    utterance_len: Tensor  # [record_slots] int64
    decoded_tokens: Tensor  # [record_slots] int64
    source_sample_cursor: Tensor  # [record_slots] int64
    is_first_chunk: Tensor  # [record_slots] int64 (1 before first emitted chunk, 0 afterwards)
    mel_cache: Tensor  # [record_slots, 80, MEL_CACHE_FRAMES] float32
    source_cache: Tensor  # [record_slots, 1, SOURCE_CACHE_SAMPLES] float32
    speech_cache: Tensor  # [record_slots, SOURCE_CACHE_SAMPLES] float32

    @classmethod
    def allocate(cls, device: torch.device, capacity: int = 1) -> S3GenStreamState:
        return cls(
            utterance_tokens=torch.zeros((capacity, MAX_UTTERANCE_SPEECH_TOKENS), device=device, dtype=torch.int64),
            utterance_len=torch.zeros((capacity,), device=device, dtype=torch.int64),
            decoded_tokens=torch.zeros((capacity,), device=device, dtype=torch.int64),
            source_sample_cursor=torch.zeros((capacity,), device=device, dtype=torch.int64),
            is_first_chunk=torch.ones((capacity,), device=device, dtype=torch.int64),
            mel_cache=torch.zeros((capacity, 80, MEL_CACHE_FRAMES), device=device, dtype=torch.float32),
            source_cache=torch.zeros((capacity, 1, SOURCE_CACHE_SAMPLES), device=device, dtype=torch.float32),
            speech_cache=torch.zeros((capacity, SOURCE_CACHE_SAMPLES), device=device, dtype=torch.float32),
        )

    def reset(self) -> None:
        self.utterance_tokens.zero_()
        self.utterance_len.zero_()
        self.decoded_tokens.zero_()
        self.source_sample_cursor.zero_()
        self.is_first_chunk.fill_(1)
        self.mel_cache.zero_()
        self.source_cache.zero_()
        self.speech_cache.zero_()

    def reset_masked(self, mask: Tensor) -> None:
        """Reset streaming caches exclusively for slots where boolean `mask` (`[record_slots]`) is True."""
        m = mask.view(-1).bool()
        m2 = m.unsqueeze(1)
        m3 = m.view(-1, 1, 1)
        self.utterance_tokens.masked_fill_(m2, 0)
        self.utterance_len.masked_fill_(m, 0)
        self.decoded_tokens.masked_fill_(m, 0)
        self.source_sample_cursor.masked_fill_(m, 0)
        self.is_first_chunk.masked_fill_(m, 1)
        self.mel_cache.masked_fill_(m3, 0.0)
        self.source_cache.masked_fill_(m3, 0.0)
        self.speech_cache.masked_fill_(m2, 0.0)


def _fold_weight_norm_dict(raw_sd: dict[str, Tensor]) -> dict[str, Tensor]:
    """Fold `*.parametrizations.weight.original{0,1}` pairs into FP32 `*.weight` tensors."""
    folded: dict[str, Tensor] = {}
    consumed: set[str] = set()
    for key in list(raw_sd.keys()):
        if key.endswith(".parametrizations.weight.original0"):
            prefix = key[: -len(".parametrizations.weight.original0")]
            v_key = f"{prefix}.parametrizations.weight.original1"
            g = raw_sd[key].float()
            v = raw_sd[v_key].float()
            denom = torch.linalg.vector_norm(v, dim=tuple(range(1, v.ndim)), keepdim=True).clamp(min=1e-12)
            folded[f"{prefix}.weight"] = g * (v / denom)
            consumed.add(key)
            consumed.add(v_key)
    for key, val in raw_sd.items():
        if key not in consumed:
            folded[key] = val.float()
    return folded


class ChatterboxHiFTGenerator(nn.Module):
    """Static-shape FP32 `HiFTGenerator` (`mel2wav`) with Conv1d STFT/iSTFT and Hamming overlap-add."""

    N_FFT = 16
    HOP_LEN = 4

    def __init__(self, *, base_channels: int = 512, f0_channels: int = 512) -> None:
        super().__init__()
        self.m_source = _SourceModuleHnNSF()
        self.conv_pre = nn.Conv1d(80, base_channels, 7, 1, padding=3)
        ups_rates = (8, 5, 3)
        ups_kernels = (16, 11, 7)
        self.ups = nn.ModuleList(
            [
                nn.ConvTranspose1d(
                    base_channels // (2**i), base_channels // (2 ** (i + 1)), k, u, padding=(k - u) // 2
                )
                for i, (u, k) in enumerate(zip(ups_rates, ups_kernels, strict=True))
            ]
        )
        self.source_downs = nn.ModuleList(
            [
                nn.Conv1d(18, base_channels // 2, 30, 15, padding=7),
                nn.Conv1d(18, base_channels // 4, 6, 3, padding=1),
                nn.Conv1d(18, base_channels // 8, 1, 1, padding=0),
            ]
        )
        self.source_resblocks = nn.ModuleList(
            [
                _HiFTResBlock(base_channels // 2, 7, (1, 3, 5)),
                _HiFTResBlock(base_channels // 4, 7, (1, 3, 5)),
                _HiFTResBlock(base_channels // 8, 11, (1, 3, 5)),
            ]
        )
        self.resblocks = nn.ModuleList(
            [_HiFTResBlock(base_channels // (2 ** (i + 1)), k, (1, 3, 5)) for i in range(3) for k in (3, 7, 11)]
        )
        self.conv_post = nn.Conv1d(base_channels // 8, 18, 7, 1, padding=3)
        self.f0_predictor = _ConvRNNF0Predictor(f0_channels)

        win = torch.hann_window(self.N_FFT, periodic=True, dtype=torch.float64)
        n = torch.arange(self.N_FFT, dtype=torch.float64)
        k = torch.arange(self.N_FFT // 2 + 1, dtype=torch.float64).unsqueeze(1)
        ang = 2.0 * math.pi * k * n.unsqueeze(0) / float(self.N_FFT)
        freq_scale = torch.tensor([1.0] + [2.0] * (self.N_FFT // 2 - 1) + [1.0], dtype=torch.float64).view(-1, 1)

        self.register_buffer("stft_cos", (torch.cos(ang) * win.unsqueeze(0)).float().unsqueeze(1), persistent=False)
        self.register_buffer("stft_sin", (-torch.sin(ang) * win.unsqueeze(0)).float().unsqueeze(1), persistent=False)
        self.register_buffer(
            "istft_cos",
            ((freq_scale * torch.cos(ang) / float(self.N_FFT)) * win.unsqueeze(0)).float().unsqueeze(1),
            persistent=False,
        )
        self.register_buffer(
            "istft_sin",
            ((-freq_scale * torch.sin(ang) / float(self.N_FFT)) * win.unsqueeze(0)).float().unsqueeze(1),
            persistent=False,
        )
        self.register_buffer("istft_win_sq", (win**2).float().view(1, 1, self.N_FFT), persistent=False)

        n_trim = SAMPLE_RATE // 50  # 480 samples (20 ms silence + 20 ms cosine fade-in)
        trim_fade = torch.zeros(2 * n_trim, dtype=torch.float32)
        trim_fade[n_trim:] = (torch.cos(torch.linspace(math.pi, 0.0, n_trim, dtype=torch.float32)) + 1.0) / 2.0
        self.register_buffer("trim_fade", trim_fade.view(1, 1, 2 * n_trim), persistent=False)
        self.register_buffer(
            "fade_window", torch.hamming_window(2 * SOURCE_CACHE_SAMPLES, periodic=False, dtype=torch.float32), persistent=False
        )

    def load_weights(self, s3gen_safetensors_path: str | Path) -> None:
        raw: dict[str, Tensor] = {}
        with safe_open(str(s3gen_safetensors_path), framework="pt", device="cpu") as handle:
            all_keys = handle.keys()
            for key in all_keys:
                if key.startswith("mel2wav."):
                    raw[key.removeprefix("mel2wav.")] = handle.get_tensor(key)
        self.load_state_dict(_fold_weight_norm_dict(raw), strict=True)

    def _stft_masked(self, s: Tensor, valid_samples: Tensor) -> Tensor:
        bsz, _, cap = s.shape
        pad = self.N_FFT // 2
        length = valid_samples.long().view(bsz, 1).clamp(min=pad + 1, max=cap)
        pos = torch.arange(-pad, cap + pad, device=s.device, dtype=torch.long).unsqueeze(0)
        idx = torch.where(pos < 0, -pos, torch.where(pos < length, pos, 2 * length - 2 - pos)).clamp(0, cap - 1)
        s_pad = s.gather(2, idx.unsqueeze(1))
        return torch.cat(
            [F.conv1d(s_pad, self.stft_cos, stride=self.HOP_LEN), F.conv1d(s_pad, self.stft_sin, stride=self.HOP_LEN)],
            dim=1,
        )

    def _istft_masked(self, mag: Tensor, ph: Tensor, valid_stft_frames: Tensor) -> Tensor:
        bsz = mag.shape[0]
        mag = torch.clamp(mag, max=100.0)
        m = (
            torch.arange(mag.shape[-1], device=mag.device, dtype=torch.long).view(1, 1, -1)
            < valid_stft_frames.long().view(bsz, 1, 1)
        ).to(torch.float32)
        real = mag * torch.cos(ph) * m
        imag = mag * torch.sin(ph) * m
        pad = self.N_FFT // 2
        raw = F.conv_transpose1d(real, self.istft_cos, stride=self.HOP_LEN, padding=pad) + F.conv_transpose1d(
            imag, self.istft_sin, stride=self.HOP_LEN, padding=pad
        )
        env = F.conv_transpose1d(m, self.istft_win_sq, stride=self.HOP_LEN, padding=pad)
        return raw / env.clamp(min=1e-11)

    def _decode_masked(self, mel_30: Tensor, s_14400: Tensor, valid_mels: Tensor) -> Tensor:
        device = mel_30.device
        bsz = mel_30.shape[0]
        m_count = valid_mels.long().view(bsz).clamp(1, MAX_HIFT_MELS)
        m0 = (torch.arange(MAX_HIFT_MELS, device=device).view(1, 1, -1) < m_count.view(bsz, 1, 1)).to(torch.float32)
        valid_stft = m_count * 120 + 1
        m_stft = (
            torch.arange(MAX_HIFT_MELS * 120 + 1, device=device).view(1, 1, -1) < valid_stft.view(bsz, 1, 1)
        ).to(torch.float32)
        s_stft = self._stft_masked(s_14400, m_count * SAMPLES_PER_MEL_FRAME) * m_stft

        masks_u = (
            (torch.arange(MAX_HIFT_MELS * 8, device=device).view(1, 1, -1) < (m_count * 8).view(bsz, 1, 1)).to(
                torch.float32
            ),
            (torch.arange(MAX_HIFT_MELS * 40, device=device).view(1, 1, -1) < (m_count * 40).view(bsz, 1, 1)).to(
                torch.float32
            ),
            m_stft,
        )
        x = self.conv_pre(mel_30 * m0) * m0
        for i in range(3):
            prev_m = m0 if i == 0 else masks_u[i - 1]
            x = self.ups[i](F.leaky_relu(x, 0.1) * prev_m)
            if i == 2:
                x = F.pad(x, (1, 0), mode="reflect")
            mu = masks_u[i]
            x = x * mu
            si = self.source_resblocks[i](self.source_downs[i](s_stft) * mu, mu)
            x = x + si
            xs = (
                self.resblocks[i * 3](x, mu)
                + self.resblocks[i * 3 + 1](x, mu)
                + self.resblocks[i * 3 + 2](x, mu)
            )
            x = xs / 3.0
        x = self.conv_post(F.leaky_relu(x) * m_stft) * m_stft
        wav = self._istft_masked(torch.exp(x[:, :9, :]), torch.sin(x[:, 9:, :]), valid_stft)
        return torch.clamp(wav, -0.99, 0.99)

    def vocode_streaming_step(
        self,
        new_mel_22: Tensor,
        n_new_mels: Tensor,
        is_finished: Tensor,
        state: S3GenStreamState,
        *,
        slots: Tensor | None = None,
        slot_active: Tensor | None = None,
        slot_row_idx: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Vocode `[B, 80, 22]` mel frames with per-slot overlap-add cache and emit `[B, 1, 15360]` PCM + `out_samples`."""
        device = new_mel_22.device
        bsz = new_mel_22.shape[0]
        rec_slots = state.is_first_chunk.shape[0]
        s_ids = (
            torch.arange(bsz, device=device, dtype=torch.long).clamp(max=rec_slots - 1)
            if slots is None
            else slots.view(bsz).long().clamp(0, rec_slots - 1)
        )

        first_i64 = state.is_first_chunk.index_select(0, s_ids)
        cursor_b = state.source_sample_cursor.index_select(0, s_ids)
        mel_cache_b = state.mel_cache.index_select(0, s_ids)
        source_cache_b = state.source_cache.index_select(0, s_ids)
        speech_cache_b = state.speech_cache.index_select(0, s_ids)

        first = first_i64 > 0
        fin = is_finished.long().view(bsz) > 0
        n_new = n_new_mels.long().view(bsz).clamp(0, MAX_NEW_CHUNK_MELS)

        mel_first = F.pad(new_mel_22, (0, MAX_HIFT_MELS - MAX_NEW_CHUNK_MELS))
        mel_cont = torch.cat([mel_cache_b, new_mel_22], dim=2)  # [B, 80, 30]
        mel_in = torch.where(first.view(bsz, 1, 1), mel_first, mel_cont)
        total_mels = torch.where(first, n_new, MEL_CACHE_FRAMES + n_new)
        m_safe = total_mels.clamp(min=1, max=MAX_HIFT_MELS)

        m0 = (torch.arange(MAX_HIFT_MELS, device=device).view(1, 1, -1) < m_safe.view(bsz, 1, 1)).to(torch.float32)
        f0 = self.f0_predictor(mel_in, m0)
        s = self.m_source(f0, m_safe, cursor_b)
        s_head = torch.where(first.view(bsz, 1, 1), s[:, :, :SOURCE_CACHE_SAMPLES], source_cache_b)
        s = torch.cat([s_head, s[:, :, SOURCE_CACHE_SAMPLES:]], dim=2)

        wav = self._decode_masked(mel_in, s, m_safe)  # [B, 1, 14400]
        trim_len = self.trim_fade.shape[-1]
        wav_first = torch.cat([wav[:, :, :trim_len] * self.trim_fade, wav[:, :, trim_len:]], dim=2)
        blended = (
            wav[:, :, :SOURCE_CACHE_SAMPLES] * self.fade_window[:SOURCE_CACHE_SAMPLES].view(1, 1, -1)
            + speech_cache_b.unsqueeze(1) * self.fade_window[SOURCE_CACHE_SAMPLES:].view(1, 1, -1)
        )
        wav_cont = torch.cat([blended, wav[:, :, SOURCE_CACHE_SAMPLES:]], dim=2)
        wav_post = torch.where(first.view(bsz, 1, 1), wav_first, wav_cont)

        # On non-final steps emit `total_mels - 8` frames and save the trailing 8 frames/3840 samples;
        # on final steps emit all `total_mels` frames (0 when first and n_new == 0).
        can_emit_nonfinal = (~fin) & (total_mels > MEL_CACHE_FRAMES)
        out_mels = torch.where(
            fin,
            torch.where(first & (n_new == 0), torch.zeros_like(total_mels), total_mels),
            torch.where(can_emit_nonfinal, total_mels - MEL_CACHE_FRAMES, torch.zeros_like(total_mels)),
        )
        out_samples = out_mels * SAMPLES_PER_MEL_FRAME

        cache_mel_start = (m_safe - MEL_CACHE_FRAMES).clamp(min=0)
        mel_cache_idx = (
            cache_mel_start.unsqueeze(1) + torch.arange(MEL_CACHE_FRAMES, device=device, dtype=torch.long).unsqueeze(0)
        ).clamp(max=MAX_HIFT_MELS - 1)
        next_mel_cache = mel_in.gather(2, mel_cache_idx.unsqueeze(1).expand(bsz, 80, -1))

        cache_samp_start = cache_mel_start * SAMPLES_PER_MEL_FRAME
        samp_cache_idx = (
            cache_samp_start.unsqueeze(1)
            + torch.arange(SOURCE_CACHE_SAMPLES, device=device, dtype=torch.long).unsqueeze(0)
        ).clamp(max=MAX_HIFT_SAMPLES - 1)
        next_src_cache = s.gather(2, samp_cache_idx.unsqueeze(1))
        next_speech_cache = wav_post[:, 0, :].gather(1, samp_cache_idx)

        update_cache = can_emit_nonfinal
        upd_mel_cache = torch.where(update_cache.view(bsz, 1, 1), next_mel_cache, mel_cache_b)
        upd_src_cache = torch.where(update_cache.view(bsz, 1, 1), next_src_cache, source_cache_b)
        upd_speech_cache = torch.where(update_cache.view(bsz, 1), next_speech_cache, speech_cache_b)
        upd_first = torch.where(update_cache, torch.zeros_like(first_i64), first_i64)
        upd_cursor = cursor_b + torch.where(update_cache, out_samples, torch.zeros_like(out_samples))

        if slots is None and slot_active is None and slot_row_idx is None and bsz == rec_slots:
            state.mel_cache.copy_(upd_mel_cache)
            state.source_cache.copy_(upd_src_cache)
            state.speech_cache.copy_(upd_speech_cache)
            state.is_first_chunk.copy_(upd_first)
            state.source_sample_cursor.copy_(upd_cursor)
        else:
            s_arange = torch.arange(rec_slots, device=device, dtype=torch.long)
            match_bs = s_ids.unsqueeze(1) == s_arange.unsqueeze(0)
            s_act = match_bs.any(dim=0) if slot_active is None else slot_active.view(rec_slots).bool()
            s_row = match_bs.to(torch.long).argmax(dim=0) if slot_row_idx is None else slot_row_idx.view(rec_slots).long()
            state.mel_cache.copy_(
                torch.where(s_act.view(rec_slots, 1, 1), upd_mel_cache.index_select(0, s_row), state.mel_cache)
            )
            state.source_cache.copy_(
                torch.where(s_act.view(rec_slots, 1, 1), upd_src_cache.index_select(0, s_row), state.source_cache)
            )
            state.speech_cache.copy_(
                torch.where(s_act.view(rec_slots, 1), upd_speech_cache.index_select(0, s_row), state.speech_cache)
            )
            state.is_first_chunk.copy_(torch.where(s_act, upd_first.index_select(0, s_row), state.is_first_chunk))
            state.source_sample_cursor.copy_(
                torch.where(s_act, upd_cursor.index_select(0, s_row), state.source_sample_cursor)
            )

        pcm_padded = F.pad(wav_post, (0, MAX_OUT_SAMPLES - MAX_HIFT_SAMPLES))
        out_mask = (
            torch.arange(MAX_OUT_SAMPLES, device=device, dtype=torch.long).view(1, 1, MAX_OUT_SAMPLES)
            < out_samples.view(bsz, 1, 1)
        ).to(torch.float32)
        return pcm_padded * out_mask, out_samples
