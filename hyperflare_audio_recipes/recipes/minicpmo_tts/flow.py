# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static-shape CUDA-graph-safe Causal Flow Matching (Conformer + DiT) for MiniCPM-o 5.5 TTS.

Loads ``assets/token2wav_causal_vocoder/{flow.yaml,flow.pt}`` with a restricted ``yaml.SafeLoader``
and executes both reference prompt conditioning (``setup_prompt_cache``) and streaming chunk
synthesis (``forward_chunk_static``) with fixed tensor shapes and zero host synchronization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch import Tensor, nn

FLOW_NOISE_SEED = 123


def _cublas_conv1d(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """Stride-1 dense Conv1d via cuBLAS GEMM so BF16 graphs never allocate external cuDNN workspaces."""
    bsz, c_in, length = x.shape
    c_out, _, k_sz = weight.shape
    out_len = length - k_sz + 1
    patches = x.unfold(2, k_sz, 1).permute(0, 2, 1, 3).reshape(bsz, out_len, c_in * k_sz)
    return F.linear(patches, weight.reshape(c_out, c_in * k_sz), bias).transpose(1, 2)
MAX_PROMPT_TOKENS = 375  # 15.0 s @ 25 Hz
MAX_PROMPT_MELS = MAX_PROMPT_TOKENS * 2  # 750 frames @ 50 Hz
TAIL_HISTORY_TOKENS = 50  # 100 mel frames / 2
TAIL_HISTORY_MELS = 100
PRE_LOOKAHEAD_TOKENS = 3
MAX_CHUNK_OUT_TOKENS = 12  # covers 8-token streaming chunks and <= 11-token EOS flushes
MAX_CHUNK_IN_TOKENS = MAX_CHUNK_OUT_TOKENS + PRE_LOOKAHEAD_TOKENS  # 15
MAX_CHUNK_OUT_MELS = MAX_CHUNK_OUT_TOKENS * 2  # 24


class _TaggedSafeLoader(yaml.SafeLoader):
    """Restricted YAML loader converting HyperPyYAML ``!new:`` tags into plain dicts."""


def _construct_tagged_node(loader: yaml.SafeLoader, tag_suffix: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.MappingNode):
        data = loader.construct_mapping(node, deep=True)
        data["__target__"] = tag_suffix
        return data
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_TaggedSafeLoader.add_multi_constructor("!new:", _construct_tagged_node)
_TaggedSafeLoader.add_multi_constructor("!name:", _construct_tagged_node)


@dataclass
class FlowPromptState:
    """Persistent reference-voice prompt conditioning arena (`S` feature slots)."""

    prompt_tokens: Tensor  # [S, MAX_PROMPT_TOKENS] int64
    prompt_token_len: Tensor  # [S] int64
    spk_proj: Tensor  # [S, 80] dtype
    prompt_kv1: Tensor  # [S, 6, 8, MAX_PROMPT_TOKENS, 128] dtype
    prompt_kv2: Tensor  # [S, 4, 8, MAX_PROMPT_MELS, 128] dtype
    prompt_dit_kv: Tensor  # [S, 10, 16, 2, 8, MAX_PROMPT_MELS, 128] dtype
    init_lookahead_conv: Tensor  # [S, 512, 2] dtype
    init_upsample_conv: Tensor  # [S, 512, 4] dtype
    init_dit_conv: Tensor  # [S, 10, 16, 2, 1024, 2] dtype

    @classmethod
    def allocate(
        cls,
        slots: int,
        *,
        n_timesteps: int,
        enc_layers: int,
        up_layers: int,
        enc_heads: int,
        enc_dim: int,
        dit_depth: int,
        dit_heads: int,
        dit_dim: int,
        out_channels: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> FlowPromptState:
        enc_kv_dim = (enc_dim // enc_heads) * 2
        dit_kv_dim = (dit_dim // dit_heads) * 2
        return cls(
            prompt_tokens=torch.zeros((slots, MAX_PROMPT_TOKENS), device=device, dtype=torch.long),
            prompt_token_len=torch.ones((slots,), device=device, dtype=torch.long),
            spk_proj=torch.zeros((slots, out_channels), device=device, dtype=dtype),
            prompt_kv1=torch.zeros((slots, enc_layers, enc_heads, MAX_PROMPT_TOKENS, enc_kv_dim), device=device, dtype=dtype),
            prompt_kv2=torch.zeros((slots, up_layers, enc_heads, MAX_PROMPT_MELS, enc_kv_dim), device=device, dtype=dtype),
            prompt_dit_kv=torch.zeros(
                (slots, n_timesteps, dit_depth, 2, dit_heads, MAX_PROMPT_MELS, dit_kv_dim),
                device=device,
                dtype=dtype,
            ),
            init_lookahead_conv=torch.zeros((slots, enc_dim, 2), device=device, dtype=dtype),
            init_upsample_conv=torch.zeros((slots, enc_dim, 4), device=device, dtype=dtype),
            init_dit_conv=torch.zeros((slots, n_timesteps, dit_depth, 2, dit_dim * 2, 2), device=device, dtype=dtype),
        )


@dataclass
class FlowStreamState:
    """Per-slot rolling Conformer + DiT streaming caches (`S` physical request slots, right-aligned history tails)."""

    lookahead_conv: Tensor  # [S, 512, 2]
    upsample_conv: Tensor  # [S, 512, 4]
    tail_kv1: Tensor  # [S, 6, 1, 8, TAIL_HISTORY_TOKENS, 128]
    tail_kv2: Tensor  # [S, 4, 1, 8, TAIL_HISTORY_MELS, 128]
    tail_len1: Tensor  # [S] int64 (0..50)
    dit_conv: Tensor  # [S, 10, 16, 2, 1024, 2]
    tail_dit_kv: Tensor  # [S, 10, 16, 2, 8, TAIL_HISTORY_MELS, 128]
    tail_len2: Tensor  # [S] int64 (0..100)

    @classmethod
    def allocate(
        cls,
        slots: int = 1,
        *,
        n_timesteps: int,
        enc_layers: int,
        up_layers: int,
        enc_heads: int,
        enc_dim: int,
        dit_depth: int,
        dit_heads: int,
        dit_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> FlowStreamState:
        enc_kv_dim = (enc_dim // enc_heads) * 2
        dit_kv_dim = (dit_dim // dit_heads) * 2
        return cls(
            lookahead_conv=torch.zeros((slots, enc_dim, 2), device=device, dtype=dtype),
            upsample_conv=torch.zeros((slots, enc_dim, 4), device=device, dtype=dtype),
            tail_kv1=torch.zeros(
                (slots, enc_layers, 1, enc_heads, TAIL_HISTORY_TOKENS, enc_kv_dim), device=device, dtype=dtype
            ),
            tail_kv2=torch.zeros(
                (slots, up_layers, 1, enc_heads, TAIL_HISTORY_MELS, enc_kv_dim), device=device, dtype=dtype
            ),
            tail_len1=torch.zeros((slots,), device=device, dtype=torch.long),
            dit_conv=torch.zeros((slots, n_timesteps, dit_depth, 2, dit_dim * 2, 2), device=device, dtype=dtype),
            tail_dit_kv=torch.zeros(
                (slots, n_timesteps, dit_depth, 2, dit_heads, TAIL_HISTORY_MELS, dit_kv_dim),
                device=device,
                dtype=dtype,
            ),
            tail_len2=torch.zeros((slots,), device=device, dtype=torch.long),
        )

    def reset_slots(self, reset_mask: Tensor) -> None:
        """Zero rolling Conformer + DiT caches only for physical slots marked in boolean `reset_mask` `[S]`."""
        s = reset_mask.shape[0]
        self.lookahead_conv.masked_fill_(reset_mask.view(s, 1, 1), 0)
        self.upsample_conv.masked_fill_(reset_mask.view(s, 1, 1), 0)
        self.tail_kv1.masked_fill_(reset_mask.view(s, 1, 1, 1, 1, 1), 0)
        self.tail_kv2.masked_fill_(reset_mask.view(s, 1, 1, 1, 1, 1), 0)
        self.tail_len1.masked_fill_(reset_mask, 0)
        self.dit_conv.masked_fill_(reset_mask.view(s, 1, 1, 1, 1, 1), 0)
        self.tail_dit_kv.masked_fill_(reset_mask.view(s, 1, 1, 1, 1, 1, 1), 0)
        self.tail_len2.masked_fill_(reset_mask, 0)

    def reset_from_prompt(
        self,
        prompt: FlowPromptState,
        slot: Tensor,
        *,
        req_slot: Tensor | None = None,
        active: Tensor | None = None,
    ) -> None:
        """Initialize `req_slot` from `prompt[slot]` when `active` is true, leaving all other slots unchanged."""
        dev = self.tail_len1.device
        s_idx = torch.zeros((1,), device=dev, dtype=torch.int64) if req_slot is None else req_slot.view(1).long()
        act = torch.ones((1,), device=dev, dtype=torch.bool) if active is None else active.view(1).bool()

        init_la = prompt.init_lookahead_conv.index_select(0, slot)
        init_up = prompt.init_upsample_conv.index_select(0, slot)
        init_dit = prompt.init_dit_conv.index_select(0, slot)

        cur_la = self.lookahead_conv.index_select(0, s_idx)
        cur_up = self.upsample_conv.index_select(0, s_idx)
        cur_dit = self.dit_conv.index_select(0, s_idx)
        cur_kv1 = self.tail_kv1.index_select(0, s_idx)
        cur_kv2 = self.tail_kv2.index_select(0, s_idx)
        cur_dit_kv = self.tail_dit_kv.index_select(0, s_idx)
        cur_l1 = self.tail_len1.index_select(0, s_idx)
        cur_l2 = self.tail_len2.index_select(0, s_idx)

        self.lookahead_conv.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1), init_la, cur_la))
        self.upsample_conv.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1), init_up, cur_up))
        self.dit_conv.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1, 1, 1, 1), init_dit, cur_dit))
        self.tail_kv1.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1, 1, 1, 1), torch.zeros_like(cur_kv1), cur_kv1))
        self.tail_kv2.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1, 1, 1, 1), torch.zeros_like(cur_kv2), cur_kv2))
        self.tail_dit_kv.index_copy_(
            0, s_idx, torch.where(act.view(1, 1, 1, 1, 1, 1, 1), torch.zeros_like(cur_dit_kv), cur_dit_kv)
        )
        self.tail_len1.index_copy_(0, s_idx, torch.where(act, torch.zeros_like(cur_l1), cur_l1))
        self.tail_len2.index_copy_(0, s_idx, torch.where(act, torch.zeros_like(cur_l2), cur_l2))


class EspnetRelPositionalEncoding(nn.Module):
    """Precomputed relative sinusoidal positional table supporting direct 2D offset gather."""

    def __init__(self, d_model: int, max_len: int = 2048) -> None:
        super().__init__()
        self.d_model = d_model
        self.xscale = math.sqrt(d_model)
        self.center = max_len - 1
        pe_positive = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe_negative = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / d_model)
        )
        pe_positive[:, 0::2] = torch.sin(position * div_term)
        pe_positive[:, 1::2] = torch.cos(position * div_term)
        pe_negative[:, 0::2] = torch.sin(-1.0 * position * div_term)
        pe_negative[:, 1::2] = torch.cos(-1.0 * position * div_term)
        pe_positive = torch.flip(pe_positive, [0])
        pe_negative = pe_negative[1:]
        pe = torch.cat([pe_positive, pe_negative], dim=0)  # [2 * max_len - 1, d_model]
        self.register_buffer("pe", pe, persistent=False)

    def scale_input(self, x: Tensor) -> Tensor:
        return x * self.xscale

    def gather_2d(self, q_pos: Tensor, k_pos: Tensor) -> Tensor:
        """Gather [Q, K, D] relative embeddings for query positions `q_pos` [Q] and key positions `k_pos` [K]."""
        diff = q_pos.unsqueeze(1) - k_pos.unsqueeze(0)  # [Q, K]
        idx = (self.center - diff).clamp(0, self.pe.shape[0] - 1)
        return self.pe.index_select(0, idx.reshape(-1)).view(q_pos.shape[0], k_pos.shape[0], self.d_model)


class LinearNoSubsampling(nn.Module):
    def __init__(self, idim: int, odim: int) -> None:
        super().__init__()
        self.out = nn.Sequential(
            nn.Linear(idim, odim),
            nn.LayerNorm(odim, eps=1e-5),
            nn.Dropout(0.0),
        )
        self.pos_enc = EspnetRelPositionalEncoding(odim)

    def project(self, x: Tensor) -> Tensor:
        return self.pos_enc.scale_input(self.out(x))


class RelPositionMultiHeadedAttention(nn.Module):
    def __init__(self, n_head: int, n_feat: int, key_bias: bool = True) -> None:
        super().__init__()
        self.d_k = n_feat // n_head
        self.h = n_head
        self.linear_q = nn.Linear(n_feat, n_feat)
        self.linear_k = nn.Linear(n_feat, n_feat, bias=key_bias)
        self.linear_v = nn.Linear(n_feat, n_feat)
        self.linear_out = nn.Linear(n_feat, n_feat)
        self.linear_pos = nn.Linear(n_feat, n_feat, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(self.h, self.d_k))

    def project_kv(self, x: Tensor) -> Tensor:
        bsz, seqlen, _ = x.shape
        k = self.linear_k(x).view(bsz, seqlen, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(bsz, seqlen, self.h, self.d_k).transpose(1, 2)
        return torch.cat([k, v], dim=-1)  # [B, H, T, 2*d_k]

    def forward_with_kv(
        self,
        query: Tensor,
        kv_all: Tensor,
        pe_2d: Tensor,
        valid_k: Tensor,
    ) -> Tensor:
        """Attend `query` [1, Q, D] against `kv_all` [1, H, K, 2*d_k] with relative `pe_2d` [Q, K, D] and bool `valid_k` [1, 1, 1, K]."""
        bsz, q_len, _ = query.shape
        k_len = kv_all.shape[2]
        q = self.linear_q(query).view(bsz, q_len, self.h, self.d_k).transpose(1, 2)  # [B, H, Q, d_k]
        k, v = kv_all.chunk(2, dim=-1)
        p = self.linear_pos(pe_2d.to(query.dtype)).view(q_len, k_len, self.h, self.d_k).permute(2, 0, 1, 3)  # [H, Q, K, d_k]

        q_u = q + self.pos_bias_u.view(1, self.h, 1, self.d_k)
        q_v = q + self.pos_bias_v.view(1, self.h, 1, self.d_k)
        ac = torch.matmul(q_u, k.transpose(-2, -1))
        bd = torch.einsum("bhqd,hqkd->bhqk", q_v, p)
        scores = ((ac + bd) / math.sqrt(self.d_k)).float()
        scores = scores.masked_fill(~valid_k, -1e9)
        attn = torch.softmax(scores, dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, q_len, self.h * self.d_k)
        return self.linear_out(out)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, idim: int, hidden_units: int) -> None:
        super().__init__()
        self.w_1 = nn.Linear(idim, hidden_units)
        self.activation = nn.SiLU()
        self.w_2 = nn.Linear(hidden_units, idim)

    def forward(self, xs: Tensor) -> Tensor:
        return self.w_2(self.activation(self.w_1(xs)))


class ConformerEncoderLayer(nn.Module):
    def __init__(self, size: int, heads: int, linear_units: int, key_bias: bool = True) -> None:
        super().__init__()
        self.self_attn = RelPositionMultiHeadedAttention(heads, size, key_bias=key_bias)
        self.feed_forward = PositionwiseFeedForward(size, linear_units)
        self.norm_ff = nn.LayerNorm(size, eps=1e-12)
        self.norm_mha = nn.LayerNorm(size, eps=1e-12)

    def forward_prompt(self, x: Tensor, pe_2d: Tensor, valid_q: Tensor, valid_k: Tensor) -> tuple[Tensor, Tensor]:
        xn = self.norm_mha(x)
        kv = self.self_attn.project_kv(xn)
        x = x + self.self_attn.forward_with_kv(xn, kv, pe_2d, valid_k)
        x = x + self.feed_forward(self.norm_ff(x))
        x = x * valid_q
        return x, kv

    def forward_chunk(
        self,
        x: Tensor,
        prompt_kv: Tensor,
        tail_kv: Tensor,
        pe_2d: Tensor,
        valid_q: Tensor,
        valid_k: Tensor,
    ) -> tuple[Tensor, Tensor]:
        xn = self.norm_mha(x)
        new_kv = self.self_attn.project_kv(xn)
        kv_all = torch.cat([prompt_kv, tail_kv, new_kv], dim=2)
        x = x + self.self_attn.forward_with_kv(xn, kv_all, pe_2d, valid_k)
        x = x + self.feed_forward(self.norm_ff(x))
        x = x * valid_q
        return x, new_kv


class PreLookaheadLayer(nn.Module):
    def __init__(self, channels: int, pre_lookahead_len: int = 3) -> None:
        super().__init__()
        self.channels = channels
        self.pre_lookahead_len = pre_lookahead_len
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=pre_lookahead_len + 1, stride=1, padding=0)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, stride=1, padding=0)

    def forward_static(self, inputs: Tensor, valid_out_len: Tensor, cache: Tensor) -> tuple[Tensor, Tensor]:
        """Run lookahead conv1 + causal conv2 on `inputs` [1, T + 3, C] and update 2-frame `cache` [1, C, 2]."""
        h1 = F.leaky_relu(_cublas_conv1d(inputs.transpose(1, 2), self.conv1.weight, self.conv1.bias))  # [1, C, T]
        t_out = h1.shape[2]
        m = (torch.arange(t_out, device=h1.device).view(1, 1, t_out) < valid_out_len.view(1, 1, 1)).to(h1.dtype)
        h1 = h1 * m
        comb = torch.cat([cache, h1], dim=2)  # [1, C, 2 + T]
        gather_idx = (torch.arange(2, device=h1.device).view(1, 1, 2) + valid_out_len.view(1, 1, 1)).expand(1, self.channels, 2)
        new_cache = comb.gather(2, gather_idx)
        h2 = _cublas_conv1d(comb, self.conv2.weight, self.conv2.bias).transpose(1, 2)
        out = (h2 + inputs[:, :t_out]) * m.transpose(1, 2)
        return out, new_cache


class Upsample1D(nn.Module):
    def __init__(self, channels: int, out_channels: int, stride: int = 2) -> None:
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels
        self.stride = stride
        self.conv = nn.Conv1d(channels, out_channels, stride * 2 + 1, stride=1, padding=0)

    def forward_static(self, inputs: Tensor, valid_in_len: Tensor, cache: Tensor) -> tuple[Tensor, Tensor]:
        """Upsample [1, T, C] -> [1, 2*T, C] via nearest repeat + 5-tap causal conv with 4-frame `cache` [1, C, 4]."""
        up = inputs.transpose(1, 2).repeat_interleave(self.stride, dim=2)  # [1, C, 2*T]
        valid_up = valid_in_len * self.stride
        t_up = up.shape[2]
        m = (torch.arange(t_up, device=up.device).view(1, 1, t_up) < valid_up.view(1, 1, 1)).to(up.dtype)
        up = up * m
        comb = torch.cat([cache, up], dim=2)  # [1, C, 4 + 2*T]
        c_len = self.stride * 2
        gather_idx = (torch.arange(c_len, device=up.device).view(1, 1, c_len) + valid_up.view(1, 1, 1)).expand(
            1, self.channels, c_len
        )
        new_cache = comb.gather(2, gather_idx)
        out = _cublas_conv1d(comb, self.conv.weight, self.conv.bias) * m
        return out.transpose(1, 2), new_cache


class UpsampleConformerEncoderV2(nn.Module):
    def __init__(
        self,
        input_size: int = 512,
        output_size: int = 512,
        pre_lookahead_len: int = 3,
        num_blocks: int = 6,
        num_up_blocks: int = 4,
        up_stride: int = 2,
        attention_heads: int = 8,
        key_bias: bool = True,
        linear_units: int = 2048,
    ) -> None:
        super().__init__()
        self.output_dim = output_size
        self.embed = LinearNoSubsampling(input_size, output_size)
        self.after_norm = nn.LayerNorm(output_size, eps=1e-5)
        self.pre_lookahead_layer = PreLookaheadLayer(output_size, pre_lookahead_len)
        self.encoders = nn.ModuleList(
            [ConformerEncoderLayer(output_size, attention_heads, linear_units, key_bias) for _ in range(num_blocks)]
        )
        self.up_layer = Upsample1D(output_size, output_size, up_stride)
        self.up_embed = LinearNoSubsampling(input_size, output_size)
        self.up_encoders = nn.ModuleList(
            [ConformerEncoderLayer(output_size, attention_heads, linear_units, key_bias) for _ in range(num_up_blocks)]
        )


class _DiTAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, head_dim: int = 64) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner_dim = num_heads * head_dim
        self.to_q = nn.Linear(dim, inner_dim, bias=True)
        self.to_k = nn.Linear(dim, inner_dim, bias=True)
        self.to_v = nn.Linear(dim, inner_dim, bias=True)
        self.q_norm = nn.LayerNorm(head_dim)
        self.k_norm = nn.LayerNorm(head_dim)
        self.proj = nn.Linear(inner_dim, dim)

    def forward_with_cache(
        self,
        x: Tensor,
        hist_kv: Tensor | None,
        valid_k: Tensor,
    ) -> tuple[Tensor, Tensor]:
        bsz, seqlen, _ = x.shape
        q = self.q_norm(self.to_q(x).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.to_k(x).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2))
        v = self.to_v(x).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        new_kv = torch.cat([k, v], dim=-1)  # [2, H, T, 2*head_dim]
        if hist_kv is not None:
            k_hist, v_hist = hist_kv.chunk(2, dim=-1)
            k_all = torch.cat([k_hist, k], dim=2)
            v_all = torch.cat([v_hist, v], dim=2)
        else:
            k_all, v_all = k, v
        scores = (torch.matmul(q, k_all.transpose(-2, -1)).float() * (self.head_dim ** (-0.5))).masked_fill(
            ~valid_k, -1e9
        )
        probs = torch.softmax(scores, dim=-1).to(v_all.dtype)
        out = torch.matmul(probs, v_all).transpose(1, 2).reshape(bsz, seqlen, self.num_heads * self.head_dim)
        return self.proj(out), new_kv


class _DiTMLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Transpose(nn.Module):
    def __init__(self, dim0: int, dim1: int) -> None:
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x: Tensor) -> Tensor:
        return x.transpose(self.dim0, self.dim1)


class _DiTCausalConv1d(nn.Conv1d):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__(in_channels, out_channels, kernel_size)
        self.pad_len = kernel_size - 1

    def forward_static(self, x: Tensor, valid_len: Tensor, cache: Tensor) -> tuple[Tensor, Tensor]:
        # x: [B, C, T], cache: [B, C, 2]
        bsz, ch, t_len = x.shape
        m = (torch.arange(t_len, device=x.device).view(1, 1, t_len) < valid_len.view(1, 1, 1)).to(x.dtype)
        xm = x * m
        comb = torch.cat([cache, xm], dim=2)
        gather_idx = (torch.arange(self.pad_len, device=x.device).view(1, 1, self.pad_len) + valid_len.view(1, 1, 1)).expand(
            bsz, ch, self.pad_len
        )
        new_cache = comb.gather(2, gather_idx)
        out = _cublas_conv1d(comb, self.weight, self.bias) * m
        return out, new_cache


class _DiTCausalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.channels = channels
        # Keep exact Sequential indices [1, 3, 6] matching flow.pt state_dict keys (`conv.block.1/3/6.*`).
        self.block = nn.Sequential(
            _Transpose(1, 2),
            _DiTCausalConv1d(channels, channels, kernel_size),
            _Transpose(1, 2),
            nn.LayerNorm(channels),
            nn.Mish(),
            _Transpose(1, 2),
            _DiTCausalConv1d(channels, channels, kernel_size),
            _Transpose(1, 2),
        )

    def forward_static(self, x: Tensor, valid_len: Tensor, cnn_cache: Tensor) -> tuple[Tensor, Tensor]:
        c1, c2 = cnn_cache.split(self.channels, dim=1)
        h = x.transpose(1, 2)
        h, nc1 = self.block[1].forward_static(h, valid_len, c1)
        h = self.block[4](self.block[3](h.transpose(1, 2))).transpose(1, 2)
        h, nc2 = self.block[6].forward_static(h, valid_len, c2)
        return h.transpose(1, 2), torch.cat([nc1, nc2], dim=1)


class _TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(freq_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        half = freq_size // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / half)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: Tensor) -> Tensor:
        args = (t.float() * 1000.0)[:, None] * self.freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(t.dtype)
        return self.mlp(emb)


class _DiTBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, head_dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = _DiTAttention(hidden_size, num_heads, head_dim)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = _DiTMLP(hidden_size, int(hidden_size * mlp_ratio))
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.conv = _DiTCausalConvBlock(hidden_size, kernel_size=3)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 9 * hidden_size, bias=True))

    def forward_static(
        self,
        x: Tensor,
        c: Tensor,
        valid_len: Tensor,
        valid_q: Tensor,
        valid_k: Tensor,
        cnn_cache: Tensor,
        hist_kv: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp, s_conv, sc_conv, g_conv = self.adaLN_modulation(c).chunk(9, dim=-1)
        h_att, new_kv = self.attn.forward_with_cache(self.norm1(x) * (1.0 + sc_msa) + s_msa, hist_kv, valid_k)
        x = (x + g_msa * h_att) * valid_q
        h_conv, new_cnn = self.conv.forward_static(self.norm3(x) * (1.0 + sc_conv) + s_conv, valid_len, cnn_cache)
        x = (x + g_conv * h_conv) * valid_q
        x = (x + g_mlp * self.mlp(self.norm2(x) * (1.0 + sc_mlp) + s_mlp)) * valid_q
        return x, new_cnn, new_kv


class _DiTFinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int) -> None:
        super().__init__()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return self.linear(self.norm_final(x) * (1.0 + scale) + shift)


class DiT(nn.Module):
    def __init__(
        self,
        in_channels: int = 320,
        out_channels: int = 80,
        mlp_ratio: float = 4.0,
        depth: int = 16,
        num_heads: int = 8,
        head_dim: int = 64,
        hidden_size: int = 512,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.depth = depth
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.t_embedder = _TimestepEmbedder(hidden_size)
        self.in_proj = nn.Linear(in_channels, hidden_size)
        self.blocks = nn.ModuleList([_DiTBlock(hidden_size, num_heads, head_dim, mlp_ratio) for _ in range(depth)])
        self.final_layer = _DiTFinalLayer(hidden_size, out_channels)


class CausalConditionalCFM(nn.Module):
    def __init__(self, estimator: DiT, inference_cfg_rate: float = 0.7, n_timesteps: int = 10) -> None:
        super().__init__()
        self.estimator = estimator
        self.inference_cfg_rate = inference_cfg_rate
        self.out_channels = estimator.out_channels
        self.n_timesteps = n_timesteps
        gen = torch.Generator().manual_seed(FLOW_NOISE_SEED)
        self.register_buffer(
            "rand_noise",
            torch.randn((1, self.out_channels, 50 * 600), generator=gen, dtype=torch.float32),
            persistent=False,
        )
        t_lin = torch.linspace(0.0, 1.0, n_timesteps + 1, dtype=torch.float32)
        self.register_buffer("t_span", 1.0 - torch.cos(t_lin * 0.5 * math.pi), persistent=False)


class CausalMaskedDiffWithXvec(nn.Module):
    """Static-shape Causal Flow Matching decoder loaded from ``flow.yaml`` + ``flow.pt``."""

    def __init__(
        self,
        encoder: UpsampleConformerEncoderV2,
        decoder: CausalConditionalCFM,
        input_size: int = 512,
        output_size: int = 80,
        spk_embed_dim: int = 192,
        vocab_size: int = 6561,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.vocab_size = vocab_size
        self.pre_lookahead_len = encoder.pre_lookahead_layer.pre_lookahead_len
        self.up_rate = encoder.up_layer.stride
        self.input_embedding = nn.Embedding(vocab_size, input_size)
        self.spk_embed_affine_layer = nn.Linear(spk_embed_dim, output_size)
        self.encoder = encoder
        self.encoder_proj = nn.Linear(encoder.output_dim, output_size)
        self.decoder = decoder

    @classmethod
    def from_vocoder_dir(cls, vocoder_dir: str | Path, n_timesteps: int = 10) -> CausalMaskedDiffWithXvec:
        vdir = Path(vocoder_dir)
        cfg = yaml.load((vdir / "flow.yaml").read_text(), Loader=_TaggedSafeLoader)["flow"]
        enc_cfg = cfg["encoder"]
        dec_cfg = cfg["decoder"]
        est_cfg = dec_cfg["estimator"]
        encoder = UpsampleConformerEncoderV2(
            input_size=int(enc_cfg["input_size"]),
            output_size=int(enc_cfg["output_size"]),
            pre_lookahead_len=int(enc_cfg["pre_lookahead_len"]),
            num_blocks=int(enc_cfg["num_blocks"]),
            num_up_blocks=int(enc_cfg["num_up_blocks"]),
            up_stride=int(enc_cfg["up_stride"]),
            attention_heads=int(enc_cfg["attention_heads"]),
            key_bias=bool(enc_cfg["key_bias"]),
            linear_units=int(enc_cfg["linear_units"]),
        )
        estimator = DiT(
            in_channels=int(est_cfg["in_channels"]),
            out_channels=int(est_cfg["out_channels"]),
            mlp_ratio=float(est_cfg["mlp_ratio"]),
            depth=int(est_cfg["depth"]),
            num_heads=int(est_cfg["num_heads"]),
            head_dim=int(est_cfg["head_dim"]),
            hidden_size=int(est_cfg["hidden_size"]),
        )
        decoder = CausalConditionalCFM(
            estimator=estimator,
            inference_cfg_rate=float(dec_cfg["inference_cfg_rate"]),
            n_timesteps=n_timesteps,
        )
        model = cls(
            encoder=encoder,
            decoder=decoder,
            input_size=int(cfg["input_size"]),
            output_size=int(cfg["output_size"]),
            spk_embed_dim=int(cfg["spk_embed_dim"]),
            vocab_size=int(cfg["vocab_size"]),
        )
        sd = torch.load(vdir / "flow.pt", map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        non_buffers = {"encoder.embed.pos_enc.pe", "encoder.up_embed.pos_enc.pe", "decoder.estimator.t_embedder.freqs", "decoder.rand_noise", "decoder.t_span"}
        missing = [m for m in missing if m not in non_buffers]
        if missing or unexpected:
            raise ValueError(f"flow.pt weight mismatch: missing={missing}, unexpected={unexpected}")
        return model

    def setup_prompt_cache(
        self,
        prompt_tokens: Tensor,
        prompt_token_len: Tensor,
        prompt_mel: Tensor,
        spk_emb: Tensor,
        prompt_state: FlowPromptState,
        slot: Tensor,
        *,
        active: Tensor | None = None,
    ) -> None:
        """Populate `prompt_state[slot]` from static `[1, 375]` prompt tokens and `[1, 750, 80]` prompt mel."""
        dtype = self.input_embedding.weight.dtype
        device = prompt_tokens.device
        act = None if active is None else active.view(1).bool()
        p_len = prompt_token_len.long().clamp(1, MAX_PROMPT_TOKENS)  # [1]
        p_mel_len = p_len * self.up_rate  # [1]

        def _commit_prompt_field(target: Tensor, value: Tensor) -> None:
            if act is None:
                target.index_copy_(0, slot, value)
            else:
                cur = target.index_select(0, slot)
                mask_nd = act.view(1, *([1] * (target.ndim - 1)))
                target.index_copy_(0, slot, torch.where(mask_nd, value, cur))

        _commit_prompt_field(prompt_state.prompt_tokens, prompt_tokens[:, :MAX_PROMPT_TOKENS])
        _commit_prompt_field(prompt_state.prompt_token_len, p_len)
        spk_norm = F.normalize(spk_emb.float(), dim=1).to(dtype)
        spk_proj = self.spk_embed_affine_layer(spk_norm)  # [1, 80]
        _commit_prompt_field(prompt_state.spk_proj, spk_proj)

        # Build [1, MAX_PROMPT_TOKENS + 3] = [prompt_0..prompt_{P-1}, prompt_0, prompt_1, prompt_2, 0...]
        ext_idx = torch.arange(MAX_PROMPT_TOKENS + PRE_LOOKAHEAD_TOKENS, device=device)
        src_idx = torch.where(
            ext_idx < p_len,
            ext_idx,
            (ext_idx - p_len).clamp(0, PRE_LOOKAHEAD_TOKENS - 1),
        ).clamp(0, MAX_PROMPT_TOKENS - 1)
        tok_in = prompt_tokens.index_select(1, src_idx)  # [1, 378]
        valid_ext = (ext_idx < (p_len + PRE_LOOKAHEAD_TOKENS)).view(1, -1, 1).to(dtype)
        xs = self.encoder.embed.project(self.input_embedding(tok_in.clamp(0, self.vocab_size - 1))) * valid_ext

        zero_c1 = torch.zeros((1, self.encoder.output_dim, 2), device=device, dtype=dtype)
        xs, new_c1 = self.encoder.pre_lookahead_layer.forward_static(xs, p_len, zero_c1)
        _commit_prompt_field(prompt_state.init_lookahead_conv, new_c1)

        pos1 = torch.arange(MAX_PROMPT_TOKENS, device=device)
        pe1 = self.encoder.embed.pos_enc.gather_2d(pos1, pos1)  # [375, 375, 512]
        valid1_bool = pos1.view(1, 1, 1, MAX_PROMPT_TOKENS) < p_len.view(1, 1, 1, 1)
        valid1_q = valid1_bool.view(1, MAX_PROMPT_TOKENS, 1).to(dtype)
        kv1_list = []
        for layer in self.encoder.encoders:
            xs, kv = layer.forward_prompt(xs, pe1, valid1_q, valid1_bool)
            kv1_list.append(kv[0])
        _commit_prompt_field(prompt_state.prompt_kv1, torch.stack(kv1_list, dim=0).unsqueeze(0))

        zero_c2 = torch.zeros((1, self.encoder.output_dim, 4), device=device, dtype=dtype)
        xs, new_c2 = self.encoder.up_layer.forward_static(xs, p_len, zero_c2)
        _commit_prompt_field(prompt_state.init_upsample_conv, new_c2)

        xs = self.encoder.up_embed.project(xs)
        pos2 = torch.arange(MAX_PROMPT_MELS, device=device)
        pe2 = self.encoder.up_embed.pos_enc.gather_2d(pos2, pos2)  # [750, 750, 512]
        valid2_bool = pos2.view(1, 1, 1, MAX_PROMPT_MELS) < p_mel_len.view(1, 1, 1, 1)
        valid2_q = valid2_bool.view(1, MAX_PROMPT_MELS, 1).to(dtype)
        kv2_list = []
        for layer in self.encoder.up_encoders:
            xs, kv = layer.forward_prompt(xs, pe2, valid2_q, valid2_bool)
            kv2_list.append(kv[0])
        _commit_prompt_field(prompt_state.prompt_kv2, torch.stack(kv2_list, dim=0).unsqueeze(0))

        mu = (self.encoder_proj(self.encoder.after_norm(xs)) * valid2_q).transpose(1, 2).contiguous()  # [1, 80, 750]
        cond = (prompt_mel[:, :MAX_PROMPT_MELS].to(dtype) * valid2_q).transpose(1, 2).contiguous()

        # 10-step DiT Euler solve over static 750 prompt frames
        cfm = self.decoder
        est = cfm.estimator
        x = cfm.rand_noise[:, :, :MAX_PROMPT_MELS].to(dtype) * valid2_q.transpose(1, 2)
        mu_in = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        spks_in = torch.cat([spk_proj, torch.zeros_like(spk_proj)], dim=0).unsqueeze(-1).expand(2, -1, MAX_PROMPT_MELS)
        cond_in = torch.cat([cond, torch.zeros_like(cond)], dim=0)
        dit_valid_q = valid2_q.expand(2, -1, -1)
        dit_valid_k = valid2_bool.expand(2, 1, MAX_PROMPT_MELS, MAX_PROMPT_MELS)
        zero_dit_cnn = torch.zeros((2, est.hidden_size * 2, 2), device=device, dtype=dtype)

        step_kv_list = []
        step_cnn_list = []
        for step in range(cfm.n_timesteps):
            t_cur = cfm.t_span[step].view(1).to(dtype)
            dt = (cfm.t_span[step + 1] - cfm.t_span[step]).to(dtype)
            t_emb = est.t_embedder(t_cur.expand(2)).unsqueeze(1)
            x_in = torch.cat([x, x], dim=0)
            inp = torch.cat([x_in, mu_in, spks_in, cond_in], dim=1).transpose(1, 2)
            h = est.in_proj(inp) * dit_valid_q
            blk_kvs = []
            blk_cnns = []
            for blk in est.blocks:
                h, b_cnn, b_kv = blk.forward_static(h, t_emb, p_mel_len, dit_valid_q, dit_valid_k, zero_dit_cnn, None)
                blk_cnns.append(b_cnn)
                blk_kvs.append(b_kv)
            dphi = est.final_layer(h, t_emb).transpose(1, 2)
            cond_d, uncond_d = dphi.chunk(2, dim=0)
            guided = (1.0 + cfm.inference_cfg_rate) * cond_d - cfm.inference_cfg_rate * uncond_d
            x = (x + dt * guided) * valid2_q.transpose(1, 2)
            step_cnn_list.append(torch.stack(blk_cnns, dim=0))
            step_kv_list.append(torch.stack(blk_kvs, dim=0))

        _commit_prompt_field(prompt_state.init_dit_conv, torch.stack(step_cnn_list, dim=0).unsqueeze(0))
        _commit_prompt_field(prompt_state.prompt_dit_kv, torch.stack(step_kv_list, dim=0).unsqueeze(0))

    def forward_chunk_static(
        self,
        chunk_tokens: Tensor,
        valid_input_tokens: Tensor,
        is_last_chunk: Tensor,
        prompt_state: FlowPromptState,
        slot: Tensor,
        stream_state: FlowStreamState,
        *,
        req_slot: Tensor | None = None,
        active: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Synthesize one static mel chunk `[1, C, 24]` for `req_slot` and return `(pred_mel, valid_out_mels [1])`."""
        dtype = self.input_embedding.weight.dtype
        device = chunk_tokens.device
        s_idx = torch.zeros((1,), device=device, dtype=torch.int64) if req_slot is None else req_slot.view(1).long()
        act = torch.ones((1,), device=device, dtype=torch.bool) if active is None else active.view(1).bool()

        cur_la_conv = stream_state.lookahead_conv.index_select(0, s_idx)
        cur_up_conv = stream_state.upsample_conv.index_select(0, s_idx)
        cur_tail_kv1 = stream_state.tail_kv1.index_select(0, s_idx)[0]
        cur_tail_kv2 = stream_state.tail_kv2.index_select(0, s_idx)[0]
        tail_len1 = stream_state.tail_len1.index_select(0, s_idx)
        cur_dit_conv = stream_state.dit_conv.index_select(0, s_idx)[0]
        cur_tail_dit_kv = stream_state.tail_dit_kv.index_select(0, s_idx)[0]
        tail_len2 = stream_state.tail_len2.index_select(0, s_idx)

        p_len = prompt_state.prompt_token_len.index_select(0, slot).view(1)
        p_mel_len = p_len * self.up_rate
        spk_proj = prompt_state.spk_proj.index_select(0, slot)  # [1, 80]
        p_kv1 = prompt_state.prompt_kv1.index_select(0, slot)[0]  # [6, 8, 375, 128]
        p_kv2 = prompt_state.prompt_kv2.index_select(0, slot)[0]  # [4, 8, 750, 128]
        p_dit_kv = prompt_state.prompt_dit_kv.index_select(0, slot)[0]  # [10, 16, 2, 8, 750, 128]

        n_in = valid_input_tokens.long().clamp(0, MAX_CHUNK_OUT_TOKENS)
        last_flag = is_last_chunk > 0
        c_tok = torch.where(last_flag, n_in, (n_in - PRE_LOOKAHEAD_TOKENS).clamp(min=0))
        c_mel = c_tok * self.up_rate  # [1] in 0..24

        # Embed [1, 15] tokens; zero positions >= n_in (so on is_last_chunk, positions n_in..n_in+2 are 0.0 just like F.pad!)
        in_idx = torch.arange(MAX_CHUNK_IN_TOKENS, device=device)
        emb = self.input_embedding(chunk_tokens[:, :MAX_CHUNK_IN_TOKENS].clamp(0, self.vocab_size - 1))
        xs = self.encoder.embed.project(emb)
        in_mask = (in_idx < n_in).view(1, MAX_CHUNK_IN_TOKENS, 1).to(dtype)
        xs = xs * in_mask

        xs, next_c1 = self.encoder.pre_lookahead_layer.forward_static(xs, c_tok, cur_la_conv)

        # Stage-1 Conformer relative positions & validity masks over [375 prompt | 50 tail | 12 new] = 437 keys
        q1_idx = torch.arange(MAX_CHUNK_OUT_TOKENS, device=device)
        q1_pos = p_len + tail_len1 + q1_idx  # [12]
        p1_idx = torch.arange(MAX_PROMPT_TOKENS, device=device)
        t1_idx = torch.arange(TAIL_HISTORY_TOKENS, device=device)
        t1_pos = p_len + t1_idx - (TAIL_HISTORY_TOKENS - tail_len1)
        k1_pos = torch.cat([p1_idx, t1_pos, q1_pos], dim=0)  # [437]
        pe1 = self.encoder.embed.pos_enc.gather_2d(q1_pos, k1_pos)  # [12, 437, 512]
        valid_k1 = torch.cat(
            [
                p1_idx < p_len,
                t1_idx >= (TAIL_HISTORY_TOKENS - tail_len1),
                q1_idx < c_tok,
            ],
            dim=0,
        ).view(1, 1, 1, -1)
        valid_q1 = (q1_idx < c_tok).view(1, MAX_CHUNK_OUT_TOKENS, 1).to(dtype)

        new_kv1_list = []
        for idx, layer in enumerate(self.encoder.encoders):
            xs, nkv = layer.forward_chunk(
                xs,
                p_kv1[idx : idx + 1],
                cur_tail_kv1[idx],
                pe1,
                valid_q1,
                valid_k1,
            )
            new_kv1_list.append(nkv)
        new_kv1 = torch.stack(new_kv1_list, dim=0)  # [6, 1, 8, 12, 128]
        comb_kv1 = torch.cat([cur_tail_kv1, new_kv1], dim=3)
        g_kv1 = (t1_idx.view(1, 1, 1, TAIL_HISTORY_TOKENS, 1) + c_tok.view(1, 1, 1, 1, 1)).expand_as(cur_tail_kv1)
        next_tail_kv1 = comb_kv1.gather(3, g_kv1)
        next_tail_len1 = (tail_len1 + c_tok).clamp(max=TAIL_HISTORY_TOKENS)

        # Upsample 2x + Stage-2 Conformer over [750 prompt | 100 tail | 24 new] = 874 keys
        xs, next_c2 = self.encoder.up_layer.forward_static(xs, c_tok, cur_up_conv)
        xs = self.encoder.up_embed.project(xs)

        q2_idx = torch.arange(MAX_CHUNK_OUT_MELS, device=device)
        q2_pos = p_mel_len + tail_len2 + q2_idx
        p2_idx = torch.arange(MAX_PROMPT_MELS, device=device)
        t2_idx = torch.arange(TAIL_HISTORY_MELS, device=device)
        t2_pos = p_mel_len + t2_idx - (TAIL_HISTORY_MELS - tail_len2)
        k2_pos = torch.cat([p2_idx, t2_pos, q2_pos], dim=0)
        pe2 = self.encoder.up_embed.pos_enc.gather_2d(q2_pos, k2_pos)
        valid_k2 = torch.cat(
            [
                p2_idx < p_mel_len,
                t2_idx >= (TAIL_HISTORY_MELS - tail_len2),
                q2_idx < c_mel,
            ],
            dim=0,
        ).view(1, 1, 1, -1)
        valid_q2 = (q2_idx < c_mel).view(1, MAX_CHUNK_OUT_MELS, 1).to(dtype)

        new_kv2_list = []
        for idx, layer in enumerate(self.encoder.up_encoders):
            xs, nkv = layer.forward_chunk(
                xs,
                p_kv2[idx : idx + 1],
                cur_tail_kv2[idx],
                pe2,
                valid_q2,
                valid_k2,
            )
            new_kv2_list.append(nkv)
        new_kv2 = torch.stack(new_kv2_list, dim=0)  # [4, 1, 8, 24, 128]
        comb_kv2 = torch.cat([cur_tail_kv2, new_kv2], dim=3)
        g_kv2 = (t2_idx.view(1, 1, 1, TAIL_HISTORY_MELS, 1) + c_mel.view(1, 1, 1, 1, 1)).expand_as(cur_tail_kv2)
        next_tail_kv2 = comb_kv2.gather(3, g_kv2)

        mu = (self.encoder_proj(self.encoder.after_norm(xs)) * valid_q2).transpose(1, 2).contiguous()  # [1, 80, 24]

        # 10-step DiT Euler loop over static 24 frames against [750 prompt | 100 tail] history
        cfm = self.decoder
        est = cfm.estimator
        noise_off = (p_mel_len + tail_len2 + q2_idx).clamp(0, cfm.rand_noise.shape[2] - 1)
        x = cfm.rand_noise.index_select(2, noise_off).to(dtype) * valid_q2.transpose(1, 2)

        mu_in = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        spks_in = torch.cat([spk_proj, torch.zeros_like(spk_proj)], dim=0).unsqueeze(-1).expand(2, -1, MAX_CHUNK_OUT_MELS)
        cond_in = torch.zeros_like(mu_in)
        dit_valid_q = valid_q2.expand(2, -1, -1)
        # Ensure SDPA always has at least 1 unmasked key when c_mel == 0 so softmax never produces NaN
        safe_valid_k2 = valid_k2.clone()
        safe_valid_k2[..., 0] = True
        dit_valid_k = safe_valid_k2.expand(2, 1, MAX_CHUNK_OUT_MELS, -1)

        next_dit_cnns = []
        next_dit_kvs = []
        for step in range(cfm.n_timesteps):
            t_cur = cfm.t_span[step].view(1).to(dtype)
            dt = (cfm.t_span[step + 1] - cfm.t_span[step]).to(dtype)
            t_emb = est.t_embedder(t_cur.expand(2)).unsqueeze(1)
            x_in = torch.cat([x, x], dim=0)
            inp = torch.cat([x_in, mu_in, spks_in, cond_in], dim=1).transpose(1, 2)
            h = est.in_proj(inp) * dit_valid_q
            blk_cnns = []
            blk_kvs = []
            for b_idx, blk in enumerate(est.blocks):
                hist_kv = torch.cat([p_dit_kv[step, b_idx], cur_tail_dit_kv[step, b_idx]], dim=2)
                h, b_cnn, b_kv = blk.forward_static(
                    h,
                    t_emb,
                    c_mel,
                    dit_valid_q,
                    dit_valid_k,
                    cur_dit_conv[step, b_idx],
                    hist_kv,
                )
                blk_cnns.append(b_cnn)
                blk_kvs.append(b_kv)
            dphi = est.final_layer(h, t_emb).transpose(1, 2)
            cond_d, uncond_d = dphi.chunk(2, dim=0)
            guided = (1.0 + cfm.inference_cfg_rate) * cond_d - cfm.inference_cfg_rate * uncond_d
            x = (x + dt * guided) * valid_q2.transpose(1, 2)
            next_dit_cnns.append(torch.stack(blk_cnns, dim=0))
            next_dit_kvs.append(torch.stack(blk_kvs, dim=0))

        next_dit_conv = torch.stack(next_dit_cnns, dim=0)
        new_dit_kv = torch.stack(next_dit_kvs, dim=0)  # [10, 16, 2, 8, 24, 128]
        comb_dit_kv = torch.cat([cur_tail_dit_kv, new_dit_kv], dim=4)
        g_dit = (t2_idx.view(1, 1, 1, 1, TAIL_HISTORY_MELS, 1) + c_mel.view(1, 1, 1, 1, 1, 1)).expand_as(
            cur_tail_dit_kv
        )
        next_tail_dit_kv = comb_dit_kv.gather(4, g_dit)
        next_tail_len2 = (tail_len2 + c_mel).clamp(max=TAIL_HISTORY_MELS)

        stream_state.lookahead_conv.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1), next_c1, cur_la_conv))
        stream_state.upsample_conv.index_copy_(0, s_idx, torch.where(act.view(1, 1, 1), next_c2, cur_up_conv))
        stream_state.tail_kv1.index_copy_(
            0,
            s_idx,
            torch.where(act.view(1, 1, 1, 1, 1, 1), next_tail_kv1.unsqueeze(0), cur_tail_kv1.unsqueeze(0)),
        )
        stream_state.tail_kv2.index_copy_(
            0,
            s_idx,
            torch.where(act.view(1, 1, 1, 1, 1, 1), next_tail_kv2.unsqueeze(0), cur_tail_kv2.unsqueeze(0)),
        )
        stream_state.tail_len1.index_copy_(0, s_idx, torch.where(act, next_tail_len1, tail_len1))
        stream_state.dit_conv.index_copy_(
            0,
            s_idx,
            torch.where(act.view(1, 1, 1, 1, 1, 1), next_dit_conv.unsqueeze(0), cur_dit_conv.unsqueeze(0)),
        )
        stream_state.tail_dit_kv.index_copy_(
            0,
            s_idx,
            torch.where(act.view(1, 1, 1, 1, 1, 1, 1), next_tail_dit_kv.unsqueeze(0), cur_tail_dit_kv.unsqueeze(0)),
        )
        stream_state.tail_len2.index_copy_(0, s_idx, torch.where(act, next_tail_len2, tail_len2))

        out_mel = torch.where(act.view(1, 1, 1), x.float(), torch.zeros_like(x, dtype=torch.float32))
        out_c_mel = torch.where(act, c_mel, torch.zeros_like(c_mel))
        return out_mel, out_c_mel
