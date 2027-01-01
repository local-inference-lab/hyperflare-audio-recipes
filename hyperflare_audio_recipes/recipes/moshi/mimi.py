# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch CUDA-graph-capturable streaming Mimi 24 kHz 12.5 Hz neural audio codec.

Eliminates all Python-side frame counters, dynamic list states, and unused RVQ
codebooks (retaining only the 1 semantic + 7 acoustic codebooks consumed by
Moshi), while isolating inactive batch rows (`active_mask`) without host-device
synchronization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .recipe import (
    ACTIVE_AUDIO_CODEBOOKS,
    AUDIO_CARDINALITY,
    MIMI_CONTEXT_FRAMES,
    SAMPLES_PER_FRAME,
)


def apply_interleaved_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    offset: torch.Tensor,
    max_period: float = 10_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply interleaved `[r0, i0, r1, i1, ...]` rotary embeddings to `[B, H, T, D]` tensors."""
    bsz, _heads, seq_len, head_dim = q.shape
    half = head_dim // 2
    ds = torch.arange(half, device=q.device, dtype=torch.float32)
    freqs = torch.exp(ds * (-math.log(max_period) * 2.0 / head_dim))
    ts = offset.to(torch.float32).view(bsz, 1, 1, 1) + torch.arange(
        seq_len, device=q.device, dtype=torch.float32
    ).view(1, 1, seq_len, 1)
    angles = ts * freqs.view(1, 1, 1, half)
    rotr = torch.cos(angles)
    roti = torch.sin(angles)

    qv = q.view(bsz, -1, seq_len, half, 2)
    kv = k.view(bsz, -1, seq_len, half, 2)
    qr, qi = qv[..., 0].float(), qv[..., 1].float()
    kr, ki = kv[..., 0].float(), kv[..., 1].float()

    qor = (qr * rotr - qi * roti).to(q.dtype)
    qoi = (qr * roti + qi * rotr).to(q.dtype)
    kor = (kr * rotr - ki * roti).to(k.dtype)
    koi = (kr * roti + ki * rotr).to(k.dtype)

    qo = torch.stack((qor, qoi), dim=-1).view_as(q)
    ko = torch.stack((kor, koi), dim=-1).view_as(k)
    return qo, ko


class CausalStreamingConv1d(nn.Module):
    """Causal 1D convolution reading/updating an explicit `[B, C_in, K_eff - S]` history buffer."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        pad_mode: str = "constant",
    ) -> None:
        super().__init__()
        if pad_mode not in ("constant", "replicate"):
            raise ValueError(f"unsupported pad_mode {pad_mode!r}")
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.pad_mode = pad_mode
        self.effective_kernel = (kernel_size - 1) * dilation + 1
        self.history_len = self.effective_kernel - stride

    def forward_stream(
        self,
        x: torch.Tensor,
        previous: torch.Tensor | None,
        first_flag: torch.Tensor | None,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.history_len == 0:
            return self.conv(x)
        assert previous is not None
        mask_3d = active_mask.view(-1, 1, 1)
        prev = previous
        if self.pad_mode == "replicate":
            assert first_flag is not None
            first_3d = (first_flag != 0).view(-1, 1, 1) & mask_3d
            init = x[..., :1].expand_as(prev)
            prev = torch.where(first_3d, init, prev)
        cat = torch.cat((prev, x), dim=-1)
        y = self.conv(cat)
        new_prev = cat[..., -self.history_len :]
        previous.copy_(torch.where(mask_3d, new_prev, previous))
        if self.pad_mode == "replicate" and first_flag is not None:
            first_flag.copy_(torch.where(active_mask, torch.zeros_like(first_flag), first_flag))
        return y


class CausalStreamingConvTranspose1d(nn.Module):
    """Causal 1D transposed convolution maintaining an explicit `[B, C_out, K - S]` overlap-add buffer."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.convtr = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            groups=groups,
            bias=bias,
        )
        self.partial_len = kernel_size - stride

    def forward_stream(
        self,
        x: torch.Tensor,
        partial: torch.Tensor | None,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        y = self.convtr(x)
        pt = self.partial_len
        if pt == 0:
            return y
        assert partial is not None
        y_head = y[..., :pt] + partial
        y = torch.cat((y_head, y[..., pt:]), dim=-1)
        for_partial = y[..., -pt:]
        if self.convtr.bias is not None:
            for_partial = for_partial - self.convtr.bias.view(1, -1, 1)
        mask_3d = active_mask.view(-1, 1, 1)
        partial.copy_(torch.where(mask_3d, for_partial, partial))
        return y[..., :-pt]


class MimiResnetBlock(nn.Module):
    """Causal SEANet residual block (`ELU -> k=3 Conv1d -> ELU -> k=1 Conv1d` + skip)."""

    def __init__(self, dim: int, hidden: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = CausalStreamingConv1d(dim, hidden, 3, dilation=dilation)
        self.conv2 = CausalStreamingConv1d(hidden, dim, 1)

    def forward_stream(
        self,
        x: torch.Tensor,
        prev1: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        h = F.elu(x, alpha=1.0)
        h = self.conv1.forward_stream(h, prev1, None, active_mask)
        h = F.elu(h, alpha=1.0)
        h = self.conv2.forward_stream(h, None, None, active_mask)
        return x + h


class MimiTransformerLayer(nn.Module):
    """Single 512-dim causal RoPE Transformer layer with LayerScale (`0.01`) and `250`-frame ring KV."""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        dim_feedforward: int = 2_048,
        context: int = MIMI_CONTEXT_FRAMES,
        max_period: float = 10_000.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.context = context
        self.max_period = max_period

        self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.layer_scale_1 = nn.Parameter(torch.full((d_model,), 0.01))

        self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=False)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=False)
        self.layer_scale_2 = nn.Parameter(torch.full((d_model,), 0.01))

    def forward_stream(
        self,
        x: torch.Tensor,
        kv_cache: torch.Tensor,
        end_offset: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        # kv_cache: [2, B, H, capacity, head_dim]; end_offset: [B] int64 (pre-step offset).
        bsz, seq_len, _ = x.shape
        capacity = kv_cache.shape[3]
        h = self.norm1(x)
        qkv = self.in_proj(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q, k = apply_interleaved_rope(q, k, end_offset, max_period=self.max_period)

        t_idx = torch.arange(seq_len, device=x.device, dtype=torch.int64).view(1, seq_len)
        write_slots = (end_offset.view(bsz, 1) + t_idx) % capacity
        scatter_idx = write_slots.view(bsz, 1, seq_len, 1).expand(bsz, self.num_heads, seq_len, self.head_dim)
        mask_kv = active_mask.view(bsz, 1, 1, 1)
        old_k = kv_cache[0].gather(2, scatter_idx)
        old_v = kv_cache[1].gather(2, scatter_idx)
        kv_cache[0].scatter_(2, scatter_idx, torch.where(mask_kv, k, old_k))
        kv_cache[1].scatter_(2, scatter_idx, torch.where(mask_kv, v, old_v))

        new_end = end_offset + seq_len
        cap_idx = torch.arange(capacity, device=x.device, dtype=torch.int64).view(1, capacity)
        last_offset = new_end.view(bsz, 1) - 1
        end_index = last_offset % capacity
        delta_ring = cap_idx - end_index
        pos_k = torch.where(delta_ring <= 0, last_offset + delta_ring, last_offset + delta_ring - capacity)
        pos_k = torch.where(cap_idx >= new_end.view(bsz, 1), torch.full_like(pos_k, -1), pos_k)

        pos_q = end_offset.view(bsz, 1, 1) + t_idx.view(1, seq_len, 1)
        diff = pos_q - pos_k.unsqueeze(1)
        attn_mask = (pos_k.unsqueeze(1) >= 0) & (diff >= 0) & (diff < self.context)
        attn_out = F.scaled_dot_product_attention(q, kv_cache[0], kv_cache[1], attn_mask=attn_mask.unsqueeze(1))
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.out_proj(attn_out) * self.layer_scale_1

        ff = self.linear2(F.gelu(self.linear1(self.norm2(x))))
        return x + ff * self.layer_scale_2


class MimiSplitRVQ(nn.Module):
    """Pre-normalized 8-codebook Mimi SplitRVQ (1 semantic + 7 acoustic codebooks)."""

    def __init__(
        self,
        latent_dim: int = 512,
        codebook_dim: int = 256,
        bins: int = AUDIO_CARDINALITY,
        num_codebooks: int = ACTIVE_AUDIO_CODEBOOKS,
    ) -> None:
        super().__init__()
        self.num_codebooks = num_codebooks
        self.num_acoustic = num_codebooks - 1
        self.sem_in = nn.Conv1d(latent_dim, codebook_dim, 1, bias=False)
        self.sem_out = nn.Conv1d(codebook_dim, latent_dim, 1, bias=False)
        self.acous_in = nn.Conv1d(latent_dim, codebook_dim, 1, bias=False)
        self.acous_out = nn.Conv1d(codebook_dim, latent_dim, 1, bias=False)
        self.register_buffer("sem_embed", torch.zeros(bins, codebook_dim))
        self.register_buffer("acous_embeds", torch.zeros(self.num_acoustic, bins, codebook_dim))

    @staticmethod
    def _nearest_code(vec_bt_d: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
        # Exact L2 argmin matching torch.cdist(..., p=2): ||x||^2 + ||c||^2 - 2 x @ c^T.
        flat = vec_bt_d.reshape(-1, vec_bt_d.shape[-1])
        dists = torch.cdist(flat.unsqueeze(0), codebook.unsqueeze(0), p=2).squeeze(0)
        return dists.argmin(dim=-1).view(vec_bt_d.shape[0], vec_bt_d.shape[1])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 512, T] -> codes: [B, 8, T] int64.
        sem_z = self.sem_in(x).transpose(1, 2)  # [B, T, 256]
        sem_code = self._nearest_code(sem_z, self.sem_embed)

        residual = self.acous_in(x).transpose(1, 2)
        codes = [sem_code]
        for idx in range(self.num_acoustic):
            cb = self.acous_embeds[idx]
            c_idx = self._nearest_code(residual, cb)
            q_vec = F.embedding(c_idx, cb)
            residual = residual - q_vec
            codes.append(c_idx)
        return torch.stack(codes, dim=1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: [B, 8, T] -> [B, 512, T].
        clamped = codes.clamp(0, self.sem_embed.shape[0] - 1)
        sem_q = F.embedding(clamped[:, 0], self.sem_embed).transpose(1, 2)
        out = self.sem_out(sem_q)
        acous_sum = torch.zeros_like(sem_q)
        for idx in range(self.num_acoustic):
            acous_sum = acous_sum + F.embedding(clamped[:, idx + 1], self.acous_embeds[idx]).transpose(1, 2)
        return out + self.acous_out(acous_sum)


@dataclass
class MimiStreamState:
    """Device-resident streaming convolution and ring-KV buffers for `batch_size` sessions."""

    enc_conv_prevs: list[torch.Tensor]
    enc_res_prevs: list[torch.Tensor]
    enc_tr_kv: torch.Tensor  # [8, 2, B, 8, 250, 64]
    enc_tr_offset: torch.Tensor  # [B] int64
    downsample_prev: torch.Tensor  # [B, 512, 2]
    downsample_first: torch.Tensor  # [B] int32

    upsample_partial: torch.Tensor  # [B, 512, 2]
    dec_tr_kv: torch.Tensor  # [8, 2, B, 8, 250, 64]
    dec_tr_offset: torch.Tensor  # [B] int64
    dec_init_prev: torch.Tensor  # [B, 512, 6]
    dec_convtr_partials: list[torch.Tensor]
    dec_res_prevs: list[torch.Tensor]
    dec_final_prev: torch.Tensor  # [B, 64, 2]

    def reset_rows(self, reset_mask: torch.Tensor) -> None:
        """Zero streaming history for rows where `reset_mask` (`[B]` bool) is true."""
        m1 = reset_mask
        m3 = reset_mask.view(-1, 1, 1)
        for buf in (
            *self.enc_conv_prevs,
            *self.enc_res_prevs,
            self.downsample_prev,
            self.upsample_partial,
            self.dec_init_prev,
            *self.dec_convtr_partials,
            *self.dec_res_prevs,
            self.dec_final_prev,
        ):
            buf.copy_(torch.where(m3, torch.zeros_like(buf), buf))
        m_kv = reset_mask.view(1, 1, -1, 1, 1, 1)
        self.enc_tr_kv.copy_(torch.where(m_kv, torch.zeros_like(self.enc_tr_kv), self.enc_tr_kv))
        self.dec_tr_kv.copy_(torch.where(m_kv, torch.zeros_like(self.dec_tr_kv), self.dec_tr_kv))
        self.enc_tr_offset.copy_(torch.where(m1, torch.zeros_like(self.enc_tr_offset), self.enc_tr_offset))
        self.dec_tr_offset.copy_(torch.where(m1, torch.zeros_like(self.dec_tr_offset), self.dec_tr_offset))
        self.downsample_first.copy_(torch.where(m1, torch.ones_like(self.downsample_first), self.downsample_first))

    def gather(self, slots: torch.Tensor) -> MimiStreamState:
        """Gather `[B, ...]` streaming state rows for `slots` (`[B]` int64 physical slot IDs)."""
        s_ids = slots.to(torch.int64).clamp(0, self.dec_tr_offset.shape[0] - 1)
        return MimiStreamState(
            enc_conv_prevs=[buf.index_select(0, s_ids) for buf in self.enc_conv_prevs],
            enc_res_prevs=[buf.index_select(0, s_ids) for buf in self.enc_res_prevs],
            enc_tr_kv=self.enc_tr_kv.index_select(2, s_ids),
            enc_tr_offset=self.enc_tr_offset.index_select(0, s_ids),
            downsample_prev=self.downsample_prev.index_select(0, s_ids),
            downsample_first=self.downsample_first.index_select(0, s_ids),
            upsample_partial=self.upsample_partial.index_select(0, s_ids),
            dec_tr_kv=self.dec_tr_kv.index_select(2, s_ids),
            dec_tr_offset=self.dec_tr_offset.index_select(0, s_ids),
            dec_init_prev=self.dec_init_prev.index_select(0, s_ids),
            dec_convtr_partials=[buf.index_select(0, s_ids) for buf in self.dec_convtr_partials],
            dec_res_prevs=[buf.index_select(0, s_ids) for buf in self.dec_res_prevs],
            dec_final_prev=self.dec_final_prev.index_select(0, s_ids),
        )

    def scatter_(
        self,
        batch_state: MimiStreamState,
        slot_active: torch.Tensor,
        slot_row_idx: torch.Tensor,
    ) -> None:
        """Commit `[B, ...]` `batch_state` rows into physical slots where `slot_active` (`[S]` bool) is true."""
        m1 = slot_active
        m3 = slot_active.view(-1, 1, 1)
        m_kv = slot_active.view(1, 1, -1, 1, 1, 1)
        for dst, src in (
            *zip(self.enc_conv_prevs, batch_state.enc_conv_prevs, strict=True),
            *zip(self.enc_res_prevs, batch_state.enc_res_prevs, strict=True),
            (self.downsample_prev, batch_state.downsample_prev),
            (self.upsample_partial, batch_state.upsample_partial),
            (self.dec_init_prev, batch_state.dec_init_prev),
            *zip(self.dec_convtr_partials, batch_state.dec_convtr_partials, strict=True),
            *zip(self.dec_res_prevs, batch_state.dec_res_prevs, strict=True),
            (self.dec_final_prev, batch_state.dec_final_prev),
        ):
            dst.copy_(torch.where(m3, src.index_select(0, slot_row_idx), dst))
        self.enc_tr_kv.copy_(torch.where(m_kv, batch_state.enc_tr_kv.index_select(2, slot_row_idx), self.enc_tr_kv))
        self.dec_tr_kv.copy_(torch.where(m_kv, batch_state.dec_tr_kv.index_select(2, slot_row_idx), self.dec_tr_kv))
        self.enc_tr_offset.copy_(
            torch.where(m1, batch_state.enc_tr_offset.index_select(0, slot_row_idx), self.enc_tr_offset)
        )
        self.dec_tr_offset.copy_(
            torch.where(m1, batch_state.dec_tr_offset.index_select(0, slot_row_idx), self.dec_tr_offset)
        )
        self.downsample_first.copy_(
            torch.where(m1, batch_state.downsample_first.index_select(0, slot_row_idx), self.downsample_first)
        )


class PreparedMimiCodec(nn.Module):
    """CUDA-graph-capturable streaming Mimi 24 kHz 12.5 Hz encoder and decoder."""

    ENC_RATIOS = (4, 5, 6, 8)
    DEC_RATIOS = (8, 6, 5, 4)

    def __init__(self, num_layers: int = 8) -> None:
        super().__init__()
        self.num_layers = num_layers

        # SEANetEncoder (ratios reversed: 4, 5, 6, 8).
        self.enc_init = CausalStreamingConv1d(1, 64, 7)
        self.enc_res = nn.ModuleList()
        self.enc_down = nn.ModuleList()
        ch = 64
        for ratio in self.ENC_RATIOS:
            self.enc_res.append(MimiResnetBlock(ch, ch // 2, dilation=1))
            self.enc_down.append(CausalStreamingConv1d(ch, ch * 2, ratio * 2, stride=ratio))
            ch *= 2
        self.enc_final = CausalStreamingConv1d(ch, 512, 3)

        self.enc_transformer = nn.ModuleList([MimiTransformerLayer() for _ in range(num_layers)])
        self.downsample = CausalStreamingConv1d(512, 512, 4, stride=2, bias=False, pad_mode="replicate")
        self.quantizer = MimiSplitRVQ()
        self.upsample = CausalStreamingConvTranspose1d(512, 512, 4, stride=2, groups=512, bias=False)
        self.dec_transformer = nn.ModuleList([MimiTransformerLayer() for _ in range(num_layers)])

        # SEANetDecoder (ratios: 8, 6, 5, 4).
        ch = 1024
        self.dec_init = CausalStreamingConv1d(512, ch, 7)
        self.dec_up = nn.ModuleList()
        self.dec_res = nn.ModuleList()
        for ratio in self.DEC_RATIOS:
            self.dec_up.append(CausalStreamingConvTranspose1d(ch, ch // 2, ratio * 2, stride=ratio))
            ch //= 2
            self.dec_res.append(MimiResnetBlock(ch, ch // 2, dilation=1))
        self.dec_final = CausalStreamingConv1d(ch, 1, 3)

    def allocate_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> MimiStreamState:
        enc_conv_prevs = [
            torch.zeros((batch_size, 1, self.enc_init.history_len), device=device, dtype=dtype),
            *[
                torch.zeros(
                    (batch_size, mod.conv.in_channels, mod.history_len),
                    device=device,
                    dtype=dtype,
                )
                for mod in self.enc_down
            ],
            torch.zeros((batch_size, 1024, self.enc_final.history_len), device=device, dtype=dtype),
        ]
        enc_res_prevs = [
            torch.zeros((batch_size, blk.conv1.conv.in_channels, blk.conv1.history_len), device=device, dtype=dtype)
            for blk in self.enc_res
        ]
        dec_convtr_partials = [
            torch.zeros((batch_size, mod.convtr.out_channels, mod.partial_len), device=device, dtype=dtype)
            for mod in self.dec_up
        ]
        dec_res_prevs = [
            torch.zeros((batch_size, blk.conv1.conv.in_channels, blk.conv1.history_len), device=device, dtype=dtype)
            for blk in self.dec_res
        ]
        return MimiStreamState(
            enc_conv_prevs=enc_conv_prevs,
            enc_res_prevs=enc_res_prevs,
            enc_tr_kv=torch.zeros((self.num_layers, 2, batch_size, 8, MIMI_CONTEXT_FRAMES, 64), device=device, dtype=dtype),
            enc_tr_offset=torch.zeros((batch_size,), device=device, dtype=torch.int64),
            downsample_prev=torch.zeros((batch_size, 512, 2), device=device, dtype=dtype),
            downsample_first=torch.ones((batch_size,), device=device, dtype=torch.int32),
            upsample_partial=torch.zeros((batch_size, 512, 2), device=device, dtype=dtype),
            dec_tr_kv=torch.zeros((self.num_layers, 2, batch_size, 8, MIMI_CONTEXT_FRAMES, 64), device=device, dtype=dtype),
            dec_tr_offset=torch.zeros((batch_size,), device=device, dtype=torch.int64),
            dec_init_prev=torch.zeros((batch_size, 512, 6), device=device, dtype=dtype),
            dec_convtr_partials=dec_convtr_partials,
            dec_res_prevs=dec_res_prevs,
            dec_final_prev=torch.zeros((batch_size, 64, 2), device=device, dtype=dtype),
        )

    def encode_step(
        self,
        pcm: torch.Tensor,
        state: MimiStreamState,
        active_mask: torch.Tensor | None = None,
        *,
        slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `[B, 1, N * 1920]` 24 kHz PCM into `[B, 8, N]` int64 Mimi codes."""
        bsz, channels, samples = pcm.shape
        if channels != 1 or samples <= 0 or samples % SAMPLES_PER_FRAME != 0:
            raise ValueError(f"Mimi expects [B, 1, N*{SAMPLES_PER_FRAME}] PCM, got {tuple(pcm.shape)}")
        if active_mask is None:
            active_mask = torch.ones((bsz,), device=pcm.device, dtype=torch.bool)

        if slots is not None:
            num_slots = state.enc_tr_offset.shape[0]
            s_ids = slots.to(torch.int64).clamp(0, num_slots - 1)
            slot_arange = torch.arange(num_slots, device=pcm.device, dtype=torch.int64)
            match_bs = active_mask.unsqueeze(1) & (s_ids.unsqueeze(1) == slot_arange.unsqueeze(0))
            slot_active = match_bs.to(torch.int64).sum(dim=0) == 1
            slot_row_idx = match_bs.to(torch.int64).argmax(dim=0)
            eff_active = active_mask & slot_active.index_select(0, s_ids)
            work_state = state.gather(s_ids)
        else:
            eff_active = active_mask
            work_state = state

        h = self.enc_init.forward_stream(pcm, work_state.enc_conv_prevs[0], None, eff_active)
        for idx, (res_blk, down_conv) in enumerate(zip(self.enc_res, self.enc_down)):
            h = res_blk.forward_stream(h, work_state.enc_res_prevs[idx], eff_active)
            h = F.elu(h, alpha=1.0)
            h = down_conv.forward_stream(h, work_state.enc_conv_prevs[idx + 1], None, eff_active)
        h = F.elu(h, alpha=1.0)
        h = self.enc_final.forward_stream(h, work_state.enc_conv_prevs[-1], None, eff_active)

        # Transformer runs in [B, T_25hz, 512] layout.
        z = h.transpose(1, 2).contiguous()
        step_25hz = z.shape[1]
        for layer_idx, layer in enumerate(self.enc_transformer):
            z = layer.forward_stream(z, work_state.enc_tr_kv[layer_idx], work_state.enc_tr_offset, eff_active)
        work_state.enc_tr_offset.copy_(
            torch.where(eff_active, work_state.enc_tr_offset + step_25hz, work_state.enc_tr_offset)
        )
        h = z.transpose(1, 2).contiguous()
        h = self.downsample.forward_stream(h, work_state.downsample_prev, work_state.downsample_first, eff_active)
        if slots is not None:
            state.scatter_(work_state, slot_active, slot_row_idx)
        return self.quantizer.encode(h)

    def decode_step(
        self,
        codes: torch.Tensor,
        state: MimiStreamState,
        active_mask: torch.Tensor | None = None,
        *,
        slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode `[B, 8, N]` Mimi codes into `[B, 1, N * 1920]` 24 kHz float32 PCM."""
        bsz, num_q, frames = codes.shape
        if num_q != ACTIVE_AUDIO_CODEBOOKS or frames <= 0:
            raise ValueError(f"Mimi decode expects [B, {ACTIVE_AUDIO_CODEBOOKS}, N] codes, got {tuple(codes.shape)}")
        if active_mask is None:
            active_mask = torch.ones((bsz,), device=codes.device, dtype=torch.bool)

        if slots is not None:
            num_slots = state.dec_tr_offset.shape[0]
            s_ids = slots.to(torch.int64).clamp(0, num_slots - 1)
            slot_arange = torch.arange(num_slots, device=codes.device, dtype=torch.int64)
            match_bs = active_mask.unsqueeze(1) & (s_ids.unsqueeze(1) == slot_arange.unsqueeze(0))
            slot_active = match_bs.to(torch.int64).sum(dim=0) == 1
            slot_row_idx = match_bs.to(torch.int64).argmax(dim=0)
            eff_active = active_mask & slot_active.index_select(0, s_ids)
            work_state = state.gather(s_ids)
        else:
            eff_active = active_mask
            work_state = state

        h = self.quantizer.decode(codes)
        h = self.upsample.forward_stream(h, work_state.upsample_partial, eff_active)

        z = h.transpose(1, 2).contiguous()
        step_25hz = z.shape[1]
        for layer_idx, layer in enumerate(self.dec_transformer):
            z = layer.forward_stream(z, work_state.dec_tr_kv[layer_idx], work_state.dec_tr_offset, eff_active)
        work_state.dec_tr_offset.copy_(
            torch.where(eff_active, work_state.dec_tr_offset + step_25hz, work_state.dec_tr_offset)
        )
        h = z.transpose(1, 2).contiguous()

        h = self.dec_init.forward_stream(h, work_state.dec_init_prev, None, eff_active)
        for idx, (up_conv, res_blk) in enumerate(zip(self.dec_up, self.dec_res)):
            h = F.elu(h, alpha=1.0)
            h = up_conv.forward_stream(h, work_state.dec_convtr_partials[idx], eff_active)
            h = res_blk.forward_stream(h, work_state.dec_res_prevs[idx], eff_active)
        h = F.elu(h, alpha=1.0)
        pcm = self.dec_final.forward_stream(h, work_state.dec_final_prev, None, eff_active)
        if slots is not None:
            state.scatter_(work_state, slot_active, slot_row_idx)
        return pcm

    def load_weights(self, safetensors_path: str | Path) -> None:
        """Load Mimi weights from `tokenizer-e351c8d8-checkpoint125.safetensors`, dropping codebooks 8..31."""
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            self.enc_init.conv.weight.data.copy_(f.get_tensor("encoder.model.0.conv.conv.weight"))
            self.enc_init.conv.bias.data.copy_(f.get_tensor("encoder.model.0.conv.conv.bias"))
            enc_res_indices = (1, 4, 7, 10)
            enc_down_indices = (3, 6, 9, 12)
            for idx, r_i in enumerate(enc_res_indices):
                self.enc_res[idx].conv1.conv.weight.data.copy_(
                    f.get_tensor(f"encoder.model.{r_i}.block.1.conv.conv.weight")
                )
                self.enc_res[idx].conv1.conv.bias.data.copy_(
                    f.get_tensor(f"encoder.model.{r_i}.block.1.conv.conv.bias")
                )
                self.enc_res[idx].conv2.conv.weight.data.copy_(
                    f.get_tensor(f"encoder.model.{r_i}.block.3.conv.conv.weight")
                )
                self.enc_res[idx].conv2.conv.bias.data.copy_(
                    f.get_tensor(f"encoder.model.{r_i}.block.3.conv.conv.bias")
                )
            for idx, d_i in enumerate(enc_down_indices):
                self.enc_down[idx].conv.weight.data.copy_(f.get_tensor(f"encoder.model.{d_i}.conv.conv.weight"))
                self.enc_down[idx].conv.bias.data.copy_(f.get_tensor(f"encoder.model.{d_i}.conv.conv.bias"))
            self.enc_final.conv.weight.data.copy_(f.get_tensor("encoder.model.14.conv.conv.weight"))
            self.enc_final.conv.bias.data.copy_(f.get_tensor("encoder.model.14.conv.conv.bias"))

            for prefix, layers in (
                ("encoder_transformer.transformer.layers", self.enc_transformer),
                ("decoder_transformer.transformer.layers", self.dec_transformer),
            ):
                for l_idx, layer in enumerate(layers):
                    p = f"{prefix}.{l_idx}"
                    layer.norm1.weight.data.copy_(f.get_tensor(f"{p}.norm1.weight"))
                    layer.norm1.bias.data.copy_(f.get_tensor(f"{p}.norm1.bias"))
                    layer.in_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.in_proj_weight"))
                    layer.out_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.out_proj.weight"))
                    layer.layer_scale_1.data.copy_(f.get_tensor(f"{p}.layer_scale_1.scale"))
                    layer.norm2.weight.data.copy_(f.get_tensor(f"{p}.norm2.weight"))
                    layer.norm2.bias.data.copy_(f.get_tensor(f"{p}.norm2.bias"))
                    layer.linear1.weight.data.copy_(f.get_tensor(f"{p}.linear1.weight"))
                    layer.linear2.weight.data.copy_(f.get_tensor(f"{p}.linear2.weight"))
                    layer.layer_scale_2.data.copy_(f.get_tensor(f"{p}.layer_scale_2.scale"))

            self.downsample.conv.weight.data.copy_(f.get_tensor("downsample.conv.conv.conv.weight"))
            self.upsample.convtr.weight.data.copy_(f.get_tensor("upsample.convtr.convtr.convtr.weight"))

            # Pre-divide RVQ centroids once at load time (dropping unused acoustic layers 7..30).
            self.quantizer.sem_in.weight.data.copy_(f.get_tensor("quantizer.rvq_first.input_proj.weight"))
            self.quantizer.sem_out.weight.data.copy_(f.get_tensor("quantizer.rvq_first.output_proj.weight"))
            sem_sum = f.get_tensor("quantizer.rvq_first.vq.layers.0._codebook.embedding_sum")
            sem_usage = f.get_tensor("quantizer.rvq_first.vq.layers.0._codebook.cluster_usage").clamp(min=1e-5)
            self.quantizer.sem_embed.data.copy_(sem_sum / sem_usage.unsqueeze(-1))

            self.quantizer.acous_in.weight.data.copy_(f.get_tensor("quantizer.rvq_rest.input_proj.weight"))
            self.quantizer.acous_out.weight.data.copy_(f.get_tensor("quantizer.rvq_rest.output_proj.weight"))
            for idx in range(self.quantizer.num_acoustic):
                emb_sum = f.get_tensor(f"quantizer.rvq_rest.vq.layers.{idx}._codebook.embedding_sum")
                usage = f.get_tensor(f"quantizer.rvq_rest.vq.layers.{idx}._codebook.cluster_usage").clamp(min=1e-5)
                self.quantizer.acous_embeds[idx].copy_(emb_sum / usage.unsqueeze(-1))

            self.dec_init.conv.weight.data.copy_(f.get_tensor("decoder.model.0.conv.conv.weight"))
            self.dec_init.conv.bias.data.copy_(f.get_tensor("decoder.model.0.conv.conv.bias"))
            dec_up_indices = (2, 5, 8, 11)
            dec_res_indices = (3, 6, 9, 12)
            for idx, u_i in enumerate(dec_up_indices):
                self.dec_up[idx].convtr.weight.data.copy_(f.get_tensor(f"decoder.model.{u_i}.convtr.convtr.weight"))
                self.dec_up[idx].convtr.bias.data.copy_(f.get_tensor(f"decoder.model.{u_i}.convtr.convtr.bias"))
            for idx, r_i in enumerate(dec_res_indices):
                self.dec_res[idx].conv1.conv.weight.data.copy_(
                    f.get_tensor(f"decoder.model.{r_i}.block.1.conv.conv.weight")
                )
                self.dec_res[idx].conv1.conv.bias.data.copy_(
                    f.get_tensor(f"decoder.model.{r_i}.block.1.conv.conv.bias")
                )
                self.dec_res[idx].conv2.conv.weight.data.copy_(
                    f.get_tensor(f"decoder.model.{r_i}.block.3.conv.conv.weight")
                )
                self.dec_res[idx].conv2.conv.bias.data.copy_(
                    f.get_tensor(f"decoder.model.{r_i}.block.3.conv.conv.bias")
                )
            self.dec_final.conv.weight.data.copy_(f.get_tensor("decoder.model.14.conv.conv.weight"))
            self.dec_final.conv.bias.data.copy_(f.get_tensor("decoder.model.14.conv.conv.bias"))
        self.eval().requires_grad_(False)
