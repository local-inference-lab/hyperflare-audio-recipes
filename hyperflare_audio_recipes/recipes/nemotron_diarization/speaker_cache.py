# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe Arrival-Order Speaker Cache (`AOSC`) and FIFO state updater.

Implements the exact log-odds single-speaker dominance scoring, active-speaker
gating, positive-rate pruning, recency and per-speaker quota boosts, silence
separator insertion, and speaker-major arrival-order Top-264 gather from
`nvidia/Nemotron-3-Diarization` using fixed-shape tensor operations without
host-device synchronization.
"""

from __future__ import annotations

import math

import torch


def compress_aosc_batch(
    cand_emb: torch.Tensor,
    cand_preds: torch.Tensor,
    cand_valid_len: torch.Tensor,
    silence_embedding: torch.Tensor,
    *,
    cache_size: int = 264,
    speakers: int = 8,
    pred_score_threshold: float = 0.25,
    scores_boost_latest: float = 0.05,
    strong_boost_rate: float = 0.75,
    weak_boost_rate: float = 1.5,
    min_pos_scores_rate: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress `[B, N_max, 512]` candidate embeddings + `[B, N_max, 8]` posteriors to `[B, 264, *]`."""
    batch, n_max, width = cand_emb.shape
    device = cand_emb.device
    t_idx = torch.arange(n_max, device=device, dtype=torch.int64).unsqueeze(0)
    valid_frame = t_idx < cand_valid_len.unsqueeze(1)  # [B, N_max]

    preds = torch.where(valid_frame.unsqueeze(-1), cand_preds, torch.zeros_like(cand_preds))
    log_probs = torch.log(torch.clamp(preds, min=pred_score_threshold))
    log_other = torch.log(torch.clamp(1.0 - preds, min=pred_score_threshold))
    scores = log_probs - log_other + log_other.sum(dim=2, keepdim=True) - math.log(0.5)
    active_spk = (preds > 0.5) & valid_frame.unsqueeze(-1)
    scores = torch.where(active_spk, scores, torch.full_like(scores, float("-inf")))

    frames_per_speaker = cache_size // speakers - 1  # 32
    positive = scores > 0.0
    disable = (
        (~positive)
        & active_spk
        & (positive.sum(dim=1, keepdim=True) >= math.floor(frames_per_speaker * min_pos_scores_rate))
    )
    scores = torch.where(disable, torch.full_like(scores, float("-inf")), scores)

    is_latest = (t_idx >= cache_size).unsqueeze(-1)
    scores = torch.where(is_latest, scores + scores_boost_latest, scores)

    b_grid = torch.arange(batch, device=device, dtype=torch.int64)[:, None, None]
    s_grid = torch.arange(speakers, device=device, dtype=torch.int64)[None, None, :]
    for boosted_frames, boost_scale in (
        (math.floor(frames_per_speaker * strong_boost_rate), 2.0),
        (math.floor(frames_per_speaker * weak_boost_rate), 1.0),
    ):
        k_top = min(boosted_frames, n_max)
        top_vals, top_idx = torch.topk(scores, k_top, dim=1, sorted=False)
        delta = torch.where(
            torch.isfinite(top_vals),
            torch.full_like(top_vals, -boost_scale * math.log(0.5)),
            torch.zeros_like(top_vals),
        )
        add_buf = torch.zeros_like(scores)
        add_buf[b_grid, top_idx, s_grid] = delta
        scores = scores + add_buf

    # Append 1 virtual silence separator frame at index `n_max` with `+inf` score across all 8 speakers.
    sil_scores = torch.full((batch, 1, speakers), float("inf"), device=device, dtype=scores.dtype)
    scores_ext = torch.cat([scores, sil_scores], dim=1)  # [B, N_max + 1, 8]
    frame_count = n_max + 1

    flat_scores = scores_ext.permute(0, 2, 1).reshape(batch, speakers * frame_count)
    values, indices = torch.topk(flat_scores, cache_size, dim=1, sorted=False)
    sentinel = 99_999
    sorted_idx = torch.where(
        values != float("-inf"),
        indices,
        torch.full_like(indices, sentinel),
    ).sort(dim=1).values
    disabled = sorted_idx == sentinel
    frame_idx = sorted_idx.remainder(frame_count)
    is_sil_or_disabled = disabled | (frame_idx >= n_max)
    gather_idx = frame_idx.masked_fill(is_sil_or_disabled, 0)

    gathered_emb = torch.gather(
        cand_emb,
        1,
        gather_idx.unsqueeze(-1).expand(-1, -1, width),
    )
    gathered_preds = torch.gather(
        preds,
        1,
        gather_idx.unsqueeze(-1).expand(-1, -1, speakers),
    )
    sil_emb = silence_embedding.to(dtype=cand_emb.dtype).view(1, 1, width)
    new_cache = torch.where(is_sil_or_disabled.unsqueeze(-1), sil_emb, gathered_emb)
    new_preds = torch.where(
        is_sil_or_disabled.unsqueeze(-1),
        torch.zeros_like(gathered_preds),
        gathered_preds,
    )
    return new_cache, new_preds
