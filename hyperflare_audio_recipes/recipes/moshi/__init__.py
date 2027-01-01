# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kyutai Moshi (moshiko-pytorch-bf16) full-duplex 24 kHz 12.5 Hz audio recipe."""

from .recipe import (
    DEFAULT_FEATURE_SLOTS,
    DEFAULT_MAX_CONCURRENCY,
    MAX_CONCURRENCY_LIMIT,
    RECIPE,
    STREAM_SPEC,
    MoshiParameters,
)

__all__ = [
    "DEFAULT_FEATURE_SLOTS",
    "DEFAULT_MAX_CONCURRENCY",
    "MAX_CONCURRENCY_LIMIT",
    "RECIPE",
    "STREAM_SPEC",
    "MoshiParameters",
]
