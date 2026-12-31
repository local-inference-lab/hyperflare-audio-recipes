# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Online `b12x` blockscaled MXFP8 linear quantization for Chatterbox T3 and S3Gen."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn


class ChatterboxMxfp8Linear(nn.Module):
    """Blockscaled `b12x` MXFP8 linear layer storing `values` and `scale_mma` as module buffers."""

    def __init__(
        self,
        values: Tensor,
        scale_mma: Tensor,
        in_features: int,
        padded_in_features: int,
        out_features: int,
        bias: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.padded_in_features = padded_in_features
        self.out_features = out_features
        self.register_buffer("values", values)
        self.register_buffer("scale_mma", scale_mma)
        if bias is not None:
            self.bias = nn.Parameter(bias, requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self._packed_cache: Any = None
        self._packed_ptrs: tuple[int, int] | None = None

    def _packed(self) -> Any:
        ptrs = (self.values.data_ptr(), self.scale_mma.data_ptr())
        if self._packed_cache is None or self._packed_ptrs != ptrs:
            from b12x.gemm.blockscaled import MXFP8LinearWeight
            from b12x.quantization.mxfp8 import MXFP8Rows

            self._packed_cache = MXFP8LinearWeight(
                MXFP8Rows(values=self.values, scale_rows=None, scale_mma=self.scale_mma),
                self.in_features,
                self.padded_in_features,
                self.out_features,
            )
            self._packed_ptrs = ptrs
        return self._packed_cache

    @classmethod
    def from_bf16_weight(
        cls,
        weight_bf16_cuda: Tensor,
        bias_bf16_cuda: Tensor | None = None,
        *,
        allocate: Callable[..., Tensor] | None = None,
    ) -> tuple[ChatterboxMxfp8Linear, int]:
        """Quantize a 128-aligned 2-D BF16 CUDA weight tensor into persistent MXFP8 buffers."""
        from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

        if weight_bf16_cuda.ndim != 2 or weight_bf16_cuda.dtype != torch.bfloat16:
            raise ValueError("ChatterboxMxfp8Linear requires a 2-D BF16 CUDA weight tensor")
        rows, cols = weight_bf16_cuda.shape
        if rows % 128 != 0 or cols % 128 != 0:
            raise ValueError(f"ChatterboxMxfp8Linear requires 128-aligned dimensions, got {(rows, cols)}")
        mx_rows = quantize_mxfp8_rows_torch(weight_bf16_cuda, retain_scale_rows=False, allocate=allocate)
        nbytes = (
            mx_rows.values.numel() * mx_rows.values.element_size()
            + mx_rows.scale_mma.numel() * mx_rows.scale_mma.element_size()
        )
        bias_param: Tensor | None = None
        if bias_bf16_cuda is not None:
            if allocate is not None:
                bias_param = allocate(bias_bf16_cuda.shape, torch.bfloat16, bias_bf16_cuda.device)
                bias_param.copy_(bias_bf16_cuda)
            else:
                bias_param = bias_bf16_cuda.detach().to(dtype=torch.bfloat16).clone()
            nbytes += bias_param.numel() * bias_param.element_size()
        mod = cls(
            values=mx_rows.values,
            scale_mma=mx_rows.scale_mma,
            in_features=cols,
            padded_in_features=cols,
            out_features=rows,
            bias=bias_param,
        )
        return mod, nbytes

    def forward(self, x: Tensor) -> Tensor:
        from b12x.gemm import mxfp8_linear

        orig_prefix = x.shape[:-1]
        in_bf16 = (x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)).contiguous()
        y = mxfp8_linear.mm(in_bf16.view(-1, self.in_features), self._packed())
        y = y.reshape(*orig_prefix, self.out_features)
        if self.bias is not None:
            y = y + self.bias
        return y if x.dtype == torch.bfloat16 else y.to(x.dtype)


def is_mxfp8_eligible_linear(module: nn.Module) -> bool:
    """Return whether `module` is a 128-aligned 2-D `nn.Linear` layer."""
    return (
        isinstance(module, nn.Linear)
        and module.weight.ndim == 2
        and module.in_features % 128 == 0
        and module.out_features % 128 == 0
    )
