# Copyright (c) OpenMMLab. All rights reserved.
"""Dynamic convolution without stored filters.

The layer is ``relu(layer_norm(bins @ filter))`` with ``filter = linear(query)``. One filter has
``C * C`` values, so for 1000 queries and 256 channels the filters of one image are 65.5 million
values. Autograd writes them to GPU memory in the forward, keeps them, and writes their gradient in
the backward. Here, after FlashAttention and ``cradiov4/msda_triton_fused.py``:

* Only the inputs are kept, and the backward makes the filters again (or, with ``keep_filters``,
  they are kept too).
* Filters exist for ``CHUNK_BYTES`` of queries at a time, and their gradient for ``CHUNK_BYTES`` of
  filter rows at a time, small enough to stay in the L2 cache.
* Product, LayerNorm and ReLU are one kernel, and so is their backward.

The product that makes the filters stays in cuBLAS, which is faster at it than Triton.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.autograd import Function
from torch.autograd.function import FunctionCtx, once_differentiable

from ..rroi_align_triton import triton_available

if triton_available():
    import triton

    from .kernels import (
        bins_grad_kernel,
        dynamic_conv_bwd_kernel,
        dynamic_conv_fwd_kernel,
        filter_grad_kernel,
    )

#: Size of the filters (or of their gradient) that exist at once; 0 is no limit.
CHUNK_BYTES = 64 * 2**20


def _chunk(total: int, item_bytes: int) -> int:
    """Items per chunk."""
    return total if CHUNK_BYTES <= 0 else min(max(CHUNK_BYTES // item_bytes, 1), total)


class _DynamicConv(Function):
    """``(bins, query, weight, bias, scale, shift) -> [Q, P, C]``; only the inputs are kept."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        bins: Tensor,
        query: Tensor,
        weight: Tensor,
        bias: Tensor,
        scale: Tensor,
        shift: Tensor,
        eps: float,
        dtype: torch.dtype,
        keep_filters: bool,
    ) -> Tensor:
        ctx.eps, ctx.dtype = eps, dtype
        Q, P, C = bins.shape
        consts = dict(P=P, C=C, EPS=eps, BLOCK_P=max(triton.next_power_of_2(P), 16))
        q, w, b = query.to(dtype), weight.to(dtype), bias.to(dtype)
        out = torch.empty((Q, P, C), dtype=dtype, device=bins.device)
        step = _chunk(Q, C * C * dtype.itemsize)
        size = Q if keep_filters else step
        buffer = torch.empty((size, C * C), dtype=dtype, device=bins.device)
        for start in range(0, Q, step):
            part = slice(start, min(start + step, Q))
            filters = buffer[part] if keep_filters else buffer[: part.stop - start]
            torch.addmm(b, q[part], w.t(), out=filters)
            dynamic_conv_fwd_kernel[(len(filters),)](
                out[part], bins[part], filters, scale, shift, **consts
            )
        kept = buffer if keep_filters else None
        ctx.save_for_backward(bins, query, weight, bias, scale, shift, kept)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        bins, query, weight, bias, scale, shift, kept = ctx.saved_tensors
        dtype, device = ctx.dtype, bins.device
        Q, P, C = bins.shape
        block_p = max(triton.next_power_of_2(P), 16)
        consts = dict(P=P, C=C, EPS=ctx.eps, BLOCK_P=block_p)
        q, w, b = query.to(dtype), weight.to(dtype), bias.to(dtype)
        grad = grad.contiguous()

        grad_bins = torch.empty_like(bins)
        grad_y = torch.empty((Q, P, C), dtype=dtype, device=device)
        norm_grads = torch.empty((2, Q, C), dtype=torch.float32, device=device)
        step = _chunk(Q, C * C * dtype.itemsize)
        buffer = torch.empty((step, C * C), dtype=dtype, device=device) if kept is None else kept
        for start in range(0, Q, step):
            part = slice(start, min(start + step, Q))
            if kept is None:
                filters = buffer[: part.stop - start]
                torch.addmm(b, q[part], w.t(), out=filters)
            else:
                filters = kept[part]
            dynamic_conv_bwd_kernel[(len(filters),)](
                grad_y[part], norm_grads[0, part], norm_grads[1, part],
                grad[part], bins[part], filters, scale, shift, **consts,
            )  # fmt: skip
            count = len(filters)
            bins_grad_kernel[lambda meta, n=count: (n, triton.cdiv(C, meta['BLOCK_I']))](
                grad_bins[part], grad_y[part], filters, P=P, C=C, BLOCK_P=block_p
            )
        del buffer, filters, kept

        # The filters' gradient in blocks of rows: the weight's gradient of a block needs all
        # queries but no other block, so nothing is added up in low precision.
        grad_query = torch.zeros(query.shape, dtype=torch.float32, device=device)
        grad_weight, grad_bias = torch.empty_like(weight), torch.empty_like(bias)
        rows = C
        while rows > 16 and CHUNK_BYTES > 0 and Q * rows * C * dtype.itemsize > CHUNK_BYTES:
            rows //= 2
        buffer = torch.empty((Q, rows * C), dtype=dtype, device=device)
        for row in range(0, C, rows):
            filter_grad_kernel[lambda meta: (Q, triton.cdiv(C, meta['BLOCK_J']), rows // 16)](
                buffer, bins, grad_y, row, rows, P=P, C=C, BLOCK_P=block_p
            )
            cells = slice(row * C, (row + rows) * C)
            grad_query += buffer @ w[cells]
            grad_weight[cells] = (buffer.t() @ q).to(weight.dtype)
            grad_bias[cells] = buffer.sum(0, dtype=torch.float32).to(bias.dtype)
        grad_scale, grad_shift = norm_grads.sum(1).to(scale.dtype)
        return (
            grad_bins, grad_query.to(query.dtype), grad_weight, grad_bias, grad_scale, grad_shift,
            None, None, None,
        )  # fmt: skip


def dynamic_conv_triton(
    bins: Tensor,
    query: Tensor,
    filter_weight: Tensor,
    filter_bias: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    eps: float = 1e-5,
    dtype: torch.dtype | None = None,
    keep_filters: bool = False,
) -> Tensor:
    """``relu(layer_norm(bins @ linear(query).view(Q, C, C)))``.

    Args:
        bins: ``[Q, P, C]`` on a CUDA device; ``C`` is a power of two of at least 32.
        query: ``[Q, K]``; the width ``K`` may differ from ``C``.
        filter_weight: ``[C * C, K]``, weight of the linear layer that makes the filters.
        filter_bias: ``[C * C]``.
        norm_weight: ``[C]``, weight of the LayerNorm.
        norm_bias: ``[C]``.
        eps: Epsilon of the LayerNorm.
        dtype: Dtype of the products and the output. Defaults to the autocast dtype, or
            ``query``'s dtype without autocast. The normalisation is always float32.
        keep_filters: Keep the filters for the backward (``C * C`` values per query) instead of
            making them again. Faster, and the right choice inside a checkpointed block.

    Returns:
        Tensor: ``[Q, P, C]``.
    """
    if not triton_available(bins.device):
        raise RuntimeError(f'dynamic_conv_triton needs triton and CUDA, got {bins.device}')
    Q, _, C = bins.shape
    if not supports_channels(C):
        raise ValueError(f'the channels must be a power of two of at least 32, got {C}')
    if query.dim() != 2 or len(query) != Q or filter_weight.shape != (C * C, query.size(1)):
        raise ValueError(
            f'query {tuple(query.shape)} and filter weight {tuple(filter_weight.shape)} '
            f'do not fit bins {tuple(bins.shape)}'
        )
    if dtype is None:
        autocast = torch.is_autocast_enabled('cuda')
        dtype = torch.get_autocast_dtype('cuda') if autocast else query.dtype
    with torch.autocast('cuda', enabled=False):
        return _DynamicConv.apply(
            bins.contiguous(), query.contiguous(), filter_weight, filter_bias,
            norm_weight, norm_bias, eps, dtype, keep_filters,
        )  # fmt: skip


def supports_channels(channels: int) -> bool:
    """Whether the kernels take this width: their tiles are whole filter rows."""
    return channels >= 32 and channels & (channels - 1) == 0
