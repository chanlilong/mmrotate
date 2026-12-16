# Copyright (c) OpenMMLab. All rights reserved.
"""Several deformable convolutions (DCNv2) with the same offsets and masks, as one operation.

Calling ``deform_conv2d_triton`` once per input repeats the work that only depends on the offsets:
the sample table in forward and backward, and the sort of the backward. Here it is done once.
Two more savings apply to every input:

* The rows of samples ``[K * C]`` are written and multiplied in chunks of ``CHUNK_BYTES``, so a
  chunk is still in the L2 cache when the matrix product reads it.
* The backward reads the map once for both the samples (the weight's gradient) and the gradients
  of their positions and masks.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from functools import reduce

import torch
from torch import Tensor
from torch.autograd import Function
from torch.autograd.function import FunctionCtx, once_differentiable

from ..rroi_align_triton import triton_available
from ..rroi_align_triton.function import MAX_BLOCK_C, segment_bounds_kernel

if triton_available():
    import triton

    from .shared_kernels import (
        resample_grad_kernel,
        sample_table_kernel,
        shared_map_grad_kernel,
        shared_sample_kernel,
    )

#: Size of the samples multiplied at once; 0 multiplies all of them in one product.
CHUNK_BYTES = 64 * 2**20


def _table(offset: Tensor, mask: Tensor, kernel_size: tuple[int, int]) -> tuple[Tensor, ...]:
    """``(key, ly, lx, weight)`` of every sample, ``[B * H * W * K]`` each."""
    kh, kw = kernel_size
    B, _, H, W = offset.shape
    P = B * H * W
    key = torch.empty(P * kh * kw, dtype=torch.int32, device=offset.device)
    ly, lx, weight = (torch.empty_like(key, dtype=torch.float32) for _ in range(3))
    sample_table_kernel[(triton.cdiv(P, 128),)](
        offset.contiguous(), mask.contiguous(), key, ly, lx, weight,
        B, H, W, float(H), float(W), B * (H + 2) * (W + 2), KH=kh, KW=kw, BLOCK_P=128,
    )  # fmt: skip
    return key, ly, lx, weight


def _pad(x: Tensor) -> Tensor:
    """One zero cell around the map, in channels-last memory."""
    B, C, H, W = x.shape
    out = torch.empty(
        (B, C, H + 2, W + 2), dtype=x.dtype, device=x.device, memory_format=torch.channels_last
    ).zero_()
    out[:, :, 1:-1, 1:-1].copy_(x)
    return out


def _chunks(rows: int, row_bytes: int) -> Iterator[slice]:
    step = rows if CHUNK_BYTES <= 0 else max(CHUNK_BYTES // row_bytes // 16, 1) * 16
    for start in range(0, rows, max(step, 1)):
        yield slice(start, min(start + step, rows))


def _block_c(channels: int) -> int:
    return min(triton.next_power_of_2(channels), MAX_BLOCK_C)


def _matrix(weight: Tensor, dtype: torch.dtype) -> Tensor:
    """Weight ``[C_out, C, kh, kw]`` as ``[K * C, C_out]``."""
    return weight.to(dtype).permute(2, 3, 1, 0).reshape(-1, weight.size(0))


class _SharedDeformConv(Function):
    """``(dtype, offset, mask, *xs, *weights) -> outputs``; only the inputs are kept."""

    @staticmethod
    def forward(
        ctx: FunctionCtx, dtype: torch.dtype, offset: Tensor, mask: Tensor, *tensors: Tensor
    ) -> tuple[Tensor, ...]:
        ctx.save_for_backward(offset, mask, *tensors)
        ctx.dtype = dtype
        N = len(tensors) // 2
        xs, weights = tensors[:N], tensors[N:]
        B, C, H, W = xs[0].shape
        kh, kw = weights[0].shape[-2:]
        K, P, R = kh * kw, B * H * W, B * (H + 2) * (W + 2)
        table = _table(offset, mask, (kh, kw))
        block_c = _block_c(C)
        outputs = []
        for x, weight in zip(xs, weights, strict=True):
            padded, matrix = _pad(x), _matrix(weight, dtype)
            out = padded.new_empty((P, weight.size(0)), dtype=dtype)
            for rows in _chunks(P, K * C * dtype.itemsize):
                part = [t[rows.start * K : rows.stop * K] for t in table]
                S = part[0].numel()
                samples = padded.new_empty((S, C), dtype=dtype)
                shared_sample_kernel[
                    lambda meta, S=S: (triton.cdiv(S, meta['BLOCK_S']), triton.cdiv(C, block_c))
                ](padded, *part, samples, S, R, W + 2, C=C, BLOCK_C=block_c)
                torch.mm(samples.view(-1, K * C), matrix, out=out[rows])
                del samples
            outputs.append(out.view(B, H, W, -1).permute(0, 3, 1, 2))
        return tuple(outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, *grads: Tensor) -> tuple[Tensor | None, ...]:
        offset, mask, *tensors = ctx.saved_tensors
        dtype, N = ctx.dtype, len(tensors) // 2
        xs, weights = tensors[:N], tensors[N:]
        need_position = ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        need_x = ctx.needs_input_grad[3 : 3 + N]
        need_weight = ctx.needs_input_grad[3 + N :]
        B, C, H, W = xs[0].shape
        kh, kw = weights[0].shape[-2:]
        K, P, R = kh * kw, B * H * W, B * (H + 2) * (W + 2)
        table = _table(offset, mask, (kh, kw))
        block_c = _block_c(C)
        runs = _sorted_runs(table[0], R) if any(need_x) else None
        position = torch.zeros((3, P * K), device=offset.device) if need_position else None
        grad_xs: list[Tensor | None] = [None] * N
        grad_weights: list[Tensor | None] = [None] * N
        for n, (x, weight, grad) in enumerate(zip(xs, weights, grads, strict=True)):
            rows_grad = grad.permute(0, 2, 3, 1).reshape(P, -1).to(dtype)
            matrix = _matrix(weight, dtype)
            grad_samples = (rows_grad @ matrix.t()).view(-1, C)
            if need_weight[n] or need_position:
                padded = _pad(x)
                total = torch.zeros_like(matrix, dtype=torch.float32)
                partial = torch.empty_like(position) if need_position else None
                for rows in _chunks(P, K * C * dtype.itemsize):
                    span = slice(rows.start * K, rows.stop * K)
                    part = [t[span] for t in table]
                    S = part[0].numel()
                    samples = padded.new_empty((S, C), dtype=dtype)
                    if need_position:
                        resample_grad_kernel[
                            lambda meta, S=S: (triton.cdiv(S, meta['BLOCK_S']),)
                        ](
                            padded, grad_samples[span], *part, samples,
                            *(p[span] for p in partial), S, R, W + 2, C=C, BLOCK_C=block_c,
                        )  # fmt: skip
                    else:
                        shared_sample_kernel[
                            lambda meta, S=S: (
                                triton.cdiv(S, meta['BLOCK_S']),
                                triton.cdiv(C, block_c),
                            )
                        ](padded, *part, samples, S, R, W + 2, C=C, BLOCK_C=block_c)
                    if need_weight[n]:
                        total += samples.view(-1, K * C).t() @ rows_grad[rows]
                    del samples
                if need_position:
                    position += partial
                if need_weight[n]:
                    grad_weights[n] = (
                        total.view(kh, kw, C, -1).permute(3, 2, 0, 1).contiguous().to(weight.dtype)
                    )
                del padded
            if need_x[n]:
                grad_x = torch.empty_like(x, memory_format=torch.channels_last)
                shared_map_grad_kernel[(P, triton.cdiv(C, block_c))](
                    grad_x, grad_samples, *runs, *table[1:], H, W, C=C, BLOCK_C=block_c
                )
                grad_xs[n] = grad_x
            del grad_samples
        grad_offset = grad_mask = None
        if need_position:
            dy, dx, dm = position.view(3, B, H, W, K)
            grad_offset = torch.stack([dy, dx], -1).permute(0, 3, 4, 1, 2)
            grad_offset = grad_offset.reshape(offset.shape).to(offset.dtype)
            grad_mask = dm.permute(0, 3, 1, 2).contiguous().to(mask.dtype)
        return None, grad_offset, grad_mask, *grad_xs, *grad_weights


def _sorted_runs(key: Tensor, num_cells: int) -> tuple[Tensor, Tensor, Tensor]:
    """``(perm, lo, hi)``: samples sorted by key, and the run ``[lo[k], hi[k])`` of every key."""
    sorted_keys, perm = torch.sort(key, stable=True)
    lo = torch.zeros(num_cells + 1, dtype=torch.int32, device=key.device)
    hi = torch.zeros_like(lo)
    S = key.numel()
    segment_bounds_kernel[(triton.cdiv(S, 1024),)](sorted_keys, lo, hi, S, BLOCK=1024)
    return perm.int(), lo, hi


def shared_deform_conv2d_triton(
    xs: Sequence[Tensor],
    offset: Tensor,
    mask: Tensor,
    weights: Sequence[Tensor],
    dtype: torch.dtype | None = None,
) -> list[Tensor]:
    """``[deform_conv2d_triton(x, offset, mask, w) for x, w in zip(xs, weights)]``, but faster.

    Args:
        xs: Maps ``[B, C, H, W]`` of one shape on a CUDA device.
        offset: ``[B, 2 * kh * kw, H, W]`` as ``[dy0, dx0, dy1, dx1, ...]``, used by every map.
        mask: ``[B, kh * kw, H, W]``, used by every map.
        weights: One ``[C_out, C, kh, kw]`` per map.
        dtype: See :func:`deform_conv2d_triton`.

    Returns:
        list[Tensor]: ``[B, C_out, H, W]`` per map, in channels-last memory.
    """
    x = xs[0]
    if not triton_available(x.device):
        raise RuntimeError(f'shared_deform_conv2d_triton needs triton and CUDA, got {x.device}')
    if len(xs) != len(weights) or any(other.shape != x.shape for other in xs):
        raise ValueError('every map needs its own weight, and all maps must have the same shape')
    shape = weights[0].shape
    if any(w.shape[1:] != shape[1:] for w in weights) or shape[1] != x.size(1):
        raise ValueError(f'unsupported weights {[tuple(w.shape) for w in weights]}')
    if any(k % 2 == 0 for k in shape[-2:]):
        raise ValueError(f'the kernel size must be odd, got {tuple(shape[-2:])}')
    if dtype is None:
        autocast = torch.is_autocast_enabled('cuda')
        own = reduce(torch.promote_types, (t.dtype for t in xs))
        dtype = torch.get_autocast_dtype('cuda') if autocast else own
    with torch.autocast('cuda', enabled=False):
        return list(_SharedDeformConv.apply(dtype, offset, mask, *xs, *weights))
