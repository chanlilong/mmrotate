# Copyright (c) OpenMMLab. All rights reserved.
"""Several maps normalised, weighted, summed and activated without a tensor per step.

GroupNorm, weights per map, the sum over the maps and Dynamic ReLU multiply, shift and compare every
pixel with numbers that only depend on per-channel means over the pixels. Those numbers follow from
the mean of ``x`` and ``x ** 2`` per channel: the mean of a normalised map, and of their sum, can be
computed without making the map. So there are two passes over the maps, one for the moments and one
for the output, and everything between is done by autograd on tensors of a few kilobytes.

In PyTorch every step reads and writes a full float32 map, and GroupNorm also copies channels-last
maps to ``[B, C, H, W]`` memory and back.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor
from torch.autograd import Function
from torch.autograd.function import FunctionCtx, once_differentiable

from ..rroi_align_triton import triton_available
from ..rroi_align_triton.function import MAX_BLOCK_C

if triton_available():
    import triton

    from .kernels import (
        merge_coef_grad_kernel,
        merge_fwd_kernel,
        merge_map_grad_kernel,
        moments_kernel,
    )

#: Maps that the kernels can merge.
MAX_MAPS = 3
#: Pixels summed by one program.
PIXELS = 64


class _Link:
    """Carries the output's gradient from ``_Merge.backward`` to ``_Moments.backward``.

    The maps get a gradient through the output and through the moments. The moments' backward
    runs last, because the output depends on them, and writes the sum of both in one pass.
    """

    grad: Tensor | None = None


def _consts(xs: Sequence[Tensor]) -> dict[str, int]:
    C = xs[0].size(1)
    return dict(N=len(xs), C=C, BLOCK_C=min(triton.next_power_of_2(C), MAX_BLOCK_C))


def _three(xs: Sequence[Tensor]) -> list[Tensor]:
    return [*xs, *[xs[0]] * (MAX_MAPS - len(xs))]


class _Moments(Function):
    """``(link, *maps) -> [B, N, 2, C]``: mean of ``x`` and of ``x ** 2`` over the pixels."""

    @staticmethod
    def forward(ctx: FunctionCtx, link: _Link, *xs: Tensor) -> Tensor:
        ctx.save_for_backward(*xs)
        ctx.link = link
        B, C, H, W = xs[0].shape
        blocks = triton.cdiv(H * W, PIXELS)
        consts = _consts(xs)
        sums = torch.empty((B, blocks, len(xs), 2, C), dtype=torch.float32, device=xs[0].device)
        moments_kernel[(blocks, B, triton.cdiv(C, consts['BLOCK_C']))](
            sums, *_three(xs), H * W, blocks, PIXELS=PIXELS, **consts
        )
        return sums.sum(1) / (H * W)

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad_moments: Tensor) -> tuple[Tensor | None, ...]:
        xs, link = ctx.saved_tensors, ctx.link
        (grad, coef), link.grad = link.grad, None
        B, C, H, W = xs[0].shape
        consts = _consts(xs)
        grads = [torch.empty_like(x, memory_format=torch.channels_last) for x in xs]

        def grid(meta: dict) -> tuple[int, int, int]:
            return triton.cdiv(H * W, meta['BLOCK_P']), B, triton.cdiv(C, consts['BLOCK_C'])

        merge_map_grad_kernel[grid](
            *_three(grads), grad, coef, (grad_moments / (H * W)).contiguous(), *_three(xs),
            H * W, **consts,
        )  # fmt: skip
        return None, *grads


class _Merge(Function):
    """``(link, coefficients, *maps) -> [B, C, H, W]``; the maps' gradient goes through ``link``."""

    @staticmethod
    def forward(ctx: FunctionCtx, link: _Link, coef: Tensor, *xs: Tensor) -> Tensor:
        ctx.save_for_backward(coef, *xs)
        ctx.link = link
        B, C, H, W = xs[0].shape
        consts = _consts(xs)
        out = torch.empty(
            (B, C, H, W), dtype=torch.float32, device=coef.device,
            memory_format=torch.channels_last,
        )  # fmt: skip

        def grid(meta: dict) -> tuple[int, int, int]:
            return triton.cdiv(H * W, meta['BLOCK_P']), B, triton.cdiv(C, consts['BLOCK_C'])

        merge_fwd_kernel[grid](out, coef, *_three(xs), H * W, **consts)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        coef, *xs = ctx.saved_tensors
        B, C, H, W = xs[0].shape
        grad = grad.contiguous(memory_format=torch.channels_last)
        ctx.link.grad = (grad, coef)
        blocks = triton.cdiv(H * W, PIXELS)
        consts = _consts(xs)
        sums = torch.empty((B, blocks, *coef.shape[1:]), dtype=torch.float32, device=coef.device)
        merge_coef_grad_kernel[(blocks, B, triton.cdiv(C, consts['BLOCK_C']))](
            sums, grad, coef, *_three(xs), H * W, blocks, PIXELS=PIXELS, **consts
        )
        return None, sums.sum(1), *[None] * len(xs)


def merge_scales(xs: Sequence[Tensor], coefficients: Callable[[Tensor], Tensor]) -> Tensor:
    """``max(a1 * s + b1, a2 * s + b2)`` with ``s = sum(k_n * x_n) + t``.

    Args:
        xs: One to three maps ``[B, C, H, W]`` of one shape on a CUDA device. Channels-last maps
            are read in place.
        coefficients: Differentiable function from the maps' moments ``[B, N, 2, C]`` (mean of
            ``x`` and of ``x ** 2`` over the pixels) to ``[B, N + 5, C]``: ``k_1 .. k_N, t, a1,
            b1, a2, b2`` per image and channel. Its result must depend on the moments.

    Returns:
        Tensor: ``[B, C, H, W]`` float32, in channels-last memory.
    """
    x = xs[0]
    if not triton_available(x.device):
        raise RuntimeError(f'merge_scales needs triton and CUDA, got {x.device}')
    if not 1 <= len(xs) <= MAX_MAPS or any(other.shape != x.shape for other in xs):
        raise ValueError(f'expected 1 to {MAX_MAPS} maps of one shape, got {len(xs)}')
    xs = [t.contiguous(memory_format=torch.channels_last) for t in xs]
    link = _Link()
    coef = coefficients(_Moments.apply(link, *xs)).float().contiguous()
    if coef.shape != (x.size(0), len(xs) + 5, x.size(1)):
        raise ValueError(f'unexpected coefficients {tuple(coef.shape)} for {len(xs)} maps')
    return _Merge.apply(link, coef, *(t.detach() for t in xs))
