# Copyright (c) OpenMMLab. All rights reserved.
"""Frozen ViT blocks with a straight-through (identity) backward.

ViT-CoMer injects trainable features into the tokens of a frozen ViT, so the
gradient of the adapter has to cross every ViT block: one extra forward (the
gradient checkpoint recompute) and one backward per block and step. A ViT
block is residual, ``y = x + f(x)``, so its Jacobian is ``I + df/dx``.
:func:`run_blocks_straight_through` keeps the forward as it is, runs it
without autograd, and uses ``I`` as the Jacobian. The blocks then cost one
plain forward and keep no activations for backward.
"""

from collections.abc import Callable

import torch
from torch import Tensor
from torch.autograd.function import Function, FunctionCtx


class _StraightThrough(Function):
    """``forward(x, y) = y`` with ``d out / d x = I``."""

    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor, y: Tensor) -> Tensor:
        ctx.x_dtype = x.dtype
        return y.view_as(y)

    @staticmethod
    def backward(ctx: FunctionCtx, grad_out: Tensor) -> tuple[Tensor, None]:
        return grad_out.to(ctx.x_dtype), None


def run_blocks_straight_through(
    run_blocks: Callable[[Tensor, int, int], Tensor],
    x: Tensor,
    start: int,
    end: int,
    exact_last: int = 0,
) -> Tensor:
    """Run ViT blocks ``start..end`` (inclusive) with an identity backward.

    Args:
        run_blocks: The ViT's ``run_blocks(tokens, start, end)``.
        x: Tokens ``(B, N, C)``.
        start: First block.
        end: Last block (inclusive).
        exact_last: Number of blocks at the end of the range that keep their
            exact backward (``0``: the whole range is straight-through).
    """
    split = max(start, end + 1 - exact_last)  # first block with an exact backward
    if split > start:
        if x.requires_grad:
            with torch.no_grad():
                y = run_blocks(x, start, split - 1)
            x = _StraightThrough.apply(x, y)
        else:
            x = run_blocks(x, start, split - 1)
    if split <= end:
        x = run_blocks(x, split, end)
    return x
