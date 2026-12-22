# Copyright (c) OpenMMLab. All rights reserved.
"""``SiLU(BatchNorm(x))`` in two passes over the map, and two passes back.

PyTorch runs the pair as four passes forward and five backward, and keeps two
maps for the backward. Here the backward needs the input only. The statistics
are those of ``torch.nn.BatchNorm2d``, or of ``torch.nn.SyncBatchNorm`` when a
process group is given: the moments of all processes are combined between the
two passes, in the forward and in the backward.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import triton
from torch import Tensor
from torch.autograd.function import Function, FunctionCtx, once_differentiable

from .kernels import backward_input_kernel, backward_reduce_kernel, forward_kernel, moments_kernel

#: Pixels summed by one program.
PIXELS = 64


def _launch(P: int, C: int, pixels: int) -> tuple[tuple[int, int], dict[str, int]]:
    block_c = min(triton.next_power_of_2(C), 64)
    grid = (triton.cdiv(P, pixels), triton.cdiv(C, block_c))
    return grid, dict(C=C, BLOCK_P=pixels, BLOCK_C=block_c, num_warps=4)


def _combine(mean: Tensor, m2: Tensor, count: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Moments of the union of groups, from ``[groups, C]`` moments and ``[groups, 1]`` counts."""
    total = count.sum()
    # Around the plain average of the groups, so large means do not cost precision.
    pivot = mean.mean(0)
    grand = pivot + ((mean - pivot) * count).sum(0) / total
    return grand, (m2 + count * (mean - grand) ** 2).sum(0), total


class _BatchNormSiLU(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: Tensor,
        weight: Tensor,
        bias: Tensor,
        running_mean: Tensor | None,
        running_var: Tensor | None,
        momentum: float,
        eps: float,
        group: dist.ProcessGroup | None,
    ) -> Tensor:
        B, C, H, W = x.shape
        P = B * H * W
        x = x.contiguous(memory_format=torch.channels_last)
        grid, consts = _launch(P, C, PIXELS)
        mean = torch.empty((grid[0], C), dtype=torch.float32, device=x.device)
        m2 = torch.empty_like(mean)
        moments_kernel[grid](mean, m2, x, P, **consts)
        count = torch.full((grid[0], 1), float(PIXELS), device=x.device)
        count[-1] = P - (grid[0] - 1) * PIXELS
        mean, m2, total = _combine(mean, m2, count)
        if group is not None:
            local = torch.cat([mean, m2, total[None]])
            ranks = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
            dist.all_gather(ranks, local, group=group)
            ranks = torch.stack(ranks)
            mean, m2, total = _combine(ranks[:, :C], ranks[:, C : 2 * C], ranks[:, 2 * C :])
        if running_mean is not None:
            running_mean.lerp_(mean.to(running_mean.dtype), momentum)
            running_var.lerp_((m2 / (total - 1)).to(running_var.dtype), momentum)
        invstd = (m2 / total + eps).rsqrt()
        out = torch.empty_like(x)
        w, b = weight.float(), bias.float()
        forward_kernel[grid](out, x, mean, w * invstd, b, P, **consts)
        ctx.save_for_backward(x, w, b, mean, invstd, total)
        ctx.group = group
        ctx.dtypes = weight.dtype, bias.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        x, w, b, mean, invstd, total = ctx.saved_tensors
        B, C, H, W = x.shape
        P = B * H * W
        grad = grad.contiguous(memory_format=torch.channels_last)
        grid, consts = _launch(P, C, PIXELS)
        sums = torch.empty((grid[0], 2, C), dtype=torch.float32, device=x.device)
        backward_reduce_kernel[grid](sums, grad, x, mean, invstd, w, b, P, **consts)
        sums = sums.sum(0)
        dx = None
        if ctx.needs_input_grad[0]:
            everyone = sums
            if ctx.group is not None:
                everyone = sums.clone()
                dist.all_reduce(everyone, group=ctx.group)
            everyone = everyone / total
            dx = torch.empty_like(x)
            backward_input_kernel[grid](
                dx, grad, x, mean, invstd, w, b, everyone[0], everyone[1], P, **consts
            )
        dw = sums[1].to(ctx.dtypes[0]) if ctx.needs_input_grad[1] else None
        db = sums[0].to(ctx.dtypes[1]) if ctx.needs_input_grad[2] else None
        return dx, dw, db, None, None, None, None, None


def batch_norm_silu(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    running_mean: Tensor | None,
    running_var: Tensor | None,
    momentum: float,
    eps: float,
    group: dist.ProcessGroup | None = None,
) -> Tensor:
    """Training-mode ``silu(batch_norm(x))`` of a CUDA map ``(B, C, H, W)``.

    Updates the running statistics in place. The output has the dtype of ``x``
    and channels-last memory; any other layout of ``x`` is copied once.
    """
    return _BatchNormSiLU.apply(x, weight, bias, running_mean, running_var, momentum, eps, group)
