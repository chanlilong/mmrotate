# Copyright (c) OpenMMLab. All rights reserved.
"""Deformable convolution (DCNv2) as sampling kernels and a matrix product.

torchvision's CUDA kernel unfolds the sampled input in fp32 and has a slow backward. Here the
``K = kh * kw`` deformed samples of every output pixel are written as one row ``[K * C]``
and multiplied with the weight in the autocast dtype. The map's gradient comes from the sorted,
atomic-free kernels of ``rroi_align_triton``, every sample being a box with one bin.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd import Function
from torch.autograd.function import FunctionCtx, once_differentiable

from ..rroi_align_triton import triton_available
from ..rroi_align_triton.function import MAX_BLOCK_C, segment_bounds_kernel
from ..rroi_align_triton.kernels import rroi_align_bwd_value_kernel

if triton_available():
    import triton

    from .kernels import coordinate_grad_kernel, sample_kernel

_AUTOTUNED = 'BLOCK_S'


def _sample_table(
    offset: Tensor, mask: Tensor, kernel_size: tuple[int, int]
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """``(key, ly, lx, mask, inside)`` of every sample, ``[B * H * W * K]`` each.

    Coordinates are on the map padded by one cell on every side.
    """
    kh, kw = kernel_size
    B, _, H, W = offset.shape
    device = offset.device
    off = offset.float().view(B, kh * kw, 2, H, W).permute(0, 3, 4, 1, 2)  # [B, H, W, K, 2]
    rows = torch.arange(H, device=device).view(1, H, 1, 1)
    cols = torch.arange(W, device=device).view(1, 1, W, 1)
    ky = (torch.arange(kh, device=device) - kh // 2).repeat_interleave(kw)
    kx = (torch.arange(kw, device=device) - kw // 2).repeat(kh)
    y = off[..., 0] + rows + ky + 1
    x = off[..., 1] + cols + kx + 1
    # Half-open: a sample exactly one cell before the map is 0 but has a gradient towards it, as
    # in torchvision. Zero offsets put the border samples exactly there.
    inside = (y >= 0) & (y < H + 1) & (x >= 0) & (x < W + 1)
    y, x = y.clamp(0, H + 1), x.clamp(0, W + 1)
    y0, x0 = y.floor().clamp(max=H), x.floor().clamp(max=W)
    batch = torch.arange(B, device=device).view(B, 1, 1, 1)
    key = (batch * (H + 2) + y0.long()) * (W + 2) + x0.long()
    weight = mask.float().permute(0, 2, 3, 1) * inside
    return (
        key.int().flatten(),
        (y - y0).flatten(),
        (x - x0).flatten(),
        weight.flatten().contiguous(),
        inside.flatten(),
    )


def _sample(padded: Tensor, table: tuple[Tensor, ...], dtype: torch.dtype) -> Tensor:
    key, ly, lx, weight, _ = table
    S, C, W = key.numel(), padded.size(1), padded.size(3)
    out = padded.new_empty((S, C), dtype=dtype)
    block_c = min(triton.next_power_of_2(C), MAX_BLOCK_C)

    def grid(meta: dict) -> tuple[int, int]:
        return triton.cdiv(S, meta[_AUTOTUNED]), triton.cdiv(C, block_c)

    sample_kernel[grid](padded, key, ly, lx, weight, out, S, C, W, BLOCK_C=block_c)
    return out


def _map_grad(grad: Tensor, table: tuple[Tensor, ...], shape: torch.Size) -> Tensor:
    """Gradient of the padded map ``[B, C, H, W]`` from the samples' gradient ``[S, C]``."""
    key, ly, lx, weight, inside = table
    B, C, H, W = shape
    S, R = key.numel(), B * H * W
    sorted_keys, perm = torch.sort(torch.where(inside, key, R), stable=True)
    lo = torch.zeros(R + 1, dtype=torch.int32, device=key.device)
    hi = torch.zeros(R + 1, dtype=torch.int32, device=key.device)
    segment_bounds_kernel[(triton.cdiv(S, 1024),)](sorted_keys, lo, hi, S, BLOCK=1024)
    out = torch.empty(
        shape, dtype=torch.float32, device=key.device, memory_format=torch.channels_last
    )
    block_c = min(triton.next_power_of_2(C), MAX_BLOCK_C)
    # Every sample is a box with one bin of one sample (P = GM = 1), weighted by its mask.
    rroi_align_bwd_value_kernel[(R, triton.cdiv(C, block_c))](
        out, grad, perm.int(), lo, hi, ly, lx, weight, C, H, W, 1, 1, BLOCK_C=block_c
    )
    return out


class _DeformConv(Function):
    """``(x, offset, mask, weight) -> [B, C_out, H, W]``; the samples are not kept."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: Tensor,
        offset: Tensor,
        mask: Tensor,
        weight: Tensor,
        dtype: torch.dtype,
    ) -> Tensor:
        ctx.save_for_backward(x, offset, mask, weight)
        ctx.dtype = dtype
        B, C, H, W = x.shape
        table = _sample_table(offset, mask, weight.shape[-2:])
        padded = F.pad(x, (1, 1, 1, 1)).contiguous(memory_format=torch.channels_last)
        samples = _sample(padded, table, dtype).view(B * H * W, -1)
        matrix = weight.to(dtype).permute(2, 3, 1, 0).reshape(samples.size(1), -1)
        return (samples @ matrix).view(B, H, W, -1).permute(0, 3, 1, 2)

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        x, offset, mask, weight = ctx.saved_tensors
        need_x, need_offset, need_mask, need_weight = ctx.needs_input_grad[:4]
        B, C, H, W = x.shape
        out_c, _, kh, kw = weight.shape
        table = _sample_table(offset, mask, (kh, kw))
        padded = F.pad(x, (1, 1, 1, 1)).contiguous(memory_format=torch.channels_last)
        rows = grad.permute(0, 2, 3, 1).reshape(-1, out_c).to(ctx.dtype)

        grad_weight = None
        if need_weight:
            samples = _sample(padded, table, ctx.dtype).view(B * H * W, -1)
            grad_weight = (samples.t() @ rows).view(kh, kw, C, out_c).permute(3, 2, 0, 1)
            grad_weight = grad_weight.to(weight.dtype)
            del samples
        if not (need_x or need_offset or need_mask):
            return None, None, None, grad_weight, None

        matrix = weight.to(ctx.dtype).permute(2, 3, 1, 0).reshape(-1, out_c)
        grad_samples = (rows @ matrix.t()).view(-1, C)
        grad_x = grad_offset = grad_mask = None
        if need_offset or need_mask:
            key, ly, lx, weights, inside = table
            S = key.numel()
            dy, dx, dm = (torch.empty_like(ly) for _ in range(3))
            block_c = min(triton.next_power_of_2(C), MAX_BLOCK_C)

            def grid(meta: dict) -> tuple[int]:
                return (triton.cdiv(S, meta[_AUTOTUNED]),)

            coordinate_grad_kernel[grid](
                padded, grad_samples, key, ly, lx, weights, dy, dx, dm, S, C, padded.size(3),
                BLOCK_C=block_c,
            )  # fmt: skip
            grad_offset = torch.stack([dy, dx], -1).view(B, H, W, kh * kw, 2)
            grad_offset = grad_offset.permute(0, 3, 4, 1, 2).reshape(offset.shape).to(offset.dtype)
            grad_mask = (dm * inside).view(B, H, W, -1).permute(0, 3, 1, 2).to(mask.dtype)
        if need_x:
            grad_x = _map_grad(grad_samples, table, padded.shape)[:, :, 1:-1, 1:-1].to(x.dtype)
        return grad_x, grad_offset, grad_mask, grad_weight, None


def deform_conv2d_triton(
    x: Tensor, offset: Tensor, mask: Tensor, weight: Tensor, dtype: torch.dtype | None = None
) -> Tensor:
    """Modulated deformable convolution: one group, stride 1, odd kernel, "same" padding.

    Args:
        x: ``[B, C, H, W]`` on a CUDA device.
        offset: ``[B, 2 * kh * kw, H, W]`` as ``[dy0, dx0, dy1, dx1, ...]``.
        mask: ``[B, kh * kw, H, W]``.
        weight: ``[C_out, C, kh, kw]``.
        dtype: Dtype of the matrix product and the output. Defaults to the autocast dtype, or
            ``x``'s dtype without autocast. Positions are always float32.

    Returns:
        Tensor: ``[B, C_out, H, W]`` in channels-last memory.
    """
    if not triton_available(x.device):
        raise RuntimeError(f'deform_conv2d_triton needs triton and CUDA, got {x.device}')
    if weight.size(1) != x.size(1) or any(k % 2 == 0 for k in weight.shape[-2:]):
        raise ValueError(f'unsupported weight {tuple(weight.shape)} for {x.size(1)} channels')
    if dtype is None:
        autocast = torch.is_autocast_enabled('cuda')
        dtype = torch.get_autocast_dtype('cuda') if autocast else x.dtype
    with torch.autocast('cuda', enabled=False):
        return _DeformConv.apply(x, offset, mask, weight, dtype)
