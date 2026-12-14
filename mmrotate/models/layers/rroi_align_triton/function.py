# Copyright (c) OpenMMLab. All rights reserved.
"""Rotated RoI align on Triton: the autograd function and its module.

No compiled extension: the kernels (``kernels.py``) are JIT-compiled by Triton, which ships
with CUDA builds of torch. The results are those of ``mmcv.ops.RoIAlignRotated`` (same
arguments), and with ``aligned=False, clockwise=False, degrees=True`` those of the
reference this was written from, looput/Rotated_ROIAlign.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.autograd import Function
from torch.autograd.function import FunctionCtx, once_differentiable

try:
    import triton

    from .kernels import (
        rroi_align_bwd_sample_kernel,
        rroi_align_bwd_value_kernel,
        rroi_align_fwd_kernel,
        segment_bounds_kernel,
    )

    HAS_TRITON = True
except ImportError:  # pragma: no cover - triton ships with CUDA torch builds
    HAS_TRITON = False

#: Channels a program handles at once; wider maps are split over more programs.
MAX_BLOCK_C = 128


def triton_available(device: torch.device | str | None = None) -> bool:
    """Whether the Triton kernels can run (on ``device``, if given): they need CUDA."""
    if not HAS_TRITON or not torch.cuda.is_available():
        return False
    return device is None or torch.device(device).type == 'cuda'


def _pair(size: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(size, int):
        return size, size
    if len(size) != 2:
        raise ValueError(f'output_size must be an int or (height, width), got {size!r}')
    return int(size[0]), int(size[1])


def roi_geometry(
    rois: Tensor,
    output_size: tuple[int, int],
    spatial_scale: float,
    sampling_ratio: int,
    aligned: bool,
    clockwise: bool,
    degrees: bool,
) -> tuple[Tensor, Tensor]:
    """What the kernels need of every box: ``(geometry [K, 9] float32, grid [K, 2] int32)``.

    ``geometry`` is the batch index, the centre, the start (minus half the size), the bin
    size and ``cos`` / ``sin`` of the angle, all on the feature map; ``grid`` is the
    number of sample rows and columns of a bin.
    """
    ph, pw = output_size
    rois = rois.float()
    offset = 0.5 if aligned else 0.0
    cx = rois[:, 1] * spatial_scale - offset
    cy = rois[:, 2] * spatial_scale - offset
    w = rois[:, 3] * spatial_scale
    h = rois[:, 4] * spatial_scale
    if not aligned:  # the reference forces malformed boxes to 1 x 1
        w = w.clamp(min=1.0)
        h = h.clamp(min=1.0)
    theta = rois[:, 5] * (math.pi / 180.0) if degrees else rois[:, 5]
    if clockwise:
        theta = -theta
    geometry = torch.stack(
        [rois[:, 0], cx, cy, -w / 2, -h / 2, w / pw, h / ph, torch.cos(theta), torch.sin(theta)],
        dim=1,
    ).contiguous()
    if sampling_ratio > 0:
        grid = torch.full((len(rois), 2), int(sampling_ratio), dtype=torch.int32)
        grid = grid.to(rois.device)
    else:  # adaptive: about one sample a cell
        grid = torch.stack([torch.ceil(h / ph), torch.ceil(w / pw)], dim=1)
        grid = grid.clamp(min=0).to(torch.int32).contiguous()
    return geometry, grid


def _block_c(channels: int) -> int:
    return min(triton.next_power_of_2(channels), MAX_BLOCK_C)


def _forward(inp: Tensor, geometry: Tensor, grid: Tensor, output_size: tuple[int, int]) -> Tensor:
    """Map ``[B, C, H, W]`` in channels-last memory -> bins ``[K, PH * PW, C]``."""
    _, C, H, W = inp.shape
    ph, pw = output_size
    K, P = geometry.shape[0], ph * pw
    out = inp.new_empty(K, P, C)
    block_c = _block_c(C)
    rroi_align_fwd_kernel[(K, P, triton.cdiv(C, block_c))](
        inp, geometry, grid, out, C, H, W, pw, P, BLOCK_C=block_c
    )
    return out


def _backward(
    grad_out: Tensor,
    geometry: Tensor,
    grid: Tensor,
    output_size: tuple[int, int],
    shape: tuple[int, int, int, int],
) -> Tensor:
    """Gradient of the bins ``[K, PH * PW, C]`` -> gradient of the map ``[B, C, H, W]``, in
    channels-last memory."""
    B, C, H, W = shape
    ph, pw = output_size
    K, P = geometry.shape[0], ph * pw
    device = grad_out.device
    R = B * H * W
    if R * C == 0:
        return grad_out.new_zeros(shape)
    if R >= 2**31 - 1:
        raise ValueError(f'the feature map has {R} cells: more than an int32 key holds')
    ghm, gwm = (int(v) for v in grid.amax(dim=0).clamp(min=1))
    gm = ghm * gwm
    S = K * P * gm

    keys = torch.empty(S, dtype=torch.int32, device=device)
    ly = torch.empty(S, dtype=torch.float32, device=device)
    lx = torch.empty(S, dtype=torch.float32, device=device)
    rroi_align_bwd_sample_kernel[(K, P)](
        geometry, grid, keys, ly, lx, H, W, pw, P, gwm, gm, R,
        BLOCK_G=min(triton.next_power_of_2(gm), 64),
    )  # fmt: skip

    sorted_keys, perm = torch.sort(keys, stable=True)
    lo = torch.zeros(R + 1, dtype=torch.int32, device=device)
    hi = torch.zeros(R + 1, dtype=torch.int32, device=device)
    segment_bounds_kernel[(triton.cdiv(S, 1024),)](sorted_keys, lo, hi, S, BLOCK=1024)

    inv_count = 1.0 / (grid[:, 0] * grid[:, 1]).clamp(min=1).float()
    grad_inp = torch.empty(
        shape, dtype=grad_out.dtype, device=device, memory_format=torch.channels_last
    )
    block_c = _block_c(C)
    rroi_align_bwd_value_kernel[(R, triton.cdiv(C, block_c))](
        grad_inp, grad_out, perm.to(torch.int32), lo, hi, ly, lx, inv_count,
        C, H, W, P, gm,
        BLOCK_C=block_c,
    )  # fmt: skip
    return grad_inp


class _RotatedRoIAlignBins(Function):
    """Channels-last map ``[B, C, H, W]`` and box geometry -> bins ``[K, PH * PW, C]``."""

    @staticmethod
    def forward(
        ctx: FunctionCtx, inp: Tensor, geometry: Tensor, grid: Tensor, output_size: tuple[int, int]
    ) -> Tensor:
        ctx.save_for_backward(geometry, grid)
        ctx.output_size = output_size
        ctx.shape = tuple(inp.shape)
        return _forward(inp, geometry, grid, output_size)

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad_out: Tensor) -> tuple[Tensor | None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        geometry, grid = ctx.saved_tensors
        grad = _backward(grad_out.contiguous(), geometry, grid, ctx.output_size, ctx.shape)
        return grad, None, None, None


def rotated_roi_align_bins(
    input: Tensor,
    rois: Tensor,
    output_size: int | tuple[int, int],
    spatial_scale: float = 1.0,
    sampling_ratio: int = 0,
    aligned: bool = True,
    clockwise: bool = False,
    degrees: bool = False,
) -> Tensor:
    """Rotated RoI align with the bins first: ``[K, PH * PW, C]``.

    The same values as :func:`rotated_roi_align`, in the layout the kernels write (and a
    pooling over the bins reads), which saves the copy to ``[K, C, PH, PW]``.
    """
    if not triton_available(input.device):
        raise RuntimeError(
            'the Triton rotated RoI align needs triton and a CUDA tensor; '
            f'got a tensor on {input.device} (triton importable: {HAS_TRITON})'
        )
    if input.dim() != 4:
        raise ValueError(f'input must be [B, C, H, W], got {tuple(input.shape)}')
    if rois.dim() != 2 or rois.shape[1] != 6:
        raise ValueError(
            f'rois must be [K, 6] (batch index, cx, cy, w, h, angle), got {tuple(rois.shape)}'
        )
    size = _pair(output_size)
    K, C = rois.shape[0], input.shape[1]
    if K == 0 or C == 0:
        return input.new_zeros(K, size[0] * size[1], C, dtype=torch.float32) + input.sum() * 0
    with torch.no_grad():
        geometry, grid = roi_geometry(
            rois.detach(),
            size,
            float(spatial_scale),
            int(sampling_ratio),
            aligned,
            clockwise,
            degrees,
        )
    # The kernels read channels-last memory: a copy, unless the map already is.
    channels_last = input.float().contiguous(memory_format=torch.channels_last)
    return _RotatedRoIAlignBins.apply(channels_last, geometry, grid, size)


def rotated_roi_align(
    input: Tensor,
    rois: Tensor,
    output_size: int | tuple[int, int],
    spatial_scale: float = 1.0,
    sampling_ratio: int = 0,
    aligned: bool = True,
    clockwise: bool = False,
    degrees: bool = False,
) -> Tensor:
    """Rotated RoI align, ``[K, C, PH, PW]`` float32.

    Args:
        input: Feature map ``[B, C, H, W]`` on a CUDA device, read as float32. A map in
            ``torch.channels_last`` memory is read in place; any other is copied once.
        rois: ``[K, 6]`` ``(batch index, cx, cy, w, h, angle)`` in input-image units.
        output_size: Bins ``(height, width)`` or one int for both.
        spatial_scale: Feature-map cells per input-image unit (1 / stride).
        sampling_ratio: Bilinear samples a bin side; 0 = adaptive, ``ceil(box / bins)``.
        aligned: Shift by half a cell, so that cell ``i`` covers ``[i, i + 1)``, and do
            not force boxes to at least one cell (mmcv / detectron2 ``aligned``).
            False is the reference's behaviour.
        clockwise: The angle turns clockwise in image coordinates (y down), as mmrotate's
            ``RotatedBoxes`` keep it. False is the reference's behaviour.
        degrees: The angle is in degrees (the reference's unit) instead of radians.

    The gradient goes to ``input`` only, as in the reference and in mmcv.
    """
    size = _pair(output_size)
    bins = rotated_roi_align_bins(
        input, rois, size, spatial_scale, sampling_ratio, aligned, clockwise, degrees
    )
    return bins.transpose(1, 2).reshape(bins.shape[0], bins.shape[2], *size)


class RoIAlignRotatedTriton(nn.Module):
    """:func:`rotated_roi_align` as a layer, with ``mmcv.ops.RoIAlignRotated``'s arguments."""

    def __init__(
        self,
        output_size: int | tuple[int, int],
        spatial_scale: float,
        sampling_ratio: int = 0,
        aligned: bool = True,
        clockwise: bool = False,
        degrees: bool = False,
    ) -> None:
        super().__init__()
        self.output_size = _pair(output_size)
        self.spatial_scale = float(spatial_scale)
        self.sampling_ratio = int(sampling_ratio)
        self.aligned = aligned
        self.clockwise = clockwise
        self.degrees = degrees

    def forward(self, input: Tensor, rois: Tensor) -> Tensor:
        return rotated_roi_align(
            input,
            rois,
            self.output_size,
            self.spatial_scale,
            self.sampling_ratio,
            self.aligned,
            self.clockwise,
            self.degrees,
        )

    def extra_repr(self) -> str:
        return (
            f'output_size={self.output_size}, spatial_scale={self.spatial_scale}, '
            f'sampling_ratio={self.sampling_ratio}, aligned={self.aligned}, '
            f'clockwise={self.clockwise}, degrees={self.degrees}'
        )
