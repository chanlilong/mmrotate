# Copyright (c) OpenMMLab. All rights reserved.
"""Rotated RoI align over a feature pyramid (Eq. 8 of Dynamic DETR, for rotated boxes).

Uses the Triton kernels of ``mmrotate/models/layers/rroi_align_triton``. They write the bins as
``[K, bins, C]``, which is the layout the dynamic convolution multiplies. On CPU it falls back
to ``mmcv.ops.roi_align_rotated``, with the same result.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from mmrotate.models.layers.rroi_align_triton import rotated_roi_align_bins, triton_available

BACKENDS = ('auto', 'triton', 'mmcv')


class MultiLevelRotatedRoIPool(nn.Module):
    """Pool every rotated box from the pyramid level that fits its size.

    Args:
        strides (Sequence[int]): Stride of every level, fine to coarse.
        roi_size (int): Bins per side. Defaults to 7.
        sampling_ratio (int): Bilinear samples per bin side. Defaults to 2.
        finest_scale (int): Boxes with ``sqrt(w * h) < 2 * finest_scale`` use the first level,
            and each doubling moves one level up (FPN's rule). Defaults to 56.
        backend (str): ``'triton'`` (CUDA), ``'mmcv'`` or ``'auto'`` (Triton where it runs).
    """

    def __init__(
        self,
        strides: Sequence[int],
        roi_size: int = 7,
        sampling_ratio: int = 2,
        finest_scale: int = 56,
        backend: str = 'auto',
    ) -> None:
        super().__init__()
        if backend not in BACKENDS:
            raise ValueError(f'backend must be one of {BACKENDS}, got {backend!r}')
        self.strides = tuple(strides)
        self.roi_size = roi_size
        self.sampling_ratio = sampling_ratio
        self.finest_scale = finest_scale
        self.backend = backend

    def levels(self, boxes: Tensor) -> Tensor:
        """Pyramid level of every ``(cx, cy, w, h, angle)`` box."""
        scale = (boxes[..., 2] * boxes[..., 3]).clamp(min=1e-6).sqrt()
        level = torch.log2(scale / self.finest_scale + 1e-6).floor()
        return level.clamp(min=0, max=len(self.strides) - 1).long()

    def _align(self, feature: Tensor, rois: Tensor, stride: int) -> Tensor:
        size = (self.roi_size, self.roi_size)
        if self.backend == 'triton' or (
            self.backend == 'auto' and triton_available(feature.device)
        ):
            return rotated_roi_align_bins(
                feature, rois, size, 1 / stride, self.sampling_ratio, aligned=True, clockwise=True
            )
        from mmcv.ops.roi_align_rotated import roi_align_rotated

        # mmcv reads raw memory as [B, C, H, W], so the map must not be channels-last.
        out = roi_align_rotated(
            feature.float().contiguous(), rois, size, 1 / stride, self.sampling_ratio, True, True
        )
        return out.flatten(2).transpose(1, 2)

    def forward(self, features: Sequence[Tensor], boxes: Tensor) -> Tensor:
        """Pool boxes in input-image pixels.

        Args:
            features: ``[B, C, H_i, W_i]`` per level.
            boxes: ``[B, Q, 5]`` ``(cx, cy, w, h, angle)`` in radians. No gradient flows to them.

        Returns:
            Tensor: ``[B * Q, roi_size ** 2, C]`` float32; rows of the box first.
        """
        B, Q = boxes.shape[:2]
        boxes = boxes.detach().float()
        batch = torch.arange(B, device=boxes.device, dtype=boxes.dtype).repeat_interleave(Q)
        rois = torch.cat([batch[:, None], boxes.reshape(-1, 5)], dim=1)
        levels = self.levels(boxes).flatten()
        order, pooled = [], []
        for i, (feature, stride) in enumerate(zip(features, self.strides, strict=True)):
            inds = (levels == i).nonzero().squeeze(1)
            if inds.numel():
                order.append(inds)
                pooled.append(self._align(feature, rois[inds], stride))
        if len(pooled) == 1:
            return pooled[0]
        return torch.cat(pooled)[torch.cat(order).argsort()]
