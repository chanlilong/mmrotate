# Copyright (c) OpenMMLab. All rights reserved.
"""Rotated RoI align over a grid of unit cells, pooled the way qgis_annotations pools it.

qgis_annotations never sends a box to the similarity service: it asks for the cell grid
(``POST /embed``) and reads every box off it with a rotated RoI align (7 x 7 bins, 2 x 2
samples a bin, ``aligned`` and clockwise) followed by a pooling and an L2 normalisation
(``shared/annot_geom/roialign.py::pool``). Training pools in exactly that way, so the
vector that is trained is the vector that is indexed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mmrotate.models.layers.rroi_align_triton import rotated_roi_align_bins, triton_available

POOLINGS = ('gem', 'mean', 'max')
BACKENDS = ('auto', 'triton', 'mmcv')
#: A bin counts when at least this share of its samples fell on the grid (qgis MIN_BIN_FRAC).
MIN_BIN_FRAC = 0.25


def grid_cells(dense: Tensor, stride_ratio: int = 1) -> Tensor:
    """The dense embedding ``[B, D, h, w]`` as the unit cells a service sends at a stride.

    Mirrors ``api/features.py``: each cell unit length, area-pooled to the coarser grid
    when ``stride_ratio`` > 1 (``ceil`` sizes, as the API has them), unit length again.
    """
    x = F.normalize(dense.float(), dim=1)
    if stride_ratio > 1:
        h, w = x.shape[-2:]
        x = F.adaptive_avg_pool2d(x, (-(-h // stride_ratio), -(-w // stride_ratio)))
        x = F.normalize(x, dim=1)
    return x


class RotatedRoIGeM(nn.Module):
    """Rotated RoI align, then generalised-mean pooling over the bins, then L2.

    Args:
        roi_size: Bins a side.
        sampling_ratio: Bilinear samples a bin side.
        pooling: ``gem``, ``mean`` or ``max``.
        p: GeM exponent (1 is the mean, large leans towards the max).
        learn_p: Train ``p`` (one scalar, kept at 1 or more).
        eps: GeM clamps the cells at this value: it assumes non-negative features.
        backend: ``triton`` (``mmrotate/models/layers/rroi_align_triton``: no compiled
            op, deterministic gradient, CUDA only), ``mmcv`` (``mmcv.ops``, also on CPU)
            or ``auto``: Triton where it can run, else mmcv. Both give the same bins.
    """

    def __init__(
        self,
        roi_size: int = 7,
        sampling_ratio: int = 2,
        pooling: str = 'gem',
        p: float = 3.0,
        learn_p: bool = True,
        eps: float = 1e-6,
        backend: str = 'auto',
    ) -> None:
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f'pooling must be one of {POOLINGS}, got {pooling!r}')
        if backend not in BACKENDS:
            raise ValueError(f'backend must be one of {BACKENDS}, got {backend!r}')
        self.backend = backend
        self.roi_size = int(roi_size)
        self.sampling_ratio = int(sampling_ratio)
        self.pooling = pooling
        self.eps = eps
        self.p = nn.Parameter(torch.tensor(float(p)), requires_grad=learn_p and pooling == 'gem')

    @property
    def exponent(self) -> Tensor:
        return self.p.clamp(min=1.0)

    def _bins(self, cells: Tensor, rois: Tensor, stride: float) -> Tensor:
        """Rotated RoI align of ``[B, C, h, w]`` -> ``[K, R * R, C]``."""
        size = (self.roi_size, self.roi_size)
        if self.backend == 'triton' or (self.backend == 'auto' and triton_available(cells.device)):
            return rotated_roi_align_bins(
                cells, rois, size, 1.0 / stride, self.sampling_ratio, aligned=True, clockwise=True
            )
        from mmcv.ops.roi_align_rotated import roi_align_rotated

        # mmcv's op reads the raw memory as [B, C, h, w]. A channels-last map (what a timm
        # ConvNeXt hands down the whole model) or a permuted grid is silently read in the
        # wrong order, so it is made contiguous first.
        out = roi_align_rotated(
            cells.contiguous(), rois.contiguous(), size, 1.0 / stride, self.sampling_ratio,
            True, True,
        )  # fmt: skip
        return out.reshape(rois.shape[0], cells.shape[1], -1).transpose(1, 2)

    def align(self, cells: Tensor, rois: Tensor, stride: float) -> tuple[Tensor, Tensor]:
        """``(bins [K, R*R, D], share of each bin's samples on the grid [K, R*R])``."""
        cells, rois = cells.float(), rois.float()
        ones = cells.new_ones(cells.shape[0], 1, *cells.shape[-2:])
        return self._bins(cells, rois, stride), self._bins(ones, rois, stride)[..., 0]

    def pool(self, bins: Tensor, frac: Tensor) -> Tensor:
        """Bins and their on-grid shares -> ``[K, D]`` unit vectors."""
        use = frac >= MIN_BIN_FRAC
        weight = torch.where(use, frac, torch.zeros_like(frac))
        # The grid is zero off its cells, so dividing by the share undoes the dilution.
        vals = bins / torch.where(use, frac, torch.ones_like(frac))[..., None]
        total = weight.sum(dim=1, keepdim=True)
        safe = total.clamp_min(1e-12)
        if self.pooling == 'mean':
            v = (vals * weight[..., None]).sum(dim=1) / safe
        elif self.pooling == 'max':
            v = vals.masked_fill(~use[..., None], float('-inf')).amax(dim=1)
            v = torch.where(torch.isfinite(v), v, torch.zeros_like(v))
        else:
            p = self.exponent
            v = (vals.clamp_min(self.eps) ** p * weight[..., None]).sum(dim=1) / safe
            # The floor only guards the root where eps ** p underflows (large p).
            v = v.clamp_min(1e-30) ** (1.0 / p)
        v = torch.where(total > 0, v, torch.zeros_like(v))
        return F.normalize(v, dim=1)

    def forward(self, cells: Tensor, rois: Tensor, stride: float) -> Tensor:
        """Unit vectors ``[K, D]`` of the boxes.

        Args:
            cells: ``[B, D, h, w]`` unit cells at ``stride`` image px a cell.
            rois: ``[K, 6]`` ``(batch index, cx, cy, w, h, angle)`` in image px.
            stride: Image px per cell.
        """
        if rois.shape[0] == 0:
            return cells.new_zeros(0, cells.shape[1], dtype=torch.float32)
        return self.pool(*self.align(cells, rois, stride))
