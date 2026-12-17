# Copyright (c) OpenMMLab. All rights reserved.
"""Box units and box similarities of RiO-DETRv2.

Ported from ``engine/rtv4/utils_obb.py`` of https://github.com/RicePasteM/RiO-DETRv2 .

Boxes are ``(cx, cy, w, h, angle)`` with the long side first. Lengths are fractions of ``unit``,
the longer side of the padded image, and the angle is a fraction of pi in [0, 1). The original
divides x by the width and y by the height, which is the same for square images but bends
rotated boxes in others.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from mmrotate.structures.bbox import RotatedBoxes

# Added to the variances of a box's Gaussian, as in the original.
VARIANCE_EPS = 1e-8


def wrap_unit(angle: Tensor) -> Tensor:
    """Wrap angles to [0, 1)."""
    wrapped = torch.fmod(angle, 1.0)
    return torch.where(wrapped < 0, wrapped + 1.0, wrapped)


def wrap_half(angle: Tensor) -> Tensor:
    """Wrap angle differences to [-0.5, 0.5), the short way round."""
    return wrap_unit(angle + 0.5) - 0.5


def normalise(boxes: Tensor, unit: float) -> Tensor:
    """``[N, 5]`` boxes in pixels and radians -> normalised long-edge boxes."""
    boxes = RotatedBoxes(boxes.float()).regularize_boxes('le90')
    return torch.cat([boxes[:, :4] / unit, wrap_unit(boxes[:, 4:] / math.pi)], dim=1)


def to_pixels(boxes: Tensor, unit: float) -> Tensor:
    """Normalised boxes -> pixels and radians."""
    return torch.cat([boxes[..., :4] * unit, boxes[..., 4:] * math.pi], dim=-1)


def rotate(points: Tensor, angle: Tensor) -> Tensor:
    """Rotate ``[..., 2]`` vectors by ``[...]`` radians (image axes, as in ``RotatedBoxes``)."""
    cos, sin = angle.cos(), angle.sin()
    x, y = points.unbind(-1)
    return torch.stack([x * cos - y * sin, x * sin + y * cos], dim=-1)


def kld_loss(pred: Tensor, target: Tensor) -> Tensor:
    """KLD between the boxes' Gaussians as a loss in [0, 1): ``1 - 1 / (1 + log(1 + KLD))``.

    The inputs broadcast, so ``kld_loss(a[:, None], b[None])`` gives all pairs. Works on the
    boxes' axes instead of 2x2 matrices: the same value with less work and no cancellation in
    the determinant of thin boxes.
    """
    pred, target = pred.float(), target.float()
    var_p = (pred[..., 2:4].clamp(min=VARIANCE_EPS) / 2).square() + VARIANCE_EPS
    var_t = (target[..., 2:4].clamp(min=VARIANCE_EPS) / 2).square() + VARIANCE_EPS
    # Centre distance along the predicted box's own axes.
    delta = rotate(pred[..., :2] - target[..., :2], -pred[..., 4] * math.pi)
    centre = (delta.square() / var_p).sum(-1)
    cos2 = torch.cos((pred[..., 4] - target[..., 4]) * math.pi).square()
    sin2 = 1 - cos2
    trace = (var_t[..., 0] * cos2 + var_t[..., 1] * sin2) / var_p[..., 0] + (
        var_t[..., 0] * sin2 + var_t[..., 1] * cos2
    ) / var_p[..., 1]
    log_det = var_p.log().sum(-1) - var_t.log().sum(-1)
    distance = (0.5 * (centre + trace + log_det) - 1).clamp(min=0)
    return 1 - 1 / (1 + torch.log1p(distance))


def box_quality(pred: Tensor, target: Tensor) -> Tensor:
    """Similarity in (0, 1] used as the class target and as the weight of the distributions."""
    return 1 - kld_loss(pred, target)


def corners(boxes: Tensor) -> Tensor:
    """``[N, 4, 2]`` corners of normalised boxes."""
    signs = boxes.new_tensor([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    return boxes[:, None, :2] + rotate(signs * boxes[:, None, 2:4], boxes[:, None, 4] * math.pi)


def hausdorff_distance(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """``[N, M]`` Hausdorff distance between the corner sets of ``N`` and ``M`` boxes."""
    c1, c2 = corners(boxes1.float()), corners(boxes2.float())
    n, m = len(c1), len(c2)
    dist = torch.cdist(c1.flatten(0, 1), c2.flatten(0, 1)).view(n, 4, m, 4)
    return torch.maximum(dist.amin(3).amax(1), dist.amin(1).amax(2))
