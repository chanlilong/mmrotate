# Copyright (c) OpenMMLab. All rights reserved.
"""Side and angle distributions of RiO-DETRv2.

Ported from ``engine/rtv4/dfine_utils.py`` of https://github.com/RicePasteM/RiO-DETRv2, which
extends D-FINE (Apache-2.0).

A box side is a distribution over distances from a reference centre, measured along the box's
own axes. An angle is a distribution over corrections of the previous angle. Box units are
those of ``geometry.py``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from .geometry import rotate, wrap_half, wrap_unit


def side_bin_values(num_intervals: int, upper: float, scale: float) -> Tensor:
    """Distances of the ``num_intervals + 1`` side bins: fine near 0, coarse far away.

    The outermost bins are at ``+-2 * upper * scale``, the next ones at ``+-upper * scale``.
    """
    bound = upper * scale
    step = (bound + 1) ** (2 / (num_intervals - 2))
    right = [step**i - 1 for i in range(1, num_intervals // 2)]
    return torch.tensor(
        [-2 * bound, *[-v for v in reversed(right)], 0.0, *right, 2 * bound],
        dtype=torch.float32,
    )


def decode_sides(logits: Tensor, bins: Tensor) -> Tensor:
    """``[..., 4 * bins]`` logits -> ``[..., 4]`` expected distances (left, top, right, bottom)."""
    prob = logits.unflatten(-1, (4, -1)).softmax(-1)
    return prob @ bins.to(prob.dtype)


def sides_to_box(reference: Tensor, sides: Tensor, angle: Tensor, scale: float) -> Tensor:
    """Box from side distances around ``reference``, along the axes given by ``angle``.

    A distance of 0 is the reference's own side; ``scale`` moves it by one box size.
    """
    size = reference[..., 2:4]
    near = (0.5 + sides[..., :2] / scale) * size  # left, top
    far = (0.5 + sides[..., 2:] / scale) * size  # right, bottom
    centre = reference[..., :2] + rotate((far - near) / 2, angle[..., 0] * math.pi)
    return torch.cat([centre, near + far, angle], dim=-1)


def side_targets(
    reference: Tensor, target: Tensor, bins: Tensor, scale: float
) -> tuple[Tensor, Tensor]:
    """Left bin and weight of the right bin, ``[N, 4]`` each, for the sides of ``target``."""
    local = rotate(target[:, :2] - reference[:, :2], -target[:, 4] * math.pi)
    half = target[:, 2:4] / 2
    size = reference[:, 2:4].clamp(min=1e-16)
    sides = torch.cat([half - local, half + local], dim=1) / size.repeat(1, 2) - 0.5
    return interpolate(sides * scale, bins)


def interpolate(values: Tensor, bins: Tensor) -> tuple[Tensor, Tensor]:
    """Left neighbour of every value among sorted ``bins`` and the weight of the right one."""
    left = (torch.searchsorted(bins, values.contiguous(), right=True) - 1).clamp(0, len(bins) - 2)
    weight = (values - bins[left]) / (bins[left + 1] - bins[left])
    return left, weight.clamp(0, 1)


def angle_range(layer: int, contraction: float) -> float:
    """Largest correction of a layer as a fraction of pi: 0.5, then smaller by ``contraction``."""
    return 0.5 / contraction**layer


def decode_angle_delta(logits: Tensor, layer: int, contraction: float) -> Tensor:
    """``[..., bins]`` logits -> ``[..., 1]`` angle correction.

    The first layer covers every direction, so its bins lie on a circle (0 and pi are the same
    angle) and the mean is a circular one. Later layers cover a smaller range, linearly.
    """
    prob = logits.softmax(-1)
    n = logits.size(-1)
    if layer == 0:
        phase = torch.arange(n, device=logits.device, dtype=prob.dtype) * (2 * math.pi / n)
        mean = torch.atan2((prob * phase.sin()).sum(-1), (prob * phase.cos()).sum(-1))
        return mean[..., None] / (2 * math.pi)
    limit = angle_range(layer, contraction)
    values = torch.linspace(-limit, limit, n, device=logits.device, dtype=prob.dtype)
    return (prob * values).sum(-1, keepdim=True)


def angle_targets(
    reference: Tensor, target: Tensor, num_bins: int, layer: int, contraction: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Left bin, right bin and weight of the right bin, ``[N]`` each, for an angle correction."""
    delta = wrap_half(target - reference)
    if layer == 0:
        position = wrap_unit(delta) * num_bins
        left = position.floor()
        weight = position - left
        left = left.long() % num_bins
        return left, (left + 1) % num_bins, weight
    limit = angle_range(layer, contraction)
    position = (delta.clamp(-limit, limit) + limit) * ((num_bins - 1) / (2 * limit))
    left = position.floor().clamp(0, num_bins - 2)
    return left.long(), left.long() + 1, position - left


def two_bin_cross_entropy(
    logits: Tensor, left: Tensor, right: Tensor, right_weight: Tensor
) -> Tensor:
    """Cross-entropy against a target split over two bins, ``[N]``."""
    log_prob = F.log_softmax(logits, dim=-1)
    at_left = log_prob.gather(-1, left[..., None])[..., 0]
    at_right = log_prob.gather(-1, right[..., None])[..., 0]
    return -(at_left * (1 - right_weight) + at_right * right_weight)
