# Copyright (c) OpenMMLab. All rights reserved.
"""What a dense rotated head might predict at some stage of training, without a model.

Prediction-aware assigners (DSL, NWD-DSL-RKA, FastHungarian) choose positives
from the head's predicted boxes and class scores, so screening them needs
predictions. A checkpoint gives real ones (``--checkpoint``); without it, this
module fabricates plausible ones from the GTs, at a chosen training
``quality`` (0 = untrained, 1 = perfect):

- Every prior regresses towards its nearest GT, with distance measured in
  units of ``max(GT size, prior stride)``.
- The box error grows with that distance, with a level mismatch (a stride
  coarser than the object, or an object more than 16 strides wide), and
  shrinks with ``quality``. Priors more than 1.5 units from every GT predict a
  background box of 1.5 strides at their own position.
- The probability of the nearest GT's class is
  ``IoU(pred, GT) * (0.3 + 0.7 * quality) * exp(-distance^2)``. It follows box
  quality and peaks near the object centre; other classes stay near 0.

These are assumptions, not measurements: use the simulation to compare
assigners and hyperparameters on the same footing, not to predict mAP. The
README lists what they can and cannot tell.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from mmrotate.structures.bbox import rbbox_overlaps

FAR = 1.5  # beyond this many units a prior predicts background


def nearest_gt(priors: Tensor, gts: Tensor, chunk: int = 8192) -> tuple[Tensor, Tensor]:
    """Index of the nearest GT of every prior and the normalised distance to it."""
    size = (gts[:, 2] * gts[:, 3]).clamp(min=1.0).sqrt()
    near, dist = [], []
    for start in range(0, priors.size(0), chunk):
        p = priors[start : start + chunk]
        unit = torch.maximum(size[None], p[:, 2:3])  # max(GT size, stride)
        d = torch.cdist(p[:, :2], gts[:, :2]) / unit
        dn, idx = d.min(dim=1)
        near.append(idx)
        dist.append(dn)
    return torch.cat(near), torch.cat(dist)


def level_mismatch(stride: Tensor, size: Tensor) -> Tensor:
    """How badly a prior's level fits an object, in octaves (0 when it fits)."""
    coarse = torch.log2((stride / size).clamp(min=1.0))
    fine = torch.log2((size / (16 * stride)).clamp(min=1.0))
    return coarse + fine


def simulate(
    priors: Tensor,
    gts: Tensor,
    gt_labels: Tensor,
    num_classes: int,
    quality: float,
    seed: int = 0,
) -> tuple[Tensor, Tensor]:
    """Simulated decoded boxes and class logits.

    Args:
        priors (Tensor): ``(P, 4)`` point priors ``(x, y, stride_w, stride_h)``.
        gts (Tensor): ``(G, 5)`` rotated GT boxes ``(cx, cy, w, h, theta)``.
        gt_labels (Tensor): ``(G,)`` class indices.
        num_classes (int): Number of classes of the head.
        quality (float): 0 (untrained) to 1 (perfect).
        seed (int): Noise seed.

    Returns:
        tuple[Tensor, Tensor]: ``(P, 5)`` rotated boxes and ``(P, num_classes)``
        logits.
    """
    P = priors.size(0)
    logits = torch.full((P, num_classes), -4.6, device=priors.device)
    if gts.size(0) == 0:
        pred = torch.cat([priors[:, :2], priors[:, 2:4] * FAR, priors.new_zeros(P, 1)], 1)
        return pred, logits
    g = torch.Generator(device=priors.device).manual_seed(seed)
    near, dn = nearest_gt(priors, gts)
    gt = gts[near]
    size = (gt[:, 2] * gt[:, 3]).clamp(min=1.0).sqrt()
    mis = level_mismatch(priors[:, 2], size)
    err = (1.0 - quality) * (0.15 + 0.5 * dn + 0.25 * mis) + 0.03

    def noise(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=g, device=priors.device)

    ctr = gt[:, :2] + noise(P, 2) * (err * size)[:, None]
    wh = gt[:, 2:4] * torch.exp(noise(P, 2) * err[:, None])
    theta = gt[:, 4] + noise(P) * err * 0.3
    far = dn > FAR
    ctr[far] = priors[far, :2]
    wh[far] = priors[far, 2:4] * FAR
    theta[far] = 0.0
    pred = torch.cat([ctr, wh, theta[:, None]], 1)

    iou = rbbox_overlaps(pred, gt, is_aligned=True).clamp(0, 1)
    p = (iou * (0.3 + 0.7 * quality) * torch.exp(-(dn**2))).clamp(0.01, 0.95)
    p[far] = 0.01
    logits[torch.arange(P, device=priors.device), gt_labels[near]] = torch.log(p / (1 - p))
    return pred, logits


def describe(quality: float) -> str:
    """Short label of a quality level for reports."""
    if math.isclose(quality, 1.0):
        return 'perfect'
    return 'early' if quality < 0.5 else 'late'
