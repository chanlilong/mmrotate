# Copyright (c) OpenMMLab. All rights reserved.
"""Rotated boxes for the contrastive RoIs: conversion, jitter and class-balanced sampling.

A box is ``(cx, cy, w, h, angle)`` in image px, the angle in radians and clockwise in image
coordinates (y down), as :class:`mmrotate.structures.bbox.RotatedBoxes` keeps it.
"""

from __future__ import annotations

import math

import torch
from mmcv.ops import box_iou_rotated
from torch import Tensor


def as_rboxes(bboxes: object) -> Tensor:
    """Ground-truth boxes of any mmdet box type (or a raw tensor) -> ``[N, 5]`` rboxes."""
    if hasattr(bboxes, 'convert_to'):
        return bboxes.convert_to('rbox').tensor  # type: ignore[union-attr]
    if not isinstance(bboxes, Tensor):
        raise TypeError(f'cannot read boxes of type {type(bboxes).__name__}')
    if bboxes.shape[-1] == 5:
        return bboxes
    if bboxes.shape[-1] == 4:  # x1, y1, x2, y2
        ctr = (bboxes[:, :2] + bboxes[:, 2:]) / 2
        wh = bboxes[:, 2:] - bboxes[:, :2]
        return torch.cat([ctr, wh, bboxes.new_zeros(len(bboxes), 1)], dim=1)
    raise ValueError(f'boxes need 4 or 5 columns, got {bboxes.shape[-1]}')


def jitter_rboxes(
    boxes: Tensor,
    scale: float = 0.2,
    shift: float = 0.15,
    angle_deg: float = 15.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """A loosely drawn copy of each box.

    Width and height are scaled by independent factors in ``[1 - scale, 1 + scale]``, the
    centre moves along the box's own axes by up to ``shift`` of its width / height, and
    the angle turns by up to ``angle_deg``.
    """
    n = boxes.shape[0]

    def uniform(cols: int) -> Tensor:
        r = torch.rand(n, cols, generator=generator, device=boxes.device, dtype=boxes.dtype)
        return r * 2 - 1

    cx, cy, w, h, a = boxes.unbind(dim=1)
    d = uniform(2) * shift
    dx, dy = d[:, 0] * w, d[:, 1] * h
    cos, sin = torch.cos(a), torch.sin(a)
    s = 1 + uniform(2) * scale
    return torch.stack(
        [
            cx + dx * cos - dy * sin,
            cy + dx * sin + dy * cos,
            w * s[:, 0],
            h * s[:, 1],
            a + uniform(1)[:, 0] * math.radians(angle_deg),
        ],
        dim=1,
    )


def rotated_iou(a: Tensor, b: Tensor) -> Tensor:
    """Rotated IoU of ``a[i]`` with ``b[i]``, ``[N]``."""
    if a.shape[0] == 0:
        return a.new_zeros(0)
    return box_iou_rotated(a.float(), b.float(), aligned=True, clockwise=True).clamp(0, 1)


def jitter_with_iou(
    boxes: Tensor,
    min_iou: float = 0.7,
    tries: int = 8,
    generator: torch.Generator | None = None,
    **jitter: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """``(jittered boxes, their IoU with the original, kept)``.

    A jitter under ``min_iou`` is drawn again up to ``tries`` times (a thin box loses a
    lot of IoU to a small turn, so one draw often fails); a box that still has none is
    not kept. FSCE keeps proposals of at least 0.7 IoU as positives.
    """
    out = boxes.clone()
    iou = boxes.new_zeros(boxes.shape[0])
    todo = torch.ones(boxes.shape[0], dtype=torch.bool, device=boxes.device)
    for _ in range(max(1, tries)):
        if not todo.any():
            break
        cand = jitter_rboxes(boxes[todo], generator=generator, **jitter)
        cand_iou = rotated_iou(boxes[todo], cand)
        idx = todo.nonzero(as_tuple=True)[0]
        good = cand_iou >= min_iou
        out[idx[good]] = cand[good]
        iou[idx[good]] = cand_iou[good].to(iou.dtype)
        todo[idx[good]] = False
    return out, iou, ~todo


def sample_balanced(
    labels: Tensor,
    max_per_image: int,
    max_per_class: int,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Indices of at most ``max_per_class`` boxes a class and ``max_per_image`` in all.

    Random within a class, so one crowded class (a car park) cannot fill the batch.
    """
    n = labels.shape[0]
    if n == 0:
        return labels.new_zeros(0, dtype=torch.long)
    perm = torch.randperm(n, generator=generator, device=labels.device)
    shuffled = labels[perm]
    # Rank of each box within its class, in the shuffled order.
    order = torch.argsort(shuffled, stable=True)
    sorted_labels = shuffled[order]
    first = torch.ones(n, dtype=torch.bool, device=labels.device)
    first[1:] = sorted_labels[1:] != sorted_labels[:-1]
    start = torch.cummax(torch.where(first, torch.arange(n, device=labels.device), 0), dim=0)[0]
    rank = torch.empty(n, dtype=torch.long, device=labels.device)
    rank[order] = torch.arange(n, device=labels.device) - start
    keep = perm[rank < max_per_class]
    return keep[:max_per_image]


def max_iou_with(boxes: Tensor, gt: Tensor) -> Tensor:
    """Largest rotated IoU of each of ``boxes`` with any of ``gt``, ``[N]`` (0 if no gt)."""
    if boxes.shape[0] == 0 or gt.shape[0] == 0:
        return boxes.new_zeros(boxes.shape[0])
    iou = box_iou_rotated(boxes.float(), gt.float(), aligned=False, clockwise=True)
    return iou.clamp(0, 1).max(dim=1).values.to(boxes.dtype)


def sample_background(
    gt: Tensor,
    image_hw: tuple[int, int],
    num: int,
    max_iou: float = 0.3,
    hard_fraction: float = 0.5,
    hard_shift: tuple[float, float] = (0.75, 1.5),
    tries: int = 4,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Up to ``num`` boxes that hold no object: rotated IoU under ``max_iou`` with all ``gt``.

    Two kinds, drawn in the given proportion:

    * near misses (a share of about ``hard_fraction``): an object's box moved by ``hard_shift`` times its
      size (sqrt of the area) in a random direction, resized by up to 1.33x and turned by
      up to 30 deg. They teach the features where an object is, not only what it is.
    * anywhere: the size and shape of a random object of the image, at a random place and
      angle.

    The centre stays inside the image. Candidates that overlap an object too much are
    drawn again, up to ``tries`` rounds; fewer than ``num`` boxes may come back.
    """
    if num <= 0 or gt.shape[0] == 0:
        return gt.new_zeros(0, 5)
    h, w = image_hw
    dev, dt = gt.device, gt.dtype

    def rand(*shape: int) -> Tensor:
        return torch.rand(*shape, generator=generator, device=dev, dtype=dt)

    def pick(k: int) -> Tensor:
        idx = torch.randint(gt.shape[0], (k,), generator=generator, device=dev)
        return gt[idx]

    out: list[Tensor] = []
    got = 0
    for _ in range(max(1, tries)):
        if got >= num:
            break
        k = 2 * (num - got)
        src = pick(k)
        size = torch.sqrt(src[:, 2] * src[:, 3])
        hard = rand(k) < hard_fraction
        # near misses
        lo, hi = hard_shift
        dist = (lo + rand(k) * (hi - lo)) * size
        theta = rand(k) * 2 * math.pi
        scale = torch.exp((rand(k, 2) * 2 - 1) * math.log(1.33))
        near = torch.stack(
            [
                src[:, 0] + dist * torch.cos(theta),
                src[:, 1] + dist * torch.sin(theta),
                src[:, 2] * scale[:, 0],
                src[:, 3] * scale[:, 1],
                src[:, 4] + (rand(k) * 2 - 1) * math.radians(30.0),
            ],
            dim=1,
        )
        # anywhere
        anywhere = torch.stack(
            [
                rand(k) * w,
                rand(k) * h,
                src[:, 2],
                src[:, 3],
                (rand(k) * 2 - 1) * math.pi / 2,
            ],
            dim=1,
        )
        cand = torch.where(hard[:, None], near, anywhere)
        inside = (cand[:, 0] >= 0) & (cand[:, 0] < w) & (cand[:, 1] >= 0) & (cand[:, 1] < h)
        cand = cand[inside]
        cand = cand[max_iou_with(cand, gt) < max_iou][: num - got]
        out.append(cand)
        got += cand.shape[0]
    return torch.cat(out) if out else gt.new_zeros(0, 5)
