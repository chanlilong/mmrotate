# Copyright (c) OpenMMLab. All rights reserved.
"""Contrastive denoising queries for rotated boxes.

Ported from ``engine/rtv4/denoising_obb.py`` of https://github.com/RicePasteM/RiO-DETRv2.
"""

from __future__ import annotations

import dataclasses

import torch
from torch import Tensor

from .matcher import Matches


@dataclasses.dataclass
class DenoisingQueries:
    """Noisy copies of the objects that the decoder has to repair."""

    labels: Tensor  # [B, N], num_classes for padding
    boxes: Tensor  # [B, N, 5], normalised
    attn_mask: Tensor  # [N + Q, N + Q], True where attention is blocked
    matches: Matches  # the repairable copies and their objects


@torch.no_grad()
def denoising_queries(
    labels: list[Tensor],
    boxes: list[Tensor],
    num_classes: int,
    num_queries: int,
    num_denoising: int = 100,
    label_noise: float = 0.5,
    box_noise: float = 1.0,
) -> DenoisingQueries | None:
    """Make the denoising queries of a batch; None if it has no objects.

    Every group holds one lightly moved (positive) and one further moved (negative) copy of
    each object. About ``num_denoising`` positives are made per image; of images with more
    objects, a random subset is used. The angle gets no noise.

    Args:
        labels: Labels per image.
        boxes: Normalised boxes per image.
        num_classes: Object classes.
        num_queries: Matching queries that follow the denoising ones.
        num_denoising: Positive queries per image.
        label_noise: Half of this is the chance of a random label.
        box_noise: Positives move by up to this times half the box, negatives by up to twice.
    """
    device = labels[0].device
    chosen = [torch.randperm(len(g), device=device)[:num_denoising] for g in labels]
    slots = max(len(c) for c in chosen)
    if slots == 0:
        return None
    groups = max(1, num_denoising // slots)
    batch = len(labels)

    dn_labels = torch.full((batch, slots), num_classes, device=device)
    dn_boxes = torch.zeros(batch, slots, 5, device=device)
    for b, index in enumerate(chosen):
        dn_labels[b, : len(index)] = labels[b][index]
        dn_boxes[b, : len(index)] = boxes[b][index]
    dn_labels = dn_labels.repeat(1, 2 * groups)
    dn_boxes = dn_boxes.repeat(1, 2 * groups, 1)
    real = dn_labels < num_classes
    negative = (torch.arange(2 * groups, device=device) % 2 == 1).repeat_interleave(slots)

    swap = (torch.rand_like(dn_boxes[..., 0]) < label_noise / 2) & real
    dn_labels = torch.where(swap, torch.randint_like(dn_labels, num_classes), dn_labels)
    reach = torch.rand(batch, 2 * groups * slots, 4, device=device) + negative[None, :, None]
    sign = torch.randint_like(reach, 2) * 2 - 1
    moved = dn_boxes[..., :4] + sign * reach * dn_boxes[..., 2:4].repeat(1, 1, 2) * box_noise / 2
    dn_boxes = torch.cat([moved.clamp(1e-6, 1 - 1e-6), dn_boxes[..., 4:]], dim=-1)

    # Groups do not see each other, and the matching queries see none of them.
    size = 2 * groups * slots
    group = torch.arange(size, device=device) // (2 * slots)
    attn_mask = torch.zeros(size + num_queries, size + num_queries, dtype=torch.bool, device=device)
    attn_mask[:size, :size] = group[:, None] != group[None]
    attn_mask[size:, :size] = True

    offsets = torch.tensor([0, *map(len, labels)], device=device).cumsum(0)
    first = torch.arange(groups, device=device)[:, None] * 2 * slots
    matches = Matches.cat(
        [
            Matches(
                torch.full((groups * len(index),), b, device=device),
                (first + torch.arange(len(index), device=device)).flatten(),
                (index + offsets[b]).repeat(groups),
            )
            for b, index in enumerate(chosen)
        ]
    )
    return DenoisingQueries(dn_labels, dn_boxes, attn_mask, matches)
