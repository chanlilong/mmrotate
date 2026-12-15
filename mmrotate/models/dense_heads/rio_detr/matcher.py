# Copyright (c) OpenMMLab. All rights reserved.
"""One-to-one matching of RiO-DETRv2: class, KLD and Hausdorff costs.

Ported from ``engine/rtv4/obb_matcher.py`` of https://github.com/RicePasteM/RiO-DETRv2. Costs
are computed per image, not between all images of a batch, and solved by this repository's
Triton / SciPy solver.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from mmrotate.models.task_modules.fast_hungarian.lsa import batch_lsa

from .geometry import hausdorff_distance, kld_loss


class Matches(NamedTuple):
    """Matched pairs of a batch, ``[M]`` each."""

    image: Tensor
    query: Tensor
    target: Tensor  # index into the objects of the whole batch

    @property
    def index(self) -> tuple[Tensor, Tensor]:
        """Index of the matched queries in ``[B, Q, ...]`` predictions."""
        return self.image, self.query

    @staticmethod
    def cat(parts: list[Matches]) -> Matches:
        """Concatenate matches."""
        return Matches(*(torch.cat(column) for column in zip(*parts, strict=True)))


class RiOMatcher:
    """One query per object, with the lowest total cost.

    Args:
        class_weight (float): Weight of the focal class cost. Defaults to 2.0.
        kld_weight (float): Weight of the KLD loss between the boxes. Defaults to 5.0.
        hausdorff_weight (float): Weight of the corner distance in normalised units.
            Defaults to 5.0.
        alpha (float): Focal alpha. Defaults to 0.25.
        gamma (float): Focal gamma. Defaults to 2.0.
    """

    def __init__(
        self,
        class_weight: float = 2.0,
        kld_weight: float = 5.0,
        hausdorff_weight: float = 5.0,
        alpha: float = 0.25,
        gamma: float = 2.0,
    ) -> None:
        self.class_weight = class_weight
        self.kld_weight = kld_weight
        self.hausdorff_weight = hausdorff_weight
        self.alpha = alpha
        self.gamma = gamma

    def cost(self, logits: Tensor, boxes: Tensor, gt_labels: Tensor, gt_boxes: Tensor) -> Tensor:
        """``[G, Q]`` costs for the ``[Q, num_classes]`` logits and ``[Q, 5]`` boxes."""
        x = logits.float()[:, gt_labels].t()
        p = x.sigmoid()
        positive = self.alpha * (1 - p).pow(self.gamma) * F.softplus(-x)
        negative = (1 - self.alpha) * p.pow(self.gamma) * F.softplus(x)
        return (
            self.class_weight * (positive - negative)
            + self.kld_weight * kld_loss(boxes[None], gt_boxes[:, None])
            + self.hausdorff_weight * hausdorff_distance(gt_boxes, boxes)
        )

    @torch.no_grad()
    def __call__(
        self,
        outputs: list[tuple[Tensor, Tensor]],
        gt_labels: list[Tensor],
        gt_boxes: list[Tensor],
    ) -> list[Matches]:
        """Match every ``(logits, boxes)`` output (``[B, Q, ...]``) on its own."""
        matches: list[list[Matches]] = [[] for _ in outputs]
        offset = 0
        for b, (labels, targets) in enumerate(zip(gt_labels, gt_boxes, strict=True)):
            if len(labels):
                cost = torch.stack(
                    [self.cost(logits[b], boxes[b], labels, targets) for logits, boxes in outputs]
                )
                if not cost.isfinite().all():
                    raise FloatingPointError('matching cost is not finite: the model diverged')
                queries = batch_lsa(cost)
            else:
                queries = labels.new_zeros((len(outputs), 0))
            for out, column in zip(matches, queries, strict=True):
                gt = (column >= 0).nonzero().squeeze(1)
                out.append(Matches(torch.full_like(gt, b), column[gt], gt + offset))
            offset += len(labels)
        return [Matches.cat(parts) for parts in matches]


def union_matches(matches: list[Matches], num_queries: int, num_targets: int) -> Matches:
    """All pairs of several outputs; a query keeps the object it was matched to most often.

    An object can so have several queries. Ties go to the object with the lower index.
    """
    image, query, target = Matches.cat(matches)
    if image.numel() == 0:
        return Matches(image, query, target)
    place = image * num_queries + query
    pairs, counts = torch.unique(place * num_targets + target, return_counts=True)
    place, target = pairs // num_targets, pairs % num_targets
    # By query, then most frequent first (stable: lower target first).
    order = torch.argsort(place * (len(matches) + 1) - counts, stable=True)
    place, target = place[order], target[order]
    first = torch.ones_like(place, dtype=torch.bool)
    first[1:] = place[1:] != place[:-1]
    place, target = place[first], target[first]
    return Matches(place // num_queries, place % num_queries, target)
