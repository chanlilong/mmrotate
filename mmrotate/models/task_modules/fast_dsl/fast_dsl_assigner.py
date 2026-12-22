# Copyright (c) OpenMMLab. All rights reserved.
"""The DSL assignment of ``chunked_dsl`` without a host sync per indexing step.

Indexing with a boolean mask makes Python wait until the GPU has counted the
mask, about ten times per image in ``ChunkedDynamicSoftLabelAssigner.assign``.
The GPU has nothing to do while Python then prepares the next operation. Here
an image needs two round trips: the candidate indices, and the check for ties.

The classification cost is computed without its ``(priors, GTs, classes)``
tensors. The soft label of a pair is zero for every class but the GT's, so the
other classes contribute a sum that does not depend on the GT:

    cost(p, g) = sum_c neg(p, c) - neg(p, label_g) + pos(p, label_g, iou(p, g))

This changes the order of a sum, so costs agree up to rounding.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from mmdet.models.task_modules.assigners import AssignResult
from mmdet.models.task_modules.assigners.dynamic_soft_label_assigner import (
    EPS,
    INF,
    center_of_mass,
)
from mmdet.structures.bbox import BaseBoxes
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.registry import TASK_UTILS

from ..chunked_dsl import ChunkedDynamicSoftLabelAssigner, gt_slices
from ..nwd_rka import RankingDynamicSoftLabelAssigner

try:
    from ..nwd_rka.nwd_rka_triton import triton_inside_any_gt
except ImportError:  # pragma: no cover
    triton_inside_any_gt = None

# Bytes of temporaries per (prior, GT) pair of the rotated / NWD overlaps and the cost.
_BYTES_PER_PAIR = 64


def class_cost(scores: Tensor, gt_labels: Tensor, ious: Tensor) -> Tensor:
    """``(num_priors, num_gt)`` quality focal cost, as in mmdet's DSL.

    Args:
        scores: ``(num_priors, num_classes)`` logits.
        gt_labels: ``(num_gt,)``.
        ious: ``(num_priors, num_gt)`` soft labels of the GT's class.
    """
    # The same calls on the same dtypes as mmdet: bf16 logits round the same way.
    bce = F.binary_cross_entropy_with_logits
    probs = scores.sigmoid()
    zeros = torch.zeros_like(scores, dtype=ious.dtype)
    negative = bce(scores, zeros, reduction='none') * (zeros - probs).abs().pow(2.0)
    labels = gt_labels.long()
    positive = bce(scores[:, labels], ious, reduction='none')
    positive = positive * (ious - probs[:, labels]).abs().pow(2.0)
    return negative.sum(1, keepdim=True) - negative[:, labels] + positive


class _FastAssignMixin:
    """``assign`` of :class:`ChunkedDynamicSoftLabelAssigner` with two syncs per image."""

    def _cost_and_ious(
        self,
        priors: Tensor,
        boxes: Tensor,
        scores: Tensor,
        gt_bboxes: BaseBoxes | Tensor,
        gt_labels: Tensor,
        gt_center: Tensor,
    ) -> tuple[Tensor, Tensor]:
        slices = gt_slices(len(gt_labels), len(boxes), _BYTES_PER_PAIR, self.chunk_budget_mb)
        ious = [self.iou_calculator(boxes, gt_bboxes[sl]) for sl in slices]
        ious = ious[0] if len(ious) == 1 else torch.cat(ious, dim=1)
        with torch.no_grad():
            overlap = ious.detach()
            offset = priors[:, None, :2] - gt_center[None]
            distance = offset.pow(2).sum(-1).sqrt() / priors[:, None, 2]
            cost = class_cost(scores, gt_labels, overlap)
            cost = cost - torch.log(overlap + EPS) * self.iou_weight
            cost = cost + torch.pow(10, distance - self.soft_center_radius)
        return cost, ious

    def _match(self, cost: Tensor, ious: Tensor, num_priors: int) -> tuple[Tensor, Tensor]:
        """GT of every candidate and whether it is a positive (mmdet's dynamic-k matching)."""
        num_valid, num_gt = cost.shape
        ks = self.dynamic_ks(ious.detach(), num_priors).long()
        # A sum of ``topk`` overlaps is at most ``topk``, so k needs no round trip.
        rows = min(max(self.topk, self.min_dynamic_k) + 1, num_valid)
        values, order = torch.topk(cost, rows, dim=0, largest=False)
        columns = torch.arange(num_gt, device=cost.device)
        cut = ks.clamp(max=rows - 1)
        tie = (values[cut - 1, columns] == values[cut, columns]) & (ks < num_valid)
        overflow = ks > rows  # only a subclass with another ``dynamic_ks``
        redo = tie | overflow
        take = torch.arange(rows, device=cost.device)[:, None] < ks[None]
        take &= ~redo[None]
        matching = torch.zeros_like(cost, dtype=torch.bool).scatter_(0, order, take)
        for g in redo.nonzero().flatten().tolist():
            index = torch.topk(cost[:, g], k=int(ks[g]), largest=False).indices
            matching[index, g] = True
        # A prior of several GTs goes to the GT with the lowest cost.
        several = matching.sum(1) > 1
        matched = torch.where(several, cost.argmin(1), matching.int().argmax(1))
        return matched, matching.any(1)

    def assign(
        self,
        pred_instances: InstanceData,
        gt_instances: InstanceData,
        gt_instances_ignore: InstanceData | None = None,
        **kwargs: object,
    ) -> AssignResult:
        """Assign GTs to priors (see ``DynamicSoftLabelAssigner.assign``)."""
        gt_bboxes, gt_labels = gt_instances.bboxes, gt_instances.labels
        boxes, priors = pred_instances.bboxes, pred_instances.priors
        num_gt, num_priors = gt_bboxes.size(0), boxes.size(0)
        if num_gt == 0 or num_priors == 0:
            return super().assign(pred_instances, gt_instances, gt_instances_ignore, **kwargs)

        gt_inds = boxes.new_zeros((num_priors,), dtype=torch.long)
        labels = torch.full_like(gt_inds, -1)
        valid = self.candidate_mask(priors, gt_bboxes, num_priors).nonzero().flatten()
        if valid.numel() == 0:
            return AssignResult(num_gt, gt_inds, boxes.new_zeros((num_priors,)), labels=labels)
        if hasattr(gt_instances, 'masks'):
            gt_center = center_of_mass(gt_instances.masks, eps=EPS)
        elif isinstance(gt_bboxes, BaseBoxes):
            gt_center = gt_bboxes.centers
        else:
            gt_center = (gt_bboxes[:, :2] + gt_bboxes[:, 2:]) / 2.0

        cost, ious = self._cost_and_ious(
            priors[valid],
            boxes[valid],
            pred_instances.scores[valid],
            gt_bboxes,
            gt_labels,
            gt_center,
        )
        matched, positive = self._match(cost, ious, num_priors)
        overlaps = ious.gather(1, matched[:, None]).squeeze(1).float()
        gt_inds[valid] = torch.where(positive, matched + 1, 0)
        labels[valid] = torch.where(positive, gt_labels[matched].long(), -1)
        max_overlaps = torch.full_like(gt_inds, -INF, dtype=torch.float32)
        max_overlaps[valid] = torch.where(positive, overlaps, -float(INF))
        return AssignResult(num_gt, gt_inds, max_overlaps, labels=labels)


@TASK_UTILS.register_module()
class FastDynamicSoftLabelAssigner(_FastAssignMixin, ChunkedDynamicSoftLabelAssigner):
    """``ChunkedDynamicSoftLabelAssigner`` (RTMDet's DSL) with few host syncs.

    Same arguments and the same assignment up to rounding of the cost. On CUDA
    the inside-a-rotated-GT test runs in one Triton kernel.
    """

    def candidate_mask(
        self, priors: Tensor, gt_bboxes: BaseBoxes | Tensor, num_bboxes: int
    ) -> Tensor:
        """``(num_priors,)`` bool: the prior centre is inside a GT."""
        boxes = gt_bboxes.tensor if isinstance(gt_bboxes, BaseBoxes) else gt_bboxes
        if triton_inside_any_gt is None or not priors.is_cuda or boxes.size(-1) != 5:
            return super().candidate_mask(priors, gt_bboxes, num_bboxes)
        return triton_inside_any_gt(priors[:, :2], boxes)


@TASK_UTILS.register_module()
class FastRankingDynamicSoftLabelAssigner(_FastAssignMixin, RankingDynamicSoftLabelAssigner):
    """``RankingDynamicSoftLabelAssigner`` (DSL + RKA) with few host syncs."""
