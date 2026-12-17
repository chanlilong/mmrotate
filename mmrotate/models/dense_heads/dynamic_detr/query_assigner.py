# Copyright (c) OpenMMLab. All rights reserved.
"""NWD-DSL-RKA for object queries.

``RankingDynamicSoftLabelAssigner`` assigns objects to tens of thousands of fixed grid points.
Queries have no grid: their only position is the box they predict, and there are few of them.
"""

from __future__ import annotations

import torch
from mmdet.models.task_modules.assigners import AssignResult
from mmdet.structures.bbox import BaseBoxes
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.models.task_modules.chunked_dsl import inside_any_gt, topk_per_gt_mask
from mmrotate.models.task_modules.fast_hungarian.lsa import batch_lsa
from mmrotate.models.task_modules.nwd_rka import RankingDynamicSoftLabelAssigner
from mmrotate.models.task_modules.nwd_rka.nwd_calculator import to_box_tensor
from mmrotate.registry import TASK_UTILS


@TASK_UTILS.register_module()
class QueryRankingDynamicSoftLabelAssigner(RankingDynamicSoftLabelAssigner):
    """:class:`RankingDynamicSoftLabelAssigner` whose priors are the predicted boxes.

    Differences from the parent:

    - The candidates are the queries whose predicted centre lies in an object, plus every
      object's ``rka_topk`` queries by NWD between the *predicted box* and the object.
    - Dynamic k is capped at ``num_queries // num_gts``, so crowded images do not ask for more
      queries than there are.
    - An object left without a query (its candidates all went to neighbours) gets the nearest
      free query by NWD, with a one-to-one matching over all such objects.

    The boxes must differ between queries. When all start as the same box, use a one-to-one
    assigner for the first stage.

    Args:
        center_stride (float): Length unit, in pixels, of DSL's soft centre cost
            ``10 ** (distance / unit - soft_center_radius)``. Queries have no stride. The
            default of 32 stays finite across an image of about 1200 px. Defaults to 32.
        **kwargs: Arguments of the parent; ``rka_prior_scale`` is not used.
    """

    def __init__(self, center_stride: float = 32.0, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.center_stride = center_stride

    def candidate_mask(
        self, priors: Tensor, gt_bboxes: BaseBoxes | Tensor, num_bboxes: int
    ) -> Tensor:
        """Queries centred in an object, plus every object's ``rka_topk`` by NWD."""
        inside = inside_any_gt(priors[:, :2], gt_bboxes, self.chunk_budget_mb)
        nearest = topk_per_gt_mask(
            priors[:, 4:],
            to_box_tensor(gt_bboxes),
            self.rka_calculator,
            min(self.rka_topk, num_bboxes),
            self.chunk_budget_mb,
        )
        return inside | nearest

    def dynamic_ks(self, pairwise_ious: Tensor, num_priors: int) -> Tensor:
        """Parent's dynamic k, at most an equal share of the queries."""
        share = max(1, num_priors // pairwise_ious.size(1))
        return super().dynamic_ks(pairwise_ious, num_priors).clamp(max=share)

    @torch.no_grad()
    def assign(
        self,
        pred_instances: InstanceData,
        gt_instances: InstanceData,
        gt_instances_ignore: InstanceData | None = None,
        **kwargs: object,
    ) -> AssignResult:
        """Assign objects to queries.

        Args:
            pred_instances (InstanceData): Predicted ``bboxes`` ``(Q, 5)`` and class logits
                ``scores`` ``(Q, num_classes)``.
            gt_instances (InstanceData): GT ``bboxes`` and ``labels``.
            gt_instances_ignore (InstanceData, optional): Not used.
        """
        boxes = to_box_tensor(pred_instances.bboxes).detach().float()
        # Columns 0-3 are the point prior (x, y, stride, stride) the DSL cost reads, columns
        # 4-8 the predicted box that candidate_mask ranks.
        strides = boxes.new_full((len(boxes), 2), self.center_stride)
        queries = InstanceData(
            bboxes=boxes,
            scores=pred_instances.scores.detach().float(),
            priors=torch.cat([boxes[:, :2], strides, boxes], dim=1),
        )
        result = super().assign(queries, gt_instances, gt_instances_ignore, **kwargs)
        self._rescue_starved(result, boxes, gt_instances)
        return result

    def _rescue_starved(
        self, result: AssignResult, boxes: Tensor, gt_instances: InstanceData
    ) -> None:
        """Give every object without a query its nearest free one (in place)."""
        num_gts = len(gt_instances)
        if num_gts == 0:
            return
        counts = torch.bincount(result.gt_inds.clamp(min=0), minlength=num_gts + 1)[1:]
        starved = (counts == 0).nonzero().squeeze(1)
        free = (result.gt_inds == 0).nonzero().squeeze(1)
        if starved.numel() == 0 or free.numel() == 0:
            return
        gt_boxes = to_box_tensor(gt_instances.bboxes).float()[starved]
        # -log(NWD) is the Wasserstein distance over C, so far pairs are still ranked.
        nwd = self.rka_calculator(gt_boxes, boxes[free])
        cost = -nwd.clamp(min=torch.finfo(nwd.dtype).tiny).log()
        col = batch_lsa(cost[None])[0]
        matched = col >= 0
        gts, queries = starved[matched], free[col[matched]]
        result.gt_inds[queries] = gts + 1
        result.labels[queries] = gt_instances.labels[gts].long()
        ious = self.iou_calculator(boxes[queries], gt_boxes[matched], is_aligned=True)
        result.max_overlaps[queries] = ious.to(result.max_overlaps.dtype)
