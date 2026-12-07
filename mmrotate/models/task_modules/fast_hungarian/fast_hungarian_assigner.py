# Copyright (c) OpenMMLab. All rights reserved.
"""Hungarian (one-to-one) assignment for dense rotated detectors, made fast.

DETR-style bipartite matching gives every GT exactly one positive, which
lets a dense detector drop NMS when the matching cost contains the
classification score (OneNet, Sun et al., ICML 2021; DeFCN, Wang et al., CVPR
2021). Solving it over all priors is slow: about 0.1-0.7 s per 800 px image
with 53k point priors and hundreds of GTs. This assigner makes it cheap
without changing the optimum (on the pruned candidate set):

1. **Candidate pruning.** Each GT keeps its ``candidate_topk`` priors by a
   geometric metric (NWD or IoU between the GT and a ``point_prior_scale x
   stride`` box around the prior, ties broken by centre distance). This is
   also the spatial prior that keeps early, noisy predictions from matching
   far away.
2. **Top-1 with collision repair.** Each GT takes its cheapest candidate. Only
   the GTs whose choices collide (and the GTs their candidates touch) are
   re-solved exactly, as a batch of small problems, with the Triton
   Hungarian kernel vendored from torch-hungarian (``lsa_triton.py``). See
   ``matching.py`` for why this is exact.

``match_times > 1`` gives every GT that many distinct priors (one-to-few),
which trains more positives but needs NMS again.
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from mmdet.models.task_modules.assigners import AssignResult, BaseAssigner
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.registry import TASK_UTILS

from ..nwd_rka.nwd_calculator import to_box_tensor
from ..nwd_rka.ranking_assigner import prior_boxes
from .lsa import DEFAULT_MAX_TRITON_COLS
from .matching import REPAIRS, match

BOX_COSTS = ('iou', 'nwd')
MB = 1024**2


@TASK_UTILS.register_module()
class FastHungarianAssigner(BaseAssigner):
    """One-to-one assignment by minimum total cost over pruned candidates.

    Matching cost of GT ``g`` and prior ``i`` (only for the candidates of ``g``)::

        cls_weight    * focal_cost(logit_i[label_g])
      + box_weight    * (1 - IoU or NWD)(pred_box_i, gt_g)
      + center_weight * |center(pred_box_i) - center(gt_g)|_1 / sqrt(w_g * h_g)

    The matched priors are positives; every other prior is a negative (there
    is no ignore band). ``max_overlaps`` of a positive is the
    ``quality_calculator`` value of its predicted box, which RTMDet-style heads
    use as the soft classification target.

    Args:
        box_cost (str): ``'nwd'`` or ``'iou'`` (rotated IoU) box term.
            Defaults to ``'nwd'``.
        candidate_topk (int): Candidates per GT. ``0`` or a value above the
            number of priors means all priors. Defaults to 16.
        match_times (int): Priors per GT; 1 is one-to-one. Defaults to 1.
        repair (str): ``'lsa'`` (top-1, re-solve only collisions; exact),
            ``'pruned'`` (one exact solve over all GTs), ``'none'`` (MinCost:
            a collision loser gets no positive) or ``'full'`` (exact dense
            solve over all priors, ignoring ``candidate_topk``; a slow
            reference). Defaults to ``'lsa'``.
        cls_weight (float): Weight of the focal classification cost.
        box_weight (float): Weight of the box cost.
        center_weight (float): Weight of the size-normalised centre distance.
        focal_alpha (float): Focal cost alpha. Defaults to 0.25.
        focal_gamma (float): Focal cost gamma. Defaults to 2.0.
        nwd_constant (float): NWD constant ``C`` (the dataset's mean
            ``sqrt(w * h)``). Defaults to 12.8.
        candidate_calculator (dict, optional): Metric ranking the candidates.
            Defaults to NWD with ``nwd_constant`` for ``box_cost='nwd'`` and
            ``RBboxOverlaps2D`` for ``'iou'``.
        point_prior_scale (float, optional): Point priors ``(x, y, sw, sh)``
            are ranked as boxes of ``scale * stride``; None for box priors.
            Defaults to 4.0.
        quality_calculator (dict): Soft target of the positives. Defaults to
            ``RBboxOverlaps2D``.
        solver (str): ``'auto'``, ``'triton'`` or ``'scipy'``; see
            :func:`~.lsa.batch_lsa`.
        max_triton_cols (int): Widest problem ``'auto'`` sends to Triton.
        ignore_iof_thr (float): Priors whose IoF with an ignore box exceeds
            this are ignored (-1) and never matched. Negative disables.
        chunk_budget_mb (float): Memory budget of the candidate search.
    """

    def __init__(
        self,
        box_cost: str = 'nwd',
        candidate_topk: int = 16,
        match_times: int = 1,
        repair: str = 'lsa',
        cls_weight: float = 2.0,
        box_weight: float = 2.0,
        center_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        nwd_constant: float = 12.8,
        candidate_calculator: dict | None = None,
        point_prior_scale: float | None = 4.0,
        quality_calculator: dict | None = None,
        solver: str = 'auto',
        max_triton_cols: int = DEFAULT_MAX_TRITON_COLS,
        ignore_iof_thr: float = -1,
        chunk_budget_mb: float = 512.0,
    ) -> None:
        if box_cost not in BOX_COSTS:
            raise ValueError(f'box_cost must be one of {BOX_COSTS}, got {box_cost!r}')
        if repair not in (*REPAIRS, 'full'):
            raise ValueError(f'repair must be one of {(*REPAIRS, "full")}, got {repair!r}')
        if match_times < 1:
            raise ValueError('match_times must be >= 1')
        self.box_cost = box_cost
        self.candidate_topk = candidate_topk
        self.match_times = match_times
        self.repair = repair
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.center_weight = center_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.nwd_constant = nwd_constant
        nwd = dict(type='RBboxNWD2D', constant=nwd_constant)
        iou = dict(type='RBboxOverlaps2D')
        self.box_calculator = TASK_UTILS.build(nwd if box_cost == 'nwd' else iou)
        self.candidate_calculator = TASK_UTILS.build(
            candidate_calculator or (nwd if box_cost == 'nwd' else iou)
        )
        self.point_prior_scale = point_prior_scale
        self.quality_calculator = TASK_UTILS.build(quality_calculator or iou)
        self.solver = solver
        self.max_triton_cols = max_triton_cols
        self.ignore_iof_thr = ignore_iof_thr
        self.chunk_budget_mb = chunk_budget_mb
        self.last_stats: dict = {}

    # ------------------------------------------------------------------
    def candidates(self, gt_bboxes: Tensor, priors: Tensor, blocked: Tensor | None) -> Tensor:
        """``(G, K)`` indices of every GT's best priors by the candidate metric."""
        boxes = prior_boxes(priors, self.point_prior_scale)
        P = boxes.size(0)
        K = P if self.candidate_topk <= 0 else min(self.candidate_topk, P)
        if self.point_prior_scale is not None:
            stride = priors[:, 2].clamp(min=1)
        else:
            stride = boxes[:, 2:4].mean(dim=1).clamp(min=1)
        centers = boxes[:, :2]
        out = []
        rows = max(1, int(self.chunk_budget_mb * MB // (P * 4 * 4)))
        for start in range(0, gt_bboxes.size(0), rows):
            g = gt_bboxes[start : start + rows]
            metric = self.candidate_calculator(g, boxes).float()
            # Tie-break (IoU is 0 for every prior near a tiny GT): nearer wins.
            dist = (g[:, None, :2] - centers[None]).norm(dim=-1) / stride[None]
            metric = metric - 1e-4 * dist.clamp(max=100)
            if blocked is not None:
                metric[:, blocked] = float('-inf')
            out.append(metric.topk(K, dim=1).indices)
        return torch.cat(out)

    def pair_costs(
        self,
        logits: Tensor,
        pred_bboxes: Tensor,
        gt_bboxes: Tensor,
        gt_labels: Tensor,
        cand: Tensor,
    ) -> Tensor:
        """Matching cost of every (GT, candidate) pair, ``(G, K)``."""
        G, K = cand.shape
        flat = cand.flatten()
        gt_rep = gt_bboxes.repeat_interleave(K, dim=0)
        pred = pred_bboxes[flat]

        x = logits[flat, gt_labels.repeat_interleave(K)].float()
        p = x.sigmoid()
        a, gm = self.focal_alpha, self.focal_gamma
        neg = (1 - a) * p.pow(gm) * F.softplus(x)  # -log(1 - p) = softplus(x)
        pos = a * (1 - p).pow(gm) * F.softplus(-x)  # -log(p) = softplus(-x)
        cost = self.cls_weight * (pos - neg)

        sim = self.box_calculator(pred, gt_rep, is_aligned=True).float()
        cost = cost + self.box_weight * (1 - sim)

        size = (gt_rep[:, 2] * gt_rep[:, 3]).clamp(min=1).sqrt()
        center = (pred[:, :2] - gt_rep[:, :2]).abs().sum(dim=1) / size
        cost = cost + self.center_weight * center
        return cost.view(G, K)

    def assign(
        self,
        pred_instances: InstanceData,
        gt_instances: InstanceData,
        gt_instances_ignore: InstanceData | None = None,
        **kwargs: object,
    ) -> AssignResult:
        """Assign GTs to priors.

        Args:
            pred_instances (InstanceData): ``priors``, decoded ``bboxes`` and
                class logits ``scores`` (as RTMDet-style heads pass them).
            gt_instances (InstanceData): GT ``bboxes`` and ``labels``.
            gt_instances_ignore (InstanceData, optional): Boxes to ignore.

        Returns:
            AssignResult: ``gt_inds`` is 0 (negative), -1 (ignored, only with
            ignore boxes) or the 1-based GT index.
        """
        t0 = time.perf_counter()
        gt_bboxes = to_box_tensor(gt_instances.bboxes).float()
        gt_labels = gt_instances.labels
        priors = pred_instances.priors
        priors = to_box_tensor(priors) if self.point_prior_scale is None else priors
        P, G = priors.size(0), gt_bboxes.size(0)
        device = priors.device
        gt_inds = torch.zeros(P, dtype=torch.long, device=device)
        labels = torch.full((P,), -1, dtype=torch.long, device=device)
        max_overlaps = torch.zeros(P, device=device)

        blocked = None
        if (
            self.ignore_iof_thr > 0
            and gt_instances_ignore is not None
            and 'bboxes' in gt_instances_ignore
            and len(gt_instances_ignore) > 0
        ):
            boxes = prior_boxes(priors, self.point_prior_scale)
            ign = to_box_tensor(gt_instances_ignore.bboxes).float()
            iof = self.quality_calculator(boxes, ign, mode='iof')
            blocked = iof.max(dim=1).values > self.ignore_iof_thr
            gt_inds[blocked] = -1

        if G == 0 or P == 0:
            self.last_stats = dict(gts=G, time_ms=1e3 * (time.perf_counter() - t0))
            return AssignResult(G, gt_inds, max_overlaps, labels=labels)

        pred_bboxes = to_box_tensor(pred_instances.bboxes).detach().float()
        logits = pred_instances.scores.detach()
        with torch.no_grad():
            if self.repair == 'full':
                cand = torch.arange(P, device=device).expand(G, P)
                if blocked is not None:
                    cand = torch.where(blocked[None], -1, cand)
                repair = 'pruned'
            else:
                cand = self.candidates(gt_bboxes, priors, blocked)
                if blocked is not None:
                    cand = torch.where(blocked[cand], -1, cand)
                repair = self.repair
            cost = self.pair_costs(logits, pred_bboxes, gt_bboxes, gt_labels, cand.clamp(min=0))
            m_gt, m_prior, stats = match(
                cost, cand, P, self.match_times, repair, self.solver, self.max_triton_cols
            )

            gt_inds[m_prior] = m_gt + 1
            labels[m_prior] = gt_labels[m_gt].long()
            if m_prior.numel():
                q = self.quality_calculator(pred_bboxes[m_prior], gt_bboxes[m_gt], is_aligned=True)
                max_overlaps[m_prior] = q.float().clamp(min=0)
        stats.update(gts=G, candidates=cand.size(1), time_ms=1e3 * (time.perf_counter() - t0))
        self.last_stats = stats
        return AssignResult(G, gt_inds, max_overlaps, labels=labels)

    def __repr__(self) -> str:
        """str: a string describing the module."""
        return (
            f'{self.__class__.__name__}(box_cost={self.box_cost}, '
            f'candidate_topk={self.candidate_topk}, match_times={self.match_times}, '
            f'repair={self.repair}, weights=({self.cls_weight}, {self.box_weight}, '
            f'{self.center_weight}), solver={self.solver})'
        )
