# Copyright (c) OpenMMLab. All rights reserved.
"""Frozen point assignment for preference pairs.

A dense detector has no likelihood of a box set, so a pair is scored on a fixed set of
prior points with fixed weights (the surrogate of the research note, section 2.5). The
sets come from the head's own label assigner run on *reference* outputs, once per batch,
and are then used unchanged for the student and the reference: only then are the two
log-ratios of a DPO margin comparable.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.structures.bbox import RotatedBoxes

from .schema import PAIR_ADD, PAIR_DELETE, PAIR_EDIT


@dataclass
class PointSets:
    """Padded point sets of M boxes: ``idx`` / ``mask`` / ``weight``, each ``(M, k)``."""

    idx: Tensor
    mask: Tensor
    weight: Tensor


@dataclass
class PairBatch:
    """The preference pairs of a batch with their frozen point sets.

    K pairs, k padded points per pair, N priors per image. ``box_*`` and ``cls_*`` hold a
    dummy (zeros / -1) on a background side; ``types`` says which side that is.
    ``fin_*`` are the point sets of every approved box of the feedback images (F rows).
    """

    img_idx: Tensor  # (K,)
    pt_idx: Tensor  # (K, k) index into the N priors of the image
    pt_mask: Tensor  # (K, k)
    pt_w: Tensor  # (K, k)
    box_w: Tensor  # (K, 5) chosen box
    box_l: Tensor  # (K, 5) rejected box
    cls_w: Tensor  # (K,)
    cls_l: Tensor  # (K,)
    types: Tensor  # (K,)
    weights: Tensor  # (K,)
    fin_img: Tensor  # (F,)
    fin_idx: Tensor  # (F, k)
    fin_mask: Tensor  # (F, k)
    fin_w: Tensor  # (F, k)
    fin_cls: Tensor  # (F,)

    @property
    def num_pairs(self) -> int:
        return int(self.img_idx.numel())


def assign_points(
    assigner: object,
    logits: Tensor,
    bboxes: Tensor,
    priors: Tensor,
    gt_bboxes: Tensor,
    gt_labels: Tensor,
    max_points: int = 13,
    weight_floor: float = 0.1,
) -> PointSets:
    """Points the assigner gives each of M boxes, from one image's predictions.

    Args:
        assigner: The head's assigner (``assign(pred_instances, gt_instances, ignore)``).
        logits: ``(N, C)`` class logits.
        bboxes: ``(N, 5)`` decoded boxes.
        priors: ``(N, 4)`` ``[x, y, stride, stride]``.
        gt_bboxes: ``(M, 5)`` boxes to place.
        gt_labels: ``(M,)``.
        max_points: Keep at most this many points per box (highest weight first).
        weight_floor: Added to the assigner's soft IoU so a poor reference (IoU ~ 0)
            still spreads weight over the points instead of dividing 0 by 0.

    A box the assigner gives no point (it is thinner than the prior grid, or lost every
    point to a neighbour) falls back to the nearest prior of the finest level.
    """
    num = gt_bboxes.size(0)
    idx = priors.new_zeros((num, max_points), dtype=torch.long)
    mask = priors.new_zeros((num, max_points), dtype=torch.bool)
    weight = priors.new_zeros((num, max_points))
    if num == 0:
        return PointSets(idx, mask, weight)

    pred = InstanceData(scores=logits, bboxes=bboxes, priors=priors)
    gt = InstanceData(bboxes=RotatedBoxes(gt_bboxes), labels=gt_labels)
    result = assigner.assign(pred, gt, None)
    finest = priors[:, 2] == priors[:, 2].min()
    for j in range(num):
        pos = (result.gt_inds == j + 1).nonzero().squeeze(1)
        if pos.numel() == 0:
            dist = (priors[:, :2] - gt_bboxes[j, :2]).pow(2).sum(1)
            pos = dist.masked_fill(~finest, float('inf')).argmin()[None]
            w = priors.new_ones(1)
        else:
            w = result.max_overlaps[pos].clamp_min(0) + weight_floor
            if pos.numel() > max_points:
                top = w.topk(max_points).indices
                pos, w = pos[top], w[top]
        n = pos.numel()
        idx[j, :n], mask[j, :n], weight[j, :n] = pos, True, w
    return PointSets(idx, mask, weight)


def _row(sets: PointSets, j: int) -> tuple[Tensor, Tensor]:
    m = sets.mask[j]
    return sets.idx[j][m], sets.weight[j][m]


def _union(a: tuple[Tensor, Tensor], b: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
    idx, inv = torch.unique(torch.cat([a[0], b[0]]), return_inverse=True)
    w = torch.cat([a[1], b[1]])
    out = w.new_zeros(idx.numel()).scatter_reduce(0, inv, w, reduce='amax')
    return idx, out


def _pad(rows: list[tuple[Tensor, Tensor]], k: int, like: Tensor) -> PointSets:
    idx = like.new_zeros((len(rows), k), dtype=torch.long)
    mask = like.new_zeros((len(rows), k), dtype=torch.bool)
    weight = like.new_zeros((len(rows), k))
    for i, (pts, w) in enumerate(rows):
        n = pts.numel()
        idx[i, :n], mask[i, :n], weight[i, :n] = pts, True, w
    return PointSets(idx, mask, weight)


@torch.no_grad()
def build_pair_batch(
    assigner: object,
    logits: Tensor,
    bboxes: Tensor,
    priors: Tensor,
    batch_gt_instances: list[InstanceData],
    batch_pref_instances: list[InstanceData | None],
    angle_version: str = 'le90',
    max_points: int = 13,
    weight_floor: float = 0.1,
) -> PairBatch:
    """Freeze the point set of every pair of the batch.

    Args:
        assigner: The head's assigner.
        logits: ``(B, N, C)`` logits the assignment is computed from (the reference's).
        bboxes: ``(B, N, 5)`` decoded boxes, same source.
        priors: ``(N, 4)``.
        batch_gt_instances: Approved boxes per image.
        batch_pref_instances: Pair table per image (``None`` for plain detection data).

    Point sets: an added or relabelled box uses the points of its approved box; a deleted
    box its own points minus the positives of approved boxes (those are not false
    positives); an edit the union of both sides' points.
    """
    rows: list[tuple[Tensor, Tensor]] = []
    fin_rows: list[tuple[Tensor, Tensor]] = []
    cols: dict[str, list[Tensor]] = {
        k: [] for k in ('img', 'box_w', 'box_l', 'cls_w', 'cls_l', 'types', 'weights')
    }
    fin_img: list[Tensor] = []
    fin_cls: list[Tensor] = []
    for b, (gt, pref) in enumerate(zip(batch_gt_instances, batch_pref_instances, strict=True)):
        if pref is None:
            continue
        fin_boxes = RotatedBoxes(gt.bboxes.tensor if hasattr(gt.bboxes, 'tensor') else gt.bboxes)
        fin_boxes = fin_boxes.regularize_boxes(angle_version).float()
        fin_sets = assign_points(
            assigner, logits[b], bboxes[b], priors, fin_boxes, gt.labels, max_points, weight_floor
        )
        fin_rows += [_row(fin_sets, j) for j in range(fin_boxes.size(0))]
        fin_img.append(gt.labels.new_full((fin_boxes.size(0),), b))
        fin_cls.append(gt.labels)
        if len(pref) == 0:
            continue

        has_rej = pref.types != PAIR_ADD
        rej_boxes = RotatedBoxes(pref.rejected_bboxes).regularize_boxes(angle_version).float()
        if has_rej.any():
            uniq, inv = torch.unique(rej_boxes[has_rej], dim=0, return_inverse=True)
        else:
            uniq, inv = rej_boxes[:0], pref.types[:0]
        uniq_labels = pref.rejected_labels.new_zeros(uniq.size(0))
        uniq_labels[inv] = pref.rejected_labels[has_rej]
        rej_sets = assign_points(
            assigner, logits[b], bboxes[b], priors, uniq, uniq_labels, max_points, weight_floor
        )
        rej_of_pair = inv.new_full((len(pref),), -1)
        rej_of_pair[has_rej] = inv
        final_pos = priors.new_zeros(priors.size(0), dtype=torch.bool)
        final_pos[fin_sets.idx[fin_sets.mask]] = True

        box_w = rej_boxes.new_zeros((len(pref), 5))
        for e in range(len(pref)):
            kind = int(pref.types[e])
            chosen = int(pref.chosen_inds[e])
            if kind == PAIR_DELETE:
                pts, w = _row(rej_sets, int(rej_of_pair[e]))
                keep = ~final_pos[pts]
                if keep.any():
                    pts, w = pts[keep], w[keep]
                rows.append((pts, w))
                continue
            box_w[e] = fin_boxes[chosen]
            if kind == PAIR_EDIT:
                rows.append(_union(_row(fin_sets, chosen), _row(rej_sets, int(rej_of_pair[e]))))
            else:
                rows.append(_row(fin_sets, chosen))
        cols['img'].append(pref.types.new_full((len(pref),), b))
        cols['box_w'].append(box_w)
        cols['box_l'].append(rej_boxes)
        cols['cls_w'].append(pref.chosen_labels)
        cols['cls_l'].append(pref.rejected_labels)
        cols['types'].append(pref.types)
        cols['weights'].append(pref.weights.float())

    def cat(parts: list[Tensor], shape: tuple[int, ...], dtype: torch.dtype) -> Tensor:
        if parts:
            return torch.cat(parts)
        return torch.zeros(shape, dtype=dtype, device=priors.device)

    sets = _pad(rows, 2 * max_points, priors)
    fin = _pad(fin_rows, max_points, priors)
    return PairBatch(
        img_idx=cat(cols['img'], (0,), torch.long),
        pt_idx=sets.idx,
        pt_mask=sets.mask,
        pt_w=sets.weight,
        box_w=cat(cols['box_w'], (0, 5), priors.dtype),
        box_l=cat(cols['box_l'], (0, 5), priors.dtype),
        cls_w=cat(cols['cls_w'], (0,), torch.long),
        cls_l=cat(cols['cls_l'], (0,), torch.long),
        types=cat(cols['types'], (0,), torch.long),
        weights=cat(cols['weights'], (0,), priors.dtype),
        fin_img=cat(fin_img, (0,), torch.long),
        fin_idx=fin.idx,
        fin_mask=fin.mask,
        fin_w=fin.weight,
        fin_cls=cat(fin_cls, (0,), torch.long),
    )
