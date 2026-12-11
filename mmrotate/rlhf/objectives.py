# Copyright (c) OpenMMLab. All rights reserved.
"""Preference objectives on a dense detector: one per ablation arm of the research note.

All of them take plain tensors, so they can be unit-tested without a model. ``margin``
is the DPO log-ratio difference of a pair (``dpo_margin``); weights are the per-pair
weights from the telemetry.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from mmrotate.structures.bbox import rbbox_overlaps

from .assign import PairBatch
from .likelihood import PairTerms, loc_log_prob
from .schema import PAIR_ADD, PAIR_DELETE, PAIR_EDIT, PAIR_RELABEL


def _weighted_mean(value: Tensor, weight: Tensor) -> Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1.0)


def dpo_margin(student: PairTerms, reference: PairTerms) -> Tensor:
    """``(log pi(chosen) - log pi_ref(chosen)) - (log pi(rejected) - log pi_ref(rejected))``."""
    return (student.chosen - reference.chosen) - (student.rejected - reference.rejected)


def dpo(margin: Tensor, weight: Tensor, beta: float) -> Tensor:
    """P1, box-level DPO: ``-log sigmoid(beta * margin)`` per pair."""
    return _weighted_mean(-F.logsigmoid(beta * margin), weight)


def ipo(margin: Tensor, weight: Tensor, beta: float) -> Tensor:
    """P2, IPO: squared distance of the margin to the target ``1 / (2 beta)``."""
    return _weighted_mean((margin - 0.5 / beta).pow(2), weight)


def set_dpo(margin: Tensor, weight: Tensor, img_idx: Tensor, num_imgs: int, beta: float) -> Tensor:
    """P4, set-level DPO: one sigmoid over the summed pair margins of each image."""
    total = margin.new_zeros(num_imgs).index_add(0, img_idx, margin * weight)
    has = margin.new_zeros(num_imgs).index_add(0, img_idx, torch.ones_like(margin)) > 0
    if not has.any():
        return margin.sum() * 0
    return -F.logsigmoid(beta * total[has]).mean()


def kto(
    student: PairTerms,
    reference: PairTerms,
    types: Tensor,
    weight: Tensor,
    beta: float,
    lambda_d: float = 1.0,
    lambda_u: float = 1.0,
    z0: str = 'zero',
    delete_as: str = 'undesirable',
) -> Tensor:
    """P3, KTO: every box is judged on its own, desirable or undesirable.

    Desirable: the chosen box of an edit / add / relabel. Undesirable: the rejected box
    of an edit (localisation only: its class is the chosen class, which must stay up), of
    a relabel (class only) and of a deletion. ``delete_as='background'`` instead treats
    "background at the deleted box's points" as desirable, which keeps a gradient on a
    confident false positive. ``z0`` is the reference point: ``'zero'`` or
    ``'batch_mean'`` (the detached mean desirable log-ratio, floored at 0).
    """
    r_chosen = student.chosen - reference.chosen
    is_del = types == PAIR_DELETE
    r_rej = torch.where(
        types == PAIR_EDIT,
        student.l_loc - reference.l_loc,
        torch.where(
            types == PAIR_RELABEL,
            student.l_cls - reference.l_cls,
            student.rejected - reference.rejected,
        ),
    )
    if delete_as == 'background':
        desirable = torch.ones_like(is_del)
        undesirable = ~is_del & (types != PAIR_ADD)
    elif delete_as == 'undesirable':
        desirable = ~is_del
        undesirable = types != PAIR_ADD
    else:
        raise ValueError(f'unknown delete_as {delete_as!r}')

    if z0 == 'batch_mean' and desirable.any():
        ref_point = r_chosen[desirable].mean().detach().clamp_min(0)
    elif z0 in ('zero', 'batch_mean'):
        ref_point = r_chosen.new_zeros(())
    else:
        raise ValueError(f'unknown z0 {z0!r}')
    v_d = lambda_d * (1 - torch.sigmoid(beta * (r_chosen - ref_point)))
    v_u = lambda_u * (1 - torch.sigmoid(beta * (ref_point - r_rej)))
    w_d, w_u = weight * desirable, weight * undesirable
    return ((v_d * w_d).sum() + (v_u * w_u).sum()) / (w_d.sum() + w_u.sum()).clamp_min(1.0)


def _set_score(logits: Tensor, img: Tensor, idx: Tensor, w: Tensor, cls: Tensor) -> Tensor:
    z = logits[img[:, None], idx, cls.clamp_min(0)[:, None]]
    return (z * w).sum(1) / w.sum(1).clamp_min(1e-6)


def rank(logits: Tensor, pairs: PairBatch) -> Tensor:
    """B4, Bradley-Terry ranking: an approved box should outscore a deleted one.

    A box's score is the weighted mean class logit over its points; every (approved,
    deleted) combination of the same image is one comparison. No reference model.
    """
    is_del = pairs.types == PAIR_DELETE
    if not is_del.any() or pairs.fin_img.numel() == 0:
        return logits.sum() * 0
    s_pos = _set_score(
        logits, pairs.fin_img, pairs.fin_idx, pairs.fin_w * pairs.fin_mask, pairs.fin_cls
    )
    s_neg = _set_score(
        logits,
        pairs.img_idx[is_del],
        pairs.pt_idx[is_del],
        (pairs.pt_w * pairs.pt_mask)[is_del],
        pairs.cls_l[is_del],
    )
    same = (pairs.fin_img[:, None] == pairs.img_idx[is_del][None, :]).float()
    weight = same * pairs.weights[is_del][None, :]
    return _weighted_mean(F.softplus(s_neg[None, :] - s_pos[:, None]), weight)


def bernoulli_kl(logits: Tensor, ref_logits: Tensor, mask: Tensor) -> Tensor:
    """B3 distillation: ``KL(sigmoid(ref) || sigmoid(student))`` summed over classes.

    Args:
        logits: ``(B, N, C)`` student logits.
        ref_logits: ``(B, N, C)`` reference logits.
        mask: ``(B, N)`` points to distil on (outside every pair and ignore box).
    """
    p = ref_logits.sigmoid()
    kl = p * (F.logsigmoid(ref_logits) - F.logsigmoid(logits)) + (1 - p) * (
        F.logsigmoid(-ref_logits) - F.logsigmoid(-logits)
    )
    mask = mask.to(kl.dtype)
    return (kl.sum(-1) * mask).sum() / mask.sum().clamp_min(1.0)


def _class_iou(boxes: Tensor, labels: Tensor, gt_boxes: Tensor, gt_labels: Tensor) -> Tensor:
    """Best rotated IoU of each box with a ground-truth box of its class, ``(n,)``."""
    if gt_boxes.size(0) == 0 or boxes.size(0) == 0:
        return boxes.new_zeros(boxes.size(0))
    iou = rbbox_overlaps(boxes, gt_boxes)
    iou = iou.masked_fill(labels[:, None] != gt_labels[None, :], 0)
    return iou.max(1).values


def rwr(
    logits: Tensor,
    boxes: Tensor,
    final_boxes: Tensor,
    final_labels: Tensor,
    deleted_boxes: Tensor,
    *,
    num_candidates: int = 128,
    num_samples: int = 4,
    noise: float = 0.1,
    tau: float = 0.2,
    iou_thr: float = 0.3,
    fp_penalty: float = 0.5,
    del_penalty: float = 1.0,
    del_iou: float = 0.5,
    generator: torch.Generator | None = None,
    **loc_kw: float | str | None,
) -> tuple[Tensor, Tensor]:
    """R1, reward-weighted regression on the detector's own candidates (one image).

    A dense head cannot be sampled like an autoregressive policy, so the "samples" are
    Gaussian perturbations of its top-scoring pre-NMS candidates and the "policy" is the
    surrogate likelihood: emit the candidate with probability ``sigmoid(z)``, with box
    density ``q`` around the decoded box.

    * Localisation: ``-sum_s softmax(r_s / tau) log q(sample_s | candidate)`` with
      ``r_s`` the sample's rotated IoU to an approved box of its class, for candidates
      with a sample above ``iou_thr`` (reward-weighted regression).
    * Score: ``-sigmoid(z) * R``, the exact expectation of REINFORCE over the emit
      decision, with ``R = IoU - fp_penalty * [IoU < iou_thr] - del_penalty * [the
      candidate matches a deleted box]``.

    Args:
        logits: ``(N, C)`` student logits.
        boxes: ``(N, 5)`` student decoded boxes.
        final_boxes: ``(M, 5)`` approved boxes.
        final_labels: ``(M,)``.
        deleted_boxes: ``(D, 5)`` deleted AI boxes.

    Returns:
        ``(loc loss, score loss)``.
    """
    with torch.no_grad():
        best, cls = logits.sigmoid().max(-1)
        top = best.topk(min(num_candidates, best.numel())).indices
        cls = cls[top]
        base = boxes[top].detach().clone()
        base[:, 2:4] = base[:, 2:4].clamp_min(1.0)
        eps = torch.randn(
            (top.numel(), num_samples, 5), generator=generator, device=boxes.device
        ).to(boxes.dtype)
        scale = torch.sqrt(base[:, 2] * base[:, 3])[:, None]
        samples = torch.stack(
            [
                base[:, None, 0] + noise * scale * eps[..., 0],
                base[:, None, 1] + noise * scale * eps[..., 1],
                base[:, None, 2] * torch.exp(noise * eps[..., 2]),
                base[:, None, 3] * torch.exp(noise * eps[..., 3]),
                base[:, None, 4] + noise * eps[..., 4],
            ],
            dim=-1,
        )
        flat_cls = cls[:, None].expand(-1, num_samples).reshape(-1)
        r_samples = _class_iou(samples.reshape(-1, 5), flat_cls, final_boxes, final_labels)
        r_samples = r_samples.reshape(top.numel(), num_samples)
        r_base = _class_iou(base, cls, final_boxes, final_labels)
        reward = r_base - fp_penalty * (r_base < iou_thr).to(r_base.dtype)
        if deleted_boxes.size(0) > 0:
            hit = rbbox_overlaps(base, deleted_boxes).max(1).values >= del_iou
            reward = reward - del_penalty * hit.to(reward.dtype)
        sample_w = torch.softmax(r_samples / tau, dim=1)
        good = r_samples.max(1).values >= iou_thr

    zero = logits.sum() * 0
    loss_loc = zero
    if good.any():
        pred = boxes[top][good][:, None, :].expand(-1, num_samples, -1)
        log_q = loc_log_prob(pred, samples[good], **loc_kw)
        loss_loc = -(sample_w[good] * log_q).sum(1).mean()
    z = logits[top, cls]
    loss_score = -(z.sigmoid() * reward).mean() + zero
    return loss_loc, loss_score
