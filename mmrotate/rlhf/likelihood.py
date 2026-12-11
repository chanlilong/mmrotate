# Copyright (c) OpenMMLab. All rights reserved.
"""Surrogate box likelihood of a dense rotated detector (research note, section 2.2).

At a prior point the detector's "probability" of a box ``(b, c)`` is a Bernoulli on the
class logit times a fixed-scale density on the decoded box::

    log pi(b, c | point) = log sigmoid(z_c) + log q(b | decoded box)

The scales of ``q`` depend on the target box only, so they are the same for the student
and the frozen reference and every normaliser cancels in a DPO log-ratio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from .assign import PairBatch
from .schema import PAIR_ADD, PAIR_DELETE


@dataclass
class PairTerms:
    """Per-pair log-likelihood terms, each ``(K,)``: chosen (``w``) and rejected (``l``)."""

    w_cls: Tensor
    w_loc: Tensor
    l_cls: Tensor
    l_loc: Tensor

    @property
    def chosen(self) -> Tensor:
        return self.w_cls + self.w_loc

    @property
    def rejected(self) -> Tensor:
        return self.l_cls + self.l_loc


def align_to_prediction(target: Tensor, pred: Tensor) -> Tensor:
    """Write each target in the box form nearest the prediction.

    ``(w, h, t)`` and ``(h, w, t + pi/2)`` are the same rectangle. The head is trained
    with a rotated-IoU loss and never told which form to use, so before comparing
    parameters the target is put in the form whose angle is within ``pi/4`` of the
    prediction's (modulo ``pi``).

    Args:
        target: ``(K, 5)`` boxes.
        pred: ``(K, k, 5)`` predictions at the pair's points (not differentiated).

    Returns:
        ``(K, k, 5)`` targets.
    """
    t = target[:, None, :].expand(-1, pred.size(1), -1)
    swap = torch.cos(2 * (t[..., 4] - pred[..., 4].detach())) < 0
    swapped = torch.stack(
        [t[..., 0], t[..., 1], t[..., 3], t[..., 2], t[..., 4] + math.pi / 2], dim=-1
    )
    return torch.where(swap[..., None], swapped, t)


def _penalty(residual: Tensor, huber_delta: float | None) -> Tensor:
    if huber_delta is None:
        return 0.5 * residual.pow(2)
    a = residual.abs()
    return torch.where(a <= huber_delta, 0.5 * a.pow(2), huber_delta * (a - 0.5 * huber_delta))


def loc_log_prob(
    pred: Tensor,
    target: Tensor,
    *,
    alpha: float = 0.1,
    sigma_s: float = 0.1,
    kappa: float = 4.0,
    size_space: str = 'linear',
    huber_delta: float | None = 3.0,
    eps: float = 1e-3,
) -> Tensor:
    """Unnormalised ``log q(target | pred)`` for boxes of matching shape ``(..., 5)``.

    Centre residuals are scaled by ``alpha * sqrt(w h)`` of the target, size residuals by
    ``sigma_s`` times the target's own side (``size_space='linear'``; predicted sides can
    be <= 0 because the head regresses distances without an exponential) or taken in log
    space (``'log'``), and the angle term is ``kappa * cos(2 dt)`` (period ``pi``).
    ``huber_delta`` makes residuals beyond that many scales linear, so a far-off
    prediction does not swamp the margin; ``None`` gives the pure Gaussian.
    """
    tw = target[..., 2].clamp_min(eps)
    th = target[..., 3].clamp_min(eps)
    centre = alpha * torch.sqrt(tw * th)
    rx = (target[..., 0] - pred[..., 0]) / centre
    ry = (target[..., 1] - pred[..., 1]) / centre
    if size_space == 'linear':
        rw = (tw - pred[..., 2]) / (sigma_s * tw)
        rh = (th - pred[..., 3]) / (sigma_s * th)
    elif size_space == 'log':
        rw = (tw.log() - pred[..., 2].clamp_min(eps).log()) / sigma_s
        rh = (th.log() - pred[..., 3].clamp_min(eps).log()) / sigma_s
    else:
        raise ValueError(f'unknown size_space {size_space!r}')
    energy = sum(_penalty(r, huber_delta) for r in (rx, ry, rw, rh))
    return kappa * torch.cos(2 * (target[..., 4] - pred[..., 4])) - energy


def _wmean(value: Tensor, weight: Tensor) -> Tensor:
    return (value * weight).sum(1) / weight.sum(1).clamp_min(1e-6)


def pair_log_probs(
    logits: Tensor,
    boxes: Tensor,
    pairs: PairBatch,
    align_boxes: Tensor,
    delete_loc: bool = False,
    **loc_kw: float | str | None,
) -> PairTerms:
    """Log-likelihood of both sides of every pair, as a weighted mean over its points.

    Args:
        logits: ``(B, N, C)`` class logits of the model being scored.
        boxes: ``(B, N, 5)`` its decoded boxes.
        pairs: Pairs with frozen point sets.
        align_boxes: ``(B, N, 5)`` boxes the target form is chosen from; pass the same
            (reference) boxes when scoring the student and the reference.
        delete_loc: Score the localisation of a deleted box too. Off by default: the
            deletion margin is then exactly minus the logit shift.
        **loc_kw: ``loc_log_prob`` options.

    A background side contributes ``log sigmoid(-z)`` of the other side's class and no
    localisation term.
    """
    k = pairs.pt_idx.size(1)
    rows = pairs.img_idx[:, None]
    z = logits[rows, pairs.pt_idx]
    pred = boxes[rows, pairs.pt_idx]
    ref_pred = align_boxes[rows, pairs.pt_idx]
    is_del = (pairs.types == PAIR_DELETE)[:, None]
    is_add = (pairs.types == PAIR_ADD)[:, None]

    def at(cls: Tensor) -> Tensor:
        return z.gather(-1, cls.clamp_min(0)[:, None, None].expand(-1, k, 1)).squeeze(-1)

    z_w = at(torch.where(is_del[:, 0], pairs.cls_l, pairs.cls_w))
    z_l = at(torch.where(is_add[:, 0], pairs.cls_w, pairs.cls_l))
    w_cls = torch.where(is_del, F.logsigmoid(-z_l), F.logsigmoid(z_w))
    l_cls = torch.where(is_add, F.logsigmoid(-z_w), F.logsigmoid(z_l))

    # A dummy box on a background side would give huge (masked) residuals: borrow the other.
    box_w = torch.where(is_del, pairs.box_l, pairs.box_w)
    box_l = torch.where(is_add, pairs.box_w, pairs.box_l)
    zero = z_w.new_zeros(())
    w_loc = torch.where(
        is_del, zero, loc_log_prob(pred, align_to_prediction(box_w, ref_pred), **loc_kw)
    )
    no_l_loc = is_add if delete_loc else (is_add | is_del)
    l_loc = torch.where(
        no_l_loc, zero, loc_log_prob(pred, align_to_prediction(box_l, ref_pred), **loc_kw)
    )
    weight = pairs.pt_w * pairs.pt_mask
    return PairTerms(
        w_cls=_wmean(w_cls, weight),
        w_loc=_wmean(w_loc, weight),
        l_cls=_wmean(l_cls, weight),
        l_loc=_wmean(l_loc, weight),
    )
