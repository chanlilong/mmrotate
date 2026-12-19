# Copyright (c) OpenMMLab. All rights reserved.
"""Surrogate box likelihood of a dense rotated detector.

Provides two localization energies:

* **Box-adaptive, zoom-aware Rotated NWD (R-NWD, recommended):** models each rotated box
  as a 2D Gaussian ellipse and scores it via the exact closed-form 2-Wasserstein metric
  ``-W_2(b_pred, b_tgt) / C_pair`` computed in ``float64``. Eliminates ``pi/2`` edge-swap
  discontinuities, square-like angular noise, and unbounded DPO overshoot past the human
  box.
* **Gaussian + von Mises (legacy ablation):** coordinate-wise Huber/Gaussian residuals
  plus ``kappa * cos(2 dt)`` after aligning the target's equivalent ``(h, w, t + pi/2)``
  form to the reference prediction.

Classification terms follow RTMDet-R's independent per-class sigmoids:

* Edits: localization-only (preserves QualityFocalLoss score calibration).
* Deletions: classification-only (eliminates repulsive box-sliding reward hacking).
* Additions: classification-only when decoupled (prevents regression jumps from starving
  recall gradients; SFT anchors localization).
* Relabels: exact independent-Bernoulli log-likelihood on both ``c_new`` and ``c_old``,
  giving symmetric 1:1 push-up / push-down gradients ``(z_new - z_old)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from .schema import PAIR_ADD, PAIR_DELETE, PAIR_EDIT, PAIR_RELABEL

if TYPE_CHECKING:
    from .assign import PairBatch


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


def rotated_w2_distance(
    b1: Tensor,
    b2: Tensor,
    s: float = 0.25,
    eps: float = 1e-4,
) -> Tensor:
    """Exact closed-form 2-Wasserstein distance between 2D rotated Gaussian boxes.

    Runs in ``float64`` to avoid ``float32`` quartic cancellation across 4-2048 px boxes.
    Exactly invariant to ``pi/2`` edge swaps ``(w, h, t) <-> (h, w, t +/- pi/2)``, ``pi``
    periodicity wraps, and arbitrary rotations of exact squares.

    Args:
        b1, b2: ``(..., 5)`` boxes in ``(cx, cy, w, h, theta_rad)`` format (broadcastable).
        s: Covariance scale (``0.25`` = inscribed ellipse GWD/NWD; ``1/12`` = uniform rect).
        eps: Smoothing floor inside ``sqrt`` for finite, smooth gradients near ``W2 = 0``.

    Returns:
        ``(...,)`` tensor of W2 distances in image pixels, cast back to ``b1.dtype``.
    """
    b1_d = b1.to(torch.float64)
    b2_d = b2.to(torch.float64)

    dx = b1_d[..., 0] - b2_d[..., 0]
    dy = b1_d[..., 1] - b2_d[..., 1]
    w1 = b1_d[..., 2].clamp_min(1e-3)
    h1 = b1_d[..., 3].clamp_min(1e-3)
    t1 = b1_d[..., 4]
    w2 = b2_d[..., 2].clamp_min(1e-3)
    h2 = b2_d[..., 3].clamp_min(1e-3)
    t2 = b2_d[..., 4]

    dth = t1 - t2
    c2 = torch.cos(dth).square()
    s2 = torch.sin(dth).square()

    w1_sq, h1_sq = w1.square(), h1.square()
    w2_sq, h2_sq = w2.square(), h2.square()
    tr_s1s2 = (w1_sq * w2_sq + h1_sq * h2_sq) * c2 + (w1_sq * h2_sq + h1_sq * w2_sq) * s2
    det_term = 2.0 * w1 * h1 * w2 * h2
    cross = torch.sqrt((tr_s1s2 + det_term).clamp_min(1e-12))

    shape_sq = (w1_sq + h1_sq + w2_sq + h2_sq - 2.0 * cross).clamp_min(0.0)
    w2_sq = dx.square() + dy.square() + s * shape_sq
    return torch.sqrt(w2_sq + eps).to(b1.dtype)


def zoom_aware_c_pair(
    box_w: Tensor,
    zoom_edit: Tensor | None = None,
    c0: float = 0.5,
    sigma_screen: float = 2.0,
) -> Tensor:
    """Detached box-adaptive and zoom-aware NWD temperature scale ``C_pair`` (image px).

    ``C_pair = sqrt((c0 * sqrt(w * h))^2 + (2 * sigma_screen / zoom_edit)^2)``.

    When ``zoom_edit`` is ``None`` or non-positive / non-finite (zoom not logged in
    telemetry), the zoom noise term is 0 and ``C_pair`` reduces to pure box-adaptive
    scale invariance ``c0 * sqrt(w * h)``.
    """
    geom = c0 * torch.sqrt((box_w[..., 2] * box_w[..., 3]).clamp_min(1.0))
    if zoom_edit is None or sigma_screen <= 0:
        return geom.detach()
    has_zoom = torch.isfinite(zoom_edit) & (zoom_edit > 0)
    safe_zoom = torch.where(has_zoom, zoom_edit.clamp_min(0.1), torch.ones_like(zoom_edit))
    sigma_img = torch.where(has_zoom, sigma_screen / safe_zoom, torch.zeros_like(zoom_edit))
    return torch.sqrt(geom.square() + (2.0 * sigma_img).square()).detach()


def rnwd_log_prob(
    pred: Tensor,
    target: Tensor,
    c_pair: Tensor,
    *,
    s: float = 0.25,
    eps: float = 1e-4,
) -> Tensor:
    """Energy-based R-NWD log-affinity ``-W_2(pred, target) / C_pair``."""
    return -rotated_w2_distance(pred, target, s=s, eps=eps) / c_pair.clamp_min(1e-3)


def rnwd_similarity(
    pred: Tensor,
    target: Tensor,
    c_pair: Tensor,
    *,
    s: float = 0.25,
    eps: float = 1e-4,
) -> Tensor:
    """Rotated Normalized Wasserstein Distance similarity ``exp(-W_2 / C_pair) in (0, 1]``."""
    return torch.exp(rnwd_log_prob(pred, target, c_pair, s=s, eps=eps))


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
    *,
    decoupled: bool = True,
    loc_type: str = 'rnwd',
    c0: float = 0.5,
    sigma_screen: float = 2.0,
    s: float = 0.25,
    eps: float = 1e-4,
    **loc_kw: float | str | None,
) -> PairTerms:
    """Log-likelihood of both sides of every pair, as a weighted mean over its points.

    Args:
        logits: ``(B, N, C)`` class logits of the model being scored.
        boxes: ``(B, N, 5)`` its decoded boxes.
        pairs: Pairs with frozen point sets.
        align_boxes: ``(B, N, 5)`` reference boxes used by legacy ``gaussian`` alignment.
        delete_loc: Score the localisation of a deleted box too. Off by default (enabling
            it introduces a repulsive box-sliding gradient).
        decoupled: When ``True`` (default), enforces clean head decoupling:
            * edits are localization-only (no classification push against QFL);
            * additions are classification-only (no regression starvation of recall);
            * relabels use exact independent-Bernoulli terms ``log sigma(z_new) +
              log sigma(-z_old)`` vs ``log sigma(z_old) + log sigma(-z_new)`` and no
              localization term.
        loc_type: ``'rnwd'`` (zoom-aware closed-form Rotated NWD, recommended) or
            ``'gaussian'`` (legacy coordinate-wise Gaussian + von Mises).
        c0, sigma_screen, s, eps: R-NWD parameters.
        **loc_kw: Legacy ``loc_log_prob`` options when ``loc_type='gaussian'``.
    """
    k = pairs.pt_idx.size(1)
    rows = pairs.img_idx[:, None]
    z = logits[rows, pairs.pt_idx]
    pred = boxes[rows, pairs.pt_idx]
    ref_pred = align_boxes[rows, pairs.pt_idx]
    is_edit = (pairs.types == PAIR_EDIT)[:, None]
    is_del = (pairs.types == PAIR_DELETE)[:, None]
    is_add = (pairs.types == PAIR_ADD)[:, None]
    is_rel = (pairs.types == PAIR_RELABEL)[:, None]

    def at(cls: Tensor) -> Tensor:
        return z.gather(-1, cls.clamp_min(0)[:, None, None].expand(-1, k, 1)).squeeze(-1)

    z_w = at(torch.where(is_del[:, 0], pairs.cls_l, pairs.cls_w))
    z_l = at(torch.where(is_add[:, 0], pairs.cls_w, pairs.cls_l))
    zero = z_w.new_zeros(())

    # Classification log-likelihoods
    w_cls = torch.where(is_del, F.logsigmoid(-z_l), F.logsigmoid(z_w))
    l_cls = torch.where(is_add, F.logsigmoid(-z_w), F.logsigmoid(z_l))
    # Exact independent-Bernoulli terms for relabels:
    # chosen = (c_new=1, c_old=0), rejected = (c_new=0, c_old=1), so w_cls - l_cls = z_new - z_old.
    w_cls = torch.where(is_rel, F.logsigmoid(z_w) + F.logsigmoid(-z_l), w_cls)
    l_cls = torch.where(is_rel, F.logsigmoid(z_l) + F.logsigmoid(-z_w), l_cls)
    if decoupled:
        # Edits are localization-only so positive QFL calibration is untouched.
        w_cls = torch.where(is_edit, zero, w_cls)
        l_cls = torch.where(is_edit, zero, l_cls)

    # Localization log-likelihoods
    # Borrow the other box on background sides so unused branches stay numerically finite.
    box_w = torch.where(is_del, pairs.box_l, pairs.box_w)
    box_l = torch.where(is_add, pairs.box_w, pairs.box_l)
    if loc_type == 'rnwd':
        zoom = pairs.zoom_edit if pairs.zoom_edit is not None else None
        c_pair = zoom_aware_c_pair(box_w, zoom, c0=c0, sigma_screen=sigma_screen)[:, None]
        raw_w_loc = rnwd_log_prob(pred, box_w[:, None, :], c_pair, s=s, eps=eps)
        raw_l_loc = rnwd_log_prob(pred, box_l[:, None, :], c_pair, s=s, eps=eps)
    elif loc_type == 'gaussian':
        gauss_kw = {
            key: val
            for key, val in loc_kw.items()
            if key in ('alpha', 'sigma_s', 'kappa', 'size_space', 'huber_delta')
        }
        raw_w_loc = loc_log_prob(pred, align_to_prediction(box_w, ref_pred), **gauss_kw)
        raw_l_loc = loc_log_prob(pred, align_to_prediction(box_l, ref_pred), **gauss_kw)
    else:
        raise ValueError(f'unknown loc_type {loc_type!r}; expected "rnwd" or "gaussian"')

    if decoupled:
        no_w_loc = is_del | is_add | is_rel
        no_l_loc = (is_del | is_add | is_rel) if not delete_loc else (is_add | is_rel)
    else:
        no_w_loc = is_del
        no_l_loc = is_add if delete_loc else (is_add | is_del)

    w_loc = torch.where(no_w_loc, zero, raw_w_loc)
    l_loc = torch.where(no_l_loc, zero, raw_l_loc)

    weight = pairs.pt_w * pairs.pt_mask
    return PairTerms(
        w_cls=_wmean(w_cls, weight),
        w_loc=_wmean(w_loc, weight),
        l_cls=_wmean(l_cls, weight),
        l_loc=_wmean(l_loc, weight),
    )
