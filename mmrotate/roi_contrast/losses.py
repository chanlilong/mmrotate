# Copyright (c) OpenMMLab. All rights reserved.
"""The contrastive objective: class-averaged SupCon mixed with an instance-level InfoNCE.

``L = lambda_sup * L_supcon + (1 - lambda_sup) * L_ssl`` (GUIDE.md, step 5):

* ``L_ssl`` pulls together the embeddings of one object (its two views and its jittered
  boxes) and pushes every other object away, objects of the same class included. That is
  the term that keeps the structure inside a class, which SupCon alone collapses.
* ``L_supcon`` pulls together objects of one class. Its denominator averages each class
  (the class-averaging of BCL, Zhu et al. CVPR 2022), so a class with thousands of boxes
  in the batch weighs as much as one with three. BCL's prototypes and logit compensation
  are left out on purpose: they only serve seen-class accuracy.

Background (optional): box vectors of regions that hold no object enter both
denominators as negatives only, never as anchors or positives, scaled by
``background_weight``. In the class-averaged SupCon they form one more class (so a weight of
1 gives the background as much say as any object class); in the instance term each one is
a negative like another object, times the weight. A detector has to reject background at
every position, and without these negatives the loss never asks the features to tell an
object from its surroundings.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def _anchor_mean(per_anchor: Tensor, weights: Tensor, valid: Tensor) -> Tensor:
    """Weighted mean over the anchors that have a positive; 0 (with a graph) if none."""
    w = weights * valid
    return (per_anchor * w).sum() / w.sum().clamp_min(1e-12)


def instance_info_nce(
    z: Tensor,
    instances: Tensor,
    weights: Tensor | None = None,
    temperature: float = 0.1,
    memory: Tensor | None = None,
    background: Tensor | None = None,
    background_weight: float = 1.0,
) -> Tensor:
    """Self-supervised term: an object's other embeddings against everything else.

    Args:
        z: ``[N, d]`` unit embeddings.
        instances: ``[N]`` object ids; equal ids are positives.
        weights: ``[N]`` anchor weights (the IoU of a jittered box), default 1.
        temperature: Softmax temperature.
        memory: ``[M, d]`` unit embeddings of earlier batches, negatives only.
        background: ``[B, d]`` unit embeddings of background boxes, negatives only.
        background_weight: Each background negative counts this many times.
    """
    n = z.shape[0]
    weights = z.new_ones(n) if weights is None else weights.to(z.dtype)
    if n < 2:
        return z.sum() * 0
    cand = z if memory is None or memory.shape[0] == 0 else torch.cat([z, memory.to(z)])
    logits = z @ cand.T / temperature
    eye = torch.eye(n, cand.shape[0], dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(eye, float('-inf'))
    denom = torch.logsumexp(logits, dim=1, keepdim=True)
    if background is not None and background.shape[0] > 0 and background_weight > 0:
        bg = z @ background.to(z).T / temperature + math.log(background_weight)
        denom = torch.logaddexp(denom, torch.logsumexp(bg, dim=1, keepdim=True))
    log_prob = logits - denom
    pos = torch.zeros_like(eye)
    pos[:, :n] = (instances[:, None] == instances[None, :]) & ~eye[:, :n]
    n_pos = pos.sum(dim=1)
    per_anchor = -(log_prob.masked_fill(~pos, 0.0)).sum(dim=1) / n_pos.clamp_min(1)
    return _anchor_mean(per_anchor, weights, n_pos > 0)


def class_averaged_supcon(
    z: Tensor,
    labels: Tensor,
    weights: Tensor | None = None,
    temperature: float = 0.1,
    memory: Tensor | None = None,
    memory_labels: Tensor | None = None,
    class_averaging: bool = True,
    background: Tensor | None = None,
    background_weight: float = 1.0,
) -> Tensor:
    """Supervised term: an object's class against the other classes.

    A label below 0 marks an embedding without a usable class (a held-out class): it is
    no anchor, no positive and no negative here.

    Args:
        z: ``[N, d]`` unit embeddings.
        labels: ``[N]`` class ids, negative = no class.
        weights: ``[N]`` anchor weights, default 1.
        temperature: Softmax temperature.
        memory, memory_labels: Embeddings and classes of earlier batches; they are
            positives and negatives, never anchors.
        class_averaging: Average each class in the denominator (BCL). Off: plain SupCon.
        background: ``[B, d]`` unit embeddings of background boxes: negatives of every
            anchor, averaged as one class when ``class_averaging`` is on.
        background_weight: Weight of that class (or of each background box without
            class averaging) in the denominator.
    """
    n = z.shape[0]
    weights = z.new_ones(n) if weights is None else weights.to(z.dtype)
    if n < 2:
        return z.sum() * 0
    cand, cand_labels = z, labels
    if memory is not None and memory.shape[0] > 0:
        cand = torch.cat([z, memory.to(z)])
        cand_labels = torch.cat([labels, memory_labels.to(labels)])
    sim = z @ cand.T / temperature
    eye = torch.eye(n, cand.shape[0], dtype=torch.bool, device=z.device)
    usable = (cand_labels >= 0)[None, :] & ~eye
    same_class = labels[:, None] == cand_labels[None, :]
    same = same_class & usable
    terms = sim
    if class_averaging and (cand_labels >= 0).any():
        counts = torch.bincount(cand_labels[cand_labels >= 0]).to(z.dtype)
        # Members of each candidate's class as this anchor sees them: itself left out.
        members = counts[cand_labels.clamp_min(0)][None, :] - same_class.to(z.dtype)
        terms = sim - torch.log(members.clamp_min(1.0))
    # An anchor with no usable candidate gets a harmless row (it is no anchor below).
    has_any = usable.any(dim=1, keepdim=True)
    terms = torch.where(has_any, terms.masked_fill(~usable, float('-inf')), torch.zeros_like(sim))
    denom = torch.logsumexp(terms, dim=1, keepdim=True)
    if background is not None and background.shape[0] > 0 and background_weight > 0:
        bg = z @ background.to(z).T / temperature + math.log(background_weight)
        if class_averaging:
            bg = bg - math.log(background.shape[0])
        bg_term = torch.logsumexp(bg, dim=1, keepdim=True)
        denom = torch.where(has_any, torch.logaddexp(denom, bg_term), denom)
    # The positives keep their plain similarity in the numerator.
    log_prob = sim - denom
    n_pos = same.sum(dim=1)
    per_anchor = -(log_prob.masked_fill(~same, 0.0)).sum(dim=1) / n_pos.clamp_min(1)
    valid = (n_pos > 0) & (labels >= 0)
    per_anchor = torch.where(valid, per_anchor, torch.zeros_like(per_anchor))
    return _anchor_mean(per_anchor, weights, valid)


@torch.no_grad()
def effective_rank(x: Tensor) -> Tensor:
    """``exp`` of the entropy of the normalised singular values of the centred ``[N, D]``.

    A collapsed embedding has a rank near 1; GUIDE.md asks to watch it.
    """
    if x.shape[0] < 2:
        return x.new_tensor(float('nan'))
    s = torch.linalg.svdvals((x - x.mean(dim=0, keepdim=True)).double())
    p = s / s.sum().clamp_min(1e-12)
    entropy = -(p * torch.log(p.clamp_min(1e-12))).sum()
    return x.new_tensor(math.exp(float(entropy)))


@torch.no_grad()
def background_cosine(x: Tensor, background: Tensor) -> Tensor:
    """Mean cosine of unit ``x`` (objects) with unit ``background`` vectors."""
    if x.shape[0] == 0 or background.shape[0] == 0:
        return x.new_tensor(float('nan'))
    return (x @ background.to(x).T).mean()


@torch.no_grad()
def class_cosines(x: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
    """Mean cosine of unit ``x`` between two objects of one class, and of two classes."""
    nan = x.new_tensor(float('nan'))
    keep = labels >= 0
    x, labels = x[keep], labels[keep]
    if x.shape[0] < 2:
        return nan, nan
    cos = x @ x.T
    same = labels[:, None] == labels[None, :]
    off = ~torch.eye(len(x), dtype=torch.bool, device=x.device)
    same_pairs, other_pairs = same & off, ~same
    return (
        cos[same_pairs].mean() if same_pairs.any() else nan,
        cos[other_pairs].mean() if other_pairs.any() else nan,
    )
