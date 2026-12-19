# Copyright (c) OpenMMLab. All rights reserved.
"""Preference objectives on a dense detector: one per ablation arm of the guide.

All of them take plain tensors so they can be unit-tested without a model. ``margin`` is
the log-ratio difference of a pair (``dpo_margin``); weights are per-pair telemetry
weights.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from mmrotate.structures.bbox import rbbox_overlaps

from .assign import PairBatch
from .likelihood import (
    PairTerms,
    loc_log_prob,
    rnwd_log_prob,
    rnwd_similarity,
    zoom_aware_c_pair,
)
from .schema import PAIR_ADD, PAIR_DELETE, PAIR_EDIT, PAIR_RELABEL


def _weighted_mean(value: Tensor, weight: Tensor) -> Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1.0)


def _pt_wmean(value: Tensor, weight: Tensor) -> Tensor:
    return (value * weight).sum(1) / weight.sum(1).clamp_min(1e-6)


def exact_bernoulli_kl(z_theta: Tensor, z_ref: Tensor) -> Tensor:
    """Closed-form per-point ``KL(Bern(sigma(z_theta)) || Bern(sigma(z_ref)))``.

    Zero Monte Carlo variance; used as the exact KL anchor ``z0`` in Exact-KL KTO.
    """
    p = torch.sigmoid(z_theta).clamp(1e-6, 1.0 - 1e-6)
    log_p = F.logsigmoid(z_theta)
    log_1mp = F.logsigmoid(-z_theta)
    log_q = F.logsigmoid(z_ref)
    log_1mq = F.logsigmoid(-z_ref)
    return (p * (log_p - log_q) + (1.0 - p) * (log_1mp - log_1mq)).clamp_min(0.0)


def rnwd_sft_loss(
    pred_boxes: Tensor,
    target_boxes: Tensor,
    weights: Tensor,
    *,
    c0: float = 0.5,
    s: float = 0.25,
    eps: float = 1e-4,
) -> Tensor:
    """Weighted sum of ``1 - R-NWD(pred, target)`` for SFT positive priors (Arm B3).

    Uses box-adaptive scale ``C = c0 * sqrt(w_t * h_t)`` (detached). Supplies smooth,
    non-vanishing gradients on tiny rotated boxes where ``RotatedIoU == 0``.
    """
    if pred_boxes.numel() == 0:
        return pred_boxes.sum() * 0
    c_scale = zoom_aware_c_pair(target_boxes, None, c0=c0, sigma_screen=0.0)
    loss = 1.0 - rnwd_similarity(pred_boxes, target_boxes, c_scale, s=s, eps=eps)
    return (loss * weights).sum()


def dpo_margin(student: PairTerms, reference: PairTerms) -> Tensor:
    """``(log pi(chosen) - log pi_ref(chosen)) - (log pi(rejected) - log pi_ref(rejected))``."""
    return (student.chosen - reference.chosen) - (student.rejected - reference.rejected)


def dpo(margin: Tensor, weight: Tensor, beta: float) -> Tensor:
    """Box-level DPO: ``-log sigmoid(beta * margin)`` per pair."""
    return _weighted_mean(-F.logsigmoid(beta * margin), weight)


def ipo(margin: Tensor, weight: Tensor, target_margin: float = 0.5) -> Tensor:
    """IPO: squared distance of the log-ratio margin to an explicit target ``target_margin``.

    Decouples the target margin from DPO's temperature ``beta`` (fixing the inverted
    ``1 / (2 * beta)`` scaling where small ``beta`` created huge margins).
    """
    return _weighted_mean((margin - target_margin).pow(2), weight)


def set_dpo(margin: Tensor, weight: Tensor, img_idx: Tensor, num_imgs: int, beta: float) -> Tensor:
    """Set-level DPO: one sigmoid over the summed pair margins of each image."""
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
    z0: str = 'exact_kl',
    delete_as: str = 'undesirable',
    kl_anchor: Tensor | None = None,
) -> Tensor:
    """KTO: every box is judged on its own, desirable or undesirable.

    Desirable: the chosen side of an edit (localization-only when decoupled) / add /
    relabel. Undesirable: the rejected side of an edit (localization-only), relabel
    (class-only), or deletion (class-only). ``delete_as='background'`` instead treats
    "background at the deleted box's points" as desirable.

    ``z0`` selects the KL reference point:
    * ``'exact_kl'`` (recommended): uses the detached closed-form Bernoulli KL anchor
      ``kl_anchor`` (falls back to 0 when not supplied).
    * ``'zero'``: fixed 0.
    * ``'batch_mean'``: detached mean desirable log-ratio, floored at 0.
    """
    r_chosen = torch.where(
        types == PAIR_EDIT,
        student.w_loc - reference.w_loc,
        student.chosen - reference.chosen,
    )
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

    if z0 == 'exact_kl':
        ref_point = (
            kl_anchor.detach().clamp_min(0) if kl_anchor is not None else r_chosen.new_zeros(())
        )
    elif z0 == 'batch_mean' and desirable.any():
        ref_point = r_chosen[desirable].mean().detach().clamp_min(0)
    elif z0 in ('zero', 'batch_mean'):
        ref_point = r_chosen.new_zeros(())
    else:
        raise ValueError(f'unknown z0 {z0!r}')
    v_d = lambda_d * torch.sigmoid(beta * (ref_point - r_chosen))
    v_u = lambda_u * torch.sigmoid(beta * (r_rej - ref_point))
    w_d, w_u = weight * desirable, weight * undesirable
    return ((v_d * w_d).sum() + (v_u * w_u).sum()) / (w_d.sum() + w_u.sum()).clamp_min(1.0)


def decoupled_pref_losses(
    logits: Tensor,
    boxes: Tensor,
    ref_logits: Tensor,
    ref_boxes: Tensor,
    pairs: PairBatch,
    *,
    beta_loc: float = 2.0,
    beta_cls: float = 0.3,
    ipo_margin: float = 0.5,
    edit_loss_type: str = 'ipo',
    unpaired_loss_type: str = 'kto',
    lambda_edit: float = 0.5,
    lambda_cls_pref: float = 0.5,
    kto_lambda_d: float = 1.0,
    kto_lambda_u: float = 1.0,
    c0: float = 0.5,
    sigma_screen: float = 2.0,
    s: float = 0.25,
    eps: float = 1e-4,
) -> dict[str, Tensor]:
    """Decoupled R-NWD localization + Exact-KL KTO / Exact-Bernoulli classification losses.

    Implements the audited architecture (Section 4.1 of the guide):
    * **Edits (0):** localization-only zoom-aware R-NWD IPO or DPO (preserves QFL
      calibration, eliminates overshoot via the W2 triangle inequality).
    * **Deletions (1) & Additions (2):** classification-only Exact-KL KTO (zero-variance
      closed-form Bernoulli KL anchor ``z0``) or Paired-BG DPO (eliminates repulsive
      box-sliding and recall gradient starvation).
    * **Relabels (3):** classification-only exact independent-Bernoulli DPO with margin
      ``beta_cls * [(z_new - z_old) - (z_new_ref - z_old_ref)]``.
    """
    if edit_loss_type not in ('ipo', 'dpo'):
        raise ValueError(f'unknown edit_loss_type {edit_loss_type!r}; expected "ipo" or "dpo"')
    if unpaired_loss_type not in ('kto', 'dpo'):
        raise ValueError(
            f'unknown unpaired_loss_type {unpaired_loss_type!r}; expected "kto" or "dpo"'
        )

    zero = logits.sum() * 0.0
    if pairs.num_pairs == 0:
        return dict(loss_pref_edit=zero, loss_pref_cls=zero)

    b_idx = pairs.img_idx[:, None]
    z = logits[b_idx, pairs.pt_idx]
    z_r = ref_logits[b_idx, pairs.pt_idx]
    bx = boxes[b_idx, pairs.pt_idx]
    bx_r = ref_boxes[b_idx, pairs.pt_idx]
    pt_weight = pairs.pt_w * pairs.pt_mask
    ptype = pairs.types
    w_pair = pairs.weights
    out: dict[str, Tensor] = dict(pref_pairs=logits.new_tensor(float(pairs.num_pairs)))

    # 1. EDITS: Localization-only zoom-aware R-NWD IPO or DPO
    is_edit = ptype == PAIR_EDIT
    if is_edit.any():
        zoom_e = pairs.zoom_edit[is_edit] if pairs.zoom_edit is not None else None
        c_pair = zoom_aware_c_pair(pairs.box_w[is_edit], zoom_e, c0=c0, sigma_screen=sigma_screen)[
            :, None
        ]
        bw_e = pairs.box_w[is_edit][:, None, :]
        bl_e = pairs.box_l[is_edit][:, None, :]
        we_pt = pt_weight[is_edit]

        lw_e = _pt_wmean(rnwd_log_prob(bx[is_edit], bw_e, c_pair, s=s, eps=eps), we_pt)
        ll_e = _pt_wmean(rnwd_log_prob(bx[is_edit], bl_e, c_pair, s=s, eps=eps), we_pt)
        with torch.no_grad():
            lw_er = _pt_wmean(rnwd_log_prob(bx_r[is_edit], bw_e, c_pair, s=s, eps=eps), we_pt)
            ll_er = _pt_wmean(rnwd_log_prob(bx_r[is_edit], bl_e, c_pair, s=s, eps=eps), we_pt)

        delta_loc = (lw_e - lw_er) - (ll_e - ll_er)
        if edit_loss_type == 'ipo':
            per_edit = (delta_loc - ipo_margin).square()
        else:
            per_edit = -F.logsigmoid(beta_loc * delta_loc)

        out['loss_pref_edit'] = lambda_edit * _weighted_mean(per_edit, w_pair[is_edit])
        out['pref_edit_acc'] = (delta_loc > 0).float().mean().detach()
        out['pref_edit_chosen_drift'] = (lw_e - lw_er).mean().detach()
    else:
        out['loss_pref_edit'] = zero

    # 2. DELETIONS, ADDITIONS, RELABELS: Classification-only
    cls_terms: list[Tensor] = []
    cls_weights: list[Tensor] = []
    is_del = ptype == PAIR_DELETE
    is_add = ptype == PAIR_ADD

    def gather_cls(z_sub: Tensor, cls_ids: Tensor) -> Tensor:
        return z_sub.gather(
            -1, cls_ids.clamp_min(0)[:, None, None].expand(-1, z_sub.size(1), 1)
        ).squeeze(-1)

    if unpaired_loss_type == 'kto' and (is_del | is_add).any():
        u_mask = is_del | is_add
        cls_u = torch.where(is_del[u_mask], pairs.cls_l[u_mask], pairs.cls_w[u_mask])
        zu = gather_cls(z[u_mask], cls_u)
        zur = gather_cls(z_r[u_mask], cls_u)
        wu_pt = pt_weight[u_mask]

        # Exact closed-form Bernoulli KL anchor (zero MC variance, stop-gradient)
        z0 = _pt_wmean(exact_bernoulli_kl(zu, zur), wu_pt).mean().detach()
        out['pref_kto_kl_z0'] = z0

        r_u = _pt_wmean(F.logsigmoid(zu) - F.logsigmoid(zur), wu_pt)
        del_sub = is_del[u_mask]
        kto_loss = torch.where(
            del_sub,
            kto_lambda_u * torch.sigmoid(beta_cls * (r_u - z0)),
            kto_lambda_d * torch.sigmoid(beta_cls * (z0 - r_u)),
        )
        cls_terms.append(kto_loss)
        cls_weights.append(w_pair[u_mask])
    else:
        if is_del.any():
            zl = gather_cls(z[is_del], pairs.cls_l[is_del])
            zlr = gather_cls(z_r[is_del], pairs.cls_l[is_del])
            h_del = -beta_cls * _pt_wmean(zl - zlr, pt_weight[is_del])
            cls_terms.append(-F.logsigmoid(h_del))
            cls_weights.append(w_pair[is_del])
        if is_add.any():
            zw = gather_cls(z[is_add], pairs.cls_w[is_add])
            zwr = gather_cls(z_r[is_add], pairs.cls_w[is_add])
            h_add = beta_cls * _pt_wmean(zw - zwr, pt_weight[is_add])
            cls_terms.append(-F.logsigmoid(h_add))
            cls_weights.append(w_pair[is_add])

    # 3. RELABELS: Exact Independent-Bernoulli DPO margin
    is_rel = ptype == PAIR_RELABEL
    if is_rel.any():
        zn = gather_cls(z[is_rel], pairs.cls_w[is_rel])
        zo = gather_cls(z[is_rel], pairs.cls_l[is_rel])
        znr = gather_cls(z_r[is_rel], pairs.cls_w[is_rel])
        zor = gather_cls(z_r[is_rel], pairs.cls_l[is_rel])
        h_rel = beta_cls * _pt_wmean((zn - zo) - (znr - zor), pt_weight[is_rel])
        cls_terms.append(-F.logsigmoid(h_rel))
        cls_weights.append(w_pair[is_rel])
        out['pref_relabel_acc'] = (h_rel > 0).float().mean().detach()

    if cls_terms:
        out['loss_pref_cls'] = lambda_cls_pref * _weighted_mean(
            torch.cat(cls_terms), torch.cat(cls_weights)
        )
    else:
        out['loss_pref_cls'] = zero

    return out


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
    """Distillation: ``KL(sigmoid(ref) || sigmoid(student))`` summed over classes.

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
    loc_type: str = 'rnwd',
    c0: float = 0.5,
    s: float = 0.25,
    eps: float = 1e-4,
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
    """
    with torch.no_grad():
        best, cls = logits.sigmoid().max(-1)
        top = best.topk(min(num_candidates, best.numel())).indices
        cls = cls[top]
        base = boxes[top].detach().clone()
        base[:, 2:4] = base[:, 2:4].clamp_min(1.0)
        eps_n = torch.randn(
            (top.numel(), num_samples, 5), generator=generator, device=boxes.device
        ).to(boxes.dtype)
        scale = torch.sqrt(base[:, 2] * base[:, 3])[:, None]
        samples = torch.stack(
            [
                base[:, None, 0] + noise * scale * eps_n[..., 0],
                base[:, None, 1] + noise * scale * eps_n[..., 1],
                base[:, None, 2] * torch.exp(noise * eps_n[..., 2]),
                base[:, None, 3] * torch.exp(noise * eps_n[..., 3]),
                base[:, None, 4] + noise * eps_n[..., 4],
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
        if loc_type == 'rnwd':
            c_pair = zoom_aware_c_pair(samples[good], None, c0=c0, sigma_screen=0.0)
            log_q = rnwd_log_prob(pred, samples[good], c_pair, s=s, eps=eps)
        else:
            gauss_kw = {
                key: val
                for key, val in loc_kw.items()
                if key in ('alpha', 'sigma_s', 'kappa', 'size_space', 'huber_delta')
            }
            log_q = loc_log_prob(pred, samples[good], **gauss_kw)
        loss_loc = -(sample_w[good] * log_q).sum(1).mean()
    z = logits[top, cls]
    loss_score = -(z.sigmoid() * reward).mean() + zero
    return loss_loc, loss_score
