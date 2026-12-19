# Copyright (c) OpenMMLab. All rights reserved.
"""Rotated RTMDet head with decoupled R-NWD / Exact-KL KTO preference terms on top of SFT."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
from mmdet.utils import reduce_mean
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.models.dense_heads import RotatedRTMDetSepBNHead
from mmrotate.registry import MODELS
from mmrotate.structures.bbox import RotatedBoxes, distance2obb

from . import objectives
from .assign import PairBatch, build_pair_batch
from .likelihood import pair_log_probs
from .schema import KIND_DELETED, KIND_IGNORE, PAIR_ADD, PAIR_DELETE, PAIR_EDIT

PAIRED_OBJECTIVES = ('decoupled', 'dpo', 'ipo', 'kto', 'set_dpo')
OBJECTIVES = ('none', 'rank', 'rwr', *PAIRED_OBJECTIVES)
DEFAULT_PREF = dict(
    objective='none',
    beta=0.3,
    beta_loc=2.0,
    beta_cls=0.3,
    ipo_margin=0.5,
    edit_loss_type='ipo',  # 'ipo' or 'dpo' (used when objective='decoupled')
    unpaired_loss_type='kto',  # 'kto' or 'dpo' (used when objective='decoupled')
    loss_weight=0.5,
    lambda_edit=0.5,
    lambda_cls_pref=0.5,
    rnwd_sft_weight=0.0,  # > 0 adds auxiliary (1 - R-NWD) loss on SFT positives (Arm B3)
    hard_negative_weight=1.0,
    ignore_weight=0.0,
    distill_weight=0.0,
    assign_mode='rnwd',  # 'rnwd' (tiny-object safe) or 'assigner' (legacy)
    max_points=8,
    affinity_thr=0.15,
    weight_floor=0.1,
    decoupled=True,
    delete_loc=False,
    loc=dict(
        type='rnwd',  # 'rnwd' (recommended) or 'gaussian' (legacy ablation)
        c0=0.5,
        sigma_screen=2.0,
        s=0.25,
        eps=1e-4,
        alpha=0.1,
        sigma_s=0.1,
        kappa=4.0,
        size_space='linear',
        huber_delta=3.0,
    ),
    kto=dict(lambda_d=1.0, lambda_u=1.0, z0='exact_kl', delete_as='undesirable'),
    rwr=dict(
        num_candidates=128,
        num_samples=4,
        noise=0.1,
        tau=0.2,
        iou_thr=0.3,
        fp_penalty=0.5,
        del_penalty=1.0,
        score_weight=1.0,
    ),
)


def _as_rboxes(boxes: object) -> RotatedBoxes:
    return boxes if isinstance(boxes, RotatedBoxes) else RotatedBoxes(boxes)


@MODELS.register_module()
class PrefRotatedRTMDetSepBNHead(RotatedRTMDetSepBNHead):
    """``RotatedRTMDetSepBNHead`` trained from annotator feedback.

    The loss is the parent's SFT loss on the approved boxes (the anchor every arm keeps,
    with explicit unviewed-mask and ignore-box negative zeroing) plus what ``pref``
    switches on. It adds no parameter, so a checkpoint is interchangeable with the parent
    head's.

    Args:
        pref: Overrides of ``DEFAULT_PREF``:

            * ``objective``: ``none`` (SFT / hard-neg / R-NWD SFT / distill),
              ``rank`` (B4), ``decoupled`` (recommended R-NWD IPO + Exact-KL KTO +
              Exact-Bernoulli relabels), ``dpo``, ``ipo``, ``kto``, ``set_dpo``, ``rwr``.
            * ``beta``, ``beta_loc``, ``beta_cls``, ``ipo_margin``: temperatures and
              explicit IPO target margin (decoupled from ``beta``).
            * ``edit_loss_type`` (``'ipo'`` / ``'dpo'``), ``unpaired_loss_type``
              (``'kto'`` / ``'dpo'``), ``lambda_edit``, ``lambda_cls_pref``: controls
              for ``objective='decoupled'``.
            * ``rnwd_sft_weight``: auxiliary ``(1 - R-NWD)`` SFT loss on positive priors.
            * ``hard_negative_weight``: classification weight of background points
              inside a deleted AI box (1 = plain SFT, > 1 = arm B2).
            * ``ignore_weight``: the same inside an undecided box (0 = no loss).
            * ``distill_weight``: weight of KL to the reference outside pair/ignore areas.
            * ``assign_mode`` (``'rnwd'`` / ``'assigner'``), ``max_points``,
              ``affinity_thr``, ``weight_floor``: frozen reference point assignment.
            * ``decoupled``: enforce head decoupling (loc-only edits, cls-only deletions
              and additions, exact independent-Bernoulli relabels).
            * ``delete_loc``: also score localisation of a deleted box (off by default).
            * ``loc``, ``kto``, ``rwr``: options of localization energy, KTO, and RWR.
    """

    def __init__(self, *args: object, pref: dict | None = None, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        cfg = copy.deepcopy(DEFAULT_PREF)
        for key, value in dict(pref or {}).items():
            if key not in cfg:
                raise KeyError(f'unknown pref option {key!r}; known: {sorted(cfg)}')
            if isinstance(cfg[key], dict):
                cfg[key].update(dict(value))
            else:
                cfg[key] = value
        if cfg['objective'] not in OBJECTIVES:
            raise ValueError(f'pref.objective must be one of {OBJECTIVES}')
        self.pref = cfg
        self._sft_rnwd_accum: list[tuple[Tensor, Tensor]] | None = None

    @property
    def needs_reference(self) -> bool:
        """Whether the loss needs the outputs of a frozen reference model."""
        return self.pref['objective'] in PAIRED_OBJECTIVES or self.pref['distill_weight'] > 0

    def flatten_and_decode(
        self,
        cls_scores: Sequence[Tensor],
        bbox_preds: Sequence[Tensor],
        angle_preds: Sequence[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Head outputs as ``(B, N, C)`` logits, ``(B, N, 5)`` boxes, ``(N, 4)`` priors.

        Same order and decoding as ``loss_by_feat``, in fp32. Respects the head's own
        ``exp_on_reg`` and stride scaling already applied in ``forward``.
        """
        num_imgs = cls_scores[0].size(0)
        sizes = [c.shape[-2:] for c in cls_scores]
        mlvl_priors = self.prior_generator.grid_priors(
            sizes, device=cls_scores[0].device, with_stride=True
        )
        logits = torch.cat(
            [
                c.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.cls_out_channels)
                for c in cls_scores
            ],
            1,
        ).float()
        boxes = []
        for priors, bbox_pred, angle_pred in zip(mlvl_priors, bbox_preds, angle_preds, strict=True):
            dist = bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4).float()
            angle = angle_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1, self.angle_coder.encode_size
            )
            angle = self.angle_coder.decode(angle.float(), keepdim=True)
            boxes.append(
                distance2obb(
                    priors.float(), torch.cat([dist, angle], -1), angle_version=self.angle_version
                )
            )
        return logits, torch.cat(boxes, 1), torch.cat(mlvl_priors).float()

    def _get_targets_single(
        self,
        cls_scores: Tensor,
        bbox_preds: Tensor,
        flat_anchors: Tensor,
        valid_flags: Tensor,
        gt_instances: InstanceData,
        img_meta: dict,
        gt_instances_ignore: InstanceData | None = None,
        unmap_outputs: bool = True,
    ) -> tuple:
        """Parent targets, with background priors in unviewed/ignore/deleted areas masked.

        ``DynamicSoftLabelAssigner`` never reads ``gt_instances_ignore``; here we
        explicitly zero out ``label_weights`` for background priors inside:
        1. spatial ``unviewed_mask`` (arbitrary non-rectangular viewport complement), and
        2. box-shaped ``gt_instances_ignore`` (``KIND_IGNORE`` -> ``ignore_weight``,
           ``KIND_DELETED`` -> ``hard_negative_weight``).
        """
        out = super()._get_targets_single(
            cls_scores,
            bbox_preds,
            flat_anchors,
            valid_flags,
            gt_instances,
            img_meta,
            gt_instances_ignore,
            unmap_outputs,
        )
        if out[0] is None:
            return out
        anchors, labels, label_weights, *rest = out
        background = labels == self.num_classes

        unviewed_mask = img_meta.get('unviewed_mask')
        if unviewed_mask is not None:
            mask = unviewed_mask.to(anchors.device)
            if mask.ndim == 3:
                mask = mask[0]
            h, w = mask.shape[-2], mask.shape[-1]
            pts = anchors[:, :2]
            xs = pts[:, 0].round().long()
            ys = pts[:, 1].round().long()
            in_bounds = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            is_unviewed = torch.zeros_like(in_bounds)
            if in_bounds.any():
                is_unviewed[in_bounds] = mask[ys[in_bounds], xs[in_bounds]] > 0
            label_weights = torch.where(
                is_unviewed & background, torch.zeros_like(label_weights), label_weights
            )

        if gt_instances_ignore is not None and len(gt_instances_ignore) > 0:
            boxes = _as_rboxes(gt_instances_ignore.bboxes)
            kinds = getattr(gt_instances_ignore, 'kinds', None)
            if kinds is None:
                kinds = labels.new_full((len(boxes),), KIND_IGNORE)
            inside = boxes.find_inside_points(anchors[:, :2])
            for kind, key in (
                (KIND_IGNORE, 'ignore_weight'),
                (KIND_DELETED, 'hard_negative_weight'),
            ):
                hit = inside[:, kinds == kind].any(1) & background
                label_weights = torch.where(hit, label_weights * self.pref[key], label_weights)

        return (anchors, labels, label_weights, *rest)

    def loss_by_feat_single(
        self,
        cls_score: Tensor,
        bbox_pred: Tensor,
        angle_pred: Tensor,
        labels: Tensor,
        label_weights: Tensor,
        bbox_targets: Tensor,
        assign_metrics: Tensor,
        stride: list[int],
    ) -> tuple:
        out = super().loss_by_feat_single(
            cls_score,
            bbox_pred,
            angle_pred,
            labels,
            label_weights,
            bbox_targets,
            assign_metrics,
            stride,
        )
        if self._sft_rnwd_accum is not None and not self.use_hbbox_loss:
            flat_labels = labels.reshape(-1)
            pos_inds = ((flat_labels >= 0) & (flat_labels < self.num_classes)).nonzero().squeeze(1)
            if pos_inds.numel() > 0:
                pos_pred = bbox_pred.reshape(-1, 5)[pos_inds].float()
                pos_tgt = bbox_targets.reshape(-1, 5)[pos_inds].float()
                pos_w = assign_metrics.reshape(-1)[pos_inds].float()
                loc_cfg = self.pref['loc']
                rnwd_sum = objectives.rnwd_sft_loss(
                    pos_pred,
                    pos_tgt,
                    pos_w,
                    c0=loc_cfg['c0'],
                    s=loc_cfg['s'],
                    eps=loc_cfg['eps'],
                )
                self._sft_rnwd_accum.append((rnwd_sum, pos_w.sum()))
            else:
                zero = bbox_pred.sum() * 0.0
                self._sft_rnwd_accum.append((zero, bbox_targets.new_tensor(0.0)))
        return out

    def _mask_unreviewed(
        self, cls_scores: Sequence[Tensor], batch_img_metas: list[dict]
    ) -> Sequence[Tensor]:
        """Stop the SFT classification gradient on classes nobody reviewed."""
        mask = cls_scores[0].new_ones((len(batch_img_metas), self.cls_out_channels), dtype=bool)
        for i, meta in enumerate(batch_img_metas):
            reviewed = meta.get('reviewed_classes')
            if reviewed is not None:
                mask[i] = False
                mask[i, list(reviewed)] = True
        if mask.all():
            return cls_scores
        mask = mask[:, :, None, None]
        return [torch.where(mask, c, c.detach()) for c in cls_scores]

    def loss_by_feat(
        self,
        cls_scores: Sequence[Tensor],
        bbox_preds: Sequence[Tensor],
        angle_preds: Sequence[Tensor],
        batch_gt_instances: list[InstanceData],
        batch_img_metas: list[dict],
        batch_gt_instances_ignore: list[InstanceData] | None = None,
        *,
        ref_outs: tuple | None = None,
        batch_pref_instances: list[InstanceData | None] | None = None,
        unviewed_masks: list[Tensor | None] | None = None,
    ) -> dict:
        """SFT loss on the approved boxes plus the configured preference terms.

        Values whose key has no ``loss`` in it are logged, not optimised.
        """
        metas = batch_img_metas
        if unviewed_masks is not None and any(m is not None for m in unviewed_masks):
            metas = [
                {**meta, 'unviewed_mask': u_mask} if u_mask is not None else meta
                for meta, u_mask in zip(batch_img_metas, unviewed_masks, strict=True)
            ]

        rnwd_sft_weight = float(self.pref['rnwd_sft_weight'])
        self._sft_rnwd_accum = [] if rnwd_sft_weight > 0 else None
        try:
            losses = super().loss_by_feat(
                self._mask_unreviewed(cls_scores, metas),
                bbox_preds,
                angle_preds,
                batch_gt_instances,
                metas,
                batch_gt_instances_ignore,
            )
            if self._sft_rnwd_accum:
                loss_sum = sum(item[0] for item in self._sft_rnwd_accum)
                weight_sum = sum(item[1] for item in self._sft_rnwd_accum)
                avg_factor = reduce_mean(weight_sum).clamp_(min=1.0).item()
                losses['loss_sft_rnwd'] = rnwd_sft_weight * loss_sum / avg_factor
        finally:
            self._sft_rnwd_accum = None

        objective = self.pref['objective']
        if objective == 'none' and self.pref['distill_weight'] <= 0:
            return losses
        if self.needs_reference and ref_outs is None:
            raise RuntimeError(
                f'pref.objective={objective!r} needs reference outputs: use PrefRTMDet'
            )
        prefs = batch_pref_instances or [None] * len(batch_img_metas)
        ignores = batch_gt_instances_ignore or [None] * len(batch_img_metas)
        loc_cfg = self.pref['loc']
        with torch.autocast(device_type=cls_scores[0].device.type, enabled=False):
            logits, boxes, priors = self.flatten_and_decode(cls_scores, bbox_preds, angle_preds)
            ref_logits = ref_boxes = None
            if ref_outs is not None:
                with torch.no_grad():
                    ref_logits, ref_boxes, _ = self.flatten_and_decode(*ref_outs)
            if objective in PAIRED_OBJECTIVES or objective == 'rank':
                src_logits = logits.detach() if ref_logits is None else ref_logits
                src_boxes = boxes.detach() if ref_boxes is None else ref_boxes
                pairs = build_pair_batch(
                    self.assigner,
                    src_logits,
                    src_boxes,
                    priors,
                    batch_gt_instances,
                    prefs,
                    self.angle_version,
                    self.pref['max_points'],
                    self.pref['weight_floor'],
                    assign_mode=self.pref['assign_mode'],
                    affinity_thr=self.pref['affinity_thr'],
                    c0=loc_cfg['c0'],
                    sigma_screen=loc_cfg['sigma_screen'],
                    s=loc_cfg['s'],
                    eps=loc_cfg['eps'],
                )
                if objective == 'rank':
                    losses['loss_pref'] = self.pref['loss_weight'] * objectives.rank(logits, pairs)
                    losses['pref_pairs'] = logits.new_tensor(
                        float((pairs.types == PAIR_DELETE).sum())
                    )
                elif objective == 'decoupled':
                    losses.update(
                        objectives.decoupled_pref_losses(
                            logits,
                            boxes,
                            ref_logits,
                            ref_boxes,
                            pairs,
                            beta_loc=self.pref['beta_loc'],
                            beta_cls=self.pref['beta_cls'],
                            ipo_margin=self.pref['ipo_margin'],
                            edit_loss_type=self.pref['edit_loss_type'],
                            unpaired_loss_type=self.pref['unpaired_loss_type'],
                            lambda_edit=self.pref['lambda_edit'],
                            lambda_cls_pref=self.pref['lambda_cls_pref'],
                            kto_lambda_d=self.pref['kto']['lambda_d'],
                            kto_lambda_u=self.pref['kto']['lambda_u'],
                            c0=loc_cfg['c0'],
                            sigma_screen=loc_cfg['sigma_screen'],
                            s=loc_cfg['s'],
                            eps=loc_cfg['eps'],
                        )
                    )
                else:
                    losses.update(
                        self._paired_loss(logits, boxes, ref_logits, ref_boxes, pairs, len(prefs))
                    )
            elif objective == 'rwr':
                losses.update(self._rwr_loss(logits, boxes, batch_gt_instances, prefs, ignores))
            if self.pref['distill_weight'] > 0:
                mask = self._untouched(priors, prefs, ignores, unviewed_masks)
                losses['loss_distill'] = self.pref['distill_weight'] * objectives.bernoulli_kl(
                    logits, ref_logits, mask
                )
        return losses

    def _compute_exact_kto_kl(self, logits: Tensor, ref_logits: Tensor, pairs: PairBatch) -> Tensor:
        """Exact closed-form Bernoulli KL anchor ``z0`` over classification pairs."""
        is_cls = pairs.types != PAIR_EDIT
        if not is_cls.any():
            return logits.new_zeros(())
        rows = pairs.img_idx[is_cls, None]
        pts = pairs.pt_idx[is_cls]
        z = logits[rows, pts]
        z_r = ref_logits[rows, pts]
        cls_ids = torch.where(
            pairs.types[is_cls] == PAIR_DELETE,
            pairs.cls_l[is_cls],
            pairs.cls_w[is_cls],
        )
        idx = cls_ids.clamp_min(0)[:, None, None].expand(-1, z.size(1), 1)
        zu = z.gather(-1, idx).squeeze(-1)
        zur = z_r.gather(-1, idx).squeeze(-1)
        w = (pairs.pt_w * pairs.pt_mask)[is_cls]
        kl_pt = objectives.exact_bernoulli_kl(zu, zur)
        return ((kl_pt * w).sum(1) / w.sum(1).clamp_min(1e-6)).mean().detach()

    def _paired_loss(
        self,
        logits: Tensor,
        boxes: Tensor,
        ref_logits: Tensor,
        ref_boxes: Tensor,
        pairs: PairBatch,
        num_imgs: int,
    ) -> dict:
        if pairs.num_pairs == 0:
            return dict(loss_pref=logits.sum() * 0)
        cfg = self.pref
        loc_kw = dict(cfg['loc'])
        loc_type = loc_kw.pop('type', 'rnwd')
        student = pair_log_probs(
            logits,
            boxes,
            pairs,
            ref_boxes,
            cfg['delete_loc'],
            decoupled=cfg['decoupled'],
            loc_type=loc_type,
            **loc_kw,
        )
        with torch.no_grad():
            reference = pair_log_probs(
                ref_logits,
                ref_boxes,
                pairs,
                ref_boxes,
                cfg['delete_loc'],
                decoupled=cfg['decoupled'],
                loc_type=loc_type,
                **loc_kw,
            )
        margin = objectives.dpo_margin(student, reference)
        objective, beta = cfg['objective'], cfg['beta']
        extra: dict[str, Tensor] = {}
        if objective == 'dpo':
            loss = objectives.dpo(margin, pairs.weights, beta)
        elif objective == 'ipo':
            loss = objectives.ipo(margin, pairs.weights, cfg['ipo_margin'])
        elif objective == 'set_dpo':
            loss = objectives.set_dpo(margin, pairs.weights, pairs.img_idx, num_imgs, beta)
        else:
            kto_cfg = dict(cfg['kto'])
            kl_anchor = None
            if kto_cfg.get('z0') == 'exact_kl':
                kl_anchor = self._compute_exact_kto_kl(logits, ref_logits, pairs)
                extra['pref_kto_kl_z0'] = kl_anchor
            loss = objectives.kto(
                student,
                reference,
                pairs.types,
                pairs.weights,
                beta,
                kl_anchor=kl_anchor,
                **kto_cfg,
            )
        out = dict(
            loss_pref=cfg['loss_weight'] * loss,
            pref_acc=(margin > 0).float().mean().detach(),
            pref_margin=margin.mean().detach(),
            pref_pairs=logits.new_tensor(float(pairs.num_pairs)),
            **extra,
        )
        has_chosen = pairs.types != PAIR_DELETE
        if has_chosen.any():
            drift = (student.chosen - reference.chosen)[has_chosen]
            out['pref_chosen_drift'] = drift.mean().detach()
        return out

    def _rwr_loss(
        self,
        logits: Tensor,
        boxes: Tensor,
        batch_gt_instances: list[InstanceData],
        prefs: list[InstanceData | None],
        ignores: list[InstanceData | None],
    ) -> dict:
        cfg = dict(self.pref['rwr'])
        score_weight = cfg.pop('score_weight')
        loc_kw = dict(self.pref['loc'])
        loc_type = loc_kw.pop('type', 'rnwd')
        loc, score, count = logits.sum() * 0, logits.sum() * 0, 0
        for b, pref in enumerate(prefs):
            if pref is None:
                continue
            gt = batch_gt_instances[b]
            final = _as_rboxes(gt.bboxes).regularize_boxes(self.angle_version).float()
            deleted = boxes.new_zeros((0, 5))
            ignore = ignores[b]
            if ignore is not None and len(ignore) > 0 and hasattr(ignore, 'kinds'):
                deleted = _as_rboxes(ignore.bboxes).tensor[ignore.kinds == KIND_DELETED].float()
            l_loc, l_score = objectives.rwr(
                logits[b],
                boxes[b],
                final,
                gt.labels,
                deleted,
                loc_type=loc_type,
                **cfg,
                **loc_kw,
            )
            loc, score, count = loc + l_loc, score + l_score, count + 1
        count = max(count, 1)
        weight = self.pref['loss_weight']
        return dict(
            loss_pref=weight * loc / count, loss_pref_score=weight * score_weight * score / count
        )

    def _untouched(
        self,
        priors: Tensor,
        prefs: list[InstanceData | None],
        ignores: list[InstanceData | None],
        unviewed_masks: list[Tensor | None] | None = None,
    ) -> Tensor:
        """``(B, N)`` mask of points outside every pair box, ignore box, and unviewed mask."""
        mask = priors.new_ones((len(prefs), priors.size(0)), dtype=torch.bool)
        u_masks = unviewed_masks or [None] * len(prefs)
        for b, (pref, ignore, u_mask) in enumerate(zip(prefs, ignores, u_masks, strict=True)):
            touched = []
            if pref is not None and len(pref) > 0:
                touched.append(pref.chosen_bboxes[pref.types != PAIR_DELETE])
                touched.append(pref.rejected_bboxes[pref.types != PAIR_ADD])
            if ignore is not None and len(ignore) > 0:
                touched.append(_as_rboxes(ignore.bboxes).tensor)
            touched = [t.float() for t in touched if t.numel() > 0]
            if touched:
                inside = RotatedBoxes(torch.cat(touched)).find_inside_points(priors[:, :2])
                mask[b] = ~inside.any(1)
            if u_mask is not None:
                um = u_mask.to(priors.device)
                if um.ndim == 3:
                    um = um[0]
                h, w = um.shape[-2], um.shape[-1]
                xs = priors[:, 0].round().long()
                ys = priors[:, 1].round().long()
                in_b = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
                is_unv = torch.zeros_like(in_b)
                if in_b.any():
                    is_unv[in_b] = um[ys[in_b], xs[in_b]] > 0
                mask[b] = mask[b] & ~is_unv
        return mask
