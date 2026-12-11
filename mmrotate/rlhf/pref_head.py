# Copyright (c) OpenMMLab. All rights reserved.
"""Rotated RTMDet head with preference (RLHF / DPO) terms on top of its SFT loss."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.models.dense_heads import RotatedRTMDetSepBNHead
from mmrotate.registry import MODELS
from mmrotate.structures.bbox import RotatedBoxes, distance2obb

from . import objectives
from .assign import PairBatch, build_pair_batch
from .likelihood import pair_log_probs
from .schema import KIND_DELETED, KIND_IGNORE, PAIR_ADD, PAIR_DELETE

PAIRED_OBJECTIVES = ('dpo', 'ipo', 'kto', 'set_dpo')
OBJECTIVES = ('none', 'rank', 'rwr', *PAIRED_OBJECTIVES)
DEFAULT_PREF = dict(
    objective='none',
    beta=0.3,
    loss_weight=0.5,
    hard_negative_weight=1.0,
    ignore_weight=0.0,
    distill_weight=0.0,
    max_points=13,
    weight_floor=0.1,
    delete_loc=False,
    loc=dict(alpha=0.1, sigma_s=0.1, kappa=4.0, size_space='linear', huber_delta=3.0),
    kto=dict(lambda_d=1.0, lambda_u=1.0, z0='zero', delete_as='undesirable'),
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

    The loss is the parent's SFT loss on the approved boxes (the anchor every arm keeps)
    plus what ``pref`` switches on. It adds no parameter, so a checkpoint is
    interchangeable with the parent head's.

    Args:
        pref: Overrides of ``DEFAULT_PREF``:

            * ``objective``: ``none`` (SFT only, arms B1 / B2 / B3), ``rank`` (B4),
              ``dpo`` (P1), ``ipo`` (P2), ``kto`` (P3), ``set_dpo`` (P4), ``rwr`` (R1).
            * ``beta``, ``loss_weight``: temperature and weight of the objective.
            * ``hard_negative_weight``: classification weight of background points
              inside a deleted AI box (1 = plain SFT, > 1 = arm B2).
            * ``ignore_weight``: the same inside an undecided box (0 = no loss).
            * ``distill_weight``: weight of the KL to the reference outside every pair
              and ignore box (arm B3).
            * ``max_points``, ``weight_floor``: frozen point sets (``assign.py``).
            * ``delete_loc``: also score the localisation of a deleted box.
            * ``loc``, ``kto``, ``rwr``: options of ``loc_log_prob``, ``kto``, ``rwr``.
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

        Same order and decoding as ``loss_by_feat``, in fp32.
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
        """Parent targets, with background points inside ignore / deleted boxes reweighted.

        The assigner does not look at ``gt_instances_ignore``; here its boxes scale the
        classification weight of the background points they contain, by ``ignore_weight``
        (undecided boxes) or ``hard_negative_weight`` (deleted AI boxes).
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
        if out[0] is None or gt_instances_ignore is None or len(gt_instances_ignore) == 0:
            return out
        anchors, labels, label_weights, *rest = out
        boxes = _as_rboxes(gt_instances_ignore.bboxes)
        kinds = getattr(gt_instances_ignore, 'kinds', None)
        if kinds is None:
            kinds = labels.new_full((len(boxes),), KIND_IGNORE)
        inside = boxes.find_inside_points(anchors[:, :2])
        background = labels == self.num_classes
        for kind, key in ((KIND_IGNORE, 'ignore_weight'), (KIND_DELETED, 'hard_negative_weight')):
            hit = inside[:, kinds == kind].any(1) & background
            label_weights = torch.where(hit, label_weights * self.pref[key], label_weights)
        return (anchors, labels, label_weights, *rest)

    def _mask_unreviewed(
        self, cls_scores: Sequence[Tensor], batch_img_metas: list[dict]
    ) -> Sequence[Tensor]:
        """Stop the SFT classification gradient on classes nobody reviewed.

        Feedback on one prompt says nothing about the other classes of the image; their
        absence from the approved set must not train them as background.
        """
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
    ) -> dict:
        """SFT loss on the approved boxes plus the configured preference terms.

        Args:
            ref_outs: ``forward`` outputs of the frozen reference on the same batch
                (needed when ``needs_reference``).
            batch_pref_instances: Pair table per image, ``None`` for plain data.

        Values whose key has no ``loss`` in it are logged, not optimised.
        """
        losses = super().loss_by_feat(
            self._mask_unreviewed(cls_scores, batch_img_metas),
            bbox_preds,
            angle_preds,
            batch_gt_instances,
            batch_img_metas,
            batch_gt_instances_ignore,
        )
        objective = self.pref['objective']
        if objective == 'none' and self.pref['distill_weight'] <= 0:
            return losses
        if self.needs_reference and ref_outs is None:
            raise RuntimeError(
                f'pref.objective={objective!r} needs reference outputs: use PrefRTMDet'
            )
        prefs = batch_pref_instances or [None] * len(batch_img_metas)
        ignores = batch_gt_instances_ignore or [None] * len(batch_img_metas)
        with torch.autocast(device_type=cls_scores[0].device.type, enabled=False):
            logits, boxes, priors = self.flatten_and_decode(cls_scores, bbox_preds, angle_preds)
            ref_logits = ref_boxes = None
            if ref_outs is not None:
                with torch.no_grad():
                    ref_logits, ref_boxes, _ = self.flatten_and_decode(*ref_outs)
            if objective in PAIRED_OBJECTIVES or objective == 'rank':
                # Without a reference (rank) the student's own detached outputs place the points.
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
                )
                if objective == 'rank':
                    losses['loss_pref'] = self.pref['loss_weight'] * objectives.rank(logits, pairs)
                    losses['pref_pairs'] = logits.new_tensor(
                        float((pairs.types == PAIR_DELETE).sum())
                    )
                else:
                    losses.update(
                        self._paired_loss(logits, boxes, ref_logits, ref_boxes, pairs, len(prefs))
                    )
            elif objective == 'rwr':
                losses.update(self._rwr_loss(logits, boxes, batch_gt_instances, prefs, ignores))
            if self.pref['distill_weight'] > 0:
                mask = self._untouched(priors, prefs, ignores)
                losses['loss_distill'] = self.pref['distill_weight'] * objectives.bernoulli_kl(
                    logits, ref_logits, mask
                )
        return losses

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
        student = pair_log_probs(logits, boxes, pairs, ref_boxes, cfg['delete_loc'], **cfg['loc'])
        with torch.no_grad():
            reference = pair_log_probs(
                ref_logits, ref_boxes, pairs, ref_boxes, cfg['delete_loc'], **cfg['loc']
            )
        margin = objectives.dpo_margin(student, reference)
        objective, beta = cfg['objective'], cfg['beta']
        if objective == 'dpo':
            loss = objectives.dpo(margin, pairs.weights, beta)
        elif objective == 'ipo':
            loss = objectives.ipo(margin, pairs.weights, beta)
        elif objective == 'set_dpo':
            loss = objectives.set_dpo(margin, pairs.weights, pairs.img_idx, num_imgs, beta)
        else:
            loss = objectives.kto(
                student, reference, pairs.types, pairs.weights, beta, **cfg['kto']
            )
        out = dict(
            loss_pref=cfg['loss_weight'] * loss,
            # Share of pairs the student now prefers the human's way, and their mean margin.
            pref_acc=(margin > 0).float().mean().detach(),
            pref_margin=margin.mean().detach(),
            pref_pairs=logits.new_tensor(float(pairs.num_pairs)),
        )
        has_chosen = pairs.types != PAIR_DELETE
        if has_chosen.any():
            # Trending negative while pref_acc rises: likelihood displacement (overshoot).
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
                logits[b], boxes[b], final, gt.labels, deleted, **cfg, **self.pref['loc']
            )
            loc, score, count = loc + l_loc, score + l_score, count + 1
        count = max(count, 1)
        weight = self.pref['loss_weight']
        return dict(
            loss_pref=weight * loc / count, loss_pref_score=weight * score_weight * score / count
        )

    def _untouched(
        self, priors: Tensor, prefs: list[InstanceData | None], ignores: list[InstanceData | None]
    ) -> Tensor:
        """``(B, N)`` mask of the points outside every pair box and ignore box."""
        mask = priors.new_ones((len(prefs), priors.size(0)), dtype=torch.bool)
        for b, (pref, ignore) in enumerate(zip(prefs, ignores, strict=True)):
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
        return mask
