# Copyright (c) OpenMMLab. All rights reserved.
"""Losses of RiO-DETRv2.

Ported from ``engine/rtv4/rtv4_obb_criterion.py`` of https://github.com/RicePasteM/RiO-DETRv2,
which extends D-FINE and DEIM (Apache-2.0). Without the DINOv3 teacher loss, which is meant for
convolutional backbones.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from mmcv.ops import box_iou_rotated
from mmdet.utils import reduce_mean
from torch import Tensor, nn

from .distributions import angle_targets, side_targets, two_bin_cross_entropy
from .geometry import box_quality, kld_loss, to_pixels, wrap_half
from .matcher import Matches, RiOMatcher, union_matches
from .refinement import LayerOutput, RefinementHeads

DISTILL_TEMPERATURE = 5.0


class RiOLoss(nn.Module):
    """Losses on the encoder's proposals, every decoder layer and the denoising queries.

    Every output is matched on its own for the class loss. The box losses use the union of all
    matches, so objects get more than one query to learn boxes from while the class scores stay
    one-to-one.

    Args:
        num_classes (int): Object classes.
        matcher (dict, optional): :class:`RiOMatcher` arguments.
        class_weight (float): Varifocal loss with :func:`box_quality` as target.
        l1_weight (float): L1 on the normalised box; the angle the short way round.
        kld_weight (float): KLD loss.
        side_weight (float): Cross-entropy of the side distributions.
        angle_weight (float): Cross-entropy of the angle distributions.
        distill_weight (float): KL divergence from the last layer's side distributions.
        alpha (float): Weight of the negatives in the varifocal loss.
        gamma (float): Focal power of the negatives.
    """

    def __init__(
        self,
        num_classes: int,
        matcher: dict | None = None,
        class_weight: float = 1.0,
        l1_weight: float = 5.0,
        kld_weight: float = 5.0,
        side_weight: float = 0.15,
        angle_weight: float = 0.15,
        distill_weight: float = 1.5,
        alpha: float = 0.75,
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.matcher = RiOMatcher(**(matcher or {}))
        self.class_weight = class_weight
        self.l1_weight = l1_weight
        self.kld_weight = kld_weight
        self.side_weight = side_weight
        self.angle_weight = angle_weight
        self.distill_weight = distill_weight
        self.alpha = alpha
        self.gamma = gamma

    def class_loss(
        self, out: LayerOutput, matches: Matches, labels: Tensor, boxes: Tensor, avg: Tensor
    ) -> Tensor:
        """Varifocal loss: matched queries learn their box quality, the others 0."""
        target = torch.zeros_like(out.logits)
        positive = torch.zeros_like(out.logits, dtype=torch.bool)
        index = (*matches.index, labels[matches.target])
        quality = box_quality(out.boxes.detach()[matches.index], boxes[matches.target])
        target[index] = quality.to(target.dtype)
        positive[index] = True
        negative_weight = self.alpha * out.logits.detach().sigmoid().pow(self.gamma)
        weight = torch.where(positive, target, negative_weight)
        loss = F.binary_cross_entropy_with_logits(out.logits, target, weight, reduction='sum')
        return self.class_weight * loss / avg

    def box_losses(
        self,
        out: LayerOutput,
        matches: Matches,
        boxes: Tensor,
        avg: Tensor,
        heads: RefinementHeads,
        layer: int | None = None,
    ) -> dict[str, Tensor]:
        """Box losses; with ``layer`` given, also those of its distributions."""
        pred, target = out.boxes[matches.index], boxes[matches.target]
        kld = kld_loss(pred, target)
        l1 = (pred[:, :4] - target[:, :4]).abs().sum() + wrap_half(
            pred[:, 4] - target[:, 4]
        ).abs().sum()
        losses = dict(loss_l1=self.l1_weight * l1 / avg, loss_kld=self.kld_weight * kld.sum() / avg)
        if layer is None:
            return losses

        quality = 1 - kld.detach()
        left, right_weight = side_targets(
            out.side_reference[matches.index], target, heads.side_bins, heads.side_scale
        )
        logits = out.side_logits[matches.index].unflatten(-1, (4, -1))
        side = two_bin_cross_entropy(logits, left, left + 1, right_weight)
        losses['loss_side'] = self.side_weight * (side * quality[:, None]).sum() / avg

        targets = angle_targets(
            out.angle_reference[matches.index][:, 0],
            target[:, 4],
            heads.angle_bins,
            layer,
            heads.angle_contraction,
        )
        angle = two_bin_cross_entropy(out.angle_logits[matches.index], *targets)
        losses['loss_angle'] = self.angle_weight * (angle * quality).sum() / avg
        return losses

    def distill_loss(
        self, out: LayerOutput, last: LayerOutput, matches: Matches, boxes: Tensor, share: Tensor
    ) -> Tensor:
        """Pull a layer's side distributions towards those of the last layer.

        ``share`` is the weight of the matched queries in the mean of the two groups.
        """
        weight = last.logits.detach().sigmoid().amax(-1)
        matched = torch.zeros_like(weight, dtype=torch.bool)
        matched[matches.index] = True
        quality = box_quality(out.boxes.detach()[matches.index], boxes[matches.target])
        weight[matches.index] = quality.to(weight.dtype)

        t = DISTILL_TEMPERATURE
        student = (out.side_logits.unflatten(-1, (4, -1)) / t).log_softmax(-1)
        teacher = (last.side_logits.detach().unflatten(-1, (4, -1)) / t).log_softmax(-1)
        divergence = (teacher.exp() * (teacher - student)).sum(-1).mean(-1)  # mean over sides
        loss = weight * t**2 * divergence
        of_matched = (loss * matched).sum() / matched.sum().clamp(min=1)
        of_others = (loss * ~matched).sum() / (~matched).sum().clamp(min=1)
        return self.distill_weight * (share * of_matched + (1 - share) * of_others)

    def forward(
        self,
        layers: list[LayerOutput],
        first: LayerOutput,
        proposals: LayerOutput,
        gt_labels: list[Tensor],
        gt_boxes: list[Tensor],
        heads: RefinementHeads,
        dn_layers: list[LayerOutput] | None = None,
        dn_first: LayerOutput | None = None,
        dn_matches: Matches | None = None,
    ) -> dict[str, Tensor]:
        """All losses of a batch.

        Keys: the last layer has none, earlier layers have ``d<i>.``, the plain first box
        ``first.``, the proposals ``enc.`` and the sum over the denoising outputs ``dn.``.

        Args:
            layers: Outputs of the decoder layers.
            first: Plain output of the first layer.
            proposals: The encoder locations that became queries.
            gt_labels: Labels per image.
            gt_boxes: Normalised boxes per image.
            heads: Where the bins are defined.
            dn_layers: Outputs of the denoising queries.
            dn_first: Their plain output.
            dn_matches: Which of them to repair to which object.
        """
        labels, boxes = torch.cat(gt_labels), torch.cat(gt_boxes)
        num_queries = proposals.logits.size(1)
        plain = [*layers, first, proposals]
        names = [*(f'd{i}.' for i in range(len(layers) - 1)), '', 'first.', 'enc.']
        own = self.matcher(
            [(o.logits.detach(), o.boxes.detach()) for o in plain], gt_labels, gt_boxes
        )
        union = union_matches(own, num_queries, max(len(labels), 1))

        def average(count: int) -> Tensor:
            return reduce_mean(boxes.new_tensor(float(count))).clamp(min=1)

        avg_own, avg_union = average(len(labels)), average(union.image.numel())
        num_matched = boxes.new_tensor(float(union.image.numel()))
        root_matched = num_matched.sqrt()
        root_others = (len(gt_labels) * num_queries - num_matched).clamp(min=0).sqrt()
        share = root_matched / (root_matched + root_others).clamp(min=1e-6)

        losses = {}
        for i, (name, out, matches) in enumerate(zip(names, plain, own, strict=True)):
            layer = i if i < len(layers) else None
            losses[f'{name}loss_cls'] = self.class_loss(out, matches, labels, boxes, avg_own)
            for key, value in self.box_losses(out, union, boxes, avg_union, heads, layer).items():
                losses[name + key] = value
            if i < len(layers) - 1:
                losses[f'{name}loss_distill'] = self.distill_loss(
                    out, layers[-1], union, boxes, share
                )
            losses[f'{name}pos_iou'] = self._mean_iou(out, matches, boxes)
        losses['pos_per_gt'] = num_matched / avg_own

        if dn_layers is not None:
            avg = average(dn_matches.image.numel())
            total: dict[str, Tensor] = {}
            for i, out in enumerate([*dn_layers, dn_first]):
                layer = i if i < len(dn_layers) else None
                terms = self.box_losses(out, dn_matches, boxes, avg, heads, layer)
                terms['loss_cls'] = self.class_loss(out, dn_matches, labels, boxes, avg)
                if i < len(dn_layers) - 1:
                    terms['loss_distill'] = self.distill_loss(
                        out, dn_layers[-1], dn_matches, boxes, share
                    )
                for key, value in terms.items():
                    total[f'dn.{key}'] = total.get(f'dn.{key}', 0) + value
            losses.update(total)
        return losses

    @staticmethod
    @torch.no_grad()
    def _mean_iou(out: LayerOutput, matches: Matches, boxes: Tensor) -> Tensor:
        """Mean rotated IoU of the matched queries, for the log."""
        if matches.image.numel() == 0:
            return boxes.new_zeros(())
        # Any scale gives the same IoU; pixels-like sizes avoid tiny areas.
        pred = to_pixels(out.boxes[matches.index].float(), 1000.0)
        pred[:, 2:4] = pred[:, 2:4].clamp(min=1e-3)
        target = to_pixels(boxes[matches.target], 1000.0)
        return box_iou_rotated(pred, target, aligned=True).mean()
