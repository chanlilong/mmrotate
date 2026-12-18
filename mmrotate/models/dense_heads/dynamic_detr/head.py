# Copyright (c) OpenMMLab. All rights reserved.
"""Head of rotated Dynamic DETR: decoder, label assignment, losses and prediction."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from mmdet.models.dense_heads.base_dense_head import BaseDenseHead
from mmdet.models.utils import unpack_gt_instances
from mmdet.structures import SampleList
from mmdet.utils import InstanceList, reduce_mean
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.registry import MODELS, TASK_UTILS
from mmrotate.structures.bbox import RotatedBoxes

from ..rio_detr.prediction import QueryPredictionMixin
from .decoder import DynamicDecoder, normalise_boxes


@MODELS.register_module()
class RotatedDynamicDETRHead(QueryPredictionMixin, BaseDenseHead):
    """Dynamic DETR decoder with a loss on every stage.

    Every stage is assigned on its own predictions. ``train_cfg.first_assigner`` is used for
    the first stage, where all queries start from the same box and only a one-to-one matching
    spreads them out; ``train_cfg.assigner`` is used for the others.

    Differences from the paper, which are needed for soft-label assignment and rotated boxes:
    the class loss takes the IoU as its target (sigmoid scores, no "no-object" class), and the
    GIoU loss is replaced by ``loss_iou``, which must have a gradient for boxes that do not
    overlap. Box losses are averaged over the positives and not weighted by IoU: that weight
    would be 0 while the boxes are still far from the objects.

    Args:
        num_classes (int): Object classes.
        num_queries (int): Object queries. Defaults to 1000.
        channels (int): Channels of the pyramid and the queries. Defaults to 256.
        strides (Sequence[int]): Strides of the pyramid levels.
        decoder (dict, optional): Further :class:`DynamicDecoder` arguments.
        loss_cls (dict): Takes ``(logits, (labels, quality))``, e.g. ``mmdet.QualityFocalLoss``.
        loss_bbox (dict): L1 loss on ``(cx, cy, w, h)`` relative to the image.
        loss_iou (dict): Loss on rotated boxes in pixels.
        train_cfg (dict, optional): ``first_assigner`` and ``assigner``.
        test_cfg (dict, optional): ``score_thr``, ``nms_pre``, ``nms`` (None: no NMS),
            ``max_per_img``, ``min_bbox_size``.
        init_cfg (dict, optional): Initialization config.
    """

    def __init__(
        self,
        num_classes: int,
        num_queries: int = 1000,
        channels: int = 256,
        strides: Sequence[int] = (4, 8, 16, 32, 64),
        decoder: dict | None = None,
        loss_cls: dict | None = None,
        loss_bbox: dict | None = None,
        loss_iou: dict | None = None,
        train_cfg: dict | None = None,
        test_cfg: dict | None = None,
        init_cfg: dict | None = None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        self.num_classes = num_classes
        self.strides = tuple(strides)
        self.decoder = DynamicDecoder(
            channels, num_classes, num_queries, self.strides, **(decoder or {})
        )
        self.loss_cls = MODELS.build(
            loss_cls or dict(type='mmdet.QualityFocalLoss', use_sigmoid=True, beta=2.0)
        )
        self.loss_bbox = MODELS.build(loss_bbox or dict(type='mmdet.L1Loss', loss_weight=5.0))
        self.loss_iou = MODELS.build(
            loss_iou or dict(type='GDLoss', loss_type='kld', fun='log1p', tau=1.0, loss_weight=2.0)
        )
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        if train_cfg:
            self.assigner = TASK_UTILS.build(train_cfg['assigner'])
            self.first_assigner = TASK_UTILS.build(train_cfg['first_assigner'])

    def init_weights(self) -> None:
        """Initialise the decoder."""
        super().init_weights()
        self.decoder.reset_parameters()

    def forward(
        self, x: tuple[Tensor, ...], image_sizes: Tensor | None = None
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Class logits and boxes of every stage.

        Args:
            x: Pyramid ``[B, C, H_i, W_i]``.
            image_sizes: ``[B, 2]`` ``(height, width)`` without padding; the size of the padded
                batch if not given.
        """
        if image_sizes is None:
            h, w = (s * self.strides[0] for s in x[0].shape[-2:])
            image_sizes = torch.tensor([[h, w]] * len(x[0]), device=x[0].device)
        return self.decoder(x, image_sizes.float())

    def loss(self, x: tuple[Tensor, ...], batch_data_samples: SampleList) -> dict:
        """Losses of a batch."""
        gt_instances, _, img_metas = unpack_gt_instances(batch_data_samples)
        image_sizes = self._image_sizes(img_metas, x[0].device)
        return self.loss_by_feat(*self(x, image_sizes), gt_instances, image_sizes)

    def loss_by_feat(
        self,
        all_logits: list[Tensor],
        all_boxes: list[Tensor],
        batch_gt_instances: InstanceList,
        image_sizes: Tensor,
    ) -> dict:
        """Losses of every stage; stages before the last are prefixed ``d<i>.``."""
        losses = {}
        last = len(all_logits) - 1
        with torch.autocast(device_type=image_sizes.device.type, enabled=False):
            for i, (logits, boxes) in enumerate(zip(all_logits, all_boxes, strict=True)):
                assigner = self.first_assigner if i == 0 else self.assigner
                stage = self._stage_loss(
                    logits.float(), boxes.float(), batch_gt_instances, image_sizes, assigner
                )
                losses.update({k if i == last else f'd{i}.{k}': v for k, v in stage.items()})
        return losses

    def _stage_loss(
        self,
        logits: Tensor,
        boxes: Tensor,
        batch_gt_instances: InstanceList,
        image_sizes: Tensor,
        assigner: object,
    ) -> dict:
        B, Q = logits.shape[:2]
        labels = logits.new_full((B, Q), self.num_classes, dtype=torch.long)
        quality = logits.new_zeros((B, Q))
        targets = boxes.detach().clone()
        for b, gts in enumerate(batch_gt_instances):
            detached = boxes[b].detach()
            result = assigner.assign(
                InstanceData(bboxes=detached, scores=logits[b].detach(), priors=detached), gts
            )
            pos = (result.gt_inds > 0).nonzero().squeeze(1)
            if pos.numel():
                gt_inds = result.gt_inds[pos] - 1
                labels[b, pos] = gts.labels[gt_inds]
                quality[b, pos] = result.max_overlaps[pos].to(quality.dtype).clamp(0, 1)
                targets[b, pos] = gts.bboxes.tensor[gt_inds].to(targets.dtype)

        pos = labels < self.num_classes
        avg_factor = reduce_mean(pos.sum().float()).clamp(min=1).item()
        losses = dict(
            loss_cls=self.loss_cls(
                logits.flatten(0, 1), (labels.flatten(), quality.flatten()), avg_factor=avg_factor
            )
        )
        if pos.any():
            # Long-edge form on both sides, so that w, h are compared with w, h.
            pred = RotatedBoxes(boxes).regularize_boxes('le90')
            target = RotatedBoxes(targets).regularize_boxes('le90')
            losses['loss_bbox'] = self.loss_bbox(
                normalise_boxes(pred, image_sizes)[pos][:, :4],
                normalise_boxes(target, image_sizes)[pos][:, :4],
                avg_factor=avg_factor,
            )
            losses['loss_iou'] = self.loss_iou(boxes[pos], targets[pos], avg_factor=avg_factor)
            losses['pos_iou'] = quality[pos].mean()
        else:
            zero = boxes.sum() * 0
            losses.update(loss_bbox=zero, loss_iou=zero, pos_iou=zero.detach())
        num_gts = sum(len(gts) for gts in batch_gt_instances)
        losses['pos_per_gt'] = pos.sum() / max(num_gts, 1)
        return losses

    def final_outputs(
        self, x: tuple[Tensor, ...], image_sizes: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Class logits and pixel boxes of the last stage, the input of ``predict_by_feat``."""
        all_logits, all_boxes = self(x, image_sizes)
        return all_logits[-1], all_boxes[-1]

    def predict(
        self, x: tuple[Tensor, ...], batch_data_samples: SampleList, rescale: bool = False
    ) -> InstanceList:
        """Detections of the last stage."""
        img_metas = [sample.metainfo for sample in batch_data_samples]
        outputs = self.final_outputs(x, self._image_sizes(img_metas, x[0].device))
        return self.predict_by_feat(*outputs, img_metas, rescale=rescale)
