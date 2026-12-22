# Copyright (c) OpenMMLab. All rights reserved.
"""``FastTargetsRotatedRTMDetSepBNHead`` with fused kernels and fewer host syncs."""

from __future__ import annotations

import torch
from mmdet.models.task_modules.prior_generators import anchor_inside_flags
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.models.layers.bn_act_triton import enable_fused_bn_silu
from mmrotate.models.layers.bn_act_triton.conv_module import channels_last
from mmrotate.registry import MODELS

from .fast_targets_head import FastTargetsRotatedRTMDetSepBNHead


@MODELS.register_module()
class TritonRotatedRTMDetSepBNHead(FastTargetsRotatedRTMDetSepBNHead):
    """Same parameters, state-dict keys and computation as the parent.

    The convolution stacks run in channels-last memory with every BN / SyncBN +
    SiLU pair fused while training (``layers/bn_act_triton``). The targets are
    read off the assignment directly: the parent's sampler lists the positives
    and negatives of every image, which costs several GPU-CPU round trips.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        enable_fused_bn_silu(self)

    def forward(self, feats: tuple[Tensor, ...]) -> tuple:
        """Same as the parent, on channels-last inputs."""
        return super().forward(tuple(channels_last(x) for x in feats))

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
        """Targets of one image; the sampling result, which nothing reads, is ``None``."""
        inside = anchor_inside_flags(
            flat_anchors, valid_flags, img_meta['img_shape'][:2], self.train_cfg['allowed_border']
        )
        if not inside.all():  # images smaller than the batch
            return super()._get_targets_single(
                cls_scores,
                bbox_preds,
                flat_anchors,
                valid_flags,
                gt_instances,
                img_meta,
                gt_instances_ignore,
                unmap_outputs,
            )
        pred_instances = InstanceData(scores=cls_scores, bboxes=bbox_preds, priors=flat_anchors)
        assigned = self.assigner.assign(pred_instances, gt_instances, gt_instances_ignore)
        positive = assigned.gt_inds > 0
        label_weights = flat_anchors.new_ones(positive.shape)
        if len(gt_instances) == 0:
            labels = torch.full_like(assigned.gt_inds, self.num_classes)
            metrics = torch.zeros_like(label_weights)
            targets = flat_anchors.new_zeros((len(labels), 5))
            return flat_anchors, labels, label_weights, targets, metrics, None
        index = (assigned.gt_inds - 1).clamp(min=0)
        boxes = gt_instances.bboxes.regularize_boxes(self.angle_version)
        targets = torch.where(positive[:, None], boxes[index], 0).to(flat_anchors.dtype)
        labels = torch.where(positive, gt_instances.labels[index].long(), self.num_classes)
        metrics = torch.where(positive, assigned.max_overlaps, 0).to(flat_anchors.dtype)
        if self.train_cfg['pos_weight'] > 0:
            label_weights = torch.where(positive, self.train_cfg['pos_weight'], label_weights)
        return flat_anchors, labels, label_weights, targets, metrics, None
