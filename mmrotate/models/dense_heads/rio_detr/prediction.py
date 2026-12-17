# Copyright (c) OpenMMLab. All rights reserved.
"""Turning query outputs into detections, shared by the query-based heads."""

from __future__ import annotations

import torch
from mmdet.utils import InstanceList
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.structures.bbox import RotatedBoxes


class QueryPredictionMixin:
    """``predict_by_feat`` for a ``BaseDenseHead`` whose outputs are queries."""

    @staticmethod
    def _image_sizes(img_metas: list[dict], device: torch.device) -> Tensor:
        return torch.tensor([meta['img_shape'][:2] for meta in img_metas], device=device).float()

    def predict_by_feat(
        self,
        logits: Tensor,
        boxes: Tensor,
        batch_img_metas: list[dict],
        cfg: ConfigDict | None = None,
        rescale: bool = False,
        with_nms: bool = True,
    ) -> InstanceList:
        """Turn ``[B, Q, num_classes]`` logits and ``[B, Q, 5]`` pixel boxes into detections.

        ``cfg.nms: null`` keeps the ``max_per_img`` best scores without NMS.
        """
        cfg = self.test_cfg if cfg is None else cfg
        with_nms = with_nms and cfg.get('nms') is not None
        limit = cfg.get('nms_pre', -1) if with_nms else cfg.max_per_img
        results = []
        for img_logits, img_boxes, meta in zip(
            logits.float().sigmoid(), boxes.float(), batch_img_metas, strict=True
        ):
            scores = img_logits.flatten()
            keep = (scores > cfg.get('score_thr', 0)).nonzero().squeeze(1)
            order = scores[keep].argsort(descending=True)
            keep = keep[order[:limit] if limit > 0 else order]
            detections = InstanceData(
                bboxes=RotatedBoxes(img_boxes[keep // self.num_classes]),
                scores=scores[keep],
                labels=keep % self.num_classes,
            )
            results.append(
                self._bbox_post_process(
                    detections, cfg, rescale=rescale, with_nms=with_nms, img_meta=meta
                )
            )
        return results
