# Copyright (c) OpenMMLab. All rights reserved.
"""A single-stage detector with a dense embedding head, for contrastive pre-training."""

from __future__ import annotations

import copy

import torch
from mmdet.models.detectors import SingleStageDetector
from mmdet.structures import SampleList
from mmengine.dist import get_world_size
from mmengine.logging import print_log
from mmengine.structures import InstanceData
from torch import Tensor, nn

from mmrotate.registry import MODELS


def pyramid_of(detector: nn.Module, source: str) -> tuple[list[int], list[int]]:
    """``(channels, strides)`` of every pyramid level of ``source``, read off the model."""
    head = detector.bbox_head
    generator = getattr(head, 'prior_generator', None)
    raw = getattr(generator, 'strides', None) or getattr(head, 'strides', None)
    if raw is None:
        raise ValueError(
            f'{type(head).__name__} does not say its strides: set embed_head.strides and '
            'embed_head.in_channels'
        )
    strides = [int(s[0]) if isinstance(s, (tuple, list)) else int(s) for s in raw]
    if source == 'neck':
        width = getattr(detector.neck, 'out_channels', None) or head.in_channels
    else:
        width = getattr(head, 'feat_channels', None)
    if width is None:
        raise ValueError(f'cannot tell the width of source {source!r}: set embed_head.in_channels')
    return [int(width)] * len(strides), strides


@MODELS.register_module()
class RoIContrastDetector(SingleStageDetector):
    """Any single-stage detector (RTMDet and the like) plus a :class:`RoIEmbedHead`.

    The backbone, neck, head, ``train_cfg`` and ``test_cfg`` are the wrapped config's own,
    so a config becomes its pre-training variant by changing ``model.type`` and adding
    ``model.embed_head``. Inference is the detector's. A checkpoint keeps the detector's
    keys and adds ``embed_head.*``: it loads into the plain config through ``load_from``,
    and a plain checkpoint loads into this one.

    Args:
        embed_head: :class:`RoIEmbedHead` config. ``in_channels`` and ``strides`` are read
            off the detector when left out.
        det_loss_weight: Weight of the detector's own losses. 0 (default) is contrastive
            pre-training: the detection losses are not computed and the box branch is not
            trained. A positive weight trains both (the joint fine-tune), the detector on
            the first view only.
        predict_boxes: Run the detector's own prediction in ``predict``. None (default):
            only when ``det_loss_weight`` is above 0, i.e. when the box branch is trained;
            otherwise ``predict`` returns no boxes instead of an untrained head's.
        embed_gt: In ``predict``, attach the box vectors of the ground-truth boxes to
            samples that carry annotations (``gt_embeddings``), for
            :class:`BoxRetrievalMetric` in the validation loop. Samples without annotations
            (a service request) are left alone.
        val_strides: Grid strides those vectors are read at; None = the stride a service
            offers. The metric's ``top1`` / ``top3`` are of the finest one unless it is
            told a ``stride``.
        use_syncbn: As ``mmdet.RTMDet``: SyncBatchNorm when training on several GPUs.
    """

    def __init__(
        self,
        backbone: dict,
        neck: dict,
        bbox_head: dict,
        train_cfg: dict | None = None,
        test_cfg: dict | None = None,
        data_preprocessor: dict | None = None,
        init_cfg: dict | list[dict] | None = None,
        embed_head: dict | None = None,
        det_loss_weight: float = 0.0,
        predict_boxes: bool | None = None,
        embed_gt: bool = True,
        val_strides: list[int] | None = None,
        use_syncbn: bool = True,
    ) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg,
        )
        cfg = copy.deepcopy(dict(embed_head or {}))
        cfg.setdefault('type', 'RoIEmbedHead')
        if 'in_channels' not in cfg or 'strides' not in cfg:
            channels, strides = pyramid_of(self, cfg.get('source', 'head_cls'))
            cfg.setdefault('in_channels', channels)
            cfg.setdefault('strides', strides)
        self.embed_head = MODELS.build(cfg)
        self.det_loss_weight = float(det_loss_weight)
        self.predict_boxes = self.det_loss_weight > 0 if predict_boxes is None else predict_boxes
        self.embed_gt = embed_gt
        self.val_strides = val_strides
        if use_syncbn and get_world_size() > 1:
            torch.nn.SyncBatchNorm.convert_sync_batchnorm(self)
            print_log('Using SyncBatchNorm()', 'current')

    def loss(self, batch_inputs: Tensor, batch_data_samples: SampleList) -> dict:
        feats = self.extract_feat(batch_inputs)
        losses: dict = {}
        if self.det_loss_weight > 0:
            for name, value in self.bbox_head.loss(feats, batch_data_samples).items():
                if 'loss' in name:
                    w = self.det_loss_weight
                    value = [v * w for v in value] if isinstance(value, list) else value * w
                losses[name] = value
        losses.update(self.embed_head.loss(self, batch_inputs, feats, batch_data_samples))
        return losses

    def predict(
        self, batch_inputs: Tensor, batch_data_samples: SampleList, rescale: bool = True
    ) -> SampleList:
        """The detector's predictions, plus the ground-truth boxes' vectors for validation."""
        feats = self.extract_feat(batch_inputs)
        if self.predict_boxes:
            results = self.bbox_head.predict(feats, batch_data_samples, rescale=rescale)
        else:  # the box branch is untrained: no boxes rather than noise
            results = [
                InstanceData(
                    bboxes=batch_inputs.new_zeros(0, 5),
                    scores=batch_inputs.new_zeros(0),
                    labels=batch_inputs.new_zeros(0, dtype=torch.long),
                )
                for _ in batch_data_samples
            ]
        batch_data_samples = self.add_pred_to_datasample(batch_data_samples, results)
        if self.embed_gt:
            self.embed_head.embed_ground_truth(
                self, feats, tuple(batch_inputs.shape[-2:]), batch_data_samples, self.val_strides
            )
        return batch_data_samples

    def embed_from_feats(
        self, feats: tuple[Tensor, ...], input_hw: tuple[int, int]
    ) -> list[Tensor]:
        """The dense embedding as a one-level pyramid, from the neck's output.

        This is the ``embed`` feature source of the similarity API (``api/features.py``).
        """
        return [self.embed_head.dense(self, feats, input_hw)]

    def embed_maps(self, batch_inputs: Tensor) -> list[Tensor]:
        """The dense embedding of a preprocessed batch (see :meth:`embed_from_feats`)."""
        return self.embed_from_feats(
            self.extract_feat(batch_inputs), tuple(batch_inputs.shape[-2:])
        )
