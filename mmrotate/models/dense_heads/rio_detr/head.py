# Copyright (c) OpenMMLab. All rights reserved.
"""Head of RiO-DETRv2: query selection, decoder, losses and NMS-free prediction.

Ported from ``engine/rtv4/rtdetrv2_obb_decoder.py`` (``RTDETRTransformerv2OBBFDR``) of
https://github.com/RicePasteM/RiO-DETRv2 , which extends RT-DETR (Apache-2.0).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from mmdet.models.dense_heads.base_dense_head import BaseDenseHead
from mmdet.models.utils import unpack_gt_instances
from mmdet.structures import SampleList
from mmdet.utils import InstanceList
from mmengine.model import bias_init_with_prob
from torch import Tensor, nn

from mmrotate.registry import MODELS

from .denoising import DenoisingQueries, denoising_queries
from .geometry import normalise, to_pixels
from .losses import RiOLoss
from .prediction import QueryPredictionMixin
from .refinement import MLP, LayerOutput, inverse_sigmoid


@MODELS.register_module()
class RotatedRiODETRHead(QueryPredictionMixin, BaseDenseHead):
    """RiO-DETRv2 on a feature pyramid.

    Every pyramid location predicts a class and a box; the ``num_queries`` most confident ones
    become the starting boxes of the decoder. Queries take only their box from there, their
    content is learned. Any decoder with :class:`RiODeformableDecoder`'s interface can be used.

    Differences from the original: no DINOv3 teacher loss; locations near the image border are
    not excluded (patches cut objects there); lengths are divided by the longer image side in
    both directions, so that rotated boxes keep their shape in images that are not square.

    Args:
        num_classes (int): Object classes.
        num_queries (int): Matching queries. Defaults to 1000.
        in_channels (int): Channels of the pyramid. Defaults to 256.
        channels (int): Channels of the queries. Defaults to 256.
        strides (Sequence[int]): Strides of the pyramid.
        anchor_scale (float): Starting box of a location, in strides. The original uses
            40 px at stride 8. Defaults to 5.0.
        num_denoising (int): Denoising positives per image, 0 for none. Defaults to 100.
        label_noise (float): See :func:`denoising_queries`. Defaults to 0.5.
        box_noise (float): See :func:`denoising_queries`. Defaults to 1.0.
        decoder (dict, optional): Decoder config. Defaults to ``RiODeformableDecoder``.
        loss (dict, optional): :class:`RiOLoss` arguments.
        train_cfg (dict, optional): Not used.
        test_cfg (dict, optional): ``score_thr``, ``nms`` (None: no NMS), ``nms_pre``,
            ``max_per_img``, ``min_bbox_size``.
        init_cfg (dict, optional): Initialization config.
    """

    def __init__(
        self,
        num_classes: int,
        num_queries: int = 1000,
        in_channels: int = 256,
        channels: int = 256,
        strides: Sequence[int] = (4, 8, 16, 32),
        anchor_scale: float = 5.0,
        num_denoising: int = 100,
        label_noise: float = 0.5,
        box_noise: float = 1.0,
        decoder: dict | None = None,
        loss: dict | None = None,
        train_cfg: dict | None = None,
        test_cfg: dict | None = None,
        init_cfg: dict | None = None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.strides = tuple(strides)
        self.anchor_scale = anchor_scale
        self.denoising = dict(
            num_denoising=num_denoising, label_noise=label_noise, box_noise=box_noise
        )
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.input_proj = nn.ModuleList(
            nn.Sequential(nn.Conv2d(in_channels, channels, 1, bias=False), nn.BatchNorm2d(channels))
            for _ in self.strides
        )
        self.proposal_embed = nn.Sequential(nn.Linear(channels, channels), nn.LayerNorm(channels))
        self.proposal_class = nn.Linear(channels, num_classes)
        self.proposal_box = MLP(channels, channels, 5, 3).zero_last()
        self.query_embed = nn.Embedding(num_queries, channels)
        # The last entry stands for padding and stays 0.
        self.denoising_embed = nn.Embedding(num_classes + 1, channels, padding_idx=num_classes)
        self.decoder = MODELS.build(
            dict(type='RiODeformableDecoder')
            | (decoder or {})
            | dict(channels=channels, num_classes=num_classes, strides=self.strides)
        )
        self.criterion = RiOLoss(num_classes, **(loss or {}))

        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight)
        nn.init.xavier_uniform_(self.proposal_embed[0].weight)
        nn.init.constant_(self.proposal_class.bias, bias_init_with_prob(0.01))
        nn.init.xavier_uniform_(self.query_embed.weight)

    def anchors(self, features: Sequence[Tensor], unit: float) -> Tensor:
        """``[N, 5]`` logits of the starting box of every location; angle 90 degrees (logit 0)."""
        levels = []
        for feature, stride in zip(features, self.strides, strict=True):
            h, w = feature.shape[-2:]
            y, x = torch.meshgrid(
                (torch.arange(h, device=feature.device) + 0.5) * stride,
                (torch.arange(w, device=feature.device) + 0.5) * stride,
                indexing='ij',
            )
            size = torch.full_like(x, self.anchor_scale * stride)
            levels.append(torch.stack([x, y, size, size], dim=-1).flatten(0, 1))
        logits = inverse_sigmoid(torch.cat(levels) / unit)
        return torch.cat([logits, torch.zeros_like(logits[:, :1])], dim=1)

    def pick_locations(self, logits: Tensor) -> Tensor:
        """``[B, num_queries]`` most confident locations of ``[B, N, num_classes]``, best first."""
        return logits.amax(-1).topk(min(self.num_queries, logits.size(1)), dim=1).indices

    def select_queries(self, memory: Tensor, anchors: Tensor) -> LayerOutput:
        """The most confident locations, with their class logits and boxes."""
        embed = self.proposal_embed(memory)
        logits = self.proposal_class(embed).float()
        top = self.pick_locations(logits)[..., None]
        embed = embed.gather(1, top.expand(-1, -1, embed.size(-1)))
        logits = logits.gather(1, top.expand(-1, -1, logits.size(-1)))
        boxes = self.proposal_box(embed).float() + anchors[top[..., 0]]
        return LayerOutput(logits, boxes.sigmoid())

    def unit(self, x: Sequence[Tensor]) -> float:
        """Pixels per normalised length: the longer side of the padded batch."""
        return float(max(x[0].shape[-2:]) * self.strides[0])

    def forward(
        self, x: tuple[Tensor, ...], denoising: DenoisingQueries | None = None
    ) -> tuple[list[LayerOutput], LayerOutput, LayerOutput]:
        """Outputs of the decoder layers, the plain first output and the proposals.

        The denoising queries, if given, come first in the decoder outputs.
        """
        features = [proj(f) for proj, f in zip(self.input_proj, x, strict=True)]
        memory = torch.cat([f.flatten(2).transpose(1, 2) for f in features], dim=1)
        unit = self.unit(x)
        proposals = self.select_queries(memory, self.anchors(x, unit))
        boxes = proposals.boxes.detach()
        query = self.query_embed.weight[: boxes.size(1)].expand(len(memory), -1, -1)
        attn_mask = None
        if denoising is not None:
            query = torch.cat([self.denoising_embed(denoising.labels), query], dim=1)
            boxes = torch.cat([denoising.boxes, boxes], dim=1)
            attn_mask = denoising.attn_mask
        layers, first = self.decoder(query, boxes, features, memory, unit, attn_mask)
        return layers, first, proposals

    def loss(self, x: tuple[Tensor, ...], batch_data_samples: SampleList) -> dict:
        """Losses of a batch."""
        gt_instances, _, _ = unpack_gt_instances(batch_data_samples)
        unit = self.unit(x)
        labels = [gts.labels for gts in gt_instances]
        boxes = [normalise(gts.bboxes.tensor, unit) for gts in gt_instances]
        denoising = None
        if self.denoising['num_denoising'] > 0:
            num_queries = min(self.num_queries, sum(f.shape[-2:].numel() for f in x))
            denoising = denoising_queries(
                labels, boxes, self.num_classes, num_queries, **self.denoising
            )
        layers, first, proposals = self(x, denoising)
        dn = {}
        if denoising is not None:
            split = [out.split(denoising.labels.size(1)) for out in (*layers, first)]
            (*dn_layers, dn_first), (*layers, first) = zip(*split, strict=True)
            dn = dict(dn_layers=dn_layers, dn_first=dn_first, dn_matches=denoising.matches)
        with torch.autocast(device_type=x[0].device.type, enabled=False):
            return self.criterion(layers, first, proposals, labels, boxes, self.decoder.heads, **dn)

    def loss_by_feat(self, **kwargs: object) -> dict:
        """Not used: :meth:`loss` covers it."""
        raise NotImplementedError

    def final_outputs(self, x: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        """Class logits and pixel boxes of the last layer, the input of ``predict_by_feat``."""
        last = self(x)[0][-1]
        boxes = to_pixels(last.boxes, self.unit(x))
        boxes = torch.cat([boxes[..., :2], boxes[..., 2:4].clamp(min=1e-3), boxes[..., 4:]], -1)
        return last.logits, boxes

    def predict(
        self, x: tuple[Tensor, ...], batch_data_samples: SampleList, rescale: bool = False
    ) -> InstanceList:
        """Detections of the last layer."""
        img_metas = [sample.metainfo for sample in batch_data_samples]
        return self.predict_by_feat(*self.final_outputs(x), img_metas, rescale=rescale)
