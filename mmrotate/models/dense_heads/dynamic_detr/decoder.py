# Copyright (c) OpenMMLab. All rights reserved.
"""Dynamic decoder of Dynamic DETR with rotated boxes.

Dai et al., ICCV 2021, Sec. 3.3 and Figure 2. What the paper leaves open is marked NOT IN PAPER.
Boxes are ``(cx, cy, w, h, angle)`` in input-image pixels, angle in radians.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from mmengine.model import bias_init_with_prob
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from mmrotate.models.layers.dynamic_conv_triton import dynamic_conv_triton
from mmrotate.models.layers.dynamic_conv_triton.function import supports_channels
from mmrotate.models.layers.rroi_align_triton import triton_available
from mmrotate.models.task_modules.coders import DeltaXYWHTRBBoxCoder

from .roi_pool import MultiLevelRotatedRoIPool

CONV_BACKENDS = ('auto', 'triton', 'torch')


def normalise_boxes(boxes: Tensor, image_sizes: Tensor) -> Tensor:
    """Boxes ``[B, Q, 5]`` in pixels -> fractions of the image; the angle stays in radians.

    ``image_sizes`` is ``[B, 2]`` ``(height, width)``.
    """
    h, w = image_sizes[:, None].unbind(-1)
    return boxes / torch.stack([w, h, w, h, torch.ones_like(w)], dim=-1)


class DynamicConv(nn.Module):
    """Cross-attention between queries and regions (Eq. 10-11): one 1x1 filter per query.

    Args:
        channels (int): Query and feature channels.
        roi_size (int): RoI bins per side.
        backend (str): ``'triton'`` (CUDA, channels a power of two), ``'torch'`` or ``'auto'``
            (Triton on GPUs with native bf16, where it is faster). Both give the same result.
        keep_filters (bool): Triton only: keep the filters for the backward instead of making
            them again. Defaults to True.
    """

    def __init__(
        self, channels: int, roi_size: int, backend: str = 'auto', keep_filters: bool = True
    ) -> None:
        super().__init__()
        if backend not in CONV_BACKENDS:
            raise ValueError(f'backend must be one of {CONV_BACKENDS}, got {backend!r}')
        self.channels = channels
        self.backend = backend
        self.keep_filters = keep_filters
        self.fc_kernel = nn.Linear(channels, channels * channels)
        # NOT IN PAPER: flatten and project the bins, which keeps their position (Sparse R-CNN).
        self.norm = nn.LayerNorm(channels)
        self.out = nn.Linear(roi_size * roi_size * channels, channels)

    def forward(self, bins: Tensor, query: Tensor) -> Tensor:
        """``[B * Q, R * R, C]`` bins and ``[B, Q, C]`` queries -> ``[B, Q, C]``."""
        if self.backend == 'triton' or (
            self.backend == 'auto'
            and triton_available(bins.device)
            and supports_channels(self.channels)
            and torch.cuda.is_bf16_supported(including_emulation=False)
        ):
            x = dynamic_conv_triton(
                bins, query.flatten(0, 1), self.fc_kernel.weight, self.fc_kernel.bias,
                self.norm.weight, self.norm.bias, self.norm.eps, keep_filters=self.keep_filters,
            )  # fmt: skip
        else:
            kernel = self.fc_kernel(query).view(-1, self.channels, self.channels)
            x = F.relu(self.norm(torch.bmm(bins, kernel)))
        return self.out(x.flatten(1)).view_as(query)


class DynamicDecoderStage(nn.Module):
    """One decoder stage with its own box and class outputs."""

    def __init__(
        self,
        channels: int,
        num_classes: int,
        roi_pool: MultiLevelRotatedRoIPool,
        num_heads: int = 4,
        feedforward_channels: int = 2048,
        dropout: float = 0.1,
        conv_backend: str = 'auto',
        keep_filters: bool = True,
    ) -> None:
        super().__init__()
        self.roi_pool = roi_pool
        # NOT IN PAPER: projection back to `channels` after concatenating the box encoding.
        self.query_proj = nn.Linear(channels + 5, channels)
        self.self_attn = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = DynamicConv(channels, roi_pool.roi_size, conv_backend, keep_filters)
        self.ffn = nn.Sequential(
            nn.Linear(channels, feedforward_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feedforward_channels, channels),
        )
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.norm3 = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)
        # Eq. 13 ends in a ReLU, which cannot be a box, so a linear layer predicts deltas.
        self.box_head = nn.Sequential(
            nn.Linear(channels, channels), nn.LayerNorm(channels), nn.ReLU(inplace=True)
        )
        self.box_delta = nn.Linear(channels, 5)
        self.class_head = nn.Linear(channels, num_classes)
        # NOT IN PAPER: Sparse R-CNN's delta scaling. proj_xy moves the centre along the box's
        # own axes, the frame in which its features were pooled. The wide size clip lets a
        # full-image box shrink to a few pixels in one stage.
        self.coder = DeltaXYWHTRBBoxCoder(
            target_stds=(0.5, 0.5, 1.0, 1.0, 1.0),
            angle_version='le90',
            proj_xy=True,
            use_box_type=False,
        )

    def forward(
        self, features: Sequence[Tensor], query: Tensor, boxes: Tensor, image_sizes: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return the new queries ``[B, Q, C]``, boxes ``[B, Q, 5]`` and class logits."""
        bins = self.roi_pool(features, boxes)
        encoding = normalise_boxes(boxes, image_sizes)
        query = self.query_proj(torch.cat([query, encoding], dim=-1))
        attended = self.self_attn(query, query, query, need_weights=False)[0]  # Eq. 9
        query = self.norm1(query + self.dropout(attended))
        query = self.norm2(query + self.dropout(self.cross_attn(bins, query)))
        query = self.norm3(query + self.dropout(self.ffn(query)))  # Eq. 12
        deltas = self.box_delta(self.box_head(query)).float()
        new_boxes = self.coder.decode(
            boxes.reshape(-1, 5), deltas.reshape(-1, 5), wh_ratio_clip=1e-3
        )
        return query, new_boxes.view_as(boxes), self.class_head(query).float()


class DynamicDecoder(nn.Module):
    """Queries that start as the full image and are refined stage by stage.

    Args:
        channels (int): Query and feature channels.
        num_classes (int): Object classes (sigmoid scores, no background class).
        num_queries (int): Object queries.
        strides (Sequence[int]): Strides of the input pyramid.
        num_stages (int): Decoder stages. Defaults to 6.
        roi_size (int): RoI bins per side. Defaults to 7.
        roi_backend (str): See :class:`MultiLevelRotatedRoIPool`.
        with_cp (bool): Checkpoint every stage (less memory, slower). Defaults to False.
        **stage_kwargs: ``num_heads``, ``feedforward_channels``, ``dropout``, ``conv_backend``,
            ``keep_filters`` (see :class:`DynamicConv`; defaults to ``with_cp``).
    """

    def __init__(
        self,
        channels: int,
        num_classes: int,
        num_queries: int,
        strides: Sequence[int],
        num_stages: int = 6,
        roi_size: int = 7,
        roi_backend: str = 'auto',
        with_cp: bool = False,
        **stage_kwargs: int | float | str,
    ) -> None:
        super().__init__()
        self.with_cp = with_cp
        self.query_embed = nn.Embedding(num_queries, channels)
        pool = MultiLevelRotatedRoIPool(strides, roi_size=roi_size, backend=roi_backend)
        # Kept filters only live for one stage at a time when the stages are checkpointed.
        stage_kwargs.setdefault('keep_filters', with_cp)
        self.stages = nn.ModuleList(
            [
                DynamicDecoderStage(channels, num_classes, pool, **stage_kwargs)
                for _ in range(num_stages)
            ]
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Xavier weights, rare-positive class bias, and boxes that start unchanged."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.query_embed.weight)
        for stage in self.stages:
            nn.init.constant_(stage.class_head.bias, bias_init_with_prob(0.01))
            nn.init.zeros_(stage.box_delta.weight)
            nn.init.zeros_(stage.box_delta.bias)

    @staticmethod
    def initial_boxes(image_sizes: Tensor, num_queries: int) -> Tensor:
        """Every query starts as the whole image."""
        h, w = image_sizes.float().unbind(-1)
        box = torch.stack([w / 2, h / 2, w, h, torch.zeros_like(w)], dim=-1)
        return box[:, None].expand(-1, num_queries, -1)

    @staticmethod
    def next_input(boxes: Tensor, image_sizes: Tensor) -> Tensor:
        """Boxes a stage starts from: detached, centre inside the image, sane size.

        NOT IN PAPER. Only the input of the next stage is limited. The predicted boxes are
        not, because a clamp would stop the gradient of a box that left the image.
        """
        h, w = image_sizes[:, None].float().unbind(-1)
        cx, cy, bw, bh, angle = boxes.detach().unbind(-1)
        longest = math.sqrt(2) * torch.maximum(h, w)
        return torch.stack(
            [
                cx.clamp(min=0).minimum(w),
                cy.clamp(min=0).minimum(h),
                bw.clamp(min=1).minimum(longest),
                bh.clamp(min=1).minimum(longest),
                angle,
            ],
            dim=-1,
        )

    def forward(
        self, features: Sequence[Tensor], image_sizes: Tensor
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Class logits ``[B, Q, num_classes]`` and boxes ``[B, Q, 5]`` of every stage."""
        B, Q = image_sizes.size(0), self.query_embed.num_embeddings
        # The Triton RoI align reads float32 channels-last maps: convert once, not per stage.
        features = [f.float().contiguous(memory_format=torch.channels_last) for f in features]
        query = self.query_embed.weight.expand(B, -1, -1)
        start = self.initial_boxes(image_sizes, Q)
        all_logits, all_boxes = [], []
        for stage in self.stages:
            if self.with_cp and self.training:
                query, boxes, logits = checkpoint(
                    stage, features, query, start, image_sizes, use_reentrant=False
                )
            else:
                query, boxes, logits = stage(features, query, start, image_sizes)
            all_logits.append(logits)
            all_boxes.append(boxes)
            start = self.next_input(boxes, image_sizes)
        return all_logits, all_boxes
