# Copyright (c) OpenMMLab. All rights reserved.
"""Dynamic DETR's decoder with RiO-DETRv2's queries, box outputs and matching.

Goes into ``RotatedRiODETRHead`` in place of its deformable decoder. What stays from Dynamic
DETR is how a query reads the image: rotated RoI pooling and one 1x1 filter per query.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from mmrotate.registry import MODELS

from ..rio_detr.decoder import QueryPosition
from ..rio_detr.geometry import to_pixels
from ..rio_detr.refinement import LayerOutput, RefinementHeads, RefinementState
from .decoder import DynamicConv
from .roi_pool import MultiLevelRotatedRoIPool

# Smallest side, in pixels, of a pooled region.
MIN_SIDE = 1.0


class RiODynamicStage(nn.Module):
    """Self-attention, dynamic convolution over the box's region, feed-forward network.

    The position embedding has no angle: the region is pooled along the box's own axes, so the
    query only sees whether the box is aligned with the object.
    """

    def __init__(
        self,
        channels: int,
        roi_size: int,
        num_heads: int = 4,
        feedforward_channels: int = 2048,
        dropout: float = 0.1,
        conv_backend: str = 'auto',
        keep_filters: bool = True,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = DynamicConv(channels, roi_size, conv_backend, keep_filters)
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
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self, query: Tensor, position: Tensor, bins: Tensor, attn_mask: Tensor | None
    ) -> Tensor:
        """``[B, Q, C]`` queries and ``[B * Q, R * R, C]`` pooled bins -> new queries."""
        q = query + position
        attended = self.self_attn(q, q, query, attn_mask=attn_mask, need_weights=False)[0]
        query = self.norm1(query + self.dropout(attended))
        query = self.norm2(query + self.dropout(self.cross_attn(bins, query + position)))
        return self.norm3(query + self.dropout(self.ffn(query)))


@MODELS.register_module()
class RiODynamicDecoder(nn.Module):
    """Dynamic decoder with the interface of ``RiODeformableDecoder``.

    Args:
        channels (int): Query and feature channels.
        num_classes (int): Object classes.
        strides (tuple[int, ...]): Strides of the pyramid levels.
        num_layers (int): Decoder stages. Defaults to 6.
        roi_size (int): RoI bins per side. Defaults to 7.
        roi_backend (str): See :class:`MultiLevelRotatedRoIPool`.
        with_cp (bool): Checkpoint every stage (less memory, slower). Defaults to False.
        refinement (dict, optional): :class:`RefinementHeads` arguments.
        **stage: ``num_heads``, ``feedforward_channels``, ``dropout``, ``conv_backend``,
            ``keep_filters`` (see :class:`DynamicConv`; defaults to ``with_cp``).
    """

    stage_type: type[RiODynamicStage] = RiODynamicStage

    def __init__(
        self,
        channels: int,
        num_classes: int,
        strides: tuple[int, ...],
        num_layers: int = 6,
        roi_size: int = 7,
        roi_backend: str = 'auto',
        with_cp: bool = False,
        refinement: dict | None = None,
        **stage: int | float | str,
    ) -> None:
        super().__init__()
        self.with_cp = with_cp
        self.roi_pool = MultiLevelRotatedRoIPool(strides, roi_size=roi_size, backend=roi_backend)
        self.position = QueryPosition(channels)
        # Kept filters only live for one stage at a time when the stages are checkpointed.
        stage.setdefault('keep_filters', with_cp)
        self.stages = nn.ModuleList(
            self.stage_type(channels, roi_size, **stage) for _ in range(num_layers)
        )
        self.heads = RefinementHeads(num_layers, channels, num_classes, **(refinement or {}))

    def _pool(self, features: list[Tensor], boxes: Tensor, unit: float) -> Tensor:
        regions = to_pixels(boxes, unit)
        size = regions[..., 2:4].clamp(min=MIN_SIDE)
        return self.roi_pool(features, torch.cat([regions[..., :2], size, regions[..., 4:]], -1))

    def _run_stage(
        self,
        stage: RiODynamicStage,
        features: list[Tensor],
        query: Tensor,
        boxes: Tensor,
        unit: float,
        attn_mask: Tensor | None,
    ) -> Tensor:
        return stage(query, self.position(boxes), self._pool(features, boxes, unit), attn_mask)

    def forward(
        self,
        query: Tensor,
        boxes: Tensor,
        features: list[Tensor],
        memory: Tensor,
        unit: float,
        attn_mask: Tensor | None = None,
    ) -> tuple[list[LayerOutput], LayerOutput]:
        """See ``RiODeformableDecoder.forward``."""
        del memory
        # The Triton RoI align reads float32 channels-last maps: convert once, not per stage.
        features = [f.float().contiguous(memory_format=torch.channels_last) for f in features]
        state = RefinementState(boxes)
        outputs, first = [], None
        for i, stage in enumerate(self.stages):
            args = (stage, features, query, state.boxes, unit, attn_mask)
            if self.with_cp and self.training:
                query = checkpoint(self._run_stage, *args, use_reentrant=False)
            else:
                query = self._run_stage(*args)
            output, state, plain = self.heads(i, query, state)
            outputs.append(output)
            first = plain if i == 0 else first
        return outputs, first
