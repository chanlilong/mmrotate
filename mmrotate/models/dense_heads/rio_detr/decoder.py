# Copyright (c) OpenMMLab. All rights reserved.
"""Deformable decoder of RiO-DETRv2.

Ported from ``engine/rtv4/rtdetrv2_obb_decoder.py`` of
https://github.com/RicePasteM/RiO-DETRv2, which extends RT-DETR (Apache-2.0). The sampling runs
on the Triton kernel of the CoMer backbone.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mmrotate.models.backbones.cradiov4.ms_deform_attn import multi_scale_deformable_attn
from mmrotate.registry import MODELS

from .geometry import rotate
from .refinement import MLP, LayerOutput, RefinementHeads, RefinementState


def box_encoding(boxes: Tensor, num_feats: int, temperature: float = 10000.0) -> Tensor:
    """Sine encoding of ``cx, cy, w, h``: ``[..., 4 * num_feats]``. The angle is left out."""
    i = torch.arange(num_feats, dtype=torch.float32, device=boxes.device)
    freq = temperature ** (2 * (i // 2) / num_feats)
    phase = boxes[..., [1, 0, 2, 3], None].float() * 2 * math.pi / freq
    return torch.stack([phase[..., 0::2].sin(), phase[..., 1::2].cos()], dim=-1).flatten(-3)


class QueryPosition(nn.Module):
    """Position embedding of a query from its box, without the angle.

    The angle has to come from the query's content, i.e. from what the object looks like.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.num_feats = channels // 2
        self.mlp = MLP(channels * 2, channels, channels, 2)
        nn.init.xavier_uniform_(self.mlp[0].weight)
        nn.init.xavier_uniform_(self.mlp[-1].weight)

    def forward(self, boxes: Tensor) -> Tensor:
        """``[B, Q, 5]`` normalised boxes -> ``[B, Q, C]``."""
        return self.mlp(box_encoding(boxes, self.num_feats))


class RotatedDeformableAttention(nn.Module):
    """Deformable attention whose sampling points turn with the box.

    The offsets of a query are scaled by half its box and rotated by its angle; the second half
    of the heads is turned by a further 90 degrees.

    Args:
        channels (int): Query and feature channels.
        num_heads (int): Attention heads.
        num_levels (int): Pyramid levels.
        num_points (int): Points per head and level.
        rotate_offsets (bool): True is Eq. 3 of the RiO-DETR paper, ``R (offset * wh)``. False
            is what the released code does, ``offset * (R wh)``: the points then stay on the
            image axes, and collapse onto one of them where ``w cos = h sin``. Defaults to True.
        backend (str): See :func:`multi_scale_deformable_attn`.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 8,
        num_levels: int = 4,
        num_points: int = 4,
        rotate_offsets: bool = True,
        backend: str = 'auto',
    ) -> None:
        super().__init__()
        self.shape = (num_heads, num_levels, num_points)
        self.rotate_offsets = rotate_offsets
        self.backend = backend
        total = num_heads * num_levels * num_points
        self.sampling_offsets = nn.Linear(channels, total * 2)
        self.attention_weights = nn.Linear(channels, total)
        self.value_proj = nn.Linear(channels, channels)
        self.output_proj = nn.Linear(channels, channels)

        angles = torch.arange(num_heads) * (2 * math.pi / num_heads)
        grid = torch.stack([angles.cos(), angles.sin()], -1)
        grid = grid / grid.abs().amax(-1, keepdim=True)
        steps = torch.arange(1, num_points + 1).view(1, 1, -1, 1)
        offsets = (grid.view(num_heads, 1, 1, 2) * steps).expand(-1, num_levels, -1, -1)
        nn.init.zeros_(self.sampling_offsets.weight)
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(offsets.flatten())
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        for proj in (self.value_proj, self.output_proj):
            nn.init.xavier_uniform_(proj.weight)
            nn.init.zeros_(proj.bias)
        turn = torch.zeros(num_heads)
        turn[num_heads // 2 :] = math.pi / 2
        self.register_buffer('head_turn', turn, persistent=False)

    def sampling_points(self, query: Tensor, boxes: Tensor) -> Tensor:
        """``[B, Q, H, L, P, 2]`` points in normalised box units."""
        offsets = self.sampling_offsets(query).float().unflatten(-1, (*self.shape, 2))
        offsets = offsets / self.shape[2]
        half = boxes[..., None, None, None, 2:4] / 2
        angle = boxes[..., 4, None] * math.pi + self.head_turn  # [B, Q, H]
        angle = angle[..., None, None]
        if self.rotate_offsets:
            offsets = rotate(offsets * half, angle)
        else:
            offsets = offsets * rotate(half.expand_as(offsets), angle)
        return boxes[..., None, None, None, :2] + offsets

    def forward(
        self, query: Tensor, boxes: Tensor, memory: Tensor, shapes: Tensor, extent: Tensor
    ) -> Tensor:
        """Sample ``memory`` around ``boxes``.

        Args:
            query: ``[B, Q, C]``, with the position embedding added.
            boxes: ``[B, Q, 5]`` normalised.
            memory: ``[B, sum(H_l * W_l), C]``.
            shapes: ``[L, 2]`` ``(H_l, W_l)``.
            extent: ``[2]`` width and height of the maps in normalised box units.
        """
        points = self.sampling_points(query, boxes) / extent
        weights = self.attention_weights(query).unflatten(-1, (self.shape[0], -1))
        weights = weights.softmax(-1).unflatten(-1, self.shape[1:])
        value = self.value_proj(memory).unflatten(-1, (self.shape[0], -1))
        out = multi_scale_deformable_attn(value, shapes, points, weights, self.backend)
        return self.output_proj(out.flatten(-2))


class RiODecoderLayer(nn.Module):
    """Self-attention, rotated deformable attention and feed-forward network."""

    def __init__(
        self,
        channels: int,
        num_levels: int,
        num_heads: int = 8,
        feedforward_channels: int = 1024,
        dropout: float = 0.0,
        **attention: object,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = RotatedDeformableAttention(channels, num_heads, num_levels, **attention)
        self.linear1 = nn.Linear(channels, feedforward_channels)
        self.linear2 = nn.Linear(feedforward_channels, channels)
        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.xavier_uniform_(self.linear2.weight)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.norm3 = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: Tensor,
        position: Tensor,
        boxes: Tensor,
        memory: Tensor,
        shapes: Tensor,
        extent: Tensor,
        attn_mask: Tensor | None,
    ) -> Tensor:
        """New queries ``[B, Q, C]``."""
        q = query + position
        attended = self.self_attn(q, q, query, attn_mask=attn_mask, need_weights=False)[0]
        query = self.norm1(query + self.dropout(attended))
        sampled = self.cross_attn(query + position, boxes, memory, shapes, extent)
        query = self.norm2(query + self.dropout(sampled))
        hidden = self.linear2(self.dropout(F.relu(self.linear1(query))))
        return self.norm3(query + self.dropout(hidden))


@MODELS.register_module()
class RiODeformableDecoder(nn.Module):
    """RiO-DETRv2's decoder.

    Args:
        channels (int): Query and feature channels.
        num_classes (int): Object classes.
        strides (tuple[int, ...]): Strides of the pyramid levels.
        num_layers (int): Decoder layers. Defaults to 3 (RiO-DETRv2-M).
        refinement (dict, optional): :class:`RefinementHeads` arguments.
        **layer: :class:`RiODecoderLayer` and :class:`RotatedDeformableAttention` arguments.
    """

    def __init__(
        self,
        channels: int,
        num_classes: int,
        strides: tuple[int, ...],
        num_layers: int = 3,
        refinement: dict | None = None,
        **layer: object,
    ) -> None:
        super().__init__()
        self.position = QueryPosition(channels)
        self.layers = nn.ModuleList(
            RiODecoderLayer(channels, len(strides), **layer) for _ in range(num_layers)
        )
        self.heads = RefinementHeads(num_layers, channels, num_classes, **(refinement or {}))

    def forward(
        self,
        query: Tensor,
        boxes: Tensor,
        features: list[Tensor],
        memory: Tensor,
        unit: float,
        attn_mask: Tensor | None = None,
    ) -> tuple[list[LayerOutput], LayerOutput]:
        """Outputs of every layer, and the plain output of the first one.

        Args:
            query: ``[B, Q, C]`` content.
            boxes: ``[B, Q, 5]`` normalised starting boxes, detached.
            features: Pyramid ``[B, C, H_l, W_l]``.
            memory: The same, flattened and concatenated: ``[B, sum(H_l * W_l), C]``.
            unit: Pixels per normalised length.
            attn_mask: ``[Q, Q]``, True where a query must not see another.
        """
        del unit
        shapes = torch.tensor([f.shape[-2:] for f in features], device=memory.device)
        h, w = features[0].shape[-2:]
        extent = boxes.new_tensor([w, h]) / max(h, w)
        state = RefinementState(boxes)
        outputs, first = [], None
        for i, layer in enumerate(self.layers):
            position = self.position(state.boxes)
            query = layer(query, position, state.boxes, memory, shapes, extent, attn_mask)
            output, state, plain = self.heads(i, query, state)
            outputs.append(output)
            first = plain if i == 0 else first
        return outputs, first
