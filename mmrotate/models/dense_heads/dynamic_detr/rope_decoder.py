# Copyright (c) OpenMMLab. All rights reserved.
"""``RiODynamicDecoder`` with rotary position embedding (RoPE) in the self-attention.

RoPE (Su et al., "RoFormer", 2021) turns the attention's queries and keys by angles that grow
with their position, so that their product depends on the difference of the positions. Here the
position is the box: its centre in pixels and the logarithm of its sides. The dynamic
convolution has no product of queries and keys, so its filters keep the sine embedding.

Parameters and initialisation are those of ``RiODynamicDecoder``; checkpoints fit both.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mmrotate.registry import MODELS

from ..rio_detr.geometry import to_pixels
from .rio_decoder import MIN_SIDE, RiODynamicDecoder, RiODynamicStage


class BoxRotary(nn.Module):
    """Rotation angles of a query from its box, without the box's own angle.

    A quarter of the rotations goes to each of ``cx``, ``cy``, ``log2 w`` and ``log2 h``. Their
    wavelengths are spaced geometrically between the two given ones. Two boxes are compared by
    their distance in pixels and the ratio of their sides, whatever the size of the image.

    Args:
        head_channels (int): Channels of one attention head, a multiple of 8.
        centre_waves (tuple[float, float]): Shortest and longest wavelength of the centre, in
            pixels. The longest should be twice the image side, so that it tells left from right
            at any distance. Defaults to (8, 1600), for images of 800 pixels.
        size_waves (tuple[float, float]): The same for the sides, in doublings. Defaults to
            (1, 20): sides between 1 and 1000 pixels are 10 doublings apart.
    """

    def __init__(
        self,
        head_channels: int,
        centre_waves: tuple[float, float] = (8.0, 1600.0),
        size_waves: tuple[float, float] = (1.0, 20.0),
    ) -> None:
        super().__init__()
        if head_channels % 8:
            raise ValueError(f'head_channels must be a multiple of 8, got {head_channels}')
        steps = torch.linspace(0, 1, head_channels // 8)
        for name, (low, high) in (('centre', centre_waves), ('size', size_waves)):
            if not 0 < low <= high:
                raise ValueError(f'{name}_waves must be 0 < shortest <= longest')
            freq = 2 * torch.pi / (low * (high / low) ** steps)
            self.register_buffer(f'{name}_freq', freq, persistent=False)

    def forward(self, boxes: Tensor, unit: float) -> Tensor:
        """``[B, Q, 5]`` normalised boxes -> ``[2, B, 1, Q, head_channels / 2]`` cos and sin."""
        boxes = to_pixels(boxes.float(), unit)
        centre = boxes[..., :2, None] * self.centre_freq
        size = boxes[..., 2:4, None].clamp(min=MIN_SIDE).log2() * self.size_freq
        phase = torch.cat([centre, size], dim=-2).flatten(-2)[:, None]
        return torch.stack([phase.cos(), phase.sin()])


def apply_rotary(x: Tensor, rotation: Tensor) -> Tensor:
    """Turn the channel pairs of ``[B, heads, Q, C]`` by :class:`BoxRotary`'s angles."""
    cos, sin = rotation
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1).to(x.dtype)


def rotary_self_attention(
    attn: nn.MultiheadAttention, query: Tensor, rotation: Tensor, attn_mask: Tensor | None
) -> Tensor:
    """Self-attention with the weights of ``attn``, RoPE on queries and keys, none on values.

    ``attn_mask`` is ``[Q, Q]``, True where a query must not see another, as for ``attn``.
    """
    qkv = F.linear(query, attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = qkv.unflatten(-1, (3, attn.num_heads, -1)).permute(2, 0, 3, 1, 4)
    out = F.scaled_dot_product_attention(
        apply_rotary(q, rotation),
        apply_rotary(k, rotation),
        v,
        attn_mask=None if attn_mask is None else ~attn_mask,
        dropout_p=attn.dropout if attn.training else 0.0,
    )
    return attn.out_proj(out.transpose(1, 2).flatten(2))


class RoPEDynamicStage(RiODynamicStage):
    """``RiODynamicStage`` whose self-attention takes positions from RoPE only."""

    def forward(
        self,
        query: Tensor,
        position: Tensor,
        bins: Tensor,
        attn_mask: Tensor | None,
        rotation: Tensor,
    ) -> Tensor:
        """As ``RiODynamicStage``; ``position`` only goes to the filters."""
        attended = rotary_self_attention(self.self_attn, query, rotation, attn_mask)
        query = self.norm1(query + self.dropout(attended))
        query = self.norm2(query + self.dropout(self.cross_attn(bins, query + position)))
        return self.norm3(query + self.dropout(self.ffn(query)))


@MODELS.register_module()
class RiODynamicRoPEDecoder(RiODynamicDecoder):
    """``RiODynamicDecoder`` with RoPE instead of the sine embedding in the self-attention.

    Args:
        *args: See :class:`RiODynamicDecoder`.
        rotary (dict, optional): :class:`BoxRotary` arguments.
        **kwargs: See :class:`RiODynamicDecoder`.
    """

    stage_type = RoPEDynamicStage

    def __init__(self, *args: object, rotary: dict | None = None, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.rotary = BoxRotary(self.stages[0].self_attn.head_dim, **(rotary or {}))

    def _run_stage(
        self,
        stage: RoPEDynamicStage,
        features: list[Tensor],
        query: Tensor,
        boxes: Tensor,
        unit: float,
        attn_mask: Tensor | None,
    ) -> Tensor:
        bins = self._pool(features, boxes, unit)
        return stage(query, self.position(boxes), bins, attn_mask, self.rotary(boxes, unit))
