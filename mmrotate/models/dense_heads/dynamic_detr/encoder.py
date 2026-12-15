# Copyright (c) OpenMMLab. All rights reserved.
"""Dynamic encoder of Dynamic DETR, as a neck on top of a feature pyramid.

Dai et al., "Dynamic DETR: End-to-End Object Detection with Dynamic Attention", ICCV 2021,
Sec. 3.2. What the paper leaves open is marked NOT IN PAPER.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from mmdet.models.layers import DyReLU
from mmengine.model import BaseModule
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from mmrotate.models.layers.deform_conv_triton import deform_conv2d_triton
from mmrotate.models.layers.rroi_align_triton import triton_available
from mmrotate.registry import MODELS

from ..dcfl.layers import DCFLSharedOffsetDeformConv

NEIGHBOURS = ('finer', 'centre', 'coarser')


class SharedOffsetDeformConv(DCFLSharedOffsetDeformConv):
    """3x3 DCNv2 with given offsets and masks: Triton on CUDA, torchvision elsewhere.

    Both give the same result. On the stride-4 map Triton takes about a fifth of the time.
    """

    def forward(self, x: Tensor, offset: Tensor, mask: Tensor) -> Tensor:
        """DCNv2 of ``x`` with external offsets and masks."""
        if triton_available(x.device):
            return deform_conv2d_triton(x, offset, mask, self.weight)
        return super().forward(x, offset, mask)


class ScaleAttention(nn.Module):
    """Squeeze-and-excitation over scales (Eq. 5): one weight per pyramid level."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, 1)

    def forward(self, scales: Tensor) -> Tensor:
        """``[S, B, C, H, W]`` -> weights ``[S, B, 1, 1, 1]``."""
        squeezed = scales.mean(dim=(-2, -1))
        return self.fc2(F.relu(self.fc1(squeezed))).sigmoid()[..., None, None]


class DynamicEncoderLayer(nn.Module):
    """Multi-scale dynamic self-attention (Eq. 4-7); the weights are shared by all levels."""

    def __init__(self, channels: int, num_groups: int = 32) -> None:
        super().__init__()
        # Offsets and DCNv2 masks, learned from the level itself and used for its neighbours.
        self.offset = nn.Conv2d(channels, 3 * 3 * 3, 3, padding=1)
        self.convs = nn.ModuleDict(
            {name: SharedOffsetDeformConv(channels, channels, 3) for name in NEIGHBOURS}
        )
        # NOT IN PAPER: normalisation after the convolutions, as in DyHead. GroupNorm does
        # not depend on the batch size.
        self.norms = nn.ModuleDict(
            {name: nn.GroupNorm(num_groups, channels) for name in NEIGHBOURS}
        )
        self.scale_attn = ScaleAttention(channels)
        self.dyrelu = DyReLU(channels)  # per-channel DyReLU (Eq. 6)

    def forward(self, features: list[Tensor]) -> list[Tensor]:
        """``[B, C, H_i, W_i]`` per level, fine to coarse."""
        outputs = []
        for i, centre in enumerate(features):
            size = centre.shape[-2:]
            offset, mask = self.offset(centre).split([18, 9], dim=1)
            mask = mask.sigmoid()
            # Eq. 4. Neighbours are resized first, so they are sampled at the locations
            # learned from the central level.
            inputs = {'centre': centre}
            if i > 0:
                inputs['finer'] = self._resize(features[i - 1], size)
            if i < len(features) - 1:
                inputs['coarser'] = self._resize(features[i + 1], size)
            scales = torch.stack(
                [self.norms[name](self.convs[name](x, offset, mask)) for name, x in inputs.items()]
            )
            # Eq. 5 and 7: weigh the scales while they are still separate, then sum.
            outputs.append(self.dyrelu((self.scale_attn(scales) * scales).sum(dim=0)))
        return outputs

    @staticmethod
    def _resize(x: Tensor, size: torch.Size) -> Tensor:
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


@MODELS.register_module()
class DynamicEncoder(BaseModule):
    """Stack of :class:`DynamicEncoderLayer`; maps a pyramid to a pyramid of the same shape.

    Args:
        channels (int): Channels of every level. Defaults to 256.
        num_layers (int): Encoder layers. Defaults to 6.
        with_cp (bool): Checkpoint every layer (less memory, slower). Defaults to False.
        init_cfg (dict, optional): Initialization config.
    """

    def __init__(
        self,
        channels: int = 256,
        num_layers: int = 6,
        with_cp: bool = False,
        init_cfg: dict | None = None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        self.with_cp = with_cp
        self.layers = nn.ModuleList([DynamicEncoderLayer(channels) for _ in range(num_layers)])
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # Last, so that the loop does not overwrite it: start as regular convolutions.
        for layer in self.layers:
            nn.init.zeros_(layer.offset.weight)
            nn.init.zeros_(layer.offset.bias)

    def init_weights(self) -> None:
        """Xavier weights and zero offsets."""
        super().init_weights()
        self._reset_parameters()

    def forward(self, features: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        """Refine the pyramid."""
        x = list(features)
        for layer in self.layers:
            if self.with_cp and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return tuple(x)
