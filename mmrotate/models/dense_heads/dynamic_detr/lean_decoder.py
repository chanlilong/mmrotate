# Copyright (c) OpenMMLab. All rights reserved.
"""``RiODynamicDecoder`` with small filters, for a detector of RTMDet's size.

A filter of ``C x C`` values takes a linear layer of ``C ** 3`` parameters per stage (16.8 M at
256 channels). Here a linear layer first narrows the pooled region to ``region_channels`` (D), as
the bottleneck of a residual block does, and the query makes a ``D x D`` filter for it. The filter
layer then has ``C * D ** 2`` parameters, and the layer that reads the flattened region shrinks by
``C / D``.
"""

from __future__ import annotations

from torch import Tensor, nn

from mmrotate.registry import MODELS

from .decoder import DynamicConv
from .rio_decoder import RiODynamicDecoder, RiODynamicStage


class LeanDynamicConv(DynamicConv):
    """``DynamicConv`` on a region narrowed from ``channels`` to ``region_channels``.

    Args:
        channels (int): Query and feature channels.
        region_channels (int): Channels of the region and of its filter.
        roi_size (int): RoI bins per side.
        backend (str): See :class:`DynamicConv`; Triton needs ``region_channels`` to be a power of
            two of at least 32.
        keep_filters (bool): See :class:`DynamicConv`.
    """

    def __init__(
        self,
        channels: int,
        region_channels: int,
        roi_size: int,
        backend: str = 'auto',
        keep_filters: bool = True,
    ) -> None:
        super().__init__(region_channels, roi_size, backend, keep_filters)
        self.reduce = nn.Linear(channels, region_channels)
        self.fc_kernel = nn.Linear(channels, region_channels * region_channels)
        self.out = nn.Linear(roi_size * roi_size * region_channels, channels)

    def forward(self, bins: Tensor, query: Tensor) -> Tensor:
        """``[B * Q, R * R, C]`` bins and ``[B, Q, C]`` queries -> ``[B, Q, C]``."""
        return super().forward(self.reduce(bins), query)


class LeanRiODynamicStage(RiODynamicStage):
    """``RiODynamicStage`` with :class:`LeanDynamicConv`.

    Args:
        channels (int): Query and feature channels.
        roi_size (int): RoI bins per side.
        region_channels (int): See :class:`LeanDynamicConv`. Defaults to 32.
        conv_backend (str): See :class:`DynamicConv`.
        keep_filters (bool): See :class:`DynamicConv`.
        **kwargs: See :class:`RiODynamicStage`.
    """

    def __init__(
        self,
        channels: int,
        roi_size: int,
        region_channels: int = 32,
        conv_backend: str = 'auto',
        keep_filters: bool = True,
        **kwargs: int | float,
    ) -> None:
        super().__init__(channels, roi_size, **kwargs)
        self.cross_attn = LeanDynamicConv(
            channels, region_channels, roi_size, conv_backend, keep_filters
        )
        for p in self.cross_attn.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)


@MODELS.register_module()
class LeanRiODynamicDecoder(RiODynamicDecoder):
    """``RiODynamicDecoder`` with small filters; also takes ``region_channels``."""

    stage_type = LeanRiODynamicStage
