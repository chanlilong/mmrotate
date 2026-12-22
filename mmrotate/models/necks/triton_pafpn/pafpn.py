# Copyright (c) OpenMMLab. All rights reserved.
"""``CSPNeXtPAFPN`` in channels-last memory with fused BN + SiLU kernels."""

from __future__ import annotations

from mmdet.models.necks import CSPNeXtPAFPN
from torch import Tensor

from mmrotate.models.layers.bn_act_triton import enable_fused_bn_silu
from mmrotate.models.layers.bn_act_triton.conv_module import channels_last
from mmrotate.registry import MODELS


@MODELS.register_module()
class TritonCSPNeXtPAFPN(CSPNeXtPAFPN):
    """``mmdet.CSPNeXtPAFPN`` with a cheaper training step.

    Same arguments, parameters, state-dict keys and computation. The maps stay
    in channels-last memory, and every BN / SyncBN + SiLU pair runs as one
    kernel while training (``layers/bn_act_triton``).
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        if not enable_fused_bn_silu(self):
            raise ValueError('TritonCSPNeXtPAFPN needs BN or SyncBN with SiLU.')

    def forward(self, inputs: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        """Same as the parent, on channels-last inputs."""
        return super().forward(tuple(channels_last(x) for x in inputs))
