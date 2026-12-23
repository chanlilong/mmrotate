# Copyright (c) OpenMMLab. All rights reserved.
"""Fused BN + SiLU inside mmcv's ``ConvModule``, switched on in place."""

from __future__ import annotations

import torch
import torch.distributed as dist
from mmcv.cnn import ConvModule
from mmengine.utils.dl_utils.parrots_wrapper import SyncBatchNorm
from torch import Tensor, nn

from .function import batch_norm_silu

# mmengine builds ``SyncBN`` as its own subclass, which only changes the input check.
_NORMS = (nn.BatchNorm2d, nn.SyncBatchNorm, SyncBatchNorm)


def _group(norm: nn.Module) -> dist.ProcessGroup | None:
    """The processes whose statistics ``norm`` shares, or ``None`` for local statistics."""
    if not isinstance(norm, nn.SyncBatchNorm):
        return None
    if not (dist.is_available() and dist.is_initialized()):
        return None
    group = norm.process_group or dist.group.WORLD
    return group if dist.get_world_size(group) > 1 else None


class FusedConvModule(ConvModule):
    """``ConvModule`` (conv, BN, SiLU) with the last two fused while training on CUDA."""

    def forward(self, x: Tensor, activate: bool = True, norm: bool = True) -> Tensor:
        bn = self.norm
        if not (activate and norm and bn.training and x.is_cuda):
            return super().forward(x, activate, norm)
        if self.with_explicit_padding:
            x = self.padding_layer(x)
        x = self.conv(x)
        if bn.num_batches_tracked is not None:
            bn.num_batches_tracked.add_(1)
        return batch_norm_silu(
            x, bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.momentum, bn.eps, _group(bn)
        )


def _supported(module: nn.Module) -> bool:
    return (
        type(module) is ConvModule
        and tuple(module.order) == ('conv', 'norm', 'act')
        and module.with_norm
        and module.with_activation
        and type(module.norm) in _NORMS
        and module.norm.affine
        and module.norm.track_running_stats
        and module.norm.momentum is not None
        and isinstance(module.activate, nn.SiLU)
    )


def enable_fused_bn_silu(module: nn.Module) -> int:
    """Fuse BN + SiLU of every matching ``ConvModule`` in ``module``; returns their number.

    Swaps the class of the modules, so parameters, buffers and state-dict keys
    do not change. Evaluation, CPU tensors and other layer orders are unchanged.
    """
    count = 0
    for m in module.modules():
        if _supported(m):
            m.__class__ = FusedConvModule
            count += 1
    return count


def channels_last(x: Tensor) -> Tensor:
    """``x`` in channels-last memory on CUDA (no copy when it already is)."""
    return x.contiguous(memory_format=torch.channels_last) if x.is_cuda else x
