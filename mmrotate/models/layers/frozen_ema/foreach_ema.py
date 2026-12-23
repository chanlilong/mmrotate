# Copyright (c) OpenMMLab. All rights reserved.
"""EMA update with a few grouped calls instead of several per parameter."""

import math

import torch
from torch import Tensor, nn

from mmrotate.registry import MODELS

from .frozen_shared_ema import FrozenSharedExpMomentumEMA


@MODELS.register_module()
class ForeachFrozenSharedExpMomentumEMA(FrozenSharedExpMomentumEMA):
    """``FrozenSharedExpMomentumEMA`` whose update runs as multi-tensor operations.

    The parent launches a multiplication and an addition per tensor from Python,
    a thousand small kernels per step during which a fast GPU is mostly idle.
    ``torch._foreach_*`` applies the same two operations to all tensors at once.
    Same state-dict keys, momentum schedule and averaged weights.
    """

    def update_parameters(self, model: nn.Module) -> None:
        """Average the parameters (and buffers, with ``update_buffers``) of ``model``."""
        steps = int(self.steps)
        source = model.state_dict() if self.update_buffers else dict(model.named_parameters())
        if steps == 0:
            self._copy(list(self.avg_parameters.items()), source)
        elif steps % self.interval == 0:
            pairs = [
                (avg.data, source[name].data.to(avg.device))
                for name, avg in self.avg_parameters.items()
                if avg.dtype.is_floating_point
            ]
            momentum = (1 - self.momentum) * math.exp(-float(1 + steps) / self.gamma)
            momentum += self.momentum
            averaged, new = [a for a, _ in pairs], [s for _, s in pairs]
            torch._foreach_mul_(averaged, 1 - momentum)
            torch._foreach_add_(averaged, new, alpha=momentum)
        if not self.update_buffers:
            buffers = dict(model.named_buffers())
            self._copy(list(self.module.named_buffers()), buffers)
        self.steps += 1

    @staticmethod
    def _copy(targets: list[tuple[str, Tensor]], source: dict[str, Tensor]) -> None:
        if targets:
            torch._foreach_copy_([t.data for _, t in targets], [source[k].data for k, _ in targets])
