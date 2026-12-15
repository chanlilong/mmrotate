# Copyright (c) OpenMMLab. All rights reserved.
"""Freeze parts of a model during training: the linear-probe protocol of SupCon.

SupCon (Khosla et al., 2020) judges an encoder by freezing it and training only a linear
classifier on top. For a single-stage detector that is: the neck and the class towers frozen,
the classifier (``bbox_head.rtm_cls``) and the box branch trained. :class:`FreezeModulesHook`
does this on any model, by module name, after ``load_from`` has loaded the weights.
"""

from __future__ import annotations

from collections.abc import Sequence

from mmengine.hooks import Hook
from mmengine.logging import print_log
from mmengine.model import is_model_wrapper
from mmengine.runner import Runner
from torch import nn

from mmrotate.registry import HOOKS


def resolve_modules(model: nn.Module, names: Sequence[str]) -> list[nn.Module]:
    """The submodules called ``names`` (dotted paths such as ``bbox_head.cls_convs``)."""
    if is_model_wrapper(model):
        model = model.module
    out = []
    for name in names:
        try:
            out.append(model.get_submodule(name))
        except AttributeError as err:
            raise ValueError(f'{type(model).__name__} has no submodule {name!r}') from err
    return out


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """``(trainable, frozen)`` parameter counts; shared parameters count once."""
    trainable = frozen = 0
    for p in model.parameters():
        if p.requires_grad:
            trainable += p.numel()
        else:
            frozen += p.numel()
    return trainable, frozen


@HOOKS.register_module()
class FreezeModulesHook(Hook):
    """Keep the named modules fixed during training, optionally until an epoch.

    A frozen module gets ``requires_grad=False`` and is kept in eval mode, so its batch-norm
    running statistics stay as loaded too. The optimizer already holds its parameters (it is
    built before training starts); they get no gradient, and AdamW / SGD skip them.

    Args:
        modules: Dotted names of the modules to freeze, e.g. ``['neck', 'bbox_head.cls_convs']``.
        unfreeze_epoch: From this (0-based) epoch on the modules train like the rest: linear
            probing, then fine-tuning (LP-FT). None (default): frozen to the end.
        eval_mode: Keep the frozen modules in eval mode (default). False only lets the batch
            norm statistics follow the data while the weights stay fixed.
    """

    priority = 'NORMAL'

    def __init__(
        self,
        modules: Sequence[str],
        unfreeze_epoch: int | None = None,
        eval_mode: bool = True,
    ) -> None:
        if not modules:
            raise ValueError('FreezeModulesHook needs at least one module name')
        if unfreeze_epoch is not None and unfreeze_epoch < 0:
            raise ValueError(f'unfreeze_epoch must be >= 0, got {unfreeze_epoch}')
        self.modules = tuple(modules)
        self.unfreeze_epoch = unfreeze_epoch
        self.eval_mode = eval_mode
        self.frozen = False

    def _set(self, runner: Runner, frozen: bool) -> None:
        for module in resolve_modules(runner.model, self.modules):
            module.requires_grad_(not frozen)
            if frozen and self.eval_mode:
                module.eval()
        self.frozen = frozen
        trainable, fixed = count_parameters(runner.model)
        state = 'frozen' if frozen else 'unfrozen'
        print_log(
            f'FreezeModulesHook: {", ".join(self.modules)} {state} at epoch {runner.epoch}; '
            f'{trainable:,} trainable and {fixed:,} frozen parameters',
            'current',
        )

    def _due(self, epoch: int) -> bool:
        return self.unfreeze_epoch is not None and epoch >= self.unfreeze_epoch

    def before_train(self, runner: Runner) -> None:
        # After load_from / resume: a resumed LP-FT run past its switch starts unfrozen.
        if not self._due(runner.epoch):
            self._set(runner, frozen=True)

    def before_train_epoch(self, runner: Runner) -> None:
        if self.frozen and self._due(runner.epoch):
            self._set(runner, frozen=False)

    def before_train_iter(
        self, runner: Runner, batch_idx: int, data_batch: dict | tuple | list | None = None
    ) -> None:
        # The loop calls model.train() at every epoch start, after before_train_epoch.
        if self.frozen and self.eval_mode:
            for module in resolve_modules(runner.model, self.modules):
                if module.training:
                    module.eval()
