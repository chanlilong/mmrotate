# Copyright (c) OpenMMLab. All rights reserved.
"""Optimiser wrapper constructor that merges equal parameter groups.

With a ``paramwise_cfg``, mmengine's ``DefaultOptimWrapperConstructor`` gives
every parameter its own group. ``torch.optim`` then runs its update once per
group, in Python: several hundred times per step for a detector, although only
a handful of distinct (lr, weight decay) settings exist. For a fast step this
loop costs as much as the neck.

:class:`MergedGroupsOptimWrapperConstructor` builds the same groups and then
merges those with identical options, so the optimiser updates all their
parameters in one multi-tensor call. Every parameter keeps its own options,
and the update of a parameter does not depend on its group, so the training
is the same.
"""

from mmengine.optim import DefaultOptimWrapperConstructor
from torch import nn

from mmrotate.registry import OPTIM_WRAPPER_CONSTRUCTORS


def merge_param_groups(groups: list[dict]) -> list[dict]:
    """Merge the groups whose options (everything but ``params``) are equal.

    The order of the first occurrence of each option set is kept.
    """
    merged: dict[tuple, dict] = {}
    for group in groups:
        options = {k: v for k, v in group.items() if k != 'params'}
        key = tuple(sorted((k, repr(v)) for k, v in options.items()))
        params = group['params']
        params = [params] if isinstance(params, nn.Parameter) else list(params)
        if key not in merged:
            merged[key] = dict(options, params=[])
        merged[key]['params'].extend(params)
    return list(merged.values())


@OPTIM_WRAPPER_CONSTRUCTORS.register_module()
class MergedGroupsOptimWrapperConstructor(DefaultOptimWrapperConstructor):
    """``DefaultOptimWrapperConstructor`` with equal parameter groups merged.

    Same arguments and the same ``paramwise_cfg`` semantics as the parent.
    """

    def add_params(
        self,
        params: list[dict],
        module: nn.Module,
        prefix: str = '',
        is_dcn_module: int | float | None = None,
    ) -> None:
        super().add_params(params, module, prefix=prefix, is_dcn_module=is_dcn_module)
        if prefix == '':  # the recursion over the sub-modules has finished
            params[:] = merge_param_groups(params)
