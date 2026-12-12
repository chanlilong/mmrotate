# Copyright (c) OpenMMLab. All rights reserved.
import copy

import torch
from mmengine.optim import build_optim_wrapper
from torch import nn

from mmrotate.engine.optimizers import merge_param_groups
from mmrotate.utils import register_all_modules


def _model() -> nn.Module:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.Conv2d(8, 8, 3), nn.BatchNorm2d(8)
    )
    model[2].weight.requires_grad_(False)
    return model


def _wrapper(model: nn.Module, constructor: str | None) -> object:
    cfg = dict(
        type='OptimWrapper',
        optimizer=dict(type='AdamW', lr=1e-2, weight_decay=0.05),
        paramwise_cfg=dict(norm_decay_mult=0, bias_decay_mult=0, bypass_duplicate=True),
    )
    if constructor:
        cfg['constructor'] = constructor
    return build_optim_wrapper(model, cfg)


def test_merge_param_groups_keeps_options_and_order() -> None:
    a, b, c = (nn.Parameter(torch.zeros(1)) for _ in range(3))
    groups = [
        dict(params=[a], lr=0.1, weight_decay=0.0),
        dict(params=[b], lr=0.1, weight_decay=0.05),
        dict(params=c, lr=0.1, weight_decay=0.0),
    ]
    merged = merge_param_groups(groups)
    assert [g['weight_decay'] for g in merged] == [0.0, 0.05]
    assert [len(g['params']) for g in merged] == [2, 1]
    assert merged[0]['params'][0] is a and merged[0]['params'][1] is c


def test_same_training_as_default_constructor() -> None:
    register_all_modules()
    ref_model = _model()
    model = copy.deepcopy(ref_model)
    ref = _wrapper(ref_model, None)
    merged = _wrapper(model, 'MergedGroupsOptimWrapperConstructor')
    ref_groups = ref.optimizer.param_groups
    options = {(g['lr'], g['weight_decay']) for g in ref_groups}
    # one group per parameter becomes one per distinct (lr, weight decay)
    assert len(ref_groups) > len(options) == len(merged.optimizer.param_groups) == 2
    assert sum(len(g['params']) for g in merged.optimizer.param_groups) == len(ref_groups)
    x = torch.randn(2, 3, 12, 12)
    for _ in range(3):
        for m, w in ((ref_model, ref), (model, merged)):
            w.update_params(m(x).square().mean())
    for p, q in zip(ref_model.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
