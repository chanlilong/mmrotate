# Copyright (c) OpenMMLab. All rights reserved.
import copy

import pytest
import torch
from mmdet.models.layers import ExpMomentumEMA
from torch import nn

from mmrotate.registry import MODELS


@pytest.mark.parametrize('update_buffers', [True, False])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_foreach_ema_matches_mmdet(update_buffers: bool, device: str) -> None:
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.Linear(4, 4)).to(device)
    model[2].requires_grad_(False)
    cfg = dict(momentum=0.0002, gamma=20, update_buffers=update_buffers)
    ref = ExpMomentumEMA(model, **cfg)
    ema = MODELS.build(dict(type='ForeachFrozenSharedExpMomentumEMA', model=model, **cfg))
    assert list(ema.state_dict()) == list(ref.state_dict())
    for _ in range(12):
        with torch.no_grad():
            for t in [*model[:2].parameters(), *model[1].buffers()]:
                t.add_(torch.randn_like(t.float()).to(t.dtype))
        ref.update_parameters(model)
        ema.update_parameters(model)
    for (k, a), b in zip(ema.state_dict().items(), ref.state_dict().values(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6, msg=k)
    # Checkpoints of either load into the other.
    copy.deepcopy(ref).load_state_dict(ema.state_dict(), strict=True)
    ema.load_state_dict(ref.state_dict(), strict=True)
