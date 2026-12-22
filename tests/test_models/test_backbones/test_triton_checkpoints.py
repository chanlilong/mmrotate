# Copyright (c) OpenMMLab. All rights reserved.
"""Checkpoints of the plain configs load into the Triton configs, and back."""

from pathlib import Path

import pytest
from mmengine.config import Config
from torch import nn

from mmrotate.registry import MODELS
from mmrotate.utils import register_all_modules

_CONFIGS = Path(__file__).parents[3] / 'configs'
_SODA = 'comer_fast/vits-dinov3-comer-fast-tov-exactvit{}_rtmdet-p2-{}.yaml'
_DOTA = 'comer_fast/cradiov4-so400m-comer-fast-narrow512{}_rtmdet-p2-nwd-dsl-rka-3x-dota_ms.yaml'
_DETR = 'dynamic_detr/vits-dinov3-comer-fast{}_dynamic-detr-noenc-q1000-rio-6e-soda.yaml'


def _build(path: str) -> tuple[nn.Module, Config]:
    cfg = Config.fromfile(str(_CONFIGS / path))
    if 'checkpoint' in cfg.model.backbone:  # pretrained weights that may not be here
        cfg.model.backbone.checkpoint = None
    return MODELS.build(cfg.model), cfg


@pytest.mark.parametrize(
    ('old', 'new'),
    [
        (_SODA.format('', '6e-soda'), _SODA.format('-triton', '6e-soda')),
        (_SODA.format('', 'nwd-dsl-rka-6e-soda'), _SODA.format('-triton', 'nwd-dsl-rka-6e-soda')),
        (_DOTA.format(''), _DOTA.format('-triton2')),
        (_DOTA.format('-triton'), _DOTA.format('-triton2')),
        (_DETR.format(''), _DETR.format('-triton')),
    ],
)
def test_checkpoints_are_interchangeable(old: str, new: str) -> None:
    register_all_modules()
    (a, cfg_a), (b, cfg_b) = _build(old), _build(new)
    shapes = {k: (v.shape, v.dtype) for k, v in a.state_dict().items()}
    assert shapes == {k: (v.shape, v.dtype) for k, v in b.state_dict().items()}
    b.load_state_dict(a.state_dict(), strict=True)
    a.load_state_dict(b.state_dict(), strict=True)
    # The optimiser state is saved by parameter order.
    trainable = [[n for n, p in m.named_parameters() if p.requires_grad] for m in (a, b)]
    assert trainable[0] == trainable[1]
    for key in ('train_dataloader', 'param_scheduler', 'train_cfg'):
        assert cfg_a[key] == cfg_b[key]
    assert cfg_a.optim_wrapper.paramwise_cfg == cfg_b.optim_wrapper.paramwise_cfg
