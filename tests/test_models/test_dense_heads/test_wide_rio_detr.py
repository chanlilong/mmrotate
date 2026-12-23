# Copyright (c) OpenMMLab. All rights reserved.
"""RiO-DETRv2 with a decoder of Dynamic DETR's size: its config, and queries wider than the neck."""

import pytest
import torch
from mmdet.structures import DetDataSample
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData
from torch import nn

from mmrotate.models.dense_heads.rio_detr import RotatedRiODETRHead
from mmrotate.registry import MODELS
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import frozen_config
from mmrotate.utils import register_all_modules

CONFIG = 'rio_detr/vits-dinov3-comer-fast_rio-detrv2-wide-l6-q1000-6e-soda.yaml'
DEEP = 'rio_detr/vits-dinov3-comer-fast_rio-detrv2-l6-q1000-6e-soda.yaml'
BASE = 'rio_detr/vits-dinov3-comer-fast_rio-detrv2-m-q1000-6e-soda.yaml'
DYNAMIC = 'dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-noenc-q1000-rio-6e-soda.yaml'
STRIDES = (4, 8, 16, 32)
DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='needs CUDA'))]  # fmt: skip


def _parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize('device', DEVICES)
def test_queries_wider_than_the_neck_train_every_parameter(device: str) -> None:
    register_all_modules()
    torch.manual_seed(0)
    cfg = dict(
        num_classes=3,
        num_queries=50,
        in_channels=16,
        channels=64,
        strides=STRIDES,
        num_denoising=10,
        decoder=dict(num_layers=6, num_heads=16, feedforward_channels=96),
    )
    head = RotatedRiODETRHead(**ConfigDict(cfg)).to(device)
    x = tuple(torch.rand(2, 16, 256 // s, 256 // s, device=device) for s in STRIDES)
    samples = []
    for n in (12, 3):
        boxes = torch.rand(n, 5, device=device) * torch.tensor([200, 200, 30, 10, 1.5]).to(device)
        boxes[:, :4] += 10
        gts = InstanceData(bboxes=RotatedBoxes(boxes), labels=torch.randint(3, (n,), device=device))
        meta = dict(img_shape=(256, 256), ori_shape=(256, 256), scale_factor=(1.0, 1.0))
        samples.append(DetDataSample(gt_instances=gts, metainfo=meta))
    losses = head.loss(x, samples)
    total = sum(v for k, v in losses.items() if 'loss' in k)
    total.backward()
    assert total.isfinite()
    for name, p in head.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name


def test_config_has_dynamic_detrs_decoder_size_and_the_same_neck() -> None:
    register_all_modules()
    wide, dynamic = (frozen_config(name).model for name in (CONFIG, DYNAMIC))
    assert wide.neck == dynamic.neck
    ours, theirs = (MODELS.build(m.bbox_head).decoder for m in (wide, dynamic))
    assert len(ours.layers) == len(theirs.stages) == 6
    assert _parameters(ours) == pytest.approx(_parameters(theirs), rel=0.01)


def test_config_keeps_training_and_matching() -> None:
    wide, base = frozen_config(CONFIG), frozen_config(BASE)
    assert wide.optim_wrapper == base.optim_wrapper
    a, b = wide.model.bbox_head.to_dict(), base.model.bbox_head.to_dict()
    for head in (a, b):
        head['decoder'] = head['decoder']['type']
        head.pop('channels')
    assert a == b
    assert wide.model.test_cfg == base.model.test_cfg


def test_deep_config_only_adds_layers() -> None:
    deep, base = frozen_config(DEEP), frozen_config(BASE)
    assert deep.optim_wrapper == base.optim_wrapper
    a, b = deep.model.to_dict(), base.model.to_dict()
    assert a['bbox_head']['decoder'].pop('num_layers') == 6
    assert b['bbox_head']['decoder'].pop('num_layers') == 3
    for model in (a, b):  # how the adapter is computed, not what
        model['backbone'].pop('triton_adapter', None)
        model['backbone'].pop('with_cp')
    assert a == b
