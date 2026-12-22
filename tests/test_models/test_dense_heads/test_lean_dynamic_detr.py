# Copyright (c) OpenMMLab. All rights reserved.
"""The Dynamic DETR decoder with small filters."""

import pytest
import torch
from mmdet.structures import DetDataSample
from mmengine.structures import InstanceData
from torch import Tensor, nn

from mmrotate.models.dense_heads.dynamic_detr import LeanRiODynamicDecoder
from mmrotate.models.dense_heads.dynamic_detr.lean_decoder import LeanDynamicConv
from mmrotate.models.dense_heads.rio_detr import RotatedRiODETRHead
from mmrotate.models.layers.rroi_align_triton import triton_available
from mmrotate.registry import MODELS
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import frozen_config
from mmrotate.utils import register_all_modules

CONFIG = 'dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-noenc-lean-q1000-rio-6e-soda.yaml'
BASE = 'dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-noenc-q1000-rio-6e-soda.yaml'
STRIDES = (4, 8, 16, 32)
DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='needs CUDA'))]  # fmt: skip


def _run(layer: LeanDynamicConv, bins: Tensor, query: Tensor) -> list[Tensor]:
    out = layer(bins, query)
    weight = torch.linspace(-1, 1, out.numel(), device='cuda').view_as(out)
    return [
        out,
        *torch.autograd.grad((out.float() * weight).sum(), [bins, query, *layer.parameters()]),
    ]


@pytest.mark.skipif(not triton_available(), reason='needs CUDA and triton')
@pytest.mark.parametrize('dtype,tol', [(torch.float32, 1e-3), (torch.bfloat16, 0.05)])
@pytest.mark.parametrize('keep', [True, False])
@pytest.mark.parametrize('channels,region_channels', [(128, 32), (256, 64), (32, 64)])
def test_triton_matches_torch(
    dtype: torch.dtype, tol: float, keep: bool, channels: int, region_channels: int
) -> None:
    torch.manual_seed(0)
    ref = LeanDynamicConv(channels, region_channels, 7, 'torch')
    new = LeanDynamicConv(channels, region_channels, 7, 'triton', keep)
    new.load_state_dict(ref.state_dict())
    ref, new = ref.cuda(), new.cuda()
    bins = torch.randn(60, 49, channels).cuda().requires_grad_()
    query = torch.randn(2, 30, channels).cuda().requires_grad_()
    with torch.autocast('cuda', dtype, enabled=dtype != torch.float32):
        expected, actual = _run(ref, bins, query), _run(new, bins, query)
    for a, b in zip(actual, expected, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert (a.float() - b.float()).norm() <= tol * b.float().norm()


@pytest.mark.parametrize('device', DEVICES)
def test_training_step_reaches_every_parameter(device: str) -> None:
    register_all_modules()
    torch.manual_seed(0)
    decoder = dict(
        type='LeanRiODynamicDecoder', num_layers=3, feedforward_channels=64, region_channels=32
    )
    head = RotatedRiODETRHead(3, 40, 16, 64, STRIDES, decoder=decoder).to(device)
    pyramid = tuple(torch.rand(2, 16, 256 // s, 256 // s, device=device) for s in STRIDES)
    boxes = torch.tensor([[60.0, 70, 30, 12, 0.4], [180, 100, 16, 8, -1.2]], device=device)
    gts = InstanceData(bboxes=RotatedBoxes(boxes), labels=torch.tensor([0, 2], device=device))
    samples = [DetDataSample(gt_instances=gts, metainfo=dict(img_shape=(256, 256)))] * 2
    losses = head.loss(pyramid, samples)
    sum(v for k, v in losses.items() if 'loss' in k).backward()
    for name, p in head.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name


def _parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_config_has_rtmdets_neck_and_size() -> None:
    register_all_modules()
    model = frozen_config(CONFIG).model
    head, neck = MODELS.build(model.bbox_head), MODELS.build(model.neck)
    assert isinstance(head.decoder, LeanRiODynamicDecoder) and len(head.decoder.stages) == 3
    # Fast CoMer + RTMDet: neck 11.110 M, neck + head + adapter 19.728 M. The adapter of this
    # config has 6.246 M.
    assert _parameters(neck) == pytest.approx(11.110e6, rel=1e-3)
    assert _parameters(head) == pytest.approx(2.208e6, rel=1e-3)
    assert 6.246e6 + _parameters(neck) + _parameters(head) < 19.728e6


def test_config_keeps_training_and_matching() -> None:
    lean, base = frozen_config(CONFIG), frozen_config(BASE)
    assert lean.optim_wrapper == base.optim_wrapper
    assert lean.model.test_cfg == base.model.test_cfg
    for cfg in (lean, base):
        for key in ('decoder', 'channels', 'in_channels'):
            cfg.model.bbox_head.pop(key)
    assert lean.model.bbox_head == base.model.bbox_head
