# Copyright (c) OpenMMLab. All rights reserved.
"""Dynamic DETR's decoder inside the RiO-DETRv2 head."""

import math

import pytest
import torch
from mmdet.structures import DetDataSample
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.models.dense_heads.dynamic_detr import RiODynamicDecoder
from mmrotate.models.dense_heads.rio_detr import RotatedRiODETRHead
from mmrotate.models.dense_heads.rio_detr.geometry import wrap_half
from mmrotate.registry import MODELS
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import frozen_config
from mmrotate.utils import register_all_modules

CONFIG = 'dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-q1000-rio-6e-soda.yaml'
NO_ENCODER = 'dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-noenc-q1000-rio-6e-soda.yaml'
STRIDES = (4, 8, 16, 32)
DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='needs CUDA'))]  # fmt: skip


def _pyramid(batch: int, device: str = 'cpu') -> tuple[Tensor, ...]:
    return tuple(torch.rand(batch, 16, 256 // s, 256 // s, device=device) for s in STRIDES)


def _head(with_cp: bool = False) -> RotatedRiODETRHead:
    register_all_modules()
    decoder = dict(
        type='RiODynamicDecoder',
        num_layers=3,
        feedforward_channels=64,
        dropout=0.0,
        with_cp=with_cp,
    )
    test_cfg = ConfigDict(score_thr=0.0, nms=None, max_per_img=20, min_bbox_size=0)
    return RotatedRiODETRHead(3, 40, 16, 32, STRIDES, decoder=decoder, test_cfg=test_cfg)


def _samples(device: str) -> list[DetDataSample]:
    boxes = torch.tensor([[60.0, 70, 30, 12, 0.4], [180, 100, 16, 8, -1.2]], device=device)
    gts = InstanceData(bboxes=RotatedBoxes(boxes), labels=torch.tensor([0, 2], device=device))
    return [DetDataSample(gt_instances=gts, metainfo=dict(img_shape=(256, 256)))] * 2


@pytest.mark.parametrize('device', DEVICES)
def test_training_step_reaches_every_parameter(device: str) -> None:
    torch.manual_seed(0)
    head = _head().to(device)
    losses = head.loss(_pyramid(2, device), _samples(device))
    sum(v for k, v in losses.items() if 'loss' in k).backward()
    for name, p in head.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name


def test_checkpointing_changes_nothing() -> None:
    results = []
    for with_cp in (False, True):
        torch.manual_seed(0)
        head = _head(with_cp)
        losses = head.loss(_pyramid(2), _samples('cpu'))
        sum(v for k, v in losses.items() if 'loss' in k).backward()
        results.append((losses['loss_kld'], head.query_embed.weight.grad))
    assert torch.allclose(results[0][0], results[1][0])
    assert torch.allclose(results[0][1], results[1][1], atol=1e-6)


def test_query_sees_the_angle_only_through_its_region() -> None:
    """On constant maps the regions of all angles are equal, so the queries must be too."""
    decoder = RiODynamicDecoder(32, 3, STRIDES, num_layers=1, feedforward_channels=64).eval()
    features = [torch.ones(1, 32, 256 // s, 256 // s) for s in STRIDES]
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.05, a] for a in (0.0, 0.3, 0.8)]])
    out = decoder(torch.zeros(1, 3, 32), boxes, features, torch.empty(0), 256.0)[0][0]
    assert torch.allclose(out.logits[0, 0], out.logits[0, 1], atol=1e-5)
    assert torch.allclose(out.logits[0, 0], out.logits[0, 2], atol=1e-5)
    assert wrap_half(out.boxes[0, :, 4] - boxes[0, :, 4]).abs().max() < 1e-5


def test_pools_the_region_in_pixels() -> None:
    decoder = RiODynamicDecoder(32, 3, STRIDES, num_layers=1)
    seen = []
    decoder.roi_pool.forward = lambda features, regions: (
        seen.append(regions) or torch.zeros(regions.shape[1], 49, 32)
    )
    features = [torch.ones(1, 32, 256 // s, 256 // s) for s in STRIDES]
    boxes = torch.tensor([[[0.5, 0.25, 0.1, 1e-5, 0.5]]])
    decoder(torch.zeros(1, 1, 32), boxes, features, torch.empty(0), 256.0)
    expected = torch.tensor([128.0, 64, 25.6, 1.0, math.pi / 2])
    assert torch.allclose(seen[0][0, 0], expected)


def test_config_builds_the_detector_parts() -> None:
    register_all_modules()
    cfg = frozen_config(CONFIG).model
    head = MODELS.build(cfg.bbox_head)
    assert isinstance(head.decoder, RiODynamicDecoder) and len(head.decoder.stages) == 6
    assert [n.type for n in cfg.neck] == ['mmdet.CSPNeXtPAFPN', 'DynamicEncoder']
    assert cfg.test_cfg.nms is None


def test_config_without_encoder_only_drops_the_encoder() -> None:
    full, plain = frozen_config(CONFIG).model, frozen_config(NO_ENCODER).model
    assert plain.neck == full.neck[0]
    assert plain.bbox_head == full.bbox_head
    assert plain.test_cfg == full.test_cfg
