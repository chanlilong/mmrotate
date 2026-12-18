# Copyright (c) OpenMMLab. All rights reserved.
"""Rotary position embedding in the self-attention of Dynamic DETR's RiO decoder."""

import pytest
import torch
from mmdet.structures import DetDataSample
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData
from torch import Tensor, nn

from mmrotate.models.dense_heads.dynamic_detr import RiODynamicDecoder, RiODynamicRoPEDecoder
from mmrotate.models.dense_heads.dynamic_detr.rope_decoder import (
    BoxRotary,
    apply_rotary,
    rotary_self_attention,
)
from mmrotate.models.dense_heads.rio_detr import RotatedRiODETRHead
from mmrotate.registry import MODELS
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import frozen_config
from mmrotate.utils import register_all_modules

BASE = 'dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-noenc-q1000-rio-6e-soda.yaml'
CONFIG = 'dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-noenc-q1000-rio-rope-6e-soda.yaml'
STRIDES = (4, 8, 16, 32)
DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='needs CUDA'))]  # fmt: skip


def _boxes(num: int = 12) -> Tensor:
    """Normalised boxes away from the border, sides of 5 to 50 px at a unit of 256."""
    boxes = torch.rand(2, num, 5)
    boxes[..., :2] = 0.2 + 0.4 * boxes[..., :2]
    boxes[..., 2:4] = 0.02 + 0.18 * boxes[..., 2:4]
    return boxes


def _attention(dropout: float = 0.0) -> nn.MultiheadAttention:
    return nn.MultiheadAttention(64, 4, dropout=dropout, batch_first=True)


def _mask(num: int = 12) -> Tensor:
    """The second half sees nothing of the first, as with denoising queries."""
    mask = torch.zeros(num, num, dtype=torch.bool)
    mask[num // 2 :, : num // 2] = True
    return mask


@pytest.mark.parametrize('masked', [False, True])
def test_without_rotation_it_is_plain_attention(masked: bool) -> None:
    torch.manual_seed(0)
    attn, query = _attention(), torch.rand(2, 12, 64)
    mask = _mask() if masked else None
    still = torch.stack([torch.ones(2, 1, 12, 8), torch.zeros(2, 1, 12, 8)])
    expected = attn(query, query, query, attn_mask=mask, need_weights=False)[0]
    assert torch.allclose(rotary_self_attention(attn, query, still, mask), expected, atol=1e-6)


def test_masked_queries_have_no_influence() -> None:
    torch.manual_seed(0)
    attn, query, rotation = _attention(), torch.rand(2, 12, 64), BoxRotary(16)(_boxes(), 256.0)
    changed = query.clone()
    changed[:, :6] += 1
    before = rotary_self_attention(attn, query, rotation, _mask())
    after = rotary_self_attention(attn, changed, rotation, _mask())
    assert torch.allclose(before[:, 6:], after[:, 6:], atol=1e-6)
    assert not torch.allclose(before[:, :6], after[:, :6], atol=1e-3)


def test_rotation_keeps_lengths_and_dtype() -> None:
    x = torch.rand(2, 4, 12, 16)
    rotation = BoxRotary(16)(_boxes(), 256.0)
    assert torch.allclose(apply_rotary(x, rotation).norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert apply_rotary(x.bfloat16(), rotation).dtype == torch.bfloat16


def _products(boxes: Tensor, unit: float) -> Tensor:
    """Products of all queries with all keys, the only thing attention takes from positions."""
    torch.manual_seed(1)
    q, k = torch.rand(2, 2, 4, 12, 64)
    rotation = BoxRotary(64)(boxes, unit)
    return apply_rotary(q, rotation) @ apply_rotary(k, rotation).transpose(-2, -1)


def test_attention_depends_on_offsets_and_side_ratios_only() -> None:
    boxes = _boxes()
    reference = _products(boxes, 256.0)
    shifted = boxes + torch.tensor([0.1, -0.05, 0, 0, 0])
    assert torch.allclose(_products(shifted, 256.0), reference, atol=1e-3)
    larger = boxes * torch.tensor([1, 1, 2.0, 2.0, 1])
    assert torch.allclose(_products(larger, 256.0), reference, atol=1e-3)
    turned = boxes + torch.tensor([0, 0, 0, 0, 0.3])
    assert torch.equal(_products(turned, 256.0), reference)
    # The positions do matter: the same boxes in another arrangement.
    assert not torch.allclose(_products(boxes.flip(1), 256.0), reference, atol=1e-1)


def test_attention_does_not_depend_on_the_image_size() -> None:
    """The same pixels in an image twice as large."""
    boxes = _boxes()
    halved = boxes * torch.tensor([0.5, 0.5, 0.5, 0.5, 1])
    assert torch.allclose(_products(halved, 512.0), _products(boxes, 256.0), atol=1e-3)


def test_wavelengths_span_the_given_range() -> None:
    rotary = BoxRotary(64, centre_waves=(8, 1600), size_waves=(1, 20))
    waves = 2 * torch.pi / rotary.centre_freq
    assert len(waves) == 8
    assert torch.allclose(waves[[0, -1]], torch.tensor([8.0, 1600.0]))
    assert torch.allclose(waves[1:] / waves[:-1], (waves[1] / waves[0]).expand(7))
    assert torch.allclose((2 * torch.pi / rotary.size_freq)[[0, -1]], torch.tensor([1.0, 20.0]))


def test_degenerate_boxes_stay_finite() -> None:
    boxes = torch.tensor([[[0.5, 0.5, 0.0, 0.0, 0.5], [1e-6, 1e-6, 1e-6, 1e-6, 0.0]]])
    assert BoxRotary(64)(boxes, 800.0).isfinite().all()


@pytest.mark.parametrize(
    'kwargs', [dict(head_channels=12), dict(head_channels=16, centre_waves=(0, 10)),
               dict(head_channels=16, size_waves=(20, 1))])  # fmt: skip
def test_rejects_bad_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError, match='must be'):
        BoxRotary(**kwargs)


def test_same_parameters_and_initialisation_as_the_sine_decoder() -> None:
    states = []
    for decoder in (RiODynamicDecoder, RiODynamicRoPEDecoder):
        torch.manual_seed(0)
        states.append(decoder(32, 3, STRIDES, num_layers=2).state_dict())
    assert states[0].keys() == states[1].keys()
    for name, value in states[0].items():
        assert torch.equal(value, states[1][name]), name


def _head(with_cp: bool = False) -> RotatedRiODETRHead:
    register_all_modules()
    decoder = dict(
        type='RiODynamicRoPEDecoder',
        num_layers=3,
        feedforward_channels=64,
        dropout=0.0,
        with_cp=with_cp,
    )
    test_cfg = ConfigDict(score_thr=0.0, nms=None, max_per_img=20, min_bbox_size=0)
    return RotatedRiODETRHead(3, 40, 16, 32, STRIDES, decoder=decoder, test_cfg=test_cfg)


def _pyramid(device: str) -> tuple[Tensor, ...]:
    return tuple(torch.rand(2, 16, 256 // s, 256 // s, device=device) for s in STRIDES)


def _samples(device: str) -> list[DetDataSample]:
    boxes = torch.tensor([[60.0, 70, 30, 12, 0.4], [180, 100, 16, 8, -1.2]], device=device)
    gts = InstanceData(bboxes=RotatedBoxes(boxes), labels=torch.tensor([0, 2], device=device))
    return [DetDataSample(gt_instances=gts, metainfo=dict(img_shape=(256, 256)))] * 2


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('amp', [False, True])
def test_training_step_reaches_every_parameter(device: str, amp: bool) -> None:
    torch.manual_seed(0)
    head = _head().to(device)
    with torch.autocast(device, torch.bfloat16, enabled=amp):
        losses = head.loss(_pyramid(device), _samples(device))
    sum(v for k, v in losses.items() if 'loss' in k).backward()
    for name, p in head.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name


def test_checkpointing_changes_nothing() -> None:
    results = []
    for with_cp in (False, True):
        torch.manual_seed(0)
        head = _head(with_cp)
        losses = head.loss(_pyramid('cpu'), _samples('cpu'))
        sum(v for k, v in losses.items() if 'loss' in k).backward()
        results.append((losses['loss_kld'], head.query_embed.weight.grad))
    assert torch.allclose(results[0][0], results[1][0])
    assert torch.allclose(results[0][1], results[1][1], atol=1e-6)


def test_predicts() -> None:
    head = _head().eval()
    with torch.no_grad():
        results = head.predict(_pyramid('cpu'), _samples('cpu'))
    assert len(results) == 2 and len(results[0]) == 20


def test_config_only_changes_the_self_attention() -> None:
    register_all_modules()
    base, rope = frozen_config(BASE), frozen_config(CONFIG)
    decoder = rope.model.bbox_head.decoder
    assert isinstance(MODELS.build(rope.model.bbox_head).decoder, RiODynamicRoPEDecoder)
    decoder.pop('rotary')
    decoder.type = 'RiODynamicDecoder'
    assert rope.model == base.model
    assert rope.optim_wrapper == base.optim_wrapper
