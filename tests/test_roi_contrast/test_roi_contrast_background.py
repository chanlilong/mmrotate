# Copyright (c) OpenMMLab. All rights reserved.
"""Background boxes as negatives of the contrastive losses (sampling.background)."""

import math

import pytest
import torch
import torch.nn.functional as F
from mmdet.structures import DetDataSample
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData

from mmrotate.registry import MODELS
from mmrotate.roi_contrast import (
    background_cosine,
    class_averaged_supcon,
    instance_info_nce,
    max_iou_with,
    rotated_iou,
    sample_background,
)
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import frozen_config, real_config
from mmrotate.utils import register_all_modules

TAU = 0.1
H, W = 128, 160
GT = torch.tensor(
    [[40.0, 30, 20, 8, 0.3], [70.0, 60, 12, 12, -1.0], [20.0, 80, 30, 6, 1.2], [90, 20, 9, 9, 0]]
)


def _data(seed: int = 0) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    z = F.normalize(torch.randn(10, 8, generator=g), dim=1)
    bg = F.normalize(torch.randn(5, 8, generator=g), dim=1)
    inst = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2, 1, 1])
    weights = torch.rand(10, generator=g) * 0.3 + 0.7
    return z, bg, inst, labels, weights


def ref_info_nce(z, inst, weights, bg, w_bg) -> float:  # noqa: ANN001
    total, norm = 0.0, 0.0
    for i in range(len(z)):
        pos = [j for j in range(len(z)) if j != i and inst[j] == inst[i]]
        denom = sum(math.exp(float(z[i] @ z[a]) / TAU) for a in range(len(z)) if a != i)
        denom += w_bg * sum(math.exp(float(z[i] @ b) / TAU) for b in bg)
        loss = -sum(float(z[i] @ z[j]) / TAU - math.log(denom) for j in pos) / len(pos)
        total += float(weights[i]) * loss
        norm += float(weights[i])
    return total / norm


def ref_supcon(z, labels, weights, bg, w_bg, averaging: bool) -> float:  # noqa: ANN001
    total, norm = 0.0, 0.0
    for i in range(len(z)):
        others = [a for a in range(len(z)) if a != i]
        pos = [a for a in others if labels[a] == labels[i]]
        denom = 0.0
        for c in {int(labels[a]) for a in others}:
            members = [a for a in others if labels[a] == c]
            s = sum(math.exp(float(z[i] @ z[a]) / TAU) for a in members)
            denom += s / len(members) if averaging else s
        s_bg = sum(math.exp(float(z[i] @ b) / TAU) for b in bg)
        denom += w_bg * (s_bg / len(bg) if averaging else s_bg)
        loss = -sum(float(z[i] @ z[a]) / TAU - math.log(denom) for a in pos) / len(pos)
        total += float(weights[i]) * loss
        norm += float(weights[i])
    return total / norm


@pytest.mark.parametrize('w_bg', [0.5, 1.0, 4.0])
def test_info_nce_with_background_is_the_reference(w_bg: float) -> None:
    z, bg, inst, _, weights = _data()
    got = instance_info_nce(z, inst, weights, TAU, None, bg, w_bg)
    assert float(got) == pytest.approx(ref_info_nce(z, inst, weights, bg, w_bg), rel=1e-5)


@pytest.mark.parametrize('w_bg', [0.5, 1.0, 4.0])
@pytest.mark.parametrize('averaging', [False, True])
def test_supcon_with_background_is_the_reference(w_bg: float, averaging: bool) -> None:
    z, bg, _, labels, weights = _data()
    got = class_averaged_supcon(
        z, labels, weights, TAU, class_averaging=averaging, background=bg, background_weight=w_bg
    )
    want = ref_supcon(z, labels, weights, bg, w_bg, averaging)
    assert float(got) == pytest.approx(want, rel=1e-5)


def kw(b: torch.Tensor, w: float) -> dict:
    return {'memory': None, 'background': b, 'background_weight': w}


def test_background_off_is_the_old_loss_and_near_background_costs() -> None:
    z, bg, inst, labels, weights = _data()
    for none in (None, bg[:0]):
        assert torch.equal(
            instance_info_nce(z, inst, weights, TAU, None, none),
            instance_info_nce(z, inst, weights, TAU),
        )
    assert torch.equal(
        class_averaged_supcon(z, labels, weights, TAU, background=bg, background_weight=0.0),
        class_averaged_supcon(z, labels, weights, TAU),
    )
    # Background close to the objects costs more than background far from them, and more
    # with a larger weight; the gradient reaches the background vectors.
    near = F.normalize(z[:5] + 0.05 * torch.randn(5, 8), dim=1).requires_grad_()
    far = -z[:5]
    for loss in (instance_info_nce, class_averaged_supcon):
        args = (z, inst if loss is instance_info_nce else labels, weights, TAU)
        assert loss(*args, **kw(near, 1.0)) > loss(*args, **kw(far, 1.0))
        assert loss(*args, **kw(near, 4.0)) > loss(*args, **kw(near, 1.0))
        near.grad = None
        loss(*args, **kw(near, 1.0)).backward()
        assert near.grad is not None and near.grad.abs().sum() > 0
    assert -1 <= float(background_cosine(z, bg)) <= 1
    assert math.isnan(float(background_cosine(z, bg[:0])))


def test_background_boxes_hold_no_object() -> None:
    gen = torch.Generator().manual_seed(0)
    out = sample_background(GT, (100, 120), 64, max_iou=0.3, generator=gen)
    assert 32 <= len(out) <= 64 and out.shape[1] == 5
    assert (max_iou_with(out, GT) < 0.3).all()
    assert ((out[:, 0] >= 0) & (out[:, 0] < 120) & (out[:, 1] >= 0) & (out[:, 1] < 100)).all()
    # Near misses sit next to an object: their centre within 1.5 sizes (plus a margin).
    hard = sample_background(GT, (100, 120), 64, hard_fraction=1.0, generator=gen)
    size = torch.sqrt(GT[:, 2] * GT[:, 3])
    dist = torch.cdist(hard[:, :2], GT[:, :2]) / size[None, :]
    assert (dist.min(dim=1).values <= 1.5 + 1e-4).all()
    # Nothing to draw from or nothing asked for: no boxes.
    assert sample_background(GT[:0], (100, 120), 8).shape == (0, 5)
    assert sample_background(GT, (100, 120), 0).shape == (0, 5)
    assert max_iou_with(GT, GT[:0]).tolist() == [0.0] * 4
    assert torch.allclose(max_iou_with(GT[:2], GT[:2]), rotated_iou(GT[:2], GT[:2]))


def _samples(batch: int = 2, per_image: int = 6) -> list[DetDataSample]:
    g = torch.Generator().manual_seed(0)
    out = []
    for _ in range(batch):
        sample = DetDataSample(
            metainfo=dict(img_shape=(H, W), pad_shape=(H, W), scale_factor=(1, 1))
        )
        boxes = torch.cat(
            [
                torch.rand(per_image, 1, generator=g) * (W - 40) + 20,
                torch.rand(per_image, 1, generator=g) * (H - 40) + 20,
                torch.rand(per_image, 2, generator=g) * 16 + 6,
                torch.rand(per_image, 1, generator=g) * 3 - 1.5,
            ],
            dim=1,
        )
        labels = torch.randint(0, 4, (per_image,), generator=g)
        sample.gt_instances = InstanceData(bboxes=RotatedBoxes(boxes), labels=labels)
        out.append(sample)
    return out


def test_pretraining_with_background_trains_and_reports_it() -> None:
    register_all_modules()
    cfg: ConfigDict = frozen_config('soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml').model
    cfg.backbone.checkpoint = None
    cfg.backbone.pop('init_cfg', None)
    cfg.bbox_head.loss_bbox = dict(type='GDLoss', loss_type='gwd', loss_weight=5.0)
    cfg.type = 'RoIContrastDetector'
    cfg.embed_head = dict(
        sampling=dict(background=dict(ratio=1.0, min_per_image=4)),
        loss=dict(background_weight=1.0),
    )
    torch.manual_seed(0)
    model = MODELS.build(cfg).train()
    head = model.embed_head
    assert head.sampling['background']['max_iou'] == 0.3
    losses = model.loss(torch.randn(2, 3, H, W), _samples())
    assert {'cos_bg', 'num_bg'} <= set(losses) and float(losses['num_bg']) >= 8
    assert torch.isfinite(losses['cos_bg'])
    (losses['loss_supcon'] + losses['loss_ssl']).backward()
    assert model.bbox_head.cls_convs[0][0].conv.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match='background_weight'):
        cfg.embed_head = dict(loss=dict(background_weight=-1.0))
        MODELS.build(cfg)


def test_background_configs() -> None:
    sub, stem = 'soda_dinov3_roi_contrast', 'convnext-t-dinov3_rtmdet-p2-6e-soda'
    plain = real_config(f'{sub}/{stem}_pretrain.yaml')
    pre = real_config(f'{sub}/{stem}_pretrain-bg.yaml')
    joint = real_config(f'{sub}/{stem}_joint-frozen-bg.yaml')
    jz = real_config(f'{sub}/{stem}_joint-frozen.yaml')
    assert plain.model.embed_head.sampling.get('background') is None
    for cfg in (pre, joint):
        bg = cfg.model.embed_head.sampling.background
        assert bg.ratio == 1.0 and bg.max_iou == 0.3 and bg.hard_fraction == 0.5
        assert cfg.model.embed_head.loss.background_weight == 1.0
    # Apart from the background, PB is P and JZB is JZ started from PB.
    for a, b in ((pre, plain), (joint, jz)):
        a.model.embed_head.sampling.pop('background')
        a.model.embed_head.loss.pop('background_weight')
        assert a.model == b.model and a.custom_hooks == b.custom_hooks
    assert pre.get('load_from') is None
    assert joint.load_from.endswith(f'{stem}_pretrain-bg/epoch_6.pth')
