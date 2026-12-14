# Copyright (c) OpenMMLab. All rights reserved.
"""RoIContrastDetector and RoIEmbedHead on the SODA-A ConvNeXt-T model and on plain RTMDet.

CPU with a GWD box loss (mmcv's RotatedIoULoss is CUDA-only) and CUDA with the config's
own loss. Backbones are randomly initialised.
"""

import copy

import pytest
import torch
from mmdet.structures import DetDataSample
from mmengine.config import ConfigDict
from mmengine.runner.checkpoint import load_state_dict
from mmengine.structures import InstanceData

from mmrotate.registry import MODELS
from mmrotate.roi_contrast import RoIContrastDetector, pyramid_of, tap_levels
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import frozen_config
from mmrotate.utils import register_all_modules

SODA = 'soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml'
TINY = 'rotated_rtmdet/rotated_rtmdet_tiny-3x-dota.py'
CPU_BOX_LOSS = dict(type='GDLoss', loss_type='gwd', loss_weight=5.0)
DEVICES = [
    'cpu',
    pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA')),
]
H, W = 128, 160


def _cfg(rel: str = SODA, device: str = 'cpu', plain: bool = False, **model: object) -> ConfigDict:
    register_all_modules()
    cfg = frozen_config(rel).model
    if 'checkpoint' in cfg.backbone:
        cfg.backbone.checkpoint = None  # random init, no weights needed
    cfg.backbone.pop('init_cfg', None)
    if device == 'cpu':
        cfg.bbox_head.loss_bbox = CPU_BOX_LOSS
    if not plain:
        cfg.type = 'RoIContrastDetector'
        cfg.update(model)
    return cfg


def _model(rel: str = SODA, device: str = 'cpu', **model: object) -> torch.nn.Module:
    return MODELS.build(_cfg(rel, device, **model)).to(device).train()


def _samples(device: str = 'cpu', batch: int = 2, per_image: int = 10) -> list[DetDataSample]:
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
        sample.gt_instances = InstanceData(bboxes=RotatedBoxes(boxes), labels=labels).to(device)
        out.append(sample)
    return out


def _empty(device: str = 'cpu') -> DetDataSample:
    sample = DetDataSample(metainfo=dict(img_shape=(H, W), pad_shape=(H, W), scale_factor=(1, 1)))
    sample.gt_instances = InstanceData(
        bboxes=RotatedBoxes(torch.zeros((0, 5))), labels=torch.zeros(0).long()
    ).to(device)
    return sample


def _total(losses: dict, key: str | None = None) -> torch.Tensor:
    """Sum of the loss entries (mmdet heads give a list per pyramid level)."""
    values = [v for k, v in losses.items() if (k == key if key else 'loss' in k)]
    return sum(sum(v) if isinstance(v, list) else v for v in values)


CONTRAST_KEYS = {'loss_supcon', 'loss_ssl', 'gem_p', 'embed_rank', 'cos_same', 'cos_other'}


@pytest.mark.parametrize('device', DEVICES)
def test_pretraining_loss_trains_the_class_branch_only(device: str) -> None:
    torch.manual_seed(0)
    model = _model(device=device)
    assert isinstance(model, RoIContrastDetector) and model.det_loss_weight == 0
    losses = model.loss(torch.randn(2, 3, H, W, device=device), _samples(device))
    assert CONTRAST_KEYS | {'num_rois'} == set(losses)
    assert all(torch.isfinite(losses[k]) for k in ('loss_supcon', 'loss_ssl', 'embed_rank'))
    (losses['loss_supcon'] + losses['loss_ssl']).backward()
    head = model.bbox_head
    for trained in (
        model.embed_head.proj[0].weight,
        model.embed_head.projector[0].weight,
        model.embed_head.pool.p,
        head.cls_convs[0][0].conv.weight,
        next(model.neck.parameters()),
    ):
        assert trained.grad is not None and trained.grad.abs().sum() > 0
    # No detection loss: the box branch and the predictors are left alone.
    for untouched in (head.reg_convs[0][0].conv.weight, head.rtm_cls[0].weight):
        assert untouched.grad is None
    assert all(p.grad is None for p in model.backbone.parameters())  # frozen


@pytest.mark.parametrize('device', DEVICES)
def test_joint_loss_adds_the_detector_losses(device: str) -> None:
    torch.manual_seed(0)
    model = _model(device=device, det_loss_weight=1.0)
    x, samples = torch.randn(2, 3, H, W, device=device), _samples(device)
    losses = model.loss(x, samples)
    assert CONTRAST_KEYS | {'loss_cls', 'loss_bbox'} <= set(losses)
    _total(losses).backward()
    assert model.bbox_head.reg_convs[0][0].conv.weight.grad.abs().sum() > 0
    # The detector's losses are the wrapped detector's, times the weight.
    half = _model(device=device, det_loss_weight=0.5)
    half.load_state_dict(model.state_dict())
    plain = MODELS.build(_cfg(device=device, plain=True)).to(device).train()
    load_state_dict(plain, model.state_dict())
    torch.manual_seed(1)
    want = plain.loss(x, samples)
    torch.manual_seed(1)
    got = half.loss(x, samples)
    assert float(_total(got, 'loss_cls')) == pytest.approx(
        0.5 * float(_total(want, 'loss_cls')), rel=1e-4
    )


def test_checkpoints_swap_with_the_plain_detector() -> None:
    model = _model()
    plain = MODELS.build(_cfg(plain=True))
    assert type(plain).__name__ == 'RTMDet'
    extra = set(model.state_dict()) - set(plain.state_dict())
    assert extra and all(k.startswith('embed_head.') for k in extra)
    assert not set(plain.state_dict()) - set(model.state_dict())
    # The memory is no module: it is in no checkpoint and an EMA copy starts empty.
    model.embed_head.memory.write(torch.randn(4, 128), torch.arange(4))
    assert len(copy.deepcopy(model).embed_head.memory) == 0
    # Inference is the wrapped detector's.
    model.eval()
    plain.eval()
    load_state_dict(plain, model.state_dict())
    x = torch.randn(1, 3, H, W)
    with torch.no_grad():
        for a, b in zip(model._forward(x), plain._forward(x), strict=True):
            for u, v in zip(a, b, strict=True):
                assert torch.allclose(u, v, atol=1e-5)


def test_held_out_classes_only_take_part_in_the_ssl_term() -> None:
    torch.manual_seed(0)
    every = list(range(4))
    model = _model(embed_head=dict(loss=dict(ignore_classes=every)))
    losses = model.loss(torch.randn(2, 3, H, W), _samples())
    assert float(losses['loss_supcon']) == 0.0 and float(losses['loss_ssl']) > 0
    assert torch.isnan(losses['cos_same'])
    (losses['loss_supcon'] + losses['loss_ssl']).backward()
    ssl_only = _model(embed_head=dict(loss=dict(lambda_sup=0.0)))
    assert float(ssl_only.loss(torch.randn(2, 3, H, W), _samples())['loss_supcon']) == 0.0
    with pytest.raises(ValueError, match='lambda_sup'):
        _model(embed_head=dict(loss=dict(lambda_sup=1.5)))


def test_batches_without_boxes_give_zero_losses() -> None:
    model = _model()
    losses = model.loss(torch.randn(2, 3, H, W), [_empty(), _empty()])
    assert set(losses) == {'loss_supcon', 'loss_ssl'}
    assert float(losses['loss_supcon']) == 0.0 and float(losses['loss_ssl']) == 0.0
    (losses['loss_supcon'] + losses['loss_ssl']).backward()
    # One image with boxes is enough.
    mixed = model.loss(torch.randn(2, 3, H, W), [_empty(), _samples(batch=1)[0]])
    assert float(mixed['loss_ssl']) > 0


def test_memory_joins_after_its_warm_up() -> None:
    torch.manual_seed(0)
    model = _model(embed_head=dict(memory=dict(size=64, start_iter=2)))
    x, samples = torch.randn(2, 3, H, W), _samples()
    for expected in (0, 0, 64):
        got, _ = model.embed_head.memory.read()
        assert (0 if got is None else len(got)) == expected
        model.loss(x, samples)
    model.eval()
    before = len(model.embed_head.memory)
    iters = model.embed_head.memory.iters
    model.loss(x, samples)  # not training: the memory is neither read nor written
    assert len(model.embed_head.memory) == before and model.embed_head.memory.iters == iters


def test_dense_embedding_and_what_a_service_is_told() -> None:
    model = _model().eval()
    head = model.embed_head
    assert head.strides == (4, 8, 16, 32) and head.pool_strides == (4, 8, 16)
    assert head.base_stride == 4 and head.serve_stride == 4
    x = torch.randn(1, 3, 96, 128)
    with torch.no_grad():
        (dense,) = model.embed_maps(x)
    assert dense.shape == (1, 128, 24, 32) and dense.min() >= 0  # stride 4, after the ReLU
    info = head.describe()
    assert info['trained_out_strides'] == [4, 8, 16] and info['default_out_stride'] == 4
    assert info['box_pooling'] == {'type': 'gem', 'p': 3.0, 'roi_size': 7, 'sampling_ratio': 2}
    rois = torch.tensor([[0, 50.0, 40, 20, 10, 0.3], [0, 90.0, 70, 12, 8, -0.4]])
    for stride in (4, 8, 16):
        vectors = head.embed_boxes(dense, rois, stride)
        assert vectors.shape == (2, 128)
        assert torch.allclose(vectors.norm(dim=1), torch.ones(2), atol=1e-5)
    with pytest.raises(ValueError, match='multiple of base_stride'):
        head.embed_boxes(dense, rois, 6)


def test_tap_is_the_api_feature_capture() -> None:
    """The class-tower maps the head trains on are the API's ``head_cls`` source."""
    api = pytest.importorskip('api.features')
    model = _model().eval()
    x = torch.randn(1, 3, 96, 96)
    with torch.no_grad():
        feats = model.extract_feat(x)
        ours = tap_levels(model, feats, 'head_cls')
        theirs = api.FeatureExtractor(model).capture(x, [('head_cls', None), ('neck', None)])
        for a, b in zip(ours, theirs['head_cls'], strict=True):
            assert torch.allclose(a, b, atol=1e-6)
        for a, b in zip(tap_levels(model, feats, 'neck'), theirs['neck'], strict=True):
            assert torch.allclose(a, b, atol=1e-6)
    with pytest.raises(ValueError, match='source'):
        tap_levels(model, feats, 'backbone')


def test_wraps_a_plain_rtmdet() -> None:
    """Stock rotated RTMDet-tiny: three levels from stride 8, CSPNeXt backbone."""
    torch.manual_seed(0)
    model = _model(TINY, embed_head=dict(out_channels=32, projector=dict(hidden=64, out=16)))
    head = model.embed_head
    channels, strides = pyramid_of(model, 'head_cls')
    assert strides == [8, 16, 32] and channels == [model.bbox_head.feat_channels] * 3
    assert head.pool_strides == (8, 16, 32) and head.base_stride == 8
    losses = model.loss(torch.randn(2, 3, H, W), _samples())
    assert torch.isfinite(losses['loss_ssl']) and float(losses['num_rois']) > 4
    _total(losses).backward()
    assert model.bbox_head.cls_convs[0][0].conv.weight.grad.abs().sum() > 0
    # Another source, fewer levels, a coarser grid: all read off the config.
    neck = _model(TINY, embed_head=dict(source='neck', levels=[0, 1], pool_strides=[16, 32]))
    assert neck.embed_head.proj[0].in_channels == 2 * model.neck.out_channels
    assert neck.embed_head.base_stride == 16
    with torch.no_grad():
        assert neck.eval().embed_maps(torch.randn(1, 3, 64, 64))[0].shape == (1, 128, 4, 4)
    with pytest.raises(ValueError, match='no multiple of base_stride'):
        _model(TINY, embed_head=dict(pool_strides=[8, 12]))


def test_tap_reads_shared_and_per_level_towers() -> None:
    """One tower for every level (RetinaNet-style heads) or one per level (SepBN heads)."""
    from torch import nn

    class Detector(nn.Module):
        def __init__(self, towers: nn.ModuleList | None) -> None:
            super().__init__()
            self.bbox_head = nn.Module()
            if towers is not None:
                self.bbox_head.cls_convs = towers

    feats = [torch.randn(1, 4, 8, 8), torch.randn(1, 4, 4, 4)]
    shared = nn.ModuleList([nn.Conv2d(4, 4, 1), nn.ReLU()])
    out = tap_levels(Detector(shared), feats, 'head_cls')
    assert all(torch.equal(o, shared[1](shared[0](f))) for o, f in zip(out, feats, strict=True))
    per_level = nn.ModuleList([nn.ModuleList([nn.Conv2d(4, 4, 1)]) for _ in feats])
    out = tap_levels(Detector(per_level), feats, 'head_cls')
    assert all(
        torch.equal(o, per_level[i][0](f)) for i, (o, f) in enumerate(zip(out, feats, strict=True))
    )
    with pytest.raises(ValueError, match='towers for 1 pyramid levels'):
        tap_levels(Detector(per_level), feats[:1], 'head_cls')
    with pytest.raises(ValueError, match='use source "neck"'):
        tap_levels(Detector(None), feats, 'head_cls')
