# Copyright (c) OpenMMLab. All rights reserved.
"""Rotated Dynamic DETR: pooling, initial state, assignment and training step."""

import math

import pytest
import torch
from mmdet.structures import DetDataSample
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.models.dense_heads.dynamic_detr import (
    DynamicDecoder,
    DynamicEncoder,
    MultiLevelRotatedRoIPool,
    QueryRankingDynamicSoftLabelAssigner,
    RotatedDynamicDETRHead,
)
from mmrotate.registry import MODELS
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import frozen_config
from mmrotate.utils import register_all_modules

CONFIG = 'dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-q1000-nwd-dsl-rka-mink3-6e-soda.yaml'
STRIDES = (4, 8, 16, 32, 64)
SIZE = 512
DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='needs CUDA'))]  # fmt: skip
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def _pyramid(channels: int = 32, batch: int = 2, size: int = SIZE) -> list[Tensor]:
    return [torch.rand(batch, channels, size // s, size // s) for s in STRIDES]


def _gts(boxes: list[list[float]], labels: list[int] | None = None) -> InstanceData:
    t = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 5)
    labels = [0] * len(t) if labels is None else labels
    return InstanceData(bboxes=RotatedBoxes(t), labels=torch.tensor(labels, dtype=torch.long))


def _assigner(**kwargs: object) -> QueryRankingDynamicSoftLabelAssigner:
    register_all_modules()
    cfg = dict(
        topk=5,
        min_dynamic_k=3,
        rka_topk=3,
        rka_calculator=dict(type='RBboxNWD2D', constant=16.6),
        iou_calculator=dict(type='RBboxOverlaps2D'),
    )
    return QueryRankingDynamicSoftLabelAssigner(**{**cfg, **kwargs})


def _assign(assigner: object, boxes: Tensor, gts: InstanceData, num_classes: int = 3) -> object:
    pred = InstanceData(bboxes=boxes, scores=torch.zeros(len(boxes), num_classes), priors=boxes)
    return assigner.assign(pred, gts)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('angle', [0.0, 0.5, -1.2])
@pytest.mark.parametrize('side', [24, 130, 250, 400])  # levels 0, 1, 2 and 2
def test_pooled_bins_lie_on_the_box(device: str, side: int, angle: float) -> None:
    """Maps that store their own x, y must give back the position of every bin."""
    features = []
    for stride in STRIDES:
        pos = (torch.arange(1024 // stride) + 0.5) * stride
        y, x = torch.meshgrid(pos, pos, indexing='ij')
        features.append(torch.stack([x, y])[None].to(device))
    cx, cy, w, h = 520.0, 500.0, float(side), side / 2
    box = torch.tensor([[[cx, cy, w, h, angle]]], device=device)
    bins = MultiLevelRotatedRoIPool(STRIDES)(features, box)[0].cpu()
    steps = (torch.arange(7) + 0.5) / 7 - 0.5
    v, u = torch.meshgrid(steps * h, steps * w, indexing='ij')
    x = cx + u * math.cos(angle) - v * math.sin(angle)
    y = cy + u * math.sin(angle) + v * math.cos(angle)
    assert torch.allclose(bins, torch.stack([x, y], -1).flatten(0, 1), atol=0.05)


@needs_cuda
def test_pool_backends_agree_and_keep_box_order() -> None:
    features = [f.cuda() for f in _pyramid()]
    boxes = torch.rand(2, 50, 5, device='cuda') * torch.tensor([SIZE, SIZE, 1, 1, 3.0]).cuda()
    boxes[..., 2:4] = torch.exp(torch.rand(2, 50, 2, device='cuda') * 4.5 + 1.5)
    pool = MultiLevelRotatedRoIPool(STRIDES, backend='triton')
    assert pool.levels(boxes).unique().numel() >= 3  # several levels, so boxes are reordered
    triton = pool(features, boxes)
    mmcv = MultiLevelRotatedRoIPool(STRIDES, backend='mmcv')(features, boxes)
    assert triton.shape == (100, 49, 32)
    assert torch.allclose(triton, mmcv, atol=1e-3)


def test_initial_state() -> None:
    encoder = DynamicEncoder(32, num_layers=2)
    encoder.init_weights()
    for layer in encoder.layers:
        assert not layer.offset.weight.any() and not layer.offset.bias.any()
    features = _pyramid()
    assert [f.shape for f in encoder(features)] == [f.shape for f in features]

    decoder = DynamicDecoder(32, 3, num_queries=10, strides=STRIDES, num_stages=2)
    sizes = torch.tensor([[SIZE, SIZE], [400, SIZE]]).float()
    logits, boxes = decoder(features, sizes)
    assert len(logits) == len(boxes) == 2
    assert logits[0].shape == (2, 10, 3)
    for stage in boxes:  # zero deltas: every box is still its full image
        assert torch.allclose(stage[0], torch.tensor([256.0, 256, 512, 512, 0]).expand(10, 5))
        assert torch.allclose(stage[1], torch.tensor([256.0, 200, 512, 400, 0]).expand(10, 5))


def test_next_input_limits_boxes_without_gradient() -> None:
    boxes = torch.tensor([[[-50.0, 900, 1e-3, 1e5, 0.3]]], requires_grad=True)
    out = DynamicDecoder.next_input(boxes, torch.tensor([[512.0, 640.0]]))
    assert not out.requires_grad
    assert out[0, 0, :3].tolist() == [0.0, 512.0, 1.0]
    assert out[0, 0, 3].item() == pytest.approx(math.sqrt(2) * 640)


def test_assigner_gives_min_k_queries() -> None:
    gts = _gts([[100, 100, 20, 10, 0.2], [400, 400, 12, 8, -0.4]], [1, 2])
    jitter = torch.tensor([[0.0, 0], [3, 1], [-2, 2], [60, 60], [-70, 40]])
    boxes = torch.cat([gts.bboxes.tensor[i].repeat(5, 1) for i in range(2)])
    boxes[:, :2] += jitter.repeat(2, 1)
    result = _assign(_assigner(), boxes, gts)
    assert result.gt_inds.tolist() == [1, 1, 1, 0, 0, 2, 2, 2, 0, 0]
    assert result.labels[:3].tolist() == [1, 1, 1]
    assert result.max_overlaps[0] == pytest.approx(1.0, abs=1e-3)


def test_assigner_caps_k_when_crowded() -> None:
    torch.manual_seed(0)
    boxes = torch.cat([torch.rand(40, 2) * 500, torch.full((40, 2), 16.0), torch.zeros(40, 1)], 1)
    gts = _gts(boxes[:20].tolist())  # share: 40 // 20 = 2 < min_dynamic_k
    counts = torch.bincount(_assign(_assigner(), boxes, gts).gt_inds, minlength=21)[1:]
    assert counts.min() >= 1 and counts.max() <= 2


def test_assigner_rescues_starved_objects() -> None:
    """Two objects at one spot compete for the same queries; the loser gets a free one."""
    gts = _gts([[100, 100, 20, 10, 0], [101, 100, 20, 10, 0]])
    near = torch.tensor([[100.0, 100, 20, 10, 0]]).repeat(3, 1)
    far = torch.tensor([[300.0, 300, 20, 10, 0], [160, 100, 20, 10, 0], [480, 20, 20, 10, 0]])
    result = _assign(_assigner(), torch.cat([near, far]), gts)
    assert set(result.gt_inds[:3].tolist()) == {1}
    assert result.gt_inds[3:].tolist() == [0, 2, 0]  # the nearest free query


@pytest.mark.parametrize('num_gts', [0, 12])
def test_assigner_extreme_counts(num_gts: int) -> None:
    torch.manual_seed(0)
    boxes = torch.cat([torch.rand(8, 2) * 500, torch.full((8, 2), 16.0), torch.zeros(8, 1)], 1)
    gts = _gts((torch.rand(num_gts, 5) * torch.tensor([500, 500, 20, 20, 1]) + 1).tolist())
    result = _assign(_assigner(), boxes, gts)
    assert (result.gt_inds > 0).sum() == min(num_gts, 8)


def _tiny_head(**kwargs: object) -> RotatedDynamicDETRHead:
    register_all_modules()
    cfg = frozen_config(CONFIG).model
    head = dict(cfg.bbox_head, num_queries=30, channels=32, strides=STRIDES)
    head['train_cfg'] = cfg.train_cfg
    head['decoder'] = dict(num_stages=3, num_heads=4, feedforward_channels=64, dropout=0.0)
    head['test_cfg'] = cfg.test_cfg
    return MODELS.build({**head, **kwargs})


def _samples(boxes: list[list[list[float]]]) -> list[DetDataSample]:
    samples = []
    for image in boxes:
        sample = DetDataSample(
            metainfo=dict(img_shape=(SIZE, SIZE), scale_factor=(1, 1), batch_input_shape=(512, 512))
        )
        sample.gt_instances = _gts(image)
        samples.append(sample)
    return samples


GTS = [[[100.0, 120, 30, 12, 0.4], [300, 310, 14, 9, -1.0]], []]


@pytest.mark.parametrize('device', DEVICES)
def test_training_step_reaches_every_parameter(device: str) -> None:
    torch.manual_seed(0)
    encoder = DynamicEncoder(32, num_layers=2, with_cp=True).to(device).train()
    head = _tiny_head().to(device).train()
    params = [*encoder.named_parameters(), *head.named_parameters()]
    optimizer = torch.optim.AdamW([p for _, p in params], lr=1e-3)
    features = [f.to(device) for f in _pyramid()]
    samples = [s.to(device) for s in _samples(GTS)]
    for _ in range(3):  # zero-initialised layers block some gradients at first
        losses = head.loss(encoder(features), samples)
        optimizer.zero_grad()
        sum(v for k, v in losses.items() if 'loss' in k).backward()
        optimizer.step()
    assert {'loss_cls', 'd0.loss_cls', 'd1.loss_iou', 'loss_bbox', 'pos_iou'} <= set(losses)
    for name, p in params:
        assert p.grad is not None, name
        assert p.grad.isfinite().all(), name
        assert p.grad.any(), name


def test_batch_without_objects() -> None:
    losses = _tiny_head().loss(_pyramid(), _samples([[], []]))
    assert all(v.isfinite() for v in losses.values())
    assert losses['loss_iou'] == 0


def test_train_and_eval_agree() -> None:
    encoder, head = DynamicEncoder(32, num_layers=2), _tiny_head()
    features = _pyramid()
    with torch.no_grad():
        train = head.train()(encoder.train()(features))
        single = head.eval()(encoder.eval()([f[:1] for f in features]))
    for a, b in zip(train, single, strict=True):
        assert torch.allclose(a[-1][:1], b[-1], atol=1e-3)


@pytest.mark.parametrize('nms', [True, False])
def test_predict_removes_duplicates_only_with_nms(nms: bool) -> None:
    head = _tiny_head()
    cfg = head.test_cfg.copy()
    cfg.nms = cfg.nms if nms else None
    boxes = torch.tensor([[[50.0, 50, 20, 10, 0.1], [50, 50, 20, 10, 0.1], [200, 200, 9, 9, 0]]])
    logits = torch.full((1, 3, 9), -10.0)
    logits[0, :, 4] = torch.tensor([2.0, 1.0, 0.0])
    meta = [dict(img_shape=(SIZE, SIZE), scale_factor=(1, 1))]
    det = head.predict_by_feat(logits, boxes, meta, cfg=cfg)[0]
    assert len(det) == (2 if nms else 3)
    assert det.labels.unique().tolist() == [4]
    assert det.scores.tolist() == sorted(det.scores.tolist(), reverse=True)


@needs_cuda
@pytest.mark.skipif(
    torch.cuda.is_available() and not torch.cuda.is_bf16_supported(including_emulation=False),
    reason='needs a GPU with bf16 convolutions',
)
def test_config_trains_and_predicts() -> None:
    register_all_modules()
    cfg = frozen_config(CONFIG).model
    cfg.backbone.checkpoint = None
    cfg.backbone.conv_inplane = 16
    cfg.neck[1].num_layers = 1
    cfg.bbox_head.num_queries = 50
    model = MODELS.build(cfg)
    model.init_weights()
    model.cuda().train()
    data = dict(inputs=[torch.randint(0, 255, (3, SIZE, SIZE), dtype=torch.uint8)] * 2,
                data_samples=_samples(GTS))  # fmt: skip
    data = model.data_preprocessor(data, True)
    with torch.autocast('cuda', torch.bfloat16):
        losses = model.loss(data['inputs'], data['data_samples'])
    sum(v for k, v in losses.items() if 'loss' in k).backward()
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        out = model.predict(data['inputs'], data['data_samples'])
    assert len(out) == 2 and out[0].pred_instances.bboxes.shape[-1] == 5
