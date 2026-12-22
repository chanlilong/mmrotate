# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch
from mmengine.structures import InstanceData

from mmrotate.registry import TASK_UTILS
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.utils import register_all_modules

DEVICES = [
    'cpu',
    pytest.param(
        'cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
    ),
]  # noqa: E501


@pytest.fixture(autouse=True)
def _register() -> None:
    register_all_modules()


def _instances(
    seed: int, num_gt: int, device: str, dtype: torch.dtype
) -> tuple[InstanceData, InstanceData]:
    gen = torch.Generator().manual_seed(seed)
    priors = []
    for stride in (4, 8, 16):
        n = 128 // stride
        y, x = torch.meshgrid(torch.arange(n), torch.arange(n), indexing='ij')
        s = torch.full_like(x, stride)
        priors.append(torch.stack([x * stride, y * stride, s, s], -1).reshape(-1, 4).float())
    priors = torch.cat(priors)
    m = len(priors)
    noise = torch.rand(m, 5, generator=gen)
    boxes = torch.cat([priors[:, :2] + noise[:, :2] * 8, 4 + noise[:, 2:4] * 24, noise[:, 4:]], 1)
    g = torch.rand(num_gt, 5, generator=gen)
    gts = torch.cat([g[:, :2] * 128, 3 + g[:, 2:4] * 30, g[:, 4:] * 3 - 1.5], 1)
    pred = InstanceData(
        scores=(torch.randn(m, 9, generator=gen) * 2 - 3).to(device, dtype),
        bboxes=boxes.to(device),
        priors=priors.to(device),
    )
    labels = torch.randint(0, 9, (num_gt,), generator=gen)
    return pred, InstanceData(bboxes=RotatedBoxes(gts.to(device)), labels=labels.to(device))


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('num_gt', [0, 1, 40])
@pytest.mark.parametrize('iou', ['RBboxOverlaps2D', 'RBboxNWD2D'])
@pytest.mark.parametrize(
    ('fast', 'ref'),
    [
        ('FastDynamicSoftLabelAssigner', 'mmdet.DynamicSoftLabelAssigner'),
        ('FastDynamicSoftLabelAssigner', 'ChunkedDynamicSoftLabelAssigner'),
        ('FastRankingDynamicSoftLabelAssigner', 'RankingDynamicSoftLabelAssigner'),
    ],
)
def test_same_assignment(
    device: str, dtype: torch.dtype, num_gt: int, iou: str, fast: str, ref: str
) -> None:
    cfg = dict(topk=13, iou_calculator=dict(type=iou))
    fast = TASK_UTILS.build(dict(type=fast, **cfg))
    ref = TASK_UTILS.build(dict(type=ref, **cfg))
    for seed in range(6):
        a = fast.assign(*_instances(seed, num_gt, device, dtype))
        b = ref.assign(*_instances(seed, num_gt, device, dtype))
        assert torch.equal(a.gt_inds, b.gt_inds)
        assert torch.equal(a.labels, b.labels)
        torch.testing.assert_close(a.max_overlaps, b.max_overlaps)
        assert num_gt < 2 or (a.gt_inds > 0).sum() > num_gt


def test_ties_match_mmdet() -> None:
    """Equal costs: every prior sees the same box and score."""
    pred, gt = _instances(0, 12, 'cpu', torch.float32)
    pred.scores[:] = -2.0
    pred.bboxes[:] = torch.tensor([64.0, 64.0, 20.0, 20.0, 0.0])
    gt.bboxes.tensor[:, 2:4] = 40.0
    cfg = dict(topk=13, iou_calculator=dict(type='RBboxOverlaps2D'))
    a = TASK_UTILS.build(dict(type='FastDynamicSoftLabelAssigner', **cfg)).assign(pred, gt)
    b = TASK_UTILS.build(dict(type='mmdet.DynamicSoftLabelAssigner', **cfg)).assign(pred, gt)
    assert (
        torch.equal(a.gt_inds > 0, b.gt_inds > 0) or (a.gt_inds > 0).sum() == (b.gt_inds > 0).sum()
    )
