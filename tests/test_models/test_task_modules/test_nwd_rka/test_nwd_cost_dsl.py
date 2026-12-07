# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch
from mmengine.structures import InstanceData

from mmrotate.models.task_modules.nwd_rka import NWDCostDynamicSoftLabelAssigner
from mmrotate.registry import TASK_UTILS
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.utils import register_all_modules

register_all_modules()

RIOU = dict(type='RBboxOverlaps2D')
NWD = dict(type='RBboxNWD2D', constant=12.7)


def point_priors(stride: float, num: int) -> torch.Tensor:
    xs = torch.arange(num, dtype=torch.float32) * stride
    yy, xx = torch.meshgrid(xs, xs, indexing='ij')
    n = xx.numel()
    return torch.stack(
        [xx.flatten(), yy.flatten(), torch.full((n,), stride), torch.full((n,), stride)], 1
    )


def scene(seed: int = 0) -> tuple[InstanceData, InstanceData]:
    """Point priors, jittered predictions and a few small rotated GTs."""
    g = torch.Generator().manual_seed(seed)
    priors = point_priors(4.0, 24)
    n = len(priors)
    wh = 4 + 10 * torch.rand(n, 2, generator=g)
    xy = priors[:, :2] + torch.randn(n, 2, generator=g)
    bboxes = torch.cat([xy, wh, 0.2 * torch.randn(n, 1, generator=g)], 1)
    scores = torch.randn(n, 3, generator=g)
    gts = InstanceData(
        bboxes=RotatedBoxes(
            torch.tensor(
                [
                    [20.3, 22.1, 6.0, 4.0, 0.1],
                    [50.2, 40.7, 14.0, 5.0, 0.6],
                    [70.9, 75.4, 3.0, 2.5, 0.0],
                    [33.0, 66.0, 20.0, 9.0, -0.4],
                ]
            )
        ),
        labels=torch.tensor([0, 1, 2, 1]),
    )
    return InstanceData(priors=priors, bboxes=bboxes, scores=scores), gts


def test_registered_and_built_from_config() -> None:
    assigner = TASK_UTILS.build(
        dict(type='NWDCostDynamicSoftLabelAssigner', iou_calculator=NWD, rka_topk=3)
    )
    assert isinstance(assigner, NWDCostDynamicSoftLabelAssigner)
    assert type(assigner.quality_calculator).__name__ == 'RBboxOverlaps2D'


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_iou_cost_without_rka_equals_dsl(seed: int) -> None:
    """With IoU for the cost and no RKA candidates it is plain DSL."""
    pred, gts = scene(seed)
    ref = TASK_UTILS.build(
        dict(type='ChunkedDynamicSoftLabelAssigner', iou_calculator=RIOU)
    ).assign(pred, gts)
    res = NWDCostDynamicSoftLabelAssigner(rka_topk=0, iou_calculator=RIOU).assign(pred, gts)
    assert torch.equal(res.gt_inds, ref.gt_inds)
    pos = ref.gt_inds > 0
    torch.testing.assert_close(res.max_overlaps[pos], ref.max_overlaps[pos])


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_nwd_matching_with_iou_targets(seed: int) -> None:
    """Positives are chosen by NWD (as RankingDSL with NWD), targets are the IoU."""
    pred, gts = scene(seed)
    kwargs = dict(rka_topk=3, rka_calculator=NWD, iou_calculator=NWD)
    by_nwd = TASK_UTILS.build(dict(type='RankingDynamicSoftLabelAssigner', **kwargs)).assign(
        pred, gts
    )
    res = NWDCostDynamicSoftLabelAssigner(quality_calculator=RIOU, **kwargs).assign(pred, gts)
    assert torch.equal(res.gt_inds, by_nwd.gt_inds)
    pos = res.gt_inds > 0
    assert pos.any()
    expected = TASK_UTILS.build(RIOU)(
        pred.bboxes[pos], gts.bboxes.tensor[res.gt_inds[pos] - 1], is_aligned=True
    )
    torch.testing.assert_close(res.max_overlaps[pos], expected)
    assert (res.labels[pos] == gts.labels[res.gt_inds[pos] - 1]).all()


def test_tiny_gt_between_priors_gets_a_positive() -> None:
    priors = point_priors(16.0, 8)
    n = len(priors)
    pred = InstanceData(
        priors=priors,
        bboxes=torch.cat([priors[:, :2], torch.full((n, 2), 6.0), torch.zeros(n, 1)], 1),
        scores=torch.zeros(n, 3),
    )
    gts = InstanceData(
        bboxes=RotatedBoxes(torch.tensor([[40.0, 40.0, 4.0, 4.0, 0.3]])),
        labels=torch.tensor([0]),
    )
    res = NWDCostDynamicSoftLabelAssigner(
        rka_topk=4, rka_prior_scale=1.0, rka_calculator=NWD, iou_calculator=NWD
    ).assign(pred, gts)
    assert (res.gt_inds > 0).sum() >= 1


def test_no_gt() -> None:
    pred, gts = scene()
    empty = InstanceData(bboxes=RotatedBoxes(torch.zeros(0, 5)), labels=torch.zeros(0).long())
    res = NWDCostDynamicSoftLabelAssigner(iou_calculator=NWD).assign(pred, empty)
    assert (res.gt_inds == 0).all()
