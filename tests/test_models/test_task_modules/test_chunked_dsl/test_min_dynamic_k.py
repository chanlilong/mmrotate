# Copyright (c) OpenMMLab. All rights reserved.
"""``min_dynamic_k``: a floor on DSL's dynamic k (default 1 = mmdet's assignment)."""

from __future__ import annotations

import pytest
import torch
from mmdet.models.task_modules.prior_generators import MlvlPointGenerator
from mmengine.structures import InstanceData

from mmrotate.models.task_modules.chunked_dsl import ChunkedDynamicSoftLabelAssigner
from mmrotate.models.task_modules.nwd_rka import RankingDynamicSoftLabelAssigner
from mmrotate.registry import TASK_UTILS
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import real_config
from mmrotate.utils import register_all_modules

register_all_modules()

RKA_KW = dict(
    topk=13,
    rka_topk=3,
    rka_prior_scale=4.0,
    rka_calculator=dict(type='RBboxNWD2D', constant=12.7),
    iou_calculator=dict(type='RBboxOverlaps2D'),
)


def scene(gt_boxes: list[list[float]], seed: int = 0) -> tuple[InstanceData, InstanceData]:
    """Point priors of a 128 px image; every prior predicts a jittered copy of its nearest GT."""
    g = torch.Generator().manual_seed(seed)
    gen = MlvlPointGenerator([4, 8, 16, 32], offset=0)
    priors = torch.cat(
        gen.grid_priors(
            [(128 // s, 128 // s) for s in (4, 8, 16, 32)], device='cpu', with_stride=True
        )
    )
    gts = torch.tensor(gt_boxes)
    near = torch.cdist(priors[:, :2], gts[:, :2]).argmin(1)
    pred = gts[near].clone()
    pred[:, :2] += torch.randn(len(priors), 2, generator=g) * 2.0
    pred[:, 2:4] *= torch.exp(torch.randn(len(priors), 2, generator=g) * 0.2)
    scores = torch.randn(len(priors), 2, generator=g)
    pred_instances = InstanceData(priors=priors, bboxes=RotatedBoxes(pred), scores=scores)
    gt_instances = InstanceData(
        bboxes=RotatedBoxes(gts), labels=torch.zeros(len(gts), dtype=torch.long)
    )
    return pred_instances, gt_instances


def positives_per_gt(assigner: ChunkedDynamicSoftLabelAssigner, num_gt: int, **kw: object) -> list:
    pred, gts = scene(**kw)
    inds = assigner.assign(pred, gts).gt_inds
    return [int((inds == g + 1).sum()) for g in range(num_gt)]


def test_default_is_one_and_validation() -> None:
    iou = dict(iou_calculator=dict(type='RBboxOverlaps2D'))
    assert ChunkedDynamicSoftLabelAssigner(topk=13, **iou).min_dynamic_k == 1
    with pytest.raises(ValueError):
        ChunkedDynamicSoftLabelAssigner(topk=13, min_dynamic_k=0, **iou)
    cfg = dict(type='RankingDynamicSoftLabelAssigner', min_dynamic_k=3, **RKA_KW)
    built = TASK_UTILS.build(cfg)
    assert built.min_dynamic_k == 3


def test_floor_lifts_a_tiny_object_and_spares_a_large_one() -> None:
    """A 5 px object gets 1 positive by DSL and 3 with the floor; a 40 px one keeps its k."""
    boxes = [[30.0, 30.0, 5.0, 5.0, 0.3], [90.0, 90.0, 40.0, 40.0, 0.0]]
    base = RankingDynamicSoftLabelAssigner(**RKA_KW)
    floor = RankingDynamicSoftLabelAssigner(min_dynamic_k=3, **RKA_KW)
    k_base = positives_per_gt(base, 2, gt_boxes=boxes)
    k_floor = positives_per_gt(floor, 2, gt_boxes=boxes)
    assert k_base[0] < 3 and k_floor[0] == 3
    assert k_base[1] > 3 and k_floor[1] == k_base[1]


def test_floor_one_is_the_default_assignment() -> None:
    boxes = [[20.0 + 11 * i, 30.0 + 7 * (i % 3), 4.0 + i, 6.0, 0.1 * i] for i in range(8)]
    pred, gts = scene(boxes, seed=1)
    a = RankingDynamicSoftLabelAssigner(**RKA_KW).assign(pred, gts)
    b = RankingDynamicSoftLabelAssigner(min_dynamic_k=1, **RKA_KW).assign(pred, gts)
    assert torch.equal(a.gt_inds, b.gt_inds)
    c = RankingDynamicSoftLabelAssigner(min_dynamic_k=3, **RKA_KW).assign(pred, gts)
    assert int((c.gt_inds > 0).sum()) >= int((a.gt_inds > 0).sum())


def test_floor_above_the_candidate_count() -> None:
    """A floor larger than the number of candidates takes them all, without an error."""
    pred, gts = scene([[30.0, 30.0, 3.0, 3.0, 0.0]])
    small = RankingDynamicSoftLabelAssigner(min_dynamic_k=10_000, **RKA_KW)
    assert int((small.assign(pred, gts).gt_inds == 1).sum()) >= 3


def test_m1_config_is_a2_with_the_floor() -> None:
    p = 'aitod_nwd/convnext-t-dinov3_rtmdet-p2-nwd-dsl-rka'
    a2 = real_config(f'{p}-12e-aitod.yaml').model.train_cfg.assigner.to_dict()
    m1 = real_config(f'{p}-mink3-12e-aitod.yaml').model.train_cfg.assigner.to_dict()
    assert m1.pop('min_dynamic_k') == 3
    assert m1 == a2
    assert isinstance(TASK_UTILS.build(dict(m1, min_dynamic_k=3)), RankingDynamicSoftLabelAssigner)
