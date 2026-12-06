# Copyright (c) OpenMMLab. All rights reserved.
"""Tests of the helpers behind demo/label_assigners/label_assigners_explained.ipynb."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import torch

TOYS = Path(__file__).parents[2] / 'demo' / 'label_assigners' / 'assigner_toys.py'


@pytest.fixture(scope='module')
def toys() -> ModuleType:
    spec = importlib.util.spec_from_file_location('assigner_toys', TOYS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.setup()
    return module


@pytest.fixture(scope='module')
def scene(toys: ModuleType) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    priors = toys.point_priors(64, 64)
    gts, labels = toys.make_scene([(22, 10, 3, 3), (44, 13, 6, 6), (16, 40, 12, 12)], [0, 1, 0])
    return priors, gts, labels


def test_priors_and_levels(toys: ModuleType) -> None:
    priors = toys.point_priors(64, 32)
    assert priors.shape == (16 * 8 + 8 * 4 + 4 * 2 + 2 * 1, 4)
    assert toys.prior_level(priors).bincount().tolist() == [128, 32, 8, 2]
    anchors, centres = toys.anchors_xyxy(64, 64, strides=(4,), scale=8, ratios=(1.0,))
    assert anchors.shape == (256, 4) and centres.shape == (256, 2)
    assert torch.allclose(anchors[:, 2] - anchors[:, 0], torch.full((256,), 32.0))


def test_box_conversions(toys: ModuleType) -> None:
    q = torch.tensor([[10.0, 20.0, 14.0, 20.0, 14.0, 30.0, 10.0, 30.0]])  # 4 wide, 10 tall
    r = toys.qboxes_to_rboxes(q)
    assert r.tolist() == [[12.0, 25.0, 4.0, 10.0, 0.0]]
    assert toys.rbox_to_xyxy(r).tolist() == [[10.0, 20.0, 14.0, 30.0]]
    gts, labels = toys.random_scene(10, 50, 40, seed=1)
    xyxy = toys.rbox_to_xyxy(gts)
    assert gts.shape == (10, 5) and labels.shape == (10,)
    assert (xyxy[:, :2] >= 0).all() and (xyxy[:, 2] <= 50).all() and (xyxy[:, 3] <= 40).all()


def test_simulated_predictions_are_valid(toys: ModuleType, scene: tuple) -> None:
    priors, gts, labels = scene
    boxes, logits = toys.simulate_predictions(priors, gts, labels, quality=0.7, num_classes=3)
    assert boxes.shape == (len(priors), 5) and logits.shape == (len(priors), 3)
    assert (boxes[:, 2:4] > 0).all() and torch.isfinite(logits).all()
    good, _ = toys.simulate_predictions(priors, gts, labels, quality=0.95)
    bad, _ = toys.simulate_predictions(priors, gts, labels, quality=0.1)
    near = torch.cdist(priors[:, :2], gts[:, :2]).min(1).values < 6
    from mmrotate.structures.bbox import rbbox_overlaps

    def fit(b: torch.Tensor) -> float:
        return float(rbbox_overlaps(b[near], gts).max(1).values.mean())

    assert fit(good) > fit(bad)


def test_assigner_wrappers(toys: ModuleType, scene: tuple) -> None:
    priors, gts, labels = scene
    boxes, logits = toys.simulate_predictions(priors, gts, labels, quality=0.7)
    dsl = dict(type='mmdet.DynamicSoftLabelAssigner', iou_calculator=dict(type='RBboxOverlaps2D'))
    r = toys.assign_points(dsl, priors, gts, labels, boxes, logits)
    assert r.shape == (len(priors),) and (r >= 0).all()
    assert toys.counts(r, 3)['pos_per_gt'][0] == 0  # 3 px object between P2 centres: starved

    rka = dict(
        type='RankingAssigner',
        topk=3,
        neg_thr=0.3,
        point_prior_scale=4.0,
        iou_calculator=dict(type='RBboxNWD2D', constant=12.7),
    )
    c = toys.counts(toys.assign_points(rka, priors, gts, labels), 3)
    assert c['pos_per_gt'] == [3, 3, 3] and c['ignored'] > 0
    c = toys.counts(toys.assign_points(dict(rka, neg_thr=1.01), priors, gts, labels), 3)
    assert c['ignored'] == 0 and c['pos'] + c['neg'] == len(priors)

    anchors, _ = toys.anchors_xyxy(64, 64)
    maxiou = dict(
        type='mmdet.MaxIoUAssigner',
        pos_iou_thr=0.7,
        neg_iou_thr=0.3,
        min_pos_iou=0.3,
        iou_calculator=dict(type='mmdet.BboxOverlaps2D'),
    )
    assert toys.counts(toys.assign_anchors(maxiou, anchors, gts, labels), 3)['pos'] == 0

    costs = [dict(type='mmdet.FocalLossCost'), dict(type='mmdet.BBoxL1Cost', box_format='xyxy')]
    h = toys.assign_hungarian(costs, boxes, logits, gts, labels, (64, 64))
    assert toys.counts(h, 3)['pos_per_gt'] == [1, 1, 1]
