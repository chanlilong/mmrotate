# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for the frozen point assignment of preference pairs (CPU)."""

import pytest
import torch
from mmengine.structures import InstanceData

from mmrotate.registry import TASK_UTILS
from mmrotate.rlhf import assign_points, assign_points_rnwd, build_pair_batch
from mmrotate.rlhf.schema import PAIR_ADD, PAIR_DELETE, PAIR_EDIT
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.utils import register_all_modules

SIZE = 64


def _assigner() -> object:
    register_all_modules()
    return TASK_UTILS.build(
        dict(
            type='mmdet.DynamicSoftLabelAssigner',
            iou_calculator=dict(type='RBboxOverlaps2D'),
            topk=13,
        )
    )


def _predictions(num_classes: int = 3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A stride-4 and a stride-8 level; every prior predicts a 12 x 8 box on itself."""
    priors = []
    for stride in (4, 8):
        ys, xs = torch.meshgrid(
            torch.arange(0, SIZE, stride), torch.arange(0, SIZE, stride), indexing='ij'
        )
        level = torch.stack([xs, ys, torch.full_like(xs, stride), torch.full_like(xs, stride)], -1)
        priors.append(level.reshape(-1, 4).float())
    priors = torch.cat(priors)
    boxes = torch.cat([priors[:, :2], priors.new_tensor([[12.0, 8, 0]]).expand(len(priors), -1)], 1)
    return torch.zeros((len(priors), num_classes)), boxes, priors


def test_points_lie_inside_the_box() -> None:
    logits, boxes, priors = _predictions()
    gt = torch.tensor([[30.0, 30, 20, 12, 0.3]])
    sets = assign_points(_assigner(), logits, boxes, priors, gt, torch.tensor([1]), max_points=5)
    assert sets.idx.shape == (1, 5) and 1 <= int(sets.mask.sum()) <= 5
    pts = priors[sets.idx[0][sets.mask[0]], :2]
    assert RotatedBoxes(gt).find_inside_points(pts).all()
    assert (sets.weight[0][sets.mask[0]] >= 0.1).all()
    assert (sets.weight[0][~sets.mask[0]] == 0).all()


def test_box_thinner_than_the_grid_falls_back_to_the_nearest_prior() -> None:
    logits, boxes, priors = _predictions()
    gt = torch.tensor([[30.5, 30.5, 2.0, 1.0, 0.0]])
    sets = assign_points(_assigner(), logits, boxes, priors, gt, torch.tensor([0]))
    assert int(sets.mask.sum()) == 1
    assert priors[sets.idx[0, 0]].tolist() == [32.0, 32.0, 4.0, 4.0]
    assert sets.weight[0, 0] == 1


def test_rnwd_assignment_handles_tiny_boxes_with_top1_fallback() -> None:
    _, boxes, priors = _predictions()
    tiny = torch.tensor([[30.5, 30.5, 2.0, 1.0, 0.0]])
    sets = assign_points_rnwd(boxes, tiny, topk=8, affinity_thr=0.15)
    assert int(sets.mask.sum()) >= 1
    assert sets.weight[0][sets.mask[0]].sum().item() == pytest.approx(1.0, abs=1e-5)
    top_pt = priors[sets.idx[0, 0], :2]
    assert (top_pt - tiny[0, :2]).norm().item() <= 4.0


def test_no_boxes() -> None:
    logits, boxes, priors = _predictions()
    sets = assign_points(
        _assigner(), logits, boxes, priors, torch.zeros((0, 5)), torch.zeros(0).long()
    )
    assert sets.idx.shape == (0, 13)
    rnwd_sets = assign_points_rnwd(boxes, torch.zeros((0, 5)), topk=8)
    assert rnwd_sets.idx.shape == (0, 8)


def _table(types: list[int], chosen: list[int], rejected: list[list[float]]) -> InstanceData:
    n = len(types)
    return InstanceData(
        types=torch.tensor(types),
        chosen_inds=torch.tensor(chosen),
        chosen_bboxes=torch.zeros((n, 5)),
        rejected_bboxes=torch.tensor(rejected),
        chosen_labels=torch.tensor([1 if c >= 0 else -1 for c in chosen]),
        rejected_labels=torch.tensor([-1 if t == PAIR_ADD else 1 for t in types]),
        weights=torch.ones(n),
        zoom_edit=torch.full((n,), 2.0),
    )


@pytest.mark.parametrize('assign_mode', ['assigner', 'rnwd'])
def test_build_pair_batch(assign_mode: str) -> None:
    logits, boxes, priors = _predictions()
    finals = torch.tensor([[20.0, 20, 20, 12, 0.0], [44.0, 44, 16, 12, 0.5]])
    gt = InstanceData(bboxes=RotatedBoxes(finals), labels=torch.tensor([1, 2]))
    pref = _table(
        [PAIR_EDIT, PAIR_DELETE, PAIR_DELETE, PAIR_ADD],
        [0, -1, -1, 1],
        [
            [24.0, 21, 18, 12, 0.1],
            [26.0, 20, 20, 12, 0.0],
            [10.0, 52, 12, 8, 0.0],
            [0.0] * 5,
        ],
    )
    plain = InstanceData(bboxes=RotatedBoxes(finals[:1]), labels=torch.tensor([0]))
    batch = build_pair_batch(
        _assigner(),
        torch.stack([logits, logits]),
        torch.stack([boxes, boxes]),
        priors,
        [plain, gt],
        [None, pref],
        max_points=6,
        assign_mode=assign_mode,
    )
    assert batch.num_pairs == 4 and batch.img_idx.tolist() == [1, 1, 1, 1]
    expected_k = 6 if assign_mode == 'rnwd' else 12
    assert batch.pt_idx.shape == (4, expected_k)
    assert batch.pt_mask.any(1).all()
    assert (batch.pt_w[batch.pt_mask] > 0).all()
    assert torch.equal(batch.box_w[0], finals[0]) and batch.box_w[1].abs().sum() == 0
    assert batch.cls_w.tolist() == [1, -1, -1, 1] and batch.cls_l.tolist() == [1, 1, 1, -1]
    assert batch.zoom_edit is not None and (batch.zoom_edit == 2.0).all()

    def points(row: int) -> set[int]:
        return set(batch.pt_idx[row][batch.pt_mask[row]].tolist())

    assert batch.fin_img.tolist() == [1, 1] and batch.fin_cls.tolist() == [1, 2]
    final_points = [
        set(batch.fin_idx[j][batch.fin_mask[j]].tolist()) for j in range(len(batch.fin_img))
    ]
    assert points(1) and not points(1) & final_points[0]
    if assign_mode == 'assigner':
        assert final_points[0] <= points(0)
        assert points(3) == final_points[1]
        assert (
            RotatedBoxes(pref.rejected_bboxes[2:3])
            .find_inside_points(priors[sorted(points(2)), :2])
            .all()
        )


@pytest.mark.parametrize('assign_mode', ['assigner', 'rnwd'])
def test_build_pair_batch_without_pairs(assign_mode: str) -> None:
    logits, boxes, priors = _predictions()
    gt = InstanceData(
        bboxes=RotatedBoxes(torch.tensor([[20.0, 20, 20, 12, 0.0]])), labels=torch.tensor([1])
    )
    expected_k = 13 if assign_mode == 'rnwd' else 26
    for prefs in ([None], [_table([], [], torch.zeros((0, 5)).tolist())]):
        batch = build_pair_batch(
            _assigner(), logits[None], boxes[None], priors, [gt], prefs, assign_mode=assign_mode
        )
        assert batch.num_pairs == 0 and batch.pt_idx.shape == (0, expected_k)
        assert batch.box_w.shape == (0, 5) and batch.weights.shape == (0,)
