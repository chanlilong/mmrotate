# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch
from mmengine.structures import InstanceData

from mmrotate.models.task_modules.chunked_dsl import inside_any_gt, topk_per_gt_mask
from mmrotate.models.task_modules.nwd_rka import RankingDynamicSoftLabelAssigner, RBboxNWD2D
from mmrotate.models.task_modules.nwd_rka.nwd_rka_triton import (
    triton_inside_any_gt,
    triton_topk_per_gt_nwd,
)
from mmrotate.models.task_modules.nwd_rka.ranking_assigner import point_priors_to_boxes
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.utils import register_all_modules

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def _make_priors(size: int = 256, strides: tuple[int, ...] = (4, 8, 16, 32)) -> torch.Tensor:
    parts = []
    for s in strides:
        n = size // s
        ys, xs = torch.meshgrid(
            torch.arange(n, device='cuda', dtype=torch.float32) * s,
            torch.arange(n, device='cuda', dtype=torch.float32) * s,
            indexing='ij',
        )
        sw = torch.full_like(xs, float(s))
        parts.append(torch.stack([xs.flatten(), ys.flatten(), sw.flatten(), sw.flatten()], dim=-1))
    return torch.cat(parts, dim=0)


def _make_rboxes(num_gt: int, size: float = 256.0, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device='cuda').manual_seed(seed)
    cx = torch.rand(num_gt, device='cuda', generator=gen) * size
    cy = torch.rand(num_gt, device='cuda', generator=gen) * size
    w = 6.0 + torch.rand(num_gt, device='cuda', generator=gen) * 48.0
    h = 6.0 + torch.rand(num_gt, device='cuda', generator=gen) * 48.0
    angle = (torch.rand(num_gt, device='cuda', generator=gen) - 0.5) * 3.14159
    return torch.stack([cx, cy, w, h, angle], dim=-1)


@pytest.mark.parametrize('num_gt', [0, 1, 17, 200])
def test_triton_inside_any_gt_exact(num_gt: int) -> None:
    priors = _make_priors(256)
    gts = _make_rboxes(num_gt, 256.0, seed=num_gt)
    ref = inside_any_gt(priors[:, :2], RotatedBoxes(gts), budget_mb=64.0)
    out = triton_inside_any_gt(priors[:, :2], gts)
    assert torch.equal(out, ref)


@pytest.mark.parametrize('k', [1, 3, 5])
@pytest.mark.parametrize('num_gt', [0, 1, 37, 200])
def test_triton_topk_per_gt_nwd_exact(k: int, num_gt: int) -> None:
    priors = _make_priors(256)
    prior_boxes = point_priors_to_boxes(priors, 4.0)
    gts = _make_rboxes(num_gt, 256.0, seed=k * 100 + num_gt)
    metric = RBboxNWD2D(constant=12.8)
    ref = topk_per_gt_mask(prior_boxes, gts, metric, k, budget_mb=64.0)
    out = triton_topk_per_gt_nwd(prior_boxes, gts, k)
    assert torch.equal(out, ref)


def test_ranking_dsl_assigner_triton_matches_pytorch() -> None:
    register_all_modules()
    priors = _make_priors(256)
    num_priors = priors.size(0)
    gts = _make_rboxes(64, 256.0, seed=42)
    gen = torch.Generator(device='cuda').manual_seed(7)
    pred_boxes = _make_rboxes(num_priors, 256.0, seed=9)
    pred_scores = torch.rand(num_priors, 15, device='cuda', generator=gen)
    gt_labels = torch.randint(0, 15, (64,), device='cuda', generator=gen)

    pred_inst = InstanceData(priors=priors, bboxes=RotatedBoxes(pred_boxes), scores=pred_scores)
    gt_inst = InstanceData(bboxes=RotatedBoxes(gts), labels=gt_labels)

    common = dict(
        topk=13,
        rka_topk=3,
        rka_prior_scale=4.0,
        rka_calculator=dict(type='RBboxNWD2D', constant=12.8),
        iou_calculator=dict(type='RBboxNWD2D', constant=12.8),
        chunk_budget_mb=64.0,
    )
    a_ref = RankingDynamicSoftLabelAssigner(use_triton=False, **common)
    a_tri = RankingDynamicSoftLabelAssigner(use_triton=True, **common)
    r_ref = a_ref.assign(pred_inst, gt_inst)
    r_tri = a_tri.assign(pred_inst, gt_inst)
    assert torch.equal(r_tri.gt_inds, r_ref.gt_inds)
    assert torch.equal(r_tri.labels, r_ref.labels)
    torch.testing.assert_close(r_tri.max_overlaps, r_ref.max_overlaps)
