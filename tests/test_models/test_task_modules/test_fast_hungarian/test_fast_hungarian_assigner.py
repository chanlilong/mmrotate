# Copyright (c) OpenMMLab. All rights reserved.
"""FastHungarianAssigner: pruned top-1 + collision repair is exact, and it trains."""

import time

import numpy as np
import pytest
import torch
from mmengine.logging import MessageHub
from mmengine.structures import InstanceData
from scipy.optimize import linear_sum_assignment

from mmrotate.models.task_modules.fast_hungarian import FastHungarianAssigner, match
from mmrotate.models.task_modules.fast_hungarian.matching import closure
from mmrotate.registry import MODELS, TASK_UTILS
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing import demo_mm_inputs
from mmrotate.testing.frozen_configs import frozen_detector_cfg
from mmrotate.utils import register_all_modules

register_all_modules()


def dense_from_pruned(cost: torch.Tensor, cand: torch.Tensor, num_priors: int) -> np.ndarray:
    dense = np.full((cost.size(0), num_priors), np.inf)
    for g in range(cost.size(0)):
        for k in range(cost.size(1)):
            if cand[g, k] >= 0:
                dense[g, cand[g, k]] = float(cost[g, k])
    return dense


def matched_total(
    cost: torch.Tensor, cand: torch.Tensor, gts: torch.Tensor, priors: torch.Tensor
) -> float:
    total = 0.0
    for g, p in zip(gts.tolist(), priors.tolist(), strict=True):
        k = (cand[g] == p).nonzero()[0, 0]
        total += float(cost[g, k])
    return total


def random_problem(G: int, K: int, P: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Clustered candidate sets so that top-1 choices collide."""
    g = torch.Generator().manual_seed(seed)
    centre = torch.randint(0, P - K, (G,), generator=g)
    cand = centre[:, None] + torch.randperm(K, generator=g)[None]
    cost = torch.rand(G, K, generator=g)
    return cost, cand


@pytest.mark.parametrize('seed', range(5))
@pytest.mark.parametrize('repair', ['lsa', 'pruned'])
def test_repair_is_exact(seed: int, repair: str) -> None:
    cost, cand = random_problem(G=40, K=6, P=120, seed=seed)
    gts, priors, stats = match(cost, cand, 120, repair=repair, solver='scipy')
    dense = dense_from_pruned(cost, cand, 120)
    r, c = linear_sum_assignment(dense)
    assert gts.numel() == 40 and priors.unique().numel() == 40
    assert matched_total(cost, cand, gts, priors) == pytest.approx(dense[r, c].sum(), rel=1e-6)
    if repair == 'lsa':
        assert stats['collided_rows'] > 0
        assert 0 < stats['repaired_gts'] <= 40


def test_no_collision_is_top1() -> None:
    cand = torch.arange(12).view(4, 3)  # disjoint candidate sets
    cost = torch.rand(4, 3)
    gts, priors, stats = match(cost, cand, 12)
    assert stats['collided_rows'] == 0 and stats['repaired_gts'] == 0
    order = gts.argsort()
    assert torch.equal(priors[order], cand.gather(1, cost.argmin(1, keepdim=True)).squeeze(1))


def test_mincost_starves_the_loser() -> None:
    cand = torch.tensor([[0, 1], [0, 2]])
    cost = torch.tensor([[0.1, 0.5], [0.2, 0.3]])
    gts, priors, stats = match(cost, cand, 3, repair='none')
    assert gts.tolist() == [0] and priors.tolist() == [0]
    assert stats['starved_rows'] == 1
    gts, priors, _ = match(cost, cand, 3, repair='lsa')
    assert sorted(zip(gts.tolist(), priors.tolist(), strict=True)) == [(0, 0), (1, 2)]


def test_closure_grows_over_touched_gts() -> None:
    # GT0 and GT1 collide on prior 0; GT2 chose prior 1, a candidate of GT0.
    cand = torch.tensor([[0, 1], [0, 3], [1, 4], [7, 8]])
    gt_of_row = torch.arange(4)
    prior_of_row = torch.tensor([0, 0, 1, 7])
    seed = torch.tensor([True, True, False, False])
    assert closure(cand, gt_of_row, prior_of_row, seed).tolist() == [True, True, True, False]


@pytest.mark.parametrize('seed', range(3))
def test_match_times_is_exact(seed: int) -> None:
    t = 3
    # sparse enough that every GT can get t priors, dense enough to collide
    cost, cand = random_problem(G=15, K=8, P=110, seed=seed)
    gts, priors, stats = match(cost, cand, 110, times=t, solver='scipy')
    assert stats['collided_rows'] > 0
    assert torch.bincount(gts, minlength=15).tolist() == [t] * 15
    assert priors.unique().numel() == priors.numel()
    dense = np.repeat(dense_from_pruned(cost, cand, 110), t, axis=0)
    r, c = linear_sum_assignment(dense)
    assert matched_total(cost, cand, gts, priors) == pytest.approx(dense[r, c].sum(), rel=1e-6)


def test_more_gts_than_candidates_are_starved() -> None:
    cand = torch.tensor([[0, 1], [0, 1], [1, 0]])  # 3 GTs, 2 priors
    cost = torch.rand(3, 2)
    gts, priors, stats = match(cost, cand, 2)
    assert gts.numel() == 2 and stats['starved_rows'] == 1


# ----------------------------------------------------------------------------
# The assigner on point priors
# ----------------------------------------------------------------------------
def scene(seed: int = 0, num: int = 25, size: int = 96) -> tuple[InstanceData, InstanceData]:
    g = torch.Generator().manual_seed(seed)
    priors = []
    for s in (4, 8, 16, 32):
        ys, xs = torch.meshgrid(torch.arange(0, size, s), torch.arange(0, size, s), indexing='ij')
        n = xs.numel()
        priors.append(
            torch.stack([xs.flatten(), ys.flatten(), torch.full((n,), s), torch.full((n,), s)], 1)
        )
    priors = torch.cat(priors).float()
    wh = 3 + torch.rand(num, 2, generator=g) * 20
    xy = torch.rand(num, 2, generator=g) * (size - 20) + 10
    gts = torch.cat([xy, wh, (torch.rand(num, 1, generator=g) - 0.5)], 1)
    labels = torch.randint(0, 3, (num,), generator=g)
    near = torch.cdist(priors[:, :2], xy).argmin(1)
    pred = gts[near].clone()
    pred[:, :2] += torch.randn(len(priors), 2, generator=g) * 2
    logits = torch.randn(len(priors), 3, generator=g) - 2
    pred_inst = InstanceData(priors=priors, bboxes=pred, scores=logits)
    gt_inst = InstanceData(bboxes=RotatedBoxes(gts), labels=labels)
    return pred_inst, gt_inst


@pytest.mark.parametrize('box_cost', ['nwd', 'iou'])
def test_assigner_one_to_one(box_cost: str) -> None:
    pred, gt = scene()
    assigner = TASK_UTILS.build(
        dict(type='FastHungarianAssigner', box_cost=box_cost, nwd_constant=12.7)
    )
    res = assigner.assign(pred, gt)
    pos = res.gt_inds > 0
    assert torch.bincount(res.gt_inds[pos] - 1, minlength=len(gt)).tolist() == [1] * len(gt)
    assert (res.gt_inds >= 0).all()  # no ignore band
    assert torch.equal(res.labels[pos], gt.labels[res.gt_inds[pos] - 1])
    assert ((res.max_overlaps[pos] >= 0) & (res.max_overlaps[pos] <= 1)).all()
    assert res.max_overlaps[pos].mean() > 0.2  # matched predictions fit
    assert assigner.last_stats['gts'] == len(gt)


def test_lsa_equals_pruned_and_full_with_all_candidates() -> None:
    pred, gt = scene(seed=1, num=40, size=64)
    P = len(pred)
    costs = {}
    for repair in ('lsa', 'pruned', 'full'):
        a = FastHungarianAssigner(candidate_topk=P, repair=repair, solver='scipy')
        res = a.assign(pred, gt)
        pos = (res.gt_inds > 0).nonzero().squeeze(1)
        cand = pos[None].expand(len(gt), -1)
        c = a.pair_costs(pred.scores, pred.bboxes, gt.bboxes.tensor, gt.labels, cand)
        costs[repair] = float(c[res.gt_inds[pos] - 1, torch.arange(len(pos))].sum())
    assert costs['lsa'] == pytest.approx(costs['full'], rel=1e-5)
    assert costs['pruned'] == pytest.approx(costs['full'], rel=1e-5)


def test_match_times_and_empty_and_ignore() -> None:
    pred, gt = scene(seed=2, num=10)
    res = FastHungarianAssigner(match_times=3).assign(pred, gt)
    assert torch.bincount(res.gt_inds[res.gt_inds > 0] - 1, minlength=10).tolist() == [3] * 10

    empty = InstanceData(
        bboxes=RotatedBoxes(torch.zeros(0, 5)), labels=torch.zeros(0, dtype=torch.long)
    )
    res = FastHungarianAssigner().assign(pred, empty)
    assert (res.gt_inds == 0).all()

    ign = InstanceData(bboxes=RotatedBoxes(torch.tensor([[20.0, 20.0, 30.0, 30.0, 0.0]])))
    res = FastHungarianAssigner(ignore_iof_thr=0.5).assign(pred, gt, ign)
    assert (res.gt_inds == -1).any()


def test_fast_hungarian_loss_cpu() -> None:
    hub = MessageHub.get_instance(f'test_fh-{time.time()}')
    hub.update_info('iter', 0)
    hub.update_info('epoch', 0)
    model = frozen_detector_cfg('nwd_rka/rotated-rtmdet-tiny_nwd-rka-proxy.py')
    model.train_cfg.assigner = dict(type='FastHungarianAssigner', box_cost='nwd', nwd_constant=12.7)
    model.bbox_head.loss_bbox = dict(type='GDLoss', loss_type='gwd', loss_weight=5.0)
    detector = MODELS.build(model)
    detector.init_weights()
    packed = demo_mm_inputs(2, [[3, 128, 128], [3, 128, 128]], use_box_type=True)
    data = detector.data_preprocessor(packed, True)
    losses = detector.forward(**data, mode='loss')
    for name, value in losses.items():
        values = value if isinstance(value, list) else [value]
        assert all(torch.isfinite(v).all() for v in values), name
    assert sum(losses['loss_bbox']) > 0
