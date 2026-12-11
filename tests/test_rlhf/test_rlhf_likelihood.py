# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for the surrogate likelihood and the preference objectives (CPU, no model)."""

import math

import pytest
import torch

from mmrotate.rlhf import objectives
from mmrotate.rlhf.assign import PairBatch
from mmrotate.rlhf.likelihood import PairTerms, align_to_prediction, loc_log_prob, pair_log_probs
from mmrotate.rlhf.schema import PAIR_ADD, PAIR_DELETE, PAIR_EDIT, PAIR_RELABEL

GAUSS = dict(alpha=0.1, sigma_s=0.1, kappa=4.0, size_space='linear', huber_delta=None)


def _pairs(types: list[int], box_w: list[list[float]], box_l: list[list[float]]) -> PairBatch:
    """K pairs on one image, each scored on points 0 and 1 with weights 3 : 1."""
    k = len(types)
    empty = torch.zeros((0, 2))
    return PairBatch(
        img_idx=torch.zeros(k, dtype=torch.long),
        pt_idx=torch.tensor([[0, 1, 0]] * k),
        pt_mask=torch.tensor([[True, True, False]] * k),
        pt_w=torch.tensor([[3.0, 1.0, 9.0]] * k),
        box_w=torch.tensor(box_w),
        box_l=torch.tensor(box_l),
        cls_w=torch.tensor([-1 if t == PAIR_DELETE else 1 for t in types]),
        cls_l=torch.tensor([-1 if t == PAIR_ADD else 2 for t in types]),
        types=torch.tensor(types),
        weights=torch.ones(k),
        fin_img=torch.zeros(0, dtype=torch.long),
        fin_idx=empty.long(),
        fin_mask=empty.bool(),
        fin_w=empty,
        fin_cls=torch.zeros(0, dtype=torch.long),
    )


def _model(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn((1, 4, 3), generator=g)
    boxes = torch.tensor([[[50.0, 40, 20, 10, 0.2]]]).repeat(1, 4, 1)
    boxes = boxes + torch.randn((1, 4, 5), generator=g) * torch.tensor([2.0, 2, 1, 1, 0.05])
    return logits, boxes


def _wmean(a: torch.Tensor) -> torch.Tensor:
    return (3 * a[0] + a[1]) / 4


def test_align_picks_the_nearest_equivalent_form() -> None:
    target = torch.tensor([[10.0, 10, 20, 8, 0.1]])
    pred = torch.tensor([[[10.0, 10, 20, 8, 0.0], [10.0, 10, 8, 20, 0.1 + math.pi / 2]]])
    out = align_to_prediction(target, pred)
    assert torch.equal(out[0, 0], target[0])
    assert torch.allclose(out[0, 1], torch.tensor([10.0, 10, 8, 20, 0.1 + math.pi / 2]))


def test_loc_log_prob_is_invariant_to_the_box_form() -> None:
    pred = torch.tensor([[[30.0, 30, 18, 9, 0.3]]])
    target = torch.tensor([[32.0, 29, 20, 8, 0.4]])
    swapped_target = torch.tensor([[32.0, 29, 8, 20, 0.4 - math.pi / 2]])
    swapped_pred = torch.tensor([[[30.0, 30, 9, 18, 0.3 + math.pi / 2]]])
    base = loc_log_prob(pred, align_to_prediction(target, pred), **GAUSS)
    # the same rectangle written the other way, on either side
    assert torch.allclose(
        loc_log_prob(pred, align_to_prediction(swapped_target, pred), **GAUSS), base, atol=1e-4
    )
    assert torch.allclose(
        loc_log_prob(swapped_pred, align_to_prediction(target, swapped_pred), **GAUSS),
        base,
        atol=1e-4,
    )
    # and the angle has period pi
    shifted = pred + torch.tensor([0, 0, 0, 0, math.pi])
    assert torch.allclose(
        loc_log_prob(shifted, align_to_prediction(target, shifted), **GAUSS), base, atol=1e-4
    )


@pytest.mark.parametrize('size_space', ['linear', 'log'])
def test_loc_log_prob_is_finite_for_non_positive_sizes(size_space: str) -> None:
    pred = torch.tensor([[[30.0, 30, -4.0, 0.0, 0.3]]], requires_grad=True)
    target = torch.tensor([[[32.0, 29, 20, 8, 0.4]]])
    value = loc_log_prob(pred, target, size_space=size_space)
    value.sum().backward()
    assert torch.isfinite(value).all() and torch.isfinite(pred.grad).all()
    if size_space == 'linear':  # the linear residual keeps a gradient on a collapsed side
        assert pred.grad[0, 0, 2] > 0 and pred.grad[0, 0, 3] > 0


def test_huber_bounds_the_pull_of_a_far_prediction() -> None:
    target = torch.tensor([[[0.0, 0, 20, 10, 0]]])
    far = torch.tensor([[[500.0, 0, 20, 10, 0]]], requires_grad=True)
    loc_log_prob(far, target, huber_delta=3.0).sum().backward()
    scale = 0.1 * math.sqrt(200)
    assert far.grad[0, 0, 0] == pytest.approx(-3.0 / scale)


def test_delete_margin_is_minus_the_logit_shift() -> None:
    pairs = _pairs([PAIR_DELETE], [[0.0] * 5], [[50.0, 40, 20, 10, 0.2]])
    (z, boxes), (z_ref, boxes_ref) = _model(0), _model(1)
    margin = objectives.dpo_margin(
        pair_log_probs(z, boxes, pairs, boxes_ref, **GAUSS),
        pair_log_probs(z_ref, boxes_ref, pairs, boxes_ref, **GAUSS),
    )
    assert margin.item() == pytest.approx(-_wmean((z - z_ref)[0, :, 2]).item(), abs=1e-5)


def test_relabel_margin_has_no_localisation_term() -> None:
    box = [50.0, 40, 20, 10, 0.2]
    pairs = _pairs([PAIR_RELABEL], [box], [box])
    (z, boxes), (z_ref, boxes_ref) = _model(0), _model(1)
    stu = pair_log_probs(z, boxes, pairs, boxes_ref, **GAUSS)
    ref = pair_log_probs(z_ref, boxes_ref, pairs, boxes_ref, **GAUSS)
    ls = torch.nn.functional.logsigmoid
    expected = _wmean((ls(z) - ls(z_ref))[0, :, 1] - (ls(z) - ls(z_ref))[0, :, 2])
    assert objectives.dpo_margin(stu, ref).item() == pytest.approx(expected.item(), abs=1e-4)
    assert torch.allclose(stu.w_loc, stu.l_loc)


def test_add_margin_is_logit_shift_plus_localisation() -> None:
    pairs = _pairs([PAIR_ADD], [[50.0, 40, 20, 10, 0.2]], [[0.0] * 5])
    (z, boxes), (z_ref, boxes_ref) = _model(0), _model(1)
    stu = pair_log_probs(z, boxes, pairs, boxes_ref, **GAUSS)
    ref = pair_log_probs(z_ref, boxes_ref, pairs, boxes_ref, **GAUSS)
    expected = _wmean((z - z_ref)[0, :, 1]) + (stu.w_loc - ref.w_loc)
    assert objectives.dpo_margin(stu, ref).item() == pytest.approx(expected.item(), abs=1e-4)
    assert stu.l_loc.abs().item() == 0


def test_edit_margin_is_the_shift_projected_on_the_edit() -> None:
    """Pure translation edit, Gaussian likelihood: margin = (mu - mu_ref) . (b_w - b_l) / s^2."""
    b_w, b_l = [53.0, 41, 20, 10, 0.2], [50.0, 40, 20, 10, 0.2]
    pairs = _pairs([PAIR_EDIT], [b_w], [b_l])
    (z, boxes), (z_ref, boxes_ref) = _model(0), _model(1)
    margin = objectives.dpo_margin(
        pair_log_probs(z, boxes, pairs, boxes_ref, **GAUSS),
        pair_log_probs(z_ref, boxes_ref, pairs, boxes_ref, **GAUSS),
    )
    scale2 = (0.1 * math.sqrt(200)) ** 2
    shift = (boxes - boxes_ref)[0, :, :2]
    expected = _wmean(shift @ torch.tensor([3.0, 1.0])) / scale2
    # the helper gives the two sides different classes, which adds the relabel term
    ls = torch.nn.functional.logsigmoid
    expected = expected + _wmean((ls(z) - ls(z_ref))[0, :, 1] - (ls(z) - ls(z_ref))[0, :, 2])
    assert margin.item() == pytest.approx(expected.item(), rel=1e-4)
    # identical models: every margin is exactly zero
    same = pair_log_probs(z, boxes, pairs, boxes, **GAUSS)
    assert objectives.dpo_margin(same, same).abs().item() == 0


def test_padded_points_carry_no_weight() -> None:
    pairs = _pairs([PAIR_DELETE], [[0.0] * 5], [[50.0, 40, 20, 10, 0.2]])
    z, boxes = _model(0)
    base = pair_log_probs(z, boxes, pairs, boxes).l_cls
    pairs.pt_idx[0, 2] = 3  # a masked slot may point anywhere
    assert torch.equal(pair_log_probs(z, boxes, pairs, boxes).l_cls, base)


def _terms(chosen: list[float], rejected: list[float]) -> PairTerms:
    c, r = torch.tensor(chosen, requires_grad=True), torch.tensor(rejected, requires_grad=True)
    return PairTerms(w_cls=c, w_loc=torch.zeros_like(c), l_cls=torch.zeros_like(r), l_loc=r)


def test_dpo_and_ipo() -> None:
    margin = torch.tensor([-2.0, 0.0, 2.0], requires_grad=True)
    weight = torch.ones(3)
    assert objectives.dpo(margin[1:2], weight[:1], 0.5).item() == pytest.approx(math.log(2))
    objectives.dpo(margin, weight, 0.5).backward()
    assert (margin.grad < 0).all() and margin.grad[0] < margin.grad[2]  # saturates
    beta = 0.25
    target = torch.tensor([1 / (2 * beta)], requires_grad=True)
    loss = objectives.ipo(target, torch.ones(1), beta)
    loss.backward()
    assert loss.item() == 0 and target.grad.item() == 0
    assert objectives.ipo(target + 1, torch.ones(1), beta).item() == pytest.approx(1.0)


def test_set_dpo_sums_margins_per_image() -> None:
    margin = torch.tensor([3.0, -1.0, 0.5])
    img = torch.tensor([0, 0, 2])
    loss = objectives.set_dpo(margin, torch.ones(3), img, num_imgs=3, beta=1.0)
    ls = torch.nn.functional.logsigmoid
    assert loss.item() == pytest.approx(
        (-(ls(torch.tensor(2.0)) + ls(torch.tensor(0.5))) / 2).item()
    )
    empty = objectives.set_dpo(margin[:0], margin[:0], img[:0], num_imgs=3, beta=1.0)
    assert empty.item() == 0


def test_kto_pushes_chosen_up_and_rejected_down() -> None:
    types = torch.tensor([PAIR_EDIT, PAIR_DELETE, PAIR_ADD])
    stu, ref = _terms([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]), _terms([0.0] * 3, [0.0] * 3)
    loss = objectives.kto(stu, ref, types, torch.ones(3), beta=1.0)
    loss.backward()
    chosen_grad, rejected_grad = stu.w_cls.grad, stu.l_loc.grad
    assert chosen_grad[0] < 0 and chosen_grad[2] < 0  # raise chosen boxes
    assert chosen_grad[1] == 0  # a deletion has no chosen box
    assert rejected_grad[0] > 0 and rejected_grad[1] > 0  # lower rejected boxes
    assert rejected_grad[2] == 0  # an addition has no rejected box
    stu = _terms([0.0] * 3, [0.0] * 3)
    objectives.kto(stu, ref, types, torch.ones(3), beta=1.0, delete_as='background').backward()
    assert stu.w_cls.grad[1] < 0 and stu.l_loc.grad[1] == 0


def test_bernoulli_kl() -> None:
    ref = torch.randn((2, 5, 3), generator=torch.Generator().manual_seed(0))
    mask = torch.ones((2, 5), dtype=torch.bool)
    assert objectives.bernoulli_kl(ref, ref, mask).item() == pytest.approx(0, abs=1e-6)
    assert objectives.bernoulli_kl(ref + 1, ref, mask).item() > 0
    moved = ref.clone()
    moved[0, 0] += 5
    mask[0, 0] = False  # the changed point is masked out
    assert objectives.bernoulli_kl(moved, ref, mask).item() == pytest.approx(0, abs=1e-6)


def test_rank_orders_approved_above_deleted() -> None:
    pairs = _pairs([PAIR_DELETE], [[0.0] * 5], [[50.0, 40, 20, 10, 0.2]])
    pairs.fin_img = torch.tensor([0])
    pairs.fin_idx, pairs.fin_mask = torch.tensor([[2, 3]]), torch.tensor([[True, True]])
    pairs.fin_w, pairs.fin_cls = torch.ones((1, 2)), torch.tensor([1])
    logits = torch.zeros((1, 4, 3), requires_grad=True)
    loss = objectives.rank(logits, pairs)
    loss.backward()
    assert loss.item() == pytest.approx(math.log(2))
    assert (logits.grad[0, 2:, 1] < 0).all()  # approved box points, its class: up
    assert (logits.grad[0, :2, 2] > 0).all()  # deleted box points, its class: down
    assert objectives.rank(logits, _pairs([PAIR_EDIT], [[1.0] * 5], [[1.0] * 5])).item() == 0


def test_rwr_reward_uses_final_and_deleted_boxes() -> None:
    final = torch.tensor([[40.0, 40, 20, 10, 0.0]])
    deleted = torch.tensor([[120.0, 120, 20, 10, 0.0]])
    boxes = torch.tensor(
        [[41.0, 40, 20, 10, 0.0], [120.0, 120, 20, 10, 0.0], [200.0, 200, 20, 10, 0.0]],
        requires_grad=True,
    )
    logits = torch.zeros((3, 2), requires_grad=True)
    args = (final, torch.tensor([0]), deleted)
    gen = torch.Generator().manual_seed(0)
    loc, score = objectives.rwr(logits, boxes, *args, noise=0.05, generator=gen)
    assert torch.isfinite(loc) and torch.isfinite(score)
    (loc + score).backward()
    grad = logits.grad.max(1).values  # only the top class of a candidate gets a gradient
    low = logits.grad.min(1).values
    assert low[0] < 0  # near an approved box: score up
    assert grad[1] > grad[2] > 0  # false positives down, the deleted one harder
    assert boxes.grad[0].abs().sum() > 0 and boxes.grad[2].abs().sum() == 0

    logits.grad = None
    _, no_penalty = objectives.rwr(
        logits, boxes, *args, noise=0.05, fp_penalty=0.0, del_penalty=0.0, generator=gen
    )
    no_penalty.backward()
    assert logits.grad[1:].abs().sum() == 0  # without penalties a miss is simply unrewarded
