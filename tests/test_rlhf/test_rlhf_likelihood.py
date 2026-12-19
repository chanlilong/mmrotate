# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for R-NWD / Gaussian likelihoods and preference objectives (CPU, no model)."""

import math

import pytest
import torch

from mmrotate.rlhf import objectives
from mmrotate.rlhf.assign import PairBatch
from mmrotate.rlhf.likelihood import (
    PairTerms,
    align_to_prediction,
    loc_log_prob,
    pair_log_probs,
    rnwd_log_prob,
    rotated_w2_distance,
    zoom_aware_c_pair,
)
from mmrotate.rlhf.schema import PAIR_ADD, PAIR_DELETE, PAIR_EDIT, PAIR_RELABEL

GAUSS = dict(
    loc_type='gaussian',
    decoupled=False,
    alpha=0.1,
    sigma_s=0.1,
    kappa=4.0,
    size_space='linear',
    huber_delta=None,
)


def _pairs(
    types: list[int],
    box_w: list[list[float]],
    box_l: list[list[float]],
    zoom_edit: list[float] | None = None,
) -> PairBatch:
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
        zoom_edit=torch.tensor(zoom_edit, dtype=torch.float32)
        if zoom_edit is not None
        else torch.zeros(k, dtype=torch.float32),
    )


def _model(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn((1, 4, 3), generator=g)
    boxes = torch.tensor([[[50.0, 40, 20, 10, 0.2]]]).repeat(1, 4, 1)
    boxes = boxes + torch.randn((1, 4, 5), generator=g) * torch.tensor([2.0, 2, 1, 1, 0.05])
    return logits, boxes


def _wmean(a: torch.Tensor) -> torch.Tensor:
    return (3 * a[0] + a[1]) / 4


def _exact_w2_matrix(b1: torch.Tensor, b2: torch.Tensor, s: float = 0.25) -> float:
    """Reference 2-Wasserstein distance via eigendecomposition of 2x2 covariances."""

    def cov(b: torch.Tensor) -> torch.Tensor:
        w, h, th = float(b[2]), float(b[3]), float(b[4])
        c, sn = math.cos(th), math.sin(th)
        r = torch.tensor([[c, -sn], [sn, c]], dtype=torch.float64)
        d = torch.diag(torch.tensor([s * w * w, s * h * h], dtype=torch.float64))
        return r @ d @ r.T

    s1, s2 = cov(b1), cov(b2)
    eig1, vec1 = torch.linalg.eigh(s1)
    s1_half = vec1 @ torch.diag(eig1.clamp_min(0).sqrt()) @ vec1.T
    prod = s1_half @ s2 @ s1_half
    eigp = torch.linalg.eigvalsh(prod).clamp_min(0)
    w2_sq = (
        (float(b1[0]) - float(b2[0])) ** 2
        + (float(b1[1]) - float(b2[1])) ** 2
        + torch.trace(s1 + s2).item()
        - 2.0 * eigp.sqrt().sum().item()
    )
    return math.sqrt(max(w2_sq, 0.0))


def test_rotated_w2_matches_matrix_definition_and_symmetries() -> None:
    b1 = torch.tensor([30.0, 40.0, 50.0, 20.0, 0.37])
    b2 = torch.tensor([34.5, 38.2, 42.0, 18.0, -0.52])
    w2 = rotated_w2_distance(b1, b2, s=0.25, eps=0.0).item()
    assert w2 == pytest.approx(_exact_w2_matrix(b1, b2, s=0.25), abs=1e-5)

    # Exact invariance to pi/2 edge swaps, pi wraps, and square rotations
    swapped = torch.tensor([30.0, 40.0, 20.0, 50.0, 0.37 + math.pi / 2])
    wrapped = torch.tensor([30.0, 40.0, 50.0, 20.0, 0.37 - math.pi])
    assert rotated_w2_distance(b1, swapped, eps=0.0).item() == pytest.approx(0.0, abs=1e-6)
    assert rotated_w2_distance(b1, wrapped, eps=0.0).item() == pytest.approx(0.0, abs=1e-6)

    sq1 = torch.tensor([10.0, 10.0, 24.0, 24.0, 0.1])
    sq2 = torch.tensor([10.0, 10.0, 24.0, 24.0, 0.9])
    assert rotated_w2_distance(sq1, sq2, eps=0.0).item() == pytest.approx(0.0, abs=1e-6)


def test_rotated_w2_has_non_zero_grad_on_disjoint_tiny_boxes_and_is_finite_on_neg_size() -> None:
    b1 = torch.tensor([[10.0, 10.0, 8.0, 6.0, 0.2]], requires_grad=True)
    b2 = torch.tensor([[22.0, 10.0, 8.0, 6.0, 0.2]])  # 12 px gap -> RotatedIoU = 0
    d = rotated_w2_distance(b1, b2)
    assert d.item() == pytest.approx(12.0, abs=1e-3)
    d.sum().backward()
    assert b1.grad[0, 0].item() == pytest.approx(-1.0, abs=1e-3)

    bad = torch.tensor([[10.0, 10.0, -3.0, 0.0, 0.2]], requires_grad=True)
    d_bad = rotated_w2_distance(bad, b2)
    d_bad.sum().backward()
    assert torch.isfinite(d_bad).all() and torch.isfinite(bad.grad).all()


def test_zoom_aware_c_pair_scales_with_box_and_low_zoom_noise() -> None:
    small = torch.tensor([[0.0, 0.0, 10.0, 6.0, 0.0]])
    large = torch.tensor([[0.0, 0.0, 200.0, 100.0, 0.0]])
    # Without zoom telemetry (None or 0), pure box-adaptive scale invariance
    c_no_zoom = zoom_aware_c_pair(small, None, c0=0.5, sigma_screen=2.0)
    c_zero_zoom = zoom_aware_c_pair(small, torch.tensor([0.0]), c0=0.5, sigma_screen=2.0)
    assert torch.allclose(c_no_zoom, c_zero_zoom)
    assert c_no_zoom.item() == pytest.approx(0.5 * math.sqrt(60.0), rel=1e-5)

    # Low zoom (0.5x) widens C_pair substantially on a tiny 10x6 box, barely touches a 200x100 box
    c_small_hi = zoom_aware_c_pair(small, torch.tensor([4.0])).item()
    c_small_lo = zoom_aware_c_pair(small, torch.tensor([0.5])).item()
    assert c_small_lo > 2.0 * c_small_hi

    c_large_hi = zoom_aware_c_pair(large, torch.tensor([4.0])).item()
    c_large_lo = zoom_aware_c_pair(large, torch.tensor([0.5])).item()
    assert c_large_lo == pytest.approx(c_large_hi, rel=0.02)


def test_rnwd_triangle_inequality_halts_overshoot_past_human_box() -> None:
    """Once prediction crosses b_w past b_l, R-NWD margin saturates with ~0 gradient."""
    b_l = torch.tensor([[50.0, 40.0, 20.0, 10.0, 0.0]])
    b_w = torch.tensor([[60.0, 40.0, 20.0, 10.0, 0.0]])
    c_pair = zoom_aware_c_pair(b_w, None)

    # Prediction between b_l and b_w: positive gradient pushing toward b_w
    mid = torch.tensor([[55.0, 40.0, 20.0, 10.0, 0.0]], requires_grad=True)
    margin_mid = rnwd_log_prob(mid, b_w, c_pair) - rnwd_log_prob(mid, b_l, c_pair)
    margin_mid.sum().backward()
    assert mid.grad[0, 0].item() > 0.1

    # Prediction past b_w (at x = 75): triangle-inequality ceiling, gradient ~0
    past = torch.tensor([[75.0, 40.0, 20.0, 10.0, 0.0]], requires_grad=True)
    margin_past = rnwd_log_prob(past, b_w, c_pair) - rnwd_log_prob(past, b_l, c_pair)
    margin_past.sum().backward()
    assert abs(past.grad[0, 0].item()) < 1e-4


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
    gauss_kw = {k: v for k, v in GAUSS.items() if k not in ('loc_type', 'decoupled')}
    base = loc_log_prob(pred, align_to_prediction(target, pred), **gauss_kw)
    assert torch.allclose(
        loc_log_prob(pred, align_to_prediction(swapped_target, pred), **gauss_kw), base, atol=1e-4
    )
    assert torch.allclose(
        loc_log_prob(swapped_pred, align_to_prediction(target, swapped_pred), **gauss_kw),
        base,
        atol=1e-4,
    )
    shifted = pred + torch.tensor([0, 0, 0, 0, math.pi])
    assert torch.allclose(
        loc_log_prob(shifted, align_to_prediction(target, shifted), **gauss_kw), base, atol=1e-4
    )


@pytest.mark.parametrize('size_space', ['linear', 'log'])
def test_loc_log_prob_is_finite_for_non_positive_sizes(size_space: str) -> None:
    pred = torch.tensor([[[30.0, 30, -4.0, 0.0, 0.3]]], requires_grad=True)
    target = torch.tensor([[[32.0, 29, 20, 8, 0.4]]])
    value = loc_log_prob(pred, target, size_space=size_space)
    value.sum().backward()
    assert torch.isfinite(value).all() and torch.isfinite(pred.grad).all()
    if size_space == 'linear':
        assert pred.grad[0, 0, 2] > 0 and pred.grad[0, 0, 3] > 0


def test_huber_bounds_the_pull_of_a_far_prediction() -> None:
    target = torch.tensor([[[0.0, 0, 20, 10, 0]]])
    far = torch.tensor([[[500.0, 0, 20, 10, 0]]], requires_grad=True)
    loc_log_prob(far, target, huber_delta=3.0).sum().backward()
    scale = 0.1 * math.sqrt(200)
    assert far.grad[0, 0, 0] == pytest.approx(-3.0 / scale)


def test_delete_margin_is_classification_only_no_box_grad() -> None:
    """Bug 1 fix: deletions must never push predicted boxes sideways."""
    pairs = _pairs([PAIR_DELETE], [[0.0] * 5], [[50.0, 40, 20, 10, 0.2]])
    (z, boxes), (z_ref, boxes_ref) = _model(0), _model(1)
    z = z.clone().requires_grad_(True)
    boxes = boxes.clone().requires_grad_(True)
    margin = objectives.dpo_margin(
        pair_log_probs(z, boxes, pairs, boxes_ref),
        pair_log_probs(z_ref, boxes_ref, pairs, boxes_ref),
    )
    assert margin.item() == pytest.approx(-_wmean((z - z_ref)[0, :, 2]).item(), abs=1e-5)
    objectives.dpo(margin, pairs.weights, beta=0.3).backward()
    assert boxes.grad is None or boxes.grad.abs().sum().item() == 0.0
    assert z.grad[0, 0, 2].item() > 0  # pushes FP class logit down


def test_add_decoupled_margin_is_classification_only() -> None:
    """Bug 2 fix: decoupled additions carry no regression term that could starve recall."""
    pairs = _pairs([PAIR_ADD], [[50.0, 40, 20, 10, 0.2]], [[0.0] * 5])
    (z, boxes), (z_ref, boxes_ref) = _model(0), _model(1)
    stu = pair_log_probs(z, boxes, pairs, boxes_ref, decoupled=True)
    ref = pair_log_probs(z_ref, boxes_ref, pairs, boxes_ref, decoupled=True)
    expected = _wmean((z - z_ref)[0, :, 1])
    assert objectives.dpo_margin(stu, ref).item() == pytest.approx(expected.item(), abs=1e-5)
    assert stu.w_loc.abs().item() == 0 and stu.l_loc.abs().item() == 0


def test_relabel_exact_independent_bernoulli_symmetric_gradients() -> None:
    """Bug 3 fix: relabels push c_new up and c_old down with exact 1:1 gradient balance."""
    box = [50.0, 40, 20, 10, 0.2]
    pairs = _pairs([PAIR_RELABEL], [box], [box])
    z = torch.tensor([[[0.0, -2.0, 4.0], [0.0, -2.0, 4.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    z = z.requires_grad_(True)
    z_ref = z.detach().clone()
    _, boxes = _model(0)
    stu = pair_log_probs(z, boxes, pairs, boxes, decoupled=True)
    ref = pair_log_probs(z_ref, boxes, pairs, boxes, decoupled=True)
    margin = objectives.dpo_margin(stu, ref)
    assert margin.item() == pytest.approx(0.0, abs=1e-6)
    objectives.dpo(margin, pairs.weights, beta=0.3).backward()
    # Exact 1:1 symmetry even when c_old is confidently wrong (z_old = +4.0, p = 0.982)
    g_new = z.grad[0, 0, 1].item()
    g_old = z.grad[0, 0, 2].item()
    assert g_new < 0 and g_old > 0
    assert abs(g_new) == pytest.approx(abs(g_old), rel=1e-5)
    assert stu.w_loc.abs().item() == 0 and stu.l_loc.abs().item() == 0


def test_edit_decoupled_is_localization_only() -> None:
    """Bug 5 fix: edits carry zero classification gradient so QFL calibration stays intact."""
    b_w, b_l = [53.0, 41, 20, 10, 0.2], [50.0, 40, 20, 10, 0.2]
    pairs = _pairs([PAIR_EDIT], [b_w], [b_l])
    (z, boxes), (z_ref, boxes_ref) = _model(0), _model(1)
    z = z.clone().requires_grad_(True)
    boxes = boxes.clone().requires_grad_(True)
    stu = pair_log_probs(z, boxes, pairs, boxes_ref, decoupled=True, loc_type='rnwd')
    ref = pair_log_probs(z_ref, boxes_ref, pairs, boxes_ref, decoupled=True, loc_type='rnwd')
    loss = objectives.ipo(objectives.dpo_margin(stu, ref), pairs.weights, target_margin=0.5)
    loss.backward()
    assert z.grad is None or z.grad.abs().sum().item() == 0.0
    assert boxes.grad[0, :2].abs().sum().item() > 0


def test_legacy_gaussian_edit_projection_still_works() -> None:
    """Legacy Gaussian ablation matches (mu - mu_ref) . (b_w - b_l) / s^2 on translation."""
    b_w, b_l = [53.0, 41, 20, 10, 0.2], [50.0, 40, 20, 10, 0.2]
    pairs = _pairs([PAIR_EDIT], [b_w], [b_l])
    pairs.cls_l = pairs.cls_w.clone()  # same class edit
    (z, boxes), (z_ref, boxes_ref) = _model(0), _model(1)
    margin = objectives.dpo_margin(
        pair_log_probs(z, boxes, pairs, boxes_ref, **GAUSS),
        pair_log_probs(z_ref, boxes_ref, pairs, boxes_ref, **GAUSS),
    )
    scale2 = (0.1 * math.sqrt(200)) ** 2
    shift = (boxes - boxes_ref)[0, :, :2]
    expected = _wmean(shift @ torch.tensor([3.0, 1.0])) / scale2
    assert margin.item() == pytest.approx(expected.item(), rel=1e-4)
    same = pair_log_probs(z, boxes, pairs, boxes, **GAUSS)
    assert objectives.dpo_margin(same, same).abs().item() == 0


def test_padded_points_carry_no_weight() -> None:
    pairs = _pairs([PAIR_DELETE], [[0.0] * 5], [[50.0, 40, 20, 10, 0.2]])
    z, boxes = _model(0)
    base = pair_log_probs(z, boxes, pairs, boxes).l_cls
    pairs.pt_idx[0, 2] = 3
    assert torch.equal(pair_log_probs(z, boxes, pairs, boxes).l_cls, base)


def _terms(chosen: list[float], rejected: list[float]) -> PairTerms:
    c, r = torch.tensor(chosen, requires_grad=True), torch.tensor(rejected, requires_grad=True)
    return PairTerms(w_cls=c, w_loc=torch.zeros_like(c), l_cls=torch.zeros_like(r), l_loc=r)


def test_dpo_and_decoupled_ipo() -> None:
    """Bug 6 fix: IPO uses explicit target_margin independent of DPO beta."""
    margin = torch.tensor([-2.0, 0.0, 2.0], requires_grad=True)
    weight = torch.ones(3)
    assert objectives.dpo(margin[1:2], weight[:1], 0.5).item() == pytest.approx(math.log(2))
    objectives.dpo(margin, weight, 0.5).backward()
    assert (margin.grad < 0).all() and margin.grad[0] < margin.grad[2]

    target = torch.tensor([0.5], requires_grad=True)
    loss = objectives.ipo(target, torch.ones(1), target_margin=0.5)
    loss.backward()
    assert loss.item() == 0 and target.grad.item() == 0
    assert objectives.ipo(target + 1.0, torch.ones(1), target_margin=0.5).item() == pytest.approx(
        1.0
    )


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


def test_exact_bernoulli_kl_and_kto() -> None:
    z = torch.tensor([-2.0, 0.0, 3.0])
    assert objectives.exact_bernoulli_kl(z, z).abs().max().item() < 1e-6
    assert (objectives.exact_bernoulli_kl(z + 1.0, z) > 0).all()

    types = torch.tensor([PAIR_DELETE, PAIR_ADD])
    stu, ref = _terms([0.0, 0.0], [0.0, 0.0]), _terms([0.0, 0.0], [0.0, 0.0])
    loss = objectives.kto(
        stu, ref, types, torch.ones(2), beta=1.0, z0='exact_kl', kl_anchor=torch.tensor(0.2)
    )
    loss.backward()
    assert stu.w_cls.grad[0] == 0 and stu.w_cls.grad[1] < 0  # add up, delete no chosen
    assert stu.l_loc.grad[0] > 0 and stu.l_loc.grad[1] == 0  # delete down, add no rejected


@pytest.mark.parametrize('edit_loss_type', ['ipo', 'dpo'])
@pytest.mark.parametrize('unpaired_loss_type', ['kto', 'dpo'])
def test_decoupled_pref_losses_all_pair_types(edit_loss_type: str, unpaired_loss_type: str) -> None:
    b_w = [53.0, 41.0, 20.0, 10.0, 0.2]
    b_l = [50.0, 40.0, 20.0, 10.0, 0.1]
    pairs = _pairs(
        [PAIR_EDIT, PAIR_DELETE, PAIR_ADD, PAIR_RELABEL],
        [b_w, [0.0] * 5, b_w, b_w],
        [b_l, b_l, [0.0] * 5, b_w],
        zoom_edit=[2.0, 0.0, 0.0, 0.0],
    )
    z, boxes = _model(0)
    z_ref, boxes_ref = z.clone(), boxes.clone()
    z = z.clone().requires_grad_(True)
    boxes = boxes.clone().requires_grad_(True)

    out = objectives.decoupled_pref_losses(
        z,
        boxes,
        z_ref,
        boxes_ref,
        pairs,
        edit_loss_type=edit_loss_type,
        unpaired_loss_type=unpaired_loss_type,
    )
    assert out['pref_edit_chosen_drift'].abs().item() < 1e-6
    if unpaired_loss_type == 'kto':
        assert out['pref_kto_kl_z0'].abs().item() < 1e-6
    total = out['loss_pref_edit'] + out['loss_pref_cls']
    assert torch.isfinite(total)
    total.backward()
    assert boxes.grad[0, :2].abs().sum().item() > 0
    assert z.grad[0, :2].abs().sum().item() > 0


def test_rnwd_sft_loss_supplies_grad_on_disjoint_tiny_boxes() -> None:
    pred = torch.tensor([[10.0, 10.0, 8.0, 6.0, 0.2]], requires_grad=True)
    tgt = torch.tensor([[22.0, 10.0, 8.0, 6.0, 0.2]])
    loss = objectives.rnwd_sft_loss(pred, tgt, torch.ones(1))
    assert 0.0 < loss.item() < 1.0
    loss.backward()
    assert pred.grad[0, 0].item() < 0  # pulls pred x toward tgt x


def test_bernoulli_kl() -> None:
    ref = torch.randn((2, 5, 3), generator=torch.Generator().manual_seed(0))
    mask = torch.ones((2, 5), dtype=torch.bool)
    assert objectives.bernoulli_kl(ref, ref, mask).item() == pytest.approx(0, abs=1e-6)
    assert objectives.bernoulli_kl(ref + 1, ref, mask).item() > 0
    moved = ref.clone()
    moved[0, 0] += 5
    mask[0, 0] = False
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
    assert (logits.grad[0, 2:, 1] < 0).all()
    assert (logits.grad[0, :2, 2] > 0).all()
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
    grad = logits.grad.max(1).values
    low = logits.grad.min(1).values
    assert low[0] < 0
    assert grad[1] > grad[2] > 0
    assert boxes.grad[0].abs().sum() > 0 and boxes.grad[2].abs().sum() == 0

    logits.grad = None
    _, no_penalty = objectives.rwr(
        logits, boxes, *args, noise=0.05, fp_penalty=0.0, del_penalty=0.0, generator=gen
    )
    no_penalty.backward()
    assert logits.grad[1:].abs().sum() == 0
