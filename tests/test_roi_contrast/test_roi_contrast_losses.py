# Copyright (c) OpenMMLab. All rights reserved.
"""The contrastive losses of mmrotate.roi_contrast against plain-loop references."""

import math

import pytest
import torch
import torch.nn.functional as F

from mmrotate.roi_contrast import (
    CrossBatchMemory,
    class_averaged_supcon,
    class_cosines,
    effective_rank,
    instance_info_nce,
)

TAU = 0.1


def _data(n: int = 14, m: int = 6, seed: int = 0) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    z = F.normalize(torch.randn(n, 8, generator=g), dim=1)
    mem = F.normalize(torch.randn(m, 8, generator=g), dim=1)
    inst = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 5, 6, 6, 7])[:n]
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 1, 0, 0, 3])[:n]
    mem_labels = torch.tensor([0, 1, 1, 2, 4, 0])[:m]
    weights = torch.rand(n, generator=g) * 0.3 + 0.7
    return z, mem, inst, labels, mem_labels, weights


def ref_info_nce(z, inst, weights, mem) -> float:  # noqa: ANN001
    cand = z if mem is None else torch.cat([z, mem])
    total, norm = 0.0, 0.0
    for i in range(len(z)):
        pos = [j for j in range(len(z)) if j != i and inst[j] == inst[i]]
        if not pos:
            continue
        denom = sum(math.exp(float(z[i] @ cand[a]) / TAU) for a in range(len(cand)) if a != i)
        loss = -sum(float(z[i] @ z[j]) / TAU - math.log(denom) for j in pos) / len(pos)
        total += float(weights[i]) * loss
        norm += float(weights[i])
    return total / norm


def ref_supcon(z, labels, weights, mem, mem_labels, averaging: bool) -> float:  # noqa: ANN001
    cand = z if mem is None else torch.cat([z, mem])
    cand_labels = labels if mem is None else torch.cat([labels, mem_labels])
    total, norm = 0.0, 0.0
    for i in range(len(z)):
        if labels[i] < 0:
            continue
        others = [a for a in range(len(cand)) if a != i and cand_labels[a] >= 0]
        pos = [a for a in others if cand_labels[a] == labels[i]]
        if not pos:
            continue
        denom = 0.0
        for c in {int(cand_labels[a]) for a in others}:
            members = [a for a in others if cand_labels[a] == c]
            s = sum(math.exp(float(z[i] @ cand[a]) / TAU) for a in members)
            denom += s / len(members) if averaging else s
        loss = -sum(float(z[i] @ cand[a]) / TAU - math.log(denom) for a in pos) / len(pos)
        total += float(weights[i]) * loss
        norm += float(weights[i])
    return total / norm


@pytest.mark.parametrize('with_memory', [False, True])
def test_info_nce_is_the_reference(with_memory: bool) -> None:
    z, mem, inst, _, _, weights = _data()
    mem = mem if with_memory else None
    got = instance_info_nce(z, inst, weights, TAU, mem)
    assert float(got) == pytest.approx(ref_info_nce(z, inst, weights, mem), rel=1e-5)
    plain = instance_info_nce(z, inst, None, TAU, mem)
    assert float(plain) == pytest.approx(ref_info_nce(z, inst, torch.ones(14), mem), rel=1e-5)


@pytest.mark.parametrize('with_memory', [False, True])
@pytest.mark.parametrize('averaging', [False, True])
@pytest.mark.parametrize('held_out', [False, True])
def test_supcon_is_the_reference(with_memory: bool, averaging: bool, held_out: bool) -> None:
    z, mem, _, labels, mem_labels, weights = _data()
    if held_out:  # class 1 has no label here: no anchor, no positive, no negative
        labels = labels.masked_fill(labels == 1, -1)
        mem_labels = mem_labels.masked_fill(mem_labels == 1, -1)
    mem, mem_labels = (mem, mem_labels) if with_memory else (None, None)
    got = class_averaged_supcon(z, labels, weights, TAU, mem, mem_labels, class_averaging=averaging)
    want = ref_supcon(z, labels, weights, mem, mem_labels, averaging)
    assert float(got) == pytest.approx(want, rel=1e-5)


def test_class_averaging_takes_the_crowd_out_of_the_denominator() -> None:
    """Ten times as many boxes of another class do not move the class-averaged loss."""
    z, _, _, labels, _, _ = _data()
    crowd = z[labels == 1].repeat(9, 1)  # every member of class 1, nine more times
    crowd_labels = torch.full((len(crowd),), 1)
    w = (labels == 2).float()
    for averaging, moves in ((True, False), (False, True)):
        base = class_averaged_supcon(z, labels, w, TAU, class_averaging=averaging)
        more = class_averaged_supcon(
            z, labels, w, TAU, crowd, crowd_labels, class_averaging=averaging
        )
        assert (abs(float(more) - float(base)) > 1e-4) == moves


def test_degenerate_batches_give_a_finite_zero_with_a_graph() -> None:
    z = F.normalize(torch.randn(4, 8), dim=1).requires_grad_()
    # No two embeddings share an object, a class, or have a class at all.
    for loss in (
        instance_info_nce(z, torch.arange(4)),
        class_averaged_supcon(z, torch.arange(4)),
        class_averaged_supcon(z, torch.full((4,), -1)),
        instance_info_nce(z[:1], torch.zeros(1).long()),
        class_averaged_supcon(z[:1], torch.zeros(1).long()),
    ):
        assert float(loss) == 0.0
        loss.backward()
        assert torch.isfinite(z.grad).all()


def test_losses_fall_when_positives_align() -> None:
    torch.manual_seed(0)
    inst = torch.arange(6).repeat_interleave(2)
    labels = inst // 2
    spread = F.normalize(torch.randn(12, 8), dim=1)
    centres = F.normalize(torch.randn(6, 8), dim=1)
    tight = F.normalize(centres[inst] + 0.01 * torch.randn(12, 8), dim=1)
    assert instance_info_nce(tight, inst) < instance_info_nce(spread, inst)
    class_centres = F.normalize(torch.randn(3, 8), dim=1)
    by_class = F.normalize(class_centres[labels] + 0.01 * torch.randn(12, 8), dim=1)
    assert class_averaged_supcon(by_class, labels) < class_averaged_supcon(spread, labels)


def test_diagnostics() -> None:
    torch.manual_seed(0)
    one_direction = torch.randn(1, 16).repeat(32, 1) + 1e-4 * torch.randn(32, 16)
    assert float(effective_rank(torch.randn(256, 16))) > 12
    assert float(effective_rank(torch.outer(torch.randn(32), torch.randn(16)))) < 1.1
    assert float(effective_rank(one_direction)) < 16
    x = F.normalize(torch.tensor([[1.0, 0], [1, 0.1], [0, 1], [0.1, 1]]), dim=1)
    same, other = class_cosines(x, torch.tensor([0, 0, 1, 1]))
    assert float(same) > 0.99 and float(other) < 0.2
    same, other = class_cosines(x, torch.tensor([0, 1, -1, -1]))
    assert torch.isnan(same) and float(other) > 0.99


def test_memory_is_a_ring_that_waits() -> None:
    import copy

    mem = CrossBatchMemory(size=5, start_iter=2)
    z = F.normalize(torch.randn(3, 4), dim=1).requires_grad_()
    mem.write(z, torch.tensor([0, 1, 2]))
    assert mem.read() == (None, None) and len(mem) == 3  # still warming up
    mem.write(z * 2, torch.tensor([3, 4, 5]))
    got, labels = mem.read()
    assert got.shape == (5, 4) and not got.requires_grad
    assert sorted(labels.tolist()) == [1, 2, 3, 4, 5]  # the oldest entry was overwritten
    mem.write(torch.randn(9, 4), torch.arange(9))  # more than it holds: the last five
    assert sorted(mem.read()[1].tolist()) == [4, 5, 6, 7, 8]
    assert len(copy.deepcopy(mem)) == 0  # the EMA copy of a model starts empty
    off = CrossBatchMemory(size=0, start_iter=0)
    off.write(z, torch.tensor([0, 1, 2]))
    assert off.read() == (None, None)
