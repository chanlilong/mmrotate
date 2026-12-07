# Copyright (c) OpenMMLab. All rights reserved.
"""The batched LSA dispatcher and the vendored Triton kernel agree with SciPy."""

import numpy as np
import pytest
import torch
from scipy.optimize import linear_sum_assignment

from mmrotate.models.task_modules.fast_hungarian.lsa import batch_lsa, triton_available, use_triton

CUDA_TRITON = torch.cuda.is_available() and triton_available('cuda')


def total(cost: torch.Tensor, col: torch.Tensor) -> np.ndarray:
    """Total cost per problem of an assignment (rows with col -1 skipped)."""
    out = []
    for b in range(cost.size(0)):
        rows = (col[b] >= 0).nonzero().squeeze(1)
        out.append(float(cost[b, rows, col[b, rows]].double().sum()))
    return np.array(out)


def scipy_total(cost: torch.Tensor) -> np.ndarray:
    out = []
    for c in cost.double().cpu().numpy():
        r, k = linear_sum_assignment(c)
        out.append(c[r, k].sum())
    return np.array(out)


def random_costs(b: int, r: int, c: int, forbid: float = 0.0, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    cost = torch.rand(b, r, c, generator=g) * 10
    if forbid:
        mask = torch.rand(b, r, c, generator=g) < forbid
        # keep a guaranteed feasible diagonal
        idx = torch.arange(min(r, c))
        mask[:, idx, idx] = False
        cost[mask] = float('inf')
    return cost


@pytest.mark.parametrize('shape', [(3, 5, 9), (2, 9, 5), (4, 7, 7), (1, 1, 1)])
def test_scipy_backend_is_optimal(shape: tuple[int, int, int]) -> None:
    cost = random_costs(*shape, forbid=0.3)
    col = batch_lsa(cost, solver='scipy')
    assert col.shape == shape[:2]
    np.testing.assert_allclose(total(cost, col), scipy_total(cost), rtol=1e-6)
    matched = (col >= 0).sum(1)
    assert (matched == min(shape[1], shape[2])).all()
    for b in range(shape[0]):  # one-to-one
        c = col[b][col[b] >= 0]
        assert c.unique().numel() == c.numel()


def test_empty_and_dispatch() -> None:
    assert batch_lsa(torch.zeros(2, 0, 3)).shape == (2, 0)
    assert (batch_lsa(torch.zeros(2, 3, 0)) == -1).all()
    assert not use_triton(torch.zeros(1, 3, 3), 'auto')  # CPU tensor
    with pytest.raises(ValueError):
        batch_lsa(torch.zeros(3, 3))
    with pytest.raises(ValueError):
        use_triton(torch.zeros(1, 3, 3), 'gpu')
    with pytest.raises(RuntimeError):
        use_triton(torch.zeros(1, 3, 3), 'triton')


@pytest.mark.skipif(not CUDA_TRITON, reason='needs CUDA with cc >= 8.0 and Triton')
@pytest.mark.parametrize(
    'shape,forbid',
    [((8, 20, 60), 0.0), ((8, 60, 20), 0.0), ((5, 33, 33), 0.5), ((3, 150, 700), 0.8)],
)
def test_triton_kernel_matches_scipy(shape: tuple[int, int, int], forbid: float) -> None:
    cost = random_costs(*shape, forbid=forbid, seed=1).cuda()
    col = batch_lsa(cost, solver='triton')
    assert col.device.type == 'cuda'
    np.testing.assert_allclose(total(cost, col), scipy_total(cost), rtol=1e-5)


@pytest.mark.skipif(not CUDA_TRITON, reason='needs CUDA with cc >= 8.0 and Triton')
def test_auto_dispatch_thresholds() -> None:
    assert not use_triton(torch.zeros(1, 8, 64, device='cuda'))  # one small problem: SciPy
    assert use_triton(torch.zeros(16, 8, 64, device='cuda'))  # a batch: Triton
    assert use_triton(torch.zeros(1, 512, 2048, device='cuda'))  # one big problem: Triton
    assert not use_triton(torch.zeros(1, 512, 20000, device='cuda'))  # too wide for one program
    assert not use_triton(torch.zeros(16, 8, 64, device='cuda'), 'scipy')


@pytest.mark.skipif(not CUDA_TRITON, reason='needs CUDA with cc >= 8.0 and Triton')
def test_triton_with_dummy_columns() -> None:
    """The padding the assigner uses: forbidden real pairs plus large dummy columns."""
    r, c = 6, 4  # more rows than real columns: two rows must take dummies
    cost = torch.full((2, r, c + r), float('inf'))
    cost[:, :, :c] = random_costs(2, r, c, seed=3)
    cost[:, :, c:] = 1e4
    cost[1, 2:, :] = float('inf')  # rows 2.. of problem 1 have no real candidate
    cost[1, 2:, c:] = 1e4
    gpu = batch_lsa(cost.cuda(), solver='triton').cpu()
    np.testing.assert_allclose(total(cost, gpu), scipy_total(cost), rtol=1e-6)
    assert ((gpu[0] < c).sum()) == c  # every real column used
    assert ((gpu[1] < c).sum()) == 2
