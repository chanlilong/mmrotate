# Copyright (c) OpenMMLab. All rights reserved.
"""One-to-one (or one-to-few) matching on a pruned cost matrix.

Each GT keeps ``K`` candidate priors with their costs, a ``(G, K)`` matrix
instead of the dense ``(G, num_priors)`` one. With ``match_times = t`` every GT
is replicated into ``t`` rows that must take distinct priors.

**Why top-1 plus a repair is exact.** Let every row take its cheapest
candidate (for a GT with ``t`` rows, its ``t`` cheapest). If no prior is
taken twice, every row sits at its minimum and the columns are distinct, so
no assignment is cheaper. Otherwise let ``S`` be the GTs of the colliding rows
and grow it until no GT outside ``S`` has chosen a prior among the candidates
of ``S`` (``cand(S)``). The rows of ``S`` can only use ``cand(S)``, so their
total is at least the optimum of the sub-problem ``S x cand(S)``; every other
row costs at least its minimum. Solving that sub-problem and keeping the other
rows at their minimum reaches both bounds at once, and the two parts use
disjoint priors, so the result is optimal for the whole pruned matrix. ``S``
splits further into independent connected components (GTs linked by shared
candidates), which are solved as one padded batch.

A GT that cannot be matched (a component with more rows than candidates)
takes a dummy column of large cost and is reported as starved: the dummy
columns keep every problem feasible and make the solver prefer matching as
many rows as possible.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch import Tensor

from .lsa import DEFAULT_MAX_TRITON_COLS, batch_lsa

REPAIRS = ('lsa', 'pruned', 'none')


def bucket(n: int, minimum: int = 4) -> int:
    """``n`` rounded up to a power of two (at least ``minimum``)."""
    return max(minimum, 1 << max(0, int(n) - 1).bit_length())


def initial_choice(cost: Tensor, times: int) -> tuple[Tensor, Tensor]:
    """The ``times`` cheapest candidates of every GT.

    Args:
        cost (Tensor): ``(G, K)`` costs, ``+inf`` for invalid candidates.
        times (int): Rows per GT.

    Returns:
        tuple[Tensor, Tensor]: ``(G, times)`` candidate slots (indices into
        ``K``) and their costs.
    """
    t = min(times, cost.size(1))
    choice_cost, slot = cost.topk(t, dim=1, largest=False)
    return slot, choice_cost


def collisions(prior_of_row: Tensor, valid: Tensor, num_priors: int) -> Tensor:
    """Rows whose prior is also the choice of another row."""
    count = torch.bincount(prior_of_row[valid], minlength=num_priors)
    return valid & (count[prior_of_row] > 1)


def closure(cand: Tensor, gt_of_row: Tensor, prior_of_row: Tensor, seed_gts: Tensor) -> Tensor:
    """GTs whose rows must be re-solved together (see the module docstring).

    Args:
        cand (Tensor): ``(G, K)`` candidate prior indices (-1: invalid).
        gt_of_row (Tensor): ``(R,)`` GT of every row.
        prior_of_row (Tensor): ``(R,)`` chosen prior of every row (-1: none).
        seed_gts (Tensor): ``(G,)`` bool, GTs in a collision.

    Returns:
        Tensor: ``(G,)`` bool mask of ``S``.
    """
    num_priors = int(max(cand.max().item(), prior_of_row.max().item())) + 1
    in_s = seed_gts.clone()
    while True:
        s_priors = torch.zeros(num_priors + 1, dtype=torch.bool, device=cand.device)
        c = cand[in_s].flatten()
        s_priors[c[c >= 0]] = True
        hit = (prior_of_row >= 0) & s_priors[prior_of_row.clamp(min=0)]
        grown = in_s.clone()
        grown[gt_of_row[hit]] = True
        if torch.equal(grown, in_s):
            return in_s
        in_s = grown


def components(cand: Tensor, gts: Tensor) -> list[Tensor]:
    """Split ``gts`` into groups of GTs linked by shared candidate priors."""
    if gts.numel() == 0:
        return []
    sub = cand[gts].cpu().numpy()
    g_idx, k_idx = np.nonzero(sub >= 0)
    priors, col = np.unique(sub[g_idx, k_idx], return_inverse=True)
    n_g = len(gts)
    graph = coo_matrix(
        (np.ones(len(g_idx), dtype=np.int8), (g_idx, n_g + col)),
        shape=(n_g + len(priors), n_g + len(priors)),
    )
    _, label = connected_components(graph, directed=False)
    gt_label = torch.from_numpy(label[:n_g]).to(gts.device)
    return [gts[gt_label == lab] for lab in torch.unique(gt_label)]


def solve_groups(
    cost: Tensor,
    cand: Tensor,
    groups: list[Tensor],
    times: int,
    solver: str = 'auto',
    max_triton_cols: int = DEFAULT_MAX_TRITON_COLS,
) -> tuple[Tensor, Tensor]:
    """Exact assignment of every group of GTs over its own candidates, in one batch.

    Every group becomes a problem of ``len(group) * times`` rows and the
    group's distinct candidate priors as columns (``+inf`` where a prior is not
    a candidate of the row's GT), plus one dummy column per row of cost
    ``big``. Problems are padded to a common shape and solved by one
    :func:`batch_lsa` call.

    Returns:
        tuple[Tensor, Tensor]: matched ``(gt, prior)`` pairs.
    """
    device = cost.device
    finite = cost[torch.isfinite(cost)]
    if not groups or finite.numel() == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty
    # Larger than any total of real costs in a problem: an extra matched row
    # always beats a cheaper assignment with fewer rows.
    max_rows = max(len(g) for g in groups) * times
    big = float((finite.abs().max() + 1) * 2 * max_rows)

    probs = []
    for g in groups:
        c = cand[g]
        priors = torch.unique(c[c >= 0])
        # local column of every (GT, slot) candidate
        local = torch.searchsorted(priors, c.clamp(min=0))
        rows = torch.arange(len(g), device=device).repeat_interleave(times)
        probs.append((g, priors, local, c >= 0, rows))
    # Shapes are rounded up to powers of two: the Triton kernel is compiled per
    # (rows, columns), so exact shapes would recompile for almost every image.
    R = bucket(max_rows)
    Cmax = bucket(max(len(p[1]) for p in probs))
    W = Cmax + R  # real columns, then dummies
    batch = torch.full((len(probs), R, W), float('inf'), device=device)
    batch[:, :, Cmax:] = big
    for b, (g, _, local, valid, rows) in enumerate(probs):
        block = torch.full((len(g), Cmax), float('inf'), device=device)
        gi = torch.arange(len(g), device=device)[:, None].expand_as(local)
        block[gi[valid], local[valid]] = cost[g][valid].float()
        batch[b, : len(rows), :Cmax] = block[rows]
    col = batch_lsa(batch, solver, max_triton_cols)

    gts, priors_out = [], []
    for b, (g, priors, _, _, rows) in enumerate(probs):
        c = col[b, : len(rows)]
        real = (c >= 0) & (c < len(priors))
        gts.append(g[rows[real]])
        priors_out.append(priors[c[real]])
    return torch.cat(gts), torch.cat(priors_out)


def match(
    cost: Tensor,
    cand: Tensor,
    num_priors: int,
    times: int = 1,
    repair: str = 'lsa',
    solver: str = 'auto',
    max_triton_cols: int = DEFAULT_MAX_TRITON_COLS,
) -> tuple[Tensor, Tensor, dict]:
    """Assign every GT ``times`` distinct priors at minimum total cost.

    Args:
        cost (Tensor): ``(G, K)`` costs of the candidates (``+inf``: invalid).
        cand (Tensor): ``(G, K)`` candidate prior indices (-1: invalid).
        num_priors (int): Number of priors.
        times (int): Priors per GT (1: one-to-one).
        repair (str): ``'lsa'`` (exact, re-solves only the collisions),
            ``'pruned'`` (exact, one solve over all GTs) or ``'none'``
            (MinCost: a prior claimed twice goes to the cheaper row, the
            other row stays unmatched).
        solver (str): see :func:`batch_lsa`.
        max_triton_cols (int): see :func:`batch_lsa`.

    Returns:
        tuple: matched ``gt`` and ``prior`` indices (1D, same length) and a
        stats dict (``collided_rows``, ``repaired_gts``, ``groups``,
        ``starved_rows``).
    """
    if repair not in REPAIRS:
        raise ValueError(f'repair must be one of {REPAIRS}, got {repair!r}')
    device = cost.device
    G = cost.size(0)
    cost = torch.where(cand >= 0, cost, cost.new_tensor(float('inf')))
    stats = dict(collided_rows=0, repaired_gts=0, groups=0, starved_rows=0)
    if G == 0 or cost.size(1) == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        stats['starved_rows'] = G * times
        return empty, empty, stats

    slot, choice_cost = initial_choice(cost, times)
    t = slot.size(1)
    gt_of_row = torch.arange(G, device=device).repeat_interleave(t)
    prior_of_row = cand.gather(1, slot).flatten()
    valid = torch.isfinite(choice_cost).flatten() & (prior_of_row >= 0)
    prior_of_row = torch.where(valid, prior_of_row, -1)
    hit = collisions(prior_of_row.clamp(min=0), valid, num_priors)
    stats['collided_rows'] = int(hit.sum())

    if repair == 'none':
        row_cost = choice_cost.flatten()
        best = torch.full((num_priors,), float('inf'), device=device)
        best.scatter_reduce_(0, prior_of_row[valid], row_cost[valid], reduce='amin')
        keep = valid & (row_cost == best[prior_of_row.clamp(min=0)])
        # exact cost ties: keep the first row per prior
        keep_idx = keep.nonzero().squeeze(1)
        first = torch.full((num_priors,), keep_idx.numel(), dtype=torch.long, device=device)
        pos = torch.arange(keep_idx.numel(), device=device)
        first.scatter_reduce_(0, prior_of_row[keep_idx], pos, reduce='amin')
        keep_idx = keep_idx[first[prior_of_row[keep_idx]] == pos]
        stats['starved_rows'] = G * times - keep_idx.numel()
        return gt_of_row[keep_idx], prior_of_row[keep_idx], stats

    if repair == 'pruned':
        in_s = torch.ones(G, dtype=torch.bool, device=device)
    else:
        seed = torch.zeros(G, dtype=torch.bool, device=device)
        seed[gt_of_row[hit]] = True
        # rows without a valid choice, and GTs with fewer candidates than
        # ``times``, also go to the solver (it reports them as starved)
        seed[gt_of_row[~valid]] = True
        if t < times:
            seed[:] = True
        in_s = closure(cand, gt_of_row, prior_of_row, seed) if seed.any() else seed
    stats['repaired_gts'] = int(in_s.sum())

    keep = valid & ~in_s[gt_of_row]
    gts, priors = [gt_of_row[keep]], [prior_of_row[keep]]
    if in_s.any():
        groups = components(cand, in_s.nonzero().squeeze(1))
        stats['groups'] = len(groups)
        g2, p2 = solve_groups(cost, cand, groups, times, solver, max_triton_cols)
        gts.append(g2)
        priors.append(p2)
    gts_t, priors_t = torch.cat(gts), torch.cat(priors)
    stats['starved_rows'] = G * times - gts_t.numel()
    return gts_t, priors_t, stats
