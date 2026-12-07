# Copyright (c) OpenMMLab. All rights reserved.
"""Batched linear assignment: the vendored Triton kernel on GPU, SciPy elsewhere.

The dispatch follows ``torch_linear_assignment/assignment.py`` of
https://github.com/Borda/torch-hungarian (Apache-2.0), reduced to what the
assigner needs. The kernel itself is ``lsa_triton.py``, copied verbatim from
that repository, so the package does not have to be installed.
"""

from __future__ import annotations

import functools
import re
from types import ModuleType

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

SOLVERS = ('auto', 'triton', 'scipy')
# The kernel keeps one cost row in a single program (``BLOCK_N = next_pow2(C)``
# lanes), so very wide problems are left to SciPy.
DEFAULT_MAX_TRITON_COLS = 8192
# Below these a single SciPy solve on the host beats the kernel launch
# (tools/aitod_nwd/hungarian_benchmark.py on an RTX 3090: 16 problems of 8 x 64
# break even; one 64 x 1024 problem is 0.2 ms with SciPy, 0.6 ms with Triton;
# one 1024 x 8192 problem is 46 ms against 29 ms).
MIN_TRITON_BATCH = 16
MIN_TRITON_ROWS = 256


@functools.cache
def _triton_module() -> ModuleType | None:
    """The vendored kernel module, or None when Triton cannot be imported."""
    version = re.match(r'(\d+)\.(\d+)', torch.__version__)
    if version is None or tuple(map(int, version.groups())) < (2, 4):
        return None
    try:
        from . import lsa_triton
    except ImportError:
        return None
    return lsa_triton


def triton_available(device: torch.device | str) -> bool:
    """Whether the Triton kernel can run on ``device`` (CUDA, compute capability >= 8.0)."""
    device = torch.device(device)
    if device.type != 'cuda' or not torch.cuda.is_available() or torch.version.cuda is None:
        return False
    return torch.cuda.get_device_capability(device) >= (8, 0) and _triton_module() is not None


def _scipy_lsa(cost: Tensor) -> Tensor:
    """Solve each problem of a ``(B, R, C)`` batch with SciPy on the host."""
    host = cost.detach().float().cpu().numpy()
    out = np.full(host.shape[:2], -1, dtype=np.int64)
    for b in range(host.shape[0]):
        rows, cols = linear_sum_assignment(host[b])
        out[b, rows] = cols
    return torch.from_numpy(out).to(cost.device)


def _triton_lsa(cost: Tensor) -> Tensor:
    module = _triton_module()
    assert module is not None
    with torch.cuda.device(cost.device):
        return module.batch_linear_assignment(cost.float().contiguous())


def use_triton(
    cost: Tensor, solver: str = 'auto', max_triton_cols: int = DEFAULT_MAX_TRITON_COLS
) -> bool:
    """Which backend :func:`batch_lsa` picks for ``cost``."""
    if solver not in SOLVERS:
        raise ValueError(f'solver must be one of {SOLVERS}, got {solver!r}')
    if solver == 'scipy':
        return False
    available = triton_available(cost.device)
    if solver == 'triton':
        if not available:
            raise RuntimeError('solver="triton" needs a CUDA tensor on a GPU with cc >= 8.0')
        return True
    B, R, C = cost.shape
    big_enough = B >= MIN_TRITON_BATCH or min(R, C) >= MIN_TRITON_ROWS
    return available and big_enough and max(R, C) <= max_triton_cols


def batch_lsa(
    cost: Tensor, solver: str = 'auto', max_triton_cols: int = DEFAULT_MAX_TRITON_COLS
) -> Tensor:
    """Minimum-cost assignment of a batch of rectangular problems.

    Args:
        cost (Tensor): ``(B, R, C)`` costs. ``+inf`` marks a forbidden pair;
            every problem must have a matching of ``min(R, C)`` finite pairs.
        solver (str): ``'auto'`` (Triton for CUDA tensors on cc >= 8.0 GPUs
            when the batch is large enough to pay for the launch, at least
            ``MIN_TRITON_BATCH`` problems or ``MIN_TRITON_ROWS`` rows, and
            ``max(R, C) <= max_triton_cols``; otherwise SciPy),
            ``'triton'`` or ``'scipy'``.
        max_triton_cols (int): Widest problem sent to Triton by ``'auto'``.

    Returns:
        Tensor: ``(B, R)`` long, the column of every row, or -1 if unmatched.
    """
    if cost.ndim != 3:
        raise ValueError(f'cost must be (B, R, C), got {tuple(cost.shape)}')
    B, R, C = cost.shape
    if B == 0 or R == 0 or C == 0:
        return torch.full((B, R), -1, dtype=torch.long, device=cost.device)
    if use_triton(cost, solver, max_triton_cols):
        return _triton_lsa(cost)
    return _scipy_lsa(cost)
