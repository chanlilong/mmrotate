# Copyright (c) OpenMMLab. All rights reserved.
"""Rotated RoI pooling of mmrotate.roi_contrast against qgis_annotations' pooling."""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mmrotate.roi_contrast import RotatedRoIGeM, grid_cells
from mmrotate.roi_contrast.roi_pool import MIN_BIN_FRAC


def qgis_pool(aligned: np.ndarray, frac: np.ndarray, mode: str, p: float = 3.0) -> np.ndarray:
    """qgis_annotations ``shared/annot_geom/roialign.py::pool`` (commit 27d09e5), in numpy.

    ``aligned`` ``[N, R*R, D]`` bins, ``frac`` ``[N, R*R]`` share of each bin on the grid.
    """
    eps = 1e-6
    a, fr = aligned.astype(np.float64), frac.astype(np.float64)
    use = fr >= MIN_BIN_FRAC
    w = np.where(use, fr, 0.0)
    vals = a / np.where(use, fr, 1.0)[..., None]
    wsum = w.sum(axis=1)
    safe = np.where(wsum > 0, wsum, 1.0)[:, None]
    if mode == 'mean':
        v = (vals * w[..., None]).sum(axis=1) / safe
    elif mode == 'max':
        v = np.where(use[..., None], vals, -np.inf).max(axis=1)
        v = np.where(np.isfinite(v), v, 0.0)
    else:
        c = np.maximum(vals, eps) ** p
        v = ((c * w[..., None]).sum(axis=1) / safe) ** (1.0 / p)
    v[wsum <= 0] = 0.0
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(norm > 0, v / np.where(norm > 0, norm, 1.0), 0.0)


def _cells(seed: int = 0, size: tuple[int, int] = (40, 48)) -> torch.Tensor:
    torch.manual_seed(seed)
    return F.normalize(torch.rand(2, 16, *size), dim=1)


ROIS = torch.tensor(
    [
        [0, 60.0, 50, 30, 12, 0.4],
        [1, 100.0, 80, 14, 9, -1.1],
        [0, 20.0, 120, 48, 20, 1.5],
        [1, 2.0, 3, 16, 10, 0.2],  # half off the grid
        [0, 400.0, 400, 10, 10, 0.0],  # all of it off the grid
    ]
)


@pytest.mark.parametrize('pooling', ['gem', 'mean', 'max'])
@pytest.mark.parametrize('stride', [4, 8])
def test_pool_is_qgis_pool(pooling: str, stride: int) -> None:
    cells = _cells()
    layer = RotatedRoIGeM(pooling=pooling, p=2.5)
    bins, frac = layer.align(cells, ROIS, stride)
    assert bins.shape == (5, 49, 16) and frac.shape == (5, 49)
    got = layer(cells, ROIS, stride)
    want = qgis_pool(bins.numpy(), frac.numpy(), pooling, p=2.5)
    assert np.allclose(got.detach().numpy(), want, atol=1e-5)
    assert torch.allclose(got[:4].norm(dim=1), torch.ones(4), atol=1e-5)
    assert (got[4] == 0).all()  # nothing of the box is on the grid
    assert 0.2 < float(frac[3].mean()) < 0.95  # partly on the grid


def test_gem_with_p_one_is_the_mean_and_large_p_nears_the_max() -> None:
    cells = _cells(1)
    mean = RotatedRoIGeM(pooling='mean')(cells, ROIS[:3], 4)
    assert torch.allclose(RotatedRoIGeM(pooling='gem', p=1.0)(cells, ROIS[:3], 4), mean, atol=1e-5)
    peak = RotatedRoIGeM(pooling='max')(cells, ROIS[:3], 4)
    near = RotatedRoIGeM(pooling='gem', p=40.0)(cells, ROIS[:3], 4)
    assert (near * peak).sum(dim=1).min() > 0.995
    # The exponent never goes under 1, whatever the optimizer does to it.
    layer = RotatedRoIGeM(p=0.2)
    assert float(layer.exponent) == 1.0


@pytest.mark.parametrize('pooling', ['gem', 'mean'])
def test_half_turn_and_side_swap_leave_the_vector_alone(pooling: str) -> None:
    """The bins of a box at theta + 180 degrees, or with w and h swapped at theta + 90,
    are the same bins in another order: no flip test-time augmentation is needed."""
    cells = _cells(2)
    layer = RotatedRoIGeM(pooling=pooling)
    base = layer(cells, ROIS[:3], 4)
    turned = ROIS[:3].clone()
    turned[:, 5] += math.pi
    assert torch.allclose(layer(cells, turned, 4), base, atol=1e-4)
    swapped = ROIS[:3].clone()
    swapped[:, [3, 4]] = swapped[:, [4, 3]]
    swapped[:, 5] += math.pi / 2
    assert torch.allclose(layer(cells, swapped, 4), base, atol=1e-4)


def test_gradients_reach_the_cells_and_the_exponent() -> None:
    cells = _cells(3).requires_grad_()
    layer = RotatedRoIGeM()
    out = layer(cells, ROIS[:3], 4)
    (out * torch.arange(16.0)).sum().backward()
    assert torch.isfinite(cells.grad).all() and cells.grad.abs().sum() > 0
    assert layer.p.grad is not None and torch.isfinite(layer.p.grad)
    assert not RotatedRoIGeM(learn_p=False).p.requires_grad
    assert layer(cells, ROIS[:0], 4).shape == (0, 16)
    with pytest.raises(ValueError, match='pooling'):
        RotatedRoIGeM(pooling='sum')


def test_a_permuted_grid_pools_like_a_contiguous_one() -> None:
    """A grid that arrives ``[h, w, D]`` and is permuted is not contiguous; mmcv's op
    would read its memory in the wrong order."""
    cells = _cells(4)
    permuted = cells.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    assert not permuted.is_contiguous()
    layer = RotatedRoIGeM()
    assert torch.allclose(layer(permuted, ROIS[:3], 4), layer(cells, ROIS[:3], 4), atol=1e-6)


def test_grid_cells_is_the_grid_a_service_sends() -> None:
    """``grid_cells`` is ``api.features`` fuse + postprocess for a one-level source."""
    torch.manual_seed(0)
    dense = torch.rand(2, 8, 25, 30)
    fine = grid_cells(dense)
    assert torch.allclose(fine, F.normalize(dense, dim=1))
    coarse = grid_cells(dense, 2)
    assert coarse.shape == (2, 8, 13, 15)  # ceil sizes
    want = F.normalize(F.adaptive_avg_pool2d(F.normalize(dense, dim=1), (13, 15)), dim=1)
    assert torch.allclose(coarse, want)
    api = pytest.importorskip('api.features')
    spec = api.FeatureSpec(source='embed', fusion='single', levels=(0,), out_stride=8)
    fused = api.fuse({'embed': [dense]}, spec, (100, 120))  # dense is at stride 4
    served = api.postprocess(fused, spec, None).permute(0, 3, 1, 2)
    assert torch.allclose(served, coarse, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
@pytest.mark.parametrize('layout', ['contiguous', 'channels_last'])
def test_triton_and_mmcv_backends_agree(layout: str) -> None:
    """Same bins, same gradient; a channels-last grid (what a timm ConvNeXt hands down the
    model) is read right by both."""
    cells = _cells(5).cuda()
    if layout == 'channels_last':
        cells = cells.contiguous(memory_format=torch.channels_last)
    cells.requires_grad_()
    rois = ROIS.cuda()
    out, grads = {}, {}
    for backend in ('triton', 'mmcv'):
        layer = RotatedRoIGeM(backend=backend).cuda()
        out[backend] = layer(cells, rois, 4)
        (grads[backend],) = torch.autograd.grad(
            (out[backend] * torch.arange(16.0).cuda()).sum(), cells
        )
    assert torch.allclose(out['triton'], out['mmcv'], atol=1e-5)
    assert torch.allclose(grads['triton'], grads['mmcv'], atol=1e-5)
    auto = RotatedRoIGeM().cuda()
    assert torch.equal(auto(cells, rois, 4), out['triton'])  # auto picks Triton on CUDA
    assert torch.allclose(
        RotatedRoIGeM()(cells.detach().cpu(), ROIS, 4), out['mmcv'].cpu(), atol=1e-5
    )
    with pytest.raises(ValueError, match='backend'):
        RotatedRoIGeM(backend='cuda')
