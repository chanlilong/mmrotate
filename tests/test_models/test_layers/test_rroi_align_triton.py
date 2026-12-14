# Copyright (c) OpenMMLab. All rights reserved.
"""The Triton rotated RoI align against ``mmcv.ops`` (same algorithm, compiled CUDA op).

The reference it was written from, looput/Rotated_ROIAlign, takes angles in degrees,
counter-clockwise, without the half-cell shift: that is mmcv's op with
``aligned=False, clockwise=False`` on radians, so one comparison covers both.
"""

import math

import pytest
import torch

from mmrotate.models.layers.rroi_align_triton import (
    HAS_TRITON,
    RoIAlignRotatedTriton,
    roi_geometry,
    rotated_roi_align,
    rotated_roi_align_bins,
    triton_available,
)

pytestmark = pytest.mark.skipif(not triton_available(), reason='needs triton and CUDA')

ROIS = [
    [0, 60.0, 50, 30, 12, 0.4],
    [1, 100.0, 80, 14, 9, -1.1],
    [0, 20.0, 120, 48, 20, 1.5],
    [1, 2.0, 3, 16, 10, 0.2],  # half off the map
    [0, 400.0, 400, 10, 10, 0.0],  # all of it off the map
    [1, 190.0, 158, 30, 30, 2.0],  # over the far corner
    [0, 50.0, 50, 0.0, 0.0, 0.3],  # no area
    [1, 96.0, 80, 300, 200, 0.7],  # larger than the map
]


def _mmcv(*args: object) -> torch.Tensor:
    from mmcv.ops.roi_align_rotated import roi_align_rotated

    return roi_align_rotated(*args)


def _data(channels: int = 5, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, channels, 40, 48, generator=g).cuda()
    return x, torch.tensor(ROIS).cuda()


@pytest.mark.parametrize('aligned', [True, False])
@pytest.mark.parametrize('clockwise', [True, False])
@pytest.mark.parametrize('sampling_ratio', [2, 3, 0])
@pytest.mark.parametrize('size', [(7, 7), (3, 5), (1, 1)])
def test_forward_is_mmcv(
    aligned: bool, clockwise: bool, sampling_ratio: int, size: tuple[int, int]
) -> None:
    x, rois = _data()
    for scale in (0.25, 0.125, 1.0):
        want = _mmcv(x, rois, size, scale, sampling_ratio, aligned, clockwise)
        got = rotated_roi_align(x, rois, size, scale, sampling_ratio, aligned, clockwise)
        assert got.shape == want.shape == (len(ROIS), 5, *size)
        assert torch.allclose(got, want, atol=1e-4)


def test_reference_convention_is_degrees_counter_clockwise_unaligned() -> None:
    """looput/Rotated_ROIAlign: ``theta = angle * pi / 180``, no half-cell shift, boxes
    forced to at least one cell."""
    x, rois = _data()
    degrees = rois.clone()
    degrees[:, 5] = rois[:, 5] * 180.0 / math.pi
    got = rotated_roi_align(
        x, degrees, (4, 6), 0.5, 2, aligned=False, clockwise=False, degrees=True
    )
    assert torch.allclose(got, _mmcv(x, rois, (4, 6), 0.5, 2, False, False), atol=1e-4)
    # A constant map gives the constant wherever the box is inside it.
    flat = torch.full((1, 3, 32, 32), 2.5).cuda()
    box = torch.tensor([[0, 16.0, 16, 12, 6, 30.0]]).cuda()
    out = rotated_roi_align(flat, box, 5, 1.0, 2, aligned=False, degrees=True)
    assert torch.allclose(out, torch.full_like(out, 2.5), atol=1e-5)


def test_an_upright_box_reads_the_cells_it_covers() -> None:
    """Aligned, one sample a cell: the bins of an axis-aligned box are the cells."""
    x = torch.arange(2 * 6 * 8, dtype=torch.float32).reshape(1, 2, 6, 8).cuda()
    box = torch.tensor([[0, 4.0, 3.0, 4.0, 2.0, 0.0]]).cuda()  # x 2..6, y 2..4
    out = rotated_roi_align(x, box, (2, 4), 1.0, 1, aligned=True)
    assert torch.allclose(out[0], x[0, :, 2:4, 2:6])
    # A quarter turn clockwise (y down): the box's width axis points down the image.
    turned = torch.tensor([[0, 4.0, 3.0, 2.0, 4.0, math.pi / 2]]).cuda()
    out = rotated_roi_align(x, turned, (4, 2), 1.0, 1, aligned=True, clockwise=True)
    assert torch.allclose(out[0], x[0, :, 2:4, 2:6].flip(-1).transpose(-1, -2), atol=1e-4)


@pytest.mark.parametrize('channels', [1, 5, 128, 130, 300])
def test_any_width_and_any_memory_layout(channels: int) -> None:
    """Channel blocks (more than 128 channels are split over programs), and maps in
    channels-last memory or as a permuted view, which ``mmcv.ops`` misreads."""
    x, rois = _data(channels)
    want = _mmcv(x, rois, (7, 7), 0.25, 2, True, True)
    assert torch.allclose(rotated_roi_align(x, rois, 7, 0.25, 2, True, True), want, atol=1e-4)
    last = x.contiguous(memory_format=torch.channels_last)
    assert not last.is_contiguous() or channels == 1
    assert torch.allclose(rotated_roi_align(last, rois, 7, 0.25, 2, True, True), want, atol=1e-4)
    view = x.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    assert torch.allclose(rotated_roi_align(view, rois, 7, 0.25, 2, True, True), want, atol=1e-4)
    bins = rotated_roi_align_bins(x, rois, 7, 0.25, 2, True, True)
    assert bins.shape == (len(ROIS), 49, channels)
    assert torch.allclose(bins.transpose(1, 2).reshape(want.shape), want, atol=1e-4)
    half = rotated_roi_align(x.half(), rois, 7, 0.25, 2, True, True)
    assert half.dtype == torch.float32 and torch.allclose(half, want, atol=2e-2)


@pytest.mark.parametrize(
    ('aligned', 'clockwise', 'sampling_ratio', 'scale', 'size'),
    [
        (True, True, 2, 0.25, (7, 7)),
        (False, False, 0, 0.5, (7, 7)),
        (True, False, 3, 1.0, (3, 5)),
        (True, True, 0, 0.125, (2, 2)),
    ],
)
@pytest.mark.parametrize('channels', [5, 130])
def test_backward_is_mmcv_and_deterministic(
    aligned: bool,
    clockwise: bool,
    sampling_ratio: int,
    scale: float,
    size: tuple[int, int],
    channels: int,
) -> None:
    x, rois = _data(channels)
    x.requires_grad_()
    weight = torch.randn(len(ROIS), channels, *size, generator=torch.Generator().manual_seed(1))
    weight = weight.cuda()
    args = (rois, size, scale, sampling_ratio, aligned, clockwise)
    (want,) = torch.autograd.grad((_mmcv(x, *args) * weight).sum(), x)
    grads = [
        torch.autograd.grad((rotated_roi_align(x, *args) * weight).sum(), x)[0] for _ in range(3)
    ]
    assert grads[0].shape == x.shape
    assert torch.allclose(grads[0], want, atol=1e-4, rtol=1e-4)
    # No atomics: boxes that overlap do not race, and a rerun gives the same bits.
    assert torch.equal(grads[0], grads[1]) and torch.equal(grads[0], grads[2])


def test_backward_through_overlapping_boxes_and_channels_last() -> None:
    """Many copies of one box all send their gradient to the same pixels."""
    g = torch.Generator().manual_seed(2)
    x = torch.randn(1, 16, 24, 24, generator=g).cuda()
    x = x.contiguous(memory_format=torch.channels_last).requires_grad_()
    box = torch.tensor([[0, 40.0, 44, 30, 16, 0.6]]).cuda()
    many = box.repeat(200, 1)
    (one,) = torch.autograd.grad(rotated_roi_align(x, box, 7, 0.25, 2, True, True).sum(), x)
    (all_,) = torch.autograd.grad(rotated_roi_align(x, many, 7, 0.25, 2, True, True).sum(), x)
    assert torch.allclose(all_, one * 200, rtol=1e-4, atol=1e-5)
    assert float(one.sum()) == pytest.approx(16 * 49, rel=1e-4)  # every sample is inside
    # Second order is not offered (as in the reference): the gradient has no graph.
    out = rotated_roi_align(x, box, 7, 0.25, 2, True, True)
    (first,) = torch.autograd.grad(out.sum(), x, create_graph=True)
    assert not first.requires_grad


def test_edge_cases() -> None:
    x, rois = _data()
    empty = rotated_roi_align(x, rois[:0], (7, 7), 0.25, 2)
    assert empty.shape == (0, 5, 7, 7)
    assert rotated_roi_align_bins(x, rois[:0], 3, 0.25, 2).shape == (0, 9, 5)
    off_map = rotated_roi_align(x, rois[4:5], 7, 0.25, 2, True, True)
    assert (off_map == 0).all()
    x.requires_grad_()
    out = rotated_roi_align(x, rois[4:5], 7, 0.25, 2, True, True)
    (grad,) = torch.autograd.grad(out.sum(), x)
    assert (grad == 0).all()  # nothing of the box is on the map: nothing flows back
    with pytest.raises(ValueError, match=r'\[K, 6\]'):
        rotated_roi_align(x, rois[:, :5], 7)
    with pytest.raises(ValueError, match=r'\[B, C, H, W\]'):
        rotated_roi_align(x[0], rois, 7)
    with pytest.raises(RuntimeError, match='CUDA tensor'):
        rotated_roi_align(x.detach().cpu(), rois.cpu(), 7)


def test_geometry_table() -> None:
    rois = torch.tensor([[1, 40.0, 20, 16, 8, 90.0], [0, 8.0, 8, 0.5, 0.5, 0.0]])
    geo, grid = roi_geometry(rois, (2, 4), 0.5, 0, aligned=False, clockwise=True, degrees=True)
    # batch, centre, start, bin size, cos, sin of the (negated: clockwise) angle
    want = torch.tensor([1, 20.0, 10, -4, -2, 2, 2, 0, -1])
    assert torch.allclose(geo[0], want, atol=1e-6)
    assert grid.tolist() == [[2, 2], [1, 1]]  # adaptive; the tiny box is forced to 1 x 1
    assert geo[1, 3:7].tolist() == [-0.5, -0.5, 0.25, 0.5]
    geo, grid = roi_geometry(rois, (2, 4), 0.5, 3, aligned=True, clockwise=False, degrees=True)
    assert torch.allclose(geo[0, 1:3], torch.tensor([19.5, 9.5])) and float(geo[0, 8]) == 1.0
    assert grid.tolist() == [[3, 3], [3, 3]] and geo[1, 5:7].tolist() == [0.0625, 0.125]


def test_layer() -> None:
    assert HAS_TRITON
    x, rois = _data()
    layer = RoIAlignRotatedTriton((7, 7), 0.25, sampling_ratio=2, clockwise=True)
    assert torch.allclose(layer(x, rois), _mmcv(x, rois, (7, 7), 0.25, 2, True, True), atol=1e-4)
    assert 'clockwise=True' in repr(layer) and 'output_size=(7, 7)' in repr(layer)
    with pytest.raises(ValueError, match='output_size'):
        RoIAlignRotatedTriton((7, 7, 7), 0.25)
