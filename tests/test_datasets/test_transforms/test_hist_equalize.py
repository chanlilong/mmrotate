# Copyright (c) OpenMMLab. All rights reserved.
"""Histogram equalisation to uint8 (mmrotate/datasets/transforms/hist_equalize)."""

from __future__ import annotations

import numpy as np
import pytest

from mmrotate.datasets.transforms import HistEqualizeToUint8
from mmrotate.datasets.transforms.hist_equalize import (
    equalize_batch_to_uint8,
    equalize_to_uint8,
    has_numba,
)
from mmrotate.registry import TRANSFORMS
from mmrotate.utils import register_all_modules

needs_numba = pytest.mark.skipif(not has_numba(), reason='numba is not installed')


def _image(dtype: type, channels: int | None, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shape = (37, 53) if channels is None else (37, 53, channels)
    if np.dtype(dtype).kind == 'f':
        img = (rng.standard_normal(shape) * 50).astype(dtype)
        img.flat[7] = np.nan
        img.flat[11] = np.inf
    else:
        info = np.iinfo(dtype)
        img = rng.integers(max(info.min, -3000), min(info.max, 3000), shape).astype(dtype)
    img[3:6] = 0  # a nodata band of rows
    return img


DTYPES = [np.uint8, np.uint16, np.int16, np.int32, np.float32, np.float64]


@needs_numba
@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('channels', [None, 1, 3, 4])
@pytest.mark.parametrize('parallel', [False, True])
def test_numba_matches_numpy(dtype: type, channels: int | None, parallel: bool) -> None:
    img = _image(dtype, channels)
    got = equalize_to_uint8(img, parallel=parallel, backend='numba')
    want = equalize_to_uint8(img, backend='numpy')
    assert got.dtype == np.uint8 and got.shape == img.shape
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize('backend', ['numpy', pytest.param('numba', marks=needs_numba)])
def test_output_properties(backend: str) -> None:
    img = _image(np.uint16, 3)
    out = equalize_to_uint8(img, backend=backend)
    assert out.min() == 0 and out.max() == 255
    # all-zero pixels stay 0
    assert not out[3:6].any()
    # monotonic: a larger value never maps lower
    vals = img[6:].ravel()
    order = np.argsort(vals, kind='stable')
    assert np.all(np.diff(out[6:].ravel()[order].astype(int)) >= 0)
    # equalised: the valid values spread roughly evenly over 0-255
    assert abs(float(out[6:].mean()) - 127.5) < 10


@pytest.mark.parametrize('backend', ['numpy', pytest.param('numba', marks=needs_numba)])
def test_joint_cdf_keeps_grey_grey(backend: str) -> None:
    rng = np.random.default_rng(1)
    grey = rng.integers(1, 60000, (20, 30, 1)).astype(np.uint16)
    out = equalize_to_uint8(np.repeat(grey, 3, axis=2), backend=backend)
    assert np.array_equal(out[..., 0], out[..., 1]) and np.array_equal(out[..., 1], out[..., 2])


@pytest.mark.parametrize('backend', ['numpy', pytest.param('numba', marks=needs_numba)])
def test_zeros_ignored_and_degenerate(backend: str) -> None:
    img = np.zeros((10, 10, 3), np.uint16)
    assert not equalize_to_uint8(img, backend=backend).any()  # nothing valid -> 0
    img[2:] = 1000
    out = equalize_to_uint8(img, backend=backend)
    assert not out[:2].any() and (out[2:] == 128).all()  # one distinct value -> 128
    img[5:] = 2000
    out = equalize_to_uint8(img, backend=backend)
    # the zero padding is not in the histogram: the two values span the full range
    assert (out[2:5] == 0).all() and (out[5:] == 255).all()
    # with ignore_zero off, the zeros count: 1000 is no longer the darkest value
    out = equalize_to_uint8(img, ignore_zero=False, backend=backend)
    assert (out[:2] == 0).all() and 0 < out[2, 0, 0] < 255
    # a pixel zero in one band only is a valid pixel
    one = np.array([[[0, 500, 900]]], np.uint16)
    assert equalize_to_uint8(one, backend=backend).any()
    # float: a constant image is degenerate, NaN pixels are invalid
    flt = np.full((4, 4, 3), 0.5, np.float32)
    flt[0, 0] = np.nan
    out = equalize_to_uint8(flt, backend=backend)
    assert (out[0, 0] == 0).all() and (out.reshape(-1, 3)[1:] == 128).all()


def test_batch_matches_single() -> None:
    images = [_image(np.uint16, 3, 0), _image(np.uint8, 3, 1)[:20], _image(np.float32, 1, 2)]
    batch = equalize_batch_to_uint8(images)
    for img, out in zip(images, batch, strict=True):
        np.testing.assert_array_equal(out, equalize_to_uint8(img, backend='numpy'))


def test_bad_input() -> None:
    with pytest.raises(ValueError, match='shape'):
        equalize_to_uint8(np.zeros((2, 2, 2, 2), np.uint8))
    with pytest.raises(ValueError, match='dtype'):
        equalize_to_uint8(np.zeros((2, 2), np.complex64))
    with pytest.raises(ValueError, match='backend'):
        equalize_to_uint8(np.zeros((2, 2), np.uint8), backend='cuda')


def test_transform() -> None:
    register_all_modules()
    t = TRANSFORMS.build({'type': 'HistEqualizeToUint8'})
    assert isinstance(t, HistEqualizeToUint8) and 'HistEqualizeToUint8' in repr(t)
    img = _image(np.uint16, 3)
    out = t({'img': img.copy(), 'img_shape': img.shape[:2]})
    assert out['img'].dtype == np.uint8 and out['img'].shape == img.shape
    assert out['img_shape'] == img.shape[:2]
    np.testing.assert_array_equal(out['img'], equalize_to_uint8(img, backend='numpy'))

    keep = TRANSFORMS.build({'type': 'HistEqualizeToUint8', 'keep_uint8': True})
    u8 = _image(np.uint8, 3)
    assert keep({'img': u8})['img'] is u8
    assert keep({'img': img})['img'].dtype == np.uint8
    with pytest.raises(ValueError, match='backend'):
        HistEqualizeToUint8(backend='gpu')
