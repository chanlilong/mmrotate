# Copyright (c) OpenMMLab. All rights reserved.
"""Histogram equalisation of any image to uint8, with numba kernels and a numpy fallback.

One histogram is built over the values of *all* bands (a joint CDF) and one lookup table is
applied to every band, so contrast is stretched while the balance between bands is kept: a grey
pixel stays grey.

Accepted input: ``[H, W]`` or ``[H, W, C]`` of any integer, float or bool dtype.

- Integer dtypes of at most 16 bits get an exact histogram over the dtype's range.
- Wider integers and floats are quantised into ``bins`` bins between their valid min and max.

Valid pixels:

- A pixel is valid when every band is finite.
- With ``ignore_zero``, it must also not be zero in every band: the zero fill that the
  qgis_annotations server and most rasters use for nodata and padding stays out of the
  histogram.
- Invalid pixels come out as 0.

numba is optional. Without it (or with ``backend='numpy'``) the same mapping is computed with
numpy, which is slower but gives identical results. The parallel numba kernels are serialised by
a lock: numba's default ``workqueue`` threading layer aborts when two threads launch parallel
kernels at once, and a web server calls in from a thread pool.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Sequence
from functools import cache

import numpy as np

log = logging.getLogger(__name__)

#: Histogram size for floats and integers wider than 16 bits.
DEFAULT_BINS = 65536
BACKENDS = ('auto', 'numba', 'numpy')

_PARALLEL_LOCK = threading.Lock()


# --------------------------------------------------------------------------- binning
def _prepare(img: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """``img`` -> ``([N, C] C-contiguous array numba can take, original shape)``."""
    if img.ndim not in (2, 3):
        raise ValueError(f'expected an [H, W] or [H, W, C] image, got shape {img.shape}')
    arr = img
    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8)
    elif arr.dtype == np.float16:
        arr = arr.astype(np.float32)  # numba has no float16 arithmetic
    elif arr.dtype.kind not in 'iuf':
        raise ValueError(f'cannot equalise an image of dtype {arr.dtype}')
    channels = 1 if arr.ndim == 2 else arr.shape[2]
    return np.ascontiguousarray(arr).reshape(-1, channels), img.shape


def _exact_bins(dtype: np.dtype) -> tuple[float, int] | None:
    """``(lowest value, number of bins)`` for an integer dtype of at most 16 bits, else None."""
    if dtype.kind in 'iu' and dtype.itemsize <= 2:
        info = np.iinfo(dtype)
        return float(info.min), int(info.max) - int(info.min) + 1
    return None


def _lut(hist: np.ndarray) -> np.ndarray:
    """Cumulative histogram -> ``uint8`` lookup table (the classic equalisation formula).

    No valid value at all maps everything to 0; a single distinct value maps to 128.
    """
    cdf = np.cumsum(hist, dtype=np.int64)
    total = int(cdf[-1]) if cdf.size else 0
    if total == 0:
        return np.zeros(hist.shape[0], np.uint8)
    cdf_min = int(hist[np.flatnonzero(hist)[0]])
    if total == cdf_min:
        return np.full(hist.shape[0], 128, np.uint8)
    scaled = (cdf - cdf_min).astype(np.float64) * (255.0 / (total - cdf_min))
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- numpy path
def _valid_np(x: np.ndarray, ignore_zero: bool) -> np.ndarray:
    valid = np.ones(x.shape[0], bool)
    if x.dtype.kind == 'f':
        valid &= np.isfinite(x).all(axis=1)
    if ignore_zero:
        valid &= (x != 0).any(axis=1)
    return valid


def _equalize_numpy(x: np.ndarray, ignore_zero: bool, bins: int) -> np.ndarray:
    """``[N, C]`` -> ``[N, C]`` uint8 (reference implementation and fallback)."""
    valid = _valid_np(x, ignore_zero)
    out = np.zeros(x.shape, np.uint8)
    vals = x[valid]
    if vals.size == 0:
        return out
    exact = _exact_bins(x.dtype)
    if exact is not None:
        lo, nbins = exact
        scale = 1.0
    else:
        lo, hi = float(vals.min()), float(vals.max())
        nbins = int(bins)
        if hi == lo:
            out[valid] = 128
            return out
        scale = (nbins - 1) / (hi - lo)
    idx = np.clip(((vals.astype(np.float64) - lo) * scale).astype(np.int64), 0, nbins - 1)
    lut = _lut(np.bincount(idx.ravel(), minlength=nbins))
    out[valid] = lut[idx]
    return out


# --------------------------------------------------------------------------- numba path
def _build_kernels(numba: object, parallel: bool) -> dict[str, Callable]:
    """Compile (lazily, per dtype, on first call) the three passes over an ``[N, C]`` image.

    Each pass splits the rows into ``n_chunks`` chunks; ``prange`` runs them on all cores when
    ``parallel``, else one after the other.
    """
    njit, prange = numba.njit, numba.prange  # type: ignore[attr-defined]

    @njit(inline='always', nogil=True)
    def row_valid(x: np.ndarray, i: int, ignore_zero: bool) -> bool:
        nonzero = False
        for c in range(x.shape[1]):
            v = float(x[i, c])
            if not math.isfinite(v):
                return False
            if v != 0.0:
                nonzero = True
        return nonzero or not ignore_zero

    @njit(inline='always', nogil=True)
    def bin_of(v: float, lo: float, scale: float, nbins: int) -> int:
        return min(max(int((v - lo) * scale), 0), nbins - 1)

    @njit(parallel=parallel, nogil=True)
    def minmax(x: np.ndarray, ignore_zero: bool, n_chunks: int) -> tuple[float, float, int]:
        n = x.shape[0]
        size = (n + n_chunks - 1) // n_chunks
        los = np.full(n_chunks, np.inf)
        his = np.full(n_chunks, -np.inf)
        counts = np.zeros(n_chunks, np.int64)
        for k in prange(n_chunks):
            lo, hi, cnt = np.inf, -np.inf, 0
            for i in range(k * size, min(n, (k + 1) * size)):
                if not row_valid(x, i, ignore_zero):
                    continue
                cnt += 1
                for c in range(x.shape[1]):
                    v = float(x[i, c])
                    lo = min(lo, v)
                    hi = max(hi, v)
            los[k] = lo
            his[k] = hi
            counts[k] = cnt
        return los.min(), his.max(), counts.sum()

    @njit(parallel=parallel, nogil=True)
    def hist(
        x: np.ndarray, ignore_zero: bool, lo: float, scale: float, nbins: int, n_chunks: int
    ) -> np.ndarray:
        n = x.shape[0]
        size = (n + n_chunks - 1) // n_chunks
        hists = np.zeros((n_chunks, nbins), np.int64)
        for k in prange(n_chunks):
            for i in range(k * size, min(n, (k + 1) * size)):
                if not row_valid(x, i, ignore_zero):
                    continue
                for c in range(x.shape[1]):
                    hists[k, bin_of(float(x[i, c]), lo, scale, nbins)] += 1
        return hists.sum(axis=0)

    @njit(parallel=parallel, nogil=True)
    def apply(
        x: np.ndarray, ignore_zero: bool, lo: float, scale: float, lut: np.ndarray, n_chunks: int
    ) -> np.ndarray:
        n = x.shape[0]
        nbins = lut.shape[0]
        size = (n + n_chunks - 1) // n_chunks
        out = np.zeros(x.shape, np.uint8)
        for k in prange(n_chunks):
            for i in range(k * size, min(n, (k + 1) * size)):
                if not row_valid(x, i, ignore_zero):
                    continue
                for c in range(x.shape[1]):
                    out[i, c] = lut[bin_of(float(x[i, c]), lo, scale, nbins)]
        return out

    threads = numba.get_num_threads if parallel else (lambda: 1)  # type: ignore[attr-defined]
    return {'minmax': minmax, 'hist': hist, 'apply': apply, 'threads': threads}


@cache
def _kernels(parallel: bool) -> dict[str, Callable] | None:
    """The numba kernels for ``parallel``, or None when numba is not installed."""
    try:
        import numba
    except ImportError:
        log.warning('numba is not installed: histogram equalisation runs on numpy (slower)')
        return None
    return _build_kernels(numba, parallel)


def _equalize_numba(
    x: np.ndarray, ignore_zero: bool, bins: int, kernels: dict[str, Callable]
) -> np.ndarray:
    # One chunk per thread (each chunk keeps its own histogram, so more chunks than threads
    # only costs memory: 65536 bins x 8 B each), and no chunk under 16k pixels.
    n_chunks = max(1, min(int(kernels['threads']()), x.shape[0] // 16384 + 1))
    exact = _exact_bins(x.dtype)
    if exact is not None:
        lo, nbins = exact
        scale = 1.0
    else:
        vlo, vhi, count = kernels['minmax'](x, ignore_zero, n_chunks)
        if count == 0:
            return np.zeros(x.shape, np.uint8)
        if vhi == vlo:
            # every valid value equal: 128 where valid, 0 elsewhere
            return kernels['apply'](x, ignore_zero, 0.0, 0.0, np.full(1, 128, np.uint8), n_chunks)
        lo, nbins = float(vlo), int(bins)
        scale = (nbins - 1) / (float(vhi) - lo)
    hist = kernels['hist'](x, ignore_zero, lo, scale, nbins, n_chunks)
    return kernels['apply'](x, ignore_zero, lo, scale, _lut(hist), n_chunks)


# --------------------------------------------------------------------------- public API
def _check(backend: str, bins: int) -> None:
    if backend not in BACKENDS:
        raise ValueError(f'backend must be one of {BACKENDS}, got {backend!r}')
    if bins < 2:
        raise ValueError(f'bins must be >= 2, got {bins}')


def has_numba() -> bool:
    """Whether the numba kernels are available."""
    return _kernels(False) is not None


def equalize_to_uint8(
    img: np.ndarray,
    *,
    ignore_zero: bool = True,
    bins: int = DEFAULT_BINS,
    parallel: bool = False,
    backend: str = 'auto',
) -> np.ndarray:
    """Histogram-equalise ``img`` (any dtype, ``[H, W]`` or ``[H, W, C]``) to uint8.

    Args:
        img: The image. Its shape is kept.
        ignore_zero: Leave pixels that are 0 in every band out of the histogram, and keep them 0.
        bins: Histogram size for floats and integers wider than 16 bits.
        parallel: Use the multi-threaded numba kernels (serialised across threads by a lock).
            Leave it off inside DataLoader workers, which are parallel already.
        backend: ``'auto'`` (numba if installed), ``'numba'`` (required) or ``'numpy'``.
    """
    _check(backend, bins)
    x, shape = _prepare(img)
    kernels = None if backend == 'numpy' else _kernels(parallel)
    if kernels is None:
        if backend == 'numba':
            raise ImportError("backend='numba' needs numba installed")
        out = _equalize_numpy(x, ignore_zero, bins)
    elif parallel:
        with _PARALLEL_LOCK:
            out = _equalize_numba(x, ignore_zero, bins, kernels)
    else:
        out = _equalize_numba(x, ignore_zero, bins, kernels)
    return out.reshape(shape)


def equalize_batch_to_uint8(
    images: Sequence[np.ndarray],
    *,
    ignore_zero: bool = True,
    bins: int = DEFAULT_BINS,
    parallel: bool = True,
    backend: str = 'auto',
) -> list[np.ndarray]:
    """:func:`equalize_to_uint8` on every image of a batch (shapes and dtypes may differ).

    Each image gets its own histogram: tiles are equalised independently, as they would be one
    at a time. With ``parallel`` each image runs on all cores.
    """
    return [
        equalize_to_uint8(
            im, ignore_zero=ignore_zero, bins=bins, parallel=parallel, backend=backend
        )
        for im in images
    ]


def warmup(parallel: bool = True) -> bool:
    """Compile the kernels for the common dtypes now, not on the first request.

    Returns whether numba is in use.
    """
    if _kernels(parallel) is None:
        return False
    for dtype in (np.uint8, np.uint16, np.float32):
        equalize_to_uint8(np.arange(48, dtype=dtype).reshape(4, 4, 3), parallel=parallel)
    return True
