# Copyright (c) OpenMMLab. All rights reserved.
"""``HistEqualizeToUint8``: the pipeline step around :mod:`.equalize`."""

from __future__ import annotations

from mmcv.transforms import BaseTransform

from mmrotate.registry import TRANSFORMS

from .equalize import BACKENDS, DEFAULT_BINS, equalize_to_uint8


@TRANSFORMS.register_module()
class HistEqualizeToUint8(BaseTransform):
    """Histogram-equalise ``results['img']`` (any dtype, any band count) to uint8.

    It uses one joint CDF over all bands, so colour balance is kept. Pixels that are zero in every
    band (nodata, padding) stay out of the histogram and stay 0. The output is what
    ``mmdet.DetDataPreprocessor`` expects: a uint8 image, 0-255.

    It goes after any loader that can read the source dtype. For 16-bit rasters, for example::

        dict(type='mmdet.LoadImageFromFile', color_type='unchanged', imdecode_backend='tifffile'),
        dict(type='HistEqualizeToUint8'),

    Required keys: ``img``. Modified keys: ``img`` (dtype only; the shape is kept).

    Args:
        ignore_zero: Leave all-zero pixels out of the histogram and keep them 0.
        bins: Histogram size for floats and integers wider than 16 bits.
        keep_uint8: Pass uint8 images through untouched (equalise only other dtypes).
        parallel: Multi-threaded numba kernels. Off by default: DataLoader workers are
            already parallel.
        backend: ``'auto'`` (numba if installed, else numpy), ``'numba'`` or ``'numpy'``.
    """

    def __init__(
        self,
        ignore_zero: bool = True,
        bins: int = DEFAULT_BINS,
        keep_uint8: bool = False,
        parallel: bool = False,
        backend: str = 'auto',
    ) -> None:
        if backend not in BACKENDS:
            raise ValueError(f'backend must be one of {BACKENDS}, got {backend!r}')
        self.ignore_zero = ignore_zero
        self.bins = bins
        self.keep_uint8 = keep_uint8
        self.parallel = parallel
        self.backend = backend

    def transform(self, results: dict) -> dict:
        img = results['img']
        if self.keep_uint8 and img.dtype == 'uint8':
            return results
        results['img'] = equalize_to_uint8(
            img,
            ignore_zero=self.ignore_zero,
            bins=self.bins,
            parallel=self.parallel,
            backend=self.backend,
        )
        return results

    def __repr__(self) -> str:
        return (
            f'{type(self).__name__}(ignore_zero={self.ignore_zero}, bins={self.bins}, '
            f'keep_uint8={self.keep_uint8}, parallel={self.parallel}, backend={self.backend!r})'
        )
