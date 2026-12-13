# Copyright (c) OpenMMLab. All rights reserved.
"""Rotated RoI align as Triton kernels: no compiled extension, deterministic backward.

Written from the CUDA kernel of https://github.com/looput/Rotated_ROIAlign (MIT); see
``kernels.py``. ``rotated_roi_align`` and ``RoIAlignRotatedTriton`` take the arguments of
``mmcv.ops.RoIAlignRotated`` and give its results.
"""

from .function import (
    HAS_TRITON,
    RoIAlignRotatedTriton,
    roi_geometry,
    rotated_roi_align,
    rotated_roi_align_bins,
    triton_available,
)

__all__ = [
    'HAS_TRITON',
    'RoIAlignRotatedTriton',
    'roi_geometry',
    'rotated_roi_align',
    'rotated_roi_align_bins',
    'triton_available',
]
