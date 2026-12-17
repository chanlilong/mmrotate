# Copyright (c) OpenMMLab. All rights reserved.
"""Dynamic convolution of Dynamic DETR / Sparse R-CNN on Triton: one generated filter per query."""

from .function import dynamic_conv_triton

__all__ = ['dynamic_conv_triton']
