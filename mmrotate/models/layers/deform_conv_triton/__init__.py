# Copyright (c) OpenMMLab. All rights reserved.
"""Modulated deformable convolution (DCNv2) on Triton, with bf16 products and a fast backward.

``deform_conv2d_triton`` computes what ``torchvision.ops.deform_conv2d`` computes with one
group, stride 1 and "same" padding.
"""

from .function import deform_conv2d_triton

__all__ = ['deform_conv2d_triton']
