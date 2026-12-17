# Copyright (c) OpenMMLab. All rights reserved.
"""Normalise, weigh, sum and activate several maps in one Triton kernel."""

from .function import merge_scales

__all__ = ['merge_scales']
