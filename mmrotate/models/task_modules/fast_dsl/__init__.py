# Copyright (c) OpenMMLab. All rights reserved.
"""Dynamic soft-label assignment with few GPU-CPU round trips."""

from .fast_dsl_assigner import FastDynamicSoftLabelAssigner, FastRankingDynamicSoftLabelAssigner

__all__ = ['FastDynamicSoftLabelAssigner', 'FastRankingDynamicSoftLabelAssigner']
