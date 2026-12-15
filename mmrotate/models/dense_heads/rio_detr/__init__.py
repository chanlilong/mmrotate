# Copyright (c) OpenMMLab. All rights reserved.
"""RiO-DETRv2 (arXiv 2610.29159): a DETR for rotated boxes.

Ported from https://github.com/RicePasteM/RiO-DETRv2 (commit ca8ee6e). See
``configs/rio_detr/README.md``.
"""

from .decoder import RiODeformableDecoder, RotatedDeformableAttention
from .head import RotatedRiODETRHead
from .losses import RiOLoss
from .matcher import Matches, RiOMatcher, union_matches
from .prediction import QueryPredictionMixin
from .refinement import LayerOutput, RefinementHeads, RefinementState

__all__ = [
    'LayerOutput',
    'Matches',
    'QueryPredictionMixin',
    'RefinementHeads',
    'RefinementState',
    'RiODeformableDecoder',
    'RiOLoss',
    'RiOMatcher',
    'RotatedDeformableAttention',
    'RotatedRiODETRHead',
    'union_matches',
]
