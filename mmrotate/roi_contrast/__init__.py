# Copyright (c) OpenMMLab. All rights reserved.
"""Contrastive (SupCon + SSL) pre-training of a detector's dense box embedding.

Import (or ``custom_imports: {imports: [mmrotate.roi_contrast]}``) registers
``RoIContrastDetector``, ``RoIEmbedHead``, the validation metric ``BoxRetrievalMetric`` and
``FreezeModulesHook`` (frozen-encoder fine-tuning).

See configs/soda_dinov3_roi_contrast/README.md.
"""

from .boxes import (
    as_rboxes,
    jitter_rboxes,
    jitter_with_iou,
    max_iou_with,
    rotated_iou,
    sample_background,
    sample_balanced,
)
from .config import wrap_pretrain_config
from .detector import RoIContrastDetector, pyramid_of
from .embed_head import RoIEmbedHead, tap_levels
from .freeze import FreezeModulesHook, count_parameters, resolve_modules
from .losses import (
    background_cosine,
    class_averaged_supcon,
    class_cosines,
    effective_rank,
    instance_info_nce,
)
from .memory import CrossBatchMemory
from .metric import BoxRetrievalMetric
from .retrieval import macro_mean, prototype_rows, retrieval_rows, summarise
from .roi_pool import RotatedRoIGeM, grid_cells
from .views import BatchViewAugment, random_similarity, warp_images, warp_rboxes

__all__ = [
    'BatchViewAugment',
    'BoxRetrievalMetric',
    'CrossBatchMemory',
    'FreezeModulesHook',
    'RoIContrastDetector',
    'RoIEmbedHead',
    'RotatedRoIGeM',
    'as_rboxes',
    'background_cosine',
    'class_averaged_supcon',
    'class_cosines',
    'count_parameters',
    'effective_rank',
    'grid_cells',
    'instance_info_nce',
    'jitter_rboxes',
    'jitter_with_iou',
    'macro_mean',
    'max_iou_with',
    'prototype_rows',
    'pyramid_of',
    'random_similarity',
    'resolve_modules',
    'retrieval_rows',
    'rotated_iou',
    'sample_background',
    'sample_balanced',
    'summarise',
    'tap_levels',
    'wrap_pretrain_config',
    'warp_images',
    'warp_rboxes',
]
