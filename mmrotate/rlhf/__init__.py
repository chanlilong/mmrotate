# Copyright (c) OpenMMLab. All rights reserved.
"""Preference (RLHF / DPO) post-training of rotated RTMDet from annotator feedback.

Import (or ``custom_imports: {imports: [mmrotate.rlhf]}``) registers:

* ``PrefDOTADataset``, ``HoldoutDOTADataset``
* ``LoadUnviewedMask``, ``PrefRotate``, ``PrefRandomRotate``, ``PackPrefDetInputs``
* ``PrefRTMDet`` (frozen reference model + global BN freeze) and
  ``PrefRotatedRTMDetSepBNHead`` (unviewed masking, R-NWD SFT, decoupled R-NWD / KTO)

See configs/soda_dinov3_rlhf/README.md and docs/en/RLHF_DPO_GUIDE.md.
"""

from .assign import PairBatch, PointSets, assign_points, assign_points_rnwd, build_pair_batch
from .datasets import HoldoutDOTADataset, PrefDOTADataset
from .likelihood import (
    PairTerms,
    align_to_prediction,
    loc_log_prob,
    pair_log_probs,
    rnwd_log_prob,
    rnwd_similarity,
    rotated_w2_distance,
    zoom_aware_c_pair,
)
from .pref_detector import PrefRTMDet
from .pref_head import PrefRotatedRTMDetSepBNHead
from .telemetry import (
    build_pref_instances,
    convert_telemetry,
    map_class,
    parquet_image_names,
    parse_class_map,
    poly_iou,
    poly_w2_distance,
    read_parquet_rows,
)
from .transforms import LoadUnviewedMask, PackPrefDetInputs, PrefRandomRotate, PrefRotate

__all__ = [
    'HoldoutDOTADataset',
    'LoadUnviewedMask',
    'PackPrefDetInputs',
    'PairBatch',
    'PairTerms',
    'PointSets',
    'PrefDOTADataset',
    'PrefRTMDet',
    'PrefRandomRotate',
    'PrefRotate',
    'PrefRotatedRTMDetSepBNHead',
    'align_to_prediction',
    'assign_points',
    'assign_points_rnwd',
    'build_pair_batch',
    'build_pref_instances',
    'convert_telemetry',
    'loc_log_prob',
    'map_class',
    'pair_log_probs',
    'parquet_image_names',
    'parse_class_map',
    'poly_iou',
    'poly_w2_distance',
    'read_parquet_rows',
    'rnwd_log_prob',
    'rnwd_similarity',
    'rotated_w2_distance',
    'zoom_aware_c_pair',
]
