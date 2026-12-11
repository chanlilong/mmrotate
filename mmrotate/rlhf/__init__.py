# Copyright (c) OpenMMLab. All rights reserved.
"""Preference (RLHF / DPO) post-training of rotated RTMDet from annotator feedback.

Import (or ``custom_imports: {imports: [mmrotate.rlhf]}``) registers:

* ``PrefDOTADataset``, ``HoldoutDOTADataset`` and ``PackPrefDetInputs``
* ``PrefRTMDet`` (frozen reference model) and ``PrefRotatedRTMDetSepBNHead``

See configs/soda_dinov3_rlhf/README.md.
"""

from .assign import PairBatch, PointSets, assign_points, build_pair_batch
from .datasets import HoldoutDOTADataset, PrefDOTADataset
from .likelihood import PairTerms, align_to_prediction, loc_log_prob, pair_log_probs
from .pref_detector import PrefRTMDet
from .pref_head import PrefRotatedRTMDetSepBNHead
from .transforms import PackPrefDetInputs

__all__ = [
    'HoldoutDOTADataset',
    'PackPrefDetInputs',
    'PairBatch',
    'PairTerms',
    'PointSets',
    'PrefDOTADataset',
    'PrefRTMDet',
    'PrefRotatedRTMDetSepBNHead',
    'align_to_prediction',
    'assign_points',
    'build_pair_batch',
    'loc_log_prob',
    'pair_log_probs',
]
