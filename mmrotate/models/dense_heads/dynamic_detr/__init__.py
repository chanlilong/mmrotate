# Copyright (c) OpenMMLab. All rights reserved.
"""Dynamic DETR (Dai et al., ICCV 2021) for rotated boxes.

``DynamicEncoder`` is a neck, ``RotatedDynamicDETRHead`` holds the decoder and the losses, so
the detector is a plain ``mmdet.SingleStageDetector``. ``QueryRankingDynamicSoftLabelAssigner``
is NWD-DSL-RKA for object queries. ``RiODynamicDecoder`` is the decoder with RiO-DETRv2's
queries, box outputs and matching, for ``RotatedRiODETRHead``; ``RiODynamicRoPEDecoder`` is the
same with rotary position embedding in the self-attention, ``LeanRiODynamicDecoder`` with small
filters.
See ``configs/dynamic_detr/README.md``.
"""

from .decoder import DynamicDecoder, DynamicDecoderStage
from .encoder import DynamicEncoder
from .head import RotatedDynamicDETRHead
from .lean_decoder import LeanRiODynamicDecoder
from .query_assigner import QueryRankingDynamicSoftLabelAssigner
from .rio_decoder import RiODynamicDecoder
from .roi_pool import MultiLevelRotatedRoIPool
from .rope_decoder import RiODynamicRoPEDecoder

__all__ = [
    'DynamicDecoder',
    'DynamicDecoderStage',
    'DynamicEncoder',
    'LeanRiODynamicDecoder',
    'MultiLevelRotatedRoIPool',
    'QueryRankingDynamicSoftLabelAssigner',
    'RiODynamicDecoder',
    'RiODynamicRoPEDecoder',
    'RotatedDynamicDETRHead',
]
