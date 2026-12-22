# Copyright (c) OpenMMLab. All rights reserved.
"""BatchNorm / SyncBN followed by SiLU as fused Triton kernels on channels-last maps."""

from .conv_module import enable_fused_bn_silu
from .function import batch_norm_silu

__all__ = ['batch_norm_silu', 'enable_fused_bn_silu']
