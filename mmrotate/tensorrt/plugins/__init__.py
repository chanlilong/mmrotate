# Copyright (c) OpenMMLab. All rights reserved.
"""TensorRT plugins written in Python (``tensorrt.plugin``) around Triton kernels."""

from .msda import PLUGIN_ID, PLUGIN_MODES, PLUGIN_NAME, export_msda_as_plugin, register_msda_plugin
from .roi_pool import ROI_POOL_ID, ROI_POOL_NAME, register_roi_pool_plugin, roi_pool

#: ONNX node names of the plugins.
PLUGIN_NAMES = (PLUGIN_NAME, ROI_POOL_NAME)


def register_plugins() -> None:
    """Register every plugin of this package with TensorRT (idempotent)."""
    register_msda_plugin()
    register_roi_pool_plugin()


__all__ = [
    'PLUGIN_ID',
    'PLUGIN_MODES',
    'PLUGIN_NAMES',
    'ROI_POOL_ID',
    'export_msda_as_plugin',
    'register_plugins',
    'roi_pool',
]
