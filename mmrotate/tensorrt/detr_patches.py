# Copyright (c) OpenMMLab. All rights reserved.
"""Export patches of the query-based heads (RiO-DETRv2 and Dynamic DETR).

Applied by :func:`~mmrotate.tensorrt.export_patches.export_mode`, on instances only and undone
afterwards. Every replacement computes what the original computes:

- ``RotatedDeformableAttention`` (RiO-DETRv2): the ``MSDAFused`` plugin node of the ViT-CoMer
  attention. Its kernel adds offsets in cells to a reference point, so the box centre is the
  reference and the rotated offsets are converted to cells.
- ``MultiLevelRotatedRoIPool`` (Dynamic DETR): the ``RotatedRoIPool`` plugin node, which pools all
  boxes at once, each from its own level.
- ``DynamicConv``: the PyTorch form (filters, batched matmul, LayerNorm).
- ``DynamicEncoderLayer``: the PyTorch form, with explicit casts around the bilinear resize
  (autocast runs it in fp32, which the exporter does not record). Its DCNv2 layers have their own
  patch.
- ``RotatedRiODETRHead.anchors``: a constant for the static input shape.
- ``wrap_unit``: ``x - floor(x)`` instead of ``fmod``, which TensorRT's ONNX parser lacks.
- ``AmpLayerNorm`` (fast CoMer): fp32 between casts. In torch the low-precision LayerNorm
  accumulates in fp32 too; a TensorRT fp16 LayerNorm would overflow on large tokens.

Without plugins (``--msda gridsample``) the first two become ``grid_sample`` in fp32: standard ONNX
ops, slower, and for the RoI pooling all boxes are sampled from every level.
"""

from __future__ import annotations

import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mmrotate.models.backbones.comer_fast.modules import AmpLayerNorm
from mmrotate.models.backbones.cradiov4.ms_deform_attn import multi_scale_deformable_attn
from mmrotate.models.dense_heads.dynamic_detr.decoder import DynamicConv
from mmrotate.models.dense_heads.dynamic_detr.encoder import DynamicEncoderLayer
from mmrotate.models.dense_heads.dynamic_detr.roi_pool import MultiLevelRotatedRoIPool
from mmrotate.models.dense_heads.rio_detr import refinement
from mmrotate.models.dense_heads.rio_detr.decoder import RotatedDeformableAttention
from mmrotate.models.dense_heads.rio_detr.head import RotatedRiODETRHead
from mmrotate.models.layers.rroi_align_triton import roi_geometry

from .attention import low_dtype
from .plugins.msda import MSDAExportFunction
from .plugins.ptx import tracing_paused
from .plugins.roi_pool import roi_pool

#: Modules that become plugin nodes.
PLUGIN_MODULES = (RotatedDeformableAttention, MultiLevelRotatedRoIPool)


def wrap_unit_floor(angle: Tensor) -> Tensor:
    """``wrap_unit`` without ``fmod``."""
    return angle - angle.floor()


def _rotated_attention(plugin: bool) -> Callable[..., Tensor]:
    def forward(
        self: RotatedDeformableAttention,
        query: Tensor,
        boxes: Tensor,
        memory: Tensor,
        shapes: Tensor,
        extent: Tensor,
    ) -> Tensor:
        points = self.sampling_points(query, boxes) / extent
        logits = self.attention_weights(query).unflatten(-1, (self.shape[0], -1))
        value = self.value_proj(memory).unflatten(-1, (self.shape[0], -1))
        if plugin:
            centre = boxes[..., :2] / extent
            with tracing_paused():
                cells = shapes.flip(-1).to(points.dtype)[:, None]  # (w, h) per level
            offsets = (points - centre[:, :, None, None, None]) * cells
            out = MSDAExportFunction.apply(value, shapes, centre[:, :, None], offsets, logits)
        else:
            weights = logits.softmax(-1).unflatten(-1, self.shape[1:])
            out = multi_scale_deformable_attn(value, shapes, points, weights, 'pytorch')
        return self.output_proj(out.flatten(-2))

    return forward


class _PyramidCache:
    """The flattened pyramid, made once for all decoder stages of a forward pass."""

    def __init__(self) -> None:
        self.source: Tensor | None = None
        self.result: tuple[Tensor, Tensor] | None = None

    def __call__(self, features: list[Tensor]) -> tuple[Tensor, Tensor]:
        if self.source is not features[0]:
            dtype = low_dtype(features[0])
            memory = torch.cat([f.to(dtype).flatten(2).transpose(1, 2) for f in features], dim=1)
            shapes = [[int(n) for n in f.shape[-2:]] for f in features]
            with tracing_paused():
                shapes = torch.tensor(shapes, device=memory.device)
            self.source, self.result = features[0], (memory, shapes)
        return self.result


def _scaled_rois(pool: MultiLevelRotatedRoIPool, boxes: Tensor) -> tuple[Tensor, Tensor]:
    """``[K, 6]`` RoIs on the map of their own level, and that level, ``[K]``."""
    B, Q = (int(n) for n in boxes.shape[:2])
    boxes = boxes.detach().float()
    levels = pool.levels(boxes).flatten()
    with tracing_paused():
        batch = torch.arange(B, device=boxes.device, dtype=boxes.dtype).repeat_interleave(Q)
        scales = torch.tensor([1 / s for s in pool.strides], device=boxes.device)
    boxes = boxes.reshape(-1, 5)
    rois = [batch[:, None], boxes[:, :4] * scales[levels][:, None], boxes[:, 4:]]
    return torch.cat(rois, dim=1), levels


def _pool_plugin(cache: _PyramidCache) -> Callable[..., Tensor]:
    def forward(self: MultiLevelRotatedRoIPool, features: list[Tensor], boxes: Tensor) -> Tensor:
        memory, shapes = cache(features)
        rois, levels = _scaled_rois(self, boxes)
        geometry, _ = roi_geometry(
            rois, (self.roi_size,) * 2, 1.0, self.sampling_ratio, True, True, False
        )
        return roi_pool(memory, shapes, geometry, levels.int(), self.roi_size, self.sampling_ratio)

    return forward


def _pool_gridsample(
    self: MultiLevelRotatedRoIPool, features: list[Tensor], boxes: Tensor
) -> Tensor:
    """The same bins from ``grid_sample``: all boxes on every level, then a level mask."""
    B, Q = (int(n) for n in boxes.shape[:2])
    R, S = self.roi_size, self.sampling_ratio
    rois, levels = _scaled_rois(self, boxes)
    geometry, _ = roi_geometry(rois, (R, R), 1.0, S, True, True, False)
    _, cx, cy, left, top, bin_w, bin_h, cos, sin = geometry[..., None].unbind(1)
    with tracing_paused():
        steps = (torch.arange(R * S, device=boxes.device, dtype=torch.float32) + 0.5) / S
        # Samples grouped by bin: [R * R, S * S] -> flat.
        order = torch.arange((R * S) ** 2, device=boxes.device).view(R, S, R, S)
        order = order.transpose(1, 2).flatten()
        row, col = steps[order // (R * S)], steps[order % (R * S)]
    xx, yy = left + col * bin_w, top + row * bin_h
    x = xx * cos + yy * sin + cx
    y = yy * cos - xx * sin + cy
    out = 0.0
    for i, feature in enumerate(features):
        C, h, w = (int(n) for n in feature.shape[1:])
        inside = (x >= -1) & (x <= w) & (y >= -1) & (y <= h) & (levels[:, None] == i)
        grid = torch.stack(
            [(2 * x.clamp(0, w - 1) + 1) / w - 1, (2 * y.clamp(0, h - 1) + 1) / h - 1], dim=-1
        )
        sampled = F.grid_sample(
            feature.float(), grid.view(B, Q, -1, 2), padding_mode='border', align_corners=False
        )
        out = out + sampled.permute(0, 2, 3, 1).reshape(B * Q, -1, C) * inside[..., None]
    return out.view(B * Q, R * R, S * S, C).mean(2)


def _resize(x: Tensor, size: torch.Size) -> Tensor:
    out = F.interpolate(x.float(), size=size, mode='bilinear', align_corners=False)
    return out.to(low_dtype(x))


def _constant_anchors(
    self: RotatedRiODETRHead, features: tuple[Tensor, ...], unit: float
) -> Tensor:
    """``anchors`` outside the trace: they depend on the (static) shapes only."""
    with tracing_paused():
        return RotatedRiODETRHead.anchors(self, features, unit)


def _fp32_layer_norm(self: AmpLayerNorm, x: Tensor) -> Tensor:
    dtype = low_dtype(x)
    with torch.autocast(x.device.type, enabled=False):
        out = F.layer_norm(x.float(), self.normalized_shape, self.weight, self.bias, self.eps)
    return out.to(dtype)


@contextmanager
def detr_export_mode(model: nn.Module, plugin: bool) -> Iterator[list[str]]:
    """Patch the modules listed above in ``model``; yields their names.

    Args:
        model: The detector.
        plugin: Export attention and RoI pooling as plugin nodes (needs CUDA and Triton) instead
            of ``grid_sample``.
    """
    patched: list[str] = []
    undo: list[Callable[[], None]] = []

    def patch(module: nn.Module, name: str, value: object) -> None:
        # Instance attributes shadow the class's methods and go away with ``delattr``.
        had, old = name in module.__dict__, module.__dict__.get(name)
        setattr(module, name, value)
        undo.append(lambda: setattr(module, name, old) if had else delattr(module, name))

    cache = _PyramidCache()
    original_wrap = refinement.wrap_unit
    for name, module in model.named_modules():
        if isinstance(module, RotatedDeformableAttention):
            patch(module, 'forward', types.MethodType(_rotated_attention(plugin), module))
        elif isinstance(module, MultiLevelRotatedRoIPool):
            forward = _pool_plugin(cache) if plugin else _pool_gridsample
            patch(module, 'forward', types.MethodType(forward, module))
        elif isinstance(module, DynamicConv):
            patch(module, 'backend', 'torch')
        elif isinstance(module, DynamicEncoderLayer):
            patch(module, '_fused', module._reference)
            patch(module, '_resize', _resize)
        elif isinstance(module, RotatedRiODETRHead):
            patch(module, 'anchors', types.MethodType(_constant_anchors, module))
        elif isinstance(module, AmpLayerNorm):
            patch(module, 'forward', types.MethodType(_fp32_layer_norm, module))
        else:
            continue
        patched.append(name)
    refinement.wrap_unit = wrap_unit_floor
    try:
        yield patched
    finally:
        refinement.wrap_unit = original_wrap
        for fn in reversed(undo):
            fn()
