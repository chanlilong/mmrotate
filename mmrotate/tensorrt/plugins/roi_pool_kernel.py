# Copyright (c) OpenMMLab. All rights reserved.
"""Rotated RoI pooling from a whole pyramid in one launch, with TensorRT's argument order.

The sampling is that of ``mmrotate/models/layers/rroi_align_triton/kernels.py`` (whose helper
``_sample_points`` is reused). There, every pyramid level is a separate launch on the boxes that
belong to it, which needs tensors whose size depends on the data. Here the levels are
concatenated and every box brings the number of its own level, so all shapes are static.
"""

import triton
from triton import language as tl

from mmrotate.models.layers.rroi_align_triton.kernels import _sample_points


@triton.jit
def roi_pool_fwd_trt_kernel(
    memory_ptr,  # [B, I, C]: the levels, each in row-major order
    shapes_ptr,  # [L, 2] (h, w)
    geo_ptr,  # [K, 9] float32, see roi_geometry
    level_ptr,  # [K]
    I,  # noqa: E741
    out_ptr,  # [K, R * R, C]
    C: tl.constexpr,
    L: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    n = tl.program_id(0)
    p = tl.program_id(1)
    offs_c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = offs_c < C

    level = tl.load(level_ptr + n).to(tl.int32)
    H = tl.load(shapes_ptr + level * 2).to(tl.int32)
    W = tl.load(shapes_ptr + level * 2 + 1).to(tl.int32)
    start = tl.zeros([], dtype=tl.int32)
    for lv in tl.static_range(L - 1):
        size = (tl.load(shapes_ptr + lv * 2) * tl.load(shapes_ptr + lv * 2 + 1)).to(tl.int32)
        start += tl.where(level > lv, size, 0)

    s = tl.arange(0, S * S)
    side = tl.full([], S, dtype=tl.int32)
    b, inside, y_low, x_low, ly, lx = _sample_points(
        geo_ptr, n, p // R, p % R, s // S, s % S, side, side, H, W
    )
    m = inside[:, None] & m_c[None, :]
    y_high = tl.minimum(y_low + 1, H - 1)
    x_high = tl.minimum(x_low + 1, W - 1)
    base = b.to(tl.int64) * I + start
    c = offs_c[None, :]
    v1 = tl.load(memory_ptr + (base + y_low * W + x_low)[:, None] * C + c, mask=m, other=0.0)
    v2 = tl.load(memory_ptr + (base + y_low * W + x_high)[:, None] * C + c, mask=m, other=0.0)
    v3 = tl.load(memory_ptr + (base + y_high * W + x_low)[:, None] * C + c, mask=m, other=0.0)
    v4 = tl.load(memory_ptr + (base + y_high * W + x_high)[:, None] * C + c, mask=m, other=0.0)
    ly = ly[:, None]
    lx = lx[:, None]
    low = (1.0 - lx) * v1.to(tl.float32) + lx * v2.to(tl.float32)
    high = (1.0 - lx) * v3.to(tl.float32) + lx * v4.to(tl.float32)
    out = tl.sum((1.0 - ly) * low + ly * high, axis=0) / (S * S)
    tl.store(
        out_ptr + (n.to(tl.int64) * (R * R) + p) * C + offs_c,
        out.to(out_ptr.dtype.element_ty),
        mask=m_c,
    )
