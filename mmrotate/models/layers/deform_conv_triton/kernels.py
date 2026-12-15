# Copyright (c) OpenMMLab. All rights reserved.
"""Triton kernels of the deformable convolution: bilinear sampling and its coordinate gradient.

A sample is given by the index ``key`` of its top-left pixel in a channels-last map and the
fractions ``ly`` / ``lx`` towards the next row / column. ``function.py`` pads the map by one
zero cell, so all four corners exist, and gives samples outside the map a ``mask`` of 0. The
gradient of the map itself uses the kernels of ``rroi_align_triton``.
"""

import triton
from triton import language as tl


def _configs() -> list:
    return [triton.Config({'BLOCK_S': bs}, num_warps=nw) for bs in (4, 8, 16) for nw in (2, 4, 8)]


@triton.jit
def _corners(inp_ptr, key, offs_c, m, C, W):  # noqa: ANN202
    base = key.to(tl.int64)[:, None] * C + offs_c[None, :]
    down = W.to(tl.int64) * C
    v1 = tl.load(inp_ptr + base, mask=m, other=0.0).to(tl.float32)
    v2 = tl.load(inp_ptr + base + C, mask=m, other=0.0).to(tl.float32)
    v3 = tl.load(inp_ptr + base + down, mask=m, other=0.0).to(tl.float32)
    v4 = tl.load(inp_ptr + base + down + C, mask=m, other=0.0).to(tl.float32)
    return v1, v2, v3, v4


@triton.autotune(configs=_configs(), key=['C'])
@triton.jit
def sample_kernel(
    inp_ptr,  # [R, C]: channels-last map, R = B * H * W
    key_ptr,  # [S] int32
    ly_ptr,  # [S]
    lx_ptr,
    mask_ptr,  # [S]
    out_ptr,  # [S, C]
    S,
    C,
    W,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """``out[s] = mask[s] * bilinear(map, s)``."""
    s = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    m_s = s < S
    m = m_s[:, None] & (offs_c < C)[None, :]
    key = tl.load(key_ptr + s, mask=m_s, other=0)
    ly = tl.load(ly_ptr + s, mask=m_s, other=0.0)[:, None]
    lx = tl.load(lx_ptr + s, mask=m_s, other=0.0)[:, None]
    weight = tl.load(mask_ptr + s, mask=m_s, other=0.0)[:, None]
    v1, v2, v3, v4 = _corners(inp_ptr, key, offs_c, m, C, W)
    out = (1.0 - ly) * ((1.0 - lx) * v1 + lx * v2) + ly * ((1.0 - lx) * v3 + lx * v4)
    out_offs = s.to(tl.int64)[:, None] * C + offs_c[None, :]
    tl.store(out_ptr + out_offs, (weight * out).to(out_ptr.dtype.element_ty), mask=m)


@triton.autotune(configs=_configs(), key=['C'])
@triton.jit
def coordinate_grad_kernel(
    inp_ptr,  # [R, C]
    grad_ptr,  # [S, C]: gradient of the samples
    key_ptr,
    ly_ptr,
    lx_ptr,
    mask_ptr,
    dy_ptr,  # [S] out: gradient of the sample's y
    dx_ptr,  # [S] out: gradient of the sample's x
    dm_ptr,  # [S] out: gradient of the sample's mask
    S,
    C,
    W,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """Gradients of the sample positions and masks."""
    s = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
    m_s = s < S
    key = tl.load(key_ptr + s, mask=m_s, other=0)
    ly = tl.load(ly_ptr + s, mask=m_s, other=0.0)[:, None]
    lx = tl.load(lx_ptr + s, mask=m_s, other=0.0)[:, None]
    weight = tl.load(mask_ptr + s, mask=m_s, other=0.0)
    dy = tl.zeros([BLOCK_S], dtype=tl.float32)
    dx = tl.zeros([BLOCK_S], dtype=tl.float32)
    dm = tl.zeros([BLOCK_S], dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        m = m_s[:, None] & (offs_c < C)[None, :]
        v1, v2, v3, v4 = _corners(inp_ptr, key, offs_c, m, C, W)
        offs = s.to(tl.int64)[:, None] * C + offs_c[None, :]
        g = tl.load(grad_ptr + offs, mask=m, other=0.0).to(tl.float32)
        top = (1.0 - lx) * v1 + lx * v2
        bottom = (1.0 - lx) * v3 + lx * v4
        dy += tl.sum(g * (bottom - top), axis=1)
        dx += tl.sum(g * ((1.0 - ly) * (v2 - v1) + ly * (v4 - v3)), axis=1)
        dm += tl.sum(g * ((1.0 - ly) * top + ly * bottom), axis=1)
    tl.store(dy_ptr + s, dy * weight, mask=m_s)
    tl.store(dx_ptr + s, dx * weight, mask=m_s)
    tl.store(dm_ptr + s, dm, mask=m_s)
