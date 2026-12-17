# Copyright (c) OpenMMLab. All rights reserved.
"""Triton kernels of deformable convolutions that share offsets and masks.

The sample table (``key``, ``ly``, ``lx``, ``weight``) is the one of ``function.py``, built by one
kernel. A sample outside the map has the key ``R``, one past the last cell, and is never read.
"""

import triton
from triton import language as tl


def _configs(blocks: tuple[int, ...], warps: tuple[int, ...] = (2, 4, 8)) -> list:
    return [triton.Config({'BLOCK_S': bs}, num_warps=nw) for bs in blocks for nw in warps]


@triton.jit
def sample_table_kernel(
    offset_ptr,  # [B, 2 * KH * KW, H, W]
    mask_ptr,  # [B, KH * KW, H, W]
    key_ptr,  # [B * H * W * KH * KW] int32: top-left cell on the padded map
    ly_ptr,
    lx_ptr,
    weight_ptr,
    B,
    H,
    W,
    HF,  # float(H): an int argument of 1 becomes a constant that cannot be cast
    WF,
    R,
    KH: tl.constexpr,
    KW: tl.constexpr,
    BLOCK_P: tl.constexpr,
) -> None:
    """Position and weight of every sample, on the map padded by one cell on every side."""
    p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    area = H * W
    m = p < B * area
    b = p // area
    hw = p % area
    row = (hw // W).to(tl.float32)
    col = (hw % W).to(tl.float32)
    for k in tl.static_range(KH * KW):
        plane = (b * (KH * KW) + k).to(tl.int64) * area
        # offsets are [dy0, dx0, dy1, dx1, ...] along the channels
        off = (b * (2 * KH * KW) + 2 * k).to(tl.int64) * area + hw
        dy = tl.load(offset_ptr + off, mask=m, other=0.0).to(tl.float32)
        dx = tl.load(offset_ptr + off + area, mask=m, other=0.0).to(tl.float32)
        y = dy + row + (k // KW - KH // 2) + 1
        x = dx + col + (k % KW - KW // 2) + 1
        inside = (y >= 0) & (y < HF + 1) & (x >= 0) & (x < WF + 1)
        y = tl.where(inside, y, 0.0)
        x = tl.where(inside, x, 0.0)
        y0 = tl.minimum(tl.floor(y), HF)
        x0 = tl.minimum(tl.floor(x), WF)
        key = (b * (H + 2) + y0.to(tl.int32)) * (W + 2) + x0.to(tl.int32)
        weight = tl.load(mask_ptr + plane + hw, mask=m, other=0.0).to(tl.float32)
        s = p * (KH * KW) + k
        tl.store(key_ptr + s, tl.where(inside, key, R), mask=m)
        tl.store(ly_ptr + s, y - y0, mask=m)
        tl.store(lx_ptr + s, x - x0, mask=m)
        tl.store(weight_ptr + s, tl.where(inside, weight, 0.0), mask=m)


@triton.jit
def _load_corners(inp_ptr, key, offs_c, m, C, WP):  # noqa: ANN202
    base = key.to(tl.int64)[:, None] * C + offs_c[None, :]
    down = WP.to(tl.int64) * C
    v1 = tl.load(inp_ptr + base, mask=m, other=0.0).to(tl.float32)
    v2 = tl.load(inp_ptr + base + C, mask=m, other=0.0).to(tl.float32)
    v3 = tl.load(inp_ptr + base + down, mask=m, other=0.0).to(tl.float32)
    v4 = tl.load(inp_ptr + base + down + C, mask=m, other=0.0).to(tl.float32)
    return v1, v2, v3, v4


@triton.autotune(configs=_configs((4, 8, 16)), key=['C'])
@triton.jit
def shared_sample_kernel(
    inp_ptr,  # [R, C]: padded channels-last map
    key_ptr,  # [S]
    ly_ptr,
    lx_ptr,
    weight_ptr,
    out_ptr,  # [S, C]
    S,
    R,
    WP,
    C: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """``out[s] = weight[s] * bilinear(map, s)``."""
    s = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    m_s = s < S
    m_out = m_s[:, None] & (offs_c < C)[None, :]
    key = tl.load(key_ptr + s, mask=m_s, other=R)
    ly = tl.load(ly_ptr + s, mask=m_s, other=0.0)[:, None]
    lx = tl.load(lx_ptr + s, mask=m_s, other=0.0)[:, None]
    weight = tl.load(weight_ptr + s, mask=m_s, other=0.0)[:, None]
    m = m_out & (key < R)[:, None]
    v1, v2, v3, v4 = _load_corners(inp_ptr, key, offs_c, m, C, WP)
    out = (1.0 - ly) * ((1.0 - lx) * v1 + lx * v2) + ly * ((1.0 - lx) * v3 + lx * v4)
    out_offs = s.to(tl.int64)[:, None] * C + offs_c[None, :]
    tl.store(out_ptr + out_offs, (weight * out).to(out_ptr.dtype.element_ty), mask=m_out)


@triton.autotune(configs=_configs((4, 8, 16)), key=['C'])
@triton.jit
def resample_grad_kernel(
    inp_ptr,  # [R, C]
    grad_ptr,  # [S, C]: gradient of the samples
    key_ptr,
    ly_ptr,
    lx_ptr,
    weight_ptr,
    out_ptr,  # [S, C] out: the samples again, for the weight's gradient
    dy_ptr,  # [S] out
    dx_ptr,
    dm_ptr,
    S,
    R,
    WP,
    C: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """The samples and the gradients of their positions and masks, from one read of the map."""
    s = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
    m_s = s < S
    key = tl.load(key_ptr + s, mask=m_s, other=R)
    ly = tl.load(ly_ptr + s, mask=m_s, other=0.0)[:, None]
    lx = tl.load(lx_ptr + s, mask=m_s, other=0.0)[:, None]
    weight = tl.load(weight_ptr + s, mask=m_s, other=0.0)
    dy = tl.zeros([BLOCK_S], dtype=tl.float32)
    dx = tl.zeros([BLOCK_S], dtype=tl.float32)
    dm = tl.zeros([BLOCK_S], dtype=tl.float32)
    for c0 in tl.static_range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        m_out = m_s[:, None] & (offs_c < C)[None, :]
        m = m_out & (key < R)[:, None]
        v1, v2, v3, v4 = _load_corners(inp_ptr, key, offs_c, m, C, WP)
        offs = s.to(tl.int64)[:, None] * C + offs_c[None, :]
        g = tl.load(grad_ptr + offs, mask=m_out, other=0.0).to(tl.float32)
        top = (1.0 - lx) * v1 + lx * v2
        bottom = (1.0 - lx) * v3 + lx * v4
        sample = (1.0 - ly) * top + ly * bottom
        out = (weight[:, None] * sample).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, out, mask=m_out)
        dy += tl.sum(g * (bottom - top), axis=1)
        dx += tl.sum(g * ((1.0 - ly) * (v2 - v1) + ly * (v4 - v3)), axis=1)
        dm += tl.sum(g * sample, axis=1)
    tl.store(dy_ptr + s, dy * weight, mask=m_s)
    tl.store(dx_ptr + s, dx * weight, mask=m_s)
    tl.store(dm_ptr + s, dm, mask=m_s)


@triton.autotune(configs=_configs((1, 2, 4), (1, 2)), key=['C'])
@triton.jit
def shared_map_grad_kernel(
    out_ptr,  # [B, H, W, C]: gradient of the map, without padding
    grad_ptr,  # [S, C]: gradient of the samples
    perm_ptr,  # sorted position -> sample
    lo_ptr,  # [R + 1]: run of every key in the sorted keys
    hi_ptr,
    ly_ptr,
    lx_ptr,
    weight_ptr,
    H,
    W,
    C: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """One program owns a pixel and sums the four runs of samples that touch it: no atomics."""
    r = tl.program_id(0)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    x = r % W
    y = (r // W) % H
    b = r // W // H
    role = tl.arange(0, 4)
    rx = role % 2  # the pixel is the sample's right corner
    ry = role // 2  # the pixel is the sample's bottom corner
    keys = (b * (H + 2) + y + 1 - ry) * (W + 2) + x + 1 - rx
    lo = tl.load(lo_ptr + keys)
    hi = tl.load(hi_ptr + keys)
    n_max = tl.max(hi - lo)
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for it in range(0, n_max, BLOCK_S):
        offs = lo[:, None] + it + tl.arange(0, BLOCK_S)[None, :]
        m = offs < hi[:, None]
        s = tl.load(perm_ptr + offs, mask=m, other=0).to(tl.int64)
        ly = tl.load(ly_ptr + s, mask=m, other=0.0)
        lx = tl.load(lx_ptr + s, mask=m, other=0.0)
        weight = tl.load(weight_ptr + s, mask=m, other=0.0)
        wy = tl.where(ry[:, None] == 1, ly, 1.0 - ly)
        wx = tl.where(rx[:, None] == 1, lx, 1.0 - lx)
        g = tl.load(
            grad_ptr + s[:, :, None] * C + offs_c[None, None, :],
            mask=m[:, :, None] & m_c[None, None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(tl.sum((wy * wx * weight)[:, :, None] * g, axis=1), axis=0)
    tl.store(out_ptr + r.to(tl.int64) * C + offs_c, acc.to(out_ptr.dtype.element_ty), mask=m_c)
