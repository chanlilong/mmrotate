# Copyright (c) OpenMMLab. All rights reserved.
"""Triton kernels of ``merge_scales``.

The output is ``max(a1 * s + b1, a2 * s + b2)`` with ``s = sum(k_n * x_n) + t``.

The maps ``x_n`` are channels-last. The coefficients are ``[B, N + 5, C]``: ``k_1 .. k_N``, ``t``,
``a1``, ``b1``, ``a2``, ``b2``. Sums over the pixels are stored per block of pixels and added up in
torch. Kernels take three maps; with fewer, the last pointers are not read.
"""

import triton
from triton import language as tl


def _configs(blocks: tuple[int, ...]) -> list:
    return [triton.Config({'BLOCK_P': bp}, num_warps=nw) for bp in blocks for nw in (4, 8)]


@triton.jit
def _merged(x0, x1, x2, coef_ptr, offs_c, m_c, N: tl.constexpr, C: tl.constexpr):  # noqa: ANN202
    """``(s, a1 * s + b1, a2 * s + b2, a1, a2)`` of a tile; ``coef_ptr`` is at the image's rows."""
    s = tl.load(coef_ptr + N * C + offs_c, mask=m_c, other=0.0)[None, :]
    s = s + tl.load(coef_ptr + offs_c, mask=m_c, other=0.0)[None, :] * x0
    if N > 1:
        s = s + tl.load(coef_ptr + C + offs_c, mask=m_c, other=0.0)[None, :] * x1
    if N > 2:
        s = s + tl.load(coef_ptr + 2 * C + offs_c, mask=m_c, other=0.0)[None, :] * x2
    a1 = tl.load(coef_ptr + (N + 1) * C + offs_c, mask=m_c, other=0.0)[None, :]
    b1 = tl.load(coef_ptr + (N + 2) * C + offs_c, mask=m_c, other=0.0)[None, :]
    a2 = tl.load(coef_ptr + (N + 3) * C + offs_c, mask=m_c, other=0.0)[None, :]
    b2 = tl.load(coef_ptr + (N + 4) * C + offs_c, mask=m_c, other=0.0)[None, :]
    return s, a1 * s + b1, a2 * s + b2, a1, a2


@triton.jit
def _load_maps(x0_ptr, x1_ptr, x2_ptr, cells, m, N: tl.constexpr):  # noqa: ANN202
    x0 = tl.load(x0_ptr + cells, mask=m, other=0.0).to(tl.float32)
    x1 = x0
    x2 = x0
    if N > 1:
        x1 = tl.load(x1_ptr + cells, mask=m, other=0.0).to(tl.float32)
    if N > 2:
        x2 = tl.load(x2_ptr + cells, mask=m, other=0.0).to(tl.float32)
    return x0, x1, x2


@triton.autotune(configs=_configs((16, 32)), key=['C', 'N'])
@triton.jit
def moments_kernel(
    out_ptr,  # [B, blocks, N, 2, C]: sums of x and x^2 over a block of pixels
    x0_ptr,  # [B, HW, C]
    x1_ptr,
    x2_ptr,
    HW,
    BLOCKS,
    N: tl.constexpr,
    C: tl.constexpr,
    PIXELS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
) -> None:
    """Per-channel sums of every map."""
    blk = tl.program_id(0)
    b = tl.program_id(1)
    offs_c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    out = out_ptr + (b * BLOCKS + blk).to(tl.int64) * (N * 2 * C) + offs_c
    for n in tl.static_range(N):
        first = tl.zeros([BLOCK_C], dtype=tl.float32)
        second = tl.zeros([BLOCK_C], dtype=tl.float32)
        for p0 in range(0, PIXELS, BLOCK_P):
            p = blk * PIXELS + p0 + tl.arange(0, BLOCK_P)
            m = (p < HW)[:, None] & m_c[None, :]
            cells = (b * HW + p).to(tl.int64)[:, None] * C + offs_c[None, :]
            if n == 0:
                x = tl.load(x0_ptr + cells, mask=m, other=0.0).to(tl.float32)
            elif n == 1:
                x = tl.load(x1_ptr + cells, mask=m, other=0.0).to(tl.float32)
            else:
                x = tl.load(x2_ptr + cells, mask=m, other=0.0).to(tl.float32)
            first += tl.sum(x, axis=0)
            second += tl.sum(x * x, axis=0)
        tl.store(out + n * 2 * C, first, mask=m_c)
        tl.store(out + (n * 2 + 1) * C, second, mask=m_c)


@triton.autotune(configs=_configs((8, 16)), key=['C', 'N'])
@triton.jit
def merge_fwd_kernel(
    out_ptr,  # [B, HW, C]
    coef_ptr,  # [B, N + 5, C]
    x0_ptr,  # [B, HW, C]
    x1_ptr,
    x2_ptr,
    HW,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
) -> None:
    p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    b = tl.program_id(1)
    offs_c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    m = (p < HW)[:, None] & m_c[None, :]
    cells = (b * HW + p).to(tl.int64)[:, None] * C + offs_c[None, :]
    x0, x1, x2 = _load_maps(x0_ptr, x1_ptr, x2_ptr, cells, m, N)
    _, first, second, _, _ = _merged(x0, x1, x2, coef_ptr + b * (N + 5) * C, offs_c, m_c, N, C)
    tl.store(out_ptr + cells, tl.maximum(first, second).to(out_ptr.dtype.element_ty), mask=m)


@triton.autotune(configs=_configs((8, 16)), key=['C', 'N'])
@triton.jit
def merge_coef_grad_kernel(
    out_ptr,  # [B, blocks, N + 5, C]: gradient of the coefficients from a block of pixels
    grad_ptr,  # [B, HW, C]: gradient of the output
    coef_ptr,
    x0_ptr,
    x1_ptr,
    x2_ptr,
    HW,
    BLOCKS,
    N: tl.constexpr,
    C: tl.constexpr,
    PIXELS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
) -> None:
    blk = tl.program_id(0)
    b = tl.program_id(1)
    offs_c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    k0 = tl.zeros([BLOCK_C], dtype=tl.float32)
    k1 = tl.zeros([BLOCK_C], dtype=tl.float32)
    k2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    t = tl.zeros([BLOCK_C], dtype=tl.float32)
    da1 = tl.zeros([BLOCK_C], dtype=tl.float32)
    db1 = tl.zeros([BLOCK_C], dtype=tl.float32)
    da2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    db2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    for p0 in range(0, PIXELS, BLOCK_P):
        p = blk * PIXELS + p0 + tl.arange(0, BLOCK_P)
        m = (p < HW)[:, None] & m_c[None, :]
        cells = (b * HW + p).to(tl.int64)[:, None] * C + offs_c[None, :]
        x0, x1, x2 = _load_maps(x0_ptr, x1_ptr, x2_ptr, cells, m, N)
        s, first, second, a1, a2 = _merged(
            x0, x1, x2, coef_ptr + b * (N + 5) * C, offs_c, m_c, N, C
        )
        g = tl.load(grad_ptr + cells, mask=m, other=0.0).to(tl.float32)
        g1 = tl.where(first > second, g, tl.where(first == second, 0.5 * g, 0.0))  # as torch.max
        g2 = g - g1
        gs = g1 * a1 + g2 * a2
        k0 += tl.sum(gs * x0, axis=0)
        if N > 1:
            k1 += tl.sum(gs * x1, axis=0)
        if N > 2:
            k2 += tl.sum(gs * x2, axis=0)
        t += tl.sum(gs, axis=0)
        da1 += tl.sum(g1 * s, axis=0)
        db1 += tl.sum(g1, axis=0)
        da2 += tl.sum(g2 * s, axis=0)
        db2 += tl.sum(g2, axis=0)
    out = out_ptr + (b * BLOCKS + blk).to(tl.int64) * ((N + 5) * C) + offs_c
    tl.store(out, k0, mask=m_c)
    if N > 1:
        tl.store(out + C, k1, mask=m_c)
    if N > 2:
        tl.store(out + 2 * C, k2, mask=m_c)
    tl.store(out + N * C, t, mask=m_c)
    tl.store(out + (N + 1) * C, da1, mask=m_c)
    tl.store(out + (N + 2) * C, db1, mask=m_c)
    tl.store(out + (N + 3) * C, da2, mask=m_c)
    tl.store(out + (N + 4) * C, db2, mask=m_c)


@triton.autotune(configs=_configs((8, 16)), key=['C', 'N'])
@triton.jit
def merge_map_grad_kernel(
    d0_ptr,  # [B, HW, C] out: gradient of every map
    d1_ptr,
    d2_ptr,
    grad_ptr,  # [B, HW, C]: gradient of the output
    coef_ptr,
    moment_ptr,  # [B, N, 2, C]: gradient of the sums of x and x^2
    x0_ptr,
    x1_ptr,
    x2_ptr,
    HW,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
) -> None:
    """Gradient of the maps, through the merged output and through their moments."""
    p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    b = tl.program_id(1)
    offs_c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    m = (p < HW)[:, None] & m_c[None, :]
    cells = (b * HW + p).to(tl.int64)[:, None] * C + offs_c[None, :]
    x0, x1, x2 = _load_maps(x0_ptr, x1_ptr, x2_ptr, cells, m, N)
    coef = coef_ptr + b * (N + 5) * C
    _, first, second, a1, a2 = _merged(x0, x1, x2, coef, offs_c, m_c, N, C)
    g = tl.load(grad_ptr + cells, mask=m, other=0.0).to(tl.float32)
    slope = tl.where(first > second, a1, tl.where(first == second, 0.5 * (a1 + a2), a2))
    gs = g * slope
    moment = moment_ptr + b * (N * 2 * C) + offs_c
    for n in tl.static_range(N):
        k = tl.load(coef + n * C + offs_c, mask=m_c, other=0.0)[None, :]
        u = tl.load(moment + n * 2 * C, mask=m_c, other=0.0)[None, :]
        v = tl.load(moment + (n * 2 + 1) * C, mask=m_c, other=0.0)[None, :]
        if n == 0:
            d = gs * k + u + 2.0 * v * x0
            tl.store(d0_ptr + cells, d.to(d0_ptr.dtype.element_ty), mask=m)
        elif n == 1:
            d = gs * k + u + 2.0 * v * x1
            tl.store(d1_ptr + cells, d.to(d1_ptr.dtype.element_ty), mask=m)
        else:
            d = gs * k + u + 2.0 * v * x2
            tl.store(d2_ptr + cells, d.to(d2_ptr.dtype.element_ty), mask=m)
