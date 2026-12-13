# Copyright (c) OpenMMLab. All rights reserved.
"""Triton kernels of rotated RoI align.

The algorithm is the CUDA kernel of looput/Rotated_ROIAlign
(https://github.com/looput/Rotated_ROIAlign, ``src/cuda/ROIAlignRotated_cuda.cu`` at commit
edf2bcf, MIT License, Copyright (c) 2019; itself edited from Caffe2's
``roi_align_rotated_op`` and maskrcnn-benchmark, Copyright (c) Facebook, Inc. and its
affiliates): every output bin averages a small grid of bilinear samples of the feature
map, the grid turned by the box angle about the box centre. The kernels are a rewrite
for Triton, not a copy, so no CUDA extension has to be compiled:

* The box geometry (centre, half sizes, bin sizes, ``cos`` / ``sin``, samples per bin) is
  computed once per box in torch (``function.py``) and passed in; the reference computes
  it again in every thread.
* The feature map is read channels-last and a program handles a block of channels of one
  bin at once, instead of one thread per output element. (Reading ``[B, C, H, W]`` memory
  in place, one plane per channel, measured 3 times slower than a channels-last copy.)
* The backward has no float ``atomicAdd``. The reference scatters every sample's gradient
  to its four pixels; boxes overlap, so the pixels race and the sum order changes from
  run to run. Here the samples are sorted by the pixel of their top-left corner and the
  program that *owns* a pixel sums what reaches it and stores it once (the scheme of
  ``cradiov4/msda_triton_bwd.py``, after the FlashAttention-2 backward). The gradient is
  deterministic.

Bilinear sampling is the reference's (``bilinear_interpolate``): a sample more than one
cell outside the map is 0; otherwise it is clamped into the map, and at the last row /
column both corners are that row / column, so the fraction is 0 there.
"""

import triton
from triton import language as tl


@triton.jit
def _sample_points(geo_ptr, n, ph, pw, iy, ix, gh, gw, H, W):  # noqa: ANN202
    """Where the samples ``(iy, ix)`` of bin ``(ph, pw)`` of box ``n`` land on the map.

    ``geo_ptr`` is the ``[K, 9]`` table of ``function.roi_geometry``: batch index, centre
    x / y, start x / y (minus half the size), bin width / height, cos and sin.

    Returns ``(batch index, inside, y_low, x_low, ly, lx)``; ``inside`` is the reference's
    "not more than one cell outside", ``ly`` / ``lx`` the fractions towards the next row /
    column (0 on the last one).
    """
    g = geo_ptr + n * 9
    b = tl.load(g).to(tl.int32)
    cx = tl.load(g + 1)
    cy = tl.load(g + 2)
    start_w = tl.load(g + 3)
    start_h = tl.load(g + 4)
    bin_w = tl.load(g + 5)
    bin_h = tl.load(g + 6)
    cos_t = tl.load(g + 7)
    sin_t = tl.load(g + 8)

    yy = start_h + ph * bin_h + (iy.to(tl.float32) + 0.5) * bin_h / gh.to(tl.float32)
    xx = start_w + pw * bin_w + (ix.to(tl.float32) + 0.5) * bin_w / gw.to(tl.float32)
    # Rotate about the centre and translate.
    x = xx * cos_t + yy * sin_t + cx
    y = yy * cos_t - xx * sin_t + cy

    hf = H.to(tl.float32)
    wf = W.to(tl.float32)
    inside = (y >= -1.0) & (y <= hf) & (x >= -1.0) & (x <= wf)
    # Clamped before the int cast, so a far-away sample cannot overflow it.
    y = tl.minimum(tl.maximum(y, 0.0), hf)
    x = tl.minimum(tl.maximum(x, 0.0), wf)
    y_int = y.to(tl.int32)
    x_int = x.to(tl.int32)
    y_low = tl.minimum(y_int, H - 1)
    x_low = tl.minimum(x_int, W - 1)
    ly = tl.where(y_int >= H - 1, 0.0, y - y_low.to(tl.float32))
    lx = tl.where(x_int >= W - 1, 0.0, x - x_low.to(tl.float32))
    return b, inside, y_low, x_low, ly, lx


@triton.autotune(
    configs=[triton.Config({'BLOCK_G': bg}, num_warps=nw) for bg in (2, 4, 8) for nw in (1, 2, 4)],
    key=['C', 'P'],
)
@triton.jit
def rroi_align_fwd_kernel(
    inp_ptr,  # [B, H, W, C]: channels-last memory
    geo_ptr,  # [K, 9] float32
    grid_ptr,  # [K, 2] int32 samples per bin (rows, columns)
    out_ptr,  # [K, P, C]
    C,
    H,
    W,
    PW,
    P,
    BLOCK_G: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    n = tl.program_id(0)
    p = tl.program_id(1)
    offs_c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    ph = p // PW
    pw = p % PW
    gh = tl.load(grid_ptr + n * 2)
    gw = tl.load(grid_ptr + n * 2 + 1)
    total = gh * gw

    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for g0 in range(0, total, BLOCK_G):
        s = g0 + tl.arange(0, BLOCK_G)
        m_s = s < total
        b, inside, y_low, x_low, ly, lx = _sample_points(
            geo_ptr, n, ph, pw, s // gw, s % gw, gh, gw, H, W
        )
        m = (m_s & inside)[:, None] & m_c[None, :]
        y_high = tl.minimum(y_low + 1, H - 1)
        x_high = tl.minimum(x_low + 1, W - 1)
        row_low = (b * H + y_low).to(tl.int64) * W
        row_high = (b * H + y_high).to(tl.int64) * W
        c = offs_c[None, :]
        v1 = tl.load(inp_ptr + (row_low + x_low)[:, None] * C + c, mask=m, other=0.0)
        v2 = tl.load(inp_ptr + (row_low + x_high)[:, None] * C + c, mask=m, other=0.0)
        v3 = tl.load(inp_ptr + (row_high + x_low)[:, None] * C + c, mask=m, other=0.0)
        v4 = tl.load(inp_ptr + (row_high + x_high)[:, None] * C + c, mask=m, other=0.0)
        hy = (1.0 - ly)[:, None]
        hx = (1.0 - lx)[:, None]
        ly2 = ly[:, None]
        lx2 = lx[:, None]
        acc += tl.sum(hy * (hx * v1 + lx2 * v2) + ly2 * (hx * v3 + lx2 * v4), axis=0)
    count = tl.maximum(total, 1).to(tl.float32)
    tl.store(out_ptr + (n * P + p).to(tl.int64) * C + offs_c, acc / count, mask=m_c)


@triton.jit
def rroi_align_bwd_sample_kernel(
    geo_ptr,
    grid_ptr,
    key_ptr,  # [K, P, GM] int32: pixel of the sample's top-left corner, or R
    ly_ptr,  # [K, P, GM]
    lx_ptr,
    H,
    W,
    PW,
    P,
    GWM,  # samples per bin row in the table (the largest any box has)
    GM,  # samples per bin in the table
    R,  # B * H * W: the key of a sample that touches nothing
    BLOCK_G: tl.constexpr,
) -> None:
    """The "sample" side of the backward: where every sample landed, as a sort key."""
    n = tl.program_id(0)
    p = tl.program_id(1)
    ph = p // PW
    pw = p % PW
    gh = tl.load(grid_ptr + n * 2)
    gw = tl.load(grid_ptr + n * 2 + 1)
    base = (n * P + p).to(tl.int64) * GM
    for g0 in range(0, GM, BLOCK_G):
        j = g0 + tl.arange(0, BLOCK_G)
        m_j = j < GM
        iy = j // GWM
        ix = j % GWM
        used = m_j & (iy < gh) & (ix < gw)
        b, inside, y_low, x_low, ly, lx = _sample_points(
            geo_ptr, n, ph, pw, iy, ix, tl.maximum(gh, 1), tl.maximum(gw, 1), H, W
        )
        key = (b * H + y_low) * W + x_low
        tl.store(key_ptr + base + j, tl.where(used & inside, key, R), mask=m_j)
        tl.store(ly_ptr + base + j, ly, mask=m_j)
        tl.store(lx_ptr + base + j, lx, mask=m_j)


@triton.jit
def segment_bounds_kernel(keys_ptr, lo_ptr, hi_ptr, S, BLOCK: tl.constexpr) -> None:
    """``[lo[k], hi[k])`` is the run of key ``k`` in the sorted keys."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < S
    k = tl.load(keys_ptr + offs, mask=m, other=-1)
    k_prev = tl.load(keys_ptr + offs - 1, mask=m & (offs > 0), other=-1)
    k_next = tl.load(keys_ptr + offs + 1, mask=m & (offs + 1 < S), other=-1)
    tl.store(lo_ptr + k, offs, mask=m & (k != k_prev))
    tl.store(hi_ptr + k, offs + 1, mask=m & (k != k_next))


@triton.autotune(
    configs=[triton.Config({'BLOCK_S': bs}, num_warps=nw) for bs in (2, 4, 8) for nw in (1, 2, 4)],
    key=['C', 'GM'],
)
@triton.jit
def rroi_align_bwd_value_kernel(
    grad_inp_ptr,  # [B, H, W, C]: channels-last memory
    grad_out_ptr,  # [K, P, C]
    perm_ptr,  # sorted position -> sample index, int32
    lo_ptr,
    hi_ptr,
    ly_ptr,
    lx_ptr,
    inv_count_ptr,  # [K] one over the samples per bin
    C,
    H,
    W,
    P,
    GM,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """The "pixel" side of the backward: one program owns a pixel and a block of channels.

    The samples that touch pixel ``(x, y)`` have their top-left corner at ``(x, y)``,
    ``(x - 1, y)``, ``(x, y - 1)`` or ``(x - 1, y - 1)``: four runs of the sorted keys,
    summed together as one ``[4, BLOCK_S]`` tile.
    """
    r = tl.program_id(0)  # pixel (b, y, x): also its key
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    px = r % W
    py = (r // W) % H

    role = tl.arange(0, 4)
    rx = role % 2  # the pixel is the sample's right corner: weight lx
    ry = role // 2  # the pixel is the sample's bottom corner: weight ly
    has = (px - rx >= 0) & (py - ry >= 0)
    keys = r - ry * W - rx
    lo = tl.load(lo_ptr + keys, mask=has, other=0)
    hi = tl.load(hi_ptr + keys, mask=has, other=0)
    n_max = tl.max(hi - lo)

    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for it in range(0, n_max, BLOCK_S):
        offs = lo[:, None] + it + tl.arange(0, BLOCK_S)[None, :]
        m = offs < hi[:, None]
        s = tl.load(perm_ptr + offs, mask=m, other=0).to(tl.int64)
        ly = tl.load(ly_ptr + s, mask=m, other=0.0)
        lx = tl.load(lx_ptr + s, mask=m, other=0.0)
        wy = tl.where(ry[:, None] == 1, ly, 1.0 - ly)
        wx = tl.where(rx[:, None] == 1, lx, 1.0 - lx)
        q = s // GM  # the bin (n * P + p) the sample belongs to
        inv = tl.load(inv_count_ptr + q // P, mask=m, other=0.0)
        g = tl.load(
            grad_out_ptr + q[:, :, None] * C + offs_c[None, None, :],
            mask=m[:, :, None] & m_c[None, None, :],
            other=0.0,
        )
        acc += tl.sum(tl.sum((wy * wx * inv)[:, :, None] * g, axis=1), axis=0)
    tl.store(grad_inp_ptr + r.to(tl.int64) * C + offs_c, acc, mask=m_c)
