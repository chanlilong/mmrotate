# Copyright (c) OpenMMLab. All rights reserved.
"""Improved fused multi-scale deformable attention kernels (Triton v2).

Addresses the bottlenecks of ``cradiov4/msda_triton_fused.py`` at
``narrow512`` shapes (``H=16, C=16, L=3, P=4``):

* **Zero GPU→CPU synchronization:** accepts precomputed host ``spatial_shapes``
  tuples (or caches ``IP`` without calling ``int(cuda_tensor)`` per backward).
* **Level-looped forward & query-backward:** iterates over ``L`` with
  ``tl.static_range(L)`` and ``P``-wide tiles, removing the 25% ``BLOCK_LP=16``
  padding waste for ``L*P=12`` and lowering live register pressure.
* **Density-aware backward dispatch:**
  - Sparse calls (``N <= I // 2``, e.g. ``InjectorToV``) on Turing / Ampere, and
    narrow heads (``C <= 16``) on Ada / Blackwell, see
    :func:`prefer_atomic_backward`, run a single-pass fused atomic backward
    (avoiding ``torch.sort`` and 688k mostly-empty pixel CTAs) unless
    ``deterministic`` is requested.
  - The other calls, and all calls with ``deterministic=True``, store
    compact ``fp16`` corner weights (halving the 132 MB ``wts`` buffer) and run
    a ``2×2`` pixel-tiled zero-atomic value backward (4× fewer CTAs and 1.78×
    fewer ``out_grad`` gathers per pixel).
"""

import torch
import triton
from torch import Tensor
from torch.amp import custom_bwd, custom_fwd
from torch.autograd.function import Function, FunctionCtx, once_differentiable
from triton import language as tl

from ..cradiov4.msda_triton_bwd import _segment_bounds_kernel


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_N': bn}, num_warps=nw) for bn in (4, 8, 16, 32) for nw in (1, 2, 4)
    ],
    key=['H', 'C', 'L', 'P', 'LR'],
)
@triton.jit
def _msda_v2_fwd_kernel(
    out_ptr,  # [B, N, H, C]
    value_ptr,  # [B, I, H, C]
    shapes_ptr,  # [L, 2]
    ref_ptr,  # [B or 1, N, LR, 2]
    off_ptr,  # [B, N, H, L, P, 2]
    logit_ptr,  # [B, N, H, L * P]
    N,
    I,  # noqa: E741
    ref_sb,
    H: tl.constexpr,
    C: tl.constexpr,
    L: tl.constexpr,
    P: tl.constexpr,
    LR: tl.constexpr,
    BLOCK_LP: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    bid = tl.program_id(1)
    hid = tl.program_id(2)
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_n = offs_n < N
    q = (bid * N + offs_n) * H + hid

    offs_s = tl.arange(0, BLOCK_LP)
    m_s = offs_s < L * P
    s_all = q[:, None] * (L * P) + offs_s[None, :]
    logit = tl.load(logit_ptr + s_all, mask=m_n[:, None] & m_s[None, :], other=0.0).to(tl.float32)
    logit = tl.where(m_s[None, :], logit, float('-inf'))
    mx = tl.max(logit, axis=1)
    inv_den = 1.0 / tl.sum(tl.exp(logit - mx[:, None]), axis=1)

    offs_c = tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    offs_p = tl.arange(0, BLOCK_P)
    m_p = offs_p < P
    acc = tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32)

    if LR == 1:
        r_base = ref_ptr + bid * ref_sb + offs_n * 2
        rx_shared = tl.load(r_base, mask=m_n, other=0.0).to(tl.float32)[:, None]
        ry_shared = tl.load(r_base + 1, mask=m_n, other=0.0).to(tl.float32)[:, None]

    sl = 0
    for lv in tl.static_range(L):
        hl = tl.load(shapes_ptr + lv * 2).to(tl.int32)
        wl = tl.load(shapes_ptr + lv * 2 + 1).to(tl.int32)
        wf = wl.to(tl.float32)
        hf = hl.to(tl.float32)

        if LR == 1:
            rx = rx_shared
            ry = ry_shared
        else:
            r_lv = ref_ptr + bid * ref_sb + (offs_n * LR + lv) * 2
            rx = tl.load(r_lv, mask=m_n, other=0.0).to(tl.float32)[:, None]
            ry = tl.load(r_lv + 1, mask=m_n, other=0.0).to(tl.float32)[:, None]

        s_lv = q[:, None] * (L * P) + (lv * P + offs_p)[None, :]
        m_np = m_n[:, None] & m_p[None, :]
        lg_lv = tl.load(logit_ptr + s_lv, mask=m_np, other=float('-inf')).to(tl.float32)
        a = tl.where(m_np, tl.exp(lg_lv - mx[:, None]) * inv_den[:, None], 0.0)
        ox = tl.load(off_ptr + s_lv * 2, mask=m_np, other=0.0).to(tl.float32)
        oy = tl.load(off_ptr + s_lv * 2 + 1, mask=m_np, other=0.0).to(tl.float32)

        xs = (rx + ox / wf) * wf - 0.5
        ys = (ry + oy / hf) * hf - 0.5
        x0f = tl.floor(xs)
        y0f = tl.floor(ys)
        dx = xs - x0f
        dy = ys - y0f
        x0 = tl.minimum(tl.maximum(x0f, -2.0), wf).to(tl.int32)
        y0 = tl.minimum(tl.maximum(y0f, -2.0), hf).to(tl.int32)
        vx0 = m_np & (x0 >= 0) & (x0 < wl)
        vx1 = m_np & (x0 >= -1) & (x0 + 1 < wl)
        vy0 = m_np & (y0 >= 0) & (y0 < hl)
        vy1 = m_np & (y0 >= -1) & (y0 + 1 < hl)

        r00 = (((bid * I + sl + y0 * wl + x0) * H) + hid)[:, :, None]
        r10 = r00 + wl * H
        cc = offs_c[None, None, :]
        mc = m_c[None, None, :]

        v00 = tl.load(value_ptr + r00 * C + cc, mask=(vy0 & vx0)[:, :, None] & mc, other=0.0).to(
            tl.float32
        )
        v01 = tl.load(
            value_ptr + (r00 + H) * C + cc, mask=(vy0 & vx1)[:, :, None] & mc, other=0.0
        ).to(tl.float32)
        v10 = tl.load(value_ptr + r10 * C + cc, mask=(vy1 & vx0)[:, :, None] & mc, other=0.0).to(
            tl.float32
        )
        v11 = tl.load(
            value_ptr + (r10 + H) * C + cc, mask=(vy1 & vx1)[:, :, None] & mc, other=0.0
        ).to(tl.float32)

        w00 = (a * (1.0 - dx) * (1.0 - dy))[:, :, None]
        w01 = (a * dx * (1.0 - dy))[:, :, None]
        w10 = (a * (1.0 - dx) * dy)[:, :, None]
        w11 = (a * dx * dy)[:, :, None]
        acc += tl.sum(w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11, axis=1)
        sl += hl * wl

    tl.store(
        out_ptr + q[:, None] * C + offs_c[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=m_n[:, None] & m_c[None, :],
    )


@triton.autotune(
    configs=[triton.Config({'BLOCK_N': bn}, num_warps=nw) for bn in (2, 4, 8) for nw in (1, 2, 4)],
    key=['H', 'C', 'L', 'P', 'LR'],
    reset_to_zero=['grad_val_ptr'],
)
@triton.jit
def _msda_v2_bwd_atomic_kernel(
    grad_val_ptr,  # [B, I, H, C] fp32 (zeroed)
    grad_off_ptr,  # [B, N, H, L, P, 2]
    grad_logit_ptr,  # [B, N, H, L * P]
    out_grad_ptr,  # [B, N, H, C]
    value_ptr,  # [B, I, H, C]
    shapes_ptr,  # [L, 2]
    ref_ptr,  # [B or 1, N, LR, 2]
    off_ptr,  # [B, N, H, L, P, 2]
    logit_ptr,  # [B, N, H, L * P]
    N,
    I,  # noqa: E741
    ref_sb,
    H: tl.constexpr,
    C: tl.constexpr,
    L: tl.constexpr,
    P: tl.constexpr,
    LR: tl.constexpr,
    BLOCK_LP: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Single-pass fused backward with fp32 atomics (optimal for sparse InjectorToV)."""
    bid = tl.program_id(1)
    hid = tl.program_id(2)
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_n = offs_n < N
    q = (bid * N + offs_n) * H + hid

    offs_s = tl.arange(0, BLOCK_LP)
    m_s = offs_s < L * P
    s_all = q[:, None] * (L * P) + offs_s[None, :]
    m_ns = m_n[:, None] & m_s[None, :]
    logit = tl.load(logit_ptr + s_all, mask=m_ns, other=0.0).to(tl.float32)
    logit = tl.where(m_s[None, :], logit, float('-inf'))
    mx = tl.max(logit, axis=1)
    e = tl.exp(logit - mx[:, None])
    inv_den = 1.0 / tl.sum(e, axis=1)
    a_all = e * inv_den[:, None]

    offs_c = tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    og = tl.load(
        out_grad_ptr + q[:, None] * C + offs_c[None, :],
        mask=m_n[:, None] & m_c[None, :],
        other=0.0,
    ).to(tl.float32)[:, None, :]

    if LR == 1:
        r_base = ref_ptr + bid * ref_sb + offs_n * 2
        rx_shared = tl.load(r_base, mask=m_n, other=0.0).to(tl.float32)[:, None]
        ry_shared = tl.load(r_base + 1, mask=m_n, other=0.0).to(tl.float32)[:, None]

    offs_p = tl.arange(0, BLOCK_P)
    m_p = offs_p < P
    cc = offs_c[None, None, :]
    mc = m_c[None, None, :]
    sum_ada = tl.zeros([BLOCK_N], dtype=tl.float32)
    sl = 0

    for lv in tl.static_range(L):
        hl = tl.load(shapes_ptr + lv * 2).to(tl.int32)
        wl = tl.load(shapes_ptr + lv * 2 + 1).to(tl.int32)
        wf = wl.to(tl.float32)
        hf = hl.to(tl.float32)
        if LR == 1:
            rx = rx_shared
            ry = ry_shared
        else:
            r_lv = ref_ptr + bid * ref_sb + (offs_n * LR + lv) * 2
            rx = tl.load(r_lv, mask=m_n, other=0.0).to(tl.float32)[:, None]
            ry = tl.load(r_lv + 1, mask=m_n, other=0.0).to(tl.float32)[:, None]

        s_lv = q[:, None] * (L * P) + (lv * P + offs_p)[None, :]
        m_np = m_n[:, None] & m_p[None, :]
        lg_lv = tl.load(logit_ptr + s_lv, mask=m_np, other=float('-inf')).to(tl.float32)
        a = tl.where(m_np, tl.exp(lg_lv - mx[:, None]) * inv_den[:, None], 0.0)
        ox = tl.load(off_ptr + s_lv * 2, mask=m_np, other=0.0).to(tl.float32)
        oy = tl.load(off_ptr + s_lv * 2 + 1, mask=m_np, other=0.0).to(tl.float32)

        xs = (rx + ox / wf) * wf - 0.5
        ys = (ry + oy / hf) * hf - 0.5
        x0f = tl.floor(xs)
        y0f = tl.floor(ys)
        dx = xs - x0f
        dy = ys - y0f
        x0 = tl.minimum(tl.maximum(x0f, -2.0), wf).to(tl.int32)
        y0 = tl.minimum(tl.maximum(y0f, -2.0), hf).to(tl.int32)
        vx0 = m_np & (x0 >= 0) & (x0 < wl)
        vx1 = m_np & (x0 >= -1) & (x0 + 1 < wl)
        vy0 = m_np & (y0 >= 0) & (y0 < hl)
        vy1 = m_np & (y0 >= -1) & (y0 + 1 < hl)

        r00 = (((bid * I + sl + y0 * wl + x0) * H) + hid)[:, :, None]
        r10 = r00 + wl * H
        m00 = (vy0 & vx0)[:, :, None] & mc
        m01 = (vy0 & vx1)[:, :, None] & mc
        m10 = (vy1 & vx0)[:, :, None] & mc
        m11 = (vy1 & vx1)[:, :, None] & mc

        v00 = tl.load(value_ptr + r00 * C + cc, mask=m00, other=0.0).to(tl.float32)
        v01 = tl.load(value_ptr + (r00 + H) * C + cc, mask=m01, other=0.0).to(tl.float32)
        v10 = tl.load(value_ptr + r10 * C + cc, mask=m10, other=0.0).to(tl.float32)
        v11 = tl.load(value_ptr + (r10 + H) * C + cc, mask=m11, other=0.0).to(tl.float32)

        dx3 = dx[:, :, None]
        dy3 = dy[:, :, None]
        sample = (v00 * (1.0 - dx3) + v01 * dx3) * (1.0 - dy3) + (
            v10 * (1.0 - dx3) + v11 * dx3
        ) * dy3
        da = tl.sum(sample * og, axis=2)
        gx = tl.sum(og * ((1.0 - dy3) * (v01 - v00) + dy3 * (v11 - v10)), axis=2)
        gy = tl.sum(og * ((1.0 - dx3) * (v10 - v00) + dx3 * (v11 - v01)), axis=2)

        tl.store(grad_logit_ptr + s_lv, da.to(grad_logit_ptr.dtype.element_ty), mask=m_np)
        tl.store(grad_off_ptr + s_lv * 2, (a * gx).to(grad_off_ptr.dtype.element_ty), mask=m_np)
        tl.store(grad_off_ptr + s_lv * 2 + 1, (a * gy).to(grad_off_ptr.dtype.element_ty), mask=m_np)
        sum_ada += tl.sum(tl.where(m_np, a * da, 0.0), axis=1)

        ga = og * a[:, :, None]
        tl.atomic_add(grad_val_ptr + r00 * C + cc, ga * (1.0 - dx3) * (1.0 - dy3), mask=m00)
        tl.atomic_add(grad_val_ptr + (r00 + H) * C + cc, ga * dx3 * (1.0 - dy3), mask=m01)
        tl.atomic_add(grad_val_ptr + r10 * C + cc, ga * (1.0 - dx3) * dy3, mask=m10)
        tl.atomic_add(grad_val_ptr + (r10 + H) * C + cc, ga * dx3 * dy3, mask=m11)
        sl += hl * wl

    da_all = tl.load(grad_logit_ptr + s_all, mask=m_ns, other=0.0).to(tl.float32)
    dlogit = a_all * (da_all - sum_ada[:, None])
    tl.store(grad_logit_ptr + s_all, dlogit.to(grad_logit_ptr.dtype.element_ty), mask=m_ns)


@triton.autotune(
    configs=[triton.Config({'BLOCK_N': bn}, num_warps=nw) for bn in (4, 8, 16) for nw in (1, 2, 4)],
    key=['H', 'C', 'L', 'P', 'LR'],
)
@triton.jit
def _msda_v2_bwd_query_det_kernel(
    grad_off_ptr,
    grad_logit_ptr,
    key_ptr,  # [S] int32
    wts_ptr,  # [S, 4] fp16
    out_grad_ptr,
    value_ptr,
    shapes_ptr,
    ref_ptr,
    off_ptr,
    logit_ptr,
    N,
    I,  # noqa: E741
    IP,
    RP,
    ref_sb,
    H: tl.constexpr,
    C: tl.constexpr,
    L: tl.constexpr,
    P: tl.constexpr,
    LR: tl.constexpr,
    BLOCK_LP: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Query pass of deterministic backward; writes compact fp16 corner weights."""
    bid = tl.program_id(1)
    hid = tl.program_id(2)
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_n = offs_n < N
    q = (bid * N + offs_n) * H + hid

    offs_s = tl.arange(0, BLOCK_LP)
    m_s = offs_s < L * P
    s_all = q[:, None] * (L * P) + offs_s[None, :]
    m_ns = m_n[:, None] & m_s[None, :]
    logit = tl.load(logit_ptr + s_all, mask=m_ns, other=0.0).to(tl.float32)
    logit = tl.where(m_s[None, :], logit, float('-inf'))
    mx = tl.max(logit, axis=1)
    e = tl.exp(logit - mx[:, None])
    inv_den = 1.0 / tl.sum(e, axis=1)
    a_all = e * inv_den[:, None]

    offs_c = tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    og = tl.load(
        out_grad_ptr + q[:, None] * C + offs_c[None, :],
        mask=m_n[:, None] & m_c[None, :],
        other=0.0,
    ).to(tl.float32)[:, None, :]

    if LR == 1:
        r_base = ref_ptr + bid * ref_sb + offs_n * 2
        rx_shared = tl.load(r_base, mask=m_n, other=0.0).to(tl.float32)[:, None]
        ry_shared = tl.load(r_base + 1, mask=m_n, other=0.0).to(tl.float32)[:, None]

    offs_p = tl.arange(0, BLOCK_P)
    m_p = offs_p < P
    cc = offs_c[None, None, :]
    mc = m_c[None, None, :]
    sum_ada = tl.zeros([BLOCK_N], dtype=tl.float32)
    sl = 0
    psl = 0

    for lv in tl.static_range(L):
        hl = tl.load(shapes_ptr + lv * 2).to(tl.int32)
        wl = tl.load(shapes_ptr + lv * 2 + 1).to(tl.int32)
        wf = wl.to(tl.float32)
        hf = hl.to(tl.float32)
        if LR == 1:
            rx = rx_shared
            ry = ry_shared
        else:
            r_lv = ref_ptr + bid * ref_sb + (offs_n * LR + lv) * 2
            rx = tl.load(r_lv, mask=m_n, other=0.0).to(tl.float32)[:, None]
            ry = tl.load(r_lv + 1, mask=m_n, other=0.0).to(tl.float32)[:, None]

        s_lv = q[:, None] * (L * P) + (lv * P + offs_p)[None, :]
        m_np = m_n[:, None] & m_p[None, :]
        lg_lv = tl.load(logit_ptr + s_lv, mask=m_np, other=float('-inf')).to(tl.float32)
        a = tl.where(m_np, tl.exp(lg_lv - mx[:, None]) * inv_den[:, None], 0.0)
        ox = tl.load(off_ptr + s_lv * 2, mask=m_np, other=0.0).to(tl.float32)
        oy = tl.load(off_ptr + s_lv * 2 + 1, mask=m_np, other=0.0).to(tl.float32)

        xs = (rx + ox / wf) * wf - 0.5
        ys = (ry + oy / hf) * hf - 0.5
        x0f = tl.floor(xs)
        y0f = tl.floor(ys)
        dx = xs - x0f
        dy = ys - y0f
        x0 = tl.minimum(tl.maximum(x0f, -2.0), wf).to(tl.int32)
        y0 = tl.minimum(tl.maximum(y0f, -2.0), hf).to(tl.int32)
        vx0 = m_np & (x0 >= 0) & (x0 < wl)
        vx1 = m_np & (x0 >= -1) & (x0 + 1 < wl)
        vy0 = m_np & (y0 >= 0) & (y0 < hl)
        vy1 = m_np & (y0 >= -1) & (y0 + 1 < hl)

        r00 = (((bid * I + sl + y0 * wl + x0) * H) + hid)[:, :, None]
        r10 = r00 + wl * H
        v00 = tl.load(value_ptr + r00 * C + cc, mask=(vy0 & vx0)[:, :, None] & mc, other=0.0).to(
            tl.float32
        )
        v01 = tl.load(
            value_ptr + (r00 + H) * C + cc, mask=(vy0 & vx1)[:, :, None] & mc, other=0.0
        ).to(tl.float32)
        v10 = tl.load(value_ptr + r10 * C + cc, mask=(vy1 & vx0)[:, :, None] & mc, other=0.0).to(
            tl.float32
        )
        v11 = tl.load(
            value_ptr + (r10 + H) * C + cc, mask=(vy1 & vx1)[:, :, None] & mc, other=0.0
        ).to(tl.float32)

        dx3 = dx[:, :, None]
        dy3 = dy[:, :, None]
        sample = (v00 * (1.0 - dx3) + v01 * dx3) * (1.0 - dy3) + (
            v10 * (1.0 - dx3) + v11 * dx3
        ) * dy3
        da = tl.sum(sample * og, axis=2)
        gx = tl.sum(og * ((1.0 - dy3) * (v01 - v00) + dy3 * (v11 - v10)), axis=2)
        gy = tl.sum(og * ((1.0 - dx3) * (v10 - v00) + dx3 * (v11 - v01)), axis=2)

        tl.store(grad_logit_ptr + s_lv, da.to(grad_logit_ptr.dtype.element_ty), mask=m_np)
        tl.store(grad_off_ptr + s_lv * 2, (a * gx).to(grad_off_ptr.dtype.element_ty), mask=m_np)
        tl.store(grad_off_ptr + s_lv * 2 + 1, (a * gy).to(grad_off_ptr.dtype.element_ty), mask=m_np)
        sum_ada += tl.sum(tl.where(m_np, a * da, 0.0), axis=1)

        touches = m_np & (x0 >= -1) & (x0 < wl) & (y0 >= -1) & (y0 < hl)
        pkey = (bid * IP + psl + (y0 + 1) * (wl + 1) + (x0 + 1)) * H + hid
        tl.store(key_ptr + s_lv, tl.where(touches, pkey, RP), mask=m_np)
        tl.store(wts_ptr + s_lv * 4 + 0, (a * (1.0 - dx) * (1.0 - dy)).to(tl.float16), mask=m_np)
        tl.store(wts_ptr + s_lv * 4 + 1, (a * dx * (1.0 - dy)).to(tl.float16), mask=m_np)
        tl.store(wts_ptr + s_lv * 4 + 2, (a * (1.0 - dx) * dy).to(tl.float16), mask=m_np)
        tl.store(wts_ptr + s_lv * 4 + 3, (a * dx * dy).to(tl.float16), mask=m_np)
        sl += hl * wl
        psl += (hl + 1) * (wl + 1)

    da_all = tl.load(grad_logit_ptr + s_all, mask=m_ns, other=0.0).to(tl.float32)
    dlogit = a_all * (da_all - sum_ada[:, None])
    tl.store(grad_logit_ptr + s_all, dlogit.to(grad_logit_ptr.dtype.element_ty), mask=m_ns)


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_S': bs}, num_warps=nw) for bs in (8, 16, 32) for nw in (1, 2, 4)
    ],
    key=['H', 'C', 'L', 'P'],
)
@triton.jit
def _msda_v2_bwd_value_2x2_kernel(
    grad_value_ptr,  # [B, I, H, C]
    out_grad_ptr,  # [B, N, H, C]
    wts_ptr,  # [S, 4] fp16
    perm_ptr,  # [S] int64
    lo_ptr,
    hi_ptr,  # [RP + 1] int32
    shapes_ptr,  # [L, 2]
    I,  # noqa: E741
    IP,
    T0,
    T1,
    H: tl.constexpr,
    C: tl.constexpr,
    L: tl.constexpr,
    P: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """2×2 pixel-tiled zero-atomic value backward (4× fewer CTAs, 1.78× fewer gathers)."""
    tid = tl.program_id(0)
    bid = tl.program_id(1)
    hid = tl.program_id(2)

    sl = 0
    psl = 0
    h = 1
    w = 1
    local_t = tid
    if L == 3:
        h0 = tl.load(shapes_ptr + 0).to(tl.int32)
        w0 = tl.load(shapes_ptr + 1).to(tl.int32)
        h1 = tl.load(shapes_ptr + 2).to(tl.int32)
        w1 = tl.load(shapes_ptr + 3).to(tl.int32)
        h2 = tl.load(shapes_ptr + 4).to(tl.int32)
        w2 = tl.load(shapes_ptr + 5).to(tl.int32)
        if tid < T0:
            h, w, sl, psl, local_t = h0, w0, 0, 0, tid
        elif tid < T1:
            h, w = h1, w1
            sl = h0 * w0
            psl = (h0 + 1) * (w0 + 1)
            local_t = tid - T0
        else:
            h, w = h2, w2
            sl = h0 * w0 + h1 * w1
            psl = (h0 + 1) * (w0 + 1) + (h1 + 1) * (w1 + 1)
            local_t = tid - T1
    else:
        size_sum = 0
        psize_sum = 0
        t_sum = 0
        for lv in tl.static_range(L):
            hh = tl.load(shapes_ptr + lv * 2).to(tl.int32)
            ww = tl.load(shapes_ptr + lv * 2 + 1).to(tl.int32)
            nt = ((hh + 1) // 2) * ((ww + 1) // 2)
            here = tid >= t_sum
            h = tl.where(here, hh, h)
            w = tl.where(here, ww, w)
            sl = tl.where(here, size_sum, sl)
            psl = tl.where(here, psize_sum, psl)
            local_t = tl.where(here, tid - t_sum, local_t)
            size_sum += hh * ww
            psize_sum += (hh + 1) * (ww + 1)
            t_sum += nt

    tw = (w + 1) // 2
    py = (local_t // tw) * 2
    px = (local_t % tw) * 2

    offs_c = tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    acc00 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc01 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc11 = tl.zeros([BLOCK_C], dtype=tl.float32)

    pbase = bid * IP + psl
    pw = w + 1
    LP: tl.constexpr = L * P

    for dy in tl.static_range(3):
        for dx in tl.static_range(3):
            cy = py + dy
            cx = px + dx
            if (cy <= h) & (cx <= w):
                key = (pbase + cy * pw + cx) * H + hid
                lo = tl.load(lo_ptr + key)
                hi = tl.load(hi_ptr + key)
                for it in range(lo, hi, BLOCK_S):
                    offs = it + tl.arange(0, BLOCK_S)
                    m = offs < hi
                    s = tl.load(perm_ptr + offs, mask=m, other=0)
                    g = tl.load(
                        out_grad_ptr + (s // LP)[:, None] * C + offs_c[None, :],
                        mask=m[:, None] & m_c[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    if (dx == 0) & (dy == 0):
                        wt3 = tl.load(wts_ptr + s * 4 + 3, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        acc00 += tl.sum(wt3 * g, axis=0)
                    elif (dx == 1) & (dy == 0):
                        wt2 = tl.load(wts_ptr + s * 4 + 2, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        wt3 = tl.load(wts_ptr + s * 4 + 3, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        acc00 += tl.sum(wt2 * g, axis=0)
                        acc01 += tl.sum(wt3 * g, axis=0)
                    elif (dx == 2) & (dy == 0):
                        wt2 = tl.load(wts_ptr + s * 4 + 2, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        acc01 += tl.sum(wt2 * g, axis=0)
                    elif (dx == 0) & (dy == 1):
                        wt1 = tl.load(wts_ptr + s * 4 + 1, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        wt3 = tl.load(wts_ptr + s * 4 + 3, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        acc00 += tl.sum(wt1 * g, axis=0)
                        acc10 += tl.sum(wt3 * g, axis=0)
                    elif (dx == 1) & (dy == 1):
                        wt0 = tl.load(wts_ptr + s * 4 + 0, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        wt1 = tl.load(wts_ptr + s * 4 + 1, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        wt2 = tl.load(wts_ptr + s * 4 + 2, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        wt3 = tl.load(wts_ptr + s * 4 + 3, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        acc00 += tl.sum(wt0 * g, axis=0)
                        acc01 += tl.sum(wt1 * g, axis=0)
                        acc10 += tl.sum(wt2 * g, axis=0)
                        acc11 += tl.sum(wt3 * g, axis=0)
                    elif (dx == 2) & (dy == 1):
                        wt0 = tl.load(wts_ptr + s * 4 + 0, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        wt2 = tl.load(wts_ptr + s * 4 + 2, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        acc01 += tl.sum(wt0 * g, axis=0)
                        acc11 += tl.sum(wt2 * g, axis=0)
                    elif (dx == 0) & (dy == 2):
                        wt1 = tl.load(wts_ptr + s * 4 + 1, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        acc10 += tl.sum(wt1 * g, axis=0)
                    elif (dx == 1) & (dy == 2):
                        wt0 = tl.load(wts_ptr + s * 4 + 0, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        wt1 = tl.load(wts_ptr + s * 4 + 1, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        acc10 += tl.sum(wt0 * g, axis=0)
                        acc11 += tl.sum(wt1 * g, axis=0)
                    else:
                        wt0 = tl.load(wts_ptr + s * 4 + 0, mask=m, other=0.0).to(tl.float32)[
                            :, None
                        ]
                        acc11 += tl.sum(wt0 * g, axis=0)

    r00 = (bid * I + sl + py * w + px) * H + hid
    dt = grad_value_ptr.dtype.element_ty
    tl.store(grad_value_ptr + r00 * C + offs_c, acc00.to(dt), mask=m_c)
    if px + 1 < w:
        tl.store(grad_value_ptr + (r00 + H) * C + offs_c, acc01.to(dt), mask=m_c)
    if py + 1 < h:
        tl.store(grad_value_ptr + (r00 + w * H) * C + offs_c, acc10.to(dt), mask=m_c)
        if px + 1 < w:
            tl.store(grad_value_ptr + (r00 + (w + 1) * H) * C + offs_c, acc11.to(dt), mask=m_c)


def msda_v2_fwd(
    value: Tensor,
    spatial_shapes: Tensor,
    reference_points: Tensor,
    offsets: Tensor,
    logits: Tensor,
) -> Tensor:
    """Level-looped fused MSDA forward (zero ``BLOCK_LP`` padding waste)."""
    B, I, H, C = value.shape  # noqa: E741
    _, N, _, L, P, _ = offsets.shape
    LR = reference_points.shape[2]
    if LR not in (1, L):
        raise ValueError(f'reference_points must have 1 or {L} levels, got {LR}')
    if max(value.numel(), offsets.numel(), B * N * H * C) >= 2**31:
        raise ValueError('MSDA inputs too large for int32 indexing')
    value = value.contiguous()
    ref = reference_points.contiguous()
    offsets = offsets.contiguous()
    logits = logits.contiguous()
    ref_sb = 0 if ref.shape[0] == 1 else N * LR * 2

    out = value.new_empty(B, N, H, C)

    def grid(meta: dict) -> tuple[int, int, int]:
        return triton.cdiv(N, meta['BLOCK_N']), B, H

    _msda_v2_fwd_kernel[grid](
        out, value, spatial_shapes, ref, offsets, logits, N, I, ref_sb,
        H=H, C=C, L=L, P=P, LR=LR,
        BLOCK_LP=triton.next_power_of_2(L * P),
        BLOCK_P=triton.next_power_of_2(P),
        BLOCK_C=triton.next_power_of_2(C),
    )  # fmt: skip
    return out


def prefer_atomic_backward(device: torch.device, N: int, I: int, C: int) -> bool:  # noqa: E741
    """Whether the atomic backward is faster than the sorted one for these shapes.

    Atomic adds cost one per query, point and channel, the sorted path one sort
    whatever the channels. Measured on Ada and Blackwell, the channels per head
    decide: atomic wins at 16 even with ``N == I``, sorted wins at 32 and 64 even
    with ``N < I / 5``. Older cards keep the rule chosen on an RTX 3090 at 16.
    """
    if torch.cuda.get_device_capability(device) >= (8, 9):
        return C <= 16
    return N <= I // 2


def msda_v2_bwd(
    out_grad: Tensor,
    value: Tensor,
    spatial_shapes: Tensor,
    reference_points: Tensor,
    offsets: Tensor,
    logits: Tensor,
    ref_grad: bool = False,
    shapes_tuple: tuple[tuple[int, int], ...] | None = None,
    deterministic: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor, Tensor]:
    """Density-aware MSDA v2 backward with zero host-device sync when ``shapes_tuple`` is given."""
    B, I, H, C = value.shape  # noqa: E741
    _, N, _, L, P, _ = offsets.shape
    LR = reference_points.shape[2]
    out_grad = out_grad.contiguous()
    value = value.contiguous()
    ref = reference_points.contiguous()
    offsets = offsets.contiguous()
    logits = logits.contiguous()
    ref_sb = 0 if ref.shape[0] == 1 else N * LR * 2
    dev = value.device

    grad_off = torch.empty_like(offsets, dtype=torch.float32 if ref_grad else None)
    grad_logits = torch.empty_like(logits)
    block_lp = triton.next_power_of_2(L * P)
    block_p = triton.next_power_of_2(P)
    block_c = triton.next_power_of_2(C)

    def q_grid(meta: dict) -> tuple[int, int, int]:
        return triton.cdiv(N, meta['BLOCK_N']), B, H

    if not deterministic and prefer_atomic_backward(dev, N, I, C):
        grad_val_fp32 = torch.zeros(B, I, H, C, dtype=torch.float32, device=dev)
        _msda_v2_bwd_atomic_kernel[q_grid](
            grad_val_fp32, grad_off, grad_logits, out_grad, value, spatial_shapes,
            ref, offsets, logits, N, I, ref_sb,
            H=H, C=C, L=L, P=P, LR=LR,
            BLOCK_LP=block_lp, BLOCK_P=block_p, BLOCK_C=block_c,
        )  # fmt: skip
        grad_value = grad_val_fp32.to(value.dtype)
    else:
        if shapes_tuple is None:
            shapes_tuple = tuple((int(h), int(w)) for h, w in spatial_shapes.tolist())
        IP = sum((h + 1) * (w + 1) for h, w in shapes_tuple)
        RP = B * IP * H
        S = B * N * H * L * P

        keys = torch.empty(S, dtype=torch.int32, device=dev)
        wts = torch.empty((S, 4), dtype=torch.float16, device=dev)
        _msda_v2_bwd_query_det_kernel[q_grid](
            grad_off, grad_logits, keys, wts, out_grad, value, spatial_shapes,
            ref, offsets, logits, N, I, IP, RP, ref_sb,
            H=H, C=C, L=L, P=P, LR=LR,
            BLOCK_LP=block_lp, BLOCK_P=block_p, BLOCK_C=block_c,
        )  # fmt: skip

        sorted_keys, perm = torch.sort(keys)
        lo = torch.zeros(RP + 1, dtype=torch.int32, device=dev)
        hi = torch.zeros(RP + 1, dtype=torch.int32, device=dev)
        _segment_bounds_kernel[(triton.cdiv(S, 1024),)](sorted_keys, lo, hi, S, BLOCK=1024)

        tiles = [((h + 1) // 2) * ((w + 1) // 2) for h, w in shapes_tuple]
        T0 = tiles[0]
        T1 = T0 + (tiles[1] if len(tiles) > 1 else 0)
        T_tot = sum(tiles)
        grad_value = torch.empty_like(value)
        _msda_v2_bwd_value_2x2_kernel[(T_tot, B, H)](
            grad_value, out_grad, wts, perm, lo, hi, spatial_shapes, I, IP, T0, T1,
            H=H, C=C, L=L, P=P, BLOCK_C=block_c,
        )  # fmt: skip

    grad_ref = None
    if ref_grad:
        wh = spatial_shapes.flip(1).to(torch.float32)[:, None, :]
        grad_loc = grad_off * wh
        grad_ref = grad_loc.sum(dim=(2, 3, 4))[:, :, None] if LR == 1 else grad_loc.sum(dim=(2, 4))
        if ref.shape[0] == 1:
            grad_ref = grad_ref.sum(0, keepdim=True)
        grad_ref = grad_ref.to(ref.dtype)
    return grad_value, grad_ref, grad_off.to(offsets.dtype), grad_logits


class FusedMSDAV2Function(Function):
    """Autograd wrapper for MSDA v2."""

    @staticmethod
    @custom_fwd(device_type='cuda')
    def forward(
        ctx: FunctionCtx,
        value: Tensor,
        spatial_shapes: Tensor,
        reference_points: Tensor,
        offsets: Tensor,
        logits: Tensor,
        shapes_tuple: tuple[tuple[int, int], ...] | None = None,
        deterministic: bool = False,
    ) -> Tensor:
        ctx.save_for_backward(value, spatial_shapes, reference_points, offsets, logits)
        ctx.shapes_tuple = shapes_tuple
        ctx.deterministic = deterministic
        return msda_v2_fwd(value, spatial_shapes, reference_points, offsets, logits)

    @staticmethod
    @once_differentiable
    @custom_bwd(device_type='cuda')
    def backward(ctx: FunctionCtx, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        value, spatial_shapes, ref, offsets, logits = ctx.saved_tensors
        grad_value, grad_ref, grad_off, grad_logits = msda_v2_bwd(
            grad_out,
            value,
            spatial_shapes,
            ref,
            offsets,
            logits,
            ref_grad=ctx.needs_input_grad[2],
            shapes_tuple=ctx.shapes_tuple,
            deterministic=ctx.deterministic,
        )
        return grad_value, None, grad_ref, grad_off, grad_logits, None, None
