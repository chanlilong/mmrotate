# Copyright (c) OpenMMLab. All rights reserved.
"""Fused Triton kernels for the ViT-CoMer adapter (``comer_fast``).

Eliminates the memory-bound layout shuffles, duplicated elementwise passes and
redundant projection reads in ``CTI_toC``, ``Extractor_CTI``, ``InjectorToV``
and ``MRFP`` while keeping every parameter, ``state_dict`` key and forward /
backward computation mathematically equivalent:

* :func:`token_dwconv3x3_gelu`: multi-level 3×3 depthwise conv + bias + exact
  GELU directly on flat ``(B, N, C)`` stride-8/16/32 tokens (eliminates all 7
  ``transpose`` / ``reshape`` / ``cat`` copies per ``ConvFFN``).
* :func:`token_multidwconv_bn_gelu`: multi-level split 3×3 / 5×5 depthwise conv
  + per-level BatchNorm + exact GELU directly on flat ``(B, N, C)`` tokens for
  ``MRFP``.
* :func:`fused_add_amp_layernorm`: fused ``res = x + delta; y = LayerNorm(res)``
  in the autocast dtype (fp32 stats in registers, bf16/fp16 I/O).
* :func:`add_vit_slice`: single-pass ``c[:, 16n:20n] += xc`` in forward and
  zero-copy identity + slice in backward.
* :func:`cached_deform_inputs_only_one` / :func:`cached_vit_ref`: host-cached
  reference points and ``shapes_tuple`` (eliminates 16+ ``meshgrid``/``div``
  launches per step and avoids GPU→CPU sync in MSDA v2).
* :func:`fused_msda_forward`: fuses ``sampling_offsets`` + ``attention_weights``
  into one cuBLAS GEMM and dispatches to :class:`FusedMSDAV2Function`.
"""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
from torch import Tensor, nn
from torch.amp import custom_bwd, custom_fwd
from torch.autograd.function import Function, FunctionCtx
from triton import language as tl

from ..cradiov4.comer_modules import get_reference_points
from ..cradiov4.ms_deform_attn import MSDeformAttn
from .modules import autocast_dtype
from .msda_triton_v2 import FusedMSDAV2Function

_INV_SQRT2 = tl.constexpr(1.0 / math.sqrt(2.0))
_INV_SQRT2PI = tl.constexpr(1.0 / math.sqrt(2.0 * math.pi))


# ---------------------------------------------------------------------------
# 1. Cached reference points & shapes (zero meshgrid / zero host-device sync)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def cached_deform_inputs_only_one(
    H: int, W: int, device_str: str
) -> tuple[Tensor, Tensor, Tensor, tuple[tuple[int, int], ...]]:
    """Cached ``(ref, spatial_shapes, level_start_index, shapes_tuple)`` for 3-level CNN."""
    device = torch.device(device_str)
    pyramid = ((H * 2, W * 2), (H, W), (H // 2, W // 2))
    shapes = torch.as_tensor(pyramid, dtype=torch.long, device=device)
    starts = torch.cat((shapes.new_zeros((1,)), shapes.prod(1).cumsum(0)[:-1]))
    ref = get_reference_points(pyramid, device)
    return ref, shapes, starts, pyramid


@lru_cache(maxsize=64)
def cached_vit_ref(H: int, W: int, device_str: str) -> Tensor:
    """Cached stride-16 ViT reference points ``(1, H*W, 1, 2)``."""
    return get_reference_points(((H, W),), torch.device(device_str))


# ---------------------------------------------------------------------------
# 2. Zero-copy-backward AddViT slice (replaces split + add + cat)
# ---------------------------------------------------------------------------


@triton.jit
def _add_vit_slice_fwd_kernel(
    out_ptr,
    c_ptr,
    xc_ptr,
    N,
    n1,
    n2,
    C,
    BLOCK_C: tl.constexpr,
) -> None:
    nid = tl.program_id(0)
    bid = tl.program_id(1)
    offs_c = tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    c_off = (bid * N + nid) * C + offs_c
    val = tl.load(c_ptr + c_off, mask=m_c, other=0.0)
    if (nid >= n1) & (nid < n2):
        xc_off = (bid * (n2 - n1) + (nid - n1)) * C + offs_c
        xval = tl.load(xc_ptr + xc_off, mask=m_c, other=0.0)
        val = (val.to(tl.float32) + xval.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + c_off, val, mask=m_c)


class _AddVitSliceFunction(Function):
    @staticmethod
    def forward(ctx: FunctionCtx, c: Tensor, xc: Tensor) -> Tensor:
        B, N, C = c.shape
        n = N // 21
        n1, n2 = 16 * n, 20 * n
        ctx.n1, ctx.n2 = n1, n2
        c = c.contiguous()
        xc = xc.to(c.dtype).contiguous()
        out = torch.empty_like(c)
        _add_vit_slice_fwd_kernel[(N, B)](
            out, c, xc, N, n1, n2, C, BLOCK_C=triton.next_power_of_2(C)
        )
        return out

    @staticmethod
    def backward(ctx: FunctionCtx, grad_out: Tensor) -> tuple[Tensor, Tensor]:
        # Zero-copy backward: d_c is grad_out itself, d_xc is its middle view!
        return grad_out, grad_out[:, ctx.n1 : ctx.n2, :]


def add_vit_slice(c: Tensor, xc: Tensor) -> Tensor:
    """Add ``xc`` ``(B, 4n, C)`` into ``c[:, 16n:20n, :]`` in one kernel pass."""
    if not c.is_cuda:
        n = c.shape[1] // 21
        return torch.cat([c[:, : 16 * n], c[:, 16 * n : 20 * n] + xc, c[:, 20 * n :]], dim=1)
    return _AddVitSliceFunction.apply(c, xc)


# ---------------------------------------------------------------------------
# 3. Fused Residual + AmpLayerNorm (fwd + bwd, fp32 stats, autocast I/O)
# ---------------------------------------------------------------------------


@triton.jit
def _add_layernorm_fwd_kernel(
    y_ptr,
    res_ptr,
    mean_ptr,
    rstd_ptr,
    x_ptr,
    delta_ptr,
    w_ptr,
    b_ptr,
    C,
    eps,
    HAS_DELTA: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    off = row * C + offs_c
    x = tl.load(x_ptr + off, mask=m_c, other=0.0).to(tl.float32)
    if HAS_DELTA:
        d = tl.load(delta_ptr + off, mask=m_c, other=0.0).to(tl.float32)
        x = x + d
        tl.store(res_ptr + off, x.to(res_ptr.dtype.element_ty), mask=m_c)
    mean = tl.sum(x, axis=0) / C
    xc = tl.where(m_c, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / C
    rstd = tl.math.rsqrt(var + eps)
    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + offs_c, mask=m_c, other=1.0).to(tl.float32)
    b = tl.load(b_ptr + offs_c, mask=m_c, other=0.0).to(tl.float32)
    y = xc * rstd * w + b
    tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty), mask=m_c)


@triton.jit
def _add_layernorm_bwd_dx_kernel(
    dx_ptr,
    dw_part_ptr,
    db_part_ptr,
    dy_ptr,
    dres_ptr,
    res_ptr,
    mean_ptr,
    rstd_ptr,
    w_ptr,
    M,
    C,
    HAS_DRES: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_CTA
    offs_c = tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    w = tl.load(w_ptr + offs_c, mask=m_c, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    db_acc = tl.zeros([BLOCK_C], dtype=tl.float32)

    for i in range(ROWS_PER_CTA):
        row = row_start + i
        if row < M:
            off = row * C + offs_c
            dy = tl.load(dy_ptr + off, mask=m_c, other=0.0).to(tl.float32)
            x = tl.load(res_ptr + off, mask=m_c, other=0.0).to(tl.float32)
            mean = tl.load(mean_ptr + row)
            rstd = tl.load(rstd_ptr + row)
            xhat = tl.where(m_c, (x - mean) * rstd, 0.0)
            wdy = tl.where(m_c, dy * w, 0.0)
            c1 = tl.sum(xhat * wdy, axis=0) / C
            c2 = tl.sum(wdy, axis=0) / C
            dx = (wdy - (xhat * c1 + c2)) * rstd
            if HAS_DRES:
                dx = dx + tl.load(dres_ptr + off, mask=m_c, other=0.0).to(tl.float32)
            tl.store(dx_ptr + off, dx.to(dx_ptr.dtype.element_ty), mask=m_c)
            if COMPUTE_DW:
                dw_acc += dy * xhat
                db_acc += dy

    if COMPUTE_DW:
        tl.store(dw_part_ptr + pid * C + offs_c, dw_acc, mask=m_c)
        tl.store(db_part_ptr + pid * C + offs_c, db_acc, mask=m_c)


class _FusedAddAmpLayerNormFn(Function):
    @staticmethod
    @custom_fwd(device_type='cuda')
    def forward(
        ctx: FunctionCtx,
        x: Tensor,
        delta: Tensor | None,
        weight: Tensor,
        bias: Tensor,
        eps: float,
    ) -> tuple[Tensor, Tensor]:
        ctx.set_materialize_grads(False)  # an unused output has no gradient to add
        dtype = autocast_dtype(x) or x.dtype
        x = x.to(dtype).contiguous()
        has_delta = delta is not None
        if has_delta:
            delta = delta.to(dtype).contiguous()
        orig_shape = x.shape
        C = orig_shape[-1]
        M = x.numel() // C
        x2d = x.view(M, C)
        d2d = delta.view(M, C) if has_delta else x2d
        res = torch.empty_like(x2d) if has_delta else x2d
        y = torch.empty_like(x2d)
        mean = torch.empty(M, dtype=torch.float32, device=x.device)
        rstd = torch.empty(M, dtype=torch.float32, device=x.device)
        block_c = triton.next_power_of_2(C)
        num_warps = 2 if block_c <= 256 else (4 if block_c <= 1024 else 8)
        _add_layernorm_fwd_kernel[(M,)](
            y, res, mean, rstd, x2d, d2d, weight, bias, C, eps,
            HAS_DELTA=has_delta, BLOCK_C=block_c, num_warps=num_warps,
        )  # fmt: skip
        ctx.save_for_backward(res, mean, rstd, weight)
        ctx.has_delta = has_delta
        ctx.orig_shape = orig_shape
        ctx.w_dtype = weight.dtype
        return y.view(orig_shape), res.view(orig_shape)

    @staticmethod
    @custom_bwd(device_type='cuda')
    def backward(
        ctx: FunctionCtx, grad_y: Tensor | None, grad_res: Tensor | None
    ) -> tuple[Tensor | None, ...]:
        res, mean, rstd, weight = ctx.saved_tensors
        M, C = res.shape
        if grad_y is None:
            if grad_res is None:
                return None, None, None, None, None
            grad_y = torch.zeros_like(res).view(ctx.orig_shape)
        grad_y = grad_y.contiguous().view(M, C)
        has_dres = grad_res is not None
        dres2d = grad_res.contiguous().view(M, C) if has_dres else grad_y
        compute_dw = ctx.needs_input_grad[2] or ctx.needs_input_grad[3]

        rows_per_cta = 32 if M >= 2048 else 8
        n_ctas = triton.cdiv(M, rows_per_cta)
        dx = torch.empty_like(res)
        dw_part = (
            torch.empty((n_ctas, C), dtype=torch.float32, device=res.device) if compute_dw else res
        )
        db_part = (
            torch.empty((n_ctas, C), dtype=torch.float32, device=res.device) if compute_dw else res
        )
        block_c = triton.next_power_of_2(C)
        num_warps = 2 if block_c <= 256 else (4 if block_c <= 1024 else 8)

        _add_layernorm_bwd_dx_kernel[(n_ctas,)](
            dx, dw_part, db_part, grad_y, dres2d, res, mean, rstd, weight, M, C,
            HAS_DRES=has_dres, COMPUTE_DW=compute_dw,
            ROWS_PER_CTA=rows_per_cta, BLOCK_C=block_c, num_warps=num_warps,
        )  # fmt: skip

        dx_out = dx.view(ctx.orig_shape)
        dw = dw_part.sum(dim=0).to(ctx.w_dtype) if ctx.needs_input_grad[2] else None
        db = db_part.sum(dim=0).to(ctx.w_dtype) if ctx.needs_input_grad[3] else None
        return dx_out, (dx_out if ctx.has_delta else None), dw, db, None


def fused_add_amp_layernorm(
    x: Tensor,
    delta: Tensor | None,
    norm: nn.LayerNorm,
) -> tuple[Tensor, Tensor]:
    """Compute ``res = x + delta`` (or ``x``) and ``y = norm(res)`` in one pass.

    Returns ``(y, res)`` in the autocast dtype. Falls back to PyTorch on CPU.
    """
    if not x.is_cuda or isinstance(norm, nn.Identity):
        res = x + delta if delta is not None else x
        return norm(res), res
    return _FusedAddAmpLayerNormFn.apply(x, delta, norm.weight, norm.bias, norm.eps)


# ---------------------------------------------------------------------------
# 4. Multi-level TokenDWConv3x3 + Bias + Exact GELU directly on (B, N, C)
# ---------------------------------------------------------------------------


@triton.jit
def _token_dwconv3x3_gelu_fwd_kernel(
    out_ptr,  # [B, N, C]
    pre_ptr,  # [B, N, C] pre-GELU activations (for exact backward)
    x_ptr,  # [B, N, C]
    w_ptr,  # [C, 9]
    b_ptr,  # [C]
    N,
    C,
    H0,
    W0,
    T0,
    H1,
    W1,
    T1,
    H2,
    W2,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    tid = tl.program_id(0)
    bid = tl.program_id(1)
    cid = tl.program_id(2)

    if tid < T0:
        h, w, sl, local_t = H0, W0, 0, tid
    elif tid < T1:
        h, w, sl, local_t = H1, W1, H0 * W0, tid - T0
    else:
        h, w, sl, local_t = H2, W2, H0 * W0 + H1 * W1, tid - T1

    tw = (w + BLOCK_W - 1) // BLOCK_W
    py = local_t // tw
    px0 = (local_t % tw) * BLOCK_W
    offs_x = px0 + tl.arange(0, BLOCK_W)
    m_x = offs_x < w

    offs_c = cid * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = offs_c < C

    b_base = bid * N + sl
    acc = tl.load(b_ptr + offs_c, mask=m_c, other=0.0).to(tl.float32)[None, :]
    acc = tl.broadcast_to(acc, [BLOCK_W, BLOCK_C])

    for kh in tl.static_range(3):
        iy = py + kh - 1
        my = (iy >= 0) & (iy < h)
        for kw in tl.static_range(3):
            ix = offs_x + kw - 1
            m_px = my & (ix >= 0) & (ix < w)
            wk = tl.load(w_ptr + offs_c * 9 + (kh * 3 + kw), mask=m_c, other=0.0).to(tl.float32)
            x_off = (b_base + iy * w + ix)[:, None] * C + offs_c[None, :]
            xv = tl.load(x_ptr + x_off, mask=m_px[:, None] & m_c[None, :], other=0.0).to(tl.float32)
            acc += xv * wk[None, :]

    out_off = (b_base + py * w + offs_x)[:, None] * C + offs_c[None, :]
    m_out = m_x[:, None] & m_c[None, :]
    tl.store(pre_ptr + out_off, acc.to(pre_ptr.dtype.element_ty), mask=m_out)
    gelu = 0.5 * acc * (1.0 + tl.math.erf(acc * _INV_SQRT2))
    tl.store(out_ptr + out_off, gelu.to(out_ptr.dtype.element_ty), mask=m_out)


@triton.jit
def _gelu_bwd_bias_kernel(
    dpre_ptr,  # [M, C]
    db_part_ptr,  # [n_ctas, C] fp32
    dout_ptr,  # [M, C]
    pre_ptr,  # [M, C]
    M,
    C,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    cid = tl.program_id(1)
    row_start = pid * ROWS_PER_CTA
    offs_c = cid * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    db_acc = tl.zeros([BLOCK_C], dtype=tl.float32)

    for i in range(ROWS_PER_CTA):
        row = row_start + i
        if row < M:
            off = row * C + offs_c
            u = tl.load(pre_ptr + off, mask=m_c, other=0.0).to(tl.float32)
            dy = tl.load(dout_ptr + off, mask=m_c, other=0.0).to(tl.float32)
            cdf = 0.5 * (1.0 + tl.math.erf(u * _INV_SQRT2))
            pdf = tl.exp(-0.5 * u * u) * _INV_SQRT2PI
            dpre = dy * (cdf + u * pdf)
            tl.store(dpre_ptr + off, dpre.to(dpre_ptr.dtype.element_ty), mask=m_c)
            db_acc += dpre

    tl.store(db_part_ptr + pid * C + offs_c, db_acc, mask=m_c)


@triton.jit
def _token_dwconv3x3_bwd_dx_kernel(
    dx_ptr,  # [B, N, C]
    dpre_ptr,  # [B, N, C]
    w_ptr,  # [C, 9]
    N,
    C,
    H0,
    W0,
    T0,
    H1,
    W1,
    T1,
    H2,
    W2,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """Zero-atomic transposed 3×3 DWConv for ``dX`` directly on ``(B, N, C)``."""
    tid = tl.program_id(0)
    bid = tl.program_id(1)
    cid = tl.program_id(2)

    if tid < T0:
        h, w, sl, local_t = H0, W0, 0, tid
    elif tid < T1:
        h, w, sl, local_t = H1, W1, H0 * W0, tid - T0
    else:
        h, w, sl, local_t = H2, W2, H0 * W0 + H1 * W1, tid - T1

    tw = (w + BLOCK_W - 1) // BLOCK_W
    py = local_t // tw
    px0 = (local_t % tw) * BLOCK_W
    offs_x = px0 + tl.arange(0, BLOCK_W)
    m_x = offs_x < w

    offs_c = cid * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    b_base = bid * N + sl

    dx_acc = tl.zeros([BLOCK_W, BLOCK_C], dtype=tl.float32)
    for kh in tl.static_range(3):
        dy_y = py + 1 - kh
        mdy_y = (dy_y >= 0) & (dy_y < h)
        for kw in tl.static_range(3):
            k_idx = kh * 3 + kw
            wk = tl.load(w_ptr + offs_c * 9 + k_idx, mask=m_c, other=0.0).to(tl.float32)
            dy_x = offs_x + 1 - kw
            mdy = m_x & mdy_y & (dy_x >= 0) & (dy_x < w)
            dp = tl.load(
                dpre_ptr + (b_base + dy_y * w + dy_x)[:, None] * C + offs_c[None, :],
                mask=mdy[:, None] & m_c[None, :],
                other=0.0,
            ).to(tl.float32)
            dx_acc += dp * wk[None, :]

    center_off = (b_base + py * w + offs_x)[:, None] * C + offs_c[None, :]
    tl.store(
        dx_ptr + center_off, dx_acc.to(dx_ptr.dtype.element_ty), mask=m_x[:, None] & m_c[None, :]
    )


@triton.jit
def _token_dwconv3x3_bwd_dw_kernel(
    dw_part_ptr,  # [num_blocks, C, 9] fp32 (zero atomics!)
    dpre_ptr,  # [B, N, C]
    x_ptr,  # [B, N, C]
    N,
    C,
    H0,
    W0,
    R0,
    H1,
    W1,
    R1,
    H2,
    W2,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """Zero-atomic single-pass multi-row partial reduction for 3×3 DWConv ``dW``."""
    rid = tl.program_id(0)
    bid = tl.program_id(1)
    cid = tl.program_id(2)
    n_rid = tl.num_programs(0)

    if rid < R0:
        h, w, sl, local_r = H0, W0, 0, rid
    elif rid < R1:
        h, w, sl, local_r = H1, W1, H0 * W0, rid - R0
    else:
        h, w, sl, local_r = H2, W2, H0 * W0 + H1 * W1, rid - R1

    y_start = local_r * ROWS_PER_CTA
    y_end = tl.minimum(y_start + ROWS_PER_CTA, h)
    offs_c = cid * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    b_base = bid * N + sl
    out_slot = (bid * n_rid + rid) * C * 9

    a0 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a1 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a3 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a4 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a5 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a6 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a7 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a8 = tl.zeros([BLOCK_C], dtype=tl.float32)

    for py in range(y_start, y_end):
        y_top = py - 1
        y_bot = py + 1
        m_top = y_top >= 0
        m_bot = y_bot < h
        for px0 in range(0, w, BLOCK_W):
            offs_x = px0 + tl.arange(0, BLOCK_W)
            mx = offs_x < w
            m_dp = mx[:, None] & m_c[None, :]
            dp = tl.load(
                dpre_ptr + (b_base + py * w + offs_x)[:, None] * C + offs_c[None, :],
                mask=m_dp,
                other=0.0,
            ).to(tl.float32)

            xm1 = offs_x - 1
            xp1 = offs_x + 1
            ml = (mx & (xm1 >= 0))[:, None] & m_c[None, :]
            mr = (mx & (xp1 < w))[:, None] & m_c[None, :]

            if m_top:
                row_t = b_base + y_top * w
                a0 += tl.sum(
                    dp
                    * tl.load(
                        x_ptr + (row_t + xm1)[:, None] * C + offs_c[None, :], mask=ml, other=0.0
                    ).to(tl.float32),
                    axis=0,
                )
                a1 += tl.sum(
                    dp
                    * tl.load(
                        x_ptr + (row_t + offs_x)[:, None] * C + offs_c[None, :],
                        mask=m_dp,
                        other=0.0,
                    ).to(tl.float32),
                    axis=0,
                )
                a2 += tl.sum(
                    dp
                    * tl.load(
                        x_ptr + (row_t + xp1)[:, None] * C + offs_c[None, :], mask=mr, other=0.0
                    ).to(tl.float32),
                    axis=0,
                )

            row_m = b_base + py * w
            a3 += tl.sum(
                dp
                * tl.load(
                    x_ptr + (row_m + xm1)[:, None] * C + offs_c[None, :], mask=ml, other=0.0
                ).to(tl.float32),
                axis=0,
            )
            a4 += tl.sum(
                dp
                * tl.load(
                    x_ptr + (row_m + offs_x)[:, None] * C + offs_c[None, :], mask=m_dp, other=0.0
                ).to(tl.float32),
                axis=0,
            )
            a5 += tl.sum(
                dp
                * tl.load(
                    x_ptr + (row_m + xp1)[:, None] * C + offs_c[None, :], mask=mr, other=0.0
                ).to(tl.float32),
                axis=0,
            )

            if m_bot:
                row_b = b_base + y_bot * w
                a6 += tl.sum(
                    dp
                    * tl.load(
                        x_ptr + (row_b + xm1)[:, None] * C + offs_c[None, :], mask=ml, other=0.0
                    ).to(tl.float32),
                    axis=0,
                )
                a7 += tl.sum(
                    dp
                    * tl.load(
                        x_ptr + (row_b + offs_x)[:, None] * C + offs_c[None, :],
                        mask=m_dp,
                        other=0.0,
                    ).to(tl.float32),
                    axis=0,
                )
                a8 += tl.sum(
                    dp
                    * tl.load(
                        x_ptr + (row_b + xp1)[:, None] * C + offs_c[None, :], mask=mr, other=0.0
                    ).to(tl.float32),
                    axis=0,
                )

    base_out = dw_part_ptr + out_slot + offs_c * 9
    tl.store(base_out + 0, a0, mask=m_c)
    tl.store(base_out + 1, a1, mask=m_c)
    tl.store(base_out + 2, a2, mask=m_c)
    tl.store(base_out + 3, a3, mask=m_c)
    tl.store(base_out + 4, a4, mask=m_c)
    tl.store(base_out + 5, a5, mask=m_c)
    tl.store(base_out + 6, a6, mask=m_c)
    tl.store(base_out + 7, a7, mask=m_c)
    tl.store(base_out + 8, a8, mask=m_c)


class _TokenDWConv3x3GELUFn(Function):
    @staticmethod
    @custom_fwd(device_type='cuda')
    def forward(
        ctx: FunctionCtx, x: Tensor, weight: Tensor, bias: Tensor, H: int, W: int
    ) -> Tensor:
        dtype = autocast_dtype(x) or x.dtype
        x = x.to(dtype).contiguous()
        w2d = weight.view(x.shape[-1], 9).to(dtype).contiguous()
        b1d = bias.to(dtype).contiguous()
        B, N, C = x.shape
        H0, W0 = H * 2, W * 2
        H1, W1 = H, W
        H2, W2 = H // 2, W // 2
        block_w = 16
        block_c = min(128, triton.next_power_of_2(C))
        t0 = H0 * triton.cdiv(W0, block_w)
        t1 = t0 + H1 * triton.cdiv(W1, block_w)
        t_tot = t1 + H2 * triton.cdiv(W2, block_w)

        out = torch.empty_like(x)
        pre = torch.empty_like(x)
        grid = (t_tot, B, triton.cdiv(C, block_c))
        _token_dwconv3x3_gelu_fwd_kernel[grid](
            out, pre, x, w2d, b1d, N, C,
            H0, W0, t0, H1, W1, t1, H2, W2,
            BLOCK_W=block_w, BLOCK_C=block_c, num_warps=4,
        )  # fmt: skip
        ctx.save_for_backward(x, pre, w2d)
        ctx.dims = (H0, W0, t0, H1, W1, t1, H2, W2, t_tot, block_w, block_c)
        ctx.w_shape = weight.shape
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype
        return out

    @staticmethod
    @custom_bwd(device_type='cuda')
    def backward(ctx: FunctionCtx, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        x, pre, w2d = ctx.saved_tensors
        H0, W0, t0, H1, W1, t1, H2, W2, t_tot, block_w, block_c = ctx.dims
        B, N, C = x.shape
        M = B * N
        grad_out = grad_out.to(x.dtype).contiguous()

        dpre = torch.empty_like(pre)
        rows_per_cta = 64 if M >= 4096 else 16
        n_row_ctas = triton.cdiv(M, rows_per_cta)
        db_part = torch.empty((n_row_ctas, C), dtype=torch.float32, device=x.device)
        _gelu_bwd_bias_kernel[(n_row_ctas, triton.cdiv(C, block_c))](
            dpre.view(M, C), db_part, grad_out.view(M, C), pre.view(M, C), M, C,
            ROWS_PER_CTA=rows_per_cta, BLOCK_C=block_c, num_warps=4,
        )  # fmt: skip

        dx = torch.empty_like(x)
        grid = (t_tot, B, triton.cdiv(C, block_c))
        _token_dwconv3x3_bwd_dx_kernel[grid](
            dx, dpre, w2d, N, C,
            H0, W0, t0, H1, W1, t1, H2, W2,
            BLOCK_W=block_w, BLOCK_C=block_c, num_warps=4,
        )  # fmt: skip

        rows_dw = 16
        r0 = triton.cdiv(H0, rows_dw)
        r1 = r0 + triton.cdiv(H1, rows_dw)
        r_tot = r1 + triton.cdiv(H2, rows_dw)
        dw_part = torch.empty((B * r_tot, C, 9), dtype=torch.float32, device=x.device)
        _token_dwconv3x3_bwd_dw_kernel[(r_tot, B, triton.cdiv(C, block_c))](
            dw_part, dpre, x, N, C,
            H0, W0, r0, H1, W1, r1, H2, W2,
            ROWS_PER_CTA=rows_dw, BLOCK_W=32, BLOCK_C=block_c, num_warps=4,
        )  # fmt: skip
        return (
            dx,
            dw_part.sum(dim=0).view(ctx.w_shape).to(ctx.w_dtype),
            db_part.sum(dim=0).to(ctx.b_dtype),
            None,
            None,
        )


def token_dwconv3x3_gelu(x: Tensor, dwconv: nn.Conv2d, H: int, W: int) -> Tensor:
    """Multi-level 3×3 DWConv + bias + exact GELU directly on flat ``(B, N, C)``."""
    return _TokenDWConv3x3GELUFn.apply(x, dwconv.weight, dwconv.bias, H, W)


# ---------------------------------------------------------------------------
# 5. Multi-level split 3x3 / 5x5 TokenDWConv for MRFP (eliminates splits/transposes)
# ---------------------------------------------------------------------------


@triton.jit
def _token_split_dw35_fwd_kernel(
    out_ptr,  # [B, N_lvl, C]
    x_ptr,  # [B, N_lvl, C]
    w3_ptr,  # [C_half, 9]
    b3_ptr,  # [C_half]
    w5_ptr,  # [C_half, 25]
    b5_ptr,  # [C_half]
    H,
    W,
    C,
    C_HALF,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    tid = tl.program_id(0)
    bid = tl.program_id(1)
    cid = tl.program_id(2)
    tw = (W + BLOCK_W - 1) // BLOCK_W
    py = tid // tw
    px0 = (tid % tw) * BLOCK_W
    offs_x = px0 + tl.arange(0, BLOCK_W)
    m_x = offs_x < W

    c0 = cid * BLOCK_C
    offs_c = c0 + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    b_base = bid * (H * W)

    # Half the channel tiles run 3x3, the other half run 5x5 (C_HALF is a multiple of BLOCK_C).
    if c0 < C_HALF:
        acc = tl.load(b3_ptr + offs_c, mask=m_c, other=0.0).to(tl.float32)[None, :]
        acc = tl.broadcast_to(acc, [BLOCK_W, BLOCK_C])
        for kh in tl.static_range(3):
            iy = py + kh - 1
            my = (iy >= 0) & (iy < H)
            for kw in tl.static_range(3):
                ix = offs_x + kw - 1
                m_px = my & (ix >= 0) & (ix < W)
                wk = tl.load(w3_ptr + offs_c * 9 + (kh * 3 + kw), mask=m_c, other=0.0).to(
                    tl.float32
                )
                xv = tl.load(
                    x_ptr + (b_base + iy * W + ix)[:, None] * C + offs_c[None, :],
                    mask=m_px[:, None] & m_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += xv * wk[None, :]
    else:
        lc = offs_c - C_HALF
        m_lc = lc < C_HALF
        acc = tl.load(b5_ptr + lc, mask=m_lc, other=0.0).to(tl.float32)[None, :]
        acc = tl.broadcast_to(acc, [BLOCK_W, BLOCK_C])
        for kh in tl.static_range(5):
            iy = py + kh - 2
            my = (iy >= 0) & (iy < H)
            for kw in tl.static_range(5):
                ix = offs_x + kw - 2
                m_px = my & (ix >= 0) & (ix < W)
                wk = tl.load(w5_ptr + lc * 25 + (kh * 5 + kw), mask=m_lc, other=0.0).to(tl.float32)
                xv = tl.load(
                    x_ptr + (b_base + iy * W + ix)[:, None] * C + offs_c[None, :],
                    mask=m_px[:, None] & m_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += xv * wk[None, :]

    tl.store(
        out_ptr + (b_base + py * W + offs_x)[:, None] * C + offs_c[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=m_x[:, None] & m_c[None, :],
    )


@triton.jit
def _token_split_dw35_bwd_dx_kernel(
    dx_ptr,
    dy_ptr,
    w3_ptr,
    w5_ptr,
    H,
    W,
    C,
    C_HALF,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """Zero-atomic transposed 3×3 / 5×5 DWConv for ``dX`` directly on ``(B, H*W, C)``."""
    tid = tl.program_id(0)
    bid = tl.program_id(1)
    cid = tl.program_id(2)
    tw = (W + BLOCK_W - 1) // BLOCK_W
    py = tid // tw
    px0 = (tid % tw) * BLOCK_W
    offs_x = px0 + tl.arange(0, BLOCK_W)
    m_x = offs_x < W

    c0 = cid * BLOCK_C
    offs_c = c0 + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    b_base = bid * (H * W)
    dx_acc = tl.zeros([BLOCK_W, BLOCK_C], dtype=tl.float32)

    if c0 < C_HALF:
        for kh in tl.static_range(3):
            dy_y = py + 1 - kh
            mdy_y = (dy_y >= 0) & (dy_y < H)
            for kw in tl.static_range(3):
                k_idx = kh * 3 + kw
                wk = tl.load(w3_ptr + offs_c * 9 + k_idx, mask=m_c, other=0.0).to(tl.float32)
                dy_x = offs_x + 1 - kw
                mdy = m_x & mdy_y & (dy_x >= 0) & (dy_x < W)
                dp = tl.load(
                    dy_ptr + (b_base + dy_y * W + dy_x)[:, None] * C + offs_c[None, :],
                    mask=mdy[:, None] & m_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                dx_acc += dp * wk[None, :]
    else:
        lc = offs_c - C_HALF
        m_lc = lc < C_HALF
        for kh in tl.static_range(5):
            dy_y = py + 2 - kh
            mdy_y = (dy_y >= 0) & (dy_y < H)
            for kw in tl.static_range(5):
                k_idx = kh * 5 + kw
                wk = tl.load(w5_ptr + lc * 25 + k_idx, mask=m_lc, other=0.0).to(tl.float32)
                dy_x = offs_x + 2 - kw
                mdy = m_x & mdy_y & (dy_x >= 0) & (dy_x < W)
                dp = tl.load(
                    dy_ptr + (b_base + dy_y * W + dy_x)[:, None] * C + offs_c[None, :],
                    mask=mdy[:, None] & m_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                dx_acc += dp * wk[None, :]

    center_off = (b_base + py * W + offs_x)[:, None] * C + offs_c[None, :]
    tl.store(
        dx_ptr + center_off, dx_acc.to(dx_ptr.dtype.element_ty), mask=m_x[:, None] & m_c[None, :]
    )


@triton.jit
def _token_split_dw35_bwd_dw_kernel(
    dw3_part_ptr,  # [num_blocks, C_HALF, 9] fp32
    db3_part_ptr,  # [num_blocks, C_HALF] fp32
    dw5_part_ptr,  # [num_blocks, C_HALF, 25] fp32
    db5_part_ptr,  # [num_blocks, C_HALF] fp32
    dy_ptr,
    x_ptr,
    H,
    W,
    C,
    C_HALF,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """Zero-atomic register-accumulated partial reduction for split 3×3 / 5×5 ``dW`` & ``dBias``."""
    rid = tl.program_id(0)
    bid = tl.program_id(1)
    cid = tl.program_id(2)
    n_rid = tl.num_programs(0)
    y_start = rid * ROWS_PER_CTA
    y_end = tl.minimum(y_start + ROWS_PER_CTA, H)

    c0 = cid * BLOCK_C
    offs_c = c0 + tl.arange(0, BLOCK_C)
    m_c = offs_c < C
    b_base = bid * (H * W)
    slot = bid * n_rid + rid

    if c0 < C_HALF:
        db_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        a0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a4 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a5 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a6 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a7 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a8 = tl.zeros([BLOCK_C], dtype=tl.float32)
        for py in range(y_start, y_end):
            m_top = (py - 1) >= 0
            m_bot = (py + 1) < H
            for px0 in range(0, W, BLOCK_W):
                offs_x = px0 + tl.arange(0, BLOCK_W)
                mx = offs_x < W
                m_dp = mx[:, None] & m_c[None, :]
                dp = tl.load(
                    dy_ptr + (b_base + py * W + offs_x)[:, None] * C + offs_c[None, :],
                    mask=m_dp,
                    other=0.0,
                ).to(tl.float32)
                db_acc += tl.sum(dp, axis=0)
                xm1, xp1 = offs_x - 1, offs_x + 1
                ml = (mx & (xm1 >= 0))[:, None] & m_c[None, :]
                mr = (mx & (xp1 < W))[:, None] & m_c[None, :]
                if m_top:
                    rt = b_base + (py - 1) * W
                    a0 += tl.sum(
                        dp
                        * tl.load(
                            x_ptr + (rt + xm1)[:, None] * C + offs_c[None, :], mask=ml, other=0.0
                        ).to(tl.float32),
                        axis=0,
                    )
                    a1 += tl.sum(
                        dp
                        * tl.load(
                            x_ptr + (rt + offs_x)[:, None] * C + offs_c[None, :],
                            mask=m_dp,
                            other=0.0,
                        ).to(tl.float32),
                        axis=0,
                    )
                    a2 += tl.sum(
                        dp
                        * tl.load(
                            x_ptr + (rt + xp1)[:, None] * C + offs_c[None, :], mask=mr, other=0.0
                        ).to(tl.float32),
                        axis=0,
                    )
                rm = b_base + py * W
                a3 += tl.sum(
                    dp
                    * tl.load(
                        x_ptr + (rm + xm1)[:, None] * C + offs_c[None, :], mask=ml, other=0.0
                    ).to(tl.float32),
                    axis=0,
                )
                a4 += tl.sum(
                    dp
                    * tl.load(
                        x_ptr + (rm + offs_x)[:, None] * C + offs_c[None, :], mask=m_dp, other=0.0
                    ).to(tl.float32),
                    axis=0,
                )
                a5 += tl.sum(
                    dp
                    * tl.load(
                        x_ptr + (rm + xp1)[:, None] * C + offs_c[None, :], mask=mr, other=0.0
                    ).to(tl.float32),
                    axis=0,
                )
                if m_bot:
                    rb = b_base + (py + 1) * W
                    a6 += tl.sum(
                        dp
                        * tl.load(
                            x_ptr + (rb + xm1)[:, None] * C + offs_c[None, :], mask=ml, other=0.0
                        ).to(tl.float32),
                        axis=0,
                    )
                    a7 += tl.sum(
                        dp
                        * tl.load(
                            x_ptr + (rb + offs_x)[:, None] * C + offs_c[None, :],
                            mask=m_dp,
                            other=0.0,
                        ).to(tl.float32),
                        axis=0,
                    )
                    a8 += tl.sum(
                        dp
                        * tl.load(
                            x_ptr + (rb + xp1)[:, None] * C + offs_c[None, :], mask=mr, other=0.0
                        ).to(tl.float32),
                        axis=0,
                    )
        tl.store(db3_part_ptr + slot * C_HALF + offs_c, db_acc, mask=m_c)
        b3o = dw3_part_ptr + slot * C_HALF * 9 + offs_c * 9
        tl.store(b3o + 0, a0, mask=m_c)
        tl.store(b3o + 1, a1, mask=m_c)
        tl.store(b3o + 2, a2, mask=m_c)
        tl.store(b3o + 3, a3, mask=m_c)
        tl.store(b3o + 4, a4, mask=m_c)
        tl.store(b3o + 5, a5, mask=m_c)
        tl.store(b3o + 6, a6, mask=m_c)
        tl.store(b3o + 7, a7, mask=m_c)
        tl.store(b3o + 8, a8, mask=m_c)
    else:
        lc = offs_c - C_HALF
        m_lc = lc < C_HALF
        db_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for kh in tl.static_range(5):
            r0 = tl.zeros([BLOCK_C], dtype=tl.float32)
            r1 = tl.zeros([BLOCK_C], dtype=tl.float32)
            r2 = tl.zeros([BLOCK_C], dtype=tl.float32)
            r3 = tl.zeros([BLOCK_C], dtype=tl.float32)
            r4 = tl.zeros([BLOCK_C], dtype=tl.float32)
            for py in range(y_start, y_end):
                xy = py + kh - 2
                valid_y = (xy >= 0) & (xy < H)
                if (kh == 0) | valid_y:
                    for px0 in range(0, W, BLOCK_W):
                        offs_x = px0 + tl.arange(0, BLOCK_W)
                        mx = offs_x < W
                        m_dp = mx[:, None] & m_c[None, :]
                        dp = tl.load(
                            dy_ptr + (b_base + py * W + offs_x)[:, None] * C + offs_c[None, :],
                            mask=m_dp,
                            other=0.0,
                        ).to(tl.float32)
                        if kh == 0:
                            db_acc += tl.sum(dp, axis=0)
                        if valid_y:
                            rx = b_base + xy * W
                            xm2, xm1, xp1, xp2 = offs_x - 2, offs_x - 1, offs_x + 1, offs_x + 2
                            r0 += tl.sum(
                                dp
                                * tl.load(
                                    x_ptr + (rx + xm2)[:, None] * C + offs_c[None, :],
                                    mask=(mx & (xm2 >= 0))[:, None] & m_c[None, :],
                                    other=0.0,
                                ).to(tl.float32),
                                axis=0,
                            )
                            r1 += tl.sum(
                                dp
                                * tl.load(
                                    x_ptr + (rx + xm1)[:, None] * C + offs_c[None, :],
                                    mask=(mx & (xm1 >= 0))[:, None] & m_c[None, :],
                                    other=0.0,
                                ).to(tl.float32),
                                axis=0,
                            )
                            r2 += tl.sum(
                                dp
                                * tl.load(
                                    x_ptr + (rx + offs_x)[:, None] * C + offs_c[None, :],
                                    mask=m_dp,
                                    other=0.0,
                                ).to(tl.float32),
                                axis=0,
                            )
                            r3 += tl.sum(
                                dp
                                * tl.load(
                                    x_ptr + (rx + xp1)[:, None] * C + offs_c[None, :],
                                    mask=(mx & (xp1 < W))[:, None] & m_c[None, :],
                                    other=0.0,
                                ).to(tl.float32),
                                axis=0,
                            )
                            r4 += tl.sum(
                                dp
                                * tl.load(
                                    x_ptr + (rx + xp2)[:, None] * C + offs_c[None, :],
                                    mask=(mx & (xp2 < W))[:, None] & m_c[None, :],
                                    other=0.0,
                                ).to(tl.float32),
                                axis=0,
                            )
            b5o = dw5_part_ptr + slot * C_HALF * 25 + lc * 25 + kh * 5
            tl.store(b5o + 0, r0, mask=m_lc)
            tl.store(b5o + 1, r1, mask=m_lc)
            tl.store(b5o + 2, r2, mask=m_lc)
            tl.store(b5o + 3, r3, mask=m_lc)
            tl.store(b5o + 4, r4, mask=m_lc)
        tl.store(db5_part_ptr + slot * C_HALF + lc, db_acc, mask=m_lc)


class _TokenSplitDW35Fn(Function):
    @staticmethod
    @custom_fwd(device_type='cuda')
    def forward(
        ctx: FunctionCtx,
        x: Tensor,
        w3: Tensor,
        b3: Tensor,
        w5: Tensor,
        b5: Tensor,
        H: int,
        W: int,
    ) -> Tensor:
        dtype = autocast_dtype(x) or x.dtype
        x = x.to(dtype).contiguous()
        B, _, C = x.shape
        c_half = C // 2
        w3f = w3.view(c_half, 9).to(dtype).contiguous()
        b3f = b3.to(dtype).contiguous()
        w5f = w5.view(c_half, 25).to(dtype).contiguous()
        b5f = b5.to(dtype).contiguous()
        block_w = 16
        # Ensure BLOCK_C divides c_half cleanly so each CTA is purely 3x3 or 5x5
        block_c = (
            64 if c_half % 64 == 0 else (32 if c_half % 32 == 0 else triton.next_power_of_2(c_half))
        )
        out = torch.empty_like(x)
        grid = (H * triton.cdiv(W, block_w), B, triton.cdiv(C, block_c))
        _token_split_dw35_fwd_kernel[grid](
            out, x, w3f, b3f, w5f, b5f, H, W, C, c_half,
            BLOCK_W=block_w, BLOCK_C=block_c, num_warps=4,
        )  # fmt: skip
        ctx.save_for_backward(x, w3f, w5f)
        ctx.meta = (H, W, C, c_half, block_w, block_c, w3.shape, w5.shape, w3.dtype, b3.dtype)
        return out

    @staticmethod
    @custom_bwd(device_type='cuda')
    def backward(ctx: FunctionCtx, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        x, w3f, w5f = ctx.saved_tensors
        H, W, C, c_half, block_w, block_c, w3_sh, w5_sh, w_dt, b_dt = ctx.meta
        B = x.shape[0]
        grad_out = grad_out.to(x.dtype).contiguous()
        dx = torch.empty_like(x)
        grid = (H * triton.cdiv(W, block_w), B, triton.cdiv(C, block_c))
        _token_split_dw35_bwd_dx_kernel[grid](
            dx, grad_out, w3f, w5f, H, W, C, c_half,
            BLOCK_W=block_w, BLOCK_C=block_c, num_warps=4,
        )  # fmt: skip

        rows_dw = 16
        n_rid = triton.cdiv(H, rows_dw)
        n_slots = B * n_rid
        dw3_p = torch.empty((n_slots, c_half, 9), dtype=torch.float32, device=x.device)
        db3_p = torch.empty((n_slots, c_half), dtype=torch.float32, device=x.device)
        dw5_p = torch.empty((n_slots, c_half, 25), dtype=torch.float32, device=x.device)
        db5_p = torch.empty((n_slots, c_half), dtype=torch.float32, device=x.device)
        _token_split_dw35_bwd_dw_kernel[(n_rid, B, triton.cdiv(C, block_c))](
            dw3_p, db3_p, dw5_p, db5_p, grad_out, x, H, W, C, c_half,
            ROWS_PER_CTA=rows_dw, BLOCK_W=32, BLOCK_C=block_c, num_warps=4,
        )  # fmt: skip
        return (
            dx,
            dw3_p.sum(dim=0).view(w3_sh).to(w_dt),
            db3_p.sum(dim=0).to(b_dt),
            dw5_p.sum(dim=0).view(w5_sh).to(w_dt),
            db5_p.sum(dim=0).to(b_dt),
            None,
            None,
        )


def token_split_dw35(x: Tensor, conv3: nn.Conv2d, conv5: nn.Conv2d, H: int, W: int) -> Tensor:
    """Split-channel 3×3 / 5×5 DWConv directly on flat ``(B, H*W, C)``."""
    return _TokenSplitDW35Fn.apply(x, conv3.weight, conv3.bias, conv5.weight, conv5.bias, H, W)


# ---------------------------------------------------------------------------
# 6. Fused MSDA Q-projections + MSDA v2 dispatch
# ---------------------------------------------------------------------------


def fused_msda_forward(
    attn: MSDeformAttn,
    query: Tensor,
    reference_points: Tensor,
    input_flatten: Tensor,
    input_spatial_shapes: Tensor,
    shapes_tuple: tuple[tuple[int, int], ...] | None = None,
    deterministic: bool = False,
) -> Tensor:
    """``MSDeformAttn.forward`` with fused offset+logit GEMM and MSDA v2."""
    B, Lq, _ = query.shape
    _, Lin, _ = input_flatten.shape
    H, L, P = attn.n_heads, attn.n_levels, attn.n_points

    value = attn.value_proj(input_flatten).view(B, Lin, H, -1)

    # Fuse sampling_offsets + attention_weights into ONE cuBLAS GEMM reading
    # ``query`` once instead of twice (state_dict keys remain untouched).
    off_w, off_b = attn.sampling_offsets.weight, attn.sampling_offsets.bias
    att_w, att_b = attn.attention_weights.weight, attn.attention_weights.bias
    q_proj = F.linear(query, torch.cat([off_w, att_w], dim=0), torch.cat([off_b, att_b], dim=0))
    n_off = off_w.shape[0]
    offsets = q_proj[..., :n_off].view(B, Lq, H, L, P, 2)
    logits = q_proj[..., n_off:].view(B, Lq, H, L * P)

    if query.is_cuda and attn.backend in ('auto', 'triton'):
        out = FusedMSDAV2Function.apply(
            value,
            input_spatial_shapes,
            reference_points,
            offsets,
            logits,
            shapes_tuple,
            deterministic,
        )
        return attn.output_proj(out.reshape(B, Lq, -1))

    # CPU / explicit pytorch fallback
    return attn(query, reference_points, input_flatten, input_spatial_shapes, None, None)


# ---------------------------------------------------------------------------
# 7. High-level module runners (keep state_dict keys 100% unchanged)
# ---------------------------------------------------------------------------


def triton_conv_ffn(ffn: nn.Module, x: Tensor, H: int, W: int) -> Tensor:
    """Run ``ConvFFN`` using :func:`token_dwconv3x3_gelu` on CUDA."""
    if not x.is_cuda or type(ffn.act) is not nn.GELU:
        return ffn(x, H, W)
    x = ffn.fc1(x)
    x = token_dwconv3x3_gelu(x, ffn.dwconv.dwconv, H, W)
    x = ffn.drop(x)
    x = ffn.fc2(x)
    return ffn.drop(x)


def triton_mrfp(mrfp: nn.Module, x: Tensor, H: int, W: int) -> Tensor:
    """Run ``MRFP`` using :func:`token_split_dw35` + zero-copy NHWC ``BatchNorm2d``."""
    if not x.is_cuda:
        return mrfp(x, H, W)
    x = mrfp.fc1(x)
    B, N, C = x.shape
    n = N // 21
    mdw = mrfp.dwconv
    levels = (
        (x[:, : 16 * n], H * 2, W * 2, mdw.dwconv1, mdw.dwconv2, mdw.bn1, mdw.act1),
        (x[:, 16 * n : 20 * n], H, W, mdw.dwconv3, mdw.dwconv4, mdw.bn2, mdw.act2),
        (x[:, 20 * n :], H // 2, W // 2, mdw.dwconv5, mdw.dwconv6, mdw.bn3, mdw.act3),
    )
    outs = []
    for xi, hl, wl, conv3, conv5, bn, act in levels:
        yi = token_split_dw35(xi, conv3, conv5, hl, wl)
        # Zero-copy channels_last (NHWC) view so BatchNorm2d needs no transpose!
        yi_nhwc = yi.view(B, hl, wl, C).permute(0, 3, 1, 2)
        yi_nhwc = act(bn(yi_nhwc))
        outs.append(yi_nhwc.permute(0, 2, 3, 1).reshape(B, hl * wl, C))
    x = torch.cat(outs, dim=1)
    x = mrfp.act(x)
    x = mrfp.drop(x)
    x = mrfp.fc2(x)
    return mrfp.drop(x)


def triton_cti_toc(
    cti: nn.Module,
    query: Tensor,
    feat: Tensor,
    H: int,
    W: int,
    deterministic: bool = False,
) -> Tensor:
    """Run ``CTI_toC`` or ``Extractor_CTI`` using fused Triton kernels."""
    from ..cradiov4.comer_modules import Extractor_CTI

    is_extractor = isinstance(cti, Extractor_CTI)

    def _inner(query: Tensor, feat: Tensor) -> Tensor:
        query = add_vit_slice(query, feat)
        if is_extractor and cti.with_cffn:
            h_ffn, _ = fused_add_amp_layernorm(query, None, cti.ffn_norm)
            ffn_out = cti.drop_path(triton_conv_ffn(cti.ffn, h_ffn, H, W))
            if cti.cnn_feature_interaction and isinstance(cti.feat_norm, nn.Identity):
                q_norm, query = fused_add_amp_layernorm(query, ffn_out, cti.query_norm)
                f_in = query
            else:
                query = query + ffn_out
                if not cti.cnn_feature_interaction:
                    return query
                q_norm, _ = fused_add_amp_layernorm(query, None, cti.query_norm)
                f_in, _ = fused_add_amp_layernorm(query, None, cti.feat_norm)
        else:
            if not cti.cnn_feature_interaction:
                return query
            q_norm, _ = fused_add_amp_layernorm(query, None, cti.query_norm)
            f_in, _ = fused_add_amp_layernorm(query, None, cti.feat_norm)

        cf = cti.cfinter
        ref, shapes, _, shapes_tuple = cached_deform_inputs_only_one(H, W, str(query.device))
        q_in, _ = fused_add_amp_layernorm(q_norm, None, cf.query_norm)
        f_norm, _ = fused_add_amp_layernorm(f_in, None, cf.feat_norm)
        attn_out = fused_msda_forward(
            cf.attn, q_in, ref, f_norm, shapes, shapes_tuple, deterministic
        )
        if cf.with_cffn:
            # Note: in original CTI_toC, cfinter receives q_norm as its ``query``
            # residual base (``query = q_norm + attn``), NOT raw ``query``!
            h_ffn2, res = fused_add_amp_layernorm(q_norm, attn_out, cf.ffn_norm)
            return res + cf.drop_path(triton_conv_ffn(cf.ffn, h_ffn2, H, W))
        return q_norm + attn_out

    if cti.with_cp and query.requires_grad:
        import torch.utils.checkpoint as cp

        return cp.checkpoint(_inner, query, feat, use_reentrant=False)
    return _inner(query, feat)


def triton_injector_tov(
    injector: nn.Module,
    query: Tensor,
    feat: Tensor,
    H: int,
    W: int,
    deterministic: bool = False,
) -> Tensor:
    """Run ``InjectorToV`` using cached refs, fused norms and MSDA v2."""
    ref = cached_vit_ref(H, W, str(query.device))
    _, shapes, _, shapes_tuple = cached_deform_inputs_only_one(H, W, str(query.device))

    def _inner(query: Tensor, feat: Tensor) -> Tensor:
        q_norm, _ = fused_add_amp_layernorm(query, None, injector.query_norm)
        f_norm, _ = fused_add_amp_layernorm(feat, None, injector.feat_norm)
        attn_out = fused_msda_forward(
            injector.attn, q_norm, ref, f_norm, shapes, shapes_tuple, deterministic
        )
        return query + injector.gamma * attn_out

    if injector.with_cp and feat.requires_grad:
        import torch.utils.checkpoint as cp

        return cp.checkpoint(_inner, query, feat, use_reentrant=False)
    return _inner(query, feat)


# ---------------------------------------------------------------------------
# 8. In-place class-swap helpers (preserve state_dict, isinstance, hooks)
# ---------------------------------------------------------------------------


def enable_triton_adapter(interactions: nn.Module, deterministic: bool = False) -> int:
    """Switch ``MRFP``, ``CTI_toC``, ``Extractor_CTI`` and ``InjectorToV`` in
    ``interactions`` to their fused Triton ``forward`` implementations in place.

    Preserves every parameter, ``state_dict`` key, ``isinstance`` relation and
    forward hook (including ``tools/comer_fast/profile_step.py`` scopes).
    """
    from ..cradiov4.comer_modules import MRFP, CTI_toC, Extractor_CTI
    from .modules import InjectorToV

    class _TritonMRFP(MRFP):
        def forward(self, x: Tensor, H: int, W: int) -> Tensor:
            # Triton split 3x3/5x5 is faster in eval/inference; PyTorch cuDNN
            # 5x5 wgrad is slightly faster during training backward.
            if not x.is_cuda or torch.is_grad_enabled():
                return super().forward(x, H, W)
            return triton_mrfp(self, x, H, W)

    class _TritonCTI_toC(CTI_toC):  # noqa: N801
        def forward(
            self,
            query: Tensor,
            reference_points: Tensor,
            feat: Tensor,
            spatial_shapes: Tensor,
            level_start_index: Tensor,
            H: int,
            W: int,
        ) -> Tensor:
            del reference_points, spatial_shapes, level_start_index
            if not query.is_cuda:
                return super().forward(query, None, feat, None, None, H, W)
            return triton_cti_toc(
                self, query, feat, H, W, deterministic=getattr(self, '_msda_deterministic', False)
            )

    class _TritonExtractor_CTI(Extractor_CTI):  # noqa: N801
        def forward(
            self,
            query: Tensor,
            reference_points: Tensor,
            feat: Tensor,
            spatial_shapes: Tensor,
            level_start_index: Tensor,
            H: int,
            W: int,
        ) -> Tensor:
            del reference_points, spatial_shapes, level_start_index
            if not query.is_cuda:
                return super().forward(query, None, feat, None, None, H, W)
            return triton_cti_toc(
                self, query, feat, H, W, deterministic=getattr(self, '_msda_deterministic', False)
            )

    class _TritonInjectorToV(InjectorToV):
        def forward(
            self,
            query: Tensor,
            reference_points: Tensor,
            feat: Tensor,
            spatial_shapes: Tensor,
            level_start_index: Tensor,
            H: int,
            W: int,
        ) -> Tensor:
            if not query.is_cuda:
                return super().forward(
                    query, reference_points, feat, spatial_shapes, level_start_index, H, W
                )
            return triton_injector_tov(
                self, query, feat, H, W, deterministic=getattr(self, '_msda_deterministic', False)
            )

    swaps = {
        MRFP: _TritonMRFP,
        CTI_toC: _TritonCTI_toC,
        Extractor_CTI: _TritonExtractor_CTI,
        InjectorToV: _TritonInjectorToV,
    }
    count = 0
    for m in interactions.modules():
        cls = swaps.get(type(m))
        if cls is not None:
            m.__class__ = cls
            m._msda_deterministic = deterministic
            count += 1
    return count
