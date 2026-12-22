# Copyright (c) OpenMMLab. All rights reserved.
"""Triton kernels of ``BatchNorm + SiLU`` on ``[P, C]`` pixels (channels-last memory).

No kernel uses bf16 arithmetic, matrix units or float atomics, so they build for
every generation from Turing on.
"""

import triton
import triton.language as tl


@triton.jit
def moments_kernel(
    mean_ptr,  # [blocks, C] fp32
    m2_ptr,  # [blocks, C] fp32
    x_ptr,  # [P, C]
    P,
    C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """Mean and centred sum of squares of ``BLOCK_P`` pixels.

    Centring inside the block keeps fp32 accurate when a channel's mean is
    much larger than its deviation.
    """
    block = tl.program_id(0)
    offs_p = block * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mp, mc = offs_p < P, offs_c < C
    m = mp[:, None] & mc[None, :]
    x = tl.load(x_ptr + offs_p[:, None] * C + offs_c[None, :], mask=m, other=0.0).to(tl.float32)
    n = tl.minimum(P - block * BLOCK_P, BLOCK_P)
    mean = tl.sum(x, axis=0) / n
    d = tl.where(m, x - mean[None, :], 0.0)
    tl.store(mean_ptr + block * C + offs_c, mean, mask=mc)
    tl.store(m2_ptr + block * C + offs_c, tl.sum(d * d, axis=0), mask=mc)


@triton.jit
def forward_kernel(
    out_ptr,  # [P, C]
    x_ptr,  # [P, C]
    mean_ptr,
    scale_ptr,  # weight * invstd
    bias_ptr,
    P,
    C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    offs_p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mc = offs_c < C
    m = (offs_p < P)[:, None] & mc[None, :]
    offs = offs_p[:, None] * C + offs_c[None, :]
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + offs_c, mask=mc, other=0.0)
    scale = tl.load(scale_ptr + offs_c, mask=mc, other=0.0)
    bias = tl.load(bias_ptr + offs_c, mask=mc, other=0.0)
    y = (x - mean[None, :]) * scale[None, :] + bias[None, :]
    y = y / (1.0 + tl.exp(-y))
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _grad_y(x, g, mean, invstd, weight, bias):  # noqa: ANN202
    """Normalised input and the gradient before the SiLU."""
    xhat = (x - mean[None, :]) * invstd[None, :]
    y = xhat * weight[None, :] + bias[None, :]
    s = 1.0 / (1.0 + tl.exp(-y))
    return xhat, g * s * (1.0 + y * (1.0 - s))


@triton.jit
def backward_reduce_kernel(
    sums_ptr,  # [blocks, 2, C] fp32: sum(g), sum(g * xhat)
    grad_ptr,
    x_ptr,
    mean_ptr,
    invstd_ptr,
    weight_ptr,
    bias_ptr,
    P,
    C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    block = tl.program_id(0)
    offs_p = block * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mc = offs_c < C
    m = (offs_p < P)[:, None] & mc[None, :]
    offs = offs_p[:, None] * C + offs_c[None, :]
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(grad_ptr + offs, mask=m, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + offs_c, mask=mc, other=0.0)
    invstd = tl.load(invstd_ptr + offs_c, mask=mc, other=0.0)
    weight = tl.load(weight_ptr + offs_c, mask=mc, other=0.0)
    bias = tl.load(bias_ptr + offs_c, mask=mc, other=0.0)
    xhat, g = _grad_y(x, g, mean, invstd, weight, bias)
    tl.store(sums_ptr + block * 2 * C + offs_c, tl.sum(g, axis=0), mask=mc)
    tl.store(sums_ptr + (block * 2 + 1) * C + offs_c, tl.sum(g * xhat, axis=0), mask=mc)


@triton.jit
def backward_input_kernel(
    dx_ptr,  # [P, C]
    grad_ptr,
    x_ptr,
    mean_ptr,
    invstd_ptr,
    weight_ptr,
    bias_ptr,
    mean_g_ptr,  # sum(g) / n over all processes
    mean_gx_ptr,  # sum(g * xhat) / n over all processes
    P,
    C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    offs_p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mc = offs_c < C
    m = (offs_p < P)[:, None] & mc[None, :]
    offs = offs_p[:, None] * C + offs_c[None, :]
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(grad_ptr + offs, mask=m, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + offs_c, mask=mc, other=0.0)
    invstd = tl.load(invstd_ptr + offs_c, mask=mc, other=0.0)
    weight = tl.load(weight_ptr + offs_c, mask=mc, other=0.0)
    bias = tl.load(bias_ptr + offs_c, mask=mc, other=0.0)
    mean_g = tl.load(mean_g_ptr + offs_c, mask=mc, other=0.0)
    mean_gx = tl.load(mean_gx_ptr + offs_c, mask=mc, other=0.0)
    xhat, g = _grad_y(x, g, mean, invstd, weight, bias)
    dx = (g - mean_g[None, :] - xhat * mean_gx[None, :]) * (weight * invstd)[None, :]
    tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=m)
