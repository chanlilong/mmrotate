# Copyright (c) OpenMMLab. All rights reserved.
"""Triton kernels of the dynamic convolution ``relu(layer_norm(bins @ filter))``.

Every query has its own ``[C, C]`` filter. Inputs are read in their own dtype; sums and the
normalisation are float32.
"""

import triton
from triton import language as tl


def _configs(name: str) -> list:
    # Few, because these tiles take seconds to compile and autotuning compiles all of them.
    return [
        triton.Config({name: size}, num_warps=nw, num_stages=1)
        for size in (32, 64)
        for nw in (4, 8)
    ]


@triton.jit
def _normalised(  # noqa: ANN202
    x_ptr,
    filter_ptr,
    q,
    P: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """``(y - mean) / std`` and ``1 / std`` of ``y = bins @ filter`` for one query."""
    dtype = filter_ptr.dtype.element_ty
    offs_p = tl.arange(0, BLOCK_P)
    offs_c = tl.arange(0, C)
    m_p = (offs_p < P)[:, None]
    x_base = x_ptr + q.to(tl.int64) * (P * C)
    f_base = filter_ptr + q.to(tl.int64) * (C * C)
    acc = tl.zeros([BLOCK_P, C], dtype=tl.float32)
    for i0 in range(0, C, BLOCK_I):
        offs_i = i0 + tl.arange(0, BLOCK_I)
        m_i = offs_i < C
        x = tl.load(
            x_base + offs_p[:, None] * C + offs_i[None, :], mask=m_p & m_i[None, :], other=0.0
        )
        cell = offs_i[:, None] * C + offs_c[None, :]
        f = tl.load(f_base + cell, mask=m_i[:, None], other=0.0)
        acc += tl.dot(x.to(dtype), f, out_dtype=tl.float32, allow_tf32=False)
    mean = tl.sum(acc, axis=1) / C
    acc = acc - mean[:, None]
    var = tl.sum(acc * acc, axis=1) / C
    inv = 1.0 / tl.sqrt(var + EPS)
    return acc * inv[:, None], inv


@triton.autotune(configs=_configs('BLOCK_I'), key=['P', 'C'])
@triton.jit
def dynamic_conv_fwd_kernel(
    out_ptr,  # [Q, P, C]
    x_ptr,  # [Q, P, C]
    filter_ptr,  # [Q, C, C]
    scale_ptr,  # [C]: weight of the LayerNorm
    shift_ptr,  # [C]: bias of the LayerNorm
    P: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_I: tl.constexpr,
) -> None:
    q = tl.program_id(0)
    y, _ = _normalised(x_ptr, filter_ptr, q, P, C, EPS, BLOCK_P, BLOCK_I)
    offs_p = tl.arange(0, BLOCK_P)
    offs_c = tl.arange(0, C)
    scale = tl.load(scale_ptr + offs_c).to(tl.float32)
    shift = tl.load(shift_ptr + offs_c).to(tl.float32)
    out = tl.maximum(y * scale[None, :] + shift[None, :], 0.0)
    tl.store(
        out_ptr + q.to(tl.int64) * (P * C) + offs_p[:, None] * C + offs_c[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=(offs_p < P)[:, None],
    )


@triton.autotune(configs=_configs('BLOCK_I'), key=['P', 'C'])
@triton.jit
def dynamic_conv_bwd_kernel(
    grad_y_ptr,  # [Q, P, C] out: gradient of bins @ filter
    grad_scale_ptr,  # [Q, C] out: every query's part
    grad_shift_ptr,  # [Q, C] out
    grad_ptr,  # [Q, P, C]: gradient of the output
    x_ptr,
    filter_ptr,
    scale_ptr,
    shift_ptr,
    P: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_I: tl.constexpr,
) -> None:
    """Back through ReLU and LayerNorm, from activations computed again."""
    q = tl.program_id(0)
    y, inv = _normalised(x_ptr, filter_ptr, q, P, C, EPS, BLOCK_P, BLOCK_I)
    offs_p = tl.arange(0, BLOCK_P)
    offs_c = tl.arange(0, C)
    m_p = (offs_p < P)[:, None]
    scale = tl.load(scale_ptr + offs_c).to(tl.float32)
    shift = tl.load(shift_ptr + offs_c).to(tl.float32)
    cells = q.to(tl.int64) * (P * C) + offs_p[:, None] * C + offs_c[None, :]
    g = tl.load(grad_ptr + cells, mask=m_p, other=0.0).to(tl.float32)
    g = tl.where(y * scale[None, :] + shift[None, :] > 0, g, 0.0)
    tl.store(grad_scale_ptr + q * C + offs_c, tl.sum(g * y, axis=0))
    tl.store(grad_shift_ptr + q * C + offs_c, tl.sum(g, axis=0))
    g = g * scale[None, :]
    mean = tl.sum(g, axis=1) / C
    along = tl.sum(g * y, axis=1) / C
    grad_y = (g - mean[:, None] - along[:, None] * y) * inv[:, None]
    tl.store(grad_y_ptr + cells, grad_y.to(grad_y_ptr.dtype.element_ty), mask=m_p)


@triton.autotune(configs=_configs('BLOCK_I'), key=['P', 'C'])
@triton.jit
def bins_grad_kernel(
    grad_x_ptr,  # [Q, P, C] out
    grad_y_ptr,  # [Q, P, C]
    filter_ptr,  # [Q, C, C]
    P: tl.constexpr,
    C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr = 32,
) -> None:
    """``grad_y @ filter^T``."""
    q = tl.program_id(0).to(tl.int64)
    offs_p = tl.arange(0, BLOCK_P)
    offs_i = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
    m = ((offs_p < P)[:, None]) & ((offs_i < C)[None, :])
    dtype = filter_ptr.dtype.element_ty
    acc = tl.zeros([BLOCK_P, BLOCK_I], dtype=tl.float32)
    for j0 in range(0, C, BLOCK_J):
        offs_j = j0 + tl.arange(0, BLOCK_J)
        g = tl.load(
            grad_y_ptr + q * (P * C) + offs_p[:, None] * C + offs_j[None, :],
            mask=(offs_p < P)[:, None],
            other=0.0,
        )
        cell = offs_i[None, :] * C + offs_j[:, None]  # transposed: [BLOCK_J, BLOCK_I]
        m_f = (offs_i < C)[None, :]
        f = tl.load(filter_ptr + q * (C * C) + cell, mask=m_f, other=0.0)
        acc += tl.dot(g.to(dtype), f, out_dtype=tl.float32, allow_tf32=False)
    tl.store(
        grad_x_ptr + q * (P * C) + offs_p[:, None] * C + offs_i[None, :],
        acc.to(grad_x_ptr.dtype.element_ty),
        mask=m,
    )


@triton.autotune(configs=_configs('BLOCK_J'), key=['P', 'C'])
@triton.jit
def filter_grad_kernel(
    out_ptr,  # [Q, ROWS, C]
    x_ptr,  # [Q, P, C]
    grad_y_ptr,  # [Q, P, C]
    row0,  # first filter row
    ROWS,
    P: tl.constexpr,
    C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_I: tl.constexpr = 16,
) -> None:
    """``bins[:, rows]^T @ grad_y``: some rows of every filter's gradient."""
    q = tl.program_id(0).to(tl.int64)
    offs_p = tl.arange(0, BLOCK_P)
    offs_i = tl.program_id(2) * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = tl.program_id(1) * BLOCK_J + tl.arange(0, BLOCK_J)
    m_p = offs_p < P
    m_j = (offs_j < C)[None, :]
    base = q * (P * C)
    x = tl.load(
        x_ptr + base + offs_p[None, :] * C + row0 + offs_i[:, None],
        mask=m_p[None, :],
        other=0.0,
    ).to(out_ptr.dtype.element_ty)
    g = tl.load(
        grad_y_ptr + base + offs_p[:, None] * C + offs_j[None, :],
        mask=m_p[:, None] & m_j,
        other=0.0,
    ).to(out_ptr.dtype.element_ty)
    out = tl.dot(x, g, out_dtype=tl.float32, allow_tf32=False)
    tl.store(
        out_ptr + q * (ROWS * C) + offs_i[:, None] * C + offs_j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=m_j,
    )
