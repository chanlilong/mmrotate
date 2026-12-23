# Copyright (c) OpenMMLab. All rights reserved.
"""A stage of frozen ViT blocks as one chain of fused kernels.

``vit_triton.py`` fuses the first residual add of a block with its ``norm2``.
Here the blocks of a stage run as one chain, which removes the rest of the
memory-bound work around the matmuls and the attention:

* the last residual add of a block is fused with ``norm1`` of the next block;
* LayerScale (``gamma_1`` / ``gamma_2`` of timm's ``EvaBlock``) is applied inside
  the same kernel;
* the rotary embedding of the queries and keys is one kernel over the packed
  ``(B, N, 3, H, D)`` projection, instead of a split, four products, two
  concatenations and a cast for each of them;
* the attention backward writes the gradient of the packed projection in one
  pass, instead of a stack followed by a transposed copy.

The computation is that of the original blocks: LayerNorm statistics in fp32,
and with LayerScale the residual stream stays in fp32, as it does under
autocast in timm. Parameters, state-dict keys and block objects are untouched.
Works for the C-RADIO ``Block`` and timm's ``EvaBlock`` with frozen norms.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor, nn
from torch.autograd.function import Function, FunctionCtx, once_differentiable

from .modules import autocast_dtype

_HALF = (torch.bfloat16, torch.float16)


# ---------------------------------------------------------------------------
# Residual add (+ LayerScale) + LayerNorm, for frozen norm parameters
# ---------------------------------------------------------------------------


@triton.jit
def _scale_add_norm_fwd_kernel(
    y_ptr,
    res_ptr,
    mean_ptr,
    rstd_ptr,
    x_ptr,
    delta_ptr,
    gamma_ptr,
    w_ptr,
    b_ptr,
    eps,
    C: tl.constexpr,
    HAS_DELTA: tl.constexpr,
    HAS_GAMMA: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    m = offs < C
    x = tl.load(x_ptr + row * C + offs, mask=m, other=0.0).to(tl.float32)
    if HAS_DELTA:
        d = tl.load(delta_ptr + row * C + offs, mask=m, other=0.0).to(tl.float32)
        if HAS_GAMMA:
            d = d * tl.load(gamma_ptr + offs, mask=m, other=0.0)
        x = x + d
        tl.store(res_ptr + row * C + offs, x.to(res_ptr.dtype.element_ty), mask=m)
    mean = tl.sum(x, axis=0) / C
    xc = tl.where(m, x - mean, 0.0)
    rstd = tl.math.rsqrt(tl.sum(xc * xc, axis=0) / C + eps)
    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + offs, mask=m, other=0.0)
    b = tl.load(b_ptr + offs, mask=m, other=0.0)
    tl.store(y_ptr + row * C + offs, (xc * rstd * w + b).to(y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _scale_add_norm_bwd_kernel(
    dx_ptr,
    ddelta_ptr,
    dy_ptr,
    dres_ptr,
    res_ptr,
    mean_ptr,
    rstd_ptr,
    gamma_ptr,
    w_ptr,
    C: tl.constexpr,
    HAS_DRES: tl.constexpr,
    HAS_GAMMA: tl.constexpr,
    WRITE_DD: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    m = offs < C
    dy = tl.load(dy_ptr + row * C + offs, mask=m, other=0.0).to(tl.float32)
    x = tl.load(res_ptr + row * C + offs, mask=m, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    xhat = tl.where(m, (x - tl.load(mean_ptr + row)) * rstd, 0.0)
    wdy = dy * tl.load(w_ptr + offs, mask=m, other=0.0)
    c1 = tl.sum(xhat * wdy, axis=0) / C
    c2 = tl.sum(wdy, axis=0) / C
    dx = (wdy - xhat * c1 - c2) * rstd
    if HAS_DRES:
        dx += tl.load(dres_ptr + row * C + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(dx_ptr + row * C + offs, dx.to(dx_ptr.dtype.element_ty), mask=m)
    if WRITE_DD:
        dd = dx
        if HAS_GAMMA:
            dd = dx * tl.load(gamma_ptr + offs, mask=m, other=0.0)
        tl.store(ddelta_ptr + row * C + offs, dd.to(ddelta_ptr.dtype.element_ty), mask=m)


def _block_c(C: int) -> dict[str, int]:
    block = triton.next_power_of_2(C)
    return dict(C=C, BLOCK_C=block, num_warps=2 if block <= 512 else 4 if block <= 1024 else 8)


class _ScaleAddNorm(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: Tensor,
        delta: Tensor | None,
        gamma: Tensor | None,
        weight: Tensor,
        bias: Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        ctx.set_materialize_grads(False)
        C = x.shape[-1]
        M = x.numel() // C
        x = x.contiguous()
        res = x
        if delta is not None:
            delta = delta.contiguous()
            res = torch.empty_like(x, dtype=torch.float32 if gamma is not None else x.dtype)
        y = torch.empty_like(x, dtype=out_dtype)
        mean = torch.empty(M, dtype=torch.float32, device=x.device)
        rstd = torch.empty_like(mean)
        _scale_add_norm_fwd_kernel[(M,)](
            y, res, mean, rstd, x,
            x if delta is None else delta, weight if gamma is None else gamma, weight, bias, eps,
            HAS_DELTA=delta is not None, HAS_GAMMA=gamma is not None, **_block_c(C),
        )  # fmt: skip
        ctx.save_for_backward(res, mean, rstd, weight, gamma)
        ctx.x_dtype = x.dtype
        ctx.delta_dtype = None if delta is None else delta.dtype
        return y, res.view_as(res) if delta is None else res

    @staticmethod
    @once_differentiable
    def backward(
        ctx: FunctionCtx, grad_y: Tensor | None, grad_res: Tensor | None
    ) -> tuple[Tensor | None, ...]:
        res, mean, rstd, weight, gamma = ctx.saved_tensors
        has_delta = ctx.delta_dtype is not None
        if grad_y is None:
            dx = grad_res
            dd = grad_res if gamma is None or grad_res is None else grad_res * gamma
        else:
            C = res.shape[-1]
            grad_y = grad_y.contiguous()
            has_dres = grad_res is not None
            dx = torch.empty_like(res)
            dd = dx
            write_dd = has_delta and (gamma is not None or ctx.delta_dtype != res.dtype)
            if write_dd:
                dd = torch.empty_like(res, dtype=ctx.delta_dtype)
            _scale_add_norm_bwd_kernel[(mean.numel(),)](
                dx, dd, grad_y, grad_res.contiguous() if has_dres else grad_y, res, mean, rstd,
                weight if gamma is None else gamma, weight,
                HAS_DRES=has_dres, HAS_GAMMA=gamma is not None, WRITE_DD=write_dd, **_block_c(C),
            )  # fmt: skip
        if dx is not None and dx.dtype != ctx.x_dtype:
            dx = dx.to(ctx.x_dtype)
        if not has_delta:
            dd = None
        elif dd is not None and dd.dtype != ctx.delta_dtype:
            dd = dd.to(ctx.delta_dtype)
        return dx, dd, None, None, None, None, None


def scale_add_norm(
    x: Tensor, delta: Tensor | None, gamma: Tensor | None, norm: nn.LayerNorm, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    """``res = x + gamma * delta`` and ``y = norm(res)`` in one pass over the tokens.

    Args:
        x: Residual stream ``(..., C)``.
        delta: Output of the attention or MLP; ``None`` normalises ``x`` itself.
        gamma: LayerScale ``(C,)`` in fp32, or ``None``. With it ``res`` is fp32,
            otherwise it keeps the dtype of ``x``.
        norm: LayerNorm with frozen fp32 weight and bias.
        dtype: Dtype of ``y``.

    Returns:
        ``(y, res)``.
    """
    return _ScaleAddNorm.apply(x, delta, gamma, norm.weight, norm.bias, norm.eps, dtype)


# ---------------------------------------------------------------------------
# Attention on the packed projection, with optional rotary embedding
# ---------------------------------------------------------------------------


@triton.jit
def _rope_fwd_kernel(
    qk_ptr,  # [B, N, 2, H, D]
    qkv_ptr,  # [B, N, 3, H, D]
    rope_ptr,  # [N - PREFIX, 2 * D] fp32: sin, cos
    N,
    PREFIX,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    n = tl.program_id(0)
    row = tl.program_id(1) * N + n
    HD: tl.constexpr = H * D
    h = tl.arange(0, BLOCK_H)[None, :, None] * D
    d = tl.arange(0, BLOCK_D)[None, None, :]
    part = tl.arange(0, 2)[:, None, None] * HD
    m = (tl.arange(0, BLOCK_H)[None, :, None] < H) & (d < D // 2)
    lo = part + h + d
    hi = lo + D // 2
    a = tl.load(qkv_ptr + row * 3 * HD + lo, mask=m, other=0.0).to(tl.float32)
    b = tl.load(qkv_ptr + row * 3 * HD + hi, mask=m, other=0.0).to(tl.float32)
    if n >= PREFIX:
        r = rope_ptr + (n - PREFIX) * 2 * D + d
        md = d < D // 2
        sa = tl.load(r, mask=md, other=0.0)
        sb = tl.load(r + D // 2, mask=md, other=0.0)
        ca = tl.load(r + D, mask=md, other=0.0)
        cb = tl.load(r + D + D // 2, mask=md, other=0.0)
        a, b = a * ca - b * sa, b * cb + a * sb
    dt = qk_ptr.dtype.element_ty
    tl.store(qk_ptr + row * 2 * HD + lo, a.to(dt), mask=m)
    tl.store(qk_ptr + row * 2 * HD + hi, b.to(dt), mask=m)


@triton.jit
def _rope_bwd_kernel(
    dqkv_ptr,  # [B, N, 3, H, D]
    dq_ptr,  # [B, N, H, D]
    dk_ptr,
    dv_ptr,
    rope_ptr,
    N,
    PREFIX,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    n = tl.program_id(0)
    row = tl.program_id(1) * N + n
    HD: tl.constexpr = H * D
    hh = tl.arange(0, BLOCK_H)[:, None]
    d = tl.arange(0, BLOCK_D)[None, :]
    m = (hh < H) & (d < D // 2)
    lo = hh * D + d
    hi = lo + D // 2
    dt = dqkv_ptr.dtype.element_ty
    if n >= PREFIX:
        r = rope_ptr + (n - PREFIX) * 2 * D + d
        md = d < D // 2
        sa = tl.load(r, mask=md, other=0.0)
        sb = tl.load(r + D // 2, mask=md, other=0.0)
        ca = tl.load(r + D, mask=md, other=0.0)
        cb = tl.load(r + D + D // 2, mask=md, other=0.0)
    else:
        sa = tl.zeros([1, BLOCK_D], dtype=tl.float32)
        sb = tl.zeros([1, BLOCK_D], dtype=tl.float32)
        ca = tl.full([1, BLOCK_D], 1.0, dtype=tl.float32)
        cb = tl.full([1, BLOCK_D], 1.0, dtype=tl.float32)
    out = dqkv_ptr + row * 3 * HD
    qa = tl.load(dq_ptr + row * HD + lo, mask=m, other=0.0).to(tl.float32)
    qb = tl.load(dq_ptr + row * HD + hi, mask=m, other=0.0).to(tl.float32)
    tl.store(out + lo, (qa * ca + qb * sb).to(dt), mask=m)
    tl.store(out + hi, (qb * cb - qa * sa).to(dt), mask=m)
    ka = tl.load(dk_ptr + row * HD + lo, mask=m, other=0.0).to(tl.float32)
    kb = tl.load(dk_ptr + row * HD + hi, mask=m, other=0.0).to(tl.float32)
    tl.store(out + HD + lo, (ka * ca + kb * sb).to(dt), mask=m)
    tl.store(out + HD + hi, (kb * cb - ka * sa).to(dt), mask=m)
    tl.store(out + 2 * HD + lo, tl.load(dv_ptr + row * HD + lo, mask=m, other=0.0), mask=m)
    tl.store(out + 2 * HD + hi, tl.load(dv_ptr + row * HD + hi, mask=m, other=0.0), mask=m)


def _rope_blocks(H: int, D: int) -> dict[str, int]:
    return dict(H=H, D=D, BLOCK_H=triton.next_power_of_2(H), BLOCK_D=triton.next_power_of_2(D // 2))


class _PackedAttention(Function):
    """``qkv (B, N, 3 * H * D) -> (B, N, H * D)`` with PyTorch's FlashAttention op."""

    @staticmethod
    def forward(ctx: FunctionCtx, qkv: Tensor, H: int, rope: Tensor | None, prefix: int) -> Tensor:
        B, N, C3 = qkv.shape
        D = C3 // 3 // H
        qkv = qkv.contiguous()
        packed = qkv.view(B, N, 3, H, D)
        if rope is None:
            qk = packed
        else:
            qk = qkv.new_empty(B, N, 2, H, D)
            _rope_fwd_kernel[(N, B)](qk, qkv, rope, N, prefix, **_rope_blocks(H, D), num_warps=4)
        q, k = qk[:, :, 0].transpose(1, 2), qk[:, :, 1].transpose(1, 2)
        v = packed[:, :, 2].transpose(1, 2)
        out = torch._scaled_dot_product_flash_attention(q, k, v)
        ctx.save_for_backward(q, k, v, *out[:4], *out[6:8], rope)
        ctx.sizes = out[4:6]
        ctx.prefix = prefix
        return out[0].transpose(1, 2).reshape(B, N, H * D)

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        q, k, v, out, lse, cum_q, cum_k, seed, offset, rope = ctx.saved_tensors
        B, H, N, D = q.shape
        grad = grad.reshape(B, N, H, D).transpose(1, 2)
        grads = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            grad, q, k, v, out, lse, cum_q, cum_k, *ctx.sizes, 0.0, False, seed, offset
        )
        dq, dk, dv = (g.transpose(1, 2) for g in grads)  # (B, N, H, D)
        if rope is None:
            return torch.stack((dq, dk, dv), dim=2).view(B, N, 3 * H * D), None, None, None
        dqkv = torch.empty((B, N, 3 * H * D), dtype=dq.dtype, device=dq.device)
        _rope_bwd_kernel[(N, B)](
            dqkv, dq.contiguous(), dk.contiguous(), dv.contiguous(), rope, N, ctx.prefix,
            **_rope_blocks(H, D), num_warps=4,
        )  # fmt: skip
        return dqkv, None, None, None


def has_flash_attention(device: torch.device) -> bool:
    """PyTorch's FlashAttention op needs Ampere (sm_80) or newer; Turing is sm_75."""
    return torch.cuda.get_device_capability(device)[0] >= 8


def _plain_attention(qkv: Tensor, heads: int, rope: Tensor | None, prefix: int) -> Tensor:
    """:func:`packed_attention` with whichever attention PyTorch picks for the device."""
    B, N, C3 = qkv.shape
    q, k, v = qkv.reshape(B, N, 3, heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
    if rope is not None:
        sin, cos = rope.chunk(2, -1)

        def rotate(t: Tensor) -> Tensor:
            x = t[:, :, prefix:]
            a, b = x.chunk(2, -1)
            x = x * cos + torch.cat([-b, a], dim=-1) * sin
            return torch.cat([t[:, :, :prefix], x.type_as(t)], dim=2)

        q, k = rotate(q), rotate(k)
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C3 // 3)


def packed_attention(
    qkv: Tensor, heads: int, rope: Tensor | None = None, prefix: int = 0
) -> Tensor:
    """Self-attention from the packed projection ``(B, N, 3 * heads * D)`` in bf16 / fp16.

    ``rope`` is timm's ``(N - prefix, 2 * D)`` table (sines, then cosines) in the
    ``rotate_half`` layout. The first ``prefix`` tokens are not rotated.
    """
    if not has_flash_attention(qkv.device):
        return _plain_attention(qkv, heads, rope, prefix)
    if rope is not None:
        rope = rope.float().contiguous()
    return _PackedAttention.apply(qkv, heads, rope, prefix)


# ---------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------


def _is_eva(block: nn.Module) -> bool:
    return hasattr(block, 'gamma_1')


def supports_chain(block: nn.Module) -> bool:
    """Whether the chain computes exactly what ``block`` does."""
    from ..cradiov4.radio_vit import Attention, Block

    if isinstance(block, Block):
        return type(block.attn) is Attention
    if not _is_eva(block):
        return False
    attn = block.attn
    identity = (attn.q_norm, attn.k_norm, attn.norm)
    return (
        type(attn).__name__ == 'EvaAttention'
        and getattr(attn, 'qkv', None) is not None
        and attn.q_bias is None
        and getattr(attn, 'gate', None) is None
        and all(isinstance(m, nn.Identity) for m in identity)
        and getattr(attn, 'rotate_half', False)
        and attn.attn_drop.p == 0
        and attn.proj_drop.p == 0
    )


def _attention(block: nn.Module, h: Tensor, rope: Tensor | None) -> Tensor:
    attn = block.attn
    prefix = getattr(attn, 'num_prefix_tokens', 0)
    return attn.proj(packed_attention(attn.qkv(h), attn.num_heads, rope, prefix))


def _norms_frozen(block: nn.Module) -> bool:
    params = [*block.norm1.parameters(), *block.norm2.parameters()]
    gammas = (getattr(block, 'gamma_1', None), getattr(block, 'gamma_2', None))
    params += [g for g in gammas if g is not None]
    return not any(p.requires_grad for p in params)


def run_chain(blocks: list[nn.Module], x: Tensor, rope: Tensor | None = None) -> Tensor:
    """``x`` through ``blocks``, every residual add fused with the LayerNorm after it."""
    dtype = autocast_dtype(x) or x.dtype
    eva = _is_eva(blocks[0])
    names = ('drop_path1', 'drop_path2') if eva else ('drop_path', 'drop_path')
    h, x = scale_add_norm(x, None, None, blocks[0].norm1, dtype)
    for i, block in enumerate(blocks):
        g1, g2 = getattr(block, 'gamma_1', None), getattr(block, 'gamma_2', None)
        delta = getattr(block, names[0])(_attention(block, h, rope))
        h, x = scale_add_norm(x, delta, g1, block.norm2, dtype)
        delta = getattr(block, names[1])(block.mlp(h))
        if i + 1 < len(blocks):
            h, x = scale_add_norm(x, delta, g2, blocks[i + 1].norm1, dtype)
        else:
            x = x + (delta if g2 is None else g2 * delta)
    return x


def enable_vit_chain(vit: nn.Module) -> int:
    """Run the blocks of ``vit`` as chains, in place; returns the number of blocks.

    The class of ``vit`` is swapped for a subclass with another ``run_blocks``,
    so parameters, state-dict keys and ``isinstance`` checks stay the same. CPU
    tensors, fp32 tokens, checkpointing and trainable norms use the original
    ``run_blocks``. Turing cards, which PyTorch's FlashAttention does not support,
    keep the fused norms and use PyTorch's default attention.
    """
    blocks = list(vit.blocks)
    if not blocks or not all(supports_chain(b) for b in blocks):
        kinds = sorted({type(b).__name__ for b in blocks})
        raise ValueError(f'triton_vit_chain does not support the ViT blocks {kinds}')

    class _ChainViT(type(vit)):
        def run_blocks(self, x: Tensor, start: int, end: int) -> Tensor:
            stage = list(self.blocks[start : end + 1])
            dtype = autocast_dtype(x) or x.dtype
            rope = getattr(self, '_rope', None)
            usable = (
                stage
                and x.is_cuda
                and dtype in _HALF
                and not (self.with_cp and x.requires_grad)
                and (rope is None or rope.dim() == 2)
                and all(_norms_frozen(b) for b in stage)
            )
            if not usable:
                return super().run_blocks(x, start, end)
            return run_chain(stage, x, rope)

    _ChainViT.__name__ = type(vit).__name__
    vit.__class__ = _ChainViT
    return len(blocks)
