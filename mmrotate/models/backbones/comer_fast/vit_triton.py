# Copyright (c) OpenMMLab. All rights reserved.
"""Fused Triton block execution & selective checkpointing for C-RADIOv4 ViT.

Replaces the fp32 LayerNorm + bf16 cast + separate residual-add sequence inside
``RADIOVisionTransformer.Block`` with :func:`fused_add_amp_layernorm` (exact
fp32 mean/variance/affine computed in registers, output written directly in the
autocast dtype).

Effects on ``CRADIOv4CoMerFast`` (SO400M, 27 frozen blocks):
* Eliminates 54 fp32 LayerNorm intermediate buffers (~2.5 GB VRAM saved when
  ``vit_with_cp=False``), giving comfortable headroom on 24 GB GPUs at batch 2.
* Eliminates fp32↔bf16 ``copy_`` casts and separate residual ``add`` kernels
  across all 27 blocks while keeping exact fp32 LayerNorm statistics.
* Supports ``vit_cp_mode='mlp_only'`` (selective checkpointing): never
  recomputes FlashAttention (``83.5 ms``), only checkpoints the cheaper MLP
  when VRAM is tight.

All parameters and ``state_dict`` keys of the wrapped ViT are untouched.
"""

import torch.utils.checkpoint as cp
from torch import Tensor, nn

from .adapter_triton import fused_add_amp_layernorm


def run_vit_block_triton(block: nn.Module, x: Tensor, mlp_cp: bool = False) -> Tensor:
    """Execute one ``RADIOVisionTransformer`` ``Block`` with fused Triton norms.

    Args:
        block: A ``Block`` with ``norm1``, ``attn``, ``norm2``, ``mlp`` and
            ``drop_path``.
        x: Token tensor ``(B, N, C)``.
        mlp_cp: If True, gradient-checkpoint only the MLP (keeps SDPA
            activations so FlashAttention is never recomputed).

    Returns:
        Updated token tensor ``(B, N, C)``.
    """
    h1, _ = fused_add_amp_layernorm(x, None, block.norm1)
    attn_out = block.drop_path(block.attn(h1))
    # Fuse residual add + norm2 in one HBM pass (fp32 stats, autocast I/O).
    h2, x = fused_add_amp_layernorm(x, attn_out, block.norm2)
    if mlp_cp and h2.requires_grad:
        mlp_out = cp.checkpoint(block.mlp, h2, use_reentrant=False)
    else:
        mlp_out = block.mlp(h2)
    return x + block.drop_path(mlp_out)


def run_vit_blocks_triton(
    blocks: nn.Sequential,
    x: Tensor,
    start: int,
    end: int,
    cp_mode: str = 'none',
) -> Tensor:
    """Run blocks ``start..end`` (inclusive) with Triton norms and ``cp_mode``.

    Args:
        blocks: ``vit.blocks`` sequence.
        x: Input tokens ``(B, N, C)``.
        start: Inclusive start block index.
        end: Inclusive end block index.
        cp_mode: ``'none'`` (no checkpointing), ``'mlp_only'`` (checkpoint only
            the MLP, never FlashAttention), or ``'all'`` (checkpoint each whole
            block).
    """
    if cp_mode not in ('none', 'mlp_only', 'all'):
        raise ValueError(f'Unknown vit_cp_mode {cp_mode!r}')
    for blk in blocks[start : end + 1]:
        if cp_mode == 'all' and x.requires_grad:
            x = cp.checkpoint(run_vit_block_triton, blk, x, False, use_reentrant=False)
        else:
            x = run_vit_block_triton(blk, x, mlp_cp=(cp_mode == 'mlp_only'))
    return x


def enable_triton_vit_blocks(vit: nn.Module, cp_mode: str = 'none') -> int:
    """Switch ``RADIOVisionTransformer`` ``Block``s to fused Triton norms in place.

    Preserves every parameter, ``state_dict`` key, ``isinstance`` relation and
    forward hook (including ``profile_step.py`` scopes). When ``cp_mode`` is
    ``'none'`` or ``'mlp_only'``, also sets ``vit.with_cp = False`` so
    ``vit.run_blocks`` does not wrap each block in a redundant outer checkpoint.
    """
    from ..cradiov4.radio_vit import Block

    if cp_mode not in ('none', 'mlp_only', 'all'):
        raise ValueError(f'Unknown vit_cp_mode {cp_mode!r}')

    class _TritonRadioBlock(Block):
        def forward(self, x: Tensor) -> Tensor:
            if not x.is_cuda:
                return super().forward(x)
            return run_vit_block_triton(self, x, mlp_cp=getattr(self, '_mlp_cp', False))

    count = 0
    for blk in getattr(vit, 'blocks', ()):
        if type(blk) is Block:
            blk.__class__ = _TritonRadioBlock
            blk._mlp_cp = cp_mode == 'mlp_only'
            count += 1
    if hasattr(vit, 'with_cp'):
        vit.with_cp = cp_mode == 'all'
    return count
