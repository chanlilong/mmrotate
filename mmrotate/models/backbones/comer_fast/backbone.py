# Copyright (c) OpenMMLab. All rights reserved.
"""ViT-CoMer backbones with a cheaper training step (see ``COMER_FAST.md``).

:class:`CoMerFastMixin` adds switches to a ViT-CoMer backbone. Each one removes
one cost of the training step and can be used on its own:

* ``vit_backward='identity'``: the frozen ViT blocks run without autograd and
  pass the gradient straight through (``straight_through.py``). No checkpoint
  recompute and no backward in the ViT. Same parameters and forward.
* ``amp_tokens``: the adapter's LayerNorms and token streams stay in the
  autocast dtype instead of going back to fp32 at every LayerNorm.
* ``dedup_norm``: one LayerNorm per attention input in ``CTI_toC`` and the
  extra CTIs instead of two.
* ``tov_query='vit'``: the CNN -> ViT injection queries with the ViT tokens
  (:class:`InjectorToV`), not with all CNN tokens.
* ``out_channels``: per-level output widths, so the neck does not get
  ``embed_dim`` channels at stride 4.
* ``adapter_dim``: the whole CNN branch (SPM, MRFP, CNN-side interactions,
  outputs) runs at this width instead of the ViT's ``embed_dim``; the ViT
  tokens are projected down where they meet it. Needs ``tov_query='vit'``.

With the default arguments the backbones are identical to their parents (same
parameters, same state-dict keys, same outputs).
"""

import math
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from mmcv.cnn import build_norm_layer
from torch import Tensor, nn

from mmrotate.registry import MODELS

from ..cradiov4.comer_modules import (
    CTI_toC,
    CTIBlock,
    DeformInputs,
    deform_inputs,
    deform_inputs_only_one,
)
from ..cradiov4.vit_comer import CRADIOv4CoMer
from ..timm_dinov3 import TimmViTCoMer
from .modules import InjectorToV, to_autocast, use_amp_layer_norms
from .straight_through import run_blocks_straight_through

try:
    from .adapter_triton import (
        add_vit_slice,
        cached_deform_inputs_only_one,
        enable_triton_adapter,
    )
    from .vit_chain_triton import enable_vit_chain
    from .vit_triton import enable_triton_vit_blocks

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False


class CoMerFastMixin:
    """Speed switches for :class:`CRADIOv4CoMer` and its subclasses.

    Args:
        vit_backward: ``'exact'`` backpropagates through the ViT blocks;
            ``'identity'`` runs them without autograd and passes the gradient
            straight through. Needs a frozen ViT without LoRA. It trains the
            CNN -> ViT injection poorly (``COMER_FAST.md``): keep ``'exact'``.
        vit_exact_last: With ``'identity'``, number of blocks at the end of
            every interaction stage that keep the exact backward.
        amp_tokens: Keep the adapter LayerNorms and token streams in the
            autocast dtype.
        dedup_norm: One LayerNorm per attention input in the CNN-side
            interactions (``CTI_toC`` and the extra CTIs) instead of two.
        tov_query: ``'cnn'`` (ViT-CoMer's ``CTI_toV``) or ``'vit'``
            (:class:`InjectorToV`).
        out_channels: Output width per level (strides 4/8/16/32). ``None``
            keeps the adapter width everywhere.
        adapter_dim: Width of the CNN branch and of the outputs. ``None``
            keeps the ViT's ``embed_dim`` (the parent backbone). Otherwise
            the ViT tokens are projected to ``adapter_dim`` (one linear layer
            for the patch tokens and one after every interaction stage)
            before they are added to the CNN tokens, and the CNN -> ViT
            injection reads ``adapter_dim``-wide values. The frozen ViT keeps
            its width. Needs ``tov_query='vit'`` on the stages with
            ``use_CTI_toV``.
        triton_vit_chain: Run the frozen ViT blocks of a stage as one chain of
            fused kernels (``vit_chain_triton.py``). C-RADIO and DINOv3 ViTs;
            not used while the ViT is gradient-checkpointed.
        **kwargs: Arguments of the parent backbone.
    """

    def __init__(
        self,
        vit_backward: str = 'exact',
        vit_exact_last: int = 0,
        amp_tokens: bool = False,
        dedup_norm: bool = False,
        tov_query: str = 'cnn',
        out_channels: Sequence[int] | None = None,
        adapter_dim: int | None = None,
        triton_adapter: bool = False,
        triton_vit: bool = False,
        triton_vit_chain: bool = False,
        vit_cp_mode: str | None = None,
        msda_deterministic: bool = False,
        **kwargs: object,
    ) -> None:
        if vit_backward not in ('exact', 'identity'):
            raise ValueError(f'Unknown vit_backward {vit_backward!r}')
        if tov_query not in ('cnn', 'vit'):
            raise ValueError(f'Unknown tov_query {tov_query!r}')
        # Read by ``_build_vit``, which the parent calls before it builds the adapter.
        self._requested_adapter_dim = adapter_dim
        super().__init__(**kwargs)
        # The parent built the adapter at ``vit.embed_dim``, which ``_build_vit``
        # set to the adapter width; give the ViT its own width back.
        self.adapter_dim: int = self.embed_dim
        self.embed_dim = self.vit.embed_dim = self._vit_dim
        narrow = self.adapter_dim != self.embed_dim
        if narrow and tov_query != 'vit' and any(b.use_CTI_toV for b in self.interactions):
            raise ValueError("adapter_dim needs tov_query='vit' (or no CTI_toV)")
        self.vit_down: nn.ModuleList | None = None
        if narrow:
            self.vit_down = nn.ModuleList(
                nn.Linear(self.embed_dim, self.adapter_dim)
                for _ in range(len(self.interactions) + 1)
            )
            self.vit_down.apply(self._init_weights)
        if vit_backward == 'identity' and (not self.freeze_vit or kwargs.get('lora_cfg')):
            raise ValueError("vit_backward='identity' needs a frozen ViT without LoRA")
        self.vit_backward = vit_backward
        self.vit_exact_last = vit_exact_last
        self.amp_tokens = amp_tokens
        self.triton_adapter = bool(triton_adapter and _HAS_TRITON)
        self.triton_vit = bool(triton_vit and _HAS_TRITON)
        self.msda_deterministic = msda_deterministic
        norm_cfg = kwargs.get('norm_cfg') or dict(type='SyncBN', requires_grad=True)
        self._build_outputs(out_channels, norm_cfg)

        for block in self.interactions:
            ctis = [getattr(block, 'cti_toc', None), *(block.extra_CTIs or [])]
            ctis = [c for c in ctis if isinstance(c, CTI_toC) and c.cnn_feature_interaction]
            if tov_query == 'vit' and block.use_CTI_toV:
                block.cti_tov = self._injector(block.cti_tov, float(kwargs.get('init_values', 0.0)))
            if dedup_norm:
                for cti in ctis:
                    cti.feat_norm = nn.Identity()
                    cti.cfinter.query_norm = nn.Identity()
        if amp_tokens:
            use_amp_layer_norms(self.interactions)
        if self.triton_adapter:
            enable_triton_adapter(self.interactions, deterministic=msda_deterministic)
        if self.triton_vit:
            cp_mode = vit_cp_mode or ('all' if getattr(self.vit, 'with_cp', False) else 'none')
            swapped = enable_triton_vit_blocks(self.vit, cp_mode=cp_mode)
            if not swapped:
                raise ValueError('triton_vit found no C-RADIO block; use triton_vit_chain')
        elif vit_cp_mode is not None:
            raise ValueError('vit_cp_mode requires triton_vit=True')
        if triton_vit_chain and _HAS_TRITON:
            enable_vit_chain(self.vit)

    def _build_vit(self, vit_cfg: dict | None, with_cp: bool) -> nn.Module:
        vit = super()._build_vit(vit_cfg, with_cp)
        self._vit_dim = vit.embed_dim
        if self._requested_adapter_dim is not None:
            # The parent sizes every adapter module from ``vit.embed_dim``, with
            # its own defaults (heads, ratios, ...). Restored in ``__init__``.
            vit.embed_dim = self._requested_adapter_dim
        return vit

    def _injector(self, old: nn.Module, init_values: float) -> InjectorToV:
        attn = old.attn
        new = InjectorToV(
            dim=self.embed_dim,
            feat_dim=self.adapter_dim,
            num_heads=attn.n_heads,
            n_points=attn.n_points,
            n_levels=attn.n_levels,
            deform_ratio=attn.ratio,
            init_values=init_values,
            with_cp=old.with_cp,
            msda_backend=attn.backend,
        )
        new.apply(self._init_weights)
        new.attn._reset_parameters()
        return new

    def _build_outputs(self, out_channels: Sequence[int] | None, norm_cfg: dict) -> None:
        dim = self.adapter_dim
        self.out_channels = list(out_channels) if out_channels is not None else [dim] * 4
        if len(self.out_channels) != 4:
            raise ValueError(f'out_channels needs 4 entries, got {self.out_channels}')
        # Stride 4 at its final width: no embed_dim-channel map at 4x the resolution.
        c0 = self.out_channels[0]
        self.vit_proj0: nn.Module | None = None
        if self.with_stride4 and c0 != dim:
            self.up = nn.ConvTranspose2d(dim, c0, 2, 2)
            self.spm.fc1 = nn.Conv2d(self.spm.fc1.in_channels, c0, kernel_size=1, bias=True)
            self.norm1 = build_norm_layer(norm_cfg, c0)[1]
            if self.add_vit_feature:
                # 1x1 conv and bilinear upsampling commute, so projecting at
                # stride 16 equals projecting the upsampled map, at 1/16 the cost.
                self.vit_proj0 = nn.Conv2d(dim, c0, kernel_size=1, bias=False)
            for m in (self.up, self.spm.fc1, self.norm1, self.vit_proj0):
                if m is not None:
                    self._init_weights(m)
        self.out_projs = nn.ModuleList([nn.Identity()])
        for c in self.out_channels[1:]:
            proj = nn.Identity()
            if c != dim:
                proj = nn.Sequential(
                    nn.Conv2d(dim, c, kernel_size=1, bias=False),
                    build_norm_layer(norm_cfg, c)[1],
                )
                proj.apply(self._init_weights)
            self.out_projs.append(proj)

    def _run_vit(self, tokens: Tensor, start: int, end: int) -> Tensor:
        if self.vit_backward == 'exact':
            return self.vit.run_blocks(tokens, start, end)
        return run_blocks_straight_through(
            self.vit.run_blocks, tokens, start, end, self.vit_exact_last
        )

    def _cast(self, x: Tensor) -> Tensor:
        return to_autocast(x) if self.amp_tokens else x

    def _narrow_stage(
        self,
        i: int,
        x: Tensor,
        xc: Tensor,
        c: Tensor,
        run_blocks: Callable[[Tensor], Tensor],
        deform_inputs2: DeformInputs,
        H: int,
        W: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """:meth:`CTIBlock.forward` with the ViT tokens ``x`` at the ViT width
        and their projection ``xc`` at the adapter width.

        Returns the new ``x``, its projection and the CNN tokens.
        """
        layer: CTIBlock = self.interactions[i]
        if layer.use_CTI_toV:
            if self.triton_adapter and x.is_cuda:
                ref, shapes, starts, _ = cached_deform_inputs_only_one(H, W, str(x.device))
                c = layer._mrfp(c, H, W)
                c = add_vit_slice(c, xc)
            else:
                ref, shapes, starts = deform_inputs_only_one(x, H * 16, W * 16)
                c = layer._mrfp(c, H, W)
                n1, n2 = H * W * 4, H * W * 5
                c = torch.cat([c[:, :n1], c[:, n1:n2] + xc, c[:, n2:]], dim=1)
            x = layer.cti_tov(
                query=x,
                reference_points=ref,
                feat=c,
                spatial_shapes=shapes,
                level_start_index=starts,
                H=H,
                W=W,
            )
        x = run_blocks(x)
        xc = self._cast(self.vit_down[i + 1](x))
        ref, shapes, starts = deform_inputs2
        ctis = [layer.cti_toc] if layer.use_CTI_toC else []
        ctis += list(layer.extra_CTIs or [])
        for cti in ctis:
            c = cti(
                query=c,
                reference_points=ref,
                feat=xc,
                spatial_shapes=shapes,
                level_start_index=starts,
                H=H,
                W=W,
            )
        return x, xc, c

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        in_h, in_w = x.shape[-2:]
        pad_h, pad_w = (-in_h) % 32, (-in_w) % 32
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        if self.triton_adapter and self.vit_down is not None and x.is_cuda:
            deform_inputs1 = deform_inputs2 = (None, None, None)
        else:
            deform_inputs1, deform_inputs2 = deform_inputs(x)

        c1, c2, c3, c4 = self.spm(x)
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)
        c = self._cast(torch.cat([c2, c3, c4], dim=1))

        tokens, H, W = self.vit.patch_embed(x)
        num_skip = self.vit.num_skip
        prefix = [tokens[:, :num_skip]]
        x = self._cast(tokens[:, num_skip:])
        bs = x.shape[0]
        dim = self.adapter_dim
        # ViT tokens at the adapter width (the narrow adapter only).
        xc = self._cast(self.vit_down[0](x)) if self.vit_down is not None else x

        stages = zip(self.interactions, self.interaction_indexes, strict=True)
        for i, (layer, (start, end)) in enumerate(stages):

            def run_blocks(feat: Tensor, start: int = start, end: int = end) -> Tensor:
                out = self._run_vit(torch.cat([prefix[0], feat], dim=1), start, end)
                prefix[0] = out[:, :num_skip]
                return self._cast(out[:, num_skip:])

            if self.vit_down is None:
                x, c = layer(x, c, run_blocks, deform_inputs1, deform_inputs2, H, W)
                xc = x
            else:
                x, xc, c = self._narrow_stage(i, x, xc, c, run_blocks, deform_inputs2, H, W)

        n2, n3 = c2.size(1), c3.size(1)
        if self.triton_adapter and c.is_cuda:
            # Zero-copy channels_last (NHWC) views instead of transpose().reshape() copies.
            c2 = c[:, :n2].view(bs, H * 2, W * 2, dim).permute(0, 3, 1, 2)
            c3 = c[:, n2 : n2 + n3].view(bs, H, W, dim).permute(0, 3, 1, 2)
            c4 = c[:, n2 + n3 :].view(bs, H // 2, W // 2, dim).permute(0, 3, 1, 2)
        else:
            c2 = c[:, :n2].transpose(1, 2).reshape(bs, dim, H * 2, W * 2)
            c3 = c[:, n2 : n2 + n3].transpose(1, 2).reshape(bs, dim, H, W)
            c4 = c[:, n2 + n3 :].transpose(1, 2).reshape(bs, dim, H // 2, W // 2)
        if self.up is not None and c1 is not None:
            c1 = self.up(c2) + c1

        if self.add_vit_feature:
            if self.triton_adapter and xc.is_cuda:
                x3 = xc.view(bs, H, W, dim).permute(0, 3, 1, 2)
            else:
                x3 = xc.transpose(1, 2).reshape(bs, dim, H, W)
            x2 = F.interpolate(x3, scale_factor=2, mode='bilinear', align_corners=False)
            x4 = F.interpolate(x3, scale_factor=0.5, mode='bilinear', align_corners=False)
            c2, c3, c4 = c2 + x2, c3 + x3, c4 + x4
            if c1 is not None:
                x1 = self.vit_proj0(x3) if self.vit_proj0 is not None else x3
                c1 = c1 + F.interpolate(x1, scale_factor=4, mode='bilinear', align_corners=False)

        norms = (self.norm1, self.norm2, self.norm3, self.norm4)
        feats = (c1, c2, c3, c4)
        outs = []
        for i in self.out_indices:
            out = self.out_projs[i](norms[i](feats[i]))
            if pad_h or pad_w:
                stride = 4 * 2**i
                out = out[..., : math.ceil(in_h / stride), : math.ceil(in_w / stride)]
            outs.append(out)
        return tuple(outs)


@MODELS.register_module()
class TimmViTCoMerFast(CoMerFastMixin, TimmViTCoMer):
    """:class:`TimmViTCoMer` with the :class:`CoMerFastMixin` switches."""


@MODELS.register_module()
class CRADIOv4CoMerFast(CoMerFastMixin, CRADIOv4CoMer):
    """:class:`CRADIOv4CoMer` with the :class:`CoMerFastMixin` switches."""
