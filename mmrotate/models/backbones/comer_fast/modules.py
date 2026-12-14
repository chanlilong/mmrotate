# Copyright (c) OpenMMLab. All rights reserved.
"""Cheaper interaction modules for the ViT-CoMer adapter (see ``COMER_FAST.md``)."""

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from torch import Tensor, nn

from ..cradiov4.comer_modules import NormLayer, default_norm_layer, get_reference_points
from ..cradiov4.ms_deform_attn import MSDeformAttn


def autocast_dtype(x: Tensor) -> torch.dtype | None:
    """The autocast dtype for ``x``'s device, or ``None`` when autocast is off."""
    device = x.device.type
    if not torch.is_autocast_enabled(device):
        return None
    return torch.get_autocast_dtype(device)


def to_autocast(x: Tensor) -> Tensor:
    """Cast ``x`` to the autocast dtype (no-op without autocast)."""
    dtype = autocast_dtype(x)
    return x if dtype is None or x.dtype == dtype else x.to(dtype)


class AmpLayerNorm(nn.LayerNorm):
    """LayerNorm that runs in the autocast dtype.

    Autocast runs ``layer_norm`` in fp32 and returns fp32, so every adapter
    LayerNorm costs an fp32 pass over all tokens and turns the token stream
    back into fp32. This one casts its input to the autocast dtype and stays
    there. Same parameters as ``nn.LayerNorm``; identical without autocast.
    """

    def forward(self, x: Tensor) -> Tensor:
        dtype = autocast_dtype(x)
        if dtype is None:
            return super().forward(x)
        with torch.autocast(x.device.type, enabled=False):
            return F.layer_norm(
                x.to(dtype),
                self.normalized_shape,
                self.weight.to(dtype),
                self.bias.to(dtype),
                self.eps,
            )


def use_amp_layer_norms(module: nn.Module) -> int:
    """Turn every ``nn.LayerNorm`` of ``module`` into an :class:`AmpLayerNorm` in place."""
    count = 0
    for m in module.modules():
        if type(m) is nn.LayerNorm:
            m.__class__ = AmpLayerNorm
            count += 1
    return count


class InjectorToV(nn.Module):
    """CNN pyramid -> ViT tokens, with the ViT tokens as queries.

    ``CTI_toV`` runs a multi-scale self-attention with every CNN token as a
    query (21 x the stride-32 grid), adds a ConvFFN, and then pools the
    stride-8 and stride-32 results onto the ViT grid. Here the ViT tokens (4 x
    the stride-32 grid) sample the CNN pyramid directly, as the ViT-Adapter
    injector does: 5.25 x fewer queries and no pooling.

    Called like ``CTI_toV``; ``reference_points`` is ignored, the reference
    points are the centres of the ViT grid.

    ``feat_dim`` is the width of the CNN tokens when it differs from the ViT
    width ``dim`` (the narrow adapter, ``adapter_dim``): the value projection
    then maps ``feat_dim`` to ``feat_dim * deform_ratio``, and the sampling
    offsets, attention weights and output projection work on ``dim``.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        n_points: int = 4,
        n_levels: int = 3,
        deform_ratio: float = 1.0,
        norm_layer: NormLayer = default_norm_layer,
        init_values: float = 0.0,
        with_cp: bool = False,
        msda_backend: str = 'auto',
        feat_dim: int | None = None,
    ) -> None:
        super().__init__()
        feat_dim = dim if feat_dim is None else feat_dim
        self.with_cp = with_cp
        self.query_norm = norm_layer(dim)
        self.feat_norm = norm_layer(feat_dim)
        self.attn = MSDeformAttn(
            d_model=feat_dim,
            n_levels=n_levels,
            n_heads=num_heads,
            n_points=n_points,
            ratio=deform_ratio,
            backend=msda_backend,
        )
        if feat_dim != dim:
            # Queries and output at the ViT width; values at the CNN width.
            attn = self.attn
            attn.sampling_offsets = nn.Linear(dim, attn.sampling_offsets.out_features)
            attn.attention_weights = nn.Linear(dim, attn.attention_weights.out_features)
            attn.output_proj = nn.Linear(attn.output_proj.in_features, dim)
            attn._reset_parameters()
        self.gamma = nn.Parameter(init_values * torch.ones(dim), requires_grad=True)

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
        del reference_points  # those of the CNN tokens
        ref = get_reference_points([(H, W)], query.device)

        def _inner_forward(query: Tensor, feat: Tensor) -> Tensor:
            attn = self.attn(
                self.query_norm(query),
                ref,
                self.feat_norm(feat),
                spatial_shapes,
                level_start_index,
                None,
            )
            return query + self.gamma * attn

        if self.with_cp and feat.requires_grad:
            return cp.checkpoint(_inner_forward, query, feat, use_reentrant=False)
        return _inner_forward(query, feat)
