# Copyright (c) OpenMMLab. All rights reserved.
"""The fused Triton adapter on the full-width ViT-S CoMer of the SODA-A runs.

``test_adapter_triton.py`` covers the narrow adapter on a C-RADIO ViT. This one has no
``adapter_dim``, 6 heads, 384 channels and depthwise convolutions of 96 channels, none of them a
power of two, on a timm ViT with RoPE.
"""

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mmrotate.models.backbones import TimmViTCoMerFast

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def _backbone(triton_adapter: bool, with_cp: bool = False) -> TimmViTCoMerFast:
    return TimmViTCoMerFast(
        model_name='vit_small_patch16_dinov3',
        checkpoint=None,
        freeze_vit=True,
        conv_inplane=64,
        deform_num_heads=6,
        deform_ratio=0.5,
        cffn_ratio=0.25,
        use_extra_CTI=True,
        extra_num=4,
        cnn_feature_interaction=True,
        add_vit_feature=True,
        drop_path_rate=0.0,
        with_cp=with_cp,
        vit_with_cp=False,
        norm_cfg=dict(type='BN', requires_grad=True),
        out_indices=(0, 1, 2, 3),
        amp_tokens=True,
        dedup_norm=True,
        tov_query='vit',
        triton_adapter=triton_adapter,
    )


def _step(
    model: nn.Module, x: Tensor, dtype: torch.dtype
) -> tuple[list[Tensor], dict[str, Tensor]]:
    with torch.autocast('cuda', dtype, enabled=dtype != torch.float32):
        outs = model(x)
    generator = torch.Generator('cuda').manual_seed(1)
    weights = [torch.randn(o.shape, device='cuda', generator=generator) for o in outs]
    sum((o.float() * w).sum() for o, w in zip(outs, weights, strict=True)).backward()
    grads = {n: p.grad.float() for n, p in model.named_parameters() if p.grad is not None}
    return [o.detach().float() for o in outs], grads


@pytest.mark.parametrize('with_cp', [False, True])
def test_full_width_matches_pytorch(with_cp: bool) -> None:
    torch.manual_seed(0)
    ref = _backbone(False)
    for name, p in ref.named_parameters():
        if name.endswith('gamma'):  # let gradients flow through the frozen ViT
            nn.init.constant_(p, 0.1)
    new = _backbone(True, with_cp)
    new.load_state_dict(ref.state_dict(), strict=True)
    ref, new = ref.cuda().train(), new.cuda().train()
    x = torch.randn(2, 3, 160, 224).cuda()

    exact_outs, exact = _step(ref, x, torch.float32)
    ref.zero_grad()
    amp_outs, amp = _step(ref, x, torch.bfloat16)
    new_outs, grads = _step(new, x, torch.bfloat16)
    assert grads.keys() == exact.keys() and len(grads) > 100

    for a, b, e in zip(new_outs, amp_outs, exact_outs, strict=True):
        assert (a - e).norm() <= 1.3 * (b - e).norm() + 1e-3 * e.norm()
    # bf16 itself moves the gradients: the fused kernels must be as close to fp32 as PyTorch is.
    largest = max(g.norm() for g in exact.values())
    for name, e in exact.items():
        if e.norm() < 1e-4 * largest:  # biases in front of a BatchNorm: 0 up to rounding
            continue
        cos = F.cosine_similarity(grads[name].flatten(), e.flatten(), dim=0)
        cos_amp = F.cosine_similarity(amp[name].flatten(), e.flatten(), dim=0)
        assert 1 - cos <= 1.5 * (1 - cos_amp) + 5e-3, f'{name}: {cos:.5f} vs {cos_amp:.5f}'
