# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch
from torch import nn

from mmrotate.models.backbones import CRADIOv4CoMerFast
from mmrotate.models.backbones.comer_fast.adapter_triton import (
    add_vit_slice,
    fused_add_amp_layernorm,
    token_dwconv3x3_gelu,
    token_split_dw35,
)
from mmrotate.models.backbones.cradiov4.comer_modules import DWConv, MultiDWConv

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_add_vit_slice_fwd_bwd(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    B, n, C = 2, 16, 64
    c0 = torch.randn(B, 21 * n, C, device='cuda', dtype=dtype, requires_grad=True)
    x0 = torch.randn(B, 4 * n, C, device='cuda', dtype=dtype, requires_grad=True)
    c1 = c0.detach().clone().requires_grad_(True)
    x1 = x0.detach().clone().requires_grad_(True)
    go = torch.randn_like(c0)

    ref = torch.cat([c0[:, : 16 * n], c0[:, 16 * n : 20 * n] + x0, c0[:, 20 * n :]], dim=1)
    out = add_vit_slice(c1, x1)
    ref.backward(go)
    out.backward(go)

    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(c1.grad, c0.grad)
    torch.testing.assert_close(x1.grad, x0.grad)


@pytest.mark.parametrize('has_delta', [False, True])
@pytest.mark.parametrize('C', [128, 512, 1152])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_fused_add_amp_layernorm_fwd_bwd(has_delta: bool, C: int, dtype: torch.dtype) -> None:
    torch.manual_seed(1)
    norm_ref = nn.LayerNorm(C, eps=1e-6).cuda()
    nn.init.normal_(norm_ref.weight)
    nn.init.normal_(norm_ref.bias)
    norm_tri = nn.LayerNorm(C, eps=1e-6).cuda()
    norm_tri.load_state_dict(norm_ref.state_dict())

    x0 = torch.randn(2, 64, C, device='cuda', dtype=dtype, requires_grad=True)
    d0 = torch.randn_like(x0, requires_grad=True) if has_delta else None
    x1 = x0.detach().clone().requires_grad_(True)
    d1 = d0.detach().clone().requires_grad_(True) if has_delta else None
    gy = torch.randn_like(x0)
    gr = torch.randn_like(x0)

    res_ref = x0 + d0 if has_delta else x0
    y_ref = norm_ref(res_ref.float()).to(dtype)
    (y_ref * gy + res_ref * gr).sum().backward()

    y_tri, res_tri = fused_add_amp_layernorm(x1, d1, norm_tri)
    (y_tri * gy + res_tri * gr).sum().backward()

    tol = dict(rtol=3e-2, atol=3e-2) if dtype == torch.bfloat16 else dict(rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(y_tri, y_ref, **tol)
    torch.testing.assert_close(res_tri, res_ref, **tol)
    torch.testing.assert_close(x1.grad, x0.grad, **tol)
    if has_delta:
        torch.testing.assert_close(d1.grad, d0.grad, **tol)
    torch.testing.assert_close(norm_tri.weight.grad, norm_ref.weight.grad, **tol)
    torch.testing.assert_close(norm_tri.bias.grad, norm_ref.bias.grad, **tol)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_token_dwconv3x3_gelu_fwd_bwd(dtype: torch.dtype) -> None:
    torch.manual_seed(2)
    B, H, W, C = 2, 8, 12, 128
    N = 21 * (H // 2) * (W // 2)
    dw_ref = DWConv(C).cuda()
    dw_tri = DWConv(C).cuda()
    dw_tri.load_state_dict(dw_ref.state_dict())

    x0 = torch.randn(B, N, C, device='cuda', dtype=dtype, requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)
    go = torch.randn_like(x0)

    with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
        y_ref = nn.functional.gelu(dw_ref(x0, H, W))
        y_tri = token_dwconv3x3_gelu(x1, dw_tri.dwconv, H, W)
    y_ref.backward(go)
    y_tri.backward(go)

    tol = dict(rtol=3e-2, atol=3e-2) if dtype == torch.bfloat16 else dict(rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(y_tri, y_ref, **tol)
    torch.testing.assert_close(x1.grad, x0.grad, **tol)
    dw_tol = dict(rtol=3e-2, atol=1.5e-1) if dtype == torch.bfloat16 else dict(rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dw_tri.dwconv.weight.grad, dw_ref.dwconv.weight.grad, **dw_tol)
    torch.testing.assert_close(dw_tri.dwconv.bias.grad, dw_ref.dwconv.bias.grad, **dw_tol)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_token_split_dw35_fwd_bwd(dtype: torch.dtype) -> None:
    torch.manual_seed(3)
    B, H, W, C = 2, 8, 10, 128
    mdw_ref = MultiDWConv(C).cuda()
    mdw_tri = MultiDWConv(C).cuda()
    mdw_tri.load_state_dict(mdw_ref.state_dict())

    x0 = torch.randn(B, H * W, C, device='cuda', dtype=dtype, requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)
    go = torch.randn_like(x0)

    with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
        x_nchw = x0.transpose(1, 2).reshape(B, C, H, W)
        y_ref = torch.cat(
            [mdw_ref.dwconv1(x_nchw[:, : C // 2]), mdw_ref.dwconv2(x_nchw[:, C // 2 :])], dim=1
        )
        y_ref = y_ref.flatten(2).transpose(1, 2)
        y_tri = token_split_dw35(x1, mdw_tri.dwconv1, mdw_tri.dwconv2, H, W)
    y_ref.backward(go)
    y_tri.backward(go)

    tol = dict(rtol=3e-2, atol=3e-2) if dtype == torch.bfloat16 else dict(rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(y_tri, y_ref, **tol)
    torch.testing.assert_close(x1.grad, x0.grad, **tol)
    torch.testing.assert_close(mdw_tri.dwconv1.weight.grad, mdw_ref.dwconv1.weight.grad, **tol)
    torch.testing.assert_close(mdw_tri.dwconv2.weight.grad, mdw_ref.dwconv2.weight.grad, **tol)


@pytest.mark.parametrize('vit_cp_mode', ['none', 'mlp_only'])
def test_cradio_comer_fast_triton_matches_baseline(vit_cp_mode: str) -> None:
    """Full narrow backbone with triton_adapter + triton_vit matches state dict, outputs & grads."""
    common = dict(
        vit_cfg=dict(embed_dim=128, depth=4, num_heads=4, mlp_ratio=2.0, max_img_size=128),
        interaction_indexes=[[0, 0], [1, 1], [2, 2], [3, 3]],
        conv_inplane=16,
        adapter_dim=64,
        deform_num_heads=4,
        deform_ratio=0.5,
        extra_num=1,
        out_indices=(0, 1, 2, 3),
        norm_cfg=dict(type='BN'),
        amp_tokens=True,
        dedup_norm=True,
        tov_query='vit',
        vit_with_cp=False,
        with_cp=False,
    )
    torch.manual_seed(0)
    ref = CRADIOv4CoMerFast(**common).cuda().train()
    tri = (
        CRADIOv4CoMerFast(
            triton_adapter=True,
            triton_vit=True,
            vit_cp_mode=vit_cp_mode,
            msda_deterministic=True,
            **common,
        )
        .cuda()
        .train()
    )
    # Non-zero gamma so gradients flow through the frozen ViT blocks
    for name, p in ref.named_parameters():
        if name.endswith('gamma'):
            nn.init.constant_(p, 0.25)
    # Exact state_dict parity
    tri.load_state_dict(ref.state_dict(), strict=True)

    x = torch.randn(2, 3, 128, 128, device='cuda')
    # Strict fp32 forward equivalence first
    with torch.no_grad():
        for a, b in zip(ref.eval()(x), tri.eval()(x), strict=True):
            torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-3)
    ref.train()
    tri.train()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        outs_ref = ref(x)
        outs_tri = tri(x)
    for a, b in zip(outs_ref, outs_tri, strict=True):
        assert (b - a).abs().mean().item() < 2e-2
        torch.testing.assert_close(b, a, rtol=5e-2, atol=1.5e-1)

    # Use non-uniform weights: sum(BN(x)) is analytically constant (zero upstream grad)!
    weights = [torch.randn_like(o, dtype=torch.float32) for o in outs_ref]
    sum((o.float() * w).sum() for o, w in zip(outs_ref, weights, strict=True)).backward()
    sum((o.float() * w).sum() for o, w in zip(outs_tri, weights, strict=True)).backward()

    missing = [n for n, p in tri.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == []
    # Check cosine similarity of all trainable gradients (skip spm.fc1.bias which
    # feeds directly into BatchNorm2d norm1 and therefore has analytically 0 grad).
    for (n, p_ref), (_, p_tri) in zip(ref.named_parameters(), tri.named_parameters(), strict=True):
        if not p_ref.requires_grad:
            assert p_tri.grad is None
            continue
        if n in ('spm.fc1.bias', 'up.bias') or ('.mrfp.dwconv.dwconv' in n and n.endswith('.bias')):
            continue
        g0 = p_ref.grad.float().flatten()
        g1 = p_tri.grad.float().flatten()
        if g0.norm() > 1e-1:
            cos = nn.functional.cosine_similarity(g0[None], g1[None]).item()
            assert cos > 0.995, f'{n}: grad cosine {cos:.5f} (norm={g0.norm():.4f})'
