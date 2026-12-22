# Copyright (c) OpenMMLab. All rights reserved.
import copy

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mmrotate.models.backbones.comer_fast import vit_chain_triton
from mmrotate.models.backbones.comer_fast.vit_chain_triton import (
    enable_vit_chain,
    packed_attention,
    scale_add_norm,
)
from mmrotate.models.backbones.cradiov4.radio_vit import RADIOVisionTransformer
from mmrotate.models.backbones.timm_dinov3.timm_vit import TimmViT

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def rel(a: Tensor, b: Tensor) -> float:
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


@pytest.mark.parametrize('C', [60, 384, 1152])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('mode', ['plain', 'delta', 'gamma'])
@pytest.mark.parametrize('used', ['both', 'y', 'res'])
def test_scale_add_norm(C: int, dtype: torch.dtype, mode: str, used: str) -> None:
    torch.manual_seed(0)
    norm = nn.LayerNorm(C, eps=1e-6).cuda().requires_grad_(False)
    nn.init.normal_(norm.weight)
    nn.init.normal_(norm.bias)
    x = (torch.randn(2, 33, C, device='cuda') * 3 + 1).to(dtype).requires_grad_()
    delta = torch.randn(2, 33, C, device='cuda').to(dtype).requires_grad_()
    gamma = torch.rand(C, device='cuda') if mode == 'gamma' else None
    inputs = [x] if mode == 'plain' else [x, delta]

    res = x.float()
    if mode != 'plain':
        res = res + (delta.float() if gamma is None else gamma * delta.float())
    ref = (norm(res), res)
    out = scale_add_norm(x, None if mode == 'plain' else delta, gamma, norm, dtype)
    assert out[0].dtype == dtype
    assert out[1].dtype == (torch.float32 if mode == 'gamma' else dtype)

    pick = {'both': (0, 1), 'y': (0,), 'res': (1,)}[used]
    weights = [torch.randn_like(ref[0]) for _ in range(2)]
    grads_ref = torch.autograd.grad(sum((ref[i] * weights[i]).sum() for i in pick), inputs)
    grads = torch.autograd.grad(sum((out[i].float() * weights[i]).sum() for i in pick), inputs)
    tol = 1e-5 if dtype == torch.float32 else 8e-3
    for a, b in zip((*out, *grads), (*ref, *grads_ref), strict=True):
        assert rel(a, b) < tol


@pytest.mark.parametrize(('H', 'D'), [(16, 72), (6, 64), (3, 24)])
@pytest.mark.parametrize('prefix', [None, 0, 5])
@pytest.mark.parametrize('flash', [True, False])
def test_packed_attention(
    monkeypatch: pytest.MonkeyPatch, H: int, D: int, prefix: int | None, flash: bool
) -> None:
    from timm.layers import apply_rot_embed_cat

    if flash and not vit_chain_triton.has_flash_attention(torch.device('cuda')):
        pytest.skip('FlashAttention needs sm_80')
    if not flash:  # the path of a Turing card
        monkeypatch.setattr(vit_chain_triton, 'has_flash_attention', lambda device: False)

    torch.manual_seed(0)
    B, N = 2, 69
    qkv = torch.randn(B, N, 3 * H * D, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    rope = None
    if prefix is not None:
        angle = (torch.rand(N - prefix, D // 2, device='cuda') * 6).repeat(1, 2)
        rope = torch.cat([angle.sin(), angle.cos()], dim=-1)
    grad = torch.randn(B, N, H * D, device='cuda', dtype=torch.bfloat16)

    def reference(packed: Tensor) -> tuple[Tensor, Tensor]:
        q, k, v = packed.reshape(B, N, 3, H, D).permute(2, 0, 3, 1, 4).unbind(0)
        if rope is not None:
            q, k = (
                torch.cat(
                    [t[:, :, :prefix], apply_rot_embed_cat(t[:, :, prefix:], rope, half=True)],
                    dim=2,
                ).type_as(v)
                for t in (q, k)
            )
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, H * D)
        return out, torch.autograd.grad(out, packed, grad.type_as(out))[0]

    exact = reference(qkv.detach().float().requires_grad_())
    plain = reference(qkv)
    out = packed_attention(qkv, H, rope, prefix or 0)
    (g,) = torch.autograd.grad(out, qkv, grad)
    # As close to fp32 as PyTorch's own attention in bf16.
    for a, b, ref in zip((out, g), plain, exact, strict=True):
        assert rel(a, ref) < 1.1 * rel(b, ref) + 1e-5


def _vit(kind: str) -> nn.Module:
    if kind == 'radio':
        vit = RADIOVisionTransformer(
            embed_dim=144, depth=4, num_heads=2, mlp_ratio=2.0, max_img_size=128
        )
        nn.init.normal_(vit.model.patch_generator.pos_embed, std=0.02)
    else:
        vit = TimmViT('vit_small_patch16_dinov3')
        for block in vit.blocks:  # a LayerScale that matters
            nn.init.constant_(block.gamma_1, 0.3)
            nn.init.constant_(block.gamma_2, 0.3)
    return vit.cuda().requires_grad_(False)


@pytest.mark.parametrize('kind', ['radio', 'dinov3'])
def test_chain_matches_blocks(kind: str) -> None:
    torch.manual_seed(0)
    ref = _vit(kind)
    fused = copy.deepcopy(ref)
    assert enable_vit_chain(fused) == len(ref.blocks)
    assert list(fused.state_dict()) == list(ref.state_dict())
    fused.load_state_dict(ref.state_dict(), strict=True)
    ref.load_state_dict(fused.state_dict(), strict=True)

    img = torch.randn(2, 3, 96, 128, device='cuda')
    outs, grads = [], []
    for vit, amp in ((ref, False), (ref, True), (fused, True)):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            tokens = vit.patch_embed(img)[0].detach().requires_grad_()
            out = vit.run_blocks(tokens, 0, 1)
            out = vit.run_blocks(out, 2, 3)
        torch.manual_seed(1)
        w = torch.randn(out.shape, device='cuda')
        grads.append(torch.autograd.grad((out.float() * w).sum(), tokens)[0])
        outs.append(out.float())
    # As close to the fp32 blocks as the original blocks under autocast are.
    assert rel(outs[2], outs[0]) < 1.3 * rel(outs[1], outs[0]) + 1e-4
    assert rel(grads[2], grads[0]) < 1.3 * rel(grads[1], grads[0]) + 1e-4


def test_chain_fallbacks() -> None:
    ref = _vit('dinov3')
    fused = copy.deepcopy(ref)
    enable_vit_chain(fused)
    img = torch.randn(1, 3, 64, 64, device='cuda')
    for vit in (ref, fused):  # fp32: the original blocks
        vit.out = vit.run_blocks(vit.patch_embed(img)[0], 0, 11)
    assert torch.equal(ref.out, fused.out)

    class Other(nn.Module):
        blocks = nn.Sequential(nn.Linear(2, 2))

    with pytest.raises(ValueError, match='does not support'):
        enable_vit_chain(Other())
