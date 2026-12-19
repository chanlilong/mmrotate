# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from mmrotate.models.backbones.comer_fast.msda_triton_v2 import FusedMSDAV2Function
from mmrotate.models.backbones.cradiov4.ms_deform_attn import msda_pytorch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def _ref_msda(
    value: torch.Tensor,
    shapes: torch.Tensor,
    ref: torch.Tensor,
    offsets: torch.Tensor,
    logits: torch.Tensor,
) -> torch.Tensor:
    B, N, H, L, P, _ = offsets.shape
    attn = logits.float().softmax(-1).view(B, N, H, L, P)
    normalizer = torch.stack([shapes[..., 1], shapes[..., 0]], -1).float()
    loc = (
        ref.float()[:, :, None, :, None, :]
        + offsets.float() / normalizer[None, None, None, :, None, :]
    )
    return msda_pytorch(value.float(), shapes, loc, attn).to(value.dtype)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('deterministic', [False, True])
@pytest.mark.parametrize(
    ('N', 'shapes_tuple', 'H', 'C', 'LR'),
    [
        (84, ((8, 8), (4, 4), (2, 2)), 16, 16, 1),  # CTI_toC narrow512
        (16, ((8, 8), (4, 4), (2, 2)), 16, 16, 1),  # InjectorToV narrow512 (sparse)
        (63, ((6, 8), (3, 4), (1, 2)), 6, 32, 3),  # non-square + odd sizes + LR=L
        (16, ((4, 4),), 8, 24, 1),  # L=1, non-power-of-2 C
    ],
)
def test_msda_v2_fwd_bwd_matches_pytorch(
    dtype: torch.dtype,
    deterministic: bool,
    N: int,
    shapes_tuple: tuple[tuple[int, int], ...],
    H: int,
    C: int,
    LR: int,
) -> None:
    torch.manual_seed(0)
    B, L, P = 2, len(shapes_tuple), 4
    I = sum(h * w for h, w in shapes_tuple)  # noqa: E741
    shapes = torch.tensor(shapes_tuple, device='cuda', dtype=torch.long)

    def make_inputs() -> tuple[torch.Tensor, ...]:
        torch.manual_seed(1)
        v = torch.randn(B, I, H, C, device='cuda', dtype=dtype, requires_grad=True)
        r = torch.rand(B, N, LR, 2, device='cuda', dtype=torch.float32, requires_grad=True)
        # Include out-of-bounds offsets to exercise clamping & masks
        o = (torch.randn(B, N, H, L, P, 2, device='cuda') * 4.0).to(dtype).requires_grad_(True)
        lg = torch.randn(B, N, H, L * P, device='cuda', dtype=dtype, requires_grad=True)
        return v, r, o, lg

    v_ref, r_ref, o_ref, lg_ref = make_inputs()
    v_v2, r_v2, o_v2, lg_v2 = make_inputs()
    go = torch.randn(B, N, H, C, device='cuda', dtype=dtype)

    out_ref = _ref_msda(v_ref, shapes, r_ref, o_ref, lg_ref)
    out_v2 = FusedMSDAV2Function.apply(v_v2, shapes, r_v2, o_v2, lg_v2, shapes_tuple, deterministic)

    out_ref.backward(go)
    out_v2.backward(go)

    tol = dict(rtol=2e-2, atol=2e-2) if dtype == torch.bfloat16 else dict(rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(out_v2, out_ref, **tol)
    torch.testing.assert_close(v_v2.grad, v_ref.grad, **tol)
    torch.testing.assert_close(o_v2.grad, o_ref.grad, **tol)
    torch.testing.assert_close(lg_v2.grad, lg_ref.grad, **tol)
    torch.testing.assert_close(r_v2.grad, r_ref.grad, rtol=3e-2, atol=3e-2)
