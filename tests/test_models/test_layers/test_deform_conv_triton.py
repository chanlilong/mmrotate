# Copyright (c) OpenMMLab. All rights reserved.
"""The Triton deformable convolution against torchvision's."""

import pytest
import torch
from torch import Tensor
from torchvision.ops import deform_conv2d

from mmrotate.models.layers.deform_conv_triton import deform_conv2d_triton
from mmrotate.models.layers.rroi_align_triton import triton_available

pytestmark = pytest.mark.skipif(not triton_available(), reason='needs CUDA and triton')


def _inputs(
    kernel: int, channels: tuple[int, int], spread: float, channels_last: bool
) -> list[Tensor]:
    g = torch.Generator('cuda').manual_seed(0)
    c_in, c_out = channels
    x = torch.randn(2, c_in, 23, 31, device='cuda', generator=g)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    offset = torch.randn(2, 2 * kernel**2, 23, 31, device='cuda', generator=g) * spread
    mask = torch.rand(2, kernel**2, 23, 31, device='cuda', generator=g)
    weight = torch.randn(c_out, c_in, kernel, kernel, device='cuda', generator=g) * 0.1
    return [t.requires_grad_() for t in (x, offset, mask, weight)]


@pytest.mark.parametrize('kernel', [1, 3, 5])
@pytest.mark.parametrize('channels', [(8, 16), (48, 32), (200, 64)])
@pytest.mark.parametrize('spread', [0.0, 1.5, 20.0])  # 20: many samples leave the map
@pytest.mark.parametrize('channels_last', [False, True])
def test_matches_torchvision(
    kernel: int, channels: tuple[int, int], spread: float, channels_last: bool
) -> None:
    x, offset, mask, weight = inputs = _inputs(kernel, channels, spread, channels_last)
    ref = deform_conv2d(x, offset, weight, padding=kernel // 2, mask=mask)
    out = deform_conv2d_triton(x, offset, mask, weight)
    assert torch.allclose(out, ref, atol=1e-4)
    grad = torch.randn_like(ref)
    # At integer positions the offset gradient is one-sided; both use the lower cell.
    for a, b in zip(
        torch.autograd.grad(out, inputs, grad), torch.autograd.grad(ref, inputs, grad), strict=True
    ):
        assert (a - b).norm() <= 1e-4 * b.norm().clamp(min=1e-6)


def test_autocast_dtype_and_determinism() -> None:
    inputs = _inputs(3, (64, 64), 1.5, True)
    x, offset, mask, weight = inputs
    runs = []
    for _ in range(2):
        with torch.autocast('cuda', torch.bfloat16):
            out = deform_conv2d_triton(x, offset, mask, weight)
        assert out.dtype == torch.bfloat16
        runs.append((out, *torch.autograd.grad(out.float().square().sum(), inputs)))
    assert all(torch.equal(a, b) for a, b in zip(*runs, strict=True))
    ref = deform_conv2d(x, offset, weight, padding=1, mask=mask)
    assert (runs[0][0].float() - ref).norm() < 0.01 * ref.norm()


def test_rejects_unsupported_input() -> None:
    x, offset, mask, weight = _inputs(3, (8, 8), 1.0, False)
    with pytest.raises(ValueError):
        deform_conv2d_triton(x[:, :4], offset, mask, weight)
    with pytest.raises(RuntimeError):
        deform_conv2d_triton(x.cpu(), offset.cpu(), mask.cpu(), weight.cpu())
