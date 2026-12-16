# Copyright (c) OpenMMLab. All rights reserved.
"""Deformable convolutions with shared offsets against one torchvision call per map."""

import pytest
import torch
from torch import Tensor
from torchvision.ops import deform_conv2d

from mmrotate.models.layers.deform_conv_triton import shared, shared_deform_conv2d_triton
from mmrotate.models.layers.rroi_align_triton import triton_available

pytestmark = pytest.mark.skipif(not triton_available(), reason='needs CUDA and triton')


def _inputs(num: int, kernel: int, channels: tuple[int, int], spread: float) -> list[Tensor]:
    g = torch.Generator('cuda').manual_seed(0)
    c_in, c_out = channels
    size = (2, c_in, 23, 31)
    offset = torch.randn(2, 2 * kernel**2, 23, 31, device='cuda', generator=g) * spread
    mask = torch.rand(2, kernel**2, 23, 31, device='cuda', generator=g)
    xs = [torch.randn(size, device='cuda', generator=g) for _ in range(num)]
    weights = [
        torch.randn(c_out, c_in, kernel, kernel, device='cuda', generator=g) * 0.1
        for _ in range(num)
    ]
    return [t.requires_grad_() for t in (offset, mask, *xs, *weights)]


def _reference(inputs: list[Tensor]) -> list[Tensor]:
    offset, mask, *rest = inputs
    n = len(rest) // 2
    pad = rest[n].shape[-1] // 2
    return [
        deform_conv2d(x, offset, w, padding=pad, mask=mask)
        for x, w in zip(rest[:n], rest[n:], strict=True)
    ]


def _shared(inputs: list[Tensor]) -> list[Tensor]:
    offset, mask, *rest = inputs
    n = len(rest) // 2
    return shared_deform_conv2d_triton(rest[:n], offset, mask, rest[n:])


@pytest.mark.parametrize('num', [1, 2, 3])
@pytest.mark.parametrize('kernel', [1, 3, 5])
@pytest.mark.parametrize('channels', [(8, 16), (48, 32), (200, 64)])
@pytest.mark.parametrize('spread', [0.0, 1.5, 20.0])  # 20: many samples leave the map
@pytest.mark.parametrize('chunk', [0, 2**20])
def test_matches_torchvision(
    monkeypatch: pytest.MonkeyPatch,
    num: int,
    kernel: int,
    channels: tuple[int, int],
    spread: float,
    chunk: int,
) -> None:
    monkeypatch.setattr(shared, 'CHUNK_BYTES', chunk)
    inputs = _inputs(num, kernel, channels, spread)
    refs, outs = _reference(inputs), _shared(inputs)
    for out, ref in zip(outs, refs, strict=True):
        assert torch.allclose(out, ref, atol=1e-4)
    grads = [torch.randn_like(ref) for ref in refs]
    for a, b in zip(
        torch.autograd.grad(outs, inputs, grads),
        torch.autograd.grad(refs, inputs, grads),
        strict=True,
    ):
        assert (a - b).norm() <= 1e-4 * b.norm().clamp(min=1e-6)


@pytest.mark.parametrize('frozen', ['position', 'x', 'weight'])
def test_partial_gradients(frozen: str) -> None:
    inputs = _inputs(2, 3, (16, 16), 1.5)
    groups = {'position': inputs[:2], 'x': inputs[2:4], 'weight': inputs[4:]}
    for t in groups[frozen]:
        t.requires_grad_(False)
    active = [t for t in inputs if t.requires_grad]
    loss = sum(o.square().sum() for o in _shared(inputs))
    ref = sum(o.square().sum() for o in _reference(inputs))
    for a, b in zip(
        torch.autograd.grad(loss, active), torch.autograd.grad(ref, active), strict=True
    ):
        assert (a - b).norm() <= 1e-4 * b.norm()


def test_autocast_dtype_and_determinism() -> None:
    inputs = _inputs(3, 3, (64, 64), 1.5)
    runs = []
    for _ in range(2):
        with torch.autocast('cuda', torch.bfloat16):
            outs = _shared(inputs)
        assert all(o.dtype == torch.bfloat16 for o in outs)
        grads = torch.autograd.grad(sum(o.float().square().sum() for o in outs), inputs)
        runs.append((*outs, *grads))
    assert all(torch.equal(a, b) for a, b in zip(*runs, strict=True))
    refs = _reference(inputs)
    ref_grads = torch.autograd.grad(sum(o.square().sum() for o in refs), inputs)
    for a, b in zip(runs[0], (*refs, *ref_grads), strict=True):
        assert (a.float() - b).norm() < 0.01 * b.norm()


def test_rejects_unsupported_input() -> None:
    offset, mask, x, weight = _inputs(1, 3, (8, 8), 1.0)
    with pytest.raises(ValueError):
        shared_deform_conv2d_triton([x, x[:, :, 1:]], offset, mask, [weight, weight])
    with pytest.raises(ValueError):
        shared_deform_conv2d_triton([x], offset, mask, [weight, weight])
    with pytest.raises(RuntimeError):
        shared_deform_conv2d_triton([x.cpu()], offset.cpu(), mask.cpu(), [weight.cpu()])
