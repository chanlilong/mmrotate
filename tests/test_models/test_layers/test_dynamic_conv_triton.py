# Copyright (c) OpenMMLab. All rights reserved.
"""The Triton dynamic convolution against the PyTorch one."""

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from mmrotate.models.dense_heads.dynamic_detr.decoder import DynamicConv
from mmrotate.models.layers.dynamic_conv_triton import dynamic_conv_triton, function
from mmrotate.models.layers.rroi_align_triton import triton_available

pytestmark = pytest.mark.skipif(not triton_available(), reason='needs CUDA and triton')


# Random numbers are drawn on the CPU: the CUDA generator gives other values on another GPU.
def _layers(channels: int, roi_size: int) -> tuple[DynamicConv, DynamicConv]:
    torch.manual_seed(0)
    ref = DynamicConv(channels, roi_size, backend='torch')
    torch.nn.init.normal_(ref.norm.weight, 1.0, 0.2)
    torch.nn.init.normal_(ref.norm.bias, 0.0, 0.2)
    new = DynamicConv(channels, roi_size, backend='triton')
    new.load_state_dict(ref.state_dict())
    return ref.cuda(), new.cuda()


def _inputs(batch: int, queries: int, channels: int, roi_size: int) -> tuple[Tensor, Tensor]:
    g = torch.Generator().manual_seed(1)
    bins = torch.randn(batch * queries, roi_size**2, channels, generator=g).cuda()
    query = torch.randn(batch, queries, channels, generator=g).cuda()
    return bins.requires_grad_(), query.requires_grad_()


def _run(layer: DynamicConv, bins: Tensor, query: Tensor, use_cp: bool = False) -> list[Tensor]:
    out = checkpoint(layer, bins, query, use_reentrant=False) if use_cp else layer(bins, query)
    weight = torch.linspace(-1, 1, out.numel(), device='cuda').view_as(out)
    loss = (out.float() * weight).sum()
    return [out, *torch.autograd.grad(loss, [bins, query, *layer.parameters()])]


def _assert_close(new: list[Tensor], ref: list[Tensor], tol: float) -> None:
    for a, b in zip(new, ref, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert (a.float() - b.float()).norm() <= tol * b.float().norm()


def _reference(
    bins: Tensor, query: Tensor, weight: Tensor, bias: Tensor, scale: Tensor, shift: Tensor
) -> Tensor:
    """The dynamic convolution before its ReLU."""
    C = bins.size(2)
    filters = F.linear(query, weight, bias).view(-1, C, C)
    return F.layer_norm(torch.bmm(bins, filters), (C,), scale, shift)


@pytest.mark.parametrize('channels', [32, 64, 256])
@pytest.mark.parametrize('roi_size', [1, 5, 7])
@pytest.mark.parametrize('chunk', [0, 3 * 4 * 64 * 64, 2**20])  # 2**20: 4 filters at C = 256
@pytest.mark.parametrize('keep', [True, False])
def test_matches_torch(
    monkeypatch: pytest.MonkeyPatch, channels: int, roi_size: int, chunk: int, keep: bool
) -> None:
    monkeypatch.setattr(function, 'CHUNK_BYTES', chunk)
    layer, _ = _layers(channels, roi_size)
    bins, query = _inputs(2, 19, channels, roi_size)
    inputs = [bins, query.detach().flatten(0, 1).requires_grad_()]
    inputs += [*layer.fc_kernel.parameters(), *layer.norm.parameters()]
    ref = F.relu(_reference(*inputs))
    new = dynamic_conv_triton(*inputs, keep_filters=keep)
    _assert_close([new], [ref], 1e-4)
    # Within rounding of 0, ReLU passes the gradient in one version and not in the other. Such
    # outputs get no gradient here; they are chosen by their float64 value, not by the error.
    with torch.no_grad():
        exact = _reference(*(t.double() for t in inputs))
    generator = torch.Generator().manual_seed(2)
    grad = torch.randn(ref.shape, generator=generator).cuda() * (exact.abs() > 1e-4)
    assert (grad != 0).float().mean() > 0.99
    _assert_close(
        list(torch.autograd.grad(new, inputs, grad)),
        list(torch.autograd.grad(ref, inputs, grad)),
        1e-4,
    )


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_autocast(dtype: torch.dtype) -> None:
    ref, new = _layers(256, 7)
    inputs = _inputs(2, 50, 256, 7)
    exact = _run(ref, *inputs)
    with torch.autocast('cuda', dtype):
        low, fused = _run(ref, *inputs), _run(new, *inputs)
    _assert_close(fused, low, 0.05)
    for name, a, b, e in zip(['out', 'bins', 'query', *ref.state_dict()], fused, low, exact,
                             strict=True):  # fmt: skip
        error, limit = (a.float() - e).norm(), (b.float() - e).norm()
        assert error <= 1.2 * limit + 1e-4 * e.norm(), name  # no less precise than autocast


def test_checkpointing_and_determinism() -> None:
    _, new = _layers(64, 7)
    inputs = _inputs(2, 30, 64, 7)
    plain, again = _run(new, *inputs), _run(new, *inputs)
    stored = _run(new, *inputs, use_cp=True)
    assert all(torch.equal(a, b) for a, b in zip(plain, again, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(plain, stored, strict=True))


def test_keeps_the_checkpoint_keys() -> None:
    expected = {f'{m}.{p}' for m in ('fc_kernel', 'norm', 'out') for p in ('weight', 'bias')}
    assert set(DynamicConv(32, 7).state_dict()) == expected


def test_auto_falls_back_to_torch() -> None:
    layer = DynamicConv(48, 3).cuda()  # not a power of two
    bins, query = _inputs(1, 5, 48, 3)
    assert layer(bins, query).shape == query.shape
    cpu = DynamicConv(32, 3)
    assert cpu(torch.rand(5, 9, 32), torch.rand(1, 5, 32)).shape == (1, 5, 32)


def test_rejects_unsupported_input() -> None:
    layer, (bins, query) = DynamicConv(48, 3).cuda(), _inputs(1, 5, 48, 3)
    args = (layer.fc_kernel.weight, layer.fc_kernel.bias, layer.norm.weight, layer.norm.bias)
    with pytest.raises(ValueError):
        dynamic_conv_triton(bins, query[0], *args)
    with pytest.raises(RuntimeError):
        dynamic_conv_triton(bins.cpu(), query[0].cpu(), *args)
    with pytest.raises(ValueError):
        DynamicConv(32, 3, backend='cuda')
