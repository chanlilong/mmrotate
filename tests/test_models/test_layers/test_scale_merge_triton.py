# Copyright (c) OpenMMLab. All rights reserved.
"""The fused dynamic encoder layer against the step-by-step one."""

import statistics

import pytest
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from mmrotate.models.dense_heads.dynamic_detr.encoder import DynamicEncoderLayer
from mmrotate.models.layers.rroi_align_triton import triton_available
from mmrotate.models.layers.scale_merge_triton import merge_scales

pytestmark = pytest.mark.skipif(not triton_available(), reason='needs CUDA and triton')
NAMES = ('centre', 'finer', 'coarser')


def _layer(channels: int, seed: int = 0) -> DynamicEncoderLayer:
    torch.manual_seed(seed)
    layer = DynamicEncoderLayer(channels).cuda()
    for norm in layer.norms.values():
        torch.nn.init.normal_(norm.weight, 1.0, 0.3)
        torch.nn.init.normal_(norm.bias, 0.0, 0.3)
    return layer


def _inputs(num: int, channels: int, size: tuple[int, int], seed: int = 1) -> list[Tensor]:
    g = torch.Generator('cuda').manual_seed(seed)
    shift = torch.randn(1, channels, 1, 1, device='cuda', generator=g)
    maps = [torch.randn(2, channels, *size, device='cuda', generator=g) + shift for _ in range(num)]
    offset = torch.randn(2, 18, *size, device='cuda', generator=g)
    mask = torch.rand(2, 9, *size, device='cuda', generator=g)
    return [t.requires_grad_() for t in (offset, mask, *maps)]


def _run(
    layer: DynamicEncoderLayer, fused: bool, inputs: list[Tensor], use_cp: bool = False
) -> dict[str, Tensor]:
    offset, mask, *maps = inputs
    run = layer._fused if fused else layer._reference

    def forward(*maps: Tensor) -> Tensor:
        return run(dict(zip(NAMES, maps)), offset, mask)  # noqa: B905

    out = checkpoint(forward, *maps, use_reentrant=False) if use_cp else forward(*maps)
    params = {n: p for n, p in layer.named_parameters() if not n.startswith('offset')}
    weight = torch.linspace(-1, 1, out.numel(), device='cuda').view_as(out)
    leaves = [*inputs, *params.values()]
    grads = torch.autograd.grad((out * weight).sum(), leaves, allow_unused=True)
    names = ['offset', 'mask', *NAMES[: len(maps)], *params]
    return {'out': out} | {n: g for n, g in zip(names, grads, strict=True) if g is not None}


def _error(a: Tensor, b: Tensor) -> Tensor:
    """Norm of the difference; for maps without the 0.5% of pixels that differ most.

    Where DyReLU's two lines almost meet, rounding decides which one gets the gradient. One such
    pixel changes the gradient of the samples it read, and only that. (It also reaches the
    parameters, whose tolerance is wider for that reason.)
    """
    error = (a - b).square()
    if error.dim() == 4 and error.shape[-2:].numel() > 100:
        error = error.sum(1).flatten().sort()[0]
        error = error[: int(0.995 * len(error))]
    return error.sum().sqrt()


@pytest.mark.parametrize('num', [1, 2, 3])
@pytest.mark.parametrize('channels', [32, 96, 256])
@pytest.mark.parametrize('size', [(1, 5), (13, 10), (40, 33)])
def test_matches_the_reference(num: int, channels: int, size: tuple[int, int]) -> None:
    layer, inputs = _layer(channels), _inputs(num, channels, size)
    ref, new = _run(layer, False, inputs), _run(layer, True, inputs)
    assert ref.keys() == new.keys()
    largest = max(g.norm() for n, g in ref.items() if n != 'out')
    for name in ref:
        error = _error(new[name], ref[name])
        tolerance = 2e-4 if ref[name].dim() == 4 and '.' not in name else 1e-3
        assert error <= tolerance * ref[name].norm() + 1e-6 * largest, name


def test_autocast_is_as_precise() -> None:
    """Typical bf16 error against that of the step-by-step layer on the same input.

    In one draw either can be several times larger, above all for gradients of a few numbers, so
    this takes the median over draws and over the tensors of a module.
    """
    ratios = {}
    for seed in range(20):
        layer, inputs = _layer(256, seed), _inputs(3, 256, (40, 33), seed)
        exact = _run(layer, False, inputs)
        with torch.autocast('cuda', torch.bfloat16):
            low, new = _run(layer, False, inputs), _run(layer, True, inputs)
        for name, ref in exact.items():
            assert low[name].dtype == new[name].dtype, name
            error, limit = ((x[name] - ref).norm() / ref.norm() + 1e-3 for x in (new, low))
            ratios.setdefault(name.split('.')[0], []).append((error / limit).item())
    for name, values in ratios.items():
        assert statistics.median(values) <= 1.5, name


def test_checkpointing_and_determinism() -> None:
    layer, inputs = _layer(64), _inputs(3, 64, (20, 20))
    runs = [_run(layer, True, inputs, use_cp) for use_cp in (False, False, True)]
    for other in runs[1:]:
        assert all(torch.equal(runs[0][name], other[name]) for name in runs[0])


def test_ties_split_the_gradient_as_torch_does() -> None:
    x = torch.randn(1, 4, 3, 3, device='cuda').requires_grad_()
    rows = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], device='cuda')  # max(x, x)

    def coefficients(moments: Tensor) -> Tensor:
        return rows.view(1, 6, 1).expand(1, 6, 4) + 0 * moments.sum()

    out = merge_scales([x], coefficients)
    assert torch.equal(out, x)
    assert torch.allclose(torch.autograd.grad(out.sum(), x)[0], torch.ones_like(x))


def test_rejects_unsupported_input() -> None:
    x = torch.rand(1, 4, 3, 3, device='cuda')
    with pytest.raises(ValueError):
        merge_scales([x] * 4, lambda m: m)
    with pytest.raises(ValueError):
        merge_scales([x], lambda m: m)
    with pytest.raises(RuntimeError):
        merge_scales([x.cpu()], lambda m: m)
