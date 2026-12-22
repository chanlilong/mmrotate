# Copyright (c) OpenMMLab. All rights reserved.
import copy
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from mmdet.models.necks import CSPNeXtPAFPN
from torch import Tensor, nn

from mmrotate.models.layers.bn_act_triton import batch_norm_silu
from mmrotate.models.layers.bn_act_triton.conv_module import FusedConvModule, _group
from mmrotate.models.necks import TritonCSPNeXtPAFPN

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def rel(a: Tensor, b: Tensor) -> float:
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-12)).item()


def _bn(C: int, cls: type = nn.BatchNorm2d) -> nn.Module:
    bn = cls(C, momentum=0.03, eps=1e-3).cuda()
    nn.init.normal_(bn.weight, 1.0, 0.3)
    nn.init.normal_(bn.bias, 0.0, 0.3)
    return bn


def _run(bn: nn.Module, x: Tensor, w: Tensor, fused: bool) -> list[Tensor]:
    x = x.clone().requires_grad_()
    if fused:
        y = batch_norm_silu(
            x, bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.momentum, bn.eps, _group(bn)
        )
        assert y.dtype == x.dtype
    else:
        y = nn.functional.silu(bn(x.float()))
    (y.float() * w).sum().backward()
    return [y.detach(), x.grad, bn.weight.grad, bn.bias.grad, bn.running_mean, bn.running_var]


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('shape', [(2, 256, 32, 32), (3, 40, 7, 13), (1, 5, 3, 3)])
@pytest.mark.parametrize('channels_last', [True, False])
def test_matches_pytorch(dtype: torch.dtype, shape: tuple[int, ...], channels_last: bool) -> None:
    torch.manual_seed(0)
    # Means far from 0 for some channels: the statistics must not lose precision.
    shift = torch.linspace(-20, 20, shape[1], device='cuda')[None, :, None, None]
    x = (torch.randn(shape, device='cuda') * 2 + shift).to(dtype)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    w = torch.randn(shape, device='cuda')
    ref = _bn(shape[1])
    fused = copy.deepcopy(ref)
    tol = 2e-5 if dtype == torch.float32 else 8e-3
    for a, b in zip(_run(fused, x, w, True), _run(ref, x, w, False), strict=True):
        assert rel(a, b) < tol


def _sync_worker(rank: int, port: int) -> None:
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    dist.init_process_group('gloo', rank=rank, world_size=2)
    try:
        torch.manual_seed(0)
        ref = _bn(24, nn.SyncBatchNorm)
        fused = copy.deepcopy(ref)
        torch.manual_seed(rank + 1)  # other data, mean and size on each process
        x = torch.randn(2 + rank, 24, 9, 8, device='cuda') * (1 + rank) + 3 * rank
        w = torch.randn_like(x)
        assert _group(fused) is not None
        for a, b in zip(_run(fused, x, w, True), _run(ref, x, w, False), strict=True):
            assert rel(a, b) < 2e-5
    finally:
        dist.destroy_process_group()


def test_sync_bn_two_processes() -> None:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    mp.spawn(_sync_worker, args=(port,), nprocs=2)


@pytest.mark.parametrize('train', [True, False])
def test_neck_matches_mmdet(monkeypatch: pytest.MonkeyPatch, train: bool) -> None:
    # TF32 convolutions round differently in the two memory layouts.
    monkeypatch.setattr(torch.backends.cudnn, 'allow_tf32', False)
    torch.manual_seed(0)
    cfg = dict(
        in_channels=[64, 64, 64, 64],
        out_channels=32,
        num_csp_blocks=1,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU'),
    )
    ref = CSPNeXtPAFPN(**cfg).cuda().train(train)
    fused = TritonCSPNeXtPAFPN(**cfg).cuda().train(train)
    assert sum(type(m) is FusedConvModule for m in fused.modules()) > 40
    fused.load_state_dict(ref.state_dict(), strict=True)
    ref.load_state_dict(fused.state_dict(), strict=True)
    xs = [torch.randn(2, 64, s, s, device='cuda') for s in (64, 32, 16, 8)]
    results = []
    for neck in (ref, fused):
        inputs = [x.clone().requires_grad_() for x in xs]
        outs = neck(tuple(inputs))
        torch.manual_seed(1)
        loss = sum((o * torch.randn(o.shape, device='cuda')).sum() for o in outs)
        loss.backward()
        grads = [p.grad for p in neck.parameters()]
        results.append([*outs, *(x.grad for x in inputs), *grads, *neck.buffers()])
    scale = max(t.abs().max().item() for t in results[0][8:])
    for a, b in zip(results[1], results[0], strict=True):
        assert rel(a, b) < 1e-3 or (a - b).abs().max().item() < 1e-5 * scale
