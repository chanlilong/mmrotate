# Copyright (c) OpenMMLab. All rights reserved.
"""RoIContrastDetector in two processes that hold different boxes.

SyncBN communicates once in the forward and once in the backward of every layer, so a
layer that only one process runs leaves the other waiting. Both processes share one GPU
over gloo; a mismatch ends in the group's timeout, not in a hang.
"""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from mmdet.structures import DetDataSample
from mmengine.structures import InstanceData
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel

from mmrotate.registry import MODELS
from mmrotate.roi_contrast import class_averaged_supcon, instance_info_nce
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import frozen_config
from mmrotate.utils import register_all_modules

SODA = 'soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml'
SIZE = 128
TIMEOUT = timedelta(seconds=60)
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')

#: Boxes (cx, cy, w, h, angle) of the one image of a process.
MANY = [[20.0 + 11 * i, 64.0 + 5 * (-1) ** i, 14, 9, 0.1 * i] for i in range(8)]
ONE = [[64.0, 64, 16, 10, 0.3]]
EDGE = [[6.0, 64, 8, 8, 0.0]]  # outside the second view at a zoom of 1.25
NONE: list[list[float]] = []


def _model(device: str, fused: bool = False, gather: bool = False) -> nn.Module:
    register_all_modules()
    cfg = frozen_config(SODA).model
    cfg.type = 'RoIContrastDetector'
    cfg.det_loss_weight = 1.0
    cfg.backbone.checkpoint = None
    if device == 'cpu':
        cfg.bbox_head.loss_bbox = dict(type='GDLoss', loss_type='gwd', loss_weight=5.0)
    if fused:
        cfg.neck.type = 'TritonCSPNeXtPAFPN'
        cfg.bbox_head.type = 'TritonRotatedRTMDetSepBNHead'
    loss = {'gather': True} if gather else {}
    cfg.embed_head = dict(
        projector=dict(hidden=64, out=16), views=dict(scale=(1.25, 1.25)), loss=loss
    )
    torch.manual_seed(0)
    return MODELS.build(cfg).to(device).train()


def _sample(boxes: list[list[float]], device: str) -> DetDataSample:
    shape = (SIZE, SIZE)
    sample = DetDataSample(metainfo=dict(img_shape=shape, pad_shape=shape, scale_factor=(1, 1)))
    sample.gt_instances = InstanceData(
        bboxes=RotatedBoxes(torch.tensor(boxes).reshape(-1, 5)),
        labels=torch.arange(len(boxes)) % 3,
    ).to(device)
    return sample


def _total(losses: dict) -> Tensor:
    values = [v for k, v in losses.items() if 'loss' in k]
    return sum(sum(v) if isinstance(v, list) else v for v in values)


def _same_everywhere(x: Tensor) -> bool:
    ranks = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(ranks, x.contiguous())
    return all(torch.equal(r, ranks[0]) for r in ranks)


def _steps(rank: int, boxes: list, fused: bool, gather: bool) -> None:
    model = _model('cuda', fused, gather)
    assert isinstance(model.embed_head.projector[1], nn.SyncBatchNorm)
    ddp = DistributedDataParallel(model, find_unused_parameters=True, broadcast_buffers=False)
    torch.manual_seed(rank + 1)
    for _ in range(2):  # a leftover collective of the first step would break the second
        ddp.zero_grad()
        x = torch.randn(1, 3, SIZE, SIZE, device='cuda')
        loss = _total(ddp(x, [_sample(boxes[rank], 'cuda')], mode='loss'))
        assert torch.isfinite(loss)
        loss.backward()
        torch.cuda.synchronize()
    grads = [p.grad.flatten() for p in model.parameters() if p.grad is not None]
    assert len(grads) > 100 and _same_everywhere(torch.cat(grads))
    stats = [b.flatten() for n, b in model.named_buffers() if 'running' in n]
    assert torch.isfinite(torch.cat(stats)).all()


def _gathered_losses(rank: int, boxes: list, gather: bool) -> None:
    """The losses against the two loss functions fed with both processes' embeddings."""
    head = _model('cuda', gather=gather).embed_head
    counts, dim = [len(b) for b in boxes], head.out_channels
    seen: dict = {}
    head.projector.register_forward_hook(lambda m, i, o: seen.update(z=o.detach()))
    torch.manual_seed(5)
    dense = [torch.rand(1, dim, 32, 32, device='cuda', requires_grad=True) for _ in range(2)]
    maps = iter(dense)
    head.dense = lambda *args: next(maps)  # type: ignore[method-assign]
    head.sampling['num_jitter'] = 0
    seen_obj: list[Tensor] = []
    view = head._view

    def keep_objects(*args: object) -> tuple[Tensor, Tensor, Tensor]:
        out = view(*args)
        seen_obj.append(out[1])
        return out

    head._view = keep_objects  # type: ignore[method-assign]
    detector = nn.Module()
    detector.extract_feat = lambda x: x  # type: ignore[assignment]
    x = torch.zeros(1, 3, SIZE, SIZE, device='cuda')
    losses = head.loss(detector, x, x, [_sample(boxes[rank], 'cuda')])
    z, obj = nn.functional.normalize(seen['z'], dim=1), torch.cat(seen_obj)
    # The sampling shuffles the objects; a process stores its own rows first.
    cls = head.memory._labels[: len(z)] if len(z) else obj
    rows: list = [None, None]
    dist.all_gather_object(rows, (z.cpu(), cls.cpu()))
    other_z, other_cls = (t.cuda() for t in rows[1 - rank])
    assert len(other_z) >= counts[1 - rank]
    extra = (other_z, other_cls) if gather else (None, None)
    want_ssl = instance_info_nce(z, obj, None, 0.1, extra[0])
    want_sup = class_averaged_supcon(z, cls, None, 0.1, *extra)
    assert float(losses['loss_ssl']) == pytest.approx(0.5 * float(want_ssl), abs=1e-5)
    assert float(losses['loss_supcon']) == pytest.approx(0.5 * float(want_sup), abs=1e-5)
    stored = len(z) + (len(other_z) if gather else 0)
    assert len(head.memory) == stored
    if gather:
        assert torch.equal(head.memory._z[len(z) : stored], other_z)
        assert torch.equal(head.memory._labels[len(z) : stored], other_cls)


def _worker(rank: int, port: int, name: str, args: tuple) -> None:
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    dist.init_process_group('gloo', rank=rank, world_size=2, timeout=TIMEOUT)
    try:
        {'steps': _steps, 'losses': _gathered_losses}[name](rank, *args)
    finally:
        dist.destroy_process_group()


def _spawn(name: str, *args: object) -> None:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(port, name, args), nprocs=2)


CASES = {
    'no_boxes': (MANY, NONE),
    'second_view_empty': (MANY, EDGE),
    'one_box': (MANY, ONE),
    'both_empty': (NONE, NONE),
}


@needs_cuda
@pytest.mark.parametrize('gather', [False, True])
@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('case', CASES)
def test_two_processes_with_different_boxes(case: str, fused: bool, gather: bool) -> None:
    _spawn('steps', CASES[case], fused, gather)


@needs_cuda
@pytest.mark.parametrize('gather', [False, True])
@pytest.mark.parametrize('case', ['no_boxes', 'one_box'])
def test_gather_compares_with_the_other_process(case: str, gather: bool) -> None:
    _spawn('losses', CASES[case], gather)


def test_an_empty_second_view_stays_in_the_graph() -> None:
    model = _model('cpu')
    outputs: list[Tensor] = []
    model.embed_head.proj.register_forward_hook(lambda m, i, o: outputs.append(o))
    reached: list[int] = []
    losses = model.loss(torch.randn(1, 3, SIZE, SIZE), [_sample(EDGE, 'cpu')])
    assert float(losses['num_rois']) >= 1
    for view, out in enumerate(outputs):
        out.register_hook(lambda grad, view=view: reached.append(view))
    _total(losses).backward()
    assert sorted(reached) == [0, 1]
