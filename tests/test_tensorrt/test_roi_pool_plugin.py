# Copyright (c) OpenMMLab. All rights reserved.
"""Rotated RoI pooling of Dynamic DETR as a TensorRT plugin around one Triton kernel."""

from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from mmrotate.models.dense_heads.dynamic_detr.roi_pool import MultiLevelRotatedRoIPool
from mmrotate.tensorrt.detr_patches import detr_export_mode
from mmrotate.tensorrt.export_patches import has_plugin_ops

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
STRIDES = (4, 8, 16, 32)
SIZE = 256


def _pyramid(device: str, channels: int = 32) -> list[Tensor]:
    gen = torch.Generator().manual_seed(0)
    return [
        torch.randn(2, channels, SIZE // s, SIZE * 2 // s, generator=gen).to(device)
        for s in STRIDES
    ]


def _boxes(device: str, num: int = 64) -> Tensor:
    """Boxes of every pyramid level, some of them partly or fully outside the image."""
    gen = torch.Generator().manual_seed(1)
    boxes = torch.rand(2, num, 5, generator=gen)
    boxes[..., 0] = boxes[..., 0] * 700 - 100
    boxes[..., 1] = boxes[..., 1] * 400 - 70
    boxes[..., 2:4] = 2 ** (boxes[..., 2:4] * 9.5)
    boxes[..., 4] = (boxes[..., 4] - 0.5) * torch.pi
    return boxes.to(device)


def test_gridsample_export_matches_the_original() -> None:
    pool = MultiLevelRotatedRoIPool(STRIDES)
    features, boxes = _pyramid('cpu'), _boxes('cpu')
    assert pool.levels(boxes).unique().tolist() == [0, 1, 2, 3]
    expected = pool(features, boxes)
    with detr_export_mode(pool, plugin=False) as patched:
        assert patched == ['']
        torch.testing.assert_close(pool(features, boxes), expected, rtol=1e-4, atol=1e-4)
    assert 'forward' not in pool.__dict__


@needs_cuda
@pytest.mark.parametrize('channels', [32, 48, 512])
def test_kernel_matches_the_original(channels: int) -> None:
    pytest.importorskip('triton')
    pool = MultiLevelRotatedRoIPool(STRIDES)
    features, boxes = _pyramid('cuda', channels), _boxes('cuda')
    expected = pool(features, boxes)
    with detr_export_mode(pool, plugin=True):
        torch.testing.assert_close(pool(features, boxes), expected, rtol=1e-4, atol=1e-4)
        for dtype, tol in ((torch.float16, 5e-3), (torch.bfloat16, 5e-2)):
            with torch.autocast('cuda', dtype=dtype):
                out = pool([f.clone() for f in features], boxes)
            assert out.dtype == dtype
            torch.testing.assert_close(out.float(), expected, rtol=0, atol=tol)


@needs_cuda
def test_kernel_compiles_for_every_ampere_gpu() -> None:
    pytest.importorskip('triton')
    from mmrotate.tensorrt.plugins.ptx import plugin_ptx_arch, ptx_target
    from mmrotate.tensorrt.plugins.roi_pool import compile_roi_pool_kernel

    dtypes = dict(memory='fp16', shapes='i64', geometry='fp32', levels='i32', out='fp16')
    with plugin_ptx_arch(80):
        name, ptx, _ = compile_roi_pool_kernel(dtypes, C=256, L=4, R=7, S=2)
    assert ptx_target(ptx) == 'sm_80'
    start = ptx.index(f'.entry {name}(')
    assert ptx[start : ptx.index('\n)', start)].count('.param') == 6


class _PoolTwice(nn.Module):
    """Two decoder stages reading the same pyramid, made from one input map."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 32, 3, padding=1)
        self.roi_pool = MultiLevelRotatedRoIPool(STRIDES)
        self.register_buffer('boxes', _boxes('cpu'))

    def _forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.conv(x)
        features = [nn.functional.avg_pool2d(x, 2**i) for i in range(4)]
        features = [f.float().contiguous(memory_format=torch.channels_last) for f in features]
        return self.roi_pool(features, self.boxes), self.roi_pool(features, self.boxes.flip(1))


@needs_cuda
@pytest.mark.parametrize('plugins', ['aot', 'jit'])
@pytest.mark.parametrize('dtype', [None, torch.float16])
def test_plugin_engine_matches_torch(
    plugins: str, dtype: torch.dtype | None, tmp_path: Path
) -> None:
    pytest.importorskip('tensorrt')
    onnx = pytest.importorskip('onnx')
    from mmrotate.tensorrt import engine_report
    from mmrotate.tensorrt.builder import build_engine
    from mmrotate.tensorrt.plugins.ptx import PLUGIN_NAMESPACE
    from mmrotate.tensorrt.runtime import TRTEngine

    torch.manual_seed(0)
    model = _PoolTwice().cuda().eval()
    assert has_plugin_ops(model)
    x = torch.randn(2, 3, SIZE // 4, SIZE * 2 // 4, device='cuda')
    model.forward = model._forward
    with torch.no_grad():
        expected = model._forward(x)
        with (
            detr_export_mode(model, plugin=True),
            torch.autocast('cuda', dtype=dtype or torch.float32, enabled=dtype is not None),
        ):
            torch.onnx.export(
                model, (x,), str(tmp_path / 'm.onnx'), dynamo=False, opset_version=19,
                input_names=['inputs'], output_names=['a', 'b'],
                custom_opsets={PLUGIN_NAMESPACE: 1},
            )  # fmt: skip
    nodes = [n.op_type for n in onnx.load(tmp_path / 'm.onnx').graph.node]
    assert nodes.count('RotatedRoIPool') == 2
    assert nodes.count('Transpose') == 4  # the pyramid is flattened once
    build_engine(tmp_path / 'm.onnx', tmp_path / 'm.engine', plugins=plugins)
    engine = TRTEngine(tmp_path / 'm.engine', 'cuda')
    assert engine_report.fusion_summary(engine_report.layer_info(engine))['plugins'] == 2
    for out, ref in zip(engine(x), expected, strict=True):
        tol = 1e-4 if dtype is None else 5e-3
        torch.testing.assert_close(out.float(), ref, rtol=1e-4, atol=tol)
