# Copyright (c) OpenMMLab. All rights reserved.
"""Export and TensorRT engines of the query-based detectors (RiO-DETRv2, Dynamic DETR)."""

import copy
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor, nn
from trt_test_utils import DETR_CONFIGS, TINY_QUERIES, convert_tiny

from mmrotate.tensorrt.attention import probe_attention
from mmrotate.tensorrt.export import export_onnx, flatten_outputs
from mmrotate.tensorrt.export_patches import export_mode, has_plugin_ops
from mmrotate.tensorrt.queries import float_leaves, network_outputs, picks_locations, picks_of
from mmrotate.tensorrt.verify import raw_output_errors
from mmrotate.testing import demo_mm_inputs

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
HW = (128, 128)
DETRS = list(DETR_CONFIGS)


@pytest.fixture(autouse=True)
def _no_tf32() -> None:
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


@torch.no_grad()
def _outputs(model: nn.Module, x: Tensor, picks: Tensor | None = None) -> object:
    return network_outputs(model, x, picks)


@pytest.mark.parametrize('name', DETRS)
def test_network_outputs_are_what_predict_uses(
    name: str, tiny_detector: Callable[..., nn.Module]
) -> None:
    model = tiny_detector(name)
    packed = demo_mm_inputs(2, [[3, *HW]] * 2, use_box_type=True)
    data = model.data_preprocessor(packed, False)
    outputs = _outputs(model, data['inputs'])
    logits, boxes = outputs[:2]
    assert logits.shape == (2, TINY_QUERIES, 9) and boxes.shape == (2, TINY_QUERIES, 5)
    assert picks_locations(model) == (name != 'dynamic-plain') == (picks_of(outputs) is not None)
    metas = [sample.metainfo for sample in data['data_samples']]
    with torch.no_grad():
        results = model.predict(data['inputs'], copy.deepcopy(data['data_samples']))
        expected = model.bbox_head.predict_by_feat(logits, boxes, metas, rescale=True)
    for result, want in zip(results, expected, strict=True):
        torch.testing.assert_close(result.pred_instances.scores, want.scores)


def test_pinned_picks_make_swapped_queries_comparable(
    tiny_detector: Callable[..., nn.Module],
) -> None:
    model = tiny_detector('dynamic')
    x = torch.randn(1, 3, *HW)
    reference = _outputs(model, x)
    swapped = picks_of(reference).clone()
    swapped[:, [0, 1]] = swapped[:, [1, 0]]
    out = _outputs(model, x, swapped)
    assert raw_output_errors(reference, out)['max_abs_err'] > 1e-3
    again = _outputs(model, x, picks_of(reference))
    assert raw_output_errors(reference, again)['max_abs_err'] < 1e-5
    assert 'pick_locations' not in model.bbox_head.__dict__


@pytest.mark.parametrize('name', DETRS)
def test_gridsample_patches_keep_the_outputs_and_are_undone(
    name: str, tiny_detector: Callable[..., nn.Module]
) -> None:
    model = tiny_detector(name)
    assert has_plugin_ops(model)
    x = torch.randn(1, 3, *HW)
    before = {n: set(m.__dict__) for n, m in model.named_modules()}
    reference = _outputs(model, x)
    fast_path = torch.backends.mha.get_fastpath_enabled()
    with export_mode(model):
        assert not torch.backends.mha.get_fastpath_enabled()
        errors = raw_output_errors(reference, _outputs(model, x, picks_of(reference)))
    assert errors['max_rel_err'] < 1e-3, errors
    assert torch.backends.mha.get_fastpath_enabled() == fast_path
    assert {n: set(m.__dict__) for n, m in model.named_modules()} == before


@needs_cuda
@pytest.mark.parametrize('name', DETRS)
def test_plugin_patches_keep_the_outputs(
    name: str, tiny_detector: Callable[..., nn.Module]
) -> None:
    pytest.importorskip('triton')
    model = tiny_detector(name, 'cuda')
    x = torch.randn(2, 3, *HW, device='cuda')
    reference = _outputs(model, x)
    with export_mode(model, msda='plugin'):
        errors = raw_output_errors(reference, _outputs(model, x, picks_of(reference)))
    assert errors['max_rel_err'] < 1e-3, errors


@pytest.mark.parametrize('name', DETRS)
def test_probe_sees_the_decoder_attention(
    name: str, tiny_detector: Callable[..., nn.Module]
) -> None:
    stats = probe_attention(tiny_detector(name), [torch.randn(1, 3, *HW)])
    assert [s.part for s in stats] == ['backbone'] * 4 + ['head'] * 2
    assert all(s.tokens == TINY_QUERIES for s in stats if s.part == 'head')


@pytest.mark.parametrize('name', DETRS)
def test_onnx_matches_torch(
    name: str, tiny_detector: Callable[..., nn.Module], tmp_path: Path
) -> None:
    ort = pytest.importorskip('onnxruntime')
    model = tiny_detector(name)
    x = torch.randn(2, 3, *HW)
    with export_mode(model):
        spec, names = export_onnx(model, tmp_path / 'm.onnx', tuple(x.shape))
    session = ort.InferenceSession(str(tmp_path / 'm.onnx'), providers=['CPUExecutionProvider'])
    outs = [torch.from_numpy(np.asarray(o)) for o in session.run(names, {'inputs': x.numpy()})]
    reference = _outputs(model, x, picks_of(outs))
    assert spec == flatten_outputs(reference)[1]
    errors = raw_output_errors(reference, outs)
    assert errors['finite'] and errors['max_rel_err'] < 2e-3, errors


@needs_cuda
@pytest.mark.parametrize(
    ('name', 'precision', 'plugins'),
    [
        *[(name, 'fp16', 'aot') for name in DETRS],
        *[(name, 'fp32', 'aot') for name in ('rio', 'dynamic')],
        ('dynamic', 'fp32', None),
        ('dynamic', 'fp16', 'jit'),
    ],
)
def test_engine_matches_torch(
    name: str,
    precision: str,
    plugins: str | None,
    tiny_detector: Callable[..., nn.Module],
    tmp_path: Path,
) -> None:
    pytest.importorskip('tensorrt')
    pytest.importorskip('triton')
    from mmrotate.tensorrt import init_trt_detector

    model = tiny_detector(name, 'cuda')
    attention = 'legacy' if precision == 'fp32' else 'auto'
    meta = convert_tiny(model, name, tmp_path, (2, 3, *HW), precision, attention, plugins)
    if precision == 'fp16':
        assert meta['fusion']['mha'] == 6  # 4 ViT blocks, 2 decoder layers
    if plugins:
        assert meta['fusion']['plugins'] > 0
    trt_model = init_trt_detector(tmp_path, 'cuda')
    assert not list(trt_model.bbox_head.parameters())

    packed = demo_mm_inputs(3, [[3, *HW]] * 3, use_box_type=True)
    data = model.data_preprocessor(packed, False)  # 3 images, engine batch 2
    outputs = _outputs(trt_model, data['inputs'])
    reference = _outputs(model, data['inputs'], picks_of(outputs))
    errors = raw_output_errors(reference, outputs)
    assert errors['finite'] and len(float_leaves(outputs)) == 2
    assert errors['max_rel_err'] < (2e-3 if precision == 'fp32' else 0.1), errors
    # Detections of the engine: the head's own post-processing of these outputs.
    metas = [sample.metainfo for sample in data['data_samples']]
    with torch.no_grad():
        results = trt_model.predict(data['inputs'], copy.deepcopy(data['data_samples']))
        expected = model.bbox_head.predict_by_feat(*outputs[:2], metas, rescale=True)
    for result, want in zip(results, expected, strict=True):
        assert len(want) > 0
        torch.testing.assert_close(result.pred_instances.scores, want.scores)
        torch.testing.assert_close(result.pred_instances.labels, want.labels)
