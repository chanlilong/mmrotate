# Copyright (c) OpenMMLab. All rights reserved.
"""INT8 / FP8 quantization of the query-based detectors."""

import copy
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from trt_test_utils import TINY_DIM, TINY_QUERIES, convert_tiny

from mmrotate.tensorrt import precision as prec
from mmrotate.tensorrt.export import export_onnx
from mmrotate.tensorrt.export_patches import export_mode
from mmrotate.tensorrt.quant.common import quant_layers
from mmrotate.tensorrt.quant.sensitivity import layer_sensitivity, output_noise
from mmrotate.tensorrt.queries import float_leaves, network_outputs, picks_of

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
pytest.importorskip('modelopt.torch.quantization')
pytest.importorskip('triton')
SHAPE = (2, 3, 128, 128)
# What convert.py excludes with fused attention, for a DETR head in fp16 and in INT8.
WITH_HEAD = (*prec.DEFAULT_QUANT_EXCLUDE, *prec.FUSED_ATTENTION_EXCLUDE)
BACKBONE_ONLY = (*WITH_HEAD, *prec.QUERY_HEAD_EXCLUDE)


def _batches(num: int = 2) -> list[Tensor]:
    gen = torch.Generator().manual_seed(0)
    return [torch.randn(SHAPE, generator=gen) for _ in range(num)]


def _noise(out: object, reference: object) -> float:
    return output_noise([float_leaves(out)], [float_leaves(reference)])


@pytest.mark.parametrize('name', ['rio', 'dynamic', 'dynamic-plain'])
@pytest.mark.parametrize('exclude', [BACKBONE_ONLY, WITH_HEAD])
def test_quantized_layers(
    name: str, exclude: Sequence[str], tiny_detector: Callable[..., nn.Module]
) -> None:
    model = tiny_detector(name, 'cuda')
    with export_mode(model, attention='fused', msda='plugin'):
        model = prec.quantize(model, 'int8', _batches(), exclude=exclude)
        names = [layer.name for layer in quant_layers(model)]
        x = _batches(1)[0].cuda()
        with torch.no_grad():
            assert all(leaf.isfinite().all() for leaf in float_leaves(network_outputs(model, x)))
    assert any(n.startswith('backbone') for n in names)
    assert any(n.startswith('bbox_head') for n in names) == (exclude == WITH_HEAD)


def test_refinement_compares_the_same_queries(tiny_detector: Callable[..., nn.Module]) -> None:
    """Quantization reorders the queries, which must not count as noise of a layer."""
    model = tiny_detector('rio', 'cuda')
    batches = _batches(1)
    x = batches[0].cuda()
    with torch.no_grad():
        reference = network_outputs(model, x)
    with export_mode(model, attention='fused', msda='plugin'):
        model = prec.quantize(model, 'int8', batches, exclude=BACKBONE_ONLY)
        with torch.no_grad():
            free = network_outputs(model, x)
            pinned = network_outputs(model, x, picks_of(reference))
        sensitivity = layer_sensitivity(model, batches)
    assert not torch.equal(picks_of(free), picks_of(reference))
    assert _noise(pinned, reference) < 0.5 * _noise(free, reference)
    assert 0 < max(sensitivity.values()) < 0.5 * _noise(free, reference)


@pytest.mark.parametrize('algos', [(), ('awq-scale',), ('awq-scale', 'gptq')])
@pytest.mark.parametrize('name', ['rio', 'dynamic'])
def test_int8_engine_reproduces_the_quantized_model(
    name: str, algos: Sequence[str], tiny_detector: Callable[..., nn.Module], tmp_path: Path
) -> None:
    pytest.importorskip('tensorrt')
    from mmrotate.tensorrt import init_trt_detector

    model = tiny_detector(name, 'cuda')
    reference_model = copy.deepcopy(model)
    meta = convert_tiny(
        model, name, tmp_path, SHAPE, 'int8', 'fused', 'aot',
        quant=dict(batches=_batches(), exclude=BACKBONE_ONLY, algos=algos),
    )  # fmt: skip
    assert meta['fusion']['plugins'] > 0
    x = _batches(1)[0].cuda()
    with torch.no_grad():
        out = network_outputs(init_trt_detector(tmp_path, 'cuda'), x)
        with export_mode(model, attention='fused', msda='plugin'):
            quantized = network_outputs(model, x, picks_of(out))
        reference = network_outputs(reference_model, x, picks_of(out))
    assert all(leaf.isfinite().all() for leaf in float_leaves(out))
    assert _noise(out, quantized) < 0.3, (_noise(out, quantized), _noise(quantized, reference))


@pytest.mark.parametrize('name', ['rio', 'dynamic'])
def test_fp8_export_and_engine(
    name: str, tiny_detector: Callable[..., nn.Module], tmp_path: Path
) -> None:
    onnx = pytest.importorskip('onnx')
    model = tiny_detector(name, 'cuda')
    options = dict(attention='fused', msda='plugin')
    with export_mode(model, **options):
        model = prec.quantize(model, 'fp8', _batches(), exclude=BACKBONE_ONLY)
        spec, _ = export_onnx(
            model, tmp_path / 'm.onnx', SHAPE, autocast_dtype=prec.autocast_dtype('fp8')
        )
    assert spec == [None] * 3
    nodes = [n for n in onnx.load(tmp_path / 'm.onnx').graph.node if 'Quantize' in n.op_type]
    assert nodes and not any('bbox_head' in n.name for n in nodes)
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip('FP8 engines need compute capability 8.9+; the export was checked')
    pytest.importorskip('tensorrt')
    from mmrotate.tensorrt.builder import build_engine
    from mmrotate.tensorrt.runtime import TRTEngine

    build_engine(tmp_path / 'm.onnx', tmp_path / 'm.engine', plugins='aot')
    x = _batches(1)[0].cuda()
    logits, boxes, picks = TRTEngine(tmp_path / 'm.engine', 'cuda')(x)
    assert logits.shape == (2, TINY_QUERIES, 9) and TINY_DIM == 32
    with torch.no_grad(), export_mode(model, **options):
        quantized = network_outputs(model, x, picks)
    assert _noise((logits, boxes), quantized) < 0.3
