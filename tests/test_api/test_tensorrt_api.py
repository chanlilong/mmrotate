# Copyright (c) OpenMMLab. All rights reserved.
"""Serving a TensorRT deploy directory (``python -m api --tensorrt DIR``): detector only.

CPU: settings, validation and the refusal of the similarity service. GPU (CUDA and
``tensorrt``): a random-init rotated_rtmdet_tiny converted to a 256 px, batch-2 fp32 engine,
served through the app and compared with the same model served by PyTorch.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import pytest
import torch
from api_test_utils import TINY_CONFIG, check_detector_health, needs_cuda, random_tile
from fastapi.testclient import TestClient
from mmcv.ops import box_iou_rotated
from mmengine.config import Config

from api.app import build_services, create_app
from api.codec import encode_png
from api.detector import DetectorService
from api.model import LoadedModel, load
from api.settings import Settings, settings_from_args
from api.trt import default_model_name, deploy_paths, load_tensorrt, resolve_input_size
from mmrotate.structures.bbox import qbox2rbox

ENGINE_BATCH = 2
ENGINE_HW = (256, 256)


# --------------------------------------------------------------------------- CPU
def test_settings_tensorrt_defaults_to_detector_only() -> None:
    s = settings_from_args(['--tensorrt', 'work_dirs/trt/m_fp16'])
    assert s.tensorrt == 'work_dirs/trt/m_fp16'
    assert s.services == ('detector',)
    assert s.config == '' and s.weights == ''
    # --config / --weights alongside are accepted (create_app ignores them with a warning)
    s = settings_from_args(['--tensorrt', 'd', '--config', 'c.py', '--weights', 'w.pth'])
    assert s.services == ('detector',)
    # without --tensorrt the default stays both services
    assert settings_from_args(['--config', 'c', '--weights', 'w']).services == (
        'detector',
        'similarity',
    )


def test_settings_tensorrt_refusals() -> None:
    with pytest.raises(ValueError, match='detector only'):
        settings_from_args(['--tensorrt', 'd', '--services', 'detector,similarity'])
    with pytest.raises(ValueError, match='detector only'):
        Settings(tensorrt='d', services=('similarity',))
    with pytest.raises(ValueError, match='CUDA'):
        Settings(tensorrt='d', device='cpu')
    with pytest.raises(ValueError, match='--config is required'):
        Settings()
    with pytest.raises(SystemExit):
        settings_from_args([])  # neither --config/--weights nor --tensorrt


def test_build_services_refuses_similarity_on_an_engine(tiny_lm: LoadedModel) -> None:
    engine_lm = dataclasses.replace(tiny_lm, runtime='tensorrt')
    settings = Settings(config='c', services=('detector', 'similarity'), self_test=False)
    with pytest.raises(ValueError, match='PyTorch model'):
        build_services(settings, engine_lm)
    det, sim = build_services(Settings(config='c', services=('detector',)), engine_lm)
    assert det is not None and sim is None


def test_resolve_input_size(caplog: pytest.LogCaptureFixture) -> None:
    assert resolve_input_size((800, 1024), None) == ((1024, 800), 'engine')
    assert resolve_input_size((800, 800), (800, 800)) == ((800, 800), 'flag')
    with pytest.raises(ValueError, match='--input-shape'):
        resolve_input_size((800, 800), (1024, 1024))
    with caplog.at_level(logging.WARNING, logger='api'):
        assert resolve_input_size((800, 800), (640, 640)) == ((640, 640), 'flag')
    assert 'saves no time' in caplog.text


def test_deploy_paths_and_model_name(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match='convert.py'):
        deploy_paths(tmp_path)
    (tmp_path / 'deploy_cfg.py').write_text('')
    assert deploy_paths(tmp_path) == (tmp_path, tmp_path / 'deploy_cfg.py')
    assert deploy_paths(tmp_path / 'deploy_cfg.py') == (tmp_path, tmp_path / 'deploy_cfg.py')
    meta = {'precision': 'fp16', 'source': {'config': '/x/configs/soda/run-a.yaml'}}
    assert default_model_name(meta, tmp_path) == 'run-a-trt-fp16'
    assert default_model_name({}, tmp_path / 'm_fp16') == 'm_fp16-trt'


def test_load_tensorrt_needs_cuda(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='CUDA'):
        load_tensorrt(tmp_path, device='cpu')


# --------------------------------------------------------------------------- GPU
@pytest.fixture(scope='module')
def torch_lm() -> LoadedModel:
    """The tiny model on CUDA at the engine size, with real detections on random tiles.

    Scores around 0.5 instead of the 0.01 prior, and positive box distances: the head has no
    ``exp`` on its regression, so random weights give negative sizes, which ``detect`` drops.
    """
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    torch.backends.cudnn.allow_tf32 = False  # the fp32 engine is built without TF32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    lm = load(TINY_CONFIG, None, device='cuda:0', input_size=(ENGINE_HW[1], ENGINE_HW[0]))
    for name, param in lm.model.bbox_head.named_parameters():
        if param.dim() > 1:
            torch.nn.init.normal_(param, std=0.05)
        elif 'rtm_cls' in name:
            torch.nn.init.zeros_(param)
        elif 'rtm_reg' in name:
            torch.nn.init.constant_(param, 4.0)  # distances of ~4 strides
    return lm


@pytest.fixture(scope='module')
def deploy_dir(torch_lm: LoadedModel, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """What tools/tensorrt/convert.py writes, for :func:`torch_lm`'s model (fp32, batch 2)."""
    pytest.importorskip('tensorrt')
    from mmrotate.tensorrt import make_deploy_cfg
    from mmrotate.tensorrt import precision as prec
    from mmrotate.tensorrt.builder import build_engine
    from mmrotate.tensorrt.deploy import DEPLOY_CFG, ENGINE_FILE, write_meta
    from mmrotate.tensorrt.export import export_onnx
    from mmrotate.tensorrt.export_patches import export_mode

    out = tmp_path_factory.mktemp('trt_deploy')
    shape = (ENGINE_BATCH, 3, *ENGINE_HW)
    with export_mode(torch_lm.model, prec.fp32_module_types('fp32')):
        spec, names = export_onnx(torch_lm.model, out / 'onnx' / 'm.onnx', shape)
    build_engine(out / 'onnx' / 'm.onnx', out / ENGINE_FILE, tf32=False)
    write_meta(
        out,
        dict(
            input_shape=list(shape),
            output_names=names,
            output_spec=spec,
            precision='fp32',
            plugins=None,
            dataset_meta={'classes': list(torch_lm.classes)},
            source={'config': str(TINY_CONFIG)},
        ),
    )
    make_deploy_cfg(Config.fromfile(TINY_CONFIG)).dump(str(out / DEPLOY_CFG))
    return out


@pytest.fixture(scope='module')
def trt_lm(deploy_dir: Path) -> LoadedModel:
    return load_tensorrt(deploy_dir, device='cuda:0')


@needs_cuda
def test_load_tensorrt(trt_lm: LoadedModel, torch_lm: LoadedModel, deploy_dir: Path) -> None:
    assert trt_lm.runtime == 'tensorrt'
    assert trt_lm.precision == 'fp32'
    # the engine's size, not the 1024 of the config's test pipeline
    assert trt_lm.input_size == (ENGINE_HW[1], ENGINE_HW[0])
    assert trt_lm.input_size_source == 'engine'
    assert trt_lm.classes == torch_lm.classes
    assert trt_lm.weights_path.endswith('end2end.engine')
    assert trt_lm.model_name == f'{Path(TINY_CONFIG).stem}-trt-fp32'
    with pytest.raises(ValueError, match='--input-shape'):
        load_tensorrt(deploy_dir, device='cuda:0', input_size=(512, 512))


@needs_cuda
def test_tensorrt_app_serves_the_detector_only(deploy_dir: Path) -> None:
    settings = Settings(tensorrt=str(deploy_dir), gsd_m=0.5, max_batch=4)
    client = TestClient(create_app(settings))  # loads the engine and runs the self-test

    index = client.get('/').json()
    assert index['runtime'] == 'tensorrt' and index['precision'] == 'fp32'
    assert [s['path'] for s in index['services']] == ['/detector']
    for path in ('/detector/health', '/health'):
        h = client.get(path).json()
        check_detector_health(h)
        assert h['runtime'] == 'tensorrt'
        assert h['native_size'] == ENGINE_HW[0] and h['gsd_m'] == 0.5
        assert h['model_version'].startswith(index['model_name'] + '@')
    assert client.get('/similarity/health').status_code == 404
    assert client.post('/embed', json={}).status_code in (404, 405)

    tile = ENGINE_HW[0]
    images = [
        encode_png(random_tile(tile, tile)),
        encode_png(random_tile(tile // 3, tile, 1)),  # short: padded to the engine size
        encode_png(random_tile(2 * tile, 2 * tile, 2)),  # windows, more than one engine batch
    ]
    r = client.post('/detector/detect', json={'images': images, 'score_thr': 0.0})
    assert r.status_code == 200, r.text
    results = r.json()['results']
    assert len(results) == 3
    assert all(results[k]['instances'] for k in range(3))


@needs_cuda
def test_tensorrt_detections_match_torch(trt_lm: LoadedModel, torch_lm: LoadedModel) -> None:
    tile = ENGINE_HW[0]
    tiles = [random_tile(tile, tile, 3), random_tile(2 * tile, 2 * tile, 4)]
    ref = DetectorService(torch_lm, max_batch=4).detect(tiles, score_thr=0.3)
    out = DetectorService(trt_lm, max_batch=4).detect(tiles, score_thr=0.3)
    for r, o in zip(ref, out, strict=True):
        assert r and o
        # NMS chains on near-equal random scores can flip (TENSORRT.md, Checking a
        # conversion), so only the counts and the best instance are compared: it must be
        # among the engine's best few (scores can be near-tied), same label, same box.
        assert abs(len(r) - len(o)) <= max(2, 0.1 * len(r))
        assert abs(r[0].score - o[0].score) < 2e-3
        best = qbox2rbox(torch.tensor([sum(r[0].quad, [])]))
        cands = [i for i in o[:5] if i.label == r[0].label]
        assert cands, (r[0], o[:5])
        boxes = qbox2rbox(torch.tensor([sum(i.quad, []) for i in cands]))
        assert box_iou_rotated(best, boxes).max().item() > 0.95
