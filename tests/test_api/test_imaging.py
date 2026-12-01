# Copyright (c) OpenMMLab. All rights reserved.
"""Tile decoding (api/codec.py) and the --image-norm policy (api/imaging.py): CPU only.

Includes the end-to-end checks that matter after merging into another fork: a 16-bit PNG through
``/detect`` and ``/embed``, and a config whose test pipeline has a loader the API has never
heard of.
"""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest
from api_test_utils import TINY_CONFIG
from fastapi.testclient import TestClient
from mmengine.config import Config

from api.app import create_app
from api.codec import BadImageError, decode_image, encode_png
from api.imaging import ImageNorm, equalizing_step, resolve_image_norm
from api.model import LoadedModel, load
from api.settings import Settings, settings_from_args
from mmrotate.datasets.transforms.hist_equalize import equalize_to_uint8


def _b64(img: np.ndarray, ext: str = '.png') -> str:
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode()


def _u16(h: int = 40, w: int = 48, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(1, 4096, (h, w, 3)).astype(np.uint16)


# --------------------------------------------------------------------------- decode
def test_decode_keeps_dtype_and_bgr() -> None:
    img = _u16()
    out = decode_image(_b64(img))
    assert out.dtype == np.uint16 and np.array_equal(out, img)
    u8 = np.random.default_rng(1).integers(0, 255, (16, 24, 3)).astype(np.uint8)
    assert np.array_equal(decode_image(encode_png(u8)), u8)
    assert decode_image(_b64(u8, '.tiff')).dtype == np.uint8  # not only PNG


def test_decode_band_counts() -> None:
    grey = np.random.default_rng(2).integers(1, 60000, (10, 12)).astype(np.uint16)
    out = decode_image(_b64(grey))
    assert out.shape == (10, 12, 3) and out.dtype == np.uint16
    assert all(np.array_equal(out[..., c], grey) for c in range(3))

    bgra = np.random.default_rng(3).integers(1, 255, (10, 12, 4)).astype(np.uint8)
    bgra[0, :, 3] = 0  # transparent row -> nodata 0
    out = decode_image(_b64(bgra))
    assert out.shape == (10, 12, 3)
    assert not out[0].any() and np.array_equal(out[1:], bgra[1:, :, :3])

    # grey + alpha (PNG has no 2-band writer in cv2, so test the converter directly)
    from api.codec import to_three_channels

    ga = np.stack([grey, np.full_like(grey, 65535)], axis=-1)
    ga[2, 3, 1] = 0
    out = to_three_channels(ga)
    assert out.shape == (10, 12, 3) and (out[2, 3] == 0).all() and out[0, 0, 2] == grey[0, 0]
    five = np.arange(5 * 4 * 5, dtype=np.uint16).reshape(5, 4, 5)
    assert np.array_equal(to_three_channels(five), five[..., :3])


def test_decode_errors() -> None:
    with pytest.raises(BadImageError, match='base64'):
        decode_image('not base64!!')
    with pytest.raises(BadImageError, match='decodable'):
        decode_image(base64.b64encode(b'hello').decode())


# --------------------------------------------------------------------------- policy
def test_prepare_modes() -> None:
    u8 = np.random.default_rng(4).integers(0, 255, (16, 16, 3)).astype(np.uint8)
    u16 = _u16(16, 16)
    out = ImageNorm('passthrough').prepare([u8, u16])
    assert out[0] is u8  # uint8 untouched
    assert out[1].dtype == np.uint8
    np.testing.assert_array_equal(out[1], equalize_to_uint8(u16, backend='numpy'))

    out = ImageNorm('equalize').prepare([u8, u16])
    assert all(o.dtype == np.uint8 for o in out)
    np.testing.assert_array_equal(out[0], equalize_to_uint8(u8, backend='numpy'))

    assert ImageNorm('none').prepare([u8])[0] is u8
    with pytest.raises(BadImageError, match='uint16'):
        ImageNorm('none').prepare([u8, u16])
    with pytest.raises(ValueError, match='mode'):
        ImageNorm('auto')


def _cfg_with(train: list[dict], test: list[dict] | None = None) -> Config:
    return Config(
        {
            'train_dataloader': {
                'dataset': {'type': 'RepeatDataset', 'dataset': {'pipeline': train}}
            },
            'test_dataloader': {'dataset': {'pipeline': test or []}},
        }
    )


def test_resolve_image_norm() -> None:
    load_ = {'type': 'mmdet.LoadImageFromFile'}
    plain = _cfg_with([load_, {'type': 'mmdet.Equalize', 'prob': 0.5}], [load_])
    assert equalizing_step(plain) is None  # mmdet's random Equalize augmentation is not one
    norm = resolve_image_norm(plain)
    assert norm.mode == 'passthrough' and 'auto' in norm.source

    fork = _cfg_with([{'type': 'LoadImageHistEq'}], [{'type': 'LoadImageHistEq'}])
    assert equalizing_step(fork) == ('LoadImageHistEq', 'train_dataloader.dataset.dataset.pipeline')
    assert resolve_image_norm(fork).mode == 'equalize'
    ours = _cfg_with([load_], [load_, {'type': 'HistEqualizeToUint8'}])
    assert resolve_image_norm(ours).mode == 'equalize'
    british = Config({'test_pipeline': [{'type': 'EqualiseBands'}]})
    assert resolve_image_norm(british).mode == 'equalize'

    assert resolve_image_norm(fork, 'none').mode == 'none'
    assert resolve_image_norm(plain, 'equalize').mode == 'equalize'
    with pytest.raises(ValueError, match='image-norm'):
        resolve_image_norm(plain, 'stretch')


def test_settings_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    base = ['--config', 'c', '--weights', 'w']
    assert settings_from_args(base).image_norm == 'auto'
    monkeypatch.setenv('MMROTATE_API_IMAGE_NORM', 'equalize')
    assert settings_from_args(base).image_norm == 'equalize'
    assert settings_from_args([*base, '--image-norm', 'none']).image_norm == 'none'
    with pytest.raises(ValueError, match='image-norm'):
        Settings(config='c', weights='w', image_norm='stretch')


# --------------------------------------------------------------------------- end to end
@pytest.fixture(scope='module')
def tiny_client(tiny_lm: LoadedModel) -> TestClient:
    settings = Settings(config=tiny_lm.config_path, weights='', max_batch=2)
    return TestClient(create_app(settings, lm=tiny_lm))


def test_16bit_tiles_through_both_services(tiny_client: TestClient) -> None:
    index = tiny_client.get('/').json()
    assert index['image_norm'] == 'passthrough' and index['image_norm_source']
    images = [_b64(_u16(1024, 1024)), encode_png(np.full((300, 1024, 3), 90, np.uint8))]
    r = tiny_client.post('/detector/detect', json={'images': images, 'score_thr': 0.0})
    assert r.status_code == 200, r.text
    assert len(r.json()['results']) == 2
    r = tiny_client.post('/similarity/embed', json={'image': _b64(_u16(256, 320))})
    assert r.status_code == 200, r.text


def test_none_mode_refuses_16bit(tiny_lm: LoadedModel) -> None:
    from dataclasses import replace

    lm = replace(tiny_lm, image_norm=ImageNorm('none', 'test'))
    settings = Settings(config=lm.config_path, weights='', max_batch=2, self_test=False)
    client = TestClient(create_app(settings, lm=lm))
    r = client.post('/detector/detect', json={'images': [_b64(_u16(64, 64))]})
    assert r.status_code == 400 and 'uint16' in r.json()['detail']
    r = client.post('/similarity/embed', json={'image': _b64(_u16(64, 64))})
    assert r.status_code == 400 and 'uint16' in r.json()['detail']


def test_load_with_unknown_custom_loader(tmp_path: Path) -> None:
    """The merge scenario: the test pipeline starts with a loader this repo does not have."""
    cfg = Config.fromfile(TINY_CONFIG)
    fork_loader = {'type': 'ForkHistEqLoader', 'percentile': 2}
    for loader in ('val_dataloader', 'test_dataloader'):
        pipe = list(cfg[loader]['dataset']['pipeline'])
        pipe[0] = fork_loader
        cfg[loader]['dataset']['pipeline'] = pipe
    if cfg.get('test_pipeline'):
        cfg.test_pipeline = [fork_loader, *cfg.test_pipeline[1:]]
    path = tmp_path / 'fork_cfg.py'
    cfg.dump(str(path))
    lm = load(str(path), None, device='cpu')
    assert lm.image_norm.mode == 'equalize' and 'ForkHistEqLoader' in lm.image_norm.source
    tiles = lm.image_norm.prepare([_u16(1024, 1024)])
    out = lm.model.test_step(lm.collate(tiles))
    assert len(out) == 1
