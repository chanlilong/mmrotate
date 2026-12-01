# Copyright (c) OpenMMLab. All rights reserved.
"""The similarity service (``/similarity/health``, ``/similarity/embed``)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from api_test_utils import (
    DCFL,
    VITDET,
    check_similarity_health,
    decode_grid,
    expected_cells,
    needs_cuda,
    needs_run,
    random_tile,
)
from fastapi.testclient import TestClient

from api.app import build_services, create_app
from api.codec import encode_png
from api.features import FeatureSpec, Projector
from api.model import LoadedModel
from api.profile import save_profile
from api.settings import Settings, SimilarityOverrides
from api.similarity import SimilarityService


def _settings(lm: LoadedModel, **kwargs: object) -> Settings:
    return Settings(config=lm.config_path, weights=lm.weights_path, **kwargs)  # type: ignore[arg-type]


@pytest.fixture(scope='module')
def tiny_client(tiny_lm: LoadedModel) -> TestClient:
    app = create_app(_settings(tiny_lm, services=('similarity',)), lm=tiny_lm)
    return TestClient(app)


def test_health_contract(tiny_client: TestClient) -> None:
    h = tiny_client.get('/similarity/health').json()
    check_similarity_health(h)
    assert h == tiny_client.get('/health').json()  # single service: also at the root
    assert h['native_size'] == 1024 and h['out_stride'] == 8 and h['feature_dim'] == 96
    assert h['dtype'] == 'int8' and h['scale'] == 1.0
    # no profile, no flags: the finest level of the head's classification features
    assert h['features']['source'] == 'head_cls' and h['features']['levels'] == [0]


@pytest.mark.parametrize(('h', 'w'), [(1024, 1024), (300, 1024), (257, 33), (8, 8)])
def test_embed_shapes_and_norms(tiny_client: TestClient, h: int, w: int) -> None:
    r = tiny_client.post('/similarity/embed', json={'image': encode_png(random_tile(h, w))})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body['height'], body['width']) == expected_cells(h, w, 8)
    assert body['stride'] == 8 and body['dtype'] == 'int8' and body['scale'] == 127
    grid = decode_grid(body)
    norms = np.linalg.norm(grid, axis=-1)
    assert norms.min() > 0.95 and norms.max() < 1.05


def test_embed_errors(tiny_client: TestClient) -> None:
    big = encode_png(random_tile(1025, 64))
    r = tiny_client.post('/similarity/embed', json={'image': big})
    assert r.status_code == 400 and 'native_size' in r.json()['detail']
    r = tiny_client.post('/similarity/embed', json={'image': 'aGVsbG8='})
    assert r.status_code == 400
    r = tiny_client.post('/similarity/embed', json={})
    assert r.status_code == 422


def test_gsd_is_advertised_not_applied(tiny_lm: LoadedModel) -> None:
    """``gsd_m`` is reported for the qgis server to resample to; the service never rescales."""
    plain = SimilarityService(tiny_lm)
    svc = SimilarityService(tiny_lm, gsd_m=0.5)
    h = svc.health().model_dump(exclude_none=True)
    check_similarity_health(h)
    assert h['gsd_m'] == 0.5 and h['scale'] == 1.0
    assert h['out_stride'] == 8 and h['native_size'] == 1024
    # qgis names the space +gsd<g> itself, so the service's own name is GSD-free
    assert svc.feature_space == plain.feature_space and 'gsd' not in svc.feature_space
    assert 'gsd_m' not in plain.health().model_dump(exclude_none=True)
    out = svc.embed(random_tile(640, 333))
    assert (out.height, out.width) == expected_cells(640, 333, 8)


def test_similarity_gsd_setting(tiny_lm: LoadedModel) -> None:
    """``--similarity-gsd``: default ``--gsd``, a number overrides, ``none`` = native pixels;
    the detector keeps ``--gsd`` either way."""
    for sim_gsd, want in ((None, 0.5), (0.3, 0.3), ('none', None)):
        settings = _settings(tiny_lm, gsd_m=0.5, similarity_gsd_m=sim_gsd)
        det, sim = build_services(settings, tiny_lm)
        assert det is not None and sim is not None
        assert det.health().gsd_m == 0.5
        h = sim.health().model_dump(exclude_none=True)
        check_similarity_health(h)
        assert h.get('gsd_m') == want, sim_gsd


def test_large_tile_is_stitched(tiny_lm: LoadedModel) -> None:
    """A tile bigger than the input runs as aligned windows; the grid covers it exactly and
    its first window's interior matches the tile embedded on its own."""
    svc = SimilarityService(tiny_lm, tile_size=1600, max_batch=4)
    tile = random_tile(1600, 1200)
    grid = svc.embed_unit(tile)
    assert grid.shape[:2] == expected_cells(1600, 1200, 8)
    alone = svc.embed_unit(tile[:1024, :1024])
    inner = (slice(0, 64), slice(0, 64))  # well inside the first window's core
    cos = (grid[inner] * alone[inner]).sum(-1)
    assert cos.min() > 0.999


def test_overrides_and_feature_space(tiny_lm: LoadedModel) -> None:
    base = SimilarityService(tiny_lm)
    head = SimilarityService(tiny_lm, FeatureSpec(source='head_cls', fusion='concat'))
    assert head.feature_dim == 3 * 96 and head.feature_space != base.feature_space
    f16 = SimilarityService(tiny_lm, FeatureSpec(dtype='float16'))
    out = f16.embed(random_tile(64, 64))
    assert out.dtype == 'float16' and out.scale == 1
    assert not f16.feature_space.endswith('-int8') and base.feature_space.endswith('-int8')
    with pytest.raises(ValueError, match='profile'):
        SimilarityService(tiny_lm, FeatureSpec(projection='pca'))
    with pytest.raises(ValueError, match='out_stride'):
        SimilarityService(tiny_lm, FeatureSpec(out_stride=48))


def test_profile_through_settings(tiny_lm: LoadedModel, tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    proj = Projector.fit(rng.normal(size=(400, 288)), 'pca', dim=32)
    spec = FeatureSpec(fusion='concat', projection='pca')
    path = save_profile(tmp_path / 'p.npz', spec, proj, {'input_size': [800, 800]})
    settings = _settings(
        tiny_lm,
        services=('similarity',),
        similarity_profile=str(path),
        sim=SimilarityOverrides(out_stride=16),
        self_test=False,
    )
    client = TestClient(create_app(settings, lm=tiny_lm))
    h = client.get('/health').json()
    check_similarity_health(h)
    assert h['feature_dim'] == 32 and h['out_stride'] == 16
    assert h['features']['projector']['kind'] == 'pca'
    r = client.post('/embed', json={'image': encode_png(random_tile(100, 70))})
    assert (r.json()['height'], r.json()['width'], r.json()['dim']) == (7, 5, 32)


# ----------------------------------------------------------------- real models (GPU)
@needs_cuda
@needs_run(VITDET)
def test_vitdet_embed(load_run: Callable[..., LoadedModel], soda_patches: list) -> None:
    lm = load_run(VITDET)
    client = TestClient(create_app(_settings(lm, services=('similarity',)), lm=lm))
    h = client.get('/health').json()
    check_similarity_health(h)
    assert h['native_size'] == 800 and h['feature_dim'] == 128
    img = soda_patches[0][0]
    r = client.post('/embed', json={'image': encode_png(np.ascontiguousarray(img[:300]))})
    body = r.json()
    assert (body['height'], body['width']) == (38, 100)
    norms = np.linalg.norm(decode_grid(body), axis=-1)
    assert norms.min() > 0.95


@needs_cuda
@needs_run(VITDET)
@pytest.mark.parametrize('pad_mode', ['square', 'divisor'])
def test_vitdet_crop_alignment(
    load_run: Callable[..., LoadedModel], soda_patches: list, pad_mode: str
) -> None:
    """A crop's cells line up with the same cells of the whole patch.

    The ViT attends globally, so a cell's vector depends on the whole window (and on the
    padding of a short crop): agreement is high but not 1. What must hold is the grid
    alignment, i.e. the aligned offset agrees better than any one-cell shift.
    """
    lm = load_run(VITDET, pad_mode=pad_mode)
    svc = SimilarityService(lm)
    img = soda_patches[0][0]
    full = svc.embed_unit(img)
    y0, x0, h, w = 104, 200, 400, 480  # multiples of the stride
    crop = svc.embed_unit(np.ascontiguousarray(img[y0 : y0 + h, x0 : x0 + w]))
    m = 8  # cells; edge cells see a different context
    a = crop[m:-m, m:-m]
    cy, cx = y0 // 8 + m, x0 // 8 + m

    def agreement(dy: int, dx: int) -> float:
        b = full[cy + dy : cy + dy + a.shape[0], cx + dx : cx + dx + a.shape[1]]
        return float(np.median((a * b).sum(-1)))

    aligned = agreement(0, 0)
    shifted = [agreement(dy, dx) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    print(f'pad_mode={pad_mode}: aligned {aligned:.3f}, one-cell shifts {shifted}')
    assert aligned > max(shifted)
    assert aligned > 0.7


@needs_cuda
@pytest.mark.parametrize('run', [VITDET, DCFL], ids=['sepbn', 'dcfl'])
@pytest.mark.parametrize('source', ['backbone', 'head_cls', 'head_reg', 'head_cls@0'])
def test_real_sources(
    load_run: Callable[..., LoadedModel], soda_patches: list, run: Path, source: str
) -> None:
    if not (run / 'epoch_6.pth').exists():
        pytest.skip(f'no checkpoint in {run}')
    lm = load_run(run)
    fusion = 'concat' if source == 'backbone' else 'mean'
    svc = SimilarityService(lm, FeatureSpec(source=source, fusion=fusion))
    svc.self_test()
    out = svc.embed_unit(soda_patches[0][0][:256, :512])
    assert out.shape[:2] == (32, 64)


# ----------------------------------------------------------------- features per request
def _embed(client: TestClient, tile: np.ndarray, features: dict | None = None) -> dict:
    body: dict = {'image': encode_png(tile)}
    if features is not None:
        body['features'] = features
    r = client.post('/embed', json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_health_says_what_else_is_offered(tiny_client: TestClient) -> None:
    h = tiny_client.get('/health').json()
    assert {'feature_options', 'describe', 'fit'} <= set(h['capabilities'])
    offers = h['offers']
    by_name = {s['name']: s for s in offers['sources']}
    assert set(by_name) == {'backbone', 'neck', 'head_cls', 'head_reg'}
    # every level with what a grid of it costs: stride and channels
    assert [lv['stride'] for lv in by_name['neck']['levels']] == [8, 16, 32]
    assert [lv['channels'] for lv in by_name['head_cls']['levels']] == [96, 96, 96]
    assert [lv['channels'] for lv in by_name['backbone']['levels']] == [96, 192, 384]
    assert by_name['head_cls']['stacked_convs'] == 2
    assert offers['out_strides'] == [8, 16, 32]
    assert offers['default']['source'] == 'head_cls' and offers['fits'] == []
    assert offers['projections'] == ['none', 'center', 'pca']
    # what kind of network it is: a client explains the ingest scale from this
    assert offers['model']['head'] and offers['model']['backbone']
    assert offers['model']['patch_size'] is None, 'a CNN backbone has no patch'


def test_embed_reads_other_features_when_asked(tiny_client: TestClient) -> None:
    tile = random_tile(96, 160)
    plain = _embed(tiny_client, tile)
    health = tiny_client.get('/health').json()
    assert plain['feature_space'] == health['feature_space'], 'no features = the default'
    # naming the default's own features is the default too
    same = _embed(tiny_client, tile, {'source': 'head_cls', 'levels': [0], 'fusion': 'single'})
    assert same['feature_space'] == plain['feature_space'] and same['data'] == plain['data']

    neck = _embed(tiny_client, tile, {'source': 'neck'})
    assert (neck['height'], neck['width'], neck['dim']) == (12, 20, 96)
    assert neck['feature_space'] != plain['feature_space'] and neck['data'] != plain['data']
    backbone = _embed(tiny_client, tile, {'source': 'backbone'})
    assert backbone['dim'] == 96 + 192 + 384, 'its levels side by side'
    coarse = _embed(tiny_client, tile, {'source': 'head_cls', 'out_stride': 16})
    assert (coarse['height'], coarse['width'], coarse['stride']) == (6, 10, 16)
    both = _embed(tiny_client, tile, {'source': 'head_cls+head_reg'})
    assert both['dim'] == 192
    spaces = {plain['feature_space'], neck['feature_space'], backbone['feature_space']}
    assert len(spaces | {coarse['feature_space'], both['feature_space']}) == 5
    for out in (neck, backbone, coarse, both):
        norms = np.linalg.norm(decode_grid(out), axis=-1)
        assert 0.9 < norms.min() and norms.max() < 1.1


def test_describe_is_the_embed_without_the_embedding(tiny_client: TestClient) -> None:
    default = tiny_client.post('/describe', json={}).json()
    health = tiny_client.get('/health').json()
    assert default['is_default'] and default['feature_space'] == health['feature_space']
    assert default['cells_per_tile'] == 128 * 128
    assert default['bytes_per_tile'] == 128 * 128 * 96
    features = {'source': 'neck', 'fusion': 'concat', 'out_stride': 16}
    told = tiny_client.post('/describe', json={'features': features}).json()
    got = _embed(tiny_client, random_tile(64, 64), features)
    assert not told['is_default']
    assert told['feature_space'] == got['feature_space']
    assert (told['feature_dim'], told['out_stride']) == (got['dim'], got['stride']) == (288, 16)
    assert told['features']['levels'] is None and told['features']['fusion'] == 'concat'


@pytest.mark.parametrize(
    ('features', 'why'),
    [
        ({'source': 'transformer'}, 'unknown feature source'),
        ({'tap': 'neck'}, 'unknown feature option'),
        ({'source': 'neck', 'levels': [7]}, 'out of range'),
        ({'source': 'backbone', 'fusion': 'mean'}, 'equal channels'),
        ({'source': 'neck', 'out_stride': 48}, 'not a multiple'),
        ({'source': 'neck', 'projection': 'pca', 'dim': 16}, 'no PCA is fitted'),
        ({'source': 'neck', 'dim': 16}, 'needs projection=pca'),
    ],
)
def test_features_it_cannot_serve_are_refused_with_the_reason(
    tiny_client: TestClient, features: dict, why: str
) -> None:
    for path in ('/describe', '/embed'):
        body = {'features': features, 'image': encode_png(random_tile(32, 32))}
        r = tiny_client.post(path, json=body)
        assert r.status_code == 400, (path, r.text)
        assert why in r.json()['detail'], r.json()['detail']


def test_a_pca_is_fitted_from_the_clients_tiles_and_served_at_any_width(
    tiny_lm: LoadedModel, tmp_path: Path
) -> None:
    settings = _settings(
        tiny_lm, services=('similarity',), similarity_state_dir=str(tmp_path), self_test=False
    )
    client = TestClient(create_app(settings, lm=tiny_lm))
    neck = {'source': 'neck', 'fusion': 'concat'}
    tiles = [encode_png(random_tile(256, 256, seed=i)) for i in range(3)]
    # gathered in batches; too little is said, not fitted
    few = client.post('/fit', json={'features': neck, 'images': tiles[:1], 'finish': True})
    assert few.status_code == 400 and 'needs at least' in few.json()['detail']
    got = client.post('/fit', json={'features': neck, 'images': tiles[:2], 'reset': True})
    assert got.status_code == 200, got.text
    assert not got.json()['fitted'] and got.json()['n_images'] == 2
    done = client.post('/fit', json={'features': neck, 'images': tiles[2:], 'finish': True})
    assert done.status_code == 200, done.text
    fit = done.json()
    assert fit['fitted'] and fit['n_images'] == 3 and fit['max_dim'] == 288
    assert fit['n_vectors'] == 3 * 512
    assert 0 < fit['kept_variance']['16'] < fit['kept_variance']['64'] <= 1

    listed = client.get('/health').json()['offers']['fits']
    assert [f['key'] for f in listed] == [fit['key']] and listed[0]['origin'] == 'fit'
    assert client.get('/health').json()['offers']['fits_persist']

    tile = random_tile(64, 64, seed=9)
    wide = _embed(client, tile, {**neck, 'projection': 'pca', 'dim': 32})
    narrow = _embed(client, tile, {**neck, 'projection': 'pca', 'dim': 8})
    centred = _embed(client, tile, {**neck, 'projection': 'center'})
    assert (wide['dim'], narrow['dim'], centred['dim']) == (32, 8, 288)
    assert len({wide['feature_space'], narrow['feature_space'], centred['feature_space']}) == 3
    # the narrow one is the wide one's leading axes (then made unit length again)
    w, n = decode_grid(wide), decode_grid(narrow)
    lead = w[..., :8] / np.linalg.norm(w[..., :8], axis=-1, keepdims=True)
    assert np.abs(lead - n).max() < 0.05
    over = client.post('/describe', json={'features': {**neck, 'projection': 'pca', 'dim': 400}})
    assert over.status_code == 400 and 'wider than the fitted PCA' in over.json()['detail']

    # fitting it again is a new feature space: only when meant
    again = client.post('/fit', json={'features': neck, 'images': tiles, 'finish': True})
    assert again.status_code == 400 and 'already' in again.json()['detail']
    meant = client.post(
        '/fit',
        json={
            'features': neck,
            'images': tiles[:2],
            'reset': True,
            'finish': True,
            'replace': True,
        },
    )
    assert meant.status_code == 200 and meant.json()['digest'] != fit['digest']
    refit = _embed(client, tile, {**neck, 'projection': 'pca', 'dim': 32})
    assert refit['feature_space'] != wide['feature_space']

    # the state directory carries it over a restart, in the same space
    reborn = TestClient(create_app(settings, lm=tiny_lm))
    kept = reborn.get('/health').json()['offers']['fits']
    assert [f['digest'] for f in kept] == [meant.json()['digest']]
    after = _embed(reborn, tile, {**neck, 'projection': 'pca', 'dim': 32})
    assert after['feature_space'] == refit['feature_space'] and after['data'] == refit['data']


def test_a_profile_serves_its_source_at_narrower_widths(
    tiny_lm: LoadedModel, tmp_path: Path
) -> None:
    rng = np.random.default_rng(0)
    proj = Projector.fit(rng.normal(size=(400, 288)), 'pca', dim=32)
    spec = FeatureSpec(fusion='concat', projection='pca')
    path = save_profile(tmp_path / 'p.npz', spec, proj, {})
    settings = _settings(
        tiny_lm, services=('similarity',), similarity_profile=str(path), self_test=False
    )
    client = TestClient(create_app(settings, lm=tiny_lm))
    h = client.get('/health').json()
    assert h['feature_dim'] == 32 and h['offers']['fits'][0]['origin'] == 'profile'
    narrow = client.post('/describe', json={'features': {'dim': 8}}).json()
    assert narrow['feature_dim'] == 8 and narrow['feature_space'] != h['feature_space']
    off = client.post('/describe', json={'features': {'projection': 'none'}}).json()
    assert off['feature_dim'] == 288 and off['features']['projector'] is None


def test_sim_flags_read_their_own_source_its_natural_way(tiny_lm: LoadedModel) -> None:
    """``--sim-source head_cls`` used to mean the mean of every level (the neck's reading)."""

    def spec_of(**sim: object) -> FeatureSpec:
        settings = _settings(
            tiny_lm, services=('similarity',), sim=SimilarityOverrides(**sim), self_test=False
        )
        return build_services(settings, tiny_lm)[1].spec  # type: ignore[union-attr]

    head = spec_of(source='head_reg')
    assert (head.source, head.fusion, head.levels) == ('head_reg', 'single', (0,))
    neck = spec_of(source='neck')
    assert (neck.fusion, neck.levels) == ('mean', None)
    backbone = spec_of(source='backbone')
    assert (backbone.fusion, backbone.levels) == ('concat', None)
    # a flag that names no source changes only what it names
    coarse = spec_of(out_stride=16)
    assert (coarse.source, coarse.fusion, coarse.levels, coarse.out_stride) == (
        'head_cls',
        'single',
        (0,),
        16,
    )
    explicit = spec_of(source='head_cls', fusion='concat', levels='all')
    assert (explicit.fusion, explicit.levels) == ('concat', None)


def test_embed_reports_its_timing(tiny_client: TestClient) -> None:
    r = tiny_client.post('/embed', json={'image': encode_png(random_tile(64, 64))})
    assert 'embed;dur=' in r.headers['Server-Timing']
    timings = tiny_client.get('/health').json()['timings']
    assert timings['embed_requests'] >= 1 and timings['embed_ms_median'] > 0
