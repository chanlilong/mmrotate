# Copyright (c) OpenMMLab. All rights reserved.
"""The ``embed`` feature source: a model's own dense embedding (mmrotate.roi_contrast).

CPU, on a randomly initialised rotated_rtmdet_tiny wrapped as a RoIContrastDetector.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from api_test_utils import TINY_CONFIG, check_similarity_health, random_tile
from mmengine.config import Config

from api.features import (
    FeatureExtractor,
    FeatureSpec,
    batch_inputs,
    default_spec,
    embed_info,
    natural_reading,
)
from api.model import LoadedModel, load
from api.similarity import NotOfferedError, SimilarityService
from mmrotate.roi_contrast import RotatedRoIGeM, wrap_pretrain_config


@pytest.fixture(scope='module')
def embed_lm(tmp_path_factory: pytest.TempPathFactory) -> LoadedModel:
    torch.manual_seed(0)
    cfg = wrap_pretrain_config(
        Config.fromfile(TINY_CONFIG), embed_head=dict(out_channels=48, pool_strides=[8, 16])
    )
    path = Path(tmp_path_factory.mktemp('embed')) / 'tiny_roi_contrast.py'
    cfg.dump(str(path))
    return load(str(path), None, device='cpu')


def test_plain_models_do_not_offer_it(tiny_lm: LoadedModel) -> None:
    assert embed_info(tiny_lm.model) is None
    assert default_spec(tiny_lm.model).source == 'head_cls'
    svc = SimilarityService(tiny_lm)
    assert 'embed' not in [s['name'] for s in svc.offers()['sources']]
    inputs = batch_inputs(tiny_lm.model, [random_tile(64, 64)])
    with pytest.raises(ValueError, match='no dense embedding head'):
        FeatureExtractor(tiny_lm.model).capture(inputs, [('embed', None)])
    with pytest.raises(NotOfferedError):
        svc.variant({'source': 'embed'})


def test_a_model_that_has_one_offers_it(embed_lm: LoadedModel) -> None:
    model = embed_lm.model
    assert type(model).__name__ == 'RoIContrastDetector'
    info = embed_info(model)
    assert info['trained_out_strides'] == [8, 16] and info['default_out_stride'] == 8
    # Offered, not the default: the measured map ranked boxes worse than head_cls level 0.
    spec = default_spec(model)
    assert (spec.source, spec.fusion, spec.levels) == ('head_cls', 'single', (0,))
    assert natural_reading('embed') == {'levels': (0,), 'fusion': 'single'}
    svc = SimilarityService(embed_lm)
    health = svc.health().model_dump()
    check_similarity_health(health)
    asked = svc.describe({'source': 'embed', 'out_stride': 8})
    assert asked.feature_dim == 48 and asked.out_stride == 8
    entry = {s['name']: s for s in health['offers']['sources']}['embed']
    assert entry['levels'] == [{'index': 0, 'stride': 8, 'channels': 48}]
    # What a client that pools boxes off the grid needs to pool as training did.
    assert entry['trained_out_strides'] == [8, 16]
    assert entry['box_pooling'] == {'type': 'gem', 'p': 3.0, 'roi_size': 7, 'sampling_ratio': 2}
    # The detector's other sources are still there.
    assert {'backbone', 'neck', 'head_cls', 'head_reg'} <= set(
        s['name'] for s in health['offers']['sources']
    )


def test_grid_is_what_training_pools_from(embed_lm: LoadedModel) -> None:
    """``/embed`` cells are ``grid_cells`` of the model's dense map, at every trained stride,
    and a box pooled off the served grid is the box vector the head computes."""
    model, head = embed_lm.model, embed_lm.model.embed_head
    svc = SimilarityService(embed_lm)
    tile = random_tile(256, 320)
    inputs = batch_inputs(model, [embed_lm.window_image(tile)])
    with torch.inference_mode():
        (dense,) = model.embed_maps(inputs)
    rois = torch.tensor([[0, 100.0, 80, 40, 24, 0.5], [0, 200.0, 150, 30, 30, -0.9]])
    pool = RotatedRoIGeM()
    for stride in (8, 16):
        # qgis_annotations asks for an unknown source as "every level, side by side".
        variant = svc.variant(
            {'source': 'embed', 'levels': None, 'fusion': 'concat', 'out_stride': stride}
        )
        grid = svc.embed_unit(tile, variant)
        assert grid.shape == (256 // stride, 320 // stride, 48)
        assert grid.min() >= 0 and np.allclose(np.linalg.norm(grid, axis=-1), 1, atol=1e-4)
        want = head.embed_boxes(dense, rois, stride)
        served = torch.from_numpy(grid).permute(2, 0, 1)[None]
        got = pool(served, rois, stride)
        assert torch.allclose(got, want, atol=1e-4)
    answer = svc.embed(tile, svc.variant({'source': 'embed', 'out_stride': 8}))
    assert (answer.stride, answer.dim, answer.dtype) == (8, 48, 'int8')


def test_feature_space_follows_the_stride(embed_lm: LoadedModel) -> None:
    svc = SimilarityService(embed_lm)
    fine = svc.describe({'source': 'embed', 'out_stride': 8})
    coarse = svc.describe({'source': 'embed', 'out_stride': 16})
    assert fine.feature_space != coarse.feature_space
    assert fine.feature_space != svc.health().feature_space  # the default is head_cls
    flagged = SimilarityService(
        embed_lm, FeatureSpec(source='embed', fusion='single', levels=(0,), out_stride=8)
    )
    assert flagged.health().feature_space == fine.feature_space  # a flag makes it the default
