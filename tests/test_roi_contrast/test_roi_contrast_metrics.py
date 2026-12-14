# Copyright (c) OpenMMLab. All rights reserved.
"""Retrieval measures (mmrotate/roi_contrast/retrieval.py) against hand-worked cases."""

import math

import pytest
import torch
import torch.nn.functional as F

from mmrotate.roi_contrast import prototype_rows, retrieval_rows, summarise


def _toy() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Six boxes on a circle, one image each: classes 0 0 0 1 1 1 at the angles below."""
    angles = torch.tensor([0.0, 10, 100, 25, 112, 125]) * math.pi / 180
    vectors = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
    return vectors, torch.tensor([0, 0, 0, 1, 1, 1]), torch.arange(6)


def test_map_at_r_and_neighbours_by_hand() -> None:
    vectors, labels, images = _toy()
    rows = retrieval_rows(vectors, labels, images)
    # Query 0 (0 deg, class 0): ranking 10(0) 25(1) 100(0) 112(1) 125(1); R = 2.
    # Hits within the first 2: rank 1 only -> MAP@R = (1/1) / 2, R-Precision = 1/2.
    assert float(rows['map_r'][0]) == pytest.approx(0.5)
    assert float(rows['r_precision'][0]) == pytest.approx(0.5)
    assert float(rows['knn1'][0]) == 1.0
    # Query 3 (25 deg, class 1): ranking 10(0) 0(0) 100(0) 112(1) 125(1): nothing in 2.
    assert float(rows['map_r'][3]) == 0.0 and float(rows['knn1'][3]) == 0.0
    # Query 5 (125 deg, class 1): ranking 112(1) 100(0) 25(1) ...: (1/1) / 2.
    assert float(rows['map_r'][5]) == pytest.approx(0.5)
    # Five nearest of query 2 (100 deg, class 0): classes 1 1 1 0 0 -> the vote says 1.
    assert float(rows['knn5'][2]) == 0.0


def test_own_image_is_left_out_of_the_gallery() -> None:
    vectors, labels, _ = _toy()
    # Boxes 0 and 1 share an image: box 0's nearest is then 25 deg (class 1).
    images = torch.tensor([0, 0, 1, 2, 3, 4])
    rows = retrieval_rows(vectors, labels, images)
    assert float(rows['knn1'][0]) == 0.0
    # R counts the gallery only: one class-0 box is left for query 0, ranked 2nd.
    assert float(rows['map_r'][0]) == 0.0
    # A class whose boxes are all in one image has nothing to find: NaN, not 0.
    alone = retrieval_rows(vectors, labels, torch.tensor([0, 0, 0, 1, 2, 3]))
    assert torch.isnan(alone['map_r'][:3]).all() and not torch.isnan(alone['map_r'][3:]).any()


def test_loose_queries_search_the_clean_gallery() -> None:
    vectors, labels, images = _toy()
    loose = vectors.clone()
    loose[0] = vectors[5]  # box 0 redrawn so badly that it looks like box 5 (class 1)
    rows = retrieval_rows(vectors, labels, images, queries=loose)
    assert float(rows['knn1'][0]) == 0.0  # its neighbours are class 1 now
    assert torch.equal(rows['knn1'][1:], retrieval_rows(vectors, labels, images)['knn1'][1:])


def test_prototypes_by_fold() -> None:
    torch.manual_seed(0)
    centres = F.normalize(torch.randn(3, 16), dim=1)
    labels = torch.arange(3).repeat_interleave(20)
    vectors = F.normalize(centres[labels] + 0.05 * torch.randn(60, 16), dim=1)
    images = torch.arange(60)
    rows = prototype_rows(vectors, labels, images)
    assert (rows['proto1'] == 1).all() and (rows['proto3'] == 1).all()
    assert (retrieval_rows(vectors, labels, images)['knn5'] == 1).all()
    # A class with fewer examples than a prototype needs is not scored.
    labels[:18] = 3  # class 0 keeps 2 boxes
    rows = prototype_rows(vectors, labels, images)
    assert torch.isnan(rows['proto1'][18:20]).all() and (rows['proto1'][20:] == 1).all()


def test_summarise_splits_seen_and_novel() -> None:
    torch.manual_seed(0)
    centres = F.normalize(torch.randn(4, 16), dim=1)
    labels = torch.arange(4).repeat_interleave(15)
    noise = torch.tensor([0.02, 0.02, 0.02, 3.0])[labels][:, None]  # class 3 is a blur
    vectors = F.normalize(centres[labels] + noise * torch.randn(60, 16), dim=1)
    sizes = torch.linspace(8, 40, 60)
    out = summarise(vectors, labels, torch.arange(60), sizes, loose=vectors, novel=(3,))
    assert out['seen_knn1'] == 1.0 and out['novel_knn1'] < 0.9
    assert out['knn1'] == pytest.approx((3 * out['seen_knn1'] + out['novel_knn1']) / 4)
    assert out['loose_cos'] == pytest.approx(1.0) and out['loose_knn1'] == out['knn1']
    assert {'knn1_size<16', 'knn1_size16-32', 'knn1_size>=32'} <= set(out)
    assert out['boxes'] == 60 and out['class3_n'] == 15 and out['cos_same'] > out['cos_other']
