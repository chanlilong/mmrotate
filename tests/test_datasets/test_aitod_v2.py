# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp

import pytest

from mmrotate.datasets import AITODv2Dataset
from mmrotate.datasets.aitod.aitod_v2 import png_size, yolo_to_qbox

ROOT = 'tests/data/aitod_v2/'
LABELLED = '0000001__0_0'


def build(**kwargs: object) -> AITODv2Dataset:
    args = dict(
        data_root=ROOT,
        ann_file='labels/train/',
        data_prefix=dict(img_path='images/train/'),
        pipeline=[],
    )
    args.update(kwargs)
    dataset = AITODv2Dataset(**args)
    dataset.full_init()
    return dataset


def test_png_size_and_qbox() -> None:
    assert png_size(osp.join(ROOT, 'images/train', f'{LABELLED}.png')) == (40, 30)
    assert yolo_to_qbox(0.5, 0.5, 0.25, 0.2, 40, 30) == pytest.approx(
        [15, 12, 25, 12, 25, 18, 15, 18]
    )
    with pytest.raises(ValueError):
        png_size(__file__)


def test_load_yolo_labels() -> None:
    dataset = build()
    # the unlabelled image is kept (background) without filter_empty_gt
    assert len(dataset) == 2
    info = next(
        dataset.get_data_info(i) for i in range(2) if dataset.get_data_info(i)['img_id'] == LABELLED
    )
    assert info['file_name'] == f'{LABELLED}.png'
    assert (info['width'], info['height']) == (40, 30)
    # the zero-width row is dropped
    assert [o['bbox_label'] for o in info['instances']] == [5, 6]
    assert info['instances'][0]['bbox'] == pytest.approx([15, 12, 25, 12, 25, 18, 15, 18])
    assert all(o['ignore_flag'] == 0 for o in info['instances'])
    assert dataset.metainfo['classes'][5] == 'vehicle'


def test_filter_empty_and_fixed_size() -> None:
    dataset = build(filter_cfg=dict(filter_empty_gt=True), img_size=(80, 60))
    assert len(dataset) == 1
    info = dataset.get_data_info(0)
    assert info['instances'][0]['bbox'] == pytest.approx([30, 24, 50, 24, 50, 36, 30, 36])
    # test mode keeps every image
    assert len(build(filter_cfg=dict(filter_empty_gt=True), test_mode=True)) == 2


def test_min_size_and_images_only() -> None:
    info = build(min_size=3.0).get_data_info(0)
    sizes = {i['bbox_label'] for i in info['instances']}
    assert 6 not in sizes  # 2 x 3 px box
    images_only = build(ann_file='')
    assert len(images_only) == 2
    assert images_only.get_data_info(0)['instances'][0]['bbox'] == []
