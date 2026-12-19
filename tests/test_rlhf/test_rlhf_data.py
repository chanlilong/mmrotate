# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for the preference dataset, unviewed masks, safe rotation, and pack transform (CPU)."""

import json
from pathlib import Path

import mmcv
import numpy as np
import pytest
import torch
from mmdet.datasets.transforms import PackDetInputs

from mmrotate.registry import DATASETS
from mmrotate.rlhf import LoadUnviewedMask, PackPrefDetInputs, PrefRotate
from mmrotate.rlhf.schema import (
    KIND_DELETED,
    KIND_IGNORE,
    PAIR_ADD,
    PAIR_DELETE,
    PAIR_EDIT,
    PAIR_RELABEL,
    ROLE_FINAL,
    ROLE_IGNORE,
    ROLE_REJECTED,
)
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.utils import register_all_modules

CLASSES = ('airplane', 'helicopter', 'small-vehicle', 'large-vehicle')
SIZE = 64


def _poly(cx: float, cy: float, w: float = 16.0, h: float = 8.0) -> list[float]:
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def _write(tmp_path: Path, with_viewport: bool = False) -> Path:
    a, b = _poly(20, 20), _poly(44, 40)
    record: dict[str, object] = dict(
        file_name='tile.jpg',
        reviewed_classes=['small-vehicle', 'large-vehicle'],
        final_instances=[
            dict(id='a', poly=a, label='small-vehicle'),
            dict(id='b', poly=b, label='large-vehicle'),
        ],
        ignore_instances=[dict(poly=_poly(12, 52))],
        pairs=[
            dict(
                type='edit',
                weight=1.0,
                zoom_edit=2.5,
                chosen='a',
                chosen_label='small-vehicle',
                rejected=dict(poly=_poly(23, 21), label='small-vehicle'),
            ),
            *[
                dict(
                    type='delete',
                    weight=0.5,
                    chosen=None,
                    rejected=dict(poly=_poly(50, 12), label=c),
                )
                for c in ('small-vehicle', 'large-vehicle')
            ],
            dict(type='add', weight=1.0, chosen='b', chosen_label='large-vehicle', rejected=None),
            dict(
                type='relabel',
                weight=1.0,
                chosen='b',
                chosen_label='large-vehicle',
                rejected=dict(poly=b, label='small-vehicle'),
            ),
        ],
    )
    if with_viewport:
        # Left half viewed (x in [0, 32]), right half unviewed (x in [33, 63])
        record['viewport_coverage'] = [
            dict(poly=[[0, 0], [32, 0], [32, 64], [0, 64]], max_zoom=2.0, dwell_s=5.0),
            # Too brief dwell -> stays unviewed
            dict(poly=[[32, 0], [64, 0], [64, 32], [32, 32]], max_zoom=2.0, dwell_s=0.1),
        ]
    (tmp_path / 'images').mkdir(exist_ok=True)
    mmcv.imwrite(np.zeros((SIZE, SIZE, 3), dtype=np.uint8), str(tmp_path / 'images' / 'tile.jpg'))
    path = tmp_path / 'pref.json'
    path.write_text(json.dumps(dict(metainfo={}, data_list=[record])))
    return path


def _dataset(
    tmp_path: Path, flip: float = 0.0, with_viewport: bool = False, **kwargs: object
) -> object:
    register_all_modules()
    pipeline = [
        dict(type='mmdet.LoadImageFromFile'),
        dict(type='LoadUnviewedMask', min_dwell_s=0.5),
        dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
        dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),
        dict(type='mmdet.RandomFlip', prob=flip, direction='horizontal'),
        dict(type='PackPrefDetInputs'),
    ]
    return DATASETS.build(
        dict(
            type='PrefDOTADataset',
            ann_file=str(_write(tmp_path, with_viewport=with_viewport)),
            data_prefix=dict(img_path=str(tmp_path / 'images')),
            metainfo=dict(classes=CLASSES),
            pipeline=pipeline,
            **kwargs,
        )
    )


def test_dataset_records(tmp_path: Path) -> None:
    info = _dataset(tmp_path).get_data_info(0)
    assert info['img_path'].endswith('images/tile.jpg') and info['img_id'] == 'tile'
    pref = info['pref']
    assert pref['role'] == [ROLE_FINAL] * 2 + [ROLE_IGNORE] + [ROLE_REJECTED] * 3
    assert [i['ignore_flag'] for i in info['instances']] == [0, 0, 1, 1, 1, 1]
    assert pref['reviewed_classes'] == [2, 3]
    pairs = pref['pairs']
    assert [p['type'] for p in pairs] == [
        PAIR_EDIT,
        PAIR_DELETE,
        PAIR_DELETE,
        PAIR_ADD,
        PAIR_RELABEL,
    ]
    assert [p['chosen'] for p in pairs] == [0, -1, -1, 1, 1]
    assert [p['rejected'] for p in pairs] == [3, 4, 4, -1, 5]
    assert [p['rejected_label'] for p in pairs] == [2, 2, 3, -1, 2]
    assert pairs[0]['zoom_edit'] == pytest.approx(2.5)
    assert pairs[1]['zoom_edit'] == 0.0


def test_type_weights(tmp_path: Path) -> None:
    pairs = _dataset(tmp_path, type_weights=dict(delete=0.0, edit=2.0)).get_data_info(0)['pref'][
        'pairs'
    ]
    assert [p['type'] for p in pairs] == [PAIR_EDIT, PAIR_ADD, PAIR_RELABEL]
    assert pairs[0]['weight'] == 2.0


@pytest.mark.parametrize('flip', [0.0, 1.0])
def test_pack_splits_boxes_and_keeps_pairs_together(tmp_path: Path, flip: float) -> None:
    sample = _dataset(tmp_path, flip=flip, with_viewport=True)[0]['data_samples']

    def x(cx: float) -> float:
        return SIZE - cx if flip else cx

    gt = sample.gt_instances
    assert torch.allclose(gt.bboxes.tensor[:, 0], torch.tensor([x(20.0), x(44.0)]), atol=1e-3)
    assert gt.labels.tolist() == [2, 3]
    ignored = sample.ignored_instances
    assert ignored.kinds.tolist() == [KIND_IGNORE, KIND_DELETED]
    assert torch.allclose(ignored.bboxes.tensor[:, 0], torch.tensor([x(12.0), x(50.0)]), atol=1e-3)

    table = sample.pref_instances
    assert len(table) == 5
    assert table.chosen_inds.tolist() == [0, -1, -1, 1, 1]
    assert table.weights.tolist() == [1.0, 0.5, 0.5, 1.0, 1.0]
    assert table.zoom_edit.tolist() == [2.5, 0.0, 0.0, 0.0, 0.0]
    assert table.chosen_labels.tolist() == [2, -1, -1, 3, 3]
    assert torch.equal(table.chosen_bboxes[0], gt.bboxes.tensor[0])
    assert torch.equal(table.chosen_bboxes[3], gt.bboxes.tensor[1])
    assert table.chosen_bboxes[1].abs().sum() == 0 and table.rejected_bboxes[3].abs().sum() == 0
    assert table.rejected_bboxes[0, 0].item() == pytest.approx(x(23.0), abs=1e-3)
    assert torch.allclose(table.rejected_bboxes[4], gt.bboxes.tensor[1])
    assert sample.reviewed_classes == (2, 3)

    # Spatial unviewed_mask follows horizontal flip identically to the image
    u_mask = sample.unviewed_mask.data[0]
    assert u_mask.shape == (SIZE, SIZE)
    if flip == 0.0:
        assert u_mask[10, 10].item() == 0 and u_mask[10, 50].item() == 1
    else:
        assert u_mask[10, 10].item() == 1 and u_mask[10, 50].item() == 0


def test_pref_rotate_keeps_pairs_synchronized_and_drops_oob_pairs() -> None:
    """Bug 10 fix: PrefRotate filters OOB boxes and updates pref indices cleanly."""
    # Box 0 near center (stays inside after 45 deg rotation), Box 1 in extreme corner (leaves)
    boxes = RotatedBoxes(
        torch.tensor(
            [
                [32.0, 32.0, 10.0, 6.0, 0.0],  # 0: final, stays inside
                [34.0, 32.0, 10.0, 6.0, 0.0],  # 1: rejected partner of 0, stays inside
                [2.0, 2.0, 6.0, 4.0, 0.0],  # 2: final in corner -> rotates out of bounds
            ]
        )
    )
    results = dict(
        img=np.zeros((SIZE, SIZE, 3), dtype=np.uint8),
        img_shape=(SIZE, SIZE),
        gt_bboxes=boxes,
        gt_bboxes_labels=np.array([1, 1, 2]),
        gt_ignore_flags=np.array([False, True, False]),
        gt_seg_map=np.zeros((SIZE, SIZE), dtype=np.uint8),
        _unviewed_seg_map=True,
        pref=dict(
            role=[ROLE_FINAL, ROLE_REJECTED, ROLE_FINAL],
            pairs=[
                dict(
                    type=PAIR_EDIT,
                    chosen=0,
                    rejected=1,
                    chosen_label=1,
                    rejected_label=1,
                    weight=1.0,
                    zoom_edit=2.0,
                ),
                dict(
                    type=PAIR_ADD,
                    chosen=2,
                    rejected=-1,
                    chosen_label=2,
                    rejected_label=-1,
                    weight=1.0,
                    zoom_edit=0.0,
                ),
            ],
            reviewed_classes=[1, 2],
        ),
    )
    rotated = PrefRotate(rotate_angle=45).transform(results)
    packed = PackPrefDetInputs().transform(rotated)
    sample = packed['data_samples']
    # Corner box rotated out of bounds -> its add pair was cleanly dropped; edit pair survived
    assert len(sample.gt_instances) == 1
    assert len(sample.pref_instances) == 1
    assert sample.pref_instances.types.tolist() == [PAIR_EDIT]
    assert sample.pref_instances.chosen_inds.tolist() == [0]
    # Rotated-in corners of unviewed_mask are marked unviewed (1)
    assert sample.unviewed_mask.data[0, 0, 0].item() == 1
    assert sample.unviewed_mask.data[0, SIZE // 2, SIZE // 2].item() == 0


def test_load_unviewed_mask_from_png_and_polygons(tmp_path: Path) -> None:
    mask_img = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask_img[:16, :16] = 255
    mask_path = tmp_path / 'mask.png'
    mmcv.imwrite(mask_img, str(mask_path))

    res_png = LoadUnviewedMask().transform(
        dict(img_shape=(SIZE, SIZE), pref=dict(unviewed_mask_path=str(mask_path)))
    )
    assert res_png['_unviewed_seg_map'] is True
    assert res_png['gt_seg_map'][5, 5] == 1 and res_png['gt_seg_map'][40, 40] == 0

    res_poly = LoadUnviewedMask().transform(
        dict(
            img_shape=(SIZE, SIZE),
            pref=dict(unviewed_polygons=[dict(poly=[[40, 40], [60, 40], [60, 60], [40, 60]])]),
        )
    )
    assert res_poly['gt_seg_map'][50, 50] == 1 and res_poly['gt_seg_map'][10, 10] == 0


def test_pack_without_pref_is_the_stock_pack() -> None:
    results = dict(
        img=np.zeros((SIZE, SIZE, 3), dtype=np.uint8),
        img_shape=(SIZE, SIZE),
        gt_bboxes=RotatedBoxes(torch.tensor([[20.0, 20, 16, 8, 0.0]])),
        gt_bboxes_labels=np.array([1]),
        gt_ignore_flags=np.array([False]),
    )
    ours = PackPrefDetInputs().transform(dict(results))['data_samples']
    stock = PackDetInputs().transform(dict(results))['data_samples']
    assert 'pref_instances' not in ours
    assert torch.equal(ours.gt_instances.bboxes.tensor, stock.gt_instances.bboxes.tensor)


def test_pack_refuses_a_pipeline_that_dropped_boxes() -> None:
    results = dict(
        img=np.zeros((SIZE, SIZE, 3), dtype=np.uint8),
        gt_bboxes=RotatedBoxes(torch.tensor([[20.0, 20, 16, 8, 0.0]])),
        gt_bboxes_labels=np.array([1]),
        gt_ignore_flags=np.array([False]),
        pref=dict(role=[ROLE_FINAL, ROLE_REJECTED], pairs=[], reviewed_classes=None),
    )
    with pytest.raises(AssertionError, match='dropped or added boxes'):
        PackPrefDetInputs().transform(results)


def test_holdout_dataset(tmp_path: Path) -> None:
    register_all_modules()
    ann = tmp_path / 'annfiles'
    ann.mkdir()
    line = '1 1 9 1 9 5 1 5 small-vehicle 0\n'
    for stem in ('00012__800__0___0', '00012__800__650___0', '00013__800__0___0'):
        (ann / f'{stem}.txt').write_text(line)
    cfg = dict(
        type='HoldoutDOTADataset',
        ann_file=str(ann),
        data_prefix=dict(img_path=str(tmp_path)),
        metainfo=dict(classes=CLASSES),
        img_suffix='jpg',
        pipeline=[],
    )
    assert len(DATASETS.build(dict(cfg))) == 3
    kept = DATASETS.build(dict(cfg, exclude_img_prefixes=['00012__']))
    assert [kept.get_data_info(i)['img_id'] for i in range(len(kept))] == ['00013__800__0___0']
