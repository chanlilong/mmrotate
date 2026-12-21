# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for the parquet preference dataset, unviewed masks, safe rotation, and pack transform."""

import json
from pathlib import Path

import mmcv
import numpy as np
import pytest
import torch
from mmdet.datasets.transforms import PackDetInputs
from mmengine.dataset import Compose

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
from mmrotate.rlhf.telemetry import POLY_KEYS, build_pref_instances, convert_telemetry
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.utils import register_all_modules

CLASSES = ('airplane', 'helicopter', 'small-vehicle', 'large-vehicle')
CLASS_MAP = {'vehicle': ['small-vehicle', 'large-vehicle']}
SIZE = 64


def _poly(cx: float, cy: float, w: float = 16.0, h: float = 8.0) -> list[float]:
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def _row(
    set_: str,
    rlhf_label: str,
    ann_id: int,
    class_name: str,
    poly: list[float],
    partner_id: float | None = None,
    iou: float | None = None,
    score: float | None = 0.7,
    zoom_edit: float | None = None,
    status: str = 'done',
    viewport_coverage: str | None = None,
) -> dict[str, object]:
    row: dict[str, object] = dict(
        set=set_,
        rlhf_label=rlhf_label,
        det_job=1,
        annotation_id=ann_id,
        image_path='/data/images/tile.jpg',
        class_name=class_name,
        partner_id=partner_id,
        iou=iou,
        score=score,
        shown=True,
        status=status,
        zoom_edit=zoom_edit,
    )
    if viewport_coverage is not None:
        row['viewport_coverage'] = viewport_coverage
    row.update(dict(zip(POLY_KEYS, poly, strict=True)))
    return row


def _sample_rows(with_viewport: bool = False) -> list[dict[str, object]]:
    a, b, c = _poly(20, 20), _poly(44, 40), _poly(28, 50)
    viewport_json: str | None = None
    if with_viewport:
        # Left half viewed (x in [0, 32]), right half unviewed (x in [33, 63])
        viewport_json = json.dumps(
            [
                dict(poly=[[0, 0], [32, 0], [32, 64], [0, 64]], max_zoom=2.0, dwell_s=5.0),
                # Too brief dwell -> stays unviewed
                dict(poly=[[32, 0], [64, 0], [64, 32], [32, 32]], max_zoom=2.0, dwell_s=0.1),
            ]
        )

    return [
        # 1: edit pair (approved small-vehicle/car, AI shifted box, zoom_edit=2.5)
        _row(
            'approved',
            'tp_corrected',
            1,
            'small-vehicle/car',
            a,
            partner_id=1.0,
            viewport_coverage=viewport_json,
        ),
        _row(
            'ai',
            'tp_corrected',
            1,
            'vehicle',
            _poly(23, 21),
            partner_id=1.0,
            zoom_edit=2.5,
            viewport_coverage=viewport_json,
        ),
        # 2: relabel pair (same geometry, AI called it small-vehicle, human approved large-vehicle)
        _row(
            'approved',
            'tp_corrected',
            2,
            'large-vehicle',
            b,
            partner_id=2.0,
            iou=1.0,
            viewport_coverage=viewport_json,
        ),
        _row(
            'ai',
            'tp_corrected',
            2,
            'small-vehicle',
            b,
            partner_id=2.0,
            iou=1.0,
            viewport_coverage=viewport_json,
        ),
        # 3: add pair (human-drawn fn not proposed by any AI job)
        _row(
            'approved',
            'fn',
            3,
            'large-vehicle',
            c,
            viewport_coverage=viewport_json,
        ),
        # 4: ignore box (unresolved AI proposal)
        _row(
            'ai',
            'unresolved',
            4,
            'vehicle',
            _poly(12, 52),
            status='pending',
            viewport_coverage=viewport_json,
        ),
        # 5: deleted AI box spanning 2 dataset classes -> 2 delete pairs sharing weight 0.5
        _row(
            'ai',
            'fp',
            5,
            'vehicle',
            _poly(50, 12),
            status='deleted',
            viewport_coverage=viewport_json,
        ),
    ]


def _write_parquet(tmp_path: Path, with_viewport: bool = False) -> Path:
    pa = pytest.importorskip('pyarrow')
    pq = pytest.importorskip('pyarrow.parquet')
    rows = _sample_rows(with_viewport=with_viewport)
    (tmp_path / 'images').mkdir(exist_ok=True)
    mmcv.imwrite(np.zeros((SIZE, SIZE, 3), dtype=np.uint8), str(tmp_path / 'images' / 'tile.jpg'))
    path = tmp_path / 'telemetry.parquet'
    pq.write_table(pa.Table.from_pylist(rows), path)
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
            ann_file=str(_write_parquet(tmp_path, with_viewport=with_viewport)),
            data_prefix=dict(img_path=str(tmp_path / 'images')),
            metainfo=dict(classes=CLASSES),
            class_map=CLASS_MAP,
            pipeline=pipeline,
            **kwargs,
        )
    )


def test_dataset_records(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    info = ds.get_data_info(0)
    assert info['img_path'].endswith('images/tile.jpg') and info['img_id'] == 'tile'
    assert ds.telemetry_stats['images'] == 1
    assert ds.telemetry_stats['edit'] == 1 and ds.telemetry_stats['relabel'] == 1
    assert ds.telemetry_stats['delete'] == 2 and ds.telemetry_stats['add'] == 1

    pref = info['pref']
    assert pref['role'] == [ROLE_FINAL] * 3 + [ROLE_IGNORE] + [ROLE_REJECTED] * 3
    assert [i['ignore_flag'] for i in info['instances']] == [0, 0, 0, 1, 1, 1, 1]
    assert pref['reviewed_classes'] == [2, 3]
    pairs = pref['pairs']
    assert [p['type'] for p in pairs] == [
        PAIR_EDIT,
        PAIR_RELABEL,
        PAIR_DELETE,
        PAIR_DELETE,
        PAIR_ADD,
    ]
    assert [p['chosen'] for p in pairs] == [0, 1, -1, -1, 2]
    assert [p['rejected'] for p in pairs] == [4, 5, 6, 6, -1]
    assert [p['rejected_label'] for p in pairs] == [2, 2, 2, 3, -1]
    assert pairs[0]['zoom_edit'] == pytest.approx(2.5)
    assert pairs[2]['zoom_edit'] == 0.0


def test_build_pref_instances_pipeline_in_memory(tmp_path: Path) -> None:
    """Custom dataloaders can call convert_telemetry + build_pref_instances directly."""
    register_all_modules()
    (tmp_path / 'images').mkdir(exist_ok=True)
    img_path = tmp_path / 'images' / 'tile.jpg'
    mmcv.imwrite(np.zeros((SIZE, SIZE, 3), dtype=np.uint8), str(img_path))

    converted = convert_telemetry(
        _sample_rows(with_viewport=True), classes=CLASSES, class_map=CLASS_MAP
    )
    (rec,) = converted['data_list']
    cls_map = {c: i for i, c in enumerate(CLASSES)}
    instances, pref = build_pref_instances(rec, cls_map=cls_map)

    pipeline = Compose(
        [
            dict(type='mmdet.LoadImageFromFile'),
            dict(type='LoadUnviewedMask', min_dwell_s=0.5),
            dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
            dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),
            dict(type='mmdet.RandomFlip', prob=1.0, direction='horizontal'),
            dict(type='PackPrefDetInputs'),
        ]
    )
    sample = pipeline(
        dict(
            img_id='tile',
            file_name='tile.jpg',
            img_path=str(img_path),
            instances=instances,
            pref=pref,
        )
    )['data_samples']
    assert len(sample.gt_instances) == 3
    assert sample.pref_instances.types.tolist() == [
        PAIR_EDIT,
        PAIR_RELABEL,
        PAIR_DELETE,
        PAIR_DELETE,
        PAIR_ADD,
    ]
    assert sample.pref_instances.zoom_edit[0].item() == pytest.approx(2.5)
    assert sample.unviewed_mask.data[0, 10, 10].item() == 1
    assert sample.unviewed_mask.data[0, 10, 50].item() == 0


def test_dataset_rejects_non_parquet(tmp_path: Path) -> None:
    register_all_modules()
    bad = tmp_path / 'pref.json'
    bad.write_text('{}')
    with pytest.raises(ValueError, match=r'only loads \.parquet'):
        DATASETS.build(
            dict(
                type='PrefDOTADataset',
                ann_file=str(bad),
                data_prefix=dict(img_path=str(tmp_path)),
                metainfo=dict(classes=CLASSES),
                pipeline=[],
            )
        )


def test_type_weights(tmp_path: Path) -> None:
    pairs = _dataset(tmp_path, type_weights=dict(delete=0.0, edit=2.0)).get_data_info(0)['pref'][
        'pairs'
    ]
    assert [p['type'] for p in pairs] == [PAIR_EDIT, PAIR_RELABEL, PAIR_ADD]
    assert pairs[0]['weight'] == 2.0


@pytest.mark.parametrize('flip', [0.0, 1.0])
def test_pack_splits_boxes_and_keeps_pairs_together(tmp_path: Path, flip: float) -> None:
    sample = _dataset(tmp_path, flip=flip, with_viewport=True)[0]['data_samples']

    def x(cx: float) -> float:
        return SIZE - cx if flip else cx

    gt = sample.gt_instances
    assert torch.allclose(
        gt.bboxes.tensor[:, 0], torch.tensor([x(20.0), x(44.0), x(28.0)]), atol=1e-3
    )
    assert gt.labels.tolist() == [2, 3, 3]
    ignored = sample.ignored_instances
    assert ignored.kinds.tolist() == [KIND_IGNORE, KIND_DELETED]
    assert torch.allclose(ignored.bboxes.tensor[:, 0], torch.tensor([x(12.0), x(50.0)]), atol=1e-3)

    table = sample.pref_instances
    assert len(table) == 5
    assert table.types.tolist() == [PAIR_EDIT, PAIR_RELABEL, PAIR_DELETE, PAIR_DELETE, PAIR_ADD]
    assert table.chosen_inds.tolist() == [0, 1, -1, -1, 2]
    assert table.weights.tolist() == [1.0, 1.0, 0.5, 0.5, 1.0]
    assert table.zoom_edit.tolist() == [2.5, 0.0, 0.0, 0.0, 0.0]
    assert table.chosen_labels.tolist() == [2, 3, -1, -1, 3]
    assert torch.equal(table.chosen_bboxes[0], gt.bboxes.tensor[0])
    assert torch.equal(table.chosen_bboxes[1], gt.bboxes.tensor[1])
    assert torch.equal(table.chosen_bboxes[4], gt.bboxes.tensor[2])
    assert table.chosen_bboxes[2].abs().sum() == 0 and table.rejected_bboxes[4].abs().sum() == 0
    assert table.rejected_bboxes[0, 0].item() == pytest.approx(x(23.0), abs=1e-3)
    assert torch.allclose(table.rejected_bboxes[1], gt.bboxes.tensor[1])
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

    # Viewport entries with JSON null (None) dwell_s / max_zoom or cell-window fallback
    res_null = LoadUnviewedMask(min_dwell_s=0.5, min_zoom=0.0).transform(
        dict(
            img_shape=(SIZE, SIZE),
            pref=dict(
                viewport_coverage=[
                    dict(poly=[[0, 0], [32, 0], [32, 64], [0, 64]], max_zoom=None, dwell_s=None),
                    dict(poly=[[32, 0], [64, 0], [64, 32], [32, 32]], source='cell'),
                ]
            ),
        )
    )
    assert res_null['gt_seg_map'][10, 10] == 0
    assert res_null['gt_seg_map'][10, 48] == 0
    assert res_null['gt_seg_map'][48, 48] == 1  # bottom-right quadrant unviewed

    # A zoom floor: a cell item (no max_zoom) cannot pass it, only views held at it
    cov_zoom = [
        dict(poly=[[0, 0], [64, 0], [64, 64], [0, 64]], source='cell', dwell_s=30.0),
        dict(poly=[[0, 0], [32, 0], [32, 32], [0, 32]], source='viewport', max_zoom=2.0),
        dict(poly=[[32, 32], [64, 32], [64, 64], [32, 64]], source='viewport', max_zoom=0.1),
    ]
    res_zoom = LoadUnviewedMask(min_dwell_s=0.5, min_zoom=0.5).transform(
        dict(img_shape=(SIZE, SIZE), pref=dict(viewport_coverage=cov_zoom))
    )
    assert res_zoom['gt_seg_map'][10, 10] == 0  # held at 2x
    assert res_zoom['gt_seg_map'][48, 48] == 1  # only seen at 0.1x
    assert res_zoom['gt_seg_map'][10, 48] == 1  # nobody traced it
    # with no floor the cell item covers the whole cell
    res_trust = LoadUnviewedMask(min_dwell_s=0.5, min_zoom=0.0).transform(
        dict(img_shape=(SIZE, SIZE), pref=dict(viewport_coverage=cov_zoom))
    )
    assert int(res_trust['gt_seg_map'].sum()) == 0

    # Empty viewport_coverage (no finished cells) marks entire image unviewed
    res_empty = LoadUnviewedMask().transform(
        dict(img_shape=(SIZE, SIZE), pref=dict(viewport_coverage=[]))
    )
    assert int(res_empty['gt_seg_map'].sum()) == SIZE * SIZE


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


def test_pref_dataset_end_to_end_with_qgis_annotations_schema(tmp_path: Path) -> None:
    """Verify a full 53-column qgis_annotations ai_sets.parquet loads through PrefDOTADataset."""
    pa = pytest.importorskip('pyarrow')
    pq = pytest.importorskip('pyarrow.parquet')
    register_all_modules()

    vp_json = json.dumps(
        [
            dict(
                poly=[[0.0, 0.0], [32.0, 0.0], [32.0, 64.0], [0.0, 64.0]],
                max_zoom=2.5,
                dwell_s=4.2,
                source='viewport',
            ),
            dict(
                poly=[[32.0, 0.0], [64.0, 0.0], [64.0, 32.0], [32.0, 32.0]],
                source='cell',
            ),
        ]
    )

    def qgis_row(
        set_: str,
        label: str,
        ann: int,
        cls: str,
        poly: list[float],
        **extra: object,
    ) -> dict[str, object]:
        row: dict[str, object] = dict(
            set=set_,
            rlhf_label=label,
            det_job=1,
            service='rtmdet',
            prompt='',
            model_fingerprint='a' * 64,
            experiment_id=None,
            arm_id=None,
            image_id=1,
            image_path='/mnt/share/images/tile.jpg',
            cell_id=10,
            cell_row=0,
            cell_col=0,
            annotation_id=ann,
            source='model' if set_ == 'ai' else 'human',
            status='done',
            det_outcome='kept',
            shown=True,
            revealed_by_lasso=None,
            revealed_by=None,
            score=0.82,
            class_name=cls,
            partner_id=None,
            iou=None,
            geometry_wkt=None,
            image_width=SIZE,
            image_height=SIZE,
            cell_finished=True,
            cell_x0=0.0,
            cell_y0=0.0,
            cell_x1=float(SIZE),
            cell_y1=float(SIZE),
            model_classes=json.dumps(['airplane', 'helicopter', 'small-vehicle', 'large-vehicle']),
            viewport_coverage=vp_json,
            zoom_edit=2.5,
            view_dwell_s=4.2,
            view_img_frac=0.5,
            decision_action='adjust',
            decision_at='2026-12-19T12:00:00+00:00',
            decision_duration_ms=1200,
            pass_no=1,
            annotator_id=7,
            annotator_reliability=0.85,
            n_reviews=1,
            n_annotators=1,
        )
        row.update(dict(zip(POLY_KEYS, poly, strict=True)))
        row.update(extra)
        return row

    rows = [
        # Combined edit + relabel (box moved AND class changed)
        qgis_row('approved', 'tp_corrected', 1, 'small-vehicle/car', _poly(20, 20), partner_id=1.0),
        qgis_row('ai', 'tp_corrected', 1, 'large-vehicle', _poly(24, 21), partner_id=1.0, iou=0.55),
        # Deleted FP
        qgis_row('ai', 'fp', 2, 'helicopter', _poly(48, 16), status='deleted', zoom_edit=1.8),
        # Unfinished cell row -> filtered out by finished_only=True
        qgis_row('ai', 'fp', 3, 'airplane', _poly(48, 48), status='deleted', cell_finished=False),
    ]
    (tmp_path / 'images').mkdir(exist_ok=True)
    mmcv.imwrite(np.zeros((SIZE, SIZE, 3), dtype=np.uint8), str(tmp_path / 'images' / 'tile.jpg'))
    pq_path = tmp_path / 'project-ai-sets.parquet'
    pq.write_table(pa.Table.from_pylist(rows), pq_path)

    pipeline = [
        dict(type='mmdet.LoadImageFromFile'),
        dict(type='LoadUnviewedMask', min_dwell_s=0.5, min_zoom=0.0),
        dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
        dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),
        dict(type='PackPrefDetInputs'),
    ]
    ds = DATASETS.build(
        dict(
            type='PrefDOTADataset',
            ann_file=str(pq_path),
            data_prefix=dict(img_path=str(tmp_path / 'images')),
            metainfo=dict(classes=CLASSES),
            pipeline=pipeline,
        )
    )
    sample = ds[0]['data_samples']
    # All 4 model classes are marked reviewed (even airplane with 0 surviving boxes)
    assert sample.reviewed_classes == (0, 1, 2, 3)
    # 3 pairs: edit + relabel (from combined correction) + delete (unfinished row skipped)
    table = sample.pref_instances
    assert table.types.tolist() == [PAIR_EDIT, PAIR_RELABEL, PAIR_DELETE]
    assert table.weights.tolist() == pytest.approx([0.85, 0.85, 0.85])
    assert table.zoom_edit.tolist() == pytest.approx([2.5, 2.5, 1.8])
    # Spatial unviewed_mask: left + top-right cell-fallback viewed (0), bottom-right unviewed (1)
    u_mask = sample.unviewed_mask.data[0]
    assert u_mask[10, 10].item() == 0
    assert u_mask[10, 48].item() == 0
    assert u_mask[48, 48].item() == 1
