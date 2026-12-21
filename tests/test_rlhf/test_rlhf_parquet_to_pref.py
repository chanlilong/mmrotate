# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for in-memory parquet telemetry conversion (mmrotate.rlhf.telemetry) and proxy tool."""

import importlib.util
import json
import math
import os.path as osp
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from mmrotate.rlhf.telemetry import (
    convert_telemetry,
    parquet_image_names,
    poly_iou,
    poly_w2_distance,
)

_DIR = osp.join(osp.dirname(__file__), '..', '..', 'tools', 'rlhf')
_PARQUET = osp.join(osp.dirname(__file__), '..', '..', 'soda-a-ai-sets.parquet')


def _load(name: str) -> ModuleType:
    if _DIR not in sys.path:
        sys.path.insert(0, _DIR)
    spec = importlib.util.spec_from_file_location(name, osp.join(_DIR, f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CLASS_MAP = {'vehicle': ['small-vehicle', 'large-vehicle']}


def _box(x: float, y: float, w: float = 20.0, h: float = 10.0) -> dict[str, float]:
    keys = ('x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'x4', 'y4')
    return dict(zip(keys, (x, y, x + w, y, x + w, y + h, x, y + h), strict=True))


def _row(set_: str, label: str, ann: int, job: int = 1, **kw: object) -> dict:
    row = dict(
        set=set_,
        rlhf_label=label,
        det_job=job,
        annotation_id=ann,
        image_path='/data/images/tile.jpg',
        class_name='vehicle' if set_ == 'ai' else 'small-vehicle/car',
        partner_id=None,
        iou=None,
        score=0.7,
        shown=True,
        status='done',
    )
    row.update(_box(10.0 * ann, 50.0))
    row.update(kw)
    return row


def _types(result: dict) -> Counter:
    return Counter(p['type'] for rec in result['data_list'] for p in rec['pairs'])


def test_poly_iou() -> None:
    a = [0, 0, 10, 0, 10, 10, 0, 10]
    assert poly_iou(a, a) == pytest.approx(1.0)
    assert poly_iou(a, [5, 0, 15, 0, 15, 10, 5, 10]) == pytest.approx(1 / 3)
    assert poly_iou(a, [20, 20, 30, 20, 30, 30, 20, 30]) == 0.0
    # Winding order does not matter.
    assert poly_iou(a, [0, 10, 10, 10, 10, 0, 0, 0]) == pytest.approx(1.0)


def test_accept_edit_delete() -> None:
    rows = [
        # accepted as proposed (only the class path changed): no pair
        _row('ai', 'tp_corrected', 1, partner_id=1.0, iou=1.0),
        _row('approved', 'tp_corrected', 1, partner_id=1.0, iou=1.0),
        # moved by the human: an edit pair (preserves zoom_edit when present)
        _row('ai', 'tp_corrected', 2, partner_id=2.0, iou=0.6, zoom=2.5),
        _row('approved', 'tp_corrected', 2, partner_id=2.0, iou=0.6, **_box(25.0, 53.0)),
        # deleted: one pair per class the prompt covers, sharing the weight
        _row('ai', 'fp', 3, status='deleted'),
    ]
    result = convert_telemetry(rows, class_map=CLASS_MAP)
    (rec,) = result['data_list']
    assert rec['file_name'] == 'tile.jpg'
    assert rec['image_path'] == '/data/images/tile.jpg'
    assert [f['id'] for f in rec['final_instances']] == ['1', '2']
    assert [f['origin'] for f in rec['final_instances']] == ['accepted', 'edited']
    assert _types(result) == Counter(edit=1, delete=2)
    edit = next(p for p in rec['pairs'] if p['type'] == 'edit')
    assert edit['chosen'] == '2' and edit['chosen_label'] == 'small-vehicle'
    assert edit['zoom_edit'] == pytest.approx(2.5)
    # The prompt spans two classes, so the rejected side takes the chosen class.
    assert edit['rejected']['label'] == 'small-vehicle'
    assert edit['rejected']['poly'] != rec['final_instances'][1]['poly']
    deletes = [p for p in rec['pairs'] if p['type'] == 'delete']
    assert {p['rejected']['label'] for p in deletes} == {'small-vehicle', 'large-vehicle'}
    assert all(p['weight'] == 0.5 and p['chosen'] is None for p in deletes)
    assert rec['reviewed_classes'] == ['small-vehicle', 'large-vehicle']
    assert result['metainfo']['stats']['accept'] == 1


def test_dataframe_like_nan_and_numpy_scalars() -> None:
    """Rows coming from pandas (float NaN, numpy bool/float scalars) match clean Python rows."""

    class FakeDataFrame:
        def __init__(self, rows: list[dict[str, object]]) -> None:
            self._rows = rows

        def to_dict(self, orient: str = 'dict') -> list[dict[str, object]]:
            assert orient == 'records'
            return self._rows

    clean = [
        _row('ai', 'tp_corrected', 1, partner_id=1.0, iou=1.0, zoom=None),
        _row('approved', 'tp_corrected', 1, partner_id=1.0, iou=1.0, zoom=None),
        _row('ai', 'tp_corrected', 2, partner_id=2.0, iou=0.6, zoom=2.5),
        _row('approved', 'tp_corrected', 2, partner_id=2.0, iou=0.6, zoom=None, **_box(25.0, 53.0)),
        _row('ai', 'fp', 3, status='deleted', score=None, zoom=None),
        _row('ai', 'fp', 4, status='deleted', shown=False, zoom=None),
    ]
    pandas_like = [
        _row('ai', 'tp_corrected', 1, partner_id=np.float64(1.0), iou=1.0, zoom=float('nan')),
        _row('approved', 'tp_corrected', 1, partner_id=1.0, iou=1.0, zoom=np.float32('nan')),
        _row('ai', 'tp_corrected', 2, partner_id=2.0, iou=0.6, zoom=np.float64(2.5)),
        _row(
            'approved',
            'tp_corrected',
            2,
            partner_id=2.0,
            iou=0.6,
            zoom=math.nan,
            **_box(25.0, 53.0),
        ),
        _row(
            'ai',
            'fp',
            3,
            partner_id=float('nan'),
            iou=float('nan'),
            status='deleted',
            score=float('nan'),
            zoom=float('nan'),
            shown=np.bool_(True),
        ),
        _row(
            'ai',
            'fp',
            4,
            partner_id=float('nan'),
            status='deleted',
            shown=np.bool_(False),
            zoom=float('nan'),
        ),
    ]
    expected = convert_telemetry(clean, class_map=CLASS_MAP)
    actual = convert_telemetry(FakeDataFrame(pandas_like), class_map=CLASS_MAP)
    assert actual['data_list'] == expected['data_list']
    assert actual['metainfo']['stats'] == expected['metainfo']['stats']


def test_parquet_path_table_and_pandas_dataframe_agree(tmp_path: Path) -> None:
    pa = pytest.importorskip('pyarrow')
    pq = pytest.importorskip('pyarrow.parquet')
    pd = pytest.importorskip('pandas')
    rows = [
        _row('ai', 'tp_corrected', 1, partner_id=1.0, iou=1.0, zoom=None),
        _row('approved', 'tp_corrected', 1, partner_id=1.0, iou=1.0, zoom=None),
        _row('ai', 'tp_corrected', 2, partner_id=2.0, iou=0.6, zoom=2.5),
        _row('approved', 'tp_corrected', 2, partner_id=2.0, iou=0.6, zoom=None, **_box(25.0, 53.0)),
        _row('ai', 'fp', 3, status='deleted', score=None, zoom=None),
        _row('ai', 'fp', 4, status='deleted', shown=False, zoom=None),
    ]
    path = tmp_path / 'sample.parquet'
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)

    from_rows = convert_telemetry(rows, class_map=CLASS_MAP)
    from_path = convert_telemetry(path, class_map=CLASS_MAP)
    from_table = convert_telemetry(table, class_map=CLASS_MAP)
    from_df = convert_telemetry(pd.read_parquet(path), class_map=CLASS_MAP)

    assert from_path['data_list'] == from_rows['data_list']
    assert from_table['data_list'] == from_rows['data_list']
    assert from_df['data_list'] == from_rows['data_list']
    assert from_df['metainfo']['stats'] == from_rows['metainfo']['stats']
    assert parquet_image_names(path) == ['tile.jpg']
    assert parquet_image_names(path, group_by='image_path') == ['/data/images/tile.jpg']


def test_group_by_image_path_keeps_same_basename_distinct() -> None:
    rows = [
        _row('approved', 'fn', 1, image_path='/scene_a/tile.tif'),
        _row('approved', 'fn', 2, image_path='/scene_b/tile.tif'),
    ]
    res = convert_telemetry(rows, class_map=CLASS_MAP, group_by='image_path')
    assert [r['image_path'] for r in res['data_list']] == ['/scene_a/tile.tif', '/scene_b/tile.tif']
    assert all(r['file_name'] == 'tile.tif' for r in res['data_list'])


def test_jitter_threshold() -> None:
    rows = [
        _row('ai', 'tp_corrected', 1, partner_id=1.0, iou=0.97),
        _row('approved', 'tp_corrected', 1, partner_id=1.0, iou=0.97),
    ]
    assert _types(convert_telemetry(rows, class_map=CLASS_MAP)) == Counter()
    assert _types(convert_telemetry(rows, class_map=CLASS_MAP, jitter_iou=0.99)) == Counter(edit=1)


def test_relabel_needs_an_unambiguous_ai_class() -> None:
    rows = [
        _row('ai', 'tp_corrected', 1, partner_id=1.0, iou=1.0, class_name='large-vehicle'),
        _row('approved', 'tp_corrected', 1, partner_id=1.0, iou=1.0),
    ]
    result = convert_telemetry(rows, class_map=CLASS_MAP)
    (pair,) = result['data_list'][0]['pairs']
    assert pair['type'] == 'relabel'
    assert pair['chosen_label'] == 'small-vehicle' and pair['rejected']['label'] == 'large-vehicle'
    assert pair['rejected']['poly'] == result['data_list'][0]['final_instances'][0]['poly']


def test_fn_of_one_job_found_by_another_is_not_an_addition() -> None:
    rows = [
        # job 2 proposed box 7; job 1 did not, so the export calls it a fn of job 1
        _row('approved', 'fn', 7, job=1),
        _row('ai', 'tp_corrected', 7, job=2, partner_id=7.0, iou=1.0),
        _row('approved', 'tp_corrected', 7, job=2, partner_id=7.0, iou=1.0),
        # box 8 was proposed by no job: a real addition
        _row('approved', 'fn', 8, job=1),
        _row('approved', 'fn', 8, job=2),
    ]
    result = convert_telemetry(rows, class_map=CLASS_MAP)
    (rec,) = result['data_list']
    assert len(rec['final_instances']) == 2  # de-duplicated across jobs
    assert [(p['type'], p['chosen']) for p in rec['pairs']] == [('add', '8')]
    assert result['metainfo']['stats']['fn_skipped_proposed_by_other_job'] == 1
    per_job = convert_telemetry(rows, class_map=CLASS_MAP, fn_per_job=True)
    assert _types(per_job) == Counter(add=2)


def test_one_chosen_box_for_two_ai_boxes() -> None:
    rows = [
        _row('ai', 'tp_corrected', 5, job=1, partner_id=9.0, iou=0.6, status='deleted'),
        _row('ai', 'tp_corrected', 9, job=2, partner_id=9.0, iou=0.5, **_box(92.0, 51.0)),
        _row('approved', 'tp_corrected', 9, job=2, partner_id=9.0, iou=0.5),
    ]
    (rec,) = convert_telemetry(rows, class_map=CLASS_MAP)['data_list']
    assert len(rec['final_instances']) == 1
    assert [p['chosen'] for p in rec['pairs']] == ['9', '9']


def test_ignore_wins_over_delete_and_duplicates_merge() -> None:
    rows = [
        _row('ai', 'unresolved', 1, job=2, status='pending'),
        _row('ai', 'fp', 2, job=1, status='deleted', **_box(11.0, 50.0)),  # same object as 1
        _row('ai', 'fp', 3, job=1, status='deleted', score=0.4, **_box(200.0, 50.0)),
        _row('ai', 'fp', 4, job=2, status='deleted', score=0.9, **_box(201.0, 50.0)),
    ]
    result = convert_telemetry(rows, class_map=CLASS_MAP)
    (rec,) = result['data_list']
    assert len(rec['ignore_instances']) == 1
    stats = result['metainfo']['stats']
    assert stats['delete_dropped_ignore_conflict'] == 1 and stats['delete_merged_duplicate'] == 1
    assert stats['delete_boxes'] == 1 and _types(result) == Counter(delete=2)
    assert {p['rejected']['score'] for p in rec['pairs']} == {0.9}  # the stronger duplicate
    kept = convert_telemetry(rows, class_map=CLASS_MAP, conflict='delete')
    assert kept['metainfo']['stats']['delete_boxes'] == 2


def test_unshown_ai_boxes_are_skipped() -> None:
    rows = [_row('ai', 'fp', 1, status='deleted', shown=False)]
    assert _types(convert_telemetry(rows, class_map=CLASS_MAP)) == Counter()
    assert _types(convert_telemetry(rows, class_map=CLASS_MAP, include_unshown=True)) == Counter(
        delete=2
    )


def test_real_export() -> None:
    pytest.importorskip('pyarrow.parquet')
    if not osp.isfile(_PARQUET):
        pytest.skip('soda-a-ai-sets.parquet not present')
    result = convert_telemetry(_PARQUET, class_map=CLASS_MAP)
    stats = result['metainfo']['stats']
    assert stats['images'] == 6 and stats['final'] == 195
    assert stats['edit'] == 15 and stats['delete_boxes'] == 37 and stats['ignore'] == 1
    assert 'add' not in stats and stats['accept'] == 181


def test_proxy_rows_in_memory(tmp_path: Path) -> None:
    proxy = _load('make_proxy_pref')
    ann = tmp_path / 'annfiles'
    ann.mkdir()
    lines = [
        f'{x} 100 {x + 20} 100 {x + 20} 110 {x} 110 small-vehicle 0' for x in range(50, 500, 50)
    ]
    (ann / 'a__800__0___0.txt').write_text('\n'.join(lines))
    (ann / 'b__800__0___0.txt').write_text(lines[0])  # too few objects
    rows = proxy.make_rows(str(ann), num_images=4)
    result = convert_telemetry(rows)
    (rec,) = result['data_list']
    assert rec['file_name'] == 'a__800__0___0.jpg' and len(rec['final_instances']) == 9
    assert {p['type'] for p in rec['pairs']} == {'edit', 'add', 'relabel', 'delete'}
    assert len(rec['ignore_instances']) == 1


def test_proxy_generator(tmp_path: Path) -> None:
    pytest.importorskip('pyarrow.parquet')
    proxy = _load('make_proxy_pref')
    ann = tmp_path / 'annfiles'
    ann.mkdir()
    lines = [
        f'{x} 100 {x + 20} 100 {x + 20} 110 {x} 110 small-vehicle 0' for x in range(50, 500, 50)
    ]
    (ann / 'a__800__0___0.txt').write_text('\n'.join(lines))
    (ann / 'b__800__0___0.txt').write_text(lines[0])  # too few objects
    out_parquet = tmp_path / 'proxy_pref.parquet'
    proxy.write_proxy_parquet(str(ann), str(out_parquet), num_images=4)
    result = convert_telemetry(out_parquet)
    (rec,) = result['data_list']
    assert rec['file_name'] == 'a__800__0___0.jpg' and len(rec['final_instances']) == 9
    assert {p['type'] for p in rec['pairs']} == {'edit', 'add', 'relabel', 'delete'}
    assert len(rec['ignore_instances']) == 1


def test_poly_w2_distance_invariance_and_matches_torch() -> None:
    torch = pytest.importorskip('torch')
    from mmrotate.rlhf.likelihood import rotated_w2_distance

    # Identical rectangle shifted cyclically by 1 corner (pi/2 edge swap) -> exact 0
    a = [10.0, 20.0, 40.0, 20.0, 40.0, 32.0, 10.0, 32.0]
    a_swapped = [40.0, 20.0, 40.0, 32.0, 10.0, 32.0, 10.0, 20.0]
    assert poly_w2_distance(a, a_swapped) == pytest.approx(0.0, abs=1e-9)

    # Compare against torch float64 rotated_w2_distance across rotated boxes
    def rbox_to_quad(cx: float, cy: float, w: float, h: float, th: float) -> list[float]:
        c, s = math.cos(th), math.sin(th)
        dx1, dy1 = 0.5 * w * c, 0.5 * w * s
        dx2, dy2 = -0.5 * h * s, 0.5 * h * c
        return [
            cx - dx1 - dx2,
            cy - dy1 - dy2,
            cx + dx1 - dx2,
            cy + dy1 - dy2,
            cx + dx1 + dx2,
            cy + dy1 + dy2,
            cx - dx1 + dx2,
            cy - dy1 + dy2,
        ]

    b1 = (100.0, 80.0, 30.0, 10.0, 0.35)
    b2 = (104.5, 78.0, 34.0, 11.0, 0.72)
    q1, q2 = rbox_to_quad(*b1), rbox_to_quad(*b2)
    t_w2 = rotated_w2_distance(
        torch.tensor(b1, dtype=torch.float64),
        torch.tensor(b2, dtype=torch.float64),
        s=0.25,
        eps=0.0,
    ).item()
    assert poly_w2_distance(q1, q2) == pytest.approx(t_w2, rel=1e-6, abs=1e-6)


def test_screen_pixel_jitter_filtering() -> None:
    # 1. Tiny 10x6 box bumped 3 image px at 0.5x zoom -> 1.5 screen px (< 2.0) -> accept!
    #    (Even though IoU is well below 0.95.)
    rows_low_zoom = [
        _row(
            'ai',
            'tp_corrected',
            1,
            partner_id=1.0,
            iou=0.55,
            zoom_edit=0.5,
            **_box(10, 10, 10, 6),
        ),
        _row('approved', 'tp_corrected', 1, partner_id=1.0, iou=0.55, **_box(13, 10, 10, 6)),
    ]
    res_low = convert_telemetry(rows_low_zoom, class_map=CLASS_MAP, jitter_screen_px=2.0)
    assert _types(res_low) == Counter()
    assert res_low['metainfo']['stats']['accept_screen_jitter'] == 1

    # 2. Large 200x100 box shifted 1.5 image px at 4.0x zoom -> 6.0 screen px (>= 2.0) -> edit!
    #    (Even though IoU is 0.985 >= 0.95.)
    rows_hi_zoom = [
        _row(
            'ai',
            'tp_corrected',
            2,
            partner_id=2.0,
            iou=0.985,
            zoom_edit=4.0,
            **_box(10, 10, 200, 100),
        ),
        _row(
            'approved',
            'tp_corrected',
            2,
            partner_id=2.0,
            iou=0.985,
            **_box(11.5, 10, 200, 100),
        ),
    ]
    res_hi = convert_telemetry(rows_hi_zoom, class_map=CLASS_MAP, jitter_screen_px=2.0)
    assert _types(res_hi) == Counter(edit=1)
    # Disabling screen-pixel jitter falls back to IoU >= 0.95 -> accept
    res_iou = convert_telemetry(rows_hi_zoom, class_map=CLASS_MAP, jitter_screen_px=None)
    assert _types(res_iou) == Counter()


def test_combined_edit_and_relabel_emits_both_pairs() -> None:
    rows = [
        _row(
            'ai',
            'tp_corrected',
            1,
            partner_id=1.0,
            iou=0.5,
            class_name='large-vehicle',
            zoom_edit=2.0,
            **_box(10.0, 50.0),
        ),
        _row(
            'approved',
            'tp_corrected',
            1,
            partner_id=1.0,
            iou=0.5,
            class_name='small-vehicle/car',
            **_box(20.0, 50.0),
        ),
    ]
    result = convert_telemetry(rows, class_map=CLASS_MAP)
    assert _types(result) == Counter(edit=1, relabel=1)
    pairs = result['data_list'][0]['pairs']
    edit = next(p for p in pairs if p['type'] == 'edit')
    relabel = next(p for p in pairs if p['type'] == 'relabel')
    assert edit['chosen'] == relabel['chosen'] == '1'
    assert relabel['chosen_label'] == 'small-vehicle'
    assert relabel['rejected']['label'] == 'large-vehicle'
    assert relabel['rejected']['poly'] == result['data_list'][0]['final_instances'][0]['poly']


def test_reliability_weights_model_classes_and_filters() -> None:
    rows = [
        _row(
            'ai',
            'tp_corrected',
            1,
            partner_id=1.0,
            iou=0.5,
            service='rtmdet',
            cell_finished=True,
            annotator_id=10,
            annotator_reliability=0.8,
            model_classes='["ship", "airplane", "small-vehicle"]',
            zoom_edit=2.0,
            **_box(10.0, 50.0),
        ),
        _row(
            'approved',
            'tp_corrected',
            1,
            partner_id=1.0,
            iou=0.5,
            service='rtmdet',
            cell_finished=True,
            annotator_id=10,
            annotator_reliability=0.8,
            model_classes='["ship", "airplane", "small-vehicle"]',
            **_box(20.0, 50.0),
        ),
        _row(
            'ai',
            'fp',
            2,
            status='deleted',
            service='rtmdet',
            cell_finished=True,
            annotator_id=10,
            annotator_reliability=0.02,  # clamped to reliability_floor=0.1
            zoom_edit=1.5,
            **_box(200.0, 50.0),
        ),
        # Unfinished cell row -> skipped when finished_only=True
        _row(
            'ai',
            'fp',
            3,
            status='deleted',
            service='rtmdet',
            cell_finished=False,
            **_box(300.0, 50.0),
        ),
        # Different service on another image
        _row(
            'approved',
            'fn',
            4,
            image_path='/data/images/other.jpg',
            service='sam3',
            cell_finished=True,
            annotator_id=20,
            annotator_reliability=0.9,
        ),
    ]
    res = convert_telemetry(rows, class_map=CLASS_MAP, services=['rtmdet'])
    assert len(res['data_list']) == 1
    (rec,) = res['data_list']
    # model_classes includes airplane & ship even though 0 boxes of them appeared on the image
    assert set(rec['reviewed_classes']) >= {'airplane', 'ship', 'small-vehicle', 'large-vehicle'}
    assert res['metainfo']['stats']['skipped_unfinished_cell'] == 1
    assert res['metainfo']['stats']['skipped_service'] == 1
    edit = next(p for p in rec['pairs'] if p['type'] == 'edit')
    assert edit['weight'] == pytest.approx(0.8)
    deletes = [p for p in rec['pairs'] if p['type'] == 'delete']
    # base weight 0.5 * reliability_floor 0.1 = 0.05; preserves zoom_edit=1.5
    assert all(
        p['weight'] == pytest.approx(0.05) and p['zoom_edit'] == pytest.approx(1.5) for p in deletes
    )

    # Disabling reliability weights restores unit/split weights
    res_unw = convert_telemetry(
        rows, class_map=CLASS_MAP, services=['rtmdet'], use_reliability_weight=False
    )
    assert next(p for p in res_unw['data_list'][0]['pairs'] if p['type'] == 'edit')['weight'] == 1.0

    # exclude_image_annotators drops whole images touched by held-out annotators
    res_excl = convert_telemetry(rows, class_map=CLASS_MAP, exclude_image_annotators=[10])
    assert [r['file_name'] for r in res_excl['data_list']] == ['other.jpg']
    assert res_excl['metainfo']['stats']['images_excluded_annotator'] == 1


def _cell(x0: float) -> dict[str, float]:
    return dict(cell_x0=x0, cell_y0=0.0, cell_x1=x0 + 100.0, cell_y1=100.0)


def _square(x0: float, source: str = 'cell') -> dict[str, object]:
    return dict(poly=[[x0, 0], [x0 + 100, 0], [x0 + 100, 100], [x0, 100]], source=source)


def test_keeping_one_service_keeps_only_its_coverage() -> None:
    """A cell only the dropped service searched must not read as viewed background."""
    coverage = [_square(0.0), _square(100.0)]
    by_service = json.dumps({'rtmdet': [_square(0.0)], 'redet': [_square(100.0)]})
    rows = [
        # rtmdet searched cell 0; redet cell 100, where a human approved a box
        _row('approved', 'tp_unchanged', 1, job=1, service='rtmdet', **_cell(0.0)),
        _row(
            'ai', 'tp_unchanged', 1, job=1, service='rtmdet', partner_id=1.0, iou=1.0, **_cell(0.0)
        ),
        _row('approved', 'fn', 2, job=2, service='redet', **_cell(100.0), **_box(150.0, 50.0)),
    ]
    for r in rows:
        r['viewport_coverage'] = json.dumps(coverage)

    # an export that says per service: the kept service's own entry
    with_by = [dict(r, viewport_coverage_by_service=by_service) for r in rows]
    (rec,) = convert_telemetry(with_by, class_map=CLASS_MAP, services=['rtmdet'])['data_list']
    assert rec['viewport_coverage'] == [_square(0.0)]

    # an older export: the redet-only cell's items are taken out by its rectangle
    res = convert_telemetry(rows, class_map=CLASS_MAP, services=['rtmdet'])
    (rec,) = res['data_list']
    assert rec['viewport_coverage'] == [_square(0.0)]
    assert res['metainfo']['stats']['coverage_items_dropped_service'] == 1
    # the box approved there is not in the final set, and its cell is not viewed
    assert [f['id'] for f in rec['final_instances']] == ['1']

    # keeping every service keeps every cell
    (rec_all,) = convert_telemetry(rows, class_map=CLASS_MAP)['data_list']
    assert rec_all['viewport_coverage'] == coverage


def test_holding_out_an_annotator_reads_everyone_on_the_row() -> None:
    rows = [
        # bob (11) only accepted this box; alice (10) made the decisive edit
        _row('approved', 'tp_unchanged', 1, annotator_id=10, annotator_ids='[10, 11]'),
        _row(
            'approved',
            'fn',
            2,
            image_path='/data/images/other.jpg',
            annotator_id=12,
            annotator_ids='[12]',
        ),
    ]
    res = convert_telemetry(rows, class_map=CLASS_MAP, exclude_image_annotators=[11])
    assert [r['file_name'] for r in res['data_list']] == ['other.jpg']


def test_a_thinly_measured_reliability_is_shrunk_toward_the_mean() -> None:
    rows = [
        # alice: 1.0 on 3 decisions; bob: 0.5 on 297 -> the weighted mean is 0.505
        _row(
            'approved',
            'fn',
            1,
            annotator_id=10,
            annotator_reliability=1.0,
            annotator_reliability_n=3,
        ),
        _row(
            'approved',
            'fn',
            2,
            annotator_id=11,
            annotator_reliability=0.5,
            annotator_reliability_n=297,
            **_box(200.0, 50.0),
        ),
    ]
    res = convert_telemetry(rows, class_map=CLASS_MAP, fn_per_job=True)
    adds = {p['chosen']: p['weight'] for p in res['data_list'][0]['pairs']}
    prior = (3 * 1.0 + 297 * 0.5) / 300
    assert res['metainfo']['reliability_prior'] == pytest.approx(prior, abs=1e-4)
    assert adds['1'] == pytest.approx((3 * 1.0 + 20 * prior) / 23, abs=1e-4)
    assert adds['2'] == pytest.approx((297 * 0.5 + 20 * prior) / 317, abs=1e-4)
    # no pseudo-count: the raw rates
    raw = convert_telemetry(rows, class_map=CLASS_MAP, fn_per_job=True, reliability_prior_n=0)
    assert {p['chosen']: p['weight'] for p in raw['data_list'][0]['pairs']} == {
        '1': 1.0,
        '2': 0.5,
    }
