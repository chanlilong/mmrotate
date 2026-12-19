# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for in-memory parquet telemetry conversion (mmrotate.rlhf.telemetry) and proxy tool."""

import importlib.util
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
