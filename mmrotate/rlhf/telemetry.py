# Copyright (c) OpenMMLab. All rights reserved.
"""In-memory conversion of annotation-tool ``ai_sets.parquet`` exports to preference data.

Folds flat per-job telemetry rows (``set == 'ai'`` next to ``set == 'approved'``) into
per-image preference records and MMRotate-ready ``(instances, pref)`` payloads without
writing any intermediate JSON file.

Designed to be called directly from any dataset class (both the example
``PrefDOTADataset`` in :mod:`mmrotate.rlhf.datasets` and custom remote-sensing loaders)::

    from mmrotate.rlhf.telemetry import build_pref_instances, convert_telemetry

    converted = convert_telemetry(
        'soda-a-ai-sets.parquet',  # or a pandas.DataFrame / pyarrow.Table
        classes=classes,
        class_map={'vehicle': ['small-vehicle', 'large-vehicle']},
    )
    for rec in converted['data_list']:
        instances, pref = build_pref_instances(rec, cls_map)

Rules:

* approved boxes are de-duplicated by ``annotation_id`` per image (the export repeats the
  final set once per detection job);
* an AI box with an approved partner is an *accept* (no pair) when their IoU is at least
  ``jitter_iou``, an *edit* pair otherwise, and a *relabel* pair when the geometry was
  accepted but the AI class maps to one other dataset class;
* an AI ``fp`` is a *delete* pair, one per class the AI class maps to, the weight shared;
* an approved ``fn`` is an *add* pair only if no detection job of that image proposed it
  (``fn_per_job=True`` keeps the export's per-job reading);
* an ``unresolved`` AI box is an ignore box, and a deletion that overlaps one is dropped
  (``conflict='delete'`` keeps the deletion instead);
* deletions of the same object by several detection jobs are merged (``dedupe_iou``).
"""

from __future__ import annotations

import json
import math
import os
import os.path as osp
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .schema import PAIR_TYPES, ROLE_FINAL, ROLE_IGNORE, ROLE_REJECTED

SODA_A_CLASSES = (
    'airplane',
    'helicopter',
    'small-vehicle',
    'large-vehicle',
    'ship',
    'container',
    'storage-tank',
    'swimming-pool',
    'windmill',
)
POLY_KEYS = ('x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'x4', 'y4')
ACCEPT_LABELS = ('tp_corrected', 'tp_unchanged')

Point = tuple[float, float]
Row = Mapping[str, Any]
TelemetrySource = str | os.PathLike[str] | Sequence[Row] | Any


def _is_missing(val: object) -> bool:
    """True for ``None``, ``float('nan')``, numpy scalar NaN, and ``pandas.NA``."""
    if val is None or type(val).__name__ == 'NAType':
        return True
    if isinstance(val, float):
        return math.isnan(val)
    if hasattr(val, 'item') and getattr(val, 'ndim', 0) == 0:
        try:
            return math.isnan(float(val.item()))
        except (TypeError, ValueError):
            return False
    return False


def _to_plain(val: object) -> object:
    """Recursively convert numpy arrays/scalars (e.g. from pandas) to plain Python objects."""
    if _is_missing(val):
        return None
    if hasattr(val, 'tolist') and not isinstance(val, (list, tuple, dict, str, bytes)):
        return _to_plain(val.tolist())
    if isinstance(val, list):
        return [_to_plain(v) for v in val]
    if isinstance(val, tuple):
        return [_to_plain(v) for v in val]
    if isinstance(val, dict):
        return {k: _to_plain(v) for k, v in val.items()}
    return val


def _extract_image_field(rows: Sequence[Row], key: str, parse_json: bool = False) -> object:
    """Return the first non-missing per-image metadata value for ``key`` across ``rows``."""
    for row in rows:
        val = row.get(key)
        if _is_missing(val):
            continue
        if parse_json and isinstance(val, str):
            return json.loads(val)
        return _to_plain(val)
    return None


def _signed_area(poly: Sequence[Point]) -> float:
    return 0.5 * sum(
        poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
        for i in range(len(poly))
    )


def _ccw(poly: Sequence[Point]) -> list[Point]:
    return list(poly) if _signed_area(poly) >= 0 else list(reversed(poly))


def _clip(subject: list[Point], a: Point, b: Point) -> list[Point]:
    """Keep the part of ``subject`` on the left of the directed edge a -> b."""

    def side(p: Point) -> float:
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    out: list[Point] = []
    for i, cur in enumerate(subject):
        prev = subject[i - 1]
        s_cur, s_prev = side(cur), side(prev)
        if (s_cur >= 0) != (s_prev >= 0):
            t = s_prev / (s_prev - s_cur)
            out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
        if s_cur >= 0:
            out.append(cur)
    return out


def poly_iou(p: Sequence[float], q: Sequence[float]) -> float:
    """IoU of two convex polygons given as flat ``[x1, y1, x2, y2, ...]`` lists."""
    a = _ccw([(p[i], p[i + 1]) for i in range(0, len(p), 2)])
    b = _ccw([(q[i], q[i + 1]) for i in range(0, len(q), 2)])
    inter = a
    for i in range(len(b)):
        if not inter:
            break
        inter = _clip(inter, b[i], b[(i + 1) % len(b)])
    area_i = abs(_signed_area(inter)) if len(inter) >= 3 else 0.0
    union = abs(_signed_area(a)) + abs(_signed_area(b)) - area_i
    return area_i / union if union > 0 else 0.0


def parse_class_map(specs: Iterable[str]) -> dict[str, list[str]]:
    """``['vehicle=small-vehicle,large-vehicle']`` -> ``{'vehicle': [...]}``."""
    out: dict[str, list[str]] = {}
    for spec in specs:
        name, _, targets = spec.partition('=')
        out[name.strip()] = [t.strip() for t in targets.split(',') if t.strip()]
    return out


def map_class(
    name: str,
    classes: Sequence[str],
    class_map: Mapping[str, Sequence[str]],
) -> list[str]:
    """Dataset classes a telemetry class name stands for.

    The annotation tool's classes are paths (``small-vehicle/car``); the first component
    is the dataset class. ``class_map`` covers names that are not a dataset class, such as
    a detection prompt (``vehicle``) that spans several.
    """
    if name in class_map:
        return list(class_map[name])
    head = name.split('/')[0]
    if head in class_map:
        return list(class_map[head])
    return [head] if head in classes else []


def _poly(row: Row) -> list[float]:
    return [round(float(row[k]), 3) for k in POLY_KEYS]


def read_parquet_rows(
    source: TelemetrySource,
    columns: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Read telemetry rows into memory from a ``.parquet`` path, DataFrame, Table, or list.

    Supports:
    * ``str | os.PathLike`` pointing to a ``.parquet`` file (reads via ``pyarrow.parquet``,
      falling back to ``pandas.read_parquet``);
    * ``pyarrow.Table`` (``to_pylist()``);
    * ``pandas.DataFrame`` (``to_dict(orient='records')``);
    * any sequence/iterable of mapping rows.
    """
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        col_list = None if columns is None else list(columns)
        try:
            import pyarrow.parquet as pq
        except ImportError:
            try:
                import pandas as pd
            except ImportError as exc:
                raise ImportError(
                    'Loading .parquet telemetry requires either pyarrow or pandas.'
                ) from exc
            return pd.read_parquet(path, columns=col_list).to_dict(orient='records')
        return pq.read_table(path, columns=col_list).to_pylist()
    if hasattr(source, 'to_pylist'):
        table = source.select(list(columns)) if columns is not None else source
        return table.to_pylist()
    if hasattr(source, 'to_dict'):
        frame = source[list(columns)] if columns is not None else source
        return frame.to_dict(orient='records')
    return [dict(r) for r in source]


def parquet_image_names(
    source: TelemetrySource,
    group_by: str = 'basename',
) -> list[str]:
    """Return sorted unique image names from a parquet file (reads only ``image_path``)."""
    rows = read_parquet_rows(source, columns=['image_path'])
    if group_by == 'basename':
        return sorted({osp.basename(str(r['image_path'])) for r in rows})
    if group_by == 'image_path':
        return sorted({str(r['image_path']) for r in rows})
    raise ValueError(f'group_by must be "basename" or "image_path", got {group_by!r}')


def convert_telemetry(
    source: TelemetrySource,
    classes: Sequence[str] = SODA_A_CLASSES,
    class_map: Mapping[str, Sequence[str]] | None = None,
    jitter_iou: float = 0.95,
    conflict: str = 'ignore',
    conflict_iou: float = 0.5,
    dedupe_iou: float = 0.5,
    fn_per_job: bool = False,
    include_unshown: bool = False,
    group_by: str = 'basename',
) -> dict[str, Any]:
    """Fold ``ai_sets`` telemetry into per-image preference records in memory.

    Args:
        source: ``.parquet`` file path, ``pandas.DataFrame``, ``pyarrow.Table``, or
            sequence of row dicts.
        classes: Ordered dataset class names.
        class_map: Optional mapping from telemetry class/prompt name to dataset classes,
            e.g. ``{'vehicle': ['small-vehicle', 'large-vehicle']}``.
        jitter_iou: Minimum IoU for a matched AI box to be treated as an accept rather
            than an edit pair.
        conflict: ``'ignore'`` drops a deletion overlapping an unresolved AI box;
            ``'delete'`` keeps it.
        conflict_iou: IoU threshold for unresolved-box conflict detection.
        dedupe_iou: IoU threshold for merging duplicate false positives across jobs.
        fn_per_job: Keep per-job ``fn`` flags as additions even when another job proposed
            the same approved box.
        include_unshown: Include AI rows with ``shown == False``.
        group_by: ``'basename'`` groups rows by ``os.path.basename(image_path)``;
            ``'image_path'`` groups by the full ``image_path`` string.
    """
    if group_by not in ('basename', 'image_path'):
        raise ValueError(f'group_by must be "basename" or "image_path", got {group_by!r}')
    if conflict not in ('ignore', 'delete'):
        raise ValueError(f'conflict must be "ignore" or "delete", got {conflict!r}')

    rows = read_parquet_rows(source)
    norm_class_map = {k: list(v) for k, v in (class_map or {}).items()}
    class_order = list(classes)
    stats: Counter[str] = Counter()

    by_image: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        raw_path = str(row['image_path'])
        key = osp.basename(raw_path) if group_by == 'basename' else raw_path
        by_image[key].append(row)

    data_list: list[dict[str, Any]] = []
    for image_key in sorted(by_image):
        img_rows = by_image[image_key]
        raw_image_path = str(img_rows[0]['image_path'])
        file_name = osp.basename(raw_image_path)
        ai_rows = [r for r in img_rows if r['set'] == 'ai']
        approved_rows = [r for r in img_rows if r['set'] == 'approved']

        # Final set: one entry per approved annotation, whatever the number of jobs.
        final: dict[str, dict[str, Any]] = {}
        proposed: set[str] = set()  # approved boxes some job did propose
        for r in approved_rows:
            aid = str(r['annotation_id'])
            if r['rlhf_label'] != 'fn':
                proposed.add(aid)
            if aid in final:
                continue
            labels = map_class(str(r['class_name']), class_order, norm_class_map)
            if len(labels) != 1:
                stats['approved_dropped_unmapped_class'] += 1
                continue
            final[aid] = dict(id=aid, poly=_poly(r), label=labels[0], origin='accepted')

        reviewed: set[str] = set()
        for r in ai_rows:
            reviewed.update(map_class(str(r['class_name']), class_order, norm_class_map))
        reviewed.update(f['label'] for f in final.values())

        ignores = [dict(poly=_poly(r)) for r in ai_rows if r['rlhf_label'] == 'unresolved']
        stats['ignore'] += len(ignores)

        pairs: list[dict[str, Any]] = []
        deletes: list[dict[str, Any]] = []
        for r in ai_rows:
            label = r['rlhf_label']
            shown = r.get('shown')
            if not include_unshown and not _is_missing(shown) and not bool(shown):
                stats['ai_skipped_unshown'] += 1
                continue
            ai_classes = map_class(str(r['class_name']), class_order, norm_class_map)
            score_raw = r.get('score')
            score = None if _is_missing(score_raw) else round(float(score_raw), 4)
            poly = _poly(r)
            if label == 'fp':
                if conflict == 'ignore' and any(
                    poly_iou(poly, g['poly']) >= conflict_iou for g in ignores
                ):
                    stats['delete_dropped_ignore_conflict'] += 1
                    continue
                if not ai_classes:
                    stats['delete_dropped_unmapped_class'] += 1
                    continue
                deletes.append(dict(poly=poly, classes=ai_classes, score=score))
            elif label in ACCEPT_LABELS and not _is_missing(r.get('partner_id')):
                chosen = final.get(str(int(float(r['partner_id']))))
                if chosen is None:
                    stats['pair_dropped_missing_partner'] += 1
                    continue
                iou_raw = r.get('iou')
                iou = poly_iou(poly, chosen['poly']) if _is_missing(iou_raw) else float(iou_raw)
                # A prompt spanning several classes carries no class verdict of its own.
                ai_label = ai_classes[0] if len(ai_classes) == 1 else chosen['label']
                zoom_val = r.get('zoom_edit')
                if _is_missing(zoom_val):
                    zoom_val = r.get('zoom')
                zoom_edit = None if _is_missing(zoom_val) else round(float(zoom_val), 4)
                if iou >= jitter_iou:
                    if ai_label == chosen['label']:
                        stats['accept'] += 1
                        continue
                    kind = 'relabel'
                    rejected = dict(poly=chosen['poly'], label=ai_label, score=score)
                else:
                    kind = 'edit'
                    rejected = dict(poly=poly, label=ai_label, score=score)
                    chosen['origin'] = 'edited'
                pair_rec: dict[str, Any] = dict(
                    type=kind,
                    weight=1.0,
                    edit_iou=round(iou, 4),
                    chosen=chosen['id'],
                    chosen_label=chosen['label'],
                    rejected=rejected,
                )
                if zoom_edit is not None:
                    pair_rec['zoom_edit'] = zoom_edit
                pairs.append(pair_rec)
                stats[kind] += 1
            elif label != 'unresolved':
                stats[f'ai_skipped_{label}'] += 1

        # The same false positive found by two jobs is one deletion.
        merged: list[dict[str, Any]] = []
        for d in sorted(deletes, key=lambda d: -(d['score'] or 0.0)):
            if any(poly_iou(d['poly'], m['poly']) >= dedupe_iou for m in merged):
                stats['delete_merged_duplicate'] += 1
                continue
            merged.append(d)
        for d in merged:
            stats['delete_boxes'] += 1
            for name in d['classes']:
                pairs.append(
                    dict(
                        type='delete',
                        weight=round(1.0 / len(d['classes']), 4),
                        edit_iou=None,
                        chosen=None,
                        chosen_label=None,
                        rejected=dict(poly=d['poly'], label=name, score=d['score']),
                    )
                )
                stats['delete'] += 1

        added: set[str] = set()
        for r in approved_rows:
            aid = str(r['annotation_id'])
            if r['rlhf_label'] != 'fn' or aid not in final or aid in added:
                continue
            if aid in proposed and not fn_per_job:
                stats['fn_skipped_proposed_by_other_job'] += 1
                continue
            added.add(aid)
            final[aid]['origin'] = 'added'
            pairs.append(
                dict(
                    type='add',
                    weight=1.0,
                    edit_iou=None,
                    chosen=aid,
                    chosen_label=final[aid]['label'],
                    rejected=None,
                )
            )
            stats['add'] += 1

        for i, pair in enumerate(pairs):
            pair['pair_id'] = f'{osp.splitext(file_name)[0]}:{i}'
        stats['final'] += len(final)
        stats['images'] += 1

        rec: dict[str, Any] = dict(
            file_name=file_name,
            image_path=raw_image_path,
            reviewed_classes=sorted(reviewed, key=class_order.index),
            final_instances=list(final.values()),
            ignore_instances=ignores,
            pairs=pairs,
        )
        unviewed_mask = _extract_image_field(img_rows, 'unviewed_mask', parse_json=False)
        if unviewed_mask is not None:
            rec['unviewed_mask'] = str(unviewed_mask)
        viewport_coverage = _extract_image_field(img_rows, 'viewport_coverage', parse_json=True)
        if viewport_coverage is not None:
            rec['viewport_coverage'] = viewport_coverage
        unviewed_polygons = _extract_image_field(img_rows, 'unviewed_polygons', parse_json=True)
        if unviewed_polygons is not None:
            rec['unviewed_polygons'] = unviewed_polygons
        data_list.append(rec)

    metainfo: dict[str, Any] = dict(
        classes=class_order,
        jitter_iou=jitter_iou,
        conflict=conflict,
        class_map=norm_class_map,
        stats=dict(sorted(stats.items())),
    )
    if isinstance(source, (str, os.PathLike)):
        metainfo['source'] = osp.basename(os.fspath(source))
    return dict(metainfo=metainfo, data_list=data_list)


def build_pref_instances(
    rec: Mapping[str, Any],
    cls_map: Mapping[str, int],
    type_weights: Mapping[str, float] | None = None,
    ann_dir: str = '',
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build MMRotate ``(instances, pref)`` dicts for one image record.

    Every box of an image (approved, rejected, undecided) becomes one entry of
    ``instances`` so geometric transforms move both sides of each pair together;
    ``pref`` indexes into ``instances`` and is later unpacked by ``PackPrefDetInputs``.

    Args:
        rec: One entry from ``convert_telemetry(...)['data_list']``.
        cls_map: ``{class_name: class_id}`` mapping.
        type_weights: Optional multiplier per pair type name (0 drops the type).
        ann_dir: Base directory for resolving relative ``unviewed_mask`` paths.
    """
    weights = dict(type_weights or {})
    instances: list[dict[str, Any]] = []
    role: list[int] = []
    final_index: dict[str, int] = {}

    for inst in rec['final_instances']:
        final_index[str(inst['id'])] = len(instances)
        instances.append(dict(bbox=inst['poly'], bbox_label=cls_map[inst['label']], ignore_flag=0))
        role.append(ROLE_FINAL)
    for inst in rec.get('ignore_instances', []):
        instances.append(dict(bbox=inst['poly'], bbox_label=0, ignore_flag=1))
        role.append(ROLE_IGNORE)

    pairs: list[dict[str, Any]] = []
    rejected_index: dict[tuple[float, ...], int] = {}
    for pair in rec.get('pairs', []):
        weight = float(pair.get('weight', 1.0)) * weights.get(pair['type'], 1.0)
        if weight <= 0:
            continue
        chosen, rejected = -1, -1
        chosen_label, rejected_label = -1, -1
        if pair.get('chosen') is not None:
            chosen = final_index[str(pair['chosen'])]
            chosen_label = cls_map[pair['chosen_label']]
        if pair.get('rejected') is not None:
            rej = pair['rejected']
            rejected_label = cls_map[rej['label']]
            # One instance per distinct rejected box (a deletion is one pair per class).
            key = tuple(rej['poly'])
            if key not in rejected_index:
                rejected_index[key] = len(instances)
                instances.append(dict(bbox=rej['poly'], bbox_label=rejected_label, ignore_flag=1))
                role.append(ROLE_REJECTED)
            rejected = rejected_index[key]
        zoom_raw = pair.get('zoom_edit')
        zoom_edit = 0.0 if _is_missing(zoom_raw) else float(zoom_raw)
        pairs.append(
            dict(
                type=PAIR_TYPES[pair['type']],
                chosen=chosen,
                rejected=rejected,
                chosen_label=chosen_label,
                rejected_label=rejected_label,
                weight=weight,
                zoom_edit=zoom_edit,
            )
        )

    reviewed = rec.get('reviewed_classes')
    mask_rel = rec.get('unviewed_mask')
    mask_path = None
    if mask_rel:
        mask_path = (
            mask_rel if (osp.isabs(mask_rel) or not ann_dir) else osp.join(ann_dir, mask_rel)
        )

    pref = dict(
        role=role,
        pairs=pairs,
        reviewed_classes=None if reviewed is None else [cls_map[c] for c in reviewed],
        unviewed_mask_path=mask_path,
        viewport_coverage=rec.get('viewport_coverage'),
        unviewed_polygons=rec.get('unviewed_polygons'),
    )
    return instances, pref
