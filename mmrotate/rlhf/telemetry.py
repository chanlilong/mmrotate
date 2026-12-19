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
* deletions of the same object by several detection jobs are merged (``dedupe_iou``);
* keeping only some ``services`` keeps only *their* ``viewport_coverage``
  (``viewport_coverage_by_service``): a cell only another service searched holds
  approved boxes whose rows were dropped, and must not read as viewed background;
* ``exclude_image_annotators`` holds out every image anyone listed touched
  (``annotator_ids``, everyone with a review on the row's boxes, not only the decider);
* ``annotator_reliability`` is shrunk toward the mean by what it rests on
  (``annotator_reliability_n``), so a rate measured on three boxes is not trusted whole.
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


def _quad_to_rbox(poly: Sequence[float]) -> tuple[float, float, float, float, float]:
    """Convert a 4-corner quad ``[x1, y1, ..., x4, y4]`` to ``(cx, cy, w, h, theta)``."""
    x1, y1, x2, y2, x3, y3, x4, y4 = (float(v) for v in poly[:8])
    cx = (x1 + x2 + x3 + x4) * 0.25
    cy = (y1 + y2 + y3 + y4) * 0.25
    e1x = 0.5 * ((x2 - x1) + (x3 - x4))
    e1y = 0.5 * ((y2 - y1) + (y3 - y4))
    e2x = 0.5 * ((x3 - x2) + (x4 - x1))
    e2y = 0.5 * ((y3 - y2) + (y4 - y1))
    w = max(math.hypot(e1x, e1y), 1e-3)
    h = max(math.hypot(e2x, e2y), 1e-3)
    theta = math.atan2(e1y, e1x)
    return cx, cy, w, h, theta


def poly_w2_distance(p: Sequence[float], q: Sequence[float], s: float = 0.25) -> float:
    """Exact closed-form 2D rotated 2-Wasserstein distance between two 4-corner quads.

    Matches :func:`mmrotate.rlhf.likelihood.rotated_w2_distance` in float64 without
    requiring PyTorch. Exactly invariant to corner cyclic shifts, winding order,
    ``pi/2`` edge swaps, and arbitrary rotations of exact squares.
    """
    cx1, cy1, w1, h1, t1 = _quad_to_rbox(p)
    cx2, cy2, w2, h2, t2 = _quad_to_rbox(q)
    dth = t1 - t2
    c2 = math.cos(dth) ** 2
    s2 = math.sin(dth) ** 2
    w1_sq, h1_sq = w1 * w1, h1 * h1
    w2_sq, h2_sq = w2 * w2, h2 * h2
    tr_s1s2 = (w1_sq * w2_sq + h1_sq * h2_sq) * c2 + (w1_sq * h2_sq + h1_sq * w2_sq) * s2
    det_term = 2.0 * w1 * h1 * w2 * h2
    cross = math.sqrt(max(tr_s1s2 + det_term, 0.0))
    shape_sq = max(w1_sq + h1_sq + w2_sq + h2_sq - 2.0 * cross, 0.0)
    return math.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2 + s * shape_sq)


def _row_zoom(row: Row) -> float | None:
    zoom_val = row.get('zoom_edit')
    if _is_missing(zoom_val):
        zoom_val = row.get('zoom')
    if _is_missing(zoom_val):
        return None
    z = float(zoom_val)
    return round(z, 4) if math.isfinite(z) and z > 0 else None


def _reliability(row: Row) -> tuple[float, float | None] | None:
    """``(rate, n)`` of a row's ``annotator_reliability``; ``None`` when unmeasured."""
    rel_raw = row.get('annotator_reliability')
    if _is_missing(rel_raw):
        return None
    rel = float(rel_raw)
    if not math.isfinite(rel):
        return None
    n_raw = row.get('annotator_reliability_n')
    n = None if _is_missing(n_raw) else float(n_raw)
    return rel, n if n is not None and math.isfinite(n) and n >= 0 else None


def reliability_prior(rows: Iterable[Row]) -> float | None:
    """Mean reliability over distinct annotators, weighted by ``annotator_reliability_n``.

    The point a thinly measured rate is shrunk toward. Unweighted when no row says
    what its rate rests on; ``None`` when no row carries a rate at all.
    """
    seen: dict[object, tuple[float, float | None]] = {}
    for row in rows:
        rel = _reliability(row)
        if rel is None:
            continue
        uid = row.get('annotator_id')
        seen[None if _is_missing(uid) else int(float(uid))] = rel
    if not seen:
        return None
    weighted = [(r, n) for r, n in seen.values() if n]
    if weighted:
        return sum(r * n for r, n in weighted) / sum(n for _, n in weighted)
    return sum(r for r, _ in seen.values()) / len(seen)


def _pair_weight(
    row: Row,
    base: float,
    use_reliability_weight: bool,
    reliability_floor: float,
    prior: float | None = None,
    prior_n: float = 0.0,
) -> float:
    """``base`` times the annotator's reliability, shrunk and floored.

    ``(n * rate + prior_n * prior) / (n + prior_n)``: a rate resting on ``n`` decisions
    counts as much as ``prior_n`` decisions at the mean. Rows without
    ``annotator_reliability_n`` (older exports) keep their rate as it is.
    """
    if not use_reliability_weight:
        return round(base, 4)
    measured = _reliability(row)
    if measured is None:
        return round(base, 4)
    rel, n = measured
    if prior is not None and prior_n > 0 and n is not None:
        rel = (n * rel + prior_n * prior) / (n + prior_n)
    return round(base * max(rel, reliability_floor), 4)


def _row_annotators(row: Row) -> set[int]:
    """Everyone a row names: ``annotator_ids`` (a JSON list) and ``annotator_id``."""
    out: set[int] = set()
    uid = row.get('annotator_id')
    if not _is_missing(uid):
        out.add(int(float(uid)))
    ids = row.get('annotator_ids')
    if not _is_missing(ids):
        raw = json.loads(ids) if isinstance(ids, str) else _to_plain(ids)
        if isinstance(raw, (list, tuple)):
            out.update(int(float(i)) for i in raw if not _is_missing(i))
    return out


def _cell_key(row: Row) -> tuple[float, float, float, float] | None:
    """The pixel rectangle of the cell a row was judged in, when the export says."""
    vals = [row.get(k) for k in ('cell_x0', 'cell_y0', 'cell_x1', 'cell_y1')]
    if any(_is_missing(v) for v in vals):
        return None
    return tuple(float(v) for v in vals)  # type: ignore[return-value]


def _centroid(poly: Sequence[Sequence[float]]) -> Point:
    pts = [(float(p[0]), float(p[1])) for p in poly]
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def _coverage_for_services(
    rows: Sequence[Row],
    dropped: Sequence[Row],
    services: set[str],
    stats: Counter[str],
) -> list[Any] | None:
    """The ``viewport_coverage`` of the kept ``services`` only.

    ``viewport_coverage_by_service`` when the export has it. Older exports carry one
    list for the whole image; there every item lying in a cell that only a dropped
    service searched is removed (each item of that export sits inside one cell), so
    those cells read as unviewed. ``None`` when the image carries no coverage.
    """
    by_service = _extract_image_field(rows, 'viewport_coverage_by_service', parse_json=True)
    if isinstance(by_service, dict):
        stats['coverage_by_service'] += 1
        return [item for svc, items in by_service.items() if svc in services for item in items]
    coverage = _extract_image_field(rows, 'viewport_coverage', parse_json=True)
    if coverage is None or not dropped:
        return coverage
    kept_cells = {k for r in rows if (k := _cell_key(r)) is not None}
    lost = {k for r in dropped if (k := _cell_key(r)) is not None} - kept_cells
    if any(_cell_key(r) is None for r in dropped):
        stats['coverage_service_cells_unknown'] += 1
    if not lost:
        return coverage

    def in_lost_cell(item: Mapping[str, Any]) -> bool:
        x, y = _centroid(item['poly'])
        return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in lost)

    kept = [item for item in coverage if not in_lost_cell(item)]
    stats['coverage_items_dropped_service'] += len(coverage) - len(kept)
    return kept


def _parse_model_classes(val: object) -> list[str]:
    if _is_missing(val):
        return []
    raw = json.loads(val) if isinstance(val, str) else _to_plain(val)
    if isinstance(raw, (list, tuple)):
        return [str(c) for c in raw if c]
    return []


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
    jitter_screen_px: float | None = 2.0,
    conflict: str = 'ignore',
    conflict_iou: float = 0.5,
    dedupe_iou: float = 0.5,
    fn_per_job: bool = False,
    include_unshown: bool = False,
    use_reliability_weight: bool = True,
    reliability_floor: float = 0.1,
    reliability_prior_n: float = 20.0,
    finished_only: bool = True,
    services: Sequence[str] | None = None,
    exclude_image_annotators: Sequence[int] | None = None,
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
            than an edit pair when ``zoom_edit`` is absent (or ``jitter_screen_px`` is
            ``None``).
        jitter_screen_px: Screen-pixel rotated-W2 jitter threshold (``W2 * zoom_edit``)
            applied whenever ``zoom_edit > 0`` is logged (per ``RLHF_DPO_GUIDE.md``
            Part 4.1). Set to ``None`` to always use ``jitter_iou``.
        conflict: ``'ignore'`` drops a deletion overlapping an unresolved AI box;
            ``'delete'`` keeps it.
        conflict_iou: IoU threshold for unresolved-box conflict detection.
        dedupe_iou: IoU threshold for merging duplicate false positives across jobs.
        fn_per_job: Keep per-job ``fn`` flags as additions even when another job proposed
            the same approved box.
        include_unshown: Include AI rows with ``shown == False``.
        use_reliability_weight: Multiply pair weights by ``annotator_reliability`` when
            present (clamped below at ``reliability_floor``).
        reliability_floor: Minimum reliability multiplier when ``use_reliability_weight``
            is enabled.
        reliability_prior_n: Pseudo-count shrinking each ``annotator_reliability``
            toward the mean (:func:`reliability_prior`) by its
            ``annotator_reliability_n``; ``0`` uses the raw rate.
        finished_only: Skip rows whose ``cell_finished`` column is explicitly ``False``.
        services: Optional allowlist of ``service`` names to keep. The image's
            ``viewport_coverage`` is narrowed to the cells those services searched.
        exclude_image_annotators: Optional annotator IDs to hold out at the **image**
            level (drops whole images touched by those annotators -- anyone in a
            row's ``annotator_ids``, not only its deciding ``annotator_id`` -- so
            ``final_instances`` is never partially hollowed out).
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
    service_set = None if services is None else set(services)
    excluded_annotators = (
        None if exclude_image_annotators is None else {int(a) for a in exclude_image_annotators}
    )
    stats: Counter[str] = Counter()

    def key_of(row: Row) -> str:
        raw_path = str(row['image_path'])
        return osp.basename(raw_path) if group_by == 'basename' else raw_path

    by_image: dict[str, list[Row]] = defaultdict(list)
    dropped_by_service: dict[str, list[Row]] = defaultdict(list)
    paths_by_key: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if finished_only:
            cf = row.get('cell_finished')
            if not _is_missing(cf) and not bool(cf):
                stats['skipped_unfinished_cell'] += 1
                continue
        if service_set is not None:
            svc = row.get('service')
            if _is_missing(svc) or str(svc) not in service_set:
                stats['skipped_service'] += 1
                dropped_by_service[key_of(row)].append(row)
                continue
        key = key_of(row)
        by_image[key].append(row)
        paths_by_key[key].add(str(row['image_path']))
    # two images sharing a basename would be trained as one, under the first one's
    # coverage: say so rather than guess
    stats['basename_collisions'] += sum(1 for p in paths_by_key.values() if len(p) > 1)
    prior = reliability_prior(r for img_rows in by_image.values() for r in img_rows)

    def weigh(row: Row, base: float) -> float:
        return _pair_weight(
            row, base, use_reliability_weight, reliability_floor, prior, reliability_prior_n
        )

    data_list: list[dict[str, Any]] = []
    for image_key in sorted(by_image):
        img_rows = by_image[image_key]
        if excluded_annotators is not None:
            img_annotators = {uid for r in img_rows for uid in _row_annotators(r)}
            if img_annotators & excluded_annotators:
                stats['images_excluded_annotator'] += 1
                continue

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
        for r in img_rows:
            for mc in _parse_model_classes(r.get('model_classes')):
                reviewed.update(map_class(mc, class_order, norm_class_map))
            prompt_val = r.get('prompt')
            if not _is_missing(prompt_val) and str(prompt_val):
                reviewed.update(map_class(str(prompt_val), class_order, norm_class_map))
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
            zoom_edit = _row_zoom(r)
            if label == 'fp':
                if conflict == 'ignore' and any(
                    poly_iou(poly, g['poly']) >= conflict_iou for g in ignores
                ):
                    stats['delete_dropped_ignore_conflict'] += 1
                    continue
                if not ai_classes:
                    stats['delete_dropped_unmapped_class'] += 1
                    continue
                deletes.append(
                    dict(poly=poly, classes=ai_classes, score=score, zoom_edit=zoom_edit, row=r)
                )
            elif label in ACCEPT_LABELS and not _is_missing(r.get('partner_id')):
                chosen = final.get(str(int(float(r['partner_id']))))
                if chosen is None:
                    stats['pair_dropped_missing_partner'] += 1
                    continue
                iou_raw = r.get('iou')
                iou = poly_iou(poly, chosen['poly']) if _is_missing(iou_raw) else float(iou_raw)
                # A prompt spanning several classes carries no class verdict of its own.
                ai_label = ai_classes[0] if len(ai_classes) == 1 else chosen['label']
                used_screen_jitter = (
                    jitter_screen_px is not None and zoom_edit is not None and zoom_edit > 0
                )
                if used_screen_jitter:
                    assert jitter_screen_px is not None and zoom_edit is not None
                    is_geom_jitter = (
                        poly_w2_distance(poly, chosen['poly']) * zoom_edit < jitter_screen_px
                    )
                else:
                    is_geom_jitter = iou >= jitter_iou

                weight = weigh(r, 1.0)
                if is_geom_jitter:
                    if ai_label == chosen['label']:
                        stats['accept'] += 1
                        if used_screen_jitter:
                            stats['accept_screen_jitter'] += 1
                        continue
                    rel_pair: dict[str, Any] = dict(
                        type='relabel',
                        weight=weight,
                        edit_iou=round(iou, 4),
                        chosen=chosen['id'],
                        chosen_label=chosen['label'],
                        rejected=dict(poly=chosen['poly'], label=ai_label, score=score),
                    )
                    if zoom_edit is not None:
                        rel_pair['zoom_edit'] = zoom_edit
                    pairs.append(rel_pair)
                    stats['relabel'] += 1
                else:
                    chosen['origin'] = 'edited'
                    edit_pair: dict[str, Any] = dict(
                        type='edit',
                        weight=weight,
                        edit_iou=round(iou, 4),
                        chosen=chosen['id'],
                        chosen_label=chosen['label'],
                        rejected=dict(poly=poly, label=ai_label, score=score),
                    )
                    if zoom_edit is not None:
                        edit_pair['zoom_edit'] = zoom_edit
                    pairs.append(edit_pair)
                    stats['edit'] += 1
                    # Under decoupled heads, edit pairs are localization-only; emit an
                    # accompanying relabel pair when the unambiguous class also changed.
                    if ai_label != chosen['label']:
                        rel_pair = dict(
                            type='relabel',
                            weight=weight,
                            edit_iou=round(iou, 4),
                            chosen=chosen['id'],
                            chosen_label=chosen['label'],
                            rejected=dict(poly=chosen['poly'], label=ai_label, score=score),
                        )
                        if zoom_edit is not None:
                            rel_pair['zoom_edit'] = zoom_edit
                        pairs.append(rel_pair)
                        stats['relabel'] += 1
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
            base_w = 1.0 / len(d['classes'])
            del_w = weigh(d['row'], base_w)
            for name in d['classes']:
                del_pair: dict[str, Any] = dict(
                    type='delete',
                    weight=del_w,
                    edit_iou=None,
                    chosen=None,
                    chosen_label=None,
                    rejected=dict(poly=d['poly'], label=name, score=d['score']),
                )
                if d['zoom_edit'] is not None:
                    del_pair['zoom_edit'] = d['zoom_edit']
                pairs.append(del_pair)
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
            add_pair: dict[str, Any] = dict(
                type='add',
                weight=weigh(r, 1.0),
                edit_iou=None,
                chosen=aid,
                chosen_label=final[aid]['label'],
                rejected=None,
            )
            add_zoom = _row_zoom(r)
            if add_zoom is not None:
                add_pair['zoom_edit'] = add_zoom
            pairs.append(add_pair)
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
        if service_set is None:
            viewport_coverage = _extract_image_field(img_rows, 'viewport_coverage', parse_json=True)
        else:
            viewport_coverage = _coverage_for_services(
                img_rows, dropped_by_service.get(image_key, []), service_set, stats
            )
        if viewport_coverage is not None:
            rec['viewport_coverage'] = viewport_coverage
        unviewed_polygons = _extract_image_field(img_rows, 'unviewed_polygons', parse_json=True)
        if unviewed_polygons is not None:
            rec['unviewed_polygons'] = unviewed_polygons
        data_list.append(rec)

    metainfo: dict[str, Any] = dict(
        classes=class_order,
        jitter_iou=jitter_iou,
        jitter_screen_px=jitter_screen_px,
        conflict=conflict,
        class_map=norm_class_map,
        reliability_prior=None if prior is None else round(prior, 4),
        reliability_prior_n=reliability_prior_n,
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
