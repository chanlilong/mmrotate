# Copyright (c) OpenMMLab. All rights reserved.
"""Turn an annotation-tool ``ai_sets.parquet`` export into preference records.

The export (qgis_annotations, ``make rlhf-export``) lists, for every detection job and
finished cell, the boxes the AI proposed (``set == 'ai'``) next to the approved boxes
(``set == 'approved'``). This script folds that into one JSON record per image, the
format ``PrefDOTADataset`` (mmrotate/rlhf) reads::

    {"metainfo": {...},
     "data_list": [{"file_name": ..., "reviewed_classes": [...],
                    "final_instances":  [{"id", "poly", "label", "origin"}],
                    "ignore_instances": [{"poly"}],
                    "pairs": [{"pair_id", "type", "weight", "edit_iou", "chosen",
                               "chosen_label", "rejected": {"poly", "label", "score"}}]}]}

``chosen`` is the ``id`` of a final instance (``null`` for a deletion), ``rejected`` is the
AI box the human turned down (``null`` for an addition). Rules:

* approved boxes are de-duplicated by ``annotation_id`` per image (the export repeats the
  final set once per detection job);
* an AI box with an approved partner is an *accept* (no pair) when their IoU is at least
  ``--jitter-iou``, an *edit* pair otherwise, and a *relabel* pair when the geometry was
  accepted but the AI class maps to one other dataset class;
* an AI ``fp`` is a *delete* pair, one per class the AI class maps to, the weight shared;
* an approved ``fn`` is an *add* pair only if no detection job of that image proposed it
  (``--fn-per-job`` keeps the export's per-job reading);
* an ``unresolved`` AI box is an ignore box, and a deletion that overlaps one is dropped
  (``--conflict delete`` keeps the deletion instead);
* deletions of the same object by several detection jobs are merged (``--dedupe-iou``).

Needs only the standard library and pyarrow, so it runs outside the training image::

    python tools/rlhf/parquet_to_pref.py soda-a-ai-sets.parquet --out data/rlhf/pref.json
"""

from __future__ import annotations

import argparse
import json
import os.path as osp
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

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
Row = dict[str, object]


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


def map_class(name: str, classes: Sequence[str], class_map: dict[str, list[str]]) -> list[str]:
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
    return [round(float(row[k]), 3) for k in POLY_KEYS]  # type: ignore[arg-type]


def convert(
    rows: Sequence[Row],
    classes: Sequence[str] = SODA_A_CLASSES,
    class_map: dict[str, list[str]] | None = None,
    jitter_iou: float = 0.95,
    conflict: str = 'ignore',
    conflict_iou: float = 0.5,
    dedupe_iou: float = 0.5,
    fn_per_job: bool = False,
    include_unshown: bool = False,
) -> dict:
    """Fold ``ai_sets`` rows into per-image preference records (see the module docstring)."""
    class_map = class_map or {}
    stats: Counter[str] = Counter()
    by_image: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        by_image[osp.basename(str(row['image_path']))].append(row)

    data_list = []
    for file_name in sorted(by_image):
        img_rows = by_image[file_name]
        ai_rows = [r for r in img_rows if r['set'] == 'ai']
        approved_rows = [r for r in img_rows if r['set'] == 'approved']

        # Final set: one entry per approved annotation, whatever the number of jobs.
        final: dict[str, dict] = {}
        proposed: set[str] = set()  # approved boxes some job did propose
        for r in approved_rows:
            aid = str(r['annotation_id'])
            if r['rlhf_label'] != 'fn':
                proposed.add(aid)
            if aid in final:
                continue
            labels = map_class(str(r['class_name']), classes, class_map)
            if len(labels) != 1:
                stats['approved_dropped_unmapped_class'] += 1
                continue
            final[aid] = dict(id=aid, poly=_poly(r), label=labels[0], origin='accepted')

        reviewed: set[str] = set()
        for r in ai_rows:
            reviewed.update(map_class(str(r['class_name']), classes, class_map))
        reviewed.update(f['label'] for f in final.values())

        ignores = [dict(poly=_poly(r)) for r in ai_rows if r['rlhf_label'] == 'unresolved']
        stats['ignore'] += len(ignores)

        pairs: list[dict] = []
        deletes: list[dict] = []
        for r in ai_rows:
            label = r['rlhf_label']
            if not include_unshown and r.get('shown') is False:
                stats['ai_skipped_unshown'] += 1
                continue
            ai_classes = map_class(str(r['class_name']), classes, class_map)
            score = None if r.get('score') is None else round(float(r['score']), 4)  # type: ignore[arg-type]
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
            elif label in ACCEPT_LABELS and r.get('partner_id') is not None:
                chosen = final.get(str(int(float(r['partner_id']))))  # type: ignore[arg-type]
                if chosen is None:
                    stats['pair_dropped_missing_partner'] += 1
                    continue
                iou = poly_iou(poly, chosen['poly']) if r.get('iou') is None else float(r['iou'])  # type: ignore[arg-type]
                # A prompt spanning several classes carries no class verdict of its own.
                ai_label = ai_classes[0] if len(ai_classes) == 1 else chosen['label']
                zoom_val = r.get('zoom_edit', r.get('zoom'))
                zoom_edit = None if zoom_val is None else round(float(zoom_val), 4)  # type: ignore[arg-type]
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
                pair_rec: dict[str, object] = dict(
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
        merged: list[dict] = []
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
        data_list.append(
            dict(
                file_name=file_name,
                reviewed_classes=sorted(reviewed, key=list(classes).index),
                final_instances=list(final.values()),
                ignore_instances=ignores,
                pairs=pairs,
            )
        )

    metainfo = dict(
        classes=list(classes),
        jitter_iou=jitter_iou,
        conflict=conflict,
        class_map=class_map,
        stats=dict(sorted(stats.items())),
    )
    return dict(metainfo=metainfo, data_list=data_list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('parquet', help='ai_sets.parquet from the annotation tool')
    parser.add_argument('--out', required=True, help='output JSON path')
    parser.add_argument('--classes', nargs='+', default=list(SODA_A_CLASSES))
    parser.add_argument(
        '--ai-class-map',
        nargs='*',
        default=['vehicle=small-vehicle,large-vehicle'],
        help='telemetry class -> dataset classes, e.g. vehicle=small-vehicle,large-vehicle',
    )
    parser.add_argument('--jitter-iou', type=float, default=0.95)
    parser.add_argument('--conflict', choices=('ignore', 'delete'), default='ignore')
    parser.add_argument('--dedupe-iou', type=float, default=0.5)
    parser.add_argument('--fn-per-job', action='store_true')
    parser.add_argument('--include-unshown', action='store_true')
    return parser.parse_args()


def main() -> None:
    import pyarrow.parquet as pq

    args = parse_args()
    rows = pq.read_table(args.parquet).to_pylist()
    result = convert(
        rows,
        classes=args.classes,
        class_map=parse_class_map(args.ai_class_map),
        jitter_iou=args.jitter_iou,
        conflict=args.conflict,
        dedupe_iou=args.dedupe_iou,
        fn_per_job=args.fn_per_job,
        include_unshown=args.include_unshown,
    )
    result['metainfo']['source'] = osp.basename(args.parquet)
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=1)
    for key, value in result['metainfo']['stats'].items():
        print(f'{key:36s} {value}')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
