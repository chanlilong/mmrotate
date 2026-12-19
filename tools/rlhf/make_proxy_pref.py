# Copyright (c) OpenMMLab. All rights reserved.
"""Synthetic ``ai_sets.parquet`` telemetry from DOTA-format labels, for pipeline checks.

Real telemetry rarely holds every pair type (the SODA-A sample has edits and deletions
but no additions or relabels). This perturbs ground-truth boxes into fake "AI" boxes and
writes an ``ai_sets.parquet`` table so that all four pair types and an ignore box go
through the exact same in-memory parquet dataloader as real exports::

    python tools/rlhf/make_proxy_pref.py <split>/annfiles --out data/rlhf/proxy_pref.parquet

It carries no human signal.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import os.path as osp
import random
from typing import Any

from mmrotate.rlhf.telemetry import POLY_KEYS, SODA_A_CLASSES, convert_telemetry, poly_iou


def _poly_cols(poly: list[float]) -> dict[str, float]:
    return dict(zip(POLY_KEYS, poly, strict=True))


def _perturb(poly: list[float], rng: random.Random) -> list[float]:
    """Shift, scale and rotate a quadrilateral enough to register as an edit pair."""
    xs, ys = poly[0::2], poly[1::2]
    cx, cy = sum(xs) / 4, sum(ys) / 4
    size = math.sqrt(max((max(xs) - min(xs)) * (max(ys) - min(ys)), 1.0))
    for _ in range(10):
        dx, dy = (rng.uniform(-0.25, 0.25) * size for _ in range(2))
        scale = rng.uniform(0.8, 1.25)
        angle = math.radians(rng.uniform(-15, 15))
        cos, sin = math.cos(angle), math.sin(angle)
        out: list[float] = []
        for x, y in zip(xs, ys, strict=True):
            u, v = (x - cx) * scale, (y - cy) * scale
            out += [round(cx + dx + u * cos - v * sin, 3), round(cy + dy + u * sin + v * cos, 3)]
        if poly_iou(poly, out) < 0.90:
            return out
    return [round(v + (0.3 * size if i % 2 == 0 else 0.0), 3) for i, v in enumerate(poly)]


def _random_box(side: float, img_size: int, rng: random.Random) -> list[float]:
    cx, cy = (rng.uniform(side, img_size - side) for _ in range(2))
    w, h = side * rng.uniform(0.8, 2.0), side * rng.uniform(0.5, 1.0)
    angle = rng.uniform(0, math.pi)
    cos, sin = math.cos(angle), math.sin(angle)
    out: list[float] = []
    for u, v in ((-w, -h), (w, -h), (w, h), (-w, h)):
        out += [round(cx + (u * cos - v * sin) / 2, 3), round(cy + (u * sin + v * cos) / 2, 3)]
    return out


def _row(
    set_: str,
    rlhf_label: str,
    ann_id: int,
    image_path: str,
    class_name: str,
    poly: list[float],
    partner_id: float | None = None,
    iou: float | None = None,
    score: float | None = None,
    status: str = 'done',
) -> dict[str, Any]:
    row: dict[str, Any] = dict(
        set=set_,
        rlhf_label=rlhf_label,
        det_job=1,
        annotation_id=ann_id,
        image_path=image_path,
        class_name=class_name,
        partner_id=partner_id,
        iou=iou,
        score=score,
        shown=True,
        status=status,
    )
    row.update(_poly_cols(poly))
    return row


def make_rows(
    ann_dir: str,
    classes: tuple[str, ...] = SODA_A_CLASSES,
    num_images: int = 8,
    min_objects: int = 6,
    max_objects: int = 80,
    img_suffix: str = 'jpg',
    img_size: int = 800,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Pick images with a moderate number of objects and invent ``ai_sets`` rows on them."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    images = 0
    next_id = 1
    for txt in sorted(glob.glob(osp.join(ann_dir, '*.txt'))):
        with open(txt) as f:
            lines = [ln.split() for ln in f if len(ln.split()) >= 9]
        lines = [ln for ln in lines if ln[8] in classes]
        if not min_objects <= len(lines) <= max_objects:
            continue
        stem = osp.splitext(osp.basename(txt))[0]
        image_path = f'{stem}.{img_suffix}'
        gt = [([float(v) for v in ln[:8]], ln[8]) for ln in lines]

        order = list(range(len(gt)))
        rng.shuffle(order)
        n = max(1, len(gt) // 6)
        edit_set = set(order[:n])
        add_set = set(order[n : 2 * n])
        relabel_set = set(order[2 * n : 3 * n])

        for i, (poly, label) in enumerate(gt):
            aid = next_id
            next_id += 1
            if i in add_set:
                rows.append(_row('approved', 'fn', aid, image_path, label, poly))
            elif i in edit_set:
                rej_poly = _perturb(poly, rng)
                rows.append(
                    _row(
                        'approved',
                        'tp_corrected',
                        aid,
                        image_path,
                        label,
                        poly,
                        partner_id=float(aid),
                    )
                )
                rows.append(
                    _row(
                        'ai',
                        'tp_corrected',
                        aid,
                        image_path,
                        label,
                        rej_poly,
                        partner_id=float(aid),
                        score=0.6,
                    )
                )
            elif i in relabel_set:
                other = rng.choice([c for c in classes if c != label])
                rows.append(
                    _row(
                        'approved',
                        'tp_corrected',
                        aid,
                        image_path,
                        label,
                        poly,
                        partner_id=float(aid),
                        iou=1.0,
                    )
                )
                rows.append(
                    _row(
                        'ai',
                        'tp_corrected',
                        aid,
                        image_path,
                        other,
                        poly,
                        partner_id=float(aid),
                        iou=1.0,
                        score=0.6,
                    )
                )
            else:
                rows.append(
                    _row(
                        'approved',
                        'tp_unchanged',
                        aid,
                        image_path,
                        label,
                        poly,
                        partner_id=float(aid),
                        iou=1.0,
                    )
                )
                rows.append(
                    _row(
                        'ai',
                        'tp_unchanged',
                        aid,
                        image_path,
                        label,
                        poly,
                        partner_id=float(aid),
                        iou=1.0,
                        score=0.8,
                    )
                )

        xs = [v for poly, _ in gt for v in poly[0::2]]
        side = max(6.0, (max(xs) - min(xs)) / 40)
        ignore_poly = _random_box(side, img_size, rng)
        rows.append(
            _row(
                'ai',
                'unresolved',
                next_id,
                image_path,
                gt[0][1],
                ignore_poly,
                score=0.3,
                status='pending',
            )
        )
        next_id += 1

        placed = [ignore_poly]
        for _ in range(3):
            _, label = rng.choice(gt)
            box = _random_box(side, img_size, rng)
            for _ in range(20):
                if all(poly_iou(box, p) < 0.3 for p in placed):
                    break
                box = _random_box(side, img_size, rng)
            placed.append(box)
            rows.append(
                _row(
                    'ai',
                    'fp',
                    next_id,
                    image_path,
                    label,
                    box,
                    score=0.4,
                    status='deleted',
                )
            )
            next_id += 1

        images += 1
        if images == num_images:
            break
    return rows


def write_proxy_parquet(
    ann_dir: str,
    out_path: str,
    classes: tuple[str, ...] = SODA_A_CLASSES,
    num_images: int = 8,
    min_objects: int = 6,
    max_objects: int = 80,
    img_suffix: str = 'jpg',
    img_size: int = 800,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Generate synthetic telemetry rows and write them to ``out_path`` as ``.parquet``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = make_rows(
        ann_dir,
        classes=classes,
        num_images=num_images,
        min_objects=min_objects,
        max_objects=max_objects,
        img_suffix=img_suffix,
        img_size=img_size,
        seed=seed,
    )
    parent = osp.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), out_path)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('ann_dir', help='folder of DOTA-format .txt labels')
    parser.add_argument('--out', required=True, help='output .parquet path')
    parser.add_argument('--num-images', type=int, default=8)
    parser.add_argument('--img-suffix', default='jpg')
    parser.add_argument('--img-size', type=int, default=800)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    rows = write_proxy_parquet(
        args.ann_dir,
        args.out,
        num_images=args.num_images,
        img_suffix=args.img_suffix,
        img_size=args.img_size,
        seed=args.seed,
    )
    result = convert_telemetry(rows, classes=SODA_A_CLASSES)
    counts: dict[str, int] = {}
    for rec in result['data_list']:
        for pair in rec['pairs']:
            counts[pair['type']] = counts.get(pair['type'], 0) + 1
    print(f'{len(result["data_list"])} images, pairs {counts}; wrote {args.out}')


if __name__ == '__main__':
    main()
