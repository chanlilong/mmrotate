# Copyright (c) OpenMMLab. All rights reserved.
"""Synthetic preference records from DOTA-format labels, for pipeline checks only.

Real telemetry rarely holds every pair type (the SODA-A sample has edits and deletions
but no additions or relabels). This perturbs ground-truth boxes into fake "AI" boxes so
that all four pair types and an ignore box go through the training code::

    python tools/rlhf/make_proxy_pref.py <split>/annfiles --out data/rlhf/proxy_pref.json

The output has the schema of ``parquet_to_pref.py``. It carries no human signal.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os.path as osp
import random

from parquet_to_pref import SODA_A_CLASSES


def _perturb(poly: list[float], rng: random.Random) -> list[float]:
    """Shift, scale and rotate a quadrilateral by a visible but moderate amount."""
    xs, ys = poly[0::2], poly[1::2]
    cx, cy = sum(xs) / 4, sum(ys) / 4
    size = math.sqrt(max((max(xs) - min(xs)) * (max(ys) - min(ys)), 1.0))
    dx, dy = (rng.uniform(-0.2, 0.2) * size for _ in range(2))
    scale = rng.uniform(0.8, 1.25)
    angle = math.radians(rng.uniform(-15, 15))
    cos, sin = math.cos(angle), math.sin(angle)
    out: list[float] = []
    for x, y in zip(xs, ys, strict=True):
        u, v = (x - cx) * scale, (y - cy) * scale
        out += [round(cx + dx + u * cos - v * sin, 3), round(cy + dy + u * sin + v * cos, 3)]
    return out


def _random_box(side: float, img_size: int, rng: random.Random) -> list[float]:
    cx, cy = (rng.uniform(side, img_size - side) for _ in range(2))
    w, h = side * rng.uniform(0.8, 2.0), side * rng.uniform(0.5, 1.0)
    angle = rng.uniform(0, math.pi)
    cos, sin = math.cos(angle), math.sin(angle)
    out: list[float] = []
    for u, v in ((-w, -h), (w, -h), (w, h), (-w, h)):
        out += [round(cx + (u * cos - v * sin) / 2, 3), round(cy + (u * sin + v * cos) / 2, 3)]
    return out


def make_records(
    ann_dir: str,
    classes: tuple[str, ...] = SODA_A_CLASSES,
    num_images: int = 8,
    min_objects: int = 6,
    max_objects: int = 80,
    img_suffix: str = 'jpg',
    img_size: int = 800,
    seed: int = 0,
) -> dict:
    """Pick images with a moderate number of objects and invent feedback on them."""
    rng = random.Random(seed)
    data_list = []
    for txt in sorted(glob.glob(osp.join(ann_dir, '*.txt'))):
        with open(txt) as f:
            lines = [ln.split() for ln in f if len(ln.split()) >= 9]
        lines = [ln for ln in lines if ln[8] in classes]
        if not min_objects <= len(lines) <= max_objects:
            continue
        stem = osp.splitext(osp.basename(txt))[0]
        final = [
            dict(id=f'{stem}:{i}', poly=[float(v) for v in ln[:8]], label=ln[8], origin='accepted')
            for i, ln in enumerate(lines)
        ]
        pairs: list[dict] = []
        order = list(range(len(final)))
        rng.shuffle(order)
        n = max(1, len(final) // 6)
        for kind, picks in (
            ('edit', order[:n]),
            ('add', order[n : 2 * n]),
            ('relabel', order[2 * n : 3 * n]),
        ):
            for i in picks:
                inst = final[i]
                rejected = None
                if kind == 'edit':
                    rejected = dict(
                        poly=_perturb(inst['poly'], rng), label=inst['label'], score=0.6
                    )
                    inst['origin'] = 'edited'
                elif kind == 'relabel':
                    other = rng.choice([c for c in classes if c != inst['label']])
                    rejected = dict(poly=inst['poly'], label=other, score=0.6)
                else:
                    inst['origin'] = 'added'
                pairs.append(
                    dict(
                        type=kind,
                        weight=1.0,
                        edit_iou=None,
                        chosen=inst['id'],
                        chosen_label=inst['label'],
                        rejected=rejected,
                    )
                )
        xs = [v for inst in final for v in inst['poly'][0::2]]
        side = max(6.0, (max(xs) - min(xs)) / 40)
        for _ in range(3):
            label = rng.choice(final)['label']
            pairs.append(
                dict(
                    type='delete',
                    weight=1.0,
                    edit_iou=None,
                    chosen=None,
                    chosen_label=None,
                    rejected=dict(poly=_random_box(side, img_size, rng), label=label, score=0.4),
                )
            )
        for i, pair in enumerate(pairs):
            pair['pair_id'] = f'{stem}:{i}'
        data_list.append(
            dict(
                file_name=f'{stem}.{img_suffix}',
                reviewed_classes=None,
                final_instances=final,
                ignore_instances=[dict(poly=_random_box(side, img_size, rng))],
                pairs=pairs,
            )
        )
        if len(data_list) == num_images:
            break
    return dict(
        metainfo=dict(classes=list(classes), source='proxy', seed=seed), data_list=data_list
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('ann_dir', help='folder of DOTA-format .txt labels')
    parser.add_argument('--out', required=True)
    parser.add_argument('--num-images', type=int, default=8)
    parser.add_argument('--img-suffix', default='jpg')
    parser.add_argument('--img-size', type=int, default=800)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    result = make_records(
        args.ann_dir,
        num_images=args.num_images,
        img_suffix=args.img_suffix,
        img_size=args.img_size,
        seed=args.seed,
    )
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=1)
    counts: dict[str, int] = {}
    for rec in result['data_list']:
        for pair in rec['pairs']:
            counts[pair['type']] = counts.get(pair['type'], 0) + 1
    print(f'{len(result["data_list"])} images, pairs {counts}; wrote {args.out}')


if __name__ == '__main__':
    main()
