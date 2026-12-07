# Copyright (c) OpenMMLab. All rights reserved.
"""Collect the AI-TOD v2 assigner study into markdown tables.

Reads every run under ``work_root`` (as written by ``run_experiments.sh``):
the test metrics (``<run>/test/<ts>/<ts>.json``) and the val curves
(``<run>/<ts>/vis_data/scalars.json``). Seeds of the same config are listed
separately and as a mean. Writes ``results.md`` and ``results.json``::

    python tools/aitod_nwd/collect_results.py work_dirs/aitod_nwd
"""

import argparse
import glob
import json
import os.path as osp
import re
from collections import defaultdict

import numpy as np

MAIN = ('mAP', 'AP50', 'AP75', 'AP_vt', 'AP_t', 'AP_s', 'AP_m')
CLASSES = (
    'airplane',
    'bridge',
    'storage-tank',
    'ship',
    'swimming-pool',
    'vehicle',
    'person',
    'wind-mill',
)
SEED_RE = re.compile(r'_seed(\d+)$')
# Short labels of the study's arms (configs/aitod_nwd/README.md).
ARMS = {
    'rotated-faster-rcnn-le90_r50_fpn_1x_aitod': 'F1 Faster R-CNN, MaxIoU',
    'rotated-faster-rcnn-le90_r50_fpn_nwd-rka-1x_aitod': 'F2 Faster R-CNN, NWD-RKA',
    'convnext-t-dinov3_rtmdet-p2-12e-aitod': 'A1 RTMDet, DSL',
    'convnext-t-dinov3_rtmdet-p2-nwd-dsl-rka-12e-aitod': 'A2 RTMDet, NWD-DSL-RKA',
    'convnext-t-dinov3_rtmdet-p2-nwd-rka-k9-12e-aitod': 'A3 RTMDet, NWD-RKA k9',
    'convnext-t-dinov3_rtmdet-p2-nwd-rka-k3-12e-aitod': 'A4 RTMDet, NWD-RKA k3',
    'convnext-t-dinov3_rtmdet-p2-iou-rka-k3-12e-aitod': 'A5 RTMDet, IoU-RKA k3',
    'convnext-t-dinov3_rtmdet-p2-nwd-cost-dsl-12e-aitod': 'A6 RTMDet, NWD-cost DSL',
    'convnext-t-dinov3_rtmdet-p2-nwd-rka-k3-noign-12e-aitod': 'A7 RTMDet, NWD-RKA k3 no ignore',
    'convnext-t-dinov3_rtmdet-p2-fh-iou-12e-aitod': 'H1 RTMDet, FastHungarian IoU',
    'convnext-t-dinov3_rtmdet-p2-fh-nwd-12e-aitod': 'H2 RTMDet, FastHungarian NWD',
    'convnext-t-dinov3_rtmdet-p2-fh-nwd-k3-12e-aitod': 'H3 RTMDet, FastHungarian NWD k3',
    'convnext-t-dinov3_rtmdet-p2-tuned-dsl-12e-aitod': 'T1 RTMDet, advisor DSL',
    'convnext-t-dinov3_rtmdet-p2-tuned-nwd-dsl-rka-12e-aitod': 'T2 RTMDet, advisor NWD-DSL-RKA',
    'convnext-t-dinov3_rtmdet-p2-tuned-nwd-rka-12e-aitod': 'T3 RTMDet, advisor NWD-RKA',
    'convnext-t-dinov3_rtmdet-p2-tuned-fh-12e-aitod': 'T4 RTMDet, advisor FastHungarian',
    'convnext-t-dinov3_rtmdet-p2-nwd-dsl-rka-mink3-12e-aitod': 'M1 RTMDet, NWD-DSL-RKA min k 3',
}


def load_jsonl(path: str) -> list[dict]:
    """Rows of a JSON-lines file."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def read_test(run_dir: str, sub: str) -> dict[str, float]:
    """The last test metrics written under ``<run>/<sub>/<ts>/<ts>.json``."""
    test: dict[str, float] = {}
    for path in sorted(glob.glob(osp.join(run_dir, sub, '*', '*.json'))):
        with open(path) as f:
            data = json.load(f)
        if 'soda/mAP' in data:
            test = {k.removeprefix('soda/'): v for k, v in data.items() if k.startswith('soda/')}
    return test


def read_run(run_dir: str) -> dict | None:
    """Test metrics (with NMS, and without it if tested) and val curve of one run directory."""
    test = read_test(run_dir, 'test')
    curve: dict[int, float] = {}
    for path in sorted(glob.glob(osp.join(run_dir, '*', 'vis_data', 'scalars.json'))):
        for row in load_jsonl(path):
            if 'soda/mAP' in row:
                curve[int(row['step'])] = row['soda/mAP']
    if not test and not curve:
        return None
    name = osp.basename(run_dir.rstrip('/'))
    match = SEED_RE.search(name)
    config = SEED_RE.sub('', name)
    return dict(
        name=name,
        config=config,
        arm=ARMS.get(config, config),
        seed=int(match.group(1)) if match else 0,
        test=test,
        nonms=read_test(run_dir, 'test_nonms'),
        val_curve=dict(sorted(curve.items())),
    )


def fmt(v: float | None) -> str:
    """AP x 100 with one decimal, '-' if missing."""
    return '-' if v is None else f'{100 * v:.1f}'


def table(header: list[str], rows: list[list[str]]) -> str:
    """Markdown table."""
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(row) + ' |' for row in rows]
    return '\n'.join(lines)


def build_markdown(runs: list[dict]) -> str:
    """Test table (per run and per config mean), per-class table and val curves."""
    out = ['# AI-TOD v2 assigner study: results', '', '## Test split (AP x 100)', '']
    tested = [r for r in runs if r['test']]
    rows = [[r['arm'], str(r['seed'])] + [fmt(r['test'].get(k)) for k in MAIN] for r in tested]
    out += [table(['run', 'seed', *MAIN], rows), '']

    by_cfg: dict[str, list[dict]] = defaultdict(list)
    for r in tested:
        by_cfg[r['config']].append(r)
    multi = {c: rs for c, rs in by_cfg.items() if len(rs) > 1}
    if multi:
        out += ['## Seed mean ± half-range', '']
        rows = []
        for rs in multi.values():
            row = [rs[0]['arm'], str(len(rs))]
            for k in MAIN:
                v = np.array([r['test'][k] for r in rs])
                row.append(f'{100 * v.mean():.1f} ± {50 * (v.max() - v.min()):.1f}')
            rows.append(row)
        out += [table(['run', 'seeds', *MAIN], rows), '']

    nonms = [r for r in tested if r['nonms']]
    if nonms:
        out += ['## Test without NMS (AP x 100; with NMS in brackets)', '']
        rows = [
            [r['arm'], str(r['seed'])]
            + [f'{fmt(r["nonms"].get(k))} ({fmt(r["test"].get(k))})' for k in MAIN]
            for r in nonms
        ]
        out += [table(['run', 'seed', *MAIN], rows), '']

    out += ['## Per class (test, AP x 100)', '']
    rows = [
        [r['arm'], str(r['seed'])] + [fmt(r['test'].get(f'AP_{c}')) for c in CLASSES]
        for r in tested
    ]
    out += [table(['run', 'seed', *CLASSES], rows), '']

    out += ['## val mAP by epoch', '']
    steps = sorted({s for r in runs for s in r['val_curve']})
    rows = [[r['arm'], str(r['seed'])] + [fmt(r['val_curve'].get(s)) for s in steps] for r in runs]
    out += [table(['run', 'seed', *[f'ep {s}' for s in steps]], rows), '']
    return '\n'.join(out)


def main() -> None:
    """Entry point."""
    p = argparse.ArgumentParser(description='Collect AI-TOD assigner-study results')
    p.add_argument('work_root')
    args = p.parse_args()
    runs = []
    for run_dir in sorted(glob.glob(osp.join(args.work_root, '*'))):
        if osp.isdir(run_dir) and osp.basename(run_dir) != 'smoke':
            run = read_run(run_dir)
            if run is not None:
                runs.append(run)
    order = list(ARMS)
    runs.sort(key=lambda r: (order.index(r['config']) if r['config'] in order else 99, r['seed']))
    md = build_markdown(runs)
    with open(osp.join(args.work_root, 'results.md'), 'w') as f:
        f.write(md + '\n')
    with open(osp.join(args.work_root, 'results.json'), 'w') as f:
        json.dump(runs, f, indent=2)
    print(md)


if __name__ == '__main__':
    main()
