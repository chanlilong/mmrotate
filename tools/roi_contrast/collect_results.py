# Copyright (c) OpenMMLab. All rights reserved.
"""Collect the RoI-contrastive study into markdown tables.

Reads the run directories under ``work_root`` (as ``run_experiments.sh`` leaves them):
detection metrics of the test split (``<run>/test/<ts>/<ts>.json``), the validation curves
of ``BoxRetrievalMetric`` (``<run>/<ts>/vis_data/scalars.json``) and the box-retrieval
reports (``eval/<tag>/box_retrieval.json``) and the box linear probes
(``eval/<tag>/linear_probe.json``). Writes ``results.md`` and ``results.json``::

    python tools/roi_contrast/collect_results.py work_dirs/soda_dinov3_roi_contrast \\
        --baseline work_dirs/soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda
"""

from __future__ import annotations

import argparse
import glob
import json
import os.path as osp

DETECTION = ('mAP', 'AP50', 'AP75', 'AP_eS', 'AP_rS', 'AP_gS', 'AP_N')
RETRIEVAL = ('map_r', 'knn1', 'proto1', 'proto3', 'loose_knn1', 'loose_proto1', 'eff_rank')
SPLIT = ('seen_map_r', 'novel_map_r', 'seen_knn1', 'novel_knn1', 'seen_proto1', 'novel_proto1')
#: The setting qgis_annotations reads a plain detector at (docs/BOX_VECTORS.md there).
QGIS_DEFAULT = ('head_cls', 8, 'mean')


def detection_of(run_dir: str) -> dict[str, float]:
    """``soda/*`` metrics of the newest test of a run, without the prefix; {} if none."""
    out: dict[str, float] = {}
    for path in sorted(glob.glob(osp.join(run_dir, 'test', '*', '*.json'))):
        with open(path) as f:
            data = json.load(f)
        if 'soda/mAP' in data:
            out = {k.removeprefix('soda/'): v for k, v in data.items() if k.startswith('soda/')}
    return out


def validation_of(run_dir: str) -> dict[int, dict[str, float]]:
    """``{epoch: {top1, top3, micro_top1, knn1[, mAP]}}`` of a run's validation loop."""
    keys = (
        'retrieval/top1',
        'retrieval/top3',
        'retrieval/micro_top1',
        'retrieval/knn1',
        'soda/mAP',
    )
    out: dict[int, dict[str, float]] = {}
    for path in sorted(glob.glob(osp.join(run_dir, '*', 'vis_data', 'scalars.json'))):
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for row in rows:
            if 'retrieval/top1' in row:
                out[int(row['step'])] = {k.split('/')[-1]: row[k] for k in keys if k in row}
    return dict(sorted(out.items()))


def validation_tables(curves: dict[str, dict[int, dict[str, float]]]) -> list[str]:
    lines = [
        '### Validation of the embedding (val_mini, every epoch)',
        '',
        '`top1` / `top3`: the class of a ground-truth box is the nearest class prototype / among '
        'the three nearest (macro over classes). The checkpoint hook keeps the best `top1`.',
        '',
    ]
    for name, curve in curves.items():
        cols = list(dict.fromkeys(k for row in curve.values() for k in row))
        best = max(curve, key=lambda e: curve[e]['top1'])
        lines += [
            f'{name} (best top1 at epoch {best}):',
            '',
            '| epoch | ' + ' | '.join(cols) + ' |',
            '|---|' + '---|' * len(cols),
        ]
        for epoch, row in curve.items():
            lines.append(f'| {epoch} | ' + ' | '.join(fmt(row.get(c)) for c in cols) + ' |')
        lines.append('')
    return lines


def fmt(v: float | None, scale: float = 1.0, nd: int = 3) -> str:
    return '-' if v is None or v != v else f'{v * scale:.{nd}f}'


def detection_table(runs: dict[str, dict[str, float]]) -> list[str]:
    classes = sorted({k for m in runs.values() for k in m if k not in DETECTION})
    lines = [
        '### Detection, SODA-A test split (AP x 100)',
        '',
        '| run | ' + ' | '.join(DETECTION) + ' |',
        '|---|' + '---|' * len(DETECTION),
    ]
    for name, m in runs.items():
        lines.append(f'| {name} | ' + ' | '.join(fmt(m.get(k), 100, 1) for k in DETECTION) + ' |')
    lines += [
        '',
        '| run | ' + ' | '.join(c.removeprefix('AP_') for c in classes) + ' |',
        '|---|' + '---|' * len(classes),
    ]
    for name, m in runs.items():
        lines.append(f'| {name} | ' + ' | '.join(fmt(m.get(k), 100, 1) for k in classes) + ' |')
    return lines


def pick(report: dict, reading: str, stride: int, pooling: str) -> dict | None:
    for row in report['rows']:
        if (row['reading'], row['stride'], row['pooling']) == (reading, stride, pooling):
            return row
    return None


def best(report: dict, reading: str | None = None, key: str = 'map_r') -> dict | None:
    rows = [r for r in report['rows'] if reading is None or r['reading'] == reading]
    rows = [r for r in rows if r[key] == r[key]]
    return max(rows, key=lambda r: r[key]) if rows else None


def retrieval_tables(reports: dict[str, dict]) -> list[str]:
    lines = [
        '### Box retrieval (macro over classes; a query never sees its own image)',
        '',
        'One row per checkpoint and reading: the stride and pooling with the best MAP@R, and '
        'the setting qgis_annotations reads a plain detector at (`head_cls`, stride 8, mean).',
        '',
        '| checkpoint | reading | stride | pooling | dim | ' + ' | '.join(RETRIEVAL) + ' |',
        '|---|---|---|---|---|' + '---|' * len(RETRIEVAL),
    ]

    def line(tag: str, row: dict, cols: tuple[str, ...]) -> str:
        nd = {'eff_rank': 1}
        cells = ' | '.join(fmt(row.get(c), 1, nd.get(c, 3)) for c in cols)
        return (
            f'| {tag} | {row["reading"]} | {row["stride"]} | {row["pooling"]} | {row["dim"]} | '
            f'{cells} |'
        )

    chosen: dict[str, list[dict]] = {}
    for tag, report in reports.items():
        rows = []
        for reading in dict.fromkeys(r['reading'] for r in report['rows']):
            row = best(report, reading)
            if row is not None:
                rows.append(row)
        default = pick(report, *QGIS_DEFAULT)
        if default is not None and default not in rows:
            rows.append(default)
        chosen[tag] = rows
        lines += [line(tag, row, RETRIEVAL) for row in rows]
    if any(r.get('novel') for r in reports.values()):
        lines += [
            '',
            '### Seen and held-out classes',
            '',
            'Held-out classes: '
            + ', '.join(
                dict.fromkeys(r['classes'][c] for r in reports.values() for c in r.get('novel', []))
            )
            + '. Only the hold-out run trained without their labels; for the other '
            'checkpoints the split shows how hard these classes are.',
            '',
            '| checkpoint | reading | stride | pooling | dim | ' + ' | '.join(SPLIT) + ' |',
            '|---|---|---|---|---|' + '---|' * len(SPLIT),
        ]
        for tag, rows in chosen.items():
            lines += [line(tag, row, SPLIT) for row in rows if 'novel_map_r' in row]
    lines += [
        '',
        '### Stride and pooling of the `embed` reading (MAP@R / prototype top-1)',
        '',
    ]
    for tag, report in reports.items():
        rows = [r for r in report['rows'] if r['reading'] == 'embed']
        if not rows:
            continue
        strides = sorted({r['stride'] for r in rows})
        poolings = list(dict.fromkeys(r['pooling'] for r in rows))
        lines += [
            f'{tag} (GeM p {report["gem_p"]:.2f}):',
            '',
            '| pooling | ' + ' | '.join(f'stride {s}' for s in strides) + ' |',
            '|---|' + '---|' * len(strides),
        ]
        for p in poolings:
            cells = []
            for s in strides:
                row = pick(report, 'embed', s, p)
                cells.append('-' if row is None else f'{fmt(row["map_r"])} / {fmt(row["proto1"])}')
            lines.append(f'| {p} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    return lines


PROBE = ('top1', 'bal_top1', 'seen_bal_top1', 'novel_bal_top1')


def probe_table(probes: dict[str, dict]) -> list[str]:
    """One row per checkpoint and reading of ``tools/roi_contrast/linear_probe.py``."""
    lines = [
        '### Box linear probe (logistic regression on frozen box vectors)',
        '',
        '`bal_top1`: class-balanced top-1. `seen` / `novel`: the classes outside / inside the '
        'held-out set (labelled for every probe; only the hold-out run pre-trained without them).',
        '',
        '| checkpoint | reading | stride | pooling | dim | ' + ' | '.join(PROBE) + ' |',
        '|---|---|---|---|---|' + '---|' * len(PROBE),
    ]
    for tag, report in probes.items():
        for row in report['rows']:
            cells = ' | '.join(fmt(row.get(c)) for c in PROBE)
            lines.append(
                f'| {tag} | {row["reading"]} | {row["stride"]} | {row["pooling"]} | '
                f'{row["dim"]} | {cells} |'
            )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('work_root')
    parser.add_argument('--baseline', help='run directory of the baseline detector')
    args = parser.parse_args()

    detection: dict[str, dict[str, float]] = {}
    curves: dict[str, dict[int, dict[str, float]]] = {}
    if args.baseline:
        metrics = detection_of(args.baseline)
        if metrics:
            detection['baseline (6e)'] = metrics
    for run_dir in sorted(glob.glob(osp.join(args.work_root, '*'))):
        metrics = detection_of(run_dir)
        if metrics:
            detection[osp.basename(run_dir)] = metrics
        curve = validation_of(run_dir)
        if curve:
            curves[osp.basename(run_dir)] = curve
    reports: dict[str, dict] = {}
    for path in sorted(glob.glob(osp.join(args.work_root, 'eval', '*', 'box_retrieval.json'))):
        with open(path) as f:
            reports[osp.basename(osp.dirname(path))] = json.load(f)
    probes: dict[str, dict] = {}
    for path in sorted(glob.glob(osp.join(args.work_root, 'eval', '*', 'linear_probe.json'))):
        with open(path) as f:
            probes[osp.basename(osp.dirname(path))] = json.load(f)

    lines: list[str] = []
    if detection:
        lines += detection_table(detection) + ['']
    if curves:
        lines += validation_tables(curves)
    if reports:
        lines += retrieval_tables(reports)
    if probes:
        lines += [''] + probe_table(probes)
    text = '\n'.join(lines) + '\n'
    with open(osp.join(args.work_root, 'results.md'), 'w') as f:
        f.write(text)
    with open(osp.join(args.work_root, 'results.json'), 'w') as f:
        json.dump(
            {
                'detection': detection,
                'validation': curves,
                'retrieval': reports,
                'linear_probe': probes,
            },
            f,
            indent=1,
        )
    print(text)


if __name__ == '__main__':
    main()
