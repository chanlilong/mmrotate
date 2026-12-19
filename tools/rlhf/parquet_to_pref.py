# Copyright (c) OpenMMLab. All rights reserved.
"""Inspect (or optionally dump) preference records folded from ``ai_sets.parquet``.

Training no longer needs an intermediate JSON file: ``PrefDOTADataset`` reads the raw
``.parquet`` export directly in memory via :mod:`mmrotate.rlhf.telemetry`. This CLI is
kept for quick inspection of telemetry conversion stats (what was accepted, edited,
deleted, merged, or dropped)::

    python tools/rlhf/parquet_to_pref.py soda-a-ai-sets.parquet
"""

from __future__ import annotations

import argparse
import json

from mmrotate.rlhf.telemetry import (
    ACCEPT_LABELS,
    POLY_KEYS,
    SODA_A_CLASSES,
    map_class,
    parse_class_map,
    poly_iou,
    poly_w2_distance,
)
from mmrotate.rlhf.telemetry import (
    convert_telemetry as convert,
)

__all__ = [
    'ACCEPT_LABELS',
    'POLY_KEYS',
    'SODA_A_CLASSES',
    'convert',
    'map_class',
    'parse_class_map',
    'poly_iou',
    'poly_w2_distance',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('parquet', help='ai_sets.parquet from the annotation tool')
    parser.add_argument('--out', help='optional path to dump the folded JSON for debugging')
    parser.add_argument('--classes', nargs='+', default=list(SODA_A_CLASSES))
    parser.add_argument(
        '--ai-class-map',
        nargs='*',
        default=['vehicle=small-vehicle,large-vehicle'],
        help='telemetry class -> dataset classes, e.g. vehicle=small-vehicle,large-vehicle',
    )
    parser.add_argument('--jitter-iou', type=float, default=0.95)
    parser.add_argument(
        '--jitter-screen-px',
        type=float,
        default=2.0,
        help='screen-pixel W2 jitter threshold when zoom_edit is logged (<=0 disables)',
    )
    parser.add_argument('--conflict', choices=('ignore', 'delete'), default='ignore')
    parser.add_argument('--dedupe-iou', type=float, default=0.5)
    parser.add_argument('--fn-per-job', action='store_true')
    parser.add_argument('--include-unshown', action='store_true')
    parser.add_argument('--no-reliability-weight', action='store_true')
    parser.add_argument('--include-unfinished', action='store_true')
    parser.add_argument('--services', nargs='*', default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    screen_px = args.jitter_screen_px if args.jitter_screen_px > 0 else None
    result = convert(
        args.parquet,
        classes=args.classes,
        class_map=parse_class_map(args.ai_class_map),
        jitter_iou=args.jitter_iou,
        jitter_screen_px=screen_px,
        conflict=args.conflict,
        dedupe_iou=args.dedupe_iou,
        fn_per_job=args.fn_per_job,
        include_unshown=args.include_unshown,
        use_reliability_weight=not args.no_reliability_weight,
        finished_only=not args.include_unfinished,
        services=args.services,
    )
    for key, value in result['metainfo']['stats'].items():
        print(f'{key:36s} {value}')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=1)
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
