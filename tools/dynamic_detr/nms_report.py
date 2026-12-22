# Copyright (c) OpenMMLab. All rights reserved.
"""Numbers of a run's saved test predictions that ``tools/test.py`` does not print.

From ``preds_test.pkl`` (``tools/test.py --out``), as they are and after rotated NMS per class:

* the ``SODAMetric`` results;
* recall at IoU 0.5 and boxes per patch by number of objects in the patch, for scores >= 0.05.

``--save`` also writes the predictions after NMS, for ``tools/soda_dinov3/false_alarms.py``::

    python tools/dynamic_detr/nms_report.py work_dirs/dynamic_detr/<run>/preds_test.pkl \\
        --out nms.json --save work_dirs/dynamic_detr/nms/<run>-nms/preds_test.pkl
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from mmcv.ops import batched_nms
from mmengine.fileio import dump, load
from torch import Tensor

from mmrotate.evaluation.metrics.soda.soda_metric import SODAMetric

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'soda_dinov3'))
from false_alarms import CLASSES, TP, classify_detections  # noqa: E402

DENSITY_EDGES = (1, 50, 200, 500)
DENSITY_NAMES = ('empty', '1-49', '50-199', '200-499', '>=500')
MIN_SCORE = 0.05


def suppress(pred: dict[str, Tensor], iou_thr: float, device: str) -> dict[str, Tensor]:
    """Rotated NMS within every class.

    ``nms_rotated(..., labels=...)`` of mmcv 2.1 ignores the labels, hence ``batched_nms``.
    """
    if len(pred['scores']) == 0:
        return pred
    _, keep = batched_nms(
        pred['bboxes'].to(device).float(),
        pred['scores'].to(device).float(),
        pred['labels'].to(device),
        dict(type='nms_rotated', iou_threshold=iou_thr),
    )
    keep = keep.to(pred['scores'].device)
    return {k: v[keep] for k, v in pred.items()}


def average_precision(samples: list[dict], device: str) -> dict[str, float]:
    """``SODAMetric`` on saved samples."""
    metric = SODAMetric(device=device)
    metric.dataset_meta = dict(classes=CLASSES)
    metric.process({}, samples)
    return {k: 100 * float(v) for k, v in metric.compute_metrics(metric.results).items()}


def recall_by_density(samples: list[dict], device: str) -> dict[str, dict[str, float]]:
    """Patches, recall and boxes per patch in every bin of objects per patch."""
    totals = np.zeros((len(DENSITY_NAMES), 4))  # patches, objects, found, boxes
    for sample in samples:
        gt, pred, ignored = (
            {k: v.cpu().numpy() for k, v in sample[name].items()}
            for name in ('gt_instances', 'pred_instances', 'ignored_instances')
        )
        keep = pred['scores'] >= MIN_SCORE
        codes = classify_detections(
            pred['bboxes'][keep], pred['scores'][keep], pred['labels'][keep],
            gt['bboxes'], gt['labels'], ignored['bboxes'], ignored['labels'], device,
        )  # fmt: skip
        num = len(gt['labels'])
        totals[np.digitize(num, DENSITY_EDGES)] += (1, num, (codes == TP).sum(), keep.sum())
    return {
        name: dict(patches=int(n), recall=100 * found / max(objects, 1), boxes=boxes / max(n, 1))
        for name, (n, objects, found, boxes) in zip(DENSITY_NAMES, totals, strict=True)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('predictions', help='preds_test.pkl')
    parser.add_argument('--iou-thr', type=float, default=0.1, help='IoU threshold of the NMS')
    parser.add_argument('--out', help='write all numbers to this .json')
    parser.add_argument('--save', help='write the predictions after NMS to this .pkl')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--stride', type=int, default=1, help='use every n-th patch, to try it')
    args = parser.parse_args()

    samples = load(args.predictions)[:: args.stride]
    results = {}
    for name in ('as predicted', f'NMS {args.iou_thr:g}'):
        if name != 'as predicted':
            samples = [
                s | dict(pred_instances=suppress(s['pred_instances'], args.iou_thr, args.device))
                for s in samples
            ]
        results[name] = dict(
            ap=average_precision(samples, args.device),
            density=recall_by_density(samples, args.device),
        )
        print(name, json.dumps(results[name], indent=1), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        dump(samples, args.save)


if __name__ == '__main__':
    main()
