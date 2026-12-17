# Copyright (c) OpenMMLab. All rights reserved.
"""Test a trained ``RotatedRiODETRHead`` after every decoder stage.

Every stage predicts boxes and scores of its own, which do not depend on the later stages. One
pass over the split therefore gives the accuracy and the false alarms of the model cut off after
1, 2, ... stages, without training each depth (row 0: the encoder proposals, no decoder). It is
not quite a model trained at that depth: the early stages learned next to the later ones, and
only the last stage corrects its scores with the angle's certainty::

    python tools/dynamic_detr/eval_stages.py <config> <checkpoint> --split test --out stages.json
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.fileio import dump
from mmengine.runner import Runner, load_checkpoint
from mmengine.structures import InstanceData
from torch import Tensor, nn

from mmrotate.evaluation.metrics.soda import SODAMetric
from mmrotate.models.dense_heads.rio_detr.geometry import to_pixels
from mmrotate.registry import MODELS
from mmrotate.utils import register_all_modules

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'soda_dinov3'))
from false_alarms import collect_run, summarise  # noqa: E402

INSTANCES = ('pred_instances', 'gt_instances', 'ignored_instances')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Accuracy after every decoder stage')
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--out', help='write all numbers to this .json')
    parser.add_argument('--max-batches', type=int, help='stop early, to try the script')
    return parser.parse_args()


def predict_stages(head: nn.Module, x: tuple[Tensor, ...], metas: list[dict]) -> list[list]:
    """Detections per image of the proposals and of every stage."""
    layers, _, proposals = head(x)
    results = []
    for out in (proposals, *layers):
        boxes = to_pixels(out.boxes, head.unit(x))
        boxes = torch.cat([boxes[..., :2], boxes[..., 2:4].clamp(min=1e-3), boxes[..., 4:]], -1)
        results.append(head.predict_by_feat(out.logits, boxes, metas, rescale=True))
    return results


def to_cpu(instances: InstanceData) -> dict[str, Tensor]:
    return {key: getattr(value, 'tensor', value).cpu() for key, value in instances.items()}


@torch.no_grad()
def collect(cfg: Config, args: argparse.Namespace) -> tuple[list[list[dict]], dict]:
    """Samples with predictions, in the format of ``tools/test.py --out``, per stage."""
    loader = Runner.build_dataloader(cfg[f'{args.split}_dataloader'], seed=0)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.cuda().eval()
    stages: list[list[dict]] = []
    for i, data in enumerate(loader):
        if i == args.max_batches:
            break
        data = model.data_preprocessor(data, False)
        samples = data['data_samples']
        results = predict_stages(
            model.bbox_head, model.extract_feat(data['inputs']), [s.metainfo for s in samples]
        )
        stages = stages or [[] for _ in results]
        shared = [
            {k: v for k, v in s.to_dict().items() if k not in INSTANCES}
            | {k: to_cpu(s.get(k)) for k in INSTANCES[1:]}
            for s in samples
        ]
        for stage, predictions in zip(stages, results, strict=True):
            stage += [
                {**s, 'pred_instances': to_cpu(p)} for s, p in zip(shared, predictions, strict=True)
            ]
        if i % 200 == 0:
            print(f'batch {i} / {len(loader)}', flush=True)
    return stages, loader.dataset.metainfo


def evaluate(samples: list[dict], metainfo: dict) -> dict:
    """SODA-A metrics in per cent, and the false-alarm summary."""
    metric = SODAMetric()
    metric.dataset_meta = metainfo
    metric.process(None, samples)
    scores = {k: 100 * float(v) for k, v in metric.compute_metrics(metric.results).items()}
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / 'predictions.pkl')
        dump(samples, path)
        alarms = summarise(collect_run(path, 'cuda'))
    alarms.pop('curve')
    return dict(metrics=scores, false_alarms=alarms)


def main() -> None:
    args = parse_args()
    register_all_modules()
    stages, metainfo = collect(Config.fromfile(args.config), args)
    names = ('mAP', 'AP50', 'AP75', 'AP_eS', 'AP_small-vehicle', 'AP_large-vehicle')
    print('| stages |', ' | '.join(names), '| FPPI at 70% recall | % duplicates |')
    print('|---' * (len(names) + 3) + '|')
    results = {}
    for i, samples in enumerate(stages):
        results[i] = evaluate(samples, metainfo)
        samples.clear()
        scores, alarms = results[i]['metrics'], results[i]['false_alarms']
        row = [f'{scores[name]:.1f}' for name in names]
        fppi, point = alarms['fppi_at_recall']['0.7'], alarms['at_max_f1']
        row += ['–' if fppi is None else f'{fppi:.2f}']
        row += [f'{100 * point["fp_types"]["dup"] / max(point["fp"], 1):.1f}']
        print(f'| {i} |', ' | '.join(row), '|', flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1, default=float))


if __name__ == '__main__':
    main()
