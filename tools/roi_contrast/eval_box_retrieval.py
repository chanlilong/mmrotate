# Copyright (c) OpenMMLab. All rights reserved.
"""Score a detector's features as box vectors, read the way qgis_annotations reads them.

qgis_annotations asks a similarity service for a grid of int8 unit cells (``POST /embed``),
reads every box off it with a rotated RoI align (7 x 7 bins, 2 x 2 samples) and pools the
bins. This tool does the same with the service's own code (``api/features.py``) on the
ground-truth boxes of the config's test split, for every combination of

* reading: ``embed`` (a model trained with ``mmrotate.roi_contrast``), ``head_cls`` (the
  class tower's finest level: what a plain detector serves by default), ``head_cls_all``
  (all its levels side by side), ``neck`` and ``backbone``;
* grid stride (``--strides``), the *Feature stride* of the qgis_annotations Tune page;
* pooling (``--poolings``): ``mean`` or ``gem``;

and reports retrieval over other images' boxes (MAP@R, R-Precision, nearest neighbours),
class prototypes as the class picker uses them, the same for loosely redrawn boxes, and
the spread of the vectors. ``--novel`` names classes the model had no labels for::

    python -m tools.roi_contrast.eval_box_retrieval CONFIG WEIGHTS [--split test] \\
        [--num-images 300] [--readings embed head_cls] [--strides 4 8 16] \\
        [--poolings mean gem] [--novel 1 3 8] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config

from api.features import FeatureExtractor, FeatureSpec, batch_inputs, embed_info, fuse, postprocess
from api.model import LoadedModel, load
from mmrotate.roi_contrast import RotatedRoIGeM, jitter_rboxes, sample_balanced, summarise
from tools.similarity.suggest_api_hyperparameters import Sample, build_dataset, sample_images

READINGS: dict[str, dict] = {
    'embed': {'source': 'embed', 'levels': (0,), 'fusion': 'single'},
    'head_cls': {'source': 'head_cls', 'levels': (0,), 'fusion': 'single'},
    'head_cls_all': {'source': 'head_cls', 'levels': None, 'fusion': 'concat'},
    'neck': {'source': 'neck', 'levels': None, 'fusion': 'mean'},
    'backbone': {'source': 'backbone', 'levels': None, 'fusion': 'concat'},
}
COLUMNS = (
    'map_r', 'r_precision', 'knn1', 'knn5', 'proto1', 'proto3',
    'loose_knn1', 'loose_proto1', 'loose_cos', 'cos_same', 'cos_other', 'eff_rank',
)  # fmt: skip


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('config')
    p.add_argument('weights')
    p.add_argument('--split', default='test', choices=['test', 'val'])
    p.add_argument('--data-root', help="override the dataset's data_root")
    p.add_argument('--num-images', type=int, default=300)
    p.add_argument('--max-per-image', type=int, default=64, help='boxes read per image')
    p.add_argument('--max-per-class', type=int, default=16, help='boxes of a class per image')
    p.add_argument('--readings', nargs='+', choices=list(READINGS), help='default: all served')
    p.add_argument('--strides', nargs='+', type=int, default=[4, 8, 16])
    p.add_argument('--poolings', nargs='+', default=['mean', 'gem'], choices=['mean', 'gem', 'max'])
    p.add_argument('--gem-p', type=float, help="GeM exponent (default: the model's, else 3)")
    p.add_argument('--roi-size', type=int, default=7)
    p.add_argument('--sampling-ratio', type=int, default=2)
    p.add_argument('--novel', nargs='*', type=int, default=[], help='class indices without labels')
    p.add_argument('--float-cells', action='store_true', help='skip the int8 round trip')
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--precision', default='fp32', choices=['fp32', 'fp16', 'bf16'])
    p.add_argument('--out', help='output dir (default work_dirs/roi_contrast_eval/<config stem>)')
    p.add_argument('--tag', default='', help='suffix of the output file names')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args(argv)


def served_readings(lm: LoadedModel, wanted: Sequence[str] | None) -> list[str]:
    """The readings this model has (all of ``wanted``, or every known one it can serve)."""
    extractor = FeatureExtractor(lm.model)
    probe = batch_inputs(lm.model, [lm.window_image(np.full((64, 64, 3), 114, np.uint8))])
    out = []
    for name in wanted or READINGS:
        spec = FeatureSpec(**READINGS[name])
        try:
            with torch.inference_mode(), lm.autocast():
                extractor.capture(probe, spec.parts, spec.levels)
        except (ValueError, RuntimeError, AttributeError, IndexError, TypeError) as e:
            if wanted:
                raise SystemExit(f'the model cannot serve reading {name!r}: {e}') from e
            continue
        out.append(name)
    return out


def pick_boxes(samples: Sequence[Sample], args: argparse.Namespace) -> list[np.ndarray]:
    """Indices of the boxes read from every sample: class-balanced, as in training."""
    gen = torch.Generator().manual_seed(args.seed)
    out = []
    for s in samples:
        keep = sample_balanced(
            torch.from_numpy(s.labels), args.max_per_image, args.max_per_class, generator=gen
        )
        out.append(keep.numpy())
    return out


def cells_of(
    lm: LoadedModel,
    captured: dict,
    spec: FeatureSpec,
    input_hw: tuple[int, int],
    float_cells: bool,
) -> torch.Tensor:
    """The grid a service sends for ``spec``: ``[1, D, h, w]`` unit cells after int8."""
    unit = postprocess(fuse(captured, spec, input_hw), spec, None)
    if not float_cells:  # round(v * 127) on the wire, v / 127 on the other side
        unit = torch.clamp(torch.round(unit * 127.0), -127, 127) / 127.0
    return unit.permute(0, 3, 1, 2)


def collect(
    lm: LoadedModel, samples: Sequence[Sample], readings: Sequence[str], args: argparse.Namespace
) -> tuple[dict[tuple[str, int, str], dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """Box vectors of every (reading, stride, pooling), clean and loosely redrawn."""
    device = torch.device(lm.device)
    extractor = FeatureExtractor(lm.model)
    info = embed_info(lm.model) or {}
    gem_p = args.gem_p or float(info.get('box_pooling', {}).get('p', 3.0))
    pools = {
        name: RotatedRoIGeM(
            args.roi_size, args.sampling_ratio, pooling=name, p=gem_p, learn_p=False
        ).to(device)
        for name in args.poolings
    }
    specs = {
        (r, s): FeatureSpec(**READINGS[r], out_stride=s) for r in readings for s in args.strides
    }
    parts = list(dict.fromkeys(p for spec in specs.values() for p in spec.parts))
    picked = pick_boxes(samples, args)
    gen = torch.Generator().manual_seed(args.seed + 1)
    store: dict[tuple[str, int, str], dict[str, list]] = {
        (r, s, p): {'clean': [], 'loose': []} for (r, s) in specs for p in pools
    }
    meta: dict[str, list] = {'labels': [], 'images': [], 'sizes': []}
    for i, (sample, keep) in enumerate(zip(samples, picked, strict=True)):
        boxes = torch.from_numpy(sample.boxes[keep]).float()
        loose = jitter_rboxes(boxes, generator=gen)
        meta['labels'].append(torch.from_numpy(sample.labels[keep]))
        meta['images'].append(torch.full((len(keep),), i, dtype=torch.long))
        meta['sizes'].append(torch.sqrt(boxes[:, 2] * boxes[:, 3]))
        index = boxes.new_zeros(len(boxes), 1)
        rois = torch.cat([index, boxes], dim=1).to(device)
        loose_rois = torch.cat([index, loose], dim=1).to(device)
        with torch.inference_mode(), lm.autocast():
            inputs = batch_inputs(lm.model, [lm.window_image(sample.img)])
            captured = extractor.capture(inputs, parts)
            hw = tuple(inputs.shape[-2:])
            for (r, s), spec in specs.items():
                cells = cells_of(lm, captured, spec, hw, args.float_cells)
                for p, pool in pools.items():
                    store[(r, s, p)]['clean'].append(pool(cells, rois, s).float().cpu())
                    store[(r, s, p)]['loose'].append(pool(cells, loose_rois, s).float().cpu())
        if (i + 1) % 50 == 0:
            print(f'  {i + 1}/{len(samples)} images', flush=True)
    vectors = {k: {n: torch.cat(v) for n, v in d.items()} for k, d in store.items()}
    return vectors, {k: torch.cat(v) for k, v in meta.items()}


def fmt(v: float, nd: int = 3) -> str:
    return '-' if v != v else f'{v:.{nd}f}'


def markdown(report: dict) -> str:
    rows = report['rows']
    novel = bool(report['novel'])
    cols = list(COLUMNS)
    if novel:
        cols = ['seen_map_r', 'novel_map_r', 'seen_knn1', 'novel_knn1', 'seen_proto1',
                'novel_proto1', *cols]  # fmt: skip
    lines = [
        f'# Box retrieval: {report["config"]}',
        '',
        f'Weights `{report["weights"]}`, {report["split"]} split, {report["images"]} images, '
        f'{report["boxes"]} boxes; cells {"float" if report["float_cells"] else "int8"}, '
        f'RoI {report["roi_size"]} x {report["roi_size"]}, GeM p {report["gem_p"]:.2f}.',
        '',
        'Macro means over classes; a query never sees boxes of its own image. `loose_*`: the '
        'query box redrawn with jitter (scale 20 %, shift 15 %, angle 15 deg).',
        '',
        '| reading | stride | pooling | dim | ' + ' | '.join(cols) + ' |',
        '|---|---|---|---|' + '---|' * len(cols),
    ]
    for row in rows:
        nd = {'eff_rank': 1}
        cells = ' | '.join(fmt(row.get(c, float('nan')), nd.get(c, 3)) for c in cols)
        lines.append(
            f'| {row["reading"]} | {row["stride"]} | {row["pooling"]} | {row["dim"]} | {cells} |'
        )
    classes = report['classes']
    best = max(rows, key=lambda r: r['map_r'] if r['map_r'] == r['map_r'] else -1)
    lines += [
        '',
        f'Per class, for the best MAP@R row ({best["reading"]}, stride {best["stride"]}, '
        f'{best["pooling"]}): nearest-neighbour accuracy',
        '',
        '| class | boxes | knn1 |',
        '|---|---|---|',
    ]
    for c, name in enumerate(classes):
        if f'class{c}_n' in best:
            mark = ' (novel)' if c in report['novel'] else ''
            lines.append(
                f'| {name}{mark} | {int(best[f"class{c}_n"])} | {fmt(best[f"class{c}_knn1"])} |'
            )
    sizes = [k for k in best if k.startswith('knn1_size')]
    lines += ['', 'By box size (sqrt of the area, px): ' + ', '.join(
        f'{k.removeprefix("knn1_size")}: {fmt(best[k])}' for k in sizes
    )]  # fmt: skip
    return '\n'.join(lines) + '\n'


def run(args: argparse.Namespace) -> dict:
    lm = load(args.config, args.weights, device=args.device, precision=args.precision)
    cfg = Config.fromfile(args.config)
    dataset = build_dataset(cfg, args.split, args.data_root)
    samples, _ = sample_images(dataset, lm, args.num_images, args.seed)
    readings = served_readings(lm, args.readings)
    print(f'{len(samples)} images, readings {readings}, strides {args.strides}', flush=True)
    vectors, meta = collect(lm, samples, readings, args)
    device = torch.device(lm.device)
    labels, images, sizes = (meta[k].to(device) for k in ('labels', 'images', 'sizes'))
    info = embed_info(lm.model) or {}
    rows = []
    for (reading, stride, pooling), v in vectors.items():
        clean, loose = v['clean'].to(device), v['loose'].to(device)
        row = summarise(clean, labels, images, sizes, loose, tuple(args.novel))
        row.update(reading=reading, stride=stride, pooling=pooling, dim=int(clean.shape[1]))
        rows.append(row)
        print(
            f'  {reading:13s} s{stride:<2d} {pooling:4s} MAP@R {fmt(row["map_r"])} '
            f'knn1 {fmt(row["knn1"])} proto1 {fmt(row["proto1"])} '
            f'loose knn1 {fmt(row["loose_knn1"])}',
            flush=True,
        )
    return {
        'config': Path(args.config).name,
        'weights': str(args.weights),
        'split': args.split,
        'images': len(samples),
        'boxes': int(labels.shape[0]),
        'classes': list(lm.classes),
        'novel': list(args.novel),
        'float_cells': bool(args.float_cells),
        'roi_size': args.roi_size,
        'gem_p': args.gem_p or float(info.get('box_pooling', {}).get('p', 3.0)),
        'embed': info,
        'rows': rows,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    report = run(args)
    out = Path(args.out or Path('work_dirs/roi_contrast_eval') / Path(args.config).stem)
    out.mkdir(parents=True, exist_ok=True)
    name = f'box_retrieval{"_" + args.tag if args.tag else ""}'
    (out / f'{name}.json').write_text(json.dumps(report, indent=1))
    (out / f'{name}.md').write_text(markdown(report))
    print(markdown(report))
    print(f'written to {out / name}.md and .json')


if __name__ == '__main__':
    main()
