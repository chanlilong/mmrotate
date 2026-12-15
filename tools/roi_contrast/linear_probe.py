# Copyright (c) OpenMMLab. All rights reserved.
"""Linear probe of a detector's box vectors: the SupCon paper's protocol at box level.

SupCon (Khosla et al., 2020) judges an encoder by freezing it and training a linear
classifier on its features. Here the features are the box vectors qgis_annotations reads
(the service's int8 grid, rotated RoI align 7 x 7, mean or GeM, unit length; the code of
``eval_box_retrieval``). A multinomial logistic regression is fitted on the ground-truth
boxes of ``--train-images`` train-split images and tested on the boxes of the
``--num-images`` test images that ``eval_box_retrieval`` reads (same seed, same boxes).

Unlike detection, this measures classification alone: no background to reject and no
boxes to place. ``--novel`` names classes the model had no labels for during pre-training;
the probe does see their labels, so their accuracy says how separable the frozen features
keep classes never taught::

    python -m tools.roi_contrast.linear_probe CONFIG WEIGHTS [--train-images 2000] \\
        [--readings head_cls embed backbone] [--strides 8] [--poolings gem] \\
        [--novel 1 3 8] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from mmengine.config import Config

from api.features import embed_info
from api.model import load
from tools.roi_contrast.eval_box_retrieval import READINGS, collect, fmt, served_readings
from tools.similarity.suggest_api_hyperparameters import build_dataset, sample_images

WEIGHT_DECAYS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('config')
    p.add_argument('weights')
    p.add_argument('--data-root', help="override the dataset's data_root")
    p.add_argument('--train-split', default='train', choices=['train', 'val'])
    p.add_argument('--test-split', default='test', choices=['test', 'val'])
    p.add_argument('--train-images', type=int, default=2000)
    p.add_argument('--num-images', type=int, default=300, help='test images')
    p.add_argument('--max-per-image', type=int, default=64, help='boxes read per image')
    p.add_argument('--max-per-class', type=int, default=16, help='boxes of a class per image')
    p.add_argument('--readings', nargs='+', choices=list(READINGS), help='default: all served')
    p.add_argument('--strides', nargs='+', type=int, default=[8])
    p.add_argument('--poolings', nargs='+', default=['gem'], choices=['mean', 'gem', 'max'])
    p.add_argument('--gem-p', type=float, help="GeM exponent (default: the model's, else 3)")
    p.add_argument('--roi-size', type=int, default=7)
    p.add_argument('--sampling-ratio', type=int, default=2)
    p.add_argument('--novel', nargs='*', type=int, default=[], help='class indices without labels')
    p.add_argument('--float-cells', action='store_true', help='skip the int8 round trip')
    p.add_argument('--steps', type=int, default=300, help='L-BFGS iterations per fit')
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--precision', default='fp32', choices=['fp32', 'fp16', 'bf16'])
    p.add_argument('--out', help='output dir (default work_dirs/roi_contrast_eval/<config stem>)')
    p.add_argument('--tag', default='', help='suffix of the output file names')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args(argv)


def fit_logistic(
    x: torch.Tensor, y: torch.Tensor, num_classes: int, weight_decay: float, steps: int = 300
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multinomial logistic regression ``(weight [C, D], bias [C])``, full batch, L-BFGS."""
    w = torch.zeros(num_classes, x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(num_classes, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, b], lr=1.0, max_iter=steps, history_size=20, line_search_fn='strong_wolfe'
    )

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.cross_entropy(x @ w.T + b, y) + weight_decay * w.pow(2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return w.detach(), b.detach()


def accuracies(pred: torch.Tensor, y: torch.Tensor, num_classes: int) -> dict[str, float]:
    """Top-1 over boxes, class-balanced top-1 and per-class accuracy (``class{c}``)."""
    hit = (pred == y).float()
    out = {'top1': float(hit.mean()) if len(y) else float('nan')}
    per = []
    for c in range(num_classes):
        mask = y == c
        if mask.any():
            out[f'class{c}'] = float(hit[mask].mean())
            out[f'class{c}_n'] = int(mask.sum())
            per.append(out[f'class{c}'])
    out['bal_top1'] = sum(per) / len(per) if per else float('nan')
    return out


def probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    groups: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    novel: Sequence[int] = (),
    steps: int = 300,
) -> dict:
    """Pick the L2 penalty on a held-out fifth of the training images, refit, test.

    ``groups`` is the image of each training box: the held-out fifth is a set of images, so
    no box is judged against its neighbours in the same image. Features are standardised
    with the training statistics.
    """
    mean, std = x_train.mean(0), x_train.std(0).clamp_min(1e-6)
    x_train, x_test = (x_train - mean) / std, (x_test - mean) / std
    held = groups % 5 == 0
    best, best_wd = -1.0, WEIGHT_DECAYS[0]
    for wd in WEIGHT_DECAYS:
        w, b = fit_logistic(x_train[~held], y_train[~held], num_classes, wd, steps)
        score = accuracies((x_train[held] @ w.T + b).argmax(1), y_train[held], num_classes)
        if score['bal_top1'] > best:
            best, best_wd = score['bal_top1'], wd
    w, b = fit_logistic(x_train, y_train, num_classes, best_wd, steps)
    pred = (x_test @ w.T + b).argmax(1)
    out = accuracies(pred, y_test, num_classes)
    out.update(weight_decay=best_wd, holdout_bal_top1=best)
    if novel:
        is_novel = torch.isin(y_test, torch.tensor(list(novel), device=y_test.device))
        for name, mask in (('novel', is_novel), ('seen', ~is_novel)):
            sub = accuracies(pred[mask], y_test[mask], num_classes)
            out[f'{name}_top1'] = sub['top1']
            out[f'{name}_bal_top1'] = sub['bal_top1']
    return out


def markdown(report: dict) -> str:
    cols = ['top1', 'bal_top1']
    if report['novel']:
        cols += ['seen_bal_top1', 'novel_bal_top1']
    lines = [
        f'# Box linear probe: {report["config"]}',
        '',
        f'Weights `{report["weights"]}`. Fitted on {report["train_boxes"]} boxes of '
        f'{report["train_images"]} {report["train_split"]} images, tested on '
        f'{report["test_boxes"]} boxes of {report["test_images"]} {report["test_split"]} '
        'images. Multinomial logistic regression on standardised box vectors; the L2 penalty '
        'is chosen on a held-out fifth of the training images.',
        '',
        '| reading | stride | pooling | dim | ' + ' | '.join(cols) + ' | L2 |',
        '|---|---|---|---|' + '---|' * (len(cols) + 1),
    ]
    for row in report['rows']:
        cells = ' | '.join(fmt(row.get(c, float('nan'))) for c in cols)
        lines.append(
            f'| {row["reading"]} | {row["stride"]} | {row["pooling"]} | {row["dim"]} | {cells} '
            f'| {row["weight_decay"]:g} |'
        )
    classes = report['classes']
    lines += ['', 'Per class (test boxes, accuracy):', '']
    head = [f'{r["reading"]} s{r["stride"]} {r["pooling"]}' for r in report['rows']]
    lines += ['| class | boxes | ' + ' | '.join(head) + ' |', '|---|---|' + '---|' * len(head)]
    for c, name in enumerate(classes):
        n = next((r.get(f'class{c}_n') for r in report['rows'] if f'class{c}_n' in r), None)
        if n is None:
            continue
        mark = ' (novel)' if c in report['novel'] else ''
        accs = ' | '.join(fmt(r.get(f'class{c}', float('nan'))) for r in report['rows'])
        lines.append(f'| {name}{mark} | {n} | {accs} |')
    return '\n'.join(lines) + '\n'


def run(args: argparse.Namespace) -> dict:
    lm = load(args.config, args.weights, device=args.device, precision=args.precision)
    cfg = Config.fromfile(args.config)
    readings = served_readings(lm, args.readings)
    data = {}
    for split, num, seed in (
        (args.train_split, args.train_images, args.seed + 100),
        (args.test_split, args.num_images, args.seed),
    ):
        dataset = build_dataset(cfg, split, args.data_root)
        samples, _ = sample_images(dataset, lm, num, seed)
        print(f'{split}: {len(samples)} images, readings {readings}', flush=True)
        data[split] = collect(lm, samples, readings, args)
    device = torch.device(lm.device)
    (train_vecs, train_meta), (test_vecs, test_meta) = (
        data[args.train_split],
        data[args.test_split],
    )
    num_classes = len(lm.classes)
    y_train, groups = train_meta['labels'].to(device), train_meta['images'].to(device)
    y_test = test_meta['labels'].to(device)
    rows = []
    for key, v in train_vecs.items():
        reading, stride, pooling = key
        x_train = v['clean'].to(device)
        x_test = test_vecs[key]['clean'].to(device)
        row = probe(x_train, y_train, groups, x_test, y_test, num_classes, args.novel, args.steps)
        row.update(reading=reading, stride=stride, pooling=pooling, dim=int(x_train.shape[1]))
        rows.append(row)
        print(
            f'  {reading:13s} s{stride:<2d} {pooling:4s} top1 {fmt(row["top1"])} '
            f'balanced {fmt(row["bal_top1"])} (L2 {row["weight_decay"]:g})',
            flush=True,
        )
    info = embed_info(lm.model) or {}
    return {
        'config': Path(args.config).name,
        'weights': str(args.weights),
        'train_split': args.train_split,
        'test_split': args.test_split,
        'train_images': int(train_meta['images'].max()) + 1 if len(y_train) else 0,
        'test_images': int(test_meta['images'].max()) + 1 if len(y_test) else 0,
        'train_boxes': int(len(y_train)),
        'test_boxes': int(len(y_test)),
        'classes': list(lm.classes),
        'novel': list(args.novel),
        'gem_p': args.gem_p or float(info.get('box_pooling', {}).get('p', 3.0)),
        'rows': rows,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    report = run(args)
    out = Path(args.out or Path('work_dirs/roi_contrast_eval') / Path(args.config).stem)
    out.mkdir(parents=True, exist_ok=True)
    name = f'linear_probe{"_" + args.tag if args.tag else ""}'
    (out / f'{name}.json').write_text(json.dumps(report, indent=1))
    (out / f'{name}.md').write_text(markdown(report))
    print(markdown(report))
    print(f'written to {out / name}.md and .json')


if __name__ == '__main__':
    main()
