# Copyright (c) OpenMMLab. All rights reserved.
"""Speed and exactness of FastHungarianAssigner modes on real training images.

Caches what the head hands its assigner for ``--num-images`` training images
(stratified by GT count; real priors, decoded predictions and logits from
``--checkpoint``), then runs every mode on the cache and reports, per mode:

- ``ms/img``: assignment time (CUDA synchronised), mean and on the densest
  images;
- ``cost gap``: total matching cost above the exact dense optimum
  (``repair='full'``, every prior a candidate), in % of that optimum;
- ``same prior``: share of GTs matched to the same prior as the optimum
  (ties can make this < 100% at zero cost gap);
- ``starved``: GTs without a positive; ``repaired``: share of GTs re-solved.
  MinCost's total is lower than the optimum's when it starves GTs: it simply
  has fewer matched pairs to pay for.

Every mode is run twice and the second pass is timed (Triton compiles once per
shape bucket). A last table times ``batch_lsa`` alone on random batches.

The dense reference is skipped for images with more than ``--full-max-gts``
GTs (its cost matrix is ``num_gts x num_priors``)::

    python tools/aitod_nwd/hungarian_benchmark.py \\
        configs/aitod_nwd/convnext-t-dinov3_rtmdet-p2-fh-nwd-12e-aitod.yaml \\
        --checkpoint work_dirs/aitod_nwd/convnext-t-dinov3_rtmdet-p2-12e-aitod/epoch_12.pth \\
        --out work_dirs/aitod_nwd/analysis/hungarian_benchmark
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys
import time
from collections.abc import Sequence

import numpy as np
import torch
from mmengine.config import Config, DictAction
from mmengine.registry import init_default_scope

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..', 'assigner_tuning'))
import assigner_probe as probe  # noqa: E402

from mmrotate.models.task_modules.fast_hungarian import batch_lsa  # noqa: E402
from mmrotate.registry import TASK_UTILS  # noqa: E402
from mmrotate.utils import register_all_modules  # noqa: E402

# name -> overrides of the config's FastHungarianAssigner
MODES = {
    'top-1 only (MinCost)': dict(repair='none'),
    'top-1 + repair, Triton': dict(repair='lsa', solver='triton'),
    'top-1 + repair, SciPy': dict(repair='lsa', solver='scipy'),
    'pruned LSA, Triton': dict(repair='pruned', solver='triton'),
    'pruned LSA, SciPy': dict(repair='pruned', solver='scipy'),
    'full LSA, SciPy (reference)': dict(repair='full', solver='scipy'),
}


def run_mode(
    base: dict, overrides: dict, samples: Sequence[probe.Sample], device: str, skip: set[int]
) -> list[dict]:
    """Per-image results of one assigner configuration."""
    cfg = {**base, **overrides}
    assigner = TASK_UTILS.build(cfg)
    out = []
    for i, s in enumerate(samples):
        if i in skip:
            out.append({})
            continue
        pred, gt = s.pred.to(device), s.gt.to(device)
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = assigner.assign(pred, gt)
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - t0)
        pos = (res.gt_inds > 0).nonzero().squeeze(1)
        owner = res.gt_inds[pos] - 1
        gtb = probe._boxes(gt.bboxes)
        # matching cost of the matched (GT, prior) pairs, one pair per row
        total = float(
            assigner.pair_costs(
                pred.scores, probe._boxes(pred.bboxes), gtb[owner], gt.labels[owner], pos[:, None]
            ).sum()
        )
        prior_of_gt = torch.full((len(gt),), -1, dtype=torch.long, device=device)
        prior_of_gt[owner] = pos
        out.append(
            dict(
                ms=ms,
                cost=total,
                prior_of_gt=prior_of_gt.cpu(),
                starved=int(len(gt) * assigner.match_times - pos.numel()),
                repaired=assigner.last_stats.get('repaired_gts', 0),
                gts=len(gt),
            )
        )
    return out


def solver_scaling(device: str, repeats: int = 5) -> dict[str, dict[str, float]]:
    """Time of one ``batch_lsa`` call per backend for batches of random problems."""
    out = {}
    g = torch.Generator(device=device).manual_seed(0)
    for b, r, c in [
        (1, 8, 64),
        (16, 8, 64),
        (256, 8, 64),
        (1, 64, 1024),
        (16, 64, 1024),
        (1, 1024, 8192),
        (4, 1024, 8192),
    ]:
        cost = torch.rand(b, r, c, generator=g, device=device)
        res = {}
        for solver in ('scipy', 'triton'):
            batch_lsa(cost, solver)  # compile / warm up
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(repeats):
                batch_lsa(cost, solver)
            torch.cuda.synchronize()
            res[solver] = 1e3 * (time.perf_counter() - t0) / repeats
        out[f'{b} x {r} x {c}'] = res
        print('solver', b, r, c, res, flush=True)
    return out


def summarize(rows: list[dict], ref: list[dict], dense_idx: Sequence[int]) -> dict:
    """Aggregate one mode's per-image results against the reference."""
    done = [i for i, r in enumerate(rows) if r]
    both = [i for i in done if ref[i]]
    gts = sum(rows[i]['gts'] for i in done)
    gap = [(rows[i]['cost'] - ref[i]['cost']) / max(abs(ref[i]['cost']), 1e-9) for i in both]
    same = [float((rows[i]['prior_of_gt'] == ref[i]['prior_of_gt']).float().mean()) for i in both]
    dense = [i for i in dense_idx if rows[i]]
    return dict(
        ms=float(np.mean([rows[i]['ms'] for i in done])),
        ms_dense=float(np.mean([rows[i]['ms'] for i in dense])) if dense else float('nan'),
        cost_gap=float(100 * np.mean(gap)) if gap else float('nan'),
        same=float(100 * np.mean(same)) if same else float('nan'),
        starved=float(100 * sum(rows[i]['starved'] for i in done) / max(1, gts)),
        repaired=float(100 * sum(rows[i]['repaired'] for i in done) / max(1, gts)),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('config', help='a config whose train_cfg.assigner is FastHungarianAssigner')
    p.add_argument('--checkpoint', help='weights for realistic predictions')
    p.add_argument('--num-images', type=int, default=60)
    p.add_argument('--topk', type=int, nargs='+', default=[4, 8, 16, 32, 64])
    p.add_argument('--full-max-gts', type=int, default=800)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='work_dirs/aitod_nwd/analysis/hungarian_benchmark')
    p.add_argument('--cfg-options', nargs='+', action=DictAction)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    args = parse_args(argv)
    register_all_modules()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    init_default_scope(cfg.get('default_scope', 'mmrotate'))
    base = cfg.model.train_cfg.assigner.to_dict()
    assert base['type'] == 'FastHungarianAssigner', 'config must use FastHungarianAssigner'

    dataset = probe.build_dataset(cfg, 'train')
    idx = probe.pick_images(dataset, args.num_images, args.seed)
    samples = probe.collect_samples(
        cfg, args.checkpoint, idx, dataset, args.device, 'bbox_head', args.seed
    )
    n_gts = np.array([len(s.gt) for s in samples])
    skip = {i for i, n in enumerate(n_gts) if n > args.full_max_gts}
    dense_idx = np.argsort(-n_gts)[: max(1, len(samples) // 10)].tolist()
    print(
        f'{len(samples)} images, {n_gts.sum()} GTs (max {n_gts.max()}/img), '
        f'{len(samples[0].pred)} priors; dense reference on {len(samples) - len(skip)} images'
    )

    # warm-up (Triton compilation)
    run_mode(base, dict(repair='lsa', solver='triton'), samples[:3], args.device, set())
    ref = run_mode(base, MODES['full LSA, SciPy (reference)'], samples, args.device, skip)

    table = {}
    for name, ov in MODES.items():
        if 'reference' not in name:  # warm pass: Triton compiles each shape bucket once
            run_mode(base, ov, samples, args.device, set())
        rows = ref if 'reference' in name else run_mode(base, ov, samples, args.device, set())
        table[name] = summarize(rows, ref, dense_idx)
        print(name, table[name], flush=True)
    sweep = {}
    for k in args.topk:
        ov = dict(repair='lsa', candidate_topk=k, solver='scipy')
        rows = run_mode(base, ov, samples, args.device, set())
        sweep[k] = summarize(rows, ref, dense_idx)
        print('candidate_topk', k, sweep[k], flush=True)

    solver = solver_scaling(args.device) if args.device.startswith('cuda') else {}

    os.makedirs(osp.dirname(args.out) or '.', exist_ok=True)
    meta = dict(
        config=args.config,
        checkpoint=args.checkpoint,
        images=len(samples),
        gts=int(n_gts.sum()),
        max_gts=int(n_gts.max()),
        dense_gts=float(n_gts[dense_idx].mean()),
        priors=len(samples[0].pred),
        reference_images=len(samples) - len(skip),
        candidate_topk=base.get('candidate_topk', 16),
    )
    with open(args.out + '.json', 'w') as f:
        json.dump(dict(meta=meta, modes=table, topk=sweep, solver=solver), f, indent=1)
    lines = [
        f'# FastHungarian benchmark: {meta["images"]} images, {meta["gts"]} GTs, '
        f'{meta["priors"]} priors/img',
        '',
        f'Densest 10% of images: {meta["dense_gts"]:.0f} GTs on average (max {meta["max_gts"]}). '
        f'Cost gap and "same prior" against the dense optimum on {meta["reference_images"]} images '
        f'(<= {args.full_max_gts} GTs). candidate_topk = {meta["candidate_topk"]}.',
        '',
        '| mode | ms/img | ms/img, densest 10% | cost gap % | same prior % | starved % '
        '| repaired % |',
        '|---|---|---|---|---|---|---|',
    ]
    for name, r in table.items():
        lines.append(
            f'| {name} | {r["ms"]:.1f} | {r["ms_dense"]:.1f} | {r["cost_gap"]:.3f} | '
            f'{r["same"]:.1f} | {r["starved"]:.2f} | {r["repaired"]:.1f} |'
        )
    lines += [
        '',
        '| candidate_topk (top-1 + repair) | ms/img | cost gap % | same prior % | starved % |',
        '|---|---|---|---|---|',
    ]
    for k, r in sweep.items():
        lines.append(
            f'| {k} | {r["ms"]:.1f} | {r["cost_gap"]:.3f} | {r["same"]:.1f} | {r["starved"]:.2f} |'
        )
    if solver:
        lines += [
            '',
            '| batch x rows x cols (random costs) | SciPy ms | Triton ms |',
            '|---|---|---|',
        ]
        lines += [f'| {k} | {v["scipy"]:.2f} | {v["triton"]:.2f} |' for k, v in solver.items()]
    with open(args.out + '.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
