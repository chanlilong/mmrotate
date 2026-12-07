# Copyright (c) OpenMMLab. All rights reserved.
"""Which objects can an assigner reach at all? Geometry only, no model.

For the GTs of a dataset config, per object-size bin (``sqrt(w*h)`` in px):

- ``no centre``: no P2-P5 point prior centre lies inside the box, so stock DSL
  (RTMDet) has no candidate for it; NWD-DSL-RKA's extra candidates exist for
  exactly these objects.
- ``centres``: mean number of prior centres inside the box (DSL candidates).
- ``no RPN pos``: the best IoU with the Faster R-CNN RPN anchors (scale 8,
  ratios 0.5/1/2, strides 4-64, i.e. 32 px and larger) is below
  ``min_pos_iou=0.3``, so MaxIoU gives the object no positive anchor at all.
  NWD-RKA's top-k gives every object positives by construction.
- ``best anchor IoU``: mean best RPN-anchor IoU.
- ``best prior IoU`` / ``best prior NWD``: the best rotated IoU and NWD between
  the box and the RTMDet point priors as ``4 x stride`` boxes, the boxes that
  RKA ranks.

It also prints the RankingAssigner *ignore band*: the number of point priors
per GT whose best metric is at least ``--neg-thr``, i.e. that are not
negatives. All but the top-k positives are ignored (no classification loss).
NWD decays slowly with distance, so the band is several times wider for NWD
than for IoU at the same threshold.

Run it on several datasets to see where NWD has something to fix::

    python tools/aitod_nwd/assign_geometry.py configs/aitod_nwd/<config> --out a.json
"""

import argparse
import json
import random
from collections.abc import Callable

import numpy as np
import torch
from mmdet.structures.bbox import bbox_overlaps
from mmengine.config import Config
from mmengine.registry import init_default_scope

from mmrotate.models.task_modules.nwd_rka.nwd import rbbox_nwd
from mmrotate.registry import DATASETS
from mmrotate.structures.bbox import RotatedBoxes, qbox2rbox, rbbox_overlaps

SIZE_EDGES = (8.0, 12.0, 16.0, 32.0)
PRIOR_STRIDES = (4, 8, 16, 32)
ANCHOR_STRIDES = (4, 8, 16, 32, 64)
ANCHOR_SCALE = 8
ANCHOR_RATIOS = (0.5, 1.0, 2.0)
MIN_POS_IOU = 0.3


def parse_args() -> argparse.Namespace:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('config', help='config whose dataset is analysed')
    p.add_argument('--split', default='train_dataloader', help='dataloader key')
    p.add_argument('--max-images', type=int, default=1000, help='random sample size')
    p.add_argument('--constant', type=float, default=12.7, help='NWD constant C')
    p.add_argument('--prior-scale', type=float, default=4.0, help='prior box size in strides')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--neg-thr', type=float, default=0.3, help='RankingAssigner neg_thr')
    p.add_argument('--out', help='write the table as JSON')
    return p.parse_args()


def point_priors(width: int, height: int, device: str) -> torch.Tensor:
    """``(x, y, stride)`` of MlvlPointGenerator(offset=0) over P2-P5."""
    out = []
    for s in PRIOR_STRIDES:
        ys, xs = torch.meshgrid(
            torch.arange(0, height, s, device=device, dtype=torch.float32),
            torch.arange(0, width, s, device=device, dtype=torch.float32),
            indexing='ij',
        )
        out.append(torch.stack([xs.flatten(), ys.flatten(), torch.full_like(xs.flatten(), s)], 1))
    return torch.cat(out)


def rpn_anchors(width: int, height: int, device: str) -> torch.Tensor:
    """``(x1, y1, x2, y2)`` anchors of mmdet's AnchorGenerator for Faster R-CNN."""
    out = []
    for s in ANCHOR_STRIDES:
        base = s * ANCHOR_SCALE
        shapes = []
        for r in ANCHOR_RATIOS:
            h_ratio, w_ratio = r**0.5, 1 / r**0.5
            shapes.append((base * w_ratio, base * h_ratio))
        wh = torch.tensor(shapes, device=device)
        ys, xs = torch.meshgrid(
            torch.arange(0, height, s, device=device, dtype=torch.float32),
            torch.arange(0, width, s, device=device, dtype=torch.float32),
            indexing='ij',
        )
        ctr = torch.stack([xs.flatten(), ys.flatten()], 1)[:, None, :]
        boxes = torch.cat([ctr - wh[None] / 2, ctr + wh[None] / 2], -1)
        out.append(boxes.reshape(-1, 4))
    return torch.cat(out)


def chunked_max(
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    gts: torch.Tensor,
    others: torch.Tensor,
    rows: int = 256,
) -> torch.Tensor:
    """``fn(gts, others).max(1)`` over slices of GTs."""
    return torch.cat(
        [fn(gts[i : i + rows], others).max(1).values for i in range(0, len(gts), rows)]
    )


def non_negative_priors(
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    gts: torch.Tensor,
    priors: torch.Tensor,
    thr: float,
    rows: int = 256,
) -> int:
    """Number of priors whose best ``fn`` over all GTs is ``>= thr``."""
    best = torch.full((len(priors),), -1.0, device=priors.device)
    for i in range(0, len(gts), rows):
        best = torch.maximum(best, fn(gts[i : i + rows], priors).max(0).values)
    return int((best >= thr).sum())


def analyse_image(
    qboxes: np.ndarray,
    width: int,
    height: int,
    args: argparse.Namespace,
    cache: dict,
) -> dict[str, np.ndarray]:
    """Per-GT quantities of one image, plus its ignore-band prior counts
    (``nonneg_*``, one value per image)."""
    dev = args.device
    key = (width, height)
    if key not in cache:
        priors = point_priors(width, height, dev)
        prior_boxes = torch.cat(
            [
                priors[:, :2],
                priors[:, 2:3].repeat(1, 2) * args.prior_scale,
                priors.new_zeros(len(priors), 1),
            ],
            1,
        )
        cache[key] = (priors, prior_boxes, rpn_anchors(width, height, dev))
    priors, prior_boxes, anchors = cache[key]

    q = torch.as_tensor(qboxes, dtype=torch.float32, device=dev)
    rboxes = qbox2rbox(q)
    hboxes = torch.cat(
        [
            q[:, 0::2].min(1).values[:, None],
            q[:, 1::2].min(1).values[:, None],
            q[:, 0::2].max(1).values[:, None],
            q[:, 1::2].max(1).values[:, None],
        ],
        1,
    )
    centres = torch.cat(
        [
            RotatedBoxes(rboxes[i : i + 256]).find_inside_points(priors[:, :2]).sum(0)
            for i in range(0, len(rboxes), 256)
        ]
    )
    anchor_iou = chunked_max(lambda g, a: bbox_overlaps(g, a), hboxes, anchors)
    prior_iou = chunked_max(lambda g, p: rbbox_overlaps(g, p), rboxes, prior_boxes)
    prior_nwd = chunked_max(lambda g, p: rbbox_nwd(g, p, args.constant), rboxes, prior_boxes)
    nonneg_iou = non_negative_priors(rbbox_overlaps, rboxes, prior_boxes, args.neg_thr)
    nonneg_nwd = non_negative_priors(
        lambda g, p: rbbox_nwd(g, p, args.constant), rboxes, prior_boxes, args.neg_thr
    )
    return dict(
        nonneg_iou=np.array([nonneg_iou]),
        nonneg_nwd=np.array([nonneg_nwd]),
        size=(rboxes[:, 2] * rboxes[:, 3]).clamp(min=0).sqrt().cpu().numpy(),
        centres=centres.float().cpu().numpy(),
        anchor_iou=anchor_iou.cpu().numpy(),
        prior_iou=prior_iou.cpu().numpy(),
        prior_nwd=prior_nwd.cpu().numpy(),
    )


def bin_table(per_gt: dict[str, np.ndarray]) -> list[dict]:
    """Summary per size bin, plus 'all'."""
    size = per_gt['size']
    edges = (0.0, *SIZE_EDGES, float('inf'))
    rows = []
    bins = [
        (f'{lo:g}-{hi:g}' if hi != float('inf') else f'>={lo:g}', lo, hi)
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]
    for name, lo, hi in [*bins, ('all', 0.0, float('inf'))]:
        m = (size >= lo) & (size < hi)
        n = int(m.sum())
        if n == 0:
            continue
        rows.append(
            dict(
                bin=name,
                objects=n,
                share=float(m.mean()),
                no_centre=float((per_gt['centres'][m] == 0).mean()),
                centres=float(per_gt['centres'][m].mean()),
                no_rpn_pos=float((per_gt['anchor_iou'][m] < MIN_POS_IOU).mean()),
                best_anchor_iou=float(per_gt['anchor_iou'][m].mean()),
                best_prior_iou=float(per_gt['prior_iou'][m].mean()),
                best_prior_nwd=float(per_gt['prior_nwd'][m].mean()),
            )
        )
    return rows


def markdown(rows: list[dict]) -> str:
    """Rows as a markdown table."""
    head = (
        '| sqrt(wh) px | objects | share | no centre | centres | no RPN pos | '
        'best anchor IoU | best prior IoU | best prior NWD |'
    )
    lines = [head, '|' + '---|' * 9]
    for r in rows:
        lines.append(
            f'| {r["bin"]} | {r["objects"]} | {100 * r["share"]:.1f}% | '
            f'{100 * r["no_centre"]:.1f}% | {r["centres"]:.1f} | {100 * r["no_rpn_pos"]:.1f}% | '
            f'{r["best_anchor_iou"]:.2f} | {r["best_prior_iou"]:.2f} | {r["best_prior_nwd"]:.2f} |'
        )
    return '\n'.join(lines)


def main() -> None:
    """Entry point."""
    args = parse_args()
    cfg = Config.fromfile(args.config)
    init_default_scope(cfg.get('default_scope', 'mmrotate'))
    ds_cfg = cfg[args.split].dataset
    while 'dataset' in ds_cfg:  # unwrap e.g. ConcatDataset/RepeatDataset wrappers
        ds_cfg = ds_cfg.dataset
    ds_cfg = ds_cfg.copy()
    ds_cfg.pipeline = []
    dataset = DATASETS.build(ds_cfg)
    dataset.full_init()
    idx = list(range(len(dataset)))
    random.Random(args.seed).shuffle(idx)
    idx = idx[: args.max_images]

    cache: dict = {}
    parts: dict[str, list[np.ndarray]] = {}
    for i in idx:
        info = dataset.get_data_info(i)
        inst = [o for o in info['instances'] if not o.get('ignore_flag', 0) and len(o['bbox']) == 8]
        if not inst:
            continue
        width, height = info.get('width') or 800, info.get('height') or 800
        res = analyse_image(np.array([o['bbox'] for o in inst]), width, height, args, cache)
        for k, v in res.items():
            parts.setdefault(k, []).append(v)
    per_gt = {k: np.concatenate(v) for k, v in parts.items()}
    num_gts = len(per_gt['size'])
    band = {m: float(per_gt.pop(f'nonneg_{m}').sum()) / max(num_gts, 1) for m in ('iou', 'nwd')}
    rows = bin_table(per_gt)
    print(f'{args.config} [{args.split}], {len(idx)} images, C = {args.constant}')
    print(markdown(rows))
    print(
        f'Non-negative point priors per GT at neg_thr {args.neg_thr}: '
        f'IoU {band["iou"]:.1f}, NWD {band["nwd"]:.1f}'
    )
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(
                dict(
                    config=args.config,
                    images=len(idx),
                    constant=args.constant,
                    neg_thr=args.neg_thr,
                    non_negative_priors_per_gt=band,
                    rows=rows,
                ),
                f,
                indent=2,
            )


if __name__ == '__main__':
    main()
