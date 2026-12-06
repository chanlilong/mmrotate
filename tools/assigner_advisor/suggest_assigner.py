# Copyright (c) OpenMMLab. All rights reserved.
"""Suggest label-assigner hyperparameters for a config, without training.

Give it a detector config; it reads the training images through the config's
own train pipeline (so boxes are at network-input scale), builds the head's
prior generator (no model, no weights) and suggests values for four assigners
of point-prior heads (RTMDet style):

- ``dsl``: ``DynamicSoftLabelAssigner`` (RTMDet default), ``topk``,
  ``soft_center_radius``, ``iou_weight``;
- ``nwd-dsl-rka``: ``RankingDynamicSoftLabelAssigner``, ``rka_topk``,
  ``rka_prior_scale``, NWD ``C``;
- ``nwd-rka``: ``RankingAssigner``, ``topk``, ``point_prior_scale``,
  ``neg_thr``, NWD ``C``;
- ``fast-hungarian``: ``FastHungarianAssigner``, ``candidate_topk``,
  ``match_times``, ``box_cost`` (and the cost weights with ``--checkpoint``).

How:

1. Dataset statistics from a sample of training images (and the val
   annotations): object sizes (-> NWD ``C``), objects per image (-> test-time
   caps), objects with no prior centre inside them or narrower than the
   finest stride (DSL cannot reach them).
2. The real registered assigners run on those images with *simulated*
   predictions (``sim_predictions.py``) at an early and a late training
   quality, or with a checkpoint's real predictions (``--checkpoint``).
3. Each family's knobs are swept one at a time from a base (the config's own
   values for the family it trains, else data-derived C and default values) and
   picked by the rules of ``rules.py`` (starvation cap in the focus size bin,
   then the probe score ``coverage x pos IoU``, ties keep the base value; plus
   dedicated rules for ``neg_thr``, ``C``, ``candidate_topk`` and the knobs
   that set the number of positives, which the score must not lower).

Outputs (``--out-dir``): ``report.md``, ``suggested_assigners.yaml`` (one
``model.train_cfg.assigner`` per family) and ``advisor.json``::

    python tools/assigner_advisor/suggest_assigner.py CONFIG [--num-images 100] \\
        [--focus-size '<8'] [--size-edges 8 12 16 32] [--device cuda] [--checkpoint CKPT]

The metrics come from ``tools/assigner_tuning/assigner_probe.py``. See
``tools/assigner_advisor/README.md`` for the rules, their evidence and the
limits of the simulation.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import os
import os.path as osp
import sys
import time
from collections.abc import Sequence

import numpy as np
import torch
import yaml
from mmengine.config import Config, DictAction
from mmengine.registry import init_default_scope
from mmengine.structures import InstanceData

HERE = osp.dirname(osp.abspath(__file__))
sys.path[:0] = [HERE, osp.join(HERE, '..', 'assigner_tuning')]
import assigner_probe as probe  # noqa: E402
import rules  # noqa: E402
from sim_predictions import describe, simulate  # noqa: E402

from mmrotate.registry import MODELS, TASK_UTILS  # noqa: E402
from mmrotate.structures.bbox import RotatedBoxes  # noqa: E402
from mmrotate.utils import register_all_modules  # noqa: E402

FAMILIES = ('dsl', 'nwd-dsl-rka', 'nwd-rka', 'fast-hungarian')
NEG_THRS = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.01)
SCALES = (2.0, 3.0, 4.0, 6.0, 8.0)  # prior box sizes in strides
BASE_SCALE = 4.0  # default of RankingDynamicSoftLabelAssigner and FastHungarianAssigner
# knobs that set the number of positives per GT: decided by starvation, never lowered on score
COUNT_KNOBS = {('dsl', 'topk'), ('nwd-dsl-rka', 'rka_topk'), ('nwd-rka', 'topk')}
FAMILY_TYPES = {
    'dsl': {'DynamicSoftLabelAssigner', 'ChunkedDynamicSoftLabelAssigner'},
    'nwd-dsl-rka': {'RankingDynamicSoftLabelAssigner'},
    'nwd-rka': {'RankingAssigner'},
    'fast-hungarian': {'FastHungarianAssigner'},
}


# ----------------------------------------------------------------------------- data
def gt_boxes(data_sample: object) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotated GT boxes ``(G, 5)`` and labels of one pipeline output."""
    gt = data_sample.gt_instances
    b = gt.bboxes
    t = b.tensor if hasattr(b, 'tensor') else torch.as_tensor(b)
    if t.size(-1) == 4:  # horizontal
        t = torch.cat([(t[:, :2] + t[:, 2:]) / 2, t[:, 2:] - t[:, :2], t.new_zeros(len(t), 1)], 1)
    return t[:, :5].float(), gt.labels.long()


def prior_generator(cfg: Config) -> object:
    """The head's point-prior generator, without building the model."""
    head = cfg.model.bbox_head
    for key in ('prior_generator', 'anchor_generator'):  # RTMDet calls it anchor_generator
        if key in head:
            return TASK_UTILS.build(head[key])
    return MODELS.build(head).prior_generator  # the head's default


def image_priors(cfg: Config, shape: tuple[int, int], device: str) -> torch.Tensor:
    """The head's point priors ``(x, y, stride_w, stride_h)`` for a padded input shape."""
    gen = prior_generator(cfg)
    div = cfg.model.get('data_preprocessor', {}).get('pad_size_divisor', 1) or 1
    h, w = (int(math.ceil(s / div) * div) for s in shape)
    sizes = [(int(math.ceil(h / s[1])), int(math.ceil(w / s[0]))) for s in gen.strides]
    return torch.cat(gen.grid_priors(sizes, device=device, with_stride=True)).float()


def load_images(
    cfg: Config, dataset: object, indices: Sequence[int], device: str, seed: int
) -> list[dict]:
    """GTs (after the train pipeline), ignore boxes and priors of the sampled images."""
    out, cache = [], {}
    for k in indices:
        probe._seed(seed + int(k))
        item = dataset[k]
        ds = item['data_samples']
        boxes, labels = gt_boxes(ds)
        if len(boxes) == 0:
            continue
        shape = tuple(item['inputs'].shape[-2:])
        if shape not in cache:
            cache[shape] = image_priors(cfg, shape, device)
        ign = None
        if 'ignored_instances' in ds and len(ds.ignored_instances) > 0:
            ign = InstanceData(bboxes=ds.ignored_instances.bboxes)
        out.append(
            dict(
                gts=boxes.to(device),
                labels=labels.to(device),
                priors=cache[shape],
                ignore=ign,
                shape=shape,
            )
        )
    return out


def val_counts(cfg: Config) -> list[int]:
    """Objects per val image from the annotations (no pipeline)."""
    try:
        ds = probe.build_dataset(cfg, 'val')
        return [
            sum(1 for i in ds.get_data_info(k)['instances'] if not i.get('ignore_flag'))
            for k in range(len(ds))
        ]
    except Exception as e:  # noqa: BLE001 - optional statistics
        print(f'val statistics skipped: {e}')
        return []


def geometry_stats(images: Sequence[dict], edges: Sequence[float]) -> dict:
    """Object sizes and what point priors can reach, per size bin."""
    size, no_centre, thin = [], [], []
    for im in images:
        g, p = im['gts'], im['priors']
        size.append((g[:, 2] * g[:, 3]).clamp(min=0).sqrt().cpu())
        inside = RotatedBoxes(g).find_inside_points(p[:, :2])  # (P, G)
        no_centre.append((~inside.any(0)).cpu())
        thin.append((torch.minimum(g[:, 2], g[:, 3]) < p[:, 2].min()).cpu())
    size_t, nc, th = torch.cat(size).numpy(), torch.cat(no_centre).numpy(), torch.cat(thin).numpy()
    bins = np.digitize(size_t, edges)
    by_bin = {}
    for i, name in enumerate(probe.bin_names(edges)):
        m = bins == i
        if m.any():
            by_bin[name] = dict(
                gts=int(m.sum()),
                no_centre=float(nc[m].mean()),
                thinner_than_stride=float(th[m].mean()),
            )
    return dict(
        gts=int(len(size_t)),
        mean_size=float(size_t.mean()),
        median_size=float(np.median(size_t)),
        size_pct={p: float(np.percentile(size_t, p)) for p in (5, 25, 50, 75, 95)},
        no_centre=float(nc.mean()),
        thinner_than_stride=float(th.mean()),
        by_size=by_bin,
        strides=sorted({int(s) for s in images[0]['priors'][:, 2].unique().tolist()}),
        sizes=size_t.tolist(),
    )


def ignore_curve(images: Sequence[dict], c: float, scale: float, topk: int) -> dict[float, float]:
    """RankingAssigner's ignored priors per GT against ``neg_thr`` (geometry only)."""
    nwd = TASK_UTILS.build(dict(type='RBboxNWD2D', constant=c))
    best, n_gt = [], 0
    for im in images:
        p = im['priors']
        boxes = torch.cat([p[:, :2], p[:, 2:4] * scale, p.new_zeros(len(p), 1)], 1)
        best.append(nwd(im['gts'], boxes).max(dim=0).values.cpu())
        n_gt += len(im['gts'])
    m = torch.cat(best)
    return {t: max(0.0, float((m >= t).sum()) / n_gt - topk) for t in NEG_THRS}


# ----------------------------------------------------------------------------- samples
def make_samples(images: Sequence[dict], num_classes: int, quality: float, seed: int) -> list:
    """Assigner inputs with simulated predictions at one training quality."""
    out = []
    for i, im in enumerate(images):
        pred, logits = simulate(
            im['priors'], im['gts'], im['labels'], num_classes, quality, seed + i
        )
        out.append(
            probe.Sample(
                InstanceData(priors=im['priors'], bboxes=pred, scores=logits),
                InstanceData(bboxes=RotatedBoxes(im['gts']), labels=im['labels']),
                im['ignore'],
            )
        )
    return out


# ----------------------------------------------------------------------------- families
def family_specs(c: float, scale: float, checkpoint: bool) -> dict[str, tuple[dict, dict]]:
    """Base config and one-at-a-time sweep of every family (data-derived C, default scale)."""
    nwd = dict(type='RBboxNWD2D', constant=c)
    iou = dict(type='RBboxOverlaps2D')
    other_scales = [s for s in SCALES if s != scale]
    fh_sweep = dict(candidate_topk=[4, 8, 16, 32, 64], box_cost=['iou'], match_times=[2, 3])
    if checkpoint:
        fh_sweep.update(cls_weight=[1.0, 4.0], box_weight=[1.0, 4.0], center_weight=[0.0, 2.0])
    return {
        'dsl': (
            # same assignment as mmdet.DynamicSoftLabelAssigner, bounded memory
            dict(
                type='ChunkedDynamicSoftLabelAssigner',
                iou_calculator=iou,
                topk=13,
                soft_center_radius=3.0,
                iou_weight=3.0,
            ),
            dict(topk=[5, 9, 17, 25], soft_center_radius=[1.0, 2.0, 5.0], iou_weight=[1.0, 5.0]),
        ),
        'nwd-dsl-rka': (
            dict(
                type='RankingDynamicSoftLabelAssigner',
                topk=13,
                rka_topk=3,
                rka_prior_scale=scale,
                rka_calculator=nwd,
                iou_calculator=iou,
            ),
            dict(rka_topk=[1, 2, 6, 9], rka_prior_scale=other_scales),
        ),
        'nwd-rka': (
            dict(
                type='RankingAssigner',
                topk=3,
                neg_thr=1.01,
                point_prior_scale=scale,
                iou_calculator=nwd,
                quality_calculator=iou,
            ),
            dict(topk=[1, 2, 6, 9], point_prior_scale=other_scales),
        ),
        'fast-hungarian': (
            dict(
                type='FastHungarianAssigner',
                box_cost='nwd',
                nwd_constant=c,
                candidate_topk=16,
                cls_weight=2.0,
                box_weight=2.0,
                center_weight=1.0,
                match_times=1,
                repair='lsa',
                point_prior_scale=scale,
                solver='scipy',
            ),
            fh_sweep,
        ),
    }


def evaluate(
    cand: probe.Candidate, sample_sets: dict[str, list], device: str, edges: Sequence[float]
) -> dict:
    """Probe metrics of one candidate on every prediction set (+ ms per image)."""
    assigner = TASK_UTILS.build(copy.deepcopy(cand.cfg))
    out = {}
    for name, samples in sample_sets.items():
        t0 = time.perf_counter()
        stats = probe.assignment_stats(assigner, samples, device)
        ms = 1e3 * (time.perf_counter() - t0) / max(1, len(samples))
        s = probe.summarize(stats, edges)
        s['ms'] = ms
        n_prior = sum(len(x.pred) for x in samples)
        s['ignored_per_gt'] = s['ignored'] * n_prior / max(1, s['gts'])
        out[name] = s
    return out


def mean_metric(res: dict, key: str, focus: str | None = None) -> float:
    """Mean of a metric over the prediction sets (in the focus bin if given)."""
    vals = []
    for s in res.values():
        block = s['by_size'].get(focus, {}) if focus else s
        if key in block:
            vals.append(block[key])
    return float(np.mean(vals)) if vals else float('nan')


def worst_starved(res: dict, focus: str | None) -> float:
    """Starvation in the focus bin, worst over the prediction sets."""
    vals = [(s['by_size'].get(focus, {}) if focus else s).get('starved', 0.0) for s in res.values()]
    return float(max(vals)) if vals else 0.0


def fh_same_prior(
    base: dict, ks: Sequence[int], samples: Sequence, device: str, max_gts: int
) -> dict[int, float]:
    """Share of GTs matched to the same prior as the exact dense optimum, per candidate_topk."""
    use = [s for s in samples if len(s.gt) <= max_gts]
    if not use:
        return {}
    ref_a = TASK_UTILS.build({**base, 'repair': 'full'})
    refs = []
    for s in use:
        r = ref_a.assign(s.pred.to(device), s.gt.to(device)).gt_inds
        refs.append(r)
    out = {}
    for k in ks:
        a = TASK_UTILS.build({**base, 'candidate_topk': k})
        same = total = 0
        for s, r in zip(use, refs, strict=True):
            g = a.assign(s.pred.to(device), s.gt.to(device)).gt_inds
            pos = r > 0
            same += int((g[pos] == r[pos]).sum())
            total += int(pos.sum())
        out[k] = same / max(1, total)
    return out


# ----------------------------------------------------------------------------- suggestions
def class_default(type_name: str, key: str) -> object:
    """Default of an assigner argument that a base config leaves out."""
    cls = TASK_UTILS.get(type_name)
    for klass in getattr(cls, '__mro__', ()):
        init = klass.__dict__.get('__init__')
        if init is not None:
            param = inspect.signature(init).parameters.get(key)
            if param is not None and param.default is not inspect.Parameter.empty:
                return param.default
    return None


def pick_family(
    family: str,
    base: dict,
    sweep: dict,
    results: dict[str, dict],
    focus: str | None,
    cap: float,
    extra: dict,
) -> tuple[dict, list[tuple[str, object, str]]]:
    """Suggested config and (knob, value, reason) lines for one family."""
    base_res = results[family]
    suggestion = copy.deepcopy(base)
    reasons = []
    for key, values in sweep.items():
        current = probe.get_path(base, key)
        if current is None:
            current = class_default(base['type'], key)
        scores = {current: mean_metric(base_res, 'score')}
        starved = {current: worst_starved(base_res, focus)}
        for v in values:
            name = f'{family}: {key}={probe._fmt(v)}'
            if name in results:
                scores[v] = mean_metric(results[name], 'score')
                starved[v] = worst_starved(results[name], focus)
        if (family, key) in COUNT_KNOBS:
            value, why = rules.count_knob(starved, current)
        elif family == 'fast-hungarian' and key == 'candidate_topk' and extra.get('same'):
            value, why = rules.candidate_topk(extra['same'])
        elif family == 'fast-hungarian' and key == 'match_times':
            value, why = rules.match_times(extra.get('nms_free', True), scores)
        else:
            value, why = rules.best_by_score(scores, starved, current, cap)
        probe.set_path(suggestion, key, value)
        reasons.append((key, value, why))
    return suggestion, reasons


def adopt_config_values(specs: dict[str, tuple[dict, dict]], assigner: dict | None) -> list[str]:
    """Start the family the config already uses from the config's own knob values.

    The advisor's start is only a default: on a tie the base value is kept,
    so it must be the value the user already trains with. (On AI-TOD the
    prior scale 3 replaced A7's 4 on a tie and lost 0.4 mAP, T3.)
    The replaced start value joins the sweep.
    """
    if not assigner:
        return []
    kind = str(assigner.get('type', '')).split('.')[-1]
    notes = []
    for fam, (base, sweep) in specs.items():
        if kind not in FAMILY_TYPES[fam]:
            continue
        for key, values in sweep.items():
            value = assigner.get(key)
            scalar = isinstance(value, int | float | str) and not isinstance(value, bool)
            if not scalar or value == base.get(key):
                continue
            old = base.get(key)
            base[key] = value
            sweep[key] = [v for v in values if v != value] + ([old] if old not in values else [])
            notes.append(f'{fam} `{key}` {value} (advisor start {old})')
    return notes


def fmt_pct(v: float | None) -> str:
    return '-' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{100 * v:.1f}'


def write_report(
    path: str,
    args: argparse.Namespace,
    stats: dict,
    caps: tuple[dict, str],
    c_rule: tuple[float, str],
    neg: tuple[float, str],
    families: dict,
    results: dict,
    focus: str | None,
    sets: Sequence[str],
) -> None:
    """Markdown report."""
    L = [f'# Assigner advisor: `{args.config}`', '']
    L += [
        f'{stats["images"]} training images (stratified by object count) for the assignments, '
        f'{stats["stats_images"]} (uniform) with {stats["gts"]} objects for the statistics; '
        f'strides {stats["strides"]}; predictions: {", ".join(sets)}. Focus size bin: '
        f'`{focus or "all"}`, starvation cap {100 * args.max_starved:.1f}%.',
        '',
        '## Dataset',
        '',
        f'- Object size sqrt(w*h): mean {stats["mean_size"]:.1f} px, median '
        f'{stats["median_size"]:.1f} px, 5-95% {stats["size_pct"][5]:.1f}-'
        f'{stats["size_pct"][95]:.1f} px.',
        f'- NWD constant C: **{c_rule[0]}** ({c_rule[1]}).',
        f'- No prior centre inside the box (DSL has no candidate): {fmt_pct(stats["no_centre"])}%; '
        f'narrower than the finest stride: {fmt_pct(stats["thinner_than_stride"])}%.',
        f'- Test caps: {caps[0]} ({caps[1]}).',
        "- Started from the config's own assigner: "
        + ('; '.join(stats.get('config_start', [])) or "no knob of the config's family differs")
        + '.',
        '',
        '| size bin | GTs | no prior centre inside % | narrower than stride % |',
        '|---|---|---|---|',
    ]
    for name, b in stats['by_size'].items():
        L.append(
            f'| {name} | {b["gts"]} | {fmt_pct(b["no_centre"])} | '
            f'{fmt_pct(b["thinner_than_stride"])} |'
        )
    L += ['', f'NWD-RKA ignore band: {neg[1]}.', '', '## Suggestions', '']
    for fam, (_cfg, reasons, final) in families.items():
        L += [f'### {fam}', '', '| knob | suggested | why |', '|---|---|---|']
        for key, value, why in reasons:
            L.append(f'| `{key}` | **{value}** | {why} |')
        L += [
            '',
            f'Suggested config: score {final["score"]:.3f} (base {final["base_score"]:.3f}), '
            'starved (focus, worst) '
            f'{fmt_pct(final["starved"])}%, positives/GT {final["pos_per_gt"]:.2f}, '
            f'pos IoU {final["pos_iou"]:.3f}, ignored priors/GT {final["ignored"]:.1f}, '
            f'{final["ms"]:.0f} ms/img.',
            '',
        ]
    L += [
        '## All candidates',
        '',
        '| candidate | score | coverage | pos IoU | pos/GT | starved % (focus) | '
        'ignored/GT | ms/img |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for name, res in results.items():
        L.append(
            f'| {name} | {mean_metric(res, "score"):.3f} | {mean_metric(res, "coverage"):.3f} | '
            f'{mean_metric(res, "pos_iou"):.3f} | {mean_metric(res, "pos_per_gt"):.2f} | '
            f'{fmt_pct(worst_starved(res, focus))} | {mean_metric(res, "ignored_per_gt"):.1f} | '
            f'{mean_metric(res, "ms"):.0f} |'
        )
    L += [
        '',
        'Metrics are the mean over the prediction sets; starvation is the worst. See '
        '`tools/assigner_advisor/README.md` before acting on small differences.',
    ]
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')


# ----------------------------------------------------------------------------- main
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('config')
    p.add_argument('--num-images', type=int, default=100, help='images assigned (stratified)')
    p.add_argument('--stats-images', type=int, default=300, help='images for sizes (uniform)')
    p.add_argument('--qualities', type=float, nargs='+', default=[0.3, 0.8])
    p.add_argument('--checkpoint', help='use real predictions of these weights instead')
    p.add_argument('--families', nargs='+', choices=FAMILIES, default=list(FAMILIES))
    p.add_argument('--size-edges', type=float, nargs='+', default=list(probe.DEFAULT_SIZE_EDGES))
    p.add_argument('--focus-size', help="size bin to protect, e.g. '<8' (default: smallest bin)")
    p.add_argument('--max-starved', type=float, default=0.02, help='cap in the focus bin')
    p.add_argument('--max-ignored-per-gt', type=float, default=0.0)
    p.add_argument(
        '--allow-nms',
        action='store_true',
        help='FastHungarian: allow match_times > 1 (then NMS is needed)',
    )
    p.add_argument(
        '--fh-ref-max-gts',
        type=int,
        default=400,
        help='dense Hungarian reference only on images up to this many GTs',
    )
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out-dir')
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
    out_dir = args.out_dir or osp.join(
        'work_dirs', 'assigner_advisor', osp.splitext(osp.basename(args.config))[0]
    )
    os.makedirs(out_dir, exist_ok=True)
    edges = args.size_edges
    focus = args.focus_size or probe.bin_names(edges)[0]
    num_classes = cfg.model.bbox_head.num_classes

    dataset = probe.build_dataset(cfg, 'train')
    idx = probe.pick_images(dataset, args.num_images, args.seed)
    print(f'loading {len(idx)} training images through the train pipeline')
    images = load_images(cfg, dataset, idx, args.device, args.seed)
    # Statistics (sizes -> C) from a uniform sample: the stratified one above
    # favours dense images, whose objects are smaller.
    rng = np.random.default_rng(args.seed + 1)
    n_stats = min(args.stats_images, len(dataset))
    stat_idx = sorted(rng.choice(len(dataset), n_stats, replace=False).tolist())
    stat_images = load_images(cfg, dataset, stat_idx, args.device, args.seed)
    stats = geometry_stats(stat_images, edges)
    stats['images'] = len(images)
    stats['stats_images'] = len(stat_images)
    stats['max_gts_sample'] = max(len(im['gts']) for im in images)
    vc = val_counts(cfg)
    max_gts = max([len(im['gts']) for im in images] + vc)
    tc = cfg.model.get('test_cfg', {}) or {}
    caps = rules.test_caps(max_gts, int(tc.get('nms_pre', 0)), int(tc.get('max_per_img', 0)))
    c_rule = rules.nwd_constant(stats['sizes'])
    c = c_rule[0]
    # The prior box scale starts at the assigners' default; the sweep moves it
    # only on a clear win. A data-derived start (scale x finest stride ~ the
    # median object, 3 on AI-TOD) tied 4 on the score and lost 0.4 mAP (T3).
    scale = BASE_SCALE
    neg = rules.neg_thr(ignore_curve(images, c, scale, 3), args.max_ignored_per_gt)

    if args.checkpoint:
        sample_sets = {
            'checkpoint': probe.collect_samples(
                cfg, args.checkpoint, idx, dataset, args.device, 'bbox_head', args.seed
            )
        }
    else:
        sample_sets = {
            f'sim q={q:g} ({describe(q)})': make_samples(images, num_classes, q, args.seed)
            for q in args.qualities
        }

    specs = family_specs(c, scale, bool(args.checkpoint))
    train_cfg = cfg.model.get('train_cfg', {}) or {}
    stats['config_start'] = adopt_config_values(specs, train_cfg.get('assigner'))
    families, all_results = {}, {}
    for fam in args.families:
        base, sweep = specs[fam]
        cands = probe.expand_family(fam, base, sweep, 'oat')
        results = {}
        for cand in cands:
            print(f'  {cand.name}', flush=True)
            results[cand.name] = evaluate(cand, sample_sets, args.device, edges)
        extra = dict(nms_free=not args.allow_nms)
        if fam == 'fast-hungarian':
            first = next(iter(sample_sets.values()))
            extra['same'] = fh_same_prior(
                base,
                sweep['candidate_topk'] + [base['candidate_topk']],
                first,
                args.device,
                args.fh_ref_max_gts,
            )
        suggestion, reasons = pick_family(fam, base, sweep, results, focus, args.max_starved, extra)
        if fam == 'nwd-rka':
            suggestion['neg_thr'] = neg[0]
            reasons.append(('neg_thr', neg[0], neg[1]))
        if fam != 'dsl':
            reasons.append(('NWD C', c, c_rule[1]))
        final_res = evaluate(
            probe.Candidate(f'{fam} (suggested)', fam, suggestion), sample_sets, args.device, edges
        )
        results[f'{fam} (suggested)'] = final_res
        final = dict(
            base_score=mean_metric(results[fam], 'score'),
            score=mean_metric(final_res, 'score'),
            starved=worst_starved(final_res, focus),
            pos_per_gt=mean_metric(final_res, 'pos_per_gt'),
            pos_iou=mean_metric(final_res, 'pos_iou'),
            ignored=mean_metric(final_res, 'ignored_per_gt'),
            ms=mean_metric(final_res, 'ms'),
        )
        families[fam] = (suggestion, reasons, final)
        all_results.update(results)

    write_report(
        osp.join(out_dir, 'report.md'),
        args,
        stats,
        caps,
        c_rule,
        neg,
        families,
        all_results,
        focus,
        list(sample_sets),
    )
    with open(osp.join(out_dir, 'suggested_assigners.yaml'), 'w') as f:
        f.write(
            f'# Suggested by tools/assigner_advisor for {args.config}\n'
            '# Paste one block as model.train_cfg.assigner (with _delete_: true).\n'
        )
        yaml.safe_dump({fam: v[0] for fam, v in families.items()}, f, sort_keys=False)
    stats.pop('sizes')
    with open(osp.join(out_dir, 'advisor.json'), 'w') as f:
        json.dump(
            dict(
                stats=stats,
                caps=caps[0],
                nwd_constant=c,
                prior_scale=scale,
                neg_thr=neg[0],
                suggestions={k: v[0] for k, v in families.items()},
                reasons={k: [list(map(str, r)) for r in v[1]] for k, v in families.items()},
                results=all_results,
            ),
            f,
            indent=1,
            default=str,
        )
    print(open(osp.join(out_dir, 'report.md')).read())


if __name__ == '__main__':
    main()
