# Copyright (c) OpenMMLab. All rights reserved.
"""Toy scenes, simulated predictions and plots for the label-assigner notebook.

``label_assigners_explained.ipynb`` keeps its cells about the assigners
themselves; the scene building and plotting boilerplate lives here. Every
assigner is the real registered class, built through ``TASK_UTILS``.

Conventions:
- point priors are ``(x, y, stride_w, stride_h)``, as RTMDet's
  ``MlvlPointGenerator(offset=0, with_stride=True)`` makes them;
- GT and predicted boxes are rotated boxes ``(cx, cy, w, h, theta)`` with
  ``theta = 0`` (AI-TOD boxes are axis-aligned); ``rbox_to_xyxy`` converts them
  for the horizontal-box assigners (MaxIoU, Hungarian);
- an assignment is the ``gt_inds`` vector of ``AssignResult``: ``-1`` ignored,
  ``0`` negative (background), ``k > 0`` positive for GT ``k - 1``.
"""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mmdet.structures.bbox import bbox_overlaps
from mmengine.registry import init_default_scope
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.registry import TASK_UTILS
from mmrotate.structures.bbox import RotatedBoxes, rbbox_overlaps

STRIDES = (4, 8, 16, 32)
LEVEL_NAMES = ('P2', 'P3', 'P4', 'P5')
# One colour per GT (positives are drawn in their GT's colour).
GT_COLOURS = ('#d62728', '#1f77b4', '#2ca02c', '#9467bd', '#8c564b', '#e377c2', '#17becf')
IGNORE_COLOUR = '#ff7f0e'
NEG_COLOUR = '#c7c7c7'


def setup() -> None:
    """Register mmrotate/mmdet modules and pick readable plot defaults."""
    init_default_scope('mmrotate')
    plt.rcParams.update({'figure.dpi': 90, 'savefig.dpi': 90, 'font.size': 9, 'axes.titlesize': 10})


# ----------------------------------------------------------------------------
# Scene
# ----------------------------------------------------------------------------
def point_priors(width: int, height: int, strides: Sequence[int] = STRIDES) -> Tensor:
    """Point priors ``(x, y, stride, stride)`` over all levels, P2 first."""
    out = []
    for s in strides:
        ys, xs = torch.meshgrid(
            torch.arange(0, height, s, dtype=torch.float32),
            torch.arange(0, width, s, dtype=torch.float32),
            indexing='ij',
        )
        st = torch.full_like(xs.flatten(), float(s))
        out.append(torch.stack([xs.flatten(), ys.flatten(), st, st], 1))
    return torch.cat(out)


def prior_level(priors: Tensor, strides: Sequence[int] = STRIDES) -> Tensor:
    """FPN level index (0 = P2) of each point prior."""
    lv = torch.zeros(len(priors), dtype=torch.long)
    for i, s in enumerate(strides):
        lv[priors[:, 2] == s] = i
    return lv


def anchors_xyxy(
    width: int,
    height: int,
    strides: Sequence[int] = (4, 8, 16, 32, 64),
    scale: float = 8,
    ratios: Sequence[float] = (0.5, 1.0, 2.0),
) -> tuple[Tensor, Tensor]:
    """Anchors of mmdet's ``AnchorGenerator`` (centre offset 0), and their
    centres. Defaults are Faster R-CNN's RPN: ``scale * stride`` = 32 px and up.
    """
    boxes, centres = [], []
    for s in strides:
        base = s * scale
        wh = torch.tensor([(base / r**0.5, base * r**0.5) for r in ratios])
        ys, xs = torch.meshgrid(
            torch.arange(0, height, s, dtype=torch.float32),
            torch.arange(0, width, s, dtype=torch.float32),
            indexing='ij',
        )
        ctr = torch.stack([xs.flatten(), ys.flatten()], 1)[:, None, :].expand(-1, len(ratios), 2)
        boxes.append(torch.cat([ctr - wh / 2, ctr + wh / 2], -1).reshape(-1, 4))
        centres.append(ctr.reshape(-1, 2))
    return torch.cat(boxes), torch.cat(centres)


def rbox_to_xyxy(rboxes: Tensor) -> Tensor:
    """Axis-aligned ``(cx, cy, w, h, 0)`` boxes to ``(x1, y1, x2, y2)``."""
    c, wh = rboxes[:, :2], rboxes[:, 2:4]
    return torch.cat([c - wh / 2, c + wh / 2], 1)


def make_scene(
    objects: Sequence[tuple[float, float, float, float]], labels: Sequence[int] | None = None
) -> tuple[Tensor, Tensor]:
    """GT rboxes from ``(cx, cy, w, h)`` tuples, and their class labels."""
    gts = torch.tensor([[cx, cy, w, h, 0.0] for cx, cy, w, h in objects])
    lab = torch.tensor(list(labels) if labels is not None else [0] * len(objects))
    return gts, lab


def random_scene(
    num: int,
    width: int,
    height: int,
    size_range: tuple[float, float] = (3.0, 30.0),
    num_classes: int = 2,
    seed: int = 0,
) -> tuple[Tensor, Tensor]:
    """A busy scene: ``num`` boxes with log-uniform sizes and aspect ratios
    between 1:2 and 2:1, centres kept inside the image, and their labels."""
    g = torch.Generator().manual_seed(seed)
    lo, hi = np.log(size_range[0]), np.log(size_range[1])
    s = torch.exp(torch.empty(num).uniform_(float(lo), float(hi), generator=g))
    r = torch.exp(torch.empty(num).uniform_(float(np.log(0.5)), float(np.log(2.0)), generator=g))
    w, h = s * r.sqrt(), s / r.sqrt()
    cx = w / 2 + torch.rand(num, generator=g) * (width - w)
    cy = h / 2 + torch.rand(num, generator=g) * (height - h)
    gts = torch.stack([cx, cy, w, h, torch.zeros(num)], 1)
    return gts, torch.randint(0, num_classes, (num,), generator=g)


def qboxes_to_rboxes(qboxes: Tensor) -> Tensor:
    """Axis-aligned 4-corner boxes (as ``AITODv2Dataset`` loads them) to
    ``(cx, cy, w, h, 0)``. Unlike ``qbox2rbox``, this never returns a 90 degree
    angle with width and height swapped, so ``w`` stays the horizontal size."""
    x, y = qboxes[:, 0::2], qboxes[:, 1::2]
    x1, x2 = x.min(1).values, x.max(1).values
    y1, y2 = y.min(1).values, y.max(1).values
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, torch.zeros_like(x1)], 1)


def box_size(rboxes: Tensor) -> Tensor:
    """``sqrt(w * h)`` of each box."""
    return (rboxes[:, 2] * rboxes[:, 3]).sqrt()


# ----------------------------------------------------------------------------
# Simulated predictions
# ----------------------------------------------------------------------------
def simulate_predictions(
    priors: Tensor,
    gts: Tensor,
    gt_labels: Tensor,
    quality: float,
    num_classes: int = 2,
    seed: int = 0,
) -> tuple[Tensor, Tensor]:
    """What a half-trained dense head might predict, without a model.

    Each prior regresses a box towards its nearest GT. Distance is measured in
    units of ``max(object size, 8 px)``, so even a 3 px object has a few
    neighbouring priors that see it. The box error grows with that distance and
    shrinks with ``quality`` (0 = untrained, 1 = perfect); priors more than 1.5
    units away predict a background-sized box at their own position. The
    probability of the nearest GT's class is
    ``IoU(pred, GT) * (0.3 + 0.7 * quality) * exp(-distance^2)``: it follows
    box quality and peaks near the object centre. Other classes stay near 0.

    Returns:
        tuple[Tensor, Tensor]: predicted rboxes ``(N, 5)`` and class logits
        ``(N, num_classes)``.
    """
    g = torch.Generator().manual_seed(seed)
    size = box_size(gts).clamp(min=1.0)
    d = torch.cdist(priors[:, :2], gts[:, :2]) / size.clamp(min=8.0)[None]
    near = d.argmin(1)
    dn = d.gather(1, near[:, None])[:, 0]
    gt = gts[near]
    err = (1.0 - quality) * (0.15 + 0.5 * dn) + 0.03
    ctr = gt[:, :2] + torch.randn(len(priors), 2, generator=g) * err[:, None] * size[near, None]
    wh = gt[:, 2:4] * torch.exp(torch.randn(len(priors), 2, generator=g) * err[:, None])
    far = dn > 1.5
    ctr[far] = priors[far, :2]
    wh[far] = priors[far, 2:4] * 1.5
    pred = torch.cat([ctr, wh, torch.zeros(len(priors), 1)], 1)

    iou = rbbox_overlaps(pred, gt, is_aligned=True).clamp(0, 1)
    p = (iou * (0.3 + 0.7 * quality) * torch.exp(-(dn**2))).clamp(0.01, 0.95)
    p[far] = 0.01
    logits = torch.full((len(priors), num_classes), -4.6)
    logits[torch.arange(len(priors)), gt_labels[near]] = torch.logit(p)
    return pred, logits


# ----------------------------------------------------------------------------
# Running assigners
# ----------------------------------------------------------------------------
def assign_points(
    cfg: dict,
    priors: Tensor,
    gts: Tensor,
    gt_labels: Tensor,
    pred_boxes: Tensor | None = None,
    pred_logits: Tensor | None = None,
) -> Tensor:
    """Run a point-prior assigner (DSL, RankingAssigner, ...) as RTMDet's
    rotated head calls it; return ``gt_inds``."""
    assigner = TASK_UTILS.build(cfg)
    pred = InstanceData(priors=priors)
    if pred_boxes is not None:
        pred.bboxes = pred_boxes
    if pred_logits is not None:
        pred.scores = pred_logits
    gt = InstanceData(bboxes=RotatedBoxes(gts), labels=gt_labels)
    return assigner.assign(pred, gt).gt_inds


def assign_anchors(cfg: dict, anchors: Tensor, gts: Tensor, gt_labels: Tensor) -> Tensor:
    """Run an anchor assigner (MaxIoU) on horizontal anchors; return ``gt_inds``."""
    assigner = TASK_UTILS.build(cfg)
    pred = InstanceData(priors=anchors)
    gt = InstanceData(bboxes=rbox_to_xyxy(gts), labels=gt_labels)
    return assigner.assign(pred, gt).gt_inds


def assign_hungarian(
    match_costs: list[dict],
    pred_boxes: Tensor,
    pred_logits: Tensor,
    gts: Tensor,
    gt_labels: Tensor,
    img_shape: tuple[int, int],
) -> Tensor:
    """Run ``mmdet.HungarianAssigner`` (horizontal boxes); return ``gt_inds``."""
    assigner = TASK_UTILS.build(dict(type='mmdet.HungarianAssigner', match_costs=match_costs))
    pred = InstanceData(bboxes=rbox_to_xyxy(pred_boxes), scores=pred_logits)
    gt = InstanceData(bboxes=rbox_to_xyxy(gts), labels=gt_labels)
    return assigner.assign(pred, gt, img_meta=dict(img_shape=img_shape)).gt_inds


def counts(gt_inds: Tensor, num_gts: int) -> dict[str, object]:
    """Positives per GT, and totals of positive / negative / ignored priors."""
    per_gt = [int((gt_inds == k + 1).sum()) for k in range(num_gts)]
    return dict(
        pos_per_gt=per_gt,
        pos=int((gt_inds > 0).sum()),
        neg=int((gt_inds == 0).sum()),
        ignored=int((gt_inds < 0).sum()),
    )


def hbox_iou(a: Tensor, b: Tensor) -> Tensor:
    """Pairwise IoU of ``(cx, cy, w, h, 0)`` boxes, computed as horizontal boxes."""
    return bbox_overlaps(rbox_to_xyxy(a), rbox_to_xyxy(b))


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def draw_boxes(
    ax: Axes,
    rboxes: Tensor,
    colours: Sequence[str] | None = None,
    lw: float = 1.6,
    ls: str = '-',
    fill: bool = False,
    alpha: float = 1.0,
) -> None:
    """Axis-aligned rboxes as rectangles (GT ``k`` in ``GT_COLOURS[k]``)."""
    for k, b in enumerate(rboxes.tolist()):
        cx, cy, w, h = b[:4]
        c = (colours or GT_COLOURS)[k % len(colours or GT_COLOURS)]
        ax.add_patch(
            Rectangle(
                (cx - w / 2, cy - h / 2), w, h, fill=fill, ec=c, fc=c, lw=lw, ls=ls, alpha=alpha
            )
        )


def setup_axes(ax: Axes, width: int, height: int, title: str = '') -> None:
    """Image-style axes (y down), equal aspect, light grid at the P2 stride."""
    ax.set_xlim(-2, width + 1)
    ax.set_ylim(height + 1, -2)
    ax.set_aspect('equal')
    ax.set_xticks(range(0, width + 1, 16))
    ax.set_yticks(range(0, height + 1, 16))
    ax.tick_params(labelsize=7)
    if title:
        ax.set_title(title)


def draw_assignment(
    ax: Axes,
    priors: Tensor,
    gt_inds: Tensor,
    gts: Tensor,
    width: int,
    height: int,
    title: str = '',
    levels: Sequence[int] = (0, 1, 2, 3),
    show_neg: bool = True,
) -> None:
    """Point priors coloured by their label: positives in their GT's colour,
    ignored orange crosses, negatives grey dots. Marker size grows with level.
    """
    lv = prior_level(priors)
    sizes = (14, 40, 90, 160)
    for level in levels:
        m = lv == level
        p, gi = priors[m], gt_inds[m]
        if show_neg:
            n = gi == 0
            ax.scatter(p[n, 0], p[n, 1], s=sizes[level] * 0.25, c=NEG_COLOUR, lw=0, zorder=1)
        ig = gi < 0
        ax.scatter(
            p[ig, 0], p[ig, 1], s=sizes[level] * 0.6, c=IGNORE_COLOUR, marker='x', lw=1.2, zorder=2
        )
        for k in gi[gi > 0].unique().tolist():
            pk = p[gi == k]
            ax.scatter(
                pk[:, 0],
                pk[:, 1],
                s=sizes[level],
                c=GT_COLOURS[(k - 1) % len(GT_COLOURS)],
                marker='o',
                ec='black',
                lw=0.6,
                zorder=3,
            )
    draw_boxes(ax, gts)
    setup_axes(ax, width, height, title)


def assignment_legend(fig: plt.Figure, loc: str = 'lower center', ncol: int = 6) -> None:
    """Shared legend for ``draw_assignment`` panels."""
    handles = [
        Line2D(
            [], [], ls='', marker='o', mfc=GT_COLOURS[0], mec='black', label='positive (GT colour)'
        ),
        Line2D([], [], ls='', marker='x', mec=IGNORE_COLOUR, mew=1.5, label='ignored (no loss)'),
        Line2D([], [], ls='', marker='o', mfc=NEG_COLOUR, mec=NEG_COLOUR, ms=4, label='negative'),
        Line2D(
            [],
            [],
            ls='',
            marker='o',
            mfc='white',
            mec='black',
            ms=3,
            label='P2 (small) ... P5 (large)',
        ),
    ]
    fig.legend(handles=handles, loc=loc, ncol=ncol, frameon=False, fontsize=8)


def grid_values(priors: Tensor, values: Tensor, level: int, width: int, height: int) -> np.ndarray:
    """Values of one level's priors as a 2D array (row = y)."""
    s = STRIDES[level]
    m = prior_level(priors) == level
    return values[m].reshape(len(range(0, height, s)), len(range(0, width, s))).numpy()


def heatmap_on_grid(
    ax: Axes,
    priors: Tensor,
    values: Tensor,
    gts: Tensor,
    width: int,
    height: int,
    level: int = 0,
    title: str = '',
    cmap: str = 'viridis',
    vmin: float | None = None,
    vmax: float | None = None,
    annotate: bool = False,
    fmt: str = '{:.2f}',
) -> object:
    """A per-prior value on one level's grid (each cell centred on its prior)."""
    s = STRIDES[level]
    arr = grid_values(priors, values, level, width, height)
    im = ax.imshow(
        arr,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=(-s / 2, arr.shape[1] * s - s / 2, arr.shape[0] * s - s / 2, -s / 2),
        interpolation='nearest',
    )
    if annotate:
        for (r, c), v in np.ndenumerate(arr):
            if np.isfinite(v):
                t = ax.text(
                    c * s,
                    r * s,
                    fmt.format(v),
                    ha='center',
                    va='center',
                    fontsize=6,
                    color='w',
                    clip_on=True,
                )
                t.set_in_layout(False)  # labels outside a zoomed view must not shrink the axes
    draw_boxes(ax, gts, colours=['white'] * len(gts), lw=1.4)
    setup_axes(ax, width, height, title)
    return im


def zoom(ax: Axes, box: Tensor, margin: float) -> None:
    """Zoom an image-style axis onto one ``(cx, cy, w, h, ...)`` box."""
    cx, cy = float(box[0]), float(box[1])
    half = max(float(box[2]), float(box[3])) / 2 + margin
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy + half, cy - half)
    ax.set_xticks([])
    ax.set_yticks([])


def draw_anchor_assignment(
    ax: Axes,
    anchors: Tensor,
    gt_inds: Tensor,
    gts: Tensor,
    width: int,
    height: int,
    title: str = '',
) -> None:
    """Positive anchors as boxes in their GT's colour, ignored anchors as thin
    orange boxes; GTs as thick outlines. Negatives (the rest) are not drawn.
    """
    for k in gt_inds[gt_inds > 0].unique().tolist():
        for x1, y1, x2, y2 in anchors[gt_inds == k].tolist():
            c = GT_COLOURS[(k - 1) % len(GT_COLOURS)]
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=c, lw=1.0, ls='--'))
    for x1, y1, x2, y2 in anchors[gt_inds < 0].tolist():
        ax.add_patch(
            Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=IGNORE_COLOUR, lw=0.5, alpha=0.6)
        )
    draw_boxes(ax, gts, lw=2.2)
    setup_axes(ax, width, height, title)
