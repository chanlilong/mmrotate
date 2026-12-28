# Copyright (c) OpenMMLab. All rights reserved.
"""The dense embedding head and its contrastive loss on rotated RoIs.

::

    class towers of every pyramid level (strides 4 / 8 / 16 / 32)
      each: unit length per cell -> resampled to the base stride -> side by side
      -> 1x1 conv -> BN -> ReLU                       = the dense embedding (served by /embed)
    cells at stride s = unit(area_pool(unit(dense)))  = what the similarity API sends
    box -> rotated RoI align (7 x 7) -> GeM -> unit   = the box vector that is indexed
    box vector -> MLP projector -> unit               = what the losses see (training only)

The projection comes before the pooling because qgis_annotations does the pooling itself,
on the grid a service sends. The ReLU keeps the cells non-negative, which GeM needs.
"""

from __future__ import annotations

import math
import random
import zlib
from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F
from mmdet.structures import SampleList
from mmengine.dist import get_rank, get_world_size
from mmengine.model import BaseModule
from mmengine.structures import InstanceData
from torch import Tensor, nn

from mmrotate.registry import MODELS

from .boxes import as_rboxes, jitter_with_iou, sample_background, sample_balanced
from .losses import (
    background_cosine,
    class_averaged_supcon,
    class_cosines,
    effective_rank,
    instance_info_nce,
)
from .memory import CrossBatchMemory
from .roi_pool import RotatedRoIGeM, grid_cells
from .views import BatchViewAugment

SOURCES = ('head_cls', 'head_reg', 'neck')


def tap_levels(detector: nn.Module, feats: Sequence[Tensor], source: str) -> list[Tensor]:
    """Per-level maps of ``source`` from the neck's pyramid.

    A head source is the output of the head's cls / reg conv tower, i.e. the input of its
    predictor: per-level towers (RTMDet's SepBN heads) or one shared tower (RTMDet,
    RetinaNet-style heads). Only the tower runs, not the rest of the head.
    """
    if source not in SOURCES:
        raise ValueError(f'source must be one of {SOURCES}, got {source!r}')
    if source == 'neck':
        return list(feats)
    kind = source.removeprefix('head_')
    head = getattr(detector, 'bbox_head', None)
    towers = getattr(head, f'{kind}_convs', None)
    if not isinstance(towers, nn.ModuleList) or not len(towers):
        raise ValueError(
            f'{type(head).__name__} has no {kind}_convs tower: use source "neck" for this head'
        )
    per_level = all(isinstance(t, nn.ModuleList) for t in towers)
    if per_level and len(towers) != len(feats):
        raise ValueError(f'{len(towers)} {kind} towers for {len(feats)} pyramid levels')
    out = []
    for lvl, x in enumerate(feats):
        for layer in towers[lvl] if per_level else towers:
            x = layer(x)
        out.append(x)
    return out


def rank_counts(*counts: int, device: torch.device) -> list[list[int]]:
    """``counts`` of every process, by rank (one row without a process group)."""
    if get_world_size() == 1:
        return [list(counts)]
    mine = torch.tensor(counts, dtype=torch.long, device=device)
    everyone = [torch.empty_like(mine) for _ in range(get_world_size())]
    dist.all_gather(everyone, mine)
    return torch.stack(everyone).tolist()


@torch.no_grad()
def gather_from_others(z: Tensor, labels: Tensor, counts: Sequence[int]) -> tuple[Tensor, Tensor]:
    """Embeddings ``[M, d]`` and classes ``[M]`` of the other processes, detached.

    ``counts`` are the rows of every process (:func:`rank_counts`). Every process has to
    call this, also one without rows.
    """
    most = max(counts)
    if len(counts) == 1 or most == 0:
        return z.new_zeros(0, z.shape[1]), labels.new_zeros(0)
    padded_z, padded_labels = z.new_zeros(most, z.shape[1]), labels.new_full((most,), -1)
    padded_z[: len(z)], padded_labels[: len(z)] = z, labels
    all_z = [torch.empty_like(padded_z) for _ in counts]
    all_labels = [torch.empty_like(padded_labels) for _ in counts]
    dist.all_gather(all_z, padded_z)
    dist.all_gather(all_labels, padded_labels)
    others = [r for r in range(len(counts)) if r != get_rank()]
    return (
        torch.cat([all_z[r][: counts[r]] for r in others]),
        torch.cat([all_labels[r][: counts[r]] for r in others]),
    )


@MODELS.register_module()
class RoIEmbedHead(BaseModule):
    """Dense embedding of a single-stage detector, trained with SupCon + SSL on its boxes.

    Args:
        in_channels: Channels of each pyramid level of ``source``.
        strides: Stride of each pyramid level.
        source: ``head_cls`` (default), ``head_reg`` or ``neck``.
        levels: Pyramid levels used; None = all.
        out_channels: Width ``D`` of the embedding.
        pool_strides: Grid strides the boxes are pooled at during training, one drawn per
            view. None: the finest level's stride and its next two doublings. These are
            the strides a service can be asked for without leaving what was trained.
        base_stride: Stride of the dense embedding; None = the smallest pool stride.
        serve_stride: Stride a service offers by default; None = ``base_stride``.
        roi: :class:`RotatedRoIGeM` arguments (``roi_size``, ``sampling_ratio``,
            ``pooling``, ``p``, ``learn_p``).
        projector: ``{hidden, out}`` of the MLP in front of the losses.
        sampling: ``max_per_image`` and ``max_per_class`` boxes, ``num_jitter`` loose
            copies of each, their ``jitter_scale`` / ``jitter_shift`` / ``jitter_angle``
            and the ``min_iou`` a copy must keep. ``background`` (default None: off) adds
            boxes that hold no object as negatives: ``ratio`` of them per object read
            (at least ``min_per_image``, at most ``max_per_image``), rotated IoU under
            ``max_iou`` with every object, ``hard_fraction`` of them near misses
            (:func:`sample_background`).
        views: :class:`BatchViewAugment` arguments.
        loss: ``lambda_sup`` (share of SupCon; the rest is the self-supervised term),
            ``temperature``, ``class_averaging``, ``iou_weighted``, ``loss_weight`` and
            ``ignore_classes`` (class indices left out of SupCon: their boxes only take
            part in the self-supervised term, like unlabelled objects).
            ``background_weight`` scales the background negatives in both terms (see
            :mod:`.losses`); it only matters with ``sampling.background``.
            ``gather`` (default False) compares with the boxes of the other GPUs as well:
            they join the memory's embeddings, from the first iteration on and without a
            gradient, and are stored in the memory. For small batches per GPU.
        memory: :class:`CrossBatchMemory` arguments (``size``, ``start_iter``).
        init_cfg: Standard mmengine init config.
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        strides: Sequence[int],
        source: str = 'head_cls',
        levels: Sequence[int] | None = None,
        out_channels: int = 128,
        pool_strides: Sequence[int] | None = None,
        base_stride: int | None = None,
        serve_stride: int | None = None,
        roi: dict | None = None,
        projector: dict | None = None,
        sampling: dict | None = None,
        views: dict | None = None,
        loss: dict | None = None,
        memory: dict | None = None,
        init_cfg: dict | list[dict] | None = None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        if source not in SOURCES:
            raise ValueError(f'source must be one of {SOURCES}, got {source!r}')
        if len(in_channels) != len(strides):
            raise ValueError('in_channels and strides need one entry per pyramid level')
        self.source = source
        self.levels = tuple(range(len(strides))) if levels is None else tuple(levels)
        self.strides = tuple(int(s) for s in strides)
        finest = min(self.strides[lv] for lv in self.levels)
        if pool_strides is None:
            pool_strides = (finest, finest * 2, finest * 4)
        self.pool_strides = tuple(sorted(int(s) for s in pool_strides))
        self.base_stride = int(base_stride or self.pool_strides[0])
        for s in self.pool_strides:
            if s % self.base_stride:
                raise ValueError(
                    f'pool stride {s} is no multiple of base_stride {self.base_stride}'
                )
        self.serve_stride = int(serve_stride or self.base_stride)
        self.out_channels = int(out_channels)

        width = sum(int(in_channels[lv]) for lv in self.levels)
        self.proj = nn.Sequential(
            nn.Conv2d(width, self.out_channels, 1, bias=False),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU(inplace=True),
        )
        self.pool = RotatedRoIGeM(**(roi or {}))
        mlp = {'hidden': 2048, 'out': 128, **(projector or {})}
        self.projector = nn.Sequential(
            nn.Linear(self.out_channels, mlp['hidden']),
            nn.BatchNorm1d(mlp['hidden']),
            nn.ReLU(inplace=True),
            nn.Linear(mlp['hidden'], mlp['out']),
        )
        self.sampling = {
            'max_per_image': 48,
            'max_per_class': 12,
            'num_jitter': 1,
            'jitter_scale': 0.2,
            'jitter_shift': 0.15,
            'jitter_angle': 15.0,
            'min_iou': 0.7,
            'background': None,
            **(sampling or {}),
        }
        bg = self.sampling['background']
        if bg is not None:
            self.sampling['background'] = {
                'ratio': 1.0,
                'min_per_image': 8,
                'max_per_image': 48,
                'max_iou': 0.3,
                'hard_fraction': 0.5,
                'hard_shift': (0.75, 1.5),
                **dict(bg),
            }
        self.view_aug = BatchViewAugment(**(views or {}))
        self.loss_cfg = {
            'lambda_sup': 0.5,
            'temperature': 0.1,
            'class_averaging': True,
            'iou_weighted': True,
            'loss_weight': 1.0,
            'ignore_classes': (),
            'background_weight': 1.0,
            'gather': False,
            **(loss or {}),
        }
        if not 0 <= self.loss_cfg['lambda_sup'] <= 1:
            raise ValueError('lambda_sup must be within [0, 1]')
        if self.loss_cfg['background_weight'] < 0:
            raise ValueError('background_weight must be >= 0')
        self.memory = CrossBatchMemory(**(memory or {}))

    # ------------------------------------------------------------------ dense embedding
    def dense(
        self, detector: nn.Module, feats: Sequence[Tensor], input_hw: tuple[int, int]
    ) -> Tensor:
        """Neck pyramid -> the dense embedding ``[B, D, ceil(H / s), ceil(W / s)]``.

        ``s`` is ``base_stride``. Levels are fused as ``api/features.py::fuse`` fuses
        them: unit length per cell, area pooling for finer levels, bilinear for coarser.
        """
        maps = tap_levels(detector, feats, self.source)
        h, w = input_hw
        size = (-(-h // self.base_stride), -(-w // self.base_stride))
        fused = []
        for lv in self.levels:
            m = F.normalize(maps[lv], dim=1)
            if tuple(m.shape[-2:]) != size:
                if m.shape[-2] >= size[0] and m.shape[-1] >= size[1]:
                    m = F.adaptive_avg_pool2d(m, size)
                else:
                    m = F.interpolate(m, size=size, mode='bilinear', align_corners=False)
            fused.append(m)
        return self.proj(torch.cat(fused, dim=1))

    def describe(self) -> dict:
        """What a service should say about this embedding (``/health`` offers)."""
        return {
            'base_stride': self.base_stride,
            'default_out_stride': self.serve_stride,
            'trained_out_strides': list(self.pool_strides),
            'box_pooling': {
                'type': self.pool.pooling,
                'p': round(float(self.pool.exponent), 3),
                'roi_size': self.pool.roi_size,
                'sampling_ratio': self.pool.sampling_ratio,
            },
        }

    def embed_boxes(self, dense: Tensor, rois: Tensor, stride: int | None = None) -> Tensor:
        """Box vectors ``[K, D]`` of ``rois`` ``(batch index, cx, cy, w, h, angle)``."""
        stride = int(stride or self.serve_stride)
        if stride % self.base_stride:
            raise ValueError(f'stride {stride} is no multiple of base_stride {self.base_stride}')
        return self.pool(grid_cells(dense, stride // self.base_stride), rois, stride)

    @torch.no_grad()
    def embed_ground_truth(
        self,
        detector: nn.Module,
        feats: Sequence[Tensor],
        input_hw: tuple[int, int],
        data_samples: SampleList,
        strides: Sequence[int] | None = None,
        max_per_image: int = 64,
        max_per_class: int = 16,
    ) -> None:
        """Attach the box vectors of the ground-truth boxes to every sample.

        ``sample.gt_embeddings`` gets ``labels`` and one ``vectors_s<stride>`` ``[n, D]`` per
        stride (default: the stride a service offers), for :class:`BoxRetrievalMetric`.
        At most ``max_per_class`` boxes a class and ``max_per_image`` in all are read from
        an image, the same ones at every validation.
        """
        strides = tuple(int(s) for s in (strides or (self.serve_stride,)))
        dense = self.dense(detector, feats, input_hw).float()
        for i, sample in enumerate(data_samples):
            gt = sample.gt_instances if 'gt_instances' in sample else None
            if gt is None or 'bboxes' not in gt or 'labels' not in gt:
                continue  # no annotations loaded (a service request): nothing to attach
            boxes, labels = as_rboxes(gt.bboxes).float(), gt.labels
            ok = (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
            boxes, labels = boxes[ok], labels[ok]
            seed = zlib.crc32(str(sample.metainfo.get('img_path', i)).encode())
            gen = torch.Generator().manual_seed(seed)
            keep = sample_balanced(labels.cpu(), max_per_image, max_per_class, gen).to(boxes.device)
            rois = torch.cat([boxes.new_full((len(keep), 1), float(i)), boxes[keep]], dim=1)
            fields = {f'vectors_s{s}': self.embed_boxes(dense, rois, s) for s in strides}
            sample.gt_embeddings = InstanceData(labels=labels[keep], **fields)

    # ------------------------------------------------------------------ training
    def _pick(self, data_samples: SampleList) -> tuple[list[Tensor], list[Tensor]]:
        """Class-balanced boxes of every image: ``(rboxes [n, 5], labels [n])`` lists."""
        boxes, labels = [], []
        for sample in data_samples:
            gt = sample.gt_instances
            b, lab = as_rboxes(gt.bboxes).float(), gt.labels
            ok = (b[:, 2] > 0) & (b[:, 3] > 0)
            b, lab = b[ok], lab[ok]
            keep = sample_balanced(
                lab, self.sampling['max_per_image'], self.sampling['max_per_class']
            )
            boxes.append(b[keep])
            labels.append(lab[keep])
        return boxes, labels

    def _background(self, data_samples: SampleList, boxes: Sequence[Tensor]) -> Tensor:
        """RoIs ``[K, 6]`` (batch index, rbox) of background boxes of the first view."""
        cfg = self.sampling['background']
        rois = []
        for i, (sample, picked) in enumerate(zip(data_samples, boxes, strict=True)):
            gt = as_rboxes(sample.gt_instances.bboxes).float()
            gt = gt[(gt[:, 2] > 0) & (gt[:, 3] > 0)]
            if not len(picked):
                continue
            num = max(int(cfg['min_per_image']), math.ceil(cfg['ratio'] * len(picked)))
            num = min(num, int(cfg['max_per_image']))
            hw = sample.metainfo.get('img_shape', sample.metainfo.get('pad_shape'))
            b = sample_background(
                gt,
                (int(hw[0]), int(hw[1])),
                num,
                max_iou=cfg['max_iou'],
                hard_fraction=cfg['hard_fraction'],
                hard_shift=tuple(cfg['hard_shift']),
            )
            rois.append(torch.cat([b.new_full((len(b), 1), float(i)), b], dim=1))
        if not rois:
            return boxes[0].new_zeros(0, 6) if len(boxes) else torch.zeros(0, 6)
        return torch.cat(rois)

    def _view(
        self, dense: Tensor, boxes: Sequence[Tensor], present: Sequence[Tensor], stride: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Box vectors of one view.

        Returns ``(vectors [K, D], index of each vector's object [K], weights [K])``; the
        objects are numbered over the batch in the order of ``boxes``.
        """
        s = self.sampling
        rois, obj, weights, offset = [], [], [], 0
        for i, (b, here) in enumerate(zip(boxes, present, strict=True)):
            ids = offset + torch.arange(len(b), device=b.device)
            offset += len(b)
            idx = b.new_full((len(b), 1), float(i))
            rois.append(torch.cat([idx, b], dim=1)[here])
            obj.append(ids[here])
            weights.append(b.new_ones(int(here.sum())))
            for _ in range(int(s['num_jitter'])):
                loose, iou, kept = jitter_with_iou(
                    b,
                    min_iou=s['min_iou'],
                    scale=s['jitter_scale'],
                    shift=s['jitter_shift'],
                    angle_deg=s['jitter_angle'],
                )
                kept = kept & here
                rois.append(torch.cat([idx, loose], dim=1)[kept])
                obj.append(ids[kept])
                weights.append(iou[kept])
        vectors = self.embed_boxes(dense, torch.cat(rois), stride)
        return vectors, torch.cat(obj), torch.cat(weights)

    def loss(
        self,
        detector: nn.Module,
        batch_inputs: Tensor,
        feats: Sequence[Tensor],
        batch_data_samples: SampleList,
    ) -> dict[str, Tensor]:
        """The contrastive losses of a batch, and a few numbers to watch.

        With several processes every one runs the same layers, forward and backward,
        whatever boxes it has: a SyncBN layer that one process skips leaves the others
        waiting for it forever.

        Args:
            detector: The detector this head belongs to (its ``extract_feat`` makes the
                second view's pyramid; its head holds the towers that are tapped).
            batch_inputs: The batch after the data preprocessor: the first view.
            feats: The neck's pyramid of ``batch_inputs``.
            batch_data_samples: Ground truth of the batch.
        """
        cfg = self.loss_cfg
        hw = tuple(batch_inputs.shape[-2:])
        boxes, labels = self._pick(batch_data_samples)
        pre = getattr(detector, 'data_preprocessor', None)
        normalised = bool(getattr(pre, '_enable_normalize', False))
        inputs2, boxes2, inside = self.view_aug(
            batch_inputs,
            boxes,
            pre.mean if normalised else None,
            pre.std if normalised else None,
        )
        dense1 = self.dense(detector, feats, hw)
        dense2 = self.dense(detector, detector.extract_feat(inputs2), hw)
        everywhere = [torch.ones(len(b), dtype=torch.bool, device=b.device) for b in boxes]
        strides = random.choices(self.pool_strides, k=2)

        with torch.autocast(device_type=batch_inputs.device.type, enabled=False):
            e1, obj1, w1 = self._view(dense1.float(), boxes, everywhere, strides[0])
            e2, obj2, w2 = self._view(dense2.float(), boxes2, inside, strides[1])
            e, obj = torch.cat([e1, e2]), torch.cat([obj1, obj2])
            e_bg = e.new_zeros(0, e.shape[1])
            if self.sampling['background'] is not None:
                bg_rois = self._background(batch_data_samples, boxes)
                if len(bg_rois):
                    e_bg = self.embed_boxes(dense1.float(), bg_rois.to(e.device), strides[0])
            weights = torch.cat([w1, w2]) if cfg['iou_weighted'] else None
            cls = torch.cat(labels)[obj]
            for c in cfg['ignore_classes']:
                cls = cls.masked_fill(cls == int(c), -1)
            # Zero, but it keeps both views and the GeM exponent in the graph when no box
            # was read from one of them (every object may leave the second view). Empty
            # slices, as the sum of a half-precision map can overflow and inf * 0 is nan.
            zero = dense1[:0].float().sum() + dense2[:0].float().sum() + self.pool.p * 0
            counts = rank_counts(e.shape[0], e_bg.shape[0], device=e.device)
            # Rows a batch norm of the projector sees: a synced one those of all processes.
            synced = len(counts) > 1 and isinstance(self.projector[1], nn.SyncBatchNorm)
            rows = sum(map(sum, counts)) if synced else min(n for n, _ in counts)
            if rows < 2:  # the same answer on every process
                zero = zero + sum(p.sum() for p in self.projector.parameters()) * 0
                return {'loss_supcon': zero, 'loss_ssl': zero.clone()}
            # One projector pass, so its batch norm sees objects and background together.
            z_all = F.normalize(self.projector(torch.cat([e, e_bg])), dim=1)
            z, z_bg = z_all[: e.shape[0]], z_all[e.shape[0] :]
            mem_z, mem_cls = self.memory.read() if self.training else (None, None)
            new_z, new_cls = z.detach(), cls
            if cfg['gather'] and len(counts) > 1:
                other_z, other_cls = gather_from_others(new_z, cls, [n for n, _ in counts])
                new_z, new_cls = torch.cat([new_z, other_z]), torch.cat([cls, other_cls])
                mem_z = other_z if mem_z is None else torch.cat([other_z, mem_z])
                mem_cls = other_cls if mem_cls is None else torch.cat([other_cls, mem_cls])
            tau, w_bg = cfg['temperature'], float(cfg['background_weight'])
            ssl = instance_info_nce(z, obj, weights, tau, mem_z, z_bg, w_bg)
            sup = class_averaged_supcon(
                z,
                cls,
                weights,
                tau,
                mem_z,
                mem_cls,
                class_averaging=cfg['class_averaging'],
                background=z_bg,
                background_weight=w_bg,
            )
            if self.training:
                self.memory.write(new_z, new_cls)
            lam, scale = cfg['lambda_sup'], cfg['loss_weight']
            same, other = class_cosines(e.detach(), cls)
            extra = {}
            if self.sampling['background'] is not None:
                extra = {
                    'cos_bg': background_cosine(e.detach(), e_bg.detach()),
                    'num_bg': e.new_tensor(float(e_bg.shape[0])),
                }
            return {
                'loss_supcon': sup * lam * scale,
                'loss_ssl': ssl * (1 - lam) * scale + zero,
                'gem_p': self.pool.exponent.detach(),
                'embed_rank': effective_rank(e.detach()),
                'cos_same': same,
                'cos_other': other,
                'num_rois': e.new_tensor(float(e.shape[0])),
                **extra,
            }
