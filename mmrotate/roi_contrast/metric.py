# Copyright (c) OpenMMLab. All rights reserved.
"""Validation metric of the box embedding: is a box's class the nearest class prototype?

During validation a :class:`RoIContrastDetector` attaches the box vectors of the ground-truth
boxes to every data sample (``gt_embeddings``). This metric gathers them over the split and
scores them as the qgis_annotations class picker would use them: a class's prototype is the
unit mean of its example vectors, and a new box is given the classes whose prototypes are
nearest. ``top1`` / ``top3`` are the shares of boxes whose own class is the nearest
prototype, or among the three nearest. Prototypes come from other images than the box
(folds by image).

It runs in the validation loop like any detection metric, so the curve is in the log and
``CheckpointHook`` can keep the best checkpoint::

    val_evaluator: {type: BoxRetrievalMetric}
    default_hooks: {checkpoint: {save_best: retrieval/top1, rule: greater}}
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger

from mmrotate.registry import METRICS

from .retrieval import macro_mean, prototype_rows, retrieval_rows

FIELD = 'gt_embeddings'


@METRICS.register_module()
class BoxRetrievalMetric(BaseMetric):
    """Class-prototype top-1 / top-3 of ground-truth box vectors.

    Reported, under the prefix ``retrieval``:

    * ``top1``, ``top3``: macro mean over classes (every class counts the same, however
      rare), at ``stride``;
    * ``micro_top1``, ``micro_top3``: the same over boxes (what an annotator meets);
    * ``knn1``, ``map_r`` (with ``neighbours``): nearest neighbour and MAP@R over the boxes
      of other images, macro;
    * ``top1_s<stride>``, ``top3_s<stride>``: for every other stride the detector embeds
      at (its ``val_strides``);
    * ``top1_<class>`` (with ``classwise``);
    * ``boxes``: how many boxes were scored.

    Args:
        stride: Grid stride ``top1`` / ``top3`` (and the other unsuffixed values) are of.
            None: the finest one the detector embeds at.
        folds: Image folds; a box is scored against prototypes of the other folds.
        min_examples: Boxes a class needs in the other folds to have a prototype. Boxes of
            a class without one are left out.
        neighbours: Also report ``knn1`` and ``map_r`` (an N x N comparison).
        max_boxes: At most this many boxes are scored (a fixed random subset beyond it).
        classwise: Also report ``top1`` of every class.
        collect_device, prefix: As in :class:`mmengine.evaluator.BaseMetric`.
    """

    default_prefix = 'retrieval'

    def __init__(
        self,
        stride: int | None = None,
        folds: int = 5,
        min_examples: int = 3,
        neighbours: bool = True,
        max_boxes: int = 20000,
        classwise: bool = False,
        collect_device: str = 'cpu',
        prefix: str | None = None,
    ) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.stride = stride
        self.folds = int(folds)
        self.min_examples = int(min_examples)
        self.neighbours = neighbours
        self.max_boxes = int(max_boxes)
        self.classwise = classwise

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        """Keep the box vectors of a batch (every image is one result, boxes or not)."""
        for sample in data_samples:
            emb = sample.get(FIELD)
            if emb is None:
                raise RuntimeError(
                    f'a data sample has no {FIELD}: BoxRetrievalMetric needs a '
                    'RoIContrastDetector (embed_gt=True) and a pipeline that loads the '
                    'annotations (LoadAnnotations) in validation'
                )
            vectors = {
                k.removeprefix('vectors_'): v.detach().float().cpu()
                for k, v in emb.items()
                if k.startswith('vectors_s')
            }
            self.results.append({'labels': emb['labels'].detach().cpu(), 'vectors': vectors})

    def compute_metrics(self, results: list) -> dict[str, float]:
        logger = MMLogger.get_current_instance()
        labels = torch.cat([r['labels'] for r in results])
        images = torch.cat(
            [torch.full((len(r['labels']),), i, dtype=torch.long) for i, r in enumerate(results)]
        )
        # 's4', 's8', ...: the stride asked for (else the finest) first.
        strides = sorted(results[0]['vectors'], key=lambda k: int(k[1:])) if results else []
        if self.stride is not None:
            if f's{self.stride}' not in strides:
                raise ValueError(
                    f'BoxRetrievalMetric(stride={self.stride}): the detector embedded at '
                    f'{strides}; add the stride to model.val_strides'
                )
            strides.remove(f's{self.stride}')
            strides.insert(0, f's{self.stride}')
        if len(labels) < 2 or not strides:
            logger.warning('BoxRetrievalMetric: no ground-truth boxes were embedded')
            return {'top1': 0.0, 'top3': 0.0, 'boxes': float(len(labels))}
        keep = torch.arange(len(labels))
        if len(labels) > self.max_boxes:
            gen = torch.Generator().manual_seed(0)
            keep = torch.randperm(len(labels), generator=gen)[: self.max_boxes].sort().values
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        labels, images = labels[keep].to(device), images[keep].to(device)
        classes = labels.unique()
        out: dict[str, float] = {}
        for n, stride in enumerate(strides):
            vectors = torch.cat([r['vectors'][stride] for r in results])[keep].to(device)
            rows = prototype_rows(vectors, labels, images, None, self.folds, self.min_examples)
            suffix = '' if n == 0 else f'_{stride}'
            out[f'top1{suffix}'] = macro_mean(rows['proto1'], labels, classes)
            out[f'top3{suffix}'] = macro_mean(rows['proto3'], labels, classes)
            if n > 0:
                continue
            for k, name in (('proto1', 'micro_top1'), ('proto3', 'micro_top3')):
                scored = rows[k][~torch.isnan(rows[k])]
                out[name] = float(scored.mean()) if len(scored) else float('nan')
            if self.neighbours:
                near = retrieval_rows(vectors, labels, images)
                out['knn1'] = macro_mean(near['knn1'], labels, classes)
                out['map_r'] = macro_mean(near['map_r'], labels, classes)
            if self.classwise:
                names = (self.dataset_meta or {}).get('classes')
                for c in classes.tolist():
                    name = names[c] if names and c < len(names) else str(c)
                    out[f'top1_{name}'] = macro_mean(rows['proto1'], labels, torch.tensor([c]))
        out['boxes'] = float(len(labels))
        # A class that never had a prototype gives NaN: keep the log and save_best sane.
        out = {k: (0.0 if v != v else round(v, 4)) for k, v in out.items()}
        logger.info(
            f'box retrieval over {int(out["boxes"])} boxes of {len(results)} images: '
            + ', '.join(f'{k} {v:.3f}' for k, v in out.items() if k != 'boxes')
        )
        return out
