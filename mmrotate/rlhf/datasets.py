# Copyright (c) OpenMMLab. All rights reserved.
"""Datasets for preference (RLHF / DPO) post-training."""

from __future__ import annotations

import os.path as osp
from collections.abc import Mapping, Sequence

from mmrotate.datasets import DOTADataset
from mmrotate.registry import DATASETS

from .telemetry import build_pref_instances, convert_telemetry


@DATASETS.register_module()
class PrefDOTADataset(DOTADataset):
    """Annotator feedback as preference pairs, loaded directly from ``.parquet`` in memory.

    ``ann_file`` is the raw annotation-tool ``ai_sets.parquet`` export (no intermediate
    JSON file is needed). Rows are folded in memory by :func:`convert_telemetry` and
    :func:`build_pref_instances`, which custom remote-sensing dataloaders can also call
    directly on a ``.parquet`` path or ``pandas.DataFrame``.

    Every box of an image (approved, rejected, undecided) becomes one entry of
    ``instances`` so geometric transforms move the two sides of a pair together;
    ``data_info['pref']`` says what each entry is and how they pair up, and
    ``PackPrefDetInputs`` splits them again after the transforms::

        pref = dict(
            role=[...],                 # per instance: ROLE_FINAL / REJECTED / IGNORE
            pairs=[dict(type, chosen, rejected, chosen_label, rejected_label,
                        weight, zoom_edit)],
            reviewed_classes=[...],     # class ids a human reviewed on this image
            unviewed_mask_path=...,     # optional path to uint8 binary mask (1=unviewed)
            viewport_coverage=[...],    # optional list of {poly, max_zoom, dwell_s}
            unviewed_polygons=[...])    # optional list of {poly} (explicit unviewed areas)

    ``chosen`` and ``rejected`` index ``instances`` (-1 for the background side). Use
    ``PrefRandomRotate`` instead of stock ``RandomRotate`` when rotation augmentation is
    enabled so out-of-bounds box filtering keeps ``pref`` synchronized.

    Args:
        type_weights: Multiplier per pair type name (``edit`` / ``delete`` / ``add`` /
            ``relabel``); 0 drops the type.
        class_map: Mapping from telemetry class or prompt name to dataset classes,
            e.g. ``{'vehicle': ['small-vehicle', 'large-vehicle']}``.
        jitter_iou: Minimum IoU for a matched AI box to count as an accept rather than
            an edit pair.
        conflict: ``'ignore'`` drops a deletion overlapping an unresolved AI box;
            ``'delete'`` keeps it.
        conflict_iou: IoU threshold for unresolved-box conflict detection.
        dedupe_iou: IoU threshold for merging duplicate false positives across jobs.
        fn_per_job: Keep per-job ``fn`` flags as additions even if another job proposed
            the box.
        include_unshown: Include AI rows with ``shown == False``.
    """

    def __init__(
        self,
        type_weights: Mapping[str, float] | None = None,
        class_map: Mapping[str, Sequence[str]] | None = None,
        jitter_iou: float = 0.95,
        jitter_screen_px: float | None = 2.0,
        conflict: str = 'ignore',
        conflict_iou: float = 0.5,
        dedupe_iou: float = 0.5,
        fn_per_job: bool = False,
        include_unshown: bool = False,
        use_reliability_weight: bool = True,
        reliability_floor: float = 0.1,
        reliability_prior_n: float = 20.0,
        finished_only: bool = True,
        services: Sequence[str] | None = None,
        exclude_image_annotators: Sequence[int] | None = None,
        **kwargs: object,
    ) -> None:
        self.type_weights = dict(type_weights or {})
        self.class_map = {k: list(v) for k, v in (class_map or {}).items()}
        self.jitter_iou = jitter_iou
        self.jitter_screen_px = jitter_screen_px
        self.conflict = conflict
        self.conflict_iou = conflict_iou
        self.dedupe_iou = dedupe_iou
        self.fn_per_job = fn_per_job
        self.include_unshown = include_unshown
        self.use_reliability_weight = use_reliability_weight
        self.reliability_floor = reliability_floor
        self.reliability_prior_n = reliability_prior_n
        self.finished_only = finished_only
        self.services = None if services is None else tuple(services)
        self.exclude_image_annotators = (
            None if exclude_image_annotators is None else tuple(exclude_image_annotators)
        )
        self.telemetry_stats: dict[str, int] = {}
        super().__init__(**kwargs)

    def load_data_list(self) -> list[dict]:
        if not str(self.ann_file).lower().endswith('.parquet'):
            raise ValueError(
                f'PrefDOTADataset only loads .parquet telemetry files, got {self.ann_file!r}'
            )
        converted = convert_telemetry(
            self.ann_file,
            classes=self.metainfo['classes'],
            class_map=self.class_map,
            jitter_iou=self.jitter_iou,
            jitter_screen_px=self.jitter_screen_px,
            conflict=self.conflict,
            conflict_iou=self.conflict_iou,
            dedupe_iou=self.dedupe_iou,
            fn_per_job=self.fn_per_job,
            include_unshown=self.include_unshown,
            use_reliability_weight=self.use_reliability_weight,
            reliability_floor=self.reliability_floor,
            reliability_prior_n=self.reliability_prior_n,
            finished_only=self.finished_only,
            services=self.services,
            exclude_image_annotators=self.exclude_image_annotators,
        )
        self.telemetry_stats = converted['metainfo']['stats']
        cls_map = {c: i for i, c in enumerate(self.metainfo['classes'])}
        ann_dir = osp.dirname(self.ann_file)
        data_list = []
        for rec in converted['data_list']:
            instances, pref = build_pref_instances(
                rec,
                cls_map=cls_map,
                type_weights=self.type_weights,
                ann_dir=ann_dir,
            )
            file_name = rec['file_name']
            data_list.append(
                dict(
                    img_id=osp.splitext(file_name)[0],
                    file_name=file_name,
                    img_path=osp.join(self.data_prefix['img_path'], file_name),
                    instances=instances,
                    pref=pref,
                )
            )
        return data_list


@DATASETS.register_module()
class HoldoutDOTADataset(DOTADataset):
    """``DOTADataset`` without the images whose name starts with a given prefix.

    Keeps the scenes the feedback was collected on out of a validation (or SFT) split,
    e.g. ``exclude_img_prefixes=['00012__']``.
    """

    def __init__(self, exclude_img_prefixes: Sequence[str] = (), **kwargs: object) -> None:
        self.exclude_img_prefixes = tuple(exclude_img_prefixes)
        super().__init__(**kwargs)

    def load_data_list(self) -> list[dict]:
        data_list = super().load_data_list()
        if not self.exclude_img_prefixes:
            return data_list
        return [d for d in data_list if not d['file_name'].startswith(self.exclude_img_prefixes)]
