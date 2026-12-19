# Copyright (c) OpenMMLab. All rights reserved.
"""Datasets for preference (RLHF / DPO) post-training."""

from __future__ import annotations

import json
import os.path as osp
from collections.abc import Sequence

from mmrotate.datasets import DOTADataset
from mmrotate.registry import DATASETS

from .schema import PAIR_TYPES, ROLE_FINAL, ROLE_IGNORE, ROLE_REJECTED


@DATASETS.register_module()
class PrefDOTADataset(DOTADataset):
    """Annotator feedback as preference pairs, on DOTA-format image patches.

    ``ann_file`` is the JSON ``tools/rlhf/parquet_to_pref.py`` writes. Every box of an
    image (approved, rejected, undecided) becomes one entry of ``instances`` so geometric
    transforms move the two sides of a pair together; ``data_info['pref']`` says what
    each entry is and how they pair up, and ``PackPrefDetInputs`` splits them again after
    the transforms::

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
    """

    def __init__(self, type_weights: dict[str, float] | None = None, **kwargs: object) -> None:
        self.type_weights = dict(type_weights or {})
        super().__init__(**kwargs)

    def load_data_list(self) -> list[dict]:
        with open(self.ann_file) as f:
            records = json.load(f)['data_list']
        cls_map = {c: i for i, c in enumerate(self.metainfo['classes'])}
        ann_dir = osp.dirname(self.ann_file)
        data_list = []
        for rec in records:
            instances: list[dict] = []
            role: list[int] = []
            final_index: dict[str, int] = {}
            for inst in rec['final_instances']:
                final_index[str(inst['id'])] = len(instances)
                instances.append(
                    dict(bbox=inst['poly'], bbox_label=cls_map[inst['label']], ignore_flag=0)
                )
                role.append(ROLE_FINAL)
            for inst in rec.get('ignore_instances', []):
                instances.append(dict(bbox=inst['poly'], bbox_label=0, ignore_flag=1))
                role.append(ROLE_IGNORE)

            pairs: list[dict] = []
            rejected_index: dict[tuple[float, ...], int] = {}
            for pair in rec.get('pairs', []):
                weight = float(pair.get('weight', 1.0)) * self.type_weights.get(pair['type'], 1.0)
                if weight <= 0:
                    continue
                chosen, rejected = -1, -1
                chosen_label, rejected_label = -1, -1
                if pair.get('chosen') is not None:
                    chosen = final_index[str(pair['chosen'])]
                    chosen_label = cls_map[pair['chosen_label']]
                if pair.get('rejected') is not None:
                    rej = pair['rejected']
                    rejected_label = cls_map[rej['label']]
                    # One instance per distinct rejected box (a deletion is one pair per class).
                    key = tuple(rej['poly'])
                    if key not in rejected_index:
                        rejected_index[key] = len(instances)
                        instances.append(
                            dict(bbox=rej['poly'], bbox_label=rejected_label, ignore_flag=1)
                        )
                        role.append(ROLE_REJECTED)
                    rejected = rejected_index[key]
                zoom_raw = pair.get('zoom_edit')
                zoom_edit = 0.0 if zoom_raw is None else float(zoom_raw)
                pairs.append(
                    dict(
                        type=PAIR_TYPES[pair['type']],
                        chosen=chosen,
                        rejected=rejected,
                        chosen_label=chosen_label,
                        rejected_label=rejected_label,
                        weight=weight,
                        zoom_edit=zoom_edit,
                    )
                )

            reviewed = rec.get('reviewed_classes')
            file_name = rec['file_name']
            mask_rel = rec.get('unviewed_mask')
            mask_path = None
            if mask_rel:
                mask_path = mask_rel if osp.isabs(mask_rel) else osp.join(ann_dir, mask_rel)
            data_list.append(
                dict(
                    img_id=osp.splitext(file_name)[0],
                    file_name=file_name,
                    img_path=osp.join(self.data_prefix['img_path'], file_name),
                    instances=instances,
                    pref=dict(
                        role=role,
                        pairs=pairs,
                        reviewed_classes=(
                            None if reviewed is None else [cls_map[c] for c in reviewed]
                        ),
                        unviewed_mask_path=mask_path,
                        viewport_coverage=rec.get('viewport_coverage'),
                        unviewed_polygons=rec.get('unviewed_polygons'),
                    ),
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
