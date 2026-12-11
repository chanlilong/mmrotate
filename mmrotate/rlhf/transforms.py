# Copyright (c) OpenMMLab. All rights reserved.
"""Pack transform for preference (RLHF / DPO) post-training."""

from __future__ import annotations

import numpy as np
import torch
from mmdet.datasets.transforms import PackDetInputs
from mmengine.structures import InstanceData

from mmrotate.registry import TRANSFORMS

from .schema import KIND_DELETED, KIND_IGNORE, PAIR_DELETE, ROLE_FINAL, ROLE_IGNORE, ROLE_REJECTED


@TRANSFORMS.register_module()
class PackPrefDetInputs(PackDetInputs):
    """``PackDetInputs`` that also packs the preference pairs of ``PrefDOTADataset``.

    Run it last, after the boxes are ``rbox`` and every geometric transform has been
    applied (no transform may drop boxes). On top of the stock fields the data sample gets:

    * ``gt_instances``: the approved boxes only (the SFT target);
    * ``ignored_instances``: undecided boxes and deleted AI boxes, with ``kinds``
      (``KIND_IGNORE`` / ``KIND_DELETED``);
    * ``pref_instances``: one row per pair: ``types``, ``chosen_inds`` (row of
      ``gt_instances``, -1 for background), ``chosen_bboxes``, ``rejected_bboxes``
      (``(K, 5)`` rboxes, zeros for a background side), ``chosen_labels``,
      ``rejected_labels``, ``weights``;
    * metainfo ``reviewed_classes``: class ids a human reviewed (``None`` = all).

    A sample without ``pref`` (plain detection data) is packed exactly as upstream does.
    """

    def transform(self, results: dict) -> dict:
        pref = results.get('pref')
        if pref is None:
            return super().transform(results)

        boxes = results['gt_bboxes']
        role = np.asarray(pref['role'], dtype=np.int64)
        assert len(role) == len(boxes), (
            f'{len(boxes)} boxes for {len(role)} preference roles: a transform dropped or '
            'added boxes, which PackPrefDetInputs cannot follow'
        )
        rbox = boxes.tensor.float()
        assert rbox.size(-1) == 5, 'convert boxes to rbox before PackPrefDetInputs'

        pairs = pref['pairs']
        deleted = np.zeros(len(role), dtype=bool)
        for pair in pairs:
            if pair['type'] == PAIR_DELETE:
                deleted[pair['rejected']] = True
        # Rejected boxes of edit / relabel pairs live in the pair table only.
        keep = (role == ROLE_FINAL) | (role == ROLE_IGNORE) | ((role == ROLE_REJECTED) & deleted)
        keep_idx = np.flatnonzero(keep)
        gt_row = np.full(len(role), -1, dtype=np.int64)
        gt_row[role == ROLE_FINAL] = np.arange(int((role == ROLE_FINAL).sum()))

        results = dict(results)
        results['gt_bboxes'] = boxes[torch.from_numpy(keep_idx)]
        results['gt_bboxes_labels'] = results['gt_bboxes_labels'][keep_idx]
        results['gt_ignore_flags'] = role[keep_idx] != ROLE_FINAL
        packed = super().transform(results)
        sample = packed['data_samples']

        ignored_role = role[keep_idx][role[keep_idx] != ROLE_FINAL]
        sample.ignored_instances.kinds = torch.from_numpy(
            np.where(ignored_role == ROLE_IGNORE, KIND_IGNORE, KIND_DELETED)
        )

        def side(key: str) -> torch.Tensor:
            out = rbox.new_zeros((len(pairs), 5))
            for i, pair in enumerate(pairs):
                if pair[key] >= 0:
                    out[i] = rbox[pair[key]]
            return out

        def column(key: str, dtype: torch.dtype) -> torch.Tensor:
            return torch.tensor([pair[key] for pair in pairs], dtype=dtype)

        table = InstanceData()
        table.types = column('type', torch.long)
        table.chosen_inds = torch.tensor(
            [gt_row[p['chosen']] if p['chosen'] >= 0 else -1 for p in pairs], dtype=torch.long
        )
        table.chosen_bboxes = side('chosen')
        table.rejected_bboxes = side('rejected')
        table.chosen_labels = column('chosen_label', torch.long)
        table.rejected_labels = column('rejected_label', torch.long)
        table.weights = column('weight', torch.float32)
        sample.pref_instances = table
        reviewed = pref.get('reviewed_classes')
        sample.set_metainfo(dict(reviewed_classes=None if reviewed is None else tuple(reviewed)))
        return packed
