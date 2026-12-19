# Copyright (c) OpenMMLab. All rights reserved.
"""Transforms for preference (RLHF / DPO) post-training."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmdet.datasets.transforms import PackDetInputs
from mmengine.structures import InstanceData, PixelData

from mmrotate.datasets.transforms import RandomRotate, Rotate
from mmrotate.registry import TRANSFORMS

from .schema import KIND_DELETED, KIND_IGNORE, PAIR_DELETE, ROLE_FINAL, ROLE_IGNORE, ROLE_REJECTED


def _poly_to_pts(poly: list[list[float]] | list[float]) -> np.ndarray:
    arr = np.asarray(poly, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 2)
    return np.round(arr).astype(np.int32)


@TRANSFORMS.register_module()
class LoadUnviewedMask(BaseTransform):
    """Load or rasterize a binary spatial ``unviewed_mask`` (1 = unviewed, 0 = viewed).

    Places the uint8 mask into ``results['gt_seg_map']`` (and flags
    ``results['_unviewed_seg_map'] = True``) so stock ``Resize``, ``RandomFlip``, and
    ``PrefRandomRotate`` / ``Rotate`` transform it via nearest-neighbor interpolation
    identically to the image. ``PackPrefDetInputs`` later moves it onto
    ``data_sample.unviewed_mask``.

    Sources (checked in order inside ``results['pref']``):
    1. ``unviewed_mask_path``: path to a grayscale mask image (pixels > 0 are unviewed).
    2. ``unviewed_polygons``: list of ``{'poly': ...}`` regions explicitly unviewed.
    3. ``viewport_coverage``: list of ``{'poly': ..., 'max_zoom': ..., 'dwell_s': ...}``
       viewed viewport polygons; the complement of polygons meeting ``min_dwell_s`` and
       ``min_zoom`` is marked unviewed (1).

    An item without ``dwell_s`` passes the dwell floor (its dwell is unknown, not
    short). An item without ``max_zoom`` passes only while ``min_zoom`` is 0: the
    annotation tool's ``source='cell'`` items cover a finished cell whole and carry no
    zoom, so ``min_zoom > 0`` keeps only the area actually held on screen at that zoom
    and leaves an untraced cell unviewed.

    Args:
        min_dwell_s: Minimum dwell time (seconds) for a viewport polygon to count as
            viewed.
        min_zoom: Minimum display zoom (screen-px / image-px) for a viewport polygon to
            count as viewed; ``0`` trusts every polygon whatever its zoom.
    """

    def __init__(self, min_dwell_s: float = 0.5, min_zoom: float = 0.0) -> None:
        self.min_dwell_s = min_dwell_s
        self.min_zoom = min_zoom

    def transform(self, results: dict) -> dict:
        pref = results.get('pref')
        if pref is None:
            return results
        h, w = results['img_shape'][:2]
        mask: np.ndarray | None = None

        mask_path = pref.get('unviewed_mask_path')
        unviewed_polys = pref.get('unviewed_polygons')
        viewport = pref.get('viewport_coverage')

        if mask_path:
            raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise FileNotFoundError(f'failed to load unviewed_mask from {mask_path}')
            if raw.shape[:2] != (h, w):
                raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = (raw > 0).astype(np.uint8)
        elif unviewed_polys:
            mask = np.zeros((h, w), dtype=np.uint8)
            for item in unviewed_polys:
                poly = item['poly'] if isinstance(item, dict) else item
                cv2.fillPoly(mask, [_poly_to_pts(poly)], 1)
        elif viewport is not None:
            mask = np.ones((h, w), dtype=np.uint8)
            for item in viewport:
                dwell_raw = item.get('dwell_s')
                zoom_raw = item.get('max_zoom')
                dwell = self.min_dwell_s if dwell_raw is None else float(dwell_raw)
                if zoom_raw is None:
                    zoom_ok = self.min_zoom <= 0
                else:
                    zoom_ok = float(zoom_raw) >= self.min_zoom
                if dwell >= self.min_dwell_s and zoom_ok:
                    cv2.fillPoly(mask, [_poly_to_pts(item['poly'])], 0)

        if mask is not None:
            results = dict(results)
            results['gt_seg_map'] = mask
            results['_unviewed_seg_map'] = True
        return results


@TRANSFORMS.register_module()
class PrefRotate(Rotate):
    """``Rotate`` that keeps ``results['pref']`` synchronized when boxes leave the image.

    Stock ``Rotate._filter_invalid`` slices ``gt_bboxes`` without updating custom pair
    indices, desynchronizing ``pref['role']`` and ``pref['pairs']``. This subclass remaps
    surviving box indices and cleanly drops any pair whose chosen or rejected box rotated
    out of bounds. Default ``seg_ignore_label=1`` marks rotated-in empty border pixels as
    unviewed when an ``unviewed_mask`` rides in ``gt_seg_map``.
    """

    def __init__(self, *args: object, seg_ignore_label: int = 1, **kwargs: object) -> None:
        super().__init__(*args, seg_ignore_label=seg_ignore_label, **kwargs)

    def _filter_invalid(self, results: dict) -> None:
        pref = results.get('pref')
        if pref is None or 'gt_bboxes' not in results or len(results['gt_bboxes']) == 0:
            super()._filter_invalid(results)
            return

        height, width = results['img_shape'][:2]
        valid = results['gt_bboxes'].is_inside([height, width]).numpy()
        super()._filter_invalid(results)

        old_to_new = np.full(len(valid), -1, dtype=np.int64)
        old_to_new[valid] = np.arange(int(valid.sum()), dtype=np.int64)

        new_pref = dict(pref)
        new_pref['role'] = [r for r, keep in zip(pref['role'], valid, strict=True) if keep]
        new_pairs: list[dict] = []
        for pair in pref['pairs']:
            chosen = int(pair['chosen'])
            rejected = int(pair['rejected'])
            new_chosen = int(old_to_new[chosen]) if chosen >= 0 else -1
            new_rejected = int(old_to_new[rejected]) if rejected >= 0 else -1
            if (chosen >= 0 and new_chosen < 0) or (rejected >= 0 and new_rejected < 0):
                continue
            updated = dict(pair)
            updated['chosen'] = new_chosen
            updated['rejected'] = new_rejected
            new_pairs.append(updated)
        new_pref['pairs'] = new_pairs
        results['pref'] = new_pref


@TRANSFORMS.register_module()
class PrefRandomRotate(RandomRotate):
    """``RandomRotate`` using ``PrefRotate`` so preference pairs stay synchronized."""

    def __init__(
        self,
        *args: object,
        rotate_type: str = 'PrefRotate',
        **kwargs: object,
    ) -> None:
        super().__init__(*args, rotate_type=rotate_type, **kwargs)


@TRANSFORMS.register_module()
class PackPrefDetInputs(PackDetInputs):
    """``PackDetInputs`` that also packs preference pairs and optional ``unviewed_mask``.

    Run it last, after the boxes are ``rbox`` and every geometric transform has been
    applied. On top of the stock fields the data sample gets:

    * ``gt_instances``: the approved boxes only (the SFT target);
    * ``ignored_instances``: undecided boxes and deleted AI boxes, with ``kinds``
      (``KIND_IGNORE`` / ``KIND_DELETED``);
    * ``pref_instances``: one row per pair: ``types``, ``chosen_inds`` (row of
      ``gt_instances``, -1 for background), ``chosen_bboxes``, ``rejected_bboxes``
      (``(K, 5)`` rboxes, zeros for a background side), ``chosen_labels``,
      ``rejected_labels``, ``weights``, ``zoom_edit`` (0 when unlogged);
    * ``unviewed_mask`` (optional ``PixelData`` of shape ``(1, H, W)``, uint8): binary
      spatial mask of unviewed viewport regions (1 = unviewed);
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
            'added boxes without synchronizing pref (use PrefRandomRotate for rotation)'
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
        unviewed_mask = results.pop('unviewed_mask', None)
        if results.pop('_unviewed_seg_map', False) and 'gt_seg_map' in results:
            unviewed_mask = results.pop('gt_seg_map')

        results['gt_bboxes'] = boxes[torch.from_numpy(keep_idx)]
        results['gt_bboxes_labels'] = results['gt_bboxes_labels'][keep_idx]
        results['gt_ignore_flags'] = role[keep_idx] != ROLE_FINAL
        packed = super().transform(results)
        sample = packed['data_samples']

        ignored_role = role[keep_idx][role[keep_idx] != ROLE_FINAL]
        sample.ignored_instances.kinds = torch.from_numpy(
            np.where(ignored_role == ROLE_IGNORE, KIND_IGNORE, KIND_DELETED)
        )

        if unviewed_mask is not None:
            mask_np = (np.asarray(unviewed_mask) > 0).astype(np.uint8)
            if mask_np.ndim == 2:
                mask_np = mask_np[None, :, :]
            sample.unviewed_mask = PixelData(data=torch.from_numpy(mask_np))

        def side(key: str) -> torch.Tensor:
            out = rbox.new_zeros((len(pairs), 5))
            for i, pair in enumerate(pairs):
                if pair[key] >= 0:
                    out[i] = rbox[pair[key]]
            return out

        def column(key: str, dtype: torch.dtype, default: float = 0.0) -> torch.Tensor:
            return torch.tensor([pair.get(key, default) for pair in pairs], dtype=dtype)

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
        table.zoom_edit = column('zoom_edit', torch.float32, default=0.0)
        sample.pref_instances = table
        reviewed = pref.get('reviewed_classes')
        sample.set_metainfo(dict(reviewed_classes=None if reviewed is None else tuple(reviewed)))
        return packed
