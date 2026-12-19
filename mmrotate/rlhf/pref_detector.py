# Copyright (c) OpenMMLab. All rights reserved.
"""RTMDet with a frozen reference copy, for preference (RLHF / DPO) post-training."""

from __future__ import annotations

import copy

import torch
from mmdet.models.detectors import RTMDet
from mmdet.models.utils import unpack_gt_instances
from mmdet.structures import SampleList
from mmengine.logging import MessageHub, print_log
from mmengine.runner.checkpoint import _load_checkpoint
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm

from mmrotate.registry import MODELS


class _Reference(nn.Module):
    """The frozen pre-fine-tune model: neck and head, plus a backbone unless shared."""

    def __init__(self, backbone: nn.Module | None, neck: nn.Module, bbox_head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.bbox_head = bbox_head

    def forward(self, batch_inputs: Tensor, backbone_feats: tuple[Tensor, ...]) -> tuple:
        feats = backbone_feats if self.backbone is None else self.backbone(batch_inputs)
        return self.bbox_head(self.neck(feats))


@MODELS.register_module()
class PrefRTMDet(RTMDet):
    """RTMDet whose training loss can compare the model with a frozen reference.

    Use it with ``PrefRotatedRTMDetSepBNHead``. The reference is the model before the
    preference fine-tune (the DPO ``pi_ref``): it sees the same augmented batch, is never
    updated, and is kept out of the module tree, so it is in neither the optimizer, the
    EMA nor the checkpoint. A checkpoint of this detector therefore loads into the plain
    ``mmdet.RTMDet`` config and the other way round. Inference is unchanged.

    The reference is only built if the head needs one, at the first training step. A
    backbone with no trainable parameter is shared instead of copied.

    Args:
        ref_ckpt: Checkpoint of the reference, normally the same file as ``load_from``.
            ``None`` snapshots the student at the first training step, which is only
            right for a run that starts at iteration 0 (it is refused on resume).
        freeze_bn: Keep all ``_BatchNorm`` layers (backbone, neck, SepBN head) in eval
            mode while training. Short fine-tunes on telemetry should not re-estimate
            running statistics, and it makes the student equal the reference at step 0.
            Pair with ``EMAHook(update_buffers=False)`` so EMA buffers stay anchored too.
    """

    def __init__(
        self, *args: object, ref_ckpt: str | None = None, freeze_bn: bool = True, **kwargs: object
    ) -> None:
        super().__init__(*args, **kwargs)
        self.ref_ckpt = ref_ckpt
        self.freeze_bn = freeze_bn
        # In a list: not a registered submodule.
        self._reference: list[_Reference] = []

    def train(self, mode: bool = True) -> PrefRTMDet:
        super().train(mode)
        if mode and self.freeze_bn:
            for module in self.modules():
                if isinstance(module, _BatchNorm):
                    module.eval()
        return self

    def _build_reference(self) -> _Reference:
        share_backbone = not any(p.requires_grad for p in self.backbone.parameters())
        reference = _Reference(
            None if share_backbone else copy.deepcopy(self.backbone),
            copy.deepcopy(self.neck),
            copy.deepcopy(self.bbox_head),
        )
        if self.ref_ckpt is not None:
            checkpoint = _load_checkpoint(self.ref_ckpt, map_location='cpu')
            state = checkpoint.get('state_dict', checkpoint)
            for name, module in reference.named_children():
                prefix = f'{name}.'
                module.load_state_dict(
                    {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
                )
            print_log(f'PrefRTMDet: reference loaded from {self.ref_ckpt}', logger='current')
        else:
            cur_iter = MessageHub.get_current_instance().runtime_info.get('iter', 0)
            if cur_iter > 0:
                raise RuntimeError(
                    f'PrefRTMDet has no ref_ckpt and training is at iteration {cur_iter}: a '
                    'snapshot taken now would be the already tuned model. Set model.ref_ckpt '
                    'to the checkpoint the fine-tune started from.'
                )
            print_log(
                'PrefRTMDet: no ref_ckpt, the reference is a snapshot of the current weights',
                logger='current',
            )
        reference.eval().requires_grad_(False)
        return reference

    def loss(self, batch_inputs: Tensor, batch_data_samples: SampleList) -> dict:
        backbone_feats = self.backbone(batch_inputs)
        outs = self.bbox_head(self.neck(backbone_feats))
        ref_outs = None
        if getattr(self.bbox_head, 'needs_reference', False):
            if not self._reference:
                self._reference.append(self._build_reference())
            ref = self._reference[0]
            if next(ref.parameters()).device != batch_inputs.device:
                ref.to(batch_inputs.device)
            with torch.no_grad():
                ref_outs = ref(batch_inputs, backbone_feats)
        gt_instances, gt_instances_ignore, img_metas = unpack_gt_instances(batch_data_samples)
        prefs = [
            sample.pref_instances if 'pref_instances' in sample else None
            for sample in batch_data_samples
        ]
        unviewed_masks = [
            sample.unviewed_mask.data[0] if 'unviewed_mask' in sample else None
            for sample in batch_data_samples
        ]
        return self.bbox_head.loss_by_feat(
            *outs,
            gt_instances,
            img_metas,
            gt_instances_ignore,
            ref_outs=ref_outs,
            batch_pref_instances=prefs,
            unviewed_masks=unviewed_masks,
        )
