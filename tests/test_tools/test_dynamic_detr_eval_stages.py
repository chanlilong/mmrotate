# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for tools/dynamic_detr/eval_stages.py (predictions after every decoder stage)."""

import importlib.util
import os.path as osp
from types import ModuleType

import torch
from mmdet.structures import DetDataSample
from mmengine.config import ConfigDict

from mmrotate.models.dense_heads.rio_detr import RotatedRiODETRHead
from mmrotate.utils import register_all_modules

_PATH = osp.join(osp.dirname(__file__), '..', '..', 'tools', 'dynamic_detr', 'eval_stages.py')
STRIDES = (4, 8, 16, 32)
META = dict(img_shape=(256, 256), scale_factor=(1.0, 1.0))


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location('dynamic_detr_eval_stages', _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _head(num_layers: int) -> RotatedRiODETRHead:
    register_all_modules()
    decoder = dict(type='RiODynamicDecoder', num_layers=num_layers, feedforward_channels=64)
    test_cfg = ConfigDict(score_thr=0.0, nms=None, max_per_img=20, min_bbox_size=0)
    head = RotatedRiODETRHead(3, 40, 16, 32, STRIDES, decoder=decoder, test_cfg=test_cfg)
    return head.eval()


@torch.no_grad()
def test_one_result_per_stage_and_the_last_is_the_models_own() -> None:
    torch.manual_seed(0)
    head = _head(num_layers=3)
    x = tuple(torch.rand(2, 16, 256 // s, 256 // s) for s in STRIDES)
    stages = _load().predict_stages(head, x, [META] * 2)
    assert len(stages) == 4  # the proposals and three stages
    expected = head.predict(x, [DetDataSample(metainfo=META)] * 2, rescale=True)
    for ours, theirs in zip(stages[-1], expected, strict=True):
        assert torch.allclose(ours.scores, theirs.scores)
        assert torch.equal(ours.labels, theirs.labels)
        assert torch.allclose(ours.bboxes.tensor, theirs.bboxes.tensor)
    assert not torch.allclose(stages[1][0].scores, stages[-1][0].scores)
