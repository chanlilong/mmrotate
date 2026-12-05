# Copyright (c) OpenMMLab. All rights reserved.
"""The AI-TOD v2 assigner-study configs build, and the new assigner trains."""

import time

import pytest
import torch
from mmengine.logging import MessageHub

from mmrotate.registry import MODELS, TASK_UTILS
from mmrotate.testing import demo_mm_inputs
from mmrotate.testing.frozen_configs import frozen_detector_cfg, real_config
from mmrotate.utils import register_all_modules

register_all_modules()

P = 'aitod_nwd/convnext-t-dinov3_rtmdet-p2'
# config -> (assigner path in model.train_cfg, assigner type)
CONFIGS = {
    f'{P}-12e-aitod.yaml': ('assigner', 'ChunkedDynamicSoftLabelAssigner'),
    f'{P}-nwd-dsl-rka-12e-aitod.yaml': ('assigner', 'RankingDynamicSoftLabelAssigner'),
    f'{P}-nwd-rka-k9-12e-aitod.yaml': ('assigner', 'RankingAssigner'),
    f'{P}-nwd-rka-k3-12e-aitod.yaml': ('assigner', 'RankingAssigner'),
    f'{P}-iou-rka-k3-12e-aitod.yaml': ('assigner', 'RankingAssigner'),
    f'{P}-nwd-cost-dsl-12e-aitod.yaml': ('assigner', 'NWDCostDynamicSoftLabelAssigner'),
    f'{P}-nwd-rka-k3-noign-12e-aitod.yaml': ('assigner', 'RankingAssigner'),
    'aitod_nwd/rotated-faster-rcnn-le90_r50_fpn_1x_aitod.yaml': (
        'rpn.assigner',
        'mmdet.MaxIoUAssigner',
    ),
    'aitod_nwd/rotated-faster-rcnn-le90_r50_fpn_nwd-rka-1x_aitod.yaml': (
        'rpn.assigner',
        'RankingAssigner',
    ),
}


@pytest.mark.parametrize('cfg_file', list(CONFIGS))
def test_config_builds_assigner(cfg_file: str) -> None:
    cfg = real_config(cfg_file)
    key, assigner_type = CONFIGS[cfg_file]
    assigner_cfg = cfg.model.train_cfg
    for part in key.split('.'):
        assigner_cfg = assigner_cfg[part]
    assert assigner_cfg.type == assigner_type
    assert '_delete_' not in assigner_cfg
    TASK_UTILS.build(assigner_cfg)
    assert cfg.test_evaluator.scale_names == ['vt', 't', 's', 'm']
    assert cfg.train_dataloader.dataset.type == 'AITODv2Dataset'


def test_rtmdet_rka_arms_differ_only_in_metric() -> None:
    nwd = real_config(f'{P}-nwd-rka-k3-12e-aitod.yaml').model.train_cfg.assigner
    iou = real_config(f'{P}-iou-rka-k3-12e-aitod.yaml').model.train_cfg.assigner
    assert {k: v for k, v in nwd.items() if k != 'iou_calculator'} == {
        k: v for k, v in iou.items() if k != 'iou_calculator'
    }


def test_noign_arm_makes_every_non_positive_negative() -> None:
    cfg = real_config(f'{P}-nwd-rka-k3-noign-12e-aitod.yaml').model.train_cfg.assigner
    base = real_config(f'{P}-nwd-rka-k3-12e-aitod.yaml').model.train_cfg.assigner
    assert {k: v for k, v in cfg.items() if k != 'neg_thr'} == {
        k: v for k, v in base.items() if k != 'neg_thr'
    }
    assigner = TASK_UTILS.build(cfg)
    overlaps = torch.tensor([[0.9, 0.8, 0.5, 0.0], [0.1, 0.2, 0.95, 0.4]])
    assigner.topk = 1
    result = assigner.assign_wrt_ranking(overlaps, torch.tensor([0, 1]))
    assert result.gt_inds.tolist() == [1, 0, 2, 0]


def test_nwd_cost_dsl_loss_cpu() -> None:
    hub = MessageHub.get_instance(f'test_aitod-{time.time()}')
    hub.update_info('iter', 0)
    hub.update_info('epoch', 0)
    model = frozen_detector_cfg('nwd_rka/rotated-rtmdet-tiny_nwd-rka-proxy.py')
    model.train_cfg.assigner = real_config(
        f'{P}-nwd-cost-dsl-12e-aitod.yaml'
    ).model.train_cfg.assigner
    # mmcv's RotatedIoULoss is CUDA-only; GWD runs on CPU.
    model.bbox_head.loss_bbox = dict(type='GDLoss', loss_type='gwd', loss_weight=5.0)
    detector = MODELS.build(model)
    detector.init_weights()
    packed = demo_mm_inputs(2, [[3, 128, 128], [3, 128, 128]], use_box_type=True)
    data = detector.data_preprocessor(packed, True)
    losses = detector.forward(**data, mode='loss')
    for name, value in losses.items():
        values = value if isinstance(value, list) else [value]
        assert all(torch.isfinite(v).all() for v in values), name
    assert sum(losses['loss_bbox']) > 0
