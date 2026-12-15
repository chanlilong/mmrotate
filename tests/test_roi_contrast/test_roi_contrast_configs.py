# Copyright (c) OpenMMLab. All rights reserved.
"""The configs of configs/soda_dinov3_roi_contrast and the config wrapper."""

import argparse
import importlib.util
import os.path as osp
from types import ModuleType

import pytest
from mmengine.config import Config

from mmrotate.registry import MODELS
from mmrotate.roi_contrast import wrap_pretrain_config
from mmrotate.testing.frozen_configs import (
    frozen_config,
    frozen_config_path,
    real_config,
    real_config_dir,
)
from mmrotate.utils import register_all_modules

SUB = 'soda_dinov3_roi_contrast'
STEM = 'convnext-t-dinov3_rtmdet-p2-6e-soda'
BASELINE = f'soda_dinov3/{STEM}.yaml'
PRETRAINED = f'work_dirs/{SUB}/{STEM}_pretrain/epoch_6.pth'
DETECTOR_PARTS = ('backbone', 'neck', 'bbox_head', 'train_cfg', 'test_cfg', 'data_preprocessor')


def _train_tool() -> ModuleType:
    path = osp.join(osp.dirname(__file__), '..', '..', 'tools', 'roi_contrast', 'train.py')
    spec = importlib.util.spec_from_file_location('roi_contrast_train', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_run_has_a_config() -> None:
    names = sorted(p.stem for p in real_config_dir(SUB).glob('*.yaml'))
    assert names == sorted(
        [
            'convnext-t-dinov3_rtmdet-p2-12e-soda',
            f'{STEM}_baseline-frozen',
            f'{STEM}_finetune',
            f'{STEM}_finetune-frozen',
            f'{STEM}_finetune-lowlr',
            f'{STEM}_joint',
            f'{STEM}_joint-frozen',
            f'{STEM}_joint-frozen-bg',
            f'{STEM}_lpft',
            f'{STEM}_pretrain',
            f'{STEM}_pretrain-bg',
            f'{STEM}_pretrain-holdout',
        ]
    )


@pytest.mark.parametrize('name', ['pretrain', 'pretrain-holdout', 'joint'])
def test_contrastive_configs_wrap_the_baseline(name: str) -> None:
    cfg = real_config(f'{SUB}/{STEM}_{name}.yaml')
    base = real_config(BASELINE)
    assert cfg.model.type == 'RoIContrastDetector'
    assert 'mmrotate.roi_contrast' in cfg.custom_imports.imports
    # The detector inside is the baseline's, part for part, and so are data and schedule.
    for part in DETECTOR_PARTS:
        assert cfg.model[part] == base.model[part], part
    assert cfg.train_dataloader == base.train_dataloader
    assert cfg.train_cfg == base.train_cfg and cfg.param_scheduler == base.param_scheduler
    assert cfg.optim_wrapper.optimizer == base.optim_wrapper.optimizer
    custom = cfg.optim_wrapper.paramwise_cfg.custom_keys
    assert custom['embed_head.pool.p'] == dict(decay_mult=0.0)
    head = cfg.model.embed_head
    assert head.source == 'head_cls' and list(head.pool_strides) == [4, 8, 16]
    assert head.roi == dict(roi_size=7, sampling_ratio=2, pooling='gem', p=3.0, learn_p=True)
    assert head.loss.lambda_sup == 0.5 and head.loss.temperature == 0.1
    assert head.loss.class_averaging is True
    metric = dict(type='BoxRetrievalMetric')
    if name == 'joint':
        assert cfg.model.det_loss_weight == 1.0 and cfg.load_from == PRETRAINED
        # Both the detector and the embedding are validated.
        assert list(cfg.val_evaluator) == [dict(base.val_evaluator), metric]
        assert 'save_best' not in cfg.default_hooks.checkpoint
    else:
        assert cfg.model.det_loss_weight == 0.0 and cfg.get('load_from') is None
        # No detection loss: the validation loop scores the embedding and keeps its best.
        assert cfg.val_evaluator == metric and cfg.test_evaluator == metric
        assert cfg.default_hooks.checkpoint.save_best == 'retrieval/top1'
        assert cfg.default_hooks.checkpoint.rule == 'greater'
    assert cfg.val_cfg == base.val_cfg and cfg.val_dataloader == base.val_dataloader
    assert cfg.train_cfg.val_interval == base.train_cfg.val_interval == 1
    # The validation pipeline loads the boxes the metric embeds.
    steps = [str(step['type']) for step in cfg.val_dataloader.dataset.pipeline]
    assert 'mmdet.LoadAnnotations' in steps
    held_out = [1, 3, 8] if name == 'pretrain-holdout' else []
    assert list(head.loss.ignore_classes) == held_out
    classes = base.train_dataloader.dataset.metainfo.classes
    assert [classes[c] for c in [1, 3, 8]] == ['helicopter', 'large-vehicle', 'windmill']


def test_finetune_is_the_baseline_from_the_pretrained_checkpoint() -> None:
    cfg, base = real_config(f'{SUB}/{STEM}_finetune.yaml'), real_config(BASELINE)
    assert cfg.load_from == PRETRAINED and base.get('load_from') is None
    for key in ('model', 'train_dataloader', 'optim_wrapper', 'train_cfg', 'param_scheduler'):
        assert cfg[key] == base[key], key
    assert cfg.custom_hooks == base.custom_hooks and cfg.randomness == base.randomness


def test_control_only_trains_longer() -> None:
    cfg, base = (
        real_config(f'{SUB}/convnext-t-dinov3_rtmdet-p2-12e-soda.yaml'),
        real_config(BASELINE),
    )
    assert cfg.train_cfg.max_epochs == 12 and base.train_cfg.max_epochs == 6
    assert cfg.model == base.model and cfg.optim_wrapper == base.optim_wrapper
    assert cfg.train_dataloader == base.train_dataloader and cfg.get('load_from') is None
    warmup, cosine = cfg.param_scheduler
    assert warmup == base.param_scheduler[0]
    assert (cosine.end, cosine.T_max) == (12, 11) and cosine.eta_min == base.param_scheduler[
        1
    ].eta_min


@pytest.mark.parametrize(
    'rel',
    [
        BASELINE,
        'rotated_rtmdet/rotated_rtmdet_tiny-3x-dota.py',
        'soda_dinov3/vits-dinov3-vitdet_rtmdet-p2-6e-soda.yaml',
        'soda_dinov3/vits-dinov3-comer_rtmdet-p2-6e-soda.yaml',
    ],
)
def test_wrapper_takes_any_single_stage_config(rel: str) -> None:
    register_all_modules()
    cfg = frozen_config(rel)
    detector = {k: cfg.model[k] for k in ('backbone', 'neck', 'bbox_head')}
    full = 'val_cfg' in cfg
    out = wrap_pretrain_config(cfg, embed_head=dict(out_channels=64))
    assert out is cfg and cfg.model.type == 'RoIContrastDetector'
    assert cfg.model.det_loss_weight == 0.0 and cfg.model.embed_head.out_channels == 64
    assert {k: cfg.model[k] for k in detector} == detector
    assert cfg.custom_imports.imports[-1] == 'mmrotate.roi_contrast'
    assert cfg.find_unused_parameters is True
    if full:  # a validation loop: it scores the embedding, and the best is kept
        assert cfg.val_evaluator == dict(type='BoxRetrievalMetric')
        assert cfg.val_cfg is not None and cfg.val_dataloader is not None
        assert cfg.default_hooks.checkpoint.save_best == 'retrieval/top1'
    assert cfg.optim_wrapper.paramwise_cfg.custom_keys['embed_head.pool.p'].decay_mult == 0.0
    if 'checkpoint' in cfg.model.backbone:
        cfg.model.backbone.checkpoint = None
    cfg.model.backbone.pop('init_cfg', None)
    model = MODELS.build(cfg.model)
    assert model.embed_head.out_channels == 64
    assert model.embed_head.base_stride == min(model.embed_head.strides)
    # A joint wrap keeps the detection metric and adds the embedding's.
    again = wrap_pretrain_config(frozen_config(rel), det_loss_weight=1.0)
    assert again.model.det_loss_weight == 1.0
    if full:
        kinds = [e['type'] for e in again.val_evaluator]
        assert len(kinds) == 2 and kinds[-1] == 'BoxRetrievalMetric'
        assert 'save_best' not in again.default_hooks.checkpoint
        twice = wrap_pretrain_config(again, det_loss_weight=1.0)
        assert [e['type'] for e in twice.val_evaluator] == kinds  # not added a second time


def test_wrapper_refuses_what_it_cannot_wrap() -> None:
    cfg = frozen_config(BASELINE)
    del cfg.model['neck']
    with pytest.raises(ValueError, match='model.neck'):
        wrap_pretrain_config(cfg)


def test_train_tool_builds_the_wrapped_config() -> None:
    tool = _train_tool()
    assert tool.nested({'loss.lambda_sup': 0.9, 'out_channels': 64, 'loss.temperature': 0.2}) == {
        'loss': {'lambda_sup': 0.9, 'temperature': 0.2},
        'out_channels': 64,
    }
    args = argparse.Namespace(
        config=frozen_config_path('rotated_rtmdet/rotated_rtmdet_tiny-3x-dota.py'),
        work_dir=None,
        det_loss_weight=0.0,
        embed_options={'loss.lambda_sup': 0.9, 'memory.size': 0},
        load_from='some.pth',
        resume=False,
        cfg_options={'train_cfg.max_epochs': 2},
    )
    cfg = tool.build_config(args)
    assert isinstance(cfg, Config) and cfg.model.type == 'RoIContrastDetector'
    assert cfg.model.embed_head.loss.lambda_sup == 0.9 and cfg.model.embed_head.memory.size == 0
    assert cfg.train_cfg.max_epochs == 2 and cfg.load_from == 'some.pth'
    assert cfg.work_dir == osp.join('work_dirs', 'rotated_rtmdet_tiny-3x-dota_roi-contrast')
