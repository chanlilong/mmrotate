# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for the RLHF arm configs (configs/soda_dinov3_rlhf) and the smoke launcher."""

import argparse
import importlib.util
import os.path as osp
from pathlib import Path
from types import ModuleType

import pytest

from mmrotate.registry import MODELS
from mmrotate.testing.frozen_configs import real_config, real_config_dir
from mmrotate.utils import register_all_modules

SUB = 'soda_dinov3_rlhf'
# arm -> (pref.objective, needs a reference model)
ARMS = {
    'b1_sft': ('none', False),
    'b2_hardneg': ('none', False),
    'b3_hardneg_rnwd': ('none', False),
    'b3_hardneg_distill': ('none', True),
    'b4_rank': ('rank', False),
    'p0_decoupled_rnwd': ('decoupled', True),
    'p1_dpo': ('decoupled', True),
    'p2_ipo': ('ipo', True),
    'p3_kto': ('kto', True),
    'p4_set_dpo': ('set_dpo', True),
    'r1_rwr': ('rwr', False),
}


def _smoke_tool() -> ModuleType:
    path = osp.join(osp.dirname(__file__), '..', '..', 'tools', 'rlhf', 'smoke_train.py')
    spec = importlib.util.spec_from_file_location('smoke_train', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_arm_has_a_config() -> None:
    names = sorted(p.stem for p in real_config_dir(SUB).glob('*.yaml'))
    assert names == sorted(['b0_reference', *ARMS])


def test_b0_is_the_plain_sft_config() -> None:
    b0 = real_config(f'{SUB}/b0_reference.yaml')
    sft = real_config('soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml')
    assert b0.model == sft.model and b0.train_dataloader == sft.train_dataloader
    assert b0.optim_wrapper == sft.optim_wrapper and b0.train_cfg == sft.train_cfg


@pytest.mark.parametrize('arm', list(ARMS))
def test_arm_config(arm: str) -> None:
    register_all_modules()
    cfg = real_config(f'{SUB}/{arm}.yaml')
    sft = real_config('soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml')
    objective, needs_ref = ARMS[arm]
    assert cfg.model.type == 'PrefRTMDet' and cfg.model.freeze_bn is True
    assert cfg.model.ref_ckpt == cfg.load_from
    head = cfg.model.bbox_head
    assert head.type == 'PrefRotatedRTMDetSepBNHead' and head.pref.objective == objective
    ours, theirs = dict(head), dict(sft.model.bbox_head)
    ours.pop('pref'), ours.pop('type'), theirs.pop('type')
    assert ours == theirs
    for key in ('backbone', 'neck', 'train_cfg', 'test_cfg', 'data_preprocessor'):
        assert cfg.model[key] == sft.model[key], key

    # Bug 11 fix: EMAHook must not update BN buffers while freeze_bn=True
    ema_hooks = [h for h in cfg.custom_hooks if h.type == 'EMAHook']
    assert len(ema_hooks) == 1 and ema_hooks[0].update_buffers is False

    # half original data, half feedback data, in every batch
    loader = cfg.train_dataloader
    assert loader.sampler.type == 'mmdet.MultiSourceSampler'
    assert loader.sampler.batch_size == loader.batch_size and loader.sampler.source_ratio == [1, 1]
    plain, pref = loader.dataset.datasets
    assert plain.type == 'DOTADataset' and pref.type == 'PrefDOTADataset'
    assert pref.ann_file.endswith('.parquet')
    assert pref.class_map == {'vehicle': ['small-vehicle', 'large-vehicle']}
    assert plain.metainfo == pref.metainfo
    assert tuple(plain.metainfo.classes) == tuple(sft.train_dataloader.dataset.metainfo.classes)
    assert plain.pipeline == sft.train_dataloader.dataset.pipeline
    assert pref.pipeline[-1].type == 'PackPrefDetInputs'
    assert any(t.type == 'LoadUnviewedMask' for t in pref.pipeline)
    pref_non_mask = [t.type for t in pref.pipeline[:-1] if t.type != 'LoadUnviewedMask']
    assert pref_non_mask == [t.type for t in plain.pipeline[:-1]]
    assert cfg.val_dataloader.dataset.type == 'HoldoutDOTADataset'

    # a short fp32 fine-tune at a tenth of the SFT learning rate
    assert cfg.train_cfg.type == 'IterBasedTrainLoop' and 'max_epochs' not in cfg.train_cfg
    assert cfg.optim_wrapper.type == 'OptimWrapper' and 'dtype' not in cfg.optim_wrapper
    assert cfg.optim_wrapper.optimizer.lr == pytest.approx(sft.optim_wrapper.optimizer.lr / 10)
    assert all(not s.by_epoch for s in cfg.param_scheduler)
    assert cfg.param_scheduler[-1].end == cfg.train_cfg.max_iters
    assert cfg.default_hooks.checkpoint.by_epoch is False and cfg.log_processor.by_epoch is False

    cfg.model.backbone.checkpoint = None
    cfg.model.ref_ckpt = None
    model = MODELS.build(cfg.model)
    assert model.bbox_head.needs_reference is needs_ref
    if arm in ('b2_hardneg', 'b3_hardneg_rnwd', 'b3_hardneg_distill'):
        assert model.bbox_head.pref['hard_negative_weight'] > 1
    else:
        assert model.bbox_head.pref['hard_negative_weight'] == 1
    if arm == 'b3_hardneg_rnwd':
        assert model.bbox_head.pref['rnwd_sft_weight'] == pytest.approx(0.5)
    if arm == 'p0_decoupled_rnwd':
        assert model.bbox_head.pref['edit_loss_type'] == 'ipo'
        assert model.bbox_head.pref['unpaired_loss_type'] == 'kto'
        assert model.bbox_head.pref['ipo_margin'] == pytest.approx(0.5)
        assert model.bbox_head.pref['loc']['type'] == 'rnwd'
    if arm == 'p1_dpo':
        assert model.bbox_head.pref['edit_loss_type'] == 'dpo'
        assert model.bbox_head.pref['unpaired_loss_type'] == 'dpo'
    if arm == 'p2_ipo':
        assert model.bbox_head.pref['ipo_margin'] == pytest.approx(0.5)
    if arm == 'p3_kto':
        assert model.bbox_head.pref['kto']['z0'] == 'exact_kl'


@pytest.mark.parametrize('arm', ['b0_reference', 'p0_decoupled_rnwd', 'p1_dpo'])
def test_smoke_overrides(arm: str, tmp_path: Path) -> None:
    pa = pytest.importorskip('pyarrow')
    pq = pytest.importorskip('pyarrow.parquet')
    pref = tmp_path / 'telemetry.parquet'
    pq.write_table(pa.Table.from_pylist([dict(image_path='/tiles/00012__800__0___0.jpg')]), pref)
    args = argparse.Namespace(
        config=f'configs/{SUB}/{arm}.yaml',
        data_root=str(tmp_path),
        split='val',
        pref=str(pref),
        load_from='sft.pth' if arm != 'b0_reference' else None,
        iters=4,
        batch_size=2,
        work_dir=None,
    )
    cfg = _smoke_tool().localise(real_config(f'{SUB}/{arm}.yaml'), args)
    assert cfg.model.backbone.checkpoint is None
    assert cfg.train_cfg.max_iters == 4 and cfg.val_dataloader is None
    assert cfg.optim_wrapper.type == 'OptimWrapper' and 'dtype' not in cfg.optim_wrapper
    assert cfg.train_dataloader.batch_size == 2
    assert cfg.work_dir == osp.join('work_dirs', 'rlhf_smoke', arm)
    if arm == 'b0_reference':
        assert cfg.train_dataloader.dataset.data_root == str(tmp_path)
        assert cfg.model.type == 'mmdet.RTMDet'
        return
    plain, feedback = cfg.train_dataloader.dataset.datasets
    assert plain.type == 'HoldoutDOTADataset' and plain.exclude_img_prefixes == ['00012__']
    assert plain.ann_file == 'val/annfiles/' and feedback.ann_file == str(pref)
    assert cfg.load_from == cfg.model.ref_ckpt == 'sft.pth'
    assert cfg.train_dataloader.sampler.batch_size == 2
