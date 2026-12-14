# Copyright (c) OpenMMLab. All rights reserved.
"""FreezeModulesHook, the checkpoint stripper and the box linear probe (round 2 runs)."""

import importlib.util
import os.path as osp
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from mmdet.structures import DetDataSample
from mmengine.config import ConfigDict
from mmengine.runner.checkpoint import load_checkpoint
from mmengine.structures import InstanceData

from mmrotate.registry import HOOKS, MODELS
from mmrotate.roi_contrast import FreezeModulesHook, count_parameters, resolve_modules
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import frozen_config
from mmrotate.utils import register_all_modules

TINY = 'rotated_rtmdet/rotated_rtmdet_tiny-3x-dota.py'
FROZEN = ('neck', 'bbox_head.cls_convs')
H, W = 128, 160


def _tool(name: str) -> ModuleType:
    path = osp.join(osp.dirname(__file__), '..', '..', 'tools', 'roi_contrast', f'{name}.py')
    spec = importlib.util.spec_from_file_location(f'roi_contrast_{name}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cfg() -> ConfigDict:
    register_all_modules()
    cfg = frozen_config(TINY).model
    cfg.backbone.pop('init_cfg', None)
    cfg.bbox_head.loss_bbox = dict(type='GDLoss', loss_type='gwd', loss_weight=5.0)  # CPU
    return cfg


def _model() -> torch.nn.Module:
    model = MODELS.build(_cfg())
    model.init_weights()
    return model.train()


def _samples(batch: int = 2, per_image: int = 8) -> list[DetDataSample]:
    g = torch.Generator().manual_seed(0)
    out = []
    for _ in range(batch):
        sample = DetDataSample(
            metainfo=dict(img_shape=(H, W), pad_shape=(H, W), scale_factor=(1, 1))
        )
        boxes = torch.cat(
            [
                torch.rand(per_image, 1, generator=g) * (W - 40) + 20,
                torch.rand(per_image, 1, generator=g) * (H - 40) + 20,
                torch.rand(per_image, 2, generator=g) * 16 + 6,
                torch.rand(per_image, 1, generator=g) * 3 - 1.5,
            ],
            dim=1,
        )
        labels = torch.randint(0, 4, (per_image,), generator=g)
        sample.gt_instances = InstanceData(bboxes=RotatedBoxes(boxes), labels=labels)
        out.append(sample)
    return out


def _step(model: torch.nn.Module, optim: torch.optim.Optimizer) -> None:
    losses = model.loss(torch.randn(2, 3, H, W), _samples())
    total = sum(v.sum() if isinstance(v, torch.Tensor) else sum(x.sum() for x in v)
                for k, v in losses.items() if 'loss' in k)  # fmt: skip
    optim.zero_grad()
    total.backward()
    optim.step()


def _state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(a[k], b[k]) for k in a)


def test_frozen_modules_do_not_move_and_the_rest_trains() -> None:
    model = _model()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.05)
    hook = HOOKS.build(dict(type='FreezeModulesHook', modules=list(FROZEN)))
    runner = SimpleNamespace(model=model, epoch=0)
    hook.before_train(runner)
    model.train()  # what the loop does at the start of each epoch
    hook.before_train_iter(runner, 0)
    neck, towers = resolve_modules(model, FROZEN)
    assert not neck.training and not towers.training
    assert model.backbone.training and model.bbox_head.rtm_cls.training
    trainable, frozen = count_parameters(model)
    assert frozen == sum(p.numel() for m in (neck, towers) for p in m.parameters())
    assert trainable > 0
    before = {name: _state(m) for name, m in model.named_children()}
    before['neck'], before['towers'] = _state(neck), _state(towers)
    before['rtm_cls'] = _state(model.bbox_head.rtm_cls)
    before['reg_convs'] = _state(model.bbox_head.reg_convs)
    _step(model, optim)
    # Weights and batch-norm running statistics of the frozen part are as loaded.
    assert _same(before['neck'], _state(neck))
    assert _same(before['towers'], _state(towers))
    assert not _same(before['rtm_cls'], _state(model.bbox_head.rtm_cls))
    assert not _same(before['reg_convs'], _state(model.bbox_head.reg_convs))


def test_unfreezes_at_its_epoch_and_trains_from_then_on() -> None:
    model = _model()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-2)
    hook = FreezeModulesHook(list(FROZEN), unfreeze_epoch=1)
    runner = SimpleNamespace(model=model, epoch=0)
    hook.before_train(runner)
    hook.before_train_epoch(runner)
    assert hook.frozen and not any(p.requires_grad for p in model.neck.parameters())
    runner.epoch = 1
    hook.before_train_epoch(runner)
    model.train()
    hook.before_train_iter(runner, 0)
    assert not hook.frozen and model.neck.training
    assert all(p.requires_grad for p in model.neck.parameters())
    before = _state(model.neck)
    _step(model, optim)
    assert not _same(before, _state(model.neck))


def test_a_resumed_run_past_the_switch_starts_unfrozen() -> None:
    model = _model()
    hook = FreezeModulesHook(list(FROZEN), unfreeze_epoch=3)
    hook.before_train(SimpleNamespace(model=model, epoch=4))
    assert not hook.frozen and all(p.requires_grad for p in model.parameters())


def test_bad_arguments_are_refused() -> None:
    with pytest.raises(ValueError, match='at least one'):
        FreezeModulesHook([])
    with pytest.raises(ValueError, match='unfreeze_epoch'):
        FreezeModulesHook(['neck'], unfreeze_epoch=-1)
    hook = FreezeModulesHook(['neck', 'bbox_head.no_such_tower'])
    with pytest.raises(ValueError, match='no_such_tower'):
        hook.before_train(SimpleNamespace(model=_model(), epoch=0))


def test_stripped_checkpoint_restarts_the_head_on_a_kept_encoder(tmp_path: Path) -> None:
    tool = _tool('strip_checkpoint')
    trained = _model()
    with torch.no_grad():  # stands for training: every weight moves away from its init
        for p in trained.parameters():
            p.add_(0.5)
    src, dst = tmp_path / 'full.pth', tmp_path / 'encoder.pth'
    torch.save({'state_dict': trained.state_dict(), 'optimizer': {}, 'meta': {}}, src)
    keep = ['backbone.', 'neck.', 'bbox_head.cls_convs.']
    out = tool.strip_checkpoint(src, dst, keep)
    assert set(out) == {'state_dict', 'meta'}
    assert all(k.startswith(tuple(keep)) for k in out['state_dict'])
    fresh = _model()
    init_cls = _state(fresh.bbox_head.rtm_cls)
    load_checkpoint(fresh, str(dst), map_location='cpu', strict=False)
    assert _same(_state(trained.neck), _state(fresh.neck))
    assert _same(_state(trained.bbox_head.cls_convs), _state(fresh.bbox_head.cls_convs))
    assert _same(init_cls, _state(fresh.bbox_head.rtm_cls))
    with pytest.raises(SystemExit):
        tool.strip_checkpoint(src, tmp_path / 'none.pth', ['nothing.'])


def test_linear_probe_separates_separable_vectors() -> None:
    pytest.importorskip('api.features')
    probe = _tool('linear_probe')
    g = torch.Generator().manual_seed(0)
    num_classes, dim = 4, 16
    centres = torch.randn(num_classes, dim, generator=g) * 3

    def draw(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.arange(n) % num_classes
        return centres[y] + torch.randn(n, dim, generator=g) * 0.3, y

    x_train, y_train = draw(400)
    x_test, y_test = draw(200)
    groups = torch.arange(400) // 4
    out = probe.probe(x_train, y_train, groups, x_test, y_test, num_classes, novel=[3])
    assert out['top1'] > 0.99 and out['bal_top1'] > 0.99
    assert out['novel_top1'] > 0.99 and out['seen_top1'] > 0.99
    assert out['weight_decay'] in probe.WEIGHT_DECAYS
    # Shuffled labels: nothing to learn, chance level.
    noise = probe.probe(
        x_train, y_train[torch.randperm(400, generator=g)], groups, x_test, y_test, num_classes
    )
    assert noise['bal_top1'] < 0.5
    acc = probe.accuracies(torch.tensor([0, 1, 1, 1]), torch.tensor([0, 0, 1, 1]), 3)
    assert acc['top1'] == 0.75 and acc['bal_top1'] == 0.75 and 'class2' not in acc


def test_run_configs_freeze_the_encoder() -> None:
    from mmrotate.testing.frozen_configs import real_config

    sub, stem = 'soda_dinov3_roi_contrast', 'convnext-t-dinov3_rtmdet-p2-6e-soda'
    finetune = real_config(f'{sub}/{stem}_finetune.yaml')
    for name, unfreeze in (('finetune-frozen', None), ('joint-frozen', None), ('lpft', 3),
                           ('baseline-frozen', None)):  # fmt: skip
        cfg = real_config(f'{sub}/{stem}_{name}.yaml')
        ema, freeze = cfg.custom_hooks
        assert ema == finetune.custom_hooks[0], name
        assert freeze.type == 'FreezeModulesHook' and list(freeze.modules) == list(FROZEN)
        assert freeze.get('unfreeze_epoch') == unfreeze, name
        assert 'mmrotate.roi_contrast' in cfg.custom_imports.imports
    joint = real_config(f'{sub}/{stem}_joint-frozen.yaml')
    assert joint.model.type == 'RoIContrastDetector' and joint.model.det_loss_weight == 1.0
    bz = real_config(f'{sub}/{stem}_baseline-frozen.yaml')
    assert bz.load_from.endswith('baseline_encoder.pth') and bz.model == finetune.model
    lowlr = real_config(f'{sub}/{stem}_finetune-lowlr.yaml')
    keys = lowlr.optim_wrapper.paramwise_cfg.custom_keys
    assert keys == {'neck': {'lr_mult': 0.1}, 'bbox_head.cls_convs': {'lr_mult': 0.1}}
    assert lowlr.load_from == finetune.load_from and lowlr.custom_hooks == finetune.custom_hooks
