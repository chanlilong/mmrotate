# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for PrefRTMDet and PrefRotatedRTMDetSepBNHead on the SODA-A ConvNeXt-T model.

Runs on CPU with a GWD box loss (mmcv's RotatedIoULoss is CUDA-only) and on CUDA with
the config's own loss. The backbone is randomly initialised.
"""

import math
from pathlib import Path

import pytest
import torch
from mmdet.structures import DetDataSample
from mmengine.config import ConfigDict
from mmengine.logging import MessageHub
from mmengine.structures import InstanceData
from torch.nn.modules.batchnorm import _BatchNorm

from mmrotate.registry import MODELS
from mmrotate.rlhf.schema import (
    KIND_DELETED,
    KIND_IGNORE,
    PAIR_ADD,
    PAIR_DELETE,
    PAIR_EDIT,
    PAIR_RELABEL,
)
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import frozen_config
from mmrotate.utils import register_all_modules

CONFIG = 'soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml'
CPU_BOX_LOSS = dict(type='GDLoss', loss_type='gwd', loss_weight=5.0)
DEVICES = [
    'cpu',
    pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA')),
]
H, W = 128, 160
FINALS = [[40.0, 40, 16, 8, 0.3], [100.0, 80, 24, 12, -0.5], [60.0, 110, 10, 6, 0.0]]
DELETED = [130.0, 30, 14, 7, 0.4]


def _cfg(
    device: str = 'cpu', objective: str = 'none', plain: bool = False, **pref: object
) -> ConfigDict:
    register_all_modules()
    cfg = frozen_config(CONFIG).model
    cfg.backbone.checkpoint = None  # random init, no weights needed
    if device == 'cpu':
        cfg.bbox_head.loss_bbox = CPU_BOX_LOSS
    if not plain:
        cfg.type = 'PrefRTMDet'
        cfg.bbox_head.type = 'PrefRotatedRTMDetSepBNHead'
        cfg.bbox_head.pref = dict(objective=objective, **pref)
    return cfg


def _model(device: str = 'cpu', objective: str = 'none', **kwargs: object) -> torch.nn.Module:
    detector = {k: kwargs.pop(k) for k in ('ref_ckpt', 'freeze_bn') if k in kwargs}
    cfg = _cfg(device, objective, **kwargs)
    cfg.update(detector)
    model = MODELS.build(cfg)
    model.init_weights()
    return model.to(device).train()


def _sample(feedback: bool = True) -> DetDataSample:
    sample = DetDataSample(metainfo=dict(img_shape=(H, W), pad_shape=(H, W), scale_factor=(1, 1)))
    finals = torch.tensor(FINALS)
    sample.gt_instances = InstanceData(bboxes=RotatedBoxes(finals), labels=torch.tensor([2, 2, 3]))
    if not feedback:
        sample.ignored_instances = InstanceData(
            bboxes=RotatedBoxes(torch.zeros((0, 5))), labels=torch.zeros(0).long()
        )
        return sample
    sample.ignored_instances = InstanceData(
        bboxes=RotatedBoxes(torch.tensor([[20.0, 100, 12, 8, 0.0], DELETED])),
        labels=torch.tensor([0, 2]),
        kinds=torch.tensor([KIND_IGNORE, KIND_DELETED]),
    )
    sample.pref_instances = InstanceData(
        types=torch.tensor([PAIR_EDIT, PAIR_DELETE, PAIR_ADD, PAIR_RELABEL]),
        chosen_inds=torch.tensor([0, -1, 1, 2]),
        chosen_bboxes=torch.stack([finals[0], torch.zeros(5), finals[1], finals[2]]),
        rejected_bboxes=torch.tensor([[44.0, 42, 14, 9, 0.1], DELETED, [0.0] * 5, FINALS[2]]),
        chosen_labels=torch.tensor([2, -1, 2, 3]),
        rejected_labels=torch.tensor([2, 2, -1, 2]),
        weights=torch.ones(4),
    )
    sample.set_metainfo(dict(reviewed_classes=(2, 3)))
    return sample


def _loss(model: torch.nn.Module, samples: list[DetDataSample] | None = None) -> dict:
    samples = samples or [_sample(), _sample(feedback=False)]
    inputs = torch.randint(
        0,
        255,
        (len(samples), 3, H, W),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(0),
    )
    data = model.data_preprocessor(dict(inputs=list(inputs), data_samples=samples), True)
    return model(**data, mode='loss')


ARMS = [
    ('none', {}),  # B1
    ('none', dict(hard_negative_weight=5.0)),  # B2
    ('none', dict(hard_negative_weight=5.0, distill_weight=1.0)),  # B3
    ('rank', {}),  # B4
    ('dpo', {}),  # P1
    ('ipo', {}),  # P2
    ('kto', {}),  # P3
    ('kto', dict(kto=dict(z0='batch_mean', delete_as='background'))),
    ('set_dpo', {}),  # P4
    ('rwr', {}),  # R1
    ('dpo', dict(delete_loc=True, loc=dict(size_space='log', huber_delta=None))),
]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize(('objective', 'pref'), ARMS)
def test_every_arm_trains(device: str, objective: str, pref: dict) -> None:
    model = _model(device, objective, **pref)
    losses = _loss(model)
    total, log_vars = model.parse_losses(losses)
    assert torch.isfinite(total)
    assert all(isinstance(v, (torch.Tensor, list)) for v in losses.values())
    total.backward()
    frozen = [p for p in model.backbone.parameters() if not p.requires_grad]
    assert frozen and all(p.grad is None for p in frozen)
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.bbox_head.parameters()
        if p.requires_grad
    )
    needs_ref = objective in ('dpo', 'ipo', 'kto', 'set_dpo') or pref.get('distill_weight', 0) > 0
    assert len(model._reference) == int(needs_ref)
    if objective == 'none':
        assert 'loss_pref' not in losses
        assert ('loss_distill' in losses) == ('distill_weight' in pref)
        return
    # the preference term itself reaches the head, even at random init
    key = 'loss_pref_score' if objective == 'rwr' else 'loss_pref'
    model.zero_grad()
    grads = torch.autograd.grad(
        _loss(model)[key], list(model.bbox_head.rtm_cls.parameters()), allow_unused=True
    )
    assert any(g is not None and g.abs().sum() > 0 for g in grads)
    if needs_ref:
        assert log_vars['pref_pairs'] == 4 and 0 <= log_vars['pref_acc'] <= 1


def test_margin_is_zero_at_step_zero() -> None:
    model = _model(objective='dpo', loss_weight=0.5)
    losses = _loss(model)
    # student == reference: every margin is 0 and each pair costs log 2
    assert losses['pref_margin'].abs().item() < 1e-5
    assert losses['pref_chosen_drift'].abs().item() < 1e-5
    assert losses['loss_pref'].item() == pytest.approx(0.5 * math.log(2), abs=1e-5)
    assert not any(m.training for m in model.modules() if isinstance(m, _BatchNorm))

    # BatchNorm on batch statistics makes the student differ from the reference at once
    unfrozen = _model(objective='dpo', freeze_bn=False)
    assert any(m.training for m in unfrozen.modules() if isinstance(m, _BatchNorm))
    assert _loss(unfrozen)['pref_margin'].abs().item() > 1e-5


def test_reference_is_hidden_and_shares_the_frozen_backbone() -> None:
    model = _model(objective='dpo')
    plain = MODELS.build(_cfg(plain=True))
    _loss(model)
    (reference,) = model._reference
    assert reference.backbone is None
    assert not any(p.requires_grad for p in reference.parameters()) and not reference.training
    # a checkpoint is interchangeable with the plain config's
    assert set(model.state_dict()) == set(plain.state_dict())
    assert not any('reference' in name for name, _ in model.named_modules())
    plain.load_state_dict(model.state_dict())

    # the reference does not follow the student
    before = [p.clone() for p in reference.parameters()]
    with torch.no_grad():
        for p in model.bbox_head.parameters():
            p.add_(0.05)
    losses = _loss(model)
    assert all(torch.equal(a, b) for a, b in zip(before, reference.parameters(), strict=True))
    assert losses['pref_margin'].abs().item() > 1e-5


def test_reference_from_checkpoint(tmp_path: Path) -> None:
    source = _model()
    path = tmp_path / 'sft.pth'
    torch.save(dict(state_dict=source.state_dict()), path)
    model = _model(objective='dpo', ref_ckpt=str(path))  # a different random init
    losses = _loss(model)
    (reference,) = model._reference
    for name in ('neck', 'bbox_head'):
        ref_state = getattr(reference, name).state_dict()
        src_state = getattr(source, name).state_dict()
        assert all(torch.equal(ref_state[k], src_state[k]) for k in src_state)
    assert losses['pref_margin'].abs().item() > 1e-5


def test_snapshot_reference_is_refused_after_iteration_zero() -> None:
    hub = MessageHub.get_current_instance()
    model = _model(objective='dpo')
    hub.update_info('iter', 7)
    try:
        with pytest.raises(RuntimeError, match='ref_ckpt'):
            _loss(model)
    finally:
        hub.update_info('iter', 0)


def test_plain_batch_has_no_pairs() -> None:
    model = _model(objective='dpo')
    losses = _loss(model, [_sample(feedback=False), _sample(feedback=False)])
    assert losses['loss_pref'].item() == 0 and 'pref_acc' not in losses
    total, _ = model.parse_losses(losses)
    total.backward()


def test_head_needs_reference_outputs() -> None:
    head = _model(objective='dpo').bbox_head
    feats = [torch.zeros((1, 128, H // s, W // s)) for s in (4, 8, 16, 32)]
    sample = _sample()
    with pytest.raises(RuntimeError, match='reference'):
        head.loss_by_feat(*head(feats), [sample.gt_instances], [sample.metainfo])


def test_ignore_and_deleted_boxes_reweight_background_points() -> None:
    head = _model(hard_negative_weight=5.0).bbox_head
    sizes = [(H // s, W // s) for s in (4, 8, 16, 32)]
    priors = torch.cat(head.prior_generator.grid_priors(sizes, device='cpu', with_stride=True))
    n = priors.size(0)
    preds = torch.cat([priors[:, :2], priors.new_tensor([[12.0, 8, 0]]).expand(n, -1)], 1)
    sample = _sample()
    args = (
        torch.zeros((n, 9)),
        preds,
        priors,
        torch.ones(n, dtype=torch.bool),
        sample.gt_instances,
        dict(img_shape=(H, W)),
    )
    _, labels, base, *_ = head._get_targets_single(*args, None)
    _, labels2, weights, *_ = head._get_targets_single(*args, sample.ignored_instances)
    assert torch.equal(labels, labels2) and (base == 1).all()
    ignore, deleted = (
        RotatedBoxes(sample.ignored_instances.bboxes.tensor[i : i + 1])
        .find_inside_points(priors[:, :2])
        .squeeze(1)
        for i in (0, 1)
    )
    background = labels == head.num_classes
    assert ignore.any() and deleted.any()
    assert (weights[ignore & background] == 0).all()
    assert (weights[deleted & background] == 5).all()
    assert (weights[~(ignore | deleted)] == 1).all() and (weights[~background] == 1).all()


def test_unreviewed_classes_get_no_sft_gradient() -> None:
    head = _model().bbox_head
    cls = [torch.zeros((2, 9, 4, 4), requires_grad=True)]
    (masked,) = head._mask_unreviewed(cls, [dict(reviewed_classes=(2, 3)), dict()])
    masked.sum().backward()
    grad = cls[0].grad.sum((2, 3))
    assert grad[0].tolist() == [0, 0, 16, 16, 0, 0, 0, 0, 0]  # feedback image: reviewed only
    assert (grad[1] == 16).all()  # plain image: every class
    assert head._mask_unreviewed(cls, [dict(), dict()]) is cls


def test_bad_pref_options() -> None:
    with pytest.raises(KeyError, match='unknown pref option'):
        MODELS.build(_cfg(objective='dpo', betta=1.0))
    with pytest.raises(ValueError, match='pref.objective'):
        MODELS.build(_cfg(objective='ppo'))


@pytest.mark.parametrize('device', DEVICES)
def test_predict_is_unchanged(device: str) -> None:
    model = _model(device, 'dpo').eval()
    inputs = torch.randint(0, 255, (1, 3, H, W), dtype=torch.uint8)
    with torch.no_grad():
        data = model.data_preprocessor(
            dict(inputs=list(inputs), data_samples=[_sample(feedback=False)]), False
        )
        (result,) = model(**data, mode='predict')
    assert result.pred_instances.bboxes.shape[-1] == 5 and not model._reference
