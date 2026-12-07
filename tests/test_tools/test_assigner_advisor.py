# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for tools/assigner_advisor (training-free assigner hyperparameter suggestions)."""

import importlib.util
import os.path as osp
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
import yaml
from mmdet.structures import DetDataSample
from mmengine.registry import init_default_scope
from mmengine.structures import InstanceData

from mmrotate.registry import DATASETS
from mmrotate.structures.bbox import RotatedBoxes, rbbox_overlaps
from mmrotate.utils import register_all_modules

_DIR = osp.join(osp.dirname(__file__), '..', '..', 'tools', 'assigner_advisor')


def _load(name: str) -> ModuleType:
    sys.path[:0] = [_DIR, osp.join(_DIR, '..', 'assigner_tuning')]
    spec = importlib.util.spec_from_file_location(name, osp.join(_DIR, f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


register_all_modules()
init_default_scope('mmrotate')
sim = _load('sim_predictions')
rules = _load('rules')
advisor = _load('suggest_assigner')


def _priors(size: int = 64) -> torch.Tensor:
    out = []
    for s in (4, 8, 16, 32):
        ys, xs = torch.meshgrid(torch.arange(0, size, s), torch.arange(0, size, s), indexing='ij')
        n = xs.numel()
        out.append(
            torch.stack([xs.flatten(), ys.flatten(), torch.full((n,), s), torch.full((n,), s)], 1)
        )
    return torch.cat(out).float()


def test_simulated_predictions() -> None:
    priors = _priors()
    gts = torch.tensor([[20.0, 20.0, 6.0, 4.0, 0.3], [44.0, 40.0, 20.0, 12.0, 0.0]])
    labels = torch.tensor([0, 1])
    early, el = sim.simulate(priors, gts, labels, 3, 0.2, seed=0)
    late, ll = sim.simulate(priors, gts, labels, 3, 0.9, seed=0)
    assert early.shape == (len(priors), 5) and el.shape == (len(priors), 3)
    assert (late[:, 2:4] > 0).all() and torch.isfinite(ll).all()
    near, dn = sim.nearest_gt(priors, gts)
    close = dn < 0.5
    iou_late = rbbox_overlaps(late[close], gts[near[close]], is_aligned=True).mean()
    iou_early = rbbox_overlaps(early[close], gts[near[close]], is_aligned=True).mean()
    assert iou_late > iou_early  # quality improves the boxes
    score = ll[torch.arange(len(priors)), labels[near]].sigmoid()
    assert score[dn < 0.5].mean() > score[(dn > 1.0) & (dn < 1.5)].mean()  # falls with distance
    assert (score[dn > sim.FAR] <= 0.011).all()
    # a stride coarser than the object is a mismatch, a fitting one is not
    assert sim.level_mismatch(torch.tensor([32.0]), torch.tensor([4.0])) == 3
    assert sim.level_mismatch(torch.tensor([4.0]), torch.tensor([20.0])) == 0


def test_rules() -> None:
    assert rules.nwd_constant([10.0, 14.0])[0] == 12.0
    caps, _ = rules.test_caps(1499, nms_pre=30000, max_per_img=1500)
    assert caps['max_per_img'] == 1800 and caps['nms_pre'] == 30000 or caps['nms_pre'] >= 18000
    thr, _ = rules.neg_thr({0.3: 28.5, 0.7: 3.0, 1.01: 0.0}, max_ignored=0.0)
    assert thr == 1.01
    assert rules.neg_thr({0.3: 28.5, 0.7: 3.0, 1.01: 0.0}, max_ignored=5.0)[0] == 0.7
    # count knobs: never lowered (the score's preference for fewer positives
    # cost 0.5-0.9 mAP on AI-TOD), raised only for a starvation gain
    assert rules.count_knob({1: 0.0, 3: 0.0, 9: 0.0}, 3)[0] == 3
    assert rules.count_knob({1: 0.030, 3: 0.021, 6: 0.019, 9: 0.018}, 3)[0] == 3
    assert rules.count_knob({1: 0.05, 3: 0.04, 6: 0.021, 9: 0.019}, 3)[0] == 6
    # tie keeps the current value; an over-cap value cannot win
    assert rules.best_by_score({13: 0.600, 25: 0.605}, {13: 0.0, 25: 0.0}, 13, 0.02)[0] == 13
    assert rules.best_by_score({13: 0.60, 25: 0.70}, {13: 0.0, 25: 0.05}, 13, 0.02)[0] == 13
    assert rules.best_by_score({13: 0.60, 25: 0.70}, {13: 0.0, 25: 0.0}, 13, 0.02)[0] == 25
    # all over the cap: a tiny starvation edge does not beat a clearly better score
    starved = {3.0: 0.045, 1.0: 0.044, 5.0: 0.045}
    assert rules.best_by_score({3.0: 0.522, 1.0: 0.509, 5.0: 0.524}, starved, 3.0, 0.02)[0] == 3.0
    # ... but a real starvation gain does
    starved = {13: 0.045, 5: 0.030}
    assert rules.best_by_score({13: 0.60, 5: 0.55}, starved, 13, 0.02)[0] == 5
    assert rules.candidate_topk({4: 0.86, 16: 0.96, 64: 0.997})[0] == 64
    assert rules.candidate_topk({4: 0.86, 16: 0.96}, target=0.95)[0] == 16
    assert rules.match_times(True, {1: 0.5, 3: 0.6})[0] == 1
    assert rules.match_times(False, {1: 0.5, 3: 0.6})[0] == 3


@DATASETS.register_module(force=True)
class AdvisorToyDataset:
    """Images of 64 x 64 px with a few rotated objects, already 'through the pipeline'."""

    def __init__(self, num: int = 8, **kwargs: object) -> None:
        g = torch.Generator().manual_seed(0)
        self.items = []
        for i in range(num):
            n = 3 + i % 4
            xy = torch.rand(n, 2, generator=g) * 44 + 10
            wh = 3 + torch.rand(n, 2, generator=g) * 14
            self.items.append(torch.cat([xy, wh, torch.zeros(n, 1)], 1))

    def __len__(self) -> int:
        return len(self.items)

    def get_data_info(self, k: int) -> dict:
        return {'instances': [{'ignore_flag': 0}] * len(self.items[k])}

    def __getitem__(self, k: int) -> dict:
        ds = DetDataSample()
        boxes = self.items[k]
        ds.gt_instances = InstanceData(
            bboxes=RotatedBoxes(boxes), labels=torch.arange(len(boxes)) % 2
        )
        return dict(inputs=torch.zeros(3, 64, 64), data_samples=ds)


def test_class_default() -> None:
    assert advisor.class_default('FastHungarianAssigner', 'center_weight') == 1.0
    assert advisor.class_default('RankingAssigner', 'neg_thr') == 0.3
    assert advisor.class_default('RankingAssigner', 'no_such_argument') is None


def test_config_values_are_the_start() -> None:
    """The family the config trains starts from the config's values (kept on a tie)."""
    specs = advisor.family_specs(12.7, 3.0, checkpoint=False)
    assigner = dict(type='RankingAssigner', topk=3, point_prior_scale=4.0, neg_thr=1.01)
    notes = advisor.adopt_config_values(specs, assigner)
    base, sweep = specs['nwd-rka']
    assert base['point_prior_scale'] == 4.0
    assert 3.0 in sweep['point_prior_scale'] and 4.0 not in sweep['point_prior_scale']
    assert len(notes) == 1 and 'point_prior_scale' in notes[0]
    assert specs['nwd-dsl-rka'][0]['rka_prior_scale'] == 3.0  # other families untouched
    # mmdet's DSL counts as the dsl family
    specs = advisor.family_specs(12.7, 3.0, checkpoint=False)
    advisor.adopt_config_values(specs, dict(type='mmdet.DynamicSoftLabelAssigner', topk=9))
    assert specs['dsl'][0]['topk'] == 9 and 13 in specs['dsl'][1]['topk']
    assert advisor.adopt_config_values(specs, None) == []


def test_end_to_end(tmp_path: Path) -> None:
    cfg = tmp_path / 'toy_config.py'
    cfg.write_text(
        "default_scope = 'mmrotate'\n"
        'model = dict(\n'
        '    data_preprocessor=dict(pad_size_divisor=32),\n'
        '    bbox_head=dict(num_classes=2, prior_generator=dict(\n'
        "        type='mmdet.MlvlPointGenerator', offset=0, strides=[4, 8, 16, 32])),\n"
        '    test_cfg=dict(nms_pre=100, max_per_img=5))\n'
        "train_dataloader = dict(dataset=dict(type='AdvisorToyDataset'))\n"
        "val_dataloader = dict(dataset=dict(type='AdvisorToyDataset'))\n"
    )
    out = tmp_path / 'out'
    advisor.main(
        [
            str(cfg),
            '--num-images',
            '6',
            '--qualities',
            '0.5',
            '--device',
            'cpu',
            '--out-dir',
            str(out),
            '--fh-ref-max-gts',
            '50',
        ]
    )
    report = (out / 'report.md').read_text()
    assert '## Suggestions' in report and 'fast-hungarian' in report
    suggested = yaml.safe_load((out / 'suggested_assigners.yaml').read_text())
    assert set(suggested) == {'dsl', 'nwd-dsl-rka', 'nwd-rka', 'fast-hungarian'}
    assert suggested['nwd-rka']['neg_thr'] == 1.01  # no ignore band by default
    assert suggested['fast-hungarian']['match_times'] == 1  # NMS-free by default
    c = suggested['nwd-rka']['iou_calculator']['constant']
    assert c == pytest.approx(suggested['fast-hungarian']['nwd_constant'])
    # the toy caps are below the densest image: the report says so
    assert 'raise max_per_img' in report
