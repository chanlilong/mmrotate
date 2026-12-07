# Copyright (c) OpenMMLab. All rights reserved.
"""The AI-TOD FastHungarian arms build their assigner and differ only where intended."""

import pytest

from mmrotate.models.task_modules.fast_hungarian import FastHungarianAssigner
from mmrotate.registry import TASK_UTILS
from mmrotate.testing.frozen_configs import real_config
from mmrotate.utils import register_all_modules

register_all_modules()

P = 'aitod_nwd/convnext-t-dinov3_rtmdet-p2'
ARMS = {
    f'{P}-fh-iou-12e-aitod.yaml': dict(box_cost='iou', match_times=1),
    f'{P}-fh-nwd-12e-aitod.yaml': dict(box_cost='nwd', match_times=1),
    f'{P}-fh-nwd-k3-12e-aitod.yaml': dict(box_cost='nwd', match_times=3),
}


@pytest.mark.parametrize('cfg_file', list(ARMS))
def test_fast_hungarian_arm_builds(cfg_file: str) -> None:
    cfg = real_config(cfg_file)
    assigner = TASK_UTILS.build(cfg.model.train_cfg.assigner)
    assert isinstance(assigner, FastHungarianAssigner)
    for key, value in ARMS[cfg_file].items():
        assert getattr(assigner, key) == value
    assert assigner.repair == 'lsa'
    assert assigner.candidate_topk == 16
    # one-to-one arms keep the base config's NMS for the default test; the
    # NMS-free test overrides it from run_experiments.sh
    assert cfg.model.test_cfg.nms.type == 'nms_rotated'


def test_nwd_arms_share_everything_but_match_times() -> None:
    a = real_config(f'{P}-fh-nwd-12e-aitod.yaml').model.train_cfg.assigner.to_dict()
    b = real_config(f'{P}-fh-nwd-k3-12e-aitod.yaml').model.train_cfg.assigner.to_dict()
    assert a.pop('match_times') == 1 and b.pop('match_times') == 3
    assert a == b
    assert a['nwd_constant'] == 12.7


TUNED = {
    f'{P}-tuned-dsl-12e-aitod.yaml': ('ChunkedDynamicSoftLabelAssigner', dict(topk=5)),
    f'{P}-tuned-nwd-dsl-rka-12e-aitod.yaml': (
        'RankingDynamicSoftLabelAssigner',
        dict(rka_topk=1, rka_prior_scale=3.0),
    ),
    f'{P}-tuned-nwd-rka-12e-aitod.yaml': (
        'RankingAssigner',
        dict(topk=3, neg_thr=1.01, point_prior_scale=3.0),
    ),
    f'{P}-tuned-fh-12e-aitod.yaml': (
        'FastHungarianAssigner',
        dict(box_cost='iou', candidate_topk=64, match_times=1),
    ),
}


@pytest.mark.parametrize('cfg_file', list(TUNED))
def test_advisor_tuned_arm_builds(cfg_file: str) -> None:
    """The T arms (assigner-advisor suggestions) build with the suggested values."""
    cfg = real_config(cfg_file)
    kind, values = TUNED[cfg_file]
    assert cfg.model.train_cfg.assigner.type == kind
    assigner = TASK_UTILS.build(cfg.model.train_cfg.assigner)
    for key, value in values.items():
        assert getattr(assigner, key) == value
