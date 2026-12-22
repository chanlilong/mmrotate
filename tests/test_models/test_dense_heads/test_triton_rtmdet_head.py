# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData

from mmrotate.registry import MODELS
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.utils import register_all_modules


def _cfg(head: str, assigner: str) -> ConfigDict:
    return ConfigDict(
        type=head,
        num_classes=5,
        in_channels=32,
        feat_channels=32,
        stacked_convs=2,
        share_conv=True,
        pred_kernel_size=1,
        angle_version='le90',
        exp_on_reg=True,
        use_hbbox_loss=False,
        scale_angle=False,
        loss_angle=None,
        anchor_generator=dict(type='mmdet.MlvlPointGenerator', offset=0, strides=[4, 8, 16]),
        bbox_coder=dict(type='DistanceAnglePointCoder', angle_version='le90'),
        loss_cls=dict(type='mmdet.QualityFocalLoss', use_sigmoid=True, beta=2.0, loss_weight=1.0),
        loss_bbox=dict(type='RotatedIoULoss', mode='linear', loss_weight=2.0),
        with_objectness=False,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU'),
        train_cfg=dict(
            assigner=dict(type=assigner, iou_calculator=dict(type='RBboxOverlaps2D'), topk=13),
            allowed_border=-1,
            pos_weight=-1,
            debug=False,
        ),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('pad', [(128, 128), (96, 128)])
def test_same_losses_and_gradients(pad: tuple[int, int]) -> None:
    register_all_modules()
    torch.manual_seed(0)
    ref = MODELS.build(
        _cfg('FastTargetsRotatedRTMDetSepBNHead', 'ChunkedDynamicSoftLabelAssigner')
    ).cuda()
    ref.init_weights()
    fused = MODELS.build(
        _cfg('TritonRotatedRTMDetSepBNHead', 'FastDynamicSoftLabelAssigner')
    ).cuda()
    fused.load_state_dict(ref.state_dict(), strict=True)
    ref.load_state_dict(fused.state_dict(), strict=True)

    feats = [torch.randn(3, 32, s, s, device='cuda') for s in (32, 16, 8)]
    gts = []
    for n in (12, 0, 5):  # the second image has no objects
        box = torch.rand(n, 5, device='cuda')
        box = torch.cat([box[:, :2] * 96, 4 + box[:, 2:4] * 30, box[:, 4:] * 2 - 1], 1)
        labels = torch.randint(0, 5, (n,), device='cuda')
        gts.append(InstanceData(bboxes=RotatedBoxes(box), labels=labels))
    metas = [dict(img_shape=pad, pad_shape=pad)] * 3
    results = []
    for head in (ref, fused):
        xs = [f.clone().requires_grad_() for f in feats]
        losses = head.loss_by_feat(*head(tuple(xs)), [g.clone() for g in gts], metas)
        values = [v for key in ('loss_cls', 'loss_bbox') for v in losses[key]]
        sum(values).backward()
        results.append([*values, *(x.grad for x in xs), *(p.grad for p in head.parameters())])
    for a, b in zip(results[1], results[0], strict=True):
        torch.testing.assert_close(a, b, rtol=2e-3, atol=1e-4)
