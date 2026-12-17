# Copyright (c) OpenMMLab. All rights reserved.
"""RiO-DETRv2: geometry, distributions, sampling, matching, denoising and training step."""

import math

import pytest
import torch
from mmcv.ops import box_iou_rotated
from mmdet.structures import DetDataSample
from mmengine.structures import InstanceData
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from mmrotate.models.dense_heads.rio_detr import (
    Matches,
    RefinementHeads,
    RefinementState,
    RiOMatcher,
    RotatedDeformableAttention,
    RotatedRiODETRHead,
    union_matches,
)
from mmrotate.models.dense_heads.rio_detr import distributions as dist
from mmrotate.models.dense_heads.rio_detr.denoising import denoising_queries
from mmrotate.models.dense_heads.rio_detr.geometry import (
    hausdorff_distance,
    kld_loss,
    normalise,
    to_pixels,
    wrap_half,
)
from mmrotate.models.losses import GDLoss
from mmrotate.registry import MODELS
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import frozen_config
from mmrotate.utils import register_all_modules

CONFIG = 'rio_detr/vits-dinov3-comer-fast_rio-detrv2-m-q1000-6e-soda.yaml'
STRIDES = (4, 8, 16, 32)
DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='needs CUDA'))]  # fmt: skip


def _boxes(n: int, device: str = 'cpu') -> Tensor:
    """Normalised long-edge boxes."""
    boxes = torch.rand(n, 5, device=device)
    boxes[:, :2] = boxes[:, :2] * 0.8 + 0.1
    boxes[:, 2:4] = (boxes[:, 2:4] * 0.1 + 0.01).sort(1, descending=True).values
    return boxes


def _head(**kwargs: object) -> RotatedRiODETRHead:
    register_all_modules()
    cfg = dict(
        num_classes=3,
        num_queries=50,
        in_channels=16,
        channels=32,
        strides=STRIDES,
        num_denoising=10,
        decoder=dict(type='RiODeformableDecoder', num_layers=3, feedforward_channels=64),
        test_cfg=dict(score_thr=0.0, nms=None, max_per_img=20, min_bbox_size=0),
    )
    from mmengine.config import ConfigDict

    return RotatedRiODETRHead(**ConfigDict({**cfg, **kwargs}))


def _pyramid(batch: int, h: int, w: int, device: str = 'cpu') -> tuple[Tensor, ...]:
    return tuple(torch.rand(batch, 16, h // s, w // s, device=device) for s in STRIDES)


def _samples(counts: list[int], size: int, device: str = 'cpu') -> list[DetDataSample]:
    samples = []
    for n in counts:
        gts = InstanceData(
            bboxes=RotatedBoxes(to_pixels(_boxes(n, device), size)),
            labels=torch.randint(3, (n,), device=device),
        )
        meta = dict(img_shape=(size, size), ori_shape=(size, size), scale_factor=(1.0, 1.0))
        samples.append(DetDataSample(gt_instances=gts, metainfo=meta))
    return samples


def test_normalise_round_trip() -> None:
    pixels = torch.tensor([[100.0, 50, 10, 30, 0.3], [20, 20, 30, 10, -1.5]])
    norm = normalise(pixels, 200)
    assert (norm[:, 2] >= norm[:, 3]).all()
    assert (norm[:, 4] >= 0).all() and (norm[:, 4] < 1).all()
    iou = box_iou_rotated(to_pixels(norm, 200), pixels, aligned=True)
    assert torch.allclose(iou, torch.ones(2), atol=1e-4)


def test_kld_matches_gdloss() -> None:
    pred, target = _boxes(40), _boxes(40)
    target[:20] = pred[:20] + torch.randn(20, 5) * 0.004
    ours = kld_loss(pred, target)
    gd = GDLoss('kld', fun='log1p', tau=1.0, sqrt=False, reduction='none')
    theirs = gd(to_pixels(pred, 1000), to_pixels(target, 1000), reduction_override='none')
    assert torch.allclose(ours, theirs, atol=2e-3)
    assert kld_loss(pred, pred).abs().max() < 1e-5
    pairs = kld_loss(pred[:, None], target[None])
    assert torch.allclose(pairs.diagonal(), ours, atol=1e-6)


def test_hausdorff_distance() -> None:
    a = torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.0]])
    b = torch.tensor([[0.6, 0.5, 0.2, 0.1, 0.0], [0.5, 0.5, 0.1, 0.2, 0.5]])
    assert torch.allclose(hausdorff_distance(a, b), torch.tensor([[0.1, 0.0]]), atol=1e-4)


def test_side_distribution_round_trip() -> None:
    """Putting the targets' weights on the bins must give back the target box."""
    bins = dist.side_bin_values(32, 0.5, 4.0)
    assert len(bins) == 33 and (bins.diff() > 0).all() and bins[16] == 0
    target = _boxes(50)
    reference = target.clone()
    reference[:, :2] += torch.randn(50, 2) * 0.1 * target[:, 2:4]
    reference[:, 2:4] *= torch.rand(50, 2) * 0.5 + 0.8
    left, weight = dist.side_targets(reference, target, bins, 4.0)
    prob = torch.zeros(50, 4, 33)
    prob.scatter_(-1, left[..., None], 1 - weight[..., None])
    prob.scatter_add_(-1, left[..., None] + 1, weight[..., None])
    sides = dist.decode_sides(prob.clamp(min=1e-30).log().flatten(1), bins)
    assert torch.allclose(
        dist.sides_to_box(reference, sides, target[:, 4:], 4.0), target, atol=1e-4
    )


@pytest.mark.parametrize('layer', [0, 1, 2])
def test_angle_distribution_round_trip_across_the_seam(layer: int) -> None:
    reference = torch.tensor([0.02, 0.98, 0.5, 0.0])
    target = torch.tensor([0.97, 0.03, 0.6, 0.999])  # at most 0.1 away, the short way round
    left, right, weight = dist.angle_targets(reference, target, 36, layer, 1.5)
    prob = torch.zeros(4, 36)
    prob.scatter_(-1, left[:, None], 1 - weight[:, None])
    prob.scatter_add_(-1, right[:, None], weight[:, None])
    delta = dist.decode_angle_delta(prob.clamp(min=1e-30).log(), layer, 1.5)[:, 0]
    assert delta.abs().max() < 0.15
    assert wrap_half(reference + delta - target).abs().max() < 1e-3


def test_first_angle_starts_defined() -> None:
    """Equal logits have no circular mean; the initial bias must avoid that."""
    heads = RefinementHeads(2, 32, 3)
    boxes = _boxes(20)[None]
    out = heads(0, torch.randn(1, 20, 32), RefinementState(boxes))[0]
    assert torch.allclose(out.boxes[..., 4], boxes[..., 4], atol=1e-5)
    out.boxes[..., 4].sum().backward()
    assert heads.angles[0][-1].bias.grad.abs().max() < 20


def test_sampling_points_turn_with_the_box() -> None:
    attention = RotatedDeformableAttention(32, num_heads=4, num_levels=1, num_points=2)
    torch.nn.init.normal_(attention.sampling_offsets.bias)
    query = torch.zeros(1, 1, 32)
    flat = torch.tensor([[[0.5, 0.5, 0.2, 0.05, 0.0]]])
    turned = flat.clone()
    turned[..., 4] = 0.3
    a = attention.sampling_points(query, flat)[0, 0] - 0.5
    b = attention.sampling_points(query, turned)[0, 0] - 0.5
    c, s = math.cos(0.3 * math.pi), math.sin(0.3 * math.pi)
    assert torch.allclose(b, a @ torch.tensor([[c, s], [-s, c]]), atol=1e-6)
    # Second half of the heads: the same offsets, turned by 90 degrees.
    bias = attention.sampling_offsets.bias.data.view(4, -1)
    bias[2:] = bias[:2]
    a = attention.sampling_points(query, turned)[0, 0] - 0.5
    assert torch.allclose(a[2:], a[:2] @ torch.tensor([[0.0, 1], [-1, 0]]), atol=1e-6)


@pytest.mark.parametrize('device', DEVICES)
def test_matcher_is_optimal_per_image(device: str) -> None:
    counts = [5, 0, 300]
    boxes = [_boxes(n, device) for n in counts]
    labels = [torch.randint(3, (n,), device=device) for n in counts]
    logits = torch.randn(3, 400, 3, device=device)
    pred = torch.stack([_boxes(400, device) for _ in counts])
    matcher = RiOMatcher()
    match = matcher([(logits, pred)] * 2, labels, boxes)[1]
    assert torch.bincount(match.image, minlength=3).tolist() == counts
    assert sorted(match.target.tolist()) == list(range(305))
    for b, offset in ((0, 0), (2, 5)):
        cost = matcher.cost(logits[b], pred[b], labels[b], boxes[b]).cpu()
        mine = match.image == b
        rows, cols = (match.target[mine] - offset).cpu(), match.query[mine].cpu()
        best = cost[linear_sum_assignment(cost.numpy())].sum()
        assert cost[rows, cols].sum() == pytest.approx(best.item(), abs=1e-2)


def test_matcher_with_more_objects_than_queries() -> None:
    match = RiOMatcher()(
        [(torch.randn(1, 10, 3), _boxes(10)[None])], [torch.zeros(30).long()], [_boxes(30)]
    )[0]
    assert len(match.query.unique()) == 10 == len(match.target.unique())


def test_union_matches_takes_the_most_frequent_object() -> None:
    def single(pairs: list[tuple[int, int, int]]) -> Matches:
        return Matches(*torch.tensor(pairs).t())

    union = union_matches(
        [single([(0, 3, 1), (1, 3, 7)]), single([(0, 3, 2), (1, 4, 7)]), single([(0, 3, 2)])],
        num_queries=10,
        num_targets=8,
    )
    assert torch.stack(union, 1).tolist() == [[0, 3, 2], [1, 3, 7], [1, 4, 7]]


def test_denoising_queries() -> None:
    torch.manual_seed(0)
    counts = [4, 0, 2]
    boxes, labels = [_boxes(n) for n in counts], [torch.arange(n) % 3 for n in counts]
    dn = denoising_queries(labels, boxes, 3, num_queries=20, num_denoising=10)
    n = 2 * 2 * 4  # 2 groups of 4 slots, positive and negative
    assert dn.labels.shape == (3, n) and dn.boxes.shape == (3, n, 5)
    assert (dn.labels[1] == 3).all()  # an image without objects is all padding
    # Matching queries see no denoising query; groups do not see each other.
    assert dn.attn_mask[n:, :n].all() and not dn.attn_mask[:, n:].any()
    assert dn.attn_mask[:8, 8:n].all() and not dn.attn_mask[:8, :8].any()
    assert torch.bincount(dn.matches.image, minlength=3).tolist() == [8, 0, 4]
    noisy, clean = dn.boxes[dn.matches.index], torch.cat(boxes)[dn.matches.target]
    assert torch.equal(noisy[:, 4], clean[:, 4])
    assert ((noisy[:, :2] - clean[:, :2]).abs() <= clean[:, 2:4] / 2 + 1e-6).all()
    assert denoising_queries([torch.zeros(0).long()], [_boxes(0)], 3, 20) is None


@pytest.mark.parametrize('counts', [[0, 0], [3, 0], [130, 7]])  # 130 > 50 queries
@pytest.mark.parametrize('device', DEVICES)
def test_training_step(device: str, counts: list[int]) -> None:
    torch.manual_seed(0)
    head = _head().to(device)
    losses = head.loss(_pyramid(2, 256, 256, device), _samples(counts, 256, device))
    total = sum(v for k, v in losses.items() if 'loss' in k)
    assert total.isfinite()
    total.backward()
    grads = {n: p.grad for n, p in head.named_parameters()}
    assert all(g is None or g.isfinite().all() for g in grads.values())
    if sum(counts):
        assert [n for n, g in grads.items() if g is None] == []
        assert any(k.startswith('dn.') for k in losses)
    else:
        assert losses['loss_kld'] == 0


def test_starts_from_locations_and_predicts_without_nms() -> None:
    head = _head().eval()
    x = _pyramid(1, 256, 128)
    _, _, proposals = head(x)
    start = to_pixels(proposals.boxes, head.unit(x))[0]
    sizes = start[:, 2].round().unique().tolist()
    assert set(sizes) <= {20.0, 40.0, 80.0, 160.0}
    assert start[:, 0].max() < 128 and start[:, 1].max() < 256
    sample = DetDataSample(
        metainfo=dict(img_shape=(256, 128), ori_shape=(128, 64), scale_factor=(2.0, 2.0))
    )
    full = head.predict(x, [sample], rescale=False)[0]
    half = head.predict(x, [sample], rescale=True)[0]
    assert len(full) == 20
    a = full.bboxes.tensor if hasattr(full.bboxes, 'tensor') else full.bboxes
    b = half.bboxes.tensor if hasattr(half.bboxes, 'tensor') else half.bboxes
    assert torch.allclose(a[:, :4], b[:, :4] * 2, atol=1e-3)


def test_config_builds_the_head() -> None:
    register_all_modules()
    cfg = frozen_config(CONFIG).model
    head = MODELS.build(cfg.bbox_head)
    assert head.num_queries == 1000 and len(head.decoder.layers) == 3
    assert cfg.test_cfg.nms is None
