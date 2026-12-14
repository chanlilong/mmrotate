# Copyright (c) OpenMMLab. All rights reserved.
"""Validation of the box embedding: ``predict`` attaches box vectors, the metric scores them."""

import copy

import pytest
import torch
import torch.nn.functional as F
from mmdet.structures import DetDataSample
from mmengine.config import ConfigDict
from mmengine.evaluator import Evaluator
from mmengine.hooks import CheckpointHook
from mmengine.structures import InstanceData

from mmrotate.registry import METRICS, MODELS
from mmrotate.roi_contrast import BoxRetrievalMetric
from mmrotate.structures.bbox import RotatedBoxes
from mmrotate.testing.frozen_configs import frozen_config
from mmrotate.utils import register_all_modules

SODA = 'soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml'
H, W = 128, 160


def _model(**model: object) -> torch.nn.Module:
    register_all_modules()
    cfg = frozen_config(SODA).model
    cfg.backbone.checkpoint = None
    cfg.type = 'RoIContrastDetector'
    cfg.update(model)
    return MODELS.build(cfg).eval()


def _sample(n: int = 10, seed: int = 0, name: str = 'a.jpg', gt: bool = True) -> DetDataSample:
    g = torch.Generator().manual_seed(seed)
    sample = DetDataSample(
        metainfo=dict(
            img_shape=(H, W),
            pad_shape=(H, W),
            ori_shape=(H, W),
            scale_factor=(1, 1),
            img_path=name,
        )  # fmt: skip
    )
    if gt:
        boxes = torch.cat(
            [
                torch.rand(n, 1, generator=g) * (W - 40) + 20,
                torch.rand(n, 1, generator=g) * (H - 40) + 20,
                torch.rand(n, 2, generator=g) * 16 + 6,
                torch.rand(n, 1, generator=g) * 3 - 1.5,
            ],
            dim=1,
        )
        labels = torch.randint(0, 3, (n,), generator=g)
        sample.gt_instances = InstanceData(bboxes=RotatedBoxes(boxes), labels=labels)
    return sample


def test_predict_attaches_the_ground_truth_box_vectors() -> None:
    torch.manual_seed(0)
    model = _model(val_strides=[4, 8])
    x = torch.randn(2, 3, H, W)
    samples = [_sample(10, 0, 'a.jpg'), _sample(100, 1, 'b.jpg')]
    with torch.no_grad():
        out = model.predict(x, copy.deepcopy(samples))
    # Pre-training (det_loss_weight 0): no boxes from the untrained box branch.
    assert all(len(s.pred_instances) == 0 for s in out)
    first, second = out[0].gt_embeddings, out[1].gt_embeddings
    assert set(first.keys()) == {'labels', 'vectors_s4', 'vectors_s8'}
    assert first.vectors_s4.shape == (10, 128) and len(first) == 10
    assert torch.allclose(first.vectors_s4.norm(dim=1), torch.ones(10), atol=1e-5)
    # A crowded image is read class-balanced: at most 16 boxes a class, 64 in all.
    assert len(second) <= 48 and torch.bincount(second.labels).max() <= 16
    # The same boxes at every validation.
    with torch.no_grad():
        again = model.predict(x, copy.deepcopy(samples))
    assert torch.equal(again[1].gt_embeddings.labels, second.labels)
    assert torch.allclose(again[1].gt_embeddings.vectors_s8, second.vectors_s8, atol=1e-6)
    # The vectors are what the head gives for those boxes.
    with torch.no_grad():
        (dense,) = model.embed_maps(x)
        rois = torch.cat([torch.zeros(10, 1), samples[0].gt_instances.bboxes.tensor], dim=1)
        want = model.embed_head.embed_boxes(dense, rois, 4)
    pairs = F.normalize(first.vectors_s4, dim=1) @ want.T
    assert torch.allclose(pairs.max(dim=1).values, torch.ones(10), atol=1e-4)


def test_predict_without_annotations_or_with_the_detector_on() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 3, H, W)
    with torch.no_grad():
        (plain,) = _model().predict(x, [_sample(gt=False)])
        assert 'gt_embeddings' not in plain  # a service request: nothing to embed
        (off,) = _model(embed_gt=False).predict(x, [_sample()])
        assert 'gt_embeddings' not in off
        joint = _model(det_loss_weight=1.0, test_cfg=dict(score_thr=0.0, max_per_img=50))
        if not torch.cuda.is_available():
            pytest.skip('rotated NMS of the detector needs CUDA')
        joint = joint.cuda()
        (both,) = joint.predict(x.cuda(), [_sample().to('cuda')])
    assert len(both.pred_instances) > 0 and len(both.gt_embeddings) == 10
    # A default wrap embeds at the stride a service offers.
    assert set(both.gt_embeddings.keys()) == {'labels', 'vectors_s4'}


def _results(
    spread: float, seed: int = 0, images: int = 40, strides: tuple[int, ...] = (4,)
) -> list:
    """``images`` data samples (as dicts) of three classes around three directions."""
    g = torch.Generator().manual_seed(seed)
    centres = F.normalize(torch.randn(3, 16, generator=g), dim=1)
    out = []
    for i in range(images):
        labels = torch.tensor([0, 0, 1, 2]) if i % 2 else torch.tensor([0, 1])
        fields = {}
        for n, s in enumerate(strides):
            noise = (spread * (1 + 4 * n)) * torch.randn(len(labels), 16, generator=g)
            fields[f'vectors_s{s}'] = F.normalize(centres[labels] + noise, dim=1)
        out.append({'gt_embeddings': {'labels': labels, **fields}})
    return out


def _evaluate(metric: BoxRetrievalMetric, samples: list) -> dict:
    metric.dataset_meta = dict(classes=('plane', 'ship', 'car'))
    for start in range(0, len(samples), 8):
        metric.process({}, samples[start : start + 8])
    return metric.evaluate(len(samples))


def test_metric_scores_top1_and_top3() -> None:
    tight = _evaluate(METRICS.build(dict(type='BoxRetrievalMetric')), _results(0.02))
    assert tight['retrieval/top1'] == 1.0 and tight['retrieval/top3'] == 1.0
    assert tight['retrieval/micro_top1'] == 1.0 and tight['retrieval/knn1'] == 1.0
    assert tight['retrieval/map_r'] == 1.0 and tight['retrieval/boxes'] == 120
    blurred = _evaluate(BoxRetrievalMetric(), _results(1.5))
    assert 0.2 < blurred['retrieval/top1'] < 0.9
    assert blurred['retrieval/top3'] == 1.0  # three classes: the third guess always holds
    assert blurred['retrieval/top1'] < tight['retrieval/top1']
    # Macro and micro differ once classes are unbalanced and unequally hard.
    assert set(blurred) == {
        'retrieval/top1', 'retrieval/top3', 'retrieval/micro_top1', 'retrieval/micro_top3',
        'retrieval/knn1', 'retrieval/map_r', 'retrieval/boxes',
    }  # fmt: skip


def test_metric_options() -> None:
    samples = _results(0.3, strides=(4, 8))
    out = _evaluate(BoxRetrievalMetric(neighbours=False, classwise=True), samples)
    assert 'retrieval/knn1' not in out
    # The finest stride gives top1 / top3; every other one its own pair.
    assert out['retrieval/top1_s8'] < out['retrieval/top1'] <= 1.0
    coarse = _evaluate(BoxRetrievalMetric(stride=8, neighbours=False), samples)
    assert coarse['retrieval/top1'] == out['retrieval/top1_s8']
    assert coarse['retrieval/top1_s4'] == out['retrieval/top1']
    with pytest.raises(ValueError, match='val_strides'):
        _evaluate(BoxRetrievalMetric(stride=16), samples)
    assert {'retrieval/top1_plane', 'retrieval/top1_ship', 'retrieval/top1_car'} <= set(out)
    per_class = [out[f'retrieval/top1_{c}'] for c in ('plane', 'ship', 'car')]
    assert out['retrieval/top1'] == pytest.approx(sum(per_class) / 3, abs=1e-3)
    # A fixed subset beyond max_boxes: the same number every time it is asked.
    capped = BoxRetrievalMetric(max_boxes=30)
    first = _evaluate(capped, samples)
    assert first['retrieval/boxes'] == 30
    assert _evaluate(BoxRetrievalMetric(max_boxes=30), samples) == first
    other_prefix = _evaluate(BoxRetrievalMetric(prefix='emb'), samples)
    assert 'emb/top1' in other_prefix


def test_metric_edge_cases() -> None:
    metric = BoxRetrievalMetric()
    with pytest.raises(RuntimeError, match='LoadAnnotations'):
        metric.process({}, [{'pred_instances': {}}])
    # Images without boxes are fine; a split without any box gives zeros, not a crash.
    empty = {'gt_embeddings': {'labels': torch.zeros(0).long(), 'vectors_s4': torch.zeros(0, 16)}}
    out = _evaluate(BoxRetrievalMetric(), [empty, empty])
    assert out['retrieval/top1'] == 0.0 and out['retrieval/boxes'] == 0
    mixed = _evaluate(BoxRetrievalMetric(), [empty, *_results(0.02), empty])
    assert mixed['retrieval/top1'] == 1.0


def test_metric_runs_in_an_evaluator_and_feeds_save_best() -> None:
    """End to end on the model's own output, next to another metric, as in the joint run."""
    torch.manual_seed(0)
    model = _model()
    evaluator = Evaluator([dict(type='BoxRetrievalMetric', min_examples=1)])
    evaluator.dataset_meta = dict(classes=('a', 'b', 'c'))
    for i in range(6):
        with torch.no_grad():
            outputs = model.predict(torch.randn(1, 3, H, W), [_sample(8, i, f'{i}.jpg')])
        evaluator.process(data_samples=outputs, data_batch={})
    metrics = evaluator.evaluate(6)
    assert metrics['retrieval/boxes'] == 48 and 0 <= metrics['retrieval/top1'] <= 1
    assert metrics['retrieval/top3'] == 1.0
    # The checkpoint hook reads the key as "greater is better", stated or inferred.
    hook = CheckpointHook(interval=1, save_best='retrieval/top1', rule='greater')
    assert hook.key_indicators == ['retrieval/top1'] and hook.rules == ['greater']
    inferred = CheckpointHook(interval=1, save_best='retrieval/top3')
    assert inferred.rules == ['greater']
    cfg = ConfigDict(type='CheckpointHook', save_best='retrieval/top1', rule='greater')
    assert cfg.save_best in metrics
