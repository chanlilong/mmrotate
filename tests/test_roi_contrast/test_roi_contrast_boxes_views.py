# Copyright (c) OpenMMLab. All rights reserved.
"""Boxes and the GPU second view of mmrotate.roi_contrast."""

import math

import pytest
import torch
from mmdet.structures.bbox import HorizontalBoxes

from mmrotate.roi_contrast import (
    BatchViewAugment,
    as_rboxes,
    jitter_with_iou,
    random_similarity,
    rotated_iou,
    sample_balanced,
    warp_images,
    warp_rboxes,
)
from mmrotate.structures.bbox import RotatedBoxes

BOXES = torch.tensor([[40.0, 30, 20, 8, 0.3], [70.0, 60, 12, 12, -1.0], [20.0, 80, 30, 6, 1.2]])


def test_as_rboxes_reads_every_box_type() -> None:
    assert torch.equal(as_rboxes(RotatedBoxes(BOXES)), BOXES)
    assert torch.equal(as_rboxes(BOXES), BOXES)
    hboxes = torch.tensor([[0.0, 0, 10, 4]])
    want = torch.tensor([[5.0, 2, 10, 4, 0]])
    assert torch.allclose(as_rboxes(hboxes), want)
    assert torch.allclose(as_rboxes(HorizontalBoxes(hboxes)), want)
    with pytest.raises(ValueError, match='4 or 5 columns'):
        as_rboxes(torch.zeros(2, 8))


def test_jitter_keeps_the_iou_it_promises() -> None:
    torch.manual_seed(0)
    boxes = BOXES.repeat(50, 1)
    loose, iou, kept = jitter_with_iou(boxes, min_iou=0.7)
    assert kept.float().mean() > 0.9
    assert jitter_with_iou(boxes, min_iou=0.7, tries=1)[2].float().mean() < 0.9
    assert (iou[kept] >= 0.7).all() and (iou[~kept] == 0).all()
    assert torch.allclose(rotated_iou(boxes[kept], loose[kept]), iou[kept], atol=1e-5)
    assert not torch.allclose(loose[kept], boxes[kept])
    # A threshold no jitter reaches drops every box instead of looping.
    _, _, none = jitter_with_iou(boxes, min_iou=1.01)
    assert not none.any()


def test_sample_balanced_caps_classes_and_images() -> None:
    torch.manual_seed(0)
    labels = torch.tensor([0] * 100 + [1] * 5 + [2] * 2)
    keep = sample_balanced(labels, max_per_image=64, max_per_class=4)
    counts = torch.bincount(labels[keep], minlength=3)
    assert counts.tolist() == [4, 4, 2]
    assert len(keep.unique()) == len(keep)
    assert len(sample_balanced(labels, max_per_image=3, max_per_class=4)) == 3
    assert len(sample_balanced(labels[:0], 8, 4)) == 0
    # Random inside a class: two draws differ.
    again = sample_balanced(labels, 64, 4)
    assert set(keep.tolist()) != set(again.tolist())


@pytest.mark.parametrize('hw', [(96, 96), (64, 96)])
def test_boxes_follow_the_image(hw: tuple[int, int]) -> None:
    """A bright block stays under its box through every turn, mirror and zoom."""
    torch.manual_seed(1)
    h, w = hw
    box = torch.tensor([[60.0, 24, 14, 8, 0.0]])
    img = torch.zeros(1, 1, h, w)
    img[0, 0, 20:28, 53:67] = 1.0
    seen = set()
    for _ in range(40):
        mat = random_similarity(1, hw, rot90=True, flip=True, scale=(0.8, 1.25), device='cpu')
        seen.add(tuple(torch.sign(mat[0]).flatten().int().tolist()))
        out = warp_images(img, mat)
        moved, inside = warp_rboxes(box, mat[0], hw)
        if not inside[0] or out.sum() < 20:
            continue
        ys, xs = torch.nonzero(out[0, 0] > 0.5, as_tuple=True)
        centre = torch.stack([xs.float().mean() + 0.5, ys.float().mean() + 0.5])
        assert torch.allclose(centre, moved[0, :2], atol=1.0)
        # The block's long side lies along the box's width axis.
        horizontal = abs(math.cos(float(moved[0, 4]))) > 0.5
        spread = (xs.max() - xs.min(), ys.max() - ys.min())
        assert (spread[0] > spread[1]) == horizontal
        zoom = float(torch.linalg.det(mat[0]).abs().sqrt())
        assert torch.allclose(moved[0, 2:4], box[0, 2:4] * zoom)
    # Square images get every quarter turn; the others only 0 and 180 degrees.
    assert len(seen) == (8 if h == w else 4)


def test_identity_view_is_the_input() -> None:
    aug = BatchViewAugment(
        rot90=False, flip=False, scale=(1, 1), brightness=0, contrast=0, gamma=0,
        blur_prob=0, noise_std=0,
    )  # fmt: skip
    x = torch.rand(2, 3, 32, 48) * 2 - 1
    mean, std = torch.tensor([120.0, 110, 100]), torch.tensor([60.0, 55, 50])
    view, boxes, inside = aug((x * 0.5).clamp(-1.5, 1.5), [BOXES, BOXES[:1]], mean, std)
    assert torch.allclose(view, (x * 0.5).clamp(-1.5, 1.5), atol=1e-4)
    assert torch.allclose(boxes[0], BOXES, atol=1e-4) and len(boxes[1]) == 1


def test_view_changes_pixels_and_drops_boxes_that_leave() -> None:
    torch.manual_seed(0)
    aug = BatchViewAugment(speckle_prob=1.0, scale=(1.25, 1.25), rot90=False, flip=False)
    x = torch.rand(4, 3, 64, 64)
    edge = torch.tensor([[2.0, 2, 6, 4, 0.0], [32.0, 32, 6, 4, 0.0]])
    view, boxes, inside = aug(x, [edge] * 4)
    assert view.shape == x.shape and view.dtype == x.dtype
    assert not torch.allclose(view, x)
    assert torch.isfinite(view).all() and 0 <= view.min() and view.max() <= 255
    for keep, moved in zip(inside, boxes, strict=True):
        assert keep.tolist() == [False, True]  # the corner box is zoomed out of the image
        assert torch.allclose(moved[1], torch.tensor([32.0, 32, 7.5, 5.0, 0.0]), atol=1e-4)
