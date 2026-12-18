# Copyright (c) OpenMMLab. All rights reserved.
"""Network outputs of dense and query-based (DETR) detectors, in a comparable form.

A dense head's output at index ``i`` always belongs to the same location. The queries of
``RotatedRiODETRHead`` are the top-k locations of the pyramid, best first, so a rounding error can
swap two queries or replace one, and comparing two runs index by index then compares different
objects. :func:`network_outputs` therefore also returns which locations were picked, and can be
told to use the picks of another run: the remaining differences are numerical.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn


def is_query_head(head: nn.Module | None) -> bool:
    """Whether ``head`` predicts with object queries (its class logits and boxes are final)."""
    return hasattr(head, 'final_outputs')


def picks_locations(model: nn.Module) -> bool:
    """Whether the queries of ``model`` are locations picked by their score."""
    return hasattr(getattr(model, 'bbox_head', None), 'pick_locations')


@contextmanager
def _picks(head: nn.Module, fixed: Tensor | None) -> Iterator[list[Tensor]]:
    """Record the locations ``head`` picks, or make it pick ``fixed``."""
    original = head.pick_locations
    seen: list[Tensor] = []

    def pick_locations(logits: Tensor) -> Tensor:
        seen.append(original(logits) if fixed is None else fixed.to(logits.device))
        return seen[-1]

    head.pick_locations = pick_locations
    try:
        yield seen
    finally:
        del head.pick_locations


def network_outputs(model: nn.Module, inputs: Tensor, picks: Tensor | None = None) -> object:
    """Raw outputs of backbone, neck and head: what a TensorRT engine returns.

    Args:
        model: A torch detector or a ``TRTSingleStageDetector``.
        inputs: Preprocessed images ``[B, 3, H, W]``.
        picks: For torch heads that pick locations: use these, the last output of another run,
            instead of the model's own.

    Returns:
        ``model._forward(inputs)`` for dense heads. For query heads ``(logits, boxes)`` of the last
        decoder layer, with the boxes in pixels, and the picked locations ``[B, Q]`` as a third
        output if the head picks any.
    """
    if hasattr(model, 'raw_outputs'):  # the engine
        return model.raw_outputs(inputs)
    head = getattr(model, 'bbox_head', None)
    if not is_query_head(head):
        return model._forward(inputs)
    features = model.extract_feat(inputs)
    if not picks_locations(model):
        return head.final_outputs(features)
    with _picks(head, picks) as seen:
        outputs = head.final_outputs(features)
    return (*outputs, seen[0])


def picks_of(outputs: object) -> Tensor | None:
    """The picked locations among :func:`network_outputs`, ``None`` if there are none."""
    last = outputs[-1] if isinstance(outputs, tuple | list) else None
    return last if isinstance(last, Tensor) and not last.is_floating_point() else None


def float_leaves(outputs: object) -> list[Tensor]:
    """The floating-point tensors of nested outputs, i.e. without the picked locations."""
    if isinstance(outputs, Tensor):
        return [outputs] if outputs.is_floating_point() else []
    return [leaf for item in outputs for leaf in float_leaves(item)]


@torch.no_grad()
def reference_outputs(
    model: nn.Module, batches: list[Tensor], picks: list[Tensor | None] | None = None
) -> list[object]:
    """:func:`network_outputs` for every batch, with the given picks."""
    device = next(model.parameters()).device
    picks = [None] * len(batches) if picks is None else picks
    return [network_outputs(model, x.to(device), p) for x, p in zip(batches, picks, strict=True)]
