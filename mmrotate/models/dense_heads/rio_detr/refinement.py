# Copyright (c) OpenMMLab. All rights reserved.
"""Output heads of RiO-DETRv2: boxes refined through distributions, and class scores.

Ported from ``engine/rtv4/rtdetrv2_obb_decoder.py`` (``TransformerDecoderOBBFDR``, ``LQE``,
``AngleLQE``) of https://github.com/RicePasteM/RiO-DETRv2 . Independent of how a decoder
gathers features, so that other query decoders can use the same outputs.
"""

from __future__ import annotations

import dataclasses
import math

import torch
from mmengine.model import bias_init_with_prob
from torch import Tensor, nn

from .distributions import decode_angle_delta, decode_sides, side_bin_values, sides_to_box
from .geometry import wrap_unit

# Keeps normalised sizes and positions where the inverse sigmoid is finite.
BOX_EPS = 1e-6


def inverse_sigmoid(x: Tensor, eps: float = 1e-5) -> Tensor:
    """Logit of ``x``, with both ``x`` and ``1 - x`` at least ``eps``."""
    x = x.clamp(0, 1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


class MLP(nn.Sequential):
    """Linear layers with ReLU in between."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int) -> None:
        dims = [in_dim, *[hidden_dim] * (num_layers - 1), out_dim]
        layers: list[nn.Module] = []
        for i in range(num_layers):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < num_layers - 1:
                layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)

    def zero_last(self) -> MLP:
        """Zero the output layer, so that the prediction starts at 0."""
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)
        return self


@dataclasses.dataclass
class LayerOutput:
    """Predictions of one decoder layer, ``[B, Q, ...]``; boxes are normalised.

    The distribution fields are None for outputs without distributions.
    """

    logits: Tensor
    boxes: Tensor
    side_logits: Tensor | None = None
    side_reference: Tensor | None = None
    angle_logits: Tensor | None = None
    angle_reference: Tensor | None = None

    def split(self, first: int) -> tuple[LayerOutput, LayerOutput]:
        """The first queries and the others."""
        fields = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        head = {k: None if v is None else v[:, :first] for k, v in fields.items()}
        tail = {k: None if v is None else v[:, first:] for k, v in fields.items()}
        return LayerOutput(**head), LayerOutput(**tail)


@dataclasses.dataclass
class RefinementState:
    """What a layer hands to the next one."""

    boxes: Tensor  # reference of the next layer, detached
    initial: Tensor | None = None  # plain box of the first layer: origin of all side distances
    side_logits: Tensor | float = 0.0
    query: Tensor | float = 0.0  # previous query, detached
    entropies: tuple[Tensor, ...] = ()


class RefinementHeads(nn.Module):
    """Class, side and angle heads of all decoder layers.

    The first layer predicts a plain box, the origin of every side distribution. Each layer
    then adds to the side logits of the previous one and corrects the previous angle, within a
    range that shrinks from layer to layer. The certainty of the distributions corrects the
    class scores.

    Args:
        num_layers (int): Decoder layers.
        channels (int): Query channels.
        num_classes (int): Object classes.
        side_intervals (int): Side bins minus one. Defaults to 32.
        side_upper (float): See :func:`side_bin_values`. Defaults to 0.5.
        side_scale (float): See :func:`side_bin_values`. Defaults to 4.0.
        angle_bins (int): Angle bins. Defaults to 36.
        angle_contraction (float): Shrinkage of the angle range per layer. Defaults to 1.5.
    """

    def __init__(
        self,
        num_layers: int,
        channels: int,
        num_classes: int,
        side_intervals: int = 32,
        side_upper: float = 0.5,
        side_scale: float = 4.0,
        angle_bins: int = 36,
        angle_contraction: float = 1.5,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.side_scale = side_scale
        self.angle_bins = angle_bins
        self.angle_contraction = angle_contraction
        self.register_buffer(
            'side_bins', side_bin_values(side_intervals, side_upper, side_scale), persistent=False
        )
        n_side = 4 * (side_intervals + 1)
        self.first_box = MLP(channels, channels, 4, 3).zero_last()
        self.sides = nn.ModuleList(
            MLP(channels, channels, n_side, 3).zero_last() for _ in range(num_layers)
        )
        self.angles = nn.ModuleList(
            MLP(channels, channels, angle_bins, 3).zero_last() for _ in range(num_layers)
        )
        # The original starts from equal logits, where the circular mean of the first layer is
        # undefined: random angles and gradients of about 1e7. Start from "no correction".
        nn.init.constant_(self.angles[0][-1].bias[:1], 1.0)
        self.classes = nn.ModuleList(nn.Linear(channels, num_classes) for _ in range(num_layers))
        for layer in self.classes:
            nn.init.constant_(layer.bias, bias_init_with_prob(0.01))
        # Score corrections. Sides: the 4 largest probabilities and their mean, per side.
        # Angle, last layer only: entropy of every layer and how elongated the box is.
        self.side_quality = nn.ModuleList(
            MLP(4 * 5, 64, 1, 2).zero_last() for _ in range(num_layers)
        )
        self.angle_quality = MLP(num_layers + 1, 16, 1, 2).zero_last()

    def _side_statistics(self, side_logits: Tensor) -> Tensor:
        top = side_logits.unflatten(-1, (4, -1)).softmax(-1).topk(4, dim=-1).values
        return torch.cat([top, top.mean(-1, keepdim=True)], dim=-1).flatten(-2)

    def _entropy(self, angle_logits: Tensor) -> Tensor:
        log_prob = angle_logits.detach().log_softmax(-1)
        return -(log_prob.exp() * log_prob).sum(-1, keepdim=True) / math.log(self.angle_bins)

    def forward(
        self, layer: int, query: Tensor, state: RefinementState
    ) -> tuple[LayerOutput, RefinementState, LayerOutput | None]:
        """Outputs of ``layer``, the state for the next one, and layer 0's plain output."""
        logits = self.classes[layer](query).float()
        angle_logits = self.angles[layer](query).float()
        angle_reference = state.boxes[..., 4:]
        angle = wrap_unit(
            angle_reference + decode_angle_delta(angle_logits, layer, self.angle_contraction)
        )
        plain, initial = None, state.initial
        if layer == 0:
            delta = self.first_box(query).float()
            xywh = (delta + inverse_sigmoid(state.boxes[..., :4])).sigmoid()
            boxes = torch.cat([xywh.clamp(BOX_EPS, 1 - BOX_EPS), angle], dim=-1)
            plain = LayerOutput(logits, boxes)
            initial = boxes.detach()

        side_logits = self.sides[layer](query + state.query).float() + state.side_logits
        boxes = sides_to_box(
            initial, decode_sides(side_logits, self.side_bins), angle, self.side_scale
        )
        scores = logits + self.side_quality[layer](self._side_statistics(side_logits)).float()
        entropies = (*state.entropies, self._entropy(angle_logits))
        if layer == self.num_layers - 1:
            size = boxes[..., 2:4].detach().abs().clamp(min=BOX_EPS)
            elongation = 1 - size.amin(-1, keepdim=True) / size.amax(-1, keepdim=True)
            scores = scores + self.angle_quality(torch.cat([*entropies, elongation], -1)).float()

        output = LayerOutput(scores, boxes, side_logits, initial, angle_logits, angle_reference)
        new_state = RefinementState(boxes.detach(), initial, side_logits, query.detach(), entropies)
        return output, new_state, plain
