# Copyright (c) OpenMMLab. All rights reserved.
"""The second view of a batch, made on the GPU from the batch the pipeline delivered.

Nothing is asked of the dataset pipeline, so any detection config gets a second view: a
quarter turn, a flip and a zoom (one affine resampling; boxes follow exactly), then
brightness, contrast, gamma, blur, noise and optionally speckle.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def random_similarity(
    batch: int,
    hw: tuple[int, int],
    rot90: bool,
    flip: bool,
    scale: tuple[float, float],
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> Tensor:
    """``[B, 2, 2]`` matrices ``A`` of the map ``p' = A (p - c) + c`` about the image centre.

    ``A`` is a zoom times a quarter turn times an optional mirror. Quarter turns that swap
    the sides are only drawn for square images.
    """
    h, w = hw

    def rand(n: int) -> Tensor:
        return torch.rand(n, generator=generator, device=device)

    if rot90:
        k = torch.floor(rand(batch) * 4).long() % 4
        if h != w:
            k = k - k % 2  # 0 or 180 degrees
    else:
        k = torch.zeros(batch, dtype=torch.long, device=device)
    cos = torch.tensor([1.0, 0.0, -1.0, 0.0], device=device)[k]
    sin = torch.tensor([0.0, 1.0, 0.0, -1.0], device=device)[k]
    mirror = torch.where(rand(batch) < 0.5, -1.0, 1.0) if flip else torch.ones(batch, device=device)
    lo, hi = scale
    zoom = lo + rand(batch) * (hi - lo)
    # R @ diag(mirror, 1), times the zoom.
    a = torch.stack(
        [torch.stack([cos * mirror, -sin], dim=1), torch.stack([sin * mirror, cos], dim=1)], dim=1
    )
    return a * zoom[:, None, None]


def warp_images(images: Tensor, mats: Tensor) -> Tensor:
    """Resample ``[B, C, H, W]`` under ``p' = A (p - c) + c`` (zeros where nothing maps)."""
    h, w = images.shape[-2:]
    half = torch.tensor([w / 2.0, h / 2.0], device=images.device)
    # Output position -> input position, both in grid_sample's normalised coordinates.
    inv = torch.linalg.inv(mats.double()).to(images.dtype)
    m = inv * half[None, None, :] / half[None, :, None]
    theta = torch.cat([m, m.new_zeros(len(m), 2, 1)], dim=2)
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    return F.grid_sample(images, grid, mode='bilinear', padding_mode='zeros', align_corners=False)


def warp_rboxes(boxes: Tensor, mat: Tensor, hw: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """``[N, 5]`` boxes of one image under its matrix -> ``(boxes, centre still inside)``."""
    h, w = hw
    centre = boxes.new_tensor([w / 2.0, h / 2.0])
    mat = mat.to(boxes.dtype)
    zoom = torch.linalg.det(mat).abs().sqrt()
    ctr = (boxes[:, :2] - centre) @ mat.T + centre
    direction = torch.stack([torch.cos(boxes[:, 4]), torch.sin(boxes[:, 4])], dim=1) @ mat.T
    angle = torch.atan2(direction[:, 1], direction[:, 0])
    out = torch.cat([ctr, boxes[:, 2:4] * zoom, angle[:, None]], dim=1)
    inside = (ctr[:, 0] >= 0) & (ctr[:, 0] < w) & (ctr[:, 1] >= 0) & (ctr[:, 1] < h)
    return out, inside


class BatchViewAugment(nn.Module):
    """Makes the second view of a batch.

    Args:
        rot90: Draw a quarter turn (0 / 90 / 180 / 270 degrees; 0 / 180 for non-square).
        flip: Draw a mirror.
        scale: Zoom range about the image centre; ``(1, 1)`` turns it off.
        brightness, contrast, gamma: Half-widths of the random factors around 1.
        blur_prob: Share of images blurred with a 3 x 3 Gaussian (sigma 0.3 to 1).
        noise_std: Largest additive Gaussian noise, in ``[0, 1]`` intensity.
        noise_prob: Share of images that get the noise.
        speckle_prob: Share of images multiplied by gamma speckle (SAR); 0 for optical.
        speckle_looks: Number of looks of the speckle (its variance is ``1 / looks``).
    """

    def __init__(
        self,
        rot90: bool = True,
        flip: bool = True,
        scale: Sequence[float] = (0.8, 1.25),
        brightness: float = 0.2,
        contrast: float = 0.2,
        gamma: float = 0.2,
        blur_prob: float = 0.3,
        noise_std: float = 0.02,
        noise_prob: float = 0.3,
        speckle_prob: float = 0.0,
        speckle_looks: float = 4.0,
    ) -> None:
        super().__init__()
        self.rot90 = rot90
        self.flip = flip
        self.scale = (float(scale[0]), float(scale[1]))
        self.brightness = brightness
        self.contrast = contrast
        self.gamma = gamma
        self.blur_prob = blur_prob
        self.noise_std = noise_std
        self.noise_prob = noise_prob
        self.speckle_prob = speckle_prob
        self.speckle_looks = speckle_looks

    def photometric(self, x: Tensor) -> Tensor:
        """``[B, C, H, W]`` in ``[0, 1]`` -> the same, recoloured."""
        b = x.shape[0]

        def factor(width: float) -> Tensor:
            return 1 + (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1) * width

        def chosen(prob: float) -> Tensor:
            return torch.rand(b, device=x.device) < prob

        if self.speckle_prob > 0:
            looks = torch.tensor(float(self.speckle_looks), device=x.device)
            noise = torch.distributions.Gamma(looks, looks).sample(x[:, :1].shape)
            x = torch.where(chosen(self.speckle_prob)[:, None, None, None], x * noise, x)
        if self.contrast > 0:
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) * factor(self.contrast) + mean
        if self.brightness > 0:
            x = x * factor(self.brightness)
        x = x.clamp(0, 1)
        if self.gamma > 0:
            x = x.clamp_min(1e-4) ** factor(self.gamma)
        if self.blur_prob > 0:
            pick = chosen(self.blur_prob)
            if pick.any():
                sigma = 0.3 + torch.rand(1, device=x.device) * 0.7
                k = torch.exp(-(torch.arange(-1, 2, device=x.device) ** 2) / (2 * sigma**2))
                k = k / k.sum()
                kernel = (k[:, None] * k[None, :]).expand(x.shape[1], 1, 3, 3).contiguous()
                blurred = F.conv2d(
                    F.pad(x[pick], (1, 1, 1, 1), mode='replicate'), kernel, groups=x.shape[1]
                )
                x = x.clone()
                x[pick] = blurred
        if self.noise_std > 0 and self.noise_prob > 0:
            std = torch.rand(b, 1, 1, 1, device=x.device) * self.noise_std
            std = std * chosen(self.noise_prob)[:, None, None, None]
            x = x + torch.randn_like(x) * std
        return x.clamp(0, 1)

    @torch.no_grad()
    def forward(
        self,
        inputs: Tensor,
        boxes: Sequence[Tensor],
        mean: Tensor | None = None,
        std: Tensor | None = None,
    ) -> tuple[Tensor, list[Tensor], list[Tensor]]:
        """``(view, its boxes per image, which boxes are still in the image)``.

        ``inputs`` is the batch after the data preprocessor; ``mean`` / ``std`` are its
        normalisation in 0-255 units (None: the batch is 0-255 as it is).
        """
        b, c, h, w = inputs.shape
        mats = random_similarity(b, (h, w), self.rot90, self.flip, self.scale, inputs.device)
        # Full precision: the caller may be inside an autocast block.
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            x = inputs.float()
            if mean is None or std is None:
                mean = x.new_zeros(1, c, 1, 1)
                std = x.new_ones(1, c, 1, 1)
            mean = mean.reshape(1, -1, 1, 1).to(x)
            std = std.reshape(1, -1, 1, 1).to(x)
            # Warp in normalised space: what falls outside is 0 there, the mean colour.
            x = warp_images(x, mats)
            x = self.photometric(((x * std + mean) / 255.0).clamp(0, 1))
            x = (x * 255.0 - mean) / std
        out_boxes, inside = [], []
        for i, per_image in enumerate(boxes):
            warped, keep = warp_rboxes(per_image, mats[i], (h, w))
            out_boxes.append(warped)
            inside.append(keep)
        return x.to(inputs.dtype), out_boxes, inside
