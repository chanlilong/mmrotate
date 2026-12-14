# Copyright (c) OpenMMLab. All rights reserved.
"""How many channels do the frozen ViT tokens need? PCA of C-RADIOv4 features.

The narrow CoMer adapter (``adapter_dim``, see
``mmrotate/models/backbones/comer_fast/COMER_FAST.md``) projects the ViT
tokens to ``d`` channels with one linear layer at the patch embedding and
after every interaction stage. This tool measures, on real images, how much
of the token variance the best rank-``d`` linear projection (PCA) keeps at
each of those points.

For every stage output it accumulates the token covariance (float64) over
random crops and reports:

* ``var@d``: fraction of the total variance in the top ``d`` principal
  components, on raw tokens (what a linear layer sees) and on tokens with
  every channel standardised (so a few large-norm channels cannot dominate);
* ``eff_rank``: the participation ratio ``(sum l)^2 / sum l^2`` of the
  eigenvalues ``l``.

PCA keeps the most variance, not the most task information, so this is a
proxy: a learned projection can do better on what the detector needs.

Example::

    python tools/comer_fast/feature_rank.py /mnt/4TB/weights/nvidia/C-RADIOv4-H \\
        --arch vit_h --images /mnt/4TB/Datasets/dota/images/images --crops 200 \\
        --out work_dirs/comer_fast/rank_h.json
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor

from mmrotate.models.backbones.cradiov4.cradiov4 import load_radio_weights
from mmrotate.models.backbones.cradiov4.radio_vit import RADIOVisionTransformer
from mmrotate.models.backbones.cradiov4.vit_comer import split_stages

DIMS = (128, 256, 384, 512, 768)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('checkpoint', help='HF C-RADIO directory or weights file')
    parser.add_argument('--arch', default='vit_h', choices=('vit_h', 'vit_so400m'))
    parser.add_argument('--images', required=True, help='folder of images (searched recursively)')
    parser.add_argument('--crops', type=int, default=200, help='number of random crops')
    parser.add_argument('--size', type=int, default=1024, help='crop size in pixels')
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', help='optional JSON output (a .md table is written next to it)')
    return parser.parse_args()


def random_crops(folder: str, n: int, size: int, seed: int) -> list[np.ndarray]:
    """``n`` RGB crops of ``size`` x ``size`` from images at least that large."""
    exts = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
    paths = sorted(p for p in Path(folder).rglob('*') if p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f'No images under {folder}')
    rng = random.Random(seed)
    crops: list[np.ndarray] = []
    order = paths * (n // len(paths) + 1)
    rng.shuffle(order)
    for path in order:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None or min(img.shape[:2]) < size:
            continue
        y = rng.randrange(img.shape[0] - size + 1)
        x = rng.randrange(img.shape[1] - size + 1)
        crops.append(cv2.cvtColor(img[y : y + size, x : x + size], cv2.COLOR_BGR2RGB))
        if len(crops) == n:
            return crops
    raise ValueError(f'Only {len(crops)} images under {folder} are at least {size} px')


class Moments:
    """Running sums for the token covariance of one feature point."""

    def __init__(self, dim: int, device: torch.device) -> None:
        self.n = 0
        self.s = torch.zeros(dim, dtype=torch.float64, device=device)
        self.ss = torch.zeros(dim, dim, dtype=torch.float64, device=device)

    def add(self, tokens: Tensor) -> None:
        t = tokens.reshape(-1, tokens.shape[-1]).double()
        self.n += t.shape[0]
        self.s += t.sum(0)
        self.ss += t.T @ t

    def covariance(self) -> Tensor:
        mean = self.s / self.n
        return self.ss / self.n - torch.outer(mean, mean)


def spectrum_stats(cov: Tensor) -> dict[str, float]:
    eig = torch.linalg.eigvalsh(cov).flip(0).clamp_min(0)
    frac = eig.cumsum(0) / eig.sum()
    stats = {f'var@{d}': float(frac[d - 1]) for d in DIMS if d <= len(eig)}
    stats['eff_rank'] = float(eig.sum() ** 2 / (eig**2).sum())
    return stats


def correlation(cov: Tensor) -> Tensor:
    std = cov.diagonal().clamp_min(1e-12).sqrt()
    return cov / torch.outer(std, std)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vit = RADIOVisionTransformer(arch=args.arch, normalize_input=True)
    load_radio_weights(vit, args.checkpoint)
    vit = vit.to(device).eval()
    stages = split_stages(len(vit.blocks))
    points = ['patch_embed'] + [f'stage{i + 1} (block {end})' for i, (_, end) in enumerate(stages)]
    moments = [Moments(vit.embed_dim, device) for _ in points]

    crops = random_crops(args.images, args.crops, args.size, args.seed)
    skip = vit.num_skip
    for i in range(0, len(crops), args.batch):
        batch = np.stack(crops[i : i + args.batch])
        x = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float() / 255.0
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            tokens, _, _ = vit.patch_embed(x)
            moments[0].add(tokens[:, skip:].float())
            for k, (start, end) in enumerate(stages):
                tokens = vit.run_blocks(tokens, start, end)
                moments[k + 1].add(tokens[:, skip:].float())

    rows = []
    for name, m in zip(points, moments, strict=True):
        cov = m.covariance()
        rows.append(
            dict(point=name, raw=spectrum_stats(cov), standardised=spectrum_stats(correlation(cov)))
        )
    result = dict(
        checkpoint=args.checkpoint,
        arch=args.arch,
        embed_dim=vit.embed_dim,
        crops=len(crops),
        size=args.size,
        tokens_per_point=moments[0].n,
        rows=rows,
    )

    dims = [d for d in DIMS if d <= vit.embed_dim]
    header = '| point | ' + ' | '.join(f'var@{d}' for d in dims) + ' | eff. rank |'
    lines = [header, '|---|' + '---:|' * (len(dims) + 1)]
    for row in rows:
        for kind in ('raw', 'standardised'):
            s = row[kind]
            cells = ' | '.join(f'{100 * s[f"var@{d}"]:.1f}' for d in dims)
            lines.append(f'| {row["point"]}, {kind} | {cells} | {s["eff_rank"]:.0f} |')
    table = '\n'.join(lines)
    print(json.dumps(result))
    print(table)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        out.with_suffix('.md').write_text(table + '\n')


if __name__ == '__main__':
    main()
