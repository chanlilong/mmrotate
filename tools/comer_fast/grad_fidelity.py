# Copyright (c) OpenMMLab. All rights reserved.
"""How close is the straight-through ViT backward to the exact gradient?

Loads a ViT-CoMer detector (optionally a trained checkpoint), and on real
training batches computes the loss gradient twice with the same weights, batch
and random state: once backpropagating through the ViT blocks, once with
``vit_backward='identity'`` (``vit_exact_last`` blocks per stage kept exact).
The forward pass is the same in both, so only the gradients differ.

Reports, per parameter group, the cosine similarity between the two gradients
and the ratio of their norms (approximate / exact), averaged over the batches::

    python tools/comer_fast/grad_fidelity.py CONFIG --checkpoint epoch_6.pth \\
        --data-root /data/soda-a/split_800/ --batches 8 --exact-last 0 1
"""

import argparse
import json
import re
from collections import defaultdict

import torch
from mmengine.config import Config, DictAction
from mmengine.runner import Runner, load_checkpoint
from torch import Tensor, nn

from mmrotate.registry import MODELS
from mmrotate.utils import register_all_modules

GROUPS = (
    (r'^backbone\.spm\.', 'spm'),
    (r'^backbone\.level_embed', 'spm'),
    (r'^backbone\.interactions\.(\d)\.mrfp\.', 'mrfp{}'),
    (r'^backbone\.interactions\.(\d)\.cti_tov\.', 'cti_tov{}'),
    (r'^backbone\.interactions\.(\d)\.cti_toc\.', 'cti_toc{}'),
    (r'^backbone\.interactions\.\d\.extra_CTIs\.', 'extra_cti'),
    (r'^backbone\.', 'backbone_out'),
    (r'^neck\.', 'neck'),
    (r'^bbox_head\.', 'head'),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Straight-through vs exact ViT backward')
    parser.add_argument('config')
    parser.add_argument('--checkpoint', help='trained detector; default: initial weights')
    parser.add_argument('--data-root', help='overrides the dataset root of the config')
    parser.add_argument('--batches', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--exact-last', type=int, nargs='+', default=[0])
    parser.add_argument('--out', help='optional JSON output')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def _group(name: str) -> str:
    for pattern, group in GROUPS:
        m = re.match(pattern, name)
        if m:
            return group.format(*m.groups())
    return 'other'


def gradients(model: nn.Module, data: dict, seed: int) -> dict[str, Tensor]:
    """Loss gradients of the trainable parameters (bf16 autocast, fixed random state)."""
    torch.manual_seed(seed)
    model.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        batch = model.data_preprocessor(data, True)
        losses = model(**batch, mode='loss')
    loss, _ = model.parse_losses(losses)
    loss.backward()
    return {
        n: p.grad.detach().float().flatten().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }


def compare(exact: dict[str, Tensor], approx: dict[str, Tensor]) -> dict[str, tuple[float, float]]:
    """``{group: (cosine, norm ratio)}``, with every group's gradients concatenated."""
    parts: dict[str, list[tuple[Tensor, Tensor]]] = defaultdict(list)
    for name, g in exact.items():
        pair = (g, approx.get(name, torch.zeros_like(g)))
        parts[_group(name)].append(pair)
        parts['all'].append(pair)
        if name.startswith('backbone.'):
            parts['backbone'].append(pair)
    out = {}
    for group, pairs in parts.items():
        a = torch.cat([p[0] for p in pairs]).double()
        b = torch.cat([p[1] for p in pairs]).double()
        na, nb = a.norm(), b.norm()
        out[group] = (float(a @ b / (na * nb).clamp_min(1e-30)), float(nb / na.clamp_min(1e-30)))
    return out


def main() -> None:
    args = parse_args()
    register_all_modules()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    if args.data_root:
        cfg.train_dataloader.dataset.data_root = args.data_root
    cfg.train_dataloader.update(batch_size=args.batch_size, num_workers=2)
    cfg.train_dataloader.persistent_workers = False
    cfg.model.backbone.type = cfg.model.backbone.type.replace('CoMer', 'CoMerFast').replace(
        'FastFast', 'Fast'
    )
    model = MODELS.build(cfg.model).cuda()
    model.init_weights()
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    model.train()
    loader = Runner.build_dataloader(cfg.train_dataloader, seed=0)

    stats: dict[int, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for i, data in enumerate(loader):
        if i == args.batches:
            break
        model.backbone.vit_backward = 'exact'
        exact = gradients(model, data, seed=i)
        for k in args.exact_last:
            model.backbone.vit_backward = 'identity'
            model.backbone.vit_exact_last = k
            for group, value in compare(exact, gradients(model, data, seed=i)).items():
                stats[k][group].append(value)
        print(f'batch {i} done', flush=True)

    result = {}
    for k, groups in stats.items():
        print(f'\n### vit_exact_last = {k} ({args.checkpoint or "initial weights"})\n')
        print('| parameters | cosine | norm ratio (approx / exact) |\n|---|---:|---:|')
        result[k] = {}
        for group in sorted(groups):
            cos, ratio = (float(torch.tensor(v).mean()) for v in zip(*groups[group], strict=True))
            result[k][group] = dict(cosine=round(cos, 4), norm_ratio=round(ratio, 4))
            print(f'| {group} | {cos:.3f} | {ratio:.3f} |')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
