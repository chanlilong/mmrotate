# Copyright (c) OpenMMLab. All rights reserved.
"""Run a few training iterations of an RLHF arm on a small machine.

Takes a real arm config from configs/soda_dinov3_rlhf/ and only swaps what a laptop
lacks: backbone weights (random init), the SODA-A train split (any local DOTA-format
split stands in for it), batch size, AMP and validation. The loss code that runs is the
arm's own. It checks that training runs, not that anything is learned::

    python tools/rlhf/smoke_train.py configs/soda_dinov3_rlhf/p1_dpo.yaml \
        --data-root ~/datasets/soda-a/split_800 --pref data/rlhf/pref.json \
        --load-from work_dirs/rlhf_smoke/b0_reference/iter_200.pth
"""

from __future__ import annotations

import argparse
import json
import math
import os.path as osp

from mmengine.config import Config
from mmengine.runner import Runner

from mmrotate.utils import register_all_modules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('config')
    parser.add_argument(
        '--data-root', required=True, help='folder holding <split>/{images,annfiles}'
    )
    parser.add_argument('--split', default='val', help='local split standing in for train')
    parser.add_argument('--pref', default='data/rlhf/pref.json', help='preference JSON')
    parser.add_argument('--load-from', help='SFT checkpoint: student init and reference')
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--work-dir')
    return parser.parse_args()


def localise(cfg: Config, args: argparse.Namespace) -> Config:
    """Apply the small-machine overrides to an arm config."""
    data_root = osp.expanduser(args.data_root)
    split = dict(
        data_root=data_root,
        ann_file=f'{args.split}/annfiles/',
        data_prefix=dict(img_path=f'{args.split}/images/'),
    )
    cfg.model.backbone.checkpoint = None  # random init
    loader = cfg.train_dataloader
    if cfg.model.type == 'PrefRTMDet':
        with open(args.pref) as f:
            scenes = sorted(
                {r['file_name'].split('__')[0] + '__' for r in json.load(f)['data_list']}
            )
        sft, pref = loader.dataset.datasets
        # The feedback tiles must not double as "original" training images.
        sft.update(type='HoldoutDOTADataset', exclude_img_prefixes=scenes, **split)
        pref.update(
            ann_file=osp.abspath(args.pref),
            data_prefix=dict(img_path=osp.join(data_root, args.split, 'images/')),
        )
        loader.sampler.batch_size = args.batch_size
        cfg.model.ref_ckpt = args.load_from
        assert args.batch_size >= 2, 'a batch needs one image of each source'
    else:
        loader.dataset.update(**split)
    cfg.load_from = args.load_from
    loader.update(batch_size=args.batch_size, num_workers=2, persistent_workers=False)

    cfg.train_cfg = dict(type='IterBasedTrainLoop', max_iters=args.iters, val_interval=args.iters)
    for key in ('val_cfg', 'val_dataloader', 'val_evaluator'):
        cfg[key] = None
    for key in ('test_cfg', 'test_dataloader', 'test_evaluator'):
        cfg[key] = None
    cfg.param_scheduler = [
        dict(type='LinearLR', start_factor=0.1, by_epoch=False, begin=0, end=args.iters)
    ]
    wrapper = cfg.optim_wrapper
    cfg.optim_wrapper = dict(  # fp32: small GPUs have no bf16
        type='OptimWrapper',
        optimizer=wrapper.optimizer,
        paramwise_cfg=wrapper.get('paramwise_cfg'),
        clip_grad=wrapper.get('clip_grad'),
    )
    cfg.default_hooks.logger = dict(type='LoggerHook', interval=5)
    cfg.default_hooks.checkpoint = dict(
        type='CheckpointHook', by_epoch=False, interval=args.iters, max_keep_ckpts=1
    )
    cfg.log_processor = dict(type='LogProcessor', window_size=5, by_epoch=False)
    cfg.env_cfg.cudnn_benchmark = False
    name = osp.splitext(osp.basename(args.config))[0]
    cfg.work_dir = args.work_dir or osp.join('work_dirs', 'rlhf_smoke', name)
    return cfg


def main() -> None:
    args = parse_args()
    register_all_modules(init_default_scope=False)
    cfg = localise(Config.fromfile(args.config), args)
    runner = Runner.from_cfg(cfg)
    runner.train()

    scalars = runner.message_hub.log_scalars
    report = {
        key.removeprefix('train/'): float(buf.current())
        for key, buf in scalars.items()
        if key.startswith('train/') and ('loss' in key or 'pref' in key)
    }
    print('smoke result:', json.dumps(report, sort_keys=True))
    bad = [k for k, v in report.items() if not math.isfinite(v)]
    if bad:
        raise SystemExit(f'non-finite values: {bad}')
    objective = cfg.model.bbox_head.get('pref', {}).get('objective', 'none')
    if objective != 'none' and not any(k.startswith('loss_pref') for k in report):
        raise SystemExit(f'objective {objective!r} logged no loss_pref*')


if __name__ == '__main__':
    main()
