# Copyright (c) OpenMMLab. All rights reserved.
"""Contrastive pre-training of any single-stage detector config, without writing a config.

The config is wrapped by :func:`mmrotate.roi_contrast.wrap_pretrain_config`: its model
becomes a ``RoIContrastDetector`` with a ``RoIEmbedHead``; the backbone, neck, head, data,
schedule and optimizer are untouched::

    python tools/roi_contrast/train.py configs/rotated_rtmdet/rotated_rtmdet_tiny-3x-dota.py \\
        --work-dir work_dirs/rtmdet_tiny_pretrain \\
        --embed-options out_channels=128 loss.lambda_sup=0.5 \\
        --cfg-options train_cfg.max_epochs=6

``--det-loss-weight 1`` trains the detector and the embedding together (keeps the
validation loop); the default 0 is pre-training. The wrapped config is dumped into the work
dir, so the checkpoint can be tested, fine-tuned or served with it.
"""

from __future__ import annotations

import argparse
import os.path as osp

from mmengine.config import Config, DictAction
from mmengine.runner import Runner

from mmrotate.roi_contrast import wrap_pretrain_config
from mmrotate.utils import register_all_modules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('config', help='a single-stage detector config')
    parser.add_argument('--work-dir', help='default: work_dirs/<config stem>_roi-contrast')
    parser.add_argument('--det-loss-weight', type=float, default=0.0)
    parser.add_argument(
        '--embed-options',
        nargs='+',
        action=DictAction,
        help='RoIEmbedHead settings as key=value (dotted keys reach into roi, sampling, '
        'views, loss and memory)',
    )
    parser.add_argument('--load-from', help='checkpoint to start from')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def nested(options: dict | None) -> dict:
    """``{'loss.lambda_sup': 0.5}`` -> ``{'loss': {'lambda_sup': 0.5}}``."""
    out: dict = {}
    for key, value in (options or {}).items():
        node = out
        *parents, leaf = key.split('.')
        for name in parents:
            node = node.setdefault(name, {})
        node[leaf] = value
    return out


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config.fromfile(args.config)
    wrap_pretrain_config(cfg, nested(args.embed_options), args.det_loss_weight)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    stem = osp.splitext(osp.basename(args.config))[0]
    cfg.work_dir = args.work_dir or osp.join('work_dirs', f'{stem}_roi-contrast')
    if args.load_from:
        cfg.load_from = args.load_from
    cfg.resume = args.resume
    return cfg


def main() -> None:
    args = parse_args()
    register_all_modules(init_default_scope=False)
    Runner.from_cfg(build_config(args)).train()


if __name__ == '__main__':
    main()
