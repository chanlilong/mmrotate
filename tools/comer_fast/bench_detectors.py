# Copyright (c) OpenMMLab. All rights reserved.
"""Training and inference time of whole detectors on the same real images.

The batches are read from the first config's datasets and kept in memory, so
every detector sees the same images and the data loader is not part of the
result. The training step is the configured one (preprocessing, loss, backward,
gradient clip, optimiser, EMA). Inference is ``test_step`` in bf16 autocast with
post-processing (NMS for the RTMDet heads), at batch 1 and at the training batch.

NMS time depends on the scores: give trained checkpoints (``config@checkpoint``)
for detectors with NMS::

    python tools/comer_fast/bench_detectors.py A.yaml@a.pth B.yaml --batch 8 --out bench.json
"""

import argparse
import json
import os.path as osp
import statistics
import time
from collections.abc import Callable

import torch
from mmengine.config import Config, DictAction
from mmengine.optim import build_optim_wrapper
from mmengine.runner import Runner, load_checkpoint

from mmrotate.registry import MODELS
from mmrotate.utils import register_all_modules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Training / inference time of detectors')
    parser.add_argument('configs', nargs='+', help='config or config@checkpoint')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--batches', type=int, default=6, help='distinct batches to cycle over')
    parser.add_argument('--iters', type=int, default=24, help='timed steps')
    parser.add_argument('--warmup', type=int, default=12)
    parser.add_argument('--out', help='optional JSON output')
    parser.add_argument(
        '--map-path', nargs='+', default=[], help='OLD=NEW prefixes of data and weight paths'
    )
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def map_paths(node: object, prefixes: list[tuple[str, str]]) -> object:
    if isinstance(node, dict):
        return {k: map_paths(v, prefixes) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return type(node)(map_paths(v, prefixes) for v in node)
    if isinstance(node, str):
        for old, new in prefixes:
            if node.startswith(old):
                return new + node[len(old) :]
    return node


def load_config(path: str, args: argparse.Namespace) -> Config:
    prefixes = [tuple(item.split('=', 1)) for item in args.map_path]
    cfg = Config(map_paths(Config.fromfile(path).to_dict(), prefixes))
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    return cfg


def read_batches(cfg: Config, key: str, batch: int, count: int) -> list[dict]:
    loader = cfg[key].copy()
    loader.update(batch_size=batch, num_workers=4, persistent_workers=False)
    data = iter(Runner.build_dataloader(loader, seed=0))
    return [next(data) for _ in range(count)]


def median_ms(
    step: Callable[[dict], object], batches: list[dict], args: argparse.Namespace
) -> float:
    times = []
    for i in range(args.warmup + args.iters):
        data = batches[i % len(batches)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        step(data)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return 1e3 * statistics.median(times[args.warmup :])


def bench(item: str, data: dict[str, list[dict]], args: argparse.Namespace) -> dict:
    path, _, checkpoint = item.partition('@')
    cfg = load_config(path, args)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = bool(cfg.env_cfg.get('cudnn_benchmark', False))
    model = MODELS.build(cfg.model)
    model.init_weights()
    if checkpoint:
        load_checkpoint(model, checkpoint, map_location='cpu', strict=True)
    model = model.cuda()
    result = dict(config=osp.splitext(osp.basename(path))[0], trained=bool(checkpoint))

    # Inference first: the training steps below change the weights.
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        torch.cuda.reset_peak_memory_stats()
        result['test_ms_b1'] = round(median_ms(model.test_step, data['test1'], args), 1)
        total = median_ms(model.test_step, data['testN'], args)
        result['test_ms_per_img_bN'] = round(total / args.batch, 1)
        result['test_GB'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)

    model.train()
    # Real gradients, but weights that stay those of the checkpoint.
    cfg.optim_wrapper.optimizer.lr = 0.0
    optim_wrapper = build_optim_wrapper(model, cfg.optim_wrapper)
    hook = next(h for h in cfg.custom_hooks if h['type'] == 'EMAHook')
    ema_cfg = {k: v for k, v in hook.items() if k not in ('type', 'priority', 'ema_type')}
    ema = MODELS.build(dict(ema_cfg, type=hook['ema_type']), default_args=dict(model=model))

    def train(batch: dict) -> None:
        model.train_step(batch, optim_wrapper)
        ema.update_parameters(model)

    torch.cuda.reset_peak_memory_stats()
    ms = median_ms(train, data['train'], args)
    result.update(
        train_ms=round(ms, 1),
        train_img_s=round(1e3 * args.batch / ms, 1),
        train_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1),
    )
    return result


def main() -> None:
    args = parse_args()
    register_all_modules()
    first = load_config(args.configs[0].partition('@')[0], args)
    data = dict(
        train=read_batches(first, 'train_dataloader', args.batch, args.batches),
        test1=read_batches(first, 'test_dataloader', 1, args.batches),
        testN=read_batches(first, 'test_dataloader', args.batch, args.batches),
    )
    gpu = torch.cuda.get_device_name()
    print(f'{gpu}, torch {torch.__version__}, batch {args.batch}', flush=True)
    results = []
    for item in args.configs:
        results.append(dict(bench(item, data, args), gpu=gpu, batch=args.batch))
        print(json.dumps(results[-1]), flush=True)
        torch.cuda.empty_cache()
        if args.out:
            with open(args.out, 'w') as f:
                json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
