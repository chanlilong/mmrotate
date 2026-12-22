# Copyright (c) OpenMMLab. All rights reserved.
"""Where a detector's training step goes: forward / checkpoint recompute / backward per module.

For every config the real training step (data preprocessor, loss, bf16
autocast, backward, AdamW, EMA) runs on synthetic batches and is reported two
ways:

* **timing**: median ``s/step``, ``img/s`` and peak memory without a profiler;
* **attribution**: one profiled step, where the GPU time of every operator is
  assigned to a module group and to one of three columns:

  - ``fwd``: the operator ran in the group's forward call;
  - ``recompute``: it ran in a forward call *during backward*, i.e. a gradient
    checkpoint rebuilding its activations;
  - ``bwd``: it ran inside an autograd node whose forward operator (matched by
    the autograd sequence number) belongs to the group.

  ``tools/cradio/bench_train_step.py`` reports "backward + optimiser + EMA" as
  one number; this splits it.

Groups: ``spm``, ``mrfp``, ``cti_tov``, ``cti_toc``, ``extra_cti``,
``vit_blocks``, ``backbone_other`` (rest of the backbone), ``neck``, ``head``,
``assign_loss``, and the phases ``optim``, ``ema`` and ``other``.

``--stub-backbone`` replaces the backbone by constant feature maps: the step
that is left (neck, head, assignment, loss, optimiser) is the floor that no
backbone change can go below::

    python tools/comer_fast/profile_step.py CONFIG [CONFIG ...] \\
        --batch 8 --size 800 --out work_dirs/comer_fast/profile.json
"""

import argparse
import bisect
import json
import os.path as osp
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable

import torch
import torch.utils.checkpoint as cp
from mmengine.config import Config, DictAction
from mmengine.optim import build_optim_wrapper
from torch import Tensor, nn
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function

from mmrotate.registry import MODELS
from mmrotate.utils import register_all_modules

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..', 'cradio'))
from bench_train_step import synthetic_batch  # noqa: E402

MODULE_GROUPS = (
    'spm',
    'mrfp',
    'cti_tov',
    'cti_toc',
    'extra_cti',
    'vit_blocks',
    'backbone_other',
    'neck',
    'head',
    'assign_loss',
)
PHASE_GROUPS = ('optim', 'ema', 'other')
COLUMNS = ('fwd', 'recompute', 'bwd')
# (regex on the module name, group); the first match wins.
PATTERNS = (
    (r'^backbone\.spm$', 'spm'),
    (r'^backbone\.interactions\.\d+\.mrfp$', 'mrfp'),
    (r'^backbone\.interactions\.\d+\.cti_tov$', 'cti_tov'),
    (r'^backbone\.interactions\.\d+\.cti_toc$', 'cti_toc'),
    (r'^backbone\.interactions\.\d+\.extra_CTIs\.\d+$', 'extra_cti'),
    (r'^backbone\.(.*\.)?blocks\.\d+$', 'vit_blocks'),
    (r'^backbone$', 'backbone_other'),
    (r'^neck$', 'neck'),
    (r'^bbox_head$', 'head'),
)
SCOPE = 'grp:'
PHASE = 'phase:'
EVALUATE = 'autograd::engine::evaluate_function'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Per-module split of the training step')
    parser.add_argument('configs', nargs='+')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--num-gts', type=int, default=100)
    parser.add_argument('--size', type=int, default=800)
    parser.add_argument(
        '--gt-size', type=float, nargs=2, default=(8.0, 64.0), help='min / max box side in px'
    )
    parser.add_argument('--iters', type=int, default=10, help='timed steps')
    parser.add_argument('--warmup', type=int, default=3, help='untimed steps')
    parser.add_argument('--no-ema', action='store_true', help='skip the EMA update')
    parser.add_argument('--no-attribution', action='store_true', help='timing only')
    parser.add_argument(
        '--stub-backbone', action='store_true', help='constant features instead of the backbone'
    )
    parser.add_argument('--tag', default='', help='suffix for the config name in the tables')
    parser.add_argument('--out', help='optional JSON output (a .md table is written next to it)')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def _group(name: str) -> str | None:
    for pattern, group in PATTERNS:
        if re.match(pattern, name):
            return group
    return None


class StubBackbone(nn.Module):
    """Constant feature maps with the channels / strides the neck expects."""

    def __init__(self, channels: list[int], strides: list[int]) -> None:
        super().__init__()
        self.channels = channels
        self.strides = strides
        self._feats: dict[tuple[int, int, int], tuple[Tensor, ...]] = {}

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        key = (x.shape[0], x.shape[2], x.shape[3])
        if key not in self._feats:
            gen = torch.Generator(device=x.device).manual_seed(0)
            self._feats[key] = tuple(
                torch.randn(
                    x.shape[0], c, x.shape[2] // s, x.shape[3] // s, device=x.device, generator=gen
                )
                for c, s in zip(self.channels, self.strides, strict=True)
            )
        return self._feats[key]


class Scopes:
    """Profiler scopes for the module groups, also inside checkpoint recomputes.

    Forward hooks open a ``grp:<group>`` scope around every group root. A
    gradient checkpoint calls its function a second time during backward, not
    through the group root, so ``torch.utils.checkpoint.checkpoint`` is wrapped
    to re-open the scope that was active when the checkpoint was created.
    """

    def __init__(self, model: nn.Module) -> None:
        self.stack: list[str] = []
        self.open: dict[int, list[record_function]] = defaultdict(list)
        for name, module in model.named_modules():
            group = _group(name)
            if group is not None:
                module.register_forward_pre_hook(self._enter(group))
                module.register_forward_hook(self._exit, always_call=True)
        vit = getattr(model.backbone, 'vit', None)
        if hasattr(vit, 'run_blocks'):  # a fused chain does not call the blocks' hooks
            vit.run_blocks = self.wrap('vit_blocks', vit.run_blocks)
        head = model.bbox_head
        head.loss_by_feat = self.wrap('assign_loss', head.loss_by_feat)
        self._checkpoint = cp.checkpoint
        cp.checkpoint = self._scoped_checkpoint

    def _enter(self, group: str) -> Callable[..., None]:
        def hook(module: nn.Module, *_: object) -> None:
            scope = record_function(SCOPE + group)
            scope.__enter__()
            self.open[id(module)].append(scope)
            self.stack.append(group)

        return hook

    def _exit(self, module: nn.Module, *_: object) -> None:
        self.stack.pop()
        self.open[id(module)].pop().__exit__(None, None, None)

    def wrap(self, group: str, fn: Callable[..., object]) -> Callable[..., object]:
        def wrapped(*args: object, **kwargs: object) -> object:
            self.stack.append(group)
            try:
                with record_function(SCOPE + group):
                    return fn(*args, **kwargs)
            finally:
                self.stack.pop()

        return wrapped

    def _scoped_checkpoint(
        self, function: Callable[..., object], *args: object, **kwargs: object
    ) -> object:
        if not self.stack:
            return self._checkpoint(function, *args, **kwargs)
        return self._checkpoint(self.wrap(self.stack[-1], function), *args, **kwargs)


def _phase(name: str, fn: Callable[..., object]) -> Callable[..., object]:
    def wrapped(*args: object, **kwargs: object) -> object:
        with record_function(PHASE + name):
            return fn(*args, **kwargs)

    return wrapped


class Timeline:
    """Innermost labelled interval at a point in time (intervals nest, never cross)."""

    def __init__(self, intervals: list[tuple[int, int, object]]) -> None:
        self.times: list[int] = []
        self.labels: list[object] = []
        stack: list[tuple[int, object]] = []
        for start, end, label in sorted(intervals, key=lambda i: (i[0], -i[1])):
            while stack and stack[-1][0] <= start:
                self._mark(stack.pop()[0], stack[-1][1] if stack else None)
            self._mark(start, label)
            stack.append((end, label))
        while stack:
            self._mark(stack.pop()[0], stack[-1][1] if stack else None)

    def _mark(self, t: int, label: object) -> None:
        self.times.append(t)
        self.labels.append(label)

    def at(self, t: int) -> object:
        i = bisect.bisect_right(self.times, t) - 1
        return self.labels[i] if i >= 0 else None


def _device_time(event: object) -> float:
    for attr in ('self_device_time_total', 'self_cuda_time_total'):
        if hasattr(event, attr):
            return float(getattr(event, attr))
    return 0.0


def attribute(events: list) -> dict[str, dict[str, float]]:
    """GPU time (ms) per group and column from the events of one profiled step."""
    cpu = [e for e in events if e.device_type == DeviceType.CPU]
    span = lambda e: (e.time_range.start, e.time_range.end)  # noqa: E731
    scopes = Timeline([(*span(e), e.name[len(SCOPE) :]) for e in cpu if e.name.startswith(SCOPE)])
    phases = Timeline([(*span(e), e.name[len(PHASE) :]) for e in cpu if e.name.startswith(PHASE)])
    nodes = [e for e in cpu if e.name.startswith(EVALUATE)]
    node_at = Timeline([(*span(e), e) for e in nodes])
    backward = [span(e) for e in cpu if e.name == PHASE + 'backward']
    bwd_start, bwd_end = backward[0] if backward else (0, 0)

    # Autograd sequence number (per forward thread) -> group of the forward operator.
    owner: dict[tuple[int, int], str] = {}
    for e in cpu:
        if e.sequence_nr >= 0 and not e.name.startswith(EVALUATE):
            group = scopes.at(e.time_range.start)
            if group is not None:
                owner.setdefault((e.sequence_nr, e.thread), group)

    out: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for e in cpu:
        ms = _device_time(e) / 1e3
        if ms <= 0:
            continue
        t = e.time_range.start
        group = scopes.at(t)
        if bwd_start <= t < bwd_end:
            node = node_at.at(t)
            # A scope opened after the autograd node started is a recompute.
            recompute = group is not None and (node is None or _scope_inside(scopes, t, node))
            if recompute:
                out[group]['recompute'] += ms
            elif node is not None:
                key = (node.sequence_nr, getattr(node, 'fwd_thread', node.thread))
                out[owner.get(key, 'other')]['bwd'] += ms
            else:
                out['other']['bwd'] += ms
        elif group is not None:
            out[group]['fwd'] += ms
        else:
            out[phases.at(t) or 'other']['fwd'] += ms
    return {g: dict(v) for g, v in out.items()}


def _scope_inside(scopes: Timeline, t: int, node: object) -> bool:
    """Whether the scope active at ``t`` was opened within the autograd node's own span."""
    i = bisect.bisect_right(scopes.times, t) - 1
    label = scopes.labels[i]
    while i > 0 and scopes.labels[i - 1] == label:
        i -= 1
    return scopes.times[i] >= node.time_range.start


class Subject:
    """One config: detector, optimiser wrapper and EMA, with profiler scopes."""

    def __init__(self, path: str, args: argparse.Namespace) -> None:
        cfg = Config.fromfile(path)
        if args.cfg_options:
            cfg.merge_from_dict(args.cfg_options)
        cfg.model.backbone.checkpoint = None
        cfg.optim_wrapper.optimizer.lr = 0.0
        torch.backends.cudnn.benchmark = bool(cfg.get('env_cfg', {}).get('cudnn_benchmark', False))
        self.name = osp.splitext(osp.basename(path))[0] + args.tag
        self.num_classes = cfg.model.bbox_head.num_classes
        if args.stub_backbone:
            self.name += ' (stub backbone)'
            channels = cfg.model.neck.in_channels
            strides = list(cfg.model.bbox_head.anchor_generator.strides)
            if isinstance(channels, int):  # single-map neck (ViTDet simple pyramid)
                channels, strides = [channels], [cfg.model.neck.get('in_stride', 16)]
            channels = list(channels)
            cfg.model.backbone = dict(type='mmdet.ResNet', depth=18)  # placeholder, replaced
            model = MODELS.build(cfg.model)
            model.backbone = StubBackbone(channels, strides)
            self.model = model.cuda()
        else:
            self.model = MODELS.build(cfg.model).cuda()
            self.model.init_weights()
        self.model.train()
        self.optim_wrapper = build_optim_wrapper(self.model, cfg.optim_wrapper)
        self.ema = None
        if not args.no_ema:
            for hook in cfg.get('custom_hooks', []):
                if hook['type'] == 'EMAHook':
                    ema_cfg = {k: v for k, v in hook.items() if k not in ('type', 'priority')}
                    ema_cfg['type'] = ema_cfg.pop('ema_type')
                    self.ema = MODELS.build(ema_cfg, default_args=dict(model=self.model))
        self.scopes = Scopes(self.model)
        wrapper = self.optim_wrapper
        wrapper.backward = _phase('backward', wrapper.backward)
        wrapper.step = _phase('optim', wrapper.step)
        self.params_m = sum(p.numel() for p in self.model.parameters() if p.requires_grad) / 1e6

    def step(self, data: dict) -> None:
        self.model.train_step(data, self.optim_wrapper)
        if self.ema is not None:
            with record_function(PHASE + 'ema'):
                self.ema.update_parameters(self.model)

    def measure(self, args: argparse.Namespace) -> dict:
        result = dict(
            config=self.name,
            batch=args.batch,
            size=args.size,
            num_gts=args.num_gts,
            trainable_M=round(self.params_m, 2),
        )
        data = synthetic_batch(
            args.batch, args.size, args.num_gts, args.gt_size, self.num_classes, seed=0
        )
        try:
            for _ in range(args.warmup):
                self.step(data)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(args.iters):
                start = time.perf_counter()
                self.step(data)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            peak = torch.cuda.max_memory_allocated()
            s_step = float(torch.tensor(times).median())
            result.update(
                s_step=round(s_step, 4),
                img_s=round(args.batch / s_step, 2),
                peak_GB=round(peak / 1e9, 2),
            )
            if not args.no_attribution:
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    self.step(data)
                    torch.cuda.synchronize()
                result['gpu_ms'] = attribute(list(prof.events()))
        except torch.OutOfMemoryError:
            self.optim_wrapper.zero_grad()
            torch.cuda.empty_cache()
            result['oom'] = True
        return result

    def close(self) -> None:
        cp.checkpoint = self.scopes._checkpoint


def markdown(results: list[dict]) -> str:
    lines = [
        '| config | batch | size | s/step | img/s | peak GB | trainable M |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in results:
        if r.get('oom'):
            lines.append(f'| {r["config"]} | {r["batch"]} | {r["size"]} | OOM | | | |')
            continue
        lines.append(
            f'| {r["config"]} | {r["batch"]} | {r["size"]} | {r["s_step"]:.3f} | '
            f'{r["img_s"]:.1f} | {r["peak_GB"]:.1f} | {r["trainable_M"]} |'
        )
    for r in results:
        gpu = r.get('gpu_ms')
        if not gpu:
            continue
        total = sum(sum(v.values()) for v in gpu.values())
        lines += [
            f'\n### {r["config"]}: GPU time of one step, ms (batch {r["batch"]}, {r["size"]}²)\n',
            '| group | fwd | recompute | bwd | total | share |',
            '|---|---:|---:|---:|---:|---:|',
        ]
        sums = dict.fromkeys(COLUMNS, 0.0)
        for group in (*MODULE_GROUPS, *PHASE_GROUPS):
            row = gpu.get(group)
            if not row:
                continue
            vals = [row.get(c, 0.0) for c in COLUMNS]
            for c, v in zip(COLUMNS, vals, strict=True):
                sums[c] += v
            lines.append(
                f'| {group} | '
                + ' | '.join(f'{v:.1f}' for v in vals)
                + f' | {sum(vals):.1f} | {100 * sum(vals) / total:.0f}% |'
            )
        lines.append(
            '| **all** | '
            + ' | '.join(f'{sums[c]:.1f}' for c in COLUMNS)
            + f' | {total:.1f} | 100% |'
        )
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    register_all_modules()
    print(f'{torch.cuda.get_device_name()}, torch {torch.__version__}', flush=True)
    results = []
    for path in args.configs:
        subject = Subject(path, args)
        results.append(subject.measure(args))
        print(json.dumps(results[-1]), flush=True)
        subject.close()
        del subject
        torch.cuda.empty_cache()
    md = markdown(results)
    print(md)
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)
        with open(osp.splitext(args.out)[0] + '.md', 'w') as f:
            f.write(md + '\n')


if __name__ == '__main__':
    main()
