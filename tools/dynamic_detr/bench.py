# Copyright (c) OpenMMLab. All rights reserved.
"""Speed and memory of Dynamic DETR's Triton kernels, forward + backward.

Compares, with the old and new variants timed in turn so that a busy GPU affects all of them:

* ``ops``: one deformable convolution per map against the operation that shares their offsets, at
  every pyramid level; the dynamic convolution in PyTorch against Triton;
* ``chunks``: both Triton operations for several chunk sizes (``CHUNK_BYTES``);
* ``modules``: one encoder layer and one decoder stage;
* ``step``: the whole training step of a config on synthetic batches (random weights, the
  config's optimiser, autocast, EMA and checkpointing)::

    python tools/dynamic_detr/bench.py --batch 8 --dtype bf16
    python tools/dynamic_detr/bench.py --batch 1 --dtype fp32 --parts ops modules
"""

import argparse
import statistics
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partialmethod
from pathlib import Path

import torch
from mmengine.config import DictAction
from torch import Tensor, nn

from mmrotate.models.dense_heads.dynamic_detr.decoder import DynamicConv, DynamicDecoderStage
from mmrotate.models.dense_heads.dynamic_detr.encoder import DynamicEncoderLayer
from mmrotate.models.dense_heads.dynamic_detr.roi_pool import MultiLevelRotatedRoIPool
from mmrotate.models.layers.deform_conv_triton import (
    deform_conv2d_triton,
    shared,
    shared_deform_conv2d_triton,
)
from mmrotate.models.layers.dynamic_conv_triton import function as dynamic_conv

CONFIG = (
    'configs/dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-q1000-nwd-dsl-rka-mink3-6e-soda.yaml'  # noqa: E501
)
STRIDES = (4, 8, 16, 32)
DTYPES = {'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Benchmark the Dynamic DETR kernels')
    parser.add_argument('--parts', nargs='+', default=['ops', 'chunks', 'modules', 'step'])
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--size', type=int, default=800, help='image side in pixels')
    parser.add_argument('--queries', type=int, default=1000)
    parser.add_argument('--channels', type=int, default=256)
    parser.add_argument('--dtype', choices=DTYPES, default='bf16')
    parser.add_argument('--rounds', type=int, default=15)
    parser.add_argument('--chunk-mb', type=int, nargs='+', default=[0, 8, 16, 32, 64, 128])
    parser.add_argument('--config', default=CONFIG, help='for the step part')
    parser.add_argument('--num-gts', type=int, default=200)
    parser.add_argument('--cfg-options', nargs='+', action=DictAction, help='for the step part')
    return parser.parse_args()


def compare(fns: dict[str, Callable[[], object]], rounds: int) -> dict[str, tuple[float, float]]:
    """``(median ms, peak GiB allocated, inputs and weights included)`` of every function."""
    peaks = {}
    for name, fn in fns.items():
        fn()  # compile and autotune
        fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        fn()
        peaks[name] = torch.cuda.max_memory_allocated() / 2**30
    times: dict[str, list[float]] = {name: [] for name in fns}
    for _ in range(rounds):
        for name, fn in fns.items():
            torch.cuda.synchronize()
            start = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - start) * 1e3)
    return {name: (statistics.median(t), peaks[name]) for name, t in times.items()}


def report(title: str, results: dict[str, tuple[float, float]]) -> None:
    """One table row per variant; the first one is the reference."""
    base = next(iter(results.values()))[0]
    for name, (ms, peak) in results.items():
        print(f'| {title} | {name} | {ms:.1f} | {base / ms:.2f}x | {peak:.2f} |', flush=True)


def header(title: str) -> None:
    print(f'\n## {title}\n\n| what | variant | ms | speed-up | peak GiB |\n|---|---|---|---|---|')


def training_step(
    run: Callable[[], list[Tensor]], inputs: list[Tensor], dtype: torch.dtype
) -> Callable[[], None]:
    """Forward under autocast and backward to ``inputs``; nothing accumulates."""

    def step() -> None:
        with torch.autocast('cuda', dtype, enabled=dtype != torch.float32):
            outs = run()
        torch.autograd.grad(outs, inputs, [torch.ones_like(o) for o in outs])

    return step


def feature(args: argparse.Namespace, stride: int, dtype: torch.dtype) -> Tensor:
    side = args.size // stride
    shape = (args.batch, args.channels, side, side)
    return torch.randn(shape, device='cuda', dtype=dtype).requires_grad_()


def deform_inputs(args: argparse.Namespace, level: int, dtype: torch.dtype) -> list[Tensor]:
    """``[offset, mask, *maps, *weights]`` of one pyramid level of the encoder."""
    side = args.size // STRIDES[level]
    num = 3 - (level == 0) - (level == len(STRIDES) - 1)
    offset = torch.randn(args.batch, 18, side, side, device='cuda', dtype=dtype)
    mask = torch.rand(args.batch, 9, side, side, device='cuda', dtype=dtype)
    weight = torch.randn(num, args.channels, args.channels, 3, 3, device='cuda') * 0.01
    maps = [feature(args, STRIDES[level], dtype) for _ in range(num)]
    return [offset.requires_grad_(), mask.requires_grad_(), *maps,
            *(w.clone().requires_grad_() for w in weight)]  # fmt: skip


def deform_steps(inputs: list[Tensor], dtype: torch.dtype) -> dict[str, Callable[[], None]]:
    offset, mask, *rest = inputs
    n = len(rest) // 2
    xs, weights = rest[:n], rest[n:]
    return {
        'separate': training_step(
            lambda: [deform_conv2d_triton(x, offset, mask, w) for x, w in zip(xs, weights)],  # noqa: B905
            inputs,
            dtype,
        ),
        'shared': training_step(
            lambda: shared_deform_conv2d_triton(xs, offset, mask, weights), inputs, dtype
        ),
    }


def conv_steps(args: argparse.Namespace, dtype: torch.dtype) -> dict[str, Callable[[], None]]:
    """The dynamic convolution: PyTorch, Triton, and Triton without kept filters."""
    shape = (args.batch, args.queries, args.channels)
    query = torch.randn(shape, device='cuda').requires_grad_()
    bins = torch.randn(args.batch * args.queries, 49, args.channels, device='cuda')
    bins.requires_grad_()
    layer = DynamicConv(args.channels, 7).cuda()
    inputs = [bins, query, *layer.parameters()]

    def run(backend: str, keep: bool) -> Callable[[], list[Tensor]]:
        def forward() -> list[Tensor]:
            layer.backend, layer.keep_filters = backend, keep
            return [layer(bins, query)]

        return forward

    return {
        'torch': training_step(run('torch', True), inputs, dtype),
        'triton': training_step(run('triton', True), inputs, dtype),
        'triton, filters not kept': training_step(run('triton', False), inputs, dtype),
    }


def bench_ops(args: argparse.Namespace, dtype: torch.dtype) -> None:
    header('Operations')
    for level, stride in enumerate(STRIDES):
        steps = deform_steps(deform_inputs(args, level, dtype), dtype)
        report(f'deformable convs, stride {stride}', compare(steps, args.rounds))
        del steps
        torch.cuda.empty_cache()
    report('DynamicConv', compare(conv_steps(args, dtype), args.rounds))
    torch.cuda.empty_cache()


def bench_chunks(args: argparse.Namespace, dtype: torch.dtype) -> None:
    header('Chunk sizes')

    def with_chunk(module: object, mb: int, fn: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            old, module.CHUNK_BYTES = module.CHUNK_BYTES, mb * 2**20
            fn()
            module.CHUNK_BYTES = old

        return run

    def name(mb: int) -> str:
        return f'{mb} MiB' if mb else 'no chunks'

    step = deform_steps(deform_inputs(args, 0, dtype), dtype)['shared']
    fns = {name(mb): with_chunk(shared, mb, step) for mb in args.chunk_mb}
    report('shared deformable convs, stride 4', compare(fns, args.rounds))
    del step, fns
    torch.cuda.empty_cache()
    steps = conv_steps(args, dtype)
    for variant in ('triton', 'triton, filters not kept'):
        fns = {name(mb): with_chunk(dynamic_conv, mb, steps[variant]) for mb in args.chunk_mb}
        report(f'DynamicConv, {variant}', compare(fns, args.rounds))
    del steps, fns
    torch.cuda.empty_cache()


def _merge_in_steps(
    self: DynamicEncoderLayer, inputs: dict[str, Tensor], offset: Tensor, mask: Tensor, share: bool
) -> Tensor:
    """The encoder before ``merge_scales``, with one convolution per map or one for all."""
    weights = [self.convs[name].weight for name in inputs]
    if share:
        maps = shared_deform_conv2d_triton(list(inputs.values()), offset, mask, weights)
    else:
        maps = [
            deform_conv2d_triton(x, offset, mask, w)
            for x, w in zip(inputs.values(), weights, strict=True)
        ]
    scales = torch.stack([self.norms[k](x) for k, x in zip(inputs, maps, strict=True)])
    return self.dyrelu((self.scale_attn(scales) * scales).sum(dim=0))


ENCODERS = {
    'before': partialmethod(_merge_in_steps, share=False),
    'shared': partialmethod(_merge_in_steps, share=True),
    'fused': DynamicEncoderLayer._fused,
}


@contextmanager
def variant(
    model: nn.Module, encoder: str, backend: str, keep: bool = True, decoder_cp: bool | None = None
) -> Iterator[None]:
    """Run ``model`` with the old or new operations."""
    DynamicEncoderLayer._fused = ENCODERS[encoder]
    for module in model.modules():
        if isinstance(module, DynamicConv):
            module.backend, module.keep_filters = backend, keep
    decoder = getattr(getattr(model, 'bbox_head', None), 'decoder', None)
    with_cp = getattr(decoder, 'with_cp', None)
    if decoder is not None and decoder_cp is not None:
        decoder.with_cp = decoder_cp
    try:
        yield
    finally:
        DynamicEncoderLayer._fused = ENCODERS['fused']
        if decoder is not None:
            decoder.with_cp = with_cp


def encoder_steps(args: argparse.Namespace, dtype: torch.dtype) -> dict[str, Callable[[], None]]:
    features = [feature(args, s, dtype) for s in STRIDES]
    layer = DynamicEncoderLayer(args.channels).cuda()
    nn.init.normal_(layer.offset.weight, std=1e-3)

    def run(encoder: str) -> Callable[[], list[Tensor]]:
        def forward() -> list[Tensor]:
            with variant(layer, encoder, 'torch'):
                return layer(features)

        return forward

    inputs = [*features, *layer.parameters()]
    return {
        'before': training_step(run('before'), inputs, dtype),
        'shared deformable convs': training_step(run('shared'), inputs, dtype),
        'shared deformable convs, fused merge': training_step(run('fused'), inputs, dtype),
    }


def decoder_steps(args: argparse.Namespace, dtype: torch.dtype) -> dict[str, Callable[[], None]]:
    pool = MultiLevelRotatedRoIPool(STRIDES[:1])  # these boxes all use the first level
    stage = DynamicDecoderStage(args.channels, 9, pool).cuda()
    shape = (args.batch, args.queries)
    query = torch.randn(*shape, args.channels, device='cuda').requires_grad_()
    scale = torch.tensor([args.size, args.size, 40.0, 40.0, 1.5], device='cuda')
    boxes = torch.rand(*shape, 5, device='cuda') * scale
    boxes[..., 2:4] += 8
    sizes = torch.full((args.batch, 2), float(args.size), device='cuda')
    level = feature(args, STRIDES[0], torch.float32).detach()
    maps = [level.contiguous(memory_format=torch.channels_last).requires_grad_()]

    def run(backend: str, keep: bool) -> Callable[[], list[Tensor]]:
        def forward() -> list[Tensor]:
            with variant(stage, 'fused', backend, keep):
                return list(stage(maps, query, boxes, sizes))

        return forward

    inputs = [*maps, query, *stage.parameters()]
    return {
        'torch': training_step(run('torch', True), inputs, dtype),
        'triton': training_step(run('triton', True), inputs, dtype),
        'triton, filters not kept': training_step(run('triton', False), inputs, dtype),
    }


def bench_modules(args: argparse.Namespace, dtype: torch.dtype) -> None:
    header('Modules')
    report('encoder layer', compare(encoder_steps(args, dtype), args.rounds))
    torch.cuda.empty_cache()
    report('decoder stage', compare(decoder_steps(args, dtype), args.rounds))
    torch.cuda.empty_cache()


def bench_step(args: argparse.Namespace) -> None:
    header(f'Training step, {Path(args.config).stem}')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cradio'))
    from bench_train_step import Subject, synthetic_batch

    from mmrotate.utils import register_all_modules

    register_all_modules()
    options = argparse.Namespace(cfg_options=args.cfg_options, no_ema=False)
    subject = Subject(args.config, options)
    data = synthetic_batch(args.batch, args.size, args.num_gts, (8.0, 64.0), 9, seed=0)

    def run(**kwargs: object) -> Callable[[], None]:
        def step() -> None:
            with variant(subject.model, **kwargs):
                subject.step(data)

        return step

    steps = {
        'before': run(encoder='before', backend='torch'),
        'shared deformable convs': run(encoder='shared', backend='torch'),
        '+ fused merge': run(encoder='fused', backend='torch'),
        '+ Triton DynamicConv': run(encoder='fused', backend='triton'),
        '+ decoder not checkpointed': run(
            encoder='fused', backend='triton', keep=False, decoder_cp=False
        ),
    }
    report(f'batch {args.batch}', compare(steps, args.rounds))


def main() -> None:
    args = parse_args()
    dtype = DTYPES[args.dtype]
    print(f'{torch.cuda.get_device_name()}, torch {torch.__version__}, batch {args.batch}, '
          f'{args.size} px, {args.queries} queries, {args.dtype}')  # fmt: skip
    torch.manual_seed(0)
    if 'ops' in args.parts:
        bench_ops(args, dtype)
    if 'chunks' in args.parts:
        bench_chunks(args, dtype)
    if 'modules' in args.parts:
        bench_modules(args, dtype)
    if 'step' in args.parts:
        bench_step(args)


if __name__ == '__main__':
    main()
