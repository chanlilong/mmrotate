# Copyright (c) OpenMMLab. All rights reserved.
"""Compile the Triton kernels of a code path for GPUs that are not in this machine.

Triton compiles a kernel for the GPU it runs on. To check that a kernel also
builds for the other generations we train on, record the kernels that a run
launches and compile each of them again for every target. This covers what the
compiler and ``ptxas`` can reject (instructions, dtypes, register use); it does
not run the kernel there.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

#: Compute capability of the supported generations.
GENERATIONS = {'turing': 75, 'ampere-a100': 80, 'ampere': 86, 'ada': 89, 'blackwell': 120}


@contextmanager
def record_kernels() -> Iterator[list[tuple[ASTSource, dict]]]:
    """Collect ``(source, launch options)`` of every kernel compiled in the block.

    Kernels already compiled by this process are not seen: record before they run.
    """
    seen: list[tuple[ASTSource, dict]] = []

    def listener(src: object, metadata: dict, **_: object) -> None:
        if isinstance(src, ASTSource):
            seen.append((src, dict(num_warps=metadata['num_warps'])))

    previous: Callable | None = knobs.compilation.listener
    knobs.compilation.listener = listener
    try:
        yield seen
    finally:
        knobs.compilation.listener = previous


def compile_errors(
    kernels: list[tuple[ASTSource, dict]], arch: int, workers: int = 4
) -> dict[str, str]:
    """Compile ``kernels`` for compute capability ``arch``; returns the failures."""
    target = GPUTarget('cuda', arch, 32)

    def build(item: tuple[ASTSource, dict]) -> tuple[str, str] | None:
        src, options = item
        try:
            triton_compile(src, target=target, options=options)
        except Exception as error:  # noqa: BLE001 (any compiler failure is a finding)
            return src.name, f'{type(error).__name__}: {error}'[:2000]
        return None

    with ThreadPoolExecutor(workers) as pool:
        return dict(r for r in pool.map(build, kernels) if r is not None)
