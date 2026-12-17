# Copyright (c) OpenMMLab. All rights reserved.
"""What the TensorRT plugins around Triton kernels share.

Compiling a kernel ahead of time to PTX that TensorRT embeds in an engine, torch views of the
tensors TensorRT hands to a Python-callback plugin, and running a kernel while torch traces.
"""

import ctypes
import functools
import re
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor

PLUGIN_NAMESPACE = 'mmrotate'
# Compute capability (e.g. 80) the ahead-of-time kernel is compiled for; None: the current GPU.
_PTX_ARCH: int | None = None
# Highest PTX ISA version (x10) put in an engine: what a CUDA 13.0 driver JIT-compiles, the
# oldest driver TensorRT for CUDA 13 runs on. Triton otherwise uses its ptxas's version (9.3
# for Blackwell with Triton 3.8), which older drivers reject when TensorRT loads the kernel.
PTX_VERSION_CAP = 90


@contextmanager
def tracing_paused() -> Iterator[None]:
    """Pause the TorchScript tracer, under which tensor shapes are tensors.

    The kernel launch needs plain ints (compile-time constants, grid sizes);
    the tracer records the surrounding ``autograd.Function`` call as one node
    either way.
    """
    state = torch._C._get_tracing_state()
    torch._C._set_tracing_state(None)
    try:
        yield
    finally:
        torch._C._set_tracing_state(state)


@contextmanager
def plugin_ptx_arch(arch: int | None) -> Iterator[None]:
    """Compile the ahead-of-time plugin kernel for compute capability ``arch``.

    By default Triton compiles for the GPU it runs on, and for sm_90 and newer
    it targets the architecture-specific ISA (``sm_120a``), whose PTX the
    driver cannot JIT for any other GPU. ``plugin_ptx_arch(80)`` gives
    ``.target sm_80`` PTX, which the driver JIT-compiles on every Ampere or
    newer GPU (used for ``--hardware-compat ampere+`` engines).
    """
    global _PTX_ARCH
    previous, _PTX_ARCH = _PTX_ARCH, arch
    try:
        yield
    finally:
        _PTX_ARCH = previous


def ptx_target(ptx: str) -> str:
    """The ``.target`` of a PTX module, e.g. ``'sm_80'`` or ``'sm_120a'``."""
    match = re.search(r'^\s*\.target\s+(\w+)', ptx, re.M)
    if match is None:
        raise ValueError('No .target directive in the PTX')
    return match.group(1)


@functools.cache
def driver_ptx_version() -> int:
    """Highest PTX ISA version (x10, e.g. 90) the installed CUDA driver JIT-compiles."""
    from triton.backends.nvidia.compiler import ptx_get_version

    version = ctypes.c_int()
    if ctypes.CDLL('libcuda.so.1').cuDriverGetVersion(ctypes.byref(version)) != 0:
        raise RuntimeError('cuDriverGetVersion failed')
    return ptx_get_version(f'{version.value // 1000}.{version.value % 1000 // 10}')


def ptx_version(ptx: str) -> str:
    """The ``.version`` of a PTX module, e.g. ``'9.0'``."""
    match = re.search(r'^\s*\.version\s+([\d.]+)', ptx, re.M)
    if match is None:
        raise ValueError('No .version directive in the PTX')
    return match.group(1)


def strip_hidden_params(ptx: str, kernel_name: str, num_params: int) -> str:
    """Drop the trailing kernel parameters Triton adds to every kernel.

    Triton >= 3.3 appends ``global_scratch`` / ``profile_scratch`` pointers to
    the kernel signature. TensorRT passes exactly the declared tensors and
    scalars, so the extra parameters are removed from the PTX entry; they must
    be unused (Triton leaves them unused unless the kernel needs scratch
    memory).
    """
    pattern = re.compile(r'(\.entry\s+' + re.escape(kernel_name) + r'\s*\()(.*?)(\n\))', re.S)
    match = pattern.search(ptx)
    if match is None:
        raise ValueError(f'No entry {kernel_name} in the PTX')
    params = [p.strip().rstrip(',') for p in match.group(2).strip().splitlines() if p.strip()]
    if len(params) < num_params:
        raise ValueError(f'{kernel_name} has {len(params)} parameters, expected {num_params}')
    body = ptx[match.end() :]
    for extra in params[num_params:]:
        name = extra.split()[-1]
        if re.search(re.escape(name) + r'\b', body):
            raise ValueError(f'Hidden kernel parameter {name} is used; cannot strip it')
    kept = ',\n'.join('\t' + p for p in params[:num_params])
    return ptx[: match.start()] + match.group(1) + '\n' + kept + match.group(3) + body


_TRITON_TYPES = {'HALF': 'fp16', 'BF16': 'bf16', 'FLOAT': 'fp32', 'INT64': 'i64', 'INT32': 'i32'}


def triton_type(dtype: object) -> str:
    name = getattr(dtype, 'name', str(dtype))
    if name not in _TRITON_TYPES:
        raise TypeError(f'The plugins do not support {name} tensors')
    return _TRITON_TYPES[name]


def compile_kernel(
    fn: object,
    signature: dict[str, str],
    constexprs: dict[str, object],
    num_warps: int,
    arch: int | None = None,
) -> tuple[str, str, int]:
    """Compile a Triton kernel to PTX that TensorRT can launch.

    Args:
        fn: The ``@triton.jit`` kernel, with its parameters in TensorRT's order: input tensors,
            scalars, output tensors, then the constants.
        signature: Triton type of every tensor and scalar parameter (``'*fp16'``, ``'i32'``).
        constexprs: Values of the ``tl.constexpr`` parameters.
        num_warps: Warps per program.
        arch: Compute capability to compile for (e.g. ``80``); defaults to the one set by
            :func:`plugin_ptx_arch`, else the current GPU.

    Returns:
        The kernel name, its PTX (hidden parameters stripped) and the shared memory it needs in
        bytes.
    """
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import get_ptxas, ptx_get_version
    from triton.compiler.compiler import make_backend
    from triton.runtime import driver

    arch = arch if arch is not None else _PTX_ARCH
    target = driver.active.get_current_target()
    if arch is not None:
        target = GPUTarget(target.backend, arch, target.warp_size)
    # Triton's JIT marks 16-byte aligned pointers ("D"), which is what lets the
    # compiler vectorise the value gathers (~10x faster MSDA kernel). An ahead-of-time
    # compile has no tensors to look at, so the alignment is declared here;
    # TensorRT and torch both allocate tensors with a larger alignment.
    aligned = make_backend(target).parse_attr('D')
    attrs = {(i,): aligned for i, ty in enumerate(signature.values()) if ty.startswith('*')}
    src = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    # The PTX is JIT-compiled by the driver where the engine runs, so its ISA version is capped
    # (the kernels use nothing newer); never above what the ptxas Triton uses for ``arch`` reads.
    version = min(
        PTX_VERSION_CAP, driver_ptx_version(), ptx_get_version(get_ptxas(target.arch).version)
    )
    options = {'num_warps': num_warps, 'ptx_version': version}
    compiled = triton.compile(src, target=target, options=options)
    meta = compiled.metadata
    if meta.global_scratch_size or meta.profile_scratch_size:
        raise RuntimeError(f'{meta.name} needs Triton scratch memory, which TensorRT lacks')
    ptx = strip_hidden_params(compiled.asm['ptx'], meta.name, len(signature))
    if arch is not None and ptx_target(ptx) != f'sm_{arch}':
        raise RuntimeError(f'Triton compiled the kernel for {ptx_target(ptx)}, not sm_{arch}')
    return meta.name, ptx, int(meta.shared)


class _CudaArray:
    """``__cuda_array_interface__`` view of a TensorRT plugin tensor."""

    def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str) -> None:
        self.__cuda_array_interface__ = dict(
            shape=shape, typestr=typestr, data=(ptr, False), version=3, strides=None
        )


_TORCH_VIEWS = {
    'HALF': ('<f2', torch.float16),
    'BF16': ('<i2', torch.bfloat16),
    'FLOAT': ('<f4', torch.float32),
    'INT64': ('<i8', torch.int64),
    'INT32': ('<i4', torch.int32),
}


def as_torch(tensor: object) -> Tensor:
    """A torch view of a ``tensorrt.plugin.Tensor`` (bf16 goes through int16)."""
    typestr, dtype = _TORCH_VIEWS[tensor.dtype.name]
    array = _CudaArray(int(tensor.data_ptr), tuple(tensor.shape), typestr)
    return torch.as_tensor(array, device='cuda').view(dtype)
