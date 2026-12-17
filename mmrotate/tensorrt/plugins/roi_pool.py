# Copyright (c) OpenMMLab. All rights reserved.
"""Rotated RoI pooling of the Dynamic DETR decoders as one TensorRT plugin node.

``MultiLevelRotatedRoIPool`` picks the boxes of every pyramid level with ``nonzero`` and pools
them level by level: data-dependent shapes, and a Triton kernel without an ONNX form.
:func:`roi_pool` gives the same bins from a single kernel launch over the concatenated pyramid
and exports as a ``mmrotate::RotatedRoIPool`` node. As for the deformable attention
(:mod:`~mmrotate.tensorrt.plugins.msda`), the kernel is embedded in the engine (``aot``) or
launched from Python (``jit``). It reads and writes the dtype of the graph and computes in fp32.
"""

import logging

import torch
from torch import Tensor

from .ptx import PLUGIN_NAMESPACE, as_torch, compile_kernel, tracing_paused, triton_type

logger = logging.getLogger(__name__)

ROI_POOL_NAME = 'RotatedRoIPool'
ROI_POOL_ID = f'{PLUGIN_NAMESPACE}::{ROI_POOL_NAME}'
#: Channels a program handles at once (fastest on an RTX 3090 with ``NUM_WARPS``).
MAX_BLOCK_C = 256
NUM_WARPS = 1


def _block_c(channels: int) -> int:
    import triton

    return min(triton.next_power_of_2(channels), MAX_BLOCK_C)


def _launch(
    memory: Tensor,
    shapes: Tensor,
    geometry: Tensor,
    levels: Tensor,
    out: Tensor,
    roi_size: int,
    samples: int,
) -> None:
    import triton

    from .roi_pool_kernel import roi_pool_fwd_trt_kernel

    I, C = memory.shape[1:]  # noqa: E741
    block_c = _block_c(C)
    roi_pool_fwd_trt_kernel[(len(geometry), roi_size * roi_size, triton.cdiv(C, block_c))](
        memory, shapes, geometry, levels, I, out,
        C=C, L=len(shapes), R=roi_size, S=samples, BLOCK_C=block_c, num_warps=NUM_WARPS,
    )  # fmt: skip


class _RoIPoolOp(torch.autograd.Function):
    """The kernel in torch, exported as one ``RotatedRoIPool`` node."""

    @staticmethod
    def forward(
        ctx: object,
        memory: Tensor,
        shapes: Tensor,
        geometry: Tensor,
        levels: Tensor,
        dims: tuple[int, int, int],
        roi_size: int,
        samples: int,
    ) -> Tensor:
        with tracing_paused():
            out = memory.new_empty(dims)
            _launch(
                memory.contiguous(), shapes, geometry.contiguous(), levels.contiguous(), out,
                roi_size, samples,
            )  # fmt: skip
        return out

    @staticmethod
    def symbolic(
        g: object,
        memory: object,
        shapes: object,
        geometry: object,
        levels: object,
        dims: tuple[int, int, int],
        roi_size: int,
        samples: int,
    ) -> object:
        out = g.op(
            ROI_POOL_ID, memory, shapes, geometry, levels,
            roi_size_i=roi_size, samples_i=samples,
            plugin_namespace_s=PLUGIN_NAMESPACE, plugin_version_s='1',
        )  # fmt: skip
        out.setType(memory.type().with_sizes(list(dims)))
        return out


def roi_pool(
    memory: Tensor,
    shapes: Tensor,
    geometry: Tensor,
    levels: Tensor,
    roi_size: int,
    samples: int,
) -> Tensor:
    """Pool every box from its own pyramid level.

    Args:
        memory: ``[B, sum(H_l * W_l), C]``, the levels flattened in row-major order.
        shapes: ``[L, 2]`` ``(H_l, W_l)``.
        geometry: ``[K, 9]`` float32 boxes on their own level's map, see ``roi_geometry``.
        levels: ``[K]`` integer level of every box.
        roi_size: Bins per side.
        samples: Bilinear samples per bin side.

    Returns:
        Tensor: ``[K, roi_size ** 2, C]`` in ``memory``'s dtype; rows of the box first.
    """
    # int(): under the TorchScript tracer shape entries are traced tensors.
    dims = (int(geometry.shape[0]), roi_size * roi_size, int(memory.shape[2]))
    return _RoIPoolOp.apply(memory, shapes, geometry, levels, dims, roi_size, samples)


def compile_roi_pool_kernel(
    dtypes: dict[str, str], C: int, L: int, R: int, S: int, arch: int | None = None
) -> tuple[str, str, int]:
    """Compile the kernel to PTX for TensorRT; see :func:`~.ptx.compile_kernel`.

    Args:
        dtypes: Triton element types of ``memory``, ``shapes``, ``geometry``, ``levels``, ``out``.
        C: Channels.
        L: Pyramid levels.
        R: Bins per side.
        S: Samples per bin side.
        arch: Compute capability to compile for.
    """
    from .roi_pool_kernel import roi_pool_fwd_trt_kernel

    signature = {
        'memory_ptr': f'*{dtypes["memory"]}',
        'shapes_ptr': f'*{dtypes["shapes"]}',
        'geo_ptr': f'*{dtypes["geometry"]}',
        'level_ptr': f'*{dtypes["levels"]}',
        'I': 'i32',
        'out_ptr': f'*{dtypes["out"]}',
    }
    constexprs = dict(C=C, L=L, R=R, S=S, BLOCK_C=_block_c(C))
    return compile_kernel(roi_pool_fwd_trt_kernel, signature, constexprs, NUM_WARPS, arch)


_REGISTERED = False


def register_roi_pool_plugin() -> None:
    """Register the ``mmrotate::RotatedRoIPool`` plugin with TensorRT (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    import tensorrt.plugin as trtp

    @trtp.register(ROI_POOL_ID)
    def roi_pool_desc(
        memory: trtp.TensorDesc,
        shapes: trtp.TensorDesc,
        geometry: trtp.TensorDesc,
        levels: trtp.TensorDesc,
        roi_size: int,
        samples: int,
    ) -> trtp.TensorDesc:
        out_shape = (geometry.shape_expr[0], roi_size * roi_size, memory.shape_expr[2])
        return trtp.from_shape_expr(out_shape, dtype=memory.dtype)

    @trtp.impl(ROI_POOL_ID)
    def roi_pool_impl(
        memory: trtp.Tensor,
        shapes: trtp.Tensor,
        geometry: trtp.Tensor,
        levels: trtp.Tensor,
        roi_size: int,
        samples: int,
        outputs: tuple[trtp.Tensor],
        stream: int,
    ) -> None:
        with torch.cuda.stream(torch.cuda.ExternalStream(stream)):
            _launch(
                as_torch(memory), as_torch(shapes), as_torch(geometry), as_torch(levels),
                as_torch(outputs[0]), roi_size, samples,
            )  # fmt: skip

    @trtp.aot_impl(ROI_POOL_ID)
    def roi_pool_aot_impl(
        memory: trtp.TensorDesc,
        shapes: trtp.TensorDesc,
        geometry: trtp.TensorDesc,
        levels: trtp.TensorDesc,
        roi_size: int,
        samples: int,
        outputs: tuple[trtp.TensorDesc],
        tactic: int,
    ) -> tuple[str | bytes, str | bytes, trtp.KernelLaunchParams, trtp.SymExprs]:
        def const(expr: object) -> int:
            if not expr.is_constant:
                raise ValueError('RotatedRoIPool needs static channel and level counts')
            return int(expr.constant_value())

        C, L = const(memory.shape_expr[2]), const(shapes.shape_expr[0])
        name, ptx, shared = compile_roi_pool_kernel(
            dict(
                memory=triton_type(memory.dtype),
                shapes=triton_type(shapes.dtype),
                geometry=triton_type(geometry.dtype),
                levels=triton_type(levels.dtype),
                out=triton_type(outputs[0].dtype),
            ),
            C, L, roi_size, samples,
        )  # fmt: skip
        launch = trtp.KernelLaunchParams()
        launch.grid_x = geometry.shape_expr[0]
        launch.grid_y = roi_size * roi_size
        launch.grid_z = -(-C // _block_c(C))
        launch.block_x = NUM_WARPS * 32
        launch.shared_mem = shared
        extra = trtp.SymIntExprs(1)
        extra[0] = trtp.SymInt32(memory.shape_expr[1])
        return name, ptx, launch, extra

    _REGISTERED = True
    logger.debug('Registered TensorRT plugin %s', ROI_POOL_ID)
