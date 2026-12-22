# Copyright (c) OpenMMLab. All rights reserved.
"""Every kernel of the Triton training path builds for Turing, Ampere, Ada and Blackwell."""

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest
import torch
from torch import Tensor
from triton.runtime.autotuner import Autotuner

from mmrotate.testing.triton_targets import GENERATIONS, compile_errors, record_kernels

if not torch.cuda.is_available():
    pytest.skip('CUDA required', allow_module_level=True)

from mmrotate.models.backbones import CRADIOv4CoMerFast, TimmViTCoMerFast
from mmrotate.models.layers.bn_act_triton import batch_norm_silu
from mmrotate.models.task_modules.nwd_rka.nwd_rka_triton import (
    triton_inside_any_gt,
    triton_topk_per_gt_nwd,
)

_FAST = dict(
    norm_cfg=dict(type='BN'),
    amp_tokens=True,
    dedup_norm=True,
    tov_query='vit',
    triton_adapter=True,
    triton_vit_chain=True,
    extra_num=1,
)


def _step(model: Callable[[Tensor], tuple[Tensor, ...]], dtype: torch.dtype) -> None:
    with torch.autocast('cuda', dtype=dtype):
        outs = model(torch.randn(2, 3, 128, 128, device='cuda'))
    sum((o.float() * torch.randn_like(o.float())).sum() for o in outs).backward()


@contextmanager
def _first_config_only() -> Iterator[None]:
    """No autotuning: it compiles dozens of variants, and one per kernel is checked."""
    modules = [m for name, m in list(sys.modules.items()) if name.startswith('mmrotate.')]
    found = [v for m in modules for v in vars(m).values() if isinstance(v, Autotuner)]
    tuners = list({id(t): t for t in found}.values())
    configs = [t.configs for t in tuners]
    caches = [dict(t.cache) for t in tuners]
    for t in tuners:
        t.configs = t.configs[:1]
    try:
        yield
    finally:
        for t, config, cache in zip(tuners, configs, caches, strict=True):
            t.configs, t.cache = config, cache


@pytest.fixture(scope='module')
def kernels() -> list[tuple]:
    seen = []
    # Turing has no bf16 matmuls and trains in fp16.
    for dtype in (torch.bfloat16, torch.float16):
        with _first_config_only(), record_kernels() as recorded:
            for deterministic in (False, True):
                radio = CRADIOv4CoMerFast(
                    vit_cfg=dict(
                        embed_dim=144, depth=4, num_heads=2, mlp_ratio=2.0, max_img_size=128
                    ),
                    interaction_indexes=[[0, 0], [1, 1], [2, 2], [3, 3]],
                    conv_inplane=16,
                    adapter_dim=512,
                    deform_num_heads=16,
                    deform_ratio=0.5,
                    msda_deterministic=deterministic,
                    **_FAST,
                )
                _step(radio.cuda().train(), dtype)
            _step(TimmViTCoMerFast(vit_cfg=None, **_FAST).cuda().train(), dtype)
            gts = torch.rand(20, 5, device='cuda') * 50 + 4
            priors = torch.rand(900, 5, device='cuda') * 50 + 4
            triton_inside_any_gt(priors[:, :2], gts)
            triton_topk_per_gt_nwd(priors, gts, 3)
            x = torch.randn(2, 32, 9, 9, device='cuda', dtype=dtype)
            x = x.contiguous(memory_format=torch.channels_last).requires_grad_()
            w, b = (torch.ones(32, device='cuda', requires_grad=True) for _ in range(2))
            mean, var = torch.zeros(32, device='cuda'), torch.ones(32, device='cuda')
            batch_norm_silu(x, w, b, mean, var, 0.1, 1e-5, None).float().sum().backward()
        seen += recorded
    # Autotuning compiles many variants: one per kernel and argument types is enough.
    distinct = {(s.name, str(sorted(s.signature.items(), key=str))): (s, o) for s, o in seen}
    return list(distinct.values())


def test_all_kernels_are_covered(kernels: list[tuple]) -> None:
    names = {src.name for src, _ in kernels}
    assert len(names) >= 20
    for part in ('_msda_v2_bwd_atomic', '_msda_v2_bwd_value', '_rope_bwd', '_scale_add_norm_bwd'):
        assert any(part in name for name in names), part


@pytest.mark.parametrize('generation', GENERATIONS)
def test_kernels_compile(kernels: list[tuple], generation: str) -> None:
    assert not compile_errors(kernels, GENERATIONS[generation])
