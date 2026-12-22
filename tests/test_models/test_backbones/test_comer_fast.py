# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch
from torch import Tensor, nn

from mmrotate.models.backbones import CRADIOv4CoMerFast, TimmViTCoMer, TimmViTCoMerFast
from mmrotate.models.backbones.comer_fast.modules import AmpLayerNorm, InjectorToV
from mmrotate.models.backbones.comer_fast.straight_through import run_blocks_straight_through
from mmrotate.registry import MODELS
from mmrotate.testing.frozen_configs import (
    frozen_config,
    frozen_names,
    real_config,
    real_config_dir,
)
from mmrotate.utils import register_all_modules

VITS = 'vit_small_patch16_dinov3'
SMALL = dict(
    conv_inplane=16,
    norm_cfg=dict(type='BN'),
    out_indices=(0, 1, 2, 3),
    msda_backend='pytorch',
)
FAST = dict(
    vit_backward='identity',
    amp_tokens=True,
    dedup_norm=True,
    tov_query='vit',
)


def _missing_grads(model: nn.Module) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]


def _open_gates(model: nn.Module) -> None:
    """Non-zero ``gamma``, so the CNN -> ViT injection changes the tokens."""
    for name, p in model.named_parameters():
        if name.endswith('gamma'):
            nn.init.constant_(p, 0.5)


def test_default_args_match_comer() -> None:
    torch.manual_seed(0)
    ref = TimmViTCoMer(VITS, **SMALL).eval()
    fast = TimmViTCoMerFast(model_name=VITS, **SMALL).eval()
    # same parameters and keys: the reference weights load strictly
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(1, 3, 96, 128)
    with torch.no_grad():
        for a, b in zip(ref(x), fast(x), strict=True):
            torch.testing.assert_close(a, b)


@pytest.mark.parametrize('exact_last', [0, 1])
def test_identity_backward_keeps_forward_and_state_dict(exact_last: int) -> None:
    torch.manual_seed(0)
    ref = TimmViTCoMer(VITS, **SMALL).train()
    fast = TimmViTCoMerFast(
        model_name=VITS, vit_backward='identity', vit_exact_last=exact_last, **SMALL
    ).train()
    _open_gates(ref)
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(2, 3, 96, 128)
    outs = fast(x)
    for a, b in zip(ref(x), outs, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    sum(o.sum() for o in outs).backward()
    assert _missing_grads(fast) == []
    assert not any(p.grad is not None for p in fast.vit.parameters())


def test_straight_through_is_exact_for_identity_jacobian() -> None:
    """Blocks ``y = x + const`` have Jacobian ``I``: both backward passes agree."""
    shift = torch.randn(1, 5, 8)

    def run_blocks(x: Tensor, start: int, end: int) -> Tensor:
        return x + (end - start + 1) * shift

    x = torch.randn(2, 5, 8, requires_grad=True)
    w = torch.randn(2, 5, 8)
    y = run_blocks_straight_through(run_blocks, x, 0, 3, exact_last=1)
    torch.testing.assert_close(y, run_blocks(x, 0, 3))
    (grad,) = torch.autograd.grad((y * w).sum(), x)
    torch.testing.assert_close(grad, w)


def test_straight_through_without_grad_is_plain_forward() -> None:
    def run_blocks(x: Tensor, start: int, end: int) -> Tensor:
        return 2 * x

    y = run_blocks_straight_through(run_blocks, torch.ones(1, 2, 3), 0, 0)
    assert not y.requires_grad and torch.equal(y, torch.full((1, 2, 3), 2.0))


def test_identity_backward_needs_frozen_vit() -> None:
    with pytest.raises(ValueError, match='frozen ViT'):
        TimmViTCoMerFast(model_name=VITS, vit_backward='identity', freeze_vit=False, **SMALL)
    with pytest.raises(ValueError, match='frozen ViT'):
        TimmViTCoMerFast(model_name=VITS, vit_backward='identity', lora_cfg=dict(r=2), **SMALL)


def test_all_switches_outputs_and_grads() -> None:
    model = TimmViTCoMerFast(
        model_name=VITS, out_channels=[96, 192, 384, 384], extra_num=1, **FAST, **SMALL
    ).train()
    _open_gates(model)
    # non-square, not a multiple of 32: exercises padding and cropping
    outs = model(torch.randn(2, 3, 112, 144))
    assert [o.shape[1] for o in outs] == [96, 192, 384, 384]
    assert [tuple(o.shape[-2:]) for o in outs] == [(28, 36), (14, 18), (7, 9), (4, 5)]
    sum(o.sum() for o in outs).backward()
    assert _missing_grads(model) == []
    assert not any(p.grad is not None for p in model.vit.parameters())


def test_switches_replace_modules() -> None:
    model = TimmViTCoMerFast(model_name=VITS, extra_num=2, **FAST, **SMALL)
    blocks = list(model.interactions)
    assert all(isinstance(b.cti_tov, InjectorToV) for b in blocks)
    ctis = [b.cti_toc for b in blocks] + list(blocks[-1].extra_CTIs)
    assert all(isinstance(c.feat_norm, nn.Identity) for c in ctis)
    norms = [m for m in model.interactions.modules() if isinstance(m, nn.LayerNorm)]
    assert norms and all(isinstance(m, AmpLayerNorm) for m in norms)
    # the ViT's own LayerNorms are left alone
    assert not any(isinstance(m, AmpLayerNorm) for m in model.vit.modules())


def test_amp_tokens_keeps_state_dict() -> None:
    ref = TimmViTCoMer(VITS, **SMALL)
    fast = TimmViTCoMerFast(model_name=VITS, amp_tokens=True, **SMALL)
    fast.load_state_dict(ref.state_dict())


def test_amp_layer_norm_matches_layer_norm() -> None:
    norm = nn.LayerNorm(16)
    nn.init.normal_(norm.weight)
    nn.init.normal_(norm.bias)
    amp = AmpLayerNorm(16)
    amp.load_state_dict(norm.state_dict())
    x = torch.randn(2, 7, 16)
    torch.testing.assert_close(amp(x), norm(x))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        y = amp(x)
    assert y.dtype == torch.bfloat16
    torch.testing.assert_close(y.float(), norm(x), rtol=0.05, atol=0.05)


def test_injector_starts_as_identity() -> None:
    """``gamma`` starts at 0: the ViT tokens are untouched at initialisation."""
    model = TimmViTCoMerFast(model_name=VITS, tov_query='vit', **SMALL).eval()
    injector = model.interactions[0].cti_tov
    H, W = 4, 6
    query = torch.randn(1, H * W, 384)
    feat = torch.randn(1, 21 * H * W // 4, 384)
    shapes = torch.tensor([(2 * H, 2 * W), (H, W), (H // 2, W // 2)])
    out = injector(query, None, feat, shapes, None, H, W)
    assert torch.equal(out, query)
    nn.init.constant_(injector.gamma, 1.0)
    assert not torch.equal(injector(query, None, feat, shapes, None, H, W), query)


def test_cradio_fast_small() -> None:
    model = CRADIOv4CoMerFast(
        vit_cfg=dict(embed_dim=32, depth=4, num_heads=2, mlp_ratio=2.0, max_img_size=128),
        interaction_indexes=[[0, 0], [1, 1], [2, 2], [3, 3]],
        deform_num_heads=4,
        extra_num=1,
        out_channels=[8, 16, 32, 32],
        **FAST,
        **SMALL,
    ).train()
    _open_gates(model)
    outs = model(torch.randn(1, 3, 64, 96))
    assert [tuple(o.shape[1:]) for o in outs] == [(8, 16, 24), (16, 8, 12), (32, 4, 6), (32, 2, 3)]
    sum(o.sum() for o in outs).backward()
    assert _missing_grads(model) == []


def test_adapter_dim_outputs_and_grads() -> None:
    model = TimmViTCoMerFast(
        model_name=VITS,
        adapter_dim=96,
        out_channels=[48, 96, 96, 96],
        extra_num=1,
        **dict(FAST, vit_backward='exact'),
        **SMALL,
    ).train()
    _open_gates(model)
    # the ViT keeps its width, the CNN branch runs at adapter_dim
    assert (model.embed_dim, model.vit.embed_dim, model.adapter_dim) == (384, 384, 96)
    assert model.spm.fc2.out_channels == 96 and model.level_embed.shape == (3, 96)
    assert len(model.vit_down) == len(model.interactions) + 1
    injector = model.interactions[0].cti_tov
    assert injector.attn.value_proj.in_features == 96
    assert injector.attn.sampling_offsets.in_features == 384
    assert injector.attn.output_proj.out_features == 384
    outs = model(torch.randn(2, 3, 112, 144))
    assert [o.shape[1] for o in outs] == [48, 96, 96, 96]
    assert [tuple(o.shape[-2:]) for o in outs] == [(28, 36), (14, 18), (7, 9), (4, 5)]
    sum(o.sum() for o in outs).backward()
    assert _missing_grads(model) == []


def test_adapter_dim_equal_to_embed_dim_is_the_default() -> None:
    ref = TimmViTCoMer(VITS, **SMALL)
    fast = TimmViTCoMerFast(model_name=VITS, adapter_dim=384, **SMALL)
    assert fast.vit_down is None
    fast.load_state_dict(ref.state_dict())


def test_adapter_dim_needs_vit_query() -> None:
    with pytest.raises(ValueError, match='adapter_dim'):
        TimmViTCoMerFast(model_name=VITS, adapter_dim=96, **SMALL)
    # without any CNN -> ViT injection there is nothing to query
    TimmViTCoMerFast(model_name=VITS, adapter_dim=96, use_CTI_toV=False, **SMALL)


def test_narrow_injector_starts_as_identity() -> None:
    injector = InjectorToV(dim=64, feat_dim=32, num_heads=4, deform_ratio=0.5)
    H, W = 4, 6
    query = torch.randn(1, H * W, 64)
    feat = torch.randn(1, 21 * H * W // 4, 32)
    shapes = torch.tensor([(2 * H, 2 * W), (H, W), (H // 2, W // 2)])
    assert torch.equal(injector(query, None, feat, shapes, None, H, W), query)
    nn.init.constant_(injector.gamma, 1.0)
    assert injector(query, None, feat, shapes, None, H, W).shape == query.shape


def test_cradio_narrow_small() -> None:
    model = CRADIOv4CoMerFast(
        vit_cfg=dict(embed_dim=32, depth=4, num_heads=2, mlp_ratio=2.0, max_img_size=128),
        interaction_indexes=[[0, 0], [1, 1], [2, 2], [3, 3]],
        deform_num_heads=4,
        extra_num=1,
        adapter_dim=16,
        **FAST,
        **SMALL,
    ).train()
    _open_gates(model)
    outs = model(torch.randn(1, 3, 64, 96))
    assert [tuple(o.shape[1:]) for o in outs] == [(16, 16, 24), (16, 8, 12), (16, 4, 6), (16, 2, 3)]
    sum(o.sum() for o in outs).backward()
    assert _missing_grads(model) == []


SUB = 'comer_fast'
CONFIGS = frozen_names(SUB)
SODA = [n for n in CONFIGS if n.startswith('vits-')]
BASELINE = 'soda_dinov3/vits-dinov3-comer_rtmdet-p2-6e-soda.yaml'
NWD_BASELINE = 'soda_dinov3/vits-dinov3-comer_rtmdet-p2-nwd-dsl-rka-6e-soda.yaml'


def test_configs_found() -> None:
    real = sorted(p.name for p in real_config_dir(SUB).glob('*.yaml'))
    assert real == CONFIGS and len(SODA) == 12


@pytest.mark.parametrize('name', SODA)
def test_soda_config_differs_from_baseline_only_in_speed_switches(name: str) -> None:
    nwd, triton = 'nwd-dsl-rka' in name, '-triton_' in name
    cfg, base = real_config(f'{SUB}/{name}'), real_config(NWD_BASELINE if nwd else BASELINE)
    for key in ('test_cfg', 'data_preprocessor'):
        assert cfg.model[key] == base.model[key], key
    for key in ('param_scheduler', 'train_cfg', 'train_dataloader'):
        assert cfg[key] == base[key], key
    # exact drop-ins: same head / assigner / optimiser arguments under faster types
    head, assigner = dict(cfg.model.bbox_head), dict(cfg.model.train_cfg.assigner)
    assert head.pop('type') == f'{"Triton" if triton else "FastTargets"}RotatedRTMDetSepBNHead'
    assert head == {k: v for k, v in base.model.bbox_head.items() if k != 'type'}
    base_assigner = dict(base.model.train_cfg.assigner)
    kind, base_kind = assigner.pop('type'), base_assigner.pop('type')
    assert assigner == base_assigner
    if triton:
        assert kind == f'Fast{"Ranking" if nwd else ""}DynamicSoftLabelAssigner'
    else:  # RankingDynamicSoftLabelAssigner is already chunked
        assert kind == (base_kind if nwd else 'ChunkedDynamicSoftLabelAssigner')
    optim = dict(cfg.optim_wrapper)
    assert optim.pop('constructor') == 'MergedGroupsOptimWrapperConstructor'
    assert optim == dict(base.optim_wrapper)
    neck, base_neck = dict(cfg.model.neck), dict(base.model.neck)
    width = cfg.model.backbone.get('adapter_dim', 384)
    assert neck.pop('in_channels') == cfg.model.backbone.get('out_channels', [width] * 4)
    base_neck.pop('in_channels')
    if triton:
        assert neck.pop('type') == f'Triton{base_neck.pop("type").removeprefix("mmdet.")}'
    assert neck == base_neck
    backbone = cfg.model.backbone
    assert backbone.freeze_vit is True and backbone.with_cp is False
    assert backbone.vit_backward == ('exact' if 'exactvit' in name else 'identity')


@pytest.mark.parametrize('name', CONFIGS)
def test_config_backbone_neck_forward(name: str) -> None:
    register_all_modules()
    cfg = frozen_config(f'{SUB}/{name}')
    cfg.model.backbone.update(checkpoint=None, conv_inplane=16, msda_backend='pytorch')
    if name.startswith('cradio'):  # a 4-block ViT of the same width instead of ViT-H
        cfg.model.backbone.update(
            vit_cfg=dict(depth=4, max_img_size=128),
            interaction_indexes=[[0, 0], [1, 1], [2, 2], [3, 3]],
            norm_cfg=dict(type='BN'),
        )
        cfg.model.neck.norm_cfg = dict(type='BN')
    backbone = MODELS.build(cfg.model.backbone)
    neck = MODELS.build(cfg.model.neck)
    outs = neck(backbone(torch.randn(1, 3, 96, 128)))
    assert [tuple(o.shape[-2:]) for o in outs] == [(24, 32), (12, 16), (6, 8), (3, 4)]
