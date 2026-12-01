# Copyright (c) OpenMMLab. All rights reserved.
"""Load a TensorRT deploy directory (``tools/tensorrt/convert.py``) for the detector service.

The engine runs backbone, neck and head forward; post-processing is the original head's
``predict_by_feat`` (``mmrotate.tensorrt.TRTSingleStageDetector``), so ``/detect`` answers as
with the torch model. There are no intermediate features, hence no similarity service.
TensorRT is only imported when an engine is loaded.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from .model import LoadedModel, assemble, resolve_classes, weights_digest

log = logging.getLogger('api')

DEPLOY_CFG = 'deploy_cfg.py'  # = mmrotate.tensorrt.deploy.DEPLOY_CFG, without importing it


def deploy_paths(deploy: str | Path) -> tuple[Path, Path]:
    """A deploy directory or its ``deploy_cfg.py`` -> ``(directory, deploy_cfg.py)``."""
    path = Path(deploy)
    cfg_file = path / DEPLOY_CFG if path.is_dir() else path
    if not cfg_file.is_file():
        raise FileNotFoundError(
            f'--tensorrt {deploy}: no {cfg_file}. Pass the directory written by '
            'tools/tensorrt/convert.py (end2end.engine, trt_meta.json, deploy_cfg.py)'
        )
    return cfg_file.parent, cfg_file


def engine_input_shape(model: torch.nn.Module) -> tuple[int, int, int, int]:
    """Static engine input ``(B, C, H, W)``, from ``trt_meta.json`` else the engine itself."""
    shape = (getattr(model, 'meta', None) or {}).get('input_shape')
    if not shape:
        shape = model.engine.input_shape()  # type: ignore[union-attr]
    b, c, h, w = (int(v) for v in shape)
    return b, c, h, w


def default_model_name(meta: dict, deploy_dir: Path) -> str:
    """``<source config stem>-trt-<precision>``, else the deploy directory's name."""
    source = (meta.get('source') or {}).get('config')
    stem = Path(source).stem if source else deploy_dir.resolve().name
    precision = meta.get('precision')
    return f'{stem}-trt-{precision}' if precision else f'{stem}-trt'


def resolve_input_size(
    engine_hw: tuple[int, int], input_size: tuple[int, int] | None
) -> tuple[tuple[int, int], str]:
    """``--input-size`` (w, h) checked against the engine's (h, w); default: the engine's."""
    eh, ew = engine_hw
    if input_size is None:
        return (ew, eh), 'engine'
    w, h = input_size
    if w > ew or h > eh:
        raise ValueError(
            f'--input-size {w}x{h} is larger than the engine input {ew}x{eh} (WxH); convert '
            'again with tools/tensorrt/convert.py --input-shape H W, or drop --input-size'
        )
    if (w, h) != (ew, eh):
        log.warning(
            '--input-size %dx%d is smaller than the engine input %dx%d: every window is padded '
            'to the engine size anyway, so this saves no time',
            w,
            h,
            ew,
            eh,
        )
    return (w, h), 'flag'


def load_tensorrt(
    deploy: str | Path,
    *,
    device: str = 'cuda:0',
    model_name: str | None = None,
    input_size: tuple[int, int] | None = None,
    resize_mode: str = 'none',
    pad_mode: str = 'square',
    image_norm: str = 'auto',
) -> LoadedModel:
    """Load a deploy directory as a :class:`LoadedModel` with ``runtime='tensorrt'``.

    The config is the directory's ``deploy_cfg.py`` (the source config with ``model``
    replaced), so the input-size detection, pipeline and ``--image-norm auto`` see the same
    config as the torch model. The input size defaults to the engine's static shape.
    """
    if not str(device).startswith('cuda'):
        raise ValueError(f'TensorRT engines run on CUDA devices only, got --device {device}')
    if not torch.cuda.is_available():
        raise RuntimeError(f'--device {device} requested but CUDA is not available')
    deploy_dir, cfg_file = deploy_paths(deploy)
    from mmrotate.tensorrt import init_trt_detector

    model = init_trt_detector(cfg_file, device=device)
    meta: dict = model.meta
    classes = resolve_classes(model, model.cfg, {'dataset_meta': meta.get('dataset_meta') or {}})
    batch, _, eh, ew = engine_input_shape(model)
    size, source = resolve_input_size((eh, ew), input_size)
    if pad_mode != 'square':
        log.warning(
            '--pad-mode %s with a TensorRT engine: windows are padded to the engine input '
            '%dx%d anyway, so this saves no time',
            pad_mode,
            ew,
            eh,
        )
    build = meta.get('build') or {}
    log.info(
        'TensorRT engine %s: batch %d, input %dx%d, %s, built with TensorRT %s on %s '
        '(compute capability %s, hardware compatibility %s)',
        model.engine_file,
        batch,
        ew,
        eh,
        meta.get('precision', '?'),
        build.get('tensorrt', '?'),
        build.get('gpu', '?'),
        build.get('compute_capability', '?'),
        build.get('hardware_compat', 'none'),
    )
    return assemble(
        model.cfg,
        model,
        classes,
        config_path=str(cfg_file),
        weights_path=str(model.engine_file),
        digest=weights_digest(model.engine_file),
        model_name=model_name or default_model_name(meta, deploy_dir),
        device=device,
        precision=str(meta.get('precision') or 'unknown'),
        input_size=size,
        input_size_source=source,
        resize_mode=resize_mode,
        pad_mode=pad_mode,
        image_norm=image_norm,
        runtime='tensorrt',
    )


def check_max_batch(lm: LoadedModel, max_batch: int) -> None:
    """Warn when ``--max-batch`` windows do not fill whole engine batches."""
    batch = engine_input_shape(lm.model)[0]
    if max_batch % batch:
        log.warning(
            '--max-batch %d is not a multiple of the engine batch %d: the last chunk of every '
            'request is padded to %d. Use --max-batch %d, or convert with --batch-size %d',
            max_batch,
            batch,
            batch,
            max(batch, max_batch // batch * batch),
            max_batch,
        )
