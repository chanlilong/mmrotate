# Copyright (c) OpenMMLab. All rights reserved.
"""Turn a detector config into its contrastive pre-training variant."""

from __future__ import annotations

from mmengine.config import Config

PACKAGE = 'mmrotate.roi_contrast'


def wrap_pretrain_config(
    cfg: Config,
    embed_head: dict | None = None,
    det_loss_weight: float = 0.0,
) -> Config:
    """Rewrite ``cfg`` in place for :class:`RoIContrastDetector` and return it.

    The backbone, neck, head, data, schedule and optimizer stay as they are. The validation
    loop, if the config has one, scores the box embedding with ``BoxRetrievalMetric``
    (``retrieval/top1``, ``retrieval/top3``, ...): instead of the detection metric when
    ``det_loss_weight`` is 0 (the box branch is not trained, and the checkpoint hook then
    keeps the best ``retrieval/top1``), next to it otherwise. The validation pipeline has
    to load the annotations.

    Args:
        cfg: A single-stage detector config (``model.backbone`` / ``neck`` / ``bbox_head``).
        embed_head: :class:`RoIEmbedHead` settings; merged over what ``cfg`` already has.
        det_loss_weight: 0 = pre-training, above 0 = joint training with the detector.
    """
    model = cfg.model
    for part in ('backbone', 'neck', 'bbox_head'):
        if part not in model:
            raise ValueError(f'model.{part} is missing: only single-stage detectors are wrapped')
    # Plain reads and assignments: Config.setdefault hands back a copy.
    imports = cfg.get('custom_imports') or {}
    names = list(imports.get('imports', []))
    if PACKAGE not in names:
        names.append(PACKAGE)
    cfg['custom_imports'] = dict(
        imports=names, allow_failed_imports=imports.get('allow_failed_imports', False)
    )
    model['type'] = 'RoIContrastDetector'
    model['det_loss_weight'] = float(det_loss_weight)
    head = dict(model.get('embed_head') or {})
    head.update(embed_head or {})
    model['embed_head'] = head
    # The GeM exponent is not a weight: no decay.
    wrapper = cfg.get('optim_wrapper')
    if wrapper is not None:
        paramwise = dict(wrapper.get('paramwise_cfg') or {})
        custom = dict(paramwise.get('custom_keys') or {})
        custom.setdefault('embed_head.pool.p', dict(decay_mult=0.0))
        paramwise['custom_keys'] = custom
        wrapper['paramwise_cfg'] = paramwise
    # The detector's own branches get no gradient while det_loss_weight is 0.
    cfg['find_unused_parameters'] = True
    metric = dict(type='BoxRetrievalMetric')
    if cfg.get('val_dataloader') is None or cfg.get('val_cfg') is None:
        return cfg  # no validation loop to score in
    if det_loss_weight <= 0:
        # Detection metrics say nothing here: validate the embedding, and keep its best.
        cfg['val_evaluator'] = metric
        hooks = cfg.get('default_hooks') or {}
        if hooks.get('checkpoint') is not None:
            hooks['checkpoint']['save_best'] = 'retrieval/top1'
            hooks['checkpoint']['rule'] = 'greater'
    else:
        current = cfg.get('val_evaluator')
        evaluators = list(current) if isinstance(current, (list, tuple)) else [current]
        if not any(e and e.get('type') == metric['type'] for e in evaluators):
            cfg['val_evaluator'] = [e for e in evaluators if e] + [metric]
    return cfg
