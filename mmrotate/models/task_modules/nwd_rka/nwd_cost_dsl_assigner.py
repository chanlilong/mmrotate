# Copyright (c) OpenMMLab. All rights reserved.
"""DSL whose matching uses NWD while the soft targets stay IoU.

NWD-RKA's headline result is "use NWD instead of IoU as the assignment
metric". In RTMDet's dynamic soft-label assignment (DSL) the IoU between the
*predicted* box and the GT plays three roles:

1. the ``-log(IoU)`` term and the classification soft label inside the cost,
2. dynamic k (the sum of each GT's top-``topk`` IoUs),
3. the QFL soft target and box-loss weight of the chosen positives.

Here roles 1 and 2 use ``iou_calculator`` (NWD in the configs) and role 3 uses
``quality_calculator`` (rotated IoU by default). Using NWD for role 3 as well
is what made the head learn confident negative-size boxes on SODA-A, because
NWD only sees ``w**2`` and ``h**2``.
"""

from mmdet.models.task_modules.assigners import AssignResult
from mmengine.structures import InstanceData

from mmrotate.registry import TASK_UTILS

from .nwd_calculator import to_box_tensor
from .ranking_dsl_assigner import RankingDynamicSoftLabelAssigner


@TASK_UTILS.register_module()
class NWDCostDynamicSoftLabelAssigner(RankingDynamicSoftLabelAssigner):
    """:class:`RankingDynamicSoftLabelAssigner` with a separate soft-target metric.

    The candidates are the priors inside a GT plus each GT's ``rka_topk``
    NWD-ranked priors (``rka_topk=0`` gives stock DSL candidates). The cost
    and dynamic k use ``iou_calculator``. The ``max_overlaps`` of the
    positives, which RTMDet uses as the soft classification target and box
    weight, are then recomputed with ``quality_calculator`` between each
    positive's decoded box and its GT (detached).

    Args:
        quality_calculator (dict): Metric for the soft targets.
            Defaults to ``dict(type='RBboxOverlaps2D')``.
        **kwargs: :class:`RankingDynamicSoftLabelAssigner` arguments; set
            ``iou_calculator=dict(type='RBboxNWD2D', constant=C)``.
    """

    def __init__(self, quality_calculator: dict | None = None, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.quality_calculator = TASK_UTILS.build(
            quality_calculator or dict(type='RBboxOverlaps2D')
        )

    def assign(
        self,
        pred_instances: InstanceData,
        gt_instances: InstanceData,
        gt_instances_ignore: InstanceData | None = None,
        **kwargs: object,
    ) -> AssignResult:
        """DSL assignment by ``iou_calculator``, soft targets by ``quality_calculator``."""
        result = super().assign(pred_instances, gt_instances, gt_instances_ignore, **kwargs)
        pos = result.gt_inds > 0
        if pos.any():
            pred_bboxes = to_box_tensor(pred_instances.bboxes)[pos].detach()
            gt_bboxes = to_box_tensor(gt_instances.bboxes)[result.gt_inds[pos] - 1]
            quality = self.quality_calculator(pred_bboxes, gt_bboxes, is_aligned=True)
            result.max_overlaps[pos] = quality.to(result.max_overlaps.dtype)
        return result
