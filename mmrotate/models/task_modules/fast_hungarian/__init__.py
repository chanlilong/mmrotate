# Copyright (c) OpenMMLab. All rights reserved.
"""Fast Hungarian (one-to-one / one-to-few) assignment for dense rotated detectors.

``FastHungarianAssigner`` prunes candidates per GT, takes each GT's cheapest
candidate and re-solves only the collisions exactly. The batched Hungarian
solver is the Triton kernel of https://github.com/Borda/torch-hungarian
(Apache-2.0), vendored in ``lsa_triton.py``; SciPy is the CPU fallback.
"""

from .fast_hungarian_assigner import FastHungarianAssigner
from .lsa import batch_lsa, triton_available
from .matching import match

__all__ = ['FastHungarianAssigner', 'batch_lsa', 'match', 'triton_available']
