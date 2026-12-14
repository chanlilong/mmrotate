# Copyright (c) OpenMMLab. All rights reserved.
"""Cross-batch memory (XBM, Wang et al. CVPR 2020) of projector outputs.

A detection batch holds few images, so its RoIs are correlated and rare classes are often
missing. Embeddings drift slowly, so those of the last iterations can stand in as extra
negatives (and, with their class, as SupCon positives).
"""

from __future__ import annotations

import torch
from torch import Tensor


class CrossBatchMemory:
    """A ring buffer of detached embeddings and their classes.

    It is a plain object, not a module: it is in no checkpoint, no EMA and no optimizer.

    Args:
        size: Embeddings kept; 0 turns the memory off.
        start_iter: Training iterations before the memory is read (it fills from the
            first one, but early embeddings move too fast to be compared with).
    """

    def __init__(self, size: int = 8192, start_iter: int = 1000) -> None:
        self.size = int(size)
        self.start_iter = int(start_iter)
        self.iters = 0
        self._z: Tensor | None = None
        self._labels: Tensor | None = None
        self._ptr = 0
        self._filled = 0

    def __deepcopy__(self, memo: dict) -> CrossBatchMemory:
        # The EMA hook deep-copies the model: its copy starts with an empty memory.
        return CrossBatchMemory(self.size, self.start_iter)

    def __len__(self) -> int:
        return self._filled

    def read(self) -> tuple[Tensor | None, Tensor | None]:
        """``(embeddings, classes)`` to compare with, or ``(None, None)`` while warming up."""
        if not self.size or self.iters < self.start_iter or not self._filled:
            return None, None
        return self._z[: self._filled], self._labels[: self._filled]

    @torch.no_grad()
    def write(self, z: Tensor, labels: Tensor) -> None:
        """Add a batch's embeddings (called once per training iteration)."""
        self.iters += 1
        if not self.size or z.shape[0] == 0:
            return
        z, labels = z.detach().float(), labels.detach()
        if self._z is None or self._z.device != z.device or self._z.shape[1] != z.shape[1]:
            self._z = z.new_zeros(self.size, z.shape[1])
            self._labels = labels.new_full((self.size,), -1)
            self._ptr = self._filled = 0
        if z.shape[0] > self.size:
            z, labels = z[-self.size :], labels[-self.size :]
        idx = (self._ptr + torch.arange(z.shape[0], device=z.device)) % self.size
        self._z[idx] = z
        self._labels[idx] = labels
        self._ptr = int((self._ptr + z.shape[0]) % self.size)
        self._filled = min(self.size, self._filled + z.shape[0])
