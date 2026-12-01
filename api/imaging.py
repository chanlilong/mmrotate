# Copyright (c) OpenMMLab. All rights reserved.
"""What a decoded tile goes through before the model: the ``--image-norm`` policy.

``mmdet.DetDataPreprocessor`` expects uint8 BGR (0-255). Today the qgis_annotations server
always sends 8-bit RGB PNGs: each band is stretched between its 2nd and 98th percentiles, and
nodata and padding are 0. A tile can still arrive in another dtype (a 16-bit PNG, say), and some
models were trained on histogram-equalised imagery. This module decides, once at start-up, what
each tile becomes:

- ``equalize``: every tile is histogram-equalised to uint8 (one joint CDF over the bands,
  zero pixels ignored), for models trained with equalisation.
- ``passthrough``: uint8 tiles go to the model untouched; any other dtype is equalised to
  uint8.
- ``none``: uint8 tiles only; any other dtype is refused (HTTP 400).

The ``--image-norm`` flag can also be ``auto`` (the default). That becomes ``equalize`` when a
pipeline in the config has a histogram-equalising step, and ``passthrough`` otherwise.

The policy is applied to whole tiles, right after decoding. Every window cut from a large tile,
and both services, therefore see the same mapping.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from mmengine.config import Config

from mmrotate.datasets.transforms.hist_equalize import equalize_batch_to_uint8, has_numba, warmup

from .codec import BadImageError

FLAG_CHOICES = ('auto', 'equalize', 'none')
MODES = ('equalize', 'passthrough', 'none')

# A pipeline step that equalises histograms: HistEqualizeToUint8, or another fork's
# equalising loader. mmdet's random ``Equalize`` augmentation is not one: it runs on a
# fraction of training images only.
_EQUALIZING_STEP = re.compile(r'hist|equali[sz]', re.IGNORECASE)
_NOT_EQUALIZING = ('Equalize',)


def _kind(step_type: object) -> str:
    name = step_type if isinstance(step_type, str) else getattr(step_type, '__name__', '')
    return str(name).split('.')[-1]


def _pipeline_steps(node: object, where: str = '') -> Iterator[tuple[str, str]]:
    """``(step type, where)`` for every step of every pipeline in a config, wrappers included.

    A pipeline is a list under a key ending in ``pipeline`` (``train_pipeline``, a dataset's
    ``pipeline``, ...).
    """
    if isinstance(node, dict):
        for key, value in node.items():
            here = f'{where}.{key}' if where else str(key)
            if str(key).endswith('pipeline') and isinstance(value, list | tuple):
                for step in value:
                    if isinstance(step, dict) and 'type' in step:
                        yield _kind(step['type']), here
            else:
                yield from _pipeline_steps(value, here)
    elif isinstance(node, list | tuple):
        for i, value in enumerate(node):
            yield from _pipeline_steps(value, f'{where}[{i}]')


def equalizing_step(cfg: Config) -> tuple[str, str] | None:
    """The first histogram-equalising pipeline step of ``cfg`` as ``(type, where)``, or None."""
    for kind, where in _pipeline_steps(cfg.to_dict()):
        if kind not in _NOT_EQUALIZING and _EQUALIZING_STEP.search(kind):
            return kind, where
    return None


@dataclass(frozen=True)
class ImageNorm:
    """The resolved ``--image-norm`` policy (see the module docstring)."""

    mode: str = 'passthrough'
    source: str = 'default'

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f'image norm mode must be one of {MODES}, got {self.mode!r}')

    def prepare(self, images: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Decoded ``[H, W, 3]`` tiles (any dtype) -> uint8 BGR tiles for the model.

        Raises :class:`BadImageError` (HTTP 400) for a non-uint8 tile under ``none``.
        """
        out = list(images)
        if self.mode == 'equalize':
            todo = list(range(len(out)))
        else:
            todo = [k for k, im in enumerate(out) if im.dtype != np.uint8]
            if todo and self.mode == 'none':
                k = todo[0]
                raise BadImageError(
                    f'tile {k} is {out[k].dtype}, and this service takes 8-bit tiles only '
                    '(start it with --image-norm auto to equalise other dtypes to 8 bits)'
                )
        for k, im in zip(todo, equalize_batch_to_uint8([out[k] for k in todo]), strict=True):
            out[k] = im
        return out

    def prepare_one(self, image: np.ndarray) -> np.ndarray:
        return self.prepare([image])[0]

    def describe(self) -> str:
        return f'{self.mode} ({self.source})'


def resolve_image_norm(cfg: Config, flag: str = 'auto') -> ImageNorm:
    """``--image-norm`` -> :class:`ImageNorm`; ``auto`` looks for an equalising step in ``cfg``."""
    if flag not in FLAG_CHOICES:
        raise ValueError(f'--image-norm must be one of {FLAG_CHOICES}, got {flag!r}')
    if flag == 'equalize':
        return ImageNorm('equalize', '--image-norm equalize')
    if flag == 'none':
        return ImageNorm('none', '--image-norm none')
    found = equalizing_step(cfg)
    if found is not None:
        return ImageNorm('equalize', f'auto: config step {found[0]!r} in {found[1]}')
    return ImageNorm('passthrough', 'auto: no equalising step in the config')


def warm_up() -> str:
    """Compile the equalisation kernels now; returns the backend in use."""
    return 'numba' if warmup(parallel=True) and has_numba() else 'numpy'
