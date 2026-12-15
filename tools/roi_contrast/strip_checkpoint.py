# Copyright (c) OpenMMLab. All rights reserved.
"""Keep only some modules of a checkpoint, so the rest of a model starts from its init.

``load_from`` loads a checkpoint non-strictly: keys it lacks keep the model's
``init_weights`` values. A checkpoint stripped to ``backbone.``, ``neck.`` and
``bbox_head.cls_convs.`` therefore starts the classifier and the box branch afresh on a
trained encoder: the frozen-baseline control of configs/soda_dinov3_roi_contrast (BZ)::

    python tools/roi_contrast/strip_checkpoint.py IN.pth OUT.pth \\
        --keep backbone. neck. bbox_head.cls_convs.

Only ``state_dict`` is written (with EMA, mmengine stores the averaged weights there); the
optimizer state, ``ema_state_dict`` and the message hub are dropped.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch


def strip_state_dict(state: dict, keep: Sequence[str]) -> dict:
    """The entries of ``state`` whose key starts with one of ``keep``."""
    prefixes = tuple(keep)
    return {k: v for k, v in state.items() if k.startswith(prefixes)}


def strip_checkpoint(src: str | Path, dst: str | Path, keep: Sequence[str]) -> dict:
    """Write ``src`` reduced to the ``keep`` prefixes to ``dst``; returns what was written."""
    ckpt = torch.load(src, map_location='cpu', weights_only=False)
    state = ckpt.get('state_dict', ckpt)
    kept = strip_state_dict(state, keep)
    if not kept:
        raise SystemExit(f'no key of {src} starts with any of {list(keep)}')
    meta = {'stripped_from': str(src), 'kept_prefixes': list(keep)}
    out = {'state_dict': kept, 'meta': meta}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('src')
    p.add_argument('dst')
    p.add_argument('--keep', nargs='+', required=True, help='key prefixes to keep')
    args = p.parse_args(argv)
    out = strip_checkpoint(args.src, args.dst, args.keep)
    print(f'{len(out["state_dict"])} tensors kept ({", ".join(args.keep)}) -> {args.dst}')


if __name__ == '__main__':
    main()
