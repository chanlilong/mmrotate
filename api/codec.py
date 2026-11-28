# Copyright (c) OpenMMLab. All rights reserved.
"""PNG tiles on the wire <-> numpy arrays."""

from __future__ import annotations

import base64
import binascii

import cv2
import numpy as np


class BadImageError(ValueError):
    """A tile that is not base64 or not a decodable image (answered with HTTP 400)."""


def to_three_channels(img: np.ndarray) -> np.ndarray:
    """Any band count -> ``[H, W, 3]``, the way the qgis_annotations server does it.

    - grey: repeated into all three channels;
    - grey + alpha: the grey channel, repeated;
    - BGR: unchanged;
    - BGRA: alpha dropped;
    - more than four bands: the first three.

    Wherever an alpha channel is 0 (transparent), every channel is set to 0, the same as the
    server's nodata fill. The dtype is kept.
    """
    if img.ndim == 2:
        img = img[..., None]
    if img.ndim != 3 or img.shape[2] == 0:
        raise BadImageError(f'image has an unexpected shape {img.shape}')
    bands = img.shape[2]
    alpha = img[..., bands - 1] if bands in (2, 4) else None
    out = np.repeat(img[..., :1], 3, axis=2) if bands < 3 else img[..., :3]
    if alpha is not None:
        out = np.where((alpha == 0)[..., None], 0, out).astype(img.dtype)
    return np.ascontiguousarray(out)


def decode_image(data: str) -> np.ndarray:
    """Base64 image -> ``[H, W, 3]`` **BGR** in the file's own dtype (uint8, uint16, ...).

    The qgis server sends 8-bit RGB PNGs: ``cv2.imdecode`` returns them as BGR, which is what
    mmdet's pipeline and preprocessor expect (``LoadImageFromFile`` reads BGR, and
    ``bgr_to_rgb`` flips it for the network). Anything else that cv2 can decode is accepted too:

    - 16-bit PNG or TIFF keeps its dtype (:class:`api.imaging.ImageNorm` makes it uint8);
    - grey and alpha are turned into three channels by :func:`to_three_channels`.
    """
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as e:
        raise BadImageError(f'image is not valid base64: {e}') from e
    buf = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if buf.size else None
    if img is None:
        raise BadImageError('image is not a decodable PNG (or other image cv2 reads)')
    return to_three_channels(img)


decode_png = decode_image  # the old name


def encode_png(bgr: np.ndarray) -> str:
    """``[H, W, 3]`` uint8 BGR -> base64 PNG (true RGB colours in the file)."""
    ok, buf = cv2.imencode('.png', bgr)
    if not ok:
        raise ValueError('PNG encoding failed')
    return base64.b64encode(buf.tobytes()).decode()
