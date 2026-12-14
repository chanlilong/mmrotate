# Copyright (c) OpenMMLab. All rights reserved.
"""The similarity service: ``GET /health`` and ``POST /embed`` of qgis_annotations'
``docs/SIMILARITY_API.md``, plus what lets an admin tune it without a restart.

One model, many ways to read features off it. The spec the service started with (a
profile, ``--sim-*`` flags or the default) is still what ``/health`` describes and what a
bare ``/embed`` answers with, so a client that knows nothing of the rest sees no change.
On top of that:

- ``/health`` ``offers`` says which sources this model has (backbone, neck, class head,
  box head -- a head source only when the head is one this code can read), each level's
  stride and channels, the strides a grid may have, and which sources have a fitted PCA;
- ``/embed`` takes optional ``features`` (source, levels, fusion, out_stride, projection,
  dim): another way of reading the same forward pass, with **its own feature space**;
- ``/describe`` answers what ``features`` would be -- identity, dims, tile -- without
  embedding anything, which is what a client records before it asks for grids;
- ``/fit`` fits a PCA for a source from tiles the client sends (its own imagery), once
  at full width; every narrower PCA is its leading axes (``Projector.sliced``).

Each such reading is a :class:`Variant`. Nothing here is global state a request can
change for another client: a request names its features, and a fit only ever *adds* a
projection (re-fitting one that exists must be asked for, and makes a new space).
"""

from __future__ import annotations

import base64
import json
import logging
import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from . import tiling
from .codec import BadImageError, decode_image
from .features import (
    FUSIONS,
    PROJECTIONS,
    SOURCES,
    FeatureExtractor,
    FeatureSpec,
    Moments,
    Projector,
    base_key,
    batch_inputs,
    default_spec,
    dequantize,
    embed_info,
    fuse,
    natural_reading,
    postprocess,
    quantize,
    spec_digest,
)
from .model import LoadedModel
from .profile import load_profile, save_profile

log = logging.getLogger('api')

#: variants kept ready (a variant is a spec and a few numbers; the model is shared)
MAX_VARIANTS = 16
#: an /embed slower than this is logged as a WARNING (a client waits on every tile)
SLOW_EMBED_S = 30.0
#: the widest PCA a fit keeps: wider than any head is worth serving
MAX_FIT_DIM = 512
#: cells sampled from each tile sent to ``/fit``
FIT_CELLS = 512
#: PCA widths ``offers`` reports the kept variance for
REPORT_DIMS = (16, 32, 64, 96, 128, 192, 256, 384, 512)
#: the request fields that select features (anything else is refused, not ignored)
FEATURE_FIELDS = ('source', 'levels', 'fusion', 'level_norm', 'out_stride', 'projection', 'dim')


# --------------------------------------------------------------------------- schemas
class SimilarityHealth(BaseModel):
    """``GET /health`` of a similarity service (SIMILARITY_API.md section 2)."""

    kind: str = 'similarity'
    capabilities: list[str] = Field(default_factory=lambda: ['embed'])
    ready: bool = True
    backend: str = 'mmrotate-api'
    native_size: int = Field(description='largest tile side the server sends, in source px')
    out_stride: int = Field(description='source px per output cell; divides native_size')
    feature_dim: int
    model_version: str
    feature_space: str
    scale: float = Field(1.0, description='always 1: the service never resamples inside')
    patch_size: int | None = None
    model_name: str
    dtype: str = 'int8'
    precision: str
    device: str
    gsd_m: float | None = Field(
        None,
        description='m/px the qgis server resamples every image to before /embed (it adds '
        '+gsd<g> to the feature space); absent: tiles are source pixels',
    )
    input_size: list[int]
    pad_mode: str
    patch_overlap: int
    features: dict = Field(description='the feature spec and projection served by default')
    offers: dict = Field(
        default_factory=dict,
        description='what else /embed can serve when asked (capability feature_options): '
        'sources with their levels, strides, fusions, projections and fitted PCAs',
    )
    timings: dict = Field(
        default_factory=dict, description='recent /embed requests: count and median ms'
    )


class EmbedRequest(BaseModel):
    image: str = Field(
        description=(
            'base64 PNG, RGB, at most native_size a side: source pixels, or '
            'resampled to gsd_m by the server when /health reports one'
        )
    )
    features: dict | None = Field(
        None,
        description='optional: read other features off the same model (see /health '
        'offers); absent = what /health describes. Its feature space is its own.',
    )


class EmbedResponse(BaseModel):
    height: int = Field(description='ceil(H / stride)')
    width: int = Field(description='ceil(W / stride)')
    dim: int
    stride: int
    dtype: str = 'int8'
    scale: float = Field(127.0, description='divide the values by it to get unit vectors')
    data: str = Field(description='base64 of the C-order [height, width, dim] array')
    feature_space: str | None = Field(None, description='the space these vectors are in')


class DescribeRequest(BaseModel):
    features: dict | None = Field(None, description='as in /embed; absent = the default')


class Description(BaseModel):
    """What ``features`` would be served as: what a client records before it embeds."""

    feature_space: str
    model_version: str
    feature_dim: int
    out_stride: int
    native_size: int
    patch_size: int
    dtype: str
    features: dict
    is_default: bool
    cells_per_tile: int = Field(description='cells of a full native_size tile')
    bytes_per_tile: int = Field(description='int8 bytes of a full tile, before base64')


class FitRequest(BaseModel):
    features: dict | None = Field(
        None, description='the features to fit a PCA for (any projection asked is ignored)'
    )
    images: list[str] = Field(default_factory=list, description='base64 PNG tiles, as /embed')
    reset: bool = Field(False, description='forget what was gathered for these features first')
    finish: bool = Field(False, description='fit from what was gathered and serve it')
    replace: bool = Field(
        False,
        description='with finish: replace a PCA already fitted for these features. That '
        'changes its feature space: grids and trained classes made with it stay with the '
        'old one, which this service then no longer serves.',
    )


class FitStatus(BaseModel):
    key: str
    features: dict
    n_images: int
    n_vectors: int
    fitted: bool
    max_dim: int | None = None
    kept_variance: dict = Field(default_factory=dict)
    digest: str | None = None


# --------------------------------------------------------------------------- variants
@dataclass
class Variant:
    """One way of reading features off the model: a spec, its projection, its identity."""

    spec: FeatureSpec
    projector: Projector | None
    feature_dim: int
    tile_size: int
    patch_overlap: int
    feature_space: str
    model_version: str
    is_default: bool = False

    @property
    def out_stride(self) -> int:
        return self.spec.out_stride

    def features(self) -> dict:
        proj = None
        if self.projector is not None and self.spec.projection != 'none':
            proj = {
                'kind': self.projector.kind,
                'dim': self.projector.out_dim,
                'whiten': self.projector.whiten,
                'digest': self.projector.digest(),
            }
        return {**self.spec.to_dict(), 'projector': proj}


@dataclass
class Fit:
    """A PCA fitted for one source at full width, and where it came from."""

    spec: FeatureSpec  # the features before projection (``FeatureSpec.base``)
    projector: Projector
    n_vectors: int = 0
    n_images: int = 0
    origin: str = 'fit'  # 'fit' (POST /fit) or 'profile' (given at start)


@dataclass
class _Gathering:
    spec: FeatureSpec
    moments: Moments
    n_images: int = 0
    seed: int = 0


class NotOfferedError(ValueError):
    """The features asked for are not something this model can serve (a 400)."""


def _clean(features: dict | None) -> dict:
    """The request's ``features`` as spec overrides; unknown fields are an error."""
    if not features:
        return {}
    unknown = sorted(set(features) - set(FEATURE_FIELDS))
    if unknown:
        raise NotOfferedError(f'unknown feature option(s) {unknown}; known: {list(FEATURE_FIELDS)}')
    out = {k: v for k, v in features.items() if v is not None or k in ('levels', 'dim')}
    if isinstance(out.get('levels'), str):
        text = out['levels'].strip().lower()
        out['levels'] = None if text in ('all', '') else [int(v) for v in text.split(',')]
    return out


# --------------------------------------------------------------------------- service
class SimilarityService:
    """Embeds one tile into a grid of unit vectors at ``out_stride``.

    ``gsd_m`` is only advertised: the qgis_annotations server resamples every image to it
    before ``/embed``, so a tile arrives at the scale the model wants and is never resampled
    here (``scale`` is always 1).

    The attributes ``spec``, ``projector``, ``feature_dim``, ``tile_size``,
    ``patch_overlap``, ``feature_space`` and ``model_version`` are the default variant's.
    """

    def __init__(
        self,
        lm: LoadedModel,
        spec: FeatureSpec | None = None,
        projector: Projector | None = None,
        *,
        gsd_m: float | None = None,
        tile_size: int | None = None,
        patch_overlap: int = 128,
        max_batch: int = 8,
        model_version: str | None = None,
        feature_space: str | None = None,
        profile_meta: dict | None = None,
        state_dir: str | Path | None = None,
    ) -> None:
        self.lm = lm
        self.max_batch = max_batch
        self.extractor = FeatureExtractor(lm.model)
        self.gsd_m = gsd_m
        self._tile_asked = int(tile_size or min(lm.input_size))
        self._overlap_asked = int(patch_overlap)
        self._lock = threading.RLock()
        self._variants: OrderedDict[str, Variant] = OrderedDict()
        self._fits: dict[str, Fit] = {}
        self._gathering: dict[str, _Gathering] = {}
        self._catalog: list[dict] | None = None
        self._times: deque[float] = deque(maxlen=200)
        self.state_dir = Path(state_dir) if state_dir else None

        spec = spec or default_spec(lm.model)
        if spec.projection != 'none' and projector is None:
            raise ValueError(
                f'--sim-projection {spec.projection} needs a fitted projection: pass '
                '--similarity-profile (tools/similarity/suggest_api_hyperparameters.py writes one)'
            )
        if projector is not None and spec.projection != 'none':
            if projector.kind != spec.projection:
                raise ValueError(
                    f'profile projection is {projector.kind}, spec asks for {spec.projection}'
                )
        if profile_meta:
            for key, mine in (('input_size', list(lm.input_size)), ('pad_mode', lm.pad_mode)):
                theirs = profile_meta.get(key)
                if theirs is not None and list(theirs) != list(mine) and theirs != mine:
                    log.warning(
                        'profile was tuned with %s=%s but the service runs %s=%s',
                        key,
                        theirs,
                        key,
                        mine,
                    )
        self._load_fits()
        if projector is not None and projector.kind == 'pca':
            # the profile's PCA serves its source at any width up to its own
            self._fits.setdefault(
                base_key(spec, self._extra(spec)),
                Fit(spec.base(), projector, origin='profile'),
            )
        default = self._build(
            spec,
            projector if spec.projection != 'none' else None,
            feature_space=feature_space,
            model_version=model_version,
        )
        default.is_default = True
        self.default = default
        self.spec = default.spec
        self.projector = projector
        self.feature_dim = default.feature_dim
        self.tile_size = default.tile_size
        self.patch_overlap = default.patch_overlap
        self.feature_space = default.feature_space
        self.model_version = default.model_version

    # ---------------------------------------------------------------- variants
    def _extra(self, spec: FeatureSpec) -> dict:
        """What else an identity depends on: the window the model sees."""
        lm = self.lm
        extra: dict = {'input': list(lm.input_size), 'pad': lm.pad_mode}
        tile = tiling.snap_down(self._tile_asked, spec.out_stride)
        if tile > min(lm.input_size):
            extra['overlap'] = int(round(self._overlap_asked / spec.out_stride)) * spec.out_stride
        return extra

    def _build(
        self,
        spec: FeatureSpec,
        projector: Projector | None,
        *,
        feature_space: str | None = None,
        model_version: str | None = None,
    ) -> Variant:
        """A variant for ``spec``: checked against the model, measured, named."""
        lm = self.lm
        s = spec.out_stride
        for side, what in ((lm.input_w, 'input width'), (lm.input_h, 'input height')):
            tiling.check_divisible(side, s, what, f'similarity out_stride {s}; set --input-size')
        tile = tiling.snap_down(self._tile_asked, s)
        if tile != self._tile_asked:
            log.info('similarity tile size %d snapped to %d (out_stride)', self._tile_asked, tile)
        overlap = int(round(self._overlap_asked / s)) * s
        if tile > min(lm.input_size):
            tiling.window_starts(tile, min(lm.input_size), overlap, s)
        variant = Variant(spec, projector, 0, tile, overlap, '', '')
        variant.feature_dim = self._probe_dim(variant)
        digest = spec_digest(spec, projector, self._extra(spec))
        name = lm.model_name[:60]
        space = (
            f'{name}+w{lm.weights_digest}+{spec.tag()}+f{digest}'
            f'-m{lm.input_w}x{lm.input_h}s{s}d{variant.feature_dim}'
        )
        if spec.dtype == 'int8':
            space += '-int8'
        variant.feature_space = feature_space or space[:200]
        variant.model_version = model_version or f'{space}-{lm.precision}-t{tile}'
        return variant

    def variant(self, features: dict | None = None) -> Variant:
        """The variant a request's ``features`` names (the default for none).

        Raises :class:`NotOfferedError` for anything this model cannot serve, with the
        reason: an unknown source, a level it lacks, a stride the input does not
        divide by, a PCA nobody fitted.
        """
        asked = _clean(features)
        if not asked:
            return self.default
        try:
            base = self.default.spec
            if 'source' in asked and asked['source'] != base.source:
                # another source is read its own natural way, not the default's
                base = base.replace(projection='none', dim=None, **natural_reading(asked['source']))
            if asked.get('projection', base.projection) != 'pca':
                asked.setdefault('dim', None)
            spec = base.with_overrides({**asked, 'dtype': self.default.spec.dtype})
        except (ValueError, TypeError) as e:
            raise NotOfferedError(str(e)) from e
        key = json.dumps(spec.to_dict(), sort_keys=True)
        with self._lock:
            hit = self._variants.get(key)
            if hit is not None and self._still_current(hit):
                self._variants.move_to_end(key)
                return hit
            projector = self._projector_for(spec)
            try:
                made = self._build(spec, projector)
            except (ValueError, RuntimeError, IndexError) as e:
                raise NotOfferedError(f'{spec.tag()}: {e}') from e
            if made.feature_space == self.default.feature_space:
                return self.default
            self._variants[key] = made
            while len(self._variants) > MAX_VARIANTS:
                self._variants.popitem(last=False)
            return made

    def _still_current(self, variant: Variant) -> bool:
        """A cached PCA variant is stale once its source was fitted again."""
        if variant.spec.projection == 'none':
            return True
        fit = self._fits.get(base_key(variant.spec, self._extra(variant.spec)))
        if fit is None or variant.projector is None:
            return False
        return fit.projector.centring().digest() == variant.projector.centring().digest()

    def _projector_for(self, spec: FeatureSpec) -> Projector | None:
        if spec.projection == 'none':
            return None
        fit = self._fits.get(base_key(spec, self._extra(spec)))
        if fit is None:
            raise NotOfferedError(
                f'no PCA is fitted for {spec.base().tag()}: POST /fit with tiles of your '
                'imagery first (or start the service with a --similarity-profile)'
            )
        if spec.projection == 'center':
            return fit.projector.centring()
        if spec.dim is not None and spec.dim > fit.projector.out_dim:
            raise NotOfferedError(
                f'dim {spec.dim} is wider than the fitted PCA ({fit.projector.out_dim} axes)'
            )
        return fit.projector.sliced(spec.dim)

    # ---------------------------------------------------------------- core
    def _forward(self, crops: list[np.ndarray], variant: Variant | None = None) -> torch.Tensor:
        """Model-px BGR crops (each at most the input size) -> ``[B, h, w, D]`` unit vectors."""
        lm = self.lm
        variant = variant or self.default
        spec = variant.spec
        padded = [lm.window_image(c) for c in crops]
        with lm.lock, torch.inference_mode(), lm.autocast():
            inputs = batch_inputs(lm.model, padded)
            captured = self.extractor.capture(inputs, spec.parts, spec.levels)
            fused = fuse(captured, spec, tuple(inputs.shape[-2:]))
            return postprocess(fused, spec, variant.projector).float()

    def _probe_dim(self, variant: Variant | None = None) -> int:
        variant = variant or self.default
        s = variant.spec.out_stride
        probe = np.full((s * 4, s * 4, 3), 114, np.uint8)
        return int(self._forward([probe], variant).shape[-1])

    def embed_unit(self, tile: np.ndarray, variant: Variant | None = None) -> np.ndarray:
        """BGR uint8 tile -> ``[ceil(h/s), ceil(w/s), D]`` float32 unit vectors."""
        variant = variant or self.default
        H, W = tile.shape[:2]
        s = variant.spec.out_stride
        win_h, win_w = self.lm.input_h, self.lm.input_w
        ys = tiling.window_starts(H, win_h, variant.patch_overlap, s)
        xs = tiling.window_starts(W, win_w, variant.patch_overlap, s)
        y_core = tiling.core_ranges(ys, win_h, H, s)
        x_core = tiling.core_ranges(xs, win_w, W, s)
        jobs = [(iy, ix) for iy in range(len(ys)) for ix in range(len(xs))]
        grid = np.zeros((math.ceil(H / s), math.ceil(W / s), variant.feature_dim), np.float32)
        for start in range(0, len(jobs), self.max_batch):
            chunk = jobs[start : start + self.max_batch]
            crops = [tile[ys[iy] : ys[iy] + win_h, xs[ix] : xs[ix] + win_w] for iy, ix in chunk]
            feats = self._forward(crops, variant).cpu().numpy()
            for (iy, ix), f in zip(chunk, feats, strict=True):
                (ylo, yhi), (xlo, xhi) = y_core[iy], x_core[ix]
                cy0, cy1 = ylo // s, math.ceil(yhi / s)
                cx0, cx1 = xlo // s, math.ceil(xhi / s)
                oy, ox = ys[iy] // s, xs[ix] // s
                grid[cy0:cy1, cx0:cx1] = f[cy0 - oy : cy1 - oy, cx0 - ox : cx1 - ox]
        return grid

    def embed(self, tile: np.ndarray, variant: Variant | None = None) -> EmbedResponse:
        variant = variant or self.default
        h, w = tile.shape[:2]
        if max(h, w) > variant.tile_size:
            raise ValueError(f'tile {w}x{h} is larger than native_size {variant.tile_size}')
        unit = self.embed_unit(tile, variant)
        arr, qscale = quantize(unit, variant.spec.dtype)
        return EmbedResponse(
            height=arr.shape[0],
            width=arr.shape[1],
            dim=arr.shape[2],
            stride=variant.spec.out_stride,
            dtype=variant.spec.dtype,
            scale=qscale,
            data=base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode(),
            feature_space=variant.feature_space,
        )

    # ---------------------------------------------------------------- what is offered
    def catalog(self) -> list[dict]:
        """Every source this model has, with each level's stride and channels.

        One tiny forward pass per source, the first time it is asked for. A source the
        model lacks (a head this code cannot read, no neck) is left out with nothing
        said: ``offers`` lists what can be served, and that is the answer.
        """
        with self._lock:
            if self._catalog is not None:
                return self._catalog
            lm = self.lm
            probe = lm.window_image(np.full((64, 64, 3), 114, np.uint8))
            out: list[dict] = []
            for source in SOURCES:
                try:
                    with lm.lock, torch.inference_mode(), lm.autocast():
                        inputs = batch_inputs(lm.model, [probe])
                        maps = self.extractor.capture(inputs, [(source, None)])[source]
                        size = int(inputs.shape[-2])
                except (ValueError, RuntimeError, AttributeError, IndexError, TypeError) as e:
                    log.info('similarity source %s is not offered: %s', source, e)
                    continue
                levels = [
                    {
                        'index': i,
                        'stride': int(round(size / m.shape[-2])),
                        'channels': int(m.shape[1]),
                    }
                    for i, m in enumerate(maps)
                    if m is not None
                ]
                if not levels:
                    continue
                entry: dict = {'name': source, 'levels': levels}
                if source == 'embed':
                    # Strides it was trained at and how its boxes were pooled.
                    entry.update(embed_info(lm.model) or {})
                if source.startswith('head'):
                    towers = self.extractor._tower((source, None))
                    if towers:
                        entry['stacked_convs'] = len(towers[0])
                out.append(entry)
            self._catalog = out
            return out

    def model_info(self) -> dict:
        """What kind of network this is: its parts, and a ViT's patch if it has one.

        A ViT makes one token per patch, far fewer positions than a CNN's finest
        level; a client that explains the ingest scale to an admin needs to know.
        """
        model = self.lm.model
        out: dict = {}
        for name, attr in (('backbone', 'backbone'), ('neck', 'neck'), ('head', 'bbox_head')):
            part = getattr(model, attr, None)
            out[name] = type(part).__name__ if part is not None else None
        patch = None
        backbone = getattr(model, 'backbone', None)
        if backbone is not None:
            for mod_name, mod in backbone.named_modules():
                if mod_name.split('.')[-1] == 'patch_embed':
                    size = getattr(mod, 'patch_size', None)
                    if isinstance(size, (tuple, list)):
                        size = size[0]
                    if isinstance(size, int) and size > 1:
                        patch = size
                        break
        out['patch_size'] = patch
        return out

    def out_strides(self) -> list[int]:
        """Strides a grid may have: powers of two the input divides by, within the pyramid."""
        strides = [lv['stride'] for src in self.catalog() for lv in src['levels']]
        if not strides:
            return [self.default.spec.out_stride]
        lo, hi = min(strides), max(strides)
        lm = self.lm
        out, s = [], max(1, lo)
        while s <= hi:
            if lm.input_w % s == 0 and lm.input_h % s == 0:
                out.append(s)
            s *= 2
        return out or [self.default.spec.out_stride]

    def offers(self) -> dict:
        fits = []
        with self._lock:
            for key, fit in sorted(self._fits.items()):
                p = fit.projector
                fits.append(
                    {
                        'key': key,
                        'features': fit.spec.to_dict(),
                        'max_dim': p.out_dim,
                        'n_vectors': fit.n_vectors,
                        'origin': fit.origin,
                        'digest': p.digest(),
                        'kept_variance': p.kept([d for d in REPORT_DIMS if d <= p.out_dim]),
                    }
                )
        return {
            'model': self.model_info(),
            'sources': self.catalog(),
            'fusions': list(FUSIONS),
            'out_strides': self.out_strides(),
            'projections': list(PROJECTIONS),
            'fits': fits,
            'default': self.default.spec.to_dict(),
            'dtype': self.default.spec.dtype,
            'can_fit': True,
            'fits_persist': self.state_dir is not None,
        }

    def describe(self, features: dict | None = None) -> Description:
        v = self.variant(features)
        cells = (v.tile_size // v.out_stride) ** 2
        return Description(
            feature_space=v.feature_space,
            model_version=v.model_version,
            feature_dim=v.feature_dim,
            out_stride=v.out_stride,
            native_size=v.tile_size,
            patch_size=v.out_stride,
            dtype=v.spec.dtype,
            features=v.features(),
            is_default=v.is_default,
            cells_per_tile=cells,
            bytes_per_tile=cells * v.feature_dim,
        )

    # ---------------------------------------------------------------- fitting a PCA
    def _fit_path(self, key: str) -> Path | None:
        return None if self.state_dir is None else self.state_dir / f'pca-{key}.npz'

    def _load_fits(self) -> None:
        if self.state_dir is None or not self.state_dir.is_dir():
            return
        for path in sorted(self.state_dir.glob('pca-*.npz')):
            try:
                spec, projector, meta = load_profile(path)
            except Exception:  # noqa: BLE001 - one bad file must not stop the service
                log.exception('similarity fit %s could not be read; ignored', path)
                continue
            if projector is None or projector.kind != 'pca':
                continue
            if meta.get('weights_digest') not in (None, self.lm.weights_digest):
                log.info('similarity fit %s is of other weights; ignored', path.name)
                continue
            self._fits[base_key(spec, self._extra(spec))] = Fit(
                spec.base(),
                projector,
                n_vectors=int(meta.get('n_vectors') or 0),
                n_images=int(meta.get('n_images') or 0),
            )
        if self._fits:
            log.info('similarity: %d fitted PCA(s) from %s', len(self._fits), self.state_dir)

    def fit(
        self,
        features: dict | None,
        tiles: Sequence[np.ndarray],
        *,
        reset: bool = False,
        finish: bool = False,
        replace: bool = False,
    ) -> FitStatus:
        """Gather cells of ``tiles`` for a PCA of ``features``; fit it on ``finish``."""
        asked = dict(_clean(features))
        asked.pop('dim', None)
        asked['projection'] = 'none'
        variant = self.variant(asked)
        base = variant.spec.base()
        key = base_key(base, self._extra(base))
        with self._lock:
            if reset:
                self._gathering.pop(key, None)
            have = self._fits.get(key)
            if finish and have is not None and not replace:
                raise NotOfferedError(
                    f'a PCA is fitted for {base.tag()} already; fitting it again changes '
                    'its feature space (pass replace to mean it)'
                )
            g = self._gathering.get(key)
            if g is None and (tiles or finish):
                g = self._gathering[key] = _Gathering(base, Moments.zeros(variant.feature_dim))
        for tile in tiles:
            if max(tile.shape[:2]) > variant.tile_size:
                raise ValueError(
                    f'tile {tile.shape[1]}x{tile.shape[0]} is larger than native_size '
                    f'{variant.tile_size}'
                )
            unit = self.embed_unit(tile, variant).reshape(-1, variant.feature_dim)
            with self._lock:
                rng = np.random.default_rng(g.seed)
                g.seed += 1
                take = rng.choice(len(unit), size=min(FIT_CELLS, len(unit)), replace=False)
                g.moments.add(torch.from_numpy(unit[take]))
                g.n_images += 1
        with self._lock:
            g = self._gathering.get(key)
            if finish:
                if g is None or g.moments.n < 2 * variant.feature_dim:
                    n = 0 if g is None else g.moments.n
                    raise NotOfferedError(
                        f'{n} vectors gathered for {base.tag()}: a PCA of '
                        f'{variant.feature_dim} dimensions needs at least '
                        f'{2 * variant.feature_dim} (send more tiles)'
                    )
                projector = Projector.from_moments(
                    g.moments, 'pca', min(variant.feature_dim, MAX_FIT_DIM)
                )
                fit = Fit(base, projector, n_vectors=g.moments.n, n_images=g.n_images)
                self._fits[key] = fit
                self._gathering.pop(key, None)
                self._variants.clear()
                path = self._fit_path(key)
                if path is not None:
                    save_profile(
                        path,
                        base,
                        projector,
                        {
                            'n_vectors': fit.n_vectors,
                            'n_images': fit.n_images,
                            'weights_digest': self.lm.weights_digest,
                            'input_size': list(self.lm.input_size),
                            'pad_mode': self.lm.pad_mode,
                        },
                    )
                log.info(
                    'similarity: PCA fitted for %s on %d vectors of %d tiles',
                    base.tag(),
                    fit.n_vectors,
                    fit.n_images,
                )
                g = None
            have = self._fits.get(key)
            p = have.projector if have is not None else None
            return FitStatus(
                key=key,
                features=base.to_dict(),
                n_images=g.n_images if g is not None else (have.n_images if have else 0),
                n_vectors=g.moments.n if g is not None else (have.n_vectors if have else 0),
                fitted=have is not None,
                max_dim=p.out_dim if p is not None else None,
                kept_variance=(
                    p.kept([d for d in REPORT_DIMS if d <= p.out_dim]) if p is not None else {}
                ),
                digest=p.digest() if p is not None else None,
            )

    # ---------------------------------------------------------------- health
    def timed(self, ms: float) -> None:
        self._times.append(ms)

    def health(self) -> SimilarityHealth:
        lm = self.lm
        d = self.default
        times = sorted(self._times)
        return SimilarityHealth(
            capabilities=['embed', 'feature_options', 'describe', 'fit'],
            native_size=d.tile_size,
            out_stride=d.spec.out_stride,
            feature_dim=d.feature_dim,
            model_version=d.model_version,
            feature_space=d.feature_space,
            patch_size=d.spec.out_stride,
            model_name=lm.model_name,
            dtype=d.spec.dtype,
            precision=lm.precision,
            device=lm.device,
            gsd_m=self.gsd_m,
            input_size=list(lm.input_size),
            pad_mode=lm.pad_mode,
            patch_overlap=d.patch_overlap,
            features=d.features(),
            offers=self.offers(),
            timings=(
                {'embed_requests': len(times), 'embed_ms_median': round(times[len(times) // 2], 1)}
                if times
                else {}
            ),
        )

    def self_test(self) -> None:
        """A random full tile and a short one: grid shape, unit norms, no zero vectors."""
        rng = np.random.default_rng(0)
        n, s = self.tile_size, self.spec.out_stride
        for h, w in ((n, n), (max(1, n // 3) + 5, n)):
            tile = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
            out = self.embed(tile)
            want = (math.ceil(h / s), math.ceil(w / s))
            if (out.height, out.width) != want or out.dim != self.feature_dim:
                raise RuntimeError(
                    f'similarity self-test: grid {out.height}x{out.width}x{out.dim} for a '
                    f'{w}x{h} tile, expected {want[0]}x{want[1]}x{self.feature_dim}'
                )
            dtype = {'int8': np.int8, 'float16': np.float16, 'float32': np.float32}[out.dtype]
            arr = np.frombuffer(base64.b64decode(out.data), dtype).reshape(want + (out.dim,))
            norms = np.linalg.norm(dequantize(arr, out.scale), axis=-1)
            if norms.min() < 0.8 or norms.max() > 1.2:
                raise RuntimeError(
                    f'similarity self-test: vector norms {norms.min():.3f}..{norms.max():.3f}'
                )
        log.info(
            'similarity self-test passed (tile %d, stride %d, dim %d, space %s, %s); offers %s',
            self.tile_size,
            s,
            self.feature_dim,
            self.feature_space,
            f'gsd_m {self.gsd_m:g}: the server resamples to it'
            if self.gsd_m
            else 'no gsd_m: tiles at source pixels',
            ', '.join(src['name'] for src in self.catalog()) or 'nothing else',
        )


# --------------------------------------------------------------------------- router
def _decode(images: list[str], svc: SimilarityService) -> list[np.ndarray]:
    """Base64 tiles -> uint8 BGR tiles, normalised by the model's ``--image-norm``."""
    try:
        return svc.lm.image_norm.prepare([decode_image(image) for image in images])
    except BadImageError as e:
        raise HTTPException(400, detail=str(e)) from e


def make_router(get_service: Callable[[], SimilarityService]) -> APIRouter:
    router = APIRouter(tags=['similarity'])

    def variant_of(svc: SimilarityService, features: dict | None) -> Variant:
        try:
            return svc.variant(features)
        except NotOfferedError as e:
            raise HTTPException(400, detail=str(e)) from e

    @router.get(
        '/health',
        response_model=SimilarityHealth,
        response_model_exclude_none=True,
        summary='Similarity service identity, tile size, stride, feature space and offers',
    )
    def health() -> SimilarityHealth:
        return get_service().health()

    @router.post(
        '/describe',
        response_model=Description,
        summary='What a set of features would be served as (identity and sizes), no embedding',
        responses={400: {'description': 'features this model cannot serve, and why'}},
    )
    def describe(req: DescribeRequest) -> Description:
        try:
            return get_service().describe(req.features)
        except NotOfferedError as e:
            raise HTTPException(400, detail=str(e)) from e

    @router.post(
        '/embed',
        response_model=EmbedResponse,
        response_model_exclude_none=True,
        summary='Grid of unit feature vectors for one tile (at gsd_m when /health has one)',
        responses={
            400: {
                'description': 'bad PNG, tile larger than native_size, or features '
                'this model cannot serve'
            }
        },
    )
    def embed(req: EmbedRequest, response: Response) -> EmbedResponse:
        svc = get_service()
        t0 = time.perf_counter()
        variant = variant_of(svc, req.features)
        tile = _decode([req.image], svc)[0]
        t1 = time.perf_counter()
        h, w = tile.shape[:2]
        if max(h, w) > variant.tile_size:
            raise HTTPException(
                400, detail=f'tile {w}x{h} is larger than native_size {variant.tile_size}'
            )
        try:
            out = svc.embed(tile, variant)
        except Exception as e:  # noqa: BLE001 - report the model's failure to the client
            log.exception('embed failed')
            raise HTTPException(500, detail=f'{type(e).__name__}: {e}'[:500]) from e
        t2 = time.perf_counter()
        decode_ms, embed_ms = (t1 - t0) * 1e3, (t2 - t1) * 1e3
        svc.timed(decode_ms + embed_ms)
        response.headers['Server-Timing'] = f'decode;dur={decode_ms:.1f}, embed;dur={embed_ms:.1f}'
        # INFO, not DEBUG: a client stuck on one tile (qgis_annotations' "tile 19/20")
        # could not tell a silent log from a request that never arrived
        slow = (decode_ms + embed_ms) / 1e3 > SLOW_EMBED_S
        log.log(
            logging.WARNING if slow else logging.INFO,
            'embed %dx%d %s: decode %.0f ms, embed %.0f ms, %d cells x %d%s',
            w,
            h,
            variant.spec.tag(),
            decode_ms,
            embed_ms,
            out.height * out.width,
            out.dim,
            f' (slow: over {SLOW_EMBED_S:g} s)' if slow else '',
        )
        return out

    @router.post(
        '/fit',
        response_model=FitStatus,
        summary='Fit a PCA for a source from tiles of the client imagery (in batches)',
        responses={
            400: {
                'description': 'features not offered, too few vectors, or a fit '
                'that exists and was not asked to be replaced'
            }
        },
    )
    def fit(req: FitRequest) -> FitStatus:
        svc = get_service()
        tiles = _decode(req.images, svc)
        try:
            return svc.fit(
                req.features, tiles, reset=req.reset, finish=req.finish, replace=req.replace
            )
        except NotOfferedError as e:
            raise HTTPException(400, detail=str(e)) from e
        except ValueError as e:
            raise HTTPException(400, detail=str(e)) from e

    return router
