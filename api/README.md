# mmrotate REST API for qgis_annotations

Serves an mmrotate **single-stage** detector (RTMDet and friends: the `work_dirs/soda_dinov3`
models, the stock `configs/rotated_rtmdet`, Retina-style heads, ...) over the two REST
contracts of qgis_annotations:

| Service | Endpoints | Contract | Registered in the admin as |
|---|---|---|---|
| Detector | `GET /detector/health`, `POST /detector/detect` | `docs/DETECTOR_API.md` | *Setup → AI services*, kind **fixed classes**, address `http://<host>:8200/detector` |
| Similarity | `GET /similarity/health`, `POST /similarity/embed` | `docs/SIMILARITY_API.md` | kind **Similarity features**, address `http://<host>:8200/similarity` |

One process loads the model once and serves both, so it sits in GPU memory once. When only
one service is enabled (`--services detector` or `--services similarity`) it is also served
at the root (`/health`, `/detect` or `/embed`), and the bare `http://<host>:8200` works as the
address. `GET /` lists what an instance serves. Swagger UI is at `/docs` and ReDoc at
`/redoc`. Both are **served from `api/static`**, so they work on an airgapped network.

The detector can also run as a **TensorRT engine** converted with `tools/tensorrt/convert.py`
(`python -m api --tensorrt DEPLOY_DIR`). Such an instance serves the detector only; see
[Serving a TensorRT engine](#serving-a-tensorrt-engine).

## Quick start

You need the training config and the checkpoint, nothing else: the backbone's pretrained
weights are never downloaded, because everything comes from the checkpoint.

```bash
# in the repo's one image, docker/Dockerfile (or any env with this repo on PYTHONPATH plus
# docker/requirements/requirements-api.txt)
python -m api --config work_dirs/soda_dinov3/<run>/<run>.yaml \
              --weights work_dirs/soda_dinov3/<run>/epoch_6.pth \
              --gsd 0.5 --model-name soda-vitdet
```

Docker: the repo has one image, `voltronix-mmrotate-dev` (`docker/Dockerfile`), which includes
the API's packages from tag 2026.11.23. The service runs from the mounted repo, and `api/`
carries the Swagger UI / ReDoc assets, so nothing is fetched (airgapped-friendly):

```bash
MODEL_DIR=/path/to/model GSD_M=0.5 \
    docker compose -f docker/docker-compose.yaml --profile api up -d mmrotate-api
```

The `mmrotate-api` compose service is driven by `MMROTATE_API_*` environment variables.
`docker/README.md` has the equivalent `docker run` line, and the `docker save` / `docker load`
steps for carrying the image (a `.tar.gz` in `docker/`) to the airgapped side.
Every flag below has an environment form: `--detector-tile-size` is
`MMROTATE_API_DETECTOR_TILE_SIZE`, and a flag on the command line wins over the environment.

Start-up loads the model and runs a **self-test** (a grey and a random tile through each
service) before listening. A config and checkpoint that don't fit therefore fail at
`docker run`, not on an annotator's click. The class list comes from the checkpoint's
`meta.dataset_meta` (else the config, else the dataset class) and must match the head's
`num_classes`.

## Serving a TensorRT engine

A TensorRT engine runs the same detector faster: 1.2-1.7x end to end against PyTorch fp16 AMP on
an RTX PRO 6000 Blackwell, at the same mAP for fp16 engines (`docs/en/user_guides/TENSORRT.md`,
Results). The REST API serves one directly, and `/detect` answers in the same form as with the
PyTorch model. Only the backbone, neck and head forward run in the engine. Decoding, score
filtering and rotated NMS are the head's own torch code (`TRTSingleStageDetector`).

**Detector only.** The engine returns detections, not the backbone, neck or head features that
`/embed` reads, so a `--tensorrt` instance has no similarity service. If annotators also need
similarity, run a second, PyTorch instance with `--services similarity` on another port.

### 1. Convert, check, serve

Inside the repo image (`docker/Dockerfile`, 2026.11.23 or later has both TensorRT and the API
packages), **on the GPU model that will serve it** (or see step 3):

```bash
CONFIG=work_dirs/soda_dinov3/<run>/<run>.yaml
CKPT=work_dirs/soda_dinov3/<run>/epoch_6.pth

# a. Convert: writes work_dirs/trt/<run>_fp16/{end2end.engine,trt_meta.json,deploy_cfg.py}
python tools/tensorrt/convert.py $CONFIG $CKPT --out-dir work_dirs/trt/<run>_fp16 \
    --precision fp16 --batch-size 8

# b. Check the mAP against tools/test.py $CONFIG $CKPT (optional, but do it once per model)
python tools/tensorrt/test_trt.py work_dirs/trt/<run>_fp16

# c. Serve
python -m api --tensorrt work_dirs/trt/<run>_fp16 --gsd 0.5
```

`--tensorrt` takes the deploy directory (or its `deploy_cfg.py`) and **replaces `--config` and
`--weights`**. `deploy_cfg.py` is the training config with only `model` swapped. The test
pipeline, data preprocessor, class names and `--image-norm auto` therefore work as with the
checkpoint. If `--config` / `--weights` (or their environment forms) are set as well, they are
ignored with a warning.

Docker compose has a service for it, `mmrotate-api-trt` (profile `api-trt`), with the deploy
directory as `MODEL_DIR`:

```bash
MODEL_DIR=/path/to/work_dirs/trt/<run>_fp16 GSD_M=0.5 MODEL_NAME=soda-convnext \
    docker compose -f docker/docker-compose.yaml --profile api-trt up -d mmrotate-api-trt
```

Register it in the qgis_annotations admin like any detector: kind **fixed classes**, address
`http://<host>:8200` or `http://<host>:8200/detector`.

### 2. What the engine fixes, and the flags that follow from it

| | With `--tensorrt` |
|---|---|
| Services | `detector` (the default). `--services similarity` is refused at start-up. |
| Input size | The engine's static input (`convert.py --input-shape`, by default the test pipeline's size), not the config's. A larger `--input-size` is refused; a smaller one only warns, because windows are padded to the engine size anyway. |
| `--detector-tile-size` | Works as before: tiles larger than the input size run as overlapping windows of the engine size. |
| Batch | The engine has a static batch (`convert.py --batch-size`); a `/detect` request's windows run in chunks of it, the last one padded. Set `--max-batch` to a multiple of it (the start-up log warns otherwise). With the default `--max-batch 8`, convert with `--batch-size 8` (or 4, 2, 1). |
| Precision | Fixed at conversion (`fp16`, `int8`, `fp8`, ...). `--precision` is ignored with a warning. `/health` and `GET /` report the engine's. |
| `--pad-mode divisor` | No speed gain (warned): the engine always runs at its full size. |
| `--device` | Must be a CUDA device. |
| `model_version` | `<model name>@<digest of end2end.engine>`, so a TensorRT and a PyTorch instance of one checkpoint report different versions. The default model name is `<config name>-trt-<precision>`; `--model-name` overrides it. |
| `/health`, `GET /` | Also report `runtime: tensorrt` (`pytorch` otherwise). `weights_path` is the engine file. |

### 3. The engine must match the serving machine

An engine loads only with the TensorRT version it was built with, and only on the GPU
architecture it was built for. `trt_meta.json` records both, and start-up logs them and warns on a
mismatch before TensorRT refuses the engine. To serve on another GPU than the conversion one
(TENSORRT.md, *Running on other GPUs*):

- convert with `--keep-onnx` and rebuild the engine on the serving GPU with
  `python tools/tensorrt/build_engine.py <dir> --out-dir <dir>_<gpu>`. That needs no checkpoint
  or dataset. Then serve `<dir>_<gpu>`; or
- convert with `--hardware-compat ampere+` (one engine for every Ampere or newer GPU, somewhat
  slower on the newest ones), or `same-cc` (GPUs of the build GPU's compute capability).

The deploy directory can be copied as a whole: paths in `deploy_cfg.py` are relative to it.

## GSD: feeding the model the scale it was trained at

`--gsd` is the metres per pixel the model was **trained** at. Both services report a GSD as
`gsd_m` in `/health`, and the qgis server resamples the imagery to it. The service itself never
resamples a tile.

- **Detector.** `/health` reports it as `gsd_m`. The qgis server then **resamples the
  imagery to that GSD before tiling** (when *Always run at this service's trained GSD* is
  ticked, the default). The service receives tiles already at the right scale and never
  rescales them.
- **Similarity.** `/health` reports `gsd_m` as well: `--gsd` by default, or another value from
  `--similarity-gsd` (`MMROTATE_API_SIMILARITY_GSD`). `--similarity-gsd none` leaves `gsd_m` out,
  so tiles arrive as the imagery's own source pixels. `scale` is always 1.
  - A qgis_annotations server from `66f3067` onwards (*Ground sample distance* in
    `docs/SIMILARITY_API.md`) resamples every image to `gsd_m` before `/embed`. Each output cell
    covers a whole number of source pixels, so the grid stays on the image's own pixels.
  - The server also names the feature space `<feature_space>+gsd<gsd_m>`, so this service leaves the
    GSD out of its own `feature_space`. Setting, changing or removing the GSD therefore starts a
    new feature space, and annotators' trained classes move over the way §6 of that doc describes.
  - An image of unknown GSD (a pixel project with no nominal GSD) is sent at its own pixels,
    and the run log says so.

## Image size: options, auto-detected, validated

Nothing assumes SODA-A's 800 px.

| Flag | Default | Meaning |
|---|---|---|
| `--input-size N` or `WxH` | from the test pipeline (`Pad.size`, else `Resize.scale`; for a rectangular keep-ratio scale such as `(1333, 800)`, its shorter side), else 1024 | Window the network sees, in model px. Must be a multiple of `pad_size_divisor` (checked at start). |
| `--resize-mode` | `none` | `none` feeds tiles at their own pixels: the config's `Resize`/`Pad` are dropped, because a keep-ratio `Resize` would silently enlarge a short tile and change its GSD. `config` keeps them, for models trained on resized whole images. |
| `--pad-mode` | `square` | `square` zero-pads every window to the input size, which is the context the model trained on and is required by fixed-shape ViTs. `divisor` pads only to `pad_size_divisor`, which is faster on short tiles. |
| `--detector-tile-size` | input size | `native_size` in the detector's `/health`, i.e. the tile the client sends. A larger tile is cut into overlapping windows of the input size (`--patch-overlap`, 128 px); their boxes are merged with the model's own rotated NMS at the request's `nms_iou`. This cuts HTTP round trips on big GPUs. |
| `--similarity-tile-size` | input size | `native_size` of the similarity service (px at `gsd_m`, snapped to `out_stride`). Larger tiles run as windows whose core cells are stitched on the stride grid. |
| `--max-batch`, `--max-side-px` | 8, 2 × tile | Tiles per `/detect` request; the largest tile side accepted. |
| `--precision` | `fp32` | `fp16` / `bf16` autocast (ignored with `--tensorrt`). |

## Image input: any dtype, any band count, the config's pipeline ignored

What the qgis_annotations server sends today:

- Every `/detect`, `/embed` and `/fit` tile is an **8-bit, 3-channel RGB PNG**.
- Each band is stretched linearly between the image's 2nd and 98th percentiles.
- Nodata and padding are 0.
- A single band is repeated into R, G and B; a multi-band image sends its first three bands.

The service doesn't rely on that. Each tile goes through three steps before the model:

1. **Decode** (`api/codec.py`): any image cv2 reads, in its own dtype, so 16-bit PNG/TIFF
   keeps its 16 bits. Band counts are made three channels the way the qgis server does it:
   - grey: repeated into all three;
   - grey + alpha: the grey channel, repeated;
   - RGBA: alpha dropped;
   - more than four bands: the first three.

   A transparent pixel becomes 0.
2. **Normalise** (`api/imaging.py`, `--image-norm`): the whole tile, before it's cut into
   windows, so every window and both services see the same mapping. The result is the uint8
   BGR that `DetDataPreprocessor` expects.
3. **A fixed pipeline**: `mmdet.LoadImageFromNDArray`, then `mmdet.PackDetInputs`.
   - Nothing is copied from the config's test pipeline, apart from its standard `Resize`/`Pad`
     under `--resize-mode config`.
   - So a config with custom steps loads anyway: a loader that reads 16-bit rasters or
     equalises histograms, extra augmentations, annotation steps.
   - The test pipeline is still *read* for the input size (`Pad.size`, `Resize.scale`).

| `--image-norm` | uint8 tile | other dtype (uint16, float, ...) |
|---|---|---|
| `auto` (default) | as `equalize` when a pipeline in the config has a histogram-equalising step, else untouched | equalised to uint8 |
| `equalize` | histogram-equalised | equalised to uint8 |
| `none` | untouched | refused (HTTP 400) |

`auto` looks for a step whose type matches `hist` or `equalise`/`equalize`, in any pipeline of
the config (train, val or test, inside dataset wrappers too). It doesn't match mmdet's random
`Equalize` augmentation. A model trained with equalisation therefore sees equalised tiles at
serve time without a flag. `GET /` and the start-up log say which mode was chosen and why.

The equalisation is `HistEqualizeToUint8` / `equalize_to_uint8`
(`mmrotate/datasets/transforms/hist_equalize/`). It's the same transform a training config
uses, so training and serving match:

- one histogram over all bands (a joint CDF), so a grey pixel stays grey;
- pixels that are 0 in every band (nodata, padding) are left out of it and stay 0;
- exact bins for integer types of at most 16 bits, 65536 bins between the valid min and max
  otherwise.

It runs on numba (8 × 1024² × 3 tiles: 6 ms for uint8, 17 ms for uint16 on 32 threads). The
kernels compile at start-up. Without numba it falls back to numpy, which gives the same result
about 30× slower.

## Similarity features

The reference C-RADIOv4 service embeds a ViT's last layer: L2, then PCA to 128-d, then L2
again, then int8. A detector has more to offer:

- a multi-scale **backbone**;
- a **neck** pyramid that already mixes the scales;
- a **head** whose cls and reg towers were trained to separate exactly the classes of
  interest.

`FeatureSpec` (`api/features.py`) covers all of these:

| Option (`--sim-*` flag) | Values | When not given |
|---|---|---|
| `source` | `backbone`, `neck`, `head_cls`, `head_reg` (the final tower features, i.e. the predictors' input), `head_cls@I` / `head_reg@I` (the I-th stacked conv), `embed` (the model's own dense embedding, see below), or several joined with `+` | the default's (`head_cls`; `embed` for a model that has one) |
| `levels` | pyramid indices, e.g. `0,1`, or `all` | the source's natural reading, see below |
| `fusion` | `concat`, `mean` (equal channels only), `single` | the source's natural reading |
| `level_norm` | `l2` (each level unit length before fusing, so no level dominates by magnitude), `none` | `l2` |
| `out_stride` | grid stride in model px | 8 |
| `projection` | `none`, `center`, `pca` (from a profile, or fitted through `POST /fit`) | `none` |
| `dim` (per request only) | PCA width, at most what was fitted | every fitted axis |
| `dtype` | `int8` (qgis_annotations reads int8 only), `float16`, `float32` | `int8` |

**Default with no profile and no `--sim-*` flag:**

- `head_cls`, `single`, level 0, stride 8, no projection, int8: the head's classification
  features at the finest level.
- This choice won clearly on every model measured (table below).
- A model whose head has no recognised classification predictor falls back to the base,
  the mean of the neck levels.
- When you give `--sim-*` flags without a profile, they apply on top of the base column.

**`embed`: a model trained to be pooled over boxes.** A detector trained with
`mmrotate.roi_contrast` (`configs/soda_dinov3_roi_contrast/README.md`) carries a dense embedding
head: the class towers of every pyramid level, fused and projected to one non-negative map.
Such a model offers the source `embed` (one level); it is served on request (`--sim-source embed`
or `features.source`), not by default, because on SODA-A the trained map ranked boxes worse than
the same checkpoint's `head_cls` level 0 (MAP@R 0.26 against 0.80). Its entry in
`/health` `offers.sources` also says what a client that pools boxes off the grid should know:
`trained_out_strides` (the grid strides the boxes were pooled at in training),
`default_out_stride`, and `box_pooling` (`type`, GeM `p`, `roi_size`, `sampling_ratio`).
qgis_annotations' *Box vectors* do exactly that pooling, so they can be set to match. A model
without the head does not list the source and refuses a request for it.

How fusion works:

- Every selected level is resampled to `out_stride`: area pooling for finer levels, bilinear
  interpolation for coarser ones.
- The levels are then concatenated or averaged.
- Then: L2 normalisation, an optional projection, a final L2 normalisation, then the wire
  dtype.

Every vector is unit length, as the brush and the trained classes require.

`feature_space` and `model_version` are derived from everything that changes the vectors:

- the weights digest;
- the spec;
- the PCA digest;
- the input size and padding;
- the stride, dimension and scale;
- int8.

So two instances report the same space only when their vectors are interchangeable. Override
them with `--feature-space` / `--model-version` only if you know they are.

### Multi-scale: interpolate, stack, PCA?

What the measurements say (`suggest_api_hyperparameters.py`, 200 SODA-A test patches,
7930 objects, centred features at stride 8):

| Model | head_cls, finest level | head_cls, concat all | backbone, concat all | neck, concat all | neck, mean |
|---|---|---|---|---|---|
| ViT-S CoMer | **0.943** | 0.912 | 0.847 | 0.739 | 0.689 |
| ViT-S ViTDet | **0.904** | 0.903 | 0.587 | 0.741 | 0.707 |
| ConvNeXt-T DCFL | **0.920** | 0.795 | 0.688 | 0.623 | 0.570 |

Score is the mean of obj AP (the brush) and ridge AP (trained classes). In stage B and C
on all three:

- stride 4 adds +0.001 to +0.015;
- PCA to 64-d costs at most 0.002;
- whitening hurts the brush (-0.03 to -0.07 obj AP) and barely moves ridge AP;
- centring beats no projection by only 0.001-0.004 on the head features, so the default
  (no profile) loses little;
- int8 is free (top-5 % IoU 0.96 to 0.97).

So:

- **Interpolating the scales to one stride and stacking them is supported** (`fusion=concat`)
  and is how backbone features should be used. Averaging levels with different meaning does
  worse, and PCA brings the 1000-1500-d stacks back to a sane size.
- **But here the stack never beat the single finest level of the head.** On these P2
  models, level 0 (stride 4) is where the small objects live, and the head's cls tower has
  already been trained to separate exactly these classes.
- **The neck is the weakest source** despite PAFPN's own fusion. Its features are tuned for
  both heads at once and are far less class-specific (same-class cosine 0.4-0.5 against
  0.88 for the head).
- **Caveat.** The benchmark scores retrieval of the model's own training classes, which
  favours head features. For classes the model never learned, the backbone may generalise
  better. If annotators paint such classes, consider serving a backbone profile, e.g.
  `--sim-source backbone --sim-fusion concat` with a PCA profile, from a second instance.
- **Stride.** 8 is the default: stride 4 gains at most 0.015 for 4 times the grid size.

Run the suggest tool for every new model rather than relying on these numbers.

**A source is read its own natural way** when levels and fusion are not named, by a flag
and by a request alike (`features.natural_reading`): a head source is its finest level
alone, the neck the mean of its levels, the backbone its levels side by side, joined
sources the finest level of each side by side. Before this, a `--sim-*` flag built on the
neck's reading whatever the source, so `--sim-source head_cls` on its own silently meant
*the mean of all four levels* instead of the finest one. The start-up log now prints the
spec the flags give.

### Features per request: `offers`, `/describe`, `features`, `/fit`

What the service starts with (a profile, the flags, or the default) is still what
`/health` describes and what a plain `/embed` answers with: a client that knows nothing
of this section sees no change. A client that does can read other features off the same
model, without a restart and without a second instance.

- **`GET /health` → `offers`** (capabilities `feature_options`, `describe`, `fit`):
  - `sources`: every source this model has, each with its levels' `stride` and
    `channels` (a head source also `stacked_convs`). A source is listed only if it can
    be served: a head this code cannot read is simply absent.
  - `out_strides`: the strides a grid may have; `fusions`, `projections`, `dtype`.
  - `model`: the backbone, neck and head types, and `patch_size` for a ViT (its tokens are
    one per patch, far fewer positions than a CNN's finest level: a client uses this to
    explain the scale a model is fed at).
  - `fits`: the PCAs fitted so far (`features`, `max_dim`, `kept_variance` per width,
    `origin` `fit` or `profile`); `default`: the spec served to a plain `/embed`.
- **`POST /describe {"features": {...}}`** answers what those features would be served
  as, without embedding: `feature_space`, `model_version`, `feature_dim`, `out_stride`,
  `native_size`, `cells_per_tile`, `bytes_per_tile`. A client records this before it asks
  for grids. `400` with the reason when they cannot be served.
- **`POST /embed {"image": ..., "features": {...}}`**: `features` takes `source`,
  `levels`, `fusion`, `level_norm`, `out_stride`, `projection`, `dim`. Any other field is
  refused, never ignored. The answer carries its `feature_space`. **Every reading is its
  own feature space**: grids and trained classes of one never mix with another's.
- **`POST /fit {"features": ..., "images": [...], "reset", "finish", "replace"}`** fits a
  PCA for a source from tiles the client sends, i.e. from its own imagery, in batches
  (512 cells per tile). `finish` fits it once at full width (at most 512 axes) and serves
  it; **any narrower PCA is its leading axes**, so one fit answers every `dim` an admin
  tries. Fitting a source again needs `replace` and starts a new feature space.
  `--similarity-state-dir` (mount a volume) keeps fits over a restart; without it they
  live in memory.

```bash
curl -s localhost:8200/similarity/health | jq '.offers.sources[] | {name, levels}'
curl -s -X POST localhost:8200/similarity/describe -H 'content-type: application/json' \
    -d '{"features": {"source": "neck", "out_stride": 16}}' | jq
```

qgis_annotations drives all of this from its admin (*AI services → Tune*): the form is
built from `offers`, saving records the `/describe` answer, and *Measure on a project*
fits and scores candidates on that project's own boxes.

`/embed` also answers with a `Server-Timing` header (`decode`, `embed` in ms) and
`/health` reports the median of recent requests (`timings`), so a slow grid can be told
apart from a slow client.

A head source no longer runs the whole head: on RTMDet's SepBN heads it is the tower of
the level asked for and nothing else (`FeatureExtractor._tower`; other heads still go
through hooks). `test_head_tower_short_cut_equals_the_hooks` holds the two equal.

### Choosing the settings: `tools/similarity/suggest_api_hyperparameters.py`

```bash
python -m tools.similarity.suggest_api_hyperparameters CONFIG WEIGHTS [--split test|val] \
    [--num-images 200] [--strides 4 8 16] [--dims 64 128 256] [--gsd 0.5] [--out DIR]
```

It runs the model over a sample of the config's own test (or val) data, exactly as the
service would (same `api/` code, input size and padding), and scores candidates in three
stages:

- **A, source:** every source × {concat of all levels, mean of all levels, each single
  level}, centred.
- **B, stride:** the best of A × `--strides`.
- **C, compression:** the best of B × {none, center, PCA to each of `--dims`, whitened PCA}
  × {float32, int8}.

The scores are the qgis_annotations similarity measures:

- **obj AP:** the brush. Every object queries other objects of its class against other
  classes plus background, under cosine. It is also given per object size.
- **ridge AP:** trained classes. One-vs-rest ridge, λ = 100, fitted on half of the images
  and scored on the other half.
- **bg_paircos:** anisotropy. Centring brings it to about 0.
- **same_cos:** the plugin's Nyström γ = 2 expects about 0.76–0.90.
- **int8 cosine / top-5 % IoU:** what quantisation costs.
- **False alarms per image (FPPI):** each class's score map over whole held-out images,
  thresholded as an annotator would, for both the brush (cosine to the class mean of the
  fit half's objects) and the trained classes (the ridge model).
  - At a threshold, an object is *found* when any of its cells scores above it.
  - Every local maximum above the threshold (one per `--fa-peak-px`, 24 px) on the
    background or on another class's object is one *false alarm*.
  - Reported like `tools/soda_dinov3/false_alarms.py`:
    - `FA@R r`: false alarms per image needed to find a fraction r of the objects
      (`--fa-recalls 0.5 0.7`);
    - `R@FA N`: recall within N false alarms per image (`--fa-fppi 1 10`);
    - `map AP`: the score map's AP as a detector;
    - the share of false alarms that fall on other classes rather than background.
  - At most `--fa-max-peaks` (100) false alarms are kept per image and class; beyond that
    the report says `>cap`. Classes with fewer than `--fa-min-objects` (10) eval objects
    are left out of the FPPI means.
  - `--no-false-alarms` skips this pass.
- **Per class:** every AP, recall and false-alarm figure is also reported per class.
  - `suggestions.md` has a per-class table for the recommendation (brush and ridge AP, map
    AP, R@FA and FA@R), and the run prints it.
  - Every row in `suggestions.json` carries the same lists (`*_per_class`, in the config's
    class order).

The recommendation is the cheapest int8 grid within `--tolerance` (0.005) of the best score.
With `--rank-by fppi` it is the cheapest int8 grid within `--fa-tolerance` (10 %) of the
fewest false alarms per image at the first `--fa-recalls` point; stages A and B are then
ranked that way too.

Example, per class for the recommended CoMer setting (`head_cls`, finest level, stride 4,
PCA 64, int8; 100 eval images):

| class | objects | brush AP | brush FA@R0.7 | ridge AP | ridge FA@R0.7 |
|---|---|---|---|---|---|
| airplane | 63 | 0.928 | 0.03 | 0.974 | 0.14 |
| small-vehicle | 2475 | 0.953 | 1.00 | 0.978 | 3.06 |
| container | 579 | 0.828 | 5.23 | 0.935 | 3.51 |
| ship | 413 | 0.993 | 0.14 | 0.972 | 0.45 |
| swimming-pool | 133 | 0.991 | 0.05 | 1.000 | 0.23 |

Retrieval AP alone hides where false alarms will annoy annotators: small vehicles and
containers. The per-class FA columns show it.

The tool writes three files to `work_dirs/similarity/<config>/`:

- `suggestions.md`: every table;
- `suggestions.json`;
- `similarity_profile.npz`: the spec plus its fitted centring / PCA.

It also prints the command:

```bash
python -m api --config CONFIG --weights WEIGHTS --gsd 0.5 \
    --similarity-profile work_dirs/similarity/<config>/similarity_profile.npz
```

`--sim-*` flags still override single fields of a loaded profile. Projection is part of the
profile and needs it. The service warns when the profile was tuned at another input size or
padding.

GPU runs on this cluster go through slurm:

```bash
sbatch --nodelist=hammond api/slurm_run.sbatch \
    python -m tools.similarity.suggest_api_hyperparameters CONFIG WEIGHTS --gsd 0.5
```

## Checking a running service

```bash
curl -s localhost:8200/ | python -m json.tool               # what is served, and where
curl -s localhost:8200/detector/health | python -m json.tool
curl -s localhost:8200/similarity/health | python -m json.tool
```

The round-trip snippets in `DETECTOR_API.md` §7 and `SIMILARITY_API.md` §7 work against
`/detector` and `/similarity`. So do the server's own clients:

- `RemoteDetector('http://host:8200/detector')`;
- `RemoteSimilarity('http://host:8200/similarity')`.

Both build their URLs as `base + '/health'`.

## Layout

| Path | What |
|---|---|
| `api/app.py` | `create_app`: load, build the services, self-test, mount routers and offline docs |
| `api/model.py` | config + checkpoint loading, class check, ndarray pipeline, GPU lock, NMS override |
| `api/trt.py` | `--tensorrt`: loading a TensorRT deploy directory, engine input size and batch checks |
| `api/tiling.py` | input-size detection and validation, the fixed inference pipeline, windows, padding |
| `api/codec.py`, `api/imaging.py` | tile decoding (any dtype or band count) and `--image-norm` |
| `api/detector.py` | `/health`, `/detect` |
| `api/similarity.py` | `/health`, `/embed` |
| `api/features.py` | feature sources, fusion, projection, quantisation |
| `api/profile.py` | similarity profile `.npz` |
| `api/docs.py`, `api/static/` | Swagger UI 5.17.14 and ReDoc 2.1.5, vendored (see each folder's `SOURCE.md`, licences kept) |
| `api/settings.py` | flags and `MMROTATE_API_*` environment |
| `tools/similarity/` | the suggest tool and its metrics |
| `tests/test_api/`, `tests/test_tools/test_suggest_api_hyperparameters.py` | tests |

Tests:

- CPU tests use a random-init `rotated_rtmdet_tiny` (DOTA, 1024 input).
- GPU tests use the SODA-A checkpoints in `work_dirs/soda_dinov3` and skip without CUDA or
  without the checkpoint.
- `test_tensorrt_api.py` converts the tiny model to a small fp32 engine and serves it. It needs
  CUDA and `tensorrt`.

```bash
sbatch --nodelist=hammond api/slurm_run.sbatch \
    python -m pytest tests/test_api tests/test_tools/test_suggest_api_hyperparameters.py -q
```

Lint (new code is ruff-linted with full annotations, see `CLAUDE.md`):

```bash
ruff check api --config api/ruff.toml && ruff format api --config api/ruff.toml
ruff check tools/similarity --config tools/similarity/ruff.toml
ruff check tests/test_api --config tests/test_api/ruff.toml
```

## Limits

- **Single-stage detectors only for the head sources.** Two-stage models should still serve
  `/detect` and the backbone and neck sources, but that is untested.
- **Older qgis servers ignore the similarity `gsd_m`.** Before qgis_annotations `66f3067`, the
  server sends similarity tiles as source pixels whatever `/health` reports, so the model sees
  them at the imagery's own GSD.
- **Context dependence.** ViT backbones attend globally, so a cell's vector depends on the
  whole window. For the SODA ViTDet model, an aligned 480 × 400 crop agrees with the same
  cells of the full 800 px patch at a median cosine of 0.89 with the default features (0.86
  with `--pad-mode divisor`, 0.84 for the neck mean;
  `tests/test_api/test_similarity_api.py::test_vitdet_crop_alignment`). The qgis server
  overlaps its tiles by 128 px and keeps each tile's core, which keeps seams mild.
- **TensorRT: detector only.** `--tensorrt` serves `/detect` from an engine, but the engines
  (`mmrotate/tensorrt`) return detections only, not the intermediate features of the
  similarity service. Similarity always runs PyTorch.
