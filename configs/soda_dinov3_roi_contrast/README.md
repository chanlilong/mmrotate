# RoI-contrastive pre-training (SupCon + SSL) of a detector's box embedding

Pre-train an RTMDet-style detector so that its features, read over a rotated box, are a
vector that finds other boxes of the same kind. The recipe is the one `GUIDE.md` (repo root)
argues for: supervised contrastive learning mixed with an instance-level self-supervised
term, on box vectors pooled with a rotated RoI align and GeM, with an expendable projector in
front of the losses and the vector *before* it indexed.

The vectors are made for the box similarity of qgis_annotations (*Box vectors*, the *Look*
suggestions of its class picker), so the embedding is a dense map that the similarity API
serves and that qgis_annotations pools itself.

The code is the self-contained package `mmrotate/roi_contrast/`, loaded through
`custom_imports`; no upstream file is touched. It wraps an existing detector config and is
not tied to a dataset or a backbone.

## What is trained

```
image -> backbone (frozen here) -> neck -> class towers (one per level, strides 4 / 8 / 16 / 32)
  per level: unit length per cell -> resampled to stride 4 -> side by side (4 x 128 channels)
  -> 1x1 conv -> BN -> ReLU          the dense embedding (D = 128, non-negative): served by /embed
  cells(s) = unit(area_pool(unit(.)))  the grid a similarity service sends at stride s
  box -> rotated RoI align 7 x 7 (2 x 2 samples) -> GeM (p trained, starts at 3) -> unit
                                     the box vector: what qgis_annotations indexes
  box vector -> MLP (128 -> 2048 -> 128) -> unit      what the losses see; dropped afterwards
```

- **The projection comes before the pooling.** qgis_annotations never sends a box to the
  service: it asks for the cell grid and reads every box off it (rotated RoI align, pooling,
  L2). Training pools the same way (`RotatedRoIGeM` is checked against qgis_annotations'
  `pool` in the tests), so the vector that is trained is the vector that is indexed.
- **Non-negative cells.** GeM clamps negatives, so the dense map ends in a ReLU and GeM is
  valid on the qgis_annotations side.
- **No flip test-time augmentation.** Mean / GeM over a square bin grid does not change when
  the box is turned by 180 degrees or its sides are swapped (tested).
- **Loss.** `L = lambda_sup * L_supcon + (1 - lambda_sup) * L_ssl`, `lambda_sup` 0.5, tau 0.1.
  - Every sampled box gives up to four vectors: two views of the image, and in each the box
    as labelled and once redrawn loosely (scale 20 %, shift 15 %, angle 15 degrees, kept at
    rotated IoU >= 0.7 and weighted by it, as in FSCE).
  - `L_ssl`: instance InfoNCE. The other vectors of the same object are the positives; every
    other object is a negative, objects of its class included. This is the term that keeps
    structure inside a class.
  - `L_supcon`: same-class vectors are the positives, with class-averaged denominators (the
    useful part of BCL): SODA-A has 358k small vehicles and 1k helicopters. BCL's prototypes
    and logit compensation are left out on purpose (GUIDE.md).
  - No background class. Boxes are sampled class-balanced per image.
  - A cross-batch memory of 8192 projector outputs joins after 1000 iterations.
- **The second view is made on the GPU** inside the detector (a quarter turn, a mirror, a
  zoom of 0.8 to 1.25, brightness, contrast, gamma, blur, noise; speckle for SAR is an
  option). The dataset pipeline is not changed, which is what makes any detection config
  wrappable.
- **Stride-robust.** Each view pools its boxes at a grid stride drawn from `pool_strides`
  (4, 8, 16), with the service's own resampling. The two views of a box usually differ in
  stride, so agreeing across strides is part of the positive pair.

## Wrapping a config

A detector config becomes its pre-training variant by changing `model.type` and adding
`model.embed_head`; the backbone, neck, head, data, schedule and optimizer stay:

```yaml
_base_: ../soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml
custom_imports: {imports: [mmrotate.roi_contrast], allow_failed_imports: false}
model:
  type: RoIContrastDetector
  det_loss_weight: 0.0        # 0: contrastive only; > 0: detector and embedding together
  embed_head: {}              # every setting has a default; see _base_/ for all of them
val_evaluator: {_delete_: true, type: BoxRetrievalMetric}
default_hooks: {checkpoint: {save_best: retrieval/top1, rule: greater}}
```

Or without writing a config (`wrap_pretrain_config` does the above):

```bash
python tools/roi_contrast/train.py configs/rotated_rtmdet/rotated_rtmdet_tiny-3x-dota.py \
    --embed-options loss.lambda_sup=0.5 out_channels=128
```

The head reads the pyramid's channels and strides off the detector. `source` is `head_cls`
(per-level or shared class towers), `head_reg` or `neck` (for heads without conv towers).
A checkpoint keeps the detector's keys and adds `embed_head.*`, so it loads into the plain
config through `load_from`, and a plain checkpoint loads into the wrapped one.

## Validation: top-1 and top-3 every epoch, and the best checkpoint

A pre-training run has no detection metric to watch (the box branch is not trained). Its
validation loop scores the embedding instead, at the config's `val_interval`, the way the
SODA-A runs report `soda/mAP`:

- In `predict`, `RoIContrastDetector` attaches the box vectors of the ground-truth boxes to
  every sample (`gt_embeddings`; class-balanced, the same boxes every time). The validation
  pipeline therefore has to load the annotations, as the SODA-A one does.
- `BoxRetrievalMetric` gathers them over the split and scores them as the qgis_annotations
  class picker uses box vectors: a class's prototype is the unit mean of its example
  vectors, built from the other image folds, and a box is given the nearest prototypes.

| Key | Meaning |
|---|---|
| `retrieval/top1`, `retrieval/top3` | the box's class is the nearest prototype / among the three nearest; macro over classes |
| `retrieval/micro_top1`, `retrieval/micro_top3` | the same over boxes |
| `retrieval/knn1`, `retrieval/map_r` | nearest neighbour and MAP@R over other images' boxes (`neighbours: false` skips them) |
| `retrieval/top1_s8`, ... | one pair per further stride in `model.val_strides` |
| `retrieval/top1_<class>` | with `classwise: true` |

The checkpoint hook keeps the best epoch like for any metric:

```yaml
default_hooks:
  checkpoint: {save_best: retrieval/top1, rule: greater}   # best_retrieval_top1_epoch_N.pth
```

In a joint run both metrics are reported (`val_evaluator: [{type: SODAMetric}, {type:
BoxRetrievalMetric}]`), and `save_best` can name either (`soda/mAP` or `retrieval/top1`).
`tools/test.py` with a pre-training config reports the same values on the test split.

## Runs

| Run | Config | What |
|---|---|---|
| B | `../soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml` | the baseline detector, 6 epochs (existing run) |
| C | `convnext-t-dinov3_rtmdet-p2-12e-soda.yaml` | the baseline for 12 epochs: separates "pre-training" from "more epochs" |
| P | `convnext-t-dinov3_rtmdet-p2-6e-soda_pretrain.yaml` | contrastive pre-training, 6 epochs |
| F | `convnext-t-dinov3_rtmdet-p2-6e-soda_finetune.yaml` | the unchanged detector config started from P |
| J | `convnext-t-dinov3_rtmdet-p2-6e-soda_joint.yaml` | detection + contrastive from P: one checkpoint for `/detect` and `/embed` |
| H | `convnext-t-dinov3_rtmdet-p2-6e-soda_pretrain-holdout.yaml` | P with helicopter, large-vehicle and windmill held out of SupCon |

```bash
tools/roi_contrast/run_experiments.sh all       # every step; finished ones are skipped
tools/roi_contrast/run_experiments.sh pretrain  # or one of: finetune joint control holdout eval collect
```

All runs: seed 0, batch 8, bf16, frozen DINOv3 ConvNeXt-T, one RTX 3090.

## Results

The runs are in progress (`tools/roi_contrast/run_experiments.sh all`); the tables are added
when they finish. `run_experiments.sh collect` writes them to
`work_dirs/soda_dinov3_roi_contrast/results.md`.

### Interim finding: MAP@R falls while top-1 rises (causes below are speculation)

Validation on `val_mini` (18,701 boxes, `embed` at stride 4), pre-training run P and joint run J:

| Checkpoint | top-1 | top-3 | kNN-1 | MAP@R |
|---|---|---|---|---|
| P epoch 1 | 0.890 | 0.987 | 0.915 | 0.363 |
| P epoch 2 | 0.905 | 0.992 | 0.939 | 0.355 |
| P epoch 3 | 0.914 | 0.995 | 0.922 | 0.316 |
| P epoch 4 | 0.923 | 0.995 | 0.916 | 0.289 |
| P epoch 5 | 0.926 | 0.996 | 0.918 | 0.274 |
| P epoch 6 | 0.918 | 0.995 | 0.908 | 0.233 |
| J epoch 6 (starts from P epoch 6) | 0.936 | 0.996 | 0.901 | 0.206 |

Prototype accuracy (top-1, top-3) improves, the nearest neighbour (kNN-1) peaks at epoch 2,
and MAP@R falls every epoch. Training diagnostics of the indexed vector (before the projector),
averaged per epoch:

| Epoch | SupCon | SSL | cos same class | cos other class | gap | GeM p | effective rank |
|---|---|---|---|---|---|---|---|
| P 1 | 0.80 | 1.48 | 0.61 | 0.44 | 0.18 | 3.16 | 59.6 |
| P 3 | 0.77 | 1.14 | 0.61 | 0.46 | 0.15 | 3.40 | 60.5 |
| P 6 | 0.65 | 1.05 | 0.65 | 0.56 | 0.09 | 3.40 | 58.0 |
| J 6 | 0.59 | 1.02 | 0.70 | 0.65 | 0.05 | 3.57 | 55.8 |

Both losses keep falling, yet in the indexed space the mean cosine between boxes of different
classes rises faster than the one within a class. None of the explanations below has been
tested; they are ordered by how well they fit these two tables.

1. **The loss sees the projector output, the metric sees its input.** The MLP projector only
   needs the class to be recoverable from the indexed vector, not arranged by cosine. As it gets
   better at that, nothing holds the cosine geometry of its input in place. Class means stay
   apart, so the prototype scores survive; MAP@R needs every same-class box ranked above every
   other box, which is exactly the property the shrinking gap measures.
2. **A growing shared component.** Cells are non-negative (BN, ReLU), so every cosine is
   positive, and the cosine between classes rose from 0.44 to 0.56 (0.65 in J). GeM p rose from
   3.0 to 3.4 (3.57 in J), so a box vector leans on fewer, stronger cells, and the effective
   rank fell slightly. A common direction squeezes all cosines into a narrow band: the first
   neighbour and the class means hold, the order deep in the list (R is in the thousands for
   small-vehicle) turns to noise first. The projector's first layer can subtract a common
   offset, so the loss does not punish it.
3. **The SSL term does what it was asked to.** Half of the loss treats every other box as a
   negative, same class included, and the hardest of these are same-class boxes of one scene.
   The SSL loss fell the most (1.48 to 1.05). That spreads a class out, which keeps intra-class
   structure but is the opposite of what MAP@R rewards.
4. **Per-scene islands.** In a batch, most SupCon positives of a box come from its own image
   (up to 12 per class per image), so "same class" can be learnt partly as "same class in this
   scene". The metric leaves the query's own image out of the gallery, so a class made of
   per-scene islands still has a correct first neighbour but a poor MAP@R. The memory bank adds
   positives from other images, but as stale vectors without gradient.
5. **Where the average comes from.** MAP@R is a macro mean with R equal to the class size, so
   the fall may sit in a few large classes. `classwise` reports top-1 per class only, so this
   is not known yet.
6. **Joint training adds a linear pull.** In J the detection loss shapes the same cls towers
   for a sigmoid classifier, which rewards linear separability, not cosine compactness. This
   fits J having the best top-1 and the worst MAP@R.

What would separate them:

- MAP@R of the projector output on the same boxes (1);
- MAP@R after subtracting the gallery mean and renormalising (2);
- a short run with `lambda_sup: 1.0`, and one with same-class boxes removed from the SSL
  negatives (3);
- MAP@R with the own image kept in the gallery, and with one box per class and image as
  queries (4);
- per-class MAP@R and precision at 10 / 50, which is closer to what a similarity search shows
  than MAP@R with R in the thousands (5).

Until this is settled: the neighbour search in qgis_annotations depends on the neighbour
ranking, so for that use select the checkpoint with `save_best: retrieval/knn1` (or
`retrieval/map_r`), both with `rule: greater`, instead of `retrieval/top1`. With top-1 the run kept epoch 5; by kNN-1 it
would have kept epoch 2. F and J were started from epoch 6 because the run script loads the
last epoch. These numbers are on `val_mini`; the comparison with the baseline's `head_cls`
features on the test split is in the retrieval tables that follow the remaining run.

## Stride in the qgis_annotations UI

"Stride" there is the similarity service's `out_stride`: source pixels per grid cell,
chosen on *Setup -> AI services -> Tune* from what the service offers. Box vectors have no
stride of their own: a box of `w` px spans `w / stride` cells of whatever grid the service
was tuned to.

What this model and the API do about it:

1. **Scale comes from the pyramid, not from the grid.** Every cell holds the class towers
   of all four levels, so a large object is described by its coarse levels at any grid
   stride. The stride only has to resolve the smallest boxes.
2. **Every offered stride is a trained one.** Boxes are pooled at 4, 8 and 16 during
   training, across views.
3. **The service says what it was trained for.** The `embed` entry of `/health`
   `offers.sources` carries `trained_out_strides`, `default_out_stride` and `box_pooling`
   (type, GeM `p`, 7 bins, 2 samples).
4. **Measured, not assumed.** `tools/roi_contrast/eval_box_retrieval.py` reads the boxes of
   the test split exactly as qgis_annotations does (the API's own grid code, int8 cells,
   rotated RoI align, pooling) for every stride and pooling; the table above is its output.

Suggested on the qgis_annotations side (nothing there was changed):

- **Give box vectors their own service entry.** Register the same container twice. Tune one
  to `embed` at the stride the table favours and point *Box vectors* at it; leave the brush
  on its coarser stride. `VectorSuggestConfig.service` is already its own choice, so this
  needs no code.
- **Show cells per box next to the stride.** The median short side of the project's boxes
  divided by the stride (at the service's GSD), with a warning under about 3 cells. As a
  rule: stride <= median short side / 3. Most SODA-A objects are 8 to 16 px, which is 1 to
  2 cells at stride 8: the 7 x 7 bins then interpolate at most four cells, and no pooling
  can tell them apart.
- **Show metres per cell** (`stride x gsd_m`) on the Tune page, and mark strides outside
  `trained_out_strides`.
- **Pooling.** With this model's non-negative cells, *GeM* is valid; set `gem_p` to the
  reported `p`, or let the built-in tuning choose between mean and GeM. Keep 7 bins and
  2 samples, as trained.
- **Cost.** Halving the stride quadruples the cells. With `SIMILARITY_MAX_CELLS` = 65,536, a
  stride-4 tile is at most 1024 px a side.
- A stride change is a new feature space and needs a recompute of the box vectors;
  qgis_annotations already enforces that.

## Serving

```bash
python -m api --config configs/soda_dinov3_roi_contrast/convnext-t-dinov3_rtmdet-p2-6e-soda_joint.yaml \
    --weights work_dirs/soda_dinov3_roi_contrast/convnext-t-dinov3_rtmdet-p2-6e-soda_joint/epoch_6.pth \
    --gsd 0.5
```

A model with an embedding head serves the source `embed` by default (`api/README.md`,
*Similarity features*); the detector's other sources stay available. A pre-training
checkpoint (P) serves `/embed` only in a useful way: its box branch is untrained, so
`/detect` returns nothing.

## Rotated RoI align on Triton

The box pooling uses `mmrotate/models/layers/rroi_align_triton/` where it can (CUDA), and
`mmcv.ops.RoIAlignRotated` otherwise; both give the same bins. The Triton op was written
from the CUDA kernel of [looput/Rotated_ROIAlign](https://github.com/looput/Rotated_ROIAlign)
and needs no compiled extension; its gradient is deterministic. Its README has the
conventions and timings.

One reason it is the default: **`mmcv.ops.RoIAlignRotated` silently misreads channels-last
memory.** A timm ConvNeXt hands channels-last maps down the whole model, and on this
detector mmcv's op returned bins with a cosine of 0.42 to the right ones. The first
experiments of this study trained on such scrambled box vectors and barely learned. Any
code that feeds a ConvNeXt pyramid to an mmcv RoI op should call `.contiguous()` first;
`RotatedRoIGeM` does for its mmcv path.

## Tests

```bash
pytest tests/test_roi_contrast tests/test_models/test_layers/test_rroi_align_triton.py
pytest tests/test_api/test_embed_source.py      # needs the API image (fastapi)
```

## Not built

Unfreezing the backbone (GUIDE.md's largest lever), SAR speckle tuning, full BCL, int8-aware
training, a held-out-class benchmark with several class folds, and any change in the
qgis_annotations repository.
