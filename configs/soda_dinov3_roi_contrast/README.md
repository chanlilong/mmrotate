# RoI-contrastive pre-training (SupCon + SSL) of a detector's box embedding

Pre-train an RTMDet-style detector so that its features, read over a rotated box, are a
vector that finds other boxes of the same kind. The recipe is the one `GUIDE.md` (repo root)
argues for: supervised contrastive learning mixed with an instance-level self-supervised
term, on box vectors pooled with a rotated RoI align and GeM, with an expendable projector in
front of the losses and the vector *before* it indexed.

The vectors are made for the box similarity of qgis_annotations (*Box vectors*, the *Look*
suggestions of its class picker), so the embedding is a dense map that the similarity API
serves and that qgis_annotations pools itself.

**Outcome on SODA-A** (details under *Results*): the pre-training does not improve detection
(36.1 to 36.2 mAP against 36.0; twice the epochs gives 38.3). It does improve the class
towers as box features (MAP@R 0.735 to 0.826 at `head_cls` level 0 in the joint run, with the
detector unchanged). The dense `embed` map built on top of them is worse than the towers
themselves and should not be served as it is.

Those runs fine-tuned the pre-trained parts. SupCon itself judges an encoder by freezing it
and training a linear classifier on top; *Frozen encoder (round 2)* runs that protocol. With
the neck and class towers frozen, the pre-trained encoder gives 9.9 mAP, against 36.1 for the
baseline's encoder frozen the same way. A linear probe on ground-truth boxes classifies
about as well as the baseline's. What fails is what detection needs beyond that: rejecting
background and placing boxes.

*Background negatives (round 3)* adds boxes that hold no object as negatives of both
contrastive terms (PB). Frozen the same way, that encoder gives 15.4 mAP instead of 10.1,
still far below 36.1 (AP75 6.4 against 30.1). On ground-truth boxes it classifies as well as
P, not better. The classes do not collapse, but their `embed` vectors move closer together.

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
  - No background class. Boxes are sampled class-balanced per image. Background boxes can be
    added as negatives only (`sampling.background`, `loss.background_weight`; see
    *Background negatives (round 3)*). They are off by default.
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

## Frozen encoder (round 2: the SupCon paper's protocol)

SupCon (Khosla et al., 2020) trains the encoder with the contrastive loss, freezes it, and
trains only a linear classifier on top. Round 1 (F, J) fine-tuned everything, so it did not
test that claim. Round 2 does, on the detector:

- **Encoder:** the frozen backbone, the neck and the class towers (`bbox_head.cls_convs`),
  batch norm in eval mode.
- **Linear classifier:** `bbox_head.rtm_cls`, a 1x1 conv per level; P never trained it.
- **Box branch** (`reg_convs`, `rtm_reg`, `rtm_ang`): trains too, since a detector also has
  to place boxes.

The freeze is `FreezeModulesHook` (`mmrotate/roi_contrast/freeze.py`), which works on any
model by module name and is applied after `load_from`.

| Run | Config | Start | What trains |
|---|---|---|---|
| FZ | `..._finetune-frozen.yaml` | P | classifier and box branch only |
| BZ | `..._baseline-frozen.yaml` | B, stripped to backbone, neck and class towers | as FZ: the same protocol on the encoder the detection loss trained |
| LP-FT | `..._lpft.yaml` | P | as FZ for 3 epochs, then everything (Kumar et al., 2022) |
| LR | `..._finetune-lowlr.yaml` | P | everything, the neck and class towers at 0.1x the learning rate |
| JZ | `..._joint-frozen.yaml` | P | J with FZ's freeze: classifier, box branch and the embedding head |

The box linear probe (`tools/roi_contrast/linear_probe.py`) is the same protocol at box level.
It fits a logistic regression on the box vectors of 2,000 train images and tests it on the
retrieval eval's 3,155 test boxes. This measures classification without background to reject
or boxes to place.

Things to keep in mind when reading the results:

- In FZ, the box branch reads a neck that only the contrastive loss trained; BZ's neck was
  trained for regression too. AP75 and the probe tell the two apart.
- The encoder never saw background during pre-training, and a dense classifier has to reject
  background.
- With the towers frozen, JZ's contrastive loss trains only the embedding head, which does not
  feed detection. JZ's detection should therefore match FZ up to noise. What JZ shows is
  whether the `embed` map still ranks boxes worse than the fixed towers under it.

```bash
tools/roi_contrast/run_experiments.sh round2   # FZ, BZ, LP-FT, LR, JZ, then eval, probe, collect
```

### Round 2 results

**Under the paper's protocol the SupCon encoder is much worse for detection.** Freezing
itself costs nothing: BZ, the baseline's encoder with a new classifier and box branch, ends
where B did. P's encoder frozen the same way (FZ) reaches 9.9 mAP. Every variant that keeps
more of P than F does ends below F and B.

Detection, SODA-A test split (AP x 100), with round 1 for reference:

| Run | Encoder | mAP | AP50 | AP75 | AP_eS | AP_rS | AP_gS | AP_N |
|---|---|---|---|---|---|---|---|---|
| B | trained with detection | 36.0 | 74.3 | 30.0 | 11.9 | 28.3 | 44.3 | 37.7 |
| C | trained with detection, 12 epochs | 38.3 | 76.7 | 34.1 | 13.8 | 30.3 | 46.5 | 40.2 |
| F | P, all trained at 1x | 36.1 | 74.3 | 29.8 | 11.9 | 28.0 | 44.4 | 38.0 |
| **BZ** | B's, frozen | 36.1 | 74.4 | 30.1 | 12.2 | 28.3 | 44.5 | 37.7 |
| **FZ** | P's, frozen | 9.9 | 30.0 | 3.5 | 1.6 | 7.8 | 13.0 | 10.4 |
| **JZ** | P's, frozen, plus the contrastive loss | 10.1 | 30.4 | 3.5 | 1.6 | 7.9 | 13.5 | 10.2 |
| **LP-FT** | P's, frozen 3 epochs, then trained | 30.6 | 69.6 | 21.6 | 8.8 | 23.6 | 37.9 | 32.2 |
| **LR** | P's, trained at 0.1x | 30.7 | 68.9 | 21.6 | 7.9 | 23.5 | 38.6 | 32.4 |

Validation mAP (`val_mini`) by epoch:

| Run | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| F | 24.7 | 29.7 | 35.1 | 36.7 | 37.7 | 38.0 |
| BZ | 33.5 | 36.6 | 37.2 | 37.4 | 38.2 | 38.4 |
| FZ | 4.6 | 6.4 | 8.7 | 9.5 | 9.9 | 10.1 |
| LP-FT | 4.6 | 6.4 | 8.7 | 27.9 | 31.4 | 32.3 |
| LR | 17.5 | 25.0 | 29.6 | 30.6 | 32.3 | 32.9 |

The order F > LP-FT ≈ LR >> FZ follows how far each run lets the neck and towers move away
from P. P starts detection behind a freshly initialised neck and head: after epoch 1, F has
24.7 against B's 27.4. F only recovers by overwriting P. In LP-FT the first three frozen epochs are FZ's, to the
decimal, and the unfrozen half does not catch up with F.

**The box linear probe shows that classification of objects is not what fails.** Logistic
regression on frozen box vectors (`head_cls` level 0, stride 8, GeM; 24,955 train boxes,
3,155 test boxes; `bal` is class-balanced top-1). **Read the last column:** the test sample
holds 4 helicopters, so each of them moves the nine-class mean by 0.028, and the differences in
that mean are mostly one or two helicopters:

| Checkpoint | Reading | top-1 | bal, 9 classes | helicopters right, of 4 | bal, 8 classes (no helicopter) |
|---|---|---|---|---|---|
| B | frozen DINOv3 backbone (all levels) | 0.920 | 0.848 | 2 | 0.892 |
| B | `head_cls` | 0.945 | 0.883 | 2 | 0.930 |
| P | `head_cls` | 0.956 | 0.840 | 0 | 0.945 |
| P | `embed` | 0.959 | 0.894 | 2 | 0.943 |
| H | `head_cls` | 0.951 | 0.886 | 2 | 0.935 |
| H | `embed` | 0.957 | 0.916 | 3 | 0.937 |
| F | `head_cls` | 0.951 | 0.918 | 3 | 0.939 |
| J | `head_cls` | 0.961 | 0.900 | 2 | 0.950 |
| J | `embed` | 0.959 | 0.919 | 3 | 0.940 |
| LP-FT | `head_cls` | 0.952 | 0.881 | 2 | 0.928 |
| LR | `head_cls` | 0.945 | 0.822 | 0 | 0.925 |

FZ and JZ have P's towers and BZ has B's, so their probes equal those rows.

- On ground-truth boxes, P's towers classify at least as well as B's (top-1 0.956 against
  0.945, eight-class balanced 0.945 against 0.930). That is the SupCon claim, and at box level
  it roughly holds. The same towers give 9.9 mAP as a detector.
- So what P lacks is what a detector needs beyond classifying a given box:
  - **rejecting background:** pre-training never showed it any;
  - **placing boxes:** AP75 is 3.5 against 30.0. The box branch reads a neck that the
    contrastive loss shaped to *ignore* small box shifts, since jittered copies of a box
    (15 % shift, 20 % scale, 15 deg) are its positives, and the quality-focal classifier
    also needs features that tell a good box from a poor one.
- **The `embed` map carries the class information that its cosine geometry hides.** Its
  probe is about level with the towers under it (eight classes: 0.943 against 0.945 for P,
  0.940 against 0.950 for J), yet its MAP@R is 0.22 to 0.33. An earlier version of this page
  said it *beats* the towers; that was the helicopters. A common offset is not the main
  reason for the poor ranking: subtracting the mean vector adds only 0.01 to 0.03 MAP@R (see
  *Per-class MAP@R*). Whitening, which also rescales the directions, was not tried.
- JZ re-trained the embedding head for 6 epochs on frozen towers. Its `embed` MAP@R is 0.274
  (P 0.246, J 0.218), so the poor map is not caused by the towers moving under the head in J.

**Check that the freeze was exact.** The frozen neck and tower tensors of FZ and BZ equal
the loaded ones bit for bit; checked on the raw weights, which the checkpoint keeps in
`ema_state_dict`. The EMA copy, which tests and evals load, differs by rounding, at most
3e-5 relative after 15,540 updates. Hence FZ/JZ give `head_cls` MAP@R 0.782/0.783 against
P's 0.783, and BZ gives 0.7352 against B's 0.7352.

**What this means for the recipe.** As a detector pre-training, box-level SupCon + SSL on the
neck and class towers does not help on SODA-A, frozen or fine-tuned. The paper's protocol
makes it look worse, not better, because detection needs dense, position-sensitive
features and the loss trains invariance on object boxes only. Two changes would address
that if detection is the goal:
- background RoIs in the loss (as negatives, or as their own class);
- no box jitter in the positives, or the box jitter kept only for the SSL term.

For box vectors (qgis_annotations) the round 1 advice stands: J's `head_cls` level 0.
Round 3 tests the first of the two changes.

## Background negatives (round 3)

Round 2 found that P's encoder classifies objects but cannot tell them from background, which
it never saw. Round 3 shows it background, as negatives only, never as anchors or positives:

- **Sampling** (`sampling.background`, `mmrotate/roi_contrast/boxes.py`): one background box
  per object box read, at least 8 and at most 48 per image. Each holds no object (rotated
  IoU < 0.3 with every labelled box).
  - **Near misses (half):** an object's box moved 0.75 to 1.5 times its size in a random
    direction, rescaled by up to 1.33x and turned by up to 30 degrees.
  - **Anywhere (the other half):** the size of a random object, at a random place and
    angle.

  The near misses sit below the IoU-0.7 jittered positives with a gap between them, much as
  in a detector's label assignment. SODA-A's `ignore` regions are painted over by
  `tools/data/soda_a/soda2dota.py`, so a background box there sees a flat patch, not an
  unlabelled object.
- **Loss** (`loss.background_weight` w, default 1):
  - **Instance InfoNCE:** every background box is one more negative, with weight w.
  - **SupCon with class-averaged denominators:** the background is one more class in the
    denominator, averaged over its boxes like the object classes. With w = 1 it has the say
    of any one object class. A larger w would let a single mixed "class" outweigh the nine
    real ones.
- **Projector:** the background vectors pass through it in the same batch as the object
  vectors, so its batch norm sees both.

| Run | Config | What |
|---|---|---|
| PB | `..._pretrain-bg.yaml` | P plus background negatives, from scratch, 6 epochs |
| JZB | `..._joint-frozen-bg.yaml` | JZ started from PB instead of P: frozen neck and towers, the contrastive loss with background |

```bash
tools/roi_contrast/run_experiments.sh round3   # PB, JZB, then eval, probe, collect
```

With the towers frozen, JZB's detection measures PB's encoder under the paper's protocol,
just as JZ (= FZ) measures P's.

### Round 3 results

**Detection improves by half, from a very low base.** SODA-A test split (AP x 100):

| Run | Encoder | mAP | AP50 | AP75 | AP_eS | AP_rS | AP_gS | AP_N |
|---|---|---|---|---|---|---|---|---|
| BZ | B's, frozen | 36.1 | 74.4 | 30.1 | 12.2 | 28.3 | 44.5 | 37.7 |
| JZ | P's, frozen | 10.1 | 30.4 | 3.5 | 1.6 | 7.9 | 13.5 | 10.2 |
| **JZB** | PB's, frozen | **15.4** | **44.2** | **6.4** | 2.9 | 12.8 | 20.3 | 15.0 |

Per class (AP x 100):

| Run | airplane | container | helicopter | large-vehicle | ship | small-vehicle | storage-tank | swimming-pool | windmill |
|---|---|---|---|---|---|---|---|---|---|
| JZ | 26.1 | 2.2 | 10.4 | 0.2 | 2.7 | 7.9 | 23.1 | 17.4 | 0.8 |
| JZB | 30.0 | 8.7 | 11.0 | 0.9 | 14.0 | 13.5 | 31.2 | 21.0 | 8.6 |

Validation mAP (`val_mini`) by epoch:

| Run | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| JZ | 4.4 | 6.4 | 8.7 | 9.8 | 10.3 | 10.7 |
| JZB | 10.9 | 9.7 | 14.5 | 15.2 | 16.1 | 16.3 |

- Every class gains. The largest gains are ship (2.7 to 14.0), storage-tank (23.1 to 31.2),
  windmill (0.8 to 8.6) and container (2.2 to 8.7). Better background rejection is the likely
  reason, since that is what the new negatives ask for, but false positives on background were
  not counted separately.
- AP75 nearly doubles but stays low: 6.4, against BZ's 30.1. A likely reason is that the
  jittered positives still teach the towers to ignore small shifts, while the near misses, at
  0.75 or more of a box size away, are too far off to teach fine placement. Removing or
  shrinking the jitter would test that; it is the remaining lever from round 2.
- Under the paper's protocol, the contrastive encoder is still far from the encoder that
  detection training produces (15.4 against 36.1). PB was not fine-tuned without the
  freeze, so whether background helps there is open.

**On ground-truth boxes PB classifies as well as P, not better.** Linear probe (stride 8,
GeM; the same boxes as round 2):

| Checkpoint | Reading | top-1 | bal, 9 classes | helicopters right, of 4 | bal, 8 classes (no helicopter) |
|---|---|---|---|---|---|
| P | `head_cls` | 0.956 | 0.840 | 0 | 0.945 |
| PB | `head_cls` | 0.959 | 0.895 | 2 | 0.944 |
| P | `embed` | 0.959 | 0.894 | 2 | 0.943 |
| PB | `embed` | 0.956 | 0.949 | 4 | 0.943 |
| JZ | `embed` | 0.959 | 0.895 | 2 | 0.945 |
| JZB | `embed` | 0.958 | 0.922 | 3 | 0.944 |

PB's nine-class lead (0.949 against 0.894) is two helicopter boxes. Without that class the
runs are level. An earlier version of this page called PB the best box features on the
strength of that lead; the data do not support it.

Retrieval (MAP@R, test split; JZB's `head_cls` rows equal PB's, as the freeze requires).
"Common" is the mean over the six classes other than helicopter, large-vehicle and windmill;
"rare" is the mean over those three, so a third of it rests on the 4 helicopters:

| Checkpoint | Reading | Pooling | all | common | rare |
|---|---|---|---|---|---|
| P | `head_cls`, stride 8 | gem | 0.783 | **0.927** | 0.494 |
| PB | `head_cls`, stride 8 | gem | 0.805 | 0.902 | 0.612 |
| P | `head_cls`, stride 8 | mean (qgis default) | 0.775 | **0.927** | 0.473 |
| PB | `head_cls`, stride 8 | mean (qgis default) | 0.749 | 0.903 | 0.443 |
| P | `embed`, stride 4 | mean | 0.255 | 0.273 | 0.219 |
| PB | `embed`, stride 4 | mean | 0.326 | 0.320 | 0.338 |
| JZ | `embed`, stride 4 | mean | 0.293 | 0.326 | 0.227 |
| JZB | `embed`, stride 4 | mean | **0.445** | **0.413** | 0.511 |

- **`head_cls`, the reading to serve, gets slightly worse on the common classes** (0.927 to
  0.902). With GeM the nine-class mean still rises, but only because of helicopter: over the
  other eight classes it falls from 0.863 to 0.823 (see *Per-class MAP@R*). The loss is in
  airplane (0.96 to 0.82) and windmill (1.00 to 0.87).
- **`embed` ranks better with background**, on the common classes too: 0.273 to 0.320 in
  pre-training and 0.326 to 0.413 in the frozen joint run. It remains far below `head_cls`.
- Prototype top-1 of `embed` on `val_mini` peaks at 0.947 for PB, against 0.925 for P.
- None of this changes which checkpoint to serve: J's `head_cls` level 0 (0.826 over all
  classes, 0.929 over the common ones).

**Did background make the classes collapse? No, but it crowds them.** One concern
was that the cheapest way to separate every object from background is a single shared
"object" direction, which would make different classes look alike by cosine. The training
logs fit that in the indexed `embed` vectors (before the projector):

| Iteration | P same / other class | PB same / other class | PB to background |
|---|---|---|---|
| 1,000 | 0.66 / 0.45 | 0.73 / 0.58 | 0.52 |
| 7,730 | 0.59 / 0.44 | 0.77 / 0.70 | 0.61 |
| 15,500 (end) | 0.65 / 0.58 | 0.83 / 0.80 | 0.67 |

By the end, PB's vectors of different classes have a cosine of 0.80, and background sits
further away on average (0.67). The margin between same-class and other-class cosines also
narrows: 0.03 against P's 0.08 in the last log window, and 0.033 against 0.049 on the test
boxes (stride 8, GeM). The effective rank of `embed` falls (86 to 77 on the test boxes). So
the crowding is real. It is not a collapse: the probe is level with P's, and `embed` MAP@R and
prototype top-1 both improve. Two consequences:

- **Raw similarity scores are compressed.** A fixed cosine threshold set for P (e.g. in a
  similarity UI) would accept far more for PB. Centring the vectors does little for the
  ranking: `embed` MAP@R goes from 0.286 to 0.308 for PB and from 0.251 to 0.267 for P (stride
  8, GeM, eight classes).
- **The SupCon term is the suspect, not InfoNCE** (reasoning, not a measurement). In InfoNCE
  every object must stay apart from every other object, so a shared direction does not solve
  it. Background only in the instance term, or a lower weight in the SupCon term, would test
  this. Neither is implemented: one `background_weight` serves both terms.

## Results

In short:

- **Detection does not gain from the pre-training.** Fine-tuned (F) and joint (J) end at the
  baseline's mAP; training the baseline twice as long (C) gains 2.3.
- **The class towers do get better as box features.** Read at `head_cls` level 0, MAP@R goes
  from 0.735 (B) to 0.826 (J) and the nearest-neighbour hit from 0.890 to 0.916, with the
  detector at baseline mAP. Without the 4 helicopters the gain is the same size (0.780 to
  0.864). J is the checkpoint to serve.
- **The trained `embed` map is worse than the towers it is built from**, in every checkpoint
  (MAP@R 0.22 to 0.33 against 0.78 to 0.83; 0.45 at best, JZB in round 3). Do not serve it
  as it is; the API keeps `head_cls` level 0 as the default.

One seed per run, and the retrieval sample is 3,155 boxes of 300 test images: differences of
0.01 to 0.02 are not to be read. The sample has only 4 helicopters, which carry a ninth of
every macro mean: a difference in a nine-class mean should be checked on the other classes.

### Detection, SODA-A test split (AP x 100)

| Run | mAP | AP50 | AP75 | AP_eS | AP_rS | AP_gS | AP_N |
|---|---|---|---|---|---|---|---|
| B: baseline, 6 epochs | 36.0 | 74.3 | 30.0 | 11.9 | 28.3 | 44.3 | 37.7 |
| F: P, then the plain detector, 6 epochs | 36.1 | 74.3 | 29.8 | 11.9 | 28.0 | 44.4 | 38.0 |
| J: P, then detection + contrastive, 6 epochs | 36.2 | 75.6 | 29.5 | 11.9 | 28.3 | 44.4 | 38.7 |
| C: baseline, 12 epochs | 38.3 | 76.7 | 34.1 | 13.8 | 30.3 | 46.5 | 40.2 |

| Run | airplane | container | helicopter | large-vehicle | ship | small-vehicle | storage-tank | swimming-pool | windmill |
|---|---|---|---|---|---|---|---|---|---|
| B | 50.9 | 40.2 | 18.9 | 26.9 | 46.8 | 33.2 | 44.9 | 38.9 | 23.5 |
| F | 50.7 | 39.9 | 21.9 | 26.5 | 45.8 | 32.0 | 45.4 | 39.5 | 22.9 |
| J | 49.4 | 39.6 | 21.2 | 27.2 | 47.5 | 33.6 | 45.1 | 39.3 | 22.9 |
| C | 55.2 | 42.2 | 18.4 | 31.6 | 48.8 | 35.1 | 46.6 | 41.2 | 25.5 |

F and J had 12 epochs of training in all (6 + 6), so C is their fair opponent, and it wins on
every size bucket. The backbone is frozen and the pre-training only reaches the neck and the
class towers; the regression towers start untrained in F and J. Helicopter, the rarest class,
is the only one where F and J are ahead (about +3 AP), which is the direction the
class-averaged loss was meant to help, but one class on one seed is not evidence.

### Validation during training (`val_mini`, 18,701 boxes, the `embed` reading at stride 4)

| Checkpoint | top-1 | top-3 | kNN-1 | MAP@R |
|---|---|---|---|---|
| B weights, untrained embedding head | 0.898 | 0.988 | | |
| P epoch 1 | 0.890 | 0.987 | 0.915 | 0.363 |
| P epoch 2 | 0.905 | 0.992 | 0.939 | 0.355 |
| P epoch 3 | 0.914 | 0.995 | 0.922 | 0.316 |
| P epoch 4 | 0.923 | 0.995 | 0.916 | 0.289 |
| P epoch 5 (kept by `save_best`) | 0.926 | 0.996 | 0.918 | 0.274 |
| P epoch 6 | 0.918 | 0.995 | 0.908 | 0.233 |
| J epoch 6 (val mAP 0.373) | 0.936 | 0.996 | 0.901 | 0.206 |
| H epoch 6 | 0.881 | 0.991 | 0.908 | |

The metric and `save_best` work as intended. What they watch is the `embed` reading: its
prototype accuracy rises a little over an untrained head, its nearest neighbour peaks at
epoch 2, and its MAP@R falls every epoch. F and J were started from P's epoch 6 (the run
script loads the last epoch).

### Box retrieval, SODA-A test split

`tools/roi_contrast/eval_box_retrieval.py`: 300 images, 3,155 ground-truth boxes, read the
way qgis_annotations reads them (the API's grid as int8 unit cells, rotated RoI align 7 x 7,
pooling, L2). Macro over classes; a query never sees boxes of its own image. Stride 8.
*Loose* queries with the box redrawn loosely. The last column is the mean cosine between two
boxes of one class / of different classes.

| Run | Reading | Pooling | MAP@R | R-Prec | kNN-1 | proto top-1 | proto top-3 | loose kNN-1 | cos same / other |
|---|---|---|---|---|---|---|---|---|---|
| B | `head_cls` level 0 | mean | 0.735 | 0.775 | 0.860 | 0.934 | 0.994 | 0.891 | 0.86 / 0.45 |
| B | `head_cls` level 0 | gem | 0.735 | 0.771 | 0.890 | 0.935 | 0.993 | 0.887 | 0.87 / 0.56 |
| F | `head_cls` level 0 | mean | 0.755 | 0.790 | 0.924 | 0.946 | 0.993 | 0.922 | 0.86 / 0.46 |
| F | `head_cls` level 0 | gem | 0.761 | 0.793 | 0.926 | 0.944 | 0.994 | 0.897 | 0.88 / 0.57 |
| P | `head_cls` level 0 | mean | 0.775 | 0.798 | 0.853 | 0.928 | 0.994 | 0.846 | 0.82 / 0.06 |
| P | `head_cls` level 0 | gem | 0.783 | 0.806 | 0.857 | 0.945 | 0.994 | 0.852 | 0.84 / 0.19 |
| H | `head_cls` level 0 | mean | 0.784 | 0.811 | 0.864 | 0.925 | 0.995 | 0.863 | 0.82 / 0.08 |
| H | `head_cls` level 0 | gem | 0.810 | 0.841 | 0.874 | 0.943 | 0.995 | 0.898 | 0.85 / 0.20 |
| J | `head_cls` level 0 | mean | 0.818 | 0.857 | 0.884 | 0.950 | 0.996 | 0.907 | 0.85 / 0.20 |
| J | `head_cls` level 0 | gem | 0.826 | 0.855 | 0.916 | 0.950 | 0.995 | 0.912 | 0.87 / 0.33 |
| P | `embed` | mean | 0.260 | 0.375 | 0.820 | 0.868 | 0.941 | 0.825 | 0.58 / 0.51 |
| P | `embed` | gem | 0.246 | 0.363 | 0.837 | 0.880 | 0.940 | 0.831 | 0.61 / 0.56 |
| H | `embed` | mean | 0.334 | 0.441 | 0.823 | 0.852 | 0.938 | 0.818 | 0.51 / 0.44 |
| H | `embed` | gem | 0.311 | 0.421 | 0.832 | 0.855 | 0.938 | 0.828 | 0.54 / 0.49 |
| J | `embed` | mean | 0.230 | 0.361 | 0.821 | 0.879 | 0.997 | 0.818 | 0.64 / 0.61 |
| J | `embed` | gem | 0.218 | 0.350 | 0.826 | 0.892 | 0.997 | 0.824 | 0.66 / 0.64 |

`head_cls` level 0, stride 8, mean of B is what qgis_annotations reads from the current
detector. Against it:

- **J, `head_cls` level 0, GeM**: MAP@R +0.09, kNN-1 +0.06, prototype top-1 +0.02, and the
  detector is unchanged (36.2 mAP). This is the useful outcome of the study.
- **F** (no contrastive loss after the pre-training) keeps none of the MAP@R gain once
  helicopter is left out (0.763 against B's 0.765, GeM); its nine-class lead, and most of its
  lead in nearest neighbour, are that class. The detection loss alone moves the towers back
  towards the baseline's geometry (cosine between classes 0.46, as in B).
- **P and H** were never trained to detect, and their towers already rank better than B's
  (MAP@R 0.78 to 0.81), with a much lower cosine between classes (0.06 to 0.20 against 0.45).
- **`embed`** is below B on every measure, and training it bought little: prototype top-1 on
  `val_mini` went from 0.898 with an untrained head to 0.926 at best.

### Per-class MAP@R

A re-evaluation of the same boxes, split by class (stride 8, GeM; from a one-off script, as
`eval_box_retrieval.py` reports MAP@R only as class means). "Centred" subtracts the mean
vector of all boxes before comparing.

| Run | Reading | 9 classes | 8 classes (no helicopter) | 8 classes, centred | helicopter (4 boxes) | large-vehicle | container | airplane | windmill |
|---|---|---|---|---|---|---|---|---|---|
| B | `head_cls` | 0.735 | 0.765 | 0.771 | 0.50 | 0.22 | 0.58 | 0.92 | 0.98 |
| F | `head_cls` | 0.761 | 0.763 | 0.772 | 0.75 | 0.20 | 0.58 | 0.92 | 0.96 |
| P | `head_cls` | 0.783 | 0.863 | 0.858 | 0.14 | 0.34 | 0.78 | 0.96 | 1.00 |
| J | `head_cls` | 0.826 | 0.864 | 0.862 | 0.51 | 0.34 | 0.75 | 0.97 | 1.00 |
| PB | `head_cls` | 0.805 | 0.823 | 0.818 | 0.67 | 0.30 | 0.76 | 0.82 | 0.87 |
| P | `embed` | 0.246 | 0.251 | 0.267 | 0.21 | 0.05 | 0.18 | 0.31 | 0.38 |
| J | `embed` | 0.218 | 0.219 | 0.231 | 0.21 | 0.03 | 0.20 | 0.29 | 0.38 |
| JZ | `embed` | 0.274 | 0.282 | 0.295 | 0.21 | 0.04 | 0.24 | 0.42 | 0.39 |
| PB | `embed` | 0.301 | 0.286 | 0.308 | 0.42 | 0.07 | 0.25 | 0.28 | 0.42 |
| JZB | `embed` | 0.416 | 0.385 | 0.412 | 0.67 | 0.09 | 0.34 | 0.40 | 0.68 |

- **P and J are level** (0.863 and 0.864); J's nine-class lead over P is helicopter. Both are
  well above B and F. So the gain comes from the contrastive loss, and it is lost when
  training goes on without it.
- **`embed` is poor in every class**, not only in the large ones.

### Why the `embed` map is worse (partly measured, partly speculation)

Where the quality is lost, inside single checkpoints (stride 4, mean pooling):

| Run | Reading | Dim | MAP@R | kNN-1 | proto top-1 | cos same | cos other | effective rank |
|---|---|---|---|---|---|---|---|---|
| B | `head_cls` level 0 | 128 | 0.732 | 0.894 | 0.935 | 0.87 | 0.45 | 41 |
| B | `head_cls`, all four levels side by side | 512 | 0.568 | 0.853 | 0.913 | 0.68 | 0.40 | 163 |
| B | `backbone`, all levels (frozen DINOv3) | 1440 | 0.321 | 0.759 | 0.780 | 0.75 | 0.72 | 834 |
| P | `head_cls` level 0 | 128 | 0.785 | 0.855 | 0.930 | 0.81 | 0.07 | 30 |
| P | `head_cls`, all four levels side by side | 512 | 0.500 | 0.848 | 0.875 | 0.48 | 0.26 | 170 |
| P | `embed` (those four levels -> 1x1 conv -> BN -> ReLU) | 128 | 0.255 | 0.823 | 0.872 | 0.57 | 0.51 | 88 |
| J | `head_cls` level 0 | 128 | 0.819 | 0.892 | 0.952 | 0.86 | 0.21 | 40 |
| J | `head_cls`, all four levels side by side | 512 | 0.650 | 0.874 | 0.892 | 0.59 | 0.31 | 189 |
| J | `embed` | 128 | 0.230 | 0.822 | 0.881 | 0.63 | 0.60 | 83 |

Measured:

1. **Putting the pyramid levels side by side costs 0.16 to 0.29 MAP@R**, and it does so in
   the baseline too, where nothing was trained for it. Most SODA-A objects are 8 to 16 px, so
   a cell of the stride-16 and stride-32 levels covers several objects and their surroundings:
   three quarters of the concatenated vector describe the neighbourhood, not the box.
2. **The trained projection loses about as much again.** After the 1x1 conv, BN and ReLU, the
   cosine between boxes of different classes is 0.51 to 0.64, nearly that of boxes of one
   class. In the level-0 tower of the same checkpoint, trained by the same loss, it is 0.07
   (P) and 0.21 (J).
   So the loss does shape cosine-compact features; they do not survive the last layer.
3. **The joint detection loss is not the cause**: J's towers have the best MAP@R of all.

Speculation about point 2 and the fall of MAP@R over the epochs (2 and 5 were tested later;
neither explains it):

1. **The loss sees the projector output, the metric its input.** The MLP projector only needs
   the class to be recoverable from the box vector, not arranged by cosine. Class means stay
   apart, so the prototype scores hold; MAP@R needs every same-class box ranked above every
   other box. With the level-0 tower further from the loss than the projection, it is odd
   that the tower is the compact one; the two points below may be why.
2. **A growing shared component.** The cells are non-negative, so every cosine is positive.
   During training the cosine between classes rose from 0.44 to 0.56 (0.65 in J), GeM p from
   3.0 to 3.4 (3.57 in J), and the effective rank fell slightly. A common direction squeezes
   all cosines into a narrow band; the order deep in the list (R is in the thousands for
   small-vehicle) turns to noise first, the first neighbour last. The projector's first layer
   can subtract a common offset, so the loss does not punish it. *Tested:* subtracting the
   mean vector adds only 0.01 to 0.03 MAP@R, so a common offset is at most a small part.
3. **The SSL term can be solved with the surroundings.** Half of the loss asks to tell every
   object from every other one. The coarse levels offer the scene, which separates objects of
   different images at once, so the projection may learn to pass scene content. The metric
   leaves the query's own image out of the gallery, where that content is of no use.
4. **Per-scene positives.** Most SupCon positives of a box come from its own image (up to 12
   per class and image), so "same class" may be learnt partly as "same class in this scene".
5. **Large classes.** MAP@R is a macro mean with R equal to the class size; the fall may sit
   in a few large classes. *Tested at the last epoch:* `embed` is low in every class.

What would separate the rest: MAP@R of the projector output on the same boxes (1); the cosine between boxes of one image against boxes of one
class (3, 4); a run with `levels: [0]`, one with `lambda_sup: 1.0`, and one with a linear
projector or the loss on the box vector itself.

Until then: use `head_cls` level 0, and note that `BoxRetrievalMetric` scores the `embed`
reading, so `save_best: retrieval/top1` picks the epoch for the reading that is not served.

### Held-out classes

H trained with helicopter, large-vehicle and windmill left out of SupCon (they still take
part in the SSL term). In the test sample these are 4, 129 and 285 boxes: helicopter moves in
steps of 0.25 and makes the macro mean over the three noisy, and windmill is at 1.00
everywhere, so the large-vehicle column is the one to read. Stride 8, GeM; seen / held-out.

| Run | Reading | MAP@R | kNN-1 | proto top-1 | kNN-1 large-vehicle |
|---|---|---|---|---|---|
| frozen backbone (no training; all levels, stride 4) | `backbone` | 0.353 / 0.292 | 0.837 / 0.636 | 0.848 / 0.660 | 0.41 |
| B (labels of all classes) | `head_cls` level 0 | 0.819 / 0.567 | 0.953 / 0.763 | 0.940 / 0.926 | 0.54 |
| P (labels of all classes) | `head_cls` level 0 | 0.927 / 0.494 | 0.967 / 0.636 | 0.960 / 0.915 | 0.66 |
| **H (three classes held out)** | `head_cls` level 0 | 0.925 / 0.582 | 0.961 / 0.700 | 0.966 / 0.897 | 0.60 |
| J (labels of all classes) | `head_cls` level 0 | 0.929 / 0.618 | 0.973 / 0.803 | 0.967 / 0.915 | 0.66 |
| P | `embed` | 0.264 / 0.211 | 0.944 / 0.624 | 0.950 / 0.740 | 0.37 |
| **H** | `embed` | 0.395 / 0.144 | 0.945 / 0.607 | 0.949 / 0.668 | 0.34 |

- At `head_cls` level 0, H is level with P on the classes it never had labels for (prototype
  top-1 0.897 against 0.915, large-vehicle kNN-1 0.60 against 0.66), and far above the frozen
  backbone (0.660, 0.41). The towers do carry over to unseen classes.
- At `embed`, H is at the frozen backbone's level on its held-out classes (prototype top-1
  0.668 against 0.660): there the trained map adds nothing for a new class.
- One class fold, about 420 boxes. This is an indication, not a benchmark.

### Stride and pooling (MAP@R / kNN-1 / prototype top-1)

`head_cls` level 0:

| Run | Pooling | stride 4 | stride 8 | stride 16 |
|---|---|---|---|---|
| B | mean | 0.732 / 0.894 / 0.935 | 0.735 / 0.860 / 0.934 | 0.690 / 0.797 / 0.933 |
| B | gem | 0.715 / 0.897 / 0.937 | 0.735 / 0.890 / 0.935 | 0.683 / 0.797 / 0.933 |
| P | mean | 0.785 / 0.855 / 0.930 | 0.775 / 0.853 / 0.928 | 0.757 / 0.846 / 0.864 |
| P | gem | 0.803 / 0.886 / 0.948 | 0.783 / 0.857 / 0.945 | 0.771 / 0.850 / 0.877 |
| J | mean | 0.819 / 0.892 / 0.952 | 0.818 / 0.884 / 0.950 | 0.796 / 0.874 / 0.946 |
| J | gem | 0.826 / 0.919 / 0.953 | 0.826 / 0.916 / 0.950 | 0.816 / 0.909 / 0.949 |

`embed`:

| Run | Pooling | stride 4 | stride 8 | stride 16 |
|---|---|---|---|---|
| P | mean | 0.255 / 0.823 / 0.872 | 0.260 / 0.820 / 0.868 | 0.264 / 0.815 / 0.863 |
| P | gem | 0.240 / 0.838 / 0.884 | 0.246 / 0.837 / 0.880 | 0.254 / 0.827 / 0.871 |
| J | mean | 0.230 / 0.822 / 0.881 | 0.230 / 0.821 / 0.879 | 0.223 / 0.820 / 0.868 |
| J | gem | 0.217 / 0.828 / 0.896 | 0.218 / 0.826 / 0.892 | 0.214 / 0.827 / 0.880 |

- **Stride 4 and stride 8 are level** (within 0.01 on J); stride 4 costs four times the cells.
- **Stride 16 costs the baseline 0.06 to 0.10 kNN-1** and J only 0.01. J was trained with
  boxes pooled at 4, 8 and 16; whether that or the contrastive loss itself is the reason was
  not separated.
- **GeM is at least as good as mean**, and better on the nearest neighbour (+0.03 on B and J
  at stride 8). The towers' cells are not non-negative; GeM clamps the negatives, and the
  numbers above include that. The exponent was 3.0 for B and the trained 3.57 for J.
- The `embed` map is flat over strides, as trained, at its lower level.

`work_dirs/soda_dinov3_roi_contrast/results.md` (`run_experiments.sh collect`) has every
reading; `eval/<run>/box_retrieval.json` has per-class and per-size values.

## Stride in the qgis_annotations UI

"Stride" there is the similarity service's `out_stride`: source pixels per grid cell,
chosen on *Setup -> AI services -> Tune* from what the service offers. Box vectors have no
stride of their own: a box of `w` px spans `w / stride` cells of whatever grid the service
was tuned to.

What the measurements say for SODA-A-like imagery (objects of 8 to 16 px):

1. **Source `head_cls`, level 0 only.** Not all levels (side by side they cost 0.16 MAP@R on
   the baseline), and not this study's `embed`.
2. **Stride 8.** A box is then 1 to 2 cells and the 7 x 7 bins interpolate at most four of
   them, yet stride 4 measures no better: boxes under 16 px have a kNN-1 of 0.90 (B) and 0.93
   (J) at stride 8. Avoid 16 with a plain detector.
3. **Pooling GeM**, `gem_p` 3, with 7 bins and 2 samples.
4. **Model J** if the box vectors matter: same detections as the baseline, better vectors.

The plan had assumed the opposite on two points (that scale should come from all pyramid
levels, and that stride 4 would be needed); the tables above do not support either.

What the API does: a model with an embedding head lists the source `embed` in `/health`
`offers.sources`, with `trained_out_strides`, `default_out_stride` and `box_pooling` (type,
GeM `p`, 7 bins, 2 samples), and serves it on request only. Its default stays `head_cls`
level 0.

Suggested on the qgis_annotations side (nothing there was changed):

- **Give box vectors their own service entry.** Register the same container twice. Tune one
  to `head_cls`, level 0, stride 8 and point *Box vectors* at it; the brush keeps whatever
  it is tuned to. `VectorSuggestConfig.service` is already its own choice, so this needs no
  code.
- **Show cells per box next to the stride**: the median short side of the project's boxes
  divided by the stride (at the service's GSD). Here 1 to 2 cells was enough and under 1 cell
  (stride 16) was not, for a plain detector; a warning under 1 cell fits that.
- **Show metres per cell** (`stride x gsd_m`) on the Tune page.
- **Offer the level choice prominently.** The largest measured effect in this study is level
  0 against all levels, larger than any stride or pooling choice.
- **Cost.** Halving the stride quadruples the cells. With `SIMILARITY_MAX_CELLS` = 65,536, a
  stride-4 tile is at most 1024 px a side; stride 8 allows 2048 px.
- A stride, level or pooling change is a new feature space and needs a recompute of the box
  vectors; qgis_annotations already enforces that for the service settings.

## Serving

```bash
python -m api --config configs/soda_dinov3_roi_contrast/convnext-t-dinov3_rtmdet-p2-6e-soda_joint.yaml \
    --weights work_dirs/soda_dinov3_roi_contrast/convnext-t-dinov3_rtmdet-p2-6e-soda_joint/epoch_6.pth \
    --gsd 0.5
```

This serves `/detect` and, for `/embed`, `head_cls` level 0 by default, as for any detector
(`api/README.md`, *Similarity features*). The source `embed` is offered and served when asked
for (`--sim-source embed`, or `features.source` in a request); the results above say not to.
A pre-training checkpoint (P) has an untrained box branch, so its `/detect` returns nothing.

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

`tests/test_roi_contrast/test_roi_contrast_freeze.py` covers round 2: the frozen weights
and batch-norm statistics do not move while the classifier and box branch do, unfreezing at
an epoch, a resumed run past the switch, the checkpoint stripper and the linear probe.
`test_roi_contrast_background.py` covers round 3:

- both losses with background against written-out references, at several weights;
- with background off, the old loss is unchanged;
- background boxes hold no object, and near misses stay within 1.5 box sizes;
- the model loss runs on CPU with background on.

## Not built

Unfreezing the backbone (GUIDE.md's largest lever), SAR speckle tuning, full BCL, int8-aware
training, a held-out-class benchmark with several class folds, and any change in the
qgis_annotations repository.
