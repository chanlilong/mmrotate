# Contrastive pre-training for a rotated-box detector

We trained a detector's features so that **boxes of the same class look alike**, and asked two
questions: does that make the detector better, and does it make searching for similar boxes
better (as qgis_annotations does)?

## The answer

| Question | Answer |
|---|---|
| Does it improve detection? | **No.** Training the plain detector for longer works better. |
| Does it improve box search? | **Yes, clearly**, but only if the contrastive loss stays on while the detector trains. |
| Can the pre-trained layers be frozen, as in the SupCon paper? | **No.** Detection collapses, from 36 to 10 mAP. |
| Does showing it background boxes help? | It helps the frozen detector a little (10 to 15 mAP) and makes box search worse. |

The runs that matter, on SODA-A:

| How the model was trained | Epochs | Detection (mAP) | Box search (0 to 1) |
|---|---|---|---|
| Plain detector | 6 | 36.0 | 0.765 |
| Plain detector, trained longer | 12 | **38.3** | not measured |
| Pre-train, then train the plain detector | 6 + 6 | 36.1 | 0.763 |
| **Pre-train, then train detector and contrastive loss together** | 6 + 6 | 36.2 | **0.864** |

- **Detection** is mAP on the SODA-A test split.
- **Box search** answers: if I search with one box, how much of the top of the list is the same
  class? 1 is perfect. (It is MAP@R, averaged over 8 classes. Helicopter is left out because
  the test sample has only 4.)

**What to use**

- **You only need detections:** train the plain detector for 12 epochs. Skip pre-training.
- **You need box search too:** use the last row (`..._joint.yaml`). Detection is as good as the
  6-epoch detector's, and box search is much better. The price is about 2 mAP against the
  plain detector trained for the same 12 epochs.

**How sure is this?** Each run was done once, on one dataset, so differences of 0.01 to 0.02 in
box search or a few tenths of mAP mean nothing. The box search gain (0.10) is well above that.

**Still open:** whether the separate pre-training stage is needed at all. Training the detector
and the contrastive loss together from the start was never tried, and might do just as well.

## What we learned

**1. Pre-training does not help detection.** After 12 epochs in total, the pre-trained detectors
reach 36.1 and 36.2 mAP. The plain detector reaches 38.3 in the same 12 epochs.

**2. The contrastive loss is what improves box search, and normal training undoes it.** After
pre-training alone the score is already 0.863. Six epochs of plain detector training bring it
back to 0.763, where it started. Keeping the contrastive loss on holds it at 0.864.

**3. Freezing the pre-trained layers does not work for detection.** The SupCon paper freezes the
trained network and adds a small classifier. We did the same: freeze everything up to the
classification features, and train only the classifier and the box branch.

| Frozen layers come from | Detection (mAP) |
|---|---|
| the plain detector | 36.1 |
| contrastive pre-training | 10.1 |
| contrastive pre-training with background boxes | 15.4 |

Freezing is not the problem, since the plain detector's layers lose nothing. The pre-trained
layers *can* tell classes apart: given the correct boxes, a simple classifier on top is right
95.6 % of the time, against 94.5 % for the plain detector. But a detector must also ignore
background and place boxes precisely, and pre-training teaches neither.

**4. Background boxes are not worth adding.** Using empty boxes as "not this" examples raised
the frozen detector from 10.1 to 15.4 mAP, still far below 36.1. Box search after pre-training
dropped from 0.863 to 0.823. The classes did not collapse into each other, but they did move
closer together.

**5. The extra embedding layer should not be used.** Pre-training also trains a layer made for
box search (`embed`). It scores only 0.22 to 0.39, far worse than the detector's own
classification features (0.76 to 0.86). Every box search score above uses the detector's
features.

All tables and the remaining runs are in [RESULTS.md](RESULTS.md).

## Settings for box search (qgis_annotations)

| Setting | Use | Why |
|---|---|---|
| Model | `..._joint.yaml`, epoch 6 | best box search, same detections as the 6-epoch detector |
| Source | `head_cls`, **level 0 only** | the choice that matters most: using all levels costs 0.09 to 0.22 |
| Stride | 8 | 4 is no better and has four times the cells; 16 is only about 0.01 worse |
| Pooling | mean or GeM | no real difference |

The similarity API already defaults to this source, level and stride. Changing any of these
settings means recomputing the stored box vectors. To keep the brush on other settings,
register the same service twice and point *Box vectors* at the second one.

## How to run it

Serve the recommended model, for detection and box search:

```bash
RUN=convnext-t-dinov3_rtmdet-p2-6e-soda_joint
python -m api --config configs/soda_dinov3_roi_contrast/$RUN.yaml \
    --weights work_dirs/soda_dinov3_roi_contrast/$RUN/epoch_6.pth --gsd 0.5
```

Train the recommended model (finished steps are skipped):

```bash
tools/roi_contrast/run_experiments.sh pretrain   # 6 epochs, contrastive loss only
tools/roi_contrast/run_experiments.sh joint      # 6 epochs, detector + contrastive loss, then test
```

Repeat the whole study: `run_experiments.sh all`, then `round2` (freezing) and `round3`
(background boxes). Each collects its numbers in
`work_dirs/soda_dinov3_roi_contrast/results.md`.

### Use it on another detector

Change the model type and add an embedding head; everything else stays as it was:

```yaml
_base_: ../soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml
custom_imports: {imports: [mmrotate.roi_contrast], allow_failed_imports: false}
model:
  type: RoIContrastDetector
  det_loss_weight: 0.0        # 0: contrastive loss only; above 0: detector and contrastive loss
  embed_head: {}              # every setting has a default, listed in _base_/
val_evaluator: {_delete_: true, type: BoxRetrievalMetric}
default_hooks: {checkpoint: {save_best: retrieval/top1, rule: greater}}
```

Or without writing a config:

```bash
python tools/roi_contrast/train.py configs/rotated_rtmdet/rotated_rtmdet_tiny-3x-dota.py \
    --embed-options loss.lambda_sup=0.5 out_channels=128
```

Checkpoints load both ways between the plain and the wrapped detector through `load_from`.

| Option | What it does |
|---|---|
| `embed_head.source` | which features to train: `head_cls` (default), `head_reg` or `neck` |
| `embed_head.loss.lambda_sup` | balance of the two loss terms (below), 0.5 |
| `embed_head.sampling.background`, `embed_head.loss.background_weight` | background boxes as negatives; off by default |
| `FreezeModulesHook` (`custom_hooks`) | freezes modules by name, optionally until an epoch |

### Validation during training

Pre-training has no mAP to watch, so validation scores the box vectors instead:

| Metric | Meaning |
|---|---|
| `retrieval/top1`, `retrieval/top3` | the box's class is the closest class / among the three closest (average over classes) |
| `retrieval/knn1` | the most similar box from another image has the same class |
| `retrieval/map_r` | the box search score |

`save_best: retrieval/top1` keeps the best epoch. When the detector trains too, both kinds of
metric are reported and `save_best` can use either. One catch: during training these score the
`embed` layer, not the detector features recommended above, so they do not pick the best epoch
for box search.

## How the training works

1. Each image is seen twice, the second time rotated, flipped, zoomed or recoloured.
2. Each labelled box is read off the feature map as one vector (rotated RoI align, then
   pooling), the same way qgis_annotations reads it. It is also read once from a slightly
   misplaced, resized or turned copy of the box (overlap of at least 0.7).
3. Two losses act on the vectors, half each:
   - **Supervised (SupCon):** boxes of the same class should be close, other classes far. Rare
     classes count as much as common ones.
   - **Self-supervised (InfoNCE):** the copies of one object should be closer to each other than
     to any other object.

The backbone (DINOv3 ConvNeXt-T) stays frozen in every run. Pre-training trains the neck and
the classification layers of the head; the box branch only trains with the detector. All runs:
batch 8, seed 0, one RTX 3090.

**A trap for other code:** `mmcv.ops.RoIAlignRotated` silently returns wrong values for
channels-last feature maps, which timm ConvNeXt produces. Call `.contiguous()` first. This
package uses its own op on the GPU (`mmrotate/models/layers/rroi_align_triton/`), which is not
affected.

## Several GPUs and small batches

Training on several GPUs (DDP) is supported, also when a GPU gets a batch without boxes. The losses
compare boxes, and by default only those on the same GPU. With 2 images per GPU that is few: on
DOTA tiles about 13 objects in the median batch, and 5 or fewer in one batch out of four. The
memory of earlier batches (`embed_head.memory`) helps, but only after its first 1000 iterations.

```yaml
model:
  embed_head:
    loss: {gather: true}   # also compare with the boxes of the other GPUs (default: false)
```

The boxes of the other GPUs count from the first iteration on, and are stored in the memory too.
They carry no gradient, so this costs almost no GPU memory. Gradient accumulation does not help
here: it adds no boxes to compare with. The effect on accuracy has not been measured.

## Code and tests

- `mmrotate/roi_contrast/`: the package. No upstream file is changed.
- `tools/roi_contrast/`: training, box search evaluation, the simple-classifier test
  (`linear_probe.py`) and the run script.

```bash
pytest tests/test_roi_contrast tests/test_models/test_layers/test_rroi_align_triton.py
pytest tests/test_api/test_embed_source.py      # needs the API image (fastapi)
```

**Not tried:** contrastive and detection loss together from the start, training the backbone,
pre-training without the misplaced box copies (they may be why box placement is poor when
frozen), and other datasets.
