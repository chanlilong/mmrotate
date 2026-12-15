# Full results

The conclusions are in [README.md](README.md). This page has the numbers behind them.

- Detection is measured on the whole SODA-A test split.
- Box search is measured on 3,155 labelled boxes from 300 test images. A box is never compared
  with boxes of its own image.
- **Helicopter is left out of the averages** unless a column says "9 classes". The sample has 4
  helicopters; with 9 classes, one of them being right or wrong moves the average by 0.03, more
  than most differences between runs.
- Every run was done once (seed 0). Do not read differences of 0.01 to 0.02.

## The runs

Config names are short for `convnext-t-dinov3_rtmdet-p2-6e-soda_<name>.yaml`. The letters are
the codes used in comments of the configs and of `run_experiments.sh`.

| Run | Config | Code | Starts from | What trains |
|---|---|---|---|---|
| Plain detector, 6 epochs | `../soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml` | B | scratch | detector |
| Plain detector, 12 epochs | `convnext-t-dinov3_rtmdet-p2-12e-soda.yaml` | C | scratch | detector |
| Pre-trained only | `pretrain` | P | scratch | contrastive loss only |
| Pre-trained, then plain detector | `finetune` | F | pre-trained | detector |
| Pre-trained, then detector + contrastive | `joint` | J | pre-trained | detector and contrastive loss |
| Pre-trained layers at 0.1x learning rate | `finetune-lowlr` | LR | pre-trained | detector, the pre-trained layers slowly |
| Pre-trained layers frozen for 3 epochs, then trained | `lpft` | LP-FT | pre-trained | classifier and box branch, then everything |
| Frozen plain-detector layers | `baseline-frozen` | BZ | plain detector | classifier and box branch, both reset |
| Frozen pre-trained layers | `finetune-frozen` | FZ | pre-trained | classifier and box branch |
| Frozen pre-trained layers + contrastive | `joint-frozen` | JZ | pre-trained | classifier, box branch and `embed` layer |
| Pre-trained with background | `pretrain-bg` | PB | scratch | contrastive loss with background boxes |
| Frozen, pre-trained with background, + contrastive | `joint-frozen-bg` | JZB | pre-trained with background | classifier, box branch and `embed` layer |
| Pre-trained, 3 classes hidden | `pretrain-holdout` | H | scratch | contrastive loss, without labels for helicopter, large-vehicle and windmill |

The backbone is frozen in all of them. "Scratch" means a new neck and head on that backbone.
"Frozen layers" are the neck and the classification layers (`bbox_head.cls_convs`).

## Detection

AP x 100. The last four columns are SODA-A's object size groups.

| Run | mAP | AP50 | AP75 | extremely small | relatively small | generally small | normal |
|---|---|---|---|---|---|---|---|
| Plain detector, 6 epochs | 36.0 | 74.3 | 30.0 | 11.9 | 28.3 | 44.3 | 37.7 |
| Plain detector, 12 epochs | 38.3 | 76.7 | 34.1 | 13.8 | 30.3 | 46.5 | 40.2 |
| Pre-trained, then plain detector | 36.1 | 74.3 | 29.8 | 11.9 | 28.0 | 44.4 | 38.0 |
| Pre-trained, then detector + contrastive | 36.2 | 75.6 | 29.5 | 11.9 | 28.3 | 44.4 | 38.7 |
| Pre-trained layers at 0.1x learning rate | 30.7 | 68.9 | 21.6 | 7.9 | 23.5 | 38.6 | 32.4 |
| Pre-trained layers frozen for 3 epochs, then trained | 30.6 | 69.6 | 21.6 | 8.8 | 23.6 | 37.9 | 32.2 |
| Frozen plain-detector layers | 36.1 | 74.4 | 30.1 | 12.2 | 28.3 | 44.5 | 37.7 |
| Frozen pre-trained layers | 9.9 | 30.0 | 3.5 | 1.6 | 7.8 | 13.0 | 10.4 |
| Frozen pre-trained layers + contrastive | 10.1 | 30.4 | 3.5 | 1.6 | 7.9 | 13.5 | 10.2 |
| Frozen, pre-trained with background, + contrastive | 15.4 | 44.2 | 6.4 | 2.9 | 12.8 | 20.3 | 15.0 |

Per class:

| Run | airplane | container | helicopter | large-vehicle | ship | small-vehicle | storage-tank | swimming-pool | windmill |
|---|---|---|---|---|---|---|---|---|---|
| Plain detector, 6 epochs | 50.9 | 40.2 | 18.9 | 26.9 | 46.8 | 33.2 | 44.9 | 38.9 | 23.5 |
| Plain detector, 12 epochs | 55.2 | 42.2 | 18.4 | 31.6 | 48.8 | 35.1 | 46.6 | 41.2 | 25.5 |
| Pre-trained, then plain detector | 50.7 | 39.9 | 21.9 | 26.5 | 45.8 | 32.0 | 45.4 | 39.5 | 22.9 |
| Pre-trained, then detector + contrastive | 49.4 | 39.6 | 21.2 | 27.2 | 47.5 | 33.6 | 45.1 | 39.3 | 22.9 |
| Pre-trained layers at 0.1x learning rate | 42.9 | 34.8 | 19.1 | 17.4 | 39.0 | 27.5 | 41.9 | 34.4 | 19.1 |
| Pre-trained layers frozen for 3 epochs, then trained | 43.7 | 34.3 | 14.7 | 19.7 | 40.6 | 27.6 | 42.6 | 33.1 | 19.5 |
| Frozen plain-detector layers | 50.9 | 40.2 | 19.6 | 26.8 | 47.0 | 33.2 | 44.8 | 39.0 | 23.5 |
| Frozen pre-trained layers | 25.8 | 1.6 | 10.0 | 0.2 | 2.5 | 7.8 | 23.5 | 16.8 | 0.8 |
| Frozen pre-trained layers + contrastive | 26.1 | 2.2 | 10.4 | 0.2 | 2.7 | 7.9 | 23.1 | 17.4 | 0.8 |
| Frozen, pre-trained with background, + contrastive | 30.0 | 8.7 | 11.0 | 0.9 | 14.0 | 13.5 | 31.2 | 21.0 | 8.6 |

- The less the pre-trained layers are allowed to change, the worse the detector: trained
  normally 36.1, slowly 30.7, frozen for half the time 30.6, always frozen 9.9.
- The two "frozen pre-trained" runs should match, since the `embed` layer does not feed
  detection. They do (9.9 and 10.1).
- Background boxes help every class of the frozen detector, ship, storage-tank, windmill and
  container most. AP75 stays low (6.4 against 30.1), so box placement is still poor. A likely
  reason, not tested: pre-training treats slightly misplaced copies of a box as equal to it.

mAP on the validation subset after each epoch:

| Run | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Pre-trained, then plain detector | 24.7 | 29.7 | 35.1 | 36.7 | 37.7 | 38.0 |
| Pre-trained layers at 0.1x learning rate | 17.5 | 25.0 | 29.6 | 30.6 | 32.3 | 32.9 |
| Pre-trained layers frozen for 3 epochs, then trained | 4.6 | 6.4 | 8.7 | 27.9 | 31.4 | 32.3 |
| Frozen plain-detector layers | 33.5 | 36.6 | 37.2 | 37.4 | 38.2 | 38.4 |
| Frozen pre-trained layers | 4.6 | 6.4 | 8.7 | 9.5 | 9.9 | 10.1 |
| Frozen pre-trained layers + contrastive | 4.4 | 6.4 | 8.7 | 9.8 | 10.3 | 10.7 |
| Frozen, pre-trained with background, + contrastive | 10.9 | 9.7 | 14.5 | 15.2 | 16.1 | 16.3 |

## Box search

Stride 8, GeM pooling.

- **Box search** is MAP@R: with R boxes of the query's class in the sample, how well the first R
  results are filled with them.
- **Nearest box right:** the most similar box has the same class.
- **Nearest class right:** the closest class average is the box's own class.
- **Centred:** box search after subtracting the mean of all vectors.
- `head_cls` is the detector's classification features (level 0); `embed` is the extra layer.
- The class columns are box search per class.

| Run | Features | Box search, 8 classes | nearest box right | nearest class right | Box search, centred | Box search, 9 classes | airplane | container | large-vehicle | ship | small-vehicle | storage-tank | swimming-pool | windmill |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain detector, 6 epochs | `head_cls` | 0.765 | 0.907 | 0.927 | 0.771 | 0.735 | 0.92 | 0.58 | 0.22 | 0.92 | 0.86 | 0.77 | 0.87 | 0.98 |
| Pre-trained, then plain detector | `head_cls` | 0.763 | 0.917 | 0.937 | 0.772 | 0.761 | 0.92 | 0.58 | 0.20 | 0.90 | 0.87 | 0.77 | 0.92 | 0.96 |
| Pre-trained only | `head_cls` | 0.863 | 0.933 | 0.938 | 0.858 | 0.783 | 0.96 | 0.78 | 0.34 | 0.97 | 0.90 | 0.96 | 1.00 | 1.00 |
| Pre-trained, then detector + contrastive | `head_cls` | 0.864 | 0.937 | 0.943 | 0.862 | 0.826 | 0.97 | 0.75 | 0.34 | 0.98 | 0.91 | 0.97 | 0.99 | 1.00 |
| Pre-trained with background | `head_cls` | 0.823 | 0.929 | 0.930 | 0.818 | 0.805 | 0.82 | 0.76 | 0.30 | 0.97 | 0.90 | 0.96 | 0.99 | 0.87 |
| Pre-trained only | `embed` | 0.251 | 0.879 | 0.928 | 0.267 | 0.246 | 0.31 | 0.18 | 0.05 | 0.21 | 0.28 | 0.33 | 0.28 | 0.38 |
| Pre-trained, then detector + contrastive | `embed` | 0.219 | 0.867 | 0.941 | 0.231 | 0.218 | 0.29 | 0.20 | 0.03 | 0.16 | 0.21 | 0.25 | 0.23 | 0.38 |
| Frozen pre-trained layers + contrastive | `embed` | 0.282 | 0.878 | 0.941 | 0.295 | 0.274 | 0.42 | 0.24 | 0.04 | 0.27 | 0.22 | 0.35 | 0.32 | 0.39 |
| Pre-trained with background | `embed` | 0.286 | 0.893 | 0.942 | 0.308 | 0.301 | 0.28 | 0.25 | 0.07 | 0.29 | 0.34 | 0.30 | 0.35 | 0.42 |
| Frozen, pre-trained with background, + contrastive | `embed` | 0.385 | 0.902 | 0.944 | 0.412 | 0.416 | 0.40 | 0.34 | 0.09 | 0.35 | 0.38 | 0.39 | 0.45 | 0.68 |

- The frozen runs have the `head_cls` features they started from, so they are not repeated.
- The 9-class average hid two things: that plain detector training loses the *whole* gain, and
  that background boxes make `head_cls` worse (airplane and windmill lose most).
- Background boxes make the `embed` layer better, but it stays far below `head_cls`.

## Classifying given boxes (linear probe)

A simple classifier (logistic regression) is fitted on the box vectors of 2,000 training images
and tested on the 3,155 test boxes. The boxes are given, so there is no background to reject and
nothing to place.

| Run | Features | all boxes | average of 8 classes | helicopters right |
|---|---|---|---|---|
| Plain detector, 6 epochs | `backbone` | 0.920 | 0.892 | 2 of 4 |
| Plain detector, 6 epochs | `head_cls` | 0.945 | 0.930 | 2 of 4 |
| Pre-trained, then plain detector | `head_cls` | 0.951 | 0.939 | 3 of 4 |
| Pre-trained only | `head_cls` | 0.956 | 0.945 | 0 of 4 |
| Pre-trained, then detector + contrastive | `head_cls` | 0.961 | 0.950 | 2 of 4 |
| Pre-trained layers frozen for 3 epochs, then trained | `head_cls` | 0.952 | 0.928 | 2 of 4 |
| Pre-trained layers at 0.1x learning rate | `head_cls` | 0.945 | 0.925 | 0 of 4 |
| Pre-trained, 3 classes hidden | `head_cls` | 0.951 | 0.935 | 2 of 4 |
| Pre-trained with background | `head_cls` | 0.959 | 0.944 | 2 of 4 |
| Pre-trained only | `embed` | 0.959 | 0.943 | 2 of 4 |
| Pre-trained, then detector + contrastive | `embed` | 0.959 | 0.940 | 3 of 4 |
| Pre-trained, 3 classes hidden | `embed` | 0.957 | 0.937 | 3 of 4 |
| Frozen pre-trained layers + contrastive | `embed` | 0.959 | 0.945 | 2 of 4 |
| Pre-trained with background | `embed` | 0.956 | 0.943 | 4 of 4 |
| Frozen, pre-trained with background, + contrastive | `embed` | 0.958 | 0.944 | 3 of 4 |

Averaged over 8 classes, pre-training is slightly ahead of the plain detector (0.945 against
0.930), and background boxes change nothing. The `embed` vectors hold the class information
about as well as `head_cls`; they just do not rank by similarity.

## Which features, stride and pooling

Features (box search over the six common classes, i.e. without helicopter, large-vehicle and
windmill; stride 8, GeM):

| Features | Plain detector, 6 epochs | Pre-trained only | Pre-trained, then detector + contrastive |
|---|---|---|---|
| classification features, level 0 | 0.819 | 0.927 | 0.929 |
| classification features, all levels | 0.650 | 0.708 | 0.840 |
| neck, all levels | 0.425 | 0.474 | 0.294 |
| frozen backbone, all levels | 0.337 | 0.338 | 0.339 |
| `embed` layer | - | 0.264 | 0.224 |

Stride and pooling, `head_cls` level 0 (box search over the six common classes / nearest box
right over eight classes):

| Run | Pooling | stride 4 | stride 8 | stride 16 |
|---|---|---|---|---|
| Plain detector, 6 epochs | mean | 0.827 / 0.913 | 0.840 / 0.905 | 0.835 / 0.897 |
| Plain detector, 6 epochs | gem | 0.800 / 0.916 | 0.819 / 0.907 | 0.822 / 0.897 |
| Pre-trained only | mean | 0.927 / 0.931 | 0.927 / 0.928 | 0.920 / 0.921 |
| Pre-trained only | gem | 0.928 / 0.934 | 0.927 / 0.933 | 0.921 / 0.925 |
| Pre-trained, then detector + contrastive | mean | 0.932 / 0.941 | 0.932 / 0.932 | 0.928 / 0.921 |
| Pre-trained, then detector + contrastive | gem | 0.928 / 0.940 | 0.929 / 0.937 | 0.926 / 0.929 |

## Classes it never saw labels for

Helicopter, large-vehicle and windmill were hidden from the supervised loss in one run. With 4
helicopters, and windmill easy for every model, large-vehicle (129 boxes) is the column to read.

| Run | Features | box search, the 6 other classes | large-vehicle: nearest box right | windmill: nearest box right |
|---|---|---|---|---|
| Plain detector, 6 epochs | `backbone` | 0.337 | 0.40 | 1.00 |
| Plain detector, 6 epochs | `head_cls` | 0.819 | 0.54 | 1.00 |
| Pre-trained only | `head_cls` | 0.927 | 0.66 | 1.00 |
| Pre-trained, 3 classes hidden | `head_cls` | 0.925 | 0.60 | 1.00 |
| Pre-trained, then detector + contrastive | `head_cls` | 0.929 | 0.66 | 1.00 |
| Pre-trained only | `embed` | 0.264 | 0.37 | 1.00 |
| Pre-trained, 3 classes hidden | `embed` | 0.395 | 0.34 | 0.98 |

With `head_cls`, the hidden class is found nearly as well as when its labels were used, and
better than with the frozen backbone. With `embed` it is not. This is one class on one run: an
indication only.

## Do background boxes make the classes collapse?

They crowd them, but the classes stay separable. Average cosine between `embed` vectors during
pre-training, without and with background boxes:

| Iteration | same class | other classes | object to background |
|---|---|---|---|
| 1,000 | 0.66 / 0.73 | 0.45 / 0.58 | - / 0.52 |
| 7,730 | 0.59 / 0.77 | 0.44 / 0.70 | - / 0.61 |
| 15,500 (end) | 0.65 / 0.83 | 0.58 / 0.80 | - / 0.67 |

With background, all objects become more alike, and the gap between "same class" and "other
classes" shrinks from 0.08 to 0.03. A fixed similarity threshold would therefore likely let
more wrong boxes through. The classifier test above is unchanged, so this is not a collapse.
The supervised loss is the likely cause, because one shared "this is an object" direction is enough to separate
objects from background. Using background only in the self-supervised loss would test that; it
needs a separate weight, which does not exist yet.

Setup: one background box per object box (8 to 48 per image), overlap with any object below 0.3,
half of them close to an object and half anywhere; `background_weight` 1, i.e. background counts
as much as one class.

## Why is the `embed` layer so poor at box search?

Known:

- **Combining all pyramid levels hurts**, even in the plain detector (table above). Most objects
  are 8 to 16 px, and the coarse levels mostly describe their surroundings.
- **The layer itself loses more.** Its vectors of different classes are almost as similar as
  those of one class.
- It is poor in every class, not only the large ones.
- A shared offset is not the main reason: centring adds only 0.01 to 0.03.
- It gets worse while training goes on: from 0.36 to 0.23 on the validation subset over the six
  pre-training epochs, while "nearest class right" goes up.

Guesses, not tested: the loss acts on a further small network after this layer, so the layer
itself is free to be arranged badly; and the self-supervised loss may reward describing the scene
instead of the object.

## Was the freeze exact?

Yes. The frozen tensors are bit-identical to the loaded ones in the raw weights
(`ema_state_dict`). The averaged copy used for testing differs by rounding, at most 3e-5.
