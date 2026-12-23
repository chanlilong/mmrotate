# Frozen DINOv3 backbones for small-object detection on SODA-A

ViT-S/16 with ViTDet vs ViT-CoMer adapters, against ConvNeXt-T, then NWD-RKA and NWD-DSL-RKA, with a rotated
RTMDet head at P2.

<!-- RESULTS -->

## Results

Test split, AP × 100, seed 0 unless noted, with the configs' test settings (`nms_pre` 2000, `max_per_img` 1000).
Those settings cut recall in crowded patches, DCFL's most of all. For the comparison with dense-safe test settings,
which changes the DCFL verdict, see [Re-test with dense-safe settings](#re-test-with-dense-safe-test-settings).
Seed-to-seed noise is about ±0.1 mAP (ViTDet, ConvNeXt-T). The full
tables (all classes, val_mini curves, cost) are in `work_dirs/soda_dinov3/results.md`. The false-alarm tables are
in `work_dirs/soda_dinov3/false_alarms.md` and `fppi_recall.png`.

### Accuracy

| run | mAP | AP50 | AP75 | eS | rS | gS | N | small-vehicle | large-vehicle | val_mini ep 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| ViTDet (2 seeds) | 17.5 | 48.0 | 7.5 | 1.2 | 7.8 | 24.4 | 27.7 | 5.3 | 8.8 | 17.3 |
| ViTDet + LoRA | 33.7 | 73.0 | 25.4 | 7.9 | 24.8 | 44.5 | 39.2 | 29.2 | 27.6 | 34.7 |
| ConvNeXt-T (2 seeds) | 36.0 | 74.0 | 30.3 | 11.8 | 28.0 | 44.1 | 38.0 | 33.0 | 26.0 | 37.9 |
| ConvNeXt-T + DCFL | 37.2 | 74.3 | 32.1 | 12.1 | 29.0 | 46.0 | 41.4 | 28.6 | 32.8 | 40.5 |
| CoMer, no injector | 37.0 | 75.5 | 31.5 | 11.9 | 28.4 | 44.1 | 40.2 | 34.0 | 32.1 | 38.8 |
| CoMer | 38.4 | 77.3 | 33.3 | 13.4 | 29.7 | 47.7 | 41.7 | 36.4 | 31.7 | 39.0 |
| CoMer + LoRA | 38.2 | 77.7 | 32.8 | 13.8 | 30.6 | 47.7 | 39.8 | 35.8 | 33.8 | 38.3 |
| CoMer + NWD-RKA | 35.6 | 73.9 | 29.2 | 12.3 | 26.7 | 44.1 | 39.6 | 30.9 | 25.2 | 36.4 |
| CoMer + NWD-DSL-RKA | 38.4 | 77.6 | 32.9 | 13.3 | 29.9 | 47.9 | 40.5 | 36.3 | 33.2 | 39.6 |
| CoMer + DCFL | 37.0 | 75.3 | 30.9 | 12.6 | 28.7 | 45.6 | 41.9 | 29.3 | 33.1 | 38.5 |
| Fast CoMer | 38.1 | 77.0 | 32.9 | 12.8 | 29.0 | 48.0 | 40.6 | – | – | 39.1 |
| Fast CoMer + RiO-DETRv2 (NMS-free) | 37.5 | 73.3 | 33.9 | 13.1 | 29.9 | 46.9 | 40.5 | 37.3 | 34.5 | 37.6 |
| Fast CoMer + RiO-DETRv2, NMS 0.1 added | 38.6 | 76.8 | 34.0 | 13.5 | 30.5 | 48.5 | 42.0 | 37.8 | 37.5 | – |
| Fast CoMer + 6-layer RiO-DETRv2 (NMS-free) | 37.8 | 73.6 | 34.2 | 13.5 | 29.9 | 46.9 | 40.6 | 36.3 | 35.7 | 38.1 |
| Fast CoMer + 6-layer RiO-DETRv2, NMS 0.1 added | 38.5 | 76.2 | 34.2 | 13.8 | 30.5 | 48.0 | 41.8 | 36.7 | 38.3 | – |
| **Fast CoMer + large RiO-DETRv2 (NMS-free)** | **40.4** | 77.9 | **37.4** | 14.8 | **32.1** | 50.0 | 43.4 | 37.9 | 39.2 | **40.8** |
| Fast CoMer + large RiO-DETRv2, NMS 0.1 added | **40.5** | **78.8** | 37.0 | **15.0** | **32.1** | **50.2** | 43.4 | 37.8 | **40.9** | – |
| **Fast CoMer + Dynamic DETR decoder (NMS-free)** | 40.3 | 77.3 | **37.4** | 14.3 | 31.7 | 50.0 | 43.9 | **38.0** | 37.6 | **40.8** |
| Fast CoMer + Dynamic DETR decoder, NMS 0.1 added | 40.4 | 78.3 | 37.3 | 14.6 | 31.9 | 50.1 | **44.1** | **38.0** | 39.7 | – |
| Fast CoMer + lean Dynamic DETR decoder (NMS-free) | 37.0 | 74.4 | 31.8 | 12.5 | 29.1 | 46.6 | 39.9 | 36.7 | 31.3 | 37.1 |
| Fast CoMer + lean Dynamic DETR decoder, NMS 0.1 added | 37.4 | 76.0 | 31.7 | 12.8 | 29.3 | 47.2 | 40.8 | 36.8 | 34.7 | – |

The last eleven rows use the faster CoMer recipe
([`tov-exactvit`](../../mmrotate/models/backbones/comer_fast/COMER_FAST.md)), so the baseline for the two
query-based detectors is the Fast CoMer row (RTMDet with DSL). They have no `nms_pre` cap, and their neck has 256
channels against RTMDet's 128, except in the lean run, which also has 128. See
[RiO-DETRv2](#rio-detrv2-a-query-based-detector-on-the-same-backbone),
[Dynamic DETR](#dynamic-detr-decoder),
[its lean version](#at-rtmdets-parameter-count-the-lead-is-gone),
[the large RiO-DETRv2](#rio-detrv2-at-dynamic-detrs-size-a-tie) and
[the 6-layer RiO-DETRv2](#six-layers-at-256-channels-depth-alone-adds-almost-nothing).

- **H1 (CoMer > ViTDet): yes, by a wide margin.** +20.9 mAP, and eS goes from 1.2 to 13.4. LoRA closes most of
  ViTDet's gap (33.7) but not all of it.
- **H2 (ViTDet weak on small objects): yes.** eS and rS are 1.2 and 7.8, against 24.4 for gS. A frozen ViT's
  stride-16 tokens deconvolved to strides 4/8 don't carry small-object detail, unless LoRA lets the ViT adapt.
- **H3 (ViT-S + CoMer ≈ ConvNeXt-T): CoMer is better** by +2.4 mAP, and on every size bin. Without the injector
  (CNN → ViT) it is only +1.0, so most of the gain needs the interaction. It costs about 4× the ConvNeXt-T training
  time.
- **LoRA on CoMer** is neutral overall (−0.2 mAP). It helps eS, rS and large vehicles, and costs some N and
  small-vehicle AP.

### Phase 2: assigners on CoMer (NWD-RKA, NWD-DSL-RKA, DCFL)

| | NWD-RKA | NWD-DSL-RKA | DCFL |
|---|---|---|---|
| head | stock RTMDet SepBN, static point priors | same | + dilated 3×3 conv + DCNv2 per tower; the classification DCN reuses the regression offsets |
| priors for assignment | static points as 4×-stride boxes | static points | points shifted by the mean DCN offset ("dynamic priors") |
| coarse metric | NWD (C = 16.6) | rotated IoU, + 3 NWD-ranked extra candidates per GT | GJSD (scale-free Gaussian JS divergence) |
| positives | fixed top-9 per GT, prediction-agnostic | DSL cost (IoU + class + centre), dynamic k | top-16 coarse → top-12 by IoU(pred, GT) + score → DGMM spatial constraint |
| soft target / box weight | rotated IoU of the prediction | rotated IoU (DSL) | rotated IoU of the prediction |
| mAP vs CoMer (config test settings) | −2.8 | ±0.0 | −1.4 |
| mAP vs CoMer (dense-safe test settings) | −2.0 | −0.1 | −0.3 |

- **NWD-RKA loses 2.8 mAP**, most of it at AP75 (−4.1), on small vehicles (−5.5) and on large vehicles (−6.5).
  A fixed, prediction-agnostic top-9 picks priors that are close in NWD but poorly placed for elongated boxes.
- **NWD-DSL-RKA ties the baseline** on test (38.4) and has the best val_mini of the RTMDet runs (39.6). DSL's cost
  repairs what RKA breaks, and the NWD extras add slightly more large-vehicle AP (+1.5).
- **DCFL: a test-setting artefact first, then a small loss on CoMer and a large gain on ConvNeXt-T.**
  - With the config test settings it drops 7.1 AP on small vehicles (63% of the test objects). That drop is the
    `nms_pre` cap (see below).
  - With dense-safe settings, CoMer + DCFL is 38.2, against 38.5 for CoMer. It has the best AP50 (78.2) and eS
    (13.8), and +1.3 on large vehicles, but the worst AP75 of the three (31.7 vs 33.3).
  - ConvNeXt-T + DCFL gains +2.1 over its own baseline (38.5 vs 36.4) and ties CoMer at a fraction of the cost.
- **DCFL needs the torchvision DCN.** With the mmcv `modulated_deform_conv2d` (mmcv 2.2.0, torch 2.14, Blackwell)
  the head never trained: val mAP was 0 after 2 epochs, with a flat box loss. Single forward and backward passes of
  the two backends agree, so the unit tests don't catch it. `dcfl/layers.py` now defaults to torchvision.

### RiO-DETRv2: a query-based detector on the same backbone

[RiO-DETRv2](https://github.com/RicePasteM/RiO-DETRv2)-M predicts up to 1,000 boxes per patch from queries placed
at the most confident locations. It is trained one-to-one, so it is meant to need no NMS.
Config: `configs/rio_detr/vits-dinov3-comer-fast_rio-detrv2-m-q1000-6e-soda.yaml`, with the same data, 6 epochs,
batch size and EMA as the runs above. The NMS rows apply rotated NMS at IoU 0.1 within each class, the RTMDet runs'
setting, to the saved test predictions of the same checkpoint (`tools/dynamic_detr/nms_report.py`). One seed.

> **Corrected on 2026-12-23.** The NMS rows of RiO-DETRv2 and Dynamic DETR first came from NMS across classes, by mistake:
> mmcv 2.1's `nms_rotated` ignores its `labels` argument, so a car could remove an overlapping truck. They read 37.9 and
> 39.8 mAP, and are 38.6 and 40.4 with NMS per class (`batched_nms`). The NMS-free rows were right.

- **NMS-free, it does not beat the dense detectors; with NMS it does, narrowly.** Without NMS it is 0.6 mAP behind RTMDet
  on the same backbone recipe (37.5 vs 38.1). With NMS it is 0.5 ahead (38.6), and level with the best RTMDet runs at
  dense-safe settings (38.5).
- **Boxes are tight, ranking is the weak point.** Its AP75 (33.9) and large-vehicle AP (34.5) are above every RTMDet
  run in the table, but its AP50 is 3.7 below the same-backbone RTMDet.
- **It is not really NMS-free after 6 epochs.** At its best-F1 threshold, 35% of its false positives are second boxes
  on an object it already found. NMS removes them: +1.1 mAP, AP50 +3.5, large vehicles +3.0, and 40% fewer false
  positives at 70% recall (3.00 → 1.81 per patch).
- **The small-vehicle lead is mostly a test-setting effect.** CoMer's 36.4 rises to 37.8 with dense-safe settings
  ([below](#re-test-with-dense-safe-test-settings)), level with RiO-DETRv2 + NMS (37.8). The large-vehicle lead is
  small without NMS (34.5, against 33.8 for CoMer + LoRA) and clear with it (37.5).
- **Training length:** val_mini mAP per epoch was 19.6 / 28.6 / 34.0 / 35.9 / 37.1 / 37.6. Its authors train for
  72–160 epochs, so it may gain more from a longer schedule than RTMDet does; not tested.

### Dynamic DETR decoder

The RiO-DETRv2 run with one change: its 3-layer deformable-attention decoder is replaced by Dynamic DETR's 6-stage
decoder, in which every query pools a rotated 7×7 region and filters it with its own weights. Starting boxes, matching,
losses, denoising, neck and schedule are RiO-DETRv2's. Dynamic DETR's own 6-layer encoder is left out, because it
raised the training step from 1.35 s to 2.44 s; that version was stopped in its first epoch, so its accuracy is
unknown.
Config: `configs/dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-noenc-q1000-rio-6e-soda.yaml`. One seed.

- **40.3 mAP**, +2.7 over RiO-DETRv2-M and +2.2 over RTMDet on the same backbone recipe. It is ahead of both
  in every size bin. Only [a RiO-DETRv2 of the same size](#rio-detrv2-at-dynamic-detrs-size-a-tie) matches it. The best
  RTMDet runs reach 38.5 with dense-safe settings.
- **The gain is in tight boxes.** AP75 is 37.4, against 33.9 for RiO-DETRv2 and 32.9 for RTMDet. AP50 (77.3) is level
  with RTMDet's (77.0). Large vehicles gain 3.1 AP over RiO-DETRv2.
- **It does not need NMS for AP, but NMS cuts false alarms.** 16.5% of its false positives at best F1 are duplicates,
  against 35% for RiO-DETRv2. NMS adds only 0.2 mAP (40.4), but 2.1 large-vehicle AP, and lowers the false positives at
  70% recall from 2.28 to 1.84 per patch. With NMS on both, the lead over RiO-DETRv2 is 1.8 mAP.
- **It still makes more false alarms than RTMDet on CoMer** (1.38–1.50 at 70% recall). See
  [False alarms](#false-alarms).
- **Cost:** 6.3 h for 6 epochs with validation on an RTX 3090, against 3.9 h for RiO-DETRv2. A test batch of 8 patches
  takes 0.71 s against 0.52 s.
- **Training length:** val_mini mAP per epoch was 23.1 / 31.2 / 36.9 / 39.3 / 40.6 / 40.8, ahead of RiO-DETRv2 in every
  epoch and nearly flat at the end.
- **The lead needs the size.** The decoder has 130 M parameters, against 4 M for RiO-DETRv2's and about 20 M for
  everything RTMDet trains. Cut to RTMDet's parameter count, the same design scores 37.0, below RTMDet
  ([below](#at-rtmdets-parameter-count-the-lead-is-gone)).

#### How many decoder stages are needed: 3 or 4

Every stage outputs its own boxes and scores, so one trained model can be read out after each stage. This is the
6-stage checkpoint above on the full test split, with no retraining. Row 0 is the starting boxes, before any decoder
stage. Speed is for a model built with that many stages, on an RTX 3090 with synthetic batches of 8 patches and 200
objects per patch; the forward pass leaves out data loading.

| Stages | mAP | AP50 | AP75 | small / large vehicle | FPPI at 70 / 80% recall | duplicates among FPs | decoder parameters | training step | forward pass |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32.3 | 73.9 | 20.7 | 29.2 / 23.5 | 3.38 / 11.17 | 9% | – | – | – |
| 1 | 36.4 | 73.3 | 30.9 | 34.0 / 30.0 | 4.11 / 10.56 | 23% | – | – | – |
| 2 | 39.4 | 76.5 | 36.0 | 36.9 / 35.5 | 2.61 / 7.09 | 18% | 44 M | 0.97 s | 220 ms |
| **3** | **40.0** | 76.9 | 37.2 | 37.7 / 36.2 | 2.33 / 6.22 | 18% | 65 M | 1.09 s | 235 ms |
| **4** | **40.3** | 77.3 | 37.6 | 38.0 / 37.5 | 2.31 / 6.30 | 17% | 87 M | 1.21 s | 253 ms |
| 5 | 40.4 | 77.4 | 37.7 | 38.2 / 37.8 | 2.24 / 6.37 | 17% | 109 M | 1.32 s | 265 ms |
| 6 | 40.3 | 77.3 | 37.5 | 38.0 / 37.6 | 2.27 / 6.72 | 17% | 130 M | 1.43 s | 280 ms |
| RiO-DETRv2 (3 layers) | 37.5 | 73.3 | 33.9 | 37.3 / 34.5 | 3.00 / 7.50 | 35% | 4 M | 0.90 s | 202 ms |

- **Stages 1 and 2 do most of the work**, mainly by tightening the boxes: AP75 goes from 20.7 to 36.0.
- **Stage 3 adds 0.6 mAP and stage 4 adds 0.3**, the latter mostly on large vehicles (+1.4). Stages 5 and 6 change mAP by
  0.1 or less.
- **Fewer stages save training time, less so at test time.** Against 6 stages, 4 stages cut the training step by 16% and
  the forward pass by 10%; 3 stages cut them by 24% and 16%.
- **Caveat:** stages 1–3 were trained together with the later ones, and learned from the last one through distillation.
  They also lack the angle-certainty score correction, which only the last stage has. A model trained with 3 or 4
  stages from the start may score differently; that run has not been done.

#### At RTMDet's parameter count the lead is gone

The run above trains 7.6 times as many parameters as RTMDet on the same backbone recipe. This run asks whether the design
still wins at equal size. Config:
`configs/dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-noenc-lean-q1000-rio-6e-soda.yaml`. One seed; matching, losses,
denoising, queries, data and schedule are unchanged.

| Parameters (M), without the frozen 21.6 M ViT | adapter | neck | head and decoder | trained in total | test mAP |
|---|---:|---:|---:|---:|---:|
| CoMer + RTMDet | 8.33 | 11.11 | 0.60 | 20.04 | 38.4 |
| Fast CoMer + RTMDet | 8.02 | 11.11 | 0.60 | 19.73 | 38.1 |
| Fast CoMer + RiO-DETRv2 | 6.25 | 12.88 | 5.05 | 24.17 | 37.5 |
| Fast CoMer + Dynamic DETR decoder | 6.25 | 12.88 | 131.14 | 150.26 | **40.3** |
| Fast CoMer + lean Dynamic DETR decoder | 6.25 | 11.11 | 2.21 | **19.56** | 37.0 |

In the 130 M decoder, 101 M are the layers that turn a query into its 256 × 256 filter, and 19 M are the layers that
flatten the filtered 7 × 7 region. The lean version cuts:

- **the filter:** the region is first reduced to 32 channels, so each query makes a 32 × 32 filter;
- **the width:** neck, head and decoder go from 256 to 128 channels, and the feed-forward layers from 2048 to 512;
- **the depth:** 3 stages instead of 6.

What came out:

- **It does not beat RTMDet.** 37.0 is 1.1 mAP behind RTMDet on the same backbone recipe and 1.4–1.5 behind the best RTMDet
  runs. It is also 0.5 behind RiO-DETRv2, which trains 24 M parameters.
- **The tight boxes go first.** AP75 falls from 37.4 to 31.8, below RTMDet's 32.9; AP50 falls from 77.3 to 74.4.
- **NMS does not change the answer.** It adds 0.4 mAP (37.4), still 0.7 behind RTMDet and 1.2 behind RiO-DETRv2 + NMS.
- **More false alarms:** 2.69 per patch at 70% recall, against 2.28 for the large model and 1.50 for RTMDet; 1.88 with NMS.
  25.5% of its false positives at best F1 are duplicates, against 16.5% for the large model.
- **It does not show which cut hurt**, because all of them were made at once. Depth is the least likely: stage 3 of the
  large model already scores 40.0 (table above), although those stages were trained together with the later ones. The next
  test would be 256 channels with 32-channel regions (6.4 M head and decoder).
- **It says nothing about a larger RTMDet.** A 150 M RTMDet has not been trained, so whether RTMDet would gain as much from
  the extra parameters is open.
- **Training length:** val_mini mAP per epoch was 19.6 / 28.0 / 33.3 / 35.8 / 36.7 / 37.1, still rising slowly at the end.
- **Cost:** 0.72 s per training step and 3.6 h for 6 epochs with validation, against 6.3 h for the large model. A test batch
  of 8 patches takes 0.48 s against 0.71 s.

#### RiO-DETRv2 at Dynamic DETR's size: a tie

The other direction: RiO-DETRv2 with a decoder as large as Dynamic DETR's. It has 6 layers instead of 3, 1024 channels
instead of 256, 16 attention heads instead of 8 and feed-forward layers of 4608 instead of 1024. Neck, matching, losses,
denoising, queries, data and schedule are unchanged. One seed.
Config: `configs/rio_detr/vits-dinov3-comer-fast_rio-detrv2-wide-l6-q1000-6e-soda.yaml`.

| | RiO-DETRv2-M | large RiO-DETRv2 | Dynamic DETR |
|---|---:|---:|---:|
| decoder parameters | 4.3 M | 130.7 M | 130.4 M |
| trained in total | 24.2 M | 155.1 M | 150.3 M |
| test mAP / AP75, NMS-free | 37.5 / 33.9 | **40.4** / 37.4 | 40.3 / 37.4 |
| test mAP / AP75, NMS 0.1 added | 38.6 / 34.0 | **40.5** / 37.0 | 40.4 / 37.3 |
| duplicates among false positives | 35% | 13.7% | 16.5% |
| FPPI at 70% recall, NMS-free / with NMS | 3.00 / 1.81 | 2.37 / 1.99 | 2.28 / 1.84 |
| val_mini mAP per epoch | 19.6 / 28.6 / 34.0 / 35.9 / 37.1 / 37.6 | 23.9 / 29.7 / 35.4 / 38.4 / 40.6 / 40.8 | 23.1 / 31.2 / 36.9 / 39.3 / 40.6 / 40.8 |
| training step / peak memory, batch 8, RTX PRO 6000 | – | 0.70 s / 45 GB | 0.70 s / 21 GB (checkpointed) |

- **At equal size the two decoders tie.** The 0.1 mAP between them is no more than the seed noise of the RTMDet
  runs. AP75 is the same, so there is no sign that rotated regions with per-query filters give tighter boxes than
  deformable attention of the same size. The size of the decoder is enough to explain Dynamic DETR's lead over
  RiO-DETRv2-M.
- **Size also removes most duplicates:** 13.7% of the false positives, against 35% for RiO-DETRv2-M. NMS adds only 0.1 mAP
  (+1.1 for RiO-DETRv2-M) and costs 0.4 AP75, but it adds 1.7 large-vehicle AP and still cuts false alarms.
- **It is the best run on large vehicles** (39.2, or 40.9 with NMS), 1.2–1.6 AP above Dynamic DETR.
- **It is weaker in the densest patches.** From 500 objects per patch it finds 77.5%, against 81–82% for RiO-DETRv2-M and
  Dynamic DETR ([table](#why-dcfl-misses-objects-crowded-patches)). The cause is not known.
- **This run alone does not show whether depth or width helped**, because both grew at once. The
  [next section](#six-layers-at-256-channels-depth-alone-adds-almost-nothing) separates them.
- **Cost:** 3.1 h for 6 epochs with validation on an RTX PRO 6000 (the RiO-DETRv2-M and Dynamic DETR runs were timed on an
  RTX 3090). Batch 8 does not fit a 48 GB card without checkpointing.
- **Prediction made before the run:** about 38.5 mAP (37.8–39.3), with a 1 in 5 chance of 40, because the rotated regions
  were expected to keep Dynamic DETR ahead at AP75. ❌ Wrong on both.

#### Six layers at 256 channels: depth alone adds almost nothing

RiO-DETRv2-M with 6 decoder layers instead of 3 and nothing else changed. It sits between RiO-DETRv2-M and the large
version, so it splits the large version's gain into depth and width. One seed.
Config: `configs/rio_detr/vits-dinov3-comer-fast_rio-detrv2-l6-q1000-6e-soda.yaml`.

| | RiO-DETRv2-M | 6-layer RiO-DETRv2 | large RiO-DETRv2 |
|---|---:|---:|---:|
| decoder layers / channels | 3 / 256 | 6 / 256 | 6 / 1024 |
| decoder parameters | 4.3 M | 8.3 M | 130.7 M |
| test mAP / AP75, NMS-free | 37.5 / 33.9 | 37.8 / 34.2 | **40.4 / 37.4** |
| test mAP / AP75, NMS 0.1 added | 38.6 / 34.0 | 38.5 / 34.2 | **40.5 / 37.0** |
| small-vehicle / large-vehicle AP, NMS-free | 37.3 / 34.5 | 36.3 / 35.7 | **37.9 / 39.2** |
| duplicates among false positives | 35% | 28% | 13.7% |
| FPPI at 70% recall, NMS-free / with NMS | 3.00 / 1.81 | 3.43 / 2.28 | 2.37 / 1.99 |
| val_mini mAP per epoch | 19.6 / 28.6 / 34.0 / 35.9 / 37.1 / 37.6 | 22.8 / 29.8 / 33.5 / 36.6 / 37.4 / 38.1 | 23.9 / 29.7 / 35.4 / 38.4 / 40.6 / 40.8 |

- **Three more layers add about 0.3 mAP, and nothing once NMS is on both** (38.5 against 38.6). With one seed each, that
  is too small to call a gain.
- **The large version's gain needs the wider decoder.** At 6 layers, going from 256 to 1024 channels (with more heads and
  larger feed-forward layers) adds 2.6 mAP and 3.2 AP75. Not tested: whether 3 wide layers would do as well, and which of
  channels, heads and feed-forward size matters.
- **More layers made false alarms worse:** 3.43 per patch at 70% recall against 3.00, and 2.28 against 1.81 with NMS. Fewer
  of them are duplicates. Small vehicles lose 1.0 AP and large vehicles gain 1.2.
- **The early lead did not last.** It was 3.2 mAP ahead of RiO-DETRv2-M on val_mini after epoch 1 and 0.5 after epoch 6.
- **Cost:** 0.63 s per training step, 34 GB peak and 3.0 h for 6 epochs with validation, on an RTX 6000 Ada at batch 8.
- **Prediction made before the run:** about 38.3 mAP (37.8–39.0), with a 1 in 10 chance of 40. ✅ In the range, but at its
  very bottom: the extra layers did less than expected.

### Why the NWD assigners don't beat DSL

> Follow-up on AI-TOD v2, the NWD paper's own benchmark: [`configs/aitod_nwd/README.md`](../aitod_nwd/README.md).
> It reproduces the paper's gain on Faster R-CNN (+6.7 mAP) and finds the same tie between NWD-DSL-RKA and DSL on
> RTMDet. It traces NWD-RKA's loss to the ignore band that `neg_thr` 0.3 leaves around each object (51 priors per
> object on SODA-A, against 8 with IoU). With `neg_thr` 1.01, NWD-RKA top-3 was the best RTMDet arm on AI-TOD
> (+0.5 mAP over DSL, one seed). The SODA-A NWD-RKA run below used 0.3.

Both NWD assigners rank priors the same way: by NWD between the GT and a 4×-stride box around each prior. They
differ in what the ranking decides:
- **NWD-RKA** makes the top 9 the positives.
- **NWD-DSL-RKA** only adds the top 3 to DSL's candidates, and DSL's cost then picks the positives.

Test numbers below use the dense-safe settings unless noted. Assignment numbers come from the assigner probe on
each run's own checkpoint (`tools/assigner_tuning/README.md`). *Measured* means from these runs. *Likely* is our
explanation, not tested directly.

**NWD-RKA is 2.0 mAP behind NWD-DSL-RKA because it picks positives without looking at the predictions.**

| | NWD-RKA | NWD-DSL-RKA |
|---|---|---|
| mAP / AP50 / AP75 | 36.5 / 76.0 / 29.8 | 38.5 / 77.9 / 32.9 |
| large-vehicle / small-vehicle AP | 24.9 / 36.6 | 32.5 / 37.4 |
| GTs < 8 px with no positive (probe) | 0.0% | 1.1% |
| mean IoU of the positives' predictions (probe) | 0.732 | 0.799 |
| FPPI at 70% recall (config test settings) | 2.88 | 1.41 |

- *Measured:* NWD-RKA gives every object positives, but worse ones. Their predictions fit at IoU 0.73, against 0.80.
  Most of the loss is at AP75 (−3.1) and on large vehicles (−7.6), whose precision drops to 37.5% (55–64% for the
  other CoMer runs).
- *Likely: k is the same for every size.* `topk: 9` gives a 6 px car the same 9 positives as a 60 px ship. At P2
  those 9 priors span about 12 × 12 px, so for tiny objects most positives lie off the object (mean offset 0.39 GT
  sizes in the probe). In the probe, a smaller `topk` gives cleaner positives (pos IoU 0.710 at 3, 0.631 at 13).
- *Likely: the ranking ignores shape and angle.* All prior boxes on a level are the same square. Within a level, NWD
  therefore ranks by centre distance alone, so the top 9 form a compact patch around the GT centre whatever the
  box's orientation. On an elongated box (large vehicle, median 51 × 11.5 px) the positives cover only the middle,
  and priors further along the box rank lower, so they are ignored or trained as background. DSL's candidates are
  the priors inside the rotated box, so they follow its shape. This fits the −7.6 large-vehicle AP; a per-class
  assignment map would confirm it.
- *Measured:* the fixed k also costs at test time. NWD-RKA gains +0.9 from the dense-safe settings, against +0.1
  for DSL. *Likely* cause: each object leaves more high-scoring priors, which fill the per-level `nms_pre` budget in
  car parks. With the cap raised it is still 2.0 behind, so the cap explains only part of the gap.
- *Measured:* NWD-DSL-RKA keeps NWD's benefit (no GT left without candidates) without this cost. DSL's cost
  (predicted IoU, class, centre) and its dynamic k drop the extra candidates unless their predictions fit. The
  positives' IoU is DSL's (0.799 vs 0.800).

**NWD-DSL-RKA only ties DSL because it changes the assignment of very few objects.**
- *Measured:* the extra candidates only matter for a GT that contains no prior centre, or loses all of them to
  neighbours. On the CoMer checkpoints, DSL leaves 0.8% of objects without a positive (6.0% of those under 8 px)
  and NWD-DSL-RKA 0.2% (1.1%). Over a whole ConvNeXt-T run, DSL left only 0.5% of the under-8 px objects
  unmatched in every epoch.
- *Likely:* at stride 4, a typical SODA-A box (mean √(wh) 16.6 px) contains about 17 P2 prior centres. Its 3
  NWD-nearest priors are among them, so for most objects the candidates, and therefore the positives, are
  unchanged. NWD-RKA was designed for anchor heads, where IoU with a fixed anchor collapses for tiny boxes. DSL
  scores the predicted box, so it doesn't have that problem.
- *Likely:* the rescued objects get weak targets. The extra candidates sit beside the box, so their predictions
  overlap it poorly, and the QFL soft target is that IoU. The dynamic k (⌊sum of the top-13 IoUs⌋) gives a tiny
  object about 1 positive either way.
- *Measured:* the class average dilutes the gain. Large-vehicle AP is +1.3 (+1.5 with the config test settings),
  only about +0.15 mAP over 9 classes. At the config settings helicopter moves −1.8, a rare class and *likely*
  noise.
- *Measured:* the assigner isn't the bottleneck. On CoMer, DSL, NWD-DSL-RKA and DCFL are within 0.3 mAP, and the
  probe scores DSL and NWD-DSL-RKA at 0.635 and 0.637. AP doubles from eS to rS to gS for every model, and 70–78% of
  false positives are background, which points to the features rather than to the labelling.
- *Measured:* it is one seed per assigner, with seed noise of about ±0.1 mAP. val_mini is +0.6 (39.6 vs 39.0),
  which hints at a small effect; detecting it needs 2–3 seeds per arm.
- *Likely:* it should matter more where many objects are thinner than the P2 stride, such as the 0.7 m GSD trucks
  (3.6–5 px wide). That is why it remains the first ablation in the recommendation (item 2).

### False alarms

FP = a detection not matched at IoU 0.5 (same greedy matching as `SODAMetric`). FPPI = false positives per 800×800
patch, over all 30,974 test patches, 16,310 of them without objects.

| run | max recall | recall at 1 FPPI | FPPI at 60% recall | FPPI at 70% recall | FPPI at 80% recall | P / R at max F1 | % bkg FPs |
|---|---|---|---|---|---|---|---|
| ConvNeXt-T | 83.1 | 57.1 | 1.24 | 2.76 | 12.0 | 80.6 / 70.3 | 72 |
| ConvNeXt-T + DCFL | 74.2 | 55.0 | 1.64 | 5.89 | – | 80.7 / 64.2 | 76 |
| CoMer | 86.2 | **66.2** | **0.59** | 1.40 | 4.54 | **84.8** / 74.7 | 76 |
| CoMer + LoRA | 86.5 | 66.1 | 0.62 | **1.38** | **4.05** | 84.4 / 75.6 | 76 |
| CoMer + NWD-DSL-RKA | 86.6 | 65.7 | 0.64 | 1.41 | 4.24 | 84.2 / 75.4 | 78 |
| CoMer + NWD-RKA | 78.8 | 60.5 | 0.95 | 2.88 | – | 83.1 / 68.2 | 70 |
| CoMer + DCFL | 75.3 | 58.8 | 1.13 | 4.06 | – | 83.3 / 65.9 | 78 |
| ViTDet + LoRA | 79.4 | 59.6 | 1.03 | 2.67 | – | 83.1 / 68.9 | 63 |
| Fast CoMer | – | – | – | 1.50 | – | – | – |
| Fast CoMer + RiO-DETRv2 (NMS-free) | 91.1 | 55.7 | 1.39 | 3.00 | 7.50 | 77.6 / 71.9 | 52 (+ 35 duplicates) |
| Fast CoMer + RiO-DETRv2, NMS 0.1 added | 88.1 | 61.6 | 0.90 | 1.81 | 4.34 | 80.7 / **76.6** | 83 |
| Fast CoMer + 6-layer RiO-DETRv2 (NMS-free) | **91.4** | 54.2 | 1.54 | 3.43 | 9.00 | 77.4 / 70.0 | 58 (+ 28 duplicates) |
| Fast CoMer + 6-layer RiO-DETRv2, NMS 0.1 added | 88.5 | 58.8 | 1.09 | 2.28 | 5.70 | 79.4 / 74.2 | 84 |
| Fast CoMer + large RiO-DETRv2 (NMS-free) | 91.2 | 59.8 | 1.02 | 2.37 | 6.77 | 81.4 / 71.6 | 69 (+ 14 duplicates) |
| Fast CoMer + large RiO-DETRv2, NMS 0.1 added | 88.4 | 61.8 | 0.87 | 1.99 | 5.52 | 81.6 / 73.7 | 82 |
| Fast CoMer + Dynamic DETR decoder (NMS-free) | 91.0 | 60.7 | 0.94 | 2.28 | 6.70 | 81.7 / 71.8 | 66 (+ 17 duplicates) |
| Fast CoMer + Dynamic DETR decoder, NMS 0.1 added | 88.6 | 62.9 | 0.79 | 1.84 | 5.08 | 82.5 / 73.8 | 81 |
| Fast CoMer + lean Dynamic DETR decoder (NMS-free) | 90.1 | 57.4 | 1.21 | 2.69 | 7.23 | 78.5 / 72.4 | 57 (+ 26 duplicates) |
| Fast CoMer + lean Dynamic DETR decoder, NMS 0.1 added | 87.3 | 61.3 | 0.91 | 1.88 | 4.80 | 81.3 / 75.3 | 79 |

Max recall counts detections with score ≥ 0.05 in every row. Only FPPI at 70% recall was recorded for the Fast
CoMer run.

- **CoMer, CoMer + LoRA and NWD-DSL-RKA are the cleanest.** At 70% recall they make about 1.4 false positives per
  patch, about half ConvNeXt-T's.
- **RiO-DETRv2 makes more false alarms than the DSL runs on CoMer at 60–70% recall:** 3.00 per patch at 70% recall
  without NMS and 1.81 with it, against 1.38–1.50. At 80% recall, with NMS, it catches up (4.34 against 4.05–4.54).
  On patches without objects it makes 0.59 (NMS-free) or 0.93 (with NMS) false positives at its best-F1 threshold.
- **The Dynamic DETR decoder has a far better mAP than RTMDet but not fewer false alarms.** Without NMS it makes
  2.28 per patch at 70% recall, fewer than RiO-DETRv2 (3.00) but about 50% more than the DSL runs on CoMer. NMS brings it to 1.84, level
  with RiO-DETRv2 + NMS (1.81), and at 80% recall it is worse than that run (5.08 against 4.34). Its mAP lead comes from
  tighter boxes, which this table, at IoU 0.5, does not reward. On patches without objects it makes 0.65 (NMS-free) or
  0.79 (with NMS) false positives at its best-F1 threshold.
- **The large RiO-DETRv2 is close to Dynamic DETR here too**, slightly behind: 2.37 false positives per patch at 70% recall
  without NMS and 1.99 with it, against 2.28 and 1.84. On patches without objects it makes 0.79 (NMS-free) or 0.97 (with
  NMS) at its best-F1 threshold.
- **The 6-layer RiO-DETRv2 makes the most false alarms of the query-based runs:** 3.43 per patch at 70% recall without NMS
  and 2.28 with it. On patches without objects it makes 0.78 (NMS-free) or 1.11 (with NMS) at its best-F1 threshold.
- **Most false alarms of the RTMDet runs are background:** 70–78% are detections with IoU < 0.1 to every
  object. Localisation errors (same class, IoU 0.1–0.5) are 11–16%, and class confusion 7–15% (worst for ConvNeXt-T
  and NWD-RKA). There are no duplicates, because NMS at IoU 0.1 removes them.
- **ViTDet's false alarms are mostly localisation errors** (63%, or 26% with LoRA). Its boxes are found but badly
  placed.
- **NWD-RKA:** large-vehicle precision drops to 37.5% (7,042 FP), against 55–64% for the other CoMer runs.
- **DCFL looks good at its own threshold and bad at equal recall.** It makes the fewest false positives per patch
  at max F1 (2.20), but only because it outputs fewer boxes. Its max recall is 75%, and at 70% recall it needs 4.1
  false positives per patch.
- **Caveat: this table uses the config test settings (`nms_pre` 2000).** That cap is what limits DCFL's (and
  partly NWD-RKA's) max recall; see below. The DCFL and NWD-RKA rows therefore overstate false alarms at high recall.
  The false-alarm report has not yet been re-run with the dense-safe settings.

### Why DCFL misses objects: crowded patches

Recall over all detections (score ≥ 0.05), by number of objects in the test patch:

| objects / patch | patches | CoMer | NWD-DSL-RKA | CoMer + DCFL | ConvNeXt-T + DCFL | RiO-DETRv2 | RiO-DETRv2 + NMS | 6-layer RiO-DETRv2 | 6-layer RiO-DETRv2 + NMS | large RiO-DETRv2 | large RiO-DETRv2 + NMS | Dynamic DETR | Dynamic DETR + NMS | lean Dynamic DETR | lean + NMS | DCFL detections / patch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1–49 | 12,422 | 89.2 | 89.6 | 89.5 | 90.3 | 94.1 | 91.3 | 94.6 | 91.4 | 95.1 | 92.1 | 93.9 | 91.5 | 92.7 | 90.0 | 51 |
| 50–199 | 1,670 | 87.4 | 87.6 | 86.3 | 86.4 | 93.9 | 90.0 | 93.9 | 90.5 | 94.4 | 91.4 | 93.6 | 90.7 | 91.8 | 88.4 | 207 |
| 200–499 | 455 | 85.9 | 86.3 | 71.8 | 71.6 | 92.0 | 88.6 | 92.1 | 89.1 | 92.4 | 89.9 | 92.2 | 89.7 | 90.4 | 87.3 | 304 |
| ≥ 500 | 117 | 80.9 | 81.8 | **44.6** | **37.6** | 81.5 | 80.5 | 81.2 | 80.2 | 77.5 | 76.7 | 81.2 | 80.0 | 83.4 | 82.2 | 460 (CoMer: 781) |

The Dynamic DETR decoder finds almost the same share as RiO-DETRv2 in every bucket, with slightly fewer boxes (229 and
797 per patch in the first two). Both share the limit of 1,000 queries, which caps them in the densest patches. The lean
version finds 1–2 points less, except in the densest patches, where it finds 2 points more. The large RiO-DETRv2 finds the
most below 500 objects per patch, and 4 points less than Dynamic DETR above that. The 6-layer
version stays within half a point of RiO-DETRv2 in every bucket, so the large version's loss there comes with its width, not its
depth.

RiO-DETRv2 (on Fast CoMer) finds more objects than RTMDet in all but the densest patches, but outputs far more boxes:
262 per patch in the 1–49 bucket and 826 in the 50–199 bucket. With NMS its recall is still up to
3 points above the DSL runs' below 500 objects, and about 1 point below NWD-DSL-RKA's in the densest patches. At ≥ 500
objects, without NMS, it always outputs all 1,000 boxes, for about 820 objects per patch.

Up to about 200 objects per patch, DCFL matches the baselines. In car parks it outputs about 460 boxes for about
820 objects. Since small vehicles are 63% of the objects, this one failure explains DCFL's small-vehicle AP and its
recall ceiling.

**Cause: the test-time `nms_pre: 2000` cap, not the model.** The RTMDet head keeps the top `nms_pre` (prior,
class) scores **per level** before NMS. In a dense patch nearly every car is on P2, so with 2,000 candidates at P2
the number of objects that survive is 2,000 divided by the high-scoring priors per object. DCFL spends more of the
budget per object than the DSL models do, so it runs out first:

| ConvNeXt-T, test split | mAP | small-vehicle | recall, 200–499 objects/patch | recall, ≥ 500 | detections/patch, ≥ 500 |
|---|---|---|---|---|---|
| DCFL, `nms_pre` 2,000 | 37.2 | 28.6 | 71.6 | 37.6 | 429 |
| DCFL, `nms_pre` 30,000 | **38.4** | **36.3** | **88.8** | **79.7** | 977 (108 patches at the 1,000 cap) |
| baseline, `nms_pre` 2,000 | 36.1 | 32.8 | – | – | – |
| baseline, `nms_pre` 30,000 | 36.3 | 34.0 | 87.5 | 75.2 | 981 |

How the other suspects were ruled out:
- **NMS IoU 0.1 → 0.3:** +0.1 mAP for DCFL, small-vehicle AP unchanged. The missing cars never reach NMS.
- **"Last GT wins" candidate conflicts in `C2FAssigner`:** with the trained models on train patches, only 6–8% of
  coarse candidates are shared below 500 objects per patch, and no object loses all of them. C2F and DSL leave the
  same share of objects without positives (19%) only in the ≥ 500 bucket.
- **Train/test density shift:** real (191 train patches with ≥ 200 objects, against 572 in test), but it affects
  every model equally.

Why DCFL needs more candidates per object (likely; not measured at test time): C2F keeps up to 12 positives per
object, ranked by IoU + score. That trains a wider plateau of high scores than DSL's dynamic k: on train patches
C2F gives about 10 positives per object, DSL about 8. With the cap raised, DCFL's recall in dense patches is the
best of the ConvNeXt-T runs.

**A training-side weakness that remains: C2F starves the tiniest objects.** These are per-object positives of the
trained ConvNeXt-T models on 30 train patches per density bucket (11,212 objects), from
`assign_stats.py` (kept outside the repo):

| object √(wh) | objects | C2F (DCFL model): 0 positives | DSL on the same DCFL predictions | DSL (baseline model): 0 positives |
|---|---|---|---|---|
| < 8 px | 1,543 | **26.9%** (mean 2.5 positives) | 5.1% | 7.2% (mean 1.7) |
| 8–12 px | 2,891 | 9.5% | 8.1% | 8.1% |
| ≥ 12 px | 6,778 | ≈ 0% | ≈ 0% | ≈ 0% |

- **The DGMM constraint is the main culprit.** It rejects every candidate of 3.7% of all objects.
- **Crowding adds some.** In the 200–499 objects/patch bucket, 6.0% of objects get no positives under C2F, against
  1.1% under DSL on the same predictions.
- **Ruled out:** below 500 objects per patch, the "last GT wins" conflict rule takes all candidates from 0.6% of
  objects or fewer.
- **Why it matters downstream:** trucks at 0.7 m GSD have √(wh) of about 7–8 px, exactly the bin C2F starves (see
  the recommendation).

<!-- DCFL-RETEST -->

### Re-test with dense-safe test settings

The same checkpoints re-tested with `nms_pre` 30000 and `max_per_img` 3000 (AP × 100, change from the config
test settings in brackets):

| run | mAP | AP50 | AP75 | eS | rS | gS | N | small-vehicle | large-vehicle |
|---|---|---|---|---|---|---|---|---|---|
| ConvNeXt-T | 36.4 (+0.3) | 74.5 | 30.7 | 12.1 | 28.4 | 44.8 | 38.9 | 34.9 | 26.1 |
| **ConvNeXt-T + DCFL** | **38.5 (+1.3)** | 77.2 | 33.0 | 13.3 | **30.6** | 47.2 | 41.4 | 37.4 | **32.5** |
| **CoMer** | **38.5 (+0.1)** | 77.6 | **33.3** | 13.7 | 29.8 | 47.7 | 41.6 | **37.8** | 31.2 |
| **CoMer + NWD-DSL-RKA** | **38.5 (+0.1)** | 77.9 | 32.9 | 13.5 | 29.9 | **47.9** | 40.5 | 37.4 | **32.5** |
| CoMer + DCFL | 38.2 (+1.2) | **78.2** | 31.7 | **13.8** | 30.3 | 47.2 | **41.9** | 37.2 | **32.5** |
| CoMer + NWD-RKA | 36.5 (+0.9) | 76.0 | 29.8 | 13.1 | 27.8 | 44.9 | 39.6 | 36.6 | 24.9 |

- **The cap hurt the fixed-k assigners.** DCFL (+1.2 to +1.3) and NWD-RKA (+0.9) lose the most to it. The DSL
  models barely notice it (+0.1 to +0.3). NWD-RKA's small-vehicle deficit was mostly the cap (30.9 → 36.6). Its
  AP75 and large-vehicle losses are real.
- **On CoMer, DSL, NWD-DSL-RKA and DCFL are within 0.3 mAP**, which is close to the noise level. DCFL trades AP75
  (−1.6) for AP50 (+0.6) and large vehicles (+1.3).
- **On ConvNeXt-T, DCFL is a real gain** (+2.1 mAP, +6.4 large vehicle, +2.5 small vehicle). It brings the CNN level
  with CoMer at about 4× lower training cost and about 2.3× faster inference.
- **DCFL vs NWD-RKA (the original question): DCFL wins** by +1.7 mAP on CoMer, with +1.9 AP75 and +7.6
  large-vehicle AP.

### Predictions made before the DCFL runs, graded

| prediction | config test settings | dense-safe test settings |
|---|---|---|
| CoMer + DCFL ≈ 38.5–39.5, about tied with NWD-DSL-RKA | ❌ 37.0 | ⚠️ 38.2, 0.3 below NWD-DSL-RKA |
| DCFL beats NWD-RKA by about 3 mAP | ⚠️ +1.4 | ⚠️ +1.7 |
| ConvNeXt-T + DCFL +0.5 to +1.0 over ConvNeXt-T | ✅ +1.2 | ❌ underestimated: +2.1 (+2.4 over seed 0 at the config settings) |
| NWD-RKA has the most false alarms at matched recall | ❌ DCFL has more at 70% recall | not re-measured |
| DCFL adds background false alarms (DCN context) | ✅ slightly (78% vs 76%) | not re-measured |

Not predicted: the `nms_pre` interaction, and C2F starving objects under 8 px.

## Recommendation: C-RADIOv4, a larger dataset, and production vehicles at 0.5–0.7 m GSD

### What the target objects look like
Vehicles 9–13 m long (trucks, buses, articulated lorries) are about 2.5 m wide:

| GSD | length | width | √(wh) | aspect | SODA-A bin |
|---|---|---|---|---|---|
| 0.5 m | 18–26 px | 5 px | 9.5–11.4 px | 3.6–5.2 | eS (< 12) |
| 0.7 m | 13–19 px | 3.6 px | 6.8–8.2 px | 3.6–5.2 | eS |

SODA-A's own `large-vehicle` class is not the right proxy. Its median is 51 × 11.5 px and only 16% are in eS. The
targets are closer to SODA-A's `small-vehicle` (median 19.5 × 8.5 px, 38% eS), only half as wide. So the
**small-vehicle and eS columns** are the ones that transfer. With dense-safe test settings, the CoMer runs
(DSL, NWD-DSL-RKA, DCFL) lead those columns within 0.6 AP of each other, and ConvNeXt-T + DCFL matches them.
ViTDet without LoRA fails. At 0.7 m GSD, though, the trucks fall in the < 8 px bin, where C2F leaves 27% of
objects without positives. A 40 ft shipping container (12.2 × 2.4 m) has the
footprint of a 12 m truck; SODA-A's `container` class, the second-largest source of false positives, is the
look-alike.

### Recommended setup
Each item says whether it follows from SODA-A measurements here (**measured**) or is extrapolated (**extrapolated**).

1. **Backbone: C-RADIOv4-H + ViT-CoMer with the P2 level**, i.e. `configs/cradio/cradiov4-h-comer_rtmdet-p2-3x-dota_ms.yaml`.
   - *Measured:* CoMer beats a simple pyramid on the same frozen ViT by +20.9 mAP (eS 13.4 vs 1.2). It beats a CNN
     of the same size with the same head by +2.1 to +2.4 mAP, with half the false positives at 70% recall. A CNN
     with the DCFL head catches up with it (item 8).
   - *Extrapolated:* the trucks are at most 5 px wide, so **only the stride-4 level gives them more than one prior
     across the width**. Do not use the stride 8/16/32 C-RADIO configs.
   - *Extrapolated:* a larger ViT should help most with "what" errors (class confusion, background, container vs
     truck). The 4-px localisation comes from the CoMer CNN branch at stride 4, which C-RADIO doesn't change.
2. **Assigner: stock DSL as the default, NWD-DSL-RKA as the first ablation, DCFL as the second. Not NWD-RKA.**
   - *Measured:* NWD-DSL-RKA ties the baseline (38.5; best val_mini, +1.3 large-vehicle AP).
   - *Measured:* NWD-RKA costs 3.5 AP75 even with dense-safe settings, and halves large-vehicle precision. Its
     fixed top-9 suits elongated boxes badly.
   - *Measured:* on CoMer, DCFL ties (−0.3 mAP) but has the worst AP75 (−1.6). On thin boxes, localisation is what
     IoU-based acceptance punishes.
   - *Measured:* C2F leaves 27% of objects under 8 px without positives, against 7% for DSL. That bin is the 0.7 m
     trucks. At 0.5 m (9.5–11 px) the gap is small (9.5% vs 8.1%).
   - *Extrapolated:* if DCFL is tried at 0.7 m, relax the DGMM constraint first (`gauss_thr` above 0.6, or
     `constraint: null`) and check per-size positives with the assignment-stats script before training.
   - *Measured:* with a ConvNeXt-T backbone, DCFL is a clear win (+2.1 mAP). See item 8.
   - **Config fix needed.** `cradiov4-h-comer_rtmdet-nwd-dsl-rka-3x-dota_ms.yaml` still uses NWD for the DSL cost
     and soft labels (`iou_calculator: RBboxNWD2D`, C = 12.8). The SODA-A run that worked uses `RBboxOverlaps2D`
     there, with NWD only picking the extra candidates (commit 955f2e7: NWD soft targets rewarded negative-size
     boxes). C-RADIO has `exp_on_reg: true`, so negative sizes can't happen there, but the NWD-soft-label variant
     is untested. Align it with the SODA-A config, and recompute C on the target data
     (`tools/analysis_tools/nwd_constant.py`; about 7–11 for these trucks).
3. **Resolution: test 1.5× and 2× upsampling** (0.5–0.7 m → 0.25–0.47 m) against native resolution.
   - *Measured:* AP roughly doubles from eS to rS (13.4 → 29.7) and again to gS (47.7) for every model.
   - *Extrapolated:* upsampling adds no information, so the gain will be smaller than the bin-to-bin jump. But at
     3.6 px width a 1 px box error costs about 25% IoU, and 2× brings the trucks into the rS/gS bins at 4× the
     compute. Of the levers here this is likely the largest; measure it on the target data first.
4. **Training data for false alarms.**
   - *Measured:* 70–78% of false positives are background, 0.37–0.49 false positives per empty patch. Training
     here uses non-empty patches only (`filter_empty_gt=True`).
   - For wide-area production, add empty and hard-negative patches: shipping containers, rail wagons, building
     roofs and road markings at the target GSD. Label containers as their own class if possible; class confusion is
     already 7–15% of the false positives at SODA-A sizes.
5. **Test-time settings.**
   - *Measured:* **raise `nms_pre` and `max_per_img`.** `nms_pre` is a per-level cap, and in dense tiles nearly
     every object sits on P2. On SODA-A, `nms_pre` 30000 / `max_per_img` 3000 is worth +0.1 to +0.3 mAP for DSL
     models and +0.9 to +1.3 for NWD-RKA and DCFL (dense-patch recall from 38% to 80%).
   - *Extrapolated:* size them from the densest expected tile, at about 10× the max objects per tile for
     `nms_pre`. Apply this to every C-RADIO config; they all still use 2000. Post-processing time grows with the
     candidate count, so check latency.
   - NMS IoU 0.1 vs 0.3 made no difference on SODA-A (+0.1 mAP). Re-check on side-by-side parked trucks, which are
     3.6 px wide with gaps of about 1 px.
6. **Operating point and metric.**
   - Pick the threshold from the FPPI–recall curve on held-out target data (`tools/soda_dinov3/false_alarms.py`),
     not from mAP.
   - One 800 × 800 tile is 0.16 km² at 0.5 m and 0.31 km² at 0.7 m. 1.4 FP per tile (CoMer at 70% recall) is about
     9 or 4.5 false alarms per km². That only holds if the background is like SODA-A's.
   - Also report recall at IoU 0.3 or with centre-distance matching. At 4–5 px width, IoU 0.5 penalises boxes that
     are operationally correct.
7. **Larger dataset and schedule.**
   - *Measured:* runs were still improving at 6 epochs. LoRA on CoMer was neutral overall (eS +0.4, large vehicle
     +2.1, small vehicle −0.6).
   - *Extrapolated:* with more data and the 3× schedule, start frozen + CoMer and treat LoRA (r = 8 on the last
     blocks) as an ablation. It matters most when the target imagery differs from the pre-training data (sensor,
     off-nadir).
8. **Cost.**
   - At 800², ViT-S + CoMer runs at 59 img/s at test, against 134 for ConvNeXt-T (RTX 3090). C-RADIOv4-H is far
     larger.
   - *Measured:* if throughput rules C-RADIO out, **ConvNeXt-T + DCFL is the fallback**. With dense-safe settings it
     ties ViT-S + CoMer (38.5 mAP; small vehicle 37.4 vs 37.8; eS 13.3 vs 13.7) at about 4× lower training cost and
     about 2.3× faster inference. ConvNeXt-T + DSL is 2.1 mAP lower.
   - Its false-alarm curve with dense-safe settings has not been measured yet. The < 8 px starvation caveat from
     item 2 applies. Distilling C-RADIO + CoMer into it is the next step.

### What to revisit
- The crowded-scene "failure" of DCFL was the `nms_pre` cap. With it raised, DCFL is +2.1 mAP on ConvNeXt-T and
  +6.4 on large vehicles. What remains is C2F starving objects under 8 px. Fix that (relax DGMM, or C2F candidates
  plus DSL positives) and re-test on the target data at 0.7 m GSD.
- Re-run the false-alarm report with dense-safe test settings
  (`run_experiments.sh dump` with `CFG_OPTIONS="model.test_cfg.nms_pre=30000 model.test_cfg.max_per_img=3000"`,
  after moving the existing `preds_test.pkl` aside). The current tables understate DCFL's and NWD-RKA's recall.
- Assigner hyperparameters: `tools/assigner_tuning/README.md` explains each one, probes all four assigners on
  these checkpoints and has the tools to tune them. The probe points at the DCFL *head* as the source of the
  ConvNeXt-T gain, so the next run is the DCFL head with NWD-DSL-RKA
  (`convnext-t-dinov3_rtmdet-p2-dcflhead-nwd-dsl-rka-6e-soda.yaml`).
- Seed noise is ±0.1 mAP here, but every result is a single 6-epoch run on one dataset. Confirm the top two
  choices (DSL vs NWD-DSL-RKA, native vs upsampled) on the target data before committing.

## Setup

### Questions
1. **H1:** a ViT-CoMer adapter gives better detection features than a ViTDet simple feature pyramid on the same
   frozen ViT.
2. **H2:** ViTDet is weak on small objects, because its stride-4/8 maps are only deconvolutions of the stride-16
   tokens.
3. **H3:** ViT-S + CoMer is on par with a CNN of similar size and the same pre-training (DINOv3 ConvNeXt-T, all four
   stages into the FPN).
4. **Phase 2:** once H1–H3 are settled, do the NWD-based label assigners (NWD-RKA, NWD-DSL-RKA) help the best ViT
   variant on tiny objects? The CNN is not run in this phase.

### Data
SODA-A, converted to split DOTA format by the tools in `tools/data/soda_a/` (see the README there):
- 800×800 patches with stride 650, the SODA-A protocol, and no resizing, so objects keep their native size;
- ignore regions painted out.

| split | role | patches |
|---|---|---|
| train | training, non-empty patches only | 20,720 |
| val_mini (every 8th val scene) | learning curves, every epoch (every 2 for ViTDet and ConvNeXt-T, which ran first) | 2,588 |
| test (fully annotated) | final numbers | 25,012 |

About 98% of the objects are under 32 px (√area). On the train patches √(wh) has a mean of 16.6 px, a median of
14.4 px and a 10th percentile of 8.0 px.

### Metric
`SODAMetric` (`mmrotate/evaluation/metrics/soda/`) reports:
- rotated AP@[.50:.95], AP50 and AP75;
- AP@[.50:.95] in SODA-A's size bins on √area: **eS** < 12, **rS** 12–20, **gS** 20–32, **N** 32–40 px.

Matching follows mmrotate's VOC-style rotated evaluator, with area-under-PR AP and no limit on detections per
image, applied per patch. The numbers are therefore comparable with each other but not bit-identical to the
official SODA-A COCO-style evaluation on merged full images.

### What is identical across runs
Everything except the feature extractor:
- **Backbone:** pre-trained weights frozen (`requires_grad=False`, eval mode).
- **Neck:** CSPNeXt-PAFPN taking **4 levels (P2–P5, strides 4/8/16/32)**, 128 channels, 1 CSP block per stage.
- **Head:** rotated RTMDet (`RotatedRTMDetSepBNHead`, 128 channels) with point priors at strides 4/8/16/32.
- **Loss and assigner:** QualityFocal loss + rotated IoU loss, with DynamicSoftLabelAssigner (topk 13). Phase 2
  changes only the assigner.
- **Optimiser:** AdamW, lr 4e-4, wd 0.05, batch 8, grad-clip 35. Warm-up over 500 iterations, then cosine to 2e-5.
  **6 epochs**, about 15.5k iterations.
- **Precision and weights:** bf16 autocast (`AmpOptimWrapper`, `dtype: bfloat16`). EMA (ExpMomentumEMA) weights are
  used for evaluation.
- **Augmentation:** random flips (horizontal, vertical, diagonal) only.
- **Seed:** 0. Seed 1 repeats of ViTDet and ConvNeXt-T measure run-to-run noise.

### Variants

| config | backbone (frozen) | trainable feature module |
|---|---|---|
| `vits-dinov3-vitdet_rtmdet-p2-6e-soda.yaml` | DINOv3 ViT-S/16 (21.6M) | ViTDet simple pyramid from the last block plus final norm: 2× deconv to stride 4, deconv to 8, identity at 16, max-pool to 32; 256 channels |
| `vits-dinov3-comer_rtmdet-p2-6e-soda.yaml` | DINOv3 ViT-S/16 (21.6M) | ViT-CoMer-S adapter: CNN spatial-prior branch plus CTI blocks after blocks 2/5/8/11, with 4 extra CTI; 384-channel outputs at strides 4/8/16/32 |
| `convnext-t-dinov3_rtmdet-p2-6e-soda.yaml` | DINOv3 ConvNeXt-T (27.8M) | none: all 4 stages (96/192/384/768 channels) go straight to the neck |
| `vits-dinov3-comer-lora_rtmdet-p2-6e-soda.yaml` | as CoMer, weights still frozen | as CoMer, plus LoRA (r = 8, α = 16) on every ViT block linear (`qkv`, `proj`, `fc1`, `fc2`, 0.59M params), so the ViT can adapt to the CNN → ViT injected features |
| `vits-dinov3-vitdet-lora_rtmdet-p2-6e-soda.yaml` | as ViTDet, weights still frozen | as ViTDet, plus the same LoRA: the control without injection (ViT blocks use gradient checkpointing) |
| `vits-dinov3-comer_rtmdet-p2-nwd-rka-6e-soda.yaml` | as CoMer | as CoMer, with the `RankingAssigner` (NWD top-9 ranking, rotated-IoU soft targets, C = 16.6) |
| `vits-dinov3-comer_rtmdet-p2-nwd-dsl-rka-6e-soda.yaml` | as CoMer | as CoMer, with the `RankingDynamicSoftLabelAssigner` (rotated-IoU DSL plus 3 NWD-ranked extra candidates per GT, C = 16.6) |
| `vits-dinov3-comer_rtmdet-p2-dcfl-6e-soda.yaml` | as CoMer | as CoMer, with DCFL: `RotatedRTMDetSepBNDCFLHead` (dilated conv + DCNv2 tower, DCN-shifted priors) and `C2FAssigner` (GJSD top-16, quality top-12, DGMM constraint; see `configs/dcfl/`) |
| `convnext-t-dinov3_rtmdet-p2-dcfl-6e-soda.yaml` | as ConvNeXt-T | as ConvNeXt-T, with the same DCFL head and assigner as the CoMer DCFL run: DCFL on the CNN reference |
| `../rio_detr/vits-dinov3-comer-fast_rio-detrv2-m-q1000-6e-soda.yaml` | DINOv3 ViT-S/16 (21.6M) | Fast CoMer (`tov-exactvit`), CSPNeXt-PAFPN at 256 channels, and the RiO-DETRv2-M head (`RotatedRiODETRHead`, 3 decoder layers, 1,000 queries) instead of RTMDet |
| `../rio_detr/vits-dinov3-comer-fast_rio-detrv2-l6-q1000-6e-soda.yaml` | DINOv3 ViT-S/16 (21.6M) | as the RiO-DETRv2 run, with 6 decoder layers instead of 3 |
| `../rio_detr/vits-dinov3-comer-fast_rio-detrv2-wide-l6-q1000-6e-soda.yaml` | DINOv3 ViT-S/16 (21.6M) | as the RiO-DETRv2 run, with a decoder of Dynamic DETR's size: 6 layers, 1024 channels, 16 heads, feed-forward 4608 |
| `../dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-noenc-q1000-rio-6e-soda.yaml` | DINOv3 ViT-S/16 (21.6M) | as the RiO-DETRv2 run, with Dynamic DETR's decoder (`RiODynamicDecoder`: 6 stages, rotated RoI pooling, one filter per query) |
| `../dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-noenc-lean-q1000-rio-6e-soda.yaml` | DINOv3 ViT-S/16 (21.6M) | as the Dynamic DETR run, cut to RTMDet's parameter count: 128 channels, and `LeanRiODynamicDecoder` with 3 stages and 32 × 32 filters |

C is the mean √(wh) of the SODA-A train boxes, from `tools/analysis_tools/nwd_constant.py`.

The backbones are implemented in `mmrotate/models/backbones/timm_dinov3/`:
- `TimmViTSimplePyramid`, `TimmViTCoMer` and `TimmFeatureBackbone` load timm weights from the local HF snapshot
  folders.
- `TimmViTCoMer` reuses the ViT-CoMer adapter of `CRADIOv4CoMer` unchanged. Only the plain ViT is swapped, for a timm
  DINOv3 Eva with RoPE.
- LoRA (`lora_cfg` on every ViT backbone, see `cradiov4/lora.py`) wraps the block linears without touching the
  pretrained weights: they keep their parameters and state-dict keys and stay frozen, and only `lora_A` / `lora_B` train.
  `lora_B` starts at zero, so training starts from exactly the frozen model. Set the rank, scaling, dropout, target layers
  and blocks in the config, e.g. `lora_cfg: {r: 16, alpha: 32, dropout: 0.05, target_modules: [qkv], block_indices: [8, 9, 10, 11]}`.

### LingBot-Vision variants

The same CoMer adapter on frozen [LingBot-Vision](https://github.com/robbyant/lingbot-vision) ViTs. LingBot-Vision
models are self-supervised (masked boundary modelling) ViTs, distilled from a ViT-g teacher. They use the DINOv3
layout: cls plus 4 storage tokens, LayerScale, and axial RoPE. No results yet.

| config | backbone (frozen) | trainable feature module |
|---|---|---|
| `vits-lingbot-comer_rtmdet-p2-6e-soda.yaml` | LingBot-Vision ViT-S/16 (21.6M) | ViT-CoMer-S adapter as in the DINOv3 CoMer run (8.3M) |
| `vits-lingbot-comer-lora_rtmdet-p2-6e-soda.yaml` | as above, weights still frozen | as above, plus LoRA (r = 8, α = 16, `qkv`/`proj`/`fc1`/`fc2`, 0.59M) |
| `vitl-lingbot-comer_rtmdet-p2-6e-soda.yaml` | LingBot-Vision ViT-L/16 (303.2M) | ViT-CoMer-L adapter: CTI after blocks 5/11/17/23, 16 deformable heads, `deform_ratio` 0.5, 1024-channel outputs (38.5M) |
| `vitl-lingbot-comer-lora_rtmdet-p2-6e-soda.yaml` | as above, weights still frozen | as above, plus the same LoRA (3.15M) |

`LingBotViTCoMer` (`mmrotate/models/backbones/lingbot_vision/`) is a dependency-free re-implementation of the LingBot
ViT that does not import `lingbot_vision`. Its `checkpoint` is the HF snapshot folder
(`/mnt/zfs/models/robbyant/lingbot-vision-vit-{small,large}`, which holds `model.pt`), and the weights are loaded with
strict key matching in `init_weights`.
- On load, the checkpoint's `qkv.bias_mask` (no key bias) is folded into `qkv.bias`, and the MIM-only `mask_token` is
  dropped. Every ViT linear is therefore a plain `nn.Linear`, which LoRA can wrap.
- The outputs match the reference implementation exactly, in fp32 and bf16.
- The pretraining-time RoPE coordinate augmentation is off by default.

## Reproduce

```bash
# data (once): see tools/data/soda_a/README.md
tools/soda_dinov3/run_experiments.sh bench    # params / speed / memory -> work_dirs/soda_dinov3/bench.json
tools/soda_dinov3/run_experiments.sh phase1   # ViTDet, ConvNeXt-T, CoMer (seed 0)
tools/soda_dinov3/run_experiments.sh seeds    # seed-1 repeats
tools/soda_dinov3/run_experiments.sh phase2   # NWD-RKA, NWD-DSL-RKA on CoMer
tools/soda_dinov3/run_experiments.sh dcfl     # CoMer / ConvNeXt-T with DCFL
tools/soda_dinov3/run_experiments.sh collect  # -> work_dirs/soda_dinov3/results.md
# false alarms: test-split predictions (new runs dump them in their test step), then the FP report
tools/soda_dinov3/run_experiments.sh dump <config> [seed]   # -> <run>/preds_test.pkl
tools/soda_dinov3/run_experiments.sh falsealarms            # -> false_alarms.md / .json, fppi_recall.png
# accuracy and false alarms after each decoder stage of a trained Dynamic DETR (run inside the image)
python tools/dynamic_detr/eval_stages.py <config> <checkpoint> --split test --out stages.json
```

Each step runs in `mmrotate-dev:2026.10.24` and skips runs that already have test metrics. Tests:

```bash
pytest tests/test_models/test_backbones/test_timm_dinov3.py \
       tests/test_models/test_backbones/test_lingbot_vision.py \
       tests/test_evaluation/test_metrics/test_soda_metric.py \
       tests/test_datasets/test_soda2dota.py \
       tests/test_models/test_detectors/test_soda_dinov3_configs.py
```
