# Does NWD beat RTMDet's DSL assigner? A test on AI-TOD v2

On SODA-A, NWD-RKA was 2.0 mAP behind RTMDet's dynamic soft-label assigner (DSL), and NWD-DSL-RKA tied it
(`configs/soda_dinov3/README.md`). The NWD-RKA paper ([Xu et al., ISPRS J. 2022](https://doi.org/10.1016/j.isprsjprs.2022.06.002))
reports large gains on tiny objects. This study asks why NWD doesn't help here:

- Is our NWD code wrong?
- Are SODA-A's objects too large (or the dataset too small) for NWD to matter?
- Or does NWD just not help a detector that already assigns with DSL?

It runs on the paper's own benchmark, AI-TOD v2, which is the setting most favourable to NWD. It reproduces the paper's
Faster R-CNN result to validate the code, and compares seven NWD and IoU assigners with DSL on one RTMDet.

## Answer

- **The NWD code is right and the paper's effect is real, for anchor-based detectors.** On rotated Faster R-CNN,
  NWD-RKA in the RPN gives **+6.7 mAP** (12.0 → 18.7) and lifts AP for objects under 8 px from **0.0 to 5.4**. The
  paper reports +8.6 and 0.0 → 7.7.
- **NWD-RKA as configured in the paper loses to DSL on RTMDet because of `neg_thr`, not because of NWD.** The
  paper's `neg_thr` of 0.3 is applied to NWD. NWD decays slowly with distance, so about 28 point priors per AI-TOD
  object score above 0.3, against about 6 with IoU. Only the top-k become positives; the rest are *ignored* and never
  trained as background.
  - With that band, NWD-RKA top-3 is 1.2 mAP below DSL, and even 0.9 below the same ranking done with IoU.
  - With the band removed (`neg_thr` 1.01, so every non-positive prior is a negative, as in DSL), the same assigner
    gains **+1.7 mAP** (16.9 → 18.6). That makes it the best RTMDet arm: +0.5 test mAP and +0.9 val mAP over DSL's
    two-seed mean.
  - The gain sits where NWD should help: AP_vt +1.0 and AP_t +0.5, with AP_s −0.2 and AP_m −0.5.
  - It is a single seed. The test gain is about twice DSL's seed half-range (±0.2), so it is promising but not yet
    settled.
- **NWD added to DSL does nothing measurable.** NWD-DSL-RKA is +0.2 over DSL's seed mean, inside the noise, with no
  gain under 8 px. NWD-cost DSL is ±0.0 on test and −0.9 on val. DSL picks positives among the stride-4 points inside
  each box, scored by the IoU of the *predicted* box, and leaves only 0.9% of objects without a positive (against
  90.6% for Faster R-CNN's MaxIoU), so there is almost nothing for NWD to add.
- **SODA-A was not the problem.** The paper-style arms behave the same on both datasets. AI-TOD has smaller objects
  (mean √(wh) 12.7 px against 16.6 px) and more of them under 8 px (17% against 11%), yet NWD-DSL-RKA gains no more
  there. On SODA-A the ignore band is even wider (51 priors per object), which likely explains most of NWD-RKA's −2.0
  there. The no-band variant has not been run on SODA-A yet.
  For how to use NWD, see [`configs/nwd_rka/README.md`](../nwd_rka/README.md#when-nwd-helps-and-how-to-use-it).

## Results

Test split (14,018 images, 376k objects), AP × 100. The size bins are AI-TOD's: vt < 8 px, t 8–16, s 16–32,
m 32–64 (√(wh)). One seed unless noted. The A1 and A2 seed means are given as mean ± half-range over seeds 0 and 1.

| arm | detector | assigner | mAP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m |
|---|---|---|---|---|---|---|---|---|---|
| F1 | Faster R-CNN R50 | MaxIoU (paper baseline) | 12.0 | 29.0 | 7.9 | 0.0 | 8.6 | 22.7 | 33.8 |
| F2 | Faster R-CNN R50 | NWD-RKA in the RPN, top-2 | 18.7 | 47.5 | 10.7 | 5.4 | 18.1 | 23.7 | 32.3 |
| A1 | RTMDet-P2 | DSL (RTMDet default), 2 seeds | 18.1 ± 0.2 | 43.9 ± 0.4 | 11.7 ± 0.3 | 5.5 ± 0.1 | 17.3 ± 0.3 | 22.7 ± 0.2 | 33.4 ± 0.0 |
| A2 | RTMDet-P2 | NWD-DSL-RKA, 2 seeds | 18.3 ± 0.0 | 44.7 ± 0.0 | 11.5 ± 0.0 | 5.4 ± 0.0 | 17.3 ± 0.1 | 22.9 ± 0.0 | 33.0 ± 0.9 |
| A6 | RTMDet-P2 | NWD-cost DSL | 18.1 | 44.4 | 11.4 | 5.6 | 17.5 | 22.7 | 31.3 |
| A5 | RTMDet-P2 | IoU-RKA, top-3 | 17.8 | 44.2 | 11.0 | 6.5 | 17.5 | 21.3 | 31.0 |
| A3 | RTMDet-P2 | NWD-RKA, top-9 | 17.7 | 43.3 | 11.2 | 5.4 | 17.1 | 21.8 | 32.1 |
| A4 | RTMDet-P2 | NWD-RKA, top-3 | 16.9 | 42.2 | 10.2 | 5.5 | 16.2 | 20.7 | 30.6 |
| A7 | RTMDet-P2 | NWD-RKA, top-3, no ignore band | **18.6** | **45.7** | 11.3 | **6.5** | **17.8** | 22.5 | 32.9 |

Val mAP at the last epoch, from the same runs:

| F1 | F2 | A1 (s0 / s1) | A2 (s0 / s1) | A6 | A5 | A3 | A4 | A7 |
|---|---|---|---|---|---|---|---|---|
| 13.4 | 20.9 | 19.9 / 20.4 | 20.2 / 20.0 | 19.2 | 19.9 | 19.0 | 18.7 | **21.0** |

Per class (test, seed 0):

| arm | airplane | bridge | storage-tank | ship | swimming-pool | vehicle | person | wind-mill |
|---|---|---|---|---|---|---|---|---|
| F1 MaxIoU | 23.2 | 7.3 | 20.0 | 17.9 | 10.1 | 13.9 | 3.4 | 0.0 |
| F2 NWD-RKA | 22.6 | 14.5 | 34.9 | 30.6 | 9.9 | 25.1 | 7.7 | 4.0 |
| A1 DSL | 19.4 | 11.4 | 34.7 | 30.0 | 11.9 | 25.8 | 8.8 | 1.0 |
| A2 NWD-DSL-RKA | 19.8 | 13.4 | 34.8 | 30.1 | 13.1 | 25.9 | 8.7 | 1.0 |
| A4 NWD-RKA k3 | 16.0 | 11.9 | 35.2 | 28.7 | 10.3 | 24.4 | 7.9 | 0.6 |
| A5 IoU-RKA k3 | 16.6 | 11.8 | 35.5 | 30.5 | 12.0 | 26.1 | 8.8 | 1.3 |
| A7 NWD-RKA k3, no band | 19.4 | 14.4 | 35.9 | 30.9 | 12.8 | 25.8 | 9.0 | 0.9 |

The full tables (all seeds, all classes, val curves) are written by `run_experiments.sh collect` to
`work_dirs/aitod_nwd/results.md`.

## Findings

### 1. The paper reproduces: NWD-RKA rescues an anchor RPN that starves tiny objects

F1's AP_vt is exactly 0.0, as in the paper. The geometry shows why. Faster R-CNN's smallest RPN anchor is 32 px
(scale 8 × stride 4), and an object under 16 px never reaches the `min_pos_iou` of 0.3 with any anchor, so MaxIoU
gives it no positive at all. NWD-RKA gives every object its top-2 anchors by NWD whatever their IoU. F2 gains
+9.5 AP_t and +5.4 AP_vt, against +1.0 AP_s and −1.5 AP_m. Bridge, storage-tank, ship, vehicle and person, the
classes dominated by tiny objects, gain 7–15 AP each.

So the NWD code (`RBboxNWD2D`, `RankingAssigner`) works, and its effect is the one the paper describes: it repairs a
starving static assigner. Our gain (+6.7) is a little below the paper's (+8.6). Likely reasons: we evaluate rotated
AP on axis-aligned boxes, train on `train` only (the paper uses `trainval`), and use mixed precision.

### 2. DSL leaves almost nothing for NWD to fix

From `tools/aitod_nwd/assign_geometry.py` on 1,000 random training images (no model involved):

| √(wh) px | AI-TOD share | no RPN anchor at IoU ≥ 0.3 (MaxIoU starves it) | no P2–P5 prior centre inside (no DSL candidate) | DSL candidates (prior centres inside) |
|---|---|---|---|---|
| < 8 | 17.2% | 100.0% | 10.2% | 2.7 |
| 8–12 | 39.9% | 100.0% | 0.2% | 6.7 |
| 12–16 | 30.0% | 100.0% | 0.0% | 13.2 |
| 16–32 | 11.1% | 32.1% | 0.0% | 31.9 |
| ≥ 32 | 1.8% | 0.0% | 0.0% | 142.7 |
| all | | **90.6%** | **1.8%** | 13.3 |

On SODA-A the same columns read 52.8% and 0.1%.

After training, the assigner probe (`tools/assigner_tuning/assigner_probe.py`, 120 training images, A1's checkpoint)
measures how many objects each assigner actually leaves without a positive, and how well the positives' predicted
boxes fit their objects:

| assigner | objects with no positive | ... under 8 px | positives per object | IoU of the positives' predictions | ignored priors (probe) |
|---|---|---|---|---|---|
| DSL | 0.9% | 4.7% | 5.2 | 0.724 | 0.0% |
| NWD-DSL-RKA | 0.2% | 1.0% | 5.3 | 0.723 | 0.0% |
| NWD-cost DSL | 0.7% | 3.0% | 7.1 | 0.675 | 0.0% |
| NWD-RKA top-3 | 0.1% | 0.3% | 2.8 | 0.651 | 9.0% |
| NWD-RKA top-9 | 0.3% | 1.4% | 6.8 | 0.615 | 6.6% |
| IoU-RKA top-3 | 1.6% | 7.1% | 2.7 | 0.612 | 1.9% |

- NWD-DSL-RKA changes the assignment of under 1% of objects. Its +0.2 mAP is within seed noise, and the gain is not
  in AP_vt, the only bin where its extra candidates matter. Seed 1 gives 18.3 for both A1 and A2.
- NWD-cost DSL (NWD in DSL's cost and dynamic k) takes more positives that fit worse (IoU 0.675 against 0.724),
  because NWD scores the prior *position*, not the prediction. It ties DSL on test and is 0.9 below on val.
- As a static ranking metric, NWD *is* better than IoU, as the paper's Table 7 says: fewer starved objects (0.3%
  against 7.1% under 8 px) and better-fitting positives (0.651 against 0.612). But that comparison is between two
  static assigners. DSL beats both, because it ranks by the prediction.

### 3. Why NWD-RKA trains worse than IoU-RKA: the ignore band

The probe favours NWD-RKA top-3 over IoU-RKA top-3 on every assignment measure, yet A4 is 0.9 mAP *below* A5. The
difference is in the priors that are neither positive nor negative. `RankingAssigner` (like the paper's) makes every
prior whose best metric is below `neg_thr = 0.3` a negative and ignores the rest except the top-k. NWD is
`exp(-W2 / C)` and decays slowly, so far more priors stay above 0.3 than with IoU:

| non-negative point priors per object at `neg_thr` 0.3 | IoU | NWD |
|---|---|---|
| AI-TOD (C = 12.7) | 6.3 | 28.5 |
| SODA-A (C = 16.6) | 7.6 | 50.8 |

With top-3, about 25 priors around each AI-TOD object (about 42 with top-9 on SODA-A) get no classification loss,
so the classifier never learns that the ring around an object is background. This costs most on larger objects (A4
vs A5: AP_s −0.6, AP_m −0.4, airplane −0.6) and at AP75. Top-9 turns part of the ring into positives and recovers
+0.9 (A3). A7 keeps top-3 and makes every non-positive prior a negative, as DSL does:

| top-3 ranking | non-negative priors per object | mAP | AP75 | AP_vt | AP_t | AP_s | AP_m | val mAP |
|---|---|---|---|---|---|---|---|---|
| A5 IoU, `neg_thr` 0.3 | 6.3 | 17.8 | 11.0 | 6.5 | 17.5 | 21.3 | 31.0 | 19.9 |
| A4 NWD, `neg_thr` 0.3 | 28.5 | 16.9 | 10.2 | 5.5 | 16.2 | 20.7 | 30.6 | 18.7 |
| A7 NWD, `neg_thr` 1.01 | 3 (positives only) | 18.6 | 11.3 | 6.5 | 17.8 | 22.5 | 32.9 | 21.0 |

Removing the band recovers +1.7 mAP and lifts every size bin, most of all s and m (+1.8, +2.3), the bins the band
hurt most. Once both have (almost) no band, NWD beats IoU as the ranking metric (A7 against A5: +0.8 mAP, +1.2 AP_s,
+1.9 AP_m, equal AP_vt), as in the paper's Table 7. A7 is also above DSL (18.6 against 18.1 ± 0.2 on test, 21.0
against 20.2 on val). Its gain over DSL is in the bins under 16 px (AP_vt +1.0, AP_t +0.5), while DSL's dynamic k
keeps a small edge on larger objects (AP_m +0.5 for DSL). That is the pattern expected if NWD's top-k helps the
objects DSL gives only 1–2 positives. A second seed is needed to confirm the +0.5.

The paper's anchors don't suffer from this. A 32 px or larger anchor centred on a 10 px object already scores only
about 0.3 NWD, so few anchors fall in the band.

### 4. A fixed k trades size bins against each other

IoU-RKA top-3 is the best of all arms under 16 px (AP_vt 6.5, +1.0 over DSL) and among the worst above 16 px (AP_m
−2.4). A fixed number of positives per object helps the tiniest objects, which DSL gives about 1.6 positives, and
starves the larger ones, which DSL gives 8–9. DSL's dynamic k (⌊sum of the top-13 IoUs⌋) balances this better, and
NWD doesn't change it.

## SODA-A or AI-TOD?

AI-TOD is the right benchmark for this question. It is the paper's own, its objects are smaller (mean √(wh) 12.7 px
against 16.6 px, median 11.8), and 12.2% of its training objects are under 8 px. If NWD helped DSL anywhere, it
would be here. A 12-epoch run takes about 70 minutes on one GPU (11,204 non-empty training tiles, 301k objects).

SODA-A was not "too small" either: it has 20.7k training patches and gives the same answer. Use AI-TOD for questions
about objects under 10 px. Use SODA-A for anything about the target domain (rotated vehicles, dense car parks).

## Setup

| | RTMDet arms (A1–A7) | Faster R-CNN arms (F1, F2) |
|---|---|---|
| backbone | DINOv3 ConvNeXt-T, frozen (`convnext_tiny.dinov3_lvd1689m`) | ResNet-50 (torchvision ImageNet), stage 1 frozen |
| neck / head | CSPNeXt-PAFPN, rotated RTMDet SepBN head at P2–P5 (strides 4–32) | FPN, RPN with horizontal anchors (scale 8, strides 4–64), rotated RoI head |
| what differs | only `model.train_cfg.assigner` | only the RPN assigner (the RCNN stage keeps MaxIoU, as in the paper) |
| schedule | 12 epochs, AdamW 4e-4, cosine, batch 8, bf16, EMA | 12 epochs, SGD 0.01, steps 8 and 11, batch 2, fp16 |
| test | `nms_pre` 30000, rotated NMS 0.1, 1500 per image | 3000 proposals, rotated NMS 0.5, 1500 per image |

- **Data:** AI-TOD v2 in its YOLO release, at `/mnt/4TB/Datasets/ai-tod-v2/{images,labels}/{train,val,test}`. It is
  loaded by `AITODv2Dataset` (`mmrotate/datasets/aitod/`) as axis-aligned boxes. Train on `train` (11,214 tiles,
  11,204 with objects), validate on `val` (2,804), test on `test` (14,018). All tiles are 800 × 800 and none are
  resized. Flips are the only augmentation.
- **Metric:** `SODAMetric`, rotated AP@[.5:.95], with AI-TOD's size bins. AP on axis-aligned boxes evaluated as
  rotated boxes is close to, but not identical with, the paper's COCO-style AI-TOD toolkit.
- **NWD constant:** C = 12.7, the mean √(wh) of the training objects (also the paper's value) and the same in every arm.
- **Arms:**

| arm | config | what it tests |
|---|---|---|
| A1 | `convnext-t-dinov3_rtmdet-p2-12e-aitod.yaml` | DSL baseline (`ChunkedDynamicSoftLabelAssigner`, same assignment as RTMDet's) |
| A2 | `...-nwd-dsl-rka-12e-aitod.yaml` | DSL plus each object's 3 NWD-nearest priors as extra candidates (`RankingDynamicSoftLabelAssigner`) |
| A3 | `...-nwd-rka-k9-12e-aitod.yaml` | NWD-RKA, top-9 (the SODA-A setting), point priors as 4 × stride boxes |
| A4 | `...-nwd-rka-k3-12e-aitod.yaml` | NWD-RKA, top-3 (the paper's RetinaNet k) |
| A5 | `...-iou-rka-k3-12e-aitod.yaml` | A4 ranked by rotated IoU instead of NWD: the metric-only control (paper Table 7) |
| A6 | `...-nwd-cost-dsl-12e-aitod.yaml` | NWD instead of IoU in DSL's cost and dynamic k, with the IoU of the prediction as soft target (`NWDCostDynamicSoftLabelAssigner`) |
| A7 | `...-nwd-rka-k3-noign-12e-aitod.yaml` | A4 with `neg_thr` 1.01: no ignore band, every non-positive prior is a negative |
| F1 | `rotated-faster-rcnn-le90_r50_fpn_1x_aitod.yaml` | the paper's baseline |
| F2 | `rotated-faster-rcnn-le90_r50_fpn_nwd-rka-1x_aitod.yaml` | the paper's NWD-RKA (RPN top-2, `neg_thr` 0.3) |

The RKA arms on RTMDet (A3, A4, A5, A7) also use the IoU of the predicted box as the soft classification target
and box weight. An NWD target lets degenerate boxes through (see `configs/soda_dinov3/README.md`).

**Caveats.**
- RTMDet and Faster R-CNN differ in backbone, optimiser and NMS threshold, so compare arms only within each family:
  F2 (18.7) against A1 (18.1) is not a like-for-like comparison.
- Most arms have one seed. DSL's two seeds differ by 0.45 mAP, so differences under about 0.5 mAP are not
  meaningful. That includes A7's +0.5 over DSL; its +1.7 over A4 is well clear of the noise.
- NWD-NMS was not tested. The paper's Faster R-CNN config doesn't use it either.

## Reproduce

```bash
# data: unzip the AI-TOD v2 YOLO release into /mnt/4TB/Datasets/ai-tod-v2/
tools/aitod_nwd/run_experiments.sh smoke     # 20 iterations + a 40-image test per config
tools/aitod_nwd/run_experiments.sh all       # A1-A6, F1, F2, then A1/A2 with seed 1 (~16 GPU-hours)
tools/aitod_nwd/run_experiments.sh one configs/aitod_nwd/convnext-t-dinov3_rtmdet-p2-nwd-rka-k3-noign-12e-aitod.yaml
tools/aitod_nwd/run_experiments.sh collect   # work_dirs/aitod_nwd/results.md

# geometry: starvation, prior coverage and the ignore band (no model needed)
python tools/aitod_nwd/assign_geometry.py configs/aitod_nwd/convnext-t-dinov3_rtmdet-p2-12e-aitod.yaml
python tools/aitod_nwd/assign_geometry.py configs/soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml --constant 16.6

# assigner probe on a trained checkpoint
python tools/assigner_tuning/assigner_probe.py configs/aitod_nwd/convnext-t-dinov3_rtmdet-p2-12e-aitod.yaml \
    --checkpoint work_dirs/aitod_nwd/convnext-t-dinov3_rtmdet-p2-12e-aitod/epoch_12.pth \
    --spec tools/aitod_nwd/specs/aitod_rtmdet.yaml --no-config-assigner --size-edges 8 12 16 32 \
    --out-dir work_dirs/aitod_nwd/analysis/probe_aitod
```

Every command runs inside the `mmrotate-dev` container (`run_experiments.sh` starts it itself).
