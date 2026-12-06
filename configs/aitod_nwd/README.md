# Does NWD beat RTMDet's DSL assigner? A test on AI-TOD v2

On SODA-A, NWD-RKA was 2.0 mAP behind RTMDet's dynamic soft-label assigner (DSL), and NWD-DSL-RKA tied it
(`configs/soda_dinov3/README.md`). The NWD-RKA paper ([Xu et al., ISPRS J. 2022](https://doi.org/10.1016/j.isprsjprs.2022.06.002))
reports large gains on tiny objects. This study asks why NWD doesn't help here:

- Is our NWD code wrong?
- Are SODA-A's objects too large (or the dataset too small) for NWD to matter?
- Or does NWD just not help a detector that already assigns with DSL?

It runs on the paper's own benchmark, AI-TOD v2, which is the setting most favourable to NWD. It reproduces the paper's
Faster R-CNN result to validate the code, and compares seven NWD and IoU assigners with DSL on one RTMDet.
Follow-ups on the same model test one-to-one Hungarian matching (`FastHungarianAssigner`, NMS-free inference) and a
training-free assigner advisor (`tools/assigner_advisor/`).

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
    gains **+1.7 mAP** (16.9 → 18.6). That makes it the best RTMDet arm: 18.6 ± 0.1 over two seeds, +0.5 test mAP
    over DSL's 18.1 ± 0.2, and +0.6 val mAP.
  - The gain sits where NWD should help: AP_vt +1.0 and AP_t +0.6, with AP_s −0.5 and AP_m −0.5.
  - The cause is the fixed 3 positives per object, which DSL does not give tiny objects, more than NWD itself (see
    [Findings 4 and 5](#4-a-fixed-k-trades-size-bins-against-each-other)).
- **NWD added to DSL does nothing measurable.** NWD-DSL-RKA is +0.2 over DSL's seed mean, inside the noise, with no
  gain under 8 px. NWD-cost DSL is ±0.0 on test and −0.9 on val. DSL picks positives among the stride-4 points inside
  each box, scored by the IoU of the *predicted* box, and leaves only 0.9% of objects without a positive (against
  90.6% for Faster R-CNN's MaxIoU), so there is almost nothing for NWD to add.
- **A floor of 3 positives on NWD-DSL-RKA (M1) recovers most of A7's gain under 8 px, but not its mAP.** AP_vt rises
  from 5.4 to 6.1 (A7: 6.5) while AP_s and AP_m stay at DSL's level, yet mAP is 18.4: a tie with NWD-DSL-RKA
  (18.3), below A7 (18.6), one seed. See [Finding 6](#6-why-nwd-dsl-rka-is-not-the-best-of-both-worlds).
- **SODA-A was not the problem.** The paper-style arms behave the same on both datasets. AI-TOD has smaller objects
  (mean √(wh) 12.7 px against 16.6 px) and more of them under 8 px (17% against 11%), yet NWD-DSL-RKA gains no more
  there. On SODA-A the ignore band is even wider (51 priors per object), which likely explains most of NWD-RKA's −2.0
  there. The no-band variant has not been run on SODA-A yet.
  For how to use NWD, see [`configs/nwd_rka/README.md`](../nwd_rka/README.md#when-nwd-helps-and-how-to-use-it).
- **One-to-one Hungarian matching makes RTMDet NMS-free at a cost of 0.6 mAP.**
  - FastHungarian with an NWD cost reaches **17.5 ± 0.1 without NMS**. DSL with NMS gets 18.1; without NMS, DSL
    collapses to 6.1.
  - It beats DSL on objects under 16 px (AP_vt 6.7 against 5.5, AP_t 17.7 against 17.3). It loses on larger
    objects (AP_m 25.2 against 33.4), because one positive per object is too little for them.
  - NMS *hurts* the one-to-one models (−0.8 to −1.1): at IoU 0.1 it deletes correct neighbours in dense scenes.
  - Matching costs 1.5 ms per image on top of top-1, thanks to candidate pruning plus an exact repair of the
    collisions (Triton LSA). See [One-to-one matching](#one-to-one-matching-fasthungarian).
- **The training-free advisor gets the geometry right; its score must not pick the number of positives.**
  - Right, and validated by training: the NWD constant, `neg_thr` 1.01, the test caps, and the FastHungarian
    candidate count.
  - Wrong: its first suggestions for DSL `topk`, `rka_topk` and the RKA prior scale each lost 0.4–0.9 mAP against
    the hand-picked values.
  - Both causes are fixed in the tool (see [Tuning the assigners](#tuning-the-assigners)).

## Results

Test split (14,018 images, 376k objects), AP × 100. The size bins are AI-TOD's: vt < 8 px, t 8–16, s 16–32,
m 32–64 (√(wh)). One seed unless noted. Seed means are given as mean ± half-range over seeds 0 and 1. All arms are
tested with NMS (rotated, IoU 0.1); the NMS-free results are in [One-to-one matching](#one-to-one-matching-fasthungarian).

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
| A7 | RTMDet-P2 | NWD-RKA, top-3, no ignore band, 2 seeds | **18.6 ± 0.1** | **45.7 ± 0.0** | 11.3 ± 0.0 | 6.5 ± 0.0 | 17.9 ± 0.1 | 22.2 ± 0.3 | 32.9 ± 0.1 |
| H1 | RTMDet-P2 | FastHungarian, IoU cost, one-to-one | 16.3 | 41.9 | 9.3 | 6.1 | 17.0 | 20.0 | 19.7 |
| H2 | RTMDet-P2 | FastHungarian, NWD cost, one-to-one, 2 seeds | 16.7 ± 0.1 | 42.6 ± 0.1 | 9.3 ± 0.2 | 6.3 ± 0.0 | 16.6 ± 0.0 | 20.5 ± 0.0 | 23.3 ± 0.6 |
| H3 | RTMDet-P2 | FastHungarian, NWD cost, 3 positives per object | 17.9 | 44.5 | 10.3 | **6.6** | **18.0** | 22.1 | 25.5 |
| T1 | RTMDet-P2 | advisor's DSL (`topk` 5) | 17.6 | 42.9 | 11.2 | 6.4 | 16.6 | 21.6 | 32.9 |
| T2 | RTMDet-P2 | advisor's NWD-DSL-RKA (`rka_topk` 1, scale 3) | 17.4 | 41.9 | 11.2 | 4.8 | 16.5 | 22.1 | 33.2 |
| T3 | RTMDet-P2 | advisor's NWD-RKA (top-3, scale 3, no band) | 18.2 | 45.1 | 11.3 | 6.2 | 17.9 | 22.2 | 29.4 |
| T4 | RTMDet-P2 | advisor's FastHungarian (IoU cost, 64 candidates) | 16.1 | 41.7 | 8.9 | 5.0 | 15.7 | 19.7 | 23.7 |
| M1 | RTMDet-P2 | NWD-DSL-RKA with `min_dynamic_k` 3 | 18.4 | 44.5 | 11.9 | 6.1 | 17.3 | 23.1 | 33.0 |

Val mAP at the last epoch, from the same runs:

| F1 | F2 | A1 (s0 / s1) | A2 (s0 / s1) | A6 | A5 | A3 | A4 | A7 (s0 / s1) |
|---|---|---|---|---|---|---|---|---|
| 13.4 | 20.9 | 19.9 / 20.4 | 20.2 / 20.0 | 19.2 | 19.9 | 19.0 | 18.7 | **21.0 / 20.5** |

| H1 | H2 (s0 / s1) | H3 | T1 | T2 | T3 | T4 | M1 |
|---|---|---|---|---|---|---|---|
| 17.5 | 18.7 / 18.2 | 19.5 | 18.9 | 19.0 | 20.5 | 18.0 | 20.3 |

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
| H2 FastHungarian NWD | 14.8 | 11.3 | 34.2 | 28.8 | 8.7 | 24.9 | 8.4 | 1.4 |
| H3 FastHungarian NWD k3 | 16.0 | 13.9 | 36.6 | 30.4 | 10.2 | 25.6 | 9.0 | 1.0 |
| M1 NWD-DSL-RKA min k 3 | 21.1 | 11.7 | 35.7 | 30.4 | 12.5 | 26.0 | 9.1 | 0.6 |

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
+1.9 AP_m, equal AP_vt), as in the paper's Table 7. A7 is also above DSL (18.6 ± 0.1 against 18.1 ± 0.2 on test
over two seeds each, 20.75 against 20.15 on val). Its gain over DSL is in the bins under 16 px (AP_vt +1.0, AP_t
+0.6), while DSL's dynamic k keeps a small edge on larger objects (AP_s and AP_m +0.5 for DSL). That is the pattern
expected if a fixed top-k helps the objects DSL gives only 1–2 positives (Finding 5).

The paper's anchors don't suffer from this. A 32 px or larger anchor centred on a 10 px object already scores only
about 0.3 NWD, so few anchors fall in the band.

### 4. A fixed k trades size bins against each other

IoU-RKA top-3 is the best of all arms under 16 px (AP_vt 6.5, +1.0 over DSL) and among the worst above 16 px (AP_m
−2.4). A fixed number of positives per object helps the tiniest objects, which DSL gives about 1.6 positives, and
starves the larger ones, which DSL gives 8–9. DSL's dynamic k (⌊sum of the top-13 IoUs⌋) balances this better, and
NWD doesn't change it.

The same trade shows in every family tested since:
- FastHungarian (1 positive per object) is best under 16 px and worst at AP_m;
- with 3 positives per object (H3), FastHungarian reaches the highest AP_t of all arms (18.0);
- A7's prior box scale 3 (T3) instead of 4 moves larger objects' positives to finer levels and costs AP_m −3.5.

### 5. What an assigner decides: positives, negatives and ignored priors

Every assigner here labels every point prior in one of three ways. The RTMDet head turns them into losses
(`RotatedRTMDetHead._get_targets_single`):

| label | classification loss | box loss | who produces it |
|---|---|---|---|
| positive for object k | yes, target = IoU of the prior's predicted box (soft label) | yes | all |
| negative (`gt_inds` 0) | yes, target 0 (background) | no | all |
| ignored (`gt_inds` −1) | no | no | MaxIoU, and RKA with `neg_thr` < 1 |

So "every prior gets a training signal" means **no prior is ignored**, not that every prior is matched to an
object. Almost every prior is a negative. By that measure DSL, NWD-RKA with `neg_thr` 1.01, and FastHungarian are
equally dense. What separates them is **how many positives** each object gets, and **who picks them**:

| assigner | positives per object | picked by | starved objects |
|---|---|---|---|
| DSL | dynamic k = ⌊sum of the top-`topk` IoUs of the predictions⌋, at least 1: about 1–2 under 8 px, 8–9 above 32 px | the predictions (cost = class score + IoU + centre distance), among priors whose centre lies inside the box | objects with no prior centre inside them (geometry, 1.8% overall and 10% under 8 px; training never fixes it) and objects that lose every contested prior to a neighbour (depends on the predictions, so it can change during training) |
| NWD-DSL-RKA | as DSL | as DSL, with each object's `rka_topk` NWD-nearest priors added as candidates | the geometric kind is fixed; still about 1–2 positives under 8 px |
| NWD-RKA top-k | exactly k for every size | geometry (NWD to a prior box), fixed from the first iteration | almost none |
| FastHungarian | exactly 1 (or `match_times`) | the predictions, one-to-one over the whole image | none (the exact repair resolves every collision) |

Consequences seen in the results:
- **The ignore band is what made NWD-RKA lose to DSL (A4), not the ranking.** The ignored priors are the ring
  around each tiny object, the hardest negatives the classifier has, and they get no loss. DSL has no band.
- **FastHungarian trains *more* negatives than any other assigner, not fewer.** Every unmatched prior is a
  negative, including neighbours that predict the object almost as well as the matched one. That is what teaches
  the classifier to fire once per object, so NMS is unnecessary. It is also why it learns more slowly: one positive
  per object, and the near-misses pushed to background.
- **Box regression only ever sees positives**, in every assigner. The number of positives therefore drives the
  box loss too, which is where one-to-one matching loses most on larger objects (AP_m 19.7–25.2 against 33.4).

### 6. Why NWD-DSL-RKA is not the best of both worlds

NWD-DSL-RKA looks like DSL plus NWD's tiny-object coverage, yet A7 (NWD-RKA top-3, no band) beats it (18.6 ± 0.1
against 18.3 ± 0.0). The size bins show why:

| arm | mAP | AP_vt | AP_t | AP_s | AP_m |
|---|---|---|---|---|---|
| A1 DSL | 18.1 | 5.5 | 17.3 | **22.7** | **33.4** |
| A2 NWD-DSL-RKA | 18.3 | 5.4 | 17.3 | **22.9** | 33.0 |
| A6 NWD-cost DSL | 18.1 | 5.6 | 17.5 | 22.7 | 31.3 |
| A5 IoU-RKA top-3 (with the band) | 17.8 | **6.5** | 17.5 | 21.3 | 31.0 |
| A7 NWD-RKA top-3, no band | **18.6** | **6.5** | **17.9** | 22.2 | 32.9 |
| M1 NWD-DSL-RKA, `min_dynamic_k` 3 (1 seed) | 18.4 | 6.1 | 17.3 | **23.1** | 33.0 |

- **A7's gain is under 16 px, and it comes from the fixed 3 positives, not from NWD.** A5 ranks by IoU and still
  keeps its ignore band, yet matches A7's AP_vt (6.5).
- **NWD-DSL-RKA only adds candidates.** DSL's dynamic k still picks about 1–2 positives for a tiny object. The
  extra candidates rescue only objects with no prior centre inside them, too few to move mAP (AP_vt 5.4).
- **NWD in DSL's cost (A6) changes which priors win, not how many.** It ties DSL.
- **The fixed k = 3 is too few for larger objects.** There A7 is below DSL (AP_s −0.5, AP_m −0.5).

The real combination would be DSL's dynamic k with a floor of about 3 positives for tiny objects. Arm M1 tests that:
NWD-DSL-RKA with `min_dynamic_k: 3`, so every object gets at least 3 positives and larger objects keep DSL's dynamic
k. The floor goes on NWD-DSL-RKA rather than plain DSL because DSL's candidates are the priors whose centre lies
inside *some* object: for an isolated tiny object, plain DSL has fewer than 3 candidates to give it, and in a dense
scene the extra positives would be priors inside its neighbours. NWD-DSL-RKA always adds each object's 3
NWD-nearest priors, so the floor can be met. It is not a guarantee: a neighbour with a lower cost still wins a
shared prior.

- **The floor works where it was meant to.** AP_vt goes from 5.4 (A2) to 6.1, about two thirds of the way to A7's
  6.5. AP_s (23.1) and AP_m (33.0) stay at DSL's level (22.7, 33.4), while A7 drops to 22.2 and 32.9. This supports the explanation
  above: tiny objects gain from more positives, and DSL's dynamic k is the right count for larger objects.
- **It does not add up to a better mAP.** 18.4 against A2's 18.3 ± 0.0 is a tie on one seed, and A7 (18.6 ± 0.1)
  stays ahead. The 8–16 px bin, which holds 73% of the test objects, decides mAP: M1 leaves AP_t at 17.3 while A7
  reaches 17.9. Val agrees: M1 20.3, A2 20.1, A7 20.8 (seed means).
- **Why AP_t does not move is open.** A likely reason, not measured: for 8–16 px objects DSL's dynamic k is already
  2–3, so a floor of 3 changes little there, and A7's AP_t gain would come from something else it does differently,
  for example ranking by the prior box rather than by the predicted box. A floor of 4–5, or a size-dependent floor,
  would test this.

Recommendation: A7 remains the best assigner here. Use M1 when larger objects matter as much as tiny ones: it gives
DSL's AP_s and AP_m with most of A7's AP_vt.

## One-to-one matching: FastHungarian

DETR-style Hungarian matching gives every object exactly one positive. OneNet ([Sun et al., ICML 2021](https://arxiv.org/abs/2012.05780))
showed that a dense CNN detector trained this way needs no NMS, provided the matching cost includes the
classification score. `FastHungarianAssigner` (`mmrotate/models/task_modules/fast_hungarian/`) brings this to the
rotated RTMDet head.

**How it works:**
1. **Candidate pruning.** Each object keeps `candidate_topk` priors, ranked by NWD (or IoU) between the object and a
   `point_prior_scale × stride` box around each prior. Ties are broken by centre distance.
2. **Cost on the candidates only.** The cost of matching an object to a prior is
   `cls_weight · focal cost of its class logit + box_weight · (1 − IoU or NWD of the predicted box) + center_weight ·
   centre distance / object size`.
3. **Top-1, then repair the collisions.**
   - Every object takes its cheapest candidate. If no two objects chose the same prior, that is already the optimum.
   - Otherwise only the colliding objects are re-solved exactly, together with every object whose choice lies among
     their candidates. They are split into independent groups and solved as one padded batch.
   - The Hungarian solver is the Triton kernel of [torch-hungarian](https://github.com/Borda/torch-hungarian),
     copied into `lsa_triton.py` (Apache-2.0); the package is not installed. SciPy is the fallback.
   - `matching.py` gives the short proof that this is exact on the candidate set, and the tests check it against a
     dense SciPy solve.
4. The matched priors are positives, with the IoU of the predicted box as the soft target. Every other prior is a
   negative: there is no ignore band.
5. `match_times: k` gives each object its k cheapest *distinct* priors (one-to-few). It trains more positives, but
   NMS is needed again.

**Speed and exactness** on 60 AI-TOD training tiles (19,289 objects, up to 1,499 per tile, 53,125 priors per tile).
Predictions come from the trained DSL model (A1). Assignment time per image is measured on the RTX 3090 with CUDA
synchronised; the dense optimum is computed on the 52 tiles with ≤ 800 objects.
(`tools/aitod_nwd/hungarian_benchmark.py`, output `work_dirs/aitod_nwd/analysis/hungarian_benchmark.md`)

| mode | ms / image | ms / image, densest 10% (1,242 objects) | same prior as the dense optimum | objects without a positive |
|---|---|---|---|---|
| top-1 only (MinCost, the OneNet appendix baseline) | 10.1 | 34.7 | 93.7% | 0.40% |
| **top-1 + repair, Triton** (16 candidates) | 11.6 | 40.8 | 93.8% | 0 |
| top-1 + repair, SciPy | 11.4 | 41.8 | 93.8% | 0 |
| one solve over all pruned candidates, Triton | 38.4 | 63.8 | 93.8% | 0 |
| one solve over all pruned candidates, SciPy | 60.1 | 149.1 | 93.8% | 0 |
| dense Hungarian over all 53k priors, SciPy | 680.9 | (skipped above 800 objects) | 100% | 0 |

- **The repair costs almost nothing.** Only 5.1% of the objects collide and are re-solved, so top-1 + repair is as
  fast as plain top-1. It never starves an object, where top-1 alone starves 0.4%. Most of the 11 ms is the
  candidate search and the cost.
- **Pruning is the only approximation.** With 16 candidates, 6.2% of the objects get a different prior than in the
  dense optimum:

  | `candidate_topk` | 4 | 8 | 16 | 32 | 64 |
  |---|---|---|---|---|---|
  | same prior as the dense optimum | 86.2% | 92.5% | 93.8% | 97.0% | 99.7% |
  | ms / image | 10.8 | 11.0 | 11.7 | 12.7 | 15.5 |

  A small candidate set is also a spatial prior: early in training it keeps matches near the object while the
  predictions are still noisy. In training the two balance out: 64 candidates (T4) tie 16 (H1), see the results
  below.
- **Triton against SciPy.** The kernel is compiled for each (rows, columns) shape, so the assigner pads problems up
  to power-of-two shapes. Without that, Triton recompiled for almost every image and took 147 ms. With it, the
  repair is a tie (both solve a few tiny groups). Triton wins on large problems: 2.3× for one solve over all
  candidates on the densest tiles (63.8 against 149.1 ms), and 6.9× for a batch of four 1024 × 8192 problems.

  | batch × rows × columns (random costs) | 1 × 8 × 64 | 16 × 8 × 64 | 256 × 8 × 64 | 1 × 64 × 1024 | 16 × 64 × 1024 | 1 × 1024 × 8192 | 4 × 1024 × 8192 |
  |---|---|---|---|---|---|---|---|
  | SciPy ms | 0.02 | 0.07 | 0.95 | 0.21 | 3.47 | 46.5 | 165.8 |
  | Triton ms | 0.10 | 0.07 | 0.08 | 0.60 | 0.53 | 29.1 | 24.2 |

  `solver: auto` therefore sends a batch to Triton from 16 problems or 256 rows up, and anything wider than 8,192
  columns to SciPy.
- **Training cost.** FastHungarian runs at 0.245 s/iteration against 0.211 for DSL, which makes a run about 16%
  longer.

**Results** on the AI-TOD v2 test split, AP × 100, with the base config's rotated NMS (IoU 0.1) and without NMS
(`run_experiments.sh nonms`, which sets `model.test_cfg.nms.iou_threshold=1.0`). The size bins are those of the
NMS-free test.

| arm | box cost, candidates, positives per object | with NMS | **without NMS** | AP_vt | AP_t | AP_s | AP_m | val mAP |
|---|---|---|---|---|---|---|---|---|
| A1 DSL (reference) | – | **18.1 ± 0.2** | 6.1 | 3.7 | 6.3 | 8.7 | 12.6 | 20.2 |
| H1 | IoU, 16, 1 | 16.3 | 17.2 | 6.5 | **17.9** | 21.1 | 21.4 | 17.5 |
| H2 (2 seeds) | NWD, 16, 1 | 16.7 ± 0.1 | **17.5 ± 0.1** | **6.7** | 17.7 | **21.7** | 25.2 | 18.5 |
| T4 | IoU, 64, 1 | 16.1 | 17.2 | 5.7 | 16.8 | 20.8 | **25.4** | 18.0 |
| H3 | NWD, 16, 3 | 17.9 | 10.1 | 4.2 | 10.0 | 13.2 | 19.9 | 19.5 |

For reference, DSL *with* NMS has AP_vt 5.5, AP_t 17.3, AP_s 22.7, AP_m 33.4.

- **One-to-one training removes the need for NMS.**
  - The one-to-one arms score 0.8–1.1 mAP *higher* without NMS. Rotated NMS at IoU 0.1 deletes correct detections
    of neighbouring objects in dense scenes, and the model has no duplicates for it to remove.
  - DSL produces several detections per object and collapses without NMS (18.1 → 6.1).
  - H3 (3 positives per object) trains like DSL (17.9 with NMS), and its duplicates need NMS again (10.1 without).
- **The NMS-free model is 0.6 mAP behind DSL with NMS, and better on tiny objects.**
  - H2 without NMS against DSL with NMS: AP_vt 6.7 against 5.5, AP_t 17.7 against 17.3.
  - It loses on larger objects: AP_s 21.7 against 22.7, AP_m 25.2 against 33.4 (airplane, the largest class,
    with NMS: 14.8–17.2 against 19.4–20.5).
  - One positive per object is plenty for a 6 px object, which DSL gives 1–2 anyway, and far too few for a 40 px
    one, which DSL gives 8–9.
  - It also converges more slowly: val mAP is level with DSL at epoch 3 (10.3 against 9.9–10.5), then falls behind
    (18.7 / 18.2 against 19.9 / 20.4 at epoch 12).
- **The NWD cost is slightly better than the IoU cost** (+0.3 to +0.4 with and without NMS). The gain is mostly at
  AP_m (22.7–23.9 against 19.7 with NMS). A likely reason, not tested: NWD stays smooth where the rotated IoU of a
  poorly placed box drops to zero.
- **Exactness does not matter.** 64 candidates match the dense optimum for 99.7% of objects, against 93.8% with 16,
  yet T4 ties H1 (17.2 against 17.2 without NMS).
  - The candidate set trades size bins: 16 candidates keep tiny objects' matches near them (AP_vt 6.5 against 5.7,
    AP_t 17.9 against 16.8), while 64 let large objects match further away (AP_m 25.4 against 21.4).
  - Keep the default 16.

**When to use it:**
- when NMS-free inference is worth about 0.6 mAP, e.g. for a fixed-latency export with no NMS plugin, or for dense
  scenes where no NMS threshold suits both crowded and isolated objects;
- when the objects are mostly tiny: there it beats DSL outright.

Avoid it when larger objects matter: AP_m is 8 points lower. `match_times: 3` recovers DSL's accuracy but brings
NMS back, so it buys nothing over DSL.

## Tuning the assigners

`tools/assigner_advisor/suggest_assigner.py` suggests hyperparameters for DSL, NWD-DSL-RKA, NWD-RKA and FastHungarian
**without training**. It needs only the config:
- It reads images through the config's own train pipeline.
- It builds the head's prior generator.
- It runs the real assigners on simulated predictions at an early and a late training quality (or on a
  checkpoint's predictions with `--checkpoint`).
- It picks each knob by an explicit rule.

The rules and their evidence are in [`tools/assigner_advisor/README.md`](../../tools/assigner_advisor/README.md).

### Procedure for a new dataset or config

1. **Run the advisor on the config you train**, protecting the size bin you care about. The family that config
   trains starts from its own values, and a tie keeps them.

   ```bash
   python tools/assigner_advisor/suggest_assigner.py CONFIG --focus-size '<8' --size-edges 8 12 16 32
   ```

2. **Fix what it flags before tuning anything else.** These checks are geometry, and they hold whatever the
   predictions:
   - **Test caps** (`max_per_img`, `nms_pre`) below the densest image. AP is otherwise capped.
   - **The NWD constant `C`**: the mean object size.
   - **Objects with no prior centre inside them.** DSL can never train them; above about 1% in your focus bin,
     prefer NWD-DSL-RKA, or add a finer stride.
   - **The NWD-RKA ignore band.** At the paper's `neg_thr` 0.3, about 15 priors per object are ignored. Use 1.01.
3. **Choose the family by what you need**, not by the advisor's score (which compares settings within a family):
   - DSL is the safe default.
   - NWD-RKA top-3 with `neg_thr` 1.01 helps when many objects are under about 10 px at stride 4 (DSL gives them 1–2
     positives): +0.5 mAP on AI-TOD.
   - NWD-DSL-RKA is DSL plus a fix for objects with no prior centre inside them. It is harmless, but gains little
     unless such objects are common.
   - FastHungarian is for NMS-free inference (−0.6 mAP on AI-TOD, better under 16 px, worse on larger objects).
4. **Paste the suggestions** from `suggested_assigners.yaml` into one config per assigner family.
5. **Train the suggestion and your current config** (2 seeds if the difference matters), and test both with the
   same `test_cfg`. Treat a difference under ±0.3 mAP as a tie and keep the simpler setting.
6. **Optional:** rerun the advisor with `--checkpoint` from step 5, to check the prediction-dependent picks and tune
   the FastHungarian cost weights.

### What each knob does

The AI-TOD advice comes from the trained arms above (12 epochs, test mAP).

| assigner | knob | what it controls | effect of raising it | AI-TOD advice |
|---|---|---|---|---|
| DSL | `topk` | number of IoUs summed into the dynamic k, i.e. the cap on positives per object | more positives for larger objects; tiny objects barely change (their k is already ~1–2) | **keep 13**: 5 lost 0.5 mAP (T1) |
| DSL | `soft_center_radius` | distance (in strides) at which the centre cost reaches 1 | positives may lie further from the centre | keep 3. Only 1 hurts (more starvation, worse fit). |
| DSL | `iou_weight` | weight of the predicted box fit in the cost | trust predictions over geometry | flat; keep 3 |
| DSL, NWD-DSL-RKA | `min_dynamic_k` | floor on the dynamic k (default 1, mmdet's behaviour) | more positives for tiny objects only | 3 on NWD-DSL-RKA: AP_vt +0.7, mAP a tie (M1); not useful on plain DSL, which lacks candidates for tiny objects |
| NWD-DSL-RKA | `rka_topk` | extra NWD-nearest candidates per object | fewer starved tiny objects | **keep 3**: 1 lost 0.9 mAP and 0.6 AP_vt (T2) |
| NWD-DSL-RKA | `rka_prior_scale`, `C` | how priors are ranked for the extra candidates | none measurable | 4 and 12.7 |
| NWD-RKA | `topk` | positives per object, the same for every size | more positives, poorer fit (pos IoU 0.65 at 1 → 0.55 at 9) | 3 |
| NWD-RKA | `neg_thr` | below it a prior is a negative, above it (and not positive) ignored | wider ignore band: priors never trained as background | **1.01** (no band; +1.7 mAP, A4 → A7) |
| NWD-RKA | `point_prior_scale` | prior box size in strides, so which FPN level wins an object | larger favours coarser levels | **4**: 3 lost 0.4 mAP, all at AP_m (−3.5, T3) |
| NWD-RKA | `C` | NWD scale | no effect on the ranking; with `neg_thr` < 1, a wider band | 12.7 (mean size) |
| FastHungarian | `candidate_topk` | candidates per object (spatial prior, and the only approximation) | closer to exact Hungarian, weaker spatial prior, slower | **16**: 64 ties (T4); 16 is better on tiny objects, 64 on larger ones |
| FastHungarian | `match_times` | positives per object | more positives; NMS needed again | 1 for NMS-free inference; 3 equals DSL with NMS (H3) |
| FastHungarian | `box_cost` | IoU or NWD box term | – | **NWD** (+0.3–0.4 over IoU, H2 against H1); the advisor's score calls it a tie (simulated) or prefers IoU (checkpoint) |
| FastHungarian | `cls_weight`, `box_weight`, `center_weight` | trust in classifier, box fit and position | – | 2 / 2 / 1 (untested; the checkpoint advisor suggests 1 / 4 / 1) |

### The advisor on AI-TOD, checked by training

Simulated predictions (no training), 100 training tiles for the assignments and 300 uniform tiles for the
statistics (`work_dirs/assigner_advisor/aitod_sim/report.md`):
- **`C` = 12.7**, exactly the whole-training-set mean.
- **1.2% of objects have no prior centre inside them**, 7.9% of those under 8 px.
- **The densest tile has 1,727 objects**, above the configs' `max_per_img` 1500. AI-TOD's own `maxDets` is 1500, so
  this is a property of the benchmark rather than a config bug.
- **The NWD-RKA ignore band** at `neg_thr` 0.1 / 0.3 / 0.5 / 0.7: 33.2 / 14.6 / 4.9 / 0 priors per object (top-3,
  prior scale 4).

The T arms trained the advisor's **first** suggestions:

| family | first suggestion (T arm) | test mAP | hand-picked arm | test mAP | difference | cause |
|---|---|---|---|---|---|---|
| DSL | `topk` 5 (T1) | 17.6 | A1: `topk` 13 | 18.1 ± 0.2 | −0.5 | the score prefers fewer positives |
| NWD-DSL-RKA | `rka_topk` 1, scale 3 (T2) | 17.4 | A2: `rka_topk` 3, scale 4 | 18.3 ± 0.0 | −0.9 | the same (`rka_topk` was set at the "knee" of starvation, which was flat) |
| NWD-RKA | top-3, scale 3, `neg_thr` 1.01 (T3) | 18.2 | A7: top-3, scale 4, 1.01 | 18.6 ± 0.1 | −0.4 | a data-derived start (scale 3) kept on a score tie |
| FastHungarian | IoU cost, 64 candidates (T4) | 16.1 (17.2 NMS-free) | H1: IoU cost, 16 candidates | 16.3 (17.2 NMS-free) | tie | exactness on the candidates does not matter |

Two lessons, both now rules in the tool:
1. **The probe score (coverage × pos IoU) must not lower the number of positives.** Fewer positives raise the
   mean IoU of the positives, so the score always prefers them. Training does not: T1 and T2 both lost. The
   advisor now never lowers DSL `topk`, RKA `topk` or `rka_topk` below the config value. It raises them only when
   that reduces the starvation of the focus size bin.
2. **A tie keeps the established value.** NWD-RKA prior scales 2, 3 and 4 scored within 0.001 of each other, and the
   advisor kept its own start, 3, which lost 0.4 mAP. The start is now the config's own value for the family it trains, else
   the assigners' default (4).

With the final rules, the advisor's suggestions on this config, both simulated and with the A1 checkpoint, are the
hand-picked values: DSL `topk` 13, radius 3, `iou_weight` 3 (A1); NWD-DSL-RKA `rka_topk` 3, scale 4 (A2); NWD-RKA
top-3, scale 4, `neg_thr` 1.01 (A7). For FastHungarian it suggests 64 candidates (the exactness rule; training says 16
is as good) and k = 1. The box cost is a tie kept at NWD (simulated) or IoU (checkpoint, +0.02 score), while
training favours NWD by 0.3–0.4 mAP. So the fixed rules reproduce the best known settings. What the advisor contributes is the
geometry it measures correctly: `C`, `neg_thr` 1.01 (+1.7 mAP), the test caps, the starvation floor of each
assigner, and how many FastHungarian candidates are needed for exactness. Its score is a screen against harmful
settings (e.g. `soft_center_radius` 1, a prior scale of 2 for large objects), not a way to gain mAP on a
well-configured model.

## SODA-A or AI-TOD?

AI-TOD is the right benchmark for this question. It is the paper's own, its objects are smaller (mean √(wh) 12.7 px
against 16.6 px, median 11.8), and 12.2% of its training objects are under 8 px. If NWD helped DSL anywhere, it
would be here. A 12-epoch run takes about 70 minutes on one GPU (11,204 non-empty training tiles, 301k objects).

SODA-A was not "too small" either: it has 20.7k training patches and gives the same answer. Use AI-TOD for questions
about objects under 10 px. Use SODA-A for anything about the target domain (rotated vehicles, dense car parks).

## Setup

| | RTMDet arms (A, H, T) | Faster R-CNN arms (F1, F2) |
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
| H1 | `...-fh-iou-12e-aitod.yaml` | `FastHungarianAssigner`: one-to-one, rotated-IoU box cost, 16 IoU candidates per object |
| H2 | `...-fh-nwd-12e-aitod.yaml` | H1 with an NWD box cost and NWD candidates (C 12.7) |
| H3 | `...-fh-nwd-k3-12e-aitod.yaml` | H2 with `match_times: 3` (one-to-few: 3 distinct positives per object) |
| T1 | `...-tuned-dsl-12e-aitod.yaml` | the advisor's first DSL suggestion: `topk` 5 |
| T2 | `...-tuned-nwd-dsl-rka-12e-aitod.yaml` | the advisor's first NWD-DSL-RKA suggestion: `rka_topk` 1, `rka_prior_scale` 3 |
| T3 | `...-tuned-nwd-rka-12e-aitod.yaml` | the advisor's NWD-RKA suggestion: top-3, `neg_thr` 1.01, `point_prior_scale` 3 |
| T4 | `...-tuned-fh-12e-aitod.yaml` | the advisor's FastHungarian suggestion: IoU cost, 64 candidates |
| M1 | `...-nwd-dsl-rka-mink3-12e-aitod.yaml` | A2 with `min_dynamic_k: 3`: at least 3 positives per object, DSL's dynamic k above that |
| F1 | `rotated-faster-rcnn-le90_r50_fpn_1x_aitod.yaml` | the paper's baseline |
| F2 | `rotated-faster-rcnn-le90_r50_fpn_nwd-rka-1x_aitod.yaml` | the paper's NWD-RKA (RPN top-2, `neg_thr` 0.3) |

The RKA arms on RTMDet (A3, A4, A5, A7) also use the IoU of the predicted box as the soft classification target
and box weight. An NWD target lets degenerate boxes through (see `configs/soda_dinov3/README.md`).

**Caveats.**
- RTMDet and Faster R-CNN differ in backbone, optimiser and NMS threshold, so compare arms only within each family:
  F2 (18.7) against A1 (18.1) is not a like-for-like comparison.
- Most arms have one seed. Two-seed half-ranges are 0.0–0.2 mAP (A1, A2, A7, H2), so treat single-seed
  differences under about 0.3 mAP as ties. A7's +0.5 over DSL holds over two seeds each.
- The H and T runs shared the GPU two at a time, so their wall-clock times in the logs are not comparable. The
  training-speed figures for FastHungarian were measured alone.
- The NMS threshold (0.1) was tuned for DSL earlier and not re-tuned per arm. The one-to-one arms are best without
  NMS, and DSL was not tested at other thresholds here.
- NWD-NMS was not tested. The paper's Faster R-CNN config doesn't use it either.

## Reproduce

```bash
# data: unzip the AI-TOD v2 YOLO release into /mnt/4TB/Datasets/ai-tod-v2/
tools/aitod_nwd/run_experiments.sh smoke     # 20 iterations + a 40-image test per config
tools/aitod_nwd/run_experiments.sh all       # A1-A6, F1, F2, then A1/A2 with seed 1 (~16 GPU-hours)
tools/aitod_nwd/run_experiments.sh one configs/aitod_nwd/convnext-t-dinov3_rtmdet-p2-nwd-rka-k3-noign-12e-aitod.yaml
tools/aitod_nwd/run_experiments.sh hungarian # H1-H3, then the NMS-free tests of H1-H3 and A1
tools/aitod_nwd/run_experiments.sh tuned     # T1-T4 (advisor suggestions), NMS-free test of T4
tools/aitod_nwd/run_experiments.sh seeds2    # A7 and H2 with seed 1 (+ H2 NMS-free)
tools/aitod_nwd/run_experiments.sh mink      # M1: NWD-DSL-RKA with a minimum dynamic k of 3
tools/aitod_nwd/run_experiments.sh nonms configs/aitod_nwd/<config>.yaml [seed]   # re-test without NMS
tools/aitod_nwd/run_experiments.sh collect   # work_dirs/aitod_nwd/results.md

# FastHungarian speed and exactness on real predictions (A1 checkpoint)
python tools/aitod_nwd/hungarian_benchmark.py configs/aitod_nwd/convnext-t-dinov3_rtmdet-p2-fh-nwd-12e-aitod.yaml \
    --checkpoint work_dirs/aitod_nwd/convnext-t-dinov3_rtmdet-p2-12e-aitod/epoch_12.pth

# assigner advisor (no training; add --checkpoint for real predictions)
python tools/assigner_advisor/suggest_assigner.py configs/aitod_nwd/convnext-t-dinov3_rtmdet-p2-12e-aitod.yaml \
    --focus-size '<8' --size-edges 8 12 16 32 --out-dir work_dirs/assigner_advisor/aitod_sim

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
