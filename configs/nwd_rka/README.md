# NWD-RKA

> [Detecting tiny objects in aerial images: A normalized Wasserstein distance and a new benchmark](https://doi.org/10.1016/j.isprsjprs.2022.06.002) (ISPRS J. 2022), reference code [Chasel-Tsui/mmdet-aitod](https://github.com/Chasel-Tsui/mmdet-aitod)

## Abstract

IoU is very sensitive to small location offsets of tiny objects, which makes IoU-based label assignment drop most of their
positives. NWD-RKA models boxes as 2D Gaussians, measures similarity with the Normalized Wasserstein Distance
`NWD = exp(-W2 / C)`, and assigns positives by ranking (RKA): each GT takes its top-k priors by NWD regardless of the
absolute value; priors whose best NWD is below 0.3 are negatives and the rest are ignored.

## Implementation

Everything lives in `mmrotate/models/task_modules/nwd_rka/` and is registered by name, so any config can use it:

| Registry name | What it is |
|---|---|
| `RBboxNWD2D` | IoU-calculator-compatible NWD for rotated **and** horizontal boxes (Gaussian W2), drop-in for any assigner |
| `RankingAssigner` | RKA for anchor priors (RetinaNet, RPN) and, with `point_prior_scale`, point priors (RTMDet) |
| `RankingDynamicSoftLabelAssigner` | RTMDet's DSL with each GT's NWD top-k priors added as candidates. Built on `ChunkedDynamicSoftLabelAssigner`: (prior, GT) matrices are computed over GT slices (`chunk_budget_mb`, default 1024; `None` = all at once) with the same assignment, so dense images do not blow up GPU memory |
| `nms=dict(type='nwd_nms', ...)` | NWD-NMS (from the earlier NWD paper / `mmcv-nwd`), Triton kernel on CUDA, PyTorch fallback, no custom mmcv |

`C` should be close to the training set's mean `sqrt(w * h)`. Estimate it with
`python tools/analysis_tools/nwd_constant.py <config>`; the configs use the paper's AI-TOD value 12.8.

## Configs

| Detector | Config |
|---|---|
| Rotated RTMDet-l, pure RKA | [rotated-rtmdet-l_nwd-rka-3x-dota.py](./rotated-rtmdet-l_nwd-rka-3x-dota.py) |
| Rotated RTMDet-l, DSL + RKA | [rotated-rtmdet-l_nwd-dsl-rka-3x-dota.py](./rotated-rtmdet-l_nwd-dsl-rka-3x-dota.py) |
| Rotated RetinaNet | [rotated-retinanet-rbox-le90_r50_fpn_nwd-rka-1x_dota.py](./rotated-retinanet-rbox-le90_r50_fpn_nwd-rka-1x_dota.py) |
| Oriented R-CNN (RPN RKA + NWD-NMS) | [oriented-rcnn-le90_r50_fpn_nwd-rka-1x_dota.py](./oriented-rcnn-le90_r50_fpn_nwd-rka-1x_dota.py) |
| RTMDet-tiny smoke test | [rotated-rtmdet-tiny_nwd-rka-proxy.py](./rotated-rtmdet-tiny_nwd-rka-proxy.py) |

C-RADIOv4 variants are in `configs/cradio/*nwd*`. AI-TOD v2 and SODA-A results are summarised in the next
section.

## When NWD helps and how to use it

Tested on AI-TOD v2, the paper's benchmark, in [`configs/aitod_nwd/README.md`](../aitod_nwd/README.md), and on
SODA-A in [`configs/soda_dinov3/README.md`](../soda_dinov3/README.md#why-the-nwd-assigners-dont-beat-dsl).

**NWD helps most where the assigner starves tiny objects.** NWD-RKA fixes static IoU assignment against anchors
that are too large for the objects:
- On rotated Faster R-CNN with AI-TOD, MaxIoU leaves 90.6% of the objects (all those under 16 px) without a single
  positive anchor.
- NWD-RKA in the RPN gives +6.7 mAP (12.0 → 18.7) and AP under 8 px from 0.0 to 5.4. The paper reports +8.6.

**On RTMDet, NWD only helps as a ranking assigner with the ignore band removed.** DSL picks positives among the
stride-4 points inside each box, scored by the IoU of the *predicted* box, and leaves under 1% of AI-TOD objects
without a positive, so adding NWD to DSL changes almost nothing. NWD-RKA with the paper's `neg_thr` 0.3 loses to DSL
because of the priors it ignores (see point 3). Without them it is the best RTMDet arm (18.6 ± 0.1 over two seeds).
Against DSL (two seeds, 18.1 ± 0.2 mAP on AI-TOD):

| on RTMDet-P2 | AI-TOD mAP vs DSL | AI-TOD AP_vt vs DSL | SODA-A mAP vs DSL | verdict |
|---|---|---|---|---|
| NWD-RKA top-3, `neg_thr` 1.01 (no ignore band) | **+0.5** (val +0.6), 2 seeds | **+1.0** | not run | best arm |
| NWD-DSL-RKA (NWD top-3 added to DSL's candidates) | +0.2 (seed noise) | −0.1 | −0.1 | harmless, no measurable gain |
| NWD-cost DSL (NWD in DSL's cost and dynamic k) | ±0.0 (val −0.9) | +0.1 | – | no gain; positives fit worse |
| NWD-RKA top-9, `neg_thr` 0.3 | −0.4 | −0.1 | −2.0 | worse |
| NWD-RKA top-3, `neg_thr` 0.3 (paper setting) | −1.2 | ±0.0 | – | worse, and worse than IoU-RKA |

How to apply this:

1. **Anchor-based detectors (Faster R-CNN or Oriented R-CNN RPN, RetinaNet) on objects much smaller than the
   smallest anchor:** use `RankingAssigner` with `RBboxNWD2D`, the paper's settings (RPN `topk` 2, RetinaNet
   `topk` 3, `neg_thr` 0.3), and keep MaxIoU in the RCNN stage. Before training, check that starvation is real:
   `tools/aitod_nwd/assign_geometry.py <config>` prints the share of objects with no anchor at IoU ≥ 0.3 (the
   `no RPN pos` column). If it is small, NWD has little to fix. Shrinking the anchors is the other fix.
2. **RTMDet (point priors):** DSL is the safe default. To try NWD, use `RankingAssigner` with `topk: 3`,
   `point_prior_scale: 4.0`, `RBboxNWD2D` at the dataset's C, `quality_calculator: {type: RBboxOverlaps2D}` and
   **`neg_thr: 1.01`**, as in
   [`convnext-t-dinov3_rtmdet-p2-nwd-rka-k3-noign-12e-aitod.yaml`](../aitod_nwd/convnext-t-dinov3_rtmdet-p2-nwd-rka-k3-noign-12e-aitod.yaml).
   On AI-TOD it gained +1.0 AP under 8 px and +0.5 mAP over two seeds. Expect the gain only where many objects get
   just 1–2 DSL positives (objects under about 10 px at stride 4): it comes from the fixed 3 positives per object,
   not from NWD itself ([AI-TOD Finding 6](../aitod_nwd/README.md#6-why-nwd-dsl-rka-is-not-the-best-of-both-worlds)). Don't add NWD to DSL (NWD-DSL-RKA, NWD-cost DSL):
   neither gains measurably. If larger objects matter as much, NWD-DSL-RKA with `min_dynamic_k: 3` (arm M1) keeps
   DSL's AP_s and AP_m and gets most of the gain under 8 px (AP_vt 6.1 against 5.4), but its mAP ties NWD-DSL-RKA
   (18.4, one seed). Other prediction-aware assigners (TOOD/TAL, OTA/SimOTA) weren't tested.
3. **Never use NWD-RKA on point priors with `neg_thr` 0.3.** NWD decays slowly, so at 0.3 it leaves about 28 priors
   per AI-TOD object non-negative (51 on SODA-A), against about 6 with IoU. Only the top-k are positives; the rest
   get no classification loss, which cost 1.7 mAP on AI-TOD (A4 against A7). The RTMDet and C-RADIOv4 NWD-RKA
   configs in this repo (`configs/nwd_rka/`, `configs/soda_dinov3/`, `configs/cradio/`) still use 0.3 and should be
   re-run with 1.01 before drawing conclusions from them. `assign_geometry.py` prints the band
   (`Non-negative point priors per GT`) for your dataset and C. Anchor RPNs are much less affected, because large
   anchors score low NWD against tiny objects.
4. **The constant C** matters little (the paper's finding; not re-tested here). Set it to the training
   set's mean √(wh) with `tools/analysis_tools/nwd_constant.py`: 12.7 for AI-TOD v2, 16.6 for SODA-A. The DOTA
   configs above use the paper's 12.8.
5. **Use rotated IoU, not NWD, as the soft target and box-loss weight** (`quality_calculator`). An NWD target is
   positive even for degenerate boxes.
6. **For NMS-free inference**, `FastHungarianAssigner` with an NWD box cost (one positive per object) gave 17.5 mAP
   on AI-TOD without NMS, against 18.1 for DSL with NMS
   ([One-to-one matching](../aitod_nwd/README.md#one-to-one-matching-fasthungarian)).
7. **To tune any of these assigners** for a new dataset, start with `tools/assigner_advisor/suggest_assigner.py`
   (no training) and read its limits in [Tuning the assigners](../aitod_nwd/README.md#tuning-the-assigners).
