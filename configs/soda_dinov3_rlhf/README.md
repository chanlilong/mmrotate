# RLHF / DPO post-training of rotated RTMDet from annotator feedback

Continue training an SFT detector from what annotators did to an AI's boxes: accepted,
moved, deleted, added, or relabelled. The design follows `docs/en/RLHF_DPO_GUIDE.md`
(updated with the Box-Adaptive, Zoom-Aware Rotated-NWD audit and decoupled preference
architecture); this folder holds one config per arm of the ablation roadmap.

The detector is `configs/soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml` (frozen
DINOv3 ConvNeXt-T, P2-P5 RTMDet-R). The code is the self-contained package `mmrotate/rlhf/`,
loaded through `custom_imports`; no upstream file is touched.

## Arms

Every arm except B0 starts from the B0 checkpoint and keeps the masked SFT loss on the
approved boxes (the anchor). They differ only in `model.bbox_head.pref`.

| Arm | Config | What it adds to the SFT anchor | Reference model |
|---|---|---|---|
| B0 | `b0_reference.yaml` | nothing: the plain SFT config, trained on SODA-A train | - |
| B1 | `b1_sft.yaml` | masked SFT on approved boxes (undecided boxes & unviewed viewport mask ignored) | no |
| B2 | `b2_hardneg.yaml` | B1 + deleted AI boxes as upweighted hard negatives (primary non-RL baseline) | no |
| B3 | `b3_hardneg_rnwd.yaml` | B2 + auxiliary `(1 - R-NWD)` SFT box loss for tiny rotated objects | no |
| B3b | `b3_hardneg_distill.yaml` | B2 + KL distillation to the reference on untouched viewed regions | yes |
| B4 | `b4_rank.yaml` | Bradley-Terry ranking: approved boxes outscore deleted boxes | no |
| P0 | `p0_decoupled_rnwd.yaml` | **recommended primary preference arm:** decoupled zoom-aware R-NWD IPO (edits) + Exact-KL KTO (deletions/additions) + Exact Independent-Bernoulli DPO (relabels) | yes |
| P1 | `p1_dpo.yaml` | decoupled box-level R-NWD DPO (logistic DPO ablation of P0) | yes |
| P2 | `p2_ipo.yaml` | box-level R-NWD IPO with decoupled `ipo_margin` (fixed margin scaling) | yes |
| P3 | `p3_kto.yaml` | Exact-KL KTO (unpaired desirable / undesirable boxes with closed-form Bernoulli KL anchor) | yes |
| P4 | `p4_set_dpo.yaml` | set-level R-NWD DPO (one sigmoid per image; ablation of P1) | yes |
| R1 | `r1_rwr.yaml` | reward-weighted regression on perturbed candidates with R-NWD box density | no |

R2 (a learned acceptance / expected-IoU reward model used for calibration and reranking)
is not implemented yet.

## Workflow

```bash
# B0: SFT, the deployed model
python tools/train.py configs/soda_dinov3_rlhf/b0_reference.yaml

# B1 and any RLHF arm: reads soda-a-ai-sets.parquet directly in memory, starts from B0,
# and uses B0 as the frozen reference. The configs default to
# work_dirs/b0_reference/epoch_6.pth, where the command above leaves it:
python tools/train.py configs/soda_dinov3_rlhf/b1_sft.yaml
python tools/train.py configs/soda_dinov3_rlhf/b2_hardneg.yaml
python tools/train.py configs/soda_dinov3_rlhf/p0_decoupled_rnwd.yaml
# ... or name another SFT checkpoint (both keys, they must be the same file):
python tools/train.py configs/soda_dinov3_rlhf/p0_decoupled_rnwd.yaml \
    --cfg-options load_from=$CKPT model.ref_ckpt=$CKPT

# A tuned checkpoint has the parameter names of the plain model: test it with B0's config
python tools/test.py configs/soda_dinov3_rlhf/b0_reference.yaml \
    work_dirs/p0_decoupled_rnwd/iter_2000.pth
```

`_base_/rlhf_common.yaml` holds what the arms share: each batch is half original train
images (plain SFT, against forgetting) and half feedback images, AdamW at 1/10 of the SFT
learning rate, 2000 iterations, fp32, global BatchNorm statistics frozen (`freeze_bn: true`
paired with `EMAHook(update_buffers: false)`), `LoadUnviewedMask` in the feedback
pipeline, and validation without the scene the feedback came from. Paths (`data_root`,
the feedback image folder, `soda-a-ai-sets.parquet`) are set there.

Sweep `pref.beta_loc` over `{1.0, 2.0, 4.0}` (or `pref.ipo_margin` around `0.5`),
`pref.beta_cls` over `{0.1, 0.3, 0.5}`, and `pref.lambda_edit` / `pref.lambda_cls_pref`
over `{0.1, 0.5, 1.0}`, and select on held-out zero-prefill gold labels, not on
`pref_edit_acc`.

## The telemetry

`mmrotate/rlhf/telemetry.py` (`convert_telemetry` + `build_pref_instances`) folds the
annotation tool's `ai_sets.parquet` (AI boxes next to approved boxes, per detection job)
in memory into one preference record per image:

| Export rows | Becomes |
|---|---|
| approved boxes | final boxes, de-duplicated over detection jobs: the SFT target |
| AI box with an approved partner below jitter (`W_2 * zoom_edit < jitter_screen_px`, or `IoU >= jitter_iou` without zoom) | accept: no pair (or **relabel** pair if unambiguous AI class differs) |
| AI box with an approved partner above jitter | **edit** pair (carries `zoom_edit` if logged; also emits a **relabel** pair if unambiguous class changed) |
| AI `fp` | **delete** pair, one per class the AI class covers |
| approved `fn` that no job proposed | **add** pair |
| AI `unresolved` | ignore box |

Optional columns exported by `qgis_annotations` (`viewport_coverage`,
`viewport_coverage_by_service`, `zoom_edit`, `annotator_reliability`,
`annotator_reliability_n`, `model_classes`, `cell_finished`, `annotator_id`,
`annotator_ids`, `service`) are read automatically by `convert_telemetry`:

- `viewport_coverage` (or `unviewed_mask` / `unviewed_polygons`) is rasterized by
  `LoadUnviewedMask` into a binary spatial mask so `RandomFlip` and `PrefRandomRotate`
  transform arbitrary non-rectangular unviewed regions via nearest-neighbor interpolation.
  - The export covers every finished cell whole (`source: cell`, no `max_zoom`), and adds
    the views held while sweeping it on top (`source: viewport`). A trace never takes area
    away.
  - `min_zoom: 0.0` (the default here) trusts the K clears, so a finished cell is viewed
    whole. `min_zoom > 0` keeps only the area actually held on screen at that zoom, and
    leaves untraced cells unviewed. That is stricter, and it masks everything in data
    that has no viewport trace.
  - Dwell is idle-corrected by the export. A break away from the screen does not count
    as looking.
- `services=[...]` narrows the mask to those services' own coverage
  (`viewport_coverage_by_service`, or the dropped cells' rectangles on older exports). A
  cell only another service searched holds approved boxes whose rows were dropped; read
  as viewed, they would train as background.
- `zoom_edit` (`screen-px / image-px`, the highest zoom over the edits that shaped the
  box) drives both screen-pixel $W_2$ jitter filtering (`jitter_screen_px=2.0`) and
  zoom-aware R-NWD `C_pair`.
- `annotator_reliability` scales pair weights (`use_reliability_weight=True`, floor
  `0.1`), shrunk toward the mean by `annotator_reliability_n`
  (`reliability_prior_n=20`). The export leaves it null when one opinion per box was asked
  for.
- `exclude_image_annotators` drops every image anyone listed in `annotator_ids` touched.
- `model_classes` populates `reviewed_classes` for fixed-class detectors even when a class
  has zero instances on an image.
- `cell_finished=False` rows are skipped by default (`finished_only=True`).
- `basename_collisions` in the stats counts images that share a file name and were folded
  into one (`group_by='image_path'` keeps them apart).

What `soda-a-ai-sets.parquet` (SAM 3.1, prompt `vehicle`, 6 tiles) contains: 195 final
boxes, 181 accepts, 15 edits, 37 deleted boxes, 1 ignore box. Things to know before
trusting a result from it:

- `tp_corrected` is mostly "accepted": 181 of 196 only had their class path changed.
- The 8 `fn` rows are boxes one detection job missed and another found. There is no
  human-drawn addition and no relabel in this file. `tools/rlhf/make_proxy_pref.py` makes
  synthetic records with all four pair types to exercise those code paths.
- The AI was not the detector being tuned, so the rejected boxes are off-policy and carry
  no prior index. Point sets come from the reference detector's own outputs.
- Only the prompted classes were reviewed. Records carry `reviewed_classes`; the other
  class channels get no SFT classification gradient on feedback images.
- No viewport, zoom or annotator columns: every pair has exposure weight 1 and pure
  box-adaptive R-NWD scale (`sigma_img = 0`).
- The tiles are SODA-A *val* patches of one scene. Numbers on val are not a measurement.

## How it works

- **Zoom-Aware Rotated NWD (`likelihood.py`).** Each rotated box is modelled as a 2D
  inscribed Gaussian ellipse ($\Sigma = \frac{1}{4} R \operatorname{diag}(w^2, h^2) R^\top$)
  and scored by the exact closed-form 2-Wasserstein distance in `float64`:
  $\log q_\theta(b \mid i) = -W_2(\hat{b}_i, b) / C_{\text{pair}}$, where
  $C_{\text{pair}} = \sqrt{(c_0 \sqrt{w_w h_w})^2 + (2 \sigma_{\text{screen}} / z_{\text{edit}})^2}$.
  This is exact across $\pi/2$ edge swaps, $\pi$ angle wraps, and exact squares, gives
  non-zero gradients on non-overlapping tiny boxes, and halts overshoot past $b_w$ via the
  $W_2$ metric triangle inequality. Legacy Gaussian + von Mises remains available via
  `loc.type: gaussian`.
- **Decoupled Preference Heads (`objectives.py`, `pref_head.py`).**
  - *Edits* are **localization-only** (R-NWD IPO or DPO), preserving QFL score calibration.
  - *Deletions* are **classification-only** (Exact-KL KTO or Paired-BG DPO), eliminating
    repulsive box-sliding reward hacking.
  - *Additions* are **classification-only** (Exact-KL KTO or Paired-BG DPO), preventing
    regression jumps from starving recall gradients while SFT anchors localization.
  - *Relabels* use **exact independent-Bernoulli DPO** ($\Delta = (z_{\text{new}} - z_{\text{old}}) - \text{ref}$),
    restoring symmetric 1:1 push-up / push-down gradients on RTMDet-R's independent sigmoids.
- **Exact-KL KTO (`objectives.py`).** Uses the closed-form per-point Bernoulli KL
  $\operatorname{KL}(\operatorname{Bern}(\sigma(z_\theta)) \| \operatorname{Bern}(\sigma(z_{\text{ref}})))$
  as the KTO reference anchor $z_0$ with zero Monte Carlo variance.
- **R-NWD Frozen Reference Assignment (`assign.py`).** Computes frozen top-k reference
  priors dynamically on the *augmented* image using R-NWD affinity (weighted by reference
  class probability for deletions, excluding approved-box priors) with a guaranteed top-1
  fallback so tiny rotated boxes never collapse to 0 priors.
- **Explicit Unviewed & Ignore Masking (`pref_head.py`, `transforms.py`).** Because
  `DynamicSoftLabelAssigner` ignores `gt_instances_ignore`, `_get_targets_single` zeroes
  `label_weights` at background priors inside both the spatial `unviewed_mask` and
  `KIND_IGNORE` boxes, and scales `KIND_DELETED` background priors by `hard_negative_weight`.
- **Reference model & global BN freeze (`pref_detector.py`).** A copy of neck and head
  from before the fine-tune, outside the module tree (not in optimizer, EMA, or
  checkpoint). All `_BatchNorm` layers stay in `eval()` mode, paired with
  `EMAHook(update_buffers: false)`.

## `model.bbox_head.pref`

| Key | Default | Meaning |
|---|---|---|
| `objective` | `none` | `none`, `rank`, `decoupled`, `dpo`, `ipo`, `kto`, `set_dpo`, `rwr` |
| `edit_loss_type` | `ipo` | `ipo` or `dpo` for edits under `objective: decoupled` |
| `unpaired_loss_type` | `kto` | `kto` or `dpo` for deletions/additions under `objective: decoupled` |
| `beta_loc`, `beta_cls`, `ipo_margin` | `2.0`, `0.3`, `0.5` | separate localization/classification temperatures and decoupled IPO target margin |
| `lambda_edit`, `lambda_cls_pref` | `0.5`, `0.5` | branch weights under `objective: decoupled` |
| `beta`, `loss_weight` | `0.3`, `0.5` | temperature and weight for unified single-objective arms (`dpo`, `ipo`, `kto`, `set_dpo`, `rank`, `rwr`) |
| `rnwd_sft_weight` | `0.0` | auxiliary `(1 - R-NWD)` SFT loss on positive priors (B3: `0.5`) |
| `hard_negative_weight` | `1.0` | background weight inside deleted boxes (B2/B3: `5.0`) |
| `ignore_weight` | `0.0` | background weight inside undecided boxes |
| `distill_weight` | `0.0` | KL to reference outside pair, ignore, and unviewed regions (B3b) |
| `assign_mode`, `max_points`, `affinity_thr` | `rnwd`, `8`, `0.15` | frozen reference point sets (`rnwd` or legacy `assigner`) |
| `decoupled` | `true` | enforce head decoupling (loc-only edits, cls-only deletions/additions, exact Bernoulli relabels) |
| `delete_loc` | `false` | also score localisation of a deleted box (legacy ablation only) |
| `loc` | `type: rnwd, c0: 0.5, sigma_screen: 2.0, s: 0.25, eps: 1e-4` | R-NWD energy (or `type: gaussian` with `alpha, sigma_s, kappa, size_space, huber_delta`) |
| `kto` | `lambda_d: 1, lambda_u: 1, z0: exact_kl, delete_as: undesirable` | KTO options (`z0`: `exact_kl`, `zero`, or `batch_mean`) |
| `rwr` | `num_candidates: 128, num_samples: 4, noise: 0.1, tau: 0.2, iou_thr: 0.3, fp_penalty: 0.5, del_penalty: 1.0, score_weight: 1.0` | R1 |

`PrefRTMDet` takes `ref_ckpt` (`null` snapshots the student at iteration 0 and is refused
on resume) and `freeze_bn`. `PrefDOTADataset` takes `type_weights` to rebalance pair types.

## What the log shows

| Key | Reading |
|---|---|
| `loss_pref_edit`, `loss_pref_cls` | decoupled edit localization and classification preference losses (P0, P1) |
| `loss_pref` | unified preference loss (B4, P2, P3, P4, R1; plus `loss_pref_score` for R1) |
| `loss_sft_rnwd` | auxiliary `(1 - R-NWD)` SFT loss on positive priors (B3) |
| `pref_edit_acc`, `pref_acc` | share of pairs whose preference margin is positive |
| `pref_edit_chosen_drift`, `pref_chosen_drift` | mean log-likelihood change of chosen boxes; persistently negative while accuracy rises indicates likelihood displacement (reduce `lambda_edit` or tighten `ipo_margin`) |
| `pref_kto_kl_z0` | exact closed-form Bernoulli KL anchor tracked by Exact-KL KTO |
| `pref_relabel_acc` | share of relabel pairs with positive exact-Bernoulli margin |
| `pref_pairs` | preference pairs in the batch |
| `loss_distill` | B3b untouched-region KL distillation |

## Tests

```bash
pytest tests/test_rlhf
```
