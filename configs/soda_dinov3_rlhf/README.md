# RLHF / DPO post-training of rotated RTMDet from annotator feedback

Continue training an SFT detector from what annotators did to an AI's boxes: accepted,
moved, deleted, added. The design follows the research note
`DPO Post-Training of Rotated RTMDet from Annotator Edit Telemetry_ Verdict, Formulation, and Build Plan.md`
(repo root); this folder holds one config per arm of its ablation list (section 2.8).

The detector is `configs/soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda.yaml` (frozen
DINOv3 ConvNeXt-T, P2-P5 RTMDet-R). The code is the self-contained package `mmrotate/rlhf/`,
loaded through `custom_imports`; no upstream file is touched.

## Arms

Every arm except B0 starts from the B0 checkpoint and keeps the SFT loss on the approved
boxes (the anchor). They differ only in `model.bbox_head.pref`.

| Arm | Config | What it adds to the SFT anchor | Reference model |
|---|---|---|---|
| B0 | `b0_reference.yaml` | nothing: the plain SFT config, trained on SODA-A train | - |
| B1 | `b1_sft.yaml` | nothing: SFT on the approved boxes, undecided boxes ignored | no |
| B2 | `b2_hardneg.yaml` | deleted AI boxes as upweighted hard negatives | no |
| B3 | `b3_hardneg_distill.yaml` | B2 + KL distillation to the reference on untouched regions | yes |
| B4 | `b4_rank.yaml` | Bradley-Terry ranking: approved boxes outscore deleted boxes | no |
| P1 | `p1_dpo.yaml` | box-level DPO on every pair | yes |
| P2 | `p2_ipo.yaml` | IPO (squared margin with a target) | yes |
| P3 | `p3_kto.yaml` | KTO (unpaired desirable / undesirable boxes) | yes |
| P4 | `p4_set_dpo.yaml` | set-level DPO (one sigmoid per image) | yes |
| R1 | `r1_rwr.yaml` | reward-weighted regression on perturbed candidates | no |

R2 (a learned acceptance model used for rescoring) is not implemented.

## Workflow

```bash
# B0: SFT, the deployed model
python tools/train.py configs/soda_dinov3_rlhf/b0_reference.yaml

# Telemetry -> preference records (needs only pyarrow)
python tools/rlhf/parquet_to_pref.py soda-a-ai-sets.parquet --out data/rlhf/pref.json

# B1 and any RLHF arm: start from B0 and use it as the frozen reference. The configs
# default to work_dirs/b0_reference/epoch_6.pth, where the command above leaves it:
python tools/train.py configs/soda_dinov3_rlhf/b1_sft.yaml
python tools/train.py configs/soda_dinov3_rlhf/p1_dpo.yaml
# ... or name another SFT checkpoint (both keys, they must be the same file):
python tools/train.py configs/soda_dinov3_rlhf/p1_dpo.yaml --cfg-options load_from=$CKPT model.ref_ckpt=$CKPT

# A tuned checkpoint has the parameter names of the plain model: test it with B0's config
python tools/test.py configs/soda_dinov3_rlhf/b0_reference.yaml work_dirs/p1_dpo/iter_2000.pth
```

`_base_/rlhf_common.yaml` holds what the arms share: each batch is half original train
images (plain SFT, against forgetting) and half feedback images, AdamW at 1/10 of the SFT
learning rate, 2000 iterations, fp32, BatchNorm statistics frozen, and validation without
the scene the feedback came from. Paths (`data_root`, the feedback image folder,
`data/rlhf/pref.json`) are set there.

Sweep `pref.beta` over {0.05, 0.1, 0.3, 1.0} and `pref.loss_weight` over {0.1, 0.5, 1.0},
and pick on held-out labels, not on `pref_acc`.

## The telemetry

`tools/rlhf/parquet_to_pref.py` reads the annotation tool's `ai_sets.parquet` (AI boxes
next to approved boxes, per detection job) and writes one record per image:

| Export rows | Becomes |
|---|---|
| approved boxes | final boxes, de-duplicated over detection jobs: the SFT target |
| AI box with an approved partner, IoU >= `--jitter-iou` | accept: no pair |
| AI box with an approved partner, IoU below it | **edit** pair |
| accepted geometry, AI class maps to one other class | **relabel** pair |
| AI `fp` | **delete** pair, one per class the AI class covers |
| approved `fn` that no job proposed | **add** pair |
| AI `unresolved` | ignore box |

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
- No viewport, zoom or annotator columns: every pair has exposure weight 1.
- The tiles are SODA-A *val* patches of one scene. Numbers on val are not a measurement.

## How it works

- **Surrogate likelihood** (`likelihood.py`). At a prior point, `log pi(box, class)` is
  `log sigmoid(z_class)` plus a fixed-scale density on the decoded box (centre, size,
  `cos 2 dtheta`). Scales come from the target box, so normalisers cancel in a log-ratio.
- **Frozen assignment** (`assign.py`). Each pair is scored on a fixed set of points with
  fixed weights, from the head's own assigner run on reference outputs. A deleted box uses
  its points minus those of approved boxes; an edit the union of both sides.
- **Reference model** (`pref_detector.py`). A copy of neck and head from before the
  fine-tune, outside the module tree: not in the optimizer, the EMA or the checkpoint. The
  frozen backbone is shared, so it runs once per batch.
- **Margins.** Deletion: minus the logit shift against the reference. Addition: logit
  shift plus localisation gain. Edit: the predicted-box shift projected on the human's
  edit. Relabel: chosen-class against rejected-class log-probability.

Differences from the note's pseudo-code, each forced by the real head:

- The head predicts `(w, h, theta)` or `(h, w, theta + pi/2)` freely (it is trained with
  a rotated-IoU loss), so the target is written in the form nearest the reference
  prediction before parameters are compared. This replaces the `cos 4 dtheta` special case.
- Predicted sides can be <= 0 (`exp_on_reg: false`), so sizes use a linear residual
  scaled by the target side instead of `log w`. `pref.loc.size_space: log` restores it.
- Residuals beyond 3 scales are linear (`pref.loc.huber_delta`), so a far-off prediction
  does not swamp the margin.
- Point weights are floored (`pref.weight_floor`), and a box with no prior inside it falls
  back to the nearest prior. Otherwise a poor reference gives 0/0 weights.
- The assigner ignores `gt_instances_ignore`; the head instead scales the classification
  weight of background points inside ignore boxes (by 0) and deleted boxes (by
  `hard_negative_weight`).

## `model.bbox_head.pref`

| Key | Default | Meaning |
|---|---|---|
| `objective` | `none` | `none`, `rank`, `dpo`, `ipo`, `kto`, `set_dpo`, `rwr` |
| `beta` | 0.3 | temperature of the paired objectives |
| `loss_weight` | 0.5 | weight of the preference term against the SFT anchor |
| `hard_negative_weight` | 1.0 | background weight inside deleted boxes (B2: 5.0; 0 turns the SFT push off there) |
| `ignore_weight` | 0.0 | background weight inside undecided boxes |
| `distill_weight` | 0.0 | KL to the reference outside pair and ignore boxes (B3) |
| `max_points`, `weight_floor` | 13, 0.1 | frozen point sets |
| `delete_loc` | false | also score the localisation of a deleted box |
| `loc` | `alpha: 0.1, sigma_s: 0.1, kappa: 4.0, size_space: linear, huber_delta: 3.0` | box density |
| `kto` | `lambda_d: 1, lambda_u: 1, z0: zero, delete_as: undesirable` | P3 |
| `rwr` | `num_candidates: 128, num_samples: 4, noise: 0.1, tau: 0.2, iou_thr: 0.3, fp_penalty: 0.5, del_penalty: 1.0, score_weight: 1.0` | R1 |

`PrefRTMDet` takes `ref_ckpt` (the reference checkpoint; `null` snapshots the student at
iteration 0 and is refused on resume) and `freeze_bn`. `PrefDOTADataset` takes
`type_weights` to rebalance pair types.

## What the log shows

| Key | Reading |
|---|---|
| `loss_pref` | the preference term (`loss_pref_score` too for R1) |
| `pref_acc` | share of pairs whose margin is positive: the student prefers the human's way more than the reference does |
| `pref_margin` | mean margin |
| `pref_chosen_drift` | mean log-likelihood change of the chosen boxes. Falling while `pref_acc` rises is likelihood displacement (overshoot): raise the SFT share, lower `beta`, or use P2 |
| `pref_pairs` | pairs in the batch |
| `loss_distill` | B3 |

At iteration 0 the student equals the reference: `pref_margin` is 0 and `loss_pref` is
`loss_weight * log 2` for DPO.

## R1, as implemented

A dense head cannot be sampled like an autoregressive detector, so R1 perturbs the top
pre-NMS candidates (Gaussian noise on the decoded box) and treats the surrogate likelihood
as the policy. Reward `R` = rotated IoU to an approved box of the candidate's class, minus
`fp_penalty` below `iou_thr`, minus `del_penalty` when the candidate matches a deleted
box. The box loss is reward-weighted regression over a candidate's samples; the score
loss is `-sigmoid(z) * R`, the exact expectation of REINFORCE over the emit decision. This
is one concrete reading of the note's one-line R1. Its `loss_pref` can be negative: the
box density is unnormalised (its maximum is `kappa`).

## Trying it on a small machine

`tools/rlhf/smoke_train.py` runs an arm's own config for a few iterations with a
random-init backbone, a local DOTA-format split standing in for the train split, batch 2
and no validation (see `tools/rlhf/README.md`).

What was checked this way, on a 4 GB GPU with random weights (so: that it runs, not that
it helps): B0 and all nine other arms train with finite losses on the real records and on
the synthetic ones; with the preference term alone, `pref_margin` starts at exactly 0 and
`pref_acc` reaches 1.0 on the real pairs within 30 steps, while `pref_chosen_drift` turns
negative, which is the overshoot the SFT anchor is there to stop; a tuned checkpoint
loads strictly into the plain B0 model. Not checked: a full B0, and any accuracy effect.

## Tests

```bash
pytest tests/test_rlhf
```
