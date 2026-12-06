# Assigner advisor: suggest label-assigner hyperparameters without training

`suggest_assigner.py` takes a detector config and suggests hyperparameters for four label assigners of point-prior
heads (RTMDet style):
- DSL;
- NWD-DSL-RKA;
- NWD-RKA;
- FastHungarian.

It needs no training run and no checkpoint, and it works on any dataset the config can load. It reads the training
images through the config's own train pipeline, so boxes are at network-input scale, and builds only the head's
prior generator.

```bash
python tools/assigner_advisor/suggest_assigner.py CONFIG \
    [--num-images 100] [--focus-size '<8'] [--size-edges 8 12 16 32] \
    [--max-starved 0.02] [--max-ignored-per-gt 0] [--allow-nms] \
    [--checkpoint CKPT] [--device cuda] [--out-dir DIR] [--cfg-options ...]
```

**Outputs** (default `work_dirs/assigner_advisor/<config>/`):
- `report.md`: dataset statistics, the suggestion for every knob with its reason, and every candidate's metrics;
- `suggested_assigners.yaml`: one `model.train_cfg.assigner` block per family, to paste with `_delete_: true`;
- `advisor.json`.

`configs/aitod_nwd/README.md` ("Tuning the assigners") walks through a full tuning pass on AI-TOD v2 with this tool,
and checks the suggestions against trained models.

It takes about 10 minutes on a GPU for 100 AI-TOD images. On CPU it is several times slower.

## What it does

1. **Dataset statistics.** It samples training images stratified by object count (dense images are where assigners
   differ) and measures:
   - **object size** `sqrt(w·h)`, which sets the NWD constant `C`;
   - **objects per image** in the train sample and the val annotations, which sets the `test_cfg` caps;
   - **objects with no prior centre inside them**, which DSL can never reach;
   - **objects narrower than the finest stride**.
2. **Predictions.**
   - Prediction-aware assigners (DSL, NWD-DSL-RKA, FastHungarian) need predicted boxes and scores.
   - Without `--checkpoint`, `sim_predictions.py` fabricates them at two training qualities: early (q = 0.3) and late
     (q = 0.8).
   - With `--checkpoint`, a forward pass gives the real ones (through `assigner_probe.collect_samples`).
3. **Sweeps.**
   - Every family starts from a base config and varies one knob at a time. The family the config already trains
     starts from the config's own values; the others start from the data-derived NWD `C` and the assigners'
     defaults. Ties keep the start value, so the advisor never replaces a value you train with, or an established
     default, unless another value measurably wins.
   - The **real registered assigners** run on every image and prediction set.
   - The metrics are those of `tools/assigner_tuning/assigner_probe.py`: starved %, positives/GT, pos IoU,
     coverage, score = coverage × pos IoU, and ignored priors/GT.
4. **Rules** (`rules.py`) pick a value per knob and print why.

## The rules and the evidence behind them

| knob | rule | evidence |
|---|---|---|
| NWD `C` (all NWD assigners) | mean `sqrt(w·h)` of the training objects | NWD paper (Xu et al. 2022). `C` never changes an NWD *ranking*, only absolute values: the RKA ignore band and NWD costs (`tools/assigner_tuning/README.md`, SODA-A sweep). |
| prior box scale (`point_prior_scale`, `rka_prior_scale`) | the config's value if it trains that family, else the assigners' default 4; then swept over 2–8, and kept on a tie | Keeps the NWD ranking on the FPN level that fits the object (SODA-A: scale 2 pushes large objects to fine levels). Scales 2–8 tie on the AI-TOD score, yet a first version that started at a data-derived 3 (`3 × stride 4 ≈` the median object) and kept it on the tie lost 0.4 mAP against A7's 4 (T3, AP_m −3.5). |
| `neg_thr` (NWD-RKA) | **1.01** (no ignore band) unless `--max-ignored-per-gt` allows one. The report prints the band at every threshold. | NWD decays slowly, so at the paper's 0.3 about 28 priors per AI-TOD object are neither positive nor negative and get no loss. Removing the band took NWD-RKA from 16.9 to 18.6 mAP (A4 → A7, `configs/aitod_nwd/README.md`). |
| positives per GT: DSL `topk`, RKA `topk`, `rka_topk` | **never lowered** below the config value; raised only to the smallest value whose starvation in the focus bin is within 0.5 pts of the lowest | The score favours fewer, better positives, but fewer positives train worse. On AI-TOD v2 the score-picked DSL `topk` 5 (default 13) lost 0.5 mAP (T1) and `rka_topk` 1 (default 3) lost 0.9 (T2), `configs/aitod_nwd/README.md`. More candidates help only objects that have none; that shows up as starvation. |
| `candidate_topk` (FastHungarian) | the smallest value whose matching equals the exact dense Hungarian matching for ≥ 99.5% of GTs (images ≤ `--fh-ref-max-gts` GTs) | The repair is exact *on the candidates*, so this is the only approximation. On AI-TOD with real predictions: 16 → 93.8%, 64 → 99.7% (`tools/aitod_nwd/hungarian_benchmark.py`). |
| `match_times` (FastHungarian) | 1, so inference stays NMS-free; with `--allow-nms`, the best score | One positive per GT is what makes NMS unnecessary (OneNet). More positives train more, but duplicates come back. |
| `box_cost`, `soft_center_radius`, `iou_weight`, prior scale, FastHungarian cost weights | among the values within the starvation cap in the focus bin (worst over the prediction sets), the highest mean score. Keep the base value unless another wins by ≥ 0.01. | The probe's procedure (`tools/assigner_tuning/README.md`). On SODA-A, score differences below about 0.01 were ties, and the score ordered four trained CoMer runs the same way as test mAP. |
| `test_cfg.max_per_img`, `nms_pre` | at least 1.2 × the densest image's object count, and 10 × that for `nms_pre` | A cap below the object count silently costs mAP (SODA-A: `nms_pre` 2000 cost DCFL 1.2 mAP). |

The FastHungarian cost weights (`cls_weight`, `box_weight`, `center_weight`) are swept only with `--checkpoint`. The
simulated class scores are a function of the simulated boxes, so they cannot say how much to trust the classifier.

## What the simulation can and cannot tell

The simulated head predicts each prior's nearest object. Its box error grows with distance and level mismatch and
shrinks with training quality, and its score follows box IoU and distance. These are assumptions, not
measurements.

**Reliable** (geometry, same under any plausible predictions):
- which objects have no candidate at all (DSL), and how many positives each assigner gives per object and size;
- the RKA ignore band;
- whether candidate pruning changes the Hungarian matching;
- the test-time caps.

**Indicative:**
- the score differences between prediction-aware settings (DSL `topk`, `iou_weight`, `soft_center_radius`;
  FastHungarian `box_cost`). Check them with `--checkpoint` on a short baseline run when they decide anything.

**Not covered:**
- what an assigner does to the *training dynamics*, e.g. the slow convergence of one-to-one matching;
- the NMS-free behaviour itself;
- anything about the head or the loss.

The score is a screen, not an mAP predictor. Train the suggested config and the current one, and treat a
difference under ±0.3 mAP as a tie.

For a checkpoint-based screen of arbitrary assigner families, and a successive-halving search with short trainings,
see `tools/assigner_tuning/`.

## Tests

```bash
pytest tests/test_tools/test_assigner_advisor.py
```
