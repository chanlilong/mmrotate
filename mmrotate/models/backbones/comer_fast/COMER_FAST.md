# Fast CoMer: a cheaper training step for the ViT-CoMer adapter

`TimmViTCoMerFast` and `CRADIOv4CoMerFast` are the ViT-CoMer backbones with opt-in switches that cut the cost
of a training step. With default arguments they are identical to `TimmViTCoMer` / `CRADIOv4CoMer` (same
parameters, state dict and outputs; tested).

## Result

The target was a 10x faster training step. That is not reachable: the parts of the step that are not the
adapter (ViT forward, neck, head, assignment, loss, optimiser) already take a quarter of the ViT-S step and a
fifth of the ViT-H step. What was reached, on DINOv3 ViT-S / SODA-A (6 epochs, seed 0, test split, one RTX 6000 Ada):

| config (`configs/comer_fast/vits-dinov3-comer-fast-*`) | train img/s | speed-up | test mAP | change |
|---|---:|---:|---:|---:|
| CoMer baseline (`configs/soda_dinov3`) | 9.4 | 1.0x | 38.4 | |
| **`tov-exactvit`** | 16.7 | **1.8x** | **38.1** | -0.3 |
| `lite-exactvit` | 19.8 | 2.1x | 37.6 | -0.8 |
| `slim-exactvit` | 23.6 | 2.5x | 35.1 | -3.3 |
| `ste` (straight-through ViT backward) | 12.6 | 1.3x | 33.8 | -4.6 |
| `slim` (straight-through) | 26.5 | 2.8x | 29.3 | -9.1 |
| CoMer without injection | 12.7 | 1.4x | 37.0 | -1.4 |
| frozen ConvNeXt-T | 46.7 | 5.0x | 36.0 | -2.4 |
| frozen ViTDet | 31.1 | 3.3x | 17.4 | -21.0 |

- `tov-exactvit` is the recommended config: 1.8x faster for 0.3 mAP (39.1 against 39.0 on the validation subset),
  and it keeps CoMer's low false-alarm rate (table at the end).
- `lite-exactvit` trades 0.8 mAP for 2.1x. It still beats CoMer without injection and ConvNeXt-T.
- Narrowing the neck inputs (`slim`) and the straight-through ViT backward both cost more accuracy than they
  are worth. The straight-through model is worse than CoMer without any injection.

The seed-to-seed spread of this benchmark is about +/- 0.1 mAP (two-seed repeats in `configs/soda_dinov3`).
Each fast config was trained once.

## Why frozen ViTDet is so much faster than CoMer on the same frozen ViT

GPU time of one training step, split per module into forward, checkpoint recompute and backward
(`tools/comer_fast/profile_step.py`, synthetic batches, bf16, RTX 6000 Ada):

| ms per step | ViT-S CoMer (8 x 800²) | ViT-S frozen ViTDet | ViT-H CoMer low-memory (4 x 1024²) | ViT-H frozen ViTDet |
|---|---:|---:|---:|---:|
| ViT blocks: forward | 23 | 22 | 278 | 278 |
| ViT blocks: recompute + backward | 56 | 0 | 700 | 0 |
| adapter (SPM, MRFP, CTIs) | 483 | - | 1350 | - |
| other backbone (projections, pyramid) | 32 | 43 | 107 | 1 |
| neck | 92 | 67 | 840 | 56 |
| head, assignment, loss, optimiser, EMA | 107 | 104 | 184 | 224 |
| **wall time per step** | **0.95 s** | **0.39 s** | **3.55 s** | **0.65 s** |

Three things make the difference:

1. **The frozen ViT is not free in CoMer.** `CTI_toV` writes trainable features into the ViT tokens, so the
   gradient has to flow back through every later ViT block. ViTDet runs the ViT once under `no_grad`; CoMer pays
   forward + checkpoint recompute + backward, 3.5x the forward on ViT-H.
2. **The adapter is the largest part**, not the ViT: 12 multi-scale deformable attentions with their LayerNorms
   and ConvFFNs over all CNN tokens (5.25x the ViT token count), each paid as forward, recompute and backward
   when checkpointed.
3. **The neck gets `embed_dim` channels at stride 4 and 8.** On ViT-H that is 1280 channels on a 256² map: the
   neck alone costs more than the whole frozen-ViTDet step.

The operator profile is flat. The fused Triton deformable-attention kernels are already about 3% of the step, so
faster kernels cannot deliver a large factor; the cost is in how many tokens and channels the modules run on.

### The ceiling

Replacing the whole backbone by constant features leaves the floor of the step:

| | step | floor (stub backbone) | + ViT forward | ceiling |
|---|---:|---:|---:|---:|
| ViT-S CoMer, 8 x 800² | 0.95 s | 0.30 s (0.22 s with the exact drop-ins below) | 0.24 s | 4x |
| ViT-H CoMer low-memory, 4 x 1024² | 3.55 s | 1.15 s (0.38 s with a ViTDet-sized neck) | 0.65 s | 5.5x |

A 10x step would have to be faster than frozen ConvNeXt-T (ViT-S) or frozen ViTDet (ViT-H) with the same head.

## The switches

| switch | what it does | state dict | verdict |
|---|---|---|---|
| `with_cp: false`, `vit_with_cp: false` | no gradient checkpointing (existing arguments) | same | exact; use when memory allows |
| `amp_tokens: true` | adapter LayerNorms and token streams stay in the autocast dtype instead of fp32 | same | kept |
| `dedup_norm: true` | one LayerNorm per attention input instead of two (as in `comer_lite`) | same keys | kept |
| `tov_query: vit` | the CNN -> ViT injection is queried by the ViT tokens over the CNN pyramid (`InjectorToV`) instead of by all CNN tokens: 5.25x fewer queries, no ConvFFN | new | kept |
| `extra_num: 1`, `deform_ratio: 0.5` | existing arguments | new | -0.8 mAP for +17% speed |
| `out_channels: [...]` | narrower stride 4 / 8 outputs into the neck | new | -2.5 mAP on ViT-S; untested on ViT-H, where it matters most for speed |
| `vit_backward: identity` | the frozen ViT blocks run under `no_grad` and pass the gradient straight through | same | **do not use**, see below |

Outside the backbone the fast configs use three exact drop-ins that already existed or are new here:
`ChunkedDynamicSoftLabelAssigner`, `FastTargetsRotatedRTMDetSepBNHead` and the new
`MergedGroupsOptimWrapperConstructor`. mmengine's default constructor makes one optimiser group per parameter
(567 for this model), and AdamW's Python loop over them took 76 ms per step; the merged constructor makes one
group per (lr, weight decay) pair with the same update. It needs
`custom_imports: {imports: [mmrotate.engine.optimizers]}` in the config.

## Speed ladder

ViT-S, 8 x 800², synthetic batches, RTX 6000 Ada (real SODA-A batches in the result table above):

| config | s/step | peak GB |
|---|---:|---:|
| CoMer baseline (checkpointed) | 0.950 | 13.8 |
| `ste`: straight-through, no checkpoints, exact drop-ins | 0.689 | 26.9 |
| `amp`: + `amp_tokens`, `dedup_norm` | 0.551 | 21.1 |
| `tov`: + `tov_query: vit` | 0.507 | 19.5 |
| `slim`: + `extra_num: 1`, `deform_ratio: 0.5`, 128 / 256-channel outputs | 0.347 | 12.7 |
| `tov-exactvit` | 0.526 | 22.0 |
| `slim-exactvit` | 0.393 | 15.3 |
| frozen ViTDet | 0.392 | 7.9 |
| frozen ConvNeXt-T | 0.290 | 4.8 |

On ViT-S the exact ViT backward costs only 0.02-0.05 s per step, so there is nothing to gain from approximating
it. The fast configs trade memory for speed by dropping the checkpoints (22 GB against 14 GB at batch 8).

C-RADIOv4-H, 4 x 1024², synthetic batches with 200 GTs per image, RTX 6000 Ada:

| config (`configs/comer_fast/cradiov4-h-comer-fast*`) | s/step | speed-up | peak GB |
|---|---:|---:|---:|
| CoMer low-memory config (`configs/cradio`) | 3.50 | 1.0x | 33.1 |
| `fast` (the `tov-exactvit` recipe, checkpoints kept) | 2.89 | 1.2x | 28.3 |
| `fast-lite` (+ `extra_num: 1`) | 2.68 | 1.3x | 30.1 |
| `fast-lite` with `with_cp: false` | 2.58 | 1.4x | 39.7 |
| `fast-slim` (+ 256 / 512-channel stride 4 / 8 outputs, plain neck) | 1.93 | 1.8x | 23.6 |
| `fast-slim` with `with_cp: false` | 1.83 | 1.9x | 36.0 |
| `fast-slim` with `vit_with_cp: false` | 1.68 | 2.1x | 38.4 |
| `fast-slim` with `vit_with_cp: false` and injection at stages 3-4 only | 1.35 | 2.6x | 29.0 |
| `fast-slim` with straight-through ViT backward (do not use) | 1.18 | 3.0x | 20.9 |
| frozen ViTDet-H | 0.65 | 5.5x | 11.8 |

Without any checkpointing all three configs run out of memory at batch 4 on the 46 GB card. On ViT-H the two
large costs are the ViT backward and the 1280-channel neck inputs. The switches that kept the accuracy on ViT-S
remove neither, so the safe recipe gains only 1.2x here; the larger factors need the narrower neck inputs, whose
accuracy cost on ViT-H is unknown (on ViT-S, where the cut was from 384 to 128 / 256 channels, it was 2.5 mAP).

ViT-H accuracy was not measured: these configs have not been trained. The ViT-S results are the only evidence
for which switches are safe.

## The straight-through ViT backward does not work

The idea: the frozen ViT blocks are residual, so run them under `no_grad` and pass the gradient through as
identity. That removes the ViT recompute and backward (20% of the ViT-H step) and keeps the forward pass and the
state dict unchanged.

Gradient of the straight-through backward against the exact one, per parameter group, at the trained baseline
weights (`tools/comer_fast/grad_fidelity.py`, real SODA-A batches):

| group | cosine | norm ratio |
|---|---:|---:|
| `CTI_toV` stage 1 / 2 / 3 / 4 | 0.02 / 0.04 / 0.05 / 0.15 | 0.10 / 0.07 / 0.06 / 0.08 |
| MRFP stage 1 / 2 / 3 / 4 | 0.55 / 0.62 / 0.72 / 0.80 | |
| `CTI_toC` stage 1 / 2 / 3 / 4 | 0.70 / 0.89 / 0.95 / 1.00 | |
| SPM | 0.86 | 0.94 |
| extra CTIs, neck, head | 1.00 | 1.00 |

The injection modules get a gradient that is nearly orthogonal to the true one and a tenth of its size: what the
ViT blocks do with an injected feature is exactly the part the identity Jacobian drops. Keeping the last block
of each stage exact (`vit_exact_last: 1`) raises the cosines only to 0.05-0.37. Training confirms it: 33.8 mAP,
below the 37.0 of CoMer without injection, so the injection trained this way hurts. The switch stays in the code
as a documented negative result.

## Also tried and dropped

- **Coarse CNN self-attention** (only the stride 16 / 32 tokens as queries, stride 8 updated by upsampling):
  slower on both models (ViT-S 447 -> 462 ms GPU time), because the extra upsample and ConvFFN work outweighs
  the saved queries. Removed from the code.
- **More Triton kernels for the backward pass**: the deformable-attention kernels are about 3% of the step, and
  no other single operator is above a few percent.
- **Injection at the last stages only** (`use_CTI_toV: [false, false, true, true]`): on ViT-H the slim model goes
  from 1.68 to 1.35 s per step, because the early ViT blocks then need no backward. Speed only; not trained.

## SODA-A results in full

Test split, AP x 100, and false alarms per 800² patch at 70% recall (`tools/soda_dinov3/false_alarms.py`):

| run | mAP | AP50 | AP75 | AP_eS | AP_rS | AP_gS | AP_N | FPPI at R 0.7 | max F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CoMer baseline | 38.4 | 77.3 | 33.3 | 13.4 | 29.7 | 47.7 | 41.7 | 1.40 | 79.4 |
| `tov-exactvit` | 38.1 | 77.0 | 32.9 | 12.8 | 29.0 | 48.0 | 40.6 | 1.50 | 79.2 |
| `lite-exactvit` | 37.6 | 76.4 | 32.2 | 12.6 | 28.7 | 47.3 | 41.0 | 1.51 | 79.0 |
| `slim-exactvit` | 35.1 | 74.1 | 27.5 | 11.0 | 26.4 | 44.7 | 38.0 | 1.94 | 77.3 |
| `ste` | 33.8 | 69.3 | 28.1 | 10.1 | 26.4 | 40.5 | 35.3 | 2.93 | 74.7 |
| `slim` (straight-through) | 29.3 | 62.6 | 22.7 | 8.1 | 21.8 | 33.8 | 31.4 | 5.26 | 70.8 |
| CoMer without injection | 37.0 | 75.5 | 31.5 | 11.9 | 28.4 | 44.1 | 40.2 | 2.22 | 76.5 |
| frozen ConvNeXt-T | 36.1 | 73.8 | 30.5 | 11.8 | 28.1 | 44.2 | 38.6 | 2.76 | 75.1 |

Validation-subset mAP per epoch: baseline 17.5 / 27.0 / 33.6 / 37.1 / 38.4 / 39.0, `tov-exactvit`
17.6 / 24.3 / 33.5 / 38.2 / 39.1 / 39.1. The `amp` and `tov` configs (straight-through) were not trained.

The fast runs used a SODA-A split rebuilt from the raw data with `tools/data/soda_a`; the baseline checkpoint
re-tested on it gives the same 38.4 mAP. The `tov-exactvit` and `slim` trainings were interrupted by a
dataloader shared-memory error on the node and resumed from their last epoch checkpoint.

## Reproduce

```bash
# per-module forward / recompute / backward attribution, and the floor
python tools/comer_fast/profile_step.py CONFIG [CONFIG ...] --batch 8 --size 800 --out work_dirs/comer_fast/p.json
python tools/comer_fast/profile_step.py CONFIG --stub-backbone --batch 8 --size 800
# straight-through against exact gradient
python tools/comer_fast/grad_fidelity.py CONFIG --checkpoint epoch_6.pth --data-root DATA_ROOT
# train / test
python tools/train.py configs/comer_fast/vits-dinov3-comer-fast-tov-exactvit_rtmdet-p2-6e-soda.yaml
pytest tests/test_models/test_backbones/test_comer_fast.py tests/test_engine/test_optimizers
```
