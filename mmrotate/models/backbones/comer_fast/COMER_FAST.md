# Fast CoMer: a cheaper training step for the ViT-CoMer adapter

`TimmViTCoMerFast` and `CRADIOv4CoMerFast` are the ViT-CoMer backbones with opt-in switches that cut the cost
of a training step. With default arguments they are identical to `TimmViTCoMer` / `CRADIOv4CoMer` (same
parameters, state dict and outputs; tested).

On C-RADIOv4-H / SO400M the switches that are safe on ViT-S give only 1.2x, because the adapter and the neck run
at the ViT's 1280 / 1152 channels. The **narrow adapter** (`adapter_dim`, [section below](#narrow-adapter-for-c-radiov4-h--so400m-adapter_dim))
runs the whole CNN branch and the neck at 512 channels and makes the C-RADIOv4 step 1.9x faster than the CoMer
low-memory config (1.6x faster than the full-width fast config).

The **Triton configs** (`*-tov-exactvit-triton_*` for ViT-S, `*-narrow512-triton2_*` for SO400M) compute the same model
faster: the ViT-S step takes 17 to 22% less time, and checkpoints load both ways. Timings on Ada and Blackwell, also
against ConvNeXt-T RTMDet and Dynamic DETR, are in
[`TRITON_KERNEL_ANALYSIS.md`, section 6](TRITON_KERNEL_ANALYSIS.md#6-second-round-ada-and-blackwell-vit-s-and-so400m).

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
| `adapter_dim: 512` | the CNN branch, CNN-side interactions and outputs run at 512 channels; the ViT tokens are projected down where they meet them | new | recommended for C-RADIOv4-H / SO400M (1.6x over `fast`), see below |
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
remove neither, so the safe recipe gains only 1.2x here. The narrow adapter of the next section removes the
neck cost and most of the adapter cost.

ViT-H accuracy was not measured: these configs have not been trained. The ViT-S results are the only evidence
for which switches are safe.

## Narrow adapter for C-RADIOv4-H / SO400M (`adapter_dim`)

The adapter and the neck of the full-width model run at the ViT's `embed_dim` (1280 for H, 1152 for SO400M)
over all CNN tokens, which number 5.25x the ViT tokens. `out_channels` only narrows what reaches the neck.
`adapter_dim: d` narrows the adapter itself:

- the SPM, the level embeddings, the MRFPs, `CTI_toC`, the extra CTIs and the output norms are built at `d`
  channels (the parent backbone builds them, with its own defaults, at `d` instead of `embed_dim`);
- the ViT tokens are projected to `d` channels by one `nn.Linear(embed_dim, d)` at the patch embedding and one
  after every interaction stage (`vit_down`, 5 layers, on ViT tokens only). The projection after stage i
  feeds that stage's `CTI_toC` and extra CTIs, the `c2 + x` of stage i+1 and, after the last stage,
  `add_vit_feature`;
- the CNN -> ViT injection (`InjectorToV`, so `tov_query: vit` is required) keeps queries and output at the
  ViT width and reads `d`-channel values (`value_proj: d -> d * deform_ratio`). Its gate starts at 0, so
  the frozen ViT is untouched at initialisation;
- the frozen ViT itself is unchanged. The neck gets `d` channels at every level, so a plain `CSPNeXtPAFPN`
  replaces the checkpointed one.

ViTDet does the same at the end of the ViT: its simple feature pyramid projects ViT-H's 1280 channels to 256
before the FPN.

### Speed

One RTX 3090 (24 GB), 2 x 1024², synthetic batches with 200 GTs per image, bf16, random weights
(`tools/comer_fast/profile_step.py`). Every row is the `fast` config (`tov-exactvit` recipe, adapter and ViT
checkpoints, 4 extra CTIs) with the change in the first column; `outproj` keeps the adapter at full width and
projects the four outputs to `d` channels (`out_channels: [d, d, d, d]`). The width sweep runs from the
generated configs in `work_dirs/comer_fast/sweep/` (see Reproduce); the configs in `configs/comer_fast/` are
`narrow512`, `narrow384` and `outproj512` for both models.

| C-RADIOv4-H | s/step | speed-up | peak GB | trainable M |
|---|---:|---:|---:|---:|
| CoMer low-memory config (`configs/cradio`) | 2.91 | 1.0x | 19.9 | 224 |
| `fast` (full width) | 2.54 | 1.15x | 17.4 | 221 |
| `fast-slim` (256 / 512 at stride 4 / 8, 1 extra CTI) | 1.68 | 1.73x | 14.5 | 123 |
| `outproj` 768 / 512 / 384 / 256 | 2.05 / 1.89 / 1.85 / 1.80 | 1.42x / 1.54x / 1.57x / 1.62x | 18.7 / 15.3 / 14.7 / 13.0 | 120 / 84 / 71 / 61 |
| `narrow` 768 | 1.81 | 1.61x | 17.5 | 94 |
| **`narrow` 512** | **1.56** | **1.86x** | 13.6 | 49 |
| `narrow` 384 | 1.48 | 1.97x | 11.7 | 32 |
| `narrow` 256 | 1.38 | 2.11x | 9.9 | 18 |

| C-RADIOv4-SO400M | s/step | speed-up | peak GB | trainable M |
|---|---:|---:|---:|---:|
| CoMer low-memory config | 2.56 | 1.0x | 16.9 | 184 |
| `fast` (full width, `cradiov4-so400m-comer-fast_...`) | 2.19 | 1.17x | 14.7 | 181 |
| `outproj` 768 / 512 / 384 / 256 | 1.79 / 1.63 / 1.59 / 1.54 | 1.43x / 1.57x / 1.61x / 1.66x | 17.2 / 15.1 / 13.1 / 10.6 | 111 / 76 / 63 / 53 |
| `narrow` 768 | 1.60 | 1.60x | 16.3 | 93 |
| **`narrow` 512** | **1.35** | **1.90x** | 12.4 | 49 |
| `narrow` 384 | 1.25 | 2.04x | 11.1 | 31 |
| `narrow` 256 | 1.16 | 2.21x | 8.7 | 18 |

The 3090 gives the same ratio for `fast` over the low-memory config as the RTX 6000 Ada table above (1.15x
against 1.2x). Where the time goes, H, GPU ms per step:

| ms per step | `fast` | `outproj` 512 | `narrow` 512 |
|---|---:|---:|---:|
| ViT blocks (forward + recompute + backward) | 1016 | 1024 | 1023 |
| adapter (SPM, MRFP, CTIs) | 522 | 511 | 207 |
| other backbone (projections, pyramid) | 71 | 43 | 26 |
| neck | 784 | 142 | 142 |
| head, assignment, loss, optimiser, EMA | 167 | 148 | 143 |
| **GPU total** | **2560** | **1869** | **1542** |

- Projecting the outputs removes the neck cost (784 -> 142 ms) and nothing else. Narrowing the adapter as well
  removes 60% of the adapter cost on top, at the same neck width: `narrow` is 0.3 s per step faster than
  `outproj` at every width and has 40% of its trainable parameters.
- At 512 the frozen ViT is two thirds of the step. Below 512 there is little left to save: 512 -> 256 gains
  0.18 s (H), against 0.98 s for 1280 -> 512.
- The adapter checkpoints are now cheap: `narrow` 512 without them (`with_cp: false`) is 1.56 s instead of
  1.60 s in the same run, at 18.2 GB instead of 14.6 GB. The remaining levers are in the ViT: its checkpoint
  recompute (240 ms; `vit_with_cp: false` where memory allows) and injection at stages 3-4 only (no backward
  through the early blocks), both untested with the narrow adapter.

### How many channels the ViT tokens need

PCA of the frozen ViT's spatial tokens at the points where `vit_down` projects them: 200 random 1024² DOTA
crops (819k tokens per point), real C-RADIOv4 weights (`tools/comer_fast/feature_rank.py`). Fraction of the
token variance kept by the best rank-`d` linear projection; "std." standardises every channel first, so a few
large-norm channels cannot dominate.

| C-RADIOv4-H, % variance | d = 128 | 256 | 384 | 512 | 768 |
|---|---:|---:|---:|---:|---:|
| patch embedding | 96.2 | 99.8 | 99.9 | 99.9 | 100.0 |
| stage 1 (block 7) | 69.6 | 81.0 | 87.4 | 91.5 | 96.3 |
| stage 2 (block 15) | 74.0 | 83.4 | 88.5 | 91.9 | 96.2 |
| stage 3 (block 23) | 77.0 | 86.9 | 91.7 | 94.4 | 97.5 |
| stage 4 (block 31), feeds the outputs | 81.9 | 90.8 | 94.5 | **96.5** | 98.6 |
| stage 4, std. | 78.0 | 88.7 | 93.3 | 95.7 | 98.3 |

| C-RADIOv4-SO400M, % variance | d = 128 | 256 | 384 | 512 | 768 |
|---|---:|---:|---:|---:|---:|
| patch embedding | 96.2 | 99.9 | 100.0 | 100.0 | 100.0 |
| stage 1 (block 6) | 70.7 | 81.9 | 88.2 | 92.3 | 97.1 |
| stage 2 (block 13) | 76.8 | 85.9 | 90.6 | 93.7 | 97.4 |
| stage 3 (block 20) | 79.0 | 88.3 | 92.7 | 95.2 | 98.1 |
| stage 4 (block 26), feeds the outputs | 89.3 | 94.9 | 97.1 | **98.3** | 99.4 |
| stage 4, std. | 80.1 | 90.4 | 94.6 | 96.8 | 98.9 |

The last-stage tokens, which reach every output level, keep 96-98% of their variance at 512 channels and
fall below 95% at 384 (H) and 256 (both). The middle-stage tokens are spread over more directions (about 92%
at 512), but they only feed the CNN branch through `CTI_toC`. PCA keeps the most variance, not the most
detection information, and the learned projection is trained for the task, so this is a proxy, not a bound.

### Accuracy proxy: ViT-S with a narrow adapter

Not measured yet. `tools/comer_fast/run_narrow_proxy.sh` trains the ViT-S stand-ins on SODA-A (6 epochs,
seed 0, NWD-DSL-RKA, `deform_ratio` 0.5): the full-width `tov-exactvit` recipe and the adapter narrowed from
384 to 192 (2x, like 1280 -> 640) and to 128 (3x, like 1280 -> ~430), against the full CoMer reference
`work_dirs/vits-dinov3-comer_rtmdet-p2-nwd-dsl-rka-6e-soda` (val subset 38.8 at epoch 6). That reference was
trained with `deform_ratio` 0.5 although its config file says 1.0; test it with
`--cfg-options model.backbone.deform_ratio=0.5`.

Speed of the proxy configs (one RTX 3090, 8 x 800², synthetic batches):

| ViT-S, NWD-DSL-RKA, `deform_ratio` 0.5 | s/step | speed-up | peak GB | trainable M |
|---|---:|---:|---:|---:|
| CoMer reference (`configs/soda_dinov3`) | 1.145 | 1.0x | 13.7 | 18.3 |
| `tov-exactvit` (full width) | 0.746 | 1.53x | 21.2 | 18.0 |
| `tov-exactvit-narrow192` | 0.568 | 2.02x | 13.9 | 7.1 |
| `tov-exactvit-narrow128` | 0.500 | 2.29x | 11.4 | 4.5 |

### Triton adapter on the full-width ViT-S

`triton_adapter: true` ([TRITON_KERNEL_ANALYSIS.md](TRITON_KERNEL_ANALYSIS.md)) was built for the narrow C-RADIOv4
adapter. It also runs on the full-width ViT-S CoMer (384 channels, 6 heads), with the same parameters and with outputs
and gradients as close to fp32 as PyTorch's (`test_adapter_triton_full_width.py`). The gain there is small:

| RTX 3090, 8 x 800², synthetic, lean Dynamic DETR config | s/step | peak GB |
|---|---:|---:|
| PyTorch adapter, `with_cp: false` | 0.760 | 21.9 |
| `triton_adapter`, `with_cp: false` | 0.731 | 21.9 |
| `triton_adapter`, `with_cp: true` | 0.773 | 15.2 |

Config: `configs/dynamic_detr/vits-dinov3-comer-fast_dynamic-detr-noenc-lean-q1000-rio-6e-soda.yaml`. `triton_vit` does
nothing on timm ViTs: it only replaces the C-RADIO `Block`.

### Recommendation

Provisional, until the ViT-S proxy is trained: **`adapter_dim: 512`** for both C-RADIOv4-H and SO400M
(`cradiov4-{h,so400m}-comer-fast-narrow512_...`). It is the knee of the speed curve (1.86x / 1.90x over the
low-memory config, and narrower widths save at most 0.2 s more), the last-stage ViT tokens keep 96-98% of
their variance at that width, and 512 channels stay above the neck's 256-channel output. Use 384
(`narrow384`) only if the proxy shows the narrower adapter costing nothing; prefer the narrow adapter over
`outproj` at any width, since it is faster for the same neck input. The accuracy of the C-RADIOv4 narrow
configs themselves has not been measured.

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

# narrow adapter: speed of one width (here d = 256: 8 heads keep 16 value channels per head)
python tools/comer_fast/profile_step.py \
    configs/comer_fast/cradiov4-h-comer-fast-narrow512_rtmdet-p2-nwd-dsl-rka-3x-dota_ms.yaml \
    --batch 2 --size 1024 --num-gts 200 --no-attribution --cfg-options model.backbone.adapter_dim=256 \
    model.backbone.deform_num_heads=8 'model.neck.in_channels=[256,256,256,256]'
# (outproj: start from ...-outproj512_... and set model.backbone.out_channels and model.neck.in_channels)
# PCA of the frozen ViT tokens
python tools/comer_fast/feature_rank.py /mnt/4TB/weights/nvidia/C-RADIOv4-H --arch vit_h \
    --images /mnt/4TB/Datasets/dota/images/images --crops 200 --out work_dirs/comer_fast/rank_h.json
# ViT-S / SODA-A accuracy proxy (reference test, 3 trainings, false alarms)
tools/comer_fast/run_narrow_proxy.sh
```
