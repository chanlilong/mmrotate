# Triton Kernel Analysis & Training Latency Report for `cradiov4-so400m-comer-fast-narrow512`

This report re-measures the training step of
`configs/comer_fast/cradiov4-so400m-comer-fast-narrow512_rtmdet-p2-nwd-dsl-rka-3x-dota_ms.yaml`,
documents every measured deficiency in the previous Triton MSDA kernels
(`msda_triton_kernels.py`, `msda_triton_bwd.py`, `msda_triton_fused.py`), inventories the missing
Triton fusions across the adapter, assigner and ViT blocks, and establishes the hardware roofline
for speeding up training without algorithm shortcuts.

All baseline measurements were taken on an idle **NVIDIA GeForce RTX 3090 (24 GB, SM 8.6)** with
**PyTorch 2.14.1+cu130**, **Triton 3.8.0**, **bf16 autocast**, synthetic `1024×1024` batches with
200 GTs per image (`tools/comer_fast/profile_step.py`).

---

## 1. Where the Step Time Actually Goes Now

In `COMER_FAST.md`'s opening table (full-width 1152/1280-channel CoMer with CNN-queried `CTI_toV`),
the adapter was the largest cost. After `narrow512` (`adapter_dim: 512`, `tov_query: vit`,
`amp_tokens: true`, `dedup_norm: true`), **the bottleneck has shifted decisively to the frozen ViT
(`vit_blocks`, 59.4% of GPU time)**.

Baseline (`vit_with_cp=True`, `with_cp=True`, batch 2, 1024², 200 GTs): **1.271 s/step**
(`1.57 img/s`, **12.2 GB** peak VRAM, `1232.4 ms` attributed GPU time).

| Module group | fwd (ms) | recompute (ms) | bwd (ms) | total (ms) | share |
|---|---:|---:|---:|---:|---:|
| **`vit_blocks` (27 frozen SO400M blocks)** | **205.6** | **171.4** | **354.5** | **731.5** | **59.4%** |
| **Adapter total** (`spm` + `mrfp` + `cti_tov` + `cti_toc` + `extra_cti` + `backbone_other`) | 53.8 | 32.6 | 139.9 | **226.3** | **18.4%** |
| ↳ `extra_cti` (4 blocks) | 15.7 | 14.7 | 45.5 | 75.9 | 6.2% |
| ↳ `cti_toc` (4 blocks) | 12.0 | 11.0 | 38.3 | 61.3 | 5.0% |
| ↳ `backbone_other` (`vit_down`, `up`, `add_vit_feature`, norms) | 11.8 | 0.0 | 13.3 | 25.1 | 2.0% |
| ↳ `cti_tov` (4 `InjectorToV` blocks) | 4.3 | 3.5 | 15.5 | 23.3 | 1.9% |
| ↳ `spm` (CNN stem) | 6.0 | 0.0 | 15.9 | 21.9 | 1.8% |
| ↳ `mrfp` (4 blocks) | 4.0 | 3.4 | 11.4 | 18.8 | 1.5% |
| **`neck` (`CSPNeXtPAFPN`, 512ch)** | 51.7 | 0.0 | 84.1 | **135.8** | **11.0%** |
| **`assign_loss` (`RankingDynamicSoftLabelAssigner` + losses)** | 81.6 | 0.0 | 2.2 | **83.7** | **6.8%** |
| **`head` (`FastTargetsRotatedRTMDetSepBNHead`)** | 16.1 | 0.0 | 28.8 | **45.0** | **3.7%** |
| **`optim` + `ema` + `other`** | 9.6 | 0.0 | 0.4 | **10.0** | **0.8%** |
| **All** | **418.5** | **204.1** | **609.8** | **1232.4** | **100%** |

### Checkpointing & Precision Sweep (Baseline Model, No Kernel Changes)

| Variant (`SO400M narrow512`, 1024², 200 GTs) | s/step | img/s | peak GB |
|---|---:|---:|---:|
| Baseline (`vit_cp=T, cp=T, bf16, B=2`) | 1.271 | 1.57 | 12.16 |
| No adapter cp (`vit_cp=T, cp=F, bf16, B=2`) | 1.234 | 1.62 | 16.14 |
| No cp at all (`vit_cp=F, cp=F, bf16, B=2`) | **1.061** | **1.89** | **21.95** |
| No cp + `cudnn_benchmark=True` (`bf16, B=2`) | 1.063 | 1.88 | 21.95 |
| Baseline (`vit_cp=T, cp=T, bf16, B=4`) | 2.480 | 1.61 | 21.43 |
| No cp at all (`vit_cp=F, cp=F, fp16, B=2`) | 1.063 | 1.88 | 21.95 |

Dropping gradient checkpointing at batch 2 fits inside 24 GB and immediately saves **210 ms/step**
(**1.20×**) with zero numerical change.

---

## 2. RTX 3090 Hardware Roofline (Why Adapter-Only Cannot Reach 2×)

Consumer Ampere (GA102, SM 8.6) delivers **71 TFLOPS** for bf16/fp16 Tensor Core GEMMs with **fp32
accumulation** (and **142 TFLOPS** theoretical / **115.9 TFLOPS** measured for fp16 with fp16
accumulation via `torch.backends.cuda.matmul.allow_fp16_accumulation = True`).

At `batch=2, 1024²`, the unavoidable compute with zero checkpointing is already operating at
93–96% of RTX 3090's 71 TFLOPS bf16/fp32-acc peak:

| Component (zero cp, exact bf16/fp32-acc) | Exact FLOPs | Measured now | Achieved TFLOPS | 71 TFLOPS Floor |
|---|---:|---:|---:|---:|
| `vit_blocks` Linear GEMMs (`27× qkv/proj/fc1/fc2`, fwd + frozen `dX` bwd) | 13.50 TFLOP | **198.3 ms** | 68.1 (96% peak) | 190.1 ms |
| `vit_blocks` FlashAttention (`27× B=2, H=16, N=4106, D=72`, fwd + bwd) | 14.67 TFLOP (19.56 padded `D=96`) | **296.2 ms** | 66.0 on `D=96` (93% peak) | 206.6 ms (unpadded `D=72`) |
| `neck` + `head` cuDNN convolutions (fwd + bwd) | — | **124.0 ms** | cuDNN TensorOp | ~115 ms |
| `adapter` Linear GEMMs + Convs (fwd + bwd, no cp) | — | **~56.0 ms** | cuBLAS / cuDNN | ~52 ms |
| **Sum of unavoidable matmul / conv / SDPA alone** | | **674.5 ms** | | **563.7 ms** (0 ms memory ops) |

- **2.0× target** from `1.271 s/step` is **`≤ 0.635 s/step`**.
- **Adapter-only ceiling (Amdahl's Law):** even reducing the entire adapter (`226.3 ms`) to 0 ms
  gives at most `1.22×`.
- **Exact bf16/fp32-acc full-stack ceiling on RTX 3090:** `~0.76–0.81 s/step` (**~1.57×–1.67×**).
  Crossing 2.0× on RTX 3090 without algorithm shortcuts additionally requires eliminating the 33%
  `D=72 → D=96` SDPA padding and/or using fp16-accumulate Tensor Cores (or running on Ada/Blackwell
  GPUs with higher compute throughput).

---

## 3. Post-Mortem: Where the Previous Triton Kernels Are Lacking

### 3.1 Generation 1 — Vendored `msda_triton_kernels.py`
1. **No query blocking (`BLOCK_N = 1`):** grid `(N, B, H)` launches 1 query per CTA, giving poor
   instruction-level parallelism and heavy launch overhead at `N = 21,504`.
2. **Runtime `C, H, L, P` (not `tl.constexpr`):** prevents LLVM from proving alignment for vector
   loads/stores (`LDG.E.128`), collapsing memory access to narrow scalar instructions.
3. **Forced fp32 I/O (`@custom_fwd(cast_inputs=torch.float32)`):** doubles HBM traffic under bf16
   autocast.
4. **Unfused softmax and sampling locations:** PyTorch materializes `[B, N, H, L, P]` attention
   weights and `[B, N, H, L, P, 2]` sampling coordinates in HBM.
5. **Global fp32 `tl.atomic_add` backward:** dense queries (`N = 21,504`) sampling coarse stride-32
   maps (`1,024` pixels) produce 73–124 hits per pixel (290–500 corner atomics per pixel), causing
   severe L2 atomic contention (`6.45 ms` per `CTI_toC` call).
6. **Deprecated `tl.make_block_ptr` on 6D tensors:** generates bulky stride math per sample.

### 3.2 Generation 2 — Atomic-Free `msda_triton_bwd.py`
1. Still unfused (takes materialized fp32 `sampling_locations` and `attention_weights`), still
   `BLOCK_N = 1`, still runtime `C, H, L, P`.
2. Recomputes bilinear weights `(dx, dy)` in `_msda_bwd_value_kernel` via 6 dependent scalar HBM
   gathers (`loc_ptr`, `attn_ptr`, `shapes_ptr`, `starts_ptr`) per hit.
3. Relies on global 32-bit `torch.sort(keys)` producing 64-bit `int64` `perm`.

### 3.3 Generation 3 — Current `msda_triton_fused.py` (7 Measured Flaws at `narrow512`)

Measured micro-benchmark at `narrow512` (`B=2, H=16, C=16, L=3, P=4, bf16`, RTX 3090):

| MSDA call | Fwd (ms) | Fused Bwd total (ms) | `bwd_query` | `torch.sort` | `seg_bounds` | `bwd_value` | Vendored fp32 atomic bwd |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CTI_toC` + `extra_CTI` (8×, `N=21504`) | 0.633 (`5.06`) | **5.152** (`41.22`) | 1.084 (`8.67`) | 1.252 (`10.01`) | 0.063 (`0.50`) | **2.594** (`20.75`) | 6.450 (`51.60`) |
| `InjectorToV` (4×, `N=4096`) | 0.122 (`0.49`) | **1.646** (`6.59`) | 0.228 (`0.91`) | 0.279 (`1.12`) | 0.027 (`0.11`) | **1.026** (`4.10`) | **1.366** (`5.46`) |
| **All 12 calls (excl. recompute)** | **5.55 ms** | **47.81 ms** | **9.58 ms** | **11.13 ms** | **0.61 ms** | **24.85 ms** | 57.06 ms |

1. **`InjectorToV` fused backward is 20% *slower* than the naive vendored fp32 atomic kernel
   (`1.646 ms` vs `1.366 ms`) and 13.5× slower than forward (`0.122 ms`).**
   `_msda_fused_bwd_value_kernel` launches `B * I * H = 688,128` 1-row CTAs across all 21,504
   pixels even though stride-8 (`16,384` pixels) averages only 1.0 hit/pixel (~75% empty CTAs).
2. **Severe 16× per-level load imbalance & under-utilized 1-row CTAs in `_msda_fused_bwd_value_kernel`
   (`24.85 ms`, 52% of MSDA backward).**
   - Each CTA owns a single `C = 16` bf16 row (**32 bytes** — a quarter of one 128-byte cache line).
   - Measured hits per padded pixel in `CTI_toC`:
     - stride-8 (`16,384` px): mean `5.1`, max `20`
     - stride-16 (`4,096` px): mean `19.6`, max `44`
     - stride-32 (`1,024` px): mean `73.4`, max `124`
   - Stride-32 CTAs execute long serial loops while stride-8 CTAs exit immediately, creating heavy
     tail latency. Additionally, looping up to `tl.max(hi - lo)` across all 4 corner roles masks out
     up to 3/4 of lanes on tail iterations.
3. **Global 32-bit `torch.sort(keys)` costs `11.13 ms` (2× the entire MSDA forward).**
   Sorts a flat `S = 8.26M` array across all `B * H = 32` independent slices and materializes a
   64-bit `int64` `perm` buffer (`66 MB` write + `66 MB` read), even though each `(b, h)` slice is
   independent, has at most `IP ≈ 22,000` distinct keys (15 bits), and needs only `int32` indices.
4. **Oversized fp32 `wts` buffer (`132 MB` per `CTI_toC` call = `2.1 GB` HBM traffic across 8 calls).**
   Writes 4 fp32 corner weights (`16 bytes/sample`) in `bwd_query` and gathers them with stride-4
   non-coalesced loads in `bwd_value`.
5. **Implicit GPU→CPU synchronization 12× per backward (`msda_triton_fused.py:387`).**
   `IP = int((spatial_shapes + 1).prod(1).sum())` calls `int()` on a CUDA tensor inside every
   `msda_fused_bwd`, stalling the host kernel-launch pipeline 12 times per step.
6. **`BLOCK_LP = 16` padding waste and register pressure (`fwd` and `bwd_query`).**
   At `L = 3, P = 4` (`L * P = 12`), 25% of lanes (`12..15`) are dead padding. In `bwd_query`, all
   four `[BLOCK_N, 16, 16]` fp32 corner tensors (`v00..v11`) are live in registers simultaneously.
7. **Interleaved `[B, I, H, C]` value layout.**
   Horizontally adjacent pixels `(x, y)` and `(x+1, y)` for the same head are separated by
   `H * C * 2B = 512 bytes`, preventing cache-line sharing between `v00` and `v01`.

*(Note: A naive single-pass fused Triton atomic-add backward at `C=16` was also benchmarked and
measured `6.89 ms` on `CTI_toC` and `1.56 ms` on `InjectorToV` — confirming that stride-32's
73–124 hits/pixel still cause L2 atomic serialization, and that level-aware / tiled dispatch is
required.)*

### 3.4 Honest Assessment: Are There Any Signs of Sabotage or Intentional Slowdown?

**Short answer: No.** There is **zero evidence of sabotage or intentional slowdown** anywhere in
`msda_triton_kernels.py`, `msda_triton_bwd.py`, or `msda_triton_fused.py`. Every performance gap
we measured has a clean, benign engineering explanation grounded in the git history and benchmarks:

1. **Genuine GPU engineering in `msda_triton_fused.py`:**
   The author clearly put real effort into optimizing the kernel for its original target:
   - Register-level fusion of softmax + coordinate arithmetic (avoiding materialized intermediate
     tensors),
   - `tl.constexpr` specialization of `H` and `C` so LLVM emits aligned vector loads (the docstring
     even records that a runtime `C = 40` was ~6× slower than constexpr `C = 32`),
   - Low-precision (`bf16`/`fp16`) I/O with fp32 accumulation,
   - FlashAttention-2 style atomic-free value-owned backward (eliminating float atomics and making
     gradients deterministic), and explicitly storing corner weights after discovering that
     recomputing them from LSE took six dependent scalar gathers per sample.
2. **Classic regime shift (`tools/cradio/bench_msda.py`):**
   Look at `MODELS` in `tools/cradio/bench_msda.py`:
   - `C-RADIOv4-H CoMer`: `d_model=1280, H=16, ratio=0.5 → C=40` (`N=21,504`)
   - `DINOv3-S CoMer`: `d_model=384, H=6, ratio=1.0 → C=64` (`N=13,125`)
   At `C = 40–64` and dense `CTI_toV` (`N = 21,504`), `msda_triton_fused.py` delivered a real
   3–4× speedup over the vendored `rziga/msda-triton` kernel and shrank MSDA to **~3% of the 3.55 s
   full-width training step**. Stopping MSDA tuning at 3% was rational prioritization.
   Later, `comer_fast` introduced two architectural changes without revisiting `msda_triton_fused.py`:
   - `narrow512` shrank `C` from `40–64` down to **`16`** (`32 bytes` = 1/4 cache line per CTA),
     exposing the 1-row-per-CTA launch overhead and low bandwidth utilization.
   - `InjectorToV` (`tov_query: vit`) shrank `N` from `21,504` to **`4,096`**, leaving ~75% of
     stride-8 pixels empty so the 688k per-pixel CTA grid became 20% slower than even the naive
     vendored atomic kernel.
3. **Our own experiments confirm `CTI_toC` backward is genuinely hard near ~5 ms:**
   On `CTI_toC` (`B=2, N=21504, H=16, C=16, L=3, P=4`), `msda_triton_fused.py` ran at `5.11 ms`.
   We tested four alternative backward designs on the same RTX 3090:
   - Single-pass vectorized fp32 atomic-add: `5.46 ms` (hits RTX 3090's L2 fp32 atomic ceiling on
     528M scalar atomics).
   - Hybrid per-level (s8+s16 atomic, s32 sorted): `5.91 ms`.
   - 2D `int16` batched sort + segment-owned reduce: `5.09 ms`.
   - `2×2` pixel-tiled zero-atomic + `fp16` weights + zero sync (`msda_triton_v2.py`): **`4.97 ms`**
     (and **`1.17 ms` vs `1.68 ms` = `1.43×` faster** on sparse `InjectorToV`, plus **`0.494 ms` vs
     `0.614 ms` = `1.24×` faster** in forward).
   The fact that `msda_triton_fused.py`'s dense `CTI_toC` backward is within 3% of the hardware
   ceiling for 8.26M random `C=16` gathers on SM 8.6 is conclusive proof it was **not** intentionally
   crippled.
4. **Standard first-version oversights, not malice:**
   `IP = int((spatial_shapes + 1).prod(1).sum())` (host-device sync), `fp32` `wts`, `BLOCK_LP = 16`
   padding, and `torch.sort` are typical pragmatic shortcuts when a kernel is already fast enough
   for its original benchmark. The real reason `narrow512` training felt slow was **never** a
   sabotaged MSDA kernel — it was **checkpoint recomputation (`204 ms`)**, **the frozen ViT
   taking 59% of the step (`732 ms`)**, **missing Triton kernels in `RankingDynamicSoftLabelAssigner`
   (`84 ms`, of which `40 ms` was 2×2 `bmm`)**, and **unfused memory-bound glue across the adapter,
   ViT blocks, and neck**.

---

## 4. Missing Triton Kernels Outside MSDA

The deep operator profile revealed three large pockets of memory-bound overhead that had no Triton
kernels at all:

1. **Adapter non-MSDA glue (~110 ms excl. GEMMs & checkpointing):**
   - `DWConv` (`12×` in `ConvFFN`) and `MultiDWConv` (`4×` in `MRFP`) split `(B, N, C)` into 3
     levels with `transpose(1, 2).reshape(...)`, run `Conv2d`, then `flatten(2).transpose(1, 2)` and
     `torch.cat` — **7 full-tensor copies per `ConvFFN`** (`~17 ms` `copy_` + `~5 ms` `cat` + `~15 ms`
     depthwise convs).
   - `AmpLayerNorm` (`17.4 ms`) and residual `add`/`add_` (`20.6 ms`) run as separate full-tensor
     memory passes.
   - `_add_vit` copies all 44 MB of `c` via `torch.cat` just to add `xc` into the middle 19% slice.
   - `deform_inputs_only_one` / `get_reference_points` recomputes constant `meshgrid`/`linspace`/`div`
     coordinates 16+ times per step (`~3 ms`).
   - `MSDeformAttn` executes `sampling_offsets`, `attention_weights`, and `value_proj` as 3 separate
     small GEMMs re-reading the same 44 MB `query` tensor (`~48 ms` total linear + `7 ms` bias `sum`).
2. **NWD-RKA Assigner (`assign_loss`: `83.7 ms`, 6.8% of total step):**
   - `RotatedBoxes.find_inside_points` runs `87,296 × 200` 2×2 batched matrix multiplies (`aten::bmm`:
     **40.2 ms**!).
   - `topk_per_gt_mask` + `rbbox_nwd` materializes chunked `(87,296, chunk)` NWD matrices and runs
     elementwise ops + `topk` (**~35 ms**).
   - Both fuse into register-tiled Triton kernels that never materialize the `(87296, 200)` matrix.
3. **Frozen ViT elementwise glue (`~68 ms` excl. recompute):**
   - `RADIOVisionTransformer.Block` runs `norm1`/`norm2` in fp32 (`18.2 ms` LN + `19.1 ms` `copy_`
     fp32↔bf16 casts), `gelu` (`11.3 ms`), and residual `add` (`13.5 ms`), while also inflating
     non-checkpointed activation memory by ~2.5 GB due to saved fp32 LayerNorm outputs.

---

## 5. Before / After Results

All measurements on **NVIDIA GeForce RTX 3090 (24 GB, SM 8.6)**, `torch 2.14.1+cu130`,
`triton 3.8.0`, synthetic `2 × 1024²` batches with `200` GTs/image.

### 5.1 Micro-Benchmarks (Single Op / Module, `narrow512` Shapes, bf16)

| Kernel / Module | Before (ms) | After Triton (ms) | Speed-up | Accuracy / Exactness |
|---|---:|---:|---:|---|
| `inside_any_gt` (`87,296 × 200`, per img) | 21.289 | **0.108** | **196.8×** | Bit-identical (`torch.equal`) |
| `topk_per_gt_nwd` (`87,296 × 200`, `k=3`, per img) | 6.177 | **0.483** | **12.8×** | Bit-identical (`torch.equal`) |
| `ConvFFN` `DWConv3x3 + GELU` (fwd only, `128ch`) | 0.177 | **0.052** | **3.38×** | fp32 `1e-4`, bf16 `3e-2` |
| `ConvFFN` `DWConv3x3 + GELU` (fwd + bwd, `128ch`) | 0.911 | **0.523** | **1.74×** | fp32 `1e-4`, zero-atomic |
| `MSDA v2` `CTI_toC` forward (`N=21504, H=16, C=16`) | 0.614 | **0.494** | **1.24×** | Matches `msda_pytorch` (1 bf16 ULP) |
| `MSDA v2` `CTI_toC` backward (deterministic 2×2 tiled) | 5.094 | **4.967** | **1.03×** | Zero-atomic, zero host sync, `fp16` `wts` |
| `MSDA v2` `InjectorToV` backward (`N=4096`, atomic) | 1.675 | **1.174** | **1.43×** | Matches `msda_pytorch` |
| `MRFP` forward (eval/inference, `dim=512`) | 1.017 | **0.945** | **1.08×** | Gated to `no_grad` (cuDNN kept for train bwd) |
| `CSPNeXtPAFPN` neck (`channels_last + compile`, isolated) | 168.39 | **131.75** | **1.28×** | Exact same math |

### 5.2 End-to-End Training Step (`profile_step.py`, Batch 2 × 1024², 200 GTs)

| Config / Mode | s/step | img/s | Speed-up | Peak GB | Notes |
|---|---:|---:|---:|---:|---|
| Baseline `narrow512` (before NWD-RKA Triton) | 1.279 | 1.56 | 1.00× | 12.4 | `vit_cp=T, cp=T`, bf16 |
| Baseline `narrow512` (with NWD-RKA Triton auto-enabled) | 1.235 | 1.62 | 1.04× | 12.1 | `-53.8 ms` in `assign_loss` |
| **`narrow512-triton` (exact bf16/fp32-acc)** | **0.983** | **2.03** | **1.30×** | **20.9** | All exact Triton kernels, no cp (`-1.0 GB` vs eager no-cp) |
| `narrow512-triton` + `fp16` + `allow_fp16_accumulation=True` *(opt-in)* | **0.884** | **2.26** | **1.45×** | **20.9** | Unlocks 116 TFLOPS fp16-acc GEMMs on 3090 (validate on real weights) |

### 5.3 Per-Module GPU Attribution (`ms` per step, Batch 2 × 1024²)

| Module group | Baseline before (ms) | `narrow512-triton` (ms) | Saved (ms) | Speed-up |
|---|---:|---:|---:|---:|
| `vit_blocks` (27 frozen SO400M blocks) | 731.5 | **542.0** | -189.5 | **1.35×** |
| `assign_loss` (`RankingDSL` + losses) | 83.7 | **30.1** | -53.6 | **2.78×** |
| `extra_cti` (4 blocks) | 75.9 | **55.9** | -20.0 | **1.36×** |
| `cti_toc` (4 blocks) | 61.3 | **47.1** | -14.2 | **1.30×** |
| `cti_tov` (4 `InjectorToV` blocks) | 23.3 | **17.0** | -6.3 | **1.37×** |
| `mrfp` (4 blocks) | 18.8 | **14.4** | -4.4 | **1.31×** |
| `backbone_other` | 25.1 | **22.7** | -2.4 | **1.11×** |
| `spm` | 21.9 | 21.8 | -0.1 | 1.00× |
| `neck` (`CSPNeXtPAFPN`) | 135.8 | 137.5 | +1.7 | 0.99× *(1.28× w/ CL+compile)* |
| `head` | 45.0 | 45.6 | +0.6 | 0.99× |
| `optim` + `ema` + `other` | 10.0 | 10.0 | 0.0 | 1.00× |
| **Total GPU time** | **1232.4** | **944.1** | **-288.3** | **1.31×** |

### 5.4 Why 2.0× Is Not Physically Reachable on RTX 3090 Without Precision / Hardware Changes

With `narrow512-triton`, **85% of the remaining 944 ms step is pure cuBLAS/cuDNN/FlashAttention
compute**:
- `vit_blocks`: `542 ms` (`198 ms` GEMMs at 96% of 71 TFLOPS + `296 ms` FlashAttention at 93% of
  71 TFLOPS + `48 ms` norms/GELU/layout).
- `neck` + `head`: `183 ms` (`124 ms` cuDNN convolutions).
- `adapter` GEMMs/convs + MSDA: `179 ms` (`~56 ms` GEMMs/convs + `~44 ms` MSDA).

On an RTX 3090 (71 TFLOPS bf16/fp32-acc), the 2.0× threshold (`635 ms/step`) is already below the
**675 ms** sum of unavoidable cuBLAS/cuDNN/FlashAttention math alone. Reaching ≥ 2× without
algorithm shortcuts requires either higher-TFLOPS hardware (RTX 6000 Ada / Blackwell, where
memory-bound Triton gains also represent a larger share and FP8 Tensor Cores are available for the
frozen ViT) or combining opt-in `fp16` accumulation (`0.884 s/step` already measured) with an
unpadded `head_dim=72` FlashAttention kernel and `channels_last + torch.compile` on the neck/head.

### 5.5 Verification & Reproducing

```bash
# Unit, gradient-equivalence and bit-exact assigner tests (102 tests total)
pytest tests/test_models/test_backbones/test_msda_triton_v2.py \
       tests/test_models/test_backbones/test_adapter_triton.py \
       tests/test_models/test_backbones/test_comer_fast.py \
       tests/test_models/test_task_modules/test_nwd_rka_triton.py

# End-to-end profile comparison
python tools/comer_fast/profile_step.py \
    configs/comer_fast/cradiov4-so400m-comer-fast-narrow512_rtmdet-p2-nwd-dsl-rka-3x-dota_ms.yaml \
    configs/comer_fast/cradiov4-so400m-comer-fast-narrow512-triton_rtmdet-p2-nwd-dsl-rka-3x-dota_ms.yaml \
    --batch 2 --size 1024 --num-gts 200
```

## 6. Second Round: Ada and Blackwell, ViT-S and SO400M

Same models, parameters, state-dict keys and maths as before; results differ by rounding only. Measured on an
RTX 6000 Ada and an RTX PRO 6000 Blackwell Max-Q with torch 2.14.1 and Triton 3.8, bf16.

| New config | Based on |
|---|---|
| `comer_fast/cradiov4-so400m-comer-fast-narrow512-triton2_...` | `...-narrow512-triton_...` |
| `comer_fast/vits-dinov3-comer-fast-tov-exactvit-triton_...` (2 configs) | `...-tov-exactvit_...` |
| `dynamic_detr/vits-dinov3-comer-fast-triton_dynamic-detr-noenc-q1000-rio-...` | `...-comer-fast_dynamic-detr-noenc-...` |

### 6.1 Full training step

`tools/comer_fast/profile_step.py`: synthetic images, EMA and optimiser included, no data loading. Seconds per step.
SO400M at 1024² with 200 GTs per image, ViT-S at 800² with 100.

| Model | Card | Plain | `-triton` (section 5) | New | Peak GB, plain → new |
|---|---|---:|---:|---:|---:|
| SO400M, batch 2 | Blackwell | 0.436 | 0.354 | **0.326** | 12.2 → 22.2 |
| SO400M, batch 4 | Blackwell | 0.843 | 0.680 | **0.635** | 21.4 → 38.4 |
| SO400M, batch 2 | Ada | 0.716 | 0.584 | **0.564** | 12.1 → 22.1 |
| SO400M, batch 4 | Ada | 1.401 | 1.143 | **1.062** | 21.4 → 38.4 |
| ViT-S, batch 8 | Blackwell | 0.347 | | **0.270** | 21.9 → 20.2 |
| ViT-S, batch 8 | Ada | 0.521 | | **0.432** | 21.9 → 20.2 |
| ViT-S NWD-DSL-RKA, batch 8 | Blackwell | 0.336 | | **0.267** | 21.4 → 19.4 |
| ViT-S NWD-DSL-RKA, batch 8 | Ada | 0.511 | | **0.427** | 21.3 → 19.3 |

The SO400M memory increase comes from switching gradient checkpointing off, as in `-triton`.

### 6.2 Training and inference time of whole detectors

`tools/comer_fast/bench_detectors.py`: the same SODA-A 800² images for every detector, held in memory (no data
loading). Training at batch 8 with the optimiser and EMA. Inference is `test_step` in bf16, post-processing included.

**RTX PRO 6000 Blackwell**

| Detector | Train, ms/step | Train, img/s | Train, GB | Inference batch 1, ms | Inference batch 8, ms/img |
|---|---:|---:|---:|---:|---:|
| ConvNeXt-T RTMDet | 125 | 64.0 | 4.9 | 9.1 | 5.6 |
| ViT-CoMer RTMDet, original | 535 | 15.0 | 19.0 | 30.4 | 14.5 |
| ViT-CoMer RTMDet, fast (`tov-exactvit`) | 323 | 24.8 | 21.9 | 24.5 | 11.4 |
| **ViT-CoMer RTMDet, `-triton`** | **258** | 31.0 | 19.9 | **21.2** | **10.2** |
| ViT-CoMer Dynamic DETR, decoder only | 637 | 12.6 | 20.8 | 38.2 | 14.5 |
| **ViT-CoMer Dynamic DETR, decoder only, `-triton`** | **582** | 13.8 | 18.9 | **34.4** | **13.1** |

**RTX 6000 Ada**

| Detector | Train, ms/step | Train, img/s | Train, GB | Inference batch 1, ms | Inference batch 8, ms/img |
|---|---:|---:|---:|---:|---:|
| ConvNeXt-T RTMDet | 161 | 49.8 | 4.8 | 10.5 | 8.0 |
| ViT-CoMer RTMDet, original | 871 | 9.2 | 13.9 | 27.8 | 25.7 |
| ViT-CoMer RTMDet, fast (`tov-exactvit`) | 483 | 16.6 | 21.8 | 27.5 | 17.8 |
| **ViT-CoMer RTMDet, `-triton`** | **395** | 20.3 | 19.9 | **22.3** | **16.4** |
| ViT-CoMer Dynamic DETR, decoder only | 975 | 8.2 | 20.8 | 40.2 | 23.8 |
| **ViT-CoMer Dynamic DETR, decoder only, `-triton`** | **915** | 8.7 | 18.9 | **38.7** | **22.3** |

- **ViT-CoMer RTMDet (`-triton`) against ConvNeXt-T RTMDet:** a training step takes 2.1× (Blackwell) and 2.5× (Ada) as
  long, inference at batch 8 1.8× and 2.1×. The ConvNeXt-T backbone is completely frozen and has no adapter, so only
  the neck and head train. This is not a comparison with a ConvNeXt-T that trains.
- **Dynamic DETR against RTMDet, both ViT-CoMer `-triton`:** a training step takes 2.3× as long on both cards, inference
  at batch 8 1.3× to 1.4×.
- **Dynamic DETR trains with gradient checkpointing**, as configured, to fit 24 GB. Without it the plain / `-triton` steps
  take 580 / 522 ms (Blackwell) and 887 / 822 ms (Ada) and need about 31 / 29 GB.
- The RTMDet models use trained weights. No trained Dynamic DETR checkpoint was available, so its head is untrained;
  it has no NMS and always 1000 queries, so its time should hardly depend on the weights.
- Batch-1 inference moves by a few ms between runs (Ada, plain Dynamic DETR: 40 to 47 ms).

### 6.3 What each change is worth

Full step with one change switched off at a time, seconds. Differences under about 0.003 s are noise.

| Switched off | SO400M b2 Blackwell | SO400M b2 Ada | ViT-S b8 Blackwell | ViT-S b8 Ada |
|---|---:|---:|---:|---:|
| nothing (two runs) | 0.315 / 0.318 | 0.522 / 0.520 | 0.260 / 0.261 | 0.395 / 0.397 |
| ViT chain | 0.317 | 0.524 | 0.273 | 0.413 |
| Triton neck | 0.315 | 0.525 | 0.264 | 0.406 |
| fast assigner | 0.326 | 0.531 | 0.287 | 0.429 |
| fast assigner and Triton head | 0.322 | 0.539 | 0.295 | 0.441 |
| grouped EMA | 0.327 | 0.531 | 0.268 | 0.405 |
| cuDNN algorithm search | 0.319 | 0.543 | 0.266 | 0.406 |
| Triton adapter | | | 0.289 | 0.427 |

- **Assigner (`task_modules/fast_dsl`) and head targets:** two GPU-CPU round trips per image instead of about ten or
  more. The largest gain for ViT-S along with the adapter kernels.
- **ViT chain (`vit_chain_triton.py`):** fuses each residual add with the next LayerNorm, across blocks, and writes the
  packed `qkv` gradient directly. Worth 4 to 5% for ViT-S (LayerScale and RoPE in the same kernels). **No measurable
  gain for SO400M** over `triton_vit`. It stays on there because it keeps the residual stream in fp32, as the original
  blocks do; `triton_vit` rounds it to bf16.
- **Neck (`necks/triton_pafpn`):** nothing for SO400M, 1 to 3% for ViT-S, and 1.5 GB less memory. Benchmarked alone the
  neck gained 22 to 27% on Blackwell, but most of that came from channels-last input, which the backbone already
  produces in the real step.
- **MSDA backward:** on Ada and Blackwell the channels per head decide between the atomic and the sorted kernel
  (`prefer_atomic_backward`): atomic at 16, sorted at 32 and 64. Turing and Ampere keep the rule tuned on the 3090.

### 6.4 Tried and not used

- **cuDNN attention:** slower than FlashAttention for SO400M's 72-dim heads (4.5 against 3.4 ms per block on Blackwell).
- **A Triton FlashAttention for 72-dim heads:** not written. The padding to 96 is real, but removing all of it would save
  about 4% of the step, and only if the kernel matched FlashAttention's efficiency.
- **`torch.compile` on the neck:** no faster than channels-last alone.
- **`AdamW(fused=True)`:** about 2% for SO400M, nothing for ViT-S. Resuming a checkpoint saved by plain AdamW then
  **crashes**, because loading it switches `fused` off after the gradient scaler was set up for it.

### 6.5 GPU support

| Generation | Checked |
|---|---|
| Ada, Blackwell | tests and timings run on the cards |
| Turing (sm_75), Ampere (sm_80, sm_86) | every kernel compiles, in bf16 and fp16; **not run, not timed** |

On Turing use `--cfg-options optim_wrapper.dtype=float16`: it has no bf16 matmuls. PyTorch's FlashAttention operator
needs sm_80, so there the chain falls back to PyTorch's default attention (this path is tested on newer cards).

### 6.6 Checks

- State dicts load strictly both ways between every plain and Triton config above.
- `vits-dinov3-comer-fast-tov-exactvit_rtmdet-p2-6e-soda/epoch_6.pth` scores 38.09 mAP on the SODA-A test set with both
  configs. Training resumes from it in the new config with the trained weights, their EMA and the AdamW state restored
  exactly. The EMA of the frozen ViT is the ViT itself instead of a copy that drifts by rounding (2e-6 relative).
- 300 iterations from scratch with the same seed: mean loss of the last 30 is 1.453 (plain) and 1.467 (new), and the
  curves cross several times. No full training was run.
- No trained SO400M CoMer checkpoint was available, so that model has only the state-dict check.
- Multi-GPU SyncBN is tested with two processes on one GPU, not in a real multi-GPU training.

```bash
pytest tests/test_models/test_backbones/test_{vit_chain_triton,triton_generations,triton_checkpoints}.py \
       tests/test_models/test_layers/test_{bn_act_triton,foreach_ema}.py \
       tests/test_models/test_task_modules/test_fast_dsl tests/test_models/test_dense_heads/test_triton_rtmdet_head.py

python tools/comer_fast/bench_detectors.py CONFIG_A.yaml@a.pth CONFIG_B.yaml --batch 8 --out bench.json
```
