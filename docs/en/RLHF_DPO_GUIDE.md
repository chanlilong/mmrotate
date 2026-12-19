# RLHF / DPO Post-Training of Rotated Object Detectors: From Gym RL Intuition to Zoom-Aware Rotated-NWD Implementation

This guide explains **how reinforcement learning (RL) and preference optimization apply to rotated object detection** (specifically one-stage dense detectors like RTMDet-R in MMRotate 1.x), audits the mathematical and framework pitfalls of naive box-level DPO, and documents the **Box-Adaptive, Zoom-Aware Rotated NWD (R-NWD) + Decoupled Preference Head** architecture implemented in `mmrotate/rlhf/` and `configs/soda_dinov3_rlhf/`.

---

## TL;DR

- **Strategic verdict:** When post-training a dense rotated detector from annotator edit telemetry (accepts, edits, deletions, additions, relabels), **most of the reliable accuracy gain comes from clean, exposure-masked supervised fine-tuning (SFT) on the final verified boxes paired with explicit on-policy hard negatives from deleted AI detections**. Offline preference optimization (DPO / IPO / KTO) belongs as a regularizing auxiliary objective evaluated on an **independently drawn, zero-prefill gold set** against strong masked-SFT + hard-negative baselines.
- **Why dense detection differs from LLM/VLM RL:** Published RL detection wins (Pinto et al. ICML 2023, Visual-RFT ICCV 2025, Falcon Perception-HD 2026) rely on *autoregressive, sampleable* policies and *online* set rewards. RTMDet-R is a *deterministic dense grid + NMS* trained on *offline* human edits. In this setting, RL reduces to **offline KL-regularized contextual-bandit preference learning** with a surrogate likelihood over frozen reference priors.
- **Core architectural upgrade (Decoupled Zoom-Aware R-NWD + Exact-KL KTO):**
  1. **Localization energy (edits):** Replace coordinate-wise Gaussian + von Mises (which suffers from $\pi/2$ edge-swap artifacts, noisy near-square angles, and unbounded overshoot past the human box) with the **exact closed-form 2D rotated 2-Wasserstein metric ($W_2$)** scaled by a detached, box-adaptive, zoom-aware temperature $C_{\text{pair}}$. By the metric triangle inequality, its preference gradient drops to zero once a prediction crosses the human-edited box.
  2. **Strict head decoupling:** Edits are **localization-only** (preserving QualityFocalLoss calibration); deletions and additions are **classification-only** (eliminating repulsive box-sliding reward hacking and recall gradient starvation); relabels use **exact independent-Bernoulli DPO** (restoring 1:1 push-up / push-down symmetry).
  3. **Exact-KL KTO for unpaired events:** Because RTMDet-R uses independent per-class sigmoids, KTO's KL reference point $z_0$ is exact in closed form with zero Monte Carlo variance.
  4. **MMRotate 1.x safety fixes:** Explicitly mask unviewed viewport regions via a spatial `unviewed_mask` (because `DynamicSoftLabelAssigner` never reads `gt_instances_ignore`), assign frozen reference priors on the *augmented* image via R-NWD affinity with top-1 fallback (avoiding stale `prior_idx` and tiny-object collapse), synchronize pairs across filtering transforms (`PrefRandomRotate`), and freeze all `_BatchNorm` layers globally alongside `EMAHook(update_buffers=False)`.

---

## Part 1 — From OpenAI Gym (LunarLander) to Object Detection: An RL Practitioner's Intuition Guide

If you come from classical OpenAI Gym environments like **LunarLander** or **CartPole**, moving to object detection can feel disorienting: an image has no physics simulator stepping from state $s_t$ to $s_{t+1}$.

In computer vision, RL enters object detection through **three distinct formulations** that map directly onto the classical value-based (DQN / SARSA), on-policy policy-gradient (TRPO / PPO / GRPO), and offline KL-regularized bandit (DPO / IPO / KTO) families. Only the third matches a dense detector trained on logged human edit telemetry.

| RL Concept | Classical Gym (`LunarLander`) | Paradigm 1: Sequential-Glimpse Detection | Paradigm 2: Autoregressive Detection RL | Paradigm 3: Dense Detector Offline DPO / KTO (Our Setup) |
|---|---|---|---|---|
| **Environment / Horizon** | Multi-step MDP ($T \approx 200$ steps) with physics transitions | Multi-step MDP ($T \approx 10\text{–}25$ crops) moving one box | 1-step contextual bandit (or deterministic token MDP with terminal reward) | Offline logged contextual bandit (no simulator, no online rollouts) |
| **State $s$** | Telemetry vector (position, velocity, angle, leg contact) | CNN feature vector of current crop + action history | Input image $x$ + previously emitted coordinate/class tokens $y_{<t}$ | Augmented input image $x$ evaluated at fixed FPN grid priors |
| **Action $a$ / Output $y$** | Discrete thrusters or continuous engine torque | 9 discrete moves (shift, scale, aspect ratio, terminal trigger) | Discrete sequence of quantized box tokens & class tokens | Deterministic dense grid of logits $z_{i,c}$ & rotated boxes $\hat{b}_i$ + NMS |
| **Reward $r$** | Dense shaping + terminal landing bonus | Stepwise $\Delta\text{IoU}$ + terminal IoU trigger bonus | Non-differentiable set metric (mAP, IoU, Hungarian F1) | Implicit human preference from logged edits, deletions, additions, relabels |
| **Core Algorithms** | Q-Learning (DQN), SARSA, TRPO, PPO | DQN with replay buffer and $\epsilon$-greedy exploration | REINFORCE w/ baseline; GRPO (critic-free group PPO) | Masked SFT anchor + offline DPO, IPO, or Exact-KL KTO on surrogate $\log\pi_\theta$ |
| **Representative Work** | Mnih et al., Schulman et al. | Caicedo & Lazebnik (ICCV 2015) | Pinto et al. (ICML 2023), Visual-RFT (ICCV 2025), Falcon-HD (2026) | Decoupled R-NWD DPO/IPO/KTO (analogous to Diffusion-DPO surrogate likelihoods) |

### 1.1 Why Gym-Style Value Iteration (Q-Learning & SARSA) Gave Way to On-Policy Set RL (PPO & GRPO)

Early detection RL, pioneered by Caicedo & Lazebnik (ICCV 2015), literally turned a single image into a `LunarLander`-style Gym episode:
- The **state** $s_t$ was the CNN feature vector of the current bounding-box crop concatenated with a short history of previous moves.
- The **actions** $a_t$ were 9 discrete box transformations (shift left/right/up/down, scale up/down, widen/tall, plus a terminal "trigger" action).
- Just like the Gym split between **Q-Learning / DQN** (off-policy Bellman backups over an experience replay buffer) and **SARSA** (on-policy TD updates over the agent's current action stream $(s_t, a_t, r_t, s_{t+1}, a_{t+1})$), sequential-glimpse detectors learned an action-value function $Q(s, a)$ via multi-step temporal-difference bootstrapping to maximize stepwise IoU gain $\Delta\text{IoU}$.

That formulation was conceptually faithful to Gym MDPs, but operationally uncompetitive: running 10–25 sequential CNN crops per object could never match single-pass parallel detectors in speed or crowded-scene recall.

Modern detection RL (2023–2026) succeeded by abandoning iterative box-moving and treating **the entire set of detections for an image as a single action sequence** emitted by an autoregressive model (Pix2Seq / VLM style). Box coordinates are quantized into discrete vocabulary bins (e.g., 1,000 buckets), turning detection into conditional token generation. Because there are no stochastic physics transitions between tokens and only a terminal metric reward at the end of the image, multi-step Bellman bootstrapping (Q-Learning / SARSA) collapses into a **1-step contextual bandit** with two key properties:

1. **Exact sequence log-likelihoods:** Autoregressive decoding yields $\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})$ in closed form, so the policy gradient $\nabla_\theta \log \pi_\theta(y \mid x)$ is exact.
2. **On-policy rollouts against non-differentiable set metrics:** Sampling multiple candidate detection sets $y^{(1)}, \dots, y^{(G)} \sim \pi_\theta(\cdot \mid x)$ lets the model optimize set-level precision, recall, and deduplication directly instead of relying only on per-box surrogate losses.

Mapping this to **TRPO and PPO**:
- **Pinto et al. (ICML 2023)** pretrained a ViT-B/16 Pix2Seq-style detector by MLE and tuned it with two-sample REINFORCE (one sample for the gradient, the second as a variance-reducing baseline), lifting mAP from 39 to 54 while confirming that RL from scratch fails due to reward sparsity.
- **Visual-RFT (ICCV 2025)** and **Falcon Perception-HD (2026 preprint)** replaced PPO's learned value critic $V_\phi(s)$—which is hard to fit accurately over variable-length object sets—with **Group Relative Policy Optimization (GRPO)**. Instead of training a critic, GRPO samples a group of $G$ rollouts per image, scores them with a verifiable metric (IoU or Hungarian-matched F1), and computes group-standardized advantages $A_i = (r_i - \bar{r}) / \sigma_r$. Visual-RFT outperformed baselines by +21.9 points on COCO two-shot detection and +15.4 points on LVIS few-shot detection; Falcon Perception-HD lifted PBench Dense F1 from 72.3 to 80.5 (+8.2 F1) in scenes with up to 500–600 objects while cutting redundant masks from 5.7% to 0.7%, allowing near-NMS-free inference.
- **Trust-region shift from TRPO/PPO to RLHF:** Whereas TRPO/PPO constrain policy updates relative to the *previous iterate* $\pi_{\text{old}}$ to keep on-policy steps stable, GRPO and RLHF anchor $\pi_\theta$ with a KL penalty against the **frozen MLE/SFT reference policy $\pi_{\text{ref}}$** to prevent reward hacking and catastrophic forgetting.

### 1.2 From TRPO's KL Trust Region to Offline DPO, IPO, and KTO

In an RTMDet-R production pipeline, neither Gym-style value iteration (Q-Learning / SARSA) nor online policy gradients (REINFORCE / PPO / GRPO) can run natively:
- Human feedback sits **offline** in a historical telemetry database (no interactive reward oracle during training).
- RTMDet-R is a **deterministic parallel grid** followed by non-differentiable `nms_rotated`, so it has no native set sampler $y \sim \pi_\theta(\cdot \mid x)$.
- Every human edit $b_{\text{AI}} \to b_{\text{final}}$ hands you the exact expert target $b_w$, providing dense supervision akin to behavioral cloning / DAgger.

**DPO bridges TRPO's KL trust region directly into this offline bandit setting.** Start from the 1-step KL-regularized RL objective:

$$
\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \big[ r(x, y) \big] - \beta \, D_{\text{KL}}\!\big(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)
$$

Unlike a multi-step Gym MDP that requires Bellman recursion, this 1-step contextual bandit admits a closed-form optimal policy:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right)
$$

Solving for the latent reward expresses $r(x, y)$ purely through the policy log-ratio plus an output-independent partition function $Z(x)$:

$$
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

Substituting this identity into the Bradley-Terry preference model $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$ cancels $\log Z(x)$ identically, yielding **Direct Preference Optimization (DPO; Rafailov et al., NeurIPS 2023)** without a separate reward model, value critic, or online rollouts:

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \left[ \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right] \right) \right]
$$

Two extensions of DPO are essential for object-detection telemetry:

1. **Identity Preference Optimization (IPO; Azar et al., AISTATS 2024):** Standard DPO's logistic loss pushes margins toward $+\infty$ on deterministic or near-identical pairs (such as small box edits), causing *likelihood displacement* and overshoot. IPO replaces the unbounded logistic loss with a squared loss toward a finite target log-ratio margin $\tau_{\text{IPO}}$:
   $$
   \mathcal{L}_{\text{IPO}}(\theta) = \mathbb{E}\!\left[ \big(\Delta_\theta(x, y_w, y_l) - \tau_{\text{IPO}}\big)^2 \right]
   $$
   Importantly, decouple $\tau_{\text{IPO}}$ (e.g., `ipo_margin = 0.5`) from DPO's temperature $\beta$ instead of reusing `1 / (2 * beta)` with small DPO $\beta$ values.

2. **Kahneman-Tversky Optimization (KTO; Ethayarajh et al., ICML 2024):** Deletes (rejected AI false positives) and additions (missed objects) are naturally **unpaired** binary feedback rather than paired comparisons. KTO optimizes unpaired desirable ($y_D$) and undesirable ($y_U$) events against a KL reference point $z_0 = D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ with class-balance weights $\lambda_D, \lambda_U$:
   $$
   \mathcal{L}_{\text{KTO}} =
   \begin{cases}
   \lambda_D \, \sigma\!\big(\beta (z_0 - r_\theta)\big) & \text{if desirable (addition)} \\
   \lambda_U \, \sigma\!\big(\beta (r_\theta - z_0)\big) & \text{if undesirable (deletion)}
   \end{cases}
   $$
   On RTMDet-R's independent per-class sigmoid head, $z_0$ is **exact in closed form** (zero Monte Carlo variance).

To apply DPO, IPO, or KTO to a deterministic dense detector, we define a well-behaved **surrogate likelihood** $\log \pi_\theta(y \mid x; A_{\text{ref}})$ over a **frozen reference assignment** $A_{\text{ref}}$—conceptually parallel to **Diffusion-DPO (Wallace et al., CVPR 2024)** substituting the variational ELBO for an intractable diffusion likelihood.

### 1.3 Literature Summary & When Preference Learning Beats SFT

| Line of work | Representative sources | Relevance to rotated RTMDet post-training |
|---|---|---|
| Metric-aligned RL for detectors | Pinto et al. (ICML 2023); Visual-RFT (ICCV 2025); Falcon Perception-HD (2026 preprint) | Shows RL post-training after MLE improves recall, deduplication, and calibration, but requires autoregressive sampling and online rollouts. |
| Sequential-glimpse RL | Caicedo & Lazebnik (ICCV 2015); Mathe et al. (CVPR 2016) | Historical Gym-style MDP moving one crop at a time; too slow and low-recall compared to single-pass dense grids. |
| Offline preference optimization | DPO (Rafailov et al., NeurIPS 2023); IPO (Azar et al., AISTATS 2024); KTO (Ethayarajh et al., ICML 2024) | Fits offline telemetry. IPO bounds margins on small deterministic edits; KTO fits unpaired deletions and additions. |
| Surrogate-likelihood DPO | Diffusion-DPO (Wallace et al., CVPR 2024) | Establishes that DPO remains effective when exact $\log \pi$ is replaced by a well-behaved surrogate energy. |
| Likelihood displacement | Razin et al. (ICLR 2025); Mouiche & Bahi (*Gradient-Gated DPO*, 2026 preprint) | Near-identical pairs cause chosen log-likelihoods to drop (e.g., −11.90 chosen / −26.35 rejected nats on Pythia-410M). Motivates SFT anchors, R-NWD overshoot shields, and IPO. |
| Gaussian rotated box metrics | GWD (Yang et al., ICML 2021); KLD (NeurIPS 2021 / TPAMI 2022); NWD (Wang et al., 2021; Xu et al., *ISPRS JPRS* 2022); RFLA (ECCV 2022) | Models rotated boxes as 2D Gaussians, eliminating boundary discontinuity, square-like angular ambiguities, and zero IoU gradients on tiny objects. |
| Ranking losses in detection | AP Loss; aLRP Loss (NeurIPS 2020); Rank & Sort Loss (ICCV 2021) | Proves pairwise Bradley-Terry score ranking works directly on dense detection heads (+3.4 AP over FPN baseline). |
| Human verification & noisy boxes | Papadopoulos et al. (CVPR 2016); Konyushkova et al. (CVPR 2018); OA-MIL (ECCV 2022); DISCO (2023) | Verification/edits are strong supervision; an acceptance predictor acts as a practical reward model; low-zoom edits are noisy boxes and must be softened/down-weighted. |
| Human box bias & automation bias | Strafforello et al. (ECCV 2024W); Gutiérrez et al. (arXiv:2510.21798 v3, ICML 2026W); Beck et al. (*HDSR*, 2026); Kassem Sbeyti et al. (2026); Joachims et al. (WSDM 2017) | Humans prefer looser boxes (trading off tight mAP75), accept prefilled boxes too readily when edits take effort, and can collapse disagreement. Requires zero-prefill gold evaluation and viewport propensity weighting. |

**When does preference learning add value over SFT on final boxes?**
1. **Targeted on-policy hard negatives:** Deleted boxes sit exactly where the deployed model was confidently wrong (note: SFT with upweighted hard negatives `B2` captures much of this too, which is why `B2` is the mandatory primary baseline).
2. **Directional edit signal:** `(AI box -> human box)` records *how* the model erred, not just the final endpoint.
3. **Reference-anchored trust region:** Saturation and KL anchoring relative to $\pi_{\text{ref}}$ curb collateral drift on small, narrow telemetry slices.
4. **Score calibration:** Accept/delete logs directly supervise "would a human keep this detection at this score".

---

## Part 2 — Audit of the 11 Technical Traps Fixed in This Implementation

Before designing the final loss and MMRotate wiring, an analytical and source-level audit of the initial box-DPO draft uncovered **11 concrete defects** (6 mathematical, 5 framework-level). Every one of them is explicitly fixed in `mmrotate/rlhf/` and `configs/soda_dinov3_rlhf/`:

| # | Area | Naive Draft Bug | Failure Mode | Fix Implemented |
|---|---|---|---|---|
| **1** | Deletions | Kept `loc_ll(box_l)` in the loser term when winner is background | **Repulsive localization gradient:** sliding a false positive 20 px sideways collapses loss to ~0 and starves $\lvert dL/dz \rvert$ by 750× (reward-hacking via ghost boxes) | Deletions are strictly **classification-only** (`delete_loc=False`, enforced in `decoupled` mode). |
| **2** | Additions | Summed `logsigmoid(z_w) + loc_ll(box_w)` into a single DPO margin | **Recall gradient starvation:** improving regression alone saturates the sigmoid margin (+5.72) and starves $\lvert dL/dz_w \rvert$ by 60× while the object stays missed | Additions are **classification-only** in preference loss; SFT `RotatedIoULoss` (+ optional R-NWD SFT) anchors localization. |
| **3** | Relabels | Used `logsigmoid(z_new) - logsigmoid(z_old)` (softmax assumption) | **49×–56× gradient imbalance:** on RTMDet-R's independent sigmoids, suppressing a confidently wrong class ($z_{\text{old}}=+4$) is 49× weaker than boosting $c_{\text{new}}$, leaving dual-class duplicates | Exact **independent-Bernoulli** relabel terms: $\Delta = (z_{\text{new}} - z_{\text{old}}) - (z^{\text{ref}}_{\text{new}} - z^{\text{ref}}_{\text{old}})$, restoring exact 1:1 push-up / push-down gradients. |
| **4** | Box geometry | Swapped $\cos(2\Delta\theta)$ to $\cos(4\Delta\theta)$ for near-square boxes | Still pays a 1.95-nat phantom penalty on identical $\pi/2$-swapped rectangles and **quadruples angular curvature** (64 vs. 16) where angle is noisiest | Exact closed-form **2D rotated 2-Wasserstein distance ($W_2$)** in `float64`: exact 0 across $\pi/2$ swaps, $\pi$ wraps, and square rotations. |
| **5** | Calibration | Applied Bernoulli `logsigmoid(z)` DPO on positive classifications alongside QFL SFT | QFL equilibrates at $\sigma(z)=\text{RIoU}$ (e.g., 0.72), while Bernoulli pushes $z \to +\infty$, miscalibrating NMS scores | Edits are **localization-only** (zero classification gradient on edits in DPO, IPO, and KTO). |
| **6** | IPO scaling | Used target `1 / (2 * beta)` while sweeping DPO $\beta \in \{0.05, \dots, 1.0\}$ | **Inverted regularization:** $\beta=0.05$ imposes a 10-nat target margin (20× larger than at $\beta=1.0$) | Decoupled explicit **`ipo_margin` (default `0.5`)** independent of DPO `beta_loc` / `beta_cls`. |
| **7** | MMDet assigner | Passed unviewed areas into `batch_gt_instances_ignore` | **Silent failure:** `DynamicSoftLabelAssigner.assign` never reads `gt_instances_ignore`; unviewed tile regions become hard background negatives, eroding recall | Explicit spatial **`unviewed_mask`** + `KIND_IGNORE` zeroing of background `label_weights` inside `_get_targets_single`. |
| **8** | Tiny objects | Relied on `DynamicSoftLabelAssigner` (`find_inside_points`) + `inside_flags` | Tiny rotated boxes falling between grid centers yield 0 points; `inside_flags` filtering offsets indices | **R-NWD affinity reference assignment** (`assign_mode='rnwd'`) directly on the unfiltered prior grid with guaranteed top-1 fallback. |
| **9** | Augmentation | Indexed training losses by inference-time pre-NMS `prior_idx` | `Resize`, `RandomFlip`, and `RandomRotate` invalidate logged `prior_idx` | Dynamic frozen-reference re-matching on the *augmented* image every batch. |
| **10** | Data pipeline | Packed all boxes into `gt_bboxes` and assumed rectangular ignore boxes | `RandomRotate` slices `gt_bboxes` via `valid_inds` without slicing pair metadata; viewport complements are L-shaped/punctured polygons | `LoadUnviewedMask` (binary spatial mask via nearest-neighbor) + **`PrefRandomRotate` / `PrefRotate`** keeping pair indices synchronized and cleanly dropping out-of-bounds pairs. |
| **11** | BN & box coder | Per-module `norm_eval` only; ignored `EMAHook(update_buffers=True)` and `exp_on_reg` | Neck/SepBN SyncBN and EMA buffers still drift; `exp_on_reg` differs across configs | Global `_BatchNorm.eval()` override in `PrefRTMDet.train()`, **`EMAHook(update_buffers: false)`** in `rlhf_common.yaml`, and decoding via the head's own `distance2obb`. |

---

## Part 3 — Box-Adaptive, Zoom-Aware Rotated NWD (R-NWD) & Decoupled Formulation

### 3.1 Exact Closed-Form Rotated 2-Wasserstein Distance ($W_2$)

Standard NWD (Wang et al., 2021; Xu et al., *ISPRS JPRS* 2022) was designed for horizontal tiny objects. For rotated boxes $b = (c_x, c_y, w, h, \theta)$, we combine NWD's exponential normalization with GWD's 2D rotated Gaussian ellipse (Yang et al., ICML 2021):

$$
\mu = \begin{bmatrix} c_x \\ c_y \end{bmatrix}, \qquad
\Sigma = s \, R(\theta) \begin{bmatrix} w^2 & 0 \\ 0 & h^2 \end{bmatrix} R(\theta)^\top, \qquad s = \frac{1}{4}
$$

(We use $s = 1/4$ consistently for the inscribed-ellipse GWD/NWD mapping; $s = 1/12$ corresponds to a uniform rectangle.)

Although $W_2^2(\mathcal{N}_1, \mathcal{N}_2) = \|\mu_1 - \mu_2\|_2^2 + \operatorname{tr}\!\big(\Sigma_1 + \Sigma_2 - 2(\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2})^{1/2}\big)$ involves matrix square roots, for any $2\times 2$ SPD matrix $M$, $\operatorname{tr}(M^{1/2}) = \sqrt{\operatorname{tr}(M) + 2\sqrt{\det(M)}}$. This yields an **exact, eigendecomposition-free closed form**:

$$
\begin{aligned}
\operatorname{tr}(\Sigma_1\Sigma_2) &= s^2\Big[(w_1^2 w_2^2 + h_1^2 h_2^2)\cos^2(\Delta\theta) + (w_1^2 h_2^2 + h_1^2 w_2^2)\sin^2(\Delta\theta)\Big] \\
\text{cross} &= \sqrt{\operatorname{tr}(\Sigma_1\Sigma_2)/s^2 + 2 w_1 h_1 w_2 h_2} \\
W_2(b_1, b_2) &= \sqrt{(c_{x1}-c_{x2})^2 + (c_{y1}-c_{y2})^2 + s\,(w_1^2 + h_1^2 + w_2^2 + h_2^2 - 2\,\text{cross}) + \epsilon}
\end{aligned}
$$

where $\Delta\theta = \theta_1 - \theta_2$ and $\epsilon = 10^{-4}$ keeps gradients smooth near $W_2 = 0$. Evaluated in `torch.float64` (to prevent `float32` quartic rounding error across 4–2,048 px boxes), this formula:
- Matches exact matrix square roots to $\sim 10^{-9}$.
- Evaluates to exact `0` across $\pi/2$ edge swaps $(w, h, \theta) \leftrightarrow (h, w, \theta \pm \pi/2)$, $\pi$ wraps, and arbitrary rotations of exact squares.
- Supplies smooth, directional gradients even on completely disjoint tiny rotated boxes where `RotatedIoU == 0`.

### 3.2 Why Zoom-Aware R-NWD Reshapes DPO Geometry

Define the localization log-affinity (energy-based surrogate log-likelihood):

$$
\log q_\theta(b \mid i) = -\frac{W_2(\hat{b}_i, b)}{C_{\text{pair}}}
$$

where $C_{\text{pair}}$ is a detached **box-adaptive, zoom-aware temperature scale** (in image pixels):

$$
C_{\text{pair}} = \sqrt{\left(c_0 \sqrt{w_w h_w}\right)^2 + \left(\frac{2\sigma_{\text{screen}}}{z_{\text{edit}}}\right)^2}, \qquad c_0 = 0.5, \; \sigma_{\text{screen}} = 2.0\text{ px}
$$

- **Why adaptive $c_0 \sqrt{w_w h_w}$?** Standard NWD uses a fixed dataset constant $C = 12.8$ px, which causes a 40× log-margin distortion between 10 px and 400 px objects. Scaling by $\sqrt{w_w h_w}$ gives exact multi-scale invariance.
- **Why the zoom quadrature term?** At high display zoom ($z_{\text{edit}} \ge 2\times$) or on large objects (200×100 px), the geometric term dominates. On a tiny 10×6 px box edited at low $0.5\times$ zoom, 2 screen pixels of mouse jitter equals 4 image pixels (~46° corner angular uncertainty), so the quadrature term automatically widens $C_{\text{pair}}$ from 4.0 px to 8.9 px—softening noisy low-zoom preference gradients without hurting crisp high-zoom edits. When zoom telemetry is absent (`zoom_edit = 0` or `None`), $\sigma_{\text{img}} = 0$ and $C_{\text{pair}}$ reduces cleanly to $c_0 \sqrt{w_w h_w}$.
- **Overshoot shield via the $W_2$ triangle inequality:** Because $W_2$ is a true metric, the preference difference is strictly bounded for every prediction $\hat{b}$:

$$
\left| \log q_\theta(b_w \mid i) - \log q_\theta(b_l \mid i) \right| = \frac{\left| W_2(\hat{b}_i, b_l) - W_2(\hat{b}_i, b_w) \right|}{C_{\text{pair}}} \le \frac{W_2(b_w, b_l)}{C_{\text{pair}}}
$$

The moment a grid point's prediction crosses the human box $b_w$ along the edit vector, the margin hits its triangle-inequality ceiling and its gradient drops to **zero**—eliminating the unbounded overshoot of quadratic Gaussian DPO and Forward KLD. Because the symmetric lower bound also flattens gradients on priors starting *behind* $b_l$, R-NWD preference loss is always paired with the SFT localization anchor on $b_w$.

| Localization Energy $\log q_\theta(b \mid i)$ | $\pi/2$ & Square Invariant? | Past Human Box $b_w$ | Behind Rejected Box $b_l$ | Scale-Invariant (10–400 px)? | Disjoint Tiny Box Grad? |
|---|---|---|---|---|---|
| **Draft Gaussian + von Mises** | No ($\pi/2$ swap error, $\cos 4\Delta\theta$ 4× noise) | Unbounded linear overshoot | Constant pull to $b_w$ | Yes (detached $\sigma_c$) | Yes |
| **Fixed-$C$ NWD** ($-W_2 / 12.8$) | Yes (rotated $W_2$) | Bounded; zero overshoot | Stalls (SFT handles) | **No** (40× margin distortion) | Yes |
| **Zoom-Aware R-NWD** ($-W_2 / C_{\text{pair}}$) **[Recommended]** | **Yes** (exact 0) | **Bounded; zero overshoot** | Stalls (resolved by SFT anchor) | **Yes** (+ low-zoom noise softening) | **Yes** |
| **Forward KLD** | Yes | Unbounded linear overshoot | Constant pull to $b_w$ | Yes | Yes ($\Sigma^{-1}$ unstable on extreme AR) |
| **ProbIoU Hellinger** | Yes | Pulls back toward $b_w$ | **Destabilizing sign flip** | Yes | Weak at large gaps |

### 3.3 Decoupled Feedback-to-Head Mapping & Exact-KL KTO

Every feedback type targets **only** the head that carries valid preference information:

| Feedback Event | Target Head | Recommended Preference Objective | SFT Anchor Interaction |
|---|---|---|---|
| **Edit** (same class, $\Delta_{\text{screen}} \ge 1.5\text{–}2$ px) | **Localization only** | R-NWD IPO (`ipo_margin = 0.5`) or R-NWD DPO (`beta_loc = 2.0`) with zoom-aware $C_{\text{pair}}$ | Final box $b_w$ in QFL + `RotatedIoULoss` (+ optional R-NWD SFT) |
| **Delete** (AI false positive) | **Classification only** | **Exact-KL KTO** (undesirable) or Paired-BG DPO ($-\beta_{\text{cls}}(z_\theta - z_{\text{ref}})$) | Excluded from `gt_instances`; optional explicit hard negative (`hard_negative_weight = 5.0` in B2/B3) |
| **Add** (missed object) | **Classification only** | **Exact-KL KTO** (desirable) or Paired-BG DPO ($+\beta_{\text{cls}}(z_\theta - z_{\text{ref}})$) | Final box $b_w$ in QFL + `RotatedIoULoss` |
| **Relabel** ($c_{\text{old}} \to c_{\text{new}}$) | **Classification only** | **Exact Independent-Bernoulli DPO:** $\beta_{\text{cls}}[(z_{\text{new}} - z_{\text{old}}) - (z^{\text{ref}}_{\text{new}} - z^{\text{ref}}_{\text{old}})]$ | Final box $(b, c_{\text{new}})$ in QFL + `RotatedIoULoss` |
| **Unviewed region** | **SFT Negative Mask** | None (or optional KL-to-ref distillation on viewed untouched regions) | Zero `label_weights` where `unviewed_mask == 1` and `label == bg` |

For **Exact-KL KTO** on deletions and additions, RTMDet-R's independent sigmoid head lets us compute the per-point KL divergence $z_0$ analytically with **zero Monte Carlo variance**:

$$
\operatorname{KL}\!\big(\operatorname{Bern}(\sigma(z_\theta)) \,\|\, \operatorname{Bern}(\sigma(z_{\text{ref}}))\big)
= \sigma(z_\theta)\big(\log\sigma(z_\theta) - \log\sigma(z_{\text{ref}})\big)
+ (1 - \sigma(z_\theta))\big(\log\sigma(-z_\theta) - \log\sigma(-z_{\text{ref}})\big)
$$

Set $\lambda_D, \lambda_U$ by Ethayarajh et al.'s class-imbalance rule ($\lambda_D n_D \approx \lambda_U n_U$) so high-volume deletions do not drown out rarer additions.

### 3.4 Frozen R-NWD Reference Assignment on Augmented Images

To keep student and reference log-ratios strictly comparable without losing tiny rotated objects or breaking under augmentation:
1. Run the frozen reference model on the **same augmented batch** as the student.
2. Compute top-$k$ priors (`max_points = 8`, affinity threshold `0.15`, guaranteed top-1 fallback) directly on the unfiltered flattened prior grid using R-NWD affinity:
   - **Deletions:** $\text{affinity} = \exp(-W_2(\hat{b}_{\text{ref}}, b_l) / C_l) \cdot (0.25 + 0.75 \, \sigma(z^{\text{ref}}_{c_l}))$, excluding priors owned by approved final boxes.
   - **Edits:** $\text{affinity} = \max\!\big(\exp(-W_2(\hat{b}_{\text{ref}}, b_w)/C_{\text{pair}}),\; \exp(-W_2(\hat{b}_{\text{ref}}, b_l)/C_{\text{pair}})\big)$.
   - **Additions & Relabels:** $\text{affinity} = \exp(-W_2(\hat{b}_{\text{ref}}, b_w) / C_w)$.
3. Normalize weights across each pair's active points (length-normalized weighted mean so margins stay comparable across object sizes and FPN levels).

---

## Part 4 — Telemetry Pipeline, Schema, and Propensity Calibration

Four offline preprocessing steps turn raw annotation-tool logs and viewport traces into clean inputs for `PrefDOTADataset`:

1. **Screen-pixel jitter filtering:** Measure candidate edit magnitude in *screen* pixels via $\Delta_{\text{screen}} = W_2(b_{\text{AI}}, b_{\text{final}}) \cdot z_{\text{edit}}$. Reclassify edits below ~1.5–2.0 screen pixels as accepted boxes rather than edit pairs. This preserves real sub-pixel refinements at 4× zoom while discarding meaningless 4 px mouse bumps at 0.5× zoom.
2. **Spatial `unviewed_mask` generation:** Rasterize the union of viewport polygons meeting minimum dwell (e.g., $\ge 0.5\text{ s}$) and inspectability zoom; store the bitwise complement as a binary mask (`1 = unviewed`, `0 = viewed`) or pass `viewport_coverage` / `unviewed_polygons` directly to `LoadUnviewedMask`, which propagates it through `Resize`, `RandomFlip`, and `PrefRandomRotate` using nearest-neighbor interpolation.
3. **Propensity & reliability pair weighting:** Fit an examination propensity model $e_i = P(\text{examined} \mid \text{viewport, on-screen size, zoom, dwell})$ calibrated on a permanent 5%–10% slice of **zero-prefill images**, clipping inverse-propensity weights at `10.0`:
   $$
   w_{\text{pair}} = \min\!\left(\frac{1}{e_i},\, 10.0\right) \cdot r_{\text{annotator}} \cdot g_{\text{edit}}
   $$
4. **Synchronized pair augmentation:** `PrefDOTADataset` loads final, ignore, and rejected boxes together so `RandomFlip` transforms both sides identically. Whenever rotation augmentation is used, use **`PrefRandomRotate`** (which remaps `pref['role']` and `pref['pairs']` through `Rotate._filter_invalid` and cleanly drops any pair whose chosen or rejected box leaves the image). Keep Mosaic and MixUp **disabled**, as pasting tiles breaks viewport exposure semantics.

**Per-image JSON record format (`PrefDOTADataset`):**

```json
{
  "file_name": "scene42/tile_000123.jpg",
  "reviewed_classes": ["small-vehicle", "large-vehicle"],
  "viewport_coverage": [
    {"poly": [[0, 0], [512, 0], [512, 512], [0, 512]], "max_zoom": 2.0, "dwell_s": 14.2}
  ],
  "final_instances": [
    {"id": "f1", "poly": [300, 130, 350, 130, 350, 150, 300, 150], "label": "small-vehicle", "origin": "edited"}
  ],
  "ignore_instances": [
    {"poly": [520, 520, 560, 520, 560, 540, 520, 540]}
  ],
  "pairs": [
    {
      "pair_id": "tile_000123:0", "type": "edit", "weight": 0.88, "edit_iou": 0.62, "zoom_edit": 2.0,
      "chosen": "f1", "chosen_label": "small-vehicle",
      "rejected": {"poly": [295, 132, 342, 132, 342, 152, 295, 152], "label": "small-vehicle", "score": 0.71}
    },
    {
      "pair_id": "tile_000123:1", "type": "delete", "weight": 1.0,
      "chosen": null, "chosen_label": null,
      "rejected": {"poly": [685, 74, 715, 74, 715, 86, 685, 86], "label": "large-vehicle", "score": 0.44}
    },
    {
      "pair_id": "tile_000123:2", "type": "add", "weight": 0.8,
      "chosen": "f2", "chosen_label": "small-vehicle", "rejected": null
    },
    {
      "pair_id": "tile_000123:3", "type": "relabel", "weight": 0.9,
      "chosen": "f3", "chosen_label": "large-vehicle",
      "rejected": {"poly": [370, 398, 430, 398, 430, 422, 370, 422], "label": "small-vehicle", "score": 0.65}
    }
  ]
}
```

---

## Part 5 — Experimental Roadmap, Bias Guardrails, and Training Defaults

Treat preference alignment as a falsifiable hypothesis evaluated on an **independently drawn, zero-prefill gold evaluation set** (dual-annotated with adjudication; report rotated mAP50, mAP75, and mAP50:95):

1. **B0 (Reference Baseline):** Evaluate the deployed SFT checkpoint ($\pi_{\text{ref}}$) on the gold set and held-out edit/deletion rates.
2. **B1 (Masked SFT):** Fine-tune on final verified boxes with explicit `unviewed_mask` + ignore negative zeroing. Compare against unmasked SFT to quantify recall gains from viewport masking.
3. **B2 (Masked SFT + Explicit Hard Negatives — Primary Non-RL Baseline):** Upweight QFL background loss (`hard_negative_weight = 5.0`) inside deleted AI boxes. Any preference objective must beat `B2` on gold mAP or live edit reduction to justify its added complexity.
4. **B3 (B2 + Auxiliary R-NWD SFT Loss):** Add `0.5 * (1 - R-NWD)` on SFT positive priors alongside `RotatedIoULoss`—especially helpful on tiny rotated objects (e.g., SODA-A vehicles) where `RotatedIoU` vanishes. (`B3b` tests untouched-region KL distillation.)
5. **B4 (Score Ranking):** Bradley-Terry ranking of approved vs. deleted box scores without a reference model.
6. **P0 (Primary Preference Architecture — Decoupled R-NWD IPO + Exact-KL KTO):** Localization-only zoom-aware R-NWD IPO on edits (`ipo_margin = 0.5`), classification-only Exact-KL KTO on deletions/additions (`beta_cls = 0.3`, `z0 = 'exact_kl'`), and Exact Independent-Bernoulli DPO on relabels.
7. **P1–P4 (Preference Ablations):** Swap edit/unpaired objectives to logistic DPO (`P1`, `beta_loc = 2.0`), unified R-NWD IPO (`P2`), unified Exact-KL KTO (`P3`), and set-level R-NWD DPO (`P4`).
8. **R1 / R2 (Reward-Driven Alternatives):** Perturbed-candidate RWR (`R1`); learned acceptance / expected-IoU reward model (`R2`, future work) for score calibration (ECE), reranking, and active-learning queue routing.

### Human-Bias Guardrails & Conservative Fine-Tuning Defaults

- **Untouched prefilled boxes are weak, effort-biased evidence:** Beck et al. (*HDSR*, 2026; $N = 2{,}784$) showed reviewers miss significantly more AI errors when corrections take extra effort; Gutiérrez et al. (arXiv:2510.21798 v3, 2026) documented anchoring and disagreement collapse; Kassem Sbeyti et al. (2026) warned that miscalibrated visual cues can induce automation bias on untouched boxes. Down-weight untouched prefilled boxes relative to edited/zero-prefill labels and keep a permanent 5%–10% zero-prefill audit stream.
- **Benchmark AP vs. human acceptance tradeoff:** Strafforello et al. (ECCV 2024W; $N = 123$) found humans often prefer boxes enlarged by 1.5×–2× even as tight AP drops. Decide explicitly whether your KPI is tight geometric mAP75 or reduced annotator edit burden before selecting between `B2` and `P0`.
- **Anti-collapse defaults:**
  - AdamW at **1/10th the base SFT learning rate** (`4e-5` for SODA-A DINOv3, `2.5e-5` for DOTA RTMDet-R), weight decay `0.05` (0 on biases/norms), **fp32** (`OptimWrapper`, avoiding bf16 rounding on early logit deltas).
  - Global `_BatchNorm` freezing (`freeze_bn = True`) paired with **`EMAHook(update_buffers = False)`**.
  - **50% clean original training images (SFT-only) + 50% telemetry images** per batch via `MultiSourceSampler` to prevent catastrophic forgetting and self-reinforcing feedback loops.
  - Fine-tune neck + head first (with frozen backbone); unfreeze backbone only if gold-set mAP improves.
  - Monitor `pref_edit_chosen_drift` and `pref_kto_kl_z0` every 50 iterations: if `pref_edit_chosen_drift` turns persistently negative while `pref_edit_acc > 0.90`, likelihood displacement is underway—lower `lambda_edit` or tighten `ipo_margin`.
  - Split validation strictly by geographic scene/tile group (`HoldoutDOTADataset`), held-out annotators, and forward timestamps, then confirm offline winners with a session-interleaved online A/B test.

---

## Part 6 — Implementation in This Repository

Everything lives in the self-contained package [`mmrotate/rlhf/`](../../mmrotate/rlhf/) (zero upstream files modified) with one YAML config per arm under [`configs/soda_dinov3_rlhf/`](../../configs/soda_dinov3_rlhf/):

| Arm | Config | Objective / Addition over B1 SFT Anchor | Ref Model |
|---|---|---|---|
| **B0** | `configs/soda_dinov3_rlhf/b0_reference.yaml` | Plain SFT deployed model (reference) | — |
| **B1** | `configs/soda_dinov3_rlhf/b1_sft.yaml` | Masked SFT (`unviewed_mask` + ignore boxes zeroed) | No |
| **B2** | `configs/soda_dinov3_rlhf/b2_hardneg.yaml` | B1 + deleted AI boxes as upweighted hard negatives (`5.0×`) | No |
| **B3** | `configs/soda_dinov3_rlhf/b3_hardneg_rnwd.yaml` | B2 + auxiliary `0.5 * (1 - R-NWD)` SFT box loss | No |
| **B3b** | `configs/soda_dinov3_rlhf/b3_hardneg_distill.yaml` | B2 + untouched-region Bernoulli KL distillation to ref | Yes |
| **B4** | `configs/soda_dinov3_rlhf/b4_rank.yaml` | B1 + Bradley-Terry score ranking (approved > deleted) | No |
| **P0** | `configs/soda_dinov3_rlhf/p0_decoupled_rnwd.yaml` | **Primary preference arm:** Decoupled R-NWD IPO (edits) + Exact-KL KTO (del/add) + Exact-Bernoulli DPO (relabels) | Yes |
| **P1** | `configs/soda_dinov3_rlhf/p1_dpo.yaml` | Decoupled box-level R-NWD DPO (logistic ablation of P0) | Yes |
| **P2** | `configs/soda_dinov3_rlhf/p2_ipo.yaml` | Unified box-level R-NWD IPO (`ipo_margin: 0.5`) | Yes |
| **P3** | `configs/soda_dinov3_rlhf/p3_kto.yaml` | Unified Exact-KL KTO (`z0: exact_kl`) | Yes |
| **P4** | `configs/soda_dinov3_rlhf/p4_set_dpo.yaml` | Set-level R-NWD DPO (ablation of P1) | Yes |
| **R1** | `configs/soda_dinov3_rlhf/r1_rwr.yaml` | Reward-weighted regression on perturbed candidates (R-NWD) | No |

### Key Modules in `mmrotate/rlhf/`

- `likelihood.py`: `rotated_w2_distance` (closed-form `float64`), `zoom_aware_c_pair`, `rnwd_log_prob`, `rnwd_similarity`, decoupled `pair_log_probs` (with exact independent-Bernoulli relabels), plus legacy `loc_log_prob`.
- `assign.py`: `assign_points_rnwd` (tiny-object-safe R-NWD affinity with top-1 fallback) and `build_pair_batch` (`assign_mode='rnwd'` or `'assigner'`).
- `objectives.py`: `decoupled_pref_losses`, `exact_bernoulli_kl`, `rnwd_sft_loss`, `dpo`, decoupled `ipo`, `kto` (`z0='exact_kl'`), `set_dpo`, `rank`, `bernoulli_kl`, and `rwr`.
- `pref_head.py`: `PrefRotatedRTMDetSepBNHead` (explicit spatial `unviewed_mask` & ignore negative masking, auxiliary R-NWD SFT loss, decoupled preference losses).
- `pref_detector.py`: `PrefRTMDet` (hidden frozen reference sharing frozen backbone, global `_BatchNorm.eval()` freezing).
- `datasets.py` & `transforms.py`: `PrefDOTADataset`, `HoldoutDOTADataset`, `LoadUnviewedMask`, `PrefRotate`, `PrefRandomRotate`, `PackPrefDetInputs`.

See [`configs/soda_dinov3_rlhf/README.md`](../../configs/soda_dinov3_rlhf/README.md) and [`tools/rlhf/README.md`](../../tools/rlhf/README.md) for full training, telemetry conversion, and smoke-test commands, and run `pytest tests/test_rlhf` to verify the suite.

---

## References

1. **Pinto et al. (ICML 2023)** — *Tuning Computer Vision Models with Task Rewards*, [arXiv:2302.08242](https://arxiv.org/abs/2302.08242).
2. **Caicedo & Lazebnik (ICCV 2015)** — *Active Object Localization with Deep Reinforcement Learning*, [arXiv:1511.06015](https://arxiv.org/abs/1511.06015).
3. **Liu et al. (ICCV 2025)** — *Visual-RFT: Visual Reinforcement Fine-Tuning*, [arXiv:2503.01785](https://arxiv.org/abs/2503.01785).
4. **Falcon Perception-HD (2026 preprint)** — *High Density Perception via Reinforcement Learning*, [arXiv:2608.18881](https://arxiv.org/abs/2608.18881).
5. **Rafailov et al. (NeurIPS 2023)** — *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, [arXiv:2305.18290](https://arxiv.org/abs/2305.18290).
6. **Azar et al. (AISTATS 2024)** — *A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO)*, [arXiv:2310.12036](https://arxiv.org/abs/2310.12036).
7. **Ethayarajh et al. (ICML 2024)** — *KTO: Model Alignment as Prospect Theoretic Optimization*, [arXiv:2402.01306](https://arxiv.org/abs/2402.01306).
8. **Wallace et al. (CVPR 2024)** — *Diffusion Model Alignment Using Direct Preference Optimization (Diffusion-DPO)*, [arXiv:2311.12908](https://arxiv.org/abs/2311.12908).
9. **Razin et al. (ICLR 2025)** — *Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization*, [arXiv:2410.08847](https://arxiv.org/abs/2410.08847).
10. **Mouiche & Bahi (2026 preprint)** — *Gradient-Gated DPO: Stabilizing Preference Optimization in Language Models*, [arXiv:2605.02626](https://arxiv.org/abs/2605.02626).
11. **Yang et al. (ICML 2021)** — *Rethinking Rotated Object Detection with Gaussian Wasserstein Distance Loss (GWD)*, [PMLR v139](https://proceedings.mlr.press/v139/yang21l/yang21l.pdf).
12. **Wang et al. (2021) / Xu et al. (*ISPRS JPRS* 2022)** — *A Normalized Gaussian Wasserstein Distance for Tiny Object Detection (NWD)*, [arXiv:2110.13389](https://arxiv.org/abs/2110.13389).
13. **Xu et al. (ECCV 2022)** — *RFLA: Gaussian Receptive Field Based Label Assignment for Tiny Object Detection*, [ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136690518.pdf).
14. **Yang et al. (TPAMI 2022)** — *Detecting Rotated Objects as Gaussian Distributions and Its 3-D Generalization*, [arXiv:2209.10839](https://arxiv.org/abs/2209.10839).
15. **Strafforello et al. (ECCV 2024 Workshops)** — *Aligning Object Detector Bounding Boxes with Human Preference*, [arXiv:2408.10844](https://arxiv.org/abs/2408.10844).
16. **Gutiérrez et al. (ICML 2026 Pluralistic Alignment Workshop)** — *Does AI Assistance Preserve or Collapse Disagreement?*, [arXiv:2510.21798](https://arxiv.org/abs/2510.21798).
17. **Beck, Eckman, Kern & Kreuter (*Harvard Data Science Review* 2026)** — *Bias in the Loop: How Humans Evaluate AI-Generated Suggestions*, [arXiv:2509.08514](https://arxiv.org/abs/2509.08514).
18. **Kassem Sbeyti et al. (2026 preprint)** — *Localization-Aware Visual Cues for Scalable Annotation Review*, [arXiv:2605.12303](https://arxiv.org/abs/2605.12303).
19. **Joachims et al. (WSDM 2017)** — *Unbiased Learning-to-Rank with Biased Feedback*.
20. **Papadopoulos et al. (CVPR 2016)** — *We Don't Need No Bounding-Boxes: Training Object Class Detectors Using Only Human Verification*.
21. **Konyushkova et al. (CVPR 2018)** — *Learning Intelligent Dialogs for Bounding Box Annotation*.
22. **Liu et al. (ECCV 2022)** — *Robust Object Detection with Inaccurate Bounding Boxes (OA-MIL)*, [arXiv:2207.09697](https://arxiv.org/abs/2207.09697).
23. **Oksuz et al. (ICCV 2021)** — *Rank & Sort Loss for Object Detection and Instance Segmentation*, [arXiv:2107.11669](https://arxiv.org/abs/2107.11669).
24. **Lyu et al. (2022)** — *RTMDet: An Empirical Study of Designing Real-Time Object Detectors*, [arXiv:2212.07784](https://arxiv.org/abs/2212.07784).
