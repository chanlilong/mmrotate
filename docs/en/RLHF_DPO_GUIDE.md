# RL / DPO Post-Training of Rotated RTMDet from Annotator Edit Telemetry: Verdict, Formulation, and Build Plan

Yes, your telemetry can improve the detector, but the literature says most of the gain will come from treating the corrected boxes as clean, exposure-weighted supervision with the deleted AI boxes as on-policy hard negatives. A DPO-style preference term on top of that is a sensible, novel extra (there is no published precedent for DPO on a dense one-stage rotated detector), and it should be judged against strong supervised baselines in ablations rather than assumed to win.

## TL;DR

- **Verdict:** Reward/RL post-training of detectors works in published studies. Pinto et al. (ICML 2023) took a Pix2Seq-style model from 39 to 54 mAP with REINFORCE, and Falcon Perception-HD (2026) used GRPO with a Hungarian set reward. Every such success relies on an *autoregressive, sampleable* policy and *on-policy* rewards. You have neither: an NMS-based dense detector and logged, off-policy human edits. For you, "RL" reduces to offline preference learning, and its realistic added value over supervised fine-tuning (SFT) on the final boxes is (a) penalties targeted at the model's own displayed mistakes, (b) a reference-anchored trust region that limits forgetting, and (c) learning *systematic directional* human corrections and confidence calibration.
- **Formulation:** Define $\log \pi(y \mid x)$ for RTMDet-R as a sum over a *frozen, reference-computed assignment* of points. Each point contributes a Bernoulli term on its sigmoid class logit plus a fixed-scale Gaussian/von Mises localization term on the decoded $(x, y, \log w, \log h, 2\theta)$ box. With fixed scales, the normalizers cancel in the DPO log-ratio, and the loss reduces to two simple, exact forms. Deletions and additions become a logistic loss on the logit shift relative to the reference, $\beta\,(z_\theta - z_{\text{ref}})$. Edits become a logistic loss on the projection of the predicted-box shift onto the human edit direction. Always add an SFT anchor on the final boxes, because the pure DPO term will otherwise overshoot past the human box.
- **Build priorities:** (1) An exposure/propensity model from viewport and zoom, with unviewed regions marked as *ignore*. (2) An independently drawn (not AI-prefilled) gold evaluation set. (3) Per-box model-version, score, prior-index, and display-threshold logging. (4) SFT + hard-negative baseline first, then box-level DPO/KTO as an ablation. (5) An acceptance/IoU-predictor "reward model" for calibration, reranking, and active learning.

## Key Findings

1. **RL on vision outputs is real but architecture-specific.** Pinto et al. ("Tuning computer vision models with task rewards", ICML 2023, arXiv 2302.08242) pretrain by MLE and then tune with REINFORCE. They use two samples per image: one gives the gradient, the other gives the baseline reward. Their detector is a ViT-B/16 encoder with a 6-layer autoregressive decoder emitting boxes as discretized tokens (1000 buckets, plus class and confidence tokens). Reward tuning improved mAP from 39 to 54, with "much higher recall" and learned box confidences.\[1\] The authors note that REINFORCE from scratch "is most likely unfeasible due to the large output space and reward sparsity".\[1\] It works only because the MLE model provides a good sampler. They also explicitly suggest human feedback as a future reward.\[1\]
2. **2025–2026 work confirms the pattern for set-structured outputs.** Visual-RFT (ICCV 2025, arXiv 2503.01785) applies GRPO with an IoU-plus-confidence reward to Qwen2-VL detection outputs.\[2\]\[3\] Falcon Perception-HD (arXiv 2608.18881) applies GRPO with a Hungarian-matched reward that penalizes false negatives and false positives.\[4\] It raised the Dense split from 72.3 to 80.5 and cut the redundant-mask rate from 5.7% to 0.7% with NMS active.\[5\]\[6\] Both rely on sampling multiple outputs from an autoregressive policy. A one-stage dense detector has no such native sampler.
3. **Humans have systematic box preferences that differ from IoU-optimal boxes, which is exactly what a preference signal can carry beyond SFT.** Strafforello et al. (ECCV 2024 Workshops, arXiv 2408.10844) ran a user study (N = 123). Humans preferred detections upscaled by 1.5× or 2× "even if the corresponding AP is close to 0". An asymmetric regression loss aligned detectors better with these preferences.\[7\]\[8\] If your annotators consistently enlarge, shrink, or rotate AI boxes in one direction, that bias is learnable. Be careful, though: it may hurt benchmark mAP while helping user acceptance.
4. **Human verification and edit signals are powerful supervision, a long-established result.** Papadopoulos et al. (CVPR 2016) trained detectors from yes/no verification of machine boxes "almost as good as" fully supervised ones, with a 6×–9× cut in annotation time.\[9\] Konyushkova et al. (CVPR 2018) learned annotation dialogs, including an agent that predicts the probability that a box will be accepted.\[10\] That is essentially the reward model you can train from your accept/edit/delete logs.
5. **Your preference data is biased by exposure and automation bias.** In a controlled study with 120 participants, Kassem Sbeyti et al. (Karlsruhe Institute of Technology, arXiv 2605.12303, May 2026) found that uncertainty cues improved label quality and speed by redirecting annotator effort "away from well-localized boxes". Participants edited low-uncertainty boxes less often, which the authors say would amount to automation bias if the uncertainty estimates were miscalibrated. A counterbalanced video pre-annotation A/B study with 18 volunteers (Gutiérrez et al., arXiv 2510.21798) found that pre-annotations cut annotation time by 35% for 72% of participants. The same study logged 24.20% of AI segments accepted unchanged and frames high acceptance as possible anchoring. So an "untouched" box is weak evidence. Counterfactual learning-to-rank (Joachims et al., WSDM 2017) gives the fix: propensity-weight each implicit signal by the probability it was actually examined.\[11\]\[12\] Your viewport and zoom logs are the propensity model.
6. **DPO has known failure modes that become sharper with near-identical pairs, which small box edits are.** Razin et al. (ICLR 2025, arXiv 2410.08847) show "likelihood displacement": chosen log-probabilities fall while the loss improves, driven by similar chosen/rejected pairs. In one reported LLM case, standard DPO lowered chosen and rejected log-likelihoods by 11.90 and 26.35 nats.\[13\]\[14\] For Gaussian box likelihoods, the derivation below shows that this shows up as overshoot along the edit direction. Hence the SFT anchor.
7. **Noisy-box robustness matters.** OA-MIL (Liu et al., ECCV 2022) shows that classification stays accurate under inaccurate boxes while localization degrades. That is why it treats each object as a bag of candidate boxes.\[15\]\[16\] Human edits made at low zoom are inaccurate boxes, so weight or ignore them.

## Part 1 — Literature Assessment

| Line of work | Representative sources | What it shows for your case |
|---|---|---|
| Reward fine-tuning of detectors | Pinto et al. ICML 2023; Visual-RFT ICCV 2025; Falcon Perception-HD 2026 | Metric-aligned RL helps *after* MLE, mainly on recall, duplicates and confidence.\[1\] It needs on-policy sampling, which your logged data lacks. |
| Sequential-glimpse RL for localization | Caicedo & Lazebnik ICCV 2015; Mathe et al. CVPR 2016 | Historical. RL is the *architecture* (an agent moving a box), not post-training.\[1\] It does not transfer to RTMDet. |
| DPO family | DPO (Rafailov et al. NeurIPS 2023); IPO; KTO (Ethayarajh et al. 2024); SimPO/ORPO/CPO | DPO needs $\log \pi(y \mid x)$ and a reference. KTO handles unpaired desirable/undesirable signals with separate weights $\lambda_D/\lambda_U$, which fits deletions (only rejected) and additions (only chosen).\[17\]\[18\] IPO bounds the margin.\[19\] |
| DPO with surrogate likelihoods | Diffusion-DPO (Wallace et al. CVPR 2024) | The closest precedent: DPO still works when $\log \pi$ is replaced by a tractable surrogate (there, the diffusion ELBO).\[20\] This justifies a surrogate box likelihood. |
| Preference/RL for VLM grounding | Visual-RFT; Task Preference Optimization (Yan et al., CVPR 2025, arXiv 2412.19326: learnable task tokens linking task heads to the MLLM, reporting a 14.6% overall multimodal improvement); hallucination DPO | Applies to autoregressive box-as-token models (Qwen-VL, Florence-2, PaliGemma), not dense heads.\[21\]\[22\]\[23\] |
| Ranking losses in detection | AP Loss; aLRP Loss (NeurIPS 2020); Rank & Sort Loss (ICCV 2021) | Pairwise "positive above negative" score ranking is mathematically the Bradley-Terry core of DPO without a reference. RS Loss reached 39.6 AP on Faster R-CNN, +3.4 over the FPN baseline and +2.2 over aLRP.\[24\]\[25\] This is evidence that pairwise score objectives are viable in dense detectors. |
| Human-in-the-loop annotation | Papadopoulos et al. CVPR 2016 (verification); Konyushkova et al. CVPR 2018 (dialogs, Q-learning) | Verification and edit signals are strong supervision.\[9\] An acceptance-probability model is a practical reward model.\[26\]\[27\] |
| Noisy boxes | OA-MIL ECCV 2022; DISCO (Zhou et al., arXiv 2308.12017, which builds on the observation that the true box usually lies in the aggregation region of proposals assigned to a noisy ground truth) | Treat low-precision edits as noisy and down-weight them, or refine them before using them as targets.\[28\] |
| Implicit feedback / off-policy | Joachims et al. WSDM 2017; Ai et al. SIGIR 2018 | Inverse-propensity weighting for unexamined items.\[12\] Viewport + zoom = examination propensity. |
| Automation/anchoring bias | arXiv 2605.12303 (Kassem Sbeyti et al.); arXiv 2510.21798 (Gutiérrez et al.); "Bias in the Loop" (Beck, Eckman, Kern & Kreuter, Harvard Data Science Review 8(2), 2026: in a randomized experiment, 2,784 participants flagged fewer AI errors when correcting them took more effort) | Prefilled boxes are accepted too readily, and the more effort a correction takes, the more errors slip through. Evaluate on independently drawn gold labels. |
| Probabilistic / Gaussian boxes | KL-Loss (He et al. CVPR 2019); GFL/DFL; GWD (ICML 2021); KLD (NeurIPS 2021, TPAMI ext. arXiv 2209.10839); KFIoU; ProbIoU | These give a likelihood over boxes. Gaussian modeling of rotated boxes removes the boundary-discontinuity and square-like problems "regardless how the rotated BBox is defined".\[29\]\[30\] |
| Rotated RTMDet | Lyu et al. arXiv 2212.07784; MMRotate 1.x | RTMDet-R adds a 1×1 angle conv and a rotated box coder, and swaps GIoU for Rotated IoU loss. RTMDet-R-l with COCO pretraining reported 81.33% mAP on DOTA-v1.0.\[31\]\[32\] |

**When does preference learning beat SFT on the final boxes?** The final edited set is effectively ground truth, so SFT on it captures most of the signal. The preference pair adds information in four ways:
1. **On-policy hard negatives.** Deleted boxes sit at exactly the locations where the deployed model was confidently wrong. SFT can use these too (as negatives at those points), so this advantage belongs to the *data*, not to DPO.
2. **The direction of correction.** The pair (AI box → human box) records *how* the model was wrong. Under the Gaussian likelihood below, DPO's gradient is literally a push along $b_w - b_l$. SFT only sees the endpoint.
3. **A reference-relative trust region.** DPO saturates once the margin is large, and it only moves outputs relative to $\pi_{\text{ref}}$. That tends to cause less collateral drift than a full re-fit on a small, biased feedback set.
4. **Calibration.** Accept/delete outcomes are labels for "would a human keep this box at this score". These are best used through an acceptance model or a score-only preference term.

DPO *loses* to SFT when edits are tiny (pairs nearly identical, so likelihood displacement and noise dominate), when feedback covers a narrow slice of the distribution, and when users are anchored (rejected and chosen are both wrong). The defensible plan is SFT + hard negatives as the main model, with DPO/KTO as an auxiliary term whose value is established by ablation.

## Part 2 — DPO Formulation for Rotated RTMDet (Proposed Design)

### 2.1 What RTMDet-R outputs (MMRotate 1.x)

The head is `RotatedRTMDetSepBNHead` (`mmrotate/models/dense_heads/rotated_rtmdet_head.py`).\[33\] Per FPN level (strides 8/16/32) it emits:\[34\]
- `cls_scores` of shape (N, C, H, W): sigmoid logits.\[34\]
- `bbox_preds` of shape (N, 4, H, W): tblr distances, scaled by stride.\[34\]
- `angle_preds` of shape (N, 1, H, W): decoded by the angle coder.\[34\]

Boxes are decoded with `distance2obb(priors, [tblr, angle], angle_version='le90')`.\[34\]\[35\] The default DOTA configs use:
- `DynamicSoftLabelAssigner` with `RBboxOverlaps2D` and `topk=13`.\[36\]
- `QualityFocalLoss(beta=2.0, loss_weight=1.0)` and `RotatedIoULoss(mode='linear', loss_weight=2.0)`.\[36\]
- AdamW with lr 2.5e-4 and weight decay 0.05, 36 epochs, linear warm-up, then cosine annealing.\[36\]
- `EMAHook` with `ExpMomentumEMA`, momentum 0.0002.\[36\]
- An augmentation pipeline of Resize(1024) → RandomFlip(h/v/diagonal, p = 0.75) → RandomRotate(p = 0.5, angle_range = 180, rect_obj_labels = [9, 11]) → Pad.\[36\] There is no Mosaic/MixUp.
- Test-time `nms_rotated` with IoU 0.1 and `score_thr=0.05`.\[36\]

In MMRotate, `loss_by_feat` dispatches per level through `multi_apply` to `loss_by_feat_single`.\[35\] The MMYOLO port flattens all levels instead.\[34\] Check your installed version's exact signature before subclassing.

### 2.2 Defining $\pi_\theta(y \mid x)$ for a dense detector

Let $y = \{(b_j, c_j)\}$ be a set of rotated boxes ($b = (x, y, w, h, \theta)$, le90) with classes. A dense detector has no native set likelihood, so define a **surrogate structured likelihood conditional on a fixed assignment** $A(y)$ that maps each target to a set of prior points $P_j$ with soft weights $a_{ij}$ ($\sum_i a_{ij} = 1$):

$$
\log \pi_\theta(y \mid x; A) = \sum_j \sum_{i \in P_j} a_{ij} \left[ \log \sigma\left(z^\theta_{i,c_j}\right) + \log q_\theta(b_j \mid i) \right] + \sum_{i \in B(y)} \log \sigma\left(-z^\theta_{i,c(i)}\right)
$$

Here $z^\theta_{i,c}$ is the class-$c$ logit at point $i$, and $B(y)$ are the points declared background for a rejected box.

**Localization likelihood (recommended default).** Use a fixed-scale Gaussian over normalized offsets plus a von Mises term on the doubled angle:

$$
\log q_\theta(b \mid i) = -\frac{1}{2}\left[ \left(\frac{\Delta x}{\sigma_c}\right)^2 + \left(\frac{\Delta y}{\sigma_c}\right)^2 + \left(\frac{\Delta \log w}{\sigma_s}\right)^2 + \left(\frac{\Delta \log h}{\sigma_s}\right)^2 \right] + \kappa \cos\big(2(\theta - \hat\theta_i)\big) + \text{const}
$$

- $\Delta$ is (target − prediction) using the decoded box $\hat b_i$.
- $\sigma_c = \alpha \sqrt{w_{\text{ref}}\, h_{\text{ref}}}$ is computed from the pair's *chosen* box and is detached.
- $\sigma_s$ and $\kappa$ are constants.

Because the scales are fixed per pair and identical for $\theta$ and the reference, the normalizing constants **cancel exactly** in $\log \pi_\theta - \log \pi_{\text{ref}}$. That is the property DPO needs.

The $2\theta$ term makes the likelihood $\pi$-periodic, which matches le90's ambiguity (a box at $\theta$ and $\theta \pm \pi$ is identical). For near-square boxes ($w/h \in [0.85, 1.18]$), $w/h$ swapping makes $\theta$ effectively $\pi/2$-periodic. Use $\cos(4\Delta\theta)$ there, or switch the localization energy to a Gaussian-distribution distance. Convert each box to $\mathcal{N}(\mu, \Sigma)$ with $\Sigma = R\,\operatorname{diag}(w^2/4,\, h^2/4)\,R^\top$ and use $\log q \propto -D(\mathcal{N}_b, \mathcal{N}_{\hat b})/\tau$ with $D$ = GWD or a symmetric KLD/Bhattacharyya. Yang et al. show that this representation is free of boundary discontinuity and the square-like problem regardless of the angle convention.\[37\] Its normalizer does not cancel exactly, so treat it as an energy-based approximation.

Avoid $1 - \text{RotatedIoU}$ as an energy inside $\log \pi$. It is flat (zero gradient) for non-overlapping boxes, its normalizer depends on $\theta$, and it adds a dependency on a differentiable rotated-IoU op. Keep RotatedIoULoss in the SFT anchor instead.

### 2.3 What the DPO loss reduces to (useful closed forms)

The DPO loss is

$$
\mathcal{L} = -\log \sigma\Big(\beta\big[\big(\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x)\big) - \big(\log \pi_\theta(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x)\big)\big]\Big)
$$

With the likelihood above and **the same point set $P$ for winner and loser**:

- **Edit pair (same class).** The class terms cancel. For one point with predicted Gaussian mean $\mu$ (normalized box params) and isotropic scale $\sigma$, the margin is

  $$
  h = \frac{\beta}{\sigma^2}\,(\mu_\theta - \mu_{\text{ref}})^\top (b_w - b_l).
  $$

  DPO is a logistic loss on the *projection of the model's shift onto the human edit direction*. It never pulls $\mu$ to $b_w$ specifically, so with unbounded steps it overshoots until the sigmoid saturates. Small edits ($\lVert b_w - b_l \rVert$ small) need large shifts to saturate, so overshoot is worst exactly where pairs are near-identical. This is the detection analogue of likelihood displacement, and it is why an SFT/NLL anchor on $b_w$ (or an IPO-style squared loss with a target margin) is mandatory.
- **Deletion pair (winner = background at the AI box's points, loser = AI box).** Because $\log \sigma(-z) - \log \sigma(z) = -z$, the margin is

  $$
  h = -\beta\,(z_\theta - z_{\text{ref}}) + \text{(loser localization term, optional)}.
  $$

  This is a soft hinge pushing the logit *below the reference*, with a built-in stop. It is "hard-negative mining with a trust region". QFL with target 0 would instead push toward zero without bound.
- **Addition (missed object).** The margin is $h = +\beta\,(z_\theta - z_{\text{ref}}) + \beta\,(\text{loc}_\theta - \text{loc}_{\text{ref}})$. Its points must come from the reference assigner run on the new box.
- **Class change ($b$ fixed, $c_{\text{old}} \to c_{\text{new}}$).** The margin is $h = \beta\big[\big(\log \sigma(z^\theta_{\text{new}}) - \log \sigma(z^\theta_{\text{old}})\big) - (\text{same for ref})\big]$.
- **Set-level vs box-level.** If $Y_w$ = the final set and $Y_l$ = the displayed AI set share untouched boxes with identical assignments, those terms cancel exactly. Set-level DPO is therefore $\sigma\big(\sum_{e \in \text{edits}} h_e\big)$: one sigmoid over the *sum* of per-edit margins, so one easy edit can saturate the whole image and hide the hard ones. **Recommendation:** use box-level pairs ($\sum_e -\log \sigma(h_e)$), grouped and normalized per image. Use set-level DPO only as an ablation.

### 2.4 Mapping each feedback type

| Feedback | Chosen | Rejected | Loss | Weight |
|---|---|---|---|---|
| Edited box | final box $b_T$ | AI box $b_0$ | DPO (edit form) + SFT on $b_T$ | $\text{exposure} \times \text{reliability} \times g\big(1 - \text{IoU}(b_0, b_T)\big)$ |
| Intermediate trajectory | $b_T$ | $b_t$ for $t < T$ where $\text{IoU}(b_t, b_T) <$ IoU threshold | extra pairwise terms (Plackett-Luce only if IoU to $b_T$ is monotone) | lower, e.g. 0.3× |
| Deleted box | background at $P(b_{\text{AI}})$ | AI box | DPO (deletion form) or KTO-undesirable | exposure × score shown |
| Added box | new box | background | DPO (addition form) or KTO-desirable + SFT | exposure |
| Untouched, viewed | — | — | SFT target (or KTO-desirable) | exposure propensity (weak) |
| Untouched, not viewed | — | — | ignore region (no loss), optional KL-to-ref distillation | 0 |
| Relabel | $(b, c_{\text{new}})$ | $(b, c_{\text{old}})$ | DPO (class form) + SFT | reliability |

Treat intermediate boxes with caution. Users often overshoot while dragging, so an intermediate box is not necessarily worse than the final one by an amount proportional to its index. Only use pairs where IoU with the final box is clearly lower.

### 2.5 Assignment: freeze it, and use the reference

The assignment must be identical for $\theta$ and ref; otherwise the log-ratios are not comparable. Compute it per batch from the **reference model's** outputs on the *same augmented image*:
- **Chosen boxes (edits/additions):** run `DynamicSoftLabelAssigner` (topk 13) with reference predictions and the chosen box as GT. Take its positive points and use the soft assigned metrics, normalized, as $a_{ij}$.
- **Rejected AI boxes (deletions):** best is the logged pre-NMS prior index (and its NMS cluster) that produced the box. Otherwise take the points whose reference-decoded box has $\text{RIoU} > 0.5$ with $b_{\text{AI}}$, top-k by reference score.
- **Edit pairs:** use the *union* of points from chosen and rejected for both terms.

Aggregate within a pair by the weighted mean over points (a length-normalized log-likelihood, as in SimPO). This keeps margins comparable across object sizes and FPN levels.

### 2.6 Batch loss — PyTorch/MMEngine-style pseudo-code

```python
# K = total preference pairs in batch, k = max points per pair (pad + mask)
# pref tensors are built in the head from data_samples[i].pref_instances
def dpo_terms(logits, boxes, pairs, beta, alpha=0.1, sig_s=0.1, kappa=4.0):
    # logits: (B, Npts, C) raw cls logits; boxes: (B, Npts, 5) decoded le90 (fp32)
    b, p, m, a = pairs.img_idx, pairs.pt_idx, pairs.pt_mask, pairs.pt_w   # (K,), (K,k), (K,k), (K,k)
    z = logits[b[:, None], p]                                  # (K, k, C)
    bx = boxes[b[:, None], p]                                  # (K, k, 5)
    zc_w = z.gather(-1, pairs.cls_w[:, None, None].expand(-1, z.size(1), 1)).squeeze(-1)
    zc_l = z.gather(-1, pairs.cls_l[:, None, None].expand(-1, z.size(1), 1)).squeeze(-1)

    def loc_ll(tgt):                                           # tgt: (K, 5)
        s = alpha * torch.sqrt(pairs.ref_w * pairs.ref_h)[:, None]        # fixed per pair, detached
        dx = (tgt[:, None, 0] - bx[..., 0]) / s
        dy = (tgt[:, None, 1] - bx[..., 1]) / s
        dw = (tgt[:, None, 2].log() - bx[..., 2].clamp_min(1e-3).log()) / sig_s
        dh = (tgt[:, None, 3].log() - bx[..., 3].clamp_min(1e-3).log()) / sig_s
        per = torch.where(pairs.square_like[:, None], 4.0, 2.0)          # 4θ for near-square
        ang = kappa * torch.cos(per * (tgt[:, None, 4] - bx[..., 4]))
        return -0.5 * (dx**2 + dy**2 + dw**2 + dh**2) + ang              # (K, k)

    # winner / loser per-point log-likelihoods by pair type
    lw = torch.where(pairs.w_is_bg[:, None], F.logsigmoid(-zc_l),
                     F.logsigmoid(zc_w) + loc_ll(pairs.box_w))
    ll = torch.where(pairs.l_is_bg[:, None], F.logsigmoid(-zc_w),
                     F.logsigmoid(zc_l) + loc_ll(pairs.box_l))
    wmean = lambda t: (t * a * m).sum(1) / (a * m).sum(1).clamp_min(1e-6)
    return wmean(lw), wmean(ll)                                # (K,), (K,)

def loss_by_feat(self, cls_scores, bbox_preds, angle_preds, batch_gt_instances,
                 batch_img_metas, batch_gt_instances_ignore=None, *, ref_outs, pairs):
    losses = super().loss_by_feat(cls_scores, bbox_preds, angle_preds,   # SFT anchor on FINAL boxes,
                                  batch_gt_instances, batch_img_metas,   # unviewed areas passed as ignore
                                  batch_gt_instances_ignore)
    with torch.autocast('cuda', enabled=False):
        lg, bx = self.flatten_and_decode(cls_scores, bbox_preds, angle_preds)       # fp32
        with torch.no_grad():
            lg_r, bx_r = self.flatten_and_decode(*ref_outs)
            pairs = self.assign_pairs_with_ref(lg_r, bx_r, pairs)    # fixed P, a_ij (once per batch)
            lw_r, ll_r = dpo_terms(lg_r, bx_r, pairs, self.beta)
        lw, ll = dpo_terms(lg, bx, pairs, self.beta)
        h = self.beta * ((lw - lw_r) - (ll - ll_r))                  # (K,)
        if self.loss_type == 'ipo':
            per_pair = (h / self.beta - 1.0 / (2 * self.beta)) ** 2
        else:
            per_pair = -F.logsigmoid(h)                              # stable
        w = pairs.weight                                             # exposure*reliability*edit-gap
        losses['loss_dpo'] = self.lambda_dpo * (w * per_pair).sum() / w.sum().clamp_min(1.0)
        # diagnostics: reward accuracy and chosen-loglik drift (detect displacement)
        losses['dpo_acc'] = (h > 0).float().mean().detach()
        losses['dpo_chosen_drift'] = (lw - lw_r).mean().detach()
    return losses
```

Wrapper model holding the frozen reference:

```python
@MODELS.register_module()
class DPORTMDet(RTMDet):            # mmdet single-stage RTMDet detector class
    def __init__(self, ref_cfg, ref_ckpt, **kw):
        super().__init__(**kw)
        ref = MODELS.build(ref_cfg); load_checkpoint(ref, ref_ckpt, map_location='cpu')
        ref.eval().requires_grad_(False)
        self._ref = [ref]           # list => not a registered submodule: excluded from optimizer, EMA, state_dict
    def loss(self, batch_inputs, batch_data_samples):
        ref = self._ref[0].to(batch_inputs.device)
        with torch.no_grad():
            ref_outs = ref.bbox_head(ref.extract_feat(batch_inputs))     # SAME augmented tensors
        outs = self.bbox_head(self.extract_feat(batch_inputs))
        gts, metas, ignores, pairs = unpack_pref_samples(batch_data_samples)
        return self.bbox_head.loss_by_feat(*outs, gts, metas, ignores, ref_outs=ref_outs, pairs=pairs)
```

Implementation notes:
- **Reference model.** Use the pre-fine-tune checkpoint, not the EMA weights. The EMA copy tracks $\theta$, so a moving reference weakens the trust region. A periodically refreshed reference is a valid later ablation.
- **Precision and numerics.** Run the DPO block in fp32, use `logsigmoid`, and clamp w/h before taking logs. Do not clamp logits, because that kills gradients.
- **BatchNorm.** Freeze BN statistics (`norm_eval`-style) during short fine-tunes. The default L configs use SyncBN.
- **Hyperparameters.** Start with $\beta \in \{0.05, 0.1, 0.3, 1.0\}$, $\lambda_{\text{dpo}} \in \{0.1, 0.5, 1.0\}$, and SFT weight 1.0. Select on the gold set, not on preference accuracy.
- **Collapse signal.** If `dpo_chosen_drift` trends negative while `dpo_acc` rises, you are seeing displacement or overshoot. Raise the SFT weight or switch to IPO.

### 2.7 Data extraction, schema, dataset and dataloader

**Extraction from the DB.**
1. Group edit events by (image, session, AI box id). Match AI box → final box by trajectory ID, never by IoU, because IoU matching mislabels crowded scenes.
2. Collapse undo/redo.
3. Drop abandoned sessions with no explicit submit.
4. Classify each AI box as accepted, edited, deleted or relabeled, and each new box as added.
5. Compute exposure per box: the fraction of the box inside the viewport, maximum zoom while visible, on-screen short side in pixels, and dwell time.
6. Label an edit as jitter (treat as accept) when the displacement is below about 1–2 *screen* pixels at the zoom used.

**Recommended per-image JSON record:**

```json
{
  "image_id": "tile_000123", "file_name": "scene42/tile_000123.png",
  "width": 1024, "height": 1024, "split_group": "scene42", "captured_at": "2026-08-14",
  "angle_version": "le90",
  "model_version": "rtmdet-r-l@2026-07-01", "display": {"score_thr": 0.30, "nms_iou": 0.10},
  "annotator": {"user_id": "u17", "reliability": 0.92, "session_id": "s981"},
  "viewport_coverage": [{"poly": [[0,0],[512,0],[512,512],[0,512]], "max_zoom": 2.0, "dwell_s": 14.2}],
  "ignore_regions": [{"poly": [[512,512],[1024,512],[1024,1024],[512,1024]]}],
  "final_instances": [
    {"id": "f1", "rbox": [311.2, 140.8, 52.0, 21.5, 0.41], "label": 3, "origin": "edited", "exposure": 0.95}
  ],
  "pairs": [
    {"pair_id": "p1", "type": "edit", "weight": 0.88, "edit_iou": 0.62,
     "chosen": {"rbox": [311.2, 140.8, 52.0, 21.5, 0.41], "label": 3},
     "rejected": {"rbox": [306.0, 142.0, 44.0, 20.0, 0.30], "label": 3, "score": 0.71, "prior_idx": 18233},
     "trajectory": [[308.1, 141.0, 49.0, 21.0, 0.36]]},
    {"pair_id": "p2", "type": "delete", "weight": 1.0, "chosen": null,
     "rejected": {"rbox": [700.0, 80.0, 30.0, 12.0, -0.9], "label": 5, "score": 0.44, "prior_idx": 4410}},
    {"pair_id": "p3", "type": "add", "weight": 0.8, "chosen": {"rbox": [90.0, 300.0, 18.0, 9.0, 1.2], "label": 3}, "rejected": null},
    {"pair_id": "p4", "type": "relabel", "weight": 0.9,
     "chosen": {"rbox": [400.0, 410.0, 60.0, 25.0, 0.1], "label": 2},
     "rejected": {"rbox": [400.0, 410.0, 60.0, 25.0, 0.1], "label": 7}}
  ]
}
```

**Dataset class and data sample.**
- Subclass `BaseDetDataset` (or DOTA's dataset) and have `parse_data_info` return one instance list in which **every box** carries `role` ∈ {final, chosen, rejected, ignore}, `pair_id`, `pair_type`, `weight`.
- Put all boxes into the single `gt_bboxes` RotatedBoxes tensor during loading. Then the built-in Resize/RandomFlip/RandomRotate transform winners, losers and ignore boxes *identically*, so you do not need to rewrite geometric transforms.
- A custom `PackPrefDetInputs` then splits them into `data_sample.gt_instances` (final boxes, the SFT anchor), `data_sample.pref_instances` (InstanceData: bboxes, labels, role, pair_id, pair_type, weight, prior_idx) and `data_sample.ignored_instances`.
- Transforms that *filter* boxes (rotation out-of-bounds filtering, crops, `FilterAnnotations`) index only the keys they know about. Carry a per-box integer `box_uid` in a field your transforms preserve (or re-index after each filtering transform), then drop any pair whose partner disappeared.
- Keep Mosaic/MixUp off. The DOTA RTMDet-R 3x configs do not use them,\[36\] and pasting images breaks the exposure/ignore semantics.
- With all boxes inside DetDataSample, the default `pseudo_collate` works unchanged.

**Sampling and splits.**
- Each batch should hold about 50% original training images (SFT only, which prevents forgetting) and 50% feedback images.
- Within feedback images, re-weight pair types so deletions (usually most numerous) do not dominate.
- Split by scene/geographic tile group (overlapping aerial tiles leak), hold out entire users, and keep a forward-in-time test slice to measure drift.

### 2.8 Baselines and ablations (run in this order)

1. **B0:** the deployed model (reference).
2. **B1:** SFT on final boxes only, with unviewed areas as ignore.
3. **B2:** B1 + deleted boxes as explicit negatives (QFL target 0 at their points, upweighted). This is the strongest "no-RL" baseline.
4. **B3:** B2 + KL distillation to the reference on unedited regions.
5. **B4:** pairwise score ranking (Bradley-Terry/RS-Loss-style) on accepted vs deleted scores, without a reference.
6. **P1:** B1 + box-level DPO (all pair types). **P2:** P1 with IPO. **P3:** KTO (unpaired, $\lambda_D/\lambda_U$ for additions/deletions). **P4:** set-level DPO.
7. **R1:** reward-weighted regression or REINFORCE-style tuning with reward = RIoU to the final box minus an FP penalty, where "samples" come from perturbing pre-NMS candidates. **R2:** a learned acceptance/IoU-predictor reward model used for rescoring.
8. **Ablations:** exposure weighting on/off; jitter threshold; trajectory pairs on/off; $\beta$ and $\lambda$ sweeps; head-only vs full fine-tune; frozen vs refreshed reference.

## Part 3 — What Else to Prepare (Prioritized Checklist)

1. **Gold evaluation set (highest priority).** Have it drawn independently, from scratch with no AI prefill, by two annotators with adjudication. Report DOTA-style mAP50 (VOC07-style AP with rotated IoU, as RTMDet-R reports), plus mAP75 and mAP50:95.\[31\]\[38\] Without it, every metric inherits anchoring bias.
2. **Logging upgrades.**
   - Model version and checkpoint hash per AI box.
   - Shown score, display threshold and NMS settings.
   - Pre-NMS prior index/level for each displayed box.
   - Per-edit timestamps, and undo/redo events.
   - Screen resolution and zoom at each edit (for achievable pixel precision).
   - An explicit "verified/accept" action per box or per region.
   - User ID and role.
   - Viewport traces with dwell.
   - A small randomized fraction of images shown *without* prefill, to estimate automation bias and get unbiased labels.
3. **Exposure/propensity model.** Use $P(\text{examined} \mid \text{inside viewport, on-screen size, zoom, dwell})$, calibrated against the no-prefill images. Treat unviewed regions as ignore, and clip inverse-propensity weights (e.g. at 10) to control variance.
4. **Edit-significance and noise handling.** Apply jitter thresholds in screen pixels. Down-weight edits made at low zoom. Track annotator reliability from agreement on overlapping images, or on gold images inserted into the queue.
5. **Off-policy bookkeeping.** Store which model produced each rejected box. DPO assumes rejected samples resemble $\pi_{\text{ref}}$'s outputs, so pairs from much older models are off-policy. Down-weight them or recompute the "rejected" side with the current reference's predictions.
6. **Reward model.** Train a small head (on frozen RTMDet features + box geometry + score) to predict P(accept), and the expected IoU to the final box. Use it for score recalibration (track ECE), for reranking, for choosing which images to show users (active learning on predicted edit cost), and as the reward for R1/R2.
7. **Human-centric metrics.** Per-image edit, deletion and addition rates; mean IoU(AI, final); time-to-accept; edit count per box. Finish with an online A/B test, interleaving models per user session.
8. **Training practicalities.**
   - Fine-tune at about 1/10 of the base AdamW lr (around 2.5e-5).
   - Start head-only (plus neck), unfreeze the backbone only if the gold set improves.
   - Keep the EMA hook for evaluation, and early-stop on the gold set.
   - Run the deploy → collect → retrain loop in rounds, keeping a fixed share of original data and the gold set constant. This guards against feedback loops where the model and the anchored annotators reinforce each other's errors.

## Caveats

- No published work applies DPO to a dense, NMS-based one-stage rotated detector. Everything in Part 2 is a proposed design. The closed-form reductions hold only under the stated assumptions: fixed scales, a shared frozen assignment, and Bernoulli sigmoid heads. QFL-trained logits are IoU-quality estimates, not calibrated presence probabilities, so the "likelihood" is a surrogate.
- The Pinto, Visual-RFT and Falcon results come from autoregressive models with on-policy sampling.\[39\] They show reward alignment *can* help detection, not that offline DPO on logged edits will.
- Strafforello et al.'s finding that humans prefer larger boxes means aligning to annotator preferences can lower benchmark mAP.\[7\] Decide which target matters (user acceptance or IoU-tight boxes) before training.
- Several MMRotate details were confirmed from official logs and the MMYOLO port rather than the MMRotate head source itself: the exact `loss_by_feat_single` signature, the `exp_on_reg` value, and the L-config batch-size override.\[35\] Verify them against your installed version.
- Some 2026 sources (Falcon Perception-HD, the uncertainty-cue annotation study) are recent preprints that have not been independently replicated.

## Sources

1. [Tuning computer vision models with task rewards](https://arxiv.org/html/2302.08242v1)
2. [Visual-RFT: Visual Reinforcement Fine-Tuning Ziyu Liu1,2\* Zeyi Sun1,2\*](https://arxiv.org/pdf/2503.01785v1)
3. [Visual-RFT: Visual Reinforcement Fine-Tuning Ziyu Liu1,2\* Zeyi Sun1,2\* Yuhang](https://arxiv.org/pdf/2503.01785)
4. [\[2608.18881\] Falcon Perception-HD: High Density Perception via Reinforcement Learning](https://arxiv.org/abs/2608.18881)
5. [Falcon Perception-HD: High Density Perception via Reinforcement Learning](https://arxiv.org/html/2608.18881v1)
6. [tiiuae/Falcon-Perception · Hugging Face](https://huggingface.co/tiiuae/Falcon-Perception)
7. [\[2408.10844\] Aligning Object Detector Bounding Boxes with Human Preference](https://arxiv.org/abs/2408.10844)
8. [Aligning Object Detector Bounding Boxes with Human Preference](https://arxiv.org/pdf/2408.10844)
9. [We Don’t Need No Bounding-Boxes: Training Object Class Detectors Using Only Human Verification](https://store.computer.org/csdl/proceedings-article/cvpr/2016/8851a854/12OmNBB0bXH)
10. [Learning Intelligent Dialogs for Bounding Box Annotation](https://mlanthology.org/cvpr/2018/konyushkova2018cvpr-learning/)
11. [Unbiased Learning-to-Rank with Biased Feedback Thorsten Joachims Cornell](https://www.cs.cornell.edu/people/tj/publications/joachims_etal_17a.pdf)
12. [Unbiased Learning to Rank with Unbiased Propensity Estimation](https://arxiv.org/pdf/1804.05938)
13. [Gradient-Gated DPO: Stabilizing Preference Optimization in Language Models](https://arxiv.org/pdf/2605.02626)
14. [Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization](https://arxiv.org/html/2410.08847v2)
15. [Robust Object Detection With Inaccurate Bounding Boxes](https://arxiv.org/pdf/2207.09697)
16. [Robust Object Detection with Inaccurate Bounding Boxes](https://link.springer.com/chapter/10.1007/978-3-031-20080-9_4)
17. [Aligning Diffusion Language Models via Unpaired Preference Optimization](https://arxiv.org/html/2510.23658)
18. [KTO Trainer · Hugging Face](https://huggingface.co/docs/trl/main/en/kto_trainer)
19. [The Alignment Tax Is Graded: Task-Selective Capability Loss Under Length-Normalized DPO with SFT Retention](https://arxiv.org/pdf/2611.06476)
20. [Aligning Diffusion Models with Noise-Conditioned Perception](https://arxiv.org/pdf/2406.17636)
21. [GitHub - Liuziyu77/Visual-RFT: Official repository of 'Visual-RFT: Visual Reinforcement Fine-Tuning' & 'Visual-ARFT: Visual Agentic Reinforcement Fine-Tuning'’ · GitHub](https://github.com/Liuziyu77/Visual-RFT)
22. [Task Preference Optimization: Improving Multimodal Large Language Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Yan_Task_Preference_Optimization_Improving_Multimodal_Large_Language_Models_with_Vision_CVPR_2025_paper.pdf)
23. [IoU-PD: IoU-Aware Privileged Distillation for Visual Grounding with Multimodal Large Language Models](https://arxiv.org/html/2607.15732v3)
24. [Rank & Sort Loss for Object Detection and Instance Segmentation](https://arxiv.org/html/2107.11669v2)
25. [Rank & Sort Loss for Object Detection and Instance Segmentation](https://arxiv.org/pdf/2107.11669)
26. [Learning Intelligent Dialogs for Bounding Box Annotation](https://openaccess.thecvf.com/content_cvpr_2018/html/Konyushkova_Learning_Intelligent_Dialogs_CVPR_2018_paper.html)
27. [Iterative Bounding Box Annotation for Object Detection](https://arxiv.org/pdf/2007.00961)
28. [Distribution-Aware Calibration for Object Detection with Noisy Bounding Boxes](https://arxiv.org/pdf/2308.12017)
29. [Detecting Rotated Objects as Gaussian Distributions and its 3-D Generalization](https://dl.acm.org/doi/10.1109/TPAMI.2022.3197152)
30. [Detecting Rotated Objects as Gaussian Distributions and Its 3-D Generalization](https://arxiv.org/html/2209.10839v1)
31. [RTMDet: An Empirical Study of Designing Real-Time Object Detectors](https://arxiv.org/pdf/2212.07784)
32. [RTMDet: An Empirical Study of Designing Real-Time Object Detectors](https://www.alphaxiv.org/abs/2212.07784)
33. [\[Docs\] an question about config of rotated\_rtmdet\_l-coco\_pretrain-3x-dota\_ms.py](https://github.com/open-mmlab/mmrotate/issues/752)
34. [mmyolo.models.dense\_heads.rtmdet\_rotated\_head — MMYOLO 0.6.0 文档](https://mmyolo.readthedocs.io/zh-cn/stable/_modules/mmyolo/models/dense_heads/rtmdet_rotated_head.html)
35. [KFIOU+rtmdet](https://github.com/open-mmlab/mmrotate/issues/798)
36. <https://download.openmmlab.com/mmrotate/v1.0/rotated_rtmdet/rotated_rtmdet_tiny-3x-dota_ms/rotated_rtmdet_tiny-3x-dota_ms_20221113_201235.log>
37. [Detecting Rotated Objects as Gaussian Distributions and ...](https://arxiv.org/pdf/2209.10839)
38. [mmyolo/configs/rtmdet/README.md at main · open-mmlab/mmyolo · GitHub](https://github.com/open-mmlab/mmyolo/blob/main/configs/rtmdet/README.md)
39. [Falcon Perception-HD: High Density Perception via Reinforcement Learning · Pith Review](https://pith.science/paper/2608.18881)

## Implementation in this repo

Part 2 is implemented as the package `mmrotate/rlhf/` with one config per arm of section 2.8:

| Arm | Config |
|---|---|
| B0 | `configs/soda_dinov3_rlhf/b0_reference.yaml` |
| B1 | `configs/soda_dinov3_rlhf/b1_sft.yaml` |
| B2 | `configs/soda_dinov3_rlhf/b2_hardneg.yaml` |
| B3 | `configs/soda_dinov3_rlhf/b3_hardneg_distill.yaml` |
| B4 | `configs/soda_dinov3_rlhf/b4_rank.yaml` |
| P1 | `configs/soda_dinov3_rlhf/p1_dpo.yaml` |
| P2 | `configs/soda_dinov3_rlhf/p2_ipo.yaml` |
| P3 | `configs/soda_dinov3_rlhf/p3_kto.yaml` |
| P4 | `configs/soda_dinov3_rlhf/p4_set_dpo.yaml` |
| R1 | `configs/soda_dinov3_rlhf/r1_rwr.yaml` |

`configs/soda_dinov3_rlhf/README.md` has the commands (SFT, telemetry conversion, each
arm, testing), what the `soda-a-ai-sets.parquet` export does and does not contain, and
where the implementation departs from the pseudo-code of section 2.6: strides are
4/8/16/32, the angle is a raw conv output, sizes use a linear residual because
`exp_on_reg` is off, and the target box form is matched to the prediction. R2 and the
exposure model of Part 3 are not implemented.
