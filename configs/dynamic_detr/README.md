# Dynamic DETR + RiO-DETRv2, without the encoder

How the detector in
[`vits-dinov3-comer-fast_dynamic-detr-noenc-q1000-rio-6e-soda.yaml`](vits-dinov3-comer-fast_dynamic-detr-noenc-q1000-rio-6e-soda.yaml)
works, from image to rotated boxes.

## The short answer

The model combines two detectors:

- **RiO-DETRv2** decides where to look, how a box is described, and how the model is trained.
- **Dynamic DETR** decides how each candidate object reads the image: it crops its own rotated region and
  processes the crop with its own filter.

Dynamic DETR's encoder is an optional step between the two. It takes a feature pyramid and returns a better feature
pyramid **of the same shape**, so nothing after it depends on it being there. Without it, the decoder reads the neck's
feature maps directly.

That is workable here for two reasons:

1. **The feature maps are already rich.** The DINOv3 backbone has attended over the whole image, and the neck has
   mixed the scales. These are the encoder's two main jobs.
2. **The decoder does not have to search.** Each query starts on a likely object, so it only has to refine a box.

## The whole model

For one 800 × 800 patch:

```text
image  3 × 800 × 800
  │
  ▼
BACKBONE   frozen DINOv3 ViT-S + trained CoMer adapter
  │          4 maps, 384 channels, strides 4 / 8 / 16 / 32
  ▼
NECK       CSPNeXt-PAFPN, mixes the 4 scales
  │          4 maps, 256 channels: 200², 100², 50², 25²
  │
  │  ◄──── Dynamic DETR's 6-layer encoder would sit here. Left out.
  ▼
STARTING BOXES   score all 53,125 locations, keep the best 1,000
  │                1,000 boxes + 1,000 query vectors
  ▼
DECODER    6 stages, each one refines every box
  │          crop region → filter it → correct the box and score
  ▼
1,000 boxes with scores, no NMS
```

A **query** is a 256-number vector that stands for one possible object. It always travels with a **box**
`(cx, cy, w, h, angle)`. The box says where to look; the vector holds what has been seen so far.

## Step 1: choosing the starting boxes

Every location of the 4 maps predicts class scores and a box. The box is predicted as a correction to a default square
of 5 strides (20, 40, 80 or 160 px). The 1,000 locations with the highest class score are kept.

Only their **boxes** go to the decoder. The query vectors are learned: the best-scoring box gets learned vector 1, the
next gets vector 2, and so on. A query therefore knows nothing about its object's appearance until it has cropped the
image in the first stage.

This differs from the original Dynamic DETR, where every query starts as the whole image and has to find an object by
itself. Here the starting boxes alone already reach 32.3 mAP on SODA-A.

> In the training log, the losses of this step are called `enc.` although this model has no encoder. The name comes
> from RiO-DETRv2.

## Step 2: one decoder stage

All 6 stages have the same structure, each with its own weights:

```text
query vectors                      boxes
     │                               │
     ▼                               ▼
(a) self-attention            (b) crop a rotated 7 × 7 region
    queries look at               from the feature maps
    each other                       │
     │                               │
     └──────────► (c) dynamic convolution ◄┘
                      each query filters its own crop
                         │
                         ▼
                  (d) feed-forward layer
                         │
                         ▼
                  (e) output heads: new box, new score
                         │
                         ▼
                     next stage
```

### (a) Self-attention: queries look at each other

Each query sees the other queries and where they are. This lets two queries on the same object sort out which one
should report it, which is how the model can do without NMS.

Positions are encoded from `cx, cy, w, h`. **The angle is left out on purpose**, as explained in (b).

### (b) Rotated crop: look only inside the box

The box is laid over a feature map as a 7 × 7 grid that is **turned with the box**. Each cell takes a 256-number
feature, so the crop is `49 × 256`.

The box size decides which map is read:

| √(w · h) of the box | Map |
|---|---|
| below 112 px | stride 4 |
| 112 to 224 px | stride 8 |
| 224 to 448 px | stride 16 |
| 448 px and above | stride 32 |

Because the crop turns with the box, a correct angle makes the object look straight, and a wrong one makes it look
tilted. The query does not need to know the absolute angle. It only has to answer "how far is this tilted from
straight?", which is the same question for every direction.

### (c) Dynamic convolution: a filter made for this object

This is the idea that gives Dynamic DETR its name. A normal layer applies the same weights to everything. Here **each
query produces its own weights**:

```text
query (256)  ──linear──►  filter (256 × 256)

crop (49 × 256)  ×  filter (256 × 256)  =  filtered crop (49 × 256)
                                                  │
                        normalise, ReLU, flatten, linear
                                                  ▼
                                          update to the query (256)
```

A query that so far looks like a large vehicle can pick out different features from one that looks like a ship, even on
the same pixels. Flattening keeps the 49 cells in order, so the query can tell *where* in the box something is, such as
an edge that lies too far left.

The cost is size. Turning 256 numbers into 256 × 256 takes 16.8 M parameters per stage, so the 6 stages account for
101 M of the decoder's 130 M.

### (d) Feed-forward layer

A small two-layer network (256 → 2048 → 256) applied to each query separately.

### (e) Output heads: correct the box through distributions

The heads come from RiO-DETRv2. They do not predict a box directly. They predict **how likely each possible correction
is**, and take the average.

- **Sides.** For each of the 4 sides there are 33 possible shifts, finely spaced near zero. All stages measure from one
  reference box, which stage 1 predicts. Each stage adds to the evidence (logits) of the stages before it.
- **Angle.** There are 36 possible corrections to the previous stage's angle. The allowed correction shrinks from stage
  to stage: ±90°, 60°, 40°, 27°, 18°, 12°. Early stages can turn a box freely and later ones fine-tune it.
- **Score.** A class score, adjusted by how certain the distributions are. A sharp peak means the model is sure where
  the side is, so the score can go up. The last stage also uses the certainty of the angle.

The new box goes to the next stage, which crops again in a better place. Better crop, better correction, and so on.

## How it is trained

Training is RiO-DETRv2's, unchanged:

- **One query per object for the class score.** Each object is matched to the query with the lowest cost (class +
  overlap + corner distance). All other queries learn to score 0. This is what discourages duplicates.
- **More queries for the box.** The starting boxes and the stages are matched separately, and the box losses use all of
  those matches together. Boxes get more examples to learn from, while scores stay one-to-one.
- **Denoising queries.** Extra queries start from true boxes that were shifted and resized, and must repair them. They
  teach refinement directly, and exist only in training.
- **Earlier stages learn from the last one.** Their side distributions are pulled towards those of stage 6.

Every stage has its own loss, so each one learns to produce usable boxes.

## What the encoder did, and what covers for it

Each encoder layer takes a map, adds the next finer and next coarser maps through deformable convolutions, weighs the
scales, and applies an input-dependent activation. Six layers repeat this.

| Job of the encoder | What does it here |
|---|---|
| Spread information across the image | DINOv3's self-attention over the whole image |
| Mix fine and coarse scales | CoMer adapter and PAFPN neck |
| Adapt the features to the input | The per-query filters, for each object instead of each map |

**Where it could still hurt.** A crop reads one map only, and for anything below 112 px that is the stride-4 map. The
crop also stops at the edge of the box. So for small objects, all surrounding and coarse-scale information must already
be in the stride-4 map when the decoder starts. RiO-DETRv2's own decoder depends on this less, because it samples all 4
maps.

**What was measured.** The encoder raised a training step from 1.35 s to 2.44 s. That run was stopped in its first
epoch, so nobody knows yet whether the encoder would improve accuracy. The results show that the model works well
*without* it, not that the encoder is useless.

## How the variants compare

| | RiO-DETRv2 | **This model** | Lean version | With encoder | Dynamic DETR |
|---|---|---|---|---|---|
| Config | [`rio-detrv2-m`](../rio_detr/vits-dinov3-comer-fast_rio-detrv2-m-q1000-6e-soda.yaml) | `noenc-q1000-rio` | [`noenc-lean-q1000-rio`](vits-dinov3-comer-fast_dynamic-detr-noenc-lean-q1000-rio-6e-soda.yaml) | [`q1000-rio`](vits-dinov3-comer-fast_dynamic-detr-q1000-rio-6e-soda.yaml) | [`q1000-nwd-dsl-rka`](vits-dinov3-comer-fast_dynamic-detr-q1000-nwd-dsl-rka-mink3-6e-soda.yaml) |
| Encoder | none | **none** | none | 6 layers | 6 layers |
| Queries start at | best 1,000 locations | best 1,000 locations | best 1,000 locations | best 1,000 locations | the whole image |
| Reading the image | a few sampled points | **rotated crop + own filter** | rotated crop + own filter, 32 channels | rotated crop + own filter | rotated crop + own filter |
| Decoder | 3 layers, 4 M | **6 stages, 130 M** | 3 stages, 2 M | 6 stages, 130 M | 6 stages |
| Box and score outputs | distributions | distributions | distributions | distributions | direct corrections |
| SODA-A test mAP / AP75 | 37.5 / 33.9 | **40.3 / 37.4** | 37.0 / 31.8 | not finished | not reported |

This model and RiO-DETRv2 differ only in the decoder, but the new decoder is also deeper and much larger. **The gain needs
that size.** The lean version keeps the crops and filters but trains as many parameters as RTMDet (19.6 M, against 150 M for
this model). It scores 37.0, below both RiO-DETRv2 and RTMDet (38.1) on the same backbone recipe. Width, filter size and
depth were cut together, so which of them matters most is not known; see
[the SODA-A README](../soda_dinov3/README.md#at-rtmdets-parameter-count-the-lead-is-gone).

**Nor is the gain specific to the crops and filters.** RiO-DETRv2 with a decoder of the same size
([`rio-detrv2-wide-l6`](../rio_detr/vits-dinov3-comer-fast_rio-detrv2-wide-l6-q1000-6e-soda.yaml), 131 M) scores 40.4 / 37.4,
level with this model; see
[the comparison](../soda_dinov3/README.md#rio-detrv2-at-dynamic-detrs-size-a-tie). For RiO-DETRv2 the width is what matters: 6
layers at the original 256 channels score only 37.8 / 34.2.

Most of the refinement happens early. Reading the trained model out after each stage gives:

| After stage | 0 (starting boxes) | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| mAP | 32.3 | 36.4 | 39.4 | 40.0 | 40.3 | 40.4 | 40.3 |
| AP75 | 20.7 | 30.9 | 36.0 | 37.2 | 37.6 | 37.7 | 37.5 |

AP75 rises most, so the stages mainly tighten boxes that were already roughly right. All results are from one seed; the
full tables are in the [SODA-A README](../soda_dinov3/README.md#dynamic-detr-decoder).

## Variant: RoPE in the self-attention (not trained yet)

[`vits-dinov3-comer-fast_dynamic-detr-noenc-q1000-rio-rope-6e-soda.yaml`](vits-dinov3-comer-fast_dynamic-detr-noenc-q1000-rio-rope-6e-soda.yaml)
changes one thing: how the queries tell each other where they are (step (a)).

| | This model | RoPE variant |
|---|---|---|
| Self-attention | sine embedding of the box, added to queries and keys | queries and keys are rotated by angles that grow with the box's position and size |
| What two queries compare | their absolute boxes, as fractions of the image | their distance in pixels and the ratio of their sides |
| Per-query filters | sine embedding | sine embedding, unchanged |
| Box angle | left out | left out |

- **Why:** the fastest sine wave spans the whole image, so boxes 10 px apart look almost the same. RoPE's waves go from
  8 to 1600 px.
- **What it could improve:** duplicates and false alarms more than mAP, because the tight boxes come from the rotated
  crops.
- **What it does not change:** the limit of 1,000 queries, which comes from the learned query vectors. The filters and
  the starting boxes also still depend on the image size.
- **Cost:** none measurable. The parameters and their initialisation are identical, so checkpoints load into both.

## Where to find it in the code

Good reading order, following an image through the model:

| Step | Code |
|---|---|
| Overall flow, starting boxes | `RotatedRiODETRHead.forward`, `select_queries` in [`rio_detr/head.py`](../../mmrotate/models/dense_heads/rio_detr/head.py) |
| Loop over the stages | `RiODynamicDecoder` in [`dynamic_detr/rio_decoder.py`](../../mmrotate/models/dense_heads/dynamic_detr/rio_decoder.py) |
| One stage (a–d) | `RiODynamicStage` in the same file |
| Rotated crop (b) | [`dynamic_detr/roi_pool.py`](../../mmrotate/models/dense_heads/dynamic_detr/roi_pool.py) |
| Dynamic convolution (c) | `DynamicConv` in [`dynamic_detr/decoder.py`](../../mmrotate/models/dense_heads/dynamic_detr/decoder.py) |
| Lean version of (c) | `LeanDynamicConv` in [`dynamic_detr/lean_decoder.py`](../../mmrotate/models/dense_heads/dynamic_detr/lean_decoder.py) |
| Output heads (e) | [`rio_detr/refinement.py`](../../mmrotate/models/dense_heads/rio_detr/refinement.py), [`distributions.py`](../../mmrotate/models/dense_heads/rio_detr/distributions.py) |
| Matching, losses, denoising | [`matcher.py`](../../mmrotate/models/dense_heads/rio_detr/matcher.py), [`losses.py`](../../mmrotate/models/dense_heads/rio_detr/losses.py), [`denoising.py`](../../mmrotate/models/dense_heads/rio_detr/denoising.py) in `rio_detr/` |
| The encoder that was left out | [`dynamic_detr/encoder.py`](../../mmrotate/models/dense_heads/dynamic_detr/encoder.py) |

## Papers

- Dai et al., *Dynamic DETR: End-to-End Object Detection with Dynamic Attention*, ICCV 2021
- RiO-DETRv2: [arXiv 2610.29159](https://arxiv.org/abs/2610.29159), [code](https://github.com/RicePasteM/RiO-DETRv2)
