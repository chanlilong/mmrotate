# Rotated RoI align on Triton

`rotated_roi_align` / `RoIAlignRotatedTriton`: rotated RoI align as [Triton](https://github.com/triton-lang/triton)
kernels. Triton ships with CUDA builds of torch, so there is no extension to compile.

It was written from the CUDA kernel of [looput/Rotated_ROIAlign](https://github.com/looput/Rotated_ROIAlign)
(`src/cuda/ROIAlignRotated_cuda.cu` at commit `edf2bcf`, MIT License; itself edited from Caffe2's
`roi_align_rotated_op` and maskrcnn-benchmark). The algorithm is that kernel's: every output bin
averages a small grid of bilinear samples, the grid turned by the box angle about the box centre.
The kernels are a rewrite, not a copy; `kernels.py` says what differs.

```python
from mmrotate.models.layers.rroi_align_triton import RoIAlignRotatedTriton, rotated_roi_align

# rois: [K, 6] (batch index, cx, cy, w, h, angle), as mmcv.ops.RoIAlignRotated takes them
out = rotated_roi_align(feats, rois, output_size=(7, 7), spatial_scale=1 / 8,
                        sampling_ratio=2, aligned=True, clockwise=True)     # [K, C, 7, 7]
layer = RoIAlignRotatedTriton((7, 7), 1 / 8, sampling_ratio=2, clockwise=True)
```

## Conventions

| Argument | Meaning | The reference | mmrotate boxes |
|---|---|---|---|
| `aligned` | Shift by half a cell (cell `i` covers `[i, i + 1)`); boxes are not forced to at least one cell | `False` | `True` |
| `clockwise` | The angle turns clockwise in image coordinates (y down) | `False` | `True` |
| `degrees` | The angle is in degrees | `True` | `False` (radians) |
| `sampling_ratio` | Samples a bin side; 0 = adaptive, `ceil(box / bins)` | same | same |

With the same arguments the results are those of `mmcv.ops.RoIAlignRotated` (forward within 1e-4,
gradient within 1e-4, on every combination of the flags; `tests/test_models/test_layers/test_rroi_align_triton.py`).
With `aligned=False, clockwise=False, degrees=True` they are the reference's.

## What differs from the reference kernel

- **Deterministic gradient, no atomics.** The reference adds every sample's gradient to its four
  pixels with `atomicAdd`; boxes overlap, so the order of the sums changes from run to run. Here the
  samples are sorted by the pixel of their top-left corner, and the program that owns a pixel sums
  what reaches it and stores it once (the scheme of `cradiov4/msda_triton_bwd.py`). Two runs give
  the same bits.
- **Any memory layout.** `mmcv.ops.RoIAlignRotated` reads the raw memory as `[B, C, H, W]`. A map in
  channels-last memory is then read in the wrong order, silently: a timm ConvNeXt hands exactly such
  maps down the whole model (measured on the SODA-A ConvNeXt-T detector: cosine 0.42 between what
  mmcv returned and the right answer). The Triton op reads channels-last memory in place and copies
  any other layout once.
- **Geometry once per box.** Centre, bin sizes, `cos` / `sin` and the sample counts are computed in
  torch and passed as a table; a program handles a block of channels (up to 128) of one bin.
- The gradient goes to the feature map only, as in the reference and in mmcv.

## Speed

RTX 3090, float32, 7 x 7 bins, 1500 boxes, batch 8, milliseconds (forward / backward). The Triton
forward includes the copy to channels-last memory; a map that already is channels-last skips it.

| Map | Samples | mmcv | Triton |
|---|---|---|---|
| 128 ch, 200 x 200 | 2 x 2 | 0.53 / 2.33 | 0.87 / 1.66 |
| 128 ch, 100 x 100 | 2 x 2 | 0.49 / 2.59 | 0.37 / 0.81 |
| 512 ch, 200 x 200 | 2 x 2 | 2.09 / 9.29 | 5.33 / 7.33 |
| 256 ch, 256 x 256, 512 boxes, batch 2 | adaptive | 0.26 / 0.79 | 1.48 / 3.44 |
| 1 ch, 200 x 200 | 2 x 2 | 0.01 / 0.03 | 0.19 / 0.52 |

So: about the speed of the compiled op at the shapes the contrastive pre-training uses (faster
backward, slower forward), and slower with adaptive sampling or very few channels, where the sort
and the one-program-per-pixel backward cost more than they save. Use it for the determinism, the
layout safety and the missing build step, not for speed.

## Limits

- CUDA only (`triton_available()`); `mmrotate.roi_contrast.RotatedRoIGeM` falls back to mmcv's op
  on CPU.
- float32: other float types are read as float32, and the output is float32.
- The backward keys pixels as int32: at most 2^31 cells in a batch of maps.
