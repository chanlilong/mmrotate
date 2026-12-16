# Triton kernels for Dynamic DETR

Three operations make `DynamicEncoder` and the dynamic decoders faster on CUDA. They compute what the PyTorch
code computes, parameters and checkpoint keys are unchanged, and other devices use the PyTorch code.

| Operation | Replaces | Idea |
|---|---|---|
| `deform_conv_triton.shared_deform_conv2d_triton` | 2-3 deformable convolutions per level with the same offsets | Sample positions and the backward's sort are computed once for all maps |
| `scale_merge_triton.merge_scales` | GroupNorm, weights per scale, sum, DyReLU | All of it follows from the mean of `x` and `x²` per channel, so two passes over the maps are enough |
| `dynamic_conv_triton.dynamic_conv_triton` | `relu(norm(bmm(bins, fc_kernel(query))))` | The 256 x 256 filters are made and used in chunks that fit in the L2 cache |

## Speed

RTX PRO 6000 (Blackwell, Max-Q), batch 8, 800 x 800, 1000 queries, bf16, random weights, synthetic images with 200
boxes, forward + backward. Training steps include the optimiser and EMA.

| | before | after | speed-up |
|---|---|---|---|
| Training step, `dynamic-detr-q1000-nwd-dsl-rka` | 1574 ms | 1208 ms | 1.30x |
| Training step, `dynamic-detr-q1000-rio` | 1589 ms | 1122 ms | 1.42x |
| Encoder layer | 100.6 ms | 55.9 ms | 1.80x |
| Decoder stage | 22.5 ms | 21.1 ms | 1.07x |
| `DynamicConv` alone | 14.3 ms | 12.6 ms | 1.14x |

Step by step, for the first config:

| | ms | speed-up | peak GiB |
|---|---|---|---|
| before | 1574 | 1.00x | 18.8 |
| shared deformable convolutions | 1524 | 1.03x | 18.8 |
| + `merge_scales` | 1250 | 1.26x | 17.7 |
| + Triton `DynamicConv` | 1208 | 1.30x | 17.1 |
| + decoder `with_cp: false` (a config change) | 1192 | 1.32x | 19.3 |

`DynamicConv` gains little because most of its time is the product that makes the filters (`fc_kernel`, 256 -> 65,536),
which cuBLAS already does well. On a T600, which has no tensor cores, it is about 10% slower than PyTorch, so
`backend='auto'` uses it only on GPUs with native bf16. The encoder layer is 1.19x faster there (fp32, batch 1).

Measure again with `python tools/dynamic_detr/bench.py --batch 8 --dtype bf16`.

## Notes

- `keep_filters=False` makes the filters again in the backward: 1.0 GiB less per stage at batch 8, about 10% slower.
  The decoders choose it when their stages are not checkpointed.
- The first step compiles and tunes the kernels. Triton caches the compiled kernels in `~/.triton`.
- fp32 gradients agree with PyTorch to about 1e-6, except where an output is within rounding of ReLU's 0: one version
  may pass the gradient and the other not. The tests leave such outputs out.
