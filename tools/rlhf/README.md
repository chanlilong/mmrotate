# RLHF tools

Helpers for preference post-training (`mmrotate/rlhf/`, `configs/soda_dinov3_rlhf/`).

| Script | Does |
|---|---|
| `parquet_to_pref.py` | inspect conversion stats (or optionally dump JSON) from `ai_sets.parquet` |
| `make_proxy_pref.py` | synthetic `ai_sets.parquet` from DOTA-format labels, with all four pair types |
| `smoke_train.py` | a few iterations of an arm's own config on a small machine |

## Telemetry inspection (optional)

Training loads `ai_sets.parquet` directly in memory (`mmrotate/rlhf/telemetry.py` +
`PrefDOTADataset`), so no pre-conversion file is needed. To inspect what the converter
makes of an export (accepts, edits, deletions, what it dropped and why):

```bash
python tools/rlhf/parquet_to_pref.py soda-a-ai-sets.parquet
```

Options: `--ai-class-map vehicle=small-vehicle,large-vehicle` (a telemetry class or prompt
that is not a dataset class), `--jitter-iou 0.95` (an edit smaller than this is an
accept), `--conflict ignore|delete` (a deleted box that overlaps an undecided one),
`--dedupe-iou 0.5` (the same false positive from two detection jobs), `--fn-per-job`
(count a box one job missed and another found as an addition), `--include-unshown`, and
`--out` (optional JSON dump for debugging).

The rules live in `mmrotate/rlhf/telemetry.py`.

## Integrating into a custom / airgapped dataloader

`PrefDOTADataset` (`mmrotate/rlhf/datasets.py`) is an example wrapper for DOTA-style
image folders. If your real remote-sensing dataloader lives in another codebase (e.g.
loading GeoTIFFs/COGs or tiled windows on an airgapped machine), import the two in-memory
helpers from `mmrotate.rlhf.telemetry` directly—no intermediate JSON file is needed:

```python
from mmrotate.rlhf.telemetry import build_pref_instances, convert_telemetry

class RemoteSensingPrefDataset(BaseDataset):
    def __init__(
        self,
        class_map: dict[str, list[str]] | None = None,
        type_weights: dict[str, float] | None = None,
        jitter_iou: float = 0.95,
        **kwargs,
    ):
        self.class_map = class_map or {}
        self.type_weights = type_weights or {}
        self.jitter_iou = jitter_iou
        super().__init__(**kwargs)

    def load_data_list(self) -> list[dict]:
        # Accepts a .parquet path, a filtered pandas.DataFrame, or a pyarrow.Table.
        # Use group_by='image_path' if tiles in different folders share basenames.
        converted = convert_telemetry(
            self.ann_file,
            classes=self.metainfo['classes'],
            class_map=self.class_map,
            jitter_iou=self.jitter_iou,
            group_by='image_path',
        )
        cls_map = {c: i for i, c in enumerate(self.metainfo['classes'])}
        data_list = []
        for rec in converted['data_list']:
            instances, pref = build_pref_instances(
                rec,
                cls_map=cls_map,
                type_weights=self.type_weights,
            )
            data_list.append(
                dict(
                    img_id=rec['file_name'],
                    img_path=rec['image_path'],  # or resolve via your own raster loader
                    instances=instances,         # 8-point qbox polygons in image pixel coords
                    pref=pref,                   # roles, pairs, reviewed_classes, viewport info
                )
            )
        return data_list
```

If you pre-filter or reproject coordinates in `pandas` first (for example, filtering by
scene/split or converting geo-coordinates to chip pixel coordinates `x1..y4`), pass the
resulting `DataFrame` directly into `convert_telemetry(df, ...)`—`NaN`, `pd.NA`, and
NumPy scalars are handled automatically.

**Expected `.parquet` / DataFrame columns:**

- Required: `image_path`, `set` (`'ai'` or `'approved'`), `rlhf_label` (`'tp_unchanged'`,
  `'tp_corrected'`, `'fp'`, `'fn'`, `'unresolved'`), `annotation_id`, `class_name`,
  `x1`, `y1`, `x2`, `y2`, `x3`, `y3`, `x4`, `y4` (tile/image pixel coordinates).
- Optional: `partner_id`, `iou`, `score`, `shown`, `zoom_edit` (or `zoom`), plus optional
  per-image exposure fields `unviewed_mask`, `viewport_coverage`, `unviewed_polygons`
  (either nested parquet lists/structs or JSON strings).

**Pipeline requirements for the custom dataloader:**

1. Load boxes as `qbox` and convert to `rbox` (`LoadAnnotations(box_type='qbox')` ->
   `ConvertBoxType(box_type_mapping={'gt_bboxes': 'rbox'})`), keeping all boxes in
   `instances` together so spatial transforms move both sides of every pair identically.
2. Add `LoadUnviewedMask` after your image/raster loader if you log viewport coverage or
   unviewed masks (it is a no-op when absent).
3. If you use rotation augmentation, use `PrefRandomRotate` / `PrefRotate` instead of
   stock `RandomRotate` / `Rotate` so out-of-bounds box filtering keeps `pref` indices in
   sync (any transform that drops boxes without updating `pref` triggers an assertion in
   `PackPrefDetInputs`).
4. End the feedback pipeline with `PackPrefDetInputs` instead of `mmdet.PackDetInputs`.
   When mixing feedback images with plain SFT images via `ConcatDataset` +
   `mmdet.MultiSourceSampler`, `PackPrefDetInputs` passes samples without `pref` through
   unchanged.

## Smoke test in the dev container

Checks that every arm trains, with random weights. It says nothing about accuracy.

```bash
IMAGE=mmrotate-dev:2026.12.10      # docker buildx build --load -f docker/Dockerfile -t $IMAGE docker
run() { docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e PYTHONPATH=/mmrotate -v "$PWD":/mmrotate -v "$HOME/datasets":/datasets:ro \
    -w /mmrotate --entrypoint python "$IMAGE" "$@"; }
DATA=/datasets/soda-a/split_800

run tools/rlhf/make_proxy_pref.py $DATA/val/annfiles --out data/rlhf/proxy_pref.parquet

# B0 stand-in: a short SFT run, to get a checkpoint to start from. Give it ~200
# iterations: the arms freeze BatchNorm, and after a handful of steps the running
# statistics are still at their initial values, so the reference predicts degenerate boxes.
run tools/rlhf/smoke_train.py configs/soda_dinov3_rlhf/b0_reference.yaml --data-root $DATA --iters 200
B0=work_dirs/rlhf_smoke/b0_reference/iter_200.pth

for arm in b1_sft b2_hardneg b3_hardneg_rnwd b3_hardneg_distill b4_rank \
           p0_decoupled_rnwd p1_dpo p2_ipo p3_kto p4_set_dpo r1_rwr; do
    run tools/rlhf/smoke_train.py configs/soda_dinov3_rlhf/$arm.yaml \
        --data-root $DATA --pref soda-a-ai-sets.parquet --load-from $B0
done
```

`--pref data/rlhf/proxy_pref.parquet` runs the same arms on the synthetic telemetry, which
also contain additions and relabels. The script exits non-zero on a non-finite loss or
when an arm logs no preference loss. Each run takes about a minute and 2.5-3.7 GB on a
4 GB GPU, and writes a 370 MB checkpoint under `work_dirs/rlhf_smoke/`.

With a random-weight reference the preference numbers (`pref_acc`, `pref_margin`) are
noise next to the SFT loss; read them only from a real B0.

Building the image on a machine with less than about 32 GB of RAM: `docker/Dockerfile`
compiles mmcv's CUDA ops with `MAX_JOBS=16`, and each job takes 1-2 GB. Build from a copy
with a lower value, e.g.
`sed 's/MAX_JOBS="16"/MAX_JOBS="5"/' docker/Dockerfile > /tmp/Dockerfile.lowmem`
then `docker buildx build --load -f /tmp/Dockerfile.lowmem -t $IMAGE docker`.
