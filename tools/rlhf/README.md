# RLHF tools

Helpers for preference post-training (`mmrotate/rlhf/`, `configs/soda_dinov3_rlhf/`).

| Script | Does |
|---|---|
| `parquet_to_pref.py` | annotation-tool `ai_sets.parquet` -> preference JSON (stdlib + pyarrow, no mmrotate) |
| `make_proxy_pref.py` | synthetic preference JSON from DOTA-format labels, with all four pair types |
| `smoke_train.py` | a few iterations of an arm's own config on a small machine |

## Telemetry to preference records

```bash
python tools/rlhf/parquet_to_pref.py soda-a-ai-sets.parquet --out data/rlhf/pref.json
```

Prints what it made of the export (accepts, edits, deletions, what it dropped and why).
Options: `--ai-class-map vehicle=small-vehicle,large-vehicle` (a telemetry class or prompt
that is not a dataset class), `--jitter-iou 0.95` (an edit smaller than this is an
accept), `--conflict ignore|delete` (a deleted box that overlaps an undecided one),
`--dedupe-iou 0.5` (the same false positive from two detection jobs), `--fn-per-job`
(count a box one job missed and another found as an addition), `--include-unshown`.

The rules and the output schema are in the script's docstring.

## Smoke test in the dev container

Checks that every arm trains, with random weights. It says nothing about accuracy.

```bash
IMAGE=mmrotate-dev:2026.12.10      # docker buildx build --load -f docker/Dockerfile -t $IMAGE docker
run() { docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e PYTHONPATH=/mmrotate -v "$PWD":/mmrotate -v "$HOME/datasets":/datasets:ro \
    -w /mmrotate --entrypoint python "$IMAGE" "$@"; }
DATA=/datasets/soda-a/split_800

run tools/rlhf/parquet_to_pref.py soda-a-ai-sets.parquet --out data/rlhf/pref.json
run tools/rlhf/make_proxy_pref.py $DATA/val/annfiles --out data/rlhf/proxy_pref.json

# B0 stand-in: a short SFT run, to get a checkpoint to start from. Give it ~200
# iterations: the arms freeze BatchNorm, and after a handful of steps the running
# statistics are still at their initial values, so the reference predicts degenerate boxes.
run tools/rlhf/smoke_train.py configs/soda_dinov3_rlhf/b0_reference.yaml --data-root $DATA --iters 200
B0=work_dirs/rlhf_smoke/b0_reference/iter_200.pth

for arm in b1_sft b2_hardneg b3_hardneg_rnwd b3_hardneg_distill b4_rank \
           p0_decoupled_rnwd p1_dpo p2_ipo p3_kto p4_set_dpo r1_rwr; do
    run tools/rlhf/smoke_train.py configs/soda_dinov3_rlhf/$arm.yaml \
        --data-root $DATA --pref data/rlhf/pref.json --load-from $B0
done
```

`--pref data/rlhf/proxy_pref.json` runs the same arms on the synthetic records, which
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
