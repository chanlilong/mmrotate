#!/usr/bin/env bash
# Copyright (c) OpenMMLab. All rights reserved.
# ViT-S / SODA-A training proxy for the narrow CoMer adapter (adapter_dim, see
# mmrotate/models/backbones/comer_fast/COMER_FAST.md): how much accuracy does
# a narrower adapter cost, on the NWD-DSL-RKA detector of the C-RADIOv4 configs?
#
#   1. test the existing full-CoMer NWD-DSL-RKA checkpoint (REF_CKPT) on the
#      test split (its training log has the validation subset only);
#   2. train + test the full-width fast config and the 192 / 128-channel
#      narrow configs (6 epochs, seed 0, tools/soda_dinov3/run_experiments.sh);
#   3. false alarms of all four (tools/soda_dinov3/false_alarms.py).
#
#   tools/comer_fast/run_narrow_proxy.sh
#
# Env: WORK (default work_dirs/comer_fast_narrow), REF_CKPT, GPU, IMAGE.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export WORK=${WORK:-work_dirs/comer_fast_narrow}
export GPU=${GPU:-0}
export IMAGE=${IMAGE:-mmrotate-dev:2026.10.24}
export DOCKER_ARGS="-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
REF_CFG=configs/soda_dinov3/vits-dinov3-comer_rtmdet-p2-nwd-dsl-rka-6e-soda.yaml
REF_CKPT=${REF_CKPT:-work_dirs/vits-dinov3-comer_rtmdet-p2-nwd-dsl-rka-6e-soda/epoch_6.pth}
FAST=configs/comer_fast/vits-dinov3-comer-fast-tov-exactvit_rtmdet-p2-nwd-dsl-rka-6e-soda.yaml
N192=configs/comer_fast/vits-dinov3-comer-fast-tov-exactvit-narrow192_rtmdet-p2-nwd-dsl-rka-6e-soda.yaml
N128=configs/comer_fast/vits-dinov3-comer-fast-tov-exactvit-narrow128_rtmdet-p2-nwd-dsl-rka-6e-soda.yaml
RUN=tools/soda_dinov3/run_experiments.sh

ref=$WORK/$(basename "$REF_CFG" .yaml)
if [[ ! -f $ref/preds_test.pkl ]]; then
    echo "[test] reference $REF_CKPT ($(date))"
    mkdir -p "$ref"
    # The reference was trained with deform_ratio 0.5 (its saved config); the
    # repo config has 1.0. The proxy configs use 0.5 as well.
    docker run --rm --gpus "device=$GPU" --ipc=host --shm-size=16g \
        --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$REPO":/mmrotate -v /mnt:/mnt -w /mmrotate \
        "$IMAGE" python tools/test.py "$REF_CFG" "$REF_CKPT" --work-dir "$ref/test" \
        --out "$ref/preds_test.pkl" --cfg-options model.backbone.deform_ratio=0.5
fi

# The full-width fast config peaks at 22 GB of the 3090's 24 GB without
# checkpoints; the adapter checkpoints are exact (same gradients), so they only
# cost speed here. The narrow configs fit without them.
CFG_OPTIONS="model.backbone.with_cp=True" "$RUN" one "$FAST"
"$RUN" one "$N192"
"$RUN" one "$N128"
"$RUN" falsealarms
echo "[done] ($(date))"
