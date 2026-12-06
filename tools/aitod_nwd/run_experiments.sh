#!/usr/bin/env bash
# Copyright (c) OpenMMLab. All rights reserved.
# AI-TOD v2 label-assigner study (configs/aitod_nwd/README.md): train inside the
# dev container, then evaluate the last (EMA) checkpoint on the test split.
# Finished runs (test metrics present) are skipped, so the script can be re-run
# after an interruption.
#
#   tools/aitod_nwd/run_experiments.sh smoke    # 20 iterations + 40 test images per config
#   tools/aitod_nwd/run_experiments.sh rtmdet   # A1-A6, seed 0
#   tools/aitod_nwd/run_experiments.sh frcnn    # F1, F2 (paper reproduction)
#   tools/aitod_nwd/run_experiments.sh seeds    # A1, A2 with seed 1
#   tools/aitod_nwd/run_experiments.sh all      # rtmdet, frcnn, seeds
#   tools/aitod_nwd/run_experiments.sh hungarian  # H1-H3 (FastHungarian), then their NMS-free tests
#   tools/aitod_nwd/run_experiments.sh nonms <config> [seed]  # re-test without NMS
#   tools/aitod_nwd/run_experiments.sh tuned    # T1-T4 (assigner-advisor suggestions), if written
#   tools/aitod_nwd/run_experiments.sh seeds2   # A7 and H2 with seed 1
#   tools/aitod_nwd/run_experiments.sh mink     # M1: NWD-DSL-RKA with a dynamic-k floor of 3
#   tools/aitod_nwd/run_experiments.sh one <config> [seed]
#   tools/aitod_nwd/run_experiments.sh collect  # markdown results
#
# Env: IMAGE (docker image), WORK (work dir root), GPU (device id or UUID),
# CFG_OPTIONS (extra --cfg-options for train/test), DOCKER_ARGS.
set -euo pipefail

IMAGE=${IMAGE:-mmrotate-dev:2026.10.24}
WORK=${WORK:-work_dirs/aitod_nwd}
GPU=${GPU:-0}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CFG=configs/aitod_nwd
read -r -a CFG_OPTS <<< "${CFG_OPTIONS:-}"
read -r -a DOCKER_EXTRA <<< "${DOCKER_ARGS:-}"

P=$CFG/convnext-t-dinov3_rtmdet-p2
DSL=$P-12e-aitod.yaml
NWD_DSL_RKA=$P-nwd-dsl-rka-12e-aitod.yaml
NWD_RKA_K9=$P-nwd-rka-k9-12e-aitod.yaml
NWD_RKA_K3=$P-nwd-rka-k3-12e-aitod.yaml
IOU_RKA_K3=$P-iou-rka-k3-12e-aitod.yaml
NWD_COST_DSL=$P-nwd-cost-dsl-12e-aitod.yaml
FRCNN=$CFG/rotated-faster-rcnn-le90_r50_fpn_1x_aitod.yaml
FRCNN_NWD=$CFG/rotated-faster-rcnn-le90_r50_fpn_nwd-rka-1x_aitod.yaml
NWD_RKA_NOIGN=$P-nwd-rka-k3-noign-12e-aitod.yaml
RTMDET=("$DSL" "$NWD_DSL_RKA" "$IOU_RKA_K3" "$NWD_RKA_K3" "$NWD_RKA_K9" "$NWD_COST_DSL")
FH_IOU=$P-fh-iou-12e-aitod.yaml
FH_NWD=$P-fh-nwd-12e-aitod.yaml
FH_NWD_K3=$P-fh-nwd-k3-12e-aitod.yaml
HUNGARIAN=("$FH_IOU" "$FH_NWD" "$FH_NWD_K3")
TUNED=("$P-tuned-dsl-12e-aitod.yaml" "$P-tuned-nwd-dsl-rka-12e-aitod.yaml"
       "$P-tuned-nwd-rka-12e-aitod.yaml" "$P-tuned-fh-12e-aitod.yaml")
MINK=$P-nwd-dsl-rka-mink3-12e-aitod.yaml

in_docker() {
    docker run --rm --gpus "device=$GPU" --ipc=host --shm-size=16g \
        --user "$(id -u):$(id -g)" -e HOME=/tmp \
        -v "$REPO":/mmrotate -v /mnt:/mnt -w /mmrotate "${DOCKER_EXTRA[@]}" "$IMAGE" "$@"
}

run_name() {
    local name
    name=$(basename "$1" .yaml)
    [[ ${2:-0} != 0 ]] && name=${name}_seed$2
    echo "$name"
}

# train_test <config> [seed]
train_test() {
    local cfg=$1 seed=${2:-0}
    local name wd
    name=$(run_name "$cfg" "$seed")
    wd=$WORK/$name
    if compgen -G "$wd/test/*/*.json" >/dev/null; then
        echo "[skip] $name (test metrics present)"
        return
    fi
    echo "[train] $name ($(date))"
    # Retry a crashed training from the latest checkpoint; --resume starts from
    # scratch when there is none yet.
    local attempt rc resume=()
    for attempt in 1 2 3; do
        in_docker python tools/train.py "$cfg" --work-dir "$wd" "${resume[@]}" \
            --cfg-options randomness.seed="$seed" "${CFG_OPTS[@]}" && break
        rc=$?
        echo "[retry] $name: train exited with $rc (attempt $attempt, $(date))"
        [[ $attempt == 3 ]] && return "$rc"
        resume=(--resume)
    done
    local ckpt
    ckpt=$(sed 's#^/mmrotate/##' "$wd/last_checkpoint")
    echo "[test] $name: $ckpt ($(date))"
    in_docker python tools/test.py "$cfg" "$ckpt" --work-dir "$wd/test" \
        --out "$wd/preds_test.pkl" ${CFG_OPTS[@]:+--cfg-options "${CFG_OPTS[@]}"}
}

# nonms <config> [seed]: test the run's last checkpoint with NMS disabled
# (rotated NMS at IoU 1.0 suppresses nothing), into <run>/test_nonms. This is
# how a one-to-one (NMS-free) detector is meant to be evaluated.
nonms() {
    local cfg=$1 seed=${2:-0}
    local name wd ckpt
    name=$(run_name "$cfg" "$seed")
    wd=$WORK/$name
    if compgen -G "$wd/test_nonms/*/*.json" >/dev/null; then
        echo "[skip] $name no-NMS test (metrics present)"
        return
    fi
    ckpt=$(sed 's#^/mmrotate/##' "$wd/last_checkpoint")
    echo "[test-nonms] $name: $ckpt ($(date))"
    in_docker python tools/test.py "$cfg" "$ckpt" --work-dir "$wd/test_nonms" \
        --cfg-options model.test_cfg.nms.iou_threshold=1.0 "${CFG_OPTS[@]}"
}

# smoke <config>: a few iterations and a small test, to catch config errors
# before the long runs.
smoke() {
    local cfg=$1 name wd
    name=$(run_name "$cfg")
    wd=$WORK/smoke/$name
    echo "[smoke] $name ($(date))"
    in_docker python tools/train.py "$cfg" --work-dir "$wd" --cfg-options \
        train_dataloader.dataset.indices=80 train_cfg.max_epochs=1 train_cfg.val_interval=1 \
        val_dataloader.dataset.indices=40 default_hooks.checkpoint.interval=1 \
        default_hooks.logger.interval=5 "${CFG_OPTS[@]}"
    in_docker python tools/test.py "$cfg" "$wd/epoch_1.pth" --work-dir "$wd/test" \
        --cfg-options test_dataloader.dataset.indices=40 "${CFG_OPTS[@]}"
}

case ${1:-} in
    smoke)
        for cfg in "${RTMDET[@]}" "$FRCNN" "$FRCNN_NWD" "${HUNGARIAN[@]}"; do smoke "$cfg"; done
        ;;
    smoke-hungarian)
        for cfg in "${HUNGARIAN[@]}"; do smoke "$cfg"; done
        ;;
    hungarian)
        for cfg in "${HUNGARIAN[@]}"; do train_test "$cfg"; done
        for cfg in "${HUNGARIAN[@]}" "$DSL"; do nonms "$cfg"; done
        ;;
    nonms)
        nonms "$2" "${3:-0}"
        ;;
    tuned)
        for cfg in "${TUNED[@]}"; do
            if [[ -f $cfg ]]; then train_test "$cfg"; else echo "[skip] $cfg (not written)"; fi
        done
        [[ -f ${TUNED[3]} ]] && nonms "${TUNED[3]}"  # the FastHungarian arm is one-to-one
        ;;
    seeds2)
        train_test "$NWD_RKA_NOIGN" 1
        train_test "$FH_NWD" 1
        nonms "$FH_NWD" 1
        ;;
    mink)
        train_test "$MINK"
        ;;
    rtmdet)
        for cfg in "${RTMDET[@]}"; do train_test "$cfg"; done
        ;;
    frcnn)
        train_test "$FRCNN"
        train_test "$FRCNN_NWD"
        ;;
    seeds)
        train_test "$DSL" 1
        train_test "$NWD_DSL_RKA" 1
        ;;
    all)
        "$0" rtmdet
        "$0" frcnn
        "$0" seeds
        ;;
    one)
        train_test "$2" "${3:-0}"
        ;;
    collect)
        in_docker python tools/aitod_nwd/collect_results.py "$WORK"
        ;;
    *)
        sed -n '3,22p' "$0"
        exit 1
        ;;
esac
