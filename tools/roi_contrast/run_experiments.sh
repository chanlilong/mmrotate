#!/usr/bin/env bash
# Copyright (c) OpenMMLab. All rights reserved.
# Run the RoI-contrastive pre-training study (configs/soda_dinov3_roi_contrast/README.md)
# inside the dev container. Finished steps are skipped, so the script can be re-run after
# an interruption.
#
#   tools/roi_contrast/run_experiments.sh pretrain  # P: SupCon + SSL, 6 epochs
#   tools/roi_contrast/run_experiments.sh finetune  # F: P -> plain detector, 6 epochs, test
#   tools/roi_contrast/run_experiments.sh joint     # J: P -> detection + contrastive, test
#   tools/roi_contrast/run_experiments.sh control   # C: the baseline for 12 epochs, test
#   tools/roi_contrast/run_experiments.sh holdout   # H: P with three classes held out
#   tools/roi_contrast/run_experiments.sh eval      # box retrieval of B, P, J, F, H
#   tools/roi_contrast/run_experiments.sh collect   # results.md from the above
#   tools/roi_contrast/run_experiments.sh all       # everything, in that order
#
# Env: IMAGE (docker image; the box-retrieval step needs nothing more than the dev image),
# WORK (work dir root), GPU (device id), BASELINE (the baseline run's directory),
# CFG_OPTIONS (extra --cfg-options), DOCKER_ARGS (extra `docker run` arguments).
set -euo pipefail

IMAGE=${IMAGE:-mmrotate-dev:2026.10.24}
WORK=${WORK:-work_dirs/soda_dinov3_roi_contrast}
GPU=${GPU:-0}
BASELINE=${BASELINE:-work_dirs/soda_dinov3/convnext-t-dinov3_rtmdet-p2-6e-soda}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CFG=configs/soda_dinov3_roi_contrast
STEM=convnext-t-dinov3_rtmdet-p2-6e-soda
read -r -a CFG_OPTS <<< "${CFG_OPTIONS:-}"
read -r -a DOCKER_EXTRA <<< "${DOCKER_ARGS:-}"

PRETRAIN=$CFG/${STEM}_pretrain.yaml
HOLDOUT=$CFG/${STEM}_pretrain-holdout.yaml
FINETUNE=$CFG/${STEM}_finetune.yaml
JOINT=$CFG/${STEM}_joint.yaml
CONTROL=$CFG/convnext-t-dinov3_rtmdet-p2-12e-soda.yaml
# Classes H holds out of SupCon: helicopter, large-vehicle, windmill.
NOVEL="1 3 8"

in_docker() {
    docker run --rm --gpus "device=$GPU" --ipc=host --shm-size=16g \
        --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/mmrotate \
        -v "$REPO":/mmrotate -v /mnt:/mnt -w /mmrotate "${DOCKER_EXTRA[@]}" "$IMAGE" "$@"
}

# train <config> <last epoch> [extra cfg-options ...]: skipped when the last checkpoint exists.
train() {
    local cfg=$1 last=$2
    shift 2
    local name wd
    name=$(basename "$cfg" .yaml)
    wd=$WORK/$name
    if [[ -f $wd/epoch_$last.pth ]]; then
        echo "[skip] train $name (epoch_$last.pth present)"
        return
    fi
    echo "[train] $name ($(date))"
    # Retry a crashed training from the latest checkpoint.
    local attempt rc resume=()
    for attempt in 1 2 3; do
        in_docker python tools/train.py "$cfg" --work-dir "$wd" "${resume[@]}" \
            --cfg-options randomness.seed=0 "$@" "${CFG_OPTS[@]}" && return
        rc=$?
        echo "[retry] $name: train exited with $rc (attempt $attempt, $(date))"
        resume=(--resume)
    done
    return "$rc"
}

# test <config> <last epoch>: detection metrics on the test split.
test_run() {
    local cfg=$1 last=$2 name wd
    name=$(basename "$cfg" .yaml)
    wd=$WORK/$name
    if compgen -G "$wd/test/*/*.json" >/dev/null; then
        echo "[skip] test $name (metrics present)"
        return
    fi
    echo "[test] $name ($(date))"
    in_docker python tools/test.py "$cfg" "$wd/epoch_$last.pth" --work-dir "$wd/test" \
        ${CFG_OPTS[@]:+--cfg-options "${CFG_OPTS[@]}"}
}

# retrieval <config> <checkpoint> <tag> [args ...]: box retrieval into $WORK/eval/<tag>.
retrieval() {
    local cfg=$1 ckpt=$2 tag=$3
    shift 3
    if [[ -f $WORK/eval/$tag/box_retrieval.json ]]; then
        echo "[skip] retrieval $tag"
        return
    fi
    echo "[retrieval] $tag ($(date))"
    in_docker python -m tools.roi_contrast.eval_box_retrieval "$cfg" "$ckpt" \
        --out "$WORK/eval/$tag" "$@"
}

step() {
    case $1 in
        pretrain)
            train "$PRETRAIN" 6
            ;;
        finetune)
            train "$FINETUNE" 6 load_from="$WORK/${STEM}_pretrain/epoch_6.pth"
            test_run "$FINETUNE" 6
            ;;
        joint)
            train "$JOINT" 6 load_from="$WORK/${STEM}_pretrain/epoch_6.pth"
            test_run "$JOINT" 6
            ;;
        control)
            train "$CONTROL" 12
            test_run "$CONTROL" 12
            ;;
        holdout)
            train "$HOLDOUT" 6
            ;;
        eval)
            # shellcheck disable=SC2086
            {
                retrieval "$BASELINE/$STEM.yaml" "$BASELINE/epoch_6.pth" baseline --novel $NOVEL
                retrieval "$PRETRAIN" "$WORK/${STEM}_pretrain/epoch_6.pth" pretrain --novel $NOVEL
                retrieval "$HOLDOUT" "$WORK/${STEM}_pretrain-holdout/epoch_6.pth" holdout \
                    --novel $NOVEL
                retrieval "$JOINT" "$WORK/${STEM}_joint/epoch_6.pth" joint --novel $NOVEL
                retrieval "$FINETUNE" "$WORK/${STEM}_finetune/epoch_6.pth" finetune --novel $NOVEL
            }
            ;;
        collect)
            in_docker python tools/roi_contrast/collect_results.py "$WORK" --baseline "$BASELINE"
            ;;
        *)
            sed -n '3,19p' "$0"
            exit 1
            ;;
    esac
}

if [[ ${1:-} == all ]]; then
    for s in pretrain finetune joint holdout control eval collect; do
        step "$s"
    done
else
    step "${1:-}"
fi
