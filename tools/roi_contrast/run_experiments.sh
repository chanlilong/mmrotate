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
#   tools/roi_contrast/run_experiments.sh eval      # box retrieval of every checkpoint
#   tools/roi_contrast/run_experiments.sh collect   # results.md from the above
#   tools/roi_contrast/run_experiments.sh all       # round 1, in that order
#
# Round 2, the frozen-encoder protocol of SupCon (codes: RESULTS.md, "The runs"):
#   tools/roi_contrast/run_experiments.sh frozen           # FZ: P, neck + class towers frozen
#   tools/roi_contrast/run_experiments.sh baseline-frozen  # BZ: the same on B's encoder
#   tools/roi_contrast/run_experiments.sh lpft             # LP-FT: frozen 3 epochs, then all
#   tools/roi_contrast/run_experiments.sh lowlr            # LR: P, neck + towers at 0.1x lr
#   tools/roi_contrast/run_experiments.sh joint-frozen     # JZ: J with FZ's freeze
#   tools/roi_contrast/run_experiments.sh probe            # box linear probe of every checkpoint
#   tools/roi_contrast/run_experiments.sh round2           # the above, then eval and collect
#
# Round 3, background boxes as negatives (codes: RESULTS.md, "The runs"):
#   tools/roi_contrast/run_experiments.sh pretrain-bg      # PB: P with background negatives
#   tools/roi_contrast/run_experiments.sh joint-frozen-bg  # JZB: JZ started from PB
#   tools/roi_contrast/run_experiments.sh round3           # the two, then eval, probe, collect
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
FROZEN=$CFG/${STEM}_finetune-frozen.yaml
JOINT_FROZEN=$CFG/${STEM}_joint-frozen.yaml
BASE_FROZEN=$CFG/${STEM}_baseline-frozen.yaml
LPFT=$CFG/${STEM}_lpft.yaml
LOWLR=$CFG/${STEM}_finetune-lowlr.yaml
PRETRAIN_BG=$CFG/${STEM}_pretrain-bg.yaml
JOINT_FROZEN_BG=$CFG/${STEM}_joint-frozen-bg.yaml
# B's checkpoint reduced to backbone, neck and class towers (BZ starts from it).
BASE_ENCODER=$WORK/baseline_encoder.pth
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

# probe <config> <checkpoint> <tag> <readings ...>: box linear probe into $WORK/eval/<tag>.
probe() {
    local cfg=$1 ckpt=$2 tag=$3
    shift 3
    if [[ -f $WORK/eval/$tag/linear_probe.json ]]; then
        echo "[skip] probe $tag"
        return
    fi
    echo "[probe] $tag ($(date))"
    # shellcheck disable=SC2086
    in_docker python -m tools.roi_contrast.linear_probe "$cfg" "$ckpt" --out "$WORK/eval/$tag" \
        --novel $NOVEL --strides 8 --poolings gem --readings "$@"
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
                local name cfg
                for name in finetune-frozen joint-frozen baseline-frozen lpft finetune-lowlr \
                    pretrain-bg joint-frozen-bg; do
                    cfg=$CFG/${STEM}_$name.yaml
                    [[ -f $WORK/${STEM}_$name/epoch_6.pth ]] || continue
                    retrieval "$cfg" "$WORK/${STEM}_$name/epoch_6.pth" "$name" --novel $NOVEL
                done
            }
            ;;
        frozen)
            train "$FROZEN" 6 load_from="$WORK/${STEM}_pretrain/epoch_6.pth"
            test_run "$FROZEN" 6
            ;;
        joint-frozen)
            train "$JOINT_FROZEN" 6 load_from="$WORK/${STEM}_pretrain/epoch_6.pth"
            test_run "$JOINT_FROZEN" 6
            ;;
        baseline-frozen)
            if [[ ! -f $BASE_ENCODER ]]; then
                in_docker python tools/roi_contrast/strip_checkpoint.py \
                    "$BASELINE/epoch_6.pth" "$BASE_ENCODER" \
                    --keep backbone. neck. bbox_head.cls_convs.
            fi
            train "$BASE_FROZEN" 6 load_from="$BASE_ENCODER"
            test_run "$BASE_FROZEN" 6
            ;;
        lpft)
            train "$LPFT" 6 load_from="$WORK/${STEM}_pretrain/epoch_6.pth"
            test_run "$LPFT" 6
            ;;
        lowlr)
            train "$LOWLR" 6 load_from="$WORK/${STEM}_pretrain/epoch_6.pth"
            test_run "$LOWLR" 6
            ;;
        pretrain-bg)
            train "$PRETRAIN_BG" 6
            ;;
        joint-frozen-bg)
            train "$JOINT_FROZEN_BG" 6 load_from="$WORK/${STEM}_pretrain-bg/epoch_6.pth"
            test_run "$JOINT_FROZEN_BG" 6
            ;;
        probe)
            probe "$BASELINE/$STEM.yaml" "$BASELINE/epoch_6.pth" baseline head_cls backbone
            probe "$PRETRAIN" "$WORK/${STEM}_pretrain/epoch_6.pth" pretrain head_cls embed
            probe "$HOLDOUT" "$WORK/${STEM}_pretrain-holdout/epoch_6.pth" holdout head_cls embed
            probe "$JOINT" "$WORK/${STEM}_joint/epoch_6.pth" joint head_cls embed
            probe "$FINETUNE" "$WORK/${STEM}_finetune/epoch_6.pth" finetune head_cls
            local name readings
            for name in finetune-frozen joint-frozen baseline-frozen lpft finetune-lowlr \
                pretrain-bg joint-frozen-bg; do
                [[ -f $WORK/${STEM}_$name/epoch_6.pth ]] || continue
                readings=head_cls
                [[ $name == joint-frozen* || $name == pretrain-bg ]] && readings="head_cls embed"
                # shellcheck disable=SC2086
                probe "$CFG/${STEM}_$name.yaml" "$WORK/${STEM}_$name/epoch_6.pth" "$name" $readings
            done
            ;;
        collect)
            in_docker python tools/roi_contrast/collect_results.py "$WORK" --baseline "$BASELINE"
            ;;
        *)
            sed -n '3,33p' "$0"
            exit 1
            ;;
    esac
}

if [[ ${1:-} == all ]]; then
    for s in pretrain finetune joint holdout control eval collect; do
        step "$s"
    done
elif [[ ${1:-} == round2 ]]; then
    for s in frozen baseline-frozen lpft lowlr joint-frozen eval probe collect; do
        step "$s"
    done
elif [[ ${1:-} == round3 ]]; then
    for s in pretrain-bg joint-frozen-bg eval probe collect; do
        step "$s"
    done
else
    step "${1:-}"
fi
