#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
RUN_NAME="${RUN_NAME:-cluster8_vector_top3_router_baseline100_b32_s5000}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
STAGE="${STAGE:-train}"

IFS=',' read -r -a GPU_ARRAY <<< "$GPU_IDS"
FSDP_DEVICES="${FSDP_DEVICES:-${#GPU_ARRAY[@]}}"
PRETRAINED_PARAMS="${PRETRAINED_PARAMS:-$ROOT/transfer/openpi/openpi-assets/checkpoints/pi0_base/params}"

case "$STAGE" in
  prepare)
    exec bash "$HERE/run.sh" prepare \
      --config "$HERE/config_vector_top8_baseline100_b32.json" \
      --pretrained-params "$PRETRAINED_PARAMS" \
      --reuse-bank "$@"
    ;;
  train)
    exec bash "$HERE/run.sh" train \
      --config "$HERE/config_vector_top8_baseline100_b32.json" \
      --run-name "$RUN_NAME" \
      --gpu "$GPU_IDS" \
      --batch-size 32 \
      --fsdp-devices "$FSDP_DEVICES" \
      --train-steps 5000 \
      --save-interval 1000 \
      --keep-period 1000 \
      --pretrained-params "$PRETRAINED_PARAMS" \
      --reuse-bank "$@"
    ;;
  eval)
    exec bash "$HERE/run.sh" eval \
      --run-name "$RUN_NAME" \
      --gpu "$GPU_IDS" \
      --checkpoint-step "${CHECKPOINT_STEP:-5000}" \
      --eval-episodes "${EVAL_EPISODES:-20}" \
      --eval-seed "${EVAL_SEED:-0}" "$@"
    ;;
  *)
    echo "STAGE must be prepare, train, or eval" >&2
    exit 2
    ;;
esac
