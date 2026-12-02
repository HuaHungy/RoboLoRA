#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
DATASET_SIZE="${DATASET_SIZE:-100}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
STAGE="${STAGE:-train}"

case "$DATASET_SIZE" in
  100)
    CONFIG="$HERE/config_ten_top8_baseline100_b32_s10000.json"
    DEFAULT_RUN="cluster8_ten_top3_router_baseline100_b32_s10000"
    ;;
  500)
    CONFIG="$HERE/config_ten_top8_baseline500_b32_s10000.json"
    DEFAULT_RUN="cluster8_ten_top3_router_baseline500_b32_s10000"
    ;;
  *) echo "DATASET_SIZE must be 100 or 500" >&2; exit 2 ;;
esac

RUN_NAME="${RUN_NAME:-$DEFAULT_RUN}"
IFS=',' read -r -a GPU_ARRAY <<< "$GPU_IDS"
FSDP_DEVICES="${FSDP_DEVICES:-${#GPU_ARRAY[@]}}"
PRETRAINED_PARAMS="${PRETRAINED_PARAMS:-$ROOT/transfer/openpi/openpi-assets/checkpoints/pi0_base/params}"

case "$STAGE" in
  prepare)
    exec bash "$HERE/run.sh" prepare --config "$CONFIG" \
      --pretrained-params "$PRETRAINED_PARAMS" "$@"
    ;;
  train)
    REUSE=()
    test -f "$HERE/expert_bank/ten_top8_top3_lora_bank.npz" && REUSE=(--reuse-bank)
    exec bash "$HERE/run.sh" train --config "$CONFIG" --run-name "$RUN_NAME" \
      --gpu "$GPU_IDS" --batch-size 32 --fsdp-devices "$FSDP_DEVICES" \
      --train-steps 10000 --save-interval 2000 --keep-period 2000 \
      --pretrained-params "$PRETRAINED_PARAMS" "${REUSE[@]}" "$@"
    ;;
  eval)
    exec bash "$HERE/run.sh" eval --run-name "$RUN_NAME" --gpu "$GPU_IDS" \
      --checkpoint-step "${CHECKPOINT_STEP:-10000}" \
      --eval-episodes "${EVAL_EPISODES:-20}" --eval-seed "${EVAL_SEED:-0}" "$@"
    ;;
  *) echo "STAGE must be prepare, train, or eval" >&2; exit 2 ;;
esac
