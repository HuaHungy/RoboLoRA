#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STAGE="${STAGE:-train}"
RUN_NAME="${RUN_NAME:-pi0_ten_baseline500_b32_s5000}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
IFS=',' read -r -a GPU_ARRAY <<< "$GPU_IDS"
FSDP_DEVICES="${FSDP_DEVICES:-${#GPU_ARRAY[@]}}"

exec bash "$HERE/run.sh" "$STAGE" \
  --config "$HERE/baseline500_config.json" \
  --run-name "$RUN_NAME" \
  --gpu "$GPU_IDS" \
  --batch-size 32 \
  --fsdp-devices "$FSDP_DEVICES" \
  --train-steps 5000 \
  --save-interval 1000 \
  --keep-period 1000 \
  "$@"
