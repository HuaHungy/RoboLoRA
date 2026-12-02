#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
FSDP_DEVICES="${FSDP_DEVICES:-4}"
STAGE="${STAGE:-train}"
RUN_NAME="${RUN_NAME:-ten_top8_lorahub_e20_b32}"
PRETRAINED_PARAMS="${PRETRAINED_PARAMS:-$ROOT/transfer/openpi/openpi-assets/checkpoints/pi0_base/params}"
CONFIG="$HERE/config_ten_top8_b32.json"

case "$STAGE" in
  prepare)
    exec bash "$HERE/run.sh" prepare --config "$CONFIG" --clusters 4 23 25 8 3 6 31 19 \
      --batch-size 32 --epochs 20 --warmup-steps 25 \
      --pretrained-params "$PRETRAINED_PARAMS" "$@"
    ;;
  check)
    exec bash "$HERE/run.sh" check --config "$CONFIG" --gpu "$GPU_IDS" \
      --batch-size 32 --fsdp-devices "$FSDP_DEVICES" \
      --pretrained-params "$PRETRAINED_PARAMS" "$@"
    ;;
  train)
    exec bash "$HERE/run.sh" train --config "$CONFIG" --run-name "$RUN_NAME" \
      --clusters 4 23 25 8 3 6 31 19 --gpu "$GPU_IDS" --batch-size 32 \
      --epochs 20 --warmup-steps 25 --fsdp-devices "$FSDP_DEVICES" \
      --pretrained-params "$PRETRAINED_PARAMS" "$@"
    ;;
  *) echo "STAGE must be prepare, check, or train" >&2; exit 2 ;;
esac
