#!/usr/bin/env bash
# Two sequential lanes; invoke only after single-GPU smoke tests pass.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_FIRST="${GPU_FIRST:-0}"
GPU_SECOND="${GPU_SECOND:-1}"
[[ "$GPU_FIRST" =~ ^[0-9]+$ && "$GPU_SECOND" =~ ^[0-9]+$ && "$GPU_FIRST" != "$GPU_SECOND" ]] || {
  echo 'Choose two different GPU indices'; exit 2;
}
LOG_DIR="${LOG_DIR:-$HERE/../logs/ablations}"
mkdir -p "$LOG_DIR"
exec 9>"$LOG_DIR/.queue.lock"
flock -n 9 || { echo 'An ablation queue already owns this log directory'; exit 2; }
lane() {
  local device="$1"
  shift
  for variant in "$@"; do
    echo "$(date -Is) start $variant on GPU $device"
    env -u CONFIG -u RUN_NAME VARIANT="$variant" GPU_IDS="$device" FSDP_DEVICES=1 STAGE=train \
      bash "$HERE/run.sh" > "$LOG_DIR/router_${variant}.log" 2>&1
    echo "$(date -Is) finished $variant"
  done
}
lane "$GPU_FIRST" A B D &
first_pid=$!
lane "$GPU_SECOND" C E &
second_pid=$!
code=0
wait "$first_pid" || code=1
wait "$second_pid" || code=1
exit "$code"
