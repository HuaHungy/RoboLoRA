#!/usr/bin/env bash
# New experiments only. F32 starts after BOTH single-GPU lanes complete.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_FIRST="${GPU_FIRST:-0}"
GPU_SECOND="${GPU_SECOND:-1}"
[[ "$GPU_FIRST" =~ ^[0-9]+$ && "$GPU_SECOND" =~ ^[0-9]+$ && "$GPU_FIRST" != "$GPU_SECOND" ]] || {
  echo 'Choose two different GPU indices'; exit 2;
}
for variant in C_LR2 D_LR1 E_LR1 F8 F32; do
  [[ -f "$HERE/generated/$variant.json" ]] || { echo "Missing config: $variant"; exit 2; }
done
LOG_DIR="${LOG_DIR:-$HERE/../logs/lr_matching}"
mkdir -p "$LOG_DIR"
exec 9>"$LOG_DIR/.queue.lock"
flock -n 9 || { echo 'This LR/matching queue is already running'; exit 2; }

run_variant() {
  local variant="$1" devices="$2" shards="$3"
  echo "$(date -Is) start $variant on GPU $devices (FSDP=$shards)"
  if [[ "${DRY_RUN:-0}" != 1 ]]; then
    env -u CONFIG -u RUN_NAME VARIANT="$variant" GPU_IDS="$devices" FSDP_DEVICES="$shards" STAGE=train \
      bash "$HERE/run.sh" >> "$LOG_DIR/router_${variant}.log" 2>&1 || return $?
  fi
  echo "$(date -Is) finished $variant"
}
lane() {
  local device="$1"
  shift
  for variant in "$@"; do
    run_variant "$variant" "$device" 1 || return $?
  done
}
lane "$GPU_FIRST" C_LR2 E_LR1 &
first_pid=$!
lane "$GPU_SECOND" D_LR1 F8 &
second_pid=$!
code=0
wait "$first_pid" || code=1
wait "$second_pid" || code=1
[[ "$code" == 0 ]] || { echo 'A lane failed; F32 will not start. Check per-variant logs.'; exit 1; }
run_variant F32 "$GPU_FIRST,$GPU_SECOND" 2
