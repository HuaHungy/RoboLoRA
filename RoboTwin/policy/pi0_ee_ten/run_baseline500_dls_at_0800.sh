#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
POLICY_DIR="$ROOT/RoboTwin/policy/pi0_ee_ten"
PYTHON="$ROOT/RoboTwin/policy/pi0/.venv/bin/python"
BASELINE100_SUMMARY="$POLICY_DIR/runs/pi0_ten_baseline100_b32_s20000/dls_checkpoint_comparison/steps_10000_20000_5000_fixture15000_seed0_n20/summary.json"
BASELINE500_RUN="$POLICY_DIR/runs/pi0_ten_baseline500_b32_s20000"
BASELINE500_MODEL="$BASELINE500_RUN/checkpoints/joint_pi0_ee_ten_lora/model"
OUTPUT_DIR="$BASELINE500_RUN/dls_checkpoint_comparison/steps_5000_10000_15000_20000_fixture15000_seed0_n20"
LOG="$ROOT/dls_baseline500_steps_5000_10000_15000_20000.log"
GPU_ID="${GPU_ID:-0}"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"
}

next_eight_epoch() {
  local now today_eight
  now="$(date +%s)"
  today_eight="$(date -d 'today 08:00' +%s)"
  if (( now < today_eight )); then
    printf '%s\n' "$today_eight"
  else
    date -d 'tomorrow 08:00' +%s
  fi
}

baseline100_complete() {
  SUMMARY="$BASELINE100_SUMMARY" "$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

path = Path(os.environ["SUMMARY"])
if not path.is_file():
    raise SystemExit(1)
payload = json.loads(path.read_text())
by_step = {int(item["step"]): item for item in payload.get("checkpoints", [])}
expected = (5000, 10000, 20000)
raise SystemExit(0 if all(
    step in by_step
    and by_step[step].get("aggregate", {}).get("tasks_complete") == 10
    and by_step[step].get("aggregate", {}).get("episodes") == 200
    for step in expected
) else 1)
PY
}

baseline500_checkpoints_ready() {
  local step
  for step in 5000 10000 15000 20000; do
    [[ -d "$BASELINE500_MODEL/$step/params" ]] || return 1
    [[ -d "$BASELINE500_MODEL/$step/assets" ]] || return 1
    [[ -f "$BASELINE500_MODEL/$step/_CHECKPOINT_METADATA" ]] || return 1
  done
}

baseline500_complete() {
  SUMMARY="$OUTPUT_DIR/summary.json" "$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

path = Path(os.environ["SUMMARY"])
if not path.is_file():
    raise SystemExit(1)
payload = json.loads(path.read_text())
by_step = {int(item["step"]): item for item in payload.get("checkpoints", [])}
expected = (5000, 10000, 15000, 20000)
raise SystemExit(0 if all(
    step in by_step
    and by_step[step].get("aggregate", {}).get("tasks_complete") == 10
    and by_step[step].get("aggregate", {}).get("episodes") == 200
    for step in expected
) else 1)
PY
}

mkdir -p "$(dirname "$LOG")"
touch "$LOG"
target_epoch="$(next_eight_epoch)"
log "Scheduled for $(date -d "@$target_epoch" '+%F %T %Z'); GPU=$GPU_ID"
while (( $(date +%s) < target_epoch )); do
  sleep 60
done

log "08:00 gate reached; checking baseline100 DLS suite"
while ! baseline100_complete; do
  log "baseline100 is not complete yet; checking again in 60 seconds"
  sleep 60
done
log "baseline100 checkpoints 5000/10000/20000 are complete (10 tasks x 20 episodes each)"

while ! baseline500_checkpoints_ready; do
  log "baseline500 checkpoints are still being materialized; checking again in 60 seconds"
  sleep 60
done
log "baseline500 checkpoints 5000/10000/15000/20000 are ready"

cd "$POLICY_DIR"
for attempt in 1 2 3; do
  if baseline500_complete; then
    log "baseline500 DLS suite was already complete"
    exit 0
  fi
  log "starting baseline500 DLS evaluation pass $attempt"
  "$PYTHON" -u evaluate_dls_run_checkpoints.py \
    --run-dir "$BASELINE500_RUN" \
    --steps 5000 10000 15000 20000 \
    --label "Baseline500" \
    --episodes 20 \
    --seed 0 \
    --gpu "$GPU_ID" \
    --fixture-step 15000 \
    --fixture-run-dir "$POLICY_DIR/runs/pi0_ten_baseline100_b32_s20000" \
    --output-dir "$OUTPUT_DIR" >> "$LOG" 2>&1
done

if baseline500_complete; then
  log "baseline500 DLS suite complete: $OUTPUT_DIR/report.md"
else
  log "baseline500 DLS suite remains incomplete after three passes"
  exit 1
fi
