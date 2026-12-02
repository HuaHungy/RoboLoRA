#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SESSION="robotwin_dls_baseline100_steps"
SUMMARY="$ROOT/RoboTwin/policy/pi0_ee_ten/runs/pi0_ten_baseline100_b32_s20000/dls_checkpoint_comparison/steps_10000_20000_5000_fixture15000_seed0_n20/summary.json"
LOG="$ROOT/dls_baseline100_steps_5000_10000_20000.log"
PYTHON="$ROOT/RoboTwin/policy/pi0/.venv/bin/python"

while tmux has-session -t "$SESSION" 2>/dev/null; do
  sleep 60
done

complete() {
  SUMMARY="$SUMMARY" "$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

path = Path(os.environ["SUMMARY"])
if not path.is_file():
    raise SystemExit(1)
payload = json.loads(path.read_text())
checkpoints = payload.get("checkpoints", [])
raise SystemExit(0 if len(checkpoints) == 3 and all(
    item.get("aggregate", {}).get("tasks_complete") == 10 for item in checkpoints
) else 1)
PY
}

for attempt in 1 2 3; do
  if complete; then
    echo "DLS suite complete" >> "$LOG"
    exit 0
  fi
  echo "DLS suite repair pass $attempt" >> "$LOG"
  cd "$ROOT/RoboTwin/policy/pi0_ee_ten"
  "$PYTHON" -u evaluate_dls_checkpoints.py \
    --steps 10000 20000 5000 --episodes 20 --seed 0 --gpu 0 >> "$LOG" 2>&1
done

complete
