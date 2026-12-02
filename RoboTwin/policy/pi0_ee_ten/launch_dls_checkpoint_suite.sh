#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SESSION="robotwin_dls_baseline100_steps"
LOG="$ROOT/dls_baseline100_steps_5000_10000_20000.log"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION"
  exit 0
fi

tmux new-session -d -s "$SESSION" \
  "cd '$ROOT/RoboTwin/policy/pi0_ee_ten' && '$ROOT/RoboTwin/policy/pi0/.venv/bin/python' -u evaluate_dls_checkpoints.py --steps 10000 20000 5000 --episodes 20 --seed 0 --gpu 0 > '$LOG' 2>&1"
echo "started tmux=$SESSION log=$LOG"
