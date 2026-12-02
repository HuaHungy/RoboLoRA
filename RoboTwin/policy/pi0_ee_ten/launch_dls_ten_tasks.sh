#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SESSION="robotwin_dls_ten_15000"
LOG="$ROOT/dls_ten_step15000_n20.log"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION"
  exit 0
fi

tmux new-session -d -s "$SESSION" \
  "cd '$ROOT' && bash RoboTwin/policy/pi0_ee_ten/run_dls_ten_tasks.sh --checkpoint-step 15000 --episodes 20 --gpu 0 > '$LOG' 2>&1"
echo "started tmux=$SESSION log=$LOG"
