#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SESSION="robotwin_dls_baseline500_at_0800"

if tmux has-session -t "=$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION"
  exit 0
fi

tmux new-session -d -s "$SESSION" \
  "cd '$ROOT' && bash RoboTwin/policy/pi0_ee_ten/run_baseline500_dls_at_0800.sh"
echo "started tmux=$SESSION log=$ROOT/dls_baseline500_steps_5000_10000_15000_20000.log"
