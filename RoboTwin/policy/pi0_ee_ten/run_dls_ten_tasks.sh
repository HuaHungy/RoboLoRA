#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="$ROOT/RoboTwin/policy/pi0/.venv/bin/python"

cd "$ROOT/RoboTwin/policy/pi0_ee_ten"
exec "$PYTHON" -u benchmark_dls_ten_tasks.py "$@"
