#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DOWNLOAD_ROOT="$ROOT/modelscope_downloads"
RUNS_ROOT="$ROOT/RoboTwin/policy/pi0_ee_ten/runs"

materialize_repo() {
  local source_directory="$1"
  local run_name="$2"
  local model_directory="$RUNS_ROOT/$run_name/checkpoints/joint_pi0_ee_ten_lora/model"

  echo "Verifying archives in $source_directory"
  (
    cd "$source_directory"
    for checksum_file in ./*.tar.zst.sha256; do
      sha256sum -c "$checksum_file"
    done
  )

  mkdir -p "$model_directory"
  for archive in "$source_directory"/*.tar.zst; do
    echo "Extracting $(basename "$archive") into $model_directory"
    ionice -c 2 -n 7 nice -n 10 tar --zstd -xf "$archive" -C "$model_directory"
  done
}

materialize_repo \
  "$DOWNLOAD_ROOT/robotwin-pi0-ten-baseline100-b32-s20000" \
  "pi0_ten_baseline100_b32_s20000"
materialize_repo \
  "$DOWNLOAD_ROOT/robotwin-pi0-ten-baseline500-b32-s20000" \
  "pi0_ten_baseline500_b32_s20000"
materialize_repo \
  "$DOWNLOAD_ROOT/robotwin-pi0-ten-baseline500-b32-s5000" \
  "pi0_ten_baseline500_b32_s5000"

ROOT="$ROOT" python3 - <<'PY'
import os
from pathlib import Path

root = Path(os.environ["ROOT"])
expected = {
    "pi0_ten_baseline100_b32_s20000": (5000, 10000, 15000, 20000),
    "pi0_ten_baseline500_b32_s20000": (5000, 10000, 15000, 20000),
    "pi0_ten_baseline500_b32_s5000": (1000, 2000, 3000, 4000, 5000),
}
for run_name, steps in expected.items():
    model = root / "RoboTwin/policy/pi0_ee_ten/runs" / run_name / "checkpoints/joint_pi0_ee_ten_lora/model"
    for step in steps:
        checkpoint = model / str(step)
        required = (checkpoint / "params", checkpoint / "assets", checkpoint / "_CHECKPOINT_METADATA")
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"checkpoint {run_name}/{step} is incomplete: {missing}")
        print(f"READY {run_name}/{step}")
PY

echo "All downloaded checkpoints passed SHA256 and structure validation."
