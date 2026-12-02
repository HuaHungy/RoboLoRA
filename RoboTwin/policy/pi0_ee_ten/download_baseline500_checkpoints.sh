#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DOWNLOAD_ROOT="$ROOT/modelscope_downloads"
REPO_20K="huahongyu/robotwin-pi0-ten-baseline500-b32-s20000"
REPO_5K="huahongyu/robotwin-pi0-ten-baseline500-b32-s5000"
DIR_20K="$DOWNLOAD_ROOT/${REPO_20K#*/}"
DIR_5K="$DOWNLOAD_ROOT/${REPO_5K#*/}"

mkdir -p "$DIR_20K" "$DIR_5K"

download_repo() {
  local repo="$1"
  local destination="$2"
  local attempt
  for attempt in $(seq 1 20); do
    if ms-hub download "$repo" \
      --repo-type model \
      --local-dir "$destination" \
      --max-workers 2; then
      return 0
    fi
    echo "ModelScope download attempt $attempt failed for $repo; retrying in 15 seconds" >&2
    sleep 15
  done
  return 1
}

download_repo "$REPO_20K" "$DIR_20K" &
pid_20k=$!
download_repo "$REPO_5K" "$DIR_5K" &
pid_5k=$!

status=0
wait "$pid_20k" || status=$?
wait "$pid_5k" || status=$?
if (( status != 0 )); then
  echo "A ModelScope download failed; rerun this script to resume it." >&2
  exit "$status"
fi

verify_and_extract() {
  local directory="$1"
  local run_name="$2"
  local model_directory="$ROOT/RoboTwin/policy/pi0_ee_ten/runs/$run_name/checkpoints/joint_pi0_ee_ten_lora/model"
  (
    cd "$directory"
    for checksum_file in ./*.tar.zst.sha256; do
      sha256sum -c "$checksum_file"
    done
  )
  mkdir -p "$model_directory"
  for archive in "$directory"/*.tar.zst; do
    echo "Extracting $(basename "$archive") into $model_directory"
    tar --zstd -xf "$archive" -C "$model_directory"
  done
}

verify_and_extract "$DIR_20K" "pi0_ten_baseline500_b32_s20000"
verify_and_extract "$DIR_5K" "pi0_ten_baseline500_b32_s5000"

ROOT="$ROOT" python3 - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["ROOT"])
config_path = root / "RoboTwin/policy/pi0_ee_ten/baseline500_config.json"
base_config = json.loads(config_path.read_text())
for key in ("dataset_root", "pretrained_params"):
    base_config[key] = str((config_path.parent / base_config[key]).resolve())
base_config.setdefault("micro_batch_size", base_config["batch_size"])
base_config.setdefault("gradient_accumulation_steps", 1)
expected = {
    "pi0_ten_baseline500_b32_s20000": (5000, 10000, 15000, 20000),
    "pi0_ten_baseline500_b32_s5000": (1000, 2000, 3000, 4000, 5000),
}
for run_name, steps in expected.items():
    run_dir = root / "RoboTwin/policy/pi0_ee_ten/runs" / run_name
    run_config = run_dir / "run_config.json"
    if not run_config.is_file():
        settings = dict(base_config)
        if run_name.endswith("s20000"):
            settings.update(num_train_steps=20000, save_interval=5000, keep_period=5000)
        run_config.parent.mkdir(parents=True, exist_ok=True)
        run_config.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n")
    model = run_dir / "checkpoints/joint_pi0_ee_ten_lora/model"
    for step in steps:
        checkpoint = model / str(step)
        required = [checkpoint / "params", checkpoint / "assets", checkpoint / "_CHECKPOINT_METADATA"]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"checkpoint {run_name}/{step} is incomplete: {missing}")
        print(f"verified {run_name}/{step}")
PY

echo "All nine baseline500 checkpoints downloaded, checksum-verified, and extracted."
