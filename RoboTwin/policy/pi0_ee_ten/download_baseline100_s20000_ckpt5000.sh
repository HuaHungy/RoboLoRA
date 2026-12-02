#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
REPO="huahongyu/robotwin-pi0-ten-baseline100-b32-s20000"
DESTINATION="$ROOT/modelscope_downloads/${REPO#*/}"
ARCHIVE="robotwin_pi0_ten_baseline100_b32_s20000_ckpt5000_v1_20261126.tar.zst"

mkdir -p "$DESTINATION"
downloaded=0
for attempt in $(seq 1 20); do
  if ms-hub download "$REPO" "$ARCHIVE" "$ARCHIVE.sha256" \
    --repo-type model \
    --local-dir "$DESTINATION"; then
    downloaded=1
    break
  fi
  echo "ModelScope download attempt $attempt failed; retrying in 15 seconds" >&2
  sleep 15
done
if (( downloaded == 0 )); then
  echo "ModelScope download failed after 20 attempts" >&2
  exit 1
fi

(
  cd "$DESTINATION"
  sha256sum -c "$ARCHIVE.sha256"
)

CHECKPOINT="$ROOT/RoboTwin/policy/pi0_ee_ten/runs/pi0_ten_baseline100_b32_s20000/checkpoints/joint_pi0_ee_ten_lora/model/5000"
mkdir -p "$(dirname "$CHECKPOINT")"
tar --zstd -xf "$DESTINATION/$ARCHIVE" -C "$(dirname "$CHECKPOINT")"
test -d "$CHECKPOINT/params"
test -d "$CHECKPOINT/assets"
test -f "$CHECKPOINT/_CHECKPOINT_METADATA"
echo "verified and extracted baseline100 s20000 checkpoint 5000: $CHECKPOINT"
