#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VARIANT="${VARIANT:-B}"
[[ "$VARIANT" =~ ^(A|B|C|D|E|C_LR2|C_LR2_ROUTER2|C_LR4|C_LR4_ROUTER2|D_LR1|E_LR1|F8|F32)$ ]] || {
  echo 'VARIANT must be A/B/C/D/E/C_LR2/C_LR2_ROUTER2/C_LR4/C_LR4_ROUTER2/D_LR1/E_LR1/F8/F32'; exit 2;
}
STAGE="${STAGE:-train}"
case "$STAGE" in prepare|train) ;; *) echo 'Use the DLS evaluator documented in README for evaluation'; exit 2;; esac
exec bash "$HERE/run.sh" "$STAGE" \
  --config "${CONFIG:-$HERE/experiments/generated/$VARIANT.json}" \
  --run-name "${RUN_NAME:-router_ablation_${VARIANT}_ten100_b32_s5000}" \
  --gpu "${GPU_IDS:-0}" --fsdp-devices "${FSDP_DEVICES:-1}" --reuse-bank "$@"
