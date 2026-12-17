#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

OUT_ROOT="${OUT_ROOT:-results/checkpoint_diagnostics_msd_d3_d5_20261216/shared}"
PY="${PY:-$REPO_ROOT/.venv/bin/python}"

"$PY" -m scripts.report_msd_sparrow_diagnostics \
  --checkpoint-name "msd_d3" \
  --arm-prefix "D3_" \
  --title "MSD-Qwen2.5VL-3B-Depth3 (step 80000)" \
  --results-root "$OUT_ROOT" \
  --report-dir "markdown/Baocao_MSD_d3_3B_20261216" \
  --tree-depth 5 \
  --tree-desc "3L, depth=5, top_k=10, max_nodes=59, rope=mrope"

"$PY" -m scripts.report_msd_sparrow_diagnostics \
  --checkpoint-name "msd_d5" \
  --arm-prefix "D5_" \
  --title "MSD-Qwen2.5VL-3B-Depth5 (step 48000)" \
  --results-root "$OUT_ROOT" \
  --report-dir "markdown/Baocao_MSD_d5_3B_20261216" \
  --tree-depth 5 \
  --tree-desc "5L, depth=5, top_k=10, max_nodes=59, rope=mrope"
