#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

OUT_ROOT="${OUT_ROOT:-results/checkpoint_diagnostics_20261208/shared}"
PY="${PY:-$REPO_ROOT/.venv/bin/python}"

"$PY" -m scripts.report_msd_sparrow_diagnostics \
  --checkpoint-name "msd_d1" \
  --arm-prefix "MSD_" \
  --title "MSD-Qwen2.5VL-3B-Instruct-d1" \
  --results-root "$OUT_ROOT" \
  --report-dir "markdown/Baocao_MSD_d1_3B_20261208" \
  --tree-depth 5 \
  --tree-desc "depth=5, top_k=10, max_nodes=59, rope=1d"

"$PY" -m scripts.report_msd_sparrow_diagnostics \
  --checkpoint-name "sparrow_3b" \
  --arm-prefix "Sparrow_" \
  --title "Sparrow-Qwen2.5-VL-3B-Instruct" \
  --results-root "$OUT_ROOT" \
  --report-dir "markdown/Baocao_Sparrow_Paper_3B_20261208" \
  --tree-depth 3 \
  --tree-desc "depth=3, top_k=8, max_nodes=30, IVSB layer 18"
