#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

OUT_ROOT="${OUT_ROOT:-results/sparrow_smatched_3b_eval_20261204}"
REPORT_DIR="${REPORT_DIR:-markdown/Baocao_Sparrow_Smatched_3B_20261204}"
BOOTSTRAP_REPS="${BOOTSTRAP_REPS:-2000}"

export PATH="/home/hust/anaconda3/bin:$PATH"
export SPEC="$REPO_ROOT/src/train_Dflash_SpecForge"
export PYTHONPATH="$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/torch:$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/deps:$SPEC:$REPO_ROOT"
export CUDA_VISIBLE_DEVICES=""
export PYTHONUNBUFFERED=1

PY="${PY:-$REPO_ROOT/.venv/bin/python}"

echo "=== [Analyze 1/3] Aggregate Group 1B VisualCut + Attention ==="
if [[ -d "$OUT_ROOT/visualcut_attention/tasks" ]]; then
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.analyze_dflash_visualcut_attention \
    --run-dir "$OUT_ROOT/visualcut_attention" \
    --require-complete
else
  echo "SKIP: $OUT_ROOT/visualcut_attention/tasks not found"
fi

echo "=== [Analyze 2/3] Merge 200 Replay Pairs & Run Replay Aggregator ==="
REPLAY_A=""
REPLAY_B=""
if [[ -f "$OUT_ROOT/replay_400_3k_13k/run_config.json" && -f "$OUT_ROOT/replay_25k/run_config.json" ]]; then
  REPLAY_A="$OUT_ROOT/replay_400_3k_13k"
  REPLAY_B="$OUT_ROOT/replay_25k"
elif [[ -f "$OUT_ROOT/replay_400_3k/run_config.json" && -f "$OUT_ROOT/replay_13k_25k/run_config.json" ]]; then
  REPLAY_A="$OUT_ROOT/replay_400_3k"
  REPLAY_B="$OUT_ROOT/replay_13k_25k"
fi

if [[ -n "$REPLAY_A" && -n "$REPLAY_B" ]]; then
  "$PY" - "$REPLAY_A" "$REPLAY_B" "$OUT_ROOT/replay_merged_200" <<'PYEOF'
import json
import os
from pathlib import Path
import sys

dir_a, dir_b, merged_dir = (Path(p) for p in sys.argv[1:4])
cfg_a = json.loads((dir_a / "run_config.json").read_text(encoding="utf-8"))
cfg_b = json.loads((dir_b / "run_config.json").read_text(encoding="utf-8"))
if cfg_a["selected_sample_ids"] != cfg_b["selected_sample_ids"]:
    raise ValueError(f"{dir_a} and {dir_b} have different selected_sample_ids")
merged_budgets = sorted(set(int(b) for b in cfg_a["budgets"]) | set(int(b) for b in cfg_b["budgets"]))
if merged_budgets != [400, 3000, 13000, 25000]:
    raise ValueError(f"Expected budgets [400, 3000, 13000, 25000], got {merged_budgets}")
merged_cfg = dict(cfg_a)
merged_cfg["run_id"] = "sparrow_smatched_3b_replay_merged_200_20261204"
merged_cfg["budgets"] = merged_budgets
merged_cfg["expected_pair_count"] = len(cfg_a["selected_sample_ids"]) * len(merged_budgets)
merged_cfg["merged_from"] = [str(dir_a), str(dir_b)]

pairs_out = merged_dir / "pairs"
pairs_out.mkdir(parents=True, exist_ok=True)
(merged_dir / "run_config.json").write_text(
    json.dumps(merged_cfg, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
linked = 0
for src_dir in (dir_a / "pairs", dir_b / "pairs"):
    for item in sorted(src_dir.glob("*.jsonl.gz")):
        dst = pairs_out / item.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(item.resolve(), dst)
        linked += 1
if linked != merged_cfg["expected_pair_count"]:
    raise ValueError(f"Expected {merged_cfg['expected_pair_count']} replay pairs, linked {linked}")
print(f"Merged {linked} replay pair files into {pairs_out}", flush=True)
PYEOF

  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.analyze_dflash_distribution_replay \
    --run-dir "$OUT_ROOT/replay_merged_200" \
    --output-dir "$OUT_ROOT/replay_merged_200/analysis" \
    --bootstrap-reps "$BOOTSTRAP_REPS" \
    --seed 20261204
else
  echo "SKIP: replay split directories not found under $OUT_ROOT"
fi

echo "=== [Analyze 3/3] Generate Sparrow Smatched 3B Scorecard, Tables & 6 Figures ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.analyze_sparrow_e2_3b_report \
  --profile smatched \
  --results-root "$OUT_ROOT" \
  --output-dir "$REPORT_DIR" \
  --bootstrap-reps "$BOOTSTRAP_REPS" \
  --seed 20261204

echo "=== ANALYSIS COMPLETE: $REPORT_DIR ==="
