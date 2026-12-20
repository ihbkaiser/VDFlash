#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

SESSION_NAME="${SESSION_NAME:-final_v22_r5_20261219}"
RUN_DIR="${RUN_DIR:-results/final_v22_r5}"
IS_WORKER="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --worker)
      IS_WORKER="1"
      shift
      ;;
    --session)
      SESSION_NAME="$2"
      shift 2
      ;;
    --run-dir)
      RUN_DIR="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

PY="${PY:-$REPO_ROOT/.venv/bin/python}"
export PATH="/home/hust/anaconda3/bin:$PATH"
export SPEC="$REPO_ROOT/src/train_Dflash_SpecForge"
export PYTHONPATH="$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/torch:$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/deps:$SPEC:$REPO_ROOT/externals/Sparrow:$REPO_ROOT/externals/GLANCE:$REPO_ROOT"
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

LOG_DIR="$RUN_DIR/logs"
mkdir -p "$LOG_DIR"

if [[ "$IS_WORKER" == "0" ]]; then
  if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "ERROR: tmux session '$SESSION_NAME' already exists. Attach with: tmux attach -t $SESSION_NAME" >&2
    exit 1
  fi
  : > "$LOG_DIR/gpu0.log"
  : > "$LOG_DIR/gpu1.log"
  : > "$LOG_DIR/orchestrator.log"
  rm -f "$RUN_DIR/.r5_complete"

  tmux new-session -d -s "$SESSION_NAME" -n orchestrator \
    "cd '$REPO_ROOT' && bash scripts/run_final_v22_r5_tmux.sh --worker --session '$SESSION_NAME' --run-dir '$RUN_DIR' 2>&1 | tee -a '$LOG_DIR/orchestrator.log'"
  tmux new-window -t "$SESSION_NAME" -n gpu0_3090 "cd '$REPO_ROOT' && tail -n 50 -f '$LOG_DIR/gpu0.log'"
  tmux new-window -t "$SESSION_NAME" -n gpu1_a4000 "cd '$REPO_ROOT' && tail -n 50 -f '$LOG_DIR/gpu1.log'"
  tmux new-window -t "$SESSION_NAME" -n monitor "cd '$REPO_ROOT' && '$PY' scripts/monitor_final_v22_r5.py --run-dir '$RUN_DIR' --interval 15"

  echo "Launched tmux session '$SESSION_NAME'. Attach with: tmux attach -t $SESSION_NAME"
  exit 0
fi

# === Worker Execution inside tmux ===
set_wave() {
  printf '%s\n' "$1" > "$LOG_DIR/active_wave.txt"
  echo "[$(date -Is)] === WAVE: $1 ==="
}

check_disk() {
  local free_kb free_gib
  free_kb="$(df -Pk "$REPO_ROOT" | awk 'NR==2 {print $4}')"
  free_gib=$(( free_kb / 1024 / 1024 ))
  if [[ "$free_gib" -lt 10 ]]; then
    echo "ERROR: Less than 10 GiB free disk (${free_gib} GiB)" >&2
    exit 1
  fi
  echo "[$(date -Is)] Disk free check OK: ${free_gib} GiB"
}

if [[ ! -f "$RUN_DIR/audit.json" ]]; then
  echo "ERROR: Missing $RUN_DIR/audit.json (run Q0 build_cohort first)" >&2
  exit 1
fi

check_disk

# --- Wave 0: Q1 (36 ca) ---
if [[ -f "$RUN_DIR/contract_3090.jsonl" && "$(wc -l < "$RUN_DIR/contract_3090.jsonl")" -ge 18 \
   && -f "$RUN_DIR/contract_a4000.jsonl" && "$(wc -l < "$RUN_DIR/contract_a4000.jsonl")" -ge 18 ]]; then
  echo "[$(date -Is)] Wave0-Q1 already complete (18+18 rows); skipping."
else
  set_wave "Wave0-Q1"
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.run_wave0_gpu \
    --stage q1_3090 --output-dir "$RUN_DIR" >>"$LOG_DIR/gpu0.log" 2>&1 &
  PID0=$!
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.run_wave0_gpu \
    --stage q1_a4000 --output-dir "$RUN_DIR" >>"$LOG_DIR/gpu1.log" 2>&1 &
  PID1=$!
  RC0=0; RC1=0
  wait "$PID0" || RC0=$?
  wait "$PID1" || RC1=$?
  if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
    echo "ERROR: Wave0-Q1 failed (RC0=$RC0 RC1=$RC1)" >&2
    exit 1
  fi
fi

# --- Wave 0: Q1-Bridge (18 ca) ---
set_wave "Wave0-Bridge"
rm -f "$RUN_DIR/bridge_13k_ids.json"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.run_wave0_gpu \
  --stage q1_bridge_3090 --output-dir "$RUN_DIR" >>"$LOG_DIR/gpu0.log" 2>&1 &
PID0=$!
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.run_wave0_gpu \
  --stage q1_bridge_a4000 --output-dir "$RUN_DIR" >>"$LOG_DIR/gpu1.log" 2>&1 &
PID1=$!
RC0=0; RC1=0
wait "$PID0" || RC0=$?
wait "$PID1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  echo "ERROR: Wave0-Bridge failed (RC0=$RC0 RC1=$RC1)" >&2
  exit 1
fi

# --- Wave 0: Q2 (20 ca, RTX 3090 exclusive) ---
set_wave "Wave0-Q2-3090-excl"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.run_wave0_gpu \
  --stage q2_3090 --output-dir "$RUN_DIR" >>"$LOG_DIR/gpu0.log" 2>&1

# --- Wave 0 Gate ---
set_wave "Wave0-Gate"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.run_wave0_gpu \
  --stage check_gates --output-dir "$RUN_DIR"

check_disk

# --- Wave 1a + 1b (2-GPU parallel) ---
set_wave "Wave1a+1b-Parallel"
(
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.run_f1_f2_streaming \
    --output-dir "$RUN_DIR" --device cuda:0 --anchor-stride 4
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.run_a2m_msd \
    --output-dir "$RUN_DIR" --device cuda:0 --anchor-stride 4
) >>"$LOG_DIR/gpu0.log" 2>&1 &
PID0=$!

"$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.run_f3_a4000 \
  --output-dir "$RUN_DIR" --device cuda:1 --anchor-stride 4 >>"$LOG_DIR/gpu1.log" 2>&1 &
PID1=$!

RC0=0; RC1=0
wait "$PID0" || RC0=$?
wait "$PID1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  echo "ERROR: Wave1a/1b failed (RC0=$RC0 RC1=$RC1)" >&2
  exit 1
fi

check_disk

# --- Wave 2: F4 (RTX 3090 exclusive) ---
set_wave "Wave2-F4-3090-excl"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.run_f4_systems \
  --output-dir "$RUN_DIR" --device cuda:0 >>"$LOG_DIR/gpu0.log" 2>&1

# --- Decision Gate (CPU) ---
set_wave "DecisionGate-CPU"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.analyze_r5_scorecard \
  --output-dir "$RUN_DIR"

touch "$RUN_DIR/.r5_complete"
set_wave "COMPLETE"
echo "[$(date -Is)] === FINAL v2.2 R5 COMPLETE ==="
