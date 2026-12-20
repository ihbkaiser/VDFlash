#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

SESSION_NAME="${SESSION_NAME:-final_v22_r6_20261220}"
RUN_DIR="${RUN_DIR:-results/final_v22_r6}"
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
  : > "$LOG_DIR/prefetch.log"
  : > "$LOG_DIR/orchestrator.log"
  rm -f "$RUN_DIR/.r6_complete"

  tmux new-session -d -s "$SESSION_NAME" -n orchestrator \
    "cd '$REPO_ROOT' && bash scripts/run_final_v22_r6_tmux.sh --worker --session '$SESSION_NAME' --run-dir '$RUN_DIR' 2>&1 | tee -a '$LOG_DIR/orchestrator.log'"
  tmux new-window -t "$SESSION_NAME" -n gpu0_3090 "cd '$REPO_ROOT' && tail -n 50 -f '$LOG_DIR/gpu0.log'"
  tmux new-window -t "$SESSION_NAME" -n gpu1_a4000 "cd '$REPO_ROOT' && tail -n 50 -f '$LOG_DIR/gpu1.log'"
  tmux new-window -t "$SESSION_NAME" -n monitor "cd '$REPO_ROOT' && '$PY' scripts/monitor_final_v22_r6.py --run-dir '$RUN_DIR' --interval 15"

  echo "Launched tmux session '$SESSION_NAME'. Attach with: tmux attach -t $SESSION_NAME"
  exit 0
fi

set_wave() {
  printf '%s\n' "$1" > "$LOG_DIR/active_wave.txt"
  echo "[$(date -Is)] === WAVE: $1 ==="
}

check_disk() {
  local free_kb free_gib
  free_kb="$(df -Pk "$REPO_ROOT" | awk 'NR==2 {print $4}')"
  free_gib=$(( free_kb / 1024 / 1024 ))
  if [[ "$free_gib" -lt 15 ]]; then
    echo "ERROR: Less than 15 GiB free disk (${free_gib} GiB)" >&2
    exit 1
  fi
  echo "[$(date -Is)] Disk free check OK: ${free_gib} GiB"
}

if [[ ! -f "$RUN_DIR/checkpoint_audit.json" ]]; then
  echo "ERROR: Missing $RUN_DIR/checkpoint_audit.json" >&2
  exit 1
fi
if [[ ! -f "$RUN_DIR/r6_smoke_gate.json" ]]; then
  echo "ERROR: Missing $RUN_DIR/r6_smoke_gate.json (run smoke gate first)" >&2
  exit 1
fi

check_disk

# === Wave R6-1: Pipelined 5 x 20 Video-MME batches ===
PREFETCH_PID=""
for b in 1 2 3 4 5; do
  if [[ -n "$PREFETCH_PID" ]]; then
    wait "$PREFETCH_PID" || { echo "ERROR: Prefetch failed for batch $b" >&2; exit 1; }
    PREFETCH_PID=""
  fi

  set_wave "WaveR6-1-Batch${b}-Prepare"
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_videomme_data \
    prepare-batch --output-dir "$RUN_DIR" --batch-idx "$b" >>"$LOG_DIR/prefetch.log" 2>&1

  # Start background prefetch for batch b+1 while both GPUs process batch b.
  if [[ "$b" -lt 5 ]]; then
    next_b=$((b + 1))
    "$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_videomme_data \
      prepare-batch --output-dir "$RUN_DIR" --batch-idx "$next_b" >>"$LOG_DIR/prefetch.log" 2>&1 &
    PREFETCH_PID=$!
    echo "[$(date -Is)] Started background prefetch for Batch ${next_b} (pid=$PREFETCH_PID)"
  fi

  check_disk
  set_wave "WaveR6-1-Batch${b}-DualGPU"
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_f1_f2_streaming \
    --output-dir "$RUN_DIR" --batch-idx "$b" --stage f1f2 --device cuda:0 --anchor-stride 4 >>"$LOG_DIR/gpu0.log" 2>&1 &
  PID0=$!

  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_f3_a4000 \
    --output-dir "$RUN_DIR" --batch-idx "$b" --device cuda:1 --anchor-stride 4 >>"$LOG_DIR/gpu1.log" 2>&1 &
  PID1=$!

  RC0=0; RC1=0
  wait "$PID0" || RC0=$?
  wait "$PID1" || RC1=$?
  if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
    echo "ERROR: WaveR6-1 Batch ${b} DualGPU failed (RC0=$RC0 RC1=$RC1)" >&2
    exit 1
  fi

  set_wave "WaveR6-1-Batch${b}-Stream1MCQ-3090excl"
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_f1_f2_streaming \
    --output-dir "$RUN_DIR" --batch-idx "$b" --stage stream1_mcq --device cuda:0 >>"$LOG_DIR/gpu0.log" 2>&1

  # Keep Batch 1 MP4s for X7 (MSD-3B/7B) + E6 Stream 2; delete Batches 2-5 immediately.
  if [[ "$b" -ge 2 ]]; then
    rm -rf "$RUN_DIR/tmp_videos/batch_${b}"
    echo "[$(date -Is)] Cleaned tmp_videos/batch_${b}"
  fi
  check_disk
done

# === Wave R6-2: X7 MSD-7B (cuda:0) + MSD-3B (cuda:1) on Batch 1 (M=20, 3K/13K_C) ===
set_wave "WaveR6-2-X7-DualGPU"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_x7_msd_3b_7b \
  --model msd_7b --output-dir "$RUN_DIR" --batch-idx 1 --device cuda:0 --anchor-stride 4 >>"$LOG_DIR/gpu0.log" 2>&1 &
PID0=$!

"$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_x7_msd_3b_7b \
  --model msd_3b --output-dir "$RUN_DIR" --batch-idx 1 --device cuda:1 --anchor-stride 4 >>"$LOG_DIR/gpu1.log" 2>&1 &
PID1=$!

RC0=0; RC1=0
wait "$PID0" || RC0=$?
wait "$PID1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  echo "ERROR: WaveR6-2 X7 failed (RC0=$RC0 RC1=$RC1)" >&2
  exit 1
fi
check_disk

# === Wave R6-3: E6 Stream 2 Long-Decode (RTX 3090 EXCLUSIVE, Batch 1 M=20) ===
set_wave "WaveR6-3-E6-Stream2-3090excl"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_e6_systems \
  --output-dir "$RUN_DIR" --batch-idx 1 --device cuda:0 >>"$LOG_DIR/gpu0.log" 2>&1

rm -rf "$RUN_DIR/tmp_videos/batch_1"
echo "[$(date -Is)] Cleaned tmp_videos/batch_1"
check_disk

# === Wave R6-4: CPU Final Scorecard + Holm 0.05 ===
set_wave "WaveR6-4-Scorecard-Holm005"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.final_v22.analyze_r6_scorecard \
  --output-dir "$RUN_DIR"

touch "$RUN_DIR/.r6_complete"
set_wave "COMPLETE"
echo "[$(date -Is)] === FINAL v2.2 R6 COMPLETE ==="
