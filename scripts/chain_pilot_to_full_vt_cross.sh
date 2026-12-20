#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
PILOT_DIR="${PILOT_DIR:-$REPO_ROOT/results/visual_text_cross_replay_pilot}"
FULL_DIR="${FULL_DIR:-$REPO_ROOT/results/visual_text_cross_replay_full}"
PILOT_SESSION="${PILOT_SESSION:-vt_cross_20261218}"
FULL_SESSION="${FULL_SESSION:-vt_cross_full_20261218}"
POLL_INTERVAL="${POLL_INTERVAL:-30}"

MODEL_DIRS=(
  "DFlash-Bal"
  "DFlash-Smatched"
  "DFlash-E2"
  "DFlash-V10"
  "DSpark-Bal"
  "MSD-d1"
  "MSD-d3"
  "MSD-d5"
  "Sparrow-3B"
  "ViSpec-3B"
  "free_running"
)

cd "$REPO_ROOT"
SUMMARY_LOG="$PILOT_DIR/logs/summary.log"
ORCH_LOG="$PILOT_DIR/logs/orchestrator.log"

echo "[$(date -Is)] Waiting for Pilot completion in $PILOT_DIR..."
while true; do
  if [[ -f "$SUMMARY_LOG" ]] && grep -q "ALL STAGES COMPLETE" "$SUMMARY_LOG" && [[ -f "$PILOT_DIR/analysis/analysis_summary.json" ]]; then
    break
  fi
  if [[ -f "$ORCH_LOG" ]] && grep -q "ERROR: Campaign incomplete" "$ORCH_LOG"; then
    echo "[$(date -Is)] ABORT: Pilot failed. Inspect $ORCH_LOG and $SUMMARY_LOG." >&2
    exit 1
  fi
  if compgen -G "$PILOT_DIR/queue/failed/*" >/dev/null; then
    echo "[$(date -Is)] ABORT: Pilot has failed queue jobs in $PILOT_DIR/queue/failed." >&2
    exit 1
  fi
  sleep "$POLL_INTERVAL"
done

echo "[$(date -Is)] Pilot complete. Pre-seeding verified Pilot outputs into $FULL_DIR..."
mkdir -p "$FULL_DIR"
for sub in "${MODEL_DIRS[@]}"; do
  if [[ -d "$PILOT_DIR/$sub" ]]; then
    mkdir -p "$FULL_DIR/$sub"
    cp -a -u "$PILOT_DIR/$sub/." "$FULL_DIR/$sub/"
  fi
done

# Free pilot tmux viewers if session still lingering after ALL STAGES COMPLETE
if tmux has-session -t "$PILOT_SESSION" 2>/dev/null; then
  tmux kill-session -t "$PILOT_SESSION" || true
fi

echo "[$(date -Is)] Launching Full VDC50 tmux session '$FULL_SESSION'..."
SESSION_NAME="$FULL_SESSION" bash "$REPO_ROOT/scripts/run_multimodel_vt_cross_tmux.sh" --mode full
