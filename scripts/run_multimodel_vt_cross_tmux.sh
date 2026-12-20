#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

MODE="pilot"
IS_WORKER="0"
SESSION_NAME="${SESSION_NAME:-vt_cross_20261218}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --worker)
      IS_WORKER="1"
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$MODE" == "pilot" ]]; then
  CONFIG_PATH="${CONFIG_PATH:-configs/visual_text_cross_replay/pilot_3k_25k.json}"
  RUN_DIR="${RUN_DIR:-results/visual_text_cross_replay_pilot}"
  BOOT_REPS=2000
elif [[ "$MODE" == "full" ]]; then
  CONFIG_PATH="${CONFIG_PATH:-configs/visual_text_cross_replay/full_vdc50_3k_25k.json}"
  RUN_DIR="${RUN_DIR:-results/visual_text_cross_replay_full}"
  BOOT_REPS=5000
else
  echo "Invalid --mode '$MODE' (expected pilot or full)" >&2
  exit 1
fi

PY="${PY:-$REPO_ROOT/.venv/bin/python}"
export PATH="/home/hust/anaconda3/bin:$PATH"
export SPEC="$REPO_ROOT/src/train_Dflash_SpecForge"
export PYTHONPATH="$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/torch:$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/deps:$SPEC:$REPO_ROOT/externals/Sparrow:$REPO_ROOT"
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

LOG_DIR="$RUN_DIR/logs"
QUEUE_DIR="$RUN_DIR/queue"
mkdir -p "$LOG_DIR" "$QUEUE_DIR/pending" "$QUEUE_DIR/running" "$QUEUE_DIR/done" "$QUEUE_DIR/failed" "$QUEUE_DIR/gpu0_only"

if [[ "$IS_WORKER" == "0" ]]; then
  if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "ERROR: tmux session '$SESSION_NAME' already exists. Attach with: tmux attach -t $SESSION_NAME" >&2
    exit 1
  fi
  : > "$LOG_DIR/gpu0.log"
  : > "$LOG_DIR/gpu1.log"
  : > "$LOG_DIR/orchestrator.log"

  tmux new-session -d -s "$SESSION_NAME" -n orchestrator \
    "cd '$REPO_ROOT' && CONFIG_PATH='$CONFIG_PATH' RUN_DIR='$RUN_DIR' bash scripts/run_multimodel_vt_cross_tmux.sh --mode '$MODE' --worker 2>&1 | tee -a '$LOG_DIR/orchestrator.log'"
  tmux new-window -t "$SESSION_NAME" -n gpu0_3090 "cd '$REPO_ROOT' && tail -n 50 -f '$LOG_DIR/gpu0.log'"
  tmux new-window -t "$SESSION_NAME" -n gpu1_a4000 "cd '$REPO_ROOT' && tail -n 50 -f '$LOG_DIR/gpu1.log'"
  tmux new-window -t "$SESSION_NAME" -n monitor "cd '$REPO_ROOT' && '$PY' scripts/monitor_vt_cross.py --run-dir '$RUN_DIR' --interval 10"

  echo "Launched tmux session '$SESSION_NAME' (mode=$MODE). Attach with: tmux attach -t $SESSION_NAME"
  exit 0
fi

# === Worker Execution inside tmux ===
FREE_KB="$(df -Pk "$REPO_ROOT" | awk 'NR==2 {print $4}')"
FREE_GIB=$(( FREE_KB / 1024 / 1024 ))
if [[ "$FREE_GIB" -lt 6 ]]; then
  echo "ERROR: Less than 6 GiB free disk (${FREE_GIB} GiB)" >&2
  exit 1
fi

GPU0_ORDER=(
  "s1:group_a_dflash_dspark:25000"
  "s1:group_b_msd_sparrow:25000"
  "s1:group_c_vispec:25000"
  "s2:free_running:25000"
  "s1:group_a_dflash_dspark:3000"
  "s1:group_b_msd_sparrow:3000"
  "s1:group_c_vispec:3000"
  "s2:free_running:3000"
)
GPU1_ORDER=(
  "s1:group_a_dflash_dspark:3000"
  "s1:group_b_msd_sparrow:3000"
  "s1:group_c_vispec:3000"
  "s2:free_running:3000"
)

for j in "${GPU0_ORDER[@]}"; do
  safe_j="${j//:/__}"
  if [[ "$j" == *":25000" ]]; then
    touch "$QUEUE_DIR/gpu0_only/$safe_j"
  fi
  if [[ ! -e "$QUEUE_DIR/done/$safe_j" && ! -e "$QUEUE_DIR/pending/$safe_j" ]]; then
    touch "$QUEUE_DIR/pending/$safe_j"
  fi
done
shopt -s nullglob
for f in "$QUEUE_DIR/running"/*; do
  base="$(basename "$f")"
  jid="${base%.*}"
  mv "$f" "$QUEUE_DIR/pending/$jid"
done
shopt -u nullglob
rm -rf "$QUEUE_DIR/failed" && mkdir -p "$QUEUE_DIR/failed"

run_job() {
  local safe_j="$1"
  local device="$2"
  local raw="${safe_j//__/:}"
  IFS=':' read -r stage target_arg budget <<<"$raw"
  if [[ "$stage" == "s1" ]]; then
    "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay \
      --config "$CONFIG_PATH" --group "$target_arg" --budget "$budget" --device "$device"
  else
    "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_multimodel_vt_free_running \
      --config "$CONFIG_PATH" --budget "$budget" --device "$device"
  fi
}

claim_job() {
  local gpu_tag="$1"
  (
    flock -x 200
    local candidate
    if [[ "$gpu_tag" == "gpu0" ]]; then
      for raw in "${GPU0_ORDER[@]}"; do
        candidate="${raw//:/__}"
        if [[ -e "$QUEUE_DIR/pending/$candidate" ]]; then
          mv "$QUEUE_DIR/pending/$candidate" "$QUEUE_DIR/running/${candidate}.${gpu_tag}"
          printf '%s\n' "$candidate"
          return 0
        fi
      done
    else
      for raw in "${GPU1_ORDER[@]}"; do
        candidate="${raw//:/__}"
        if [[ -e "$QUEUE_DIR/pending/$candidate" && ! -e "$QUEUE_DIR/gpu0_only/$candidate" ]]; then
          mv "$QUEUE_DIR/pending/$candidate" "$QUEUE_DIR/running/${candidate}.${gpu_tag}"
          printf '%s\n' "$candidate"
          return 0
        fi
      done
    fi
    return 1
  ) 200>"$QUEUE_DIR/queue.lock"
}

worker_loop() {
  local gpu_tag="$1"
  local device="$2"
  echo "[$(date -Is)] [$gpu_tag] Started on $device"
  while true; do
    local jid=""
    if jid="$(claim_job "$gpu_tag")"; then
      local t0
      t0="$(date +%s)"
      echo "[$(date -Is)] [$gpu_tag] START $jid on $device"
      if run_job "$jid" "$device"; then
        local elapsed=$(( $(date +%s) - t0 ))
        (
          flock -x 200
          mv "$QUEUE_DIR/running/${jid}.${gpu_tag}" "$QUEUE_DIR/done/${jid}"
          echo "[$(date -Is)] [$gpu_tag] DONE $jid elapsed=${elapsed}s" >>"$LOG_DIR/summary.log"
        ) 200>"$QUEUE_DIR/queue.lock"
        echo "[$(date -Is)] [$gpu_tag] DONE $jid elapsed=${elapsed}s"
      else
        local rc=$?
        local elapsed=$(( $(date +%s) - t0 ))
        if [[ "$gpu_tag" == "gpu1" ]]; then
          (
            flock -x 200
            touch "$QUEUE_DIR/gpu0_only/$jid"
            mv "$QUEUE_DIR/running/${jid}.${gpu_tag}" "$QUEUE_DIR/pending/${jid}"
            echo "[$(date -Is)] [$gpu_tag] REQUEUE $jid -> gpu0_only (rc=$rc elapsed=${elapsed}s)" >>"$LOG_DIR/summary.log"
          ) 200>"$QUEUE_DIR/queue.lock"
        else
          (
            flock -x 200
            mv "$QUEUE_DIR/running/${jid}.${gpu_tag}" "$QUEUE_DIR/failed/${jid}"
            echo "[$(date -Is)] [$gpu_tag] FAIL $jid rc=$rc elapsed=${elapsed}s" >>"$LOG_DIR/summary.log"
          ) 200>"$QUEUE_DIR/queue.lock"
          return "$rc"
        fi
      fi
    else
      if [[ "$gpu_tag" == "gpu0" ]] && compgen -G "$QUEUE_DIR/running/*.gpu1" >/dev/null; then
        sleep 10
        continue
      fi
      echo "[$(date -Is)] [$gpu_tag] Finished all eligible jobs."
      break
    fi
  done
}

T_START="$(date +%s)"
echo "[$(date -Is)] Starting VT Cross Campaign (mode=$MODE) -> $RUN_DIR" | tee "$LOG_DIR/summary.log"

worker_loop gpu0 cuda:0 >"$LOG_DIR/gpu0.log" 2>&1 &
PID0=$!
worker_loop gpu1 cuda:1 >"$LOG_DIR/gpu1.log" 2>&1 &
PID1=$!

RC0=0
RC1=0
wait "$PID0" || RC0=$?
wait "$PID1" || RC1=$?

if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]] || compgen -G "$QUEUE_DIR/failed/*" >/dev/null || compgen -G "$QUEUE_DIR/pending/*" >/dev/null; then
  echo "ERROR: Campaign incomplete (RC0=$RC0 RC1=$RC1). Check $LOG_DIR/summary.log" >&2
  exit 1
fi

echo "[$(date -Is)] Running Stage 3 Analysis (bootstrap_reps=$BOOT_REPS)..." | tee -a "$LOG_DIR/summary.log"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.mine_existing_visual_text_evidence \
  --output-dir "$RUN_DIR/pre_existing_evidence" --bootstrap-reps "$BOOT_REPS"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.analyze_multimodel_visual_text_cross \
  --run-dir "$RUN_DIR" --bootstrap-reps "$BOOT_REPS" --require-complete
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.plot_multimodel_visual_text_cross \
  --run-dir "$RUN_DIR"

TOTAL_S=$(( $(date +%s) - T_START ))
echo "[$(date -Is)] ALL STAGES COMPLETE in ${TOTAL_S}s" | tee -a "$LOG_DIR/summary.log"
