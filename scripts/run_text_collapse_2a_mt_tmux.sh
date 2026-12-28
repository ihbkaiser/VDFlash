#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

SESSION_NAME="${SESSION_NAME:-text_collapse_2a_mt_20261228}"
RUN_DIR="${RUN_DIR:-results/text_collapse_2a_mt_20261228}"
DATA_DIR="${DATA_DIR:-dataset/text_collapse_20261224}"
REF_SUMMARY="${REF_SUMMARY:-results/text_collapse_threshold_20261224/summary.json}"
LIMIT_3B="${LIMIT_3B:-20}"
LIMIT_7B="${LIMIT_7B:-20}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-12288}"
MAX_PER_TURN_TOKENS="${MAX_PER_TURN_TOKENS:-1536}"
ANCHOR_STRIDE="${ANCHOR_STRIDE:-64}"
BOOTSTRAP_REPS="${BOOTSTRAP_REPS:-10000}"

SINGLE_GPU=""
DRY_RUN="0"
IS_WORKER="0"
SMOKE="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE="1"; shift ;;
    --single-gpu) SINGLE_GPU="$2"; shift 2 ;;
    --dry-run) DRY_RUN="1"; shift ;;
    --worker) IS_WORKER="1"; shift ;;
    --session) SESSION_NAME="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --ref-summary) REF_SUMMARY="$2"; shift 2 ;;
    --limit-3b) LIMIT_3B="$2"; shift 2 ;;
    --limit-7b) LIMIT_7B="$2"; shift 2 ;;
    --max-total-tokens) MAX_TOTAL_TOKENS="$2"; shift 2 ;;
    --max-per-turn-tokens) MAX_PER_TURN_TOKENS="$2"; shift 2 ;;
    --anchor-stride) ANCHOR_STRIDE="$2"; shift 2 ;;
    --bootstrap-reps) BOOTSTRAP_REPS="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ "$SMOKE" == "1" ]]; then
  LIMIT_3B=2
  LIMIT_7B=2
  if [[ "$RUN_DIR" == "results/text_collapse_2a_mt_20261228" ]]; then
    RUN_DIR="results/text_collapse_2a_mt_smoke"
  fi
  if [[ "$SESSION_NAME" == "text_collapse_2a_mt_20261228" ]]; then
    SESSION_NAME="text_collapse_2a_mt_smoke"
  fi
fi

PY="${PY:-$REPO_ROOT/.venv/bin/python}"
export SPEC="$REPO_ROOT/src/train_Dflash_SpecForge"
export PYTHONPATH="$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/torch:$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/deps:$SPEC:$REPO_ROOT/externals/Sparrow:$REPO_ROOT"
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

MANIFEST_PATH="$DATA_DIR/2a_mt_pure_manifest.jsonl"
LOG_DIR="$RUN_DIR/logs"
QUEUE_DIR="$RUN_DIR/queue"

print_dry_run() {
  echo "=== DRY RUN: text_collapse 2a_mt_pure ==="
  echo "SESSION_NAME=$SESSION_NAME"
  echo "RUN_DIR=$RUN_DIR"
  echo "DATA_DIR=$DATA_DIR"
  echo "REF_SUMMARY=$REF_SUMMARY"
  echo "LIMIT_3B=$LIMIT_3B LIMIT_7B=$LIMIT_7B"
  echo "MAX_TOTAL_TOKENS=$MAX_TOTAL_TOKENS MAX_PER_TURN_TOKENS=$MAX_PER_TURN_TOKENS ANCHOR_STRIDE=$ANCHOR_STRIDE"
  if [[ -n "$SINGLE_GPU" ]]; then
    echo "MODE=single-gpu ($SINGLE_GPU)"
  else
    echo "MODE=dual-gpu (gpu0=cuda:0 [7B + steal], gpu1=cuda:1 [3B])"
  fi
  echo ""
  echo "[Manifest check]"
  echo "  test -f '$MANIFEST_PATH' || $PY -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.prepare_data --only-2a-mt --output-dir '$DATA_DIR'"
  echo ""
  echo "[Wave 1: Trajectories]"
  echo "  [gpu1/steal] traj_3b_2a_mt_pure: $PY -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.run_trajectories --target 3b --track 2a_mt_pure --limit $LIMIT_3B --max-total-tokens $MAX_TOTAL_TOKENS --max-per-turn-tokens $MAX_PER_TURN_TOKENS --data-dir '$DATA_DIR' --output-dir '$RUN_DIR' --device ${SINGLE_GPU:-cuda:1}"
  echo "  [gpu0_only ] traj_7b_2a_mt_pure: $PY -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.run_trajectories --target 7b --track 2a_mt_pure --limit $LIMIT_7B --max-total-tokens $MAX_TOTAL_TOKENS --max-per-turn-tokens $MAX_PER_TURN_TOKENS --data-dir '$DATA_DIR' --output-dir '$RUN_DIR' --device ${SINGLE_GPU:-cuda:0}"
  echo ""
  echo "[Wave 2: Core Eval]"
  echo "  [gpu1/steal] eval_dflash_3b_2a_mt_pure: $PY -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.run_eval --model-group dflash_3b --track 2a_mt_pure --mode core --limit $LIMIT_3B --anchor-stride $ANCHOR_STRIDE --data-dir '$DATA_DIR' --output-dir '$RUN_DIR' --device ${SINGLE_GPU:-cuda:1}"
  echo "  [gpu1/steal] eval_msd_3b_2a_mt_pure:    $PY -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.run_eval --model-group msd_3b --track 2a_mt_pure --mode core --limit $LIMIT_3B --anchor-stride $ANCHOR_STRIDE --data-dir '$DATA_DIR' --output-dir '$RUN_DIR' --device ${SINGLE_GPU:-cuda:1}"
  echo "  [gpu0_only ] eval_msd_7b_2a_mt_pure:    $PY -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.run_eval --model-group msd_7b --track 2a_mt_pure --mode core --limit $LIMIT_7B --anchor-stride $ANCHOR_STRIDE --data-dir '$DATA_DIR' --output-dir '$RUN_DIR' --device ${SINGLE_GPU:-cuda:0}"
  echo ""
  echo "[Wave 3: Final Analysis]"
  echo "  $PY -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.analyze --run-dir '$RUN_DIR' --stage final --bootstrap-reps $BOOTSTRAP_REPS --reference-summary '$REF_SUMMARY' --no-legacy-report"
}

if [[ "$DRY_RUN" == "1" ]]; then
  print_dry_run
  exit 0
fi

mkdir -p "$LOG_DIR" "$QUEUE_DIR/pending" "$QUEUE_DIR/running" "$QUEUE_DIR/done" "$QUEUE_DIR/failed" "$QUEUE_DIR/gpu0_only"

if [[ "$IS_WORKER" == "0" ]]; then
  if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "ERROR: tmux session '$SESSION_NAME' already exists. Attach with: tmux attach -t $SESSION_NAME" >&2
    exit 1
  fi
  : > "$LOG_DIR/gpu0.log"
  : > "$LOG_DIR/orchestrator.log"
  : > "$LOG_DIR/summary.log"
  if [[ -z "$SINGLE_GPU" ]]; then
    : > "$LOG_DIR/gpu1.log"
  fi
  rm -f "$RUN_DIR/.campaign_complete"

  EXTRA_ARGS=(
    --session "$SESSION_NAME"
    --run-dir "$RUN_DIR"
    --data-dir "$DATA_DIR"
    --ref-summary "$REF_SUMMARY"
    --limit-3b "$LIMIT_3B"
    --limit-7b "$LIMIT_7B"
    --max-total-tokens "$MAX_TOTAL_TOKENS"
    --max-per-turn-tokens "$MAX_PER_TURN_TOKENS"
    --anchor-stride "$ANCHOR_STRIDE"
    --bootstrap-reps "$BOOTSTRAP_REPS"
  )
  if [[ -n "$SINGLE_GPU" ]]; then
    EXTRA_ARGS+=(--single-gpu "$SINGLE_GPU")
  fi
  printf -v EXTRA_STR '%q ' "${EXTRA_ARGS[@]}"

  tmux new-session -d -s "$SESSION_NAME" -n orchestrator \
    "cd '$REPO_ROOT' && bash scripts/run_text_collapse_2a_mt_tmux.sh --worker $EXTRA_STR 2>&1 | tee -a '$LOG_DIR/orchestrator.log'"
  tmux new-window -t "$SESSION_NAME" -n gpu0 "cd '$REPO_ROOT' && tail -n 50 -f '$LOG_DIR/gpu0.log'"
  if [[ -z "$SINGLE_GPU" ]]; then
    tmux new-window -t "$SESSION_NAME" -n gpu1 "cd '$REPO_ROOT' && tail -n 50 -f '$LOG_DIR/gpu1.log'"
  fi
  tmux new-window -t "$SESSION_NAME" -n monitor "cd '$REPO_ROOT' && '$PY' scripts/monitor_text_collapse.py --run-dir '$RUN_DIR' --interval 15"

  echo "Launched tmux session '$SESSION_NAME'. Attach with: tmux attach -t $SESSION_NAME"
  exit 0
fi

set_wave() {
  printf '%s\n' "$1" > "$LOG_DIR/active_wave.txt"
  echo "[$(date -Is)] === WAVE: $1 ===" | tee -a "$LOG_DIR/summary.log"
}

clear_queue() {
  rm -rf "$QUEUE_DIR/pending" "$QUEUE_DIR/running" "$QUEUE_DIR/done" "$QUEUE_DIR/failed" "$QUEUE_DIR/gpu0_only"
  mkdir -p "$QUEUE_DIR/pending" "$QUEUE_DIR/running" "$QUEUE_DIR/done" "$QUEUE_DIR/failed" "$QUEUE_DIR/gpu0_only"
}

enqueue_job() {
  local jid="$1"
  local spec="$2"
  local gpu0_only="$3"
  printf '%s\n' "$spec" > "$QUEUE_DIR/pending/${jid}"
  if [[ "$gpu0_only" == "1" ]]; then
    touch "$QUEUE_DIR/gpu0_only/${jid}"
  fi
}

# Job spec format: "kind|target_or_group|limit"
run_spec() {
  local spec="$1"
  local device="$2"
  IFS='|' read -r kind tgt limit <<<"$spec"
  if [[ "$kind" == "traj" ]]; then
    "$PY" -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.run_trajectories \
      --target "$tgt" \
      --track 2a_mt_pure \
      --limit "$limit" \
      --max-total-tokens "$MAX_TOTAL_TOKENS" \
      --max-per-turn-tokens "$MAX_PER_TURN_TOKENS" \
      --data-dir "$DATA_DIR" \
      --output-dir "$RUN_DIR" \
      --device "$device"
  else
    "$PY" -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.run_eval \
      --model-group "$tgt" \
      --track 2a_mt_pure \
      --mode core \
      --limit "$limit" \
      --anchor-stride "$ANCHOR_STRIDE" \
      --data-dir "$DATA_DIR" \
      --output-dir "$RUN_DIR" \
      --device "$device"
  fi
}

claim_job() {
  local gpu_tag="$1"
  local ordered_file="$2"
  (
    flock -x 200
    while IFS= read -r jid; do
      [[ -z "$jid" ]] && continue
      if [[ -e "$QUEUE_DIR/pending/${jid}" ]]; then
        if [[ "$gpu_tag" == "gpu1" && -e "$QUEUE_DIR/gpu0_only/${jid}" ]]; then
          continue
        fi
        mv "$QUEUE_DIR/pending/${jid}" "$QUEUE_DIR/running/${jid}.${gpu_tag}"
        printf '%s\n' "$jid"
        return 0
      fi
    done < "$ordered_file"
    return 1
  ) 200>"$QUEUE_DIR/queue.lock"
}

worker_loop() {
  local gpu_tag="$1"
  local device="$2"
  local ordered_file="$3"
  echo "[$(date -Is)] [$gpu_tag] Started on $device"
  while true; do
    local jid=""
    if jid="$(claim_job "$gpu_tag" "$ordered_file")"; then
      local spec
      spec="$(cat "$QUEUE_DIR/running/${jid}.${gpu_tag}")"
      local t0
      t0="$(date +%s)"
      echo "[$(date -Is)] [$gpu_tag] START $jid ($spec)"
      if run_spec "$spec" "$device"; then
        local elapsed=$(( $(date +%s) - t0 ))
        (
          flock -x 200
          mv "$QUEUE_DIR/running/${jid}.${gpu_tag}" "$QUEUE_DIR/done/${jid}"
          echo "[$(date -Is)] [$gpu_tag] DONE $jid elapsed=${elapsed}s" >> "$LOG_DIR/summary.log"
        ) 200>"$QUEUE_DIR/queue.lock"
        echo "[$(date -Is)] [$gpu_tag] DONE $jid elapsed=${elapsed}s"
      else
        local rc=$?
        local elapsed=$(( $(date +%s) - t0 ))
        if [[ "$gpu_tag" == "gpu1" ]]; then
          (
            flock -x 200
            touch "$QUEUE_DIR/gpu0_only/${jid}"
            printf '%s\n' "$spec" > "$QUEUE_DIR/pending/${jid}"
            rm -f "$QUEUE_DIR/running/${jid}.${gpu_tag}"
            echo "[$(date -Is)] [$gpu_tag] REQUEUE $jid -> gpu0_only (rc=$rc elapsed=${elapsed}s)" >> "$LOG_DIR/summary.log"
          ) 200>"$QUEUE_DIR/queue.lock"
        else
          (
            flock -x 200
            mv "$QUEUE_DIR/running/${jid}.${gpu_tag}" "$QUEUE_DIR/failed/${jid}"
            echo "[$(date -Is)] [$gpu_tag] FAIL $jid rc=$rc elapsed=${elapsed}s" >> "$LOG_DIR/summary.log"
          ) 200>"$QUEUE_DIR/queue.lock"
          return "$rc"
        fi
      fi
    else
      if [[ "$gpu_tag" == "gpu0" && -z "$SINGLE_GPU" ]] && compgen -G "$QUEUE_DIR/running/*.gpu1" >/dev/null; then
        sleep 10
        continue
      fi
      echo "[$(date -Is)] [$gpu_tag] Queue drained."
      break
    fi
  done
}

run_wave_queue() {
  local wave_name="$1"
  local order0="$QUEUE_DIR/order_gpu0.txt"
  local order1="$QUEUE_DIR/order_gpu1.txt"
  set_wave "$wave_name"
  ls -1 "$QUEUE_DIR/gpu0_only" 2>/dev/null | sort > "$order0" || true
  for f in "$QUEUE_DIR/pending"/*; do
    [[ -e "$f" ]] || continue
    local jid
    jid="$(basename "$f")"
    if [[ ! -e "$QUEUE_DIR/gpu0_only/${jid}" ]]; then
      echo "$jid" >> "$order0"
    fi
  done

  if [[ -n "$SINGLE_GPU" ]]; then
    worker_loop gpu0 "$SINGLE_GPU" "$order0" >> "$LOG_DIR/gpu0.log" 2>&1
    local rc0=$?
    if [[ "$rc0" -ne 0 ]] || compgen -G "$QUEUE_DIR/failed/*" >/dev/null || compgen -G "$QUEUE_DIR/pending/*" >/dev/null; then
      echo "ERROR: Wave '$wave_name' failed (rc0=$rc0). Check $LOG_DIR/summary.log" | tee -a "$LOG_DIR/summary.log" >&2
      exit 1
    fi
    return 0
  fi

  : > "$order1"
  for f in "$QUEUE_DIR/pending"/*; do
    [[ -e "$f" ]] || continue
    local jid
    jid="$(basename "$f")"
    if [[ ! -e "$QUEUE_DIR/gpu0_only/${jid}" ]]; then
      echo "$jid" >> "$order1"
    fi
  done

  worker_loop gpu0 cuda:0 "$order0" >> "$LOG_DIR/gpu0.log" 2>&1 &
  local p0=$!
  worker_loop gpu1 cuda:1 "$order1" >> "$LOG_DIR/gpu1.log" 2>&1 &
  local p1=$!
  local rc0=0 rc1=0
  wait "$p0" || rc0=$?
  wait "$p1" || rc1=$?
  if [[ "$rc0" -ne 0 || "$rc1" -ne 0 ]] || compgen -G "$QUEUE_DIR/failed/*" >/dev/null || compgen -G "$QUEUE_DIR/pending/*" >/dev/null; then
    echo "ERROR: Wave '$wave_name' failed (rc0=$rc0 rc1=$rc1). Check $LOG_DIR/summary.log" | tee -a "$LOG_DIR/summary.log" >&2
    exit 1
  fi
}

T_START="$(date +%s)"
echo "[$(date -Is)] Starting coherent multi-turn 2a_mt_pure campaign -> $RUN_DIR" | tee -a "$LOG_DIR/summary.log"

if [[ ! -f "$MANIFEST_PATH" ]]; then
  set_wave "Wave0-PrepareManifest"
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.prepare_data \
    --only-2a-mt --output-dir "$DATA_DIR" >> "$LOG_DIR/summary.log" 2>&1
fi

# === WAVE 1: Multi-turn greedy trajectories ===
clear_queue
enqueue_job "w1_traj_3b_2a_mt_pure" "traj|3b|${LIMIT_3B}" "0"
enqueue_job "w1_traj_7b_2a_mt_pure" "traj|7b|${LIMIT_7B}" "1"
run_wave_queue "Wave1-Trajectories"

# === WAVE 2: Core eval (Full, CutOld-KeepPos, CutOld-ResetPos) ===
clear_queue
enqueue_job "w2_eval_msd7b_2a_mt_pure" "eval|msd_7b|${LIMIT_7B}" "1"
enqueue_job "w2_eval_df3b_2a_mt_pure" "eval|dflash_3b|${LIMIT_3B}" "0"
enqueue_job "w2_eval_msd3b_2a_mt_pure" "eval|msd_3b|${LIMIT_3B}" "0"
run_wave_queue "Wave2-CoreEval"

# === WAVE 3: Final Analysis & Fig E (standalone, never overwrites legacy report) ===
set_wave "Wave3-FinalAnalysis"
ANALYZE_ARGS=(
  --run-dir "$RUN_DIR"
  --stage final
  --bootstrap-reps "$BOOTSTRAP_REPS"
  --no-legacy-report
)
if [[ -f "$REF_SUMMARY" ]]; then
  ANALYZE_ARGS+=(--reference-summary "$REF_SUMMARY")
fi
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.analyze \
  "${ANALYZE_ARGS[@]}" >> "$LOG_DIR/summary.log" 2>&1

TOTAL_S=$(( $(date +%s) - T_START ))
touch "$RUN_DIR/.campaign_complete"
set_wave "COMPLETE"
echo "[$(date -Is)] ALL WAVES COMPLETE in ${TOTAL_S}s" | tee -a "$LOG_DIR/summary.log"
