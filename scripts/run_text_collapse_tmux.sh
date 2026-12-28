#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

SESSION_NAME="${SESSION_NAME:-text_collapse_20261224}"
RUN_DIR="${RUN_DIR:-results/text_collapse_threshold_20261224}"
DATA_DIR="${DATA_DIR:-dataset/text_collapse_20261224}"
IS_WORKER="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --worker) IS_WORKER="1"; shift ;;
    --session) SESSION_NAME="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

PY="${PY:-$REPO_ROOT/.venv/bin/python}"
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
  if [[ ! -f "$RUN_DIR/hardware_limits.json" ]]; then
    echo "ERROR: Missing $RUN_DIR/hardware_limits.json (run Rung 0 smoke first)" >&2
    exit 1
  fi
  : > "$LOG_DIR/gpu0.log"
  : > "$LOG_DIR/gpu1.log"
  : > "$LOG_DIR/orchestrator.log"
  : > "$LOG_DIR/summary.log"
  rm -f "$RUN_DIR/.campaign_complete"

  tmux new-session -d -s "$SESSION_NAME" -n orchestrator \
    "cd '$REPO_ROOT' && bash scripts/run_text_collapse_tmux.sh --worker --session '$SESSION_NAME' --run-dir '$RUN_DIR' --data-dir '$DATA_DIR' 2>&1 | tee -a '$LOG_DIR/orchestrator.log'"
  tmux new-window -t "$SESSION_NAME" -n gpu0_3090 "cd '$REPO_ROOT' && tail -n 50 -f '$LOG_DIR/gpu0.log'"
  tmux new-window -t "$SESSION_NAME" -n gpu1_a4000 "cd '$REPO_ROOT' && tail -n 50 -f '$LOG_DIR/gpu1.log'"
  tmux new-window -t "$SESSION_NAME" -n monitor "cd '$REPO_ROOT' && '$PY' scripts/monitor_text_collapse.py --run-dir '$RUN_DIR' --interval 15"

  echo "Launched tmux session '$SESSION_NAME'. Attach with: tmux attach -t $SESSION_NAME"
  exit 0
fi

# === Read hardware ceilings discovered during Rung 0 smoke ===
read -r MSD7B_MAX_L A4000_MAX_L_3B < <("$PY" -c "
import json
d = json.loads(open('$RUN_DIR/hardware_limits.json').read())
print(int(d['msd7b_max_length']), int(d['a4000_max_length_3b']))
")
echo "[$(date -Is)] Hardware ceilings: msd7b_max_length=${MSD7B_MAX_L}, a4000_max_length_3b=${A4000_MAX_L_3B}" | tee -a "$LOG_DIR/summary.log"

filter_lengths() {
  local max_l="$1"
  local raw="$2"
  "$PY" -c "print(','.join(str(x) for x in [int(v) for v in '$raw'.split(',')] if x <= int('$max_l')))"
}

PURE_ALL="200,400,800,1500,3000,6000,13000,25000"
MM_ALL="400,1500,3000,13000,25000"
PURE_7B="$(filter_lengths "$MSD7B_MAX_L" "$PURE_ALL")"
MM_7B="$(filter_lengths "$MSD7B_MAX_L" "$MM_ALL")"

set_wave() {
  printf '%s\n' "$1" > "$LOG_DIR/active_wave.txt"
  echo "[$(date -Is)] === WAVE: $1 ===" | tee -a "$LOG_DIR/summary.log"
}

clear_queue() {
  rm -rf "$QUEUE_DIR/pending" "$QUEUE_DIR/running" "$QUEUE_DIR/done" "$QUEUE_DIR/failed" "$QUEUE_DIR/gpu0_only"
  mkdir -p "$QUEUE_DIR/pending" "$QUEUE_DIR/running" "$QUEUE_DIR/done" "$QUEUE_DIR/failed" "$QUEUE_DIR/gpu0_only"
}

# Job spec format: "kind|target_or_group|track|lengths|limit|mode|kv_probe"
enqueue_job() {
  local jid="$1"
  local spec="$2"
  local gpu0_only="$3"
  printf '%s\n' "$spec" > "$QUEUE_DIR/pending/${jid}"
  if [[ "$gpu0_only" == "1" ]]; then
    touch "$QUEUE_DIR/gpu0_only/${jid}"
  fi
}

run_spec() {
  local spec="$1"
  local device="$2"
  IFS='|' read -r kind tgt track lengths limit mode kv_probe <<<"$spec"
  if [[ "$kind" == "traj" ]]; then
    local args=(--target "$tgt" --track "$track" --limit "$limit" --data-dir "$DATA_DIR" --output-dir "$RUN_DIR" --device "$device")
    if [[ -n "$lengths" && "$lengths" != "-" ]]; then
      args+=(--lengths "$lengths")
    fi
    "$PY" -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.run_trajectories "${args[@]}"
  else
    local args=(--model-group "$tgt" --track "$track" --mode "$mode" --limit "$limit" --data-dir "$DATA_DIR" --output-dir "$RUN_DIR" --device "$device")
    if [[ -n "$lengths" && "$lengths" != "-" ]]; then
      args+=(--lengths "$lengths")
    fi
    if [[ "$kv_probe" == "1" ]]; then
      args+=(--run-kv-ratio-probe)
    fi
    "$PY" -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.run_eval "${args[@]}"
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
      if [[ "$gpu_tag" == "gpu0" ]] && compgen -G "$QUEUE_DIR/running/*.gpu1" >/dev/null; then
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
  # Order gpu0: gpu0_only first (heavy 7B / 25K), then everything else (work-steal)
  ls -1 "$QUEUE_DIR/gpu0_only" 2>/dev/null | sort > "$order0" || true
  for f in "$QUEUE_DIR/pending"/*; do
    [[ -e "$f" ]] || continue
    local jid
    jid="$(basename "$f")"
    if [[ ! -e "$QUEUE_DIR/gpu0_only/${jid}" ]]; then
      echo "$jid" >> "$order0"
    fi
  done
  # Order gpu1: all non-gpu0_only jobs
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

enqueue_traj_and_eval() {
  local prefix="$1"
  local n_df="$2"
  local n_msd="$3"
  local n_2a="$4"

  # 1. Trajectories wave (must finish per (target, track) before eval!)
  # Allow 3B trajectories on A4000 (verified 25K MM peak=10.10G) while 3090 runs 7B!
  clear_queue
  for tr in 1_pure 2b_pure; do
    enqueue_job "${prefix}_traj3b_${tr}" "traj|3b|${tr}|${PURE_ALL}|${n_df}|-|0" "0"
    enqueue_job "${prefix}_traj7b_${tr}" "traj|7b|${tr}|${PURE_7B}|${n_msd}|-|0" "1"
  done
  for tr in 1_mm 2b_mm; do
    enqueue_job "${prefix}_traj3b_${tr}" "traj|3b|${tr}|${MM_ALL}|${n_df}|-|0" "0"
    enqueue_job "${prefix}_traj7b_${tr}" "traj|7b|${tr}|${MM_7B}|${n_msd}|-|0" "1"
  done
  for tr in 2a_pure 2a_mm; do
    enqueue_job "${prefix}_traj3b_${tr}" "traj|3b|${tr}|-|${n_2a}|-|0" "0"
    enqueue_job "${prefix}_traj7b_${tr}" "traj|7b|${tr}|-|${n_2a}|-|0" "1"
  done
  run_wave_queue "${prefix}-Trajectories"

  # 2. Split lengths by A4000 ceiling for maximal dual-GPU parallelism
  local pure_lo pure_hi mm_lo mm_hi
  pure_lo="$(filter_lengths "$A4000_MAX_L_3B" "$PURE_ALL")"
  pure_hi="$("$PY" -c "print(','.join(str(x) for x in [int(v) for v in '$PURE_ALL'.split(',')] if x > int('$A4000_MAX_L_3B')))")"
  mm_lo="$(filter_lengths "$A4000_MAX_L_3B" "$MM_ALL")"
  mm_hi="$("$PY" -c "print(','.join(str(x) for x in [int(v) for v in '$MM_ALL'.split(',')] if x > int('$A4000_MAX_L_3B')))")"

  clear_queue
  for tr in 1_pure 2b_pure; do
    enqueue_job "${prefix}_eval_msd7b_${tr}" "eval|msd_7b|${tr}|${PURE_7B}|${n_msd}|core|0" "1"
    if [[ -n "$pure_hi" ]]; then
      enqueue_job "${prefix}_eval_df3b_hi_${tr}" "eval|dflash_3b|${tr}|${pure_hi}|${n_df}|core|0" "1"
      enqueue_job "${prefix}_eval_msd3b_hi_${tr}" "eval|msd_3b|${tr}|${pure_hi}|${n_msd}|core|0" "1"
    fi
    if [[ -n "$pure_lo" ]]; then
      enqueue_job "${prefix}_eval_df3b_lo_${tr}" "eval|dflash_3b|${tr}|${pure_lo}|${n_df}|core|0" "0"
      enqueue_job "${prefix}_eval_msd3b_lo_${tr}" "eval|msd_3b|${tr}|${pure_lo}|${n_msd}|core|0" "0"
    fi
  done
  for tr in 1_mm 2b_mm; do
    enqueue_job "${prefix}_eval_msd7b_${tr}" "eval|msd_7b|${tr}|${MM_7B}|${n_msd}|core|0" "1"
    if [[ -n "$mm_hi" ]]; then
      enqueue_job "${prefix}_eval_df3b_hi_${tr}" "eval|dflash_3b|${tr}|${mm_hi}|${n_df}|core|0" "1"
      enqueue_job "${prefix}_eval_msd3b_hi_${tr}" "eval|msd_3b|${tr}|${mm_hi}|${n_msd}|core|0" "1"
    fi
    if [[ -n "$mm_lo" ]]; then
      enqueue_job "${prefix}_eval_df3b_lo_${tr}" "eval|dflash_3b|${tr}|${mm_lo}|${n_df}|core|0" "0"
      enqueue_job "${prefix}_eval_msd3b_lo_${tr}" "eval|msd_3b|${tr}|${mm_lo}|${n_msd}|core|0" "0"
    fi
  done
  for tr in 2a_pure 2a_mm; do
    enqueue_job "${prefix}_eval_msd7b_${tr}" "eval|msd_7b|${tr}|-|${n_2a}|core|0" "1"
    enqueue_job "${prefix}_eval_df3b_${tr}" "eval|dflash_3b|${tr}|-|${n_2a}|core|0" "0"
    enqueue_job "${prefix}_eval_msd3b_${tr}" "eval|msd_3b|${tr}|-|${n_2a}|core|0" "0"
  done
  run_wave_queue "${prefix}-CoreEval"
}

T_START="$(date +%s)"
echo "[$(date -Is)] Starting Option 1 Text vs Visual Collapse Campaign -> $RUN_DIR" | tee -a "$LOG_DIR/summary.log"

# === WAVE 1: Rung 1 Pilot (N=10 across all 6 models & 4 tracks) ===
enqueue_traj_and_eval "w1" 10 10 10
set_wave "Wave1-AnalyzeRung1"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.analyze \
  --run-dir "$RUN_DIR" --stage rung1 --bootstrap-reps 2000 >> "$LOG_DIR/summary.log" 2>&1

# === WAVE 2: Rung 2 Full (DFlash N=25, MSD N=15, 2A N=20; resumes seamlessly!) ===
enqueue_traj_and_eval "w2" 25 15 20

# Refresh cprobe triggers on full data
set_wave "Wave2-RefreshTriggers"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.analyze \
  --run-dir "$RUN_DIR" --stage rung1 --bootstrap-reps 2000 >> "$LOG_DIR/summary.log" 2>&1

# === WAVE 3: Conditional Causal Probe (plus mandatory references) ===
clear_queue
"$PY" -c "
import json
from pathlib import Path
trigs = json.loads(Path('$RUN_DIR/cprobe_triggers.json').read_text())
groups = {}
for t in trigs:
    mk, tr, kv = t['model_key'], t['track'], bool(t.get('run_kv_ratio_probe', False))
    if mk.startswith('dflash'):
        g = 'dflash_3b'; lim = 25; ls = '25000'
    elif mk == 'msd_7b':
        g = 'msd_7b'; lim = 15; ls = '$MSD7B_MAX_L'
    else:
        g = 'msd_3b'; lim = 15; ls = '25000'
    if kv and g != 'msd_7b':
        ls = '3000,13000,25000'
    key = (g, tr)
    if key not in groups:
        groups[key] = [lim, ls, kv]
    else:
        groups[key][2] = groups[key][2] or kv
        if groups[key][2] and g != 'msd_7b':
            groups[key][1] = '3000,13000,25000'
q = Path('$QUEUE_DIR')
for (g, tr), (lim, ls, kv) in sorted(groups.items()):
    jid = f'w3_cprobe_{g}_{tr}'
    spec = f'eval|{g}|{tr}|{ls}|{lim}|cprobe|{1 if kv else 0}'
    (q / 'pending' / jid).write_text(spec + '\n')
    if g == 'msd_7b':
        (q / 'gpu0_only' / jid).write_text('')
print(f'Enqueued {len(groups)} cprobe jobs: {list(groups.keys())}')
" | tee -a "$LOG_DIR/summary.log"
run_wave_queue "Wave3-CProbe"

# === WAVE 4: Final Analysis, Holm-Bonferroni, Figures & Vietnamese Report ===
set_wave "Wave4-FinalAnalysis"
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.text_collapse.analyze \
  --run-dir "$RUN_DIR" --stage final --bootstrap-reps 10000 >> "$LOG_DIR/summary.log" 2>&1

TOTAL_S=$(( $(date +%s) - T_START ))
touch "$RUN_DIR/.campaign_complete"
set_wave "COMPLETE"
echo "[$(date -Is)] ALL WAVES COMPLETE in ${TOTAL_S}s" | tee -a "$LOG_DIR/summary.log"
