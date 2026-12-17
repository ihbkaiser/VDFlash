#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

RUN_TAG="${RUN_TAG:-checkpoint_diagnostics_msd_rung1_20261217}"
RUN_DIR="${RUN_DIR:-results/$RUN_TAG}"
OUT_ROOT="${OUT_ROOT:-$RUN_DIR/shared}"
LOG_DIR="${LOG_DIR:-$RUN_DIR/logs}"
QUEUE_DIR="${QUEUE_DIR:-$RUN_DIR/queue}"

LIMIT="${LIMIT:-}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
WARMUP_SAMPLES="${WARMUP_SAMPLES:-1}"
SKIP_GPU_BUSY_CHECK="${SKIP_GPU_BUSY_CHECK:-0}"

export PATH="/home/hust/anaconda3/bin:$PATH"
export SPEC="$REPO_ROOT/src/train_Dflash_SpecForge"
export PYTHONPATH="$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/torch:$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/deps:$SPEC:$REPO_ROOT/externals/Sparrow:$REPO_ROOT"
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"
export PYTHONUNBUFFERED=1

PY="${PY:-$REPO_ROOT/.venv/bin/python}"
TARGET_CONFIG="${TARGET_CONFIG:-configs/sparrow_e2_3b_eval/target_local_3b.json}"
VDC_MANIFEST="${VDC_MANIFEST:-dataset/VideoDetailCaption/test.jsonl}"
CALIBRATION="${CALIBRATION:-results/adaptive_retention_collection_20261120/calibration/calibration.jsonl}"

D1_DIR="${D1_DIR:-checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1}"
D3_DIR="${D3_DIR:-checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d3}"
D5_DIR="${D5_DIR:-checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d5}"

for f in "$PY" "$TARGET_CONFIG" "$VDC_MANIFEST" "$CALIBRATION" \
  "$D1_DIR/config.json" "$D1_DIR/pytorch_model.bin" \
  "$D3_DIR/config.json" "$D3_DIR/pytorch_model.bin" \
  "$D5_DIR/config.json" "$D5_DIR/pytorch_model.bin"; do
  [[ -e "$f" ]] || { echo "ERROR: missing required file: $f" >&2; exit 1; }
done

if [[ "$SKIP_GPU_BUSY_CHECK" != "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  for gpu_idx in 0 1; do
    used_mb="$(nvidia-smi --id="$gpu_idx" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
    if [[ -n "$used_mb" && "$used_mb" -gt 1024 ]]; then
      echo "ERROR: GPU $gpu_idx currently uses ${used_mb} MiB. Wait or set SKIP_GPU_BUSY_CHECK=1." >&2
      exit 1
    fi
  done
fi

mkdir -p "$OUT_ROOT" "$LOG_DIR" "$QUEUE_DIR/pending" "$QUEUE_DIR/running" "$QUEUE_DIR/done" "$QUEUE_DIR/failed" "$QUEUE_DIR/gpu0_only"

FINE_ARMS=(
  "D1_Ret01:msd_d1:0.01:temporal_spatial"
  "D1_Ret02:msd_d1:0.02:temporal_spatial"
  "D1_Ret05:msd_d1:0.05:temporal_spatial"
  "D1_Ret15:msd_d1:0.15:temporal_spatial"
  "D1_Ret20:msd_d1:0.20:temporal_spatial"
  "D3_Ret01:msd_d3:0.01:temporal_spatial"
  "D3_Ret02:msd_d3:0.02:temporal_spatial"
  "D3_Ret05:msd_d3:0.05:temporal_spatial"
  "D3_Ret15:msd_d3:0.15:temporal_spatial"
  "D3_Ret20:msd_d3:0.20:temporal_spatial"
  "D5_Ret01:msd_d5:0.01:temporal_spatial"
  "D5_Ret02:msd_d5:0.02:temporal_spatial"
  "D5_Ret05:msd_d5:0.05:temporal_spatial"
  "D5_Ret15:msd_d5:0.15:temporal_spatial"
  "D5_Ret20:msd_d5:0.20:temporal_spatial"
)

GPU0_ORDER=("vdc50_25000_sdpa" "vdc50_13000_sdpa" "vdc50_3000_sdpa" "vdc50_400_sdpa")
GPU1_ORDER=("vdc50_13000_sdpa" "vdc50_3000_sdpa" "vdc50_400_sdpa")

touch "$QUEUE_DIR/gpu0_only/vdc50_25000_sdpa"

shopt -s nullglob
for f in "$QUEUE_DIR/running"/*; do
  base="$(basename "$f")"
  jid="${base%.*}"
  mv "$f" "$QUEUE_DIR/pending/$jid"
done
shopt -u nullglob

for j in "${GPU0_ORDER[@]}"; do
  if [[ ! -e "$QUEUE_DIR/done/$j" && ! -e "$QUEUE_DIR/pending/$j" ]]; then
    touch "$QUEUE_DIR/pending/$j"
  fi
done
rm -rf "$QUEUE_DIR/failed" && mkdir -p "$QUEUE_DIR/failed"

run_job() {
  local jid="$1"
  local device="$2"
  local b
  b="${jid#vdc50_}"
  b="${b%_sdpa}"
  local extra_args=()
  if [[ -n "$LIMIT" ]]; then
    extra_args+=(--limit "$LIMIT")
  fi
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
    --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
    --budget "$b" "${extra_args[@]}" --target-config "$TARGET_CONFIG" \
    --model-variant "msd_d1:$D1_DIR/config.json:$D1_DIR" \
    --model-variant "msd_d3:$D3_DIR/config.json:$D3_DIR" \
    --model-variant "msd_d5:$D5_DIR/config.json:$D5_DIR" \
    --arms "${FINE_ARMS[@]}" \
    --device "$device" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
    --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/$jid"
}

claim_job() {
  local gpu_tag="$1"
  (
    flock -x 200
    local candidate
    if [[ "$gpu_tag" == "gpu0" ]]; then
      for candidate in "${GPU0_ORDER[@]}"; do
        if [[ -e "$QUEUE_DIR/pending/$candidate" ]]; then
          mv "$QUEUE_DIR/pending/$candidate" "$QUEUE_DIR/running/${candidate}.${gpu_tag}"
          printf '%s\n' "$candidate"
          return 0
        fi
      done
    else
      for candidate in "${GPU1_ORDER[@]}"; do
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
  echo "[$(date -Is)] [$gpu_tag] Worker started on $device"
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
          echo "[$(date -Is)] [$gpu_tag] WARN: $jid failed on $device (rc=$rc), requeued for gpu0"
        else
          (
            flock -x 200
            mv "$QUEUE_DIR/running/${jid}.${gpu_tag}" "$QUEUE_DIR/failed/${jid}"
            echo "[$(date -Is)] [$gpu_tag] FAIL $jid rc=$rc elapsed=${elapsed}s" >>"$LOG_DIR/summary.log"
          ) 200>"$QUEUE_DIR/queue.lock"
          echo "[$(date -Is)] [$gpu_tag] ERROR: $jid failed on $device (rc=$rc)" >&2
          return "$rc"
        fi
      fi
    else
      if [[ "$gpu_tag" == "gpu0" ]] && compgen -G "$QUEUE_DIR/running/*.gpu1" >/dev/null; then
        sleep 15
        continue
      fi
      echo "[$(date -Is)] [$gpu_tag] No more eligible jobs; exiting."
      break
    fi
  done
}

T_ALL_START="$(date +%s)"
echo "[$(date -Is)] Launching Rung 1 fine retention (15 arms x 4 budgets) into $OUT_ROOT" | tee "$LOG_DIR/summary.log"

worker_loop gpu0 cuda:0 >"$LOG_DIR/gpu0.log" 2>&1 &
PID0=$!
worker_loop gpu1 cuda:1 >"$LOG_DIR/gpu1.log" 2>&1 &
PID1=$!

RC0=0
RC1=0
wait "$PID0" || RC0=$?
wait "$PID1" || RC1=$?

if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]] || compgen -G "$QUEUE_DIR/failed/*" >/dev/null || compgen -G "$QUEUE_DIR/pending/*" >/dev/null; then
  echo "ERROR: Rung 1 queue incomplete (RC0=$RC0 RC1=$RC1). Check $LOG_DIR/summary.log" >&2
  exit 1
fi

TOTAL_S=$(( $(date +%s) - T_ALL_START ))
echo "[$(date -Is)] RUNG 1 ALL DONE in ${TOTAL_S}s" | tee -a "$LOG_DIR/summary.log"
