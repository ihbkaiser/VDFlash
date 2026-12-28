#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

RUN_TAG="${RUN_TAG:-checkpoint_diagnostics_msd_video_20261226}"
RUN_DIR="${RUN_DIR:-results/$RUN_TAG}"
OUT_ROOT="${OUT_ROOT:-$RUN_DIR/shared}"
LOG_DIR="${LOG_DIR:-$RUN_DIR/logs}"
QUEUE_DIR="${QUEUE_DIR:-$RUN_DIR/queue}"

MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
MVBENCH_MAX_NEW_TOKENS="${MVBENCH_MAX_NEW_TOKENS:-64}"
WARMUP_SAMPLES="${WARMUP_SAMPLES:-1}"
SKIP_GPU_BUSY_CHECK="${SKIP_GPU_BUSY_CHECK:-0}"
RUN_REPORTS="${RUN_REPORTS:-1}"

REPORT_D1_DIR="${REPORT_D1_DIR:-markdown/Baocao_MSD_d1_video_3B_20261226}"
REPORT_D3_DIR="${REPORT_D3_DIR:-markdown/Baocao_MSD_d3_video_3B_20261226}"
REPORT_D5_DIR="${REPORT_D5_DIR:-markdown/Baocao_MSD_d5_video_3B_20261226}"
SUPER_REPORT_DIR="${SUPER_REPORT_DIR:-markdown/Sieu_tonghop_MSD_video_1_3_5_layers}"

export PATH="/home/hust/anaconda3/bin:$PATH"
export SPEC="$REPO_ROOT/src/train_Dflash_SpecForge"
export PYTHONPATH="$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/torch:$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/deps:$SPEC:$REPO_ROOT/externals/Sparrow:$REPO_ROOT"
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"
export PYTHONUNBUFFERED=1

PY="${PY:-$REPO_ROOT/.venv/bin/python}"
TARGET_CONFIG="${TARGET_CONFIG:-configs/sparrow_e2_3b_eval/target_local_3b.json}"
VDC_MANIFEST="${VDC_MANIFEST:-dataset/VideoDetailCaption/test.jsonl}"
CALIBRATION="${CALIBRATION:-results/adaptive_retention_collection_20261120/calibration/calibration.jsonl}"
VIDEOCHAIR_MANIFEST="${VIDEOCHAIR_MANIFEST:-dataset/VideoChair/test.jsonl}"
VIDHALLUC_MANIFEST="${VIDHALLUC_MANIFEST:-dataset/VidHalluc/test.jsonl}"
MVBENCH_MANIFEST="${MVBENCH_MANIFEST:-results/infer/mvbench100_manifest_20260823/selected.jsonl}"

D1_DIR="${D1_DIR:-artifacts/video-phase2-checkpoints/video-phase2-checkpoints/msd_d1_video}"
D3_DIR="${D3_DIR:-artifacts/video-phase2-checkpoints/video-phase2-checkpoints/msd_d3_video}"
D5_DIR="${D5_DIR:-artifacts/video-phase2-checkpoints/video-phase2-checkpoints/msd_d5_video}"
D1_CFG="${D1_CFG:-$D1_DIR/config.json}"
D3_CFG="${D3_CFG:-$D3_DIR/config.json}"
D5_CFG="${D5_CFG:-$D5_DIR/config.json}"

for f in \
  "$PY" "$TARGET_CONFIG" "$VDC_MANIFEST" "$CALIBRATION" \
  "$VIDEOCHAIR_MANIFEST" "$VIDHALLUC_MANIFEST" "$MVBENCH_MANIFEST" \
  "$D1_CFG" "$D3_CFG" "$D5_CFG" \
  "$D1_DIR/pytorch_model.bin" "$D3_DIR/pytorch_model.bin" "$D5_DIR/pytorch_model.bin"; do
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

SWEEP_ARMS=(
  "D1_Full:msd_d1:full:temporal_spatial"
  "D1_Ret75:msd_d1:0.75:temporal_spatial"
  "D1_Ret50:msd_d1:0.5:temporal_spatial"
  "D1_Ret25:msd_d1:0.25:temporal_spatial"
  "D1_Ret10:msd_d1:0.1:temporal_spatial"
  "D1_Cut:msd_d1:0.0:temporal_spatial"
  "D1_Zero:msd_d1:zero:temporal_spatial"
  "D3_Full:msd_d3:full:temporal_spatial"
  "D3_Ret75:msd_d3:0.75:temporal_spatial"
  "D3_Ret50:msd_d3:0.5:temporal_spatial"
  "D3_Ret25:msd_d3:0.25:temporal_spatial"
  "D3_Ret10:msd_d3:0.1:temporal_spatial"
  "D3_Cut:msd_d3:0.0:temporal_spatial"
  "D3_Zero:msd_d3:zero:temporal_spatial"
  "D5_Full:msd_d5:full:temporal_spatial"
  "D5_Ret75:msd_d5:0.75:temporal_spatial"
  "D5_Ret50:msd_d5:0.5:temporal_spatial"
  "D5_Ret25:msd_d5:0.25:temporal_spatial"
  "D5_Ret10:msd_d5:0.1:temporal_spatial"
  "D5_Cut:msd_d5:0.0:temporal_spatial"
  "D5_Zero:msd_d5:zero:temporal_spatial"
)

THREE_ARMS=(
  "D1_Full:msd_d1:full:temporal_spatial"
  "D1_Ret10:msd_d1:0.1:temporal_spatial"
  "D1_Cut:msd_d1:0.0:temporal_spatial"
  "D3_Full:msd_d3:full:temporal_spatial"
  "D3_Ret10:msd_d3:0.1:temporal_spatial"
  "D3_Cut:msd_d3:0.0:temporal_spatial"
  "D5_Full:msd_d5:full:temporal_spatial"
  "D5_Ret10:msd_d5:0.1:temporal_spatial"
  "D5_Cut:msd_d5:0.0:temporal_spatial"
)

GPU0_ORDER=(
  "vdc50_25000_sdpa"
  "vdc50_25000_fa"
  "mechanisms_25000"
  "vdc50_13000_sdpa"
  "vdc50_13000_fa"
  "vdc50_3000_sdpa"
  "heldout_videochair"
  "vdc50_400_sdpa"
  "heldout_mvbench"
  "mechanisms_13000"
  "heldout_vidhalluc"
  "mechanisms_3000"
  "mechanisms_400"
)

GPU1_ORDER=(
  "vdc50_13000_sdpa"
  "vdc50_13000_fa"
  "vdc50_3000_sdpa"
  "heldout_videochair"
  "vdc50_400_sdpa"
  "heldout_mvbench"
  "mechanisms_13000"
  "heldout_vidhalluc"
  "mechanisms_3000"
  "mechanisms_400"
)

GPU0_ONLY_JOBS=(
  "vdc50_25000_sdpa"
  "vdc50_25000_fa"
  "mechanisms_25000"
)

for j in "${GPU0_ONLY_JOBS[@]}"; do
  touch "$QUEUE_DIR/gpu0_only/$j"
done

# Recover any stale running markers from an interrupted run and initialize pending jobs.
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
  case "$jid" in
    vdc50_25000_sdpa)
      "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
        --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
        --budget 25000 --target-config "$TARGET_CONFIG" \
        --model-variant "msd_d1:$D1_CFG:$D1_DIR" \
        --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
        --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
        --arms "${SWEEP_ARMS[@]}" \
        --device "$device" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
        --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_25000_sdpa"
      ;;
    vdc50_25000_fa)
      "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
        --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
        --budget 25000 --target-config "$TARGET_CONFIG" \
        --model-variant "msd_d1:$D1_CFG:$D1_DIR" \
        --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
        --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
        --arms "${THREE_ARMS[@]}" \
        --device "$device" --attn-implementation vdflash_fa --warmup-samples "$WARMUP_SAMPLES" \
        --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_25000_fa"
      ;;
    vdc50_13000_sdpa)
      "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
        --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
        --budget 13000 --target-config "$TARGET_CONFIG" \
        --model-variant "msd_d1:$D1_CFG:$D1_DIR" \
        --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
        --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
        --arms "${SWEEP_ARMS[@]}" \
        --device "$device" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
        --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_13000_sdpa"
      ;;
    vdc50_13000_fa)
      "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
        --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
        --budget 13000 --target-config "$TARGET_CONFIG" \
        --model-variant "msd_d1:$D1_CFG:$D1_DIR" \
        --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
        --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
        --arms "${THREE_ARMS[@]}" \
        --device "$device" --attn-implementation vdflash_fa --warmup-samples "$WARMUP_SAMPLES" \
        --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_13000_fa"
      ;;
    vdc50_3000_sdpa)
      "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
        --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
        --budget 3000 --target-config "$TARGET_CONFIG" \
        --model-variant "msd_d1:$D1_CFG:$D1_DIR" \
        --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
        --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
        --arms "${SWEEP_ARMS[@]}" \
        --device "$device" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
        --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_3000_sdpa"
      ;;
    vdc50_400_sdpa)
      "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
        --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
        --budget 400 --target-config "$TARGET_CONFIG" \
        --model-variant "msd_d1:$D1_CFG:$D1_DIR" \
        --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
        --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
        --arms "${SWEEP_ARMS[@]}" \
        --device "$device" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
        --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_400_sdpa"
      ;;
    mechanisms_25000|mechanisms_13000|mechanisms_3000|mechanisms_400)
      local b="${jid#mechanisms_}"
      "$PY" -m scripts.run_msd_sparrow_mechanisms \
        --model-variant "msd_d1:$D1_CFG:$D1_DIR" \
        --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
        --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
        --target-config "$TARGET_CONFIG" --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
        --budgets "$b" --mode both --max-new-tokens "$MAX_NEW_TOKENS" \
        --device "$device" --output-dir "$OUT_ROOT/$jid"
      ;;
    heldout_videochair)
      "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
        --dataset videochair --manifest "$VIDEOCHAIR_MANIFEST" --target-config "$TARGET_CONFIG" \
        --model-variant "msd_d1:$D1_CFG:$D1_DIR" \
        --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
        --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
        --arms "${THREE_ARMS[@]}" \
        --device "$device" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
        --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/heldout_videochair"
      ;;
    heldout_vidhalluc)
      "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
        --dataset vidhalluc --manifest "$VIDHALLUC_MANIFEST" --target-config "$TARGET_CONFIG" \
        --model-variant "msd_d1:$D1_CFG:$D1_DIR" \
        --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
        --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
        --arms "${THREE_ARMS[@]}" \
        --device "$device" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
        --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/heldout_vidhalluc"
      ;;
    heldout_mvbench)
      "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
        --dataset mvbench --manifest "$MVBENCH_MANIFEST" --target-config "$TARGET_CONFIG" \
        --model-variant "msd_d1:$D1_CFG:$D1_DIR" \
        --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
        --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
        --arms "${THREE_ARMS[@]}" \
        --device "$device" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
        --max-new-tokens "$MVBENCH_MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/heldout_mvbench"
      ;;
    *)
      echo "ERROR: unknown job id: $jid" >&2
      return 2
      ;;
  esac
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
      # GPU0 waits if GPU1 still has a running job that could fail and fall back to gpu0_only.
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
echo "[$(date -Is)] Launching balanced 2-GPU video-MSD diagnostics (d1, d3, d5) into $OUT_ROOT" | tee "$LOG_DIR/summary.log"

worker_loop gpu0 cuda:0 >"$LOG_DIR/gpu0.log" 2>&1 &
PID0=$!
worker_loop gpu1 cuda:1 >"$LOG_DIR/gpu1.log" 2>&1 &
PID1=$!

RC0=0
RC1=0
wait "$PID0" || RC0=$?
wait "$PID1" || RC1=$?

if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]] || compgen -G "$QUEUE_DIR/failed/*" >/dev/null || compgen -G "$QUEUE_DIR/pending/*" >/dev/null; then
  echo "ERROR: Diagnostic queue incomplete (RC0=$RC0 RC1=$RC1). Check $LOG_DIR/summary.log" >&2
  exit 1
fi

TOTAL_EVAL_S=$(( $(date +%s) - T_ALL_START ))
echo "[$(date -Is)] All 13 diagnostic jobs completed in ${TOTAL_EVAL_S}s" | tee -a "$LOG_DIR/summary.log"

if [[ "$RUN_REPORTS" == "1" ]]; then
  echo "[$(date -Is)] Generating per-depth diagnostic reports..." | tee -a "$LOG_DIR/summary.log"
  "$PY" -m scripts.report_msd_sparrow_diagnostics \
    --checkpoint-name "msd_d1" \
    --arm-prefix "D1_" \
    --title "MSD-Qwen2.5VL-3B-Instruct-d1-video (Phase 2 Video 1593, ep 20, rope=1d)" \
    --results-root "$OUT_ROOT" \
    --report-dir "$REPORT_D1_DIR" \
    --tree-depth 5 \
    --tree-desc "1L, depth=5, top_k=10, max_nodes=59, rope=1d" \
    2>&1 | tee "$LOG_DIR/report_d1.log"

  "$PY" -m scripts.report_msd_sparrow_diagnostics \
    --checkpoint-name "msd_d3" \
    --arm-prefix "D3_" \
    --title "MSD-Qwen2.5VL-3B-Instruct-d3-video (Phase 2 Video 1593, ep 20, rope=1d)" \
    --results-root "$OUT_ROOT" \
    --report-dir "$REPORT_D3_DIR" \
    --tree-depth 5 \
    --tree-desc "3L, depth=5, top_k=10, max_nodes=59, rope=1d" \
    2>&1 | tee "$LOG_DIR/report_d3.log"

  "$PY" -m scripts.report_msd_sparrow_diagnostics \
    --checkpoint-name "msd_d5" \
    --arm-prefix "D5_" \
    --title "MSD-Qwen2.5VL-3B-Instruct-d5-video (Phase 2 Video 1593, ep 20, rope=1d)" \
    --results-root "$OUT_ROOT" \
    --report-dir "$REPORT_D5_DIR" \
    --tree-depth 5 \
    --tree-desc "5L, depth=5, top_k=10, max_nodes=59, rope=1d" \
    2>&1 | tee "$LOG_DIR/report_d5.log"

  echo "[$(date -Is)] Generating consolidated video-MSD synthesis report..." | tee -a "$LOG_DIR/summary.log"
  "$PY" -m scripts.build_super_report_msd_video_3_depths \
    --results-root "$OUT_ROOT" \
    --out-pack "$SUPER_REPORT_DIR" \
    2>&1 | tee "$LOG_DIR/super_report.log"
fi

echo "[$(date -Is)] ALL DIAGNOSTICS AND REPORTS DONE" | tee -a "$LOG_DIR/summary.log"
