#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

OUT_BASE="${OUT_BASE:-results/checkpoint_diagnostics_msd_d3_d5_smoke}"
LIMIT="${LIMIT:-2}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
MVBENCH_MAX_NEW_TOKENS="${MVBENCH_MAX_NEW_TOKENS:-64}"
WARMUP_SAMPLES="${WARMUP_SAMPLES:-1}"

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

D3_DIR="dataset/qwen25vl-3b-msd-checkpoints/qwen25vl-3b-msd-depth3-latest/qwen25vl-3b-msd-depth3-latest"
D5_DIR="dataset/qwen25vl-3b-msd-checkpoints/qwen25vl-3b-msd-depth5-latest/qwen25vl-3b-msd-depth5-latest"
D3_CFG="configs/msd_depth3_depth5_eval/qwen2.5-vl-3b-msd-depth3.json"
D5_CFG="configs/msd_depth3_depth5_eval/qwen2.5-vl-3b-msd-depth5.json"

SWEEP_ARMS=(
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
  "D3_Full:msd_d3:full:temporal_spatial"
  "D3_Ret10:msd_d3:0.1:temporal_spatial"
  "D3_Cut:msd_d3:0.0:temporal_spatial"
  "D5_Full:msd_d5:full:temporal_spatial"
  "D5_Ret10:msd_d5:0.1:temporal_spatial"
  "D5_Cut:msd_d5:0.0:temporal_spatial"
)

mkdir -p "$OUT_BASE/logs"

run_gpu0() {
  local t0
  for spec in "25000:sdpa:sweep" "25000:vdflash_fa:fa" "13000:sdpa:sweep"; do
    IFS=":" read -r b backend mode <<< "$spec"
    local out_dir="$OUT_BASE/gpu0_vdc_${b}_${backend}"
    local arms=("${SWEEP_ARMS[@]}")
    [[ "$mode" == "fa" ]] && arms=("${THREE_ARMS[@]}")
    t0=$(date +%s)
    "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
      --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
      --budget "$b" --limit "$LIMIT" --target-config "$TARGET_CONFIG" \
      --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
      --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
      --arms "${arms[@]}" \
      --device cuda:0 --attn-implementation "$backend" --warmup-samples "$WARMUP_SAMPLES" \
      --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$out_dir"
    echo "[GPU0] vdc_${b}_${backend} elapsed=$(( $(date +%s) - t0 ))s"
  done

  t0=$(date +%s)
  "$PY" -m scripts.run_msd_sparrow_mechanisms \
    --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
    --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
    --target-config "$TARGET_CONFIG" --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
    --budgets 25000 --mode both --limit "$LIMIT" --max-new-tokens "$MAX_NEW_TOKENS" \
    --device cuda:0 --output-dir "$OUT_BASE/gpu0_mech_25000"
  echo "[GPU0] mech_25000 elapsed=$(( $(date +%s) - t0 ))s"
}

run_gpu1() {
  local t0
  for spec in "400:sdpa:sweep" "3000:sdpa:sweep" "13000:vdflash_fa:fa" "13000:sdpa:sweep"; do
    IFS=":" read -r b backend mode <<< "$spec"
    local out_dir="$OUT_BASE/gpu1_vdc_${b}_${backend}"
    local arms=("${SWEEP_ARMS[@]}")
    [[ "$mode" == "fa" ]] && arms=("${THREE_ARMS[@]}")
    t0=$(date +%s)
    if "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
      --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
      --budget "$b" --limit "$LIMIT" --target-config "$TARGET_CONFIG" \
      --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
      --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
      --arms "${arms[@]}" \
      --device cuda:1 --attn-implementation "$backend" --warmup-samples "$WARMUP_SAMPLES" \
      --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$out_dir"; then
      echo "[GPU1] vdc_${b}_${backend} elapsed=$(( $(date +%s) - t0 ))s"
    else
      echo "[GPU1] vdc_${b}_${backend} FAILED (likely OOM on 16GB) elapsed=$(( $(date +%s) - t0 ))s"
    fi
  done

  t0=$(date +%s)
  if "$PY" -m scripts.run_msd_sparrow_mechanisms \
    --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
    --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
    --target-config "$TARGET_CONFIG" --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
    --budgets 13000 --mode both --limit "$LIMIT" --max-new-tokens "$MAX_NEW_TOKENS" \
    --device cuda:1 --output-dir "$OUT_BASE/gpu1_mech_13000"; then
    echo "[GPU1] mech_13000 elapsed=$(( $(date +%s) - t0 ))s"
  else
    echo "[GPU1] mech_13000 FAILED on 16GB elapsed=$(( $(date +%s) - t0 ))s"
  fi

  t0=$(date +%s)
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
    --dataset videochair --manifest "$VIDEOCHAIR_MANIFEST" --limit "$LIMIT" \
    --target-config "$TARGET_CONFIG" \
    --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
    --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
    --arms "${THREE_ARMS[@]}" \
    --device cuda:1 --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
    --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_BASE/gpu1_heldout_videochair"
  echo "[GPU1] heldout_videochair elapsed=$(( $(date +%s) - t0 ))s"
}

run_gpu0 >"$OUT_BASE/logs/gpu0.log" 2>&1 &
PID0=$!
run_gpu1 >"$OUT_BASE/logs/gpu1.log" 2>&1 &
PID1=$!

wait "$PID0" "$PID1"
echo "=== 2-GPU SMOKE BENCHMARK FINISHED ==="
