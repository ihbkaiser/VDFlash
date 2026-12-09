#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

OUT_ROOT="${OUT_ROOT:-results/checkpoint_diagnostics_20261208/shared}"
DEVICE="${DEVICE:-cuda:0}"
GPU_INDEX="${GPU_INDEX:-${DEVICE#cuda:}}"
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
MSD_DIR="${MSD_DIR:-checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1}"
SPARROW_DIR="${SPARROW_DIR:-checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/sparrow/export/Sparrow-Qwen2.5-VL-3B-Instruct}"

if [[ "$SKIP_GPU_BUSY_CHECK" != "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  USED_MB="$(nvidia-smi --id="$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
  if [[ -n "$USED_MB" && "$USED_MB" -gt 1024 ]]; then
    echo "ERROR: GPU $GPU_INDEX currently uses ${USED_MB} MiB. Wait or set SKIP_GPU_BUSY_CHECK=1." >&2
    exit 1
  fi
fi

mkdir -p "$OUT_ROOT"

SWEEP_ARMS=(
  "MSD_Full:msd_d1:full:temporal_spatial"
  "MSD_Ret75:msd_d1:0.75:temporal_spatial"
  "MSD_Ret50:msd_d1:0.5:temporal_spatial"
  "MSD_Ret25:msd_d1:0.25:temporal_spatial"
  "MSD_Ret10:msd_d1:0.1:temporal_spatial"
  "MSD_Cut:msd_d1:0.0:temporal_spatial"
  "MSD_Zero:msd_d1:zero:temporal_spatial"
  "Sparrow_Full:sparrow_3b:full:temporal_spatial"
  "Sparrow_Ret75:sparrow_3b:0.75:temporal_spatial"
  "Sparrow_Ret50:sparrow_3b:0.5:temporal_spatial"
  "Sparrow_Ret25:sparrow_3b:0.25:temporal_spatial"
  "Sparrow_Ret10:sparrow_3b:0.1:temporal_spatial"
  "Sparrow_Cut:sparrow_3b:0.0:temporal_spatial"
  "Sparrow_Zero:sparrow_3b:zero:temporal_spatial"
)

FA_ARMS=(
  "MSD_Full:msd_d1:full:temporal_spatial"
  "MSD_Ret10:msd_d1:0.1:temporal_spatial"
  "MSD_Cut:msd_d1:0.0:temporal_spatial"
  "Sparrow_Full:sparrow_3b:full:temporal_spatial"
  "Sparrow_Ret10:sparrow_3b:0.1:temporal_spatial"
  "Sparrow_Cut:sparrow_3b:0.0:temporal_spatial"
)

echo "=== [GPU0 1/4] Group 1A+Zero SDPA VDC50 25K (Shared AR, 14 arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
  --budget 25000 --target-config "$TARGET_CONFIG" \
  --model-variant "msd_d1:$MSD_DIR/config.json:$MSD_DIR/pytorch_model.bin" \
  --model-variant "sparrow_3b:$SPARROW_DIR/config.json:$SPARROW_DIR/pytorch_model.bin" \
  --arms "${SWEEP_ARMS[@]}" \
  --device "$DEVICE" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_25000_sdpa"

echo "=== [GPU0 2/4] Group 1A-FA vdflash_fa VDC50 25K (Shared AR, 6 arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
  --budget 25000 --target-config "$TARGET_CONFIG" \
  --model-variant "msd_d1:$MSD_DIR/config.json:$MSD_DIR/pytorch_model.bin" \
  --model-variant "sparrow_3b:$SPARROW_DIR/config.json:$SPARROW_DIR/pytorch_model.bin" \
  --arms "${FA_ARMS[@]}" \
  --device "$DEVICE" --attn-implementation vdflash_fa --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_25000_fa"

echo "=== [GPU0 3/4] Group 1A+Zero SDPA VDC50 13K (Shared AR, 14 arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
  --budget 13000 --target-config "$TARGET_CONFIG" \
  --model-variant "msd_d1:$MSD_DIR/config.json:$MSD_DIR/pytorch_model.bin" \
  --model-variant "sparrow_3b:$SPARROW_DIR/config.json:$SPARROW_DIR/pytorch_model.bin" \
  --arms "${SWEEP_ARMS[@]}" \
  --device "$DEVICE" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_13000_sdpa"

echo "=== [GPU0 4/4] Group 1B+2 Mechanisms VDC50 25K (Shared AR, both models) ==="
"$PY" -m scripts.run_msd_sparrow_mechanisms \
  --model-variant "msd_d1:$MSD_DIR/config.json:$MSD_DIR/pytorch_model.bin" \
  --model-variant "sparrow_3b:$SPARROW_DIR/config.json:$SPARROW_DIR/pytorch_model.bin" \
  --target-config "$TARGET_CONFIG" --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
  --budgets 25000 --mode both --max-new-tokens "$MAX_NEW_TOKENS" \
  --device "$DEVICE" --output-dir "$OUT_ROOT/mechanisms_25000"

echo "=== GPU0 BALANCED FULL DIAGNOSTICS DONE ==="
