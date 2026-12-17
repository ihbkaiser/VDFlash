#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

OUT_ROOT="${OUT_ROOT:-results/checkpoint_diagnostics_msd_d3_d5_20261216/shared}"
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
D3_DIR="${D3_DIR:-dataset/qwen25vl-3b-msd-checkpoints/qwen25vl-3b-msd-depth3-latest/qwen25vl-3b-msd-depth3-latest}"
D5_DIR="${D5_DIR:-dataset/qwen25vl-3b-msd-checkpoints/qwen25vl-3b-msd-depth5-latest/qwen25vl-3b-msd-depth5-latest}"
D3_CFG="${D3_CFG:-configs/msd_depth3_depth5_eval/qwen2.5-vl-3b-msd-depth3.json}"
D5_CFG="${D5_CFG:-configs/msd_depth3_depth5_eval/qwen2.5-vl-3b-msd-depth5.json}"

for f in "$TARGET_CONFIG" "$VDC_MANIFEST" "$CALIBRATION" "$D3_CFG" "$D5_CFG" "$D3_DIR/training_state.pt" "$D5_DIR/training_state.pt"; do
  [[ -e "$f" ]] || { echo "ERROR: missing required file: $f" >&2; exit 1; }
done

if [[ "$SKIP_GPU_BUSY_CHECK" != "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  USED_MB="$(nvidia-smi --id="$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
  if [[ -n "$USED_MB" && "$USED_MB" -gt 1024 ]]; then
    echo "ERROR: GPU $GPU_INDEX currently uses ${USED_MB} MiB. Wait or set SKIP_GPU_BUSY_CHECK=1." >&2
    exit 1
  fi
fi

mkdir -p "$OUT_ROOT"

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

FA_ARMS=(
  "D3_Full:msd_d3:full:temporal_spatial"
  "D3_Ret10:msd_d3:0.1:temporal_spatial"
  "D3_Cut:msd_d3:0.0:temporal_spatial"
  "D5_Full:msd_d5:full:temporal_spatial"
  "D5_Ret10:msd_d5:0.1:temporal_spatial"
  "D5_Cut:msd_d5:0.0:temporal_spatial"
)

echo "=== [GPU0 1/4] Group 1A+Zero SDPA VDC50 25K (Shared AR, 14 arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
  --budget 25000 --target-config "$TARGET_CONFIG" \
  --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
  --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
  --arms "${SWEEP_ARMS[@]}" \
  --device "$DEVICE" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_25000_sdpa"

echo "=== [GPU0 2/4] Group 1A-FA vdflash_fa VDC50 25K (Shared AR, 6 arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
  --budget 25000 --target-config "$TARGET_CONFIG" \
  --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
  --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
  --arms "${FA_ARMS[@]}" \
  --device "$DEVICE" --attn-implementation vdflash_fa --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_25000_fa"

echo "=== [GPU0 3/4] Group 1A+Zero SDPA VDC50 13K (Shared AR, 14 arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
  --budget 13000 --target-config "$TARGET_CONFIG" \
  --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
  --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
  --arms "${SWEEP_ARMS[@]}" \
  --device "$DEVICE" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_13000_sdpa"

echo "=== [GPU0 4/4] Group 1B+2 Mechanisms VDC50 25K (Shared AR, both models) ==="
"$PY" -m scripts.run_msd_sparrow_mechanisms \
  --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
  --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
  --target-config "$TARGET_CONFIG" --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
  --budgets 25000 --mode both --max-new-tokens "$MAX_NEW_TOKENS" \
  --device "$DEVICE" --output-dir "$OUT_ROOT/mechanisms_25000"

echo "=== GPU0 OPTION A FULL DIAGNOSTICS DONE ==="
