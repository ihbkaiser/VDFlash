#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

OUT_ROOT="${OUT_ROOT:-results/checkpoint_diagnostics_msd_d3_d5_20261216/shared}"
DEVICE="${DEVICE:-cuda:1}"
GPU_INDEX="${GPU_INDEX:-${DEVICE#cuda:}}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
MVBENCH_MAX_NEW_TOKENS="${MVBENCH_MAX_NEW_TOKENS:-64}"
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
VIDEOCHAIR_MANIFEST="${VIDEOCHAIR_MANIFEST:-dataset/VideoChair/test.jsonl}"
VIDHALLUC_MANIFEST="${VIDHALLUC_MANIFEST:-dataset/VidHalluc/test.jsonl}"
MVBENCH_MANIFEST="${MVBENCH_MANIFEST:-results/infer/mvbench100_manifest_20260823/selected.jsonl}"
D3_DIR="${D3_DIR:-dataset/qwen25vl-3b-msd-checkpoints/qwen25vl-3b-msd-depth3-latest/qwen25vl-3b-msd-depth3-latest}"
D5_DIR="${D5_DIR:-dataset/qwen25vl-3b-msd-checkpoints/qwen25vl-3b-msd-depth5-latest/qwen25vl-3b-msd-depth5-latest}"
D3_CFG="${D3_CFG:-configs/msd_depth3_depth5_eval/qwen2.5-vl-3b-msd-depth3.json}"
D5_CFG="${D5_CFG:-configs/msd_depth3_depth5_eval/qwen2.5-vl-3b-msd-depth5.json}"

for f in "$TARGET_CONFIG" "$VDC_MANIFEST" "$CALIBRATION" "$VIDEOCHAIR_MANIFEST" "$VIDHALLUC_MANIFEST" "$MVBENCH_MANIFEST" "$D3_CFG" "$D5_CFG" "$D3_DIR/training_state.pt" "$D5_DIR/training_state.pt"; do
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

THREE_ARMS=(
  "D3_Full:msd_d3:full:temporal_spatial"
  "D3_Ret10:msd_d3:0.1:temporal_spatial"
  "D3_Cut:msd_d3:0.0:temporal_spatial"
  "D5_Full:msd_d5:full:temporal_spatial"
  "D5_Ret10:msd_d5:0.1:temporal_spatial"
  "D5_Cut:msd_d5:0.0:temporal_spatial"
)

for b in 400 3000; do
  echo "=== [GPU1] Group 1A+Zero SDPA VDC50 $b (Shared AR, 14 arms) ==="
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
    --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
    --budget "$b" --target-config "$TARGET_CONFIG" \
    --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
    --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
    --arms "${SWEEP_ARMS[@]}" \
    --device "$DEVICE" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
    --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_${b}_sdpa"
done

echo "=== [GPU1] Group 1A-FA vdflash_fa VDC50 13K (Shared AR, 6 arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
  --budget 13000 --target-config "$TARGET_CONFIG" \
  --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
  --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
  --arms "${THREE_ARMS[@]}" \
  --device "$DEVICE" --attn-implementation vdflash_fa --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$OUT_ROOT/vdc50_13000_fa"

for b in 400 3000 13000; do
  echo "=== [GPU1] Group 1B+2 Mechanisms VDC50 $b (Shared AR, both models) ==="
  "$PY" -m scripts.run_msd_sparrow_mechanisms \
    --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
    --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
    --target-config "$TARGET_CONFIG" --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
    --budgets "$b" --mode both --max-new-tokens "$MAX_NEW_TOKENS" \
    --device "$DEVICE" --output-dir "$OUT_ROOT/mechanisms_${b}"
done

echo "=== [GPU1] Group 3 Held-out (VideoChair 100 / VidHalluc 100 / MVBench 500, Shared AR, 6 arms) ==="
for ds_pair in "videochair:$VIDEOCHAIR_MANIFEST:$MAX_NEW_TOKENS" "vidhalluc:$VIDHALLUC_MANIFEST:$MAX_NEW_TOKENS" "mvbench:$MVBENCH_MANIFEST:$MVBENCH_MAX_NEW_TOKENS"; do
  IFS=":" read -r ds mf mtok <<< "$ds_pair"
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
    --dataset "$ds" --manifest "$mf" --target-config "$TARGET_CONFIG" \
    --model-variant "msd_d3:$D3_CFG:$D3_DIR" \
    --model-variant "msd_d5:$D5_CFG:$D5_DIR" \
    --arms "${THREE_ARMS[@]}" \
    --device "$DEVICE" --attn-implementation sdpa --warmup-samples "$WARMUP_SAMPLES" \
    --max-new-tokens "$mtok" --output-dir "$OUT_ROOT/heldout_${ds}"
done

echo "=== GPU1 OPTION A FULL DIAGNOSTICS DONE ==="
