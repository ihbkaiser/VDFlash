#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

OUT_ROOT="${OUT_ROOT:-results/sparrow_smatched_3b_eval_20261204}"
DEVICE="${DEVICE:-cuda:0}"
GPU_INDEX="${GPU_INDEX:-${DEVICE#cuda:}}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
WARMUP_SAMPLES="${WARMUP_SAMPLES:-1}"
SKIP_GPU_BUSY_CHECK="${SKIP_GPU_BUSY_CHECK:-0}"

export PATH="/home/hust/anaconda3/bin:$PATH"
export SPEC="$REPO_ROOT/src/train_Dflash_SpecForge"
export PYTHONPATH="$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/torch:$REPO_ROOT/results/adaptive_retention_collection_20261120/runtime/deps:$SPEC:$REPO_ROOT"
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"
export PYTHONUNBUFFERED=1

PY="${PY:-$REPO_ROOT/.venv/bin/python}"
TARGET_CONFIG="${TARGET_CONFIG:-configs/sparrow_e2_3b_eval/target_local_3b.json}"
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
SM_CFG="${SM_CFG:-configs/dflash_configs/balanced.json}"
SM_CKPT="${SM_CKPT:-artifacts/outputs-sparrow-dflash-3b/outputs/phase2/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3-step6372/training_state.pt}"
VDC_MANIFEST="${VDC_MANIFEST:-dataset/VideoDetailCaption/test.jsonl}"
VDC_ROOT="${VDC_ROOT:-dataset/VideoDetailCaption}"
CALIBRATION="${CALIBRATION:-results/adaptive_retention_collection_20261120/calibration/calibration.jsonl}"
COHORT="${COHORT:-results/adaptive_retention_collection_20261120/calibration/cohort_selection.json}"
REPLAY_CFG_GPU0="${REPLAY_CFG_GPU0:-configs/sparrow_smatched_3b_eval/replay_25k_gpu0.json}"
VIDHALLUC_MANIFEST="${VIDHALLUC_MANIFEST:-dataset/VidHalluc/test.jsonl}"
VIDHALLUC_ROOT="${VIDHALLUC_ROOT:-dataset/VidHalluc}"

command -v zstd >/dev/null 2>&1 || { echo "ERROR: zstd not found in PATH" >&2; exit 1; }
for f in "$TARGET_CONFIG" "$SM_CFG" "$SM_CKPT" "$VDC_MANIFEST" "$CALIBRATION" "$COHORT" "$REPLAY_CFG_GPU0" "$VIDHALLUC_MANIFEST"; do
  [[ -e "$f" ]] || { echo "ERROR: missing required file: $f" >&2; exit 1; }
done

if [[ "$SKIP_GPU_BUSY_CHECK" != "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  USED_MB="$(nvidia-smi --id="$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
  if [[ -n "$USED_MB" && "$USED_MB" -gt 1024 ]]; then
    echo "ERROR: GPU $GPU_INDEX currently uses ${USED_MB} MiB. Wait for GPU to be free or set SKIP_GPU_BUSY_CHECK=1." >&2
    exit 1
  fi
fi

mkdir -p "$OUT_ROOT/logs"

echo "=== GPU0 [1/7] Group 1A (sdpa): VDC50 13K (6 Smatched arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc \
  --manifest "$VDC_MANIFEST" \
  --calibration "$CALIBRATION" \
  --budget 13000 \
  --target-config "$TARGET_CONFIG" \
  --model-variant "smatched:$SM_CFG:$SM_CKPT" \
  --arms \
    Smatched_Full:smatched:full:temporal_spatial \
    Smatched_Ret75:smatched:0.75:temporal_spatial \
    Smatched_Ret50:smatched:0.5:temporal_spatial \
    Smatched_Ret25:smatched:0.25:temporal_spatial \
    Smatched_Ret10:smatched:0.1:temporal_spatial \
    Smatched_Cut:smatched:0.0:temporal_spatial \
  --device "$DEVICE" \
  --attn-implementation sdpa \
  --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --output-dir "$OUT_ROOT/vdc50_13000_sdpa"

echo "=== GPU0 [2/7] Group 1A (sdpa): VDC50 25K (6 Smatched arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc \
  --manifest "$VDC_MANIFEST" \
  --calibration "$CALIBRATION" \
  --budget 25000 \
  --target-config "$TARGET_CONFIG" \
  --model-variant "smatched:$SM_CFG:$SM_CKPT" \
  --arms \
    Smatched_Full:smatched:full:temporal_spatial \
    Smatched_Ret75:smatched:0.75:temporal_spatial \
    Smatched_Ret50:smatched:0.5:temporal_spatial \
    Smatched_Ret25:smatched:0.25:temporal_spatial \
    Smatched_Ret10:smatched:0.1:temporal_spatial \
    Smatched_Cut:smatched:0.0:temporal_spatial \
  --device "$DEVICE" \
  --attn-implementation sdpa \
  --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --output-dir "$OUT_ROOT/vdc50_25000_sdpa"

echo "=== GPU0 [3/7] Group 1A-FA (vdflash_fa): VDC50 13K (3 Smatched arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc \
  --manifest "$VDC_MANIFEST" \
  --calibration "$CALIBRATION" \
  --budget 13000 \
  --target-config "$TARGET_CONFIG" \
  --model-variant "smatched:$SM_CFG:$SM_CKPT" \
  --arms \
    Smatched_Full:smatched:full:temporal_spatial \
    Smatched_Ret10:smatched:0.1:temporal_spatial \
    Smatched_Cut:smatched:0.0:temporal_spatial \
  --device "$DEVICE" \
  --attn-implementation vdflash_fa \
  --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --output-dir "$OUT_ROOT/vdc50_13000_fa"

echo "=== GPU0 [4/7] Group 1A-FA (vdflash_fa): VDC50 25K (3 Smatched arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc \
  --manifest "$VDC_MANIFEST" \
  --calibration "$CALIBRATION" \
  --budget 25000 \
  --target-config "$TARGET_CONFIG" \
  --model-variant "smatched:$SM_CFG:$SM_CKPT" \
  --arms \
    Smatched_Full:smatched:full:temporal_spatial \
    Smatched_Ret10:smatched:0.1:temporal_spatial \
    Smatched_Cut:smatched:0.0:temporal_spatial \
  --device "$DEVICE" \
  --attn-implementation vdflash_fa \
  --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --output-dir "$OUT_ROOT/vdc50_25000_fa"

if [[ -f "$OUT_ROOT/.colab_done_visualcut_25k" ]]; then
  echo "=== GPU0 [5/7] SKIP Group 1B VisualCut + Attention 25K (completed on Colab) ==="
else
  echo "=== GPU0 [5/7] Group 1B VisualCut + Attention: VDC50 25K (worker-index 3) ==="
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_dflash_visualcut_attention \
    --run-id "sparrow_smatched_3b_visualcut_attention_20261204" \
    --checkpoint-name sparrow_smatched_d3 \
    --checkpoint-path "$SM_CKPT" \
    --draft-config "$SM_CFG" \
    --target-model "$TARGET_MODEL" \
    --manifest "$VDC_MANIFEST" \
    --video-root "$VDC_ROOT" \
    --calibration "$CALIBRATION" \
    --cohort-selection "$COHORT" \
    --output-dir "$OUT_ROOT/visualcut_attention" \
    --worker-index 3 \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --device "$DEVICE" \
    --dtype bf16 \
    --target-attention sdpa \
    --attention-storage-mode summary_exact \
    --skip-timing-repeat \
    --video-reader decord
fi

if [[ -f "$OUT_ROOT/.colab_done_replay_25k" ]]; then
  echo "=== GPU0 [6/7] SKIP Group 2 Distribution Replay 25K (completed on Colab) ==="
else
  echo "=== GPU0 [6/7] Group 2 Distribution Replay: VDC50 25K (50 pairs) ==="
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay \
    --config "$REPLAY_CFG_GPU0"
fi

if [[ -f "$OUT_ROOT/.colab_done_vidhalluc" ]]; then
  echo "=== GPU0 [7/7] SKIP Group 3 Held-Out: VidHalluc (completed on Colab) ==="
else
  echo "=== GPU0 [7/7] Group 3 Held-Out: VidHalluc (100 samples, 3 Smatched arms) ==="
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
    --dataset vidhalluc \
    --manifest "$VIDHALLUC_MANIFEST" \
    --dataset-root "$VIDHALLUC_ROOT" \
    --nframes 12 \
    --min-pixels 200704 \
    --max-pixels 200704 \
    --target-config "$TARGET_CONFIG" \
    --model-variant "smatched:$SM_CFG:$SM_CKPT" \
    --arms \
      Smatched_Full:smatched:full:temporal_spatial \
      Smatched_Ret10:smatched:0.1:temporal_spatial \
      Smatched_Cut:smatched:0.0:temporal_spatial \
    --device "$DEVICE" \
    --attn-implementation sdpa \
    --warmup-samples "$WARMUP_SAMPLES" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --output-dir "$OUT_ROOT/vidhalluc"
fi

echo "=== GPU0 ALL DONE ==="
