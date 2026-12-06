#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

OUT_ROOT="${OUT_ROOT:-results/sparrow_e2_3b_eval_20261204}"
DEVICE="${DEVICE:-cuda:1}"
GPU_INDEX="${GPU_INDEX:-${DEVICE#cuda:}}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
MVBENCH_MAX_NEW_TOKENS="${MVBENCH_MAX_NEW_TOKENS:-64}"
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
E2_CFG="${E2_CFG:-artifacts/sparrow-version2/configs/qwen2.5-vl-3b-sparrow-e2.json}"
E2_CKPT="${E2_CKPT:-artifacts/sparrow-version2/checkpoints/phase2/qwen25vl-3b-dflash-llava68k-sparrow-version2-sparrow-e2-d3/qwen25vl-3b-dflash-llava68k-sparrow-version2-sparrow-e2-d3-step6372/training_state.pt}"
BAL_CFG="${BAL_CFG:-configs/dflash_configs/balanced.json}"
BAL_CKPT="${BAL_CKPT:-dataset/qwen25vl-3b-depth1-depth3/qwen25vl-3b-dflash-llava68k-h32-depth3-latest/training_state.pt}"
SDIST_CKPT="${SDIST_CKPT:-artifacts/ihbkaiser_qwen25vl-3b-msd-checkpoints/extracted/visual10-1593-b200-batch4-accumfix-latest/training_state.pt}"
VDC_MANIFEST="${VDC_MANIFEST:-dataset/VideoDetailCaption/test.jsonl}"
VDC_ROOT="${VDC_ROOT:-dataset/VideoDetailCaption}"
CALIBRATION="${CALIBRATION:-results/adaptive_retention_collection_20261120/calibration/calibration.jsonl}"
COHORT="${COHORT:-results/adaptive_retention_collection_20261120/calibration/cohort_selection.json}"
REPLAY_CFG_GPU1="${REPLAY_CFG_GPU1:-configs/sparrow_e2_3b_eval/replay_400_3k_13k_gpu1.json}"
VIDEOCHAIR_MANIFEST="${VIDEOCHAIR_MANIFEST:-dataset/VideoChair/test.jsonl}"
VIDEOCHAIR_ROOT="${VIDEOCHAIR_ROOT:-dataset/VideoChair}"
VIDHALLUC_MANIFEST="${VIDHALLUC_MANIFEST:-dataset/VidHalluc/test.jsonl}"
VIDHALLUC_ROOT="${VIDHALLUC_ROOT:-dataset/VidHalluc}"
MVBENCH_MANIFEST="${MVBENCH_MANIFEST:-results/infer/mvbench100_manifest_20260823/selected.jsonl}"
MVBENCH_ROOT="${MVBENCH_ROOT:-dataset/MVBench}"

command -v zstd >/dev/null 2>&1 || { echo "ERROR: zstd not found in PATH" >&2; exit 1; }
for f in "$TARGET_CONFIG" "$E2_CFG" "$E2_CKPT" "$BAL_CFG" "$BAL_CKPT" "$SDIST_CKPT" "$VDC_MANIFEST" "$CALIBRATION" "$COHORT" "$REPLAY_CFG_GPU1" "$VIDEOCHAIR_MANIFEST" "$VIDHALLUC_MANIFEST" "$MVBENCH_MANIFEST"; do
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

echo "=== GPU1 [1/9] Group 1A (sdpa): VDC50 400 (10 arms incl. prefix control) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc \
  --manifest "$VDC_MANIFEST" \
  --calibration "$CALIBRATION" \
  --budget 400 \
  --target-config "$TARGET_CONFIG" \
  --model-variant "e2:$E2_CFG:$E2_CKPT" \
  --model-variant "balanced:$BAL_CFG:$BAL_CKPT" \
  --model-variant "sdistill:$BAL_CFG:$SDIST_CKPT" \
  --arms \
    E2_Full:e2:full:temporal_spatial \
    E2_Ret75:e2:0.75:temporal_spatial \
    E2_Ret50:e2:0.5:temporal_spatial \
    E2_Ret25:e2:0.25:temporal_spatial \
    E2_Ret10:e2:0.1:temporal_spatial \
    E2_Ret10_prefix:e2:0.1:prefix \
    E2_Cut:e2:0.0:temporal_spatial \
    Bal_Full:balanced:full:temporal_spatial \
    Bal_Cut:balanced:0.0:temporal_spatial \
    SDist_Ret10:sdistill:0.1:temporal_spatial \
  --device "$DEVICE" \
  --attn-implementation sdpa \
  --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --output-dir "$OUT_ROOT/vdc50_400_sdpa"

echo "=== GPU1 [2/9] Group 1A (sdpa): VDC50 3K (10 arms incl. prefix control) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vdc \
  --manifest "$VDC_MANIFEST" \
  --calibration "$CALIBRATION" \
  --budget 3000 \
  --target-config "$TARGET_CONFIG" \
  --model-variant "e2:$E2_CFG:$E2_CKPT" \
  --model-variant "balanced:$BAL_CFG:$BAL_CKPT" \
  --model-variant "sdistill:$BAL_CFG:$SDIST_CKPT" \
  --arms \
    E2_Full:e2:full:temporal_spatial \
    E2_Ret75:e2:0.75:temporal_spatial \
    E2_Ret50:e2:0.5:temporal_spatial \
    E2_Ret25:e2:0.25:temporal_spatial \
    E2_Ret10:e2:0.1:temporal_spatial \
    E2_Ret10_prefix:e2:0.1:prefix \
    E2_Cut:e2:0.0:temporal_spatial \
    Bal_Full:balanced:full:temporal_spatial \
    Bal_Cut:balanced:0.0:temporal_spatial \
    SDist_Ret10:sdistill:0.1:temporal_spatial \
  --device "$DEVICE" \
  --attn-implementation sdpa \
  --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --output-dir "$OUT_ROOT/vdc50_3000_sdpa"

echo "=== GPU1 [3/9] Group 1B VisualCut + Attention: VDC50 400 (worker-index 0) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_dflash_visualcut_attention \
  --run-id "sparrow_e2_3b_visualcut_attention_20261204" \
  --checkpoint-name sparrow_e2_d3 \
  --checkpoint-path "$E2_CKPT" \
  --draft-config "$E2_CFG" \
  --target-model "$TARGET_MODEL" \
  --manifest "$VDC_MANIFEST" \
  --video-root "$VDC_ROOT" \
  --calibration "$CALIBRATION" \
  --cohort-selection "$COHORT" \
  --output-dir "$OUT_ROOT/visualcut_attention" \
  --worker-index 0 \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --device "$DEVICE" \
  --dtype bf16 \
  --target-attention sdpa \
  --attention-storage-mode summary_exact \
  --skip-timing-repeat \
  --video-reader decord

echo "=== GPU1 [4/9] Group 1B VisualCut + Attention: VDC50 3K (worker-index 1) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_dflash_visualcut_attention \
  --run-id "sparrow_e2_3b_visualcut_attention_20261204" \
  --checkpoint-name sparrow_e2_d3 \
  --checkpoint-path "$E2_CKPT" \
  --draft-config "$E2_CFG" \
  --target-model "$TARGET_MODEL" \
  --manifest "$VDC_MANIFEST" \
  --video-root "$VDC_ROOT" \
  --calibration "$CALIBRATION" \
  --cohort-selection "$COHORT" \
  --output-dir "$OUT_ROOT/visualcut_attention" \
  --worker-index 1 \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --device "$DEVICE" \
  --dtype bf16 \
  --target-attention sdpa \
  --attention-storage-mode summary_exact \
  --skip-timing-repeat \
  --video-reader decord

echo "=== GPU1 [5/9] Group 1B VisualCut + Attention: VDC50 13K (worker-index 2) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_dflash_visualcut_attention \
  --run-id "sparrow_e2_3b_visualcut_attention_20261204" \
  --checkpoint-name sparrow_e2_d3 \
  --checkpoint-path "$E2_CKPT" \
  --draft-config "$E2_CFG" \
  --target-model "$TARGET_MODEL" \
  --manifest "$VDC_MANIFEST" \
  --video-root "$VDC_ROOT" \
  --calibration "$CALIBRATION" \
  --cohort-selection "$COHORT" \
  --output-dir "$OUT_ROOT/visualcut_attention" \
  --worker-index 2 \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --device "$DEVICE" \
  --dtype bf16 \
  --target-attention sdpa \
  --attention-storage-mode summary_exact \
  --skip-timing-repeat \
  --video-reader decord

echo "=== GPU1 [6/9] Group 2 Distribution Replay: VDC50 400, 3K & 13K (150 pairs) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay \
  --config "$REPLAY_CFG_GPU1"

echo "=== GPU1 [7/9] Group 3 Held-Out: VideoChair (100 samples, 6 arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset videochair \
  --manifest "$VIDEOCHAIR_MANIFEST" \
  --dataset-root "$VIDEOCHAIR_ROOT" \
  --nframes 12 \
  --min-pixels 200704 \
  --max-pixels 200704 \
  --target-config "$TARGET_CONFIG" \
  --model-variant "e2:$E2_CFG:$E2_CKPT" \
  --model-variant "balanced:$BAL_CFG:$BAL_CKPT" \
  --model-variant "sdistill:$BAL_CFG:$SDIST_CKPT" \
  --arms \
    E2_Full:e2:full:temporal_spatial \
    E2_Ret10:e2:0.1:temporal_spatial \
    E2_Cut:e2:0.0:temporal_spatial \
    Bal_Full:balanced:full:temporal_spatial \
    Bal_Cut:balanced:0.0:temporal_spatial \
    SDist_Ret10:sdistill:0.1:temporal_spatial \
  --device "$DEVICE" \
  --attn-implementation sdpa \
  --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --output-dir "$OUT_ROOT/videochair"

echo "=== GPU1 [8/9] Group 3 Held-Out: VidHalluc (100 samples, 6 arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset vidhalluc \
  --manifest "$VIDHALLUC_MANIFEST" \
  --dataset-root "$VIDHALLUC_ROOT" \
  --nframes 12 \
  --min-pixels 200704 \
  --max-pixels 200704 \
  --target-config "$TARGET_CONFIG" \
  --model-variant "e2:$E2_CFG:$E2_CKPT" \
  --model-variant "balanced:$BAL_CFG:$BAL_CKPT" \
  --model-variant "sdistill:$BAL_CFG:$SDIST_CKPT" \
  --arms \
    E2_Full:e2:full:temporal_spatial \
    E2_Ret10:e2:0.1:temporal_spatial \
    E2_Cut:e2:0.0:temporal_spatial \
    Bal_Full:balanced:full:temporal_spatial \
    Bal_Cut:balanced:0.0:temporal_spatial \
    SDist_Ret10:sdistill:0.1:temporal_spatial \
  --device "$DEVICE" \
  --attn-implementation sdpa \
  --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --output-dir "$OUT_ROOT/vidhalluc"

echo "=== GPU1 [9/9] Group 3 Held-Out: MVBench (500 samples, 6 arms) ==="
"$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
  --dataset mvbench \
  --manifest "$MVBENCH_MANIFEST" \
  --dataset-root "$MVBENCH_ROOT" \
  --nframes 12 \
  --min-pixels 200704 \
  --max-pixels 200704 \
  --target-config "$TARGET_CONFIG" \
  --model-variant "e2:$E2_CFG:$E2_CKPT" \
  --model-variant "balanced:$BAL_CFG:$BAL_CKPT" \
  --model-variant "sdistill:$BAL_CFG:$SDIST_CKPT" \
  --arms \
    E2_Full:e2:full:temporal_spatial \
    E2_Ret10:e2:0.1:temporal_spatial \
    E2_Cut:e2:0.0:temporal_spatial \
    Bal_Full:balanced:full:temporal_spatial \
    Bal_Cut:balanced:0.0:temporal_spatial \
    SDist_Ret10:sdistill:0.1:temporal_spatial \
  --device "$DEVICE" \
  --attn-implementation sdpa \
  --warmup-samples "$WARMUP_SAMPLES" \
  --max-new-tokens "$MVBENCH_MAX_NEW_TOKENS" \
  --output-dir "$OUT_ROOT/mvbench"

echo "=== GPU1 ALL DONE ==="
