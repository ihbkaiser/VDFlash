#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

OUT_ROOT="${OUT_ROOT:-results/sparrow_e2_3b_eval_smoke_20261204}"
GPU0_DEVICE="${GPU0_DEVICE:-cuda:0}"
GPU1_DEVICE="${GPU1_DEVICE:-cuda:1}"
GPU0_INDEX="${GPU0_INDEX:-${GPU0_DEVICE#cuda:}}"
GPU1_INDEX="${GPU1_INDEX:-${GPU1_DEVICE#cuda:}}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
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

command -v zstd >/dev/null 2>&1 || { echo "ERROR: zstd not found in PATH" >&2; exit 1; }
for f in "$TARGET_CONFIG" "$E2_CFG" "$E2_CKPT" "$BAL_CFG" "$BAL_CKPT" "$SDIST_CKPT" "$VDC_MANIFEST" "$CALIBRATION" "$COHORT"; do
  [[ -e "$f" ]] || { echo "ERROR: missing required file: $f" >&2; exit 1; }
done

if [[ "$SKIP_GPU_BUSY_CHECK" != "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  for gpu_idx in "$GPU0_INDEX" "$GPU1_INDEX"; do
    USED_MB="$(nvidia-smi --id="$gpu_idx" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
    if [[ -n "$USED_MB" && "$USED_MB" -gt 1024 ]]; then
      echo "ERROR: GPU $gpu_idx currently uses ${USED_MB} MiB. Wait for GPUs to be free or set SKIP_GPU_BUSY_CHECK=1." >&2
      exit 1
    fi
  done
fi

mkdir -p "$OUT_ROOT"

run_gpu0_smoke() {
  echo "=== [Smoke GPU0 ($GPU0_DEVICE)] Paired eval (vdflash_fa) on VDC 25000 (limit=1) ==="
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
    --dataset vdc \
    --manifest "$VDC_MANIFEST" \
    --calibration "$CALIBRATION" \
    --budget 25000 \
    --limit 1 \
    --target-config "$TARGET_CONFIG" \
    --model-variant "e2:$E2_CFG:$E2_CKPT" \
    --model-variant "balanced:$BAL_CFG:$BAL_CKPT" \
    --model-variant "sdistill:$BAL_CFG:$SDIST_CKPT" \
    --arms \
      E2_Full:e2:full:temporal_spatial \
      E2_Ret10:e2:0.1:temporal_spatial \
      E2_Cut:e2:0.0:temporal_spatial \
      Bal_Full:balanced:full:temporal_spatial \
      SDist_Ret10:sdistill:0.1:temporal_spatial \
    --device "$GPU0_DEVICE" \
    --attn-implementation vdflash_fa \
    --warmup-samples 0 \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --output-dir "$OUT_ROOT/vdc_25000_fa"
}

run_gpu1_smoke() {
  echo "=== [Smoke GPU1 1/3 ($GPU1_DEVICE)] Paired eval (sdpa) on VDC 400 (limit=1) ==="
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
    --dataset vdc \
    --manifest "$VDC_MANIFEST" \
    --calibration "$CALIBRATION" \
    --budget 400 \
    --limit 1 \
    --target-config "$TARGET_CONFIG" \
    --model-variant "e2:$E2_CFG:$E2_CKPT" \
    --model-variant "balanced:$BAL_CFG:$BAL_CKPT" \
    --model-variant "sdistill:$BAL_CFG:$SDIST_CKPT" \
    --arms \
      E2_Full:e2:full:temporal_spatial \
      E2_Ret10:e2:0.1:temporal_spatial \
      E2_Ret10_prefix:e2:0.1:prefix \
      E2_Cut:e2:0.0:temporal_spatial \
      Bal_Full:balanced:full:temporal_spatial \
      Bal_Cut:balanced:0.0:temporal_spatial \
      SDist_Ret10:sdistill:0.1:temporal_spatial \
    --device "$GPU1_DEVICE" \
    --attn-implementation sdpa \
    --warmup-samples 0 \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --output-dir "$OUT_ROOT/vdc_400_sdpa"

  echo "=== [Smoke GPU1 2/3 ($GPU1_DEVICE)] VisualCut + Attention 13K (worker-index=2, summary_exact, limit=1) ==="
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_dflash_visualcut_attention \
    --run-id "sparrow_e2_3b_smoke_attn_20261204" \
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
    --limit 1 \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --device "$GPU1_DEVICE" \
    --dtype bf16 \
    --target-attention sdpa \
    --attention-storage-mode summary_exact \
    --skip-timing-repeat \
    --video-reader decord

  echo "=== [Smoke GPU1 3/3 ($GPU1_DEVICE)] Distribution replay 13K (limit=1) ==="
  SMOKE_REPLAY_CFG="$OUT_ROOT/replay_smoke_config.json"
  "$PY" - "$SMOKE_REPLAY_CFG" "$OUT_ROOT/replay_smoke" "$GPU1_DEVICE" "$MAX_NEW_TOKENS" "$TARGET_MODEL" "$E2_CKPT" "$E2_CFG" <<'PYEOF'
import json, sys
cfg_path, out_dir, device, max_new, target_model, ckpt, draft_cfg = sys.argv[1:]
payload = {
    "run_id": "sparrow_e2_3b_smoke_replay_20261204",
    "checkpoint_name": "sparrow_e2_d3",
    "checkpoint": ckpt,
    "draft_config": draft_cfg,
    "manifest": "dataset/VideoDetailCaption/test.jsonl",
    "video_root": "dataset/VideoDetailCaption",
    "calibration": "results/adaptive_retention_collection_20261120/calibration/calibration.jsonl",
    "cohort_selection": "results/adaptive_retention_collection_20261120/calibration/cohort_selection.json",
    "target_model": target_model,
    "target_model_revision": None,
    "output_dir": out_dir,
    "budgets": [13000],
    "cohort_size": 50,
    "sample_limit": 1,
    "max_new_tokens": int(max_new),
    "device": device,
    "dtype": "bf16",
    "target_attention": "sdpa",
    "draft_attention": "eager",
    "video_reader": "decord",
    "adaptive_retention": False,
}
with open(cfg_path, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2)
PYEOF

  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay \
    --config "$SMOKE_REPLAY_CFG"
}

run_gpu0_smoke > "$OUT_ROOT/smoke_gpu0.log" 2>&1 &
PID_GPU0=$!
run_gpu1_smoke > "$OUT_ROOT/smoke_gpu1.log" 2>&1 &
PID_GPU1=$!

STATUS=0
wait "$PID_GPU0" || { echo "ERROR: GPU0 smoke failed; see $OUT_ROOT/smoke_gpu0.log" >&2; STATUS=1; }
wait "$PID_GPU1" || { echo "ERROR: GPU1 smoke failed; see $OUT_ROOT/smoke_gpu1.log" >&2; STATUS=1; }
if [[ "$STATUS" -ne 0 ]]; then
  exit "$STATUS"
fi

echo "=== 2-GPU SMOKE GATE PASSED: $OUT_ROOT ==="
