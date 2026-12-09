#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/hust/Phuc/VDFlash}"
cd "$REPO_ROOT"

OUT_BASE="${OUT_BASE:-results/checkpoint_diagnostics_smoke_20261208}"
GPU0_DEVICE="${GPU0_DEVICE:-cuda:0}"
GPU1_DEVICE="${GPU1_DEVICE:-cuda:1}"
LIMIT="${LIMIT:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-24}"
MVBENCH_MAX_NEW_TOKENS="${MVBENCH_MAX_NEW_TOKENS:-24}"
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

MSD_DIR="${MSD_DIR:-checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1}"
SPARROW_DIR="${SPARROW_DIR:-checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/sparrow/export/Sparrow-Qwen2.5-VL-3B-Instruct}"

for f in "$TARGET_CONFIG" "$VDC_MANIFEST" "$CALIBRATION" "$VIDEOCHAIR_MANIFEST" "$VIDHALLUC_MANIFEST" "$MVBENCH_MANIFEST" \
         "$MSD_DIR/config.json" "$MSD_DIR/pytorch_model.bin" "$SPARROW_DIR/config.json" "$SPARROW_DIR/pytorch_model.bin"; do
  [[ -e "$f" ]] || { echo "ERROR: missing required file: $f" >&2; exit 1; }
done

if [[ "$SKIP_GPU_BUSY_CHECK" != "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  for dev in "$GPU0_DEVICE" "$GPU1_DEVICE"; do
    idx="${dev#cuda:}"
    USED_MB="$(nvidia-smi --id="$idx" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
    if [[ -n "$USED_MB" && "$USED_MB" -gt 1024 ]]; then
      echo "ERROR: GPU $idx currently uses ${USED_MB} MiB. Free GPU or set SKIP_GPU_BUSY_CHECK=1." >&2
      exit 1
    fi
  done
fi

run_smoke_for_model() {
  local name="$1"
  local title="$2"
  local cfg="$3"
  local ckpt="$4"
  local tree_depth="$5"
  local tree_desc="$6"
  local fa_dev="$7"
  local sdpa_dev="$8"
  local out_root="$OUT_BASE/$name"
  local rep_dir="$OUT_BASE/reports/$name"

  echo "=== [$name] 1/5 Sweep 400 SDPA (7 arms, limit=$LIMIT) on $sdpa_dev ==="
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
    --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
    --budget 400 --limit "$LIMIT" --target-config "$TARGET_CONFIG" \
    --model-variant "${name}:${cfg}:${ckpt}" \
    --arms \
      "Full:${name}:full:temporal_spatial" \
      "Ret75:${name}:0.75:temporal_spatial" \
      "Ret50:${name}:0.5:temporal_spatial" \
      "Ret25:${name}:0.25:temporal_spatial" \
      "Ret10:${name}:0.1:temporal_spatial" \
      "Cut:${name}:0.0:temporal_spatial" \
      "Zero:${name}:zero:temporal_spatial" \
    --device "$sdpa_dev" --attn-implementation sdpa --warmup-samples 0 \
    --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$out_root/vdc50_400_sdpa"

  echo "=== [$name] 2/5 Deployment 25K vdflash_fa (3 arms, limit=$LIMIT) on $fa_dev ==="
  "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
    --dataset vdc --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
    --budget 25000 --limit "$LIMIT" --target-config "$TARGET_CONFIG" \
    --model-variant "${name}:${cfg}:${ckpt}" \
    --arms \
      "Full:${name}:full:temporal_spatial" \
      "Ret10:${name}:0.1:temporal_spatial" \
      "Cut:${name}:0.0:temporal_spatial" \
    --device "$fa_dev" --attn-implementation vdflash_fa --warmup-samples 0 \
    --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$out_root/vdc50_25000_fa"

  echo "=== [$name] 3/5 Group 1B Attention + Group 2 Replay (budget=400, limit=$LIMIT) on $sdpa_dev ==="
  "$PY" -m scripts.run_msd_sparrow_mechanisms \
    --checkpoint-name "$name" --checkpoint-path "$ckpt" --draft-config "$cfg" \
    --target-config "$TARGET_CONFIG" --manifest "$VDC_MANIFEST" --calibration "$CALIBRATION" \
    --budgets 400 --mode both --limit "$LIMIT" --max-new-tokens "$MAX_NEW_TOKENS" \
    --device "$sdpa_dev" --output-dir "$out_root/mechanisms_400"

  echo "=== [$name] 4/5 Held-out VideoChair / VidHalluc / MVBench (limit=$LIMIT) on $sdpa_dev ==="
  for ds_pair in "videochair:$VIDEOCHAIR_MANIFEST:$MAX_NEW_TOKENS" "vidhalluc:$VIDHALLUC_MANIFEST:$MAX_NEW_TOKENS" "mvbench:$MVBENCH_MANIFEST:$MVBENCH_MAX_NEW_TOKENS"; do
    IFS=":" read -r ds mf mtok <<< "$ds_pair"
    "$PY" -m src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval \
      --dataset "$ds" --manifest "$mf" --limit "$LIMIT" --target-config "$TARGET_CONFIG" \
      --model-variant "${name}:${cfg}:${ckpt}" \
      --arms \
        "Full:${name}:full:temporal_spatial" \
        "Ret10:${name}:0.1:temporal_spatial" \
        "Cut:${name}:0.0:temporal_spatial" \
      --device "$sdpa_dev" --attn-implementation sdpa --warmup-samples 0 \
      --max-new-tokens "$mtok" --output-dir "$out_root/heldout_${ds}"
  done

  echo "=== [$name] 5/5 Build smoke report & 8 figures ==="
  "$PY" -m scripts.report_msd_sparrow_diagnostics \
    --checkpoint-name "$name" --title "$title" \
    --results-root "$out_root" --report-dir "$rep_dir" \
    --tree-depth "$tree_depth" --tree-desc "$tree_desc"
}

run_smoke_for_model "msd_d1" "MSD-Qwen2.5VL-3B-Instruct-d1" "$MSD_DIR/config.json" "$MSD_DIR/pytorch_model.bin" 5 "depth=5, top_k=10, max_nodes=59, rope=1d" "$GPU0_DEVICE" "$GPU1_DEVICE"
run_smoke_for_model "sparrow_3b" "Sparrow-Qwen2.5-VL-3B-Instruct" "$SPARROW_DIR/config.json" "$SPARROW_DIR/pytorch_model.bin" 3 "depth=3, top_k=8, max_nodes=30, IVSB layer 18" "$GPU0_DEVICE" "$GPU1_DEVICE"
echo "=== SMOKE ALL DONE ==="
