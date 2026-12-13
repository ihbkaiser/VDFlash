"""Build the comprehensive 7-checkpoint super-synthesis report, tables, figures, and PDF.

Synthesizes all five diagnostic groups (1A, 1A-FA, 1B, 2, 3) plus additional
insights (S1 slots, S2 output-progress dynamics, S3 Full -> Zero -> Cut
feature-vs-position decomposition) across:
  - 5 audited Block-Diffusion checkpoints in ``markdown/Sieu_tonghop_danhgia_checkpoints/``
  - 2 COMPLETE Tree-Draft checkpoints (``msd_d1``, ``sparrow_3b``) in
    ``results/checkpoint_diagnostics_20261208/shared/`` and their reports.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.report_checkpoint_coverage import CAMPAIGN, PACK, read_csv, write_csv
from scripts.report_msd_sparrow_diagnostics import (
    BUDGETS,
    SWEEP_ARMS,
    _extract_arm_metrics,
    _load_heldout_quality,
    _paired_arm_contrast,
    _read_jsonl,
    _save_fig,
    _strip_arm_prefix,
)

SHARED_NEW = WORKSPACE_ROOT / "results/checkpoint_diagnostics_20261208/shared"
GLANCE_ROOT = WORKSPACE_ROOT / "results/glance_tree_4dflash_20261211"

GLANCE_MODELS = (
    {"key": "DFlash_Balanced", "prefix": "Bal", "label": "DFlash Balanced", "short": "DFlash Bal", "color": "#1f77b4"},
    {"key": "DFlash_Sparrow_E2", "prefix": "E2", "label": "DFlash Sparrow-E2", "short": "DFlash E2", "color": "#2ca02c"},
    {"key": "DFlash_Visual10_Self_Distill", "prefix": "V10", "label": "DFlash Visual-10% Self-Distill", "short": "DFlash V10", "color": "#17becf"},
    {"key": "DFlash_Sparrow_Smatched", "prefix": "Smatched", "label": "DFlash Sparrow-Smatched", "short": "DFlash Smatched", "color": "#9467bd"},
)

CHECKPOINT_PROFILES = (
    {
        "key": "DFlash_Balanced",
        "short": "DFlash Bal",
        "label": "DFlash Balanced",
        "branch": "Block-Diffusion",
        "arch_class": "DFlashDraftModel",
        "draft_layers": 3,
        "heads": "16Q / 2KV (GQA)",
        "block_or_tree": "Block 16 (+ GLANCE N=30/63)",
        "params_non_emb": "252.20M",
        "params_total": "252.20M",
        "target_taps": "[1, 9, 17, 25, 33] (chung)",
        "visual_layers": [1, 9, 17, 25, 33],
        "text_layers": [1, 9, 17, 25, 33],
        "ivsb_layer": None,
        "conditioning": "Shared FC (10,240->2,048) + RMSNorm, 3D M-RoPE",
        "train_data": "P1: ShareGPT-68K (5 ep, 6129) -> P2: LLaVA-68K (6 ep)",
        "train_recipe": "Full 100% visual; batch 1x32x2=64; 512 anchors; dflash loss gamma=7.0",
        "step_or_epoch": "P2 step 6375 (6 ep)",
        "source_hf": "Tphuc15/qwen25vl-3b-depth1-depth3",
        "local_path": "dataset/qwen25vl-3b-depth1-depth3/qwen25vl-3b-dflash-llava68k-h32-depth3-latest/training_state.pt",
        "handover_note": "Mốc nền (baseline) Block-Diffusion chuẩn; giữ Full ổn định nhất ở 25K (25K/400 = 0.884x Native, 0.865x G63).",
    },
    {
        "key": "DFlash_Sparrow_E2",
        "short": "DFlash E2",
        "label": "DFlash Sparrow-E2",
        "branch": "Block-Diffusion",
        "arch_class": "DFlashDraftModel (modality_specific)",
        "draft_layers": 3,
        "heads": "16Q / 2KV (GQA)",
        "block_or_tree": "Block 16 (+ GLANCE N=30/63)",
        "params_non_emb": "252.20M",
        "params_total": "252.20M",
        "target_taps": "Text [26..34] | Vis [13..21]",
        "visual_layers": [13, 15, 17, 19, 21],
        "text_layers": [26, 28, 30, 32, 34],
        "ivsb_layer": None,
        "conditioning": "modality_specific: Text FC (10,240->2,048) + Visual fixed_mean (0 param thêm)",
        "train_data": "P2: LLaVA-68K legacy prompt profile",
        "train_recipe": "Full 100% visual; batch 16x1x4=64; 512 anchors; gamma=7.0; tách tầng theo modality",
        "step_or_epoch": "P2 step 6372 (6 ep)",
        "source_hf": "ihbkaiser/qwen25vl-3b-msd-checkpoints (sparrow-version2-checkpoints.zip)",
        "local_path": "artifacts/sparrow-version2/checkpoints/phase2/qwen25vl-3b-dflash-llava68k-sparrow-version2-sparrow-e2-d3/qwen25vl-3b-dflash-llava68k-sparrow-version2-sparrow-e2-d3-step6372/training_state.pt",
        "handover_note": "Cần config riêng qwen2.5-vl-3b-sparrow-e2.json; hạ Visual Mass 25K xuống thấp nhất nhóm DFlash (39.0%), mạnh nhất ở Cut + G63 (3.364).",
    },
    {
        "key": "DFlash_Visual10_Self_Distill",
        "short": "DFlash V10",
        "label": "DFlash Visual-10% Self-Distill",
        "branch": "Block-Diffusion",
        "arch_class": "DFlashDraftModel",
        "draft_layers": 3,
        "heads": "16Q / 2KV (GQA)",
        "block_or_tree": "Block 16 (+ GLANCE N=30/63)",
        "params_non_emb": "252.20M",
        "params_total": "252.20M",
        "target_taps": "[1, 9, 17, 25, 33] (chung)",
        "visual_layers": [1, 9, 17, 25, 33],
        "text_layers": [1, 9, 17, 25, 33],
        "ivsb_layer": None,
        "conditioning": "Shared FC + RMSNorm; post-train giữ 10% visual (temporal_spatial)",
        "train_data": "Post-train 1,593 mẫu từ DFlash Bal step 6375",
        "train_recipe": "Self-distill dual loss (Target CE + 0.5*KL teacher Full, T=1.0); batch 4x2x4=32; 128 anchors",
        "step_or_epoch": "148 steps (3 ep, 4xB200)",
        "source_hf": "ihbkaiser/qwen25vl-3b-msd-checkpoints (visual10-1593-b200-batch4-accumfix-latest.zip)",
        "local_path": "artifacts/ihbkaiser_qwen25vl-3b-msd-checkpoints/extracted/visual10-1593-b200-batch4-accumfix-latest/training_state.pt",
        "handover_note": "Đạt đỉnh Native Ret10 & đứng #1 GLANCE G63 ở 400 (3.876), 3K (3.694), 13K (3.431 / ESR 1.237x); vẫn giữ 1.135x ở 25K Full.",
    },
    {
        "key": "DFlash_Sparrow_Smatched",
        "short": "DFlash Smatched",
        "label": "DFlash Sparrow-Smatched",
        "branch": "Block-Diffusion",
        "arch_class": "DFlashDraftModel (+ IVSB & Rec-1)",
        "draft_layers": 3,
        "heads": "16Q / 2KV (GQA)",
        "block_or_tree": "Block 16 (+ GLANCE N=30/63)",
        "params_non_emb": "252.20M",
        "params_total": "252.20M",
        "target_taps": "[1..33] | IVSB L17",
        "visual_layers": [1, 9, 17, 25, 33],
        "text_layers": [1, 9, 17, 25, 33],
        "ivsb_layer": 17,
        "conditioning": "dflash_sparrow=True: IVSB thay visual bằng layer 17 + recursive_steps=1 (weight 1.0)",
        "train_data": "P2: LLaVA-68K (68K nguồn / 17K shard)",
        "train_recipe": "Train Full với IVSB L17 + 1 bước hồi quy; batch 16x1x4=64; 512 anchors; gamma=7.0",
        "step_or_epoch": "P2 step 6372 (6 ep)",
        "source_hf": "ihbkaiser/qwen25vl-3b-msd-checkpoints (outputs-sparrow-dflash-3b.tar.gz)",
        "local_path": "artifacts/outputs-sparrow-dflash-3b/outputs/phase2/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3-step6372/training_state.pt",
        "handover_note": "Nạp strict=True với balanced.json; Full 25K tụt mạnh (Δτ Cut-Full=+0.715 G63) nhưng Cut G63 dẫn đầu 25K toàn cục (τ=3.386, ESR=1.143x).",
    },
    {
        "key": "DSpark_Balanced",
        "short": "DSpark Bal",
        "label": "DSpark Balanced",
        "branch": "Block-Diffusion + Markov",
        "arch_class": "DSparkDraftModel",
        "draft_layers": 3,
        "heads": "16Q / 2KV (GQA)",
        "block_or_tree": "Block 7 (N/A GLANCE)",
        "params_non_emb": "329.99M",
        "params_total": "329.99M",
        "target_taps": "[1, 9, 17, 25, 33] (dspark)",
        "visual_layers": [1, 9, 17, 25, 33],
        "text_layers": [1, 9, 17, 25, 33],
        "ivsb_layer": None,
        "conditioning": "DSpark Projector + Markov Head (rank=256) + Confidence Head (alpha=1.0)",
        "train_data": "P1: ShareGPT-68K -> P2: LLaVA-68K (cache riêng có target_last_hidden_states)",
        "train_recipe": "CE + L1 + Confidence/Markov loss; block=7; tạo phụ thuộc token kề trước trong block",
        "step_or_epoch": "P2 step 6372",
        "source_hf": "ihbkaiser/qwen25vl-3b-msd-checkpoints (dspark_3layer.zst)",
        "local_path": "results/dspark_visualcut_attention/dspark_vdc15_20261103/ (checkpoint_manifest / balanced step 6372)",
        "handover_note": "Checkpoint duy nhất mà Cut làm giảm τ ở cả 4 budget (phụ thuộc visual); block=7 + Markov Head nên chưa gắn GLANCE (ghi N/A).",
    },
    {
        "key": "msd_d1",
        "short": "MSD-d1",
        "label": "MSD-Qwen2.5VL-3B-d1",
        "branch": "EAGLE-2 Tree-Draft",
        "arch_class": "MSDDraftModel (eagle_msd)",
        "draft_layers": 1,
        "heads": "16Q / 2KV (GQA)",
        "block_or_tree": "AR Tree 5x10 (max=59)",
        "params_non_emb": "85.47M",
        "params_total": "396.63M (gồm embed)",
        "target_taps": "last hidden (tầng 35)",
        "visual_layers": [35],
        "text_layers": [35],
        "ivsb_layer": None,
        "conditioning": "fc([e_{t+1}; h_last[t]]) + shifted alignment (t+2); rope_mode=1d",
        "train_data": "ShareGPT-68K + LLaVA-Pretrain (DATA_CONTRACT msd_sparrow3b_cache_v1)",
        "train_recipe": "Curriculum 40 epochs: ep 1-20 text-only (p_vis=0), ep 21-40 tăng dần visual; batch 16 (4xB200)",
        "step_or_epoch": "40 epochs (4,250 steps/ep)",
        "source_hf": "Local retrain branch msd-3b-retrain",
        "local_path": "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1/pytorch_model.bin",
        "handover_note": "KV Draft nhỏ nhất (24.27 MiB Full / 0.17 MiB Cut) nhờ 1L GQA 2KV; Full 25K sụp nặng (1.550) nhưng Cut đạt τ=3.35–3.75.",
    },
    {
        "key": "sparrow_3b",
        "short": "Sparrow-Paper",
        "label": "Sparrow-Qwen2.5-VL-3B",
        "branch": "EAGLE-2 Tree-Draft",
        "arch_class": "cnets_sparrow.Model (MHA)",
        "draft_layers": 1,
        "heads": "16Q / 16KV (MHA, 8x KV)",
        "block_or_tree": "AR Tree 3x8 (max=30)",
        "params_non_emb": "92.81M",
        "params_total": "403.98M (gồm embed)",
        "target_taps": "Text last (35) | IVSB L18",
        "visual_layers": [18],
        "text_layers": [35],
        "ivsb_layer": 18,
        "conditioning": "Eq.3 IVSB (z_vis = hidden_states[18], bỏ FC ở visual) + FC([norm(e); h]); VATA Cut khi infer",
        "train_data": "P1: ShareGPT-68K text (20 ep) -> P2: LLaVA-68K (20 ep)",
        "train_recipe": "P1 lr=3e-5 (SmoothL1+softCE); P2 lr=3e-6 với IVSB L18 + MTP=1 step + noise std=0.2 (10*L1+rank)",
        "step_or_epoch": "P1 20 ep + P2 20 ep (4xB200)",
        "source_hf": "Local retrain branch sparrow-3b-train",
        "local_path": "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/sparrow/export/Sparrow-Qwen2.5-VL-3B-Instruct/pytorch_model.bin",
        "handover_note": "16 KV heads khiến Draft KV nặng gấp 8x MSD-d1 (194.13 MiB ở 25K Full); IVSB giúp miễn nhiễm đến 3K, Cut/Ret10 đạt 1.168x ở 13K FA.",
    },
)

CHECKPOINTS = (
    {
        "key": "DFlash_Balanced",
        "label": "DFlash Balanced",
        "short": "DFlash Bal",
        "family": "Block-Diffusion",
        "arch": "DFlash (block=16)",
        "report": "DFlash_Balanced/bao_cao.md",
        "status": "INCOMPLETE (§8)",
        "color": "#1f77b4",
        "ls": "-",
        "marker": "o",
        "kind": "old",
    },
    {
        "key": "DFlash_Sparrow_E2",
        "label": "DFlash Sparrow-E2",
        "short": "DFlash E2",
        "family": "Block-Diffusion",
        "arch": "DFlash + IVSB (E2)",
        "report": "DFlash_Sparrow_E2/bao_cao.md",
        "status": "INCOMPLETE (§8)",
        "color": "#2ca02c",
        "ls": "-",
        "marker": "s",
        "kind": "old",
    },
    {
        "key": "DFlash_Visual10_Self_Distill",
        "label": "DFlash Visual-10% Self-Distill",
        "short": "DFlash V10",
        "family": "Block-Diffusion",
        "arch": "DFlash + Self-Distill 10%",
        "report": "DFlash_Visual10_Self_Distill/bao_cao.md",
        "status": "INCOMPLETE (§8)",
        "color": "#17becf",
        "ls": "-",
        "marker": "^",
        "kind": "old",
    },
    {
        "key": "DFlash_Sparrow_Smatched",
        "label": "DFlash Sparrow-Smatched",
        "short": "DFlash Smatched",
        "family": "Block-Diffusion",
        "arch": "DFlash + IVSB (Smatched)",
        "report": "DFlash_Sparrow_Smatched/bao_cao.md",
        "status": "INCOMPLETE (§8)",
        "color": "#9467bd",
        "ls": "-",
        "marker": "D",
        "kind": "old",
    },
    {
        "key": "DSpark_Balanced",
        "label": "DSpark Balanced",
        "short": "DSpark Bal",
        "family": "Block-Diffusion",
        "arch": "DSpark (block=16)",
        "report": "DSpark_Balanced/bao_cao.md",
        "status": "INCOMPLETE (§8)",
        "color": "#8c564b",
        "ls": "-",
        "marker": "p",
        "kind": "old",
    },
    {
        "key": "msd_d1",
        "label": "MSD-Qwen2.5VL-3B-d1",
        "short": "MSD-d1",
        "family": "Tree-Draft",
        "arch": "Tree depth=5, top_k=10, max=59, rope=1d",
        "report": "../Baocao_MSD_d1_3B_20261208/bao_cao.md",
        "report_dir": "Baocao_MSD_d1_3B_20261208",
        "status": "COMPLETE",
        "color": "#d62728",
        "ls": "--",
        "marker": "*",
        "kind": "new",
        "arm_prefix": "MSD_",
    },
    {
        "key": "sparrow_3b",
        "label": "Sparrow-Qwen2.5-VL-3B",
        "short": "Sparrow-Paper",
        "family": "Tree-Draft",
        "arch": "Tree depth=3, top_k=8, max=30, IVSB L18",
        "report": "../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md",
        "report_dir": "Baocao_Sparrow_Paper_3B_20261208",
        "status": "COMPLETE",
        "color": "#ff7f0e",
        "ls": "--",
        "marker": "X",
        "kind": "new",
        "arm_prefix": "Sparrow_",
    },
)

COND_MAP = {
    "full": "Full",
    "retained_75": "Ret75",
    "retained_50": "Ret50",
    "retained_25": "Ret25",
    "cut": "Cut",
    "zero": "Zero",
}


def _f(val: Any) -> float | None:
    if val in (None, ""):
        return None
    return float(val)


def _gpu_short(gpu: str | None) -> str:
    if not gpu:
        return "N/D"
    if "L4" in gpu:
        return "L4"
    if "A4000" in gpu:
        return "A4000"
    if "3090" in gpu:
        return "3090"
    return gpu


def _fmt(val: float | None, lo: float | None = None, hi: float | None = None, *, digits: int = 3, suffix: str = "", signed: bool = False) -> str:
    if val is None:
        return "N/D"
    fmt_str = f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"
    out = f"{fmt_str}{suffix}"
    if lo is not None and hi is not None:
        lo_str = f"{lo:+.{digits}f}" if signed else f"{lo:.{digits}f}"
        hi_str = f"{hi:+.{digits}f}" if signed else f"{hi:.{digits}f}"
        out += f" [{lo_str}, {hi_str}]"
    return out


def _load_old_checkpoint(spec: dict[str, Any]) -> dict[str, Any]:
    folder = PACK / spec["key"] / "tables"
    timing_raw = read_csv(folder / "campaign_timing_summary.csv")
    contrasts_raw = read_csv(folder / "campaign_timing_contrasts.csv")
    replay_raw = read_csv(folder / "campaign_replay_summary.csv")
    attn_raw = read_csv(folder / "campaign_attention_summary.csv")
    qual_raw = read_csv(folder / "campaign_timing_quality.csv")
    slots_raw = read_csv(folder / "campaign_slots.csv")
    iter_raw = read_csv(folder / "campaign_iterations.csv")

    sweep: dict[tuple[int, str], dict[str, Any]] = {}
    fa: dict[tuple[int, str], dict[str, Any]] = {}
    heldout: dict[tuple[str, str], dict[str, Any]] = {}

    for r in timing_raw:
        kv_bytes = _f(r.get("draft_kv_bytes_peak"))
        entry = {
            "tau_proposal": _f(r["tau_proposal"]),
            "tau_proposal_lo": _f(r["tau_proposal_lo"]),
            "tau_proposal_hi": _f(r["tau_proposal_hi"]),
            "tau_effective": _f(r["tau_effective"]),
            "tau_effective_lo": _f(r["tau_effective_lo"]),
            "tau_effective_hi": _f(r["tau_effective_hi"]),
            "esr": _f(r["esr"]),
            "esr_lo": _f(r["esr_lo"]),
            "esr_hi": _f(r["esr_hi"]),
            "dsr": _f(r["dsr"]),
            "dsr_lo": _f(r["dsr_lo"]),
            "dsr_hi": _f(r["dsr_hi"]),
            "parity": _f(r["parity"]),
            "kv_mib": (kv_bytes / (1024**2)) if kv_bytes is not None else None,
            "gpu": r["gpu"],
            "backend": r["backend"],
            "n": int(r["n"]),
            "ar_s": _f(r.get("ar_total_s")),
            "spec_s": _f(r.get("spec_total_s")),
            "prefill_s": _f(r.get("spec_prefill_s")),
            "draft_s": _f(r.get("draft_forward_s")),
            "verify_s": _f(r.get("verify_s")),
            "peak_vram_gib": _f(r.get("run_peak_allocated_gib")),
            "ar_tokens": _f(r.get("ar_tokens")),
            "spec_tokens": _f(r.get("spec_tokens")),
            "visual_tokens": _f(r.get("visual_tokens")),
            "kept_visual_tokens": _f(r.get("kept_visual_tokens")),
        }
        b = int(r["budget"])
        if r["group"] in ("sweep", "zero"):
            sweep[(b, r["arm"])] = entry
        elif r["group"] == "deployment":
            fa[(b, r["arm"])] = entry
        elif r["group"] == "heldout":
            heldout[(r["dataset"], r["arm"])] = entry

    cut_minus_full: dict[int, dict[str, Any]] = {}
    zero_minus_full: dict[int, dict[str, Any]] = {}
    for b in BUDGETS:
        ft = sweep[(b, "Full")]["tau_effective"]
        ct = sweep[(b, "Cut")]["tau_effective"]
        zt = sweep[(b, "Zero")]["tau_effective"]
        cut_minus_full[b] = {"mean": (ct - ft) if (ft is not None and ct is not None) else None, "lo": None, "hi": None}
        zero_minus_full[b] = {"mean": (zt - ft) if (ft is not None and zt is not None) else None, "lo": None, "hi": None}
    for r in contrasts_raw:
        if r["scope"] == "same_run_sample_paired" and r["group"] == "sweep" and r["metric"] == "tau_effective":
            if r["left"] == "Cut" and r["right"] == "Full":
                cut_minus_full[int(r["budget"])] = {"mean": _f(r["value"]), "lo": _f(r["lo"]), "hi": _f(r["hi"])}
            elif r["left"] == "Zero" and r["right"] == "Full":
                zero_minus_full[int(r["budget"])] = {"mean": _f(r["value"]), "lo": _f(r["lo"]), "hi": _f(r["hi"])}

    replay: dict[int, dict[str, Any]] = {}
    for b in BUDGETS:
        by_m = {r["metric"]: r for r in replay_raw if int(r["budget"]) == b}
        jsd = by_m["jsd_bits_full_vocab"]
        t1 = by_m["top1_changed"]
        hit = by_m["target_hit_top_1"]
        replay[b] = {
            "jsd": _f(jsd["mean"]),
            "jsd_lo": _f(jsd["ci95_low"]),
            "jsd_hi": _f(jsd["ci95_high"]),
            "top1_changed": _f(t1["mean"]),
            "hit_full": _f(hit["full_mean"]),
            "hit_cut": _f(hit["cut_mean"]),
            "delta_hit": _f(hit["delta_cut_minus_full_mean"]),
            "delta_hit_lo": _f(hit["ci95_low"]),
            "delta_hit_hi": _f(hit["ci95_high"]),
            "protocol": jsd.get("protocol", "campaign"),
            "cap_tokens": int(jsd.get("max_new_tokens") or 128),
        }

    attn: dict[tuple[int, str], dict[str, float | None]] = {}
    for b in BUDGETS:
        for cond in ("Full", "Ret75", "Ret50", "Ret25", "Cut", "Zero"):
            by_m = {r["metric"]: _f(r["mean"]) for r in attn_raw if int(r["budget"]) == b and r["arm"] == cond}
            if by_m:
                attn[(b, cond)] = {
                    "visual_mass": by_m.get("visual_mass"),
                    "visual_density": by_m.get("visual_density"),
                    "question_mass": by_m.get("question_text_mass"),
                    "generated_target_mass": by_m.get("generated_target_hidden_mass"),
                    "current_draft_mass": by_m.get("current_draft_query_mass"),
                    "entropy_norm": by_m.get("attention_normalized_entropy"),
                }

    quality: dict[tuple[str, str], dict[str, Any]] = {}
    rouge_l: dict[tuple[str, str], dict[str, Any]] = {}
    for r in qual_raw:
        ds, arm, m = r["dataset"], r["arm"], r["metric"]
        target_m = "gt_object_recall" if ds == "videochair" else "accuracy"
        entry_q = {
            "metric": m,
            "ar": _f(r["ar"]),
            "spec": _f(r["spec"]),
            "delta": _f(r["delta"]),
            "delta_lo": _f(r["delta_lo"]),
            "delta_hi": _f(r["delta_hi"]),
        }
        if m == target_m:
            quality[(ds, arm)] = entry_q
        elif ds == "videochair" and m == "rouge_l_max":
            rouge_l[(ds, arm)] = entry_q

    replay_slots_25k: dict[str, list[dict[str, Any]]] = {"Full": [], "Cut": []}
    free_slots_25k: dict[str, list[dict[str, Any]]] = {"Full": [], "Cut": []}
    for r in sorted(slots_raw, key=lambda x: int(x["slot"])):
        if int(r["budget"]) != 25000:
            continue
        item = {
            "slot": int(r["slot"]),
            "survival": _f(r.get("survival")),
            "hazard": _f(r.get("hazard")),
            "hit_at_1": _f(r.get("hit_top_1")),
        }
        if "fixed_ar" in r["evidence"] and r["arm"] in ("Full", "Cut"):
            replay_slots_25k[r["arm"]].append(item)
        elif "free_decode" in r["evidence"] and r["arm"] in ("Full", "Cut"):
            free_slots_25k[r["arm"]].append(item)

    thirds_25k: dict[tuple[str, int], dict[str, float | None]] = {}
    for r in iter_raw:
        if int(r["budget"]) != 25000 or r["axis"] != "normalized_output_third":
            continue
        if r["arm"] not in ("Full", "Cut", "Ret10"):
            continue
        te = _f(r.get("tau_effective"))
        if te is None:
            continue
        thirds_25k[(r["arm"], int(r["index"]))] = {
            "tau_effective": te,
            "empty_frac": _f(r.get("zero_prefix_fraction")),
            "full_frac": _f(r.get("full_block_fraction")),
        }

    audit = json.loads((PACK / spec["key"] / "provenance.json").read_text())
    return {
        "spec": spec,
        "sweep": sweep,
        "fa": fa,
        "cut_minus_full": cut_minus_full,
        "zero_minus_full": zero_minus_full,
        "replay": replay,
        "attn": attn,
        "heldout": heldout,
        "quality": quality,
        "rouge_l": rouge_l,
        "replay_slots_25k": replay_slots_25k,
        "free_slots_25k": free_slots_25k,
        "thirds_25k": thirds_25k,
        "audit_cases": audit.get("executed_or_reused", 5200),
    }


def _pack_est(est: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    return (est.get("mean"), est.get("lo"), est.get("hi"))


def _load_new_checkpoint(spec: dict[str, Any]) -> dict[str, Any]:
    prefix = spec["arm_prefix"]
    sweep: dict[tuple[int, str], dict[str, Any]] = {}
    fa: dict[tuple[int, str], dict[str, Any]] = {}
    cut_minus_full: dict[int, dict[str, Any]] = {}
    zero_minus_full: dict[int, dict[str, Any]] = {}

    for b in BUDGETS:
        sdir = SHARED_NEW / f"vdc50_{b}_sdpa"
        summary = json.loads((sdir / "summary.json").read_text())
        gpu = summary.get("gpu_name", "unknown")
        vram_gb = _f(summary.get("peak_allocated_memory_gb"))
        rows = _strip_arm_prefix(_read_jsonl(sdir / "samples.jsonl"), prefix)
        for arm in SWEEP_ARMS:
            st = _extract_arm_metrics(rows, arm)
            if not st:
                continue
            tp, tp_lo, tp_hi = _pack_est(st["tau_proposal"])
            te, te_lo, te_hi = _pack_est(st["tau_effective"])
            esr, esr_lo, esr_hi = _pack_est(st["esr"])
            dsr, dsr_lo, dsr_hi = _pack_est(st["dsr"])
            sweep[(b, arm)] = {
                "tau_proposal": tp, "tau_proposal_lo": tp_lo, "tau_proposal_hi": tp_hi,
                "tau_effective": te, "tau_effective_lo": te_lo, "tau_effective_hi": te_hi,
                "esr": esr, "esr_lo": esr_lo, "esr_hi": esr_hi,
                "dsr": dsr, "dsr_lo": dsr_lo, "dsr_hi": dsr_hi,
                "parity": st["parity"], "kv_mib": st["kv_mib"],
                "gpu": gpu, "backend": "sdpa", "n": st["n"],
                "ar_s": st["ar_total_s"], "spec_s": st["spec_total_s"],
                "prefill_s": st["prefill_s"], "draft_s": st["draft_s"], "verify_s": st["verify_s"],
                "peak_vram_gib": vram_gb,
                "kept_visual_tokens": st.get("visual_kept"),
            }
        ct = _paired_arm_contrast(rows, "Cut", "Full", "tau_effective")
        if ct:
            cut_minus_full[b] = {"mean": ct["mean"], "lo": ct["lo"], "hi": ct["hi"]}
        zt = _paired_arm_contrast(rows, "Zero", "Full", "tau_effective")
        if zt:
            zero_minus_full[b] = {"mean": zt["mean"], "lo": zt["lo"], "hi": zt["hi"]}

        fdir = SHARED_NEW / f"vdc50_{b}_fa"
        if fdir.is_dir():
            fsummary = json.loads((fdir / "summary.json").read_text())
            fgpu = fsummary.get("gpu_name", "unknown")
            fvram_gb = _f(fsummary.get("peak_allocated_memory_gb"))
            frows = _strip_arm_prefix(_read_jsonl(fdir / "samples.jsonl"), prefix)
            for arm in ("Full", "Ret10", "Cut"):
                st = _extract_arm_metrics(frows, arm)
                if not st:
                    continue
                tp, tp_lo, tp_hi = _pack_est(st["tau_proposal"])
                te, te_lo, te_hi = _pack_est(st["tau_effective"])
                esr, esr_lo, esr_hi = _pack_est(st["esr"])
                dsr, dsr_lo, dsr_hi = _pack_est(st["dsr"])
                fa[(b, arm)] = {
                    "tau_proposal": tp, "tau_proposal_lo": tp_lo, "tau_proposal_hi": tp_hi,
                    "tau_effective": te, "tau_effective_lo": te_lo, "tau_effective_hi": te_hi,
                    "esr": esr, "esr_lo": esr_lo, "esr_hi": esr_hi,
                    "dsr": dsr, "dsr_lo": dsr_lo, "dsr_hi": dsr_hi,
                    "parity": st["parity"], "kv_mib": st["kv_mib"],
                    "gpu": fgpu, "backend": "vdflash_fa", "n": st["n"],
                    "ar_s": st["ar_total_s"], "spec_s": st["spec_total_s"],
                    "prefill_s": st["prefill_s"], "draft_s": st["draft_s"], "verify_s": st["verify_s"],
                    "peak_vram_gib": fvram_gb,
                    "kept_visual_tokens": st.get("visual_kept"),
                }

    replay: dict[int, dict[str, Any]] = {}
    attn: dict[tuple[int, str], dict[str, float | None]] = {}
    for b in BUDGETS:
        mdir = SHARED_NEW / f"mechanisms_{b}" / spec["key"]
        rsum = json.loads((mdir / "replay_summary.json").read_text())["summary"]
        rmap = {r["metric"]: r for r in rsum}
        replay[b] = {
            "jsd": rmap["jsd_bits_full_vocab"]["mean"],
            "jsd_lo": rmap["jsd_bits_full_vocab"]["ci95_low"],
            "jsd_hi": rmap["jsd_bits_full_vocab"]["ci95_high"],
            "top1_changed": rmap["top1_changed"]["mean"],
            "hit_full": rmap["hit_at_1_full"]["mean"],
            "hit_cut": rmap["hit_at_1_cut"]["mean"],
            "delta_hit": rmap["delta_hit_cut_minus_full"]["mean"],
            "delta_hit_lo": rmap["delta_hit_cut_minus_full"]["ci95_low"],
            "delta_hit_hi": rmap["delta_hit_cut_minus_full"]["ci95_high"],
            "protocol": "tree_replay_128",
            "cap_tokens": 128,
        }
        by_c: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in csv.DictReader((mdir / "case_attention_summary.csv").open()):
            by_c[row["visual_condition"]].append(row)
        for raw_c, std_c in COND_MAP.items():
            grp = by_c.get(raw_c, [])
            if not grp:
                continue
            vd_vals = [_f(x.get("visual_density")) for x in grp if _f(x.get("visual_density")) is not None]
            attn[(b, std_c)] = {
                "visual_mass": float(np.mean([float(x["visual_mass"]) for x in grp])),
                "visual_density": float(np.mean(vd_vals)) if vd_vals else None,
                "question_mass": float(np.mean([float(x["question_mass"]) for x in grp])),
                "generated_target_mass": float(np.mean([float(x["generated_target_mass"]) for x in grp])),
                "current_draft_mass": float(np.mean([float(x["current_draft_mass"]) for x in grp])),
                "entropy_norm": None,
            }

    heldout: dict[tuple[str, str], dict[str, Any]] = {}
    quality: dict[tuple[str, str], dict[str, Any]] = {}
    rouge_l: dict[tuple[str, str], dict[str, Any]] = {}
    for ds in ("videochair", "vidhalluc", "mvbench"):
        hdir = SHARED_NEW / f"heldout_{ds}"
        hsum = json.loads((hdir / "summary.json").read_text())
        hgpu = hsum.get("gpu_name", "unknown")
        hrows = _strip_arm_prefix(_read_jsonl(hdir / "samples.jsonl"), prefix)
        for arm in ("Full", "Ret10", "Cut"):
            st = _extract_arm_metrics(hrows, arm)
            if st:
                te, te_lo, te_hi = _pack_est(st["tau_effective"])
                esr, esr_lo, esr_hi = _pack_est(st["esr"])
                dsr, dsr_lo, dsr_hi = _pack_est(st["dsr"])
                heldout[(ds, arm)] = {
                    "tau_effective": te, "tau_effective_lo": te_lo, "tau_effective_hi": te_hi,
                    "esr": esr, "esr_lo": esr_lo, "esr_hi": esr_hi,
                    "dsr": dsr, "dsr_lo": dsr_lo, "dsr_hi": dsr_hi,
                    "parity": st["parity"], "kv_mib": st["kv_mib"],
                    "gpu": hgpu, "backend": "sdpa", "n": st["n"],
                    "ar_s": st["ar_total_s"], "spec_s": st["spec_total_s"],
                }
            q = _load_heldout_quality(hrows, ds, arm)
            if q:
                quality[(ds, arm)] = {
                    "metric": q["metric"],
                    "ar": q["ar"]["mean"],
                    "spec": q["spec"]["mean"],
                    "delta": q["delta"]["mean"],
                    "delta_lo": q["delta"]["lo"],
                    "delta_hi": q["delta"]["hi"],
                }
                if "rouge_l" in q:
                    rl = q["rouge_l"]
                    rouge_l[(ds, arm)] = {
                        "metric": "rouge_l_max",
                        "ar": rl["ar"]["mean"],
                        "spec": rl["spec"]["mean"],
                        "delta": rl["delta"]["mean"],
                        "delta_lo": rl["delta"]["lo"],
                        "delta_hi": rl["delta"]["hi"],
                    }

    tbl_dir = WORKSPACE_ROOT / "markdown" / spec["report_dir"] / "tables"
    replay_slots_25k: dict[str, list[dict[str, Any]]] = {"Full": [], "Cut": []}
    for r in sorted(read_csv(tbl_dir / "replay_slot_summary.csv"), key=lambda x: int(x["slot"])):
        if int(r["budget"]) != 25000 or r["arm"] not in ("Full", "Cut"):
            continue
        replay_slots_25k[r["arm"]].append({
            "slot": int(r["slot"]),
            "survival": _f(r.get("survival")),
            "hazard": _f(r.get("hazard")),
            "hit_at_1": _f(r.get("hit_at_1")),
        })

    free_slots_25k: dict[str, list[dict[str, Any]]] = {"Full": [], "Cut": []}
    for r in sorted(read_csv(tbl_dir / "free_slot_summary.csv"), key=lambda x: int(x["slot"])):
        if int(r["budget"]) != 25000 or r["arm"] not in ("Full", "Cut"):
            continue
        free_slots_25k[r["arm"]].append({
            "slot": int(r["slot"]),
            "survival": _f(r.get("survival")),
            "hazard": _f(r.get("hazard")),
            "hit_at_1": None,
        })

    iter_map: dict[tuple[str, str, int], float] = {}
    for r in read_csv(tbl_dir / "iteration_summary.csv"):
        if int(r["budget"]) == 25000 and r["axis"] in ("third", "empty_third", "full_third"):
            iter_map[(r["arm"], r["axis"], int(r["index"]))] = float(r["mean"])
    thirds_25k: dict[tuple[str, int], dict[str, float | None]] = {}
    for arm in ("Full", "Cut", "Ret10"):
        for idx in (1, 2, 3):
            if (arm, "third", idx) in iter_map:
                thirds_25k[(arm, idx)] = {
                    "tau_effective": iter_map.get((arm, "third", idx)),
                    "empty_frac": iter_map.get((arm, "empty_third", idx)),
                    "full_frac": iter_map.get((arm, "full_third", idx)),
                }

    return {
        "spec": spec,
        "sweep": sweep,
        "fa": fa,
        "cut_minus_full": cut_minus_full,
        "zero_minus_full": zero_minus_full,
        "replay": replay,
        "attn": attn,
        "heldout": heldout,
        "quality": quality,
        "rouge_l": rouge_l,
        "replay_slots_25k": replay_slots_25k,
        "free_slots_25k": free_slots_25k,
        "thirds_25k": thirds_25k,
        "audit_cases": 5400,
    }


def _load_dflash_glance_tree() -> dict[str, Any]:
    """Load the 4-DFlash Tree-Matched GLANCE (N=30, N=63) evaluation on NVIDIA L4 (vdflash_fa)."""
    cells: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    deltas: dict[tuple[str, int, int], dict[str, Any]] = {}
    meta: dict[int, dict[str, Any]] = {}

    for b in BUDGETS:
        gdir = GLANCE_ROOT / f"vdc50_{b}_fa_glance"
        summary = json.loads((gdir / "summary.json").read_text())
        rows = _read_jsonl(gdir / "samples.jsonl")
        gpu = summary.get("gpu_name", "NVIDIA L4")
        vram_gib = _f(summary.get("peak_allocated_memory_gb"))
        ar_s = float(np.mean([float(r["target_generate_time_s"]) for r in rows]))
        meta[b] = {"n": len(rows), "gpu": gpu, "backend": "vdflash_fa", "ar_s": ar_s, "peak_vram_gib": vram_gib}

        for gspec in GLANCE_MODELS:
            ck = gspec["key"]
            pref = gspec["prefix"]
            for tree in (30, 63):
                for arm in ("Full", "Cut"):
                    aname = f"{pref}_{arm}_G{tree}"
                    ars = [r["arms"][aname] for r in rows]
                    effs = [
                        x
                        for a in ars
                        for x, ok in zip(a["effective_tokens_per_round"], a["valid_acceptance_rounds"])
                        if ok
                    ]
                    accs = [
                        x
                        for a in ars
                        for x, ok in zip(a["accepted_draft_tokens_per_round"], a["valid_acceptance_rounds"])
                        if ok
                    ]
                    rnd = len(effs)
                    tau_eff = sum(effs) / rnd if rnd else None
                    tau_prop = sum(accs) / rnd if rnd else None
                    cells[(ck, tree, b, arm)] = {
                        "tau_effective": tau_eff,
                        "tau_proposal": tau_prop,
                        "esr": float(np.mean([float(a["esr"]) for a in ars])),
                        "dsr": float(np.mean([float(a["dsr"]) for a in ars])),
                        "ar_s": ar_s,
                        "spec_s": float(np.mean([float(a["speculative_total_time_s"]) for a in ars])),
                        "prefill_s": float(np.mean([float(a["target_prefill_time_s"]) for a in ars])),
                        "draft_s": float(np.mean([float(a["draft_forward_time_s"]) for a in ars])),
                        "verify_s": float(np.mean([float(a["target_verifier_time_s"]) for a in ars])),
                        "kv_mib": float(np.mean([float(a["draft_kv_bytes_peak"]) for a in ars])) / (1024**2),
                        "mean_verify_len": float(np.mean([float(a["mean_verify_len"]) for a in ars])),
                        "slot1_hazard": sum(1 for x in accs if x == 0) / rnd if rnd else None,
                        "survival_slot3": sum(1 for x in accs if x >= 3) / rnd if rnd else None,
                        "parity": sum(1 for a in ars if a["parity"]) / len(ars),
                        "gpu": gpu,
                        "backend": "vdflash_fa",
                        "n": len(ars),
                        "peak_vram_gib": vram_gib,
                    }
                ct = _paired_arm_contrast(rows, f"{pref}_Cut_G{tree}", f"{pref}_Full_G{tree}", "tau_effective")
                deltas[(ck, tree, b)] = {"mean": ct["mean"], "lo": ct["lo"], "hi": ct["hi"]}

    return {"cells": cells, "deltas": deltas, "meta": meta}


def _plot_f1_cut_and_sweep(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        deltas = [m["cut_minus_full"][b]["mean"] for b in BUDGETS]
        axes[0].plot(
            bx, deltas, label=sp["short"], color=sp["color"],
            linestyle=sp["ls"], marker=sp["marker"], linewidth=2.1, markersize=6.5,
        )
    axes[0].axhline(0.0, color="#555555", linestyle=":", linewidth=1.1)
    axes[0].set_xticks(bx)
    axes[0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0].set_xlabel("Visual token budget (VDC50 SDPA)")
    axes[0].set_ylabel("Δτ_effective (Cut − Full)")
    axes[0].set_title("F1a · Phản ứng với Visual Cut qua 4 ngữ cảnh")
    axes[0].grid(alpha=0.25)

    arms = ["Full", "Ret75", "Ret50", "Ret25", "Ret10", "Cut", "Zero"]
    ax_x = np.arange(len(arms))
    for m in models:
        sp = m["spec"]
        vals = [m["sweep"][(25000, a)]["tau_effective"] for a in arms]
        axes[1].plot(
            ax_x, vals, label=sp["short"], color=sp["color"],
            linestyle=sp["ls"], marker=sp["marker"], linewidth=2.1, markersize=6.5,
        )
    axes[1].set_xticks(ax_x)
    axes[1].set_xticklabels(arms)
    axes[1].set_xlabel("Chế độ giữ visual tokens tại 25K (SDPA)")
    axes[1].set_ylabel("τ_effective")
    axes[1].set_title("F1b · Đường cong Visual Retention 7 chế độ tại 25K")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.2, ncol=2, loc="upper left", frameon=True)
    fig.suptitle("Nhóm 1A · Phản ứng Visual Cut & Đường cong Retention 25K trên 7 checkpoints", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F1_7ckpt_visual_cut_sweep")


def _plot_f2_long_context(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        full_vals = [m["sweep"][(b, "Full")]["tau_effective"] for b in BUDGETS]
        axes[0].plot(
            bx, full_vals, label=sp["short"], color=sp["color"],
            linestyle=sp["ls"], marker=sp["marker"], linewidth=2.1, markersize=6.0,
        )
    axes[0].set_xticks(bx)
    axes[0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0].set_xlabel("Visual token budget (Full SDPA)")
    axes[0].set_ylabel("τ_effective (Full)")
    axes[0].set_title("F2a · Suy giảm Full-context (400 → 25K)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.8, ncol=2, loc="lower left", frameon=True)

    names = [m["spec"]["short"] for m in models]
    ratios_13 = [m["sweep"][(13000, "Full")]["tau_effective"] / m["sweep"][(400, "Full")]["tau_effective"] for m in models]
    ratios_25 = [m["sweep"][(25000, "Full")]["tau_effective"] / m["sweep"][(400, "Full")]["tau_effective"] for m in models]
    y = np.arange(len(models))
    h = 0.36
    b1 = axes[1].barh(y - h / 2, ratios_13, height=h, label="13K / 400 (Full)", color="#4c78a8")
    b2 = axes[1].barh(y + h / 2, ratios_25, height=h, label="25K / 400 (Full)", color="#e45756")
    axes[1].axvline(1.0, color="#444444", linestyle=":", linewidth=1.1)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(names)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, 1.15)
    axes[1].set_xlabel("Tỷ lệ giữ τ_effective (1.0 = không sụp)")
    axes[1].set_title("F2b · Hệ số bền vững Full (13K & 25K / 400)")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(fontsize=8.0, loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[1].text(w + 0.012, bar.get_y() + bar.get_height() / 2, f"{w:.2f}×", va="center", fontsize=7.5)

    arms = ["Full", "Ret75", "Ret50", "Ret25", "Ret10", "Cut", "Zero"]
    mat = np.array([[m["sweep"][(25000, a)]["tau_effective"] for a in arms] for m in models])
    im = axes[2].imshow(mat, cmap="YlGnBu", aspect="auto", vmin=1.5, vmax=3.5)
    axes[2].set_xticks(np.arange(len(arms)))
    axes[2].set_xticklabels(arms, rotation=22)
    axes[2].set_yticks(y)
    axes[2].set_yticklabels([])
    axes[2].set_title("F2c · Ma trận τ_effective tại 25K SDPA (7×7)")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            axes[2].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.6, color="white" if v >= 2.75 else "#111111")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, label="τ_effective")

    fig.suptitle("Nhóm 1A · Độ sụp đổ Context Dài ở chế độ Full & Ma trận Retention tại 25K", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F2_7ckpt_long_context_collapse")


def _plot_f3_speedup_all_budgets(models: list[dict[str, Any]], fig_dir: Path) -> None:
    """Plot 2x2 End-to-End Speedup (ESR) across SDPA (400..25K) and vdflash_fa (13K, 25K)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))
    bx = np.arange(len(BUDGETS))

    for m in models:
        sp = m["spec"]
        axes[0, 0].plot(
            bx, [m["sweep"][(b, "Full")]["esr"] for b in BUDGETS],
            label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.0, markersize=6.0,
        )
        axes[0, 1].plot(
            bx, [m["sweep"][(b, "Cut")]["esr"] for b in BUDGETS],
            label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.0, markersize=6.0,
        )

    for ax, title in (
        (axes[0, 0], "F3a · Speedup SDPA ở Full (400/3K A4000; 13K/25K 3090|L4)"),
        (axes[0, 1], "F3b · Speedup SDPA ở Cut (400/3K A4000; 13K/25K 3090|L4)"),
    ):
        ax.axhline(1.0, color="#333333", linestyle=":", linewidth=1.1)
        ax.set_xticks(bx)
        ax.set_xticklabels(["400", "3K", "13K", "25K"])
        ax.set_xlabel("Visual token budget (SDPA)")
        ax.set_ylabel("ESR × (vs AR cùng phiên GPU)")
        ax.set_ylim(0.55, 1.92)
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0, 1].legend(fontsize=8.2, ncol=2, loc="upper right", frameon=True)

    y = np.arange(len(models))
    h = 0.25
    for col_idx, budget, title in (
        (0, 13000, "F3c · Speedup triển khai vdflash_fa tại 13K"),
        (1, 25000, "F3d · Speedup triển khai vdflash_fa tại 25K"),
    ):
        ax = axes[1, col_idx]
        labels = [f"{m['spec']['short']} ({_gpu_short(m['fa'][(budget, 'Full')]['gpu'])})" for m in models]
        for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#1f4e78"), ("Ret10", "#b45309"), ("Cut", "#b03a2e"))):
            vals = [m["fa"][(budget, arm)]["esr"] for m in models]
            bars = ax.barh(y + offset, vals, height=h, label=arm, color=col)
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 0.006, bar.get_y() + bar.get_height() / 2, f"{w:.3f}×", va="center", fontsize=7.2)
        ax.axvline(1.0, color="#333333", linestyle="--", linewidth=1.1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlim(0.72, 1.26)
        ax.set_xlabel("End-to-End Speedup Ratio (ESR × vs AR cùng phiên GPU)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
    axes[1, 0].legend(fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=True)
    axes[1, 1].legend(fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=True)

    fig.suptitle("Nhóm 1A & 1A-FA · Speedup Thực Đo (ESR ×) qua SDPA (400 → 25K) & vdflash_fa (13K, 25K)", fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    _save_fig(fig, fig_dir / "F3_7ckpt_speedup_all_budgets")


def _plot_f4_dsr_and_kv(models: list[dict[str, Any]], fig_dir: Path) -> None:
    """Plot DSR (13K/25K FA), 25K Draft KV Cache, and 25K FA latency breakdown where recorded."""
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.5))
    y = np.arange(len(models))
    h = 0.25

    ax0 = axes[0]
    labels = [f"{m['spec']['short']} ({_gpu_short(m['fa'][(25000, 'Full')]['gpu'])})" for m in models]
    for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#1f4e78"), ("Ret10", "#b45309"), ("Cut", "#b03a2e"))):
        vals = [m["fa"][(25000, arm)]["dsr"] for m in models]
        bars = ax0.barh(y + offset, vals, height=h, label=arm, color=col)
        for bar in bars:
            w = bar.get_width()
            ax0.text(w + 0.012, bar.get_y() + bar.get_height() / 2, f"{w:.2f}×", va="center", fontsize=7.2)
    ax0.axvline(1.0, color="#333333", linestyle="--", linewidth=1.1)
    ax0.set_yticks(y); ax0.set_yticklabels(labels)
    ax0.invert_yaxis(); ax0.set_xlim(0.45, 1.72)
    ax0.set_xlabel("DSR × (tốc độ riêng pha decode)")
    ax0.set_title("F4a · Decode Speedup DSR × (25K vdflash_fa)")
    ax0.grid(axis="x", alpha=0.25)
    ax0.legend(fontsize=8.2, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.09), frameon=True)

    ax1 = axes[1]
    for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#2b5c8f"), ("Ret10", "#d97706"), ("Cut", "#dc2626"))):
        kvs = [max(0.05, m["fa"][(25000, arm)]["kv_mib"]) for m in models]
        bars = ax1.barh(y + offset, kvs, height=h, label=arm, color=col)
        for bar in bars:
            w = bar.get_width()
            ax1.text(w * 1.06, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=7.2)
    ax1.set_xscale("log")
    ax1.set_yticks(y); ax1.set_yticklabels([])
    ax1.invert_yaxis(); ax1.set_xlim(0.1, 480)
    ax1.set_xlabel("Peak Draft KV Cache 25K (MiB, trục log)")
    ax1.set_title("F4b · Áp lực bộ nhớ Draft KV Cache 25K")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(fontsize=8.2, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.09), frameon=True)

    # F4c: Stacked latency breakdown for 25K vdflash_fa Full vs Cut (showing N/D bar gap cleanly where summary_only compacted timers)
    ax2 = axes[2]
    b_h = 0.34
    for offset, arm in ((-b_h / 2, "Full"), (b_h / 2, "Cut")):
        pref = np.array([m["fa"][(25000, arm)]["prefill_s"] or 0.0 for m in models])
        dft = np.array([m["fa"][(25000, arm)]["draft_s"] or 0.0 for m in models])
        ver = np.array([m["fa"][(25000, arm)]["verify_s"] or 0.0 for m in models])
        tot = np.array([m["fa"][(25000, arm)]["spec_s"] or 0.0 for m in models])
        has_bd = np.array([m["fa"][(25000, arm)]["prefill_s"] is not None for m in models])
        # For cells where sub-timers were compacted, plot gray total bar labeled summary-only
        p_only = np.where(has_bd, pref, 0.0)
        v_only = np.where(has_bd, ver, 0.0)
        d_only = np.where(has_bd, dft, 0.0)
        c_only = np.where(has_bd, 0.0, tot)
        ax2.barh(y + offset, p_only, height=b_h, color="#64748b", label="Prefill" if arm == "Full" else None)
        ax2.barh(y + offset, v_only, left=p_only, height=b_h, color="#3b82f6", label="Target Verify" if arm == "Full" else None)
        ax2.barh(y + offset, d_only, left=p_only + v_only, height=b_h, color="#ef4444", label="Draft Forward" if arm == "Full" else None)
        ax2.barh(y + offset, c_only, height=b_h, color="#cbd5e1", hatch="//", label="Tổng Spec (compacted)" if arm == "Full" else None)
        for i in range(len(models)):
            end_x = max(p_only[i] + v_only[i] + d_only[i], c_only[i])
            lbl = f"{arm}: {end_x:.2f}s"
            ax2.text(end_x + 0.35, y[i] + offset, lbl, va="center", fontsize=6.7)
    ax2.set_yticks(y); ax2.set_yticklabels([])
    ax2.invert_yaxis(); ax2.set_xlim(0, 31.5)
    ax2.set_xlabel("Thời gian/mẫu (s) ở 25K vdflash_fa (trên: Full, dưới: Cut)")
    ax2.set_title("F4c · Phân rã Latency 25K FA (Prefill / Verify / Draft)")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=7.3, ncol=2, loc="lower center", bbox_to_anchor=(0.48, 1.08), frameon=True)

    fig.suptitle("Nhóm 1A-FA · Decode Speedup (DSR ×), Draft KV Cache & Phân rã Latency 25K", fontsize=12.4, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F4_7ckpt_dsr_and_kv")


def _plot_f5_attention(models: list[dict[str, Any]], fig_dir: Path) -> None:
    """Group 1B: Attention visual flood across budgets, Full vs Zero comparison, and region shifts."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        vals = [100 * (m["attn"].get((b, "Full"), {}).get("visual_mass") or 0.0) for b in BUDGETS]
        axes[0, 0].plot(bx, vals, label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.1)
    axes[0, 0].set_xticks(bx); axes[0, 0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0, 0].set_xlabel("Visual token budget (Full)")
    axes[0, 0].set_ylabel("Visual Attention Mass (%)")
    axes[0, 0].set_title("F5a · Tỷ trọng Attention đổ vào Visual Tokens (Full, 400 → 25K)")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7.8, loc="upper left", ncol=2, frameon=True)

    # F5b: Visual mass in Full vs Zero at 25K
    y = np.arange(len(models))
    h = 0.35
    vm_full = [100 * (m["attn"].get((25000, "Full"), {}).get("visual_mass") or 0.0) for m in models]
    vm_zero = [100 * (m["attn"].get((25000, "Zero"), {}).get("visual_mass") or 0.0) for m in models]
    b1 = axes[0, 1].barh(y - h / 2, vm_full, height=h, label="25K Full (có visual)", color="#e45756")
    b2 = axes[0, 1].barh(y + h / 2, vm_zero, height=h, label="25K Zero (key giữ, val=0)", color="#f58518")
    axes[0, 1].set_yticks(y); axes[0, 1].set_yticklabels([m["spec"]["short"] for m in models])
    axes[0, 1].invert_yaxis(); axes[0, 1].set_xlim(0, 114)
    axes[0, 1].set_xlabel("Visual Attention Mass (%) tại 25K")
    axes[0, 1].set_title("F5b · Attention Sink vào vị trí Visual kể cả khi Zero=0")
    axes[0, 1].grid(axis="x", alpha=0.25)
    axes[0, 1].legend(fontsize=7.6, loc="upper right", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[0, 1].text(w + 0.9, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.4)

    # F5c (25K Full) & F5d (25K Cut) stacked regions
    for col_idx, cond, title in (
        (0, "Full", "F5c · Phân rã vùng Attention tại 25K Full"),
        (1, "Cut", "F5d · Phân rã vùng Attention tại 25K Cut (Visual = 0%)"),
    ):
        ax = axes[1, col_idx]
        vis = np.array([100 * (m["attn"].get((25000, cond), {}).get("visual_mass") or 0.0) for m in models])
        q = np.array([100 * (m["attn"].get((25000, cond), {}).get("question_mass") or 0.0) for m in models])
        gen = np.array([100 * (m["attn"].get((25000, cond), {}).get("generated_target_mass") or 0.0) for m in models])
        cur = np.array([100 * (m["attn"].get((25000, cond), {}).get("current_draft_mass") or 0.0) for m in models])
        rest = np.clip(100.0 - vis - q - gen - cur, 0.0, 100.0)
        ax.barh(y, vis, label="Visual tokens", color="#e45756")
        ax.barh(y, q, left=vis, label="Question", color="#f58518")
        ax.barh(y, gen, left=vis + q, label="Generated target", color="#54a24b")
        ax.barh(y, cur, left=vis + q + gen, label="Current draft", color="#4c78a8")
        ax.barh(y, rest, left=vis + q + gen + cur, label="System/Cached/Other", color="#bab0ac")
        ax.set_yticks(y); ax.set_yticklabels([m["spec"]["short"] for m in models] if col_idx == 0 else [])
        ax.invert_yaxis(); ax.set_xlim(0, 100)
        ax.set_xlabel(f"Phân bổ Attention Mass (%) tại 25K {cond}")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
    axes[1, 0].legend(fontsize=8.2, ncol=5, loc="upper center", bbox_to_anchor=(1.08, -0.15), frameon=True)

    fig.suptitle("Nhóm 1B · VisualCut & Cơ chế Attention Sink (400 → 25K, Full / Zero / Cut)", fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    _save_fig(fig, fig_dir / "F5_7ckpt_attention_sinks")


def _plot_f6_replay(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.8))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        axes[0, 0].plot(bx, [m["replay"][b]["jsd"] for b in BUDGETS], label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.0)
        axes[0, 1].plot(bx, [100 * m["replay"][b]["top1_changed"] for b in BUDGETS], label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.0)
        axes[1, 0].plot(bx, [100 * m["replay"][b]["delta_hit"] for b in BUDGETS], label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.0)

    axes[0, 0].set_xticks(bx); axes[0, 0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0, 0].set_xlabel("Budget"); axes[0, 0].set_ylabel("JSD(Full || Cut) [bits]")
    axes[0, 0].set_title("F6a · Phân kỳ phân phối toàn vocab (JSD bits)")
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].set_xticks(bx); axes[0, 1].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0, 1].set_xlabel("Budget"); axes[0, 1].set_ylabel("Top-1 Changed (%)")
    axes[0, 1].set_title("F6b · Tỷ lệ đổi Top-1 token khi Cut vs Full")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend(fontsize=7.8, loc="upper left", ncol=2, frameon=True)

    axes[1, 0].axhline(0.0, color="#444444", linestyle=":", linewidth=1.0)
    axes[1, 0].set_xticks(bx); axes[1, 0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[1, 0].set_xlabel("Budget"); axes[1, 0].set_ylabel("ΔHit@1 (Cut − Full) [điểm %]")
    axes[1, 0].set_title("F6c · Mức cải thiện Hit@1 khi Cut")
    axes[1, 0].grid(alpha=0.25)

    y = np.arange(len(models))
    h = 0.36
    full25 = [100 * m["replay"][25000]["hit_full"] for m in models]
    cut25 = [100 * m["replay"][25000]["hit_cut"] for m in models]
    b1 = axes[1, 1].barh(y - h / 2, full25, height=h, label="25K Full Hit@1", color="#5b9bd5")
    b2 = axes[1, 1].barh(y + h / 2, cut25, height=h, label="25K Cut Hit@1", color="#b03a2e")
    axes[1, 1].set_yticks(y); axes[1, 1].set_yticklabels([m["spec"]["short"] for m in models])
    axes[1, 1].invert_yaxis(); axes[1, 1].set_xlim(0, 72)
    axes[1, 1].set_xlabel("Target Hit@1 (%) tại Replay 25K")
    axes[1, 1].set_title("F6d · Hit@1 tuyệt đối Full vs Cut ở 25K")
    axes[1, 1].grid(axis="x", alpha=0.25)
    axes[1, 1].legend(fontsize=8.2, loc="upper right", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[1, 1].text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.5)
    fig.suptitle("Nhóm 2 · Fixed-Trajectory Replay (Full vs Cut, 400 → 25K)", fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F6_7ckpt_replay_mechanics")


def _plot_f7_heldout(models: list[dict[str, Any]], fig_dir: Path) -> None:
    """Plot 2x3 Held-out comparison: tau_effective (top) and ESR speedup (bottom)."""
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.9))
    datasets = (("videochair", "VideoChair (N=100)"), ("vidhalluc", "VidHalluc (N=100)"), ("mvbench", "MVBench (N=500)"))
    y = np.arange(len(models))
    h = 0.25
    for idx, (ds, title) in enumerate(datasets):
        labels = [f"{m['spec']['short']} ({_gpu_short(m['heldout'][(ds, 'Full')]['gpu'])})" for m in models]

        ax_t = axes[0, idx]
        for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#1f4e78"), ("Ret10", "#d97706"), ("Cut", "#b03a2e"))):
            vals = [m["heldout"][(ds, arm)]["tau_effective"] for m in models]
            bars = ax_t.barh(y + offset, vals, height=h, label=arm, color=col)
            for bar in bars:
                w = bar.get_width()
                ax_t.text(w + 0.05, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=6.9)
        ax_t.set_yticks(y)
        ax_t.set_yticklabels([m["spec"]["short"] for m in models] if idx == 0 else [])
        ax_t.invert_yaxis(); ax_t.set_xlim(0, 4.95)
        ax_t.set_xlabel("τ_effective (SDPA)")
        ax_t.set_title(f"{title} · τ_effective")
        ax_t.grid(axis="x", alpha=0.25)

        ax_s = axes[1, idx]
        for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#1f4e78"), ("Ret10", "#d97706"), ("Cut", "#b03a2e"))):
            vals = [m["heldout"][(ds, arm)]["esr"] for m in models]
            bars = ax_s.barh(y + offset, vals, height=h, label=arm, color=col)
            for bar in bars:
                w = bar.get_width()
                ax_s.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.2f}×", va="center", fontsize=6.9)
        ax_s.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0)
        ax_s.set_yticks(y)
        ax_s.set_yticklabels(labels if idx == 0 else [])
        ax_s.invert_yaxis(); ax_s.set_xlim(0.75, 2.02)
        ax_s.set_xlabel("ESR × (vs AR cùng phiên GPU)")
        ax_s.set_title(f"{title} · Speedup ESR ×")
        ax_s.grid(axis="x", alpha=0.25)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, fontsize=9.0, frameon=True)
    fig.suptitle("Nhóm 3 · Held-out: τ_effective & Speedup End-to-End ESR × (SDPA)", fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save_fig(fig, fig_dir / "F7_7ckpt_heldout_tau_speed")


def _plot_f8_heldout_quality_parity(models: list[dict[str, Any]], fig_dir: Path) -> None:
    """Group 3 continued: DSR speedup, Greedy Parity (%), and Task Quality Delta across datasets."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4))
    datasets = (("videochair", "VideoChair"), ("vidhalluc", "VidHalluc"), ("mvbench", "MVBench"))
    y = np.arange(len(models))
    h = 0.25

    # F8a: DSR on VideoChair & VidHalluc & MVBench (Full vs Cut avg or VideoChair/VidHalluc Full/Ret10/Cut)
    for offset, (ds, col, lbl) in zip((-h, 0.0, h), (("videochair", "#2b5c8f", "VideoChair Cut"), ("vidhalluc", "#059669", "VidHalluc Cut"), ("mvbench", "#9333ea", "MVBench Cut"))):
        vals = [m["heldout"][(ds, "Cut")]["dsr"] or 0.0 for m in models]
        bars = axes[0].barh(y + offset, vals, height=h, label=lbl, color=col)
        for bar in bars:
            w = bar.get_width()
            axes[0].text(w + 0.02, bar.get_y() + bar.get_height() / 2, f"{w:.2f}×", va="center", fontsize=7.0)
    axes[0].axvline(1.0, color="#333333", linestyle="--", linewidth=1.0)
    axes[0].set_yticks(y); axes[0].set_yticklabels([m["spec"]["short"] for m in models])
    axes[0].invert_yaxis(); axes[0].set_xlim(0.6, 2.75)
    axes[0].set_xlabel("DSR × (tốc độ pha decode, arm Cut)")
    axes[0].set_title("F8a · Decode Speedup Held-out (Cut)")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True)

    # F8b: Output Parity (%) across 3 datasets (Full & Cut mean / range shown cleanly with Ret10)
    for offset, (ds, col, lbl) in zip((-h, 0.0, h), (("videochair", "#dc2626", "VideoChair (128 tok)"), ("vidhalluc", "#d97706", "VidHalluc (yes/no)"), ("mvbench", "#1f77b4", "MVBench (MCQ)"))):
        vals = [100 * (m["heldout"][(ds, "Cut")]["parity"] or 0.0) for m in models]
        bars = axes[1].barh(y + offset, vals, height=h, label=lbl, color=col)
        for bar in bars:
            w = bar.get_width()
            axes[1].text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.0f}%", va="center", fontsize=7.0)
    axes[1].set_yticks(y); axes[1].set_yticklabels([])
    axes[1].invert_yaxis(); axes[1].set_xlim(0, 114)
    axes[1].set_xlabel("Greedy Token Parity với AR (%) · arm Cut")
    axes[1].set_title("F8b · Bảo toàn chuỗi Output Parity (%)")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True)

    # F8c: VideoChair gt_object_recall (AR vs Spec Full/Cut) and VidHalluc/MVBench zero delta callout
    for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#1f4e78"), ("Ret10", "#d97706"), ("Cut", "#b03a2e"))):
        vals = []
        has_v = []
        for m in models:
            q = m["quality"].get(("videochair", arm))
            if q and q.get("delta") is not None:
                vals.append(100.0 * q["delta"])
                has_v.append(True)
            else:
                vals.append(0.0)
                has_v.append(False)
        bars = axes[2].barh(y + offset, vals, height=h, label=arm, color=col)
        for bar, hv in zip(bars, has_v):
            w = bar.get_width()
            txt = f"{w:+.2f}" if hv else "N/D"
            x_pos = w + 0.02 if w >= 0 else w - 0.16
            axes[2].text(x_pos, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=6.9)
    axes[2].axvline(0.0, color="#333333", linestyle="-", linewidth=1.0)
    axes[2].set_yticks(y); axes[2].set_yticklabels([])
    axes[2].invert_yaxis(); axes[2].set_xlim(-0.70, 0.45)
    axes[2].set_xlabel("Δ gt_object_recall (Spec − AR) [điểm %]")
    axes[2].set_title("F8c · Sai khác Recall trên VideoChair (ΔAcc=0 ở VH/MVB)")
    axes[2].grid(axis="x", alpha=0.25)
    axes[2].legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True)

    fig.suptitle("Nhóm 3 (tiếp) · Decode Speedup, Output Parity & Sai khác Chất lượng Held-out", fontsize=12.4, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    _save_fig(fig, fig_dir / "F8_7ckpt_heldout_quality_parity")


def _plot_f9_s1_slots(models: list[dict[str, Any]], fig_dir: Path) -> None:
    """Insight S1: Slot-1 rejection hazard & Prefix survival curves at 25K (Replay & Free decode)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4))
    y = np.arange(len(models))
    h = 0.35

    # F9a: Slot-1 Replay Hazard (%) Full vs Cut
    h_full = [100 * (m["replay_slots_25k"]["Full"][0]["hazard"] or 0.0) for m in models]
    h_cut = [100 * (m["replay_slots_25k"]["Cut"][0]["hazard"] or 0.0) for m in models]
    b1 = axes[0].barh(y - h / 2, h_full, height=h, label="25K Full", color="#e45756")
    b2 = axes[0].barh(y + h / 2, h_cut, height=h, label="25K Cut", color="#2b5c8f")
    axes[0].set_yticks(y); axes[0].set_yticklabels([m["spec"]["short"] for m in models])
    axes[0].invert_yaxis(); axes[0].set_xlim(0, 96)
    axes[0].set_xlabel("Slot-1 First-Rejection Hazard (%) · Replay 25K")
    axes[0].set_title("S1a · Tỷ lệ trượt ngay Slot 1 (Replay 25K)")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].legend(fontsize=8.0, loc="lower right", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[0].text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.3)

    # F9b: Replay Prefix Survival curves (slots 1..6) for Full (left dashed? no Full dotted vs Cut solid - wait use color per model, compare Full vs Cut on F9b and F9c!)
    for m in models:
        sp = m["spec"]
        pts_full = [r for r in m["replay_slots_25k"]["Full"] if r["slot"] <= 6 and r["survival"] is not None]
        axes[1].plot(
            [r["slot"] for r in pts_full], [100 * r["survival"] for r in pts_full],
            label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=1.9, markersize=5.5,
        )
    axes[1].set_xticks(range(1, 7))
    axes[1].set_xlabel("Vị trí Slot (Replay 25K · Full)")
    axes[1].set_ylabel("Prefix Survival (%)")
    axes[1].set_ylim(-2, 75)
    axes[1].set_title("S1b · Tỷ lệ sống sót prefix ở 25K Full (Replay)")
    axes[1].grid(alpha=0.25)

    for m in models:
        sp = m["spec"]
        pts_cut = [r for r in m["replay_slots_25k"]["Cut"] if r["slot"] <= 6 and r["survival"] is not None]
        axes[2].plot(
            [r["slot"] for r in pts_cut], [100 * r["survival"] for r in pts_cut],
            label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=1.9, markersize=5.5,
        )
    axes[2].set_xticks(range(1, 7))
    axes[2].set_xlabel("Vị trí Slot (Replay 25K · Cut)")
    axes[2].set_ylabel("Prefix Survival (%)")
    axes[2].set_ylim(-2, 75)
    axes[2].set_title("S1c · Tỷ lệ sống sót prefix khi Cut ở 25K (Replay)")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=7.8, loc="upper right", frameon=True)

    fig.suptitle("Insight S1 · Rủi ro trượt tại Slot 1 & Đường cong Sống sót Prefix (Replay 25K: Full vs Cut)", fontsize=12.4, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F9_7ckpt_s1_slot_survival")


def _plot_f10_s2_s3_dynamics(models: list[dict[str, Any]], fig_dir: Path) -> None:
    """Insight S2 (output thirds tau_eff + zero-accept fraction) & S3 (Full -> Zero -> Cut delta)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4))

    # F10a: Output thirds Full vs Cut tau_effective at 25K (for checkpoints with data)
    tx = np.array([1, 2, 3])
    for m in models:
        sp = m["spec"]
        fvals = [m["thirds_25k"].get(("Full", t), {}).get("tau_effective") for t in (1, 2, 3)]
        cvals = [m["thirds_25k"].get(("Cut", t), {}).get("tau_effective") for t in (1, 2, 3)]
        if all(v is not None for v in fvals):
            axes[0].plot(tx - 0.05, fvals, color=sp["color"], linestyle=":", marker=sp["marker"], linewidth=1.7, markersize=5.5, label=f"{sp['short']} Full")
        if all(v is not None for v in cvals):
            axes[0].plot(tx + 0.05, cvals, color=sp["color"], linestyle="-", marker=sp["marker"], linewidth=2.0, markersize=5.5, label=f"{sp['short']} Cut")
    axes[0].set_xticks(tx); axes[0].set_xticklabels(["Đầu (1/3)", "Giữa (2/3)", "Cuối (3/3)"])
    axes[0].set_ylabel("τ_effective tại 25K SDPA")
    axes[0].set_title("S2a · τ_effective theo tiến trình câu (chấm: Full, liền: Cut)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=6.5, ncol=2, loc="center left", bbox_to_anchor=(0.01, 0.56), frameon=True)

    # F10b: Mean empty-round (zero accepted draft) fraction across output thirds at 25K
    empty_models = [m for m in models if all(m["thirds_25k"].get((arm, t), {}).get("empty_frac") is not None for arm in ("Full", "Cut") for t in (1, 2, 3))]
    ey = np.arange(len(empty_models))
    eh = 0.35
    ef_vals = [100 * float(np.mean([m["thirds_25k"][("Full", t)]["empty_frac"] for t in (1, 2, 3)])) for m in empty_models]
    ec_vals = [100 * float(np.mean([m["thirds_25k"][("Cut", t)]["empty_frac"] for t in (1, 2, 3)])) for m in empty_models]
    b1 = axes[1].barh(ey - eh / 2, ef_vals, height=eh, label="25K Full", color="#e45756")
    b2 = axes[1].barh(ey + eh / 2, ec_vals, height=eh, label="25K Cut", color="#2b5c8f")
    axes[1].set_yticks(ey); axes[1].set_yticklabels([m["spec"]["short"] for m in empty_models])
    axes[1].invert_yaxis(); axes[1].set_xlim(0, 66)
    axes[1].set_xlabel("Tỷ lệ vòng chấp nhận 0 token draft (%)")
    axes[1].set_title("S2b · Vòng 0-accept trung bình 3 đoạn (Free Decode 25K)")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(fontsize=8.0, loc="upper right", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[1].text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.3)

    # F10c: S3 Full -> Zero -> Cut decomposition at 25K
    y = np.arange(len(models))
    h = 0.35
    dzf = [m["sweep"][(25000, "Zero")]["tau_effective"] - m["sweep"][(25000, "Full")]["tau_effective"] for m in models]
    dcz = [m["sweep"][(25000, "Cut")]["tau_effective"] - m["sweep"][(25000, "Zero")]["tau_effective"] for m in models]
    b_zf = axes[2].barh(y - h / 2, dzf, height=h, label="Δ(Zero − Full): triệt feature", color="#f58518")
    b_cz = axes[2].barh(y + h / 2, dcz, height=h, label="Δ(Cut − Zero): xóa vị trí RoPE", color="#54a24b")
    axes[2].axvline(0.0, color="#333333", linestyle="-", linewidth=1.0)
    axes[2].set_yticks(y); axes[2].set_yticklabels([m["spec"]["short"] for m in models])
    axes[2].invert_yaxis(); axes[2].set_xlim(-0.35, 1.50)
    axes[2].set_xlabel("Độ thay đổi τ_effective tại 25K SDPA")
    axes[2].set_title("S3 · Bóc tách Feature vs Vị trí (Zero−Full & Cut−Zero)")
    axes[2].grid(axis="x", alpha=0.25)
    axes[2].legend(fontsize=7.6, loc="upper right", frameon=True)
    for bars in (b_zf, b_cz):
        for bar in bars:
            w = bar.get_width()
            xp = w + 0.02 if w >= 0 else w - 0.14
            axes[2].text(xp, bar.get_y() + bar.get_height() / 2, f"{w:+.2f}", va="center", fontsize=7.2)

    fig.suptitle("Insight S2 & S3 · Tiến trình đầu ra 3 phần & Bóc tách Feature vs Vị trí Visual (25K)", fontsize=12.4, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F10_7ckpt_s2_s3_dynamics")


def _plot_f0_architecture_and_training(fig_dir: Path) -> None:
    """Draw handover architectural & training blueprint for all 7 checkpoints (F0)."""
    from matplotlib.patches import FancyBboxPatch

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.0, 8.8), gridspec_kw={"width_ratios": [1.05, 1.18]})

    # Left Panel: Architectural archetypes & inference verification topology
    ax_l.set_xlim(-0.2, 10.8)
    ax_l.set_ylim(0, 10)
    ax_l.axis("off")
    ax_l.set_title("F0a · 3 Họ Kiến trúc Drafter & Cơ chế Suy luận trên Target Qwen2.5-VL-3B (36 tầng)", fontsize=10.4, fontweight="bold", pad=8)

    def _box(ax, x, y, w, h, title, body, fc="#f8fafc", ec="#334e68", title_c="#102a43", lw=1.4, fs_t=8.2, fs_b=6.7, align="left"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.15", facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=fs_t, fontweight="bold", color=title_c, zorder=4)
        bx = x + w / 2 if align == "center" else x + 0.16
        ax.text(bx, y + h - 0.50, body, ha=align, va="top", fontsize=fs_b, color="#243b53", linespacing=1.30, zorder=4)

    # Target box at top
    _box(
        ax_l, 0.0, 8.30, 10.60, 1.40,
        "TARGET ĐÓNG BĂNG · Qwen/Qwen2.5-VL-3B-Instruct (36L, d=2048, vocab=151,936, bf16)",
        "Xử lý đầy đủ Visual Tokens (400 / 3K / 13K / 25K) + Text · Cung cấp Hidden States cho Drafter & Verify song song (SDPA / vdflash_fa)\nTrong Cut / Ret10: CHỈ Drafter bị cắt hoặc lọc KV thị giác (temporal_spatial); Target luôn giữ 100% ngữ cảnh gốc.",
        fc="#e6eff8", ec="#1f4e78", lw=1.8, fs_t=7.3, fs_b=6.5, align="center",
    )

    # Archetype 1: DFlash (4 checkpoints)
    _box(
        ax_l, 0.55, 4.95, 10.05, 2.80,
        "HỌ 1 · BLOCK-DIFFUSION 1-PASS (4 DFlash: 3L · 16Q/2KV GQA · 252.20M · Block=16 · M-RoPE)",
        "• Balanced: Tap [1, 9, 17, 25, 33] -> Shared FC (10,240->2,048) · P1 ShareGPT-68K -> P2 LLaVA-68K (step 6375).\n"
        "• Sparrow-E2: Modality-Specific — Text [26..34] (FC) | Visual [13..21] Fixed-Mean (0 param thêm) · P2 step 6372.\n"
        "• Visual-10% Self-Distill: Khởi tạo từ Balanced, post-train 1,593 mẫu @ 10% vis (148 steps, dual CE + 0.5*KL Full).\n"
        "• Sparrow-Smatched: Tap [1..33] + IVSB tầng 17 + Recursive 1 bước (P2 step 6372) -> Cut/Ret10 mạnh ở context dài.\n"
        "=> 1-pass (~0.37–0.50s tại 25K L4): Verify Block=16 tuyến tính (Native) HOẶC gắn cây GLANCE N=30 / 63 (TM).",
        fc="#eef7ff", ec="#1f77b4", title_c="#145388", lw=1.6, fs_t=7.0, fs_b=6.45,
    )

    # Archetype 2: DSpark
    _box(
        ax_l, 0.55, 2.95, 10.05, 1.55,
        "HỌ 2 · BLOCK-DIFFUSION + MARKOV (DSpark Balanced: 3L · 16Q/2KV · 329.99M · Block=7)",
        "• Tap [1..33] qua DSpark Projector -> Markov Head (rank=256, phụ thuộc token kề trước) + Confidence Head (alpha=1.0).\n"
        "• Train P2 LLaVA-68K step 6372 (CE + L1 + Confidence). Có cấu trúc Markov tuần tự cục bộ => Không gắn GLANCE (TM = N/A).",
        fc="#f9f3ef", ec="#8c564b", title_c="#5e362e", lw=1.5, fs_t=7.0, fs_b=6.45,
    )

    # Archetype 3: EAGLE-2 Tree Draft (MSD-d1 & Sparrow-Paper)
    _box(
        ax_l, 0.55, 0.25, 10.05, 2.25,
        "HỌ 3 · EAGLE-2 AR TREE-DRAFT (2 Tree-Draft: 1L · AR 3–5 bước/vòng · 1D RoPE)",
        "• MSD-Qwen2.5VL-3B-d1: 1L GQA (16Q/2KV, 85.47M non-emb), fc([e; h_last]), rope=1d · Curriculum 40 ep (20 text + 20 vis).\n"
        "  Dựng cây depth=5, top_k=10, max=59 nút (Draft 25K L4: 1.50s Cut / 4.24s Full) · Draft KV nhẹ (24.3 MiB -> 0.17 MiB).\n"
        "• Sparrow-Qwen2.5-VL-3B: 1L MHA (16Q/16KV, 92.81M non-emb, 8x KV MSD), IVSB tầng 18 + MTP=1 (20 ep P1 + 20 ep P2).\n"
        "  Dựng cây depth=3, top_k=8, max=30 nút (Draft 25K L4: 0.77s Cut / 1.93s Full) · Draft KV nặng (194.1 MiB -> 1.32 MiB).",
        fc="#fff5ec", ec="#d95f02", title_c="#9a3412", lw=1.6, fs_t=7.0, fs_b=6.4,
    )

    # Clean orthogonal bus in left margin gutter (never crossing boxes or text)
    bus_x = 0.18
    ax_l.plot([bus_x, bus_x], [1.35, 8.20], color="#334e68", linewidth=1.6, zorder=1)
    for y_dst, c_dst in ((6.35, "#1f77b4"), (3.72, "#8c564b"), (1.35, "#d95f02")):
        ax_l.annotate("", xy=(0.45, y_dst), xytext=(bus_x, y_dst), arrowprops=dict(arrowstyle="-|>", color=c_dst, lw=1.6, mutation_scale=12), zorder=2)

    # Right Panel: Target Layer Tap Map (0..35) + Param & KV Head Specs
    ax_r.set_title("F0b · Bản đồ Trích xuất Tầng Target (0..35), Số KV Heads & Quy mô Train", fontsize=10.6, fontweight="bold", pad=8)
    ck_map = {sp["key"]: sp for sp in CHECKPOINTS}
    colors_by_key = {k: v["color"] for k, v in ck_map.items()}
    y_pos = np.arange(len(CHECKPOINT_PROFILES))

    for idx_p, prof in enumerate(CHECKPOINT_PROFILES):
        # Background decoder rail 0..35
        ax_r.plot([0, 35], [idx_p, idx_p], color="#d9e2ec", linewidth=4.0, zorder=1, solid_capstyle="round")
        c_main = colors_by_key[prof["key"]]
        if prof["key"] == "DFlash_Sparrow_E2":
            ax_r.scatter(prof["visual_layers"], [idx_p - 0.14] * len(prof["visual_layers"]), color="#2ca02c", marker="s", s=55, zorder=4)
            ax_r.scatter(prof["text_layers"], [idx_p + 0.14] * len(prof["text_layers"]), color="#1f77b4", marker="o", s=55, zorder=4)
        else:
            taps = prof["text_layers"]
            ax_r.scatter(taps, [idx_p] * len(taps), color=c_main, marker="o", s=62, zorder=4)
        if prof["ivsb_layer"] is not None:
            ax_r.scatter([prof["ivsb_layer"]], [idx_p], color="#f59e0b", edgecolor="#111827", marker="*", s=165, zorder=6)

        badge = f"{prof['draft_layers']}L · {prof['heads'].split()[0]}/{prof['heads'].split()[2]} · {prof['params_non_emb']} | {prof['step_or_epoch']}"
        ax_r.text(36.4, idx_p, badge, va="center", ha="left", fontsize=7.5, color="#102a43", fontweight="medium")

    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels([p["short"] for p in CHECKPOINT_PROFILES], fontsize=8.8, fontweight="bold")
    ax_r.set_ylim(len(CHECKPOINT_PROFILES) - 0.35, -1.05)
    ax_r.set_xlim(-1.2, 65.0)
    ax_r.set_xticks([0, 9, 17, 25, 35])
    ax_r.set_xticklabels(["L0", "L9", "L17/18\n(Mid)", "L25", "L35\n(Last)"], fontsize=8.0)
    ax_r.set_xlabel("Chỉ số tầng Decoder của Qwen2.5-VL-3B-Instruct (từ nông L0 đến sâu L35)", fontsize=8.6)
    ax_r.axvline(17.5, color="#f59e0b", linestyle="--", alpha=0.45, linewidth=1.0)
    ax_r.grid(axis="x", alpha=0.22)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)

    from matplotlib.lines import Line2D
    leg_elems = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4", markersize=7.5, label="Tap chung / Text tap"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#2ca02c", markersize=7.5, label="Visual tap riêng (E2 Fixed-Mean)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#f59e0b", markeredgecolor="#111827", markersize=11.0, label="IVSB Layer (Smatched L17 / Sparrow L18)"),
    ]
    ax_r.legend(handles=leg_elems, fontsize=7.5, loc="upper center", ncol=3, frameon=True)

    fig.suptitle("Hồ sơ Kiến trúc, Chọn Tầng & Huấn luyện 7 Candidate Checkpoints (Tài liệu Chuyển giao)", fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F0_7ckpt_architecture_and_training")


def _plot_f11_tree_matched_glance(
    models: list[dict[str, Any]], glance_data: dict[str, Any], fig_dir: Path
) -> None:
    """Plot fair Tree-Matched comparison: 4 DFlash + GLANCE (N=30, N=63) vs Sparrow-Paper & MSD-d1."""
    by_key = {m["spec"]["key"]: m for m in models}
    gcells = glance_data["cells"]
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6))
    bx = np.arange(len(BUDGETS))
    xlabs = ["400", "3K", "13K", "25K"]

    # F11a: GLANCE N=30 vs Sparrow-Paper (max_nodes=30) tau_effective across budgets
    ax = axes[0, 0]
    sp_m = by_key["sparrow_3b"]
    sp_full = [sp_m["sweep"][(b, "Full")]["tau_effective"] for b in BUDGETS]
    sp_cut = [sp_m["sweep"][(b, "Cut")]["tau_effective"] for b in BUDGETS]
    ax.plot(bx, sp_full, color="#ff7f0e", linestyle="-", marker="X", linewidth=2.5, markersize=8.0, label="Sparrow-Paper Full (max=30)")
    ax.plot(bx, sp_cut, color="#ff7f0e", linestyle="--", marker="X", linewidth=2.5, markersize=8.0, alpha=0.85, label="Sparrow-Paper Cut (max=30)")
    for gspec in GLANCE_MODELS:
        ck = gspec["key"]
        gf = [gcells[(ck, 30, b, "Full")]["tau_effective"] for b in BUDGETS]
        gc = [gcells[(ck, 30, b, "Cut")]["tau_effective"] for b in BUDGETS]
        ax.plot(bx, gf, color=gspec["color"], linestyle="-", marker="o", linewidth=1.7, markersize=5.0, label=f"{gspec['short']} G30 Full")
        ax.plot(bx, gc, color=gspec["color"], linestyle="--", marker="o", linewidth=1.7, markersize=5.0, alpha=0.82, label=f"{gspec['short']} G30 Cut")
    ax.set_xticks(bx); ax.set_xticklabels(xlabs)
    ax.set_ylim(1.4, 4.15)
    ax.set_ylabel("τ_effective (tokens/vòng)")
    ax.set_title("F11a · Tree-Matched GLANCE N=30 vs Sparrow-Paper (max=30)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.6, ncol=2, loc="lower left", frameon=True)

    # F11b: GLANCE N=63 vs MSD-d1 (max_nodes=59) tau_effective across budgets
    ax = axes[0, 1]
    msd_m = by_key["msd_d1"]
    msd_full = [msd_m["sweep"][(b, "Full")]["tau_effective"] for b in BUDGETS]
    msd_cut = [msd_m["sweep"][(b, "Cut")]["tau_effective"] for b in BUDGETS]
    ax.plot(bx, msd_full, color="#d62728", linestyle="-", marker="*", linewidth=2.6, markersize=9.0, label="MSD-d1 Full (max=59)")
    ax.plot(bx, msd_cut, color="#d62728", linestyle="--", marker="*", linewidth=2.6, markersize=9.0, alpha=0.85, label="MSD-d1 Cut (max=59)")
    for gspec in GLANCE_MODELS:
        ck = gspec["key"]
        gf = [gcells[(ck, 63, b, "Full")]["tau_effective"] for b in BUDGETS]
        gc = [gcells[(ck, 63, b, "Cut")]["tau_effective"] for b in BUDGETS]
        ax.plot(bx, gf, color=gspec["color"], linestyle="-", marker="s", linewidth=1.7, markersize=5.0, label=f"{gspec['short']} G63 Full")
        ax.plot(bx, gc, color=gspec["color"], linestyle="--", marker="s", linewidth=1.7, markersize=5.0, alpha=0.82, label=f"{gspec['short']} G63 Cut")
    ax.set_xticks(bx); ax.set_xticklabels(xlabs)
    ax.set_ylim(1.4, 4.15)
    ax.set_ylabel("τ_effective (tokens/vòng)")
    ax.set_title("F11b · Tree-Matched GLANCE N=63 vs MSD-d1 (max=59)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.6, ncol=2, loc="lower left", frameon=True)

    # F11c: Equal-GPU (NVIDIA L4, vdflash_fa) End-to-End Speedup ESR at 13K & 25K
    ax = axes[1, 0]
    cmp_entries: list[tuple[str, float, float, float, float, str]] = []
    # 4 DFlash G63 best (Full or Cut) + 4 DFlash G30 best, plus Sparrow Cut & MSD Cut on L4 vdflash_fa
    for gspec in GLANCE_MODELS:
        ck = gspec["key"]
        best13_g63 = max(("Full", "Cut"), key=lambda a: gcells[(ck, 63, 13000, a)]["esr"])
        best25_g63 = max(("Full", "Cut"), key=lambda a: gcells[(ck, 63, 25000, a)]["esr"])
        c13 = gcells[(ck, 63, 13000, best13_g63)]
        c25 = gcells[(ck, 63, 25000, best25_g63)]
        cmp_entries.append((f"{gspec['short']} G63\n({best13_g63}/{best25_g63})", c13["esr"], c25["esr"], c13["dsr"], c25["dsr"], gspec["color"]))
        best13_g30 = max(("Full", "Cut"), key=lambda a: gcells[(ck, 30, 13000, a)]["esr"])
        best25_g30 = max(("Full", "Cut"), key=lambda a: gcells[(ck, 30, 25000, a)]["esr"])
        c13_30 = gcells[(ck, 30, 13000, best13_g30)]
        c25_30 = gcells[(ck, 30, 25000, best25_g30)]
        cmp_entries.append((f"{gspec['short']} G30\n({best13_g30}/{best25_g30})", c13_30["esr"], c25_30["esr"], c13_30["dsr"], c25_30["dsr"], gspec["color"]))
    cmp_entries.append(("Sparrow-Paper\nCut (max=30)", sp_m["fa"][(13000, "Cut")]["esr"], sp_m["fa"][(25000, "Cut")]["esr"], sp_m["fa"][(13000, "Cut")]["dsr"], sp_m["fa"][(25000, "Cut")]["dsr"], "#ff7f0e"))
    cmp_entries.append(("MSD-d1\nCut (max=59)", msd_m["fa"][(13000, "Cut")]["esr"], msd_m["fa"][(25000, "Cut")]["esr"], msd_m["fa"][(13000, "Cut")]["dsr"], msd_m["fa"][(25000, "Cut")]["dsr"], "#d62728"))

    cy = np.arange(len(cmp_entries))
    ch = 0.36
    esr13 = [e[1] for e in cmp_entries]
    esr25 = [e[2] for e in cmp_entries]
    b1 = ax.barh(cy - ch / 2, esr13, height=ch, label="13K L4 FA", color="#2b5c8f")
    b2 = ax.barh(cy + ch / 2, esr25, height=ch, label="25K L4 FA", color="#f28e2b")
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_yticks(cy); ax.set_yticklabels([e[0] for e in cmp_entries], fontsize=7.6)
    ax.invert_yaxis(); ax.set_xlim(0.95, 1.33)
    ax.set_xlabel("End-to-End Speedup (ESR ×, cao hơn là nhanh hơn)")
    ax.set_title("F11c · Đối chiếu công bằng cùng GPU NVIDIA L4 (vdflash_fa): ESR ×")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)
    for bar, e in zip(b1, cmp_entries):
        w = bar.get_width()
        ax.text(w + 0.003, bar.get_y() + bar.get_height() / 2, f"{w:.3f}× (DSR {e[3]:.2f}×)", va="center", fontsize=6.7)
    for bar, e in zip(b2, cmp_entries):
        w = bar.get_width()
        ax.text(w + 0.003, bar.get_y() + bar.get_height() / 2, f"{w:.3f}× (DSR {e[4]:.2f}×)", va="center", fontsize=6.7)

    # F11d: Why DFlash + GLANCE overtakes EAGLE-2 trees at 25K on L4: Draft vs Verify latency + Slot-1 hazard
    ax = axes[1, 1]
    lat_rows: list[tuple[str, float, float, float]] = [
        ("V10 G63 Full", gcells[("DFlash_Visual10_Self_Distill", 63, 25000, "Full")]["draft_s"], gcells[("DFlash_Visual10_Self_Distill", 63, 25000, "Full")]["verify_s"], gcells[("DFlash_Visual10_Self_Distill", 63, 25000, "Full")]["slot1_hazard"]),
        ("Bal G63 Full", gcells[("DFlash_Balanced", 63, 25000, "Full")]["draft_s"], gcells[("DFlash_Balanced", 63, 25000, "Full")]["verify_s"], gcells[("DFlash_Balanced", 63, 25000, "Full")]["slot1_hazard"]),
        ("E2 G63 Cut", gcells[("DFlash_Sparrow_E2", 63, 25000, "Cut")]["draft_s"], gcells[("DFlash_Sparrow_E2", 63, 25000, "Cut")]["verify_s"], gcells[("DFlash_Sparrow_E2", 63, 25000, "Cut")]["slot1_hazard"]),
        ("Smatched G63 Cut", gcells[("DFlash_Sparrow_Smatched", 63, 25000, "Cut")]["draft_s"], gcells[("DFlash_Sparrow_Smatched", 63, 25000, "Cut")]["verify_s"], gcells[("DFlash_Sparrow_Smatched", 63, 25000, "Cut")]["slot1_hazard"]),
        ("Smatched G63 Full", gcells[("DFlash_Sparrow_Smatched", 63, 25000, "Full")]["draft_s"], gcells[("DFlash_Sparrow_Smatched", 63, 25000, "Full")]["verify_s"], gcells[("DFlash_Sparrow_Smatched", 63, 25000, "Full")]["slot1_hazard"]),
        ("Sparrow-Paper Cut", sp_m["fa"][(25000, "Cut")]["draft_s"], sp_m["fa"][(25000, "Cut")]["verify_s"], sp_m["free_slots_25k"]["Cut"][0]["hazard"]),
        ("Sparrow-Paper Full", sp_m["fa"][(25000, "Full")]["draft_s"], sp_m["fa"][(25000, "Full")]["verify_s"], sp_m["free_slots_25k"]["Full"][0]["hazard"]),
        ("MSD-d1 Cut", msd_m["fa"][(25000, "Cut")]["draft_s"], msd_m["fa"][(25000, "Cut")]["verify_s"], msd_m["free_slots_25k"]["Cut"][0]["hazard"]),
        ("MSD-d1 Full", msd_m["fa"][(25000, "Full")]["draft_s"], msd_m["fa"][(25000, "Full")]["verify_s"], msd_m["free_slots_25k"]["Full"][0]["hazard"]),
    ]
    ly = np.arange(len(lat_rows))
    drfs = [r[1] for r in lat_rows]
    vers = [r[2] for r in lat_rows]
    ax.barh(ly, drfs, color="#e15759", label="Draft Forward (L4 25K)")
    ax.barh(ly, vers, left=drfs, color="#4e79a7", label="Target Tree Verify (L4 25K)")
    ax.set_yticks(ly); ax.set_yticklabels([r[0] for r in lat_rows], fontsize=8.0)
    ax.invert_yaxis(); ax.set_xlim(0, 14.0)
    ax.set_xlabel("Thời gian decode Draft + Verify trung bình 25K (giây/mẫu, thấp hơn là nhanh hơn)")
    ax.set_title("F11d · Đòn bẩy tốc độ 25K (L4 FA): Draft 1-pass (~0.4s) & Slot-1 Hazard (~6–9%)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    for idx_r, (nm, d_s, v_s, hz) in enumerate(lat_rows):
        tot = d_s + v_s
        ax.text(tot + 0.12, idx_r, f"{d_s:.2f}+{v_s:.2f}s | H1={100*hz:.1f}%", va="center", fontsize=7.0)

    fig.suptitle("Tree-Matched GLANCE (N=30 & N=63) · Đối chiếu công bằng 4 DFlash với Sparrow-Paper & MSD-d1 trên NVIDIA L4", fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F11_7ckpt_tree_matched_glance")


def _write_tables_and_report(
    models: list[dict[str, Any]], glance_data: dict[str, Any], tables_dir: Path
) -> None:
    score_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    fa_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    attn_rows: list[dict[str, Any]] = []
    held_rows: list[dict[str, Any]] = []
    s1_rows: list[dict[str, Any]] = []
    s2_rows: list[dict[str, Any]] = []
    s3_rows: list[dict[str, Any]] = []

    for m in models:
        sp = m["spec"]
        d13 = m["sweep"][(13000, "Full")]["tau_effective"] / m["sweep"][(400, "Full")]["tau_effective"]
        d25 = m["sweep"][(25000, "Full")]["tau_effective"] / m["sweep"][(400, "Full")]["tau_effective"]
        best_b, best_a = max(m["fa"].keys(), key=lambda k: m["fa"][k]["esr"] or 0.0)
        best_fa = m["fa"][(best_b, best_a)]
        parities = [m["heldout"][k]["parity"] for k in m["heldout"]]
        q_scored = sum(1 for v in m["quality"].values() if v.get("spec") is not None)
        score_rows.append({
            "checkpoint": sp["label"],
            "family": sp["family"],
            "status": sp["status"],
            "delta_tau_cut_full_400": m["cut_minus_full"][400]["mean"],
            "delta_tau_cut_full_3k": m["cut_minus_full"][3000]["mean"],
            "delta_tau_cut_full_13k": m["cut_minus_full"][13000]["mean"],
            "delta_tau_cut_full_25k": m["cut_minus_full"][25000]["mean"],
            "replay_25k_jsd_bit": m["replay"][25000]["jsd"],
            "replay_25k_top1_changed": m["replay"][25000]["top1_changed"],
            "replay_25k_delta_hit1_pp": 100 * m["replay"][25000]["delta_hit"],
            "full_13k_vs_400": d13,
            "full_25k_vs_400": d25,
            "best_fa_esr": best_fa["esr"],
            "best_fa_dsr": best_fa["dsr"],
            "best_fa_gpu": best_fa["gpu"],
            "best_fa_cell": f"{best_b // 1000}K {best_a}",
            "heldout_quality_cells": f"{q_scored}/9" if sp["kind"] == "new" else f"{q_scored}/12",
            "heldout_parity_min": min(parities),
            "heldout_parity_max": max(parities),
        })
        for b in BUDGETS:
            for a in SWEEP_ARMS:
                row = m["sweep"].get((b, a))
                if row:
                    sweep_rows.append({"checkpoint": sp["label"], "family": sp["family"], "budget": b, "arm": a, **row})
            for a in ("Full", "Ret10", "Cut"):
                row = m["fa"].get((b, a))
                if row:
                    fa_rows.append({"checkpoint": sp["label"], "family": sp["family"], "budget": b, "arm": a, **row})
            replay_rows.append({"checkpoint": sp["label"], "family": sp["family"], "budget": b, **m["replay"][b]})
            for cond in ("Full", "Ret75", "Ret50", "Ret25", "Cut", "Zero"):
                ar = m["attn"].get((b, cond))
                if ar:
                    attn_rows.append({"checkpoint": sp["label"], "family": sp["family"], "budget": b, "condition": cond, **ar})
            ft = m["sweep"][(b, "Full")]["tau_effective"]
            zt = m["sweep"][(b, "Zero")]["tau_effective"]
            ct = m["sweep"][(b, "Cut")]["tau_effective"]
            s3_rows.append({
                "checkpoint": sp["label"], "family": sp["family"], "budget": b,
                "tau_full": ft, "tau_zero": zt, "tau_cut": ct,
                "delta_zero_minus_full": zt - ft,
                "delta_cut_minus_zero": ct - zt,
                "delta_cut_minus_full": ct - ft,
                "visual_mass_full": m["attn"].get((b, "Full"), {}).get("visual_mass"),
                "visual_mass_zero": m["attn"].get((b, "Zero"), {}).get("visual_mass"),
            })
        for (ds, arm), h in sorted(m["heldout"].items()):
            q = m["quality"].get((ds, arm), {})
            rl = m["rouge_l"].get((ds, arm), {})
            held_rows.append({
                "checkpoint": sp["label"], "family": sp["family"], "dataset": ds, "arm": arm,
                **h, "quality_metric": q.get("metric"), "quality_ar": q.get("ar"),
                "quality_spec": q.get("spec"), "quality_delta": q.get("delta"),
                "rouge_l_ar": rl.get("ar"), "rouge_l_spec": rl.get("spec"), "rouge_l_delta": rl.get("delta"),
            })
        for track, slot_map in (("replay_25k", m["replay_slots_25k"]), ("free_decode_25k", m["free_slots_25k"])):
            for arm in ("Full", "Cut"):
                for item in slot_map[arm]:
                    s1_rows.append({"checkpoint": sp["label"], "family": sp["family"], "track": track, "arm": arm, **item})
        for (arm, idx), vals in sorted(m["thirds_25k"].items()):
            s2_rows.append({"checkpoint": sp["label"], "family": sp["family"], "budget": 25000, "arm": arm, "output_third": idx, **vals})

    write_csv(tables_dir / "seven_ckpt_scorecard.csv", score_rows)
    write_csv(tables_dir / "seven_ckpt_sweep_sdpa.csv", sweep_rows)
    write_csv(tables_dir / "seven_ckpt_deployment_fa.csv", fa_rows)
    write_csv(tables_dir / "seven_ckpt_replay_summary.csv", replay_rows)
    write_csv(tables_dir / "seven_ckpt_attention_summary.csv", attn_rows)
    write_csv(tables_dir / "seven_ckpt_heldout_summary.csv", held_rows)
    write_csv(tables_dir / "seven_ckpt_s1_slots_25k.csv", s1_rows)
    write_csv(tables_dir / "seven_ckpt_s2_thirds_25k.csv", s2_rows)
    write_csv(tables_dir / "seven_ckpt_s3_zero_cut_25k.csv", s3_rows)

    by_key = {m["spec"]["key"]: m for m in models}
    gcells = glance_data["cells"]
    gdeltas = glance_data["deltas"]
    tm_rows: list[dict[str, Any]] = []
    for gspec in GLANCE_MODELS:
        ck = gspec["key"]
        for tree in (30, 63):
            topo = "GLANCE_N30_vs_Sparrow" if tree == 30 else "GLANCE_N63_vs_MSD"
            for b in BUDGETS:
                d_info = gdeltas[(ck, tree, b)]
                for arm in ("Full", "Cut"):
                    c = gcells[(ck, tree, b, arm)]
                    tm_rows.append({
                        "checkpoint": gspec["label"],
                        "architecture_branch": f"Block-Diffusion + GLANCE N={tree}",
                        "topology_group": topo,
                        "tree_budget": tree,
                        "budget": b,
                        "arm": arm,
                        "gpu": c["gpu"],
                        "backend": c["backend"],
                        "n": c["n"],
                        "tau_effective": c["tau_effective"],
                        "tau_proposal": c["tau_proposal"],
                        "esr": c["esr"],
                        "dsr": c["dsr"],
                        "ar_s": c["ar_s"],
                        "spec_s": c["spec_s"],
                        "prefill_s": c["prefill_s"],
                        "draft_s": c["draft_s"],
                        "verify_s": c["verify_s"],
                        "draft_kv_mib": c["kv_mib"],
                        "mean_verify_len": c["mean_verify_len"],
                        "slot1_hazard": c["slot1_hazard"],
                        "survival_slot3": c["survival_slot3"],
                        "parity": c["parity"],
                        "delta_tau_cut_minus_full": d_info["mean"],
                        "delta_tau_lo": d_info["lo"],
                        "delta_tau_hi": d_info["hi"],
                        "peak_vram_gib": c["peak_vram_gib"],
                    })
    for cmp_key, tree_max, topo_lbl in (
        ("sparrow_3b", 30, "GLANCE_N30_vs_Sparrow"),
        ("msd_d1", 59, "GLANCE_N63_vs_MSD"),
    ):
        cm = by_key[cmp_key]
        for b in BUDGETS:
            d_info = cm["cut_minus_full"][b]
            src_map = cm["fa"] if (b, "Full") in cm["fa"] else cm["sweep"]
            for arm in ("Full", "Cut"):
                x = src_map[(b, arm)]
                h1 = cm["free_slots_25k"][arm][0]["hazard"] if (b == 25000 and cm["free_slots_25k"][arm]) else None
                s3 = next((r["survival"] for r in cm["free_slots_25k"][arm] if r["slot"] == 3), None) if b == 25000 else None
                tm_rows.append({
                    "checkpoint": cm["spec"]["label"],
                    "architecture_branch": f"EAGLE-2 Tree (max_nodes={tree_max})",
                    "topology_group": topo_lbl,
                    "tree_budget": tree_max,
                    "budget": b,
                    "arm": arm,
                    "gpu": x["gpu"],
                    "backend": x["backend"],
                    "n": x["n"],
                    "tau_effective": x["tau_effective"],
                    "tau_proposal": x["tau_proposal"],
                    "esr": x["esr"],
                    "dsr": x["dsr"],
                    "ar_s": x["ar_s"],
                    "spec_s": x["spec_s"],
                    "prefill_s": x["prefill_s"],
                    "draft_s": x["draft_s"],
                    "verify_s": x["verify_s"],
                    "draft_kv_mib": x["kv_mib"],
                    "mean_verify_len": tree_max + 1,
                    "slot1_hazard": h1,
                    "survival_slot3": s3,
                    "parity": x["parity"],
                    "delta_tau_cut_minus_full": d_info["mean"],
                    "delta_tau_lo": d_info["lo"],
                    "delta_tau_hi": d_info["hi"],
                    "peak_vram_gib": x["peak_vram_gib"],
                })
    write_csv(tables_dir / "seven_ckpt_tree_matched_glance.csv", tm_rows)
    profile_rows = [
        {
            "checkpoint": p["label"],
            "short": p["short"],
            "branch": p["branch"],
            "architecture_class": p["arch_class"],
            "draft_layers": p["draft_layers"],
            "attention_heads": p["heads"],
            "decode_topology": p["block_or_tree"],
            "params_non_emb": p["params_non_emb"],
            "params_total": p["params_total"],
            "target_taps": p["target_taps"],
            "ivsb_layer": p["ivsb_layer"] if p["ivsb_layer"] is not None else "N/A",
            "conditioning": p["conditioning"],
            "training_data": p["train_data"],
            "training_recipe": p["train_recipe"],
            "training_scale": p["step_or_epoch"],
            "source_hf": p["source_hf"],
            "local_path": p["local_path"],
            "handover_note": p["handover_note"],
        }
        for p in CHECKPOINT_PROFILES
    ]
    write_csv(tables_dir / "seven_ckpt_profiles.csv", profile_rows)

    lines: list[str] = [
        "# Siêu tổng hợp đầy đủ đánh giá 7 candidate checkpoint (Block-Diffusion vs Tree-Draft & Tree-Matched GLANCE)",
        "",
        "Tài liệu bàn giao nghiên cứu tổng hợp toàn bộ **hồ sơ kiến trúc/huấn luyện (§2)**, **5 nhóm thực nghiệm chẩn đoán mặc định (`Native Default`: `1A`, `1A-FA`, `1B`, `2`, `3`)**, **3 chiều insight bổ sung (`S1`, `S2`, `S3`)** và **nhánh đối chiếu công bằng `TM · Tree-Matched (GLANCE N=30 / N=63)` (§10)** trên cùng target model **`Qwen/Qwen2.5-VL-3B-Instruct` (`bf16`)** cho **7 candidate checkpoint**:",
        "- **5 checkpoint Block-Diffusion · `Native Default` (`block=16` / `block=7` tuyến tính, 05–07/12/2026):** Đã audit đủ **58/58 job chạy bù** (mỗi checkpoint **5.200 ca/cặp**, tổng **26.000 ca/cặp**). Trạng thái ghi **INCOMPLETE theo §8 template** do một số chuỗi từng mẫu/timer chi tiết và điểm `Ret10` Held-out đã bị lược khi compact `summary_only`.",
        "- **2 checkpoint Tree-Draft mới (`08–10/12/2026`):** `MSD-Qwen2.5VL-3B-d1` (`depth=5, top_k=10, max_nodes=59, rope=1d`) và `Sparrow-Qwen2.5-VL-3B` (`depth=3, top_k=8, max_nodes=30, IVSB layer 18`). Mỗi checkpoint có **5.400 ca/cặp** (tổng **10.800 ca/cặp**), chạy trọn bộ 5 nhóm + S1/S2/S3, đạt **COMPLETE (`0` ô thiếu)**.",
        "- **4 checkpoint DFlash · `TM · Tree-Matched (GLANCE N=30 / N=63)` (`11–12/12/2026`, §10):** Chạy bổ sung **4 × 800 ca spec + 200 ca AR dùng chung = 3.400 lượt đo** trên Colab **`NVIDIA L4` (`vdflash_fa`)** qua đủ 4 mức `VDC-50` (`400 → 25K`) với `Full` & `Cut` (`DSpark Balanced` ghi `N/A` do dùng `markov_head`). Đạt **COMPLETE (`0` ô thiếu)**; tổng toàn kho siêu tổng hợp là **`40,200`** ca/cặp.",
        "",
        "> **Quy ước phần cứng & đối chiếu:** `400` & `3K SDPA` và Held-out của 5 model cũ đo trên `NVIDIA RTX A4000`; `13K` & `25K` (`SDPA` & `vdflash_fa`) của 5 model cũ đo trên `NVIDIA GeForce RTX 3090` (riêng `DSpark 13K` trên `A4000`); `13K`, `25K` (`SDPA` & `vdflash_fa`) và Held-out của `MSD-d1` & `Sparrow-Paper` đo trên Colab `NVIDIA L4`; toàn bộ chiến dịch **`TM · GLANCE`** của 4 `DFlash` (`400`, `3K`, `13K`, `25K`, `vdflash_fa`) cũng đo trên **`NVIDIA L4`**. Hai nhãn **`Native Default`** (`block=16` tuyến tính) và **`Tree-Matched (GLANCE N=30 / N=63)`** luôn được tách riêng tường minh.",
        "",
        "## Mục lục (Điều hướng nhanh cho Researcher bàn giao)",
        "",
        '<div class="toc-wrap">',
        "",
        "| Phần | Mục | Nội dung chính | Hình / Bảng trọng tâm |",
        "|---|---|---|---|",
        "| **Phần I · Nền tảng & Hồ sơ** | [1. Thiết lập Thực nghiệm, Độ phủ & Nền Target AR Baseline](#1-thiết-lập-thực-nghiệm-độ-phủ--nền-target-ar-baseline) | Hợp đồng dữ liệu `VDC-50` (`400→25K`), 3 bộ Held-out, Selector & VRAM | Bảng 1 |",
        "| | [2. Hồ sơ Kiến trúc & Quy trình Huấn luyện 7 Checkpoints](#2-hồ-sơ-kiến-trúc--quy-trình-huấn-luyện-7-candidate-checkpoints) | Cấu trúc drafter, layer taps, IVSB/Markov/Self-Distill, nguồn HF/local & lưu ý nạp | **`F0`** · Bảng 2.1 |",
        "| | [3. Scorecard Tổng hợp C1–C5 (7 Checkpoints)](#3-scorecard-tổng-hợp-c1c5-7-checkpoints) | Bảng chấm điểm tổng quát 5 tiêu chí trên `Native Default` vs `Tree-Draft` | Bảng 3 |",
        "| **Phần II · 5 Nhóm Chẩn đoán Chuẩn** | [4. Nhóm 1A · Visual Retention (SDPA, 400 → 25K)](#4-nhóm-1a--visual-retention-sdpa-400--25k--độ-sụp-đổ-context-dài) | Đường cong `Full → Cut`, `Ret75..Zero` và độ sụp đổ theo chiều dài context | `F1`, `F2` · Bảng 4.1 |",
        "| | [5. Nhóm 1A-FA · Triển khai Thực tế (vdflash_fa vs sdpa)](#5-nhóm-1a-fa--triển-khai-thực-tế-vdflash_fa-vs-sdpa-13k--25k-latency--draft-kv) | `ESR ×`, `DSR ×`, phân rã `Prefill + Draft + Verify` và Draft KV Cache | `F3`, `F4` · Bảng 5.1, 5.2 |",
        "| | [6. Nhóm 1B · VisualCut & Cơ chế Attention Sink](#6-nhóm-1b--visualcut--cơ-chế-attention-sink-400--25k) | `Full vs Zero vs Cut`, `Visual Mass %` và dịch chuyển attention về text | `F5` · Bảng 6.1 |",
        "| | [7. Nhóm 2 · Fixed-Trajectory Replay (Full vs Cut)](#7-nhóm-2--fixed-trajectory-replay-full-vs-cut-400--25k) | `JSD (bit)`, `Top-1 đổi %`, `Hit@1` trên đúng quỹ đạo AR cố định | `F6` · Bảng 7 |",
        "| | [8. Nhóm 3 · Khái quát hóa Held-out](#8-nhóm-3--khái-quát-hóa-held-out-videochair-vidhalluc-mvbench) | `VideoChair (100)`, `VidHalluc (100)`, `MVBench (500)`, parity & chất lượng | `F7`, `F8` · Bảng 8.1 |",
        "| | [9. Insight Bổ sung (S1 · S2 · S3)](#9-insight-bổ-sung-s1--s2--s3--cơ-chế-theo-slot-tiến-trình-câu--vị-trí-rope) | Slot-1 Hazard, Survival @Slot-3, tiến trình 3 đoạn câu & tách Feature vs RoPE | `F9`, `F10` · Bảng 9 |",
        "| **Phần III · Công bằng & Bàn giao** | [10. Nhánh Đối chiếu Công bằng · Tree-Matched (GLANCE N=30 / N=63)](#10-nhánh-đối-chiếu-công-bằng--tree-matched-glance-n30--n63-trên-cùng-nvidia-l4-vdflash_fa) | Chạy 4 `DFlash + GLANCE` trên cùng GPU `NVIDIA L4` (`vdflash_fa`) với `Sparrow/MSD` | **`F11`** · Bảng 10.1, 10.2 |",
        "| | [11. Diễn giải Tổng hợp, Giới hạn & Khuyến nghị](#11-diễn-giải-tổng-hợp-giới-hạn--khuyến-nghị-lựa-chọn-checkpoint) | Ma trận chọn model theo kịch bản triển khai & các giới hạn nghiệm thu | Bảng 11 |",
        "| | [12. Phụ lục Bảng CSV, Hình Vẽ & Nguồn Tái Lập](#12-phụ-lục-bảng-csv-hình-vẽ--nguồn-tái-lập) | Trọn bộ `11` CSV, `12` bộ hình 300 dpi, báo cáo lẻ & tài liệu nguồn | Links tái lập |",
        "",
        "</div>",
        "",
        '<div style="page-break-after: always;"></div>',
        "",
        "## 1. Thiết lập Thực nghiệm, Độ phủ & Nền Target AR Baseline",
        "",
        "Tất cả thực nghiệm tuân thủ hợp đồng trong [Template chẩn đoán](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md) trên tập `VDC-50` (`50` video × `4` visual budget `400 / 3,000 / 13,000 / 25,000`, `12` frames, `max_new_tokens=128`, bootstrap cụm `2,000` lần, seed `20261204`) và 3 bộ Held-out (`VideoChair N=100`, `VidHalluc N=100`, `MVBench N=500`).",
        "",
        "| Hạng mục / Chế độ | Block-Diffusion (5 checkpoint) | Tree-Draft (2 checkpoint mới) | Ghi chú phương pháp |",
        "|---|---|---|---|",
        "| Cơ chế draft (`1A / 1A-FA / 3`) | Sinh song song **block 16 token** (`DSpark: block 7`) | **EAGLE-2 Tree Draft** (`_build_eagle2_tree`) + parallel tree verify | `MSD-d1`: `5×10 (max 59)`; `Sparrow-Paper`: `3×8 (max 30, IVSB L18)` |",
        "| Tổng số lượt/cặp đã audit | `5 × 5,200 = 26,000` (`58/58` job) + **`3,400` lượt `TM · GLANCE`** (`4 DFlash`) | `2 × 5,400 = 10,800` (`13` run thư mục mới) | Tổng cộng **`40,200`** ca/cặp trên 7 checkpoint |",
        "| Giữ visual tokens (`Selector`) | `temporal_spatial`: `Full`, `Ret75`, `Ret50`, `Ret25`, `Ret10`, `Cut (0)`, `Zero (v=0)` | Cùng selector `temporal_spatial` trên 7 chế độ chuẩn | `Zero` giữ nguyên vị trí/RoPE nhưng triệt feature visual = `0`; `Cut` xóa hẳn visual KV ở draft |",
        "| `1B · Attention` & `2 · Replay` | `1,200` ca attention + `200` cặp replay/model (cáp `128`/`256` token) | `1,200` ca attention (`layer 0`, `normalized_output_third`) + `200` cặp replay (`128` token) | Rollout tuyến tính dọc đúng quỹ đạo AR để giữ chung anchor & vị trí so sánh `Full` vs `Cut` |",
        "| Peak VRAM ghi nhận (`13K → 25K`) | `RTX 3090 FA`: `12.32 GiB` (`13K`) → `13.99–14.94 GiB` (`25K`); `L4 GLANCE 25K`: **`15.42 GiB`** | `NVIDIA L4 (SDPA & FA)`: `12.50 GiB` (`13K`) → `15.16 GiB` (`25K`) | `400 / 3K` trên `A4000`: `8.81 GiB` (`400`) → `9.52 GiB` (`3K`) ở Tree-Draft |",
        "",
        "## 2. Hồ sơ Kiến trúc & Quy trình Huấn luyện 7 Candidate Checkpoints",
        "",
        "Mọi checkpoint cùng ghép với một **Target Model cố định** là **`Qwen/Qwen2.5-VL-3B-Instruct`** (`36` tầng decoder, `hidden_size = 2,048`, `vocab_size = 151,936`, `tie_word_embeddings = True`, video `12` frames @ `200,704` pixels, `decord`). Điểm khác biệt cốt lõi quyết định hành vi ở ngữ cảnh dài nằm ở **(i) cách trích xuất & chiếu feature từ các tầng Target**, **(ii) số KV heads và chiều dài block/cây của Drafter**, và **(iii) chiến lược huấn luyện visual retention / IVSB / Self-Distillation**.",
        "",
        "![F0 · Sơ đồ Kiến trúc, Chọn tầng & Huấn luyện 7 Candidate Checkpoints](figures/F0_7ckpt_architecture_and_training.png)",
        "",
        "### 2.1. Bảng Thông số Kiến trúc, Dữ liệu Huấn luyện & Nguồn Lưu trữ",
        "",
        "| Checkpoint (`Key`) | Họ & Class | Cấu hình Drafter (`Layers · Heads · Params · Topo`) | Target Taps & Cơ chế Conditioning | Công thức & Quy mô Huấn luyện | Nguồn HF / Trọng số Local |",
        "|---|---|---|---|---|---|",
    ]

    for p in CHECKPOINT_PROFILES:
        rep_link = next(sp["report"] for sp in CHECKPOINTS if sp["key"] == p["key"])
        lines.append(
            f"| [{p['label']}]({rep_link}) | {p['branch']} · `{p['arch_class']}` | `{p['draft_layers']}L · {p['heads']} · {p['params_non_emb']}` · `{p['block_or_tree']}` | `{p['target_taps']}` — {p['conditioning']} | {p['train_data']} · {p['train_recipe']} (`{p['step_or_epoch']}`) | `{p['source_hf']}` (`{p['local_path']}`) |"
        )

    lines.extend([
        "",
        "### 2.2. Ghi chú Chuyển giao Từng Checkpoint cho Researcher Tiếp nhận",
        "",
        "1. **`DFlash Balanced` (`qwen25vl-3b-dflash-llava68k-h32-depth3-latest`, step `6375`):** Mô hình nền 3-layer GQA (`16Q/2KV`, `252.20M` params non-embedding, chia sẻ `embed_tokens` và `lm_head` đóng băng từ Target). Trích xuất đều 5 tầng `[1, 9, 17, 25, 33]` qua `fc` chung (`10,240 → 2,048`) và `RMSNorm`. Dùng làm **mốc đối chứng Gốc (`F0`)** cho toàn bộ nhánh Block-Diffusion.",
        "2. **`DFlash Sparrow-E2` (`sparrow-e2-d3-step6372`):** Áp dụng thiết kế `conditioning_type = modality_specific` theo hướng Sparrow: nhánh text đọc 5 tầng sâu **`[26, 28, 30, 32, 34]`** qua `fc`, còn nhánh visual đọc 5 tầng giữa **`[13, 15, 17, 19, 21]`** qua **`fixed_mean`** (lấy trung bình cộng 5 tầng, `0` tham số thêm). **Lưu ý bàn giao:** khi eval phải trỏ đúng config `artifacts/sparrow-version2/configs/qwen2.5-vl-3b-sparrow-e2.json` và dùng model path/symlink đồng bộ revision `_commit_hash = None` với `checkpoint_io.py`.",
        "3. **`DFlash Visual-10% Self-Distill` (`visual10-1593-b200-batch4-accumfix-latest`):** Khởi tạo trực tiếp từ `DFlash Balanced` (`step 6375`), rồi **post-train ngắn `148` steps** (`3` epochs trên `1,593` mẫu, `4×B200`) khi **ép giữ đúng `10%` visual tokens (`temporal_spatial`)** bằng mục tiêu **`dual` (`Target CE + 0.5 × KL` đối chiếu teacher Full-visual, `T=1.0`)**. Dù chỉ cập nhật `22/36` linear tensors, checkpoint này vượt `Full` gốc ở cả `Native Ret10` lẫn hầu hết cấu hình `GLANCE`.",
        "4. **`DFlash Sparrow-Smatched` (`sparrow-smatched-depth3-step6372`):** Cùng kiến trúc 3-layer `[1, 9, 17, 25, 33]` (`252.20M` params, nạp `strict=True` dưới `configs/dflash_configs/balanced.json`), nhưng khi train bật **`dflash_sparrow=True`**, **`IVSB` tại layer `17`** (thay token thị giác bằng biểu diễn tầng giữa) và **`recursive_steps=1` (`weight=1.0`)**. Hệ quả cơ chế: nhánh `Full` trở nên nhạy nhiễu ở 25K (`1.752` Native / `2.660` G63), nhưng ngay khi `Cut` loại bỏ visual KV thì bứt phá lên **`τ = 3.386` (`ESR = 1.143×` ở `25K L4 G63`)**.",
        "5. **`DSpark Balanced` (`dspark step 6372`):** Nâng cấp kiến trúc projector (`dspark`, `329.99M` params) với **`block_size = 7`**, **`Markov Head` (`rank = 256`, `vanilla`)** tạo phụ thuộc chuyển tiếp giữa các token liền kề trong block và **`Confidence Head` (`alpha = 1.0`)**. Train bằng schema cache riêng (`target_last_hidden_states`) gồm CE + L1 + Confidence loss. Do `Markov Head` phá giả định độc lập từng vị trí trong block, không gắn trực tiếp bộ dựng cây `GLANCE` (`TM = N/A`).",
        "6. **`MSD-Qwen2.5VL-3B-d1` (`msd_d1`, 40 epochs):** Kiến trúc **`EAGLE-2` / `MSD` 1 tầng (`16Q / 2KV` GQA, `85.47M` params non-embedding / `396.63M` gồm `embed_tokens`)**, `rope_mode = 1d`, nối embedding token kế và `hidden_states[-1]` qua `fc([e_{t+1}; h_t])` (căn dịch `t+2`). Train theo **curriculum 40 epochs (`4,250` steps/epoch)**: `20` epoch đầu thuần text (`p_visual = 0`), `20` epoch sau tăng dần tỷ lệ visual. Suy luận dựng cây AR **`depth=5, top_k=10, max=59`** (`5` forward nối tiếp/vòng); Draft KV siêu nhỏ (`24.27 MiB Full → 0.17 MiB Cut`).",
        "7. **`Sparrow-Qwen2.5-VL-3B` (`sparrow_3b`, P1 20 ep + P2 20 ep):** Dùng module upstream `cnets_sparrow.Model` **1 tầng MHA (`16Q / 16KV`, `92.81M` non-emb / `403.98M` total)** — số KV heads gấp **`8×` `MSD-d1`**, giải thích vì sao Draft KV ở `25K Full` phình tới **`194.13 MiB`** (`vs 24.27 MiB` của `MSD-d1`). Train **Phase 1** (`20` ep ShareGPT text, `lr=3e-5`, SmoothL1+softCE) → **Phase 2** (`20` ep LLaVA-68K, `lr=3e-6`, bật **IVSB layer 18** + **MTP 1 bước** + ViSpec noise `std=0.2`). Suy luận dựng cây **`depth=3, top_k=8, max=30`** + `VATA` (`Cut`).",
        "",
        "## 3. Scorecard Tổng hợp C1–C5 (7 Checkpoints)",
        "",
        "| Checkpoint | Nhánh | Kiến trúc | Trạng thái | C1 · Δτ_eff (Cut−Full) ở 25K | C2 · Replay 25K (JSD / Top-1 đổi / ΔHit@1) | C3 · Bền vững Full (13K/400 · 25K/400) | C4 · ESR FA cao nhất (GPU) | C5 · Held-out (ô điểm · Parity) |",
        "|---|---|---|---|---|---|---|---|---|",
    ])

    for m, sc in zip(models, score_rows):
        sp = m["spec"]
        c1 = _fmt(m["cut_minus_full"][25000]["mean"], m["cut_minus_full"][25000].get("lo"), m["cut_minus_full"][25000].get("hi"), signed=True)
        c2 = f"{sc['replay_25k_jsd_bit']:.4f} bit / {100*sc['replay_25k_top1_changed']:.1f}% / {100 * m['replay'][25000]['delta_hit']:+.2f} pp"
        c3 = f"{sc['full_13k_vs_400']:.3f}× · {sc['full_25k_vs_400']:.3f}×"
        c4 = f"{sc['best_fa_esr']:.3f}× (DSR {sc['best_fa_dsr']:.2f}× · {sc['best_fa_cell']}, {_gpu_short(sc['best_fa_gpu'])})"
        c5 = f"{sc['heldout_quality_cells']} · {sc['heldout_parity_min']:.1%}–{sc['heldout_parity_max']:.1%}"
        lines.append(f"| [{sp['label']}]({sp['report']}) | {sp['family']} | `{sp['arch']}` | {sp['status']} | {c1} | {c2} | {c3} | {c4} | {c5} |")

    lines.extend([
        "",
        "## 4. Nhóm 1A · Visual Retention (`SDPA`, `400 → 25K`) & Độ sụp đổ Context Dài",
        "",
        "![F1 · Phản ứng Visual Cut & Đường cong Retention 25K](figures/F1_7ckpt_visual_cut_sweep.png)",
        "",
        "![F2 · Độ bền vững context dài Full & Ma trận 25K](figures/F2_7ckpt_long_context_collapse.png)",
        "",
        "### 4.1. Bảng đối chiếu `Full → Cut` và `Ret75..Zero` qua 4 budget (`τ_effective`)",
        "",
        "| Checkpoint | 400 Full → Cut (Δτ) | 3K Full → Cut (Δτ) | 13K Full → Cut (Δτ) | 25K Full → Cut (Δτ) | 25K Ret75 / Ret50 / Ret25 | 25K Ret10 / Zero |",
        "|---|---|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        cells = []
        for b in BUDGETS:
            ft = m["sweep"][(b, "Full")]["tau_effective"]
            ct = m["sweep"][(b, "Cut")]["tau_effective"]
            dt = m["cut_minus_full"][b]["mean"]
            cells.append(f"{ft:.3f} → {ct:.3f} ({dt:+.3f})")
        r75 = m["sweep"][(25000, "Ret75")]["tau_effective"]
        r50 = m["sweep"][(25000, "Ret50")]["tau_effective"]
        r25 = m["sweep"][(25000, "Ret25")]["tau_effective"]
        r10 = m["sweep"][(25000, "Ret10")]["tau_effective"]
        zr = m["sweep"][(25000, "Zero")]["tau_effective"]
        lines.append(f"| [{sp['short']}]({sp['report']}) | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {r75:.3f} / {r50:.3f} / {r25:.3f} | {r10:.3f} / {zr:.3f} |")

    lines.extend([
        "",
        "**Phân tích nhóm 1A (hai chế độ phân tách rõ theo kiến trúc):**",
        "- **`MSD-d1` (`Tree depth=5, top_k=10`) sụp đổ nặng nhất ở `Full`, nhưng đạt đỉnh `τ_eff` cao nhất toàn cục khi `Cut`:** Từ `3.273` (`400 Full`) tụt xuống `2.281` (`3K`) → `1.659` (`13K`) → **`1.550`** (`25K Full`, hệ số bền vững chỉ **`0.474×`**). Khi `Cut` bỏ visual KV ở drafter, `τ_eff` hồi phục thẳng lên **`3.746` (`400`), `3.533` (`3K`), `3.349` (`13K`), `3.353` (`25K`)** (`Δτ = +1.803` ở `25K`).",
        "- **`Sparrow-Paper` (`Tree depth=3, IVSB L18`) giữ miễn nhiễm ở `400–3K`, rồi sụp mạnh ngoài vùng train (`13K–25K`):** Ở `400` (`3.424 → 3.421`, `Δ = -0.003`) và `3K` (`3.320 → 3.351`, `Δ = +0.032`), `IVSB` gần như cách ly hoàn toàn visual flood. Sang `13K` & `25K`, `Full` rơi xuống **`2.358`** và **`2.109`** (`0.616×`), nhưng chỉ cần **`Ret10` (`2,468` visual tokens)** đã khôi phục **`98%`** hiệu năng của `Cut` (`3.223` ở `13K`, **`3.164` vs `3.228`** ở `25K`).",
        "- **Nhóm Block-Diffusion (`DFlash` / `DSpark`) bền vững hơn ở `Full`:** `DFlash Balanced` (`25K/400 = 0.884×`) và `DFlash Visual-10%` (`0.859×`) giữ `τ_eff Full = 2.250` và `2.192` tại `25K`, đạt đỉnh nhẹ ở **`Ret10`** (`2.320` và `2.344`). `DFlash Sparrow-E2` rất cân bằng (`2.091 Full → 2.253 Ret10 / 2.245 Cut`). Ngược lại, `DFlash Sparrow-Smatched` phản ứng trung gian (`1.752 Full → 2.245 Cut`, `Δ = +0.493`), còn **`DSpark Balanced`** là checkpoint duy nhất mà `Cut` làm **giảm `τ_eff` ở cả 4 budget** (`Δ = -0.078` đến `-0.122`).",
        "",
        "## 5. Nhóm 1A-FA · Triển khai Thực tế (`vdflash_fa` vs `sdpa`, `13K` & `25K`), Latency & Draft KV",
        "",
        "![F3 · Speedup ESR 7 checkpoints qua SDPA và vdflash_fa](figures/F3_7ckpt_speedup_all_budgets.png)",
        "",
        "![F4 · Decode Speedup DSR, Draft KV Cache và Latency 25K FA](figures/F4_7ckpt_dsr_and_kv.png)",
        "",
        "### 5.1. Bảng so sánh triển khai `vdflash_fa` (`13K` & `25K`) và Draft KV Cache",
        "",
        "| Checkpoint (GPU) | 13K Full (τ / ESR / DSR) | 13K Ret10 (τ / ESR / DSR) | 13K Cut (τ / ESR / DSR) | 25K Full (τ / ESR / DSR) | 25K Ret10 (τ / ESR / DSR) | 25K Cut (τ / ESR / DSR) | Draft KV 25K (`Full → Ret10 → Cut` MiB) |",
        "|---|---|---|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        g13 = m["fa"][(13000, "Full")]["gpu"]
        g25 = m["fa"][(25000, "Full")]["gpu"]
        gs = _gpu_short(g25) if g13 == g25 else f"{_gpu_short(g13)}/{_gpu_short(g25)}"
        c = []
        for b in (13000, 25000):
            for a in ("Full", "Ret10", "Cut"):
                x = m["fa"][(b, a)]
                c.append(f"{x['tau_effective']:.3f} / **{x['esr']:.3f}×** / {x['dsr']:.2f}×")
        kv_f = m["fa"][(25000, "Full")]["kv_mib"]
        kv_r = m["fa"][(25000, "Ret10")]["kv_mib"]
        kv_c = m["fa"][(25000, "Cut")]["kv_mib"]
        lines.append(f"| [{sp['short']}]({sp['report']}) (`{gs}`) | {c[0]} | {c[1]} | {c[2]} | {c[3]} | {c[4]} | {c[5]} | {kv_f:.2f} → {kv_r:.2f} → {kv_c:.2f} |")

    lines.extend([
        "",
        "### 5.2. Phân rã Latency `AR vs Spec` (`vdflash_fa` vs `sdpa` tại `25K`) & Áp lực VRAM",
        "",
        "| Checkpoint (GPU 25K) | `25K SDPA` Cut (`ESR / DSR`) | `25K FA` Full: `AR / Spec` (s) [`Prefill + Draft + Verify`] | `25K FA` Cut: `AR / Spec` (s) [`Prefill + Draft + Verify`] | Peak VRAM 25K FA (GiB) |",
        "|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        s25 = m["sweep"][(25000, "Cut")]
        f_full = m["fa"][(25000, "Full")]
        f_cut = m["fa"][(25000, "Cut")]
        def _lat_s(x: dict[str, Any]) -> str:
            base = f"{x['ar_s']:.2f} / {x['spec_s']:.2f}"
            if x["prefill_s"] is not None and x["draft_s"] is not None and x["verify_s"] is not None:
                return f"{base} (`{x['prefill_s']:.2f} + {x['draft_s']:.2f} + {x['verify_s']:.2f}`)"
            return f"{base} (`timers compacted`)"
        vram_s = f"{f_full['peak_vram_gib']:.2f}" if f_full["peak_vram_gib"] is not None else "N/D"
        lines.append(f"| [{sp['short']}]({sp['report']}) (`{_gpu_short(f_full['gpu'])}`) | {s25['esr']:.3f}× / {s25['dsr']:.2f}× | {_lat_s(f_full)} | {_lat_s(f_cut)} | {vram_s} |")

    lines.extend([
        "",
        "**Phân tích triển khai 1A-FA:**",
        "- **`vdflash_fa` đảo chiều từ chậm sang tăng tốc ở context dài cho cả Tree-Draft lẫn DFlash:** Trên `NVIDIA L4`, `MSD-d1 Cut` từ `0.930×` (`SDPA`) tăng lên **`1.069×`** (`FA`, `DSR = 1.306×`) ở `25K` nhờ `Verify` giảm gần một nửa (`5.11s → 2.73s`) và `Draft` chỉ còn `1.50s` (so với `4.24s` ở `Full FA`). `Sparrow-Paper Cut/Ret10` đạt **`1.168×`** (`13K`, `DSR = 1.507×`) và **`1.104× / 1.101×`** (`25K`, `DSR = 1.522×`), dù `Full 25K` vẫn chậm hơn AR (`0.962×`).",
        "- **Chi phí Draft KV Cache của `Sparrow-Paper` cao gấp `8× MSD-d1` và `2.7× DFlash` ở `Full`:** Tại `25K Full`, `Sparrow-Paper` tốn **`194.13 MiB`** (`105.73 MiB` ở `13K`), so với `72.84 MiB` (`DFlash`) và **`24.27 MiB`** (`MSD-d1`). Dùng **`Ret10`** giảm Draft KV của `Sparrow-Paper` **9.4×** (`→ 20.61 MiB`) mà gần như giữ nguyên speedup (`1.101×` vs `1.104×`); dùng **`Cut`** giảm **146×** (`→ 1.33 MiB`).",
        "",
        "## 6. Nhóm 1B · VisualCut & Cơ chế Attention Sink (`400 → 25K`)",
        "",
        "![F5 · Attention Sink & Phân rã vùng Attention tại 25K](figures/F5_7ckpt_attention_sinks.png)",
        "",
        "### 6.1. Sinh tự do `Full vs Zero vs Cut` trên VDC (`τ_effective`) & Chuyển dịch Attention tại `400 → 25K`",
        "",
        "| Checkpoint | `400` `τ_eff` (`Full / Zero / Cut`) | `25K` `τ_eff` (`Full / Zero / Cut`) | `Visual Mass` `400 → 3K → 13K → 25K Full` (%) | `25K` `Visual Mass` (`Full vs Zero`) | `25K` `Gen Target` (`Full → Cut`) | `25K` `Curr Draft` (`Full → Cut`) |",
        "|---|---|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        t4 = " / ".join(f"{m['sweep'][(400, a)]['tau_effective']:.3f}" for a in ("Full", "Zero", "Cut"))
        t25 = " / ".join(f"{m['sweep'][(25000, a)]['tau_effective']:.3f}" for a in ("Full", "Zero", "Cut"))
        vms = " → ".join(f"{100*(m['attn'][(b, 'Full')]['visual_mass'] or 0.0):.1f}" for b in BUDGETS)
        vz = f"{100*(m['attn'][(25000, 'Full')]['visual_mass'] or 0.0):.1f}% / {100*(m['attn'][(25000, 'Zero')]['visual_mass'] or 0.0):.1f}%"
        gf = 100 * (m["attn"][(25000, "Full")]["generated_target_mass"] or 0.0)
        gc = 100 * (m["attn"][(25000, "Cut")]["generated_target_mass"] or 0.0)
        cf = 100 * (m["attn"][(25000, "Full")]["current_draft_mass"] or 0.0)
        cc = 100 * (m["attn"][(25000, "Cut")]["current_draft_mass"] or 0.0)
        lines.append(f"| [{sp['short']}]({sp['report']}) | {t4} | {t25} | {vms} | {vz} | {gf:.1f}% → {gc:.1f}% | {cf:.1f}% → {cc:.1f}% |")

    lines.extend([
        "",
        "**Bằng chứng cơ chế Group 1B (vì sao `Full` sụp và vì sao `Zero` khác `Cut`):**",
        "1. **Cơ chế sụp của `MSD-d1` là ngộp visual flood trực tiếp:** `Visual Mass Full` phình từ **`17.1%` (`400`) → `41.4%` (`3K`) → `66.8%` (`13K`) → `75.3%` (`25K`)**, bóp nghẹt `generated_target` (`10.6%`) và `current_draft` (`7.5%`). Ngay cả ở `25K Zero`, `MSD-d1` vẫn đổ `54.3%` mass vào các visual keys giá trị 0.",
        "2. **`Sparrow-Paper` (`IVSB L18`) phân pha theo ngưỡng độ dài & lộ hiệu ứng vị trí ở `Zero`:** Tại `400` (`0.5%`) và `3K` (`9.8%`), `IVSB` nén `Visual Mass` gần như bằng 0. Nhưng ở `13K` (`57.1%`) và `25K` (`71.8%`), `Visual Mass` vượt ngưỡng, và đáng chú ý nhất là ở **`25K Zero`** (giá trị visual = `0`), `Sparrow-Paper` vẫn rót tới **`73.0%`** attention mass vào các vị trí visual rỗng đó! Hệ quả: `25K Zero` chỉ đạt `τ_eff = 2.454`, kém xa `Cut = 3.228` (nơi mass được giải phóng về `generated_target = 32.9%` và `current_draft = 38.3%`).",
        "3. **Nhóm `DFlash` kháng ngập tốt hơn:** `DFlash Sparrow-E2` giữ `Visual Mass 25K Full` thấp nhất nhóm DFlash (**`39.0%`**, `Zero = 23.7%`), tiếp theo là `DFlash Balanced` (`45.0%`), trong khi `DFlash Sparrow-Smatched` để lọt tới `53.7%` (giải thích đúng `Δτ = +0.493`).",
        "",
        "## 7. Nhóm 2 · Fixed-Trajectory Replay (`Full vs Cut`, `400 → 25K`)",
        "",
        "![F6 · Replay Fixed-Trajectory Full vs Cut](figures/F6_7ckpt_replay_mechanics.png)",
        "",
        "> **Lưu ý protocol Replay:** Các model `DFlash` dùng `cap = 128` tại `400`/`13K` và `cap = 256` (`archived_256`) tại `3K`/`25K`; `DSpark` và 2 model `Tree-Draft` chạy `cap = 128` ở cả 4 budget (`25K`: `50` cặp video mỗi model).",
        "",
        "| Checkpoint | 400 (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ`) | 3K (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ`) | 13K (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ`) | 25K (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ [CI]`) |",
        "|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        c = []
        for b in BUDGETS:
            rp = m["replay"][b]
            base_s = f"{rp['jsd']:.4f} / {100*rp['top1_changed']:.1f}% / {100*rp['hit_full']:.1f}%→{100*rp['hit_cut']:.1f}% ({100*rp['delta_hit']:+.2f} pp)"
            if b == 25000 and rp.get("delta_hit_lo") is not None:
                base_s = f"{rp['jsd']:.4f} / {100*rp['top1_changed']:.1f}% / {100*rp['hit_full']:.1f}%→{100*rp['hit_cut']:.1f}% (**{100*rp['delta_hit']:+.2f}** [{100*rp['delta_hit_lo']:+.2f}, {100*rp['delta_hit_hi']:+.2f}])"
            c.append(base_s)
        lines.append(f"| [{sp['short']}]({sp['report']}) | {c[0]} | {c[1]} | {c[2]} | {c[3]} |")

    lines.extend([
        "",
        "**Phân tích nhóm 2 (trên đúng quỹ đạo AR cố định, tách rời hiệu ứng lan truyền sai số):**",
        "- **`MSD-d1` chịu lệch phân phối cực đại ở `13K–25K`:** Tại `25K`, **`93.1%`** số bước thay đổi token dự đoán `Top-1` khi `Cut`, `JSD` đạt **`0.8516 bit`**, làm `Hit@1` nhảy từ **`6.1%` (`Full`) → `46.3%` (`Cut`)** (`ΔHit@1 = +40.21 [+38.70, +41.60] pp`).",
        "- **`Sparrow-Paper` chứng minh hiện tượng chuyển pha (`400/3K` vs `13K/25K`) ở cấp độ logit:** Ở `400` (`JSD = 0.0026 bit`, `Top-1 đổi 3.5%`) và `3K` (`0.0282 bit`, `13.7%`), phân phối `Full` và `Cut` gần như đồng nhất (`Hit@1 Full = 64.8%` / `60.5%`). Đến `13K–25K`, `JSD` vọt lên `0.4688` → **`0.6062 bit`** (`67.7% Top-1 đổi`) và `Hit@1 Full` rơi về `27.4%` (`ΔHit@1 = +31.68 pp`).",
        "- **Trường hợp `DSpark Balanced`:** Tuy `JSD = 0.3724 bit` (`54.0% Top-1 đổi`) ở `25K`, **`Cut` lại làm giảm `Hit@1` (`23.4% → 21.6%`, `-1.77 pp`)** xuyên suốt cả 4 budget (`-1.11` đến `-2.33 pp`), khớp nhất quán với `1A` và `3`.",
        "",
        "## 8. Nhóm 3 · Khái quát hóa Held-out (`VideoChair`, `VidHalluc`, `MVBench`)",
        "",
        "![F7 · Held-out τ_effective và Speedup ESR trên 7 checkpoints](figures/F7_7ckpt_heldout_tau_speed.png)",
        "",
        "![F8 · Held-out DSR, Parity và Sai khác Chất lượng](figures/F8_7ckpt_heldout_quality_parity.png)",
        "",
        "### 8.1. Tổng hợp `τ_effective`, `ESR ×`, `DSR ×`, `Parity %` & Điểm chất lượng theo Benchmark",
        "",
        "| Checkpoint (GPU) | VideoChair `τ_eff` (F / R10 / C) | VideoChair `ESR · DSR · Parity · ΔRecall / ΔROUGE-L` | VidHalluc `τ_eff` (F / R10 / C) | VidHalluc `ESR · DSR · Parity · ΔAcc` | MVBench `τ_eff` (F / R10 / C) | MVBench `ESR · DSR · Parity · ΔAcc` |",
        "|---|---|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        def _ho_full_cell(ds: str, metric_lbl: str, show_rouge: bool = False) -> tuple[str, str]:
            t_str = " / ".join(f"{m['heldout'][(ds, a)]['tau_effective']:.3f}" for a in ("Full", "Ret10", "Cut"))
            esrs = [m["heldout"][(ds, a)]["esr"] for a in ("Full", "Ret10", "Cut")]
            dsrs = [m["heldout"][(ds, a)]["dsr"] for a in ("Full", "Ret10", "Cut")]
            pars = [m["heldout"][(ds, a)]["parity"] for a in ("Full", "Ret10", "Cut")]
            qvals = [m["quality"].get((ds, a), {}).get("delta") for a in ("Full", "Ret10", "Cut")]
            q_valid = [x for x in qvals if x is not None]
            if not q_valid:
                qd = "N/D"
            elif all(abs(x) < 1e-9 for x in q_valid):
                qd = f"0.000 ({len(q_valid)}/3)"
            else:
                qd = f"{min(q_valid):+.3f}..{max(q_valid):+.3f} ({len(q_valid)}/3)"
            extra = ""
            if show_rouge:
                rvals = [m["rouge_l"].get((ds, a), {}).get("delta") for a in ("Full", "Ret10", "Cut")]
                rv = [x for x in rvals if x is not None]
                extra = f" · RL {min(rv):+.3f}..{max(rv):+.3f}" if rv else " · RL N/D"
            return t_str, f"{min(esrs):.2f}–{max(esrs):.2f}× · {min(dsrs):.2f}–{max(dsrs):.2f}× · {100*min(pars):.0f}–{100*max(pars):.0f}% · {qd}{extra}"

        vc_t, vc_s = _ho_full_cell("videochair", "Recall", show_rouge=True)
        vh_t, vh_s = _ho_full_cell("vidhalluc", "Acc")
        mv_t, mv_s = _ho_full_cell("mvbench", "Acc")
        g_ho = _gpu_short(m["heldout"][("videochair", "Full")]["gpu"])
        lines.append(f"| [{sp['short']}]({sp['report']}) (`{g_ho}`) | {vc_t} | {vc_s} | {vh_t} | {vh_s} | {mv_t} | {mv_s} |")

    lines.extend([
        "",
        "**Phân tích nhóm 3 (Output Contract & Speedup thực tế trên Video ngắn/trung bình, ~1.5K visual tokens):**",
        "- **Bảo toàn chất lượng (Output Contract):** Trên `MVBench` (`500` mẫu trắc nghiệm ngắn), cả **7/7 checkpoint** đạt **100% greedy token parity** (`ΔAccuracy = 0.000` ở mọi mô hình có điểm). Trên `VidHalluc` (`100` mẫu yes/no), tất cả đạt **91–94% parity** với **`ΔAccuracy = 0.000`** tuyệt đối (`AR = 80.0–81.0%`). Trên `VideoChair` (`128` token), khác biệt tie-break BF16 khiến token parity `18–31%`, nhưng chất lượng giữ nguyên (`Δgt_object_recall` trong khoảng `-0.004` đến `+0.0015`; `ΔROUGE-L` trong khoảng `-0.002` đến `+0.003`).",
        "- **Tree-Draft bứt tốc mạnh trên tác vụ sinh tự do VideoChair (`1.54×–1.79×`) & VidHalluc (`1.11×–1.18×`):** Tại ~`1,596` visual tokens của VideoChair, `Sparrow-Paper` chưa bị quá tải ngữ cảnh nên đạt **`τ_eff = 3.37–3.38`**, `ESR = 1.79×` (`DSR = 2.03–2.04×`) đều cả `Full / Ret10 / Cut`. `MSD-d1` khi bật `Ret10 / Cut` nâng `τ_eff` từ `2.465` lên **`3.590 / 3.654`** (`ESR` từ `1.12×` lên **`1.54×–1.55×`** trên `L4`), và trên `VidHalluc Cut` đạt đỉnh **`τ_eff = 4.228`** (`ESR = 1.11×`). Trên `MVBench` (`~4` token trả lời), overhead draft khiến mọi model đều quanh **`0.97×–1.02×`**.",
        "",
        "## 9. Insight Bổ sung (`S1 · S2 · S3`) — Cơ chế Theo Slot, Tiến trình Câu & Vị trí RoPE",
        "",
        "![F9 · Insight S1: Rủi ro trượt tại Slot 1 và Prefix Survival 25K](figures/F9_7ckpt_s1_slot_survival.png)",
        "",
        "![F10 · Insight S2 & S3: Tiến trình câu 3 phần và Bóc tách Zero vs Cut 25K](figures/F10_7ckpt_s2_s3_dynamics.png)",
        "",
        "| Checkpoint | **S1 · Replay 25K** Slot-1 Hazard (`Full → Cut`) | **S1 · Replay 25K** Survival @Slot-3 (`Full → Cut`) | **S1 · Free 25K** Slot-1 Hazard (`Full → Cut`) | **S2 · 25K Output 3 phần** `τ_eff Full` (`Đầu / Giữa / Cuối`) | **S2 · 25K** `0-accept Full → Cut` (%) | **S3 · 25K** `Δ(Zero−Full)` / `Δ(Cut−Zero)` |",
        "|---|---|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        rh_f = m["replay_slots_25k"]["Full"][0]["hazard"]
        rh_c = m["replay_slots_25k"]["Cut"][0]["hazard"]
        rs3_f = next((r["survival"] for r in m["replay_slots_25k"]["Full"] if r["slot"] == 3), None)
        rs3_c = next((r["survival"] for r in m["replay_slots_25k"]["Cut"] if r["slot"] == 3), None)
        fh_f = m["free_slots_25k"]["Full"][0]["hazard"] if m["free_slots_25k"]["Full"] else None
        fh_c = m["free_slots_25k"]["Cut"][0]["hazard"] if m["free_slots_25k"]["Cut"] else None
        f_thirds = [m["thirds_25k"].get(("Full", t), {}).get("tau_effective") for t in (1, 2, 3)]
        t_str = " / ".join(f"{v:.2f}" if v is not None else "N/D" for v in f_thirds) if any(v is not None for v in f_thirds) else "N/D"
        ef_list = [m["thirds_25k"].get(("Full", t), {}).get("empty_frac") for t in (1, 2, 3)]
        ec_list = [m["thirds_25k"].get(("Cut", t), {}).get("empty_frac") for t in (1, 2, 3)]
        if all(v is not None for v in ef_list) and all(v is not None for v in ec_list):
            e_str = f"{100*np.mean(ef_list):.1f}% → {100*np.mean(ec_list):.1f}%"
        else:
            e_str = "N/D"
        dzf = m["sweep"][(25000, "Zero")]["tau_effective"] - m["sweep"][(25000, "Full")]["tau_effective"]
        dcz = m["sweep"][(25000, "Cut")]["tau_effective"] - m["sweep"][(25000, "Zero")]["tau_effective"]
        fh_str = f"{100*fh_f:.1f}% → {100*fh_c:.1f}%" if (fh_f is not None and fh_c is not None) else "N/D"
        rs3_str = f"{100*rs3_f:.1f}% → {100*rs3_c:.1f}%" if (rs3_f is not None and rs3_c is not None) else "N/D"
        lines.append(
            f"| [{sp['short']}]({sp['report']}) | {100*rh_f:.1f}% → {100*rh_c:.1f}% | {rs3_str} | {fh_str} | {t_str} | {e_str} | {dzf:+.3f} / {dcz:+.3f} |"
        )

    lines.extend([
        "",
        "**Tổng hợp 3 phát hiện sâu từ `S1`, `S2`, `S3`:**",
        "1. **`S1 · First Rejection & Prefix Survival (giải phẫu lợi thế và điểm gãy của Tree-Draft vs Block-Diffusion)`:** Ở chế độ **Free Decode `25K`**, cây rẽ nhiều nhánh giúp `MSD-d1 Cut` (`8.2%`) và `Sparrow-Paper Cut/Ret10` (`7.5% / 7.7%`) có tỷ lệ trượt ở depth 1 thấp hơn gấp **~4.5×** so với Block-Diffusion (`33.8%–36.7%`); thậm chí **`54.7%` vòng của `Sparrow-Paper Cut` vượt trọn cả depth 3** (`50.9%` ở `Ret10`, `5.0%` ở `Full`). Nhưng tại `25K Full`, nhiễu context dài phá hủy ngay cả cấu trúc cây `top_k=10` của `MSD-d1`: **`54.1%` vòng Free Decode (và `81.8%` block Replay) trượt ngay từ slot 1** (`survival @Slot-3` rơi về **`0.1%`** Replay / `0.3%` Free).",
        "2. **`S2 · Tiến trình đầu ra 3 phần (Đầu / Giữa / Cuối)`:** Nhóm `DFlash Balanced` giữ độ dài chấp nhận giảm nhẹ dần về cuối câu (`2.29 → 2.20 → 2.19`, `0-accept` tăng từ `31.0% → 35.8%`). Ngược lại, `MSD-d1 Full 25K` bị đánh sập **đồng đều suốt toàn bộ câu trả lời** (`1.56 / 1.55 / 1.53`, `54.5% / 53.7% / 54.2%` vòng không nhận nổi token nào), chứng minh lỗi đến từ context visual nền dài chứ không chỉ tích tụ cuối chuỗi. Khi `Cut`, `0-accept` ở `MSD-d1` giảm xuống `7.5%–9.1%` và ở `Sparrow-Paper` xuống `5.8%–9.1%` (trọn nhánh depth 3 đạt `51.7%–57.7%`).",
        "3. **`S3 · Bóc tách Visual Feature vs Visual Position (`Full → Zero → Cut`)`:** Trên `MSD-d1 25K`, **`Δ(Zero − Full) = +1.184`** chiếm `65.7%` tổng cứu vãn (`+1.803`), phần **`+0.619` còn lại** đến từ `Cut − Zero` (xóa bỏ 24,679 key rỗng). Trái lại, trên **`Sparrow-Paper 25K`**, **`Δ(Cut − Zero) = +0.774`** lại áp đảo **`Δ(Zero − Full) = +0.345`** (`69%` mức hồi phục đến từ việc xóa visual key/RoPE khỏi KV cache!), khớp tuyệt đối với kết quả `Group 1B` rằng `Sparrow-Paper Zero` vẫn giữ `73.0%` mass trên visual keys rỗng. Đối chiếu theo chuẩn §8 của chiến dịch cũ: bản báo cáo `S3 Text-State` trước đây bị tắt/chưa kích hoạt đầy đủ ở 5 checkpoint cũ, và bảng trên bổ sung phép tách `Zero vs Cut` thống nhất cho cả 7 checkpoint.",
        "",
        "## 10. Nhánh Đối chiếu Công bằng · `Tree-Matched (GLANCE N=30 / N=63)` trên cùng `NVIDIA L4` (`vdflash_fa`)",
        "",
        "Để loại bỏ sai lệch do `Block-Diffusion` mặc định chỉ verify tuyến tính 16 token (`Native Default`), nhánh **`TM · Tree-Matched`** gắn trực tiếp bộ dựng cây `GLANCE` (`N=30` khớp `Sparrow-Paper max=30`, `N=63` đối chiếu `MSD-d1 max=59`) lên **cùng phân phối nháp 1-lượt (`1-pass`) của 4 checkpoint `DFlash`** và đo trên **chính GPU Colab `NVIDIA L4` (`vdflash_fa`)** (`3,200 ca spec + 200 AR`, Peak VRAM `15.42 GiB`; `DSpark` ghi `N/A`).",
        "",
        "![F11 · Đối chiếu công bằng Tree-Matched GLANCE N=30 và N=63 trên NVIDIA L4](figures/F11_7ckpt_tree_matched_glance.png)",
        "",
        "### 10.1. Độ dài chấp nhận hiệu dụng `τ_effective` qua 4 budget: `GLANCE N=30` vs `Sparrow` & `GLANCE N=63` vs `MSD-d1`",
        "",
        "| Checkpoint & Cấu hình | Nhãn / Cây | `400` Full → Cut (`Δτ`) | `3K` Full → Cut (`Δτ`) | `13K` Full → Cut (`Δτ`) | `25K` Full → Cut (`Δτ [CI 95%]`) | `25K/400` Full |",
        "|---|---|---|---|---|---|---|",
    ])

    for gspec in GLANCE_MODELS:
        ck = gspec["key"]
        m_nat = by_key[ck]
        nat_25 = f"{m_nat['sweep'][(25000, 'Full')]['tau_effective']:.3f} → {m_nat['sweep'][(25000, 'Cut')]['tau_effective']:.3f} ({m_nat['cut_minus_full'][25000]['mean']:+.3f})"
        for tree, cmp_lbl in ((30, "GLANCE N=30"), (63, "GLANCE N=63")):
            bcells = []
            for b in BUDGETS:
                ft = gcells[(ck, tree, b, "Full")]["tau_effective"]
                ct = gcells[(ck, tree, b, "Cut")]["tau_effective"]
                d = gdeltas[(ck, tree, b)]
                if b == 25000:
                    bcells.append(f"{ft:.3f} → {ct:.3f} (**{d['mean']:+.3f}** [{d['lo']:+.3f}, {d['hi']:+.3f}])")
                else:
                    bcells.append(f"{ft:.3f} → {ct:.3f} ({d['mean']:+.3f})")
            sustain = gcells[(ck, tree, 25000, "Full")]["tau_effective"] / gcells[(ck, tree, 400, "Full")]["tau_effective"]
            tag = f"{cmp_lbl} *(Native 25K: {nat_25})*" if tree == 30 else cmp_lbl
            lines.append(f"| [{gspec['short']}]({by_key[ck]['spec']['report']}) | {tag} | {bcells[0]} | {bcells[1]} | {bcells[2]} | {bcells[3]} | {sustain:.3f}× |")

    lines.append("| [DSpark Bal](DSpark_Balanced/bao_cao.md) | `N/A (markov_head)` | N/A | N/A | N/A | N/A *(Native 25K: 1.946 → 1.824)* | N/A |")
    for cmp_key, t_lbl in (("sparrow_3b", "Tree `max=30` (FA 13K/25K)"), ("msd_d1", "Tree `max=59` (FA 13K/25K)")):
        cm = by_key[cmp_key]
        bcells = []
        for b in BUDGETS:
            src_m = cm["fa"] if (b, "Full") in cm["fa"] else cm["sweep"]
            ft = src_m[(b, "Full")]["tau_effective"]
            ct = src_m[(b, "Cut")]["tau_effective"]
            d = cm["cut_minus_full"][b]
            if b == 25000:
                bcells.append(f"{ft:.3f} → {ct:.3f} (**{d['mean']:+.3f}** [{d['lo']:+.3f}, {d['hi']:+.3f}])")
            else:
                bcells.append(f"{ft:.3f} → {ct:.3f} ({d['mean']:+.3f})")
        sustain = cm["fa"][(25000, "Full")]["tau_effective"] / cm["sweep"][(400, "Full")]["tau_effective"]
        lines.append(f"| [{cm['spec']['short']}]({cm['spec']['report']}) | {t_lbl} | {bcells[0]} | {bcells[1]} | {bcells[2]} | {bcells[3]} | {sustain:.3f}× |")

    lines.extend([
        "",
        "### 10.2. Đối chiếu tốc độ & độ trễ thực tế trên **cùng GPU `NVIDIA L4` (`vdflash_fa`, `13K` & `25K`)**",
        "",
        "| Checkpoint & Cây (`L4 vdflash_fa`) | `13K` Full (`τ / ESR / DSR`) | `13K` Cut (`τ / ESR / DSR`) | `25K` Full (`τ / ESR / DSR`) | `25K` Cut (`τ / ESR / DSR`) | `25K` Decode `Draft + Verify` (`Full` / `Cut`) | `25K` Slot-1 Hazard (`F → C`) | Draft KV 25K (`F → C` MiB) |",
        "|---|---|---|---|---|---|---|---|",
    ])

    for gspec in GLANCE_MODELS:
        ck = gspec["key"]
        for tree in (30, 63):
            f13 = gcells[(ck, tree, 13000, "Full")]
            c13 = gcells[(ck, tree, 13000, "Cut")]
            f25 = gcells[(ck, tree, 25000, "Full")]
            c25 = gcells[(ck, tree, 25000, "Cut")]
            lines.append(
                f"| [{gspec['short']}]({by_key[ck]['spec']['report']}) (`G{tree}`) | "
                f"{f13['tau_effective']:.3f} / **{f13['esr']:.3f}×** / {f13['dsr']:.2f}× | "
                f"{c13['tau_effective']:.3f} / **{c13['esr']:.3f}×** / {c13['dsr']:.2f}× | "
                f"{f25['tau_effective']:.3f} / **{f25['esr']:.3f}×** / {f25['dsr']:.2f}× | "
                f"{c25['tau_effective']:.3f} / **{c25['esr']:.3f}×** / {c25['dsr']:.2f}× | "
                f"`{f25['draft_s']:.2f}+{f25['verify_s']:.2f}s` / `{c25['draft_s']:.2f}+{c25['verify_s']:.2f}s` | "
                f"{100*f25['slot1_hazard']:.1f}% → {100*c25['slot1_hazard']:.1f}% | "
                f"{f25['kv_mib']:.2f} → {c25['kv_mib']:.2f} |"
            )

    for cmp_key, t_lbl in (("sparrow_3b", "max=30"), ("msd_d1", "max=59")):
        cm = by_key[cmp_key]
        f13, c13 = cm["fa"][(13000, "Full")], cm["fa"][(13000, "Cut")]
        f25, c25 = cm["fa"][(25000, "Full")], cm["fa"][(25000, "Cut")]
        h1f = cm["free_slots_25k"]["Full"][0]["hazard"]
        h1c = cm["free_slots_25k"]["Cut"][0]["hazard"]
        lines.append(
            f"| [{cm['spec']['short']}]({cm['spec']['report']}) (`{t_lbl}`) | "
            f"{f13['tau_effective']:.3f} / **{f13['esr']:.3f}×** / {f13['dsr']:.2f}× | "
            f"{c13['tau_effective']:.3f} / **{c13['esr']:.3f}×** / {c13['dsr']:.2f}× | "
            f"{f25['tau_effective']:.3f} / **{f25['esr']:.3f}×** / {f25['dsr']:.2f}× | "
            f"{c25['tau_effective']:.3f} / **{c25['esr']:.3f}×** / {c25['dsr']:.2f}× | "
            f"`{f25['draft_s']:.2f}+{f25['verify_s']:.2f}s` / `{c25['draft_s']:.2f}+{c25['verify_s']:.2f}s` | "
            f"{100*h1f:.1f}% → {100*h1c:.1f}% | "
            f"{f25['kv_mib']:.2f} → {c25['kv_mib']:.2f} |"
        )

    lines.extend([
        "",
        "**4 phát hiện quyết định khi chuẩn hóa về cùng Tree Topology & GPU `NVIDIA L4` (`vdflash_fa`):**",
        "1. **Cả 4 checkpoint `DFlash + GLANCE` vượt cả `Sparrow-Paper` lẫn `MSD-d1` về tốc độ `ESR` & `DSR` tại `13K` và `25K`:** Tại `13K` trên `L4`, `DFlash + G63` đạt **`1.222×–1.237×`** (`DSR 1.70×–1.78×`) và `G30` đạt **`1.200×–1.209×`** (`DSR 1.63×–1.66×`), đều cao hơn **`Sparrow-Paper Cut` (`1.168×`, `DSR 1.51×`)** và **`MSD-d1 Cut` (`1.109×`, `DSR 1.30×`)**. Tại `25K`, **`DFlash Smatched Cut + G63`** dẫn đầu tuyệt đối với **`τ_eff = 3.386`**, **`ESR = 1.143×`**, **`DSR = 1.781×`** (so với `MSD-d1 Cut` `τ=3.384`, `1.069×`, `DSR 1.306×` và `Sparrow Cut` `τ=3.232`, `1.104×`, `DSR 1.522×`).",
        "2. **Đòn bẩy thắng nằm ở `Draft 1-pass (~0.37–0.43s)` vs `Tree AR Draft 3–5 bước (0.77–4.24s)`:** Dù verify bằng chính cấu trúc cây `30` hay `63` nút, `DFlash` chỉ cần **1 forward duy nhất** rồi trích cây từ ma trận logit `[16, V]`. Vì vậy tại `25K L4`, pha `Draft` của `DFlash G63 Cut` chỉ tốn **`0.37–0.38s`** (`Full: 0.41–0.50s`), nhanh gấp **`2.0×–5.2×`** so với `Sparrow-Paper` (`0.77s Cut / 1.93s Full`) và **`4.0×–11.5×`** so với `MSD-d1` (`1.50s Cut / 4.24s Full`).",
        "3. **`GLANCE` cắt giảm rủi ro trượt Slot-1 của `DFlash` xuống ~4–5× và bắt kịp độ dài chấp nhận Tree-Draft:** Ở bản tuyến tính `block=16`, `DFlash` trượt ngay ở slot đầu tới `33.8%–49.2%` số vòng (`τ_eff ~1.75–2.25`). Khi đổi verify thành `GLANCE N=63`, `Slot-1 Hazard` rơi xuống còn **`6.4%–9.6%`** (ngang `Sparrow-Paper Cut 7.5%` và `MSD-d1 Cut 8.2%`), đẩy `τ_eff` ở `400` lên tới **`3.876`** (`V10 Full G63`, `DSR = 2.006×`, `ESR = 1.933×`).",
        "4. **Bảo toàn ưu thế `Full`-context cho `DFlash Balanced` & `Visual-10% Self-Distill`:** Khác với `MSD-d1 Full` (`25K = 1.555`, `0.809×`) và `Sparrow Full` (`2.123`, `0.962×`), **`DFlash V10 Full G63`** và **`DFlash Bal Full G63`** vẫn giữ **`τ_eff = 3.334`** và **`3.303`** tại `25K` (**`ESR = 1.135×`**, `DSR = 1.729× / 1.722×`, độ bền `25K/400 = 0.860× / 0.865×`). Ngược lại, `Smatched` & `E2` giữ đúng quy luật tái sinh mạnh khi `Cut` (`Smatched G63`: `2.660 → 3.386`, **`Δτ = +0.715`**; `E2 G63`: `3.169 → 3.364`, **`Δτ = +0.202`**).",
        "",
        "## 11. Diễn giải Tổng hợp, Giới hạn & Khuyến nghị Lựa chọn Checkpoint",
        "",
        "| Kịch bản triển khai thực tế | Checkpoint & Chế độ khuyên dùng | Hiệu năng kỳ vọng (từ số thực đo) | Rủi ro cần tránh |",
        "|---|---|---|---|",
        "| **Tối đa tốc độ dài hạn (`13K–25K`) với `GLANCE Tree + vdflash_fa`** | **`DFlash Sparrow-Smatched Cut` (`G63`)** hoặc **`DFlash V10/Bal Full` (`G63`)** | **`1.227×–1.237×`** (`13K`), **`1.135×–1.143×`** (`25K`) trên `L4`; `DSR 1.72–1.78×`; `τ=3.30–3.43` | Không dùng `Smatched Full` (`2.660`); nếu giữ `Full`, chọn `V10`/`Bal` |",
        "| **Context dài (`13K–25K`) ở cấu hình `Native Tree` + `Ret10/Cut`** | **`Sparrow-Qwen2.5-VL-3B` (`Ret10` / `Cut`)** | **`1.168×`** (`13K`), **`1.101×–1.104×`** (`25K`) trên `L4`; `τ_eff ~3.22`; KV `194 → 20.6 / 1.3 MiB` | Tránh dùng `Full` ở `25K` (`0.962×`, `KV = 194 MiB`) |",
        "| **Sinh tự do video ngắn/trung bình (`1.5K–3K` tokens)** | **`DFlash V10 Full` (`G63`)** hoặc **`Sparrow-Paper` (`Full/Ret10/Cut`)** | `V10 G63` (`400–3K`): `τ=3.69–3.88`, `ESR=1.63–1.93×`; `Sparrow` VideoChair: **`1.79×`** | `MSD Full` đã tụt ngay từ `1.5K–3K` (`2.47` vs `3.65`) |",
        "| **Bắt buộc giữ `Full` visual context ở `13K–25K` (`vdflash_fa`)** | **`DFlash V10` / `DFlash Balanced` (`G63` hoặc `Native`)** | Bền vững cao (`0.86×–0.88×`), đạt **`1.135×` (`L4 G63`)** / `1.01×–1.05×` (`3090 Native`) | Tránh `MSD-d1 Full` (`0.474×`, `0.809×`), `Sparrow Full 25K` (`0.962×`) & `Smatched Full` |",
        "| **Giảm VRAM Draft KV tối đa mà vẫn đạt speedup** | **`MSD-d1 Cut`** (`0.17 MiB`) hoặc **`DFlash Smatched/E2 Cut + G63`** (`0.54 MiB`) | `DFlash Smatched Cut G63` đạt **`1.227× / 1.143×`** (`L4`, `0.54 MiB`); `MSD Cut` đạt `1.109× / 1.069×` (`0.17 MiB`) | Cẩn trọng nếu tác vụ đòi hỏi nhận diện chi tiết visual fine-grained trong `Cut` |",
        "",
        "**Giới hạn thực nghiệm & trạng thái nghiệm thu:**",
        "1. **Khác biệt GPU giữa các cohort (`A4000` vs `RTX 3090` vs `Colab L4`):** Không so sánh trực tiếp `ESR`/`DSR` tuyệt đối giữa `3090` (`Native DFlash`) và `L4` (`MSD-d1`/`Sparrow-Paper`). Phép so sánh tốc độ công bằng nhất hiện nằm tại **§10 (`NVIDIA L4`, `vdflash_fa`)**, nơi cả 4 `DFlash + GLANCE` và 2 model `Tree-Draft` chạy trên cùng dòng GPU & backend.",
        "2. **Trạng thái `INCOMPLETE §8` của 5 bộ `Native Default` cũ vs `COMPLETE` của `Tree-Draft` & `TM · GLANCE`:** 5 checkpoint cũ ở cấu hình `Native Default` đã chạy đủ `58/58` job (`26,000` ca/cặp), nhưng bị compact `summary_only` khiến 1 phần CI bổ sung, breakdown timer ở 1 số ô `FA`, `normalized_output_third` của `DSpark` và điểm chất lượng `Ret10` Held-out vẫn để `N/D`. Ngược lại, bộ `MSD-d1` + `Sparrow-Paper` (`10,800`) và nhánh bổ sung `TM · GLANCE` 4 `DFlash` (`3,400`) giữ nguyên toàn bộ trace từng mẫu và đạt **COMPLETE**. Nhánh `TM · GLANCE` mới mở cho `VDC-50` (`Full` & `Cut`), chưa mở rộng sang `Held-out` hoặc `Ret10` với `GLANCE`.",
        "",
        "## 12. Phụ lục Bảng CSV, Hình Vẽ & Nguồn Tái Lập",
        "",
        "- **11 bảng CSV tổng hợp (`tables/`):**",
        "  - [Hồ sơ Kiến trúc & Huấn luyện 7 Checkpoints](tables/seven_ckpt_profiles.csv) · [Scorecard C1–C5](tables/seven_ckpt_scorecard.csv) · [Sweep SDPA 1A](tables/seven_ckpt_sweep_sdpa.csv) · [Deployment FA 1A-FA](tables/seven_ckpt_deployment_fa.csv)",
        "  - [Attention 1B](tables/seven_ckpt_attention_summary.csv) · [Replay 2](tables/seven_ckpt_replay_summary.csv) · [Held-out 3](tables/seven_ckpt_heldout_summary.csv)",
        "  - [S1 Slot Survival 25K](tables/seven_ckpt_s1_slots_25k.csv) · [S2 Output Thirds 25K](tables/seven_ckpt_s2_thirds_25k.csv) · [S3 Zero vs Cut](tables/seven_ckpt_s3_zero_cut_25k.csv) · [Tree-Matched GLANCE (4 DFlash vs Sparrow/MSD)](tables/seven_ckpt_tree_matched_glance.csv)",
        "- **12 bộ hình 300 dpi (PNG + PDF, `figures/`):** **`F0` (Hồ sơ Kiến trúc & Huấn luyện 7 Checkpoints)** · `F1` (Cut & Sweep) · `F2` (Long-context & Matrix) · `F3` (ESR Speedup) · `F4` (DSR, KV & Latency) · `F5` (1B Attention Sinks) · `F6` (2 Replay JSD/Top-1/Hit@1) · `F7` (3 Held-out τ & ESR) · `F8` (3 Held-out DSR/Parity/Quality) · `F9` (S1 Slot Hazard & Survival) · `F10` (S2 Output Thirds & S3 Zero/Cut) · **`F11` (`Tree-Matched GLANCE N=30/N=63` trên `L4`)**.",
        "- **Báo cáo chi tiết từng checkpoint:**",
        "  - Block-Diffusion (`58/58` job audited, `INCOMPLETE §8`): [DFlash Balanced](DFlash_Balanced/bao_cao.md) · [DFlash Sparrow-E2](DFlash_Sparrow_E2/bao_cao.md) · [DFlash Visual-10% Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md) · [DFlash Sparrow-Smatched](DFlash_Sparrow_Smatched/bao_cao.md) · [DSpark Balanced](DSpark_Balanced/bao_cao.md)",
        "  - Tree-Draft (`COMPLETE`): [MSD-Qwen2.5VL-3B-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) · [Sparrow-Qwen2.5-VL-3B](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md)",
        f"- **Tài liệu chiến dịch & template:** [Audit 58/58 job và nguồn]({os.path.relpath(CAMPAIGN / 'coverage_report.md', PACK)}) · [Kế hoạch chạy bù 5 checkpoint](KE_HOACH_THUC_NGHIEM_BO_SUNG_5_CHECKPOINT.md) · [Kế hoạch & Nghiệm thu Tree-Matched GLANCE](KE_HOACH_TREE_MATCHED_4_DFLASH_GLANCE.md) · [Template chẩn đoán](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md)",
        "",
    ])

    (PACK / "README.md").write_text("\n".join(lines), encoding="utf-8")


def export_super_report_pdf(md_path: Path, pdf_path: Path) -> None:
    """Render the 7-checkpoint markdown report and embedded figures into an A4 landscape PDF."""
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    pandoc = shutil.which("pandoc") or "/home/hust/anaconda3/bin/pandoc"
    if not chrome:
        raise RuntimeError("google-chrome/chromium not found for PDF export")
    if not Path(pandoc).exists():
        raise RuntimeError(f"pandoc not found at {pandoc}")

    body_html = subprocess.check_output(
        [pandoc, "-f", "gfm", "-t", "html5", str(md_path)],
        text=True,
    )
    base_href = md_path.parent.resolve().as_uri() + "/"
    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<base href="{base_href}">
<title>Siêu tổng hợp đầy đủ đánh giá 7 candidate checkpoint</title>
<style>
  @page {{
    size: A4 landscape;
    margin: 10mm 11mm 12mm 11mm;
  }}
  body {{
    font-family: 'Noto Sans', 'DejaVu Sans', sans-serif;
    font-size: 8.9pt;
    line-height: 1.40;
    color: #1a202c;
    margin: 0;
  }}
  h1 {{
    font-size: 15.5pt;
    color: #102a43;
    border-bottom: 2px solid #1f4e78;
    padding-bottom: 4px;
    margin: 0 0 8px 0;
  }}
  h2 {{
    font-size: 11.6pt;
    color: #1f4e78;
    border-left: 4px solid #1f4e78;
    padding-left: 8px;
    margin: 12px 0 6px 0;
    break-after: avoid;
  }}
  h3 {{
    font-size: 10.0pt;
    color: #243b53;
    margin: 9px 0 4px 0;
    break-after: avoid;
  }}
  p, ul, ol {{
    margin: 4px 0 6px 0;
  }}
  li {{
    margin-bottom: 2.5px;
  }}
  blockquote {{
    background: #f0f4f8;
    border-left: 3px solid #486581;
    margin: 7px 0;
    padding: 5px 9px;
    font-size: 8.4pt;
    color: #243b53;
    break-inside: avoid;
  }}
  code {{
    font-family: 'Noto Sans Mono', 'DejaVu Sans Mono', monospace;
    font-size: 8.0pt;
    background: #f1f5f9;
    padding: 1px 3px;
    border-radius: 3px;
  }}
  th code {{
    background: rgba(255, 255, 255, 0.18);
    color: #ffffff;
  }}
  a {{
    color: #1f4e78;
    text-decoration: none;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 9px 0;
    font-size: 7.4pt;
    line-height: 1.28;
  }}
  thead {{
    display: table-header-group;
  }}
  tr {{
    break-inside: avoid;
  }}
  th {{
    background: #1f4e78;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 4.5px 5px;
    border: 1px solid #183d5d;
  }}
  td {{
    padding: 3.5px 5px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
  .toc-wrap table {{
    margin: 3px 0 4px 0;
    font-size: 7.0pt;
    line-height: 1.18;
  }}
  .toc-wrap th, .toc-wrap td {{
    padding: 2.0px 4.5px;
  }}
  img {{
    display: block;
    max-width: 100%;
    max-height: 118mm;
    width: auto;
    height: auto;
    margin: 4px auto 6px auto;
    break-inside: avoid;
  }}
  p:has(> img) {{
    break-inside: avoid;
    margin: 5px 0;
  }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    with tempfile.TemporaryDirectory(prefix="vdflash_pdf_") as tmpdir:
        html_file = Path(tmpdir) / "report.html"
        html_file.write_text(html_doc, encoding="utf-8")
        subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--allow-file-access-from-files",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path.resolve()}",
                html_file.resolve().as_uri(),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )


def main() -> None:
    fig_dir = PACK / "figures"
    tables_dir = PACK / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    models = [
        _load_old_checkpoint(spec) if spec["kind"] == "old" else _load_new_checkpoint(spec)
        for spec in CHECKPOINTS
    ]
    glance_data = _load_dflash_glance_tree()

    _plot_f0_architecture_and_training(fig_dir)
    _plot_f1_cut_and_sweep(models, fig_dir)
    _plot_f2_long_context(models, fig_dir)
    _plot_f3_speedup_all_budgets(models, fig_dir)
    _plot_f4_dsr_and_kv(models, fig_dir)
    _plot_f5_attention(models, fig_dir)
    _plot_f6_replay(models, fig_dir)
    _plot_f7_heldout(models, fig_dir)
    _plot_f8_heldout_quality_parity(models, fig_dir)
    _plot_f9_s1_slots(models, fig_dir)
    _plot_f10_s2_s3_dynamics(models, fig_dir)
    _plot_f11_tree_matched_glance(models, glance_data, fig_dir)
    _write_tables_and_report(models, glance_data, tables_dir)
    pdf_out = PACK / "Bao_cao_sieu_tong_hop_7_checkpoints.pdf"
    export_super_report_pdf(PACK / "README.md", pdf_out)
    print(f"Built full 7-checkpoint super-report at {PACK / 'README.md'} and {pdf_out} with 12 figure pairs and 11 CSV tables.")


if __name__ == "__main__":
    main()
