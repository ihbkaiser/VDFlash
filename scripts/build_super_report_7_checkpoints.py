"""Build the 7-checkpoint super-synthesis report, comparative CSV tables, and figures.

Combines the 5 audited block-diffusion checkpoints in
``markdown/Sieu_tonghop_danhgia_checkpoints/`` with the 2 newly diagnosed
tree-draft checkpoints (``msd_d1`` and ``sparrow_3b``) from
``results/checkpoint_diagnostics_20261208/shared/``.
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
        "arch": "Tree depth=5, top_k=10, max=59",
        "report": "../Baocao_MSD_d1_3B_20261208/bao_cao.md",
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


def _fmt(val: float | None, lo: float | None = None, hi: float | None = None, *, digits: int = 3, suffix: str = "") -> str:
    if val is None:
        return "N/D"
    out = f"{val:.{digits}f}{suffix}"
    if lo is not None and hi is not None:
        out += f" [{lo:.{digits}f}, {hi:.{digits}f}]"
    return out


def _load_old_checkpoint(spec: dict[str, Any]) -> dict[str, Any]:
    folder = PACK / spec["key"] / "tables"
    timing_raw = read_csv(folder / "campaign_timing_summary.csv")
    contrasts_raw = read_csv(folder / "campaign_timing_contrasts.csv")
    replay_raw = read_csv(folder / "campaign_replay_summary.csv")
    attn_raw = read_csv(folder / "campaign_attention_summary.csv")
    qual_raw = read_csv(folder / "campaign_timing_quality.csv")

    sweep: dict[tuple[int, str], dict[str, Any]] = {}
    fa: dict[tuple[int, str], dict[str, Any]] = {}
    heldout: dict[tuple[str, str], dict[str, Any]] = {}

    for r in timing_raw:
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
            "kv_mib": (_f(r["draft_kv_bytes_peak"]) / (1024**2)) if _f(r["draft_kv_bytes_peak"]) is not None else None,
            "gpu": r["gpu"],
            "backend": r["backend"],
            "n": int(r["n"]),
            "ar_s": _f(r["ar_total_s"]),
            "spec_s": _f(r["spec_total_s"]),
            "prefill_s": _f(r["spec_prefill_s"]),
            "draft_s": _f(r["draft_forward_s"]),
            "verify_s": _f(r["verify_s"]),
        }
        b = int(r["budget"])
        if r["group"] in ("sweep", "zero"):
            sweep[(b, r["arm"])] = entry
        elif r["group"] == "deployment":
            fa[(b, r["arm"])] = entry
        elif r["group"] == "heldout":
            heldout[(r["dataset"], r["arm"])] = entry

    cut_minus_full: dict[int, dict[str, Any]] = {}
    for b in BUDGETS:
        ft = sweep[(b, "Full")]["tau_effective"]
        ct = sweep[(b, "Cut")]["tau_effective"]
        cut_minus_full[b] = {"mean": (ct - ft) if (ft is not None and ct is not None) else None, "lo": None, "hi": None}
    for r in contrasts_raw:
        if (
            r["scope"] == "same_run_sample_paired"
            and r["group"] == "sweep"
            and r["left"] == "Cut"
            and r["right"] == "Full"
            and r["metric"] == "tau_effective"
        ):
            cut_minus_full[int(r["budget"])] = {
                "mean": _f(r["value"]),
                "lo": _f(r["lo"]),
                "hi": _f(r["hi"]),
            }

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
        }

    attn: dict[tuple[int, str], dict[str, float | None]] = {}
    for b in BUDGETS:
        for cond in ("Full", "Ret75", "Ret50", "Ret25", "Cut", "Zero"):
            by_m = {
                r["metric"]: _f(r["mean"])
                for r in attn_raw
                if int(r["budget"]) == b and r["arm"] == cond
            }
            if by_m:
                attn[(b, cond)] = {
                    "visual_mass": by_m.get("visual_mass"),
                    "question_mass": by_m.get("question_text_mass"),
                    "generated_target_mass": by_m.get("generated_target_hidden_mass"),
                    "current_draft_mass": by_m.get("current_draft_query_mass"),
                }

    quality: dict[tuple[str, str], dict[str, Any]] = {}
    for r in qual_raw:
        ds, arm, m = r["dataset"], r["arm"], r["metric"]
        target_m = "gt_object_recall" if ds == "videochair" else "accuracy"
        if m != target_m:
            continue
        quality[(ds, arm)] = {
            "metric": m,
            "ar": _f(r["ar"]),
            "spec": _f(r["spec"]),
            "delta": _f(r["delta"]),
            "delta_lo": _f(r["delta_lo"]),
            "delta_hi": _f(r["delta_hi"]),
        }

    audit = json.loads((PACK / spec["key"] / "provenance.json").read_text())
    return {
        "spec": spec,
        "sweep": sweep,
        "fa": fa,
        "cut_minus_full": cut_minus_full,
        "replay": replay,
        "attn": attn,
        "heldout": heldout,
        "quality": quality,
        "audit_cases": audit.get("executed_or_reused", 5200),
    }


def _pack_est(est: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    return (est.get("mean"), est.get("lo"), est.get("hi"))


def _load_new_checkpoint(spec: dict[str, Any]) -> dict[str, Any]:
    prefix = spec["arm_prefix"]
    sweep: dict[tuple[int, str], dict[str, Any]] = {}
    fa: dict[tuple[int, str], dict[str, Any]] = {}
    cut_minus_full: dict[int, dict[str, Any]] = {}

    for b in BUDGETS:
        sdir = SHARED_NEW / f"vdc50_{b}_sdpa"
        summary = json.loads((sdir / "summary.json").read_text())
        gpu = summary.get("gpu_name", "unknown")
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
            }
        ct = _paired_arm_contrast(rows, "Cut", "Full", "tau_effective")
        if ct:
            cut_minus_full[b] = {"mean": ct["mean"], "lo": ct["lo"], "hi": ct["hi"]}

        fdir = SHARED_NEW / f"vdc50_{b}_fa"
        if fdir.is_dir():
            fsummary = json.loads((fdir / "summary.json").read_text())
            fgpu = fsummary.get("gpu_name", "unknown")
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
        }
        by_c: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in csv.DictReader((mdir / "case_attention_summary.csv").open()):
            by_c[row["visual_condition"]].append(row)
        for raw_c, std_c in COND_MAP.items():
            grp = by_c.get(raw_c, [])
            if not grp:
                continue
            attn[(b, std_c)] = {
                "visual_mass": float(np.mean([float(x["visual_mass"]) for x in grp])),
                "question_mass": float(np.mean([float(x["question_mass"]) for x in grp])),
                "generated_target_mass": float(np.mean([float(x["generated_target_mass"]) for x in grp])),
                "current_draft_mass": float(np.mean([float(x["current_draft_mass"]) for x in grp])),
            }

    heldout: dict[tuple[str, str], dict[str, Any]] = {}
    quality: dict[tuple[str, str], dict[str, Any]] = {}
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

    return {
        "spec": spec,
        "sweep": sweep,
        "fa": fa,
        "cut_minus_full": cut_minus_full,
        "replay": replay,
        "attn": attn,
        "heldout": heldout,
        "quality": quality,
        "audit_cases": 5400,
    }


def _plot_f1_cut_and_sweep(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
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
    axes[0].set_title("F1a · Phản ứng với Visual Cut theo ngữ cảnh")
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
    axes[1].set_title("F1b · Đường cong Visual Retention tại 25K")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.2, ncol=2, loc="upper left", frameon=True)
    fig.suptitle("So sánh 7 checkpoints · Phản ứng Visual Cut & Đường cong Retention 25K", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F1_7ckpt_visual_cut_sweep")


def _plot_f2_long_context(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        full_vals = [m["sweep"][(b, "Full")]["tau_effective"] for b in BUDGETS]
        axes[0].plot(
            bx, full_vals, label=sp["short"], color=sp["color"],
            linestyle=sp["ls"], marker=sp["marker"], linewidth=2.1, markersize=6.5,
        )
    axes[0].set_xticks(bx)
    axes[0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0].set_xlabel("Visual token budget (Full SDPA)")
    axes[0].set_ylabel("τ_effective (Full)")
    axes[0].set_title("F2a · Suy giảm τ_effective ở Full-context (400 → 25K)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.2, ncol=2, loc="lower left", frameon=True)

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
    axes[1].set_xlim(0.0, 1.12)
    axes[1].set_xlabel("Tỷ lệ giữ τ_effective (càng gần 1.0 càng bền vững)")
    axes[1].set_title("F2b · Hệ số bền vững ngữ cảnh dài (Full)")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(fontsize=8.5, loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[1].text(w + 0.012, bar.get_y() + bar.get_height() / 2, f"{w:.3f}×", va="center", fontsize=8)
    fig.suptitle("So sánh 7 checkpoints · Độ sụp đổ Context Dài ở chế độ Full", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F2_7ckpt_long_context_collapse")


def _plot_f3_speedup_all_budgets(models: list[dict[str, Any]], fig_dir: Path) -> None:
    """Plot 2x2 End-to-End Speedup (ESR) across SDPA (400..25K) and vdflash_fa (13K, 25K)."""
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.2))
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
        labels = []
        for m in models:
            g = m["fa"][(budget, "Full")]["gpu"]
            gt = "L4" if "L4" in g else ("A4000" if "A4000" in g else "3090")
            labels.append(f"{m['spec']['short']} ({gt})")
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

    fig.suptitle("So sánh Speedup (ESR ×) trên toàn bộ 7 checkpoints · SDPA (400 → 25K) & vdflash_fa (13K, 25K)", fontsize=12.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    _save_fig(fig, fig_dir / "F3_7ckpt_speedup_all_budgets")


def _plot_f4_dsr_and_kv(models: list[dict[str, Any]], fig_dir: Path) -> None:
    """Plot Decode Speedup Ratio (DSR) at 13K/25K vdflash_fa and 25K Draft KV Cache."""
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.4))
    y = np.arange(len(models))
    h = 0.25

    for idx, budget, title in (
        (0, 13000, "F4a · Decode Speedup DSR × (13K vdflash_fa)"),
        (1, 25000, "F4b · Decode Speedup DSR × (25K vdflash_fa)"),
    ):
        ax = axes[idx]
        labels = []
        for m in models:
            g = m["fa"][(budget, "Full")]["gpu"]
            gt = "L4" if "L4" in g else ("A4000" if "A4000" in g else "3090")
            labels.append(f"{m['spec']['short']} ({gt})")
        for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#1f4e78"), ("Ret10", "#b45309"), ("Cut", "#b03a2e"))):
            vals = [m["fa"][(budget, arm)]["dsr"] for m in models]
            bars = ax.barh(y + offset, vals, height=h, label=arm, color=col)
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 0.012, bar.get_y() + bar.get_height() / 2, f"{w:.2f}×", va="center", fontsize=7.2)
        ax.axvline(1.0, color="#333333", linestyle="--", linewidth=1.1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if idx == 0 else [])
        ax.invert_yaxis()
        ax.set_xlim(0.45, 1.72)
        ax.set_xlabel("DSR × (tốc độ riêng pha decode)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
    axes[0].legend(fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.09), frameon=True)
    axes[1].legend(fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.09), frameon=True)

    ax_kv = axes[2]
    for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#2b5c8f"), ("Ret10", "#d97706"), ("Cut", "#dc2626"))):
        kvs = [max(0.05, m["fa"][(25000, arm)]["kv_mib"]) for m in models]
        bars = ax_kv.barh(y + offset, kvs, height=h, label=arm, color=col)
        for bar in bars:
            w = bar.get_width()
            ax_kv.text(w * 1.06, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=7.2)
    ax_kv.set_xscale("log")
    ax_kv.set_yticks(y)
    ax_kv.set_yticklabels([])
    ax_kv.invert_yaxis()
    ax_kv.set_xlim(0.1, 480)
    ax_kv.set_xlabel("Peak Draft KV Cache 25K (MiB, trục log)")
    ax_kv.set_title("F4c · Draft KV Cache 25K")
    ax_kv.grid(axis="x", alpha=0.25)
    ax_kv.legend(fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.09), frameon=True)

    fig.suptitle("So sánh 7 checkpoints · Decode Speedup (DSR ×) dưới vdflash_fa & Áp lực Draft KV Cache", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F4_7ckpt_dsr_and_kv")


def _plot_f5_replay(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        axes[0].plot(bx, [m["replay"][b]["jsd"] for b in BUDGETS], label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.0)
        axes[1].plot(bx, [100 * m["replay"][b]["delta_hit"] for b in BUDGETS], label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.0)
    axes[0].set_xticks(bx); axes[0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0].set_xlabel("Budget"); axes[0].set_ylabel("JSD(Full || Cut) [bits]")
    axes[0].set_title("F4a · Phân kỳ phân phối logit")
    axes[0].grid(alpha=0.25)

    axes[1].axhline(0.0, color="#444444", linestyle=":", linewidth=1.0)
    axes[1].set_xticks(bx); axes[1].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[1].set_xlabel("Budget"); axes[1].set_ylabel("ΔHit@1 (Cut − Full) [điểm %]")
    axes[1].set_title("F4b · Mức cải thiện Hit@1 khi Cut")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.8, loc="upper left", frameon=True)

    y = np.arange(len(models))
    h = 0.36
    full25 = [100 * m["replay"][25000]["hit_full"] for m in models]
    cut25 = [100 * m["replay"][25000]["hit_cut"] for m in models]
    b1 = axes[2].barh(y - h / 2, full25, height=h, label="25K Full Hit@1", color="#5b9bd5")
    b2 = axes[2].barh(y + h / 2, cut25, height=h, label="25K Cut Hit@1", color="#b03a2e")
    axes[2].set_yticks(y); axes[2].set_yticklabels([m["spec"]["short"] for m in models])
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 72)
    axes[2].set_xlabel("Target Hit@1 (%) tại Replay 25K")
    axes[2].set_title("F4c · Hit@1 tuyệt đối Full vs Cut ở 25K")
    axes[2].grid(axis="x", alpha=0.25)
    axes[2].legend(fontsize=8.2, loc="upper right", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[2].text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.5)
    fig.suptitle("So sánh 7 checkpoints · Cơ chế Replay Quỹ đạo Cố định (Full vs Cut)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F5_7ckpt_replay_mechanics")


def _plot_f6_attention(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.1))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        vals = [100 * (m["attn"].get((b, "Full"), {}).get("visual_mass") or 0.0) for b in BUDGETS]
        axes[0].plot(bx, vals, label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.1)
    axes[0].set_xticks(bx); axes[0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0].set_xlabel("Visual token budget (Full)")
    axes[0].set_ylabel("Visual Attention Mass (%)")
    axes[0].set_title("F5a · Tỷ trọng attention đổ vào visual tokens (Full)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.0, loc="upper left", frameon=True)

    y = np.arange(len(models))
    vis25 = np.array([100 * (m["attn"].get((25000, "Full"), {}).get("visual_mass") or 0.0) for m in models])
    q25 = np.array([100 * (m["attn"].get((25000, "Full"), {}).get("question_mass") or 0.0) for m in models])
    gen25 = np.array([100 * (m["attn"].get((25000, "Full"), {}).get("generated_target_mass") or 0.0) for m in models])
    cur25 = np.array([100 * (m["attn"].get((25000, "Full"), {}).get("current_draft_mass") or 0.0) for m in models])
    rest25 = np.clip(100.0 - vis25 - q25 - gen25 - cur25, 0.0, 100.0)

    axes[1].barh(y, vis25, label="Visual tokens", color="#e45756")
    axes[1].barh(y, q25, left=vis25, label="Question", color="#f58518")
    axes[1].barh(y, gen25, left=vis25 + q25, label="Generated target", color="#54a24b")
    axes[1].barh(y, cur25, left=vis25 + q25 + gen25, label="Current draft", color="#4c78a8")
    axes[1].barh(y, rest25, left=vis25 + q25 + gen25 + cur25, label="System/Other", color="#bab0ac")
    axes[1].set_yticks(y); axes[1].set_yticklabels([m["spec"]["short"] for m in models])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Phân bổ Attention Mass (%) tại 25K Full")
    axes[1].set_title("F5b · Phân rã vùng attention tại 25K Full")
    axes[1].legend(fontsize=8.2, ncol=3, loc="upper center", bbox_to_anchor=(0.48, -0.15), frameon=True)
    fig.suptitle("So sánh 7 checkpoints · Cơ chế Attention Sink vào Visual Context", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F6_7ckpt_attention_sinks")


def _plot_f7_heldout(models: list[dict[str, Any]], fig_dir: Path) -> None:
    """Plot 2x3 Held-out comparison: tau_effective (top) and ESR speedup (bottom)."""
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.9))
    datasets = (("videochair", "VideoChair (N=100)"), ("vidhalluc", "VidHalluc (N=100)"), ("mvbench", "MVBench (N=500)"))
    y = np.arange(len(models))
    h = 0.25
    for idx, (ds, title) in enumerate(datasets):
        labels = []
        for m in models:
            g = m["heldout"][(ds, "Full")]["gpu"]
            gt = "L4" if "L4" in g else ("3090" if "3090" in g else "A4000")
            labels.append(f"{m['spec']['short']} ({gt})")

        ax_t = axes[0, idx]
        for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#1f4e78"), ("Ret10", "#d97706"), ("Cut", "#b03a2e"))):
            vals = [m["heldout"][(ds, arm)]["tau_effective"] for m in models]
            bars = ax_t.barh(y + offset, vals, height=h, label=arm, color=col)
            for bar in bars:
                w = bar.get_width()
                ax_t.text(w + 0.05, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=6.9)
        ax_t.set_yticks(y)
        ax_t.set_yticklabels([m["spec"]["short"] for m in models] if idx == 0 else [])
        ax_t.invert_yaxis()
        ax_t.set_xlim(0, 4.95)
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
        ax_s.invert_yaxis()
        ax_s.set_xlim(0.75, 2.02)
        ax_s.set_xlabel("ESR × (vs AR cùng phiên GPU)")
        ax_s.set_title(f"{title} · Speedup ESR ×")
        ax_s.grid(axis="x", alpha=0.25)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, fontsize=9.0, frameon=True)
    fig.suptitle("So sánh 7 checkpoints · Khái quát hóa Held-out: τ_effective & Speedup ESR × (SDPA)", fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save_fig(fig, fig_dir / "F7_7ckpt_heldout_tau_speed")


def _write_tables_and_report(models: list[dict[str, Any]], tables_dir: Path) -> None:
    score_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    fa_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    attn_rows: list[dict[str, Any]] = []
    held_rows: list[dict[str, Any]] = []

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
            "replay_25k_delta_hit1_pp": 100 * m["replay"][25000]["delta_hit"],
            "full_13k_vs_400": d13,
            "full_25k_vs_400": d25,
            "best_fa_esr": best_fa["esr"],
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
        for (ds, arm), h in sorted(m["heldout"].items()):
            q = m["quality"].get((ds, arm), {})
            held_rows.append({
                "checkpoint": sp["label"], "family": sp["family"], "dataset": ds, "arm": arm,
                **h, "quality_metric": q.get("metric"), "quality_ar": q.get("ar"),
                "quality_spec": q.get("spec"), "quality_delta": q.get("delta"),
            })

    write_csv(tables_dir / "seven_ckpt_scorecard.csv", score_rows)
    write_csv(tables_dir / "seven_ckpt_sweep_sdpa.csv", sweep_rows)
    write_csv(tables_dir / "seven_ckpt_deployment_fa.csv", fa_rows)
    write_csv(tables_dir / "seven_ckpt_replay_summary.csv", replay_rows)
    write_csv(tables_dir / "seven_ckpt_attention_summary.csv", attn_rows)
    write_csv(tables_dir / "seven_ckpt_heldout_summary.csv", held_rows)

    lines: list[str] = [
        "# Siêu tổng hợp đánh giá 7 candidate checkpoint (Block-Diffusion vs Tree-Draft)",
        "",
        "Tổng hợp toàn bộ dữ liệu thực nghiệm chẩn đoán trên nền target `Qwen/Qwen2.5-VL-3B-Instruct` (`bf16`) cho **7 candidate checkpoint** thuộc 2 nhánh kiến trúc:",
        "- **5 checkpoint Block-Diffusion (05–07/12/2026):** Đã audit đủ **58/58 job chạy bù** (mỗi checkpoint **5.200 ca/cặp**, tổng **26.000 ca/cặp**). Trạng thái báo cáo ghi **INCOMPLETE theo §8** do thiếu một số chuỗi từng mẫu/CI sau khi compact `summary_only`.",
        "- **2 checkpoint Tree-Draft mới (08–10/12/2026):** `MSD-Qwen2.5VL-3B-d1` (`depth=5, top_k=10, max_nodes=59, rope=1d`) và `Sparrow-Qwen2.5-VL-3B` (`depth=3, top_k=8, max_nodes=30, IVSB layer 18`). Đã chạy mới trọn bộ 5 nhóm và đạt trạng thái **COMPLETE** (`0` ô thiếu).",
        "",
        "> **Lưu ý đối chiếu phần cứng:** Các mốc `400` & `3K` đo trên `NVIDIA RTX A4000`; `13K` & `25K` của 5 checkpoint cũ đo trên `NVIDIA GeForce RTX 3090` (riêng `DSpark 13K` trên `A4000`), còn `13K`, `25K` và `Held-out` của `MSD-d1` & `Sparrow-Paper` đo trên Colab `NVIDIA L4`. Chỉ số `ESR ×` dùng `Target AR` ghép cặp cùng phiên trên chính GPU đó; các chỉ số `τ_effective`, `Δτ_eff`, `Draft KV MiB`, `Replay JSD/Hit@1`, `Attention Mass`, `Parity` và `Quality` là bất biến phần cứng.",
        "",
        "## 1. Chỉ mục & Scorecard tổng hợp C1–C5 (7 checkpoints)",
        "",
        "| Checkpoint | Nhánh | Kiến trúc | Trạng thái | C1 · Δτ_eff (Cut−Full) ở 25K | C2 · Replay 25K (JSD / ΔHit@1) | C3 · Bền vững Full (13K/400 · 25K/400) | C4 · ESR FA cao nhất (GPU) | C5 · Held-out (ô điểm · Parity) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for m, sc in zip(models, score_rows):
        sp = m["spec"]
        c1 = _fmt(m["cut_minus_full"][25000]["mean"], m["cut_minus_full"][25000].get("lo"), m["cut_minus_full"][25000].get("hi"))
        c2 = f"{sc['replay_25k_jsd_bit']:.4f} bit / {100 * m['replay'][25000]['delta_hit']:+.2f} pp"
        c3 = f"{sc['full_13k_vs_400']:.3f}× · {sc['full_25k_vs_400']:.3f}×"
        gpu_s = "L4" if "L4" in sc["best_fa_gpu"] else ("A4000" if "A4000" in sc["best_fa_gpu"] else "3090")
        c4 = f"{sc['best_fa_esr']:.3f}× ({sc['best_fa_cell']}, {gpu_s})"
        c5 = f"{sc['heldout_quality_cells']} · {sc['heldout_parity_min']:.1%}–{sc['heldout_parity_max']:.1%}"
        lines.append(f"| [{sp['label']}]({sp['report']}) | {sp['family']} | `{sp['arch']}` | {sp['status']} | {c1} | {c2} | {c3} | {c4} | {c5} |")

    lines.extend([
        "",
        "## 2. Nhóm 1A · Phản ứng với Visual Cut & Độ sụp đổ Context Dài (`SDPA`, `400 → 25K`)",
        "",
        "![F1 · Phản ứng Cut và Sweep 25K](figures/F1_7ckpt_visual_cut_sweep.png)",
        "",
        "![F2 · Độ bền vững context dài Full](figures/F2_7ckpt_long_context_collapse.png)",
        "",
        "| Checkpoint | 400 Full → Cut (Δτ) | 3K Full → Cut (Δτ) | 13K Full → Cut (Δτ) | 25K Full → Cut (Δτ) | 25K Ret10 τ_eff | 25K Zero τ_eff |",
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
        r10 = m["sweep"][(25000, "Ret10")]["tau_effective"]
        zr = m["sweep"][(25000, "Zero")]["tau_effective"]
        lines.append(f"| [{sp['short']}]({sp['report']}) | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {r10:.3f} | {zr:.3f} |")

    lines.extend([
        "",
        "**Phân tích nhóm 1A (hai chế độ phân tách rõ theo kiến trúc):**",
        "- **Hai checkpoint Tree-Draft (`MSD-d1` và `Sparrow-Paper`) bộc lộ hiệu ứng sụp đổ ngữ cảnh dài cực mạnh ở `Full`, nhưng bùng nổ khi `Cut`/`Ret10`:**",
        "  - `MSD-d1` tụt từ `τ_eff = 3.273` (`400 Full`) xuống `1.659` (`13K Full`, mất `49.3%`) và **`1.550`** (`25K Full`, hệ số bền vững chỉ **`0.474×`**). Khi `Cut` bỏ visual KV của draft, `τ_eff` nhảy vọt trở lại **`3.353`** (`Δτ = +1.803` tại `25K`). Ngay cả `Ret10` giữ `10%` visual vẫn khôi phục lên `2.289` (`13K`: `2.407`).",
        "  - `Sparrow-Paper 3B` (cơ chế `IVSB layer 18`) gần như miễn nhiễm với visual tokens trong vùng ngắn/trung (`400`: `Δτ = -0.003`; `3K`: `Δτ = +0.032`, `Full τ_eff = 3.320–3.424`), nhưng sụp mạnh khi vượt ra ngoài phân phối huấn luyện lên `13K` (`Full = 2.358`, `Δτ = +0.892`) và `25K` (`Full = 2.109`, `Δτ = +1.119`). Điểm đặc biệt của `Sparrow-Paper`: chỉ cần **`Ret10` (`2,468` visual tokens)** đã khôi phục gần như toàn bộ hiệu năng của `Cut` (`τ_eff = 3.164` vs `3.228` tại `25K`; `3.223` vs `3.250` tại `13K`).",
        "- **Nhóm Block-Diffusion (`DFlash` / `DSpark`) bền vững hơn ở `Full`, ngoại trừ biến thể đồng hóa chiều dài ngắn `Sparrow-Smatched`:**",
        "  - `DFlash Balanced` và `DFlash Visual-10% Self-Distill` giữ `Full` rất ổn định (`25K/400 = 0.884×` và `0.859×`), `Cut` gần như trung tính hoặc hơi giảm nhẹ ở `400–13K` (`Δτ = -0.106` đến `+0.056`), và đạt đỉnh nhẹ ở **`Ret10`** (`2.320` và `2.344` ở `25K SDPA`).",
        "  - `DFlash Sparrow-E2` có cơ chế cân bằng rất sạch: ít bị tụt ở `Full` (`2.091` ở `25K`, `0.838×`), tăng nhẹ và đều khi `Ret10`/`Cut` (`2.253`/`2.245`, `Δτ = +0.153`).",
        "  - `DFlash Sparrow-Smatched` phản ứng trung gian (`25K Full` tụt về `1.752`, `Cut` cứu lên `2.245`, `Δτ = +0.493`), tương đồng về bản chất với `Sparrow-Paper` ở mức độ nhẹ hơn.",
        "  - `DSpark Balanced` là checkpoint duy nhất mà `Cut` làm giảm `τ_eff` ở mọi budget (`Δτ = -0.078` đến `-0.122`), cho thấy draft phụ thuộc trực tiếp vào visual context hơn dù mức `τ_eff` nền thấp (`1.82–2.10`).",
        "",
        "## 3. Nhóm 1A & 1A-FA · Speedup Thực Đo (`ESR ×`, `DSR ×`) & Áp lực Draft KV Cache",
        "",
        "![F3 · Speedup ESR 7 checkpoints qua các budget SDPA và vdflash_fa](figures/F3_7ckpt_speedup_all_budgets.png)",
        "",
        "![F4 · Decode Speedup DSR và Draft KV Cache 25K](figures/F4_7ckpt_dsr_and_kv.png)",
        "",
        "| Checkpoint (GPU) | 13K Full (τ / ESR) | 13K Ret10 (τ / ESR) | 13K Cut (τ / ESR) | 25K Full (τ / ESR) | 25K Ret10 (τ / ESR) | 25K Cut (τ / ESR) | KV 25K Full → Ret10 → Cut (MiB) |",
        "|---|---|---|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        g13 = m["fa"][(13000, "Full")]["gpu"]
        g25 = m["fa"][(25000, "Full")]["gpu"]
        gs = ("L4" if "L4" in g25 else "3090") if g13 == g25 else "A4000/3090"
        c = []
        for b in (13000, 25000):
            for a in ("Full", "Ret10", "Cut"):
                x = m["fa"][(b, a)]
                c.append(f"{x['tau_effective']:.3f} / **{x['esr']:.3f}×**")
        kv_f = m["fa"][(25000, "Full")]["kv_mib"]
        kv_r = m["fa"][(25000, "Ret10")]["kv_mib"]
        kv_c = m["fa"][(25000, "Cut")]["kv_mib"]
        lines.append(f"| [{sp['short']}]({sp['report']}) (`{gs}`) | {c[0]} | {c[1]} | {c[2]} | {c[3]} | {c[4]} | {c[5]} | {kv_f:.2f} → {kv_r:.2f} → {kv_c:.2f} |")

    lines.extend([
        "",
        "**Phân tích triển khai & bộ nhớ Draft KV:**",
        "- **Chi phí Draft KV Cache của `Sparrow-Paper` cao gấp ~8× `MSD-d1` và ~2.7× `DFlash` ở chế độ `Full`:** Tại `25K Full`, `Sparrow-Paper` chiếm tới **`194.13 MiB`** (`105.73 MiB` ở `13K`), so với `72.84 MiB` ở `DFlash` và chỉ `24.27 MiB` ở `MSD-d1`. Khi bật **`Ret10`**, Draft KV của `Sparrow-Paper` giảm **9.4×** (`194.13 → 20.61 MiB`), và ở **`Cut`** giảm **146×** (`→ 1.33 MiB`), đưa về cùng mặt bằng bộ nhớ cực nhẹ (`0.17 MiB` ở `MSD-d1 Cut`, `0.54 MiB` ở `DFlash Cut`).",
        "- **Speedup thực tế (`vdflash_fa`) dưới `13K–25K`:**",
        "  - Trên `NVIDIA L4`, khi dùng `Cut`/`Ret10`, `Sparrow-Paper` đạt **`1.168×`** ở `13K` (`Ret10` & `Cut`) và **`1.104×` / `1.101×`** ở `25K`; `MSD-d1 Cut` đạt **`1.109×`** (`13K`) và **`1.069×`** (`25K`), dù cả hai đều chậm hơn AR ở `25K Full` (`0.809×` và `0.962×`). Nguyên nhân: `Cut` vừa nâng `τ_eff` lên `3.21–3.38`, vừa cắt thẳng thời gian `Draft+Verify` của `MSD-d1` tại `25K FA` từ `4.24s + 5.92s` xuống còn `1.50s + 2.73s` (và `Sparrow-Paper` từ `1.93s + 4.36s` xuống `0.77s + 2.84s`).",
        "  - Trên `RTX 3090`, nhóm `DFlash` đạt **`1.048×–1.058×`** ở `13K` và **`1.019×–1.031×`** ở `25K` (`Ret10` hoặc `Cut`), trong đó `DFlash Balanced` / `Visual-10%` / `Sparrow-E2` giữ được `DSR` dương (`1.12×–1.22×`), còn `DFlash Sparrow-Smatched Full` bị chậm hơn AR (`0.964×` ở `25K`).",
        "",
        "## 4. Nhóm 1B & 2 · Cơ chế Attention Sink & Fixed-Trajectory Replay",
        "",
        "![F5 · Replay Fixed-Trajectory Full vs Cut](figures/F5_7ckpt_replay_mechanics.png)",
        "",
        "![F6 · Attention Sink vào Visual Context](figures/F6_7ckpt_attention_sinks.png)",
        "",
        "| Checkpoint | Visual Mass Full (`400 → 25K`) | 400 Replay (JSD / Full → Cut Hit@1 / Δ) | 13K Replay (JSD / Full → Cut Hit@1 / Δ) | 25K Replay (JSD / Full → Cut Hit@1 / Δ) |",
        "|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        vm4 = m["attn"][(400, "Full")]["visual_mass"]
        vm25 = m["attn"][(25000, "Full")]["visual_mass"]
        rep_cells = []
        for b in (400, 13000, 25000):
            rp = m["replay"][b]
            rep_cells.append(f"{rp['jsd']:.4f} / {100*rp['hit_full']:.1f}% → {100*rp['hit_cut']:.1f}% ({100*rp['delta_hit']:+.2f} pp)")
        lines.append(f"| [{sp['short']}]({sp['report']}) | {100*vm4:.1f}% → {100*vm25:.1f}% | {rep_cells[0]} | {rep_cells[1]} | {rep_cells[2]} |")

    lines.extend([
        "",
        "**Bằng chứng cơ chế thống nhất giữa Group 1B và Group 2 (giải thích nguyên nhân gốc rễ):**",
        "1. **Cơ chế sụp đổ của `MSD-d1` là ngộp attention vào visual context dài:** Khi tăng context từ `400` lên `25K` dưới chế độ `Full`, `Visual Mass` trong attention của `MSD-d1` phình từ **`17.1%` → `41.4%` (`3K`) → `66.8%` (`13K`) → `75.3%` (`25K`)**, bóp nghẹt attention vào ngữ cảnh text đang sinh (`current_draft` giảm `14.3% → 7.5%`). Hệ quả trực tiếp trên `Replay`: `Hit@1` ở `Full` rơi tự do từ **`43.6%` (`400`) → `9.0%` (`13K`) → `6.1%` (`25K`)**, còn `Cut` giữ nguyên quỹ đạo ở **`46.3%`** (`ΔHit@1 = +40.21 pp`, `JSD = 0.8516 bit`).",
        "2. **Cơ chế phân pha bất ngờ của `Sparrow-Paper 3B` (`IVSB` gãy ở ngoài ngưỡng dài):** Ở `400` và `3K`, `IVSB layer 18` đẩy `Visual Mass Full` xuống rất thấp (**`0.5%`** ở `400`, **`9.8%`** ở `3K`), nên `Full` gần như trùng `Cut` (`JSD = 0.003` và `0.028` bit; `Hit@1 Full` `64.8%` / `60.5%`). Nhưng khi lên `13K` và `25K`, cơ chế chọn lọc mềm không chặn nổi dòng visual token quá dài — `Visual Mass` nhảy vọt lên **`57.1%` (`13K`)** và **`71.8%` (`25K`)**, kéo `Hit@1 Full` tụt từ `60.5% → 33.9% → 27.4%` (`JSD = 0.6062 bit`, `ΔHit@1 Cut − Full = +31.68 pp`).",
        "3. **Vì sao `DFlash` (nhất là `Sparrow-E2` và `Balanced`) kháng ngập tốt hơn nhiều ở `Full`:** Tại `25K Full`, `Visual Mass` của `DFlash Sparrow-E2` chỉ dừng ở **`39.0%`** (và `Balanced` `45.0%`), `JSD` giữ rất nhỏ (`0.1169` và `0.1532` bit), khiến độ lệch `ΔHit@1` chỉ **`+1.73 pp`** và **`+0.46 pp`**. Riêng `DFlash Sparrow-Smatched` để lọt nhiều visual mass hơn (`53.7%` ở `25K`), tạo độ lệch trung gian (`+5.91 pp`).",
        "",
        "## 5. Nhóm 3 · Khái quát hóa trên 3 Benchmark Held-out (`VideoChair`, `VidHalluc`, `MVBench`)",
        "",
        "![F7 · Held-out τ_effective và Speedup ESR trên 7 checkpoints](figures/F7_7ckpt_heldout_tau_speed.png)",
        "",
        "| Checkpoint (GPU) | VideoChair `τ_eff` (Full / Ret10 / Cut) | VideoChair ESR / Parity / ΔRecall | VidHalluc `τ_eff` (Full / Ret10 / Cut) | VidHalluc ESR / Parity / ΔAcc | MVBench `τ_eff` (Full / Ret10 / Cut) | MVBench ESR / Parity / ΔAcc |",
        "|---|---|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        def _ho_str(ds: str, metric_name: str, digits: int = 3) -> tuple[str, str]:
            t_str = " / ".join(f"{m['heldout'][(ds, a)]['tau_effective']:.3f}" for a in ("Full", "Ret10", "Cut"))
            esrs = [m["heldout"][(ds, a)]["esr"] for a in ("Full", "Ret10", "Cut")]
            pars = [m["heldout"][(ds, a)]["parity"] for a in ("Full", "Ret10", "Cut")]
            qvals = [m["quality"].get((ds, a), {}).get("delta") for a in ("Full", "Ret10", "Cut")]
            q_valid = [x for x in qvals if x is not None]
            if not q_valid:
                qd = "N/D"
            elif all(abs(x) < 1e-9 for x in q_valid):
                qd = f"0.000 ({len(q_valid)}/3)"
            else:
                qd = f"{min(q_valid):+.{digits}f}..{max(q_valid):+.{digits}f} ({len(q_valid)}/3)"
            return t_str, f"{min(esrs):.2f}–{max(esrs):.2f}× / {100*min(pars):.0f}–{100*max(pars):.0f}% / {qd}"

        vc_t, vc_s = _ho_str("videochair", "gt_object_recall")
        vh_t, vh_s = _ho_str("vidhalluc", "accuracy")
        mv_t, mv_s = _ho_str("mvbench", "accuracy")
        g_ho = "L4" if "L4" in m["heldout"][("videochair", "Full")]["gpu"] else "A4000"
        lines.append(f"| [{sp['short']}]({sp['report']}) (`{g_ho}`) | {vc_t} | {vc_s} | {vh_t} | {vh_s} | {mv_t} | {mv_s} |")

    lines.extend([
        "",
        "**Phân tích chất lượng & tốc độ Held-out:**",
        "- **Tính bảo toàn chất lượng tác vụ (Output Contract):** Trên `MVBench` (500 mẫu trắc nghiệm ngắn), cả **7/7 checkpoint** đạt **100% greedy parity** (và `ΔAccuracy = 0.000` ở mọi model có điểm). Trên `VidHalluc` (100 mẫu), tất cả đạt **91–94% parity** với `ΔAccuracy = 0.000` tuyệt đối. Trên `VideoChair` (mô tả dài 128 token), parity dao động `18–31%` do khác tie-break FP/BF16, nhưng sai khác `gt_object_recall` đều cực nhỏ (`-0.004` đến `+0.0015`).",
        "- **Lợi thế `τ_effective` của Tree-Draft ở sinh tự do trên Video ngắn/trung bình:** Trên `VideoChair`, `MSD-d1 Cut/Ret10` (`3.654` / `3.590`) và `Sparrow-Paper` (`3.368–3.382`) đạt độ dài chấp nhận cao hơn ~`+0.9–1.2 token/vòng` so với nhóm `DFlash` (`2.28–2.54`). Trên `VidHalluc`, `MSD-d1 Cut` (`4.228`) và `Sparrow-Paper Cut` (`3.230`) cũng cao hơn rõ rệt (`DFlash`: `1.87–2.41`). Trên `MVBench` (câu trả lời cực ngắn, `max_new_tokens=64`), biên độ chênh lệch thu hẹp (`1.72–2.62` cho `MSD-d1`/`DFlash`, `2.03` cho `Sparrow-Paper`) vì phần lớn chuỗi kết thúc chỉ sau 1–3 token.",
        "",
        "## 6. Kết luận tổng hợp & Khuyến nghị lựa chọn checkpoint",
        "",
        "1. **Nếu cần triển khai thực tế ở context dài (`13K–25K` dưới `vdflash_fa`) với `Ret10` hoặc `Cut`:**",
        "   - **Nhánh Tree-Draft:** **`Sparrow-Qwen2.5-VL-3B` (`Ret10` / `Cut`)** cho speedup trên `L4` cao nhất (**`1.168×`** ở `13K`, **`1.101×–1.104×`** ở `25K`) kèm `τ_eff ~3.22` ổn định và `Draft KV` giảm từ `194 MiB` xuống `20.6 MiB` (`Ret10`) / `1.33 MiB` (`Cut`). **`MSD-d1 Cut`** đạt `τ_eff` cao nhất (`3.366–3.384`) và `1.109×` (`13K`) / `1.069×` (`25K`), nhưng **không dùng được ở `Full`** (`0.788×–0.809×` FA; `1.550` SDPA) vì sụp đổ `Visual Mass` (`75.3%`).",
        "   - **Nhánh Block-Diffusion (`RTX 3090`):** **`DFlash Balanced` / `DFlash Visual-10% Self-Distill` / `DFlash Sparrow-E2`** đạt **`1.048×–1.058×`** (`13K`) và **`1.019×–1.031×`** (`25K`), đồng thời **chịu tải tốt cả ở chế độ `Full`** mà không bị sụp đổ thảm khốc.",
        "2. **Nếu yêu cầu độ bền vững ở chế độ `Full` (không được phép cắt/lọc visual context):** **`DFlash Balanced`** (`τ_eff = 2.250` ở `25K`, `25K/400 = 0.884×`) và **`DFlash Visual-10% Self-Distill`** / **`DFlash Sparrow-E2`** vượt trội rõ rệt so với hai tree-draft (`MSD-d1` rơi xuống `1.550`, `Sparrow-Paper` rơi xuống `2.109` kèm KV `194.13 MiB`).",
        "3. **Bài học thiết kế rút ra:** `IVSB` ở `Sparrow-Paper` chỉ giữ được miễn nhiễm visual flood trong vùng độ dài được huấn luyện (`400–3K`, `Visual Mass < 10%`); muốn tree-draft chạy ổn định ở `13K–25K` mà không cần `Cut` cứng, cần kết hợp **training hoặc calibration chống tràn visual token ở budget cao (`13K–25K`)** (như cơ chế mà `DFlash Sparrow-E2` / `Visual-10%` đã kiểm soát `Visual Mass ≤ 39–52%`), hoặc triển khai trực tiếp với **`Ret10` / `Cut` dưới `vdflash_fa`**.",
        "",
        "## 7. Phụ lục bảng số liệu & nguồn đối chiếu",
        "",
        "- **Bảng CSV tổng hợp 7 checkpoints:** [Scorecard C1–C5](tables/seven_ckpt_scorecard.csv) · [Sweep SDPA](tables/seven_ckpt_sweep_sdpa.csv) · [Deployment FA](tables/seven_ckpt_deployment_fa.csv) · [Replay](tables/seven_ckpt_replay_summary.csv) · [Attention](tables/seven_ckpt_attention_summary.csv) · [Held-out](tables/seven_ckpt_heldout_summary.csv)",
        "- **Báo cáo chi tiết từng checkpoint:**",
        "  - Block-Diffusion (58/58 job audited, `INCOMPLETE §8`): [DFlash Balanced](DFlash_Balanced/bao_cao.md) · [DFlash Sparrow-E2](DFlash_Sparrow_E2/bao_cao.md) · [DFlash Visual-10% Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md) · [DFlash Sparrow-Smatched](DFlash_Sparrow_Smatched/bao_cao.md) · [DSpark Balanced](DSpark_Balanced/bao_cao.md)",
        "  - Tree-Draft (`COMPLETE`): [MSD-Qwen2.5VL-3B-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) · [Sparrow-Qwen2.5-VL-3B](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md)",
        f"- **Tài liệu chiến dịch & template:** [Audit 58/58 job và nguồn]({os.path.relpath(CAMPAIGN / 'coverage_report.md', PACK)}) · [Kế hoạch chạy bù 5 checkpoint](KE_HOACH_THUC_NGHIEM_BO_SUNG_5_CHECKPOINT.md) · [Template chẩn đoán](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md)",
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
<title>Siêu tổng hợp đánh giá 7 candidate checkpoint</title>
<style>
  @page {{
    size: A4 landscape;
    margin: 11mm 12mm 13mm 12mm;
  }}
  body {{
    font-family: 'Noto Sans', 'DejaVu Sans', sans-serif;
    font-size: 9.2pt;
    line-height: 1.42;
    color: #1a202c;
    margin: 0;
  }}
  h1 {{
    font-size: 16pt;
    color: #102a43;
    border-bottom: 2px solid #1f4e78;
    padding-bottom: 4px;
    margin: 0 0 8px 0;
  }}
  h2 {{
    font-size: 12pt;
    color: #1f4e78;
    border-left: 4px solid #1f4e78;
    padding-left: 8px;
    margin: 14px 0 6px 0;
    break-after: avoid;
  }}
  p, ul, ol {{
    margin: 4px 0 6px 0;
  }}
  li {{
    margin-bottom: 3px;
  }}
  blockquote {{
    background: #f0f4f8;
    border-left: 3px solid #486581;
    margin: 8px 0;
    padding: 6px 10px;
    font-size: 8.6pt;
    color: #243b53;
    break-inside: avoid;
  }}
  code {{
    font-family: 'Noto Sans Mono', 'DejaVu Sans Mono', monospace;
    font-size: 8.2pt;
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
    margin: 7px 0 10px 0;
    font-size: 7.7pt;
    line-height: 1.3;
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
    padding: 5px 6px;
    border: 1px solid #183d5d;
  }}
  td {{
    padding: 4px 6px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
  img {{
    display: block;
    max-width: 100%;
    max-height: 124mm;
    width: auto;
    height: auto;
    margin: 5px auto 7px auto;
    break-inside: avoid;
  }}
  p:has(> img) {{
    break-inside: avoid;
    margin: 6px 0;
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

    _plot_f1_cut_and_sweep(models, fig_dir)
    _plot_f2_long_context(models, fig_dir)
    _plot_f3_speedup_all_budgets(models, fig_dir)
    _plot_f4_dsr_and_kv(models, fig_dir)
    _plot_f5_replay(models, fig_dir)
    _plot_f6_attention(models, fig_dir)
    _plot_f7_heldout(models, fig_dir)
    _write_tables_and_report(models, tables_dir)
    pdf_out = PACK / "Bao_cao_sieu_tong_hop_7_checkpoints.pdf"
    export_super_report_pdf(PACK / "README.md", pdf_out)
    print(f"Built 7-checkpoint super-report at {PACK / 'README.md'} and {pdf_out} with 7 figure pairs and 6 CSV tables.")


if __name__ == "__main__":
    main()
