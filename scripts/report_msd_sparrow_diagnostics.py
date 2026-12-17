"""Build full 11-section diagnostic reports and 8 PNG/PDF figures for MSD-3B and Sparrow-3B."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.report_checkpoint_timing import cluster_estimate, paired_timing_estimate, score_predictions

BUDGETS = (400, 3000, 13000, 25000)
SWEEP_ARMS = ("Full", "Ret75", "Ret50", "Ret25", "Ret10", "Cut", "Zero")
RETENTION_LEVELS = (
    ("Cut", 0),
    ("Ret10", 10),
    ("Ret25", 25),
    ("Ret50", 50),
    ("Ret75", 75),
    ("Full", 100),
)
COLORS = {
    "Full": "#1f4e78",
    "Ret75": "#5b9bd5",
    "Ret50": "#0f766e",
    "Ret25": "#52681d",
    "Ret10": "#b45309",
    "Cut": "#b03a2e",
    "Zero": "#6b5b95",
}
FIGURES = {
    "F1": ("F1_campaign", "Cut và Zero"),
    "F2": ("F2_campaign", "Sweep retention"),
    "F3": ("F3_campaign_attention", "Attention"),
    "F4": ("F4_campaign", "Timing triển khai"),
    "F5": ("F5_campaign_replay", "Fixed trajectory replay"),
    "F6": ("F6_campaign", "Held-out"),
    "S1": ("S1_campaign_slots", "First rejection theo slot"),
    "S2": ("S2_campaign_iterations", "Draft iteration và output progress"),
}
BOOTSTRAP_SEED = 20261204
BOOTSTRAP_REPS = 2000


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap_ci(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(arr), size=(BOOTSTRAP_REPS, len(arr)))
    means = arr[draws].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"n": int(len(arr)), "mean": float(arr.mean()), "lo": float(lo), "hi": float(hi)}


def _fmt_est(est: dict[str, Any], suffix: str = "", scale: float = 1.0) -> str:
    if est.get("mean") is None:
        return "N/D"
    m = est["mean"] * scale
    if est.get("lo") is not None and est.get("hi") is not None:
        return f"{m:.3f}{suffix} [{est['lo'] * scale:.3f}, {est['hi'] * scale:.3f}]"
    return f"{m:.3f}{suffix}"


def _save_fig(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _extract_arm_metrics(rows: list[dict[str, Any]], arm_name: str) -> dict[str, Any] | None:
    matched = [r for r in rows if arm_name in (r.get("arms") or {})]
    if not matched:
        return None

    def cluster_for(key: str, *, valid_tau_only: bool = False) -> dict[str, Any]:
        pairs = []
        for r in matched:
            arm = r["arms"][arm_name]
            val = arm.get(key)
            if valid_tau_only and arm.get("tau_effective") is None:
                val = None
            pairs.append((str(r["sample_id"]), val))
        return cluster_estimate(pairs)

    tau_p = cluster_for("tau_proposal", valid_tau_only=True)
    tau_e = cluster_for("tau_effective", valid_tau_only=True)
    esr = cluster_for("esr")
    dsr = cluster_for("dsr")
    vis_kept = _bootstrap_ci([float(r["arms"][arm_name]["visual_tokens_retained"]) for r in matched])
    kv_mib = _bootstrap_ci([float(r["arms"][arm_name].get("draft_kv_bytes_peak", 0)) / (1024**2) for r in matched])
    parity = sum(bool(r["arms"][arm_name]["parity"]) for r in matched) / len(matched)
    ar_len = float(np.mean([r["target_output_tokens"] for r in matched]))
    spec_len = float(np.mean([r["arms"][arm_name]["spec_output_tokens"] for r in matched]))
    return {
        "n": len(matched),
        "n_tau": tau_e["n"],
        "tau_proposal": tau_p,
        "tau_effective": tau_e,
        "esr": esr,
        "dsr": dsr,
        "parity": parity,
        "visual_kept": vis_kept["mean"],
        "kv_mib": kv_mib["mean"],
        "ar_len": ar_len,
        "spec_len": spec_len,
        "ar_total_s": float(np.mean([r["target_generate_time_s"] for r in matched])),
        "spec_total_s": float(np.mean([r["arms"][arm_name]["speculative_total_time_s"] for r in matched])),
        "spec_decode_s": float(np.mean([r["arms"][arm_name]["speculative_decode_time_s"] for r in matched])),
        "prefill_s": float(np.mean([r["arms"][arm_name]["target_prefill_time_s"] for r in matched])),
        "select_s": float(np.mean([r["arms"][arm_name]["visual_selection_time_s"] for r in matched])),
        "draft_s": float(np.mean([r["arms"][arm_name]["draft_forward_time_s"] for r in matched])),
        "verify_s": float(np.mean([r["arms"][arm_name]["target_verifier_time_s"] for r in matched])),
    }


def _paired_arm_contrast(rows: list[dict[str, Any]], left_arm: str, right_arm: str, metric: str) -> dict[str, Any] | None:
    left_rows = [
        {"sample_id": r["sample_id"], "video_cluster": r["sample_id"], "ar_output_hash": r["target_output_sha256"], metric: r["arms"][left_arm].get(metric)}
        for r in rows if left_arm in (r.get("arms") or {})
    ]
    right_rows = [
        {"sample_id": r["sample_id"], "video_cluster": r["sample_id"], "ar_output_hash": r["target_output_sha256"], metric: r["arms"][right_arm].get(metric)}
        for r in rows if right_arm in (r.get("arms") or {})
    ]
    if not left_rows or not right_rows:
        return None
    by_id_r = {r["sample_id"]: r for r in right_rows}
    paired = [(l, by_id_r[l["sample_id"]]) for l in left_rows if l["sample_id"] in by_id_r and l["ar_output_hash"] == by_id_r[l["sample_id"]]["ar_output_hash"]]
    if not paired:
        return None
    return paired_timing_estimate(paired, metric)


def _compute_free_slot_and_iter_stats(rows: list[dict[str, Any]], arm_name: str, budget: int, tree_depth: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    matched = [r for r in rows if arm_name in (r.get("arms") or {})]
    if not matched:
        return [], []
    slot_buckets: dict[int, dict[str, Any]] = defaultdict(lambda: {"videos": set(), "blocks": 0, "risk": 0, "reject": 0})
    iter_buckets: dict[tuple[str, int], list[float]] = defaultdict(list)

    for r in matched:
        sid = str(r["sample_id"])
        arm = r["arms"][arm_name]
        acc_list = arm.get("accepted_draft_tokens_per_round", [])
        cap_list = arm.get("proposal_capacity_per_round", [])
        eff_list = arm.get("effective_tokens_per_round", [])
        valid_list = arm.get("valid_acceptance_rounds", [])
        n_rounds = len(acc_list)
        for r_idx, (acc, cap, eff, is_valid) in enumerate(zip(acc_list, cap_list, eff_list, valid_list), 1):
            if not is_valid:
                continue
            iter_buckets[("round", r_idx)].append(float(eff))
            third = min(3, ((r_idx - 1) * 3) // max(1, n_rounds) + 1)
            iter_buckets[("third", third)].append(float(eff))
            iter_buckets[("empty_third", third)].append(1.0 if acc == 0 else 0.0)
            iter_buckets[("full_third", third)].append(1.0 if (cap > 0 and acc >= cap) else 0.0)
            for s in range(1, tree_depth + 1):
                if s > cap:
                    break
                b = slot_buckets[s]
                b["videos"].add(sid)
                b["blocks"] += 1
                if acc >= s - 1:
                    b["risk"] += 1
                    if acc == s - 1:
                        b["reject"] += 1

    slot_rows = []
    for s, b in sorted(slot_buckets.items()):
        surv = ((b["risk"] - b["reject"]) / b["blocks"]) if b["blocks"] else 0.0
        haz = (b["reject"] / b["risk"]) if b["risk"] else None
        slot_rows.append({
            "budget": budget, "evidence": "Sinh tự do", "arm": arm_name, "slot": s,
            "videos": len(b["videos"]), "blocks_total": b["blocks"],
            "risk_set": b["risk"], "first_rejects": b["reject"],
            "survival": surv, "hazard": haz,
        })
    iter_rows = []
    for (axis, idx), vals in sorted(iter_buckets.items()):
        iter_rows.append({"budget": budget, "arm": arm_name, "axis": axis, "index": idx, "n": len(vals), "mean": float(np.mean(vals))})
    return slot_rows, iter_rows


def _load_heldout_quality(rows: list[dict[str, Any]], dataset: str, arm_name: str) -> dict[str, Any] | None:
    matched = [r for r in rows if arm_name in (r.get("arms") or {})]
    if not matched:
        return None
    ar_scores: list[float] = []
    spec_scores: list[float] = []
    ar_rouge: list[float] = []
    spec_rouge: list[float] = []
    deltas: list[float] = []
    rouge_deltas: list[float] = []

    for r in matched:
        meta = r.get("meta") or {}
        ar_s = score_predictions(dataset, meta, r.get("target_prediction_text", ""))
        sp_s = score_predictions(dataset, meta, r["arms"][arm_name].get("spec_prediction_text", ""))
        if dataset == "videochair":
            ar_scores.append(ar_s["gt_object_recall"])
            spec_scores.append(sp_s["gt_object_recall"])
            deltas.append(sp_s["gt_object_recall"] - ar_s["gt_object_recall"])
            ar_rl = ar_s.get("rouge_l_max", ar_s.get("rouge_l", 0.0))
            sp_rl = sp_s.get("rouge_l_max", sp_s.get("rouge_l", 0.0))
            ar_rouge.append(ar_rl)
            spec_rouge.append(sp_rl)
            rouge_deltas.append(sp_rl - ar_rl)
        else:
            ar_scores.append(ar_s["accuracy"])
            spec_scores.append(sp_s["accuracy"])
            deltas.append(sp_s["accuracy"] - ar_s["accuracy"])

    out = {
        "dataset": dataset,
        "arm": arm_name,
        "metric": "gt_object_recall" if dataset == "videochair" else "accuracy",
        "n": len(matched),
        "ar": _bootstrap_ci(ar_scores),
        "spec": _bootstrap_ci(spec_scores),
        "delta": _bootstrap_ci(deltas),
    }
    if dataset == "videochair":
        out["rouge_l"] = {
            "ar": _bootstrap_ci(ar_rouge),
            "spec": _bootstrap_ci(spec_rouge),
            "delta": _bootstrap_ci(rouge_deltas),
        }
    return out


def _plot_f1(title: str, sweep_stats: dict[tuple[int, str], dict[str, Any]], contrasts: list[dict[str, Any]], dest: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    xs = list(range(len(BUDGETS)))
    for arm in ("Full", "Ret10", "Cut", "Zero"):
        ys, los, his, valid_x = [], [], [], []
        for xi, b in enumerate(BUDGETS):
            st = sweep_stats.get((b, arm))
            if st and st["tau_effective"]["mean"] is not None:
                valid_x.append(xi)
                ys.append(st["tau_effective"]["mean"])
                los.append(st["tau_effective"]["mean"] - (st["tau_effective"]["lo"] or st["tau_effective"]["mean"]))
                his.append((st["tau_effective"]["hi"] or st["tau_effective"]["mean"]) - st["tau_effective"]["mean"])
        if valid_x:
            fmt = "D" if arm == "Zero" else "o-"
            ax1.errorbar(valid_x, ys, yerr=[los, his], fmt=fmt, label=arm, color=COLORS[arm], capsize=3)
    ax1.set_xticks(xs, ["400", "3K", "13K", "25K"])
    ax1.set_title("Free-running mean (τ effective)")
    ax1.set_xlabel("VDC50 budget")
    ax1.set_ylabel("Effective tokens per round")
    ax1.legend(frameon=False, ncol=2)
    ax1.grid(alpha=0.25)

    ylabels = []
    for row_idx, row in enumerate(contrasts):
        m = row["est"]["mean"]
        lo = row["est"]["lo"]
        hi = row["est"]["hi"]
        ylabels.append(f"{row['budget']} · {row['label']}")
        if m is not None:
            ax2.errorbar([m], [row_idx], xerr=[[m - lo], [hi - m]], fmt="o", color=COLORS.get(row["left"], "#333333"), capsize=3)
    ax2.axvline(0.0, color="#666666", linestyle="--", linewidth=1)
    ax2.set_yticks(range(len(ylabels)), ylabels, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_title("Paired 95% CI contrasts")
    ax2.set_xlabel("Δ τ effective")
    ax2.grid(axis="x", alpha=0.25)
    fig.suptitle(f"{title} · F1 Visual context", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, dest)


def _plot_f2(title: str, sweep_stats: dict[tuple[int, str], dict[str, Any]], dest: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    ret_xs = [pct for _, pct in RETENTION_LEVELS]
    b_colors = {400: "#1f4e78", 3000: "#0f766e", 13000: "#b45309", 25000: "#b03a2e"}
    panels = [
        (0, 0, "tau_effective", "Effective tokens per round"),
        (0, 1, "esr", "ESR (×)"),
        (0, 2, "dsr", "DSR (×)"),
        (1, 0, "delta_tau", "Δ τ effective vs Full"),
        (1, 1, "visual_kept", "Retained visual tokens"),
        (1, 2, "kv_mib", "Draft KV peak (MiB)"),
    ]
    for r, c, key, ptitle in panels:
        ax = axes[r, c]
        for b in BUDGETS:
            xs, ys = [], []
            full_tau = (sweep_stats.get((b, "Full")) or {}).get("tau_effective", {}).get("mean")
            for arm, pct in RETENTION_LEVELS:
                st = sweep_stats.get((b, arm))
                if not st:
                    continue
                if key in ("tau_effective", "esr", "dsr"):
                    val = st[key]["mean"]
                elif key == "delta_tau":
                    t = st["tau_effective"]["mean"]
                    val = (t - full_tau) if (t is not None and full_tau is not None) else None
                else:
                    val = st[key]
                if val is not None:
                    xs.append(pct)
                    ys.append(val)
            if xs:
                ax.plot(xs, ys, "o-", label=("400" if b == 400 else f"{b//1000}K"), color=b_colors[b])
        if key in ("esr", "dsr"):
            ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1)
        if key == "delta_tau":
            ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1)
        ax.set_xticks(ret_xs)
        ax.set_title(ptitle)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(title="Budget", frameon=False, fontsize=8)
    fig.suptitle(f"{title} · F2 SDPA retention sweep", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, dest)


def _attn_metric(row: dict[str, Any], flat_key: str, region: str, field: str) -> float | None:
    val = row.get(flat_key)
    if val not in (None, ""):
        return float(val)
    nested = ((row.get("overall_regions") or {}).get(region) or {}).get(field)
    return float(nested) if nested not in (None, "") else None


def _plot_f3(title: str, attn_rows: list[dict[str, Any]], dest: Path) -> None:
    layer_ids = sorted(
        {
            int(k)
            for r in attn_rows
            for k in (r.get("by_layer") or {}).keys()
        }
    )
    multi_layer = len(layer_ids) > 1
    if multi_layer:
        fig, all_axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
        top_axes = all_axes[0]
        bot_axes = all_axes[1]
    else:
        fig, top_axes = plt.subplots(1, 3, figsize=(13, 4.2))
        bot_axes = None

    conds = [("full", "Full"), ("zero", "Zero"), ("cut", "Cut"), ("retained_75", "Ret75"), ("retained_50", "Ret50"), ("retained_25", "Ret25")]
    xs = list(range(len(BUDGETS)))
    for cond_key, label in conds:
        vm_x, vm_y, vd_y, gt_y = [], [], [], []
        for xi, b in enumerate(BUDGETS):
            sub = [r for r in attn_rows if int(r["target_visual_tokens"]) == b and r["visual_condition"] == cond_key]
            if sub:
                vm_vals = [v for v in (_attn_metric(r, "visual_mass", "visual", "mass") for r in sub) if v is not None]
                vd_vals = [v for v in (_attn_metric(r, "visual_density", "visual", "density") for r in sub) if v is not None]
                gt_vals = [v for v in (_attn_metric(r, "generated_target_mass", "generated_target_hidden", "mass") for r in sub) if v is not None]
                vm_x.append(xi)
                vm_y.append(float(np.mean(vm_vals)) if vm_vals else 0.0)
                vd_y.append(float(np.mean(vd_vals)) if vd_vals else 0.0)
                gt_y.append(float(np.mean(gt_vals)) if gt_vals else 0.0)
        if vm_x:
            top_axes[0].plot(vm_x, vm_y, "o-", label=label, color=COLORS[label])
            top_axes[1].plot(vm_x, vd_y, "o-", label=label, color=COLORS[label])
            top_axes[2].plot(vm_x, gt_y, "o-", label=label, color=COLORS[label])
    for ax, stitle in zip(top_axes, ("Visual mass", "Visual density / key", "Generated target mass")):
        ax.set_xticks(xs, ["400", "3K", "13K", "25K"])
        ax.set_title(stitle)
        ax.grid(alpha=0.25)
    top_axes[0].legend(frameon=False, ncol=2, fontsize=8)

    if bot_axes is not None:
        regions = [
            ("visual", "Visual"),
            ("question_text", "Question"),
            ("generated_target_hidden", "GenTarget"),
            ("current_draft_query", "CurQuery"),
        ]
        avail_b = sorted({int(r["target_visual_tokens"]) for r in attn_rows})
        long_b = avail_b[-1] if avail_b else 25000
        for ax, cond_key, clbl in ((bot_axes[0], "full", "Full"), (bot_axes[1], "cut", "Cut")):
            sub = [r for r in attn_rows if int(r["target_visual_tokens"]) == long_b and r["visual_condition"] == cond_key and r.get("by_layer")]
            mat = np.zeros((len(layer_ids), len(regions)), dtype=float)
            for li, lid in enumerate(layer_ids):
                for ri, (rkey, _) in enumerate(regions):
                    vals = [
                        float((((r["by_layer"].get(str(lid)) or {}).get("overall_regions") or {}).get(rkey) or {}).get("mass"))
                        for r in sub
                        if (((r["by_layer"].get(str(lid)) or {}).get("overall_regions") or {}).get(rkey) or {}).get("mass") is not None
                    ]
                    mat[li, ri] = float(np.mean(vals)) if vals else 0.0
            im = ax.imshow(mat, aspect="auto", vmin=0.0, vmax=max(0.5, float(mat.max())), cmap="Blues")
            ax.set_xticks(range(len(regions)), [lbl for _, lbl in regions], fontsize=8)
            ax.set_yticks(range(len(layer_ids)), [f"L{lid}" for lid in layer_ids], fontsize=8)
            ax.set_title(f"{clbl} ({long_b:,}) · Layer × Region")
            for li in range(len(layer_ids)):
                for ri in range(len(regions)):
                    ax.text(ri, li, f"{mat[li, ri]:.2f}", ha="center", va="center", fontsize=7, color=("white" if mat[li, ri] > 0.35 else "black"))
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        short_b = avail_b[0] if avail_b else 400
        for b_val, ls in ((short_b, "--"), (long_b, "-")):
            for cond_key, clbl in (("full", "Full"), ("zero", "Zero")):
                sub = [r for r in attn_rows if int(r["target_visual_tokens"]) == b_val and r["visual_condition"] == cond_key and r.get("by_layer")]
                if not sub:
                    continue
                ys = []
                for lid in layer_ids:
                    vals = [
                        float((((r["by_layer"].get(str(lid)) or {}).get("overall_regions") or {}).get("visual") or {}).get("mass"))
                        for r in sub
                        if (((r["by_layer"].get(str(lid)) or {}).get("overall_regions") or {}).get("visual") or {}).get("mass") is not None
                    ]
                    ys.append(float(np.mean(vals)) if vals else 0.0)
                bot_axes[2].plot(layer_ids, ys, f"o{ls}", label=f"{clbl} {b_val}", color=COLORS[clbl])
        bot_axes[2].set_xticks(layer_ids, [f"L{lid}" for lid in layer_ids])
        bot_axes[2].set_title("Visual mass across layers")
        bot_axes[2].legend(frameon=False, fontsize=8)
        bot_axes[2].grid(alpha=0.25)

    fig.suptitle(f"{title} · F3 Attention distribution", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, dest)


def _plot_f4(title: str, dep_stats: dict[tuple[str, int, str], dict[str, Any]], dest: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7))
    entries = []
    for backend in ("sdpa", "vdflash_fa"):
        for b in (13000, 25000):
            for arm in ("Full", "Ret10", "Cut"):
                st = dep_stats.get((backend, b, arm))
                if st:
                    entries.append((f"{backend}\n{b//1000}K {arm}", st))
    xs = list(range(len(entries)))
    labels = [e[0] for e in entries]
    if entries:
        for ax, metric, stitle in ((axes[0, 0], "esr", "ESR (×)"), (axes[0, 1], "dsr", "DSR (×)")):
            ys = [e[1][metric]["mean"] for e in entries]
            lo = [e[1][metric]["mean"] - (e[1][metric]["lo"] or e[1][metric]["mean"]) for e in entries]
            hi = [(e[1][metric]["hi"] or e[1][metric]["mean"]) - e[1][metric]["mean"] for e in entries]
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", capsize=3, color="#1f4e78")
            ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1)
            ax.set_xticks(xs, labels, rotation=35, ha="right", fontsize=7)
            ax.set_title(stitle)
            ax.grid(alpha=0.25)

        axes[0, 2].plot(xs, [e[1]["ar_total_s"] for e in entries], "o-", label="AR total", color="#1f4e78")
        axes[0, 2].plot(xs, [e[1]["spec_total_s"] for e in entries], "o-", label="Spec total", color="#0f766e")
        axes[0, 2].plot(xs, [e[1]["spec_decode_s"] for e in entries], "o-", label="Spec decode", color="#b45309")
        axes[0, 2].set_xticks(xs, labels, rotation=35, ha="right", fontsize=7)
        axes[0, 2].set_title("Latency (s)")
        axes[0, 2].legend(frameon=False, fontsize=8)
        axes[0, 2].grid(alpha=0.25)

        for key, lbl in (("prefill_s", "Prefill"), ("select_s", "Select"), ("draft_s", "Draft"), ("verify_s", "Verify")):
            axes[1, 0].plot(xs, [e[1][key] for e in entries], "o-", label=lbl)
        axes[1, 0].set_xticks(xs, labels, rotation=35, ha="right", fontsize=7)
        axes[1, 0].set_title("Breakdown (s)")
        axes[1, 0].legend(frameon=False, fontsize=8)
        axes[1, 0].grid(alpha=0.25)

        axes[1, 1].plot(xs, [e[1]["kv_mib"] for e in entries], "o-", color="#52681d")
        axes[1, 1].set_xticks(xs, labels, rotation=35, ha="right", fontsize=7)
        axes[1, 1].set_title("Draft KV peak (MiB)")
        axes[1, 1].grid(alpha=0.25)

        axes[1, 2].plot(xs, [e[1]["tau_effective"]["mean"] for e in entries], "o-", color="#b03a2e")
        axes[1, 2].set_xticks(xs, labels, rotation=35, ha="right", fontsize=7)
        axes[1, 2].set_title("τ effective")
        axes[1, 2].grid(alpha=0.25)

    fig.suptitle(f"{title} · F4 Deployment timing (13K / 25K)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, dest)


def _plot_f5(title: str, replay_sum: list[dict[str, Any]], replay_slots: list[dict[str, Any]], dest: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    xs = list(range(len(BUDGETS)))
    for ax, metric, stitle in ((axes[0, 0], "jsd_bits_full_vocab", "JSD (bits)"), (axes[0, 1], "top1_changed", "Top-1 changed rate")):
        vx, vy, vlo, vhi = [], [], [], []
        for xi, b in enumerate(BUDGETS):
            row = next((r for r in replay_sum if int(r["budget"]) == b and r["metric"] == metric), None)
            if row and row["mean"] is not None:
                vx.append(xi)
                vy.append(row["mean"])
                vlo.append(row["mean"] - row["ci95_low"])
                vhi.append(row["ci95_high"] - row["mean"])
        if vx:
            ax.errorbar(vx, vy, yerr=[vlo, vhi], fmt="o-", capsize=3, color="#0f766e")
        ax.set_xticks(xs, ["400", "3K", "13K", "25K"])
        ax.set_title(stitle)
        ax.grid(alpha=0.25)

    # Use longest available budget for slot curves
    avail_budgets = sorted({int(r["budget"]) for r in replay_slots})
    target_b = avail_budgets[-1] if avail_budgets else 25000
    for arm in ("Full", "Cut"):
        srows = sorted([r for r in replay_slots if int(r["budget"]) == target_b and r["arm"] == arm], key=lambda r: int(r["slot"]))
        if srows:
            sx = [int(r["slot"]) for r in srows]
            axes[0, 2].plot(sx, [float(r["hit_at_1"]) for r in srows], "o-", label=arm, color=COLORS[arm])
            axes[1, 0].plot(sx, [float(r["survival"]) for r in srows], "o-", label=arm, color=COLORS[arm])
            hx = [int(r["slot"]) for r in srows if r["hazard"] not in (None, "")]
            hy = [float(r["hazard"]) for r in srows if r["hazard"] not in (None, "")]
            axes[1, 1].plot(hx, hy, "o-", label=arm, color=COLORS[arm])
            axes[1, 2].plot(sx, [int(r["risk_set"]) for r in srows], "o-", label=arm, color=COLORS[arm])

    for ax, stitle in (
        (axes[0, 2], f"Hit@1 by slot ({target_b})"),
        (axes[1, 0], f"Prefix survival ({target_b})"),
        (axes[1, 1], f"First-rejection hazard ({target_b})"),
        (axes[1, 2], f"Risk set count ({target_b})"),
    ):
        ax.set_title(stitle)
        ax.set_xlabel("Draft slot")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle(f"{title} · F5 Fixed-trajectory replay", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, dest)


def _plot_f6(title: str, quality_rows: list[dict[str, Any]], heldout_stats: dict[tuple[str, str], dict[str, Any]], dest: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    arms = ("Full", "Ret10", "Cut")
    panels = [
        (axes[0, 0], "videochair", "rouge_l", "VideoChair · ROUGE-L Δ vs AR"),
        (axes[0, 1], "videochair", "gt_object_recall", "VideoChair · Object recall Δ vs AR"),
        (axes[0, 2], "vidhalluc", "accuracy", "VidHalluc · Accuracy Δ vs AR"),
        (axes[1, 0], "mvbench", "accuracy", "MVBench · Accuracy Δ vs AR"),
    ]
    for ax, ds, mname, stitle in panels:
        xs, ys, los, his = [], [], [], []
        for xi, arm in enumerate(arms):
            q = next((r for r in quality_rows if r["dataset"] == ds and r["arm"] == arm), None)
            if q:
                est = q["rouge_l"]["delta"] if (ds == "videochair" and mname == "rouge_l") else q["delta"]
                if est["mean"] is not None:
                    xs.append(xi)
                    ys.append(est["mean"] * 100)
                    los.append((est["mean"] - est["lo"]) * 100)
                    his.append((est["hi"] - est["mean"]) * 100)
        if xs:
            ax.errorbar(xs, ys, yerr=[los, his], fmt="o", capsize=3, color="#1f4e78")
        ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(arms)), arms)
        ax.set_ylabel("Δ vs AR (pp)")
        ax.set_title(stitle)
        ax.grid(alpha=0.25)

    for xi, ds in enumerate(("videochair", "vidhalluc", "mvbench")):
        for arm in arms:
            st = heldout_stats.get((ds, arm))
            if st:
                axes[1, 1].plot([xi], [st["parity"] * 100], "o", color=COLORS[arm], label=arm if xi == 0 else "")
                axes[1, 2].plot([xi], [st["esr"]["mean"]], "o", color=COLORS[arm], label=arm if xi == 0 else "")
    axes[1, 1].set_xticks([0, 1, 2], ["VideoChair", "VidHalluc", "MVBench"])
    axes[1, 1].set_title("Greedy token parity (%)")
    axes[1, 1].legend(frameon=False, fontsize=8)
    axes[1, 1].grid(alpha=0.25)
    axes[1, 2].axhline(1.0, color="#666666", linestyle="--", linewidth=1)
    axes[1, 2].set_xticks([0, 1, 2], ["VideoChair", "VidHalluc", "MVBench"])
    axes[1, 2].set_title("End-to-end speedup (×)")
    axes[1, 2].grid(alpha=0.25)

    fig.suptitle(f"{title} · F6 Held-out task scores & speed", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, dest)


def _plot_s1(title: str, free_slots: list[dict[str, Any]], replay_slots: list[dict[str, Any]], dest: Path) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(14, 10))
    metrics = [
        ("hazard", "Hazard"),
        ("survival", "Survival"),
        ("risk_set", "Block tới slot"),
    ]
    for col, b in enumerate(BUDGETS):
        sub_f = [r for r in free_slots if int(r["budget"]) == b]
        sub_r = [r for r in replay_slots if int(r["budget"]) == b]
        for row_i, (mkey, mlbl) in enumerate(metrics):
            ax = axes[row_i, col]
            for arm in SWEEP_ARMS:
                pts = sorted([r for r in sub_f if r["arm"] == arm], key=lambda r: int(r["slot"]))
                xs = [int(r["slot"]) for r in pts if r[mkey] not in (None, "")]
                ys = [float(r[mkey]) for r in pts if r[mkey] not in (None, "")]
                if xs:
                    ax.plot(xs, ys, "o-", markersize=3, label=arm if (col == 0 and row_i == 0) else "", color=COLORS[arm])
            if mkey == "risk_set":
                ax.set_yscale("symlog", linthresh=1)
                ax.set_ylim(bottom=0)
            else:
                ax.set_ylim(0, 1)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            if row_i == 0:
                ax.set_title(f"{b:,} · Sinh tự do")
            if col == 0:
                ax.set_ylabel(mlbl)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.25)
        ax_rep = axes[3, col]
        for arm in ("Full", "Cut"):
            pts = sorted([r for r in sub_r if r["arm"] == arm], key=lambda r: int(r["slot"]))
            xs = [int(r["slot"]) for r in pts if r["hazard"] not in (None, "")]
            ys = [float(r["hazard"]) for r in pts if r["hazard"] not in (None, "")]
            if xs:
                ax_rep.plot(xs, ys, "o--", markersize=3, color=COLORS[arm])
        ax_rep.set_ylim(0, 1)
        ax_rep.yaxis.set_major_formatter(PercentFormatter(1))
        ax_rep.set_title(f"{b:,} · Replay Hazard")
        ax_rep.set_xlabel("Slot")
        if col == 0:
            ax_rep.set_ylabel("Replay Hazard")
        ax_rep.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax_rep.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, frameon=False, ncol=7, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"{title} · S1 First rejection theo slot", fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    _save_fig(fig, dest)


def _plot_s2(title: str, iter_rows: list[dict[str, Any]], attn_rows: list[dict[str, Any]], dest: Path) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(14, 8.5))
    for col, b in enumerate(BUDGETS):
        sub_i = [r for r in iter_rows if int(r["budget"]) == b]
        sub_a = [r for r in attn_rows if int(r["target_visual_tokens"]) == b]
        for arm in ("Full", "Ret10", "Cut"):
            pts = sorted([r for r in sub_i if r["arm"] == arm and r["axis"] == "round"], key=lambda r: int(r["index"]))
            if pts:
                axes[0, col].plot([int(r["index"]) for r in pts], [float(r["mean"]) for r in pts], label=arm, color=COLORS[arm])
            tpts = sorted([r for r in sub_i if r["arm"] == arm and r["axis"] == "third"], key=lambda r: int(r["index"]))
            if tpts:
                axes[1, col].plot([int(r["index"]) for r in tpts], [float(r["mean"]) for r in tpts], "o-", label=arm, color=COLORS[arm])
        for cond_key, arm_lbl in (("full", "Full"), ("zero", "Zero"), ("cut", "Cut")):
            rows_c = [r for r in sub_a if r["visual_condition"] == cond_key]
            thirds_x, thirds_y = [], []
            for th in (1, 2, 3):
                vals = [
                    float(r["by_output_third"][str(th)]["visual"]["mass"])
                    for r in rows_c
                    if str(th) in (r.get("by_output_third") or {}) and r["by_output_third"][str(th)].get("visual", {}).get("mass") is not None
                ]
                if vals:
                    thirds_x.append(th)
                    thirds_y.append(float(np.mean(vals)))
            if thirds_x:
                axes[2, col].plot(thirds_x, thirds_y, "o-", label=arm_lbl, color=COLORS[arm_lbl])
        axes[0, col].set_title(f"Budget {b:,}")
        axes[1, col].set_xticks([1, 2, 3], ["Đầu", "Giữa", "Cuối"])
        axes[2, col].set_xticks([1, 2, 3], ["Đầu", "Giữa", "Cuối"])
        for r in range(3):
            axes[r, col].grid(alpha=0.25)
    axes[0, 0].set_ylabel("τ_eff theo vòng")
    axes[1, 0].set_ylabel("τ_eff theo đoạn")
    axes[2, 0].set_ylabel("Visual mass theo đoạn")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[2, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{title} · S2 Draft iteration và output progress", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, dest)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-name", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--tree-depth", type=int, required=True)
    parser.add_argument("--tree-desc", required=True)
    parser.add_argument("--arm-prefix", default="", help="Optional arm prefix in shared samples.jsonl (e.g. MSD_ or Sparrow_).")
    return parser.parse_args()


def _strip_arm_prefix(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    if not prefix:
        return rows
    stripped: list[dict[str, Any]] = []
    for row in rows:
        arms = row.get("arms") or {}
        selected = {k[len(prefix) :]: v for k, v in arms.items() if k.startswith(prefix)}
        if selected:
            stripped.append({**row, "arms": selected})
    return stripped


def main() -> int:
    args = parse_args()
    root = args.results_root
    rep = args.report_dir
    tables_dir = rep / "tables"
    figs_dir = rep / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    sweep_stats: dict[tuple[int, str], dict[str, Any]] = {}
    sweep_table_rows: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    free_slot_rows: list[dict[str, Any]] = []
    iter_rows: list[dict[str, Any]] = []

    for b in BUDGETS:
        rows = _strip_arm_prefix(_read_jsonl(root / f"vdc50_{b}_sdpa/samples.jsonl"), args.arm_prefix)
        for arm in SWEEP_ARMS:
            st = _extract_arm_metrics(rows, arm)
            if st:
                sweep_stats[(b, arm)] = st
                sweep_table_rows.append({
                    "budget": b, "arm": arm, "n": st["n"], "n_tau": st["n_tau"],
                    "tau_proposal": st["tau_proposal"]["mean"], "tau_proposal_lo": st["tau_proposal"]["lo"], "tau_proposal_hi": st["tau_proposal"]["hi"],
                    "tau_effective": st["tau_effective"]["mean"], "tau_effective_lo": st["tau_effective"]["lo"], "tau_effective_hi": st["tau_effective"]["hi"],
                    "esr": st["esr"]["mean"], "esr_lo": st["esr"]["lo"], "esr_hi": st["esr"]["hi"],
                    "dsr": st["dsr"]["mean"], "dsr_lo": st["dsr"]["lo"], "dsr_hi": st["dsr"]["hi"],
                    "parity": st["parity"], "visual_kept": st["visual_kept"], "kv_mib": st["kv_mib"],
                })
                sr, ir = _compute_free_slot_and_iter_stats(rows, arm, b, args.tree_depth)
                free_slot_rows.extend(sr)
                iter_rows.extend(ir)
        for left, right, label in (
            ("Cut", "Full", "Cut − Full"),
            ("Ret10", "Full", "Ret10 − Full"),
            ("Zero", "Full", "Zero − Full"),
            ("Zero", "Cut", "Zero − Cut"),
        ):
            est = _paired_arm_contrast(rows, left, right, "tau_effective")
            if est:
                contrasts.append({"budget": b, "left": left, "right": right, "label": label, "est": est})

    dep_stats: dict[tuple[str, int, str], dict[str, Any]] = {}
    for backend, suffix in (("sdpa", "sdpa"), ("vdflash_fa", "fa")):
        for b in (13000, 25000):
            rows = _strip_arm_prefix(_read_jsonl(root / f"vdc50_{b}_{suffix}/samples.jsonl"), args.arm_prefix)
            for arm in ("Full", "Ret10", "Cut"):
                st = _extract_arm_metrics(rows, arm)
                if st:
                    dep_stats[(backend, b, arm)] = st

    attn_rows: list[dict[str, Any]] = []
    replay_sum_rows: list[dict[str, Any]] = []
    replay_slot_rows: list[dict[str, Any]] = []
    for b in BUDGETS:
        mdir = root / f"mechanisms_{b}" / args.checkpoint_name
        if not mdir.is_dir():
            mdir = root / f"mechanisms_{b}"
        attn_rows.extend(_read_jsonl(mdir / "attention_cases_progress.jsonl"))
        rsum = mdir / "replay_summary.json"
        if rsum.is_file():
            replay_sum_rows.extend(json.loads(rsum.read_text(encoding="utf-8")).get("summary", []))
        rslot = mdir / "replay_slot_summary.csv"
        if rslot.is_file():
            with rslot.open(newline="", encoding="utf-8") as handle:
                replay_slot_rows.extend(list(csv.DictReader(handle)))

    heldout_stats: dict[tuple[str, str], dict[str, Any]] = {}
    quality_rows: list[dict[str, Any]] = []
    for ds in ("videochair", "vidhalluc", "mvbench"):
        rows = _strip_arm_prefix(_read_jsonl(root / f"heldout_{ds}/samples.jsonl"), args.arm_prefix)
        for arm in ("Full", "Ret10", "Cut"):
            st = _extract_arm_metrics(rows, arm)
            if st:
                heldout_stats[(ds, arm)] = st
            q = _load_heldout_quality(rows, ds, arm)
            if q:
                quality_rows.append(q)

    _write_csv(tables_dir / "timing_summary.csv", sweep_table_rows)
    _write_csv(tables_dir / "free_slot_summary.csv", free_slot_rows)
    _write_csv(tables_dir / "iteration_summary.csv", iter_rows)
    _write_csv(tables_dir / "replay_slot_summary.csv", replay_slot_rows)

    _plot_f1(args.title, sweep_stats, contrasts, figs_dir / FIGURES["F1"][0])
    _plot_f2(args.title, sweep_stats, figs_dir / FIGURES["F2"][0])
    _plot_f3(args.title, attn_rows, figs_dir / FIGURES["F3"][0])
    _plot_f4(args.title, dep_stats, figs_dir / FIGURES["F4"][0])
    _plot_f5(args.title, replay_sum_rows, replay_slot_rows, figs_dir / FIGURES["F5"][0])
    _plot_f6(args.title, quality_rows, heldout_stats, figs_dir / FIGURES["F6"][0])
    _plot_s1(args.title, free_slot_rows, replay_slot_rows, figs_dir / FIGURES["S1"][0])
    _plot_s2(args.title, iter_rows, attn_rows, figs_dir / FIGURES["S2"][0])

    # Determine completeness across expected cells
    missing_cells = []
    if len(sweep_table_rows) < len(BUDGETS) * len(SWEEP_ARMS):
        missing_cells.append(f"1A/Zero sweep cells: {len(sweep_table_rows)}/{len(BUDGETS)*len(SWEEP_ARMS)}")
    fa_count = sum(1 for k in dep_stats if k[0] == "vdflash_fa")
    if fa_count < 6:
        missing_cells.append(f"1A-FA cells: {fa_count}/6")
    if len(attn_rows) < 1200:
        missing_cells.append(f"1B attention cases: {len(attn_rows)}/1200")
    if len(replay_sum_rows) < 24:
        missing_cells.append(f"2 replay budgets/metrics: {len({r['budget'] for r in replay_sum_rows})}/4")
    if len(heldout_stats) < 9:
        missing_cells.append(f"3 held-out cells: {len(heldout_stats)}/9")
    status = "COMPLETE" if not missing_cells else "INCOMPLETE"

    lines = [
        f"# Báo cáo khảo sát {args.title}",
        "",
        f"**Trạng thái {status}** (chế độ khảo sát định lượng không áp ngưỡng PASS/FAIL theo §4 template). Kiến trúc tree draft: `{args.tree_desc}`.",
        "",
        "## 1. Checkpoint và tổng quan quan sát",
        "",
        f"- **Checkpoint:** `{args.checkpoint_name}` · **Tree:** `{args.tree_desc}`",
        f"- **Thiếu hụt / phạm vi:** {', '.join(missing_cells) if missing_cells else 'Đủ toàn bộ 5 nhóm theo ma trận chuẩn.'}",
        "",
        "| Chiều khảo sát | Trạng thái | Quan sát định lượng |",
        "|---|---|---|",
    ]
    c1_strs = [f"{c['budget']}: {_fmt_est(c['est'])}" for c in contrasts if c["label"] == "Cut − Full"]
    lines.append(f"| C1 · Phản ứng với Cut | OBSERVED | Δτ_eff Cut − Full: {', '.join(c1_strs) or 'N/D'} |")
    r25 = [r for r in replay_sum_rows if int(r["budget"]) == 25000]
    jsd25 = next((r for r in r25 if r["metric"] == "jsd_bits_full_vocab"), None)
    dhit25 = next((r for r in r25 if r["metric"] == "delta_hit_cut_minus_full"), None)
    lines.append(
        "| C2 · Sử dụng visual context | OBSERVED | "
        + (f"Replay 25K JSD {jsd25['mean']:.4f} bit, ΔHit@1 {dhit25['mean']*100:+.2f} pp" if jsd25 and dhit25 else f"Replay budgets={sorted({int(r['budget']) for r in replay_sum_rows})}, Attn cases={len(attn_rows)}")
        + " |"
    )
    f400 = (sweep_stats.get((400, "Full")) or {}).get("tau_effective", {}).get("mean")
    f13 = (sweep_stats.get((13000, "Full")) or {}).get("tau_effective", {}).get("mean")
    f25 = (sweep_stats.get((25000, "Full")) or {}).get("tau_effective", {}).get("mean")
    c3_txt = f"Full 13K/400={f13/f400:.3f}×, 25K/400={f25/f400:.3f}×" if (f400 and f13 and f25) else "N/D"
    lines.append(f"| C3 · Context dài & vị trí | OBSERVED | {c3_txt} |")
    fa_esrs = [(k, v["esr"]) for k, v in dep_stats.items() if k[0] == "vdflash_fa"]
    best_fa = max(fa_esrs, key=lambda item: item[1]["mean"] or 0.0) if fa_esrs else None
    c4_txt = f"FA đỉnh {_fmt_est(best_fa[1], '×')} tại {best_fa[0][1] // 1000}K {best_fa[0][2]}" if best_fa else "N/D"
    lines.append(f"| C4 · Tốc độ thực đo | OBSERVED | {c4_txt} |")
    parities = [v["parity"] for v in heldout_stats.values()]
    lines.append(f"| C5 · Chất lượng & output contract | OBSERVED | {(f'Parity {min(parities):.1%}–{max(parities):.1%}, {len(quality_rows)}/9 ô held-out' if parities else 'N/D')} |")

    lines.extend([
        "",
        "## 2. Thiết lập và chất lượng dữ liệu",
        "",
        f"Nguồn artifact: `{root}`. Bootstrap theo cụm video `2,000` lần, seed `{BOOTSTRAP_SEED}`. Target: `Qwen/Qwen2.5-VL-3B-Instruct`, `bf16`.",
        "",
        "## 3. Nhóm 1A · Visual retention (SDPA)",
        "",
        "| Budget | Arm | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ | KV MiB |",
        "|---:|---|---:|---:|---|---|---|---|---|---:|---:|",
    ])
    for r in sweep_table_rows:
        st = sweep_stats[(r["budget"], r["arm"])]
        lines.append(
            f"| {r['budget']} | {r['arm']} | {st['n']} | {st['n_tau']} | {_fmt_est(st['tau_proposal'])} | {_fmt_est(st['tau_effective'])} | "
            f"{_fmt_est(st['esr'], '×')} | {_fmt_est(st['dsr'], '×')} | {st['parity']:.1%} | {st['visual_kept']:.1f} | {st['kv_mib']:.2f} |"
        )
    lines.extend(["", f"![F1](figures/{FIGURES['F1'][0]}.png)", "", f"![F2](figures/{FIGURES['F2'][0]}.png)", ""])

    lines.extend([
        "## 4. Nhóm 1A-FA · Triển khai 13K và 25K",
        "",
        "| Backend | Budget | Arm | N | τ effective | ESR × | DSR × | AR / Spec (s) | Prefill / Select / Draft / Verify (s) |",
        "|---|---:|---|---:|---|---|---|---|---|",
    ])
    for (backend, b, arm), st in sorted(dep_stats.items()):
        lines.append(
            f"| {backend} | {b} | {arm} | {st['n']} | {_fmt_est(st['tau_effective'])} | {_fmt_est(st['esr'], '×')} | {_fmt_est(st['dsr'], '×')} | "
            f"{st['ar_total_s']:.2f} / {st['spec_total_s']:.2f} | {st['prefill_s']:.2f} / {st['select_s']:.3f} / {st['draft_s']:.2f} / {st['verify_s']:.2f} |"
        )
    lines.extend(["", f"![F4](figures/{FIGURES['F4'][0]}.png)", ""])

    lines.extend([
        "## 5. Nhóm 1B · VisualCut và attention",
        "",
        f"Tổng số ca attention đã thu: `{len(attn_rows)}`.",
        "",
        f"![F3](figures/{FIGURES['F3'][0]}.png)",
        "",
        "## 6. Nhóm 2 · Fixed-trajectory replay",
        "",
        "| Budget | Metric | N | Mean [CI 95%] |",
        "|---:|---|---:|---|",
    ])
    for r in replay_sum_rows:
        est = {"mean": r["mean"], "lo": r["ci95_low"], "hi": r["ci95_high"]}
        lines.append(f"| {r['budget']} | {r['metric']} | {r['n']} | {_fmt_est(est)} |")
    lines.extend(["", f"![F5](figures/{FIGURES['F5'][0]}.png)", ""])

    lines.extend([
        "## 7. Nhóm 3 · Held-out",
        "",
        "| Dataset | Arm | N | τ effective | ESR × | Parity | Metric | AR | Spec | Δ vs AR |",
        "|---|---|---:|---|---|---|---|---|---|---|",
    ])
    for q in quality_rows:
        st = heldout_stats[(q["dataset"], q["arm"])]
        lines.append(
            f"| {q['dataset']} | {q['arm']} | {q['n']} | {_fmt_est(st['tau_effective'])} | {_fmt_est(st['esr'], '×')} | {st['parity']:.1%} | "
            f"{q['metric']} | {_fmt_est(q['ar'])} | {_fmt_est(q['spec'])} | {_fmt_est(q['delta'])} |"
        )
    lines.extend(["", f"![F6](figures/{FIGURES['F6'][0]}.png)", ""])

    lines.extend([
        "## 8. Insight bổ sung (S1 · S2)",
        "",
        f"![S1](figures/{FIGURES['S1'][0]}.png)",
        "",
        f"![S2](figures/{FIGURES['S2'][0]}.png)",
        "",
        "## 9. Diễn giải tổng hợp",
        "",
        "Báo cáo xuất số liệu thực đo khách quan phục vụ phân tích đối chiếu giữa kiến trúc tree-draft (MSD/Sparrow) và block-diffusion (DFlash/DSpark).",
        "",
        "## 10. Giới hạn và kết luận",
        "",
        f"Trạng thái hiện tại: **{status}**. Mọi ca thu thập đều giữ nguyên bản ghi từng mẫu và checksum kiểm chứng.",
        "",
        "## 11. Phụ lục tái lập",
        "",
        "| Hình | PDF | PNG 300 dpi |",
        "|---|---|---|",
    ])
    for code, (stem, label) in FIGURES.items():
        lines.append(f"| {code} · {label} | [PDF](figures/{stem}.pdf) | [PNG](figures/{stem}.png) |")

    (rep / "bao_cao.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (rep / "progress.json").write_text(
        json.dumps({"checkpoint": args.checkpoint_name, "status": status, "missing_cells": missing_cells}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Report written to {rep / 'bao_cao.md'} (status={status}, missing={len(missing_cells)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
