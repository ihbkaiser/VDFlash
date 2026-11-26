"""Analyze Group A (Training-Free) & Group B (Light-Training) Visual-10% experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SEED = 20261122
N_BOOT = 2000

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
    }
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def bootstrap_ci(
    values: list[float] | np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None, "std": None}
    mean = float(arr.mean())
    if n == 1:
        return {"n": 1, "mean": mean, "ci_low": mean, "ci_high": mean, "std": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "mean": mean,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "std": float(arr.std(ddof=1)),
    }


def summarize_paired_eval(rows: list[dict[str, Any]], baseline_arm: str = "Base_16") -> dict[str, Any]:
    if not rows:
        return {"n": 0, "arms": {}}
    arm_names = list(rows[0]["arms"].keys())
    ar_times = np.array([float(r["target_generate_time_s"]) for r in rows], dtype=np.float64)
    ar_toks = np.array([float(r["target_output_tokens"]) for r in rows], dtype=np.float64)

    base_tau = np.array([float(r["arms"][baseline_arm]["tau_effective"]) for r in rows], dtype=np.float64)
    base_time = np.array([float(r["arms"][baseline_arm]["total_time_s"]) for r in rows], dtype=np.float64)

    arms_summary: dict[str, Any] = {}
    for arm in arm_names:
        taus = np.array([float(r["arms"][arm]["tau_effective"]) for r in rows], dtype=np.float64)
        tau_props = np.array([float(r["arms"][arm]["tau_proposal"]) for r in rows], dtype=np.float64)
        totals = np.array([float(r["arms"][arm]["total_time_s"]) for r in rows], dtype=np.float64)
        prefills = np.array([float(r["arms"][arm]["prefill_time_s"]) for r in rows], dtype=np.float64)
        sels = np.array([float(r["arms"][arm]["selection_time_s"]) for r in rows], dtype=np.float64)
        drafts = np.array([float(r["arms"][arm]["draft_time_s"]) for r in rows], dtype=np.float64)
        verifies = np.array([float(r["arms"][arm]["verify_time_s"]) for r in rows], dtype=np.float64)
        rounds = np.array([float(r["arms"][arm]["rounds"]) for r in rows], dtype=np.float64)
        vlens = np.array([float(r["arms"][arm]["verify_len_mean"]) for r in rows], dtype=np.float64)
        refines = np.array([float(r["arms"][arm].get("refine_triggered", 0)) for r in rows], dtype=np.float64)
        parities = np.array([1.0 if r["arms"][arm]["parity"] else 0.0 for r in rows], dtype=np.float64)
        e2e_speedups = ar_times / np.maximum(totals, 1e-6)
        vs_base_speedups = base_time / np.maximum(totals, 1e-6)

        arms_summary[arm] = {
            "tau_effective": bootstrap_ci(taus),
            "tau_proposal": bootstrap_ci(tau_props),
            "total_time_s": bootstrap_ci(totals),
            "prefill_time_s": bootstrap_ci(prefills),
            "selection_time_s": bootstrap_ci(sels),
            "draft_time_s": bootstrap_ci(drafts),
            "verify_time_s": bootstrap_ci(verifies),
            "rounds": bootstrap_ci(rounds),
            "verify_len_mean": bootstrap_ci(vlens),
            "refine_triggered": bootstrap_ci(refines),
            "e2e_speedup_vs_ar": bootstrap_ci(e2e_speedups),
            "e2e_speedup_ratio_of_sum": float(ar_times.sum() / max(totals.sum(), 1e-6)),
            "delta_tau_vs_base": bootstrap_ci(taus - base_tau),
            "delta_time_s_vs_base": bootstrap_ci(totals - base_time),
            "speedup_vs_base": bootstrap_ci(vs_base_speedups),
            "speedup_ratio_of_sum_vs_base": float(base_time.sum() / max(totals.sum(), 1e-6)),
            "tau_win_rate_vs_base": float((taus > base_tau).mean()),
            "time_win_rate_vs_base": float((totals < base_time).mean()),
            "parity_rate": float(parities.mean()),
            "parity_count": int(parities.sum()),
        }

    return {
        "n": len(rows),
        "visual_budget": int(rows[0]["visual_budget"]),
        "ar_time_s": bootstrap_ci(ar_times),
        "ar_output_tokens": bootstrap_ci(ar_toks),
        "arms": arms_summary,
    }


def _plot_two_budget_panel(
    sum_3k: dict[str, Any],
    sum_25k: dict[str, Any],
    arm_labels: dict[str, str],
    title: str,
    out_path: Path,
) -> None:
    arms = list(sum_3k["arms"].keys())
    labels = [arm_labels.get(a, a) for a in arms]
    x = np.arange(len(arms))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    colors = ("#4c72b0", "#dd8452")

    # Left: tau_effective with 95% CI
    ax = axes[0]
    for idx, (tag, s, col) in enumerate([("3K (A4000)", sum_3k, colors[0]), ("25K (3090)", sum_25k, colors[1])]):
        means = [s["arms"][a]["tau_effective"]["mean"] for a in arms]
        err_lo = [m - s["arms"][a]["tau_effective"]["ci_low"] for m, a in zip(means, arms)]
        err_hi = [s["arms"][a]["tau_effective"]["ci_high"] - m for m, a in zip(means, arms)]
        offset = -w / 2 if idx == 0 else w / 2
        bars = ax.bar(x + offset, means, width=w, label=tag, color=col, alpha=0.9, yerr=[err_lo, err_hi], capsize=3)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.07, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("Effective acceptance (tau_effective)")
    ax.set_title("Acceptance Length (95% Bootstrap CI)")
    ax.set_ylim(0.0, max(s["arms"][a]["tau_effective"]["ci_high"] for s in (sum_3k, sum_25k) for a in arms) * 1.18)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", frameon=True)

    # Right: E2E speedup vs AR with 95% CI
    ax = axes[1]
    for idx, (tag, s, col) in enumerate([("3K (A4000)", sum_3k, colors[0]), ("25K (3090)", sum_25k, colors[1])]):
        means = [s["arms"][a]["e2e_speedup_vs_ar"]["mean"] for a in arms]
        err_lo = [m - s["arms"][a]["e2e_speedup_vs_ar"]["ci_low"] for m, a in zip(means, arms)]
        err_hi = [s["arms"][a]["e2e_speedup_vs_ar"]["ci_high"] - m for m, a in zip(means, arms)]
        offset = -w / 2 if idx == 0 else w / 2
        bars = ax.bar(x + offset, means, width=w, label=tag, color=col, alpha=0.9, yerr=[err_lo, err_hi], capsize=3)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.03, f"{m:.2f}x", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="AR Baseline (1.0x)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("E2E Speedup vs Target AR (x)")
    ax.set_title("End-to-End Speedup (95% Bootstrap CI)")
    ax.set_ylim(0.0, max(s["arms"][a]["e2e_speedup_vs_ar"]["ci_high"] for s in (sum_3k, sum_25k) for a in arms) * 1.20)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, frameon=True)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_latency_breakdown(
    ga_25k: dict[str, Any],
    gb_25k: dict[str, Any],
    out_path: Path,
) -> None:
    entries: list[tuple[str, float, float, float, float, str]] = [
        ("AR Target", 0.0, 0.0, ga_25k["ar_time_s"]["mean"], ga_25k["ar_time_s"]["mean"], f"{ga_25k['ar_output_tokens']['mean']:.0f}t"),
    ]
    for src, arm, label in [
        (ga_25k, "Base_16", "Base-16\n(Distill)"),
        (ga_25k, "TF1_trunc6", "TF1\ntrunc6"),
        (ga_25k, "TF2_refine", "TF2\nrefine"),
        (ga_25k, "TF3_ddtree_n8", "TF3\nDDTree-N8"),
        (ga_25k, "TF3_ddtree_n12", "TF3\nDDTree-N12"),
        (ga_25k, "TF4_query_guided", "TF4\nQuery10%"),
        (gb_25k, "LT2_16", "LT2\n16-tok"),
        (gb_25k, "LT2_ddtree_n8", "LT2\nDDTree-N8"),
        (gb_25k, "LT1_refine_16", "LT1\nRefine-16"),
    ]:
        if arm in src["arms"]:
            a = src["arms"][arm]
            entries.append(
                (
                    label,
                    a["prefill_time_s"]["mean"] + a["selection_time_s"]["mean"],
                    a["draft_time_s"]["mean"],
                    a["verify_time_s"]["mean"],
                    a["total_time_s"]["mean"],
                    f"{a['rounds']['mean']:.1f}r",
                )
            )

    fig, ax = plt.subplots(figsize=(12.2, 4.8))
    x = np.arange(len(entries))
    names = [e[0] for e in entries]
    pre = np.array([e[1] for e in entries])
    dft = np.array([e[2] for e in entries])
    ver = np.array([e[3] for e in entries])
    tot = np.array([e[4] for e in entries])
    rtxt = [e[5] for e in entries]
    other = np.maximum(0.0, tot - pre - dft - ver)

    ax.bar(x, pre, label="Prefill (with hidden states) + Selection", color="#8c8c8c")
    ax.bar(x, dft, bottom=pre, label="Draft Forward", color="#4c72b0")
    ax.bar(x, ver, bottom=pre + dft, label="Target Verify / AR Total", color="#dd8452")
    ax.bar(x, other, bottom=pre + dft + ver, label="Overhead / Sync", color="#55a868")
    for xi, t, rt in zip(x, tot, rtxt):
        lbl = f"{t:.2f}s" if xi == 0 else f"{t:.2f}s\n({rt})"
        ax.text(xi, t + 0.12, lbl, ha="center", va="bottom", fontsize=7.8)

    ax.axhline(tot[0], color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.0, float(tot.max()) * 1.16)
    ax.set_ylabel("Mean Latency per Sample (s, RTX 3090 @ 25K)")
    ax.set_title("25K Long-Context Latency & Round Decomposition: AR vs Group A vs Group B")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_sdpa_vs_fa_25k(
    sdpa_out: dict[str, Any],
    fa_out: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Compare SDPA vs FlashAttention at 25K (RTX 3090) across F0, Group A, and Group B."""

    specs = [
        ("AR Target", "f0_compare_25k", None),
        ("F0 Normal\n(100% Vis)", "f0_compare_25k", "F0_Normal"),
        ("F0 + DDTree\nN12", "f0_compare_25k", "F0_DDTree_N12"),
        ("Base-16\n(Visual-10%)", "groupA_25k", "Base_16"),
        ("TF3\nDDTree-N8", "groupA_25k", "TF3_ddtree_n8"),
        ("TF3\nDDTree-N12", "groupA_25k", "TF3_ddtree_n12"),
        ("LT2\n16-tok", "groupB_25k", "LT2_16"),
        ("LT2\nDDTree-N8", "groupB_25k", "LT2_ddtree_n8"),
    ]
    rows_cmp: list[dict[str, Any]] = []
    for label, sec, arm in specs:
        s_sec = sdpa_out.get(sec, {})
        f_sec = fa_out.get(sec, {})
        if arm is None:
            s_t = s_sec.get("ar_time_s", {}).get("mean")
            f_t = f_sec.get("ar_time_s", {}).get("mean")
            s_v, f_v, s_sp, f_sp = s_t, f_t, 1.0, 1.0
        else:
            s_a = s_sec.get("arms", {}).get(arm)
            f_a = f_sec.get("arms", {}).get(arm)
            if not s_a or not f_a:
                continue
            s_t, f_t = s_a["total_time_s"]["mean"], f_a["total_time_s"]["mean"]
            s_v, f_v = s_a["verify_time_s"]["mean"], f_a["verify_time_s"]["mean"]
            s_sp, f_sp = s_a["e2e_speedup_vs_ar"]["mean"], f_a["e2e_speedup_vs_ar"]["mean"]
        if s_t is None or f_t is None:
            continue
        rows_cmp.append(
            {
                "label": label,
                "section": sec,
                "arm": arm or "AR",
                "sdpa_total_s": float(s_t),
                "fa_total_s": float(f_t),
                "sdpa_verify_s": float(s_v),
                "fa_verify_s": float(f_v),
                "sdpa_speedup_vs_ar": float(s_sp),
                "fa_speedup_vs_ar": float(f_sp),
                "e2e_fa_vs_sdpa": float(s_t / max(f_t, 1e-6)),
                "verify_fa_vs_sdpa": float(s_v / max(f_v, 1e-6)),
            }
        )

    if not rows_cmp:
        return {}

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))
    x = np.arange(len(rows_cmp))
    w = 0.36
    labels = [r["label"] for r in rows_cmp]

    # Left: E2E latency SDPA vs FA
    ax = axes[0]
    s_vals = [r["sdpa_total_s"] for r in rows_cmp]
    f_vals = [r["fa_total_s"] for r in rows_cmp]
    b1 = ax.bar(x - w / 2, s_vals, width=w, label="SDPA (Baseline)", color="#8c8c8c", alpha=0.9)
    b2 = ax.bar(x + w / 2, f_vals, width=w, label="FlashAttention (vdflash_fa)", color="#2a9d8f", alpha=0.92)
    for b, v in zip(b1, s_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}s", ha="center", va="bottom", fontsize=7.2)
    for b, v in zip(b2, f_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}s", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Mean E2E Latency per Sample (s)")
    ax.set_title("25K End-to-End Latency: SDPA vs FlashAttention")
    ax.set_ylim(0.0, max(s_vals + f_vals) * 1.24)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, frameon=True)

    # Right: E2E speedup vs AR (SDPA vs FA)
    ax = axes[1]
    sp_s = [r["sdpa_speedup_vs_ar"] for r in rows_cmp]
    sp_f = [r["fa_speedup_vs_ar"] for r in rows_cmp]
    b1 = ax.bar(x - w / 2, sp_s, width=w, label="SDPA Speedup vs AR", color="#8c8c8c", alpha=0.9)
    b2 = ax.bar(x + w / 2, sp_f, width=w, label="FA Speedup vs AR", color="#2a9d8f", alpha=0.92)
    for b, v in zip(b1, sp_s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}x", ha="center", va="bottom", fontsize=7.2)
    for b, v in zip(b2, sp_f):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}x", ha="center", va="bottom", fontsize=7.2)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="AR Baseline (1.0x)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("E2E Speedup vs Same-Backend Target AR (x)")
    ax.set_title("25K E2E Speedup vs Target AR: Breaking the 1.0x Wall")
    ax.set_ylim(0.0, max(sp_s + sp_f) * 1.28)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, frameon=True)

    fig.suptitle("SDPA vs FlashAttention (Split-KV GQA) at 25K Long-Context Video (RTX 3090)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {f"{r['section']}:{r['arm']}": r for r in rows_cmp}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/visual10_ideas_20261122"))
    parser.add_argument(
        "--sdpa-root",
        type=Path,
        default=None,
        help="Optional SDPA baseline root directory for SDPA vs FA comparison",
    )
    parser.add_argument("--backend-label", default="", help="Optional backend label for figure titles")
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("markdown/DFlash_Visual10_TrainingFree_LightTraining_20261122/figures"),
    )
    args = parser.parse_args()

    ga_3k = summarize_paired_eval(_read_jsonl(args.root / "groupA_3k/samples.jsonl"))
    ga_25k = summarize_paired_eval(_read_jsonl(args.root / "groupA_25k/samples.jsonl"))
    gb_3k = summarize_paired_eval(_read_jsonl(args.root / "groupB_3k/samples.jsonl"))
    gb_25k = summarize_paired_eval(_read_jsonl(args.root / "groupB_25k/samples.jsonl"))
    f0_3k_rows = _read_jsonl(args.root / "f0_compare_3k/samples.jsonl")
    f0_25k_rows = _read_jsonl(args.root / "f0_compare_25k/samples.jsonl")
    f0_3k = summarize_paired_eval(f0_3k_rows, baseline_arm="F0_Normal") if f0_3k_rows else {"n": 0, "arms": {}}
    f0_25k = summarize_paired_eval(f0_25k_rows, baseline_arm="F0_Normal") if f0_25k_rows else {"n": 0, "arms": {}}

    def _attach_f0_contrasts(target_rows_path: Path, f0_rows: list[dict[str, Any]]) -> dict[str, Any]:
        t_rows = _read_jsonl(target_rows_path)
        if not t_rows or not f0_rows:
            return {}
        f0_by_id = {str(r["id"]): r["arms"]["F0_Normal"] for r in f0_rows if "F0_Normal" in r.get("arms", {})}
        matched = [r for r in t_rows if str(r["id"]) in f0_by_id]
        if not matched:
            return {}
        res: dict[str, Any] = {}
        for arm in matched[0]["arms"].keys():
            dtau = [float(r["arms"][arm]["tau_effective"]) - float(f0_by_id[str(r["id"])]["tau_effective"]) for r in matched]
            win_tau = [1.0 if x > 0 else 0.0 for x in dtau]
            res[arm] = {
                "delta_tau_vs_F0_Normal": bootstrap_ci(dtau),
                "tau_win_rate_vs_F0_Normal": float(np.mean(win_tau)),
            }
        return res

    vs_f0_cross = {
        "groupA_3k": _attach_f0_contrasts(args.root / "groupA_3k/samples.jsonl", f0_3k_rows),
        "groupA_25k": _attach_f0_contrasts(args.root / "groupA_25k/samples.jsonl", f0_25k_rows),
        "groupB_3k": _attach_f0_contrasts(args.root / "groupB_3k/samples.jsonl", f0_3k_rows),
        "groupB_25k": _attach_f0_contrasts(args.root / "groupB_25k/samples.jsonl", f0_25k_rows),
    }

    train_summaries = {}
    for name in ("lt2_ckpt", "lt1_ckpt"):
        p = args.root / name / "train_summary.json"
        if p.exists():
            train_summaries[name] = json.loads(p.read_text(encoding="utf-8"))

    out = {
        "groupA_3k": ga_3k,
        "groupA_25k": ga_25k,
        "groupB_3k": gb_3k,
        "groupB_25k": gb_25k,
        "f0_compare_3k": f0_3k,
        "f0_compare_25k": f0_25k,
        "vs_f0_cross": vs_f0_cross,
        "train_summaries": train_summaries,
    }
    if args.sdpa_root is not None and (args.sdpa_root / "summary_report.json").exists():
        sdpa_out = json.loads((args.sdpa_root / "summary_report.json").read_text(encoding="utf-8"))
        out["sdpa_vs_fa_25k"] = _plot_sdpa_vs_fa_25k(
            sdpa_out, out, args.figures_dir / "fig9_sdpa_vs_fa_25k.png"
        )
    summary_path = args.root / "summary_report.json"
    summary_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {summary_path}")

    sfx = f" [{args.backend_label}]" if args.backend_label else ""
    labels_a = {
        "Base_16": "Base-16",
        "TF1_trunc6": "TF1 Trunc-6",
        "TF1_conf": "TF1 ConfCut",
        "TF2_refine": "TF2 Refine-2S",
        "TF3_ddtree_n8": "TF3 DDTree-N8",
        "TF3_ddtree_n12": "TF3 DDTree-N12",
        "TF4_query_guided": "TF4 Query10%",
    }
    labels_b = {
        "Base_16": "Base-16 (Distill)",
        "LT2_16": "LT2 TargetCE (16)",
        "LT2_trunc6": "LT2 TargetCE (T6)",
        "LT2_ddtree_n8": "LT2 + DDTree-N8",
        "LT1_refine_16": "LT1 2Step (16)",
        "LT1_refine_trunc6": "LT1 2Step (T6)",
    }

    if ga_3k["n"] > 0 and ga_25k["n"] > 0:
        _plot_two_budget_panel(
            ga_3k,
            ga_25k,
            labels_a,
            f"Group A (Training-Free Visual-10%){sfx}: VDC50 @ 3K (A4000) & 25K (3090)",
            args.figures_dir / "fig5_groupA_training_free.png",
        )
    if gb_3k["n"] > 0 and gb_25k["n"] > 0:
        _plot_two_budget_panel(
            gb_3k,
            gb_25k,
            labels_b,
            f"Group B (Light-Training on 250 Videos){sfx}: Held-Out VDC50 @ 3K & 25K",
            args.figures_dir / "fig6_groupB_light_training.png",
        )
    if ga_25k["n"] > 0 and gb_25k["n"] > 0:
        _plot_latency_breakdown(
            ga_25k,
            gb_25k,
            args.figures_dir / "fig7_ideas_25k_latency_breakdown.png",
        )

    labels_f0 = {
        "F0_Normal": "F0 Normal DFlash\n(100% Vis, Linear)",
        "F0_DDTree_N12": "F0 + DDTree-N12\n(100% Vis, Tree)",
        "Base_16": "Visual-10% Base-16\n(Distill, Linear)",
        "TF3_ddtree_n12": "Visual-10% + DDTree-N12\n(Distill, Tree)",
    }

    if f0_3k["n"] > 0 and f0_25k["n"] > 0:
        _plot_two_budget_panel(
            f0_3k,
            f0_25k,
            labels_f0,
            f"Direct Paired Comparison vs Normal DFlash (F0 100% Visual){sfx}: 3K & 25K",
            args.figures_dir / "fig8_vs_normal_dflash.png",
        )

    for tag, s in [
        ("Group A @ 3K", ga_3k),
        ("Group A @ 25K", ga_25k),
        ("Group B @ 3K", gb_3k),
        ("Group B @ 25K", gb_25k),
        ("Direct vs F0 Normal @ 3K", f0_3k),
        ("Direct vs F0 Normal @ 25K", f0_25k),
    ]:
        if s["n"] == 0:
            continue
        print(f"\n=== {tag} (N={s['n']}, AR={s['ar_time_s']['mean']:.3f}s) ===")
        for arm, a in s["arms"].items():
            te = a["tau_effective"]
            sp = a["e2e_speedup_vs_ar"]
            dt = a["delta_tau_vs_base"]
            rnd = a["rounds"]["mean"]
            ver_ms = a["verify_time_s"]["mean"] / max(rnd, 1e-6) * 1000.0
            print(
                f"  {arm:18s} | tau={te['mean']:.3f} [{te['ci_low']:.3f},{te['ci_high']:.3f}] "
                f"(dTau={dt['mean']:+.3f}) | time={a['total_time_s']['mean']:.3f}s (ver/rnd={ver_ms:.1f}ms) | "
                f"E2E={sp['mean']:.3f}x [{sp['ci_low']:.3f},{sp['ci_high']:.3f}] | "
                f"vlen={a['verify_len_mean']['mean']:.1f} | parity={a['parity_rate']*100:.1f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
