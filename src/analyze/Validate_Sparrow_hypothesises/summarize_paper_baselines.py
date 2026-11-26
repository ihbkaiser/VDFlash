"""Aggregate Track 1 (3B) and Track 2 (7B) paper baseline results and plots.

Computes paired bootstrap 95% confidence intervals across all evaluated
visual token budgets (`400`, `3000`, `13000`, `25000`) and emits clean JSON
plus high-DPI comparison figures under the specified report/output directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any


def bootstrap_ci(values: list[float], *, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Return mean, std, and deterministic bootstrap 95% CI."""

    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None, "std": None}
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / max(n, 1)
    std = var ** 0.5
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    return {
        "n": n,
        "mean": mean,
        "ci_low": means[int(0.025 * n_boot)],
        "ci_high": means[min(n_boot - 1, int(0.975 * n_boot))],
        "std": std,
    }


def _load_per_sample_rows(run_dir: Path) -> tuple[str, list[dict[str, Any]]]:
    per_sample = run_dir / "per_sample.json"
    samples_jsonl = run_dir / "samples.jsonl"
    if per_sample.is_file():
        rows = json.loads(per_sample.read_text(encoding="utf-8"))
        return "paper_runner", rows
    if samples_jsonl.is_file():
        rows = [json.loads(line) for line in samples_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        return "ideas_runner", rows
    return "missing", []


def _extract_arm_series(kind: str, rows: list[dict[str, Any]], arm_name: str) -> dict[str, Any]:
    taus: list[float] = []
    tau_props: list[float] = []
    e2e_ratios: list[float] = []
    dec_ratios: list[float] = []
    prefills: list[float] = []
    decodes: list[float] = []
    totals: list[float] = []
    ar_totals: list[float] = []
    draft_kvs: list[float] = []
    kept_vis: list[float] = []
    parities: list[float] = []

    for r in rows:
        arm = r["arms"][arm_name]
        if kind == "paper_runner":
            ar_t = float(r["ar_time_s"])
            tot_t = float(arm["total_s"])
            pre_t = float(arm["prefill_s"])
            dec_t = float(arm["decode_s"])
            dkv = float(arm.get("draft_kv_len", 0.0))
            kvis = float(arm.get("kept_visual_tokens", 0.0))
            par = 1.0 if arm.get("greedy_parity") else 0.0
        else:
            ar_t = float(r["target_generate_time_s"])
            tot_t = float(arm["total_time_s"])
            pre_t = float(arm["prefill_time_s"])
            dec_t = max(0.0, tot_t - pre_t)
            raw_kvis = arm.get("visual_tokens_retained")
            if raw_kvis is None:
                # _run_ddtree_variant omitted visual_tokens_retained; look up paired arm
                if "F0_" in arm_name and "F0_Normal" in r["arms"]:
                    raw_kvis = r["arms"]["F0_Normal"].get("visual_tokens_retained")
                elif "Base_16" in r["arms"]:
                    raw_kvis = r["arms"]["Base_16"].get("visual_tokens_retained")
            kvis = float(raw_kvis or 0.0)
            prompt_text_approx = 43.0
            dkv = prompt_text_approx + kvis
            par = 1.0 if arm.get("parity") else 0.0

        taus.append(float(arm["tau_effective"]))
        tau_props.append(float(arm["tau_proposal"]))
        e2e_ratios.append(ar_t / tot_t if tot_t > 0 else 0.0)
        ar_dec_t = max(1e-6, ar_t - pre_t)
        dec_ratios.append(ar_dec_t / dec_t if dec_t > 0 else 0.0)
        prefills.append(pre_t)
        decodes.append(dec_t)
        totals.append(tot_t)
        ar_totals.append(ar_t)
        draft_kvs.append(dkv)
        kept_vis.append(kvis)
        parities.append(par)

    sum_ar = sum(ar_totals)
    sum_tot = sum(totals)
    return {
        "n": len(rows),
        "tau_effective": bootstrap_ci(taus),
        "tau_proposal": bootstrap_ci(tau_props),
        "e2e_speedup": bootstrap_ci(e2e_ratios),
        "e2e_speedup_aggregate": (sum_ar / sum_tot) if sum_tot > 0 else 0.0,
        "decode_speedup": bootstrap_ci(dec_ratios),
        "prefill_s": bootstrap_ci(prefills),
        "decode_s": bootstrap_ci(decodes),
        "total_s": bootstrap_ci(totals),
        "ar_total_s": bootstrap_ci(ar_totals),
        "draft_kv_len": bootstrap_ci(draft_kvs),
        "kept_visual_tokens": bootstrap_ci(kept_vis),
        "greedy_parity_rate": sum(parities) / max(len(parities), 1),
    }


def collect_suite(sources: dict[str, list[Path]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for budget_key, dirs in sources.items():
        budget_arms: dict[str, Any] = {}
        for d in dirs:
            kind, rows = _load_per_sample_rows(d)
            if not rows:
                continue
            for arm_name in rows[0]["arms"]:
                tag = f"{d.name}:{arm_name}"
                budget_arms[arm_name if arm_name not in budget_arms else tag] = {
                    "source_dir": str(d),
                    "metrics": _extract_arm_series(kind, rows, arm_name),
                }
        if budget_arms:
            out[budget_key] = budget_arms
    return out


def _metric_val_and_err(entry: dict[str, Any] | None, metric_key: str) -> tuple[float, float, float]:
    """Return ``(mean, err_low, err_high)`` for errorbar plotting."""

    if entry is None:
        nan = float("nan")
        return nan, 0.0, 0.0
    m = entry["metrics"][metric_key]
    mean = float(m["mean"])
    lo = float(m.get("ci_low") if m.get("ci_low") is not None else mean)
    hi = float(m.get("ci_high") if m.get("ci_high") is not None else mean)
    return mean, max(0.0, mean - lo), max(0.0, hi - mean)


def _plot_track1_figures(t1: dict[str, Any], fig_dir: Path) -> list[str]:
    import matplotlib.pyplot as plt
    import numpy as np

    budgets = ["400", "3000", "13000", "25000"]
    labels_b = ["400", "3K", "13K", "25K"]
    if not all(b in t1 for b in budgets):
        return []

    generated: list[str] = []
    xs = np.arange(len(budgets), dtype=float)

    # 1. Track 1 primary scaling across 4 budgets (3 panels: tau_eff, Decode Speedup, E2E Speedup)
    arms_order = [
        ("GLANCE_N63_V10", "Ours V10% + GLANCE N=63", "#9467bd", "D", "-"),
        ("TF3_ddtree_n12", "Ours V10% + DDTree N=12", "#d62728", "o", "-"),
        ("LT2_ddtree_n8", "Ours LT2 + DDTree N=8", "#e377c2", "^", "-."),
        ("GLANCE_N63_Full", "GLANCE (Full, N=63)", "#1f77b4", "s", "--"),
        ("GLANCE_N12_Full", "GLANCE (Full, N=12)", "#17becf", "P", "--"),
        ("F0_DDTree_N12", "DFlash Full + DDTree N=12", "#bcbd22", "*", ":"),
        ("Base_16", "Ours V10% Linear-16", "#ff7f0e", "v", "-."),
        ("F0_Normal", "DFlash Full Linear-16", "#8c564b", "<", ":"),
        ("ViSpec_3B", "ViSpec-3B (Official)", "#2ca02c", "X", "-"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=180)
    panels = [
        ("tau_effective", "Mean tau_effective (tokens / step)", "3B: Accepted Length (tau_eff)", False),
        ("decode_speedup", "Decode Speedup vs Paired AR", "3B: Decode Speedup (w/ 95% CI)", True),
        ("e2e_speedup", "End-to-End Speedup vs Paired AR", "3B: E2E Speedup (3K: 3090 vs A4000 note)", True),
    ]
    for ax, (mkey, ylabel, title, show_ar) in zip(axes, panels):
        for arm_key, label, col, mk, ls in arms_order:
            ys, elo, ehi = [], [], []
            for b in budgets:
                val, dl, dh = _metric_val_and_err(t1[b].get(arm_key), mkey)
                ys.append(val)
                elo.append(dl)
                ehi.append(dh)
            ax.errorbar(
                xs,
                ys,
                yerr=[elo, ehi],
                label=label,
                color=col,
                marker=mk,
                linestyle=ls,
                linewidth=1.9,
                capsize=2.5,
                elinewidth=1.0,
            )
        if show_ar:
            ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.1, label="AR Baseline (1.0x)")
        ax.set_xticks(xs, labels_b)
        ax.set_xlabel("Visual Token Budget")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[-1].legend(fontsize=7.5, loc="upper right", ncol=1)
    plt.tight_layout()
    p1 = fig_dir / "track1_3b_scaling_4budgets.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(p1))

    # 2. Track 1 complete 13-method heatmap across 4 budgets (tau_eff & Decode Speedup)
    all_methods = [
        ("GLANCE_N63_V10", "GLANCE N=63 + V10% (Ours)"),
        ("GLANCE_N63_Full", "GLANCE N=63 (Full)"),
        ("TF3_ddtree_n12", "V10% + DDTree N=12 (Ours)"),
        ("F0_DDTree_N12", "Full + DDTree N=12"),
        ("GLANCE_N12_Full", "GLANCE N=12 (Full)"),
        ("LT2_ddtree_n8", "LT2 + DDTree N=8 (Ours)"),
        ("Base_16", "V10% Linear-16 (Ours)"),
        ("LT2_trunc6", "LT2 Trunc-6 (Ours)"),
        ("LT2_16", "LT2 Linear-16"),
        ("F0_Normal", "DFlash Full Linear-16"),
        ("LT1_refine_trunc6", "LT1 Refine Trunc-6"),
        ("LT1_refine_16", "LT1 Refine Linear-16"),
        ("ViSpec_3B", "ViSpec-3B (Official)"),
    ]
    present_methods = [(k, lbl) for k, lbl in all_methods if any(k in t1[b] for b in budgets)]
    if present_methods:
        tau_mat = np.full((len(present_methods), len(budgets)), np.nan)
        dec_mat = np.full((len(present_methods), len(budgets)), np.nan)
        e2e_mat = np.full((len(present_methods), len(budgets)), np.nan)
        for i, (mk, _) in enumerate(present_methods):
            for j, b in enumerate(budgets):
                ent = t1[b].get(mk)
                if ent is not None:
                    tau_mat[i, j] = float(ent["metrics"]["tau_effective"]["mean"])
                    dec_mat[i, j] = float(ent["metrics"]["decode_speedup"]["mean"])
                    e2e_mat[i, j] = float(ent["metrics"]["e2e_speedup"]["mean"])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=180)
        yticks = list(range(len(present_methods)))
        ylabels = [lbl for _, lbl in present_methods]

        im1 = ax1.imshow(tau_mat, aspect="auto", cmap="YlGnBu", vmin=1.9, vmax=3.9)
        ax1.set_yticks(yticks, ylabels, fontsize=8.5)
        ax1.set_xticks(range(len(budgets)), labels_b)
        ax1.set_title("3B All Variants: tau_effective across 4 Budgets")
        for i in range(tau_mat.shape[0]):
            for j in range(tau_mat.shape[1]):
                val = tau_mat[i, j]
                if not np.isnan(val):
                    txt_col = "white" if val > 3.15 else "black"
                    ax1.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=8)
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

        im2 = ax2.imshow(dec_mat, aspect="auto", cmap="RdYlGn", vmin=0.75, vmax=2.3)
        ax2.set_yticks(yticks, [""] * len(ylabels))
        ax2.set_xticks(range(len(budgets)), labels_b)
        ax2.set_title("3B All Variants: Decode Speedup (top) / E2E (bottom)")
        for i in range(dec_mat.shape[0]):
            for j in range(dec_mat.shape[1]):
                dv, ev = dec_mat[i, j], e2e_mat[i, j]
                if not np.isnan(dv):
                    txt_col = "white" if dv < 0.95 or dv > 2.0 else "black"
                    ax2.text(j, i, f"{dv:.2f}x\n({ev:.2f}x)", ha="center", va="center", color=txt_col, fontsize=7.2)
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

        plt.tight_layout()
        p2 = fig_dir / "track1_3b_all_variants_heatmap.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        generated.append(str(p2))

    # 3. Track 1 secondary metrics: Prefill+Decode Latency, Draft-KV Compression vs Speedup, Greedy Parity
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.0, 5.2), dpi=180)
    rep_latency = [
        ("GLANCE_N63_V10", "GLANCE N63 V10%", "#9467bd"),
        ("TF3_ddtree_n12", "V10%+DDTree12", "#d62728"),
        ("F0_Normal", "F0 Linear", "#8c564b"),
        ("ViSpec_3B", "ViSpec-3B", "#2ca02c"),
    ]
    w = 0.8 / len(rep_latency)
    for idx_m, (mk, lbl, col) in enumerate(rep_latency):
        offs = xs + (idx_m - (len(rep_latency) - 1) / 2) * w
        pres = [float(t1[b][mk]["metrics"]["prefill_s"]["mean"]) for b in budgets]
        decs = [float(t1[b][mk]["metrics"]["decode_s"]["mean"]) for b in budgets]
        ax1.bar(offs, pres, width=w * 0.9, color=col, alpha=0.45)
        ax1.bar(offs, decs, bottom=pres, width=w * 0.9, color=col, alpha=0.95, label=f"{lbl} (pre+dec)")
    ax1.set_xticks(xs, labels_b)
    ax1.set_xlabel("Visual Token Budget")
    ax1.set_ylabel("Mean Latency (s): light=prefill, solid=decode")
    ax1.set_title("3B Latency Breakdown vs Budget")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=7.5, loc="upper left")

    scatter_arms = [
        ("GLANCE_N63_V10", "GLANCE N=63 V10%", "#9467bd", "D"),
        ("TF3_ddtree_n12", "V10%+DDTree N=12", "#d62728", "o"),
        ("LT2_ddtree_n8", "LT2+DDTree N=8", "#e377c2", "^"),
        ("Base_16", "V10% Linear-16", "#ff7f0e", "v"),
        ("GLANCE_N63_Full", "GLANCE N=63 Full", "#1f77b4", "s"),
        ("GLANCE_N12_Full", "GLANCE N=12 Full", "#17becf", "P"),
        ("F0_DDTree_N12", "Full+DDTree N=12", "#bcbd22", "*"),
        ("F0_Normal", "Full Linear-16", "#8c564b", "<"),
    ]
    for ak, lbl, col, mk in scatter_arms:
        if ak in t1["13000"] and ak in t1["25000"]:
            x13 = max(1.0, float(t1["13000"][ak]["metrics"]["draft_kv_len"]["mean"]))
            y13 = float(t1["13000"][ak]["metrics"]["decode_speedup"]["mean"])
            x25 = max(1.0, float(t1["25000"][ak]["metrics"]["draft_kv_len"]["mean"]))
            y25 = float(t1["25000"][ak]["metrics"]["decode_speedup"]["mean"])
            ax2.scatter([x13], [y13], color=col, marker=mk, s=55, alpha=0.55)
            ax2.scatter([x25], [y25], color=col, marker=mk, s=90, label=lbl, edgecolors="black", linewidths=0.5)
            ax2.plot([x13, x25], [y13, y25], color=col, alpha=0.45, linewidth=1.1)
    ax2.set_xscale("log")
    ax2.set_xlabel("Draft KV Length (log scale; light=13K, dark=25K)")
    ax2.set_ylabel("Decode Speedup (vs Paired AR)")
    ax2.set_title("3B Long-Context Pareto: Draft KV vs Speedup")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=7.2, loc="center")

    parity_arms = [
        ("GLANCE_N63_V10", "GLANCE63 V10%", "#9467bd"),
        ("TF3_ddtree_n12", "V10%+DDTree12", "#d62728"),
        ("GLANCE_N63_Full", "GLANCE63 Full", "#1f77b4"),
        ("Base_16", "V10% Linear", "#ff7f0e"),
        ("F0_Normal", "Full Linear", "#8c564b"),
        ("ViSpec_3B", "ViSpec-3B", "#2ca02c"),
    ]
    pw = 0.8 / len(parity_arms)
    for idx_p, (pk, lbl, col) in enumerate(parity_arms):
        offs = xs + (idx_p - (len(parity_arms) - 1) / 2) * pw
        pars = [float(t1[b][pk]["metrics"]["greedy_parity_rate"]) for b in budgets]
        ax3.bar(offs, pars, width=pw * 0.9, color=col, label=lbl)
    ax3.set_xticks(xs, labels_b)
    ax3.set_ylim(0.0, 0.55)
    ax3.set_xlabel("Visual Token Budget")
    ax3.set_ylabel("Exact Greedy Parity Rate (N=25)")
    ax3.set_title("3B Greedy Parity Rate Across Budgets")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(fontsize=7.2, loc="upper left")

    plt.tight_layout()
    p3 = fig_dir / "track1_3b_latency_kv_parity.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(p3))
    return generated


def _plot_track2_figures(t2: dict[str, Any], fig_dir: Path) -> list[str]:
    import matplotlib.pyplot as plt
    import numpy as np

    b7_keys = [b for b in ["400", "3000", "13000"] if b in t2]
    if not b7_keys:
        return []

    generated: list[str] = []
    label_map = {"400": "400", "3000": "3K", "13000": "13K"}
    b7_labels = [label_map.get(b, b) for b in b7_keys]
    arm7_order = [
        ("Sparrow_7B", "Sparrow-7B (Official)", "#1f77b4"),
        ("MSD_cut_0_7B", "MSD-cut 0% (Draft No-Vis)", "#8c564b"),
        ("MSD_cut_10_7B", "MSD-cut 10% (T+S)", "#d62728"),
        ("SpecVLM_prune_MSD_7B", "SpecVLM Prune 10%@MSD", "#9467bd"),
        ("MSD_7B", "MSD-7B (Official, 100%)", "#2ca02c"),
        ("ViSpec_7B", "ViSpec-7B (Official)", "#ff7f0e"),
    ]
    avail = [(k, lbl, col) for k, lbl, col in arm7_order if any(k in t2[b] for b in b7_keys)]
    if not avail:
        return []

    x_base = np.arange(len(b7_keys), dtype=float)
    width = 0.82 / len(avail)

    # 4. Track 2 primary comparison (3 panels w/ 95% CI: tau_eff, Decode Speedup, E2E Speedup)
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2), dpi=180)
    panels7 = [
        ("tau_effective", "Mean tau_effective", "7B: Accepted Length (w/ 95% CI)", False),
        ("decode_speedup", "Decode Speedup vs Paired AR", "7B: Decode Speedup (w/ 95% CI)", True),
        ("e2e_speedup", "E2E Speedup vs Paired AR", "7B: E2E Speedup (13K Sparrow/ViSpec 2-GPU)", True),
    ]
    for ax, (mkey, ylabel, title, show_ar) in zip(axes, panels7):
        for idx_a, (ak, lbl, col) in enumerate(avail):
            offs = x_base + (idx_a - (len(avail) - 1) / 2) * width
            vals, elo, ehi = [], [], []
            for b in b7_keys:
                v, dl, dh = _metric_val_and_err(t2[b].get(ak), mkey)
                vals.append(0.0 if np.isnan(v) else v)
                elo.append(dl)
                ehi.append(dh)
            ax.bar(offs, vals, width=width * 0.92, yerr=[elo, ehi], capsize=2.2, color=col, label=lbl)
        if show_ar:
            ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.1)
        ax.set_xticks(x_base, b7_labels)
        ax.set_xlabel("Visual Token Budget")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
    axes[-1].legend(fontsize=7.5, loc="upper right")
    plt.tight_layout()
    p4 = fig_dir / "track2_7b_official_baselines.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(p4))

    # 5. Track 2 secondary metrics: Latency Breakdown, MSD Visual-Overcrowding Ablation, Parity Rate
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.0, 5.2), dpi=180)
    for idx_a, (ak, lbl, col) in enumerate(avail):
        offs = x_base + (idx_a - (len(avail) - 1) / 2) * width
        pres = [float(t2[b][ak]["metrics"]["prefill_s"]["mean"]) if ak in t2[b] else 0.0 for b in b7_keys]
        decs = [float(t2[b][ak]["metrics"]["decode_s"]["mean"]) if ak in t2[b] else 0.0 for b in b7_keys]
        ars = [float(t2[b][ak]["metrics"]["ar_total_s"]["mean"]) if ak in t2[b] else 0.0 for b in b7_keys]
        ax1.bar(offs, pres, width=width * 0.9, color=col, alpha=0.45)
        ax1.bar(offs, decs, bottom=pres, width=width * 0.9, color=col, alpha=0.95, label=lbl)
        ax1.scatter(offs, ars, color="black", marker="_", s=35, zorder=5)
    ax1.set_xticks(x_base, b7_labels)
    ax1.set_xlabel("Visual Token Budget (black tick = paired AR time)")
    ax1.set_ylabel("Mean Time (s): light=prefill, solid=decode")
    ax1.set_title("7B Latency Breakdown (13K Sparrow/ViSpec = auto 2-GPU)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=7.2, loc="upper left")

    msd_arms = [
        ("MSD_7B", "MSD-7B 100%", "#2ca02c", "s"),
        ("SpecVLM_prune_MSD_7B", "SpecVLM Prune 10%", "#9467bd", "^"),
        ("MSD_cut_10_7B", "MSD-cut 10% (T+S)", "#d62728", "o"),
        ("MSD_cut_0_7B", "MSD-cut 0%", "#8c564b", "D"),
    ]
    for ak, lbl, col, mk in msd_arms:
        for b, alpha_pt, ls in [("3000", 0.55, "--"), ("13000", 1.0, "-")]:
            if b in t2 and ak in t2[b]:
                kv = max(1.0, float(t2[b][ak]["metrics"]["draft_kv_len"]["mean"]))
                ds = float(t2[b][ak]["metrics"]["decode_speedup"]["mean"])
                tau = float(t2[b][ak]["metrics"]["tau_effective"]["mean"])
                ax2.scatter([kv], [ds], color=col, marker=mk, s=95 if b == "13000" else 55, alpha=alpha_pt,
                            edgecolors="black" if b == "13000" else "none", label=f"{lbl} ({label_map[b]})" if b == "13000" else None)
                dy_txt = -10 if ak == "SpecVLM_prune_MSD_7B" else 5
                ax2.annotate(f"t={tau:.2f}", (kv, ds), textcoords="offset points", xytext=(6, dy_txt), fontsize=7.2)
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1.1, label="AR Baseline (1.0x)")
    ax2.set_xscale("log")
    ax2.set_xlabel("MSD-7B Draft KV Length (log scale; light=3K, solid=13K)")
    ax2.set_ylabel("Decode Speedup (single RTX 3090)")
    ax2.set_title("7B Visual Overcrowding Ablation on MSD-7B")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=7.2, loc="lower left")

    for idx_a, (ak, lbl, col) in enumerate(avail):
        offs = x_base + (idx_a - (len(avail) - 1) / 2) * width
        pars = [float(t2[b][ak]["metrics"]["greedy_parity_rate"]) if ak in t2[b] else 0.0 for b in b7_keys]
        ax3.bar(offs, pars, width=width * 0.9, color=col, label=lbl)
    ax3.set_xticks(x_base, b7_labels)
    ax3.set_ylim(0.0, 0.65)
    ax3.set_xlabel("Visual Token Budget")
    ax3.set_ylabel("Exact Greedy Parity Rate (N=25)")
    ax3.set_title("7B Greedy Parity Rate Across Budgets")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(fontsize=7.0, loc="upper left")

    plt.tight_layout()
    p5 = fig_dir / "track2_7b_latency_kv_parity.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(p5))
    return generated


def generate_figures(summary: dict[str, Any], fig_dir: Path) -> list[str]:
    """Generate clean multi-metric comparison figures for Track 1 (3B) and Track 2 (7B)."""

    import matplotlib

    matplotlib.use("Agg")
    fig_dir.mkdir(parents=True, exist_ok=True)

    generated: list[str] = []
    t1 = summary.get("track1_3b", {})
    if t1:
        generated.extend(_plot_track1_figures(t1, fig_dir))
    t2 = summary.get("track2_7b", {})
    if t2:
        generated.extend(_plot_track2_figures(t2, fig_dir))
    return generated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--fig-dir", type=Path, required=True)
    args = parser.parse_args()

    t1_sources = {
        "400": [
            Path("results/paper_baselines_3b_20261123/f0_compare_400"),
            Path("results/paper_baselines_3b_20261123/groupB_400"),
            Path("results/paper_baselines_3b_20261123/glance_400"),
            Path("results/paper_baselines_3b_20261123/vispec_400"),
        ],
        "3000": [
            Path("results/visual10_ideas_fa_20261122/f0_compare_3k"),
            Path("results/visual10_ideas_fa_20261122/groupB_3k"),
            Path("results/paper_baselines_3b_20261123/glance_3k"),
            Path("results/paper_baselines_3b_20261123/vispec_3k"),
        ],
        "13000": [
            Path("results/paper_baselines_3b_20261123/f0_compare_13k"),
            Path("results/paper_baselines_3b_20261123/groupB_13k"),
            Path("results/paper_baselines_3b_20261123/glance_13k"),
            Path("results/paper_baselines_3b_20261123/vispec_13k"),
        ],
        "25000": [
            Path("results/visual10_ideas_fa_20261122/f0_compare_25k"),
            Path("results/visual10_ideas_fa_20261122/groupB_25k"),
            Path("results/paper_baselines_3b_20261123/glance_25k"),
            Path("results/paper_baselines_3b_20261123/vispec_25k"),
        ],
    }
    t2_sources = {
        "400": [
            Path("results/paper_baselines_7b_20261123/msd_400"),
            Path("results/paper_baselines_7b_20261123/sparrow_400"),
            Path("results/paper_baselines_7b_20261123/vispec_400"),
        ],
        "3000": [
            Path("results/paper_baselines_7b_20261123/msd_3k"),
            Path("results/paper_baselines_7b_20261123/sparrow_3k"),
            Path("results/paper_baselines_7b_20261123/vispec_3k"),
        ],
        "13000": [
            Path("results/paper_baselines_7b_20261123/msd_13k"),
            Path("results/paper_baselines_7b_20261123/sparrow_13k"),
            Path("results/paper_baselines_7b_20261123/vispec_13k"),
        ],
    }

    summary = {
        "track1_3b": collect_suite(t1_sources),
        "track2_7b": collect_suite(t2_sources),
    }
    figs = generate_figures(summary, args.fig_dir)
    summary["figures"] = figs
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_json} and figures: {figs}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
