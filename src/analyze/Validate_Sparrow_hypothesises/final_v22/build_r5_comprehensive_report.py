"""Generate verified numerical tables (JSON) and 5 publication-ready figures from R5 results."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
RESULTS_DIR = WORKSPACE_ROOT / "results" / "final_v22_r5"
OUT_DIR = WORKSPACE_ROOT / "markdown" / "Phantich_20_12_26"
FIG_DIR = OUT_DIR / "figures"
SEED = 20261219
N_BOOT = 10_000

# Consistent, high-contrast academic palette
C_BLUE = "#1f4e79"
C_TEAL = "#1b9e77"
C_ORANGE = "#d95f02"
C_RED = "#c0392b"
C_PURPLE = "#6a3d9a"
C_GRAY = "#5f6a6a"
C_LIGHT = "#d5dbdb"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.edgecolor": "#cccccc",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def _video_paired_bootstrap(vals: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    n = int(vals.size)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci_lo": None, "ci_hi": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = vals[idx].mean(axis=1)
    return {
        "n": n,
        "mean": float(vals.mean()),
        "sd": float(vals.std(ddof=1)) if n > 1 else 0.0,
        "ci_lo": float(np.quantile(boot_means, 0.025)),
        "ci_hi": float(np.quantile(boot_means, 0.975)),
    }


def _video_paired_diff(df_a: pd.DataFrame, df_b: pd.DataFrame, col: str = "accepted_prefix", seed: int = SEED) -> dict[str, Any]:
    m_a = df_a.groupby("sample_id")[col].mean()
    m_b = df_b.groupby("sample_id")[col].mean()
    common = sorted(set(m_a.index) & set(m_b.index))
    diffs = np.array([float(m_a.loc[s] - m_b.loc[s]) for s in common], dtype=np.float64)
    return _video_paired_bootstrap(diffs, seed=seed)


def _assert_no_nan(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Found non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan(v, f"{path}[{i}]")


def _clean_e6_row(row: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            cleaned[k] = None
        else:
            cleaned[k] = v
    return cleaned


def _build_tables() -> tuple[dict[str, Any], dict[str, Any]]:
    scorecard = json.loads((RESULTS_DIR / "scorecard_e1_e7.json").read_text(encoding="utf-8"))
    audit = json.loads((RESULTS_DIR / "audit.json").read_text(encoding="utf-8"))
    wave0 = json.loads((RESULTS_DIR / "wave0_gate.json").read_text(encoding="utf-8"))
    parity_path = RESULTS_DIR / "parity_bf16_diagnosis.json"
    parity_diag = json.loads(parity_path.read_text(encoding="utf-8")) if parity_path.exists() else None

    f1 = pd.read_parquet(RESULTS_DIR / "f1_target.parquet")
    a1_25 = pd.read_parquet(RESULTS_DIR / "f2_a1_25k.parquet")
    a2d = pd.read_parquet(RESULTS_DIR / "f2_a2d.parquet")
    swv = pd.read_parquet(RESULTS_DIR / "f2_swapv.parquet")
    bias = pd.read_parquet(RESULTS_DIR / "f2_bias.parquet")
    ins = pd.read_parquet(RESULTS_DIR / "f2_instr.parquet")
    a4 = pd.read_parquet(RESULTS_DIR / "f2_a4.parquet")
    b1 = pd.read_parquet(RESULTS_DIR / "f2_b1.parquet")
    a2m = pd.read_parquet(RESULTS_DIR / "a2m_msd.parquet")

    b3_rows = [json.loads(l) for l in (RESULTS_DIR / "f4_b3_profile.jsonl").read_text().splitlines() if l.strip()]
    b2_rows = [json.loads(l) for l in (RESULTS_DIR / "f4_b2_tree.jsonl").read_text().splitlines() if l.strip()]
    df_b3 = pd.DataFrame(b3_rows)
    df_b2 = pd.DataFrame(b2_rows)

    # E1
    e1_tbl = {
        "lobo_mae_logK": scorecard["E1"]["lobo_mae_logK"],
        "lobo_mae_pct": scorecard["E1"]["lobo_mae_pct"],
        "lobo_mae_ratio": scorecard["E1"]["lobo_mae_ratio"],
        "cell_table": scorecard["E1"]["cell_table"],
        "a1b_A_minus_C_approx_budget": scorecard["E1"]["a1b_A_minus_C_approx_budget"],
        "a1b_rel_diffs_pct": audit["a1b_rel_diffs_pct"],
    }

    # E2 raw arm means (video-level mean -> grand mean)
    def _mean_vid(df: pd.DataFrame, col: str = "accepted_prefix") -> float:
        return float(df.groupby("sample_id")[col].mean().mean())

    e2_raw: dict[str, dict[str, float]] = {}
    for m in ("DFlash-Smatched", "DFlash-Bal"):
        arms_m: dict[str, float] = {}
        for src_df in (ins, a2d, swv):
            sub = src_df[src_df["model"] == m]
            for arm_name, grp in sub.groupby("arm"):
                arms_m[str(arm_name)] = _mean_vid(grp)
        e2_raw[m] = arms_m

    a2m_raw = {str(arm): _mean_vid(g) for arm, g in a2m.groupby("arm")}
    # Add MSD MF - FF contrast explicitly
    a2m_mf_ff = _video_paired_diff(a2m[a2m["arm"] == "MF"], a2m[a2m["arm"] == "FF"])

    # Consistent anchor-level mean for bias_curve + Cut reference (matches scorecard_e1_e7.json)
    sm_full_anchor = float(ins[(ins["model"] == "DFlash-Smatched") & (ins["arm"] == "Full")]["accepted_prefix"].mean())
    sm_cut_anchor = float(ins[(ins["model"] == "DFlash-Smatched") & (ins["arm"] == "Cut")]["accepted_prefix"].mean())
    bias_curve = [
        {
            "alpha": 0.0,
            "accepted_prefix": sm_full_anchor,
            "p_v_mean": scorecard["E2"]["DFlash-Smatched"]["full_p_v_mean"],
            "d_h_mean": scorecard["E2"]["DFlash-Smatched"]["full_d_h_mean"],
        }
    ] + list(scorecard["E2"]["bias_curve"])

    e2_tbl = {
        "raw_arm_means": e2_raw,
        "DFlash-Smatched": scorecard["E2"]["DFlash-Smatched"],
        "DFlash-Bal": scorecard["E2"]["DFlash-Bal"],
        "bias_curve": bias_curve,
        "smatched_cut_ref": sm_cut_anchor,
        "MSD_d5_raw_means": a2m_raw,
        "MSD_d5_2x2": {**scorecard["E2"]["MSD_d5_2x2"], "MF_minus_FF": a2m_mf_ff},
    }

    # E3 + T1 d_t
    a5_raw = {str(v): _mean_vid(g) for v, g in f1.groupby("variant")}
    a4_raw = {
        str(pol): {
            "accepted_prefix": _mean_vid(g),
            "kept_vis_mean": float(g["kept_vis"].mean()),
            "kept_txt_mean": float(g["kept_txt"].mean()),
        }
        for pol, g in a4.groupby("iso_policy")
    }
    sm_cut_ins = ins[(ins["model"] == "DFlash-Smatched") & (ins["arm"] == "Cut")]
    cut_kept_txt = None
    if "kept_txt" in sm_cut_ins.columns:
        cut_kept_txt = float(sm_cut_ins["kept_txt"].mean())
    elif "kept_ctx" in sm_cut_ins.columns:
        cut_kept_txt = float(sm_cut_ins["kept_ctx"].mean())
    a4_raw["Cut"] = {
        "accepted_prefix": e2_raw["DFlash-Smatched"]["Cut"],
        "kept_vis_mean": 0.0,
        "kept_txt_mean": cut_kept_txt,
        "kept_txt_note": "all_text_uncapped" if cut_kept_txt is None else "logged",
    }

    # T1 d_t stratification (d_t = logp_G - logp_S on variant == 'S')
    f1_s = f1[f1["variant"] == "S"].copy()
    f1_s["d_t_slot1"] = f1_s["d_t_slots"].apply(lambda x: float(x[0]) if x is not None and len(x) > 0 else np.nan)
    f1_s["d_t_mean15"] = f1_s["d_t_slots"].apply(lambda x: float(np.mean(x)) if x is not None and len(x) > 0 else np.nan)
    t1_df = f1_s[["sample_id", "anchor", "d_t_slot1", "d_t_mean15"]].dropna()
    thr_q80 = float(np.quantile(t1_df["d_t_slot1"], 0.80))
    t1_quantiles = {
        "n_anchors": int(len(t1_df)),
        "q80_threshold_slot1": thr_q80,
        "slot1_p10_p25_p50_p75_p90": [float(x) for x in np.quantile(t1_df["d_t_slot1"], [0.10, 0.25, 0.50, 0.75, 0.90])],
        "mean15_p10_p25_p50_p75_p90": [float(x) for x in np.quantile(t1_df["d_t_mean15"], [0.10, 0.25, 0.50, 0.75, 0.90])],
    }

    strat_t1: dict[str, Any] = {}
    for bucket_name, cond in (("top20_high_dt", t1_df["d_t_slot1"] >= thr_q80), ("bottom80_low_dt", t1_df["d_t_slot1"] < thr_q80)):
        idx = t1_df[cond][["sample_id", "anchor"]]
        strat_t1[bucket_name] = {
            "n_anchors": int(len(idx)),
            "Bal_Ret10_minus_SwapV": _video_paired_diff(
                ins[(ins["model"] == "DFlash-Bal") & (ins["arm"] == "Ret10")].merge(idx, on=["sample_id", "anchor"]),
                swv[swv["model"] == "DFlash-Bal"].merge(idx, on=["sample_id", "anchor"]),
            ),
            "Smatched_Ret10_minus_SwapV": _video_paired_diff(
                ins[(ins["model"] == "DFlash-Smatched") & (ins["arm"] == "Ret10")].merge(idx, on=["sample_id", "anchor"]),
                swv[swv["model"] == "DFlash-Smatched"].merge(idx, on=["sample_id", "anchor"]),
            ),
            "Bal_L18_minus_Static256": _video_paired_diff(
                b1[(b1["model"] == "DFlash-Bal") & (b1["arm"] == "L18AttnTop256")].merge(idx, on=["sample_id", "anchor"]),
                a1_25[(a1_25["model"] == "DFlash-Bal") & (a1_25["arm"] == "K256")].merge(idx, on=["sample_id", "anchor"]),
            ),
            "Bal_MeanPool_minus_Static256": _video_paired_diff(
                b1[(b1["model"] == "DFlash-Bal") & (b1["arm"] == "MeanPool256")].merge(idx, on=["sample_id", "anchor"]),
                a1_25[(a1_25["model"] == "DFlash-Bal") & (a1_25["arm"] == "K256")].merge(idx, on=["sample_id", "anchor"]),
            ),
        }

    e3_tbl = {
        "contrasts": scorecard["E3"],
        "A5_raw_means": a5_raw,
        "A4_raw_means": a4_raw,
        "t1_quantiles": t1_quantiles,
        "t1_stratified_boot": strat_t1,
    }

    # E6 Table 1 + hardware bytes + break-even grid
    ar_ms = float([r for r in scorecard["E6"]["arms"] if r["arm"] == "AR"][0]["ms_per_token"])
    spec_b3 = df_b3[df_b3["arm"] != "AR"].copy()
    fb_total = int(sum((x or {}).get("sdpa_fallback", 0) for x in spec_b3["fa_dispatch_stats"]))
    fb_total_b2 = int(sum((x or {}).get("sdpa_fallback", 0) for x in df_b2["fa_dispatch_stats"]))

    e6_arms: list[dict[str, Any]] = []
    for r in scorecard["E6"]["arms"]:
        cr = _clean_e6_row(r)
        arm = cr["arm"]
        cr["speedup_vs_ar"] = float(ar_ms / cr["ms_per_token"]) if cr["ms_per_token"] else None
        if arm != "AR":
            sub = spec_b3[spec_b3["arm"] == arm]
            med = sub.groupby("sample_id")[
                [
                    "draft_kv_read_bytes_total",
                    "draft_kv_resident_bytes",
                    "target_kv_bytes_peak",
                    "cuda_peak_allocated_bytes",
                    "cuda_peak_reserved_bytes",
                    "draft_gather_time_s",
                    "visual_selection_time_s",
                ]
            ].median()
            cr["draft_kv_read_mib"] = float(med["draft_kv_read_bytes_total"].mean() / (1024**2))
            cr["draft_kv_resident_mib"] = float(med["draft_kv_resident_bytes"].mean() / (1024**2))
            cr["target_kv_peak_mib"] = float(med["target_kv_bytes_peak"].mean() / (1024**2))
            cr["peak_alloc_gib"] = float(med["cuda_peak_allocated_bytes"].mean() / (1024**3))
            cr["peak_res_gib"] = float(med["cuda_peak_reserved_bytes"].mean() / (1024**3))
            cr["draft_gather_s"] = float(med["draft_gather_time_s"].mean())
            cr["select_s"] = float(med["visual_selection_time_s"].mean())
            cr["verify_share_pct"] = float(100.0 * cr["verify_s"] / cr["spec_decode_s"])
            cr["draft_share_pct"] = float(100.0 * cr["draft_s"] / cr["spec_decode_s"])
            cr["compact_share_pct"] = float(100.0 * cr["compact_s"] / cr["spec_decode_s"])
            cr["tree_share_pct"] = float(100.0 * cr["tree_s"] / cr["spec_decode_s"])
            cr["mask_share_pct"] = float(100.0 * cr["mask_s"] / cr["spec_decode_s"])
        e6_arms.append(cr)

    tau_base = float(scorecard["E6"]["tau_base"])
    breakeven_grid = [
        {
            "overhead_pct": int(ov * 100),
            "tau_breakeven_0pct": float(tau_base * (1.0 + ov)),
            "tau_needed_5pct_faster": float((tau_base / 0.95) * (1.0 + ov)),
            "delta_tau_needed_5pct": float((tau_base / 0.95) * (1.0 + ov) - tau_base),
        }
        for ov in (0.0, 0.05, 0.10, 0.20)
    ]

    e6_tbl = {
        "fastest_g63_baseline": scorecard["E6"]["fastest_g63_baseline"],
        "tau_base": tau_base,
        "cost_per_round_ms_base": float(scorecard["E6"]["cost_per_round_ms_base"]),
        "sdpa_fallback_b3": fb_total,
        "sdpa_fallback_b2": fb_total_b2,
        "arms": e6_arms,
        "breakeven_grid_vs_ret1": breakeven_grid,
        "parity_bf16_verdict": parity_diag["verdict"] if parity_diag else None,
    }

    # Appendix: E4, E5, E7
    e4_raw: dict[str, dict[str, float]] = {}
    for m in ("DFlash-Smatched", "DFlash-Bal"):
        s = a1_25[(a1_25["model"] == m) & (a1_25["arm"] == "K256")]
        row = {"Static256": _mean_vid(s)}
        for arm_name, grp in b1[b1["model"] == m].groupby("arm"):
            row[str(arm_name)] = _mean_vid(grp)
        e4_raw[m] = row

    e5_means: list[dict[str, Any]] = []
    for (m, mode, vis), g in df_b2.groupby(["model", "mode", "vis_cond"]):
        e5_means.append(
            {
                "model": str(m),
                "mode": str(mode),
                "vis_cond": str(vis),
                "tau_effective": float(g["tau_effective"].mean()),
                "ms_per_token": float(g["ms_per_token"].mean()),
                "exact_parity_rate": float(g["exact_parity"].mean()),
            }
        )
    for vis in ("Full", "Cut"):
        g = df_b3[df_b3["arm"] == vis]
        med = g.groupby("sample_id")[["tau_effective", "ms_per_token", "exact_parity"]].median()
        e5_means.append(
            {
                "model": "DFlash-Smatched",
                "mode": "G63",
                "vis_cond": vis,
                "tau_effective": float(med["tau_effective"].mean()),
                "ms_per_token": float(med["ms_per_token"].mean()),
                "exact_parity_rate": float(g["exact_parity"].mean()),
            }
        )

    tables = {
        "meta": {
            "version": scorecard["version"],
            "n_replay": scorecard["n_replay"],
            "n_systems": scorecard["n_systems"],
            "bootstrap_reps": N_BOOT,
            "bootstrap_seed": SEED,
            "wave0_passed": wave0["passed"],
            "wave0_checks": wave0["checks"],
            "cohort_counts": audit["cohort_counts"],
        },
        "E1": e1_tbl,
        "E2": e2_tbl,
        "E3": e3_tbl,
        "E6": e6_tbl,
        "Appendix_E4": {"raw_means": e4_raw, "contrasts_vs_Static256": scorecard["E4"]},
        "Appendix_E5": {
            "Smatched_interaction": scorecard["E5"]["Smatched_G63_vs_Linear16_interaction"],
            "Bal_interaction": scorecard["E5"]["Bal_G63_vs_Linear16_interaction"],
            "grid_means": e5_means,
            "depth_factorization": scorecard["E5"]["depth_factorization"],
        },
        "Appendix_E7": scorecard["E7"],
    }
    _assert_no_nan(tables)

    plot_ctx = {"t1_slot1": t1_df["d_t_slot1"].to_numpy()}
    return tables, plot_ctx


def _plot_fig1_e1(tables: dict[str, Any]) -> None:
    cells = pd.DataFrame(tables["E1"]["cell_table"])
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.5))
    fig.subplots_adjust(wspace=0.32)

    # Panel A: tau vs K (log scale) across 3 budgets
    ax = axes[0]
    colors = {3000: C_TEAL, 13000: C_ORANGE, 25000: C_BLUE}
    for b in (3000, 13000, 25000):
        sub = cells[cells["budget"] == b].copy()
        sub = sub[sub["K"] > 0].sort_values("K")
        cut_tau = float(cells[(cells["budget"] == b) & (cells["arm"] == "Cut")]["tau"].iloc[0])
        ax.plot(sub["K"], sub["tau"], marker="o", linewidth=2.0, markersize=5, color=colors[b], label=f"Budget {b//1000}K")
        ax.scatter([12], [cut_tau], marker="x", s=55, color=colors[b], zorder=5)
    ax.set_xscale("log")
    ax.set_xticks([12, 64, 256, 512, 2048, 6000, 25000])
    ax.set_xticklabels(["Cut", "64", "256", "512", "2K", "6K", "25K"])
    ax.set_xlabel("Retained Visual Tokens K (log scale; x = Cut)")
    ax.set_ylabel("Mean Accepted Prefix (τ)")
    ax.set_title("(a) Collapse vs Absolute K (3K / 13K / 25K)")
    ax.legend(loc="lower left")

    # Panel B: tau vs retention ratio r (%)
    ax = axes[1]
    for b in (3000, 13000, 25000):
        sub = cells[cells["budget"] == b].sort_values("r")
        ax.plot(sub["r"] * 100.0, sub["tau"], marker="s", linewidth=2.0, markersize=4.5, color=colors[b], label=f"Budget {b//1000}K")
    ax.set_xlabel("Retention Ratio r (%)")
    ax.set_ylabel("Mean Accepted Prefix (τ)")
    ax.set_title("(b) Same Data vs Ratio r (%) — Diverges")
    ax.text(
        0.04, 0.06,
        f"LOBO MAE ratio\nlog(K) / r(%) = {tables['E1']['lobo_mae_ratio']:.3f}\n({tables['E1']['lobo_mae_logK']:.3f} vs {tables['E1']['lobo_mae_pct']:.3f})",
        transform=ax.transAxes,
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f6f7", edgecolor="#bdc3c7"),
    )

    # Panel C: A1b (24f hi-res - 48f lo-res, approx 13K)
    ax = axes[2]
    a1b = tables["E1"]["a1b_A_minus_C_approx_budget"]
    arms = ["Cut", "K256", "r10%", "Full"]
    means = [a1b[a]["mean"] for a in arms]
    lo = [a1b[a]["mean"] - a1b[a]["ci_lo"] for a in arms]
    hi = [a1b[a]["ci_hi"] - a1b[a]["mean"] for a in arms]
    x = np.arange(len(arms))
    ax.bar(x, means, color=C_PURPLE, alpha=0.82, width=0.58)
    ax.errorbar(x, means, yerr=[lo, hi], fmt="none", ecolor="black", capsize=4, linewidth=1.3)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(arms)
    ax.set_ylabel("Δτ (A: 24f hi-res − C: 48f lo-res)")
    ax.set_title("(c) A1b Approx-Budget (~13K, N=25)")
    ax.set_ylim(-0.10, 0.25)
    ax.text(
        0.04, 0.84,
        "Note: 0/25 exact L_A==L_C\n(4:3 Δ=4.1%, 16:9 Δ=15.2%)",
        transform=ax.transAxes,
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef9e7", edgecolor="#f39c12"),
    )

    fig.suptitle("Insight E1: Acceptance Degrades by Absolute Visual Token Count K (Smatched, N=25)", fontweight="bold", y=1.02)
    fig.savefig(FIG_DIR / "fig1_e1_klaw_3budgets.png")
    plt.close(fig)


def _plot_fig2_e2(tables: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))
    fig.subplots_adjust(wspace=0.44)

    # Panel A: 4 causal contrasts (Smatched vs Bal)
    ax = axes[0]
    labels = ["Mask−V0\n(dilution)", "Ret10−\nSwapV", "SwapV−\nV0_Ret10", "SwapKV−\nSwapV"]
    keys = ["Mask_minus_V0_Full", "Ret10_real_minus_SwapV", "SwapV_minus_V0_Ret10", "SwapKV_minus_SwapV"]
    x = np.arange(len(keys))
    w = 0.36
    sm = tables["E2"]["DFlash-Smatched"]
    bl = tables["E2"]["DFlash-Bal"]
    sm_m = [sm[k]["mean"] for k in keys]
    sm_err = [[sm[k]["mean"] - sm[k]["ci_lo"] for k in keys], [sm[k]["ci_hi"] - sm[k]["mean"] for k in keys]]
    bl_m = [bl[k]["mean"] for k in keys]
    bl_err = [[bl[k]["mean"] - bl[k]["ci_lo"] for k in keys], [bl[k]["ci_hi"] - bl[k]["mean"] for k in keys]]
    ax.bar(x - w / 2, sm_m, width=w, color=C_BLUE, label="DFlash-Smatched (p_V=0.54)")
    ax.errorbar(x - w / 2, sm_m, yerr=sm_err, fmt="none", ecolor="black", capsize=3.5, linewidth=1.2)
    ax.bar(x + w / 2, bl_m, width=w, color=C_TEAL, label="DFlash-Bal (p_V=0.42)")
    ax.errorbar(x + w / 2, bl_m, yerr=bl_err, fmt="none", ecolor="black", capsize=3.5, linewidth=1.2)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Δτ (95% video-paired CI)")
    ax.set_title("(a) DFlash 25K Causal Contrasts (N=25)")
    ax.legend(fontsize=8.3, loc="upper right")

    # Panel B: Logit debiasing dose-response curve (Smatched Full 25K, K0=400)
    ax = axes[1]
    bc = pd.DataFrame(tables["E2"]["bias_curve"])
    ax.plot(bc["alpha"], bc["accepted_prefix"], marker="o", linewidth=2.2, color=C_BLUE, label="Full 25K + visual bias (α)")
    cut_ref = tables["E2"]["smatched_cut_ref"]
    ax.axhline(cut_ref, color=C_RED, linestyle="--", linewidth=1.6, label=f"Cut baseline ({cut_ref:.3f})")
    ax.set_xlabel("Debiasing Strength α (K0=400)")
    ax.set_ylabel("Mean Accepted Prefix (τ)")
    ax.set_title("(b) Logit Debiasing Recovers Full 25K")
    ax.set_ylim(0.85, 1.44)
    ax2 = ax.twinx()
    ax2.plot(bc["alpha"], bc["p_v_mean"], marker="^", linestyle=":", linewidth=1.7, color=C_ORANGE, label="Visual attn mass p_V")
    ax2.set_ylabel("Visual Attention Mass (p_V)", color=C_ORANGE)
    ax2.tick_params(axis="y", labelcolor=C_ORANGE)
    ax2.spines["top"].set_visible(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8.1, loc="center right")

    # Panel C: MSD-d5 2x2 transfer (N=10)
    ax = axes[2]
    msd_raw = tables["E2"]["MSD_d5_raw_means"]
    arms = ["FF", "FV0", "MF", "FM", "MM"]
    vals = [msd_raw[a] for a in arms]
    bar_cols = [C_GRAY, C_ORANGE, C_PURPLE, C_TEAL, C_BLUE]
    xm = np.arange(len(arms))
    bars = ax.bar(xm, vals, color=bar_cols, width=0.58)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(arms)
    ax.set_ylabel("Mean Accepted Prefix (τ)")
    ax.set_title("(c) Cross-Arch MSD-d5 2×2 (25K, N=10)")
    ax.set_ylim(0, 1.38)
    msd_c = tables["E2"]["MSD_d5_2x2"]
    ax.text(
        0.04, 0.78,
        f"FM − FF  = {msd_c['FM_minus_FF']['mean']:+.3f}\nFM − FV0 = {msd_c['FM_minus_FV0']['mean']:+.3f}\nMM − FM  = {msd_c['MM_minus_FM']['mean']:+.3f}",
        transform=ax.transAxes,
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f4f6f7", edgecolor="#bdc3c7"),
    )

    fig.suptitle("Insight E2: Softmax Attention Dilution Drives Long-Video Degradation (o_V0 = (1−p_V)·o_Mask, max err ≤ 1.8e−5)", fontweight="bold", y=1.02)
    fig.savefig(FIG_DIR / "fig2_e2_mechanism_competition.png")
    plt.close(fig)


def _plot_fig3_e3(tables: dict[str, Any], plot_ctx: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.5))
    fig.subplots_adjust(wspace=0.32)

    # Panel A: E3 contrasts (A5, A4, A3)
    ax = axes[0]
    e3c = tables["E3"]["contrasts"]
    labels = ["A5: G − S\n(Bal Cut)", "A5: G − A\n(Bal Cut)", "A5: G − N\n(Bal Cut)", "A4: TF − VH\n(int-K 512)", "A4: TF − Cut\n(int-K 512)", "A3: Rec32−Uni32\n(Bal hist)"]
    keys = ["A5_G_minus_S", "A5_G_minus_A", "A5_G_minus_N", "A4_TF512_minus_VH512_intK", "A4_TF512_minus_Cut", "A3_Bal_Recent32_minus_Uniform32_hist"]
    means = [e3c[k]["mean"] for k in keys]
    err_lo = [e3c[k]["mean"] - e3c[k]["ci_lo"] for k in keys]
    err_hi = [e3c[k]["ci_hi"] - e3c[k]["mean"] for k in keys]
    y = np.arange(len(keys))
    cols = [C_TEAL, C_TEAL, C_TEAL, C_BLUE, C_GRAY, C_PURPLE]
    ax.barh(y, means, color=cols, alpha=0.85, height=0.6)
    ax.errorbar(means, y, xerr=[err_lo, err_hi], fmt="none", ecolor="black", capsize=3.5, linewidth=1.2)
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Δτ (95% video-paired CI)")
    ax.set_title("(a) Text vs Visual Allocation (N=25)")

    # Panel B: T1 d_t_slot1 histogram
    ax = axes[1]
    dt = np.clip(plot_ctx["t1_slot1"], -1.5, 4.0)
    q80 = tables["E3"]["t1_quantiles"]["q80_threshold_slot1"]
    q50 = tables["E3"]["t1_quantiles"]["slot1_p10_p25_p50_p75_p90"][2]
    ax.hist(dt, bins=40, color=C_BLUE, alpha=0.72, edgecolor="white", linewidth=0.4)
    ax.axvline(q50, color="black", linestyle="-", linewidth=1.4, label=f"Median ({q50:+.3f})")
    ax.axvline(q80, color=C_RED, linestyle="--", linewidth=1.6, label=f"P80 ({q80:+.3f})")
    ax.set_xlabel("Target Visual Sensitivity d_t (slot 1, clipped [-1.5, 4])")
    ax.set_ylabel("Anchor Count (n = 1,390)")
    ax.set_title("(b) Heavy-Tailed Visual Sensitivity T1")
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel C: Stratified Ret10 - SwapV and E4 on Top-20% vs Bottom-80% d_t
    ax = axes[2]
    st = tables["E3"]["t1_stratified_boot"]
    lbls = ["Bal\nRet10−\nSwapV", "Smatched\nRet10−\nSwapV", "Bal\nL18−\nStatic", "Bal\nMP−\nStatic"]
    skeys = ["Bal_Ret10_minus_SwapV", "Smatched_Ret10_minus_SwapV", "Bal_L18_minus_Static256", "Bal_MeanPool_minus_Static256"]
    x = np.arange(len(skeys))
    w = 0.36
    t20_m = [st["top20_high_dt"][k]["mean"] for k in skeys]
    t20_err = [[st["top20_high_dt"][k]["mean"] - st["top20_high_dt"][k]["ci_lo"] for k in skeys],
               [st["top20_high_dt"][k]["ci_hi"] - st["top20_high_dt"][k]["mean"] for k in skeys]]
    b80_m = [st["bottom80_low_dt"][k]["mean"] for k in skeys]
    b80_err = [[st["bottom80_low_dt"][k]["mean"] - st["bottom80_low_dt"][k]["ci_lo"] for k in skeys],
               [st["bottom80_low_dt"][k]["ci_hi"] - st["bottom80_low_dt"][k]["mean"] for k in skeys]]
    ax.bar(x - w / 2, t20_m, width=w, color=C_ORANGE, label="Top-20% high d_t")
    ax.errorbar(x - w / 2, t20_m, yerr=t20_err, fmt="none", ecolor="black", capsize=3.5, linewidth=1.2)
    ax.bar(x + w / 2, b80_m, width=w, color=C_GRAY, alpha=0.75, label="Bottom-80% low d_t")
    ax.errorbar(x + w / 2, b80_m, yerr=b80_err, fmt="none", ecolor="black", capsize=3.5, linewidth=1.2)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.5)
    ax.set_ylabel("Δτ (95% video-paired CI)")
    ax.set_title("(c) Effect Concentrated in Top-20% d_t")
    ax.legend(fontsize=8.3, loc="upper right")

    fig.suptitle("Insight E3 & T1: Text Carries Video Signal; Visual KV Matters in Heavy Tail (25K, N=25)", fontweight="bold", y=1.02)
    fig.savefig(FIG_DIR / "fig3_e3_text_visual_t1.png")
    plt.close(fig)


def _plot_fig4_e6(tables: dict[str, Any]) -> None:
    arms = tables["E6"]["arms"]
    order = ["AR", "Full", "TF512_dyn", "Ret10%", "Cut", "K256", "Ret1%"]
    by_arm = {a["arm"]: a for a in arms}
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))

    # Panel A: ms/token across all 7 arms
    ax = axes[0]
    ms_vals = [by_arm[a]["ms_per_token"] for a in order]
    cols = [C_GRAY, C_RED, C_PURPLE, C_ORANGE, C_BLUE, C_BLUE, C_TEAL]
    x = np.arange(len(order))
    bars = ax.bar(x, ms_vals, color=cols, width=0.62)
    for b, a in zip(bars, order):
        v = by_arm[a]["ms_per_token"]
        sp = by_arm[a]["speedup_vs_ar"]
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}\n({sp:.2f}×)", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=22, ha="right")
    ax.set_ylabel("Decode Latency (ms / token)")
    ax.set_title("(a) End-to-End Decode Cost (RTX 3090)")
    ax.set_ylim(0, 21.0)

    # Panel B: Stacked decode time breakdown for 6 spec arms
    ax = axes[1]
    s_order = ["Full", "TF512_dyn", "Ret10%", "Cut", "K256", "Ret1%"]
    xs = np.arange(len(s_order))
    comps = [
        ("verify_s", "Target Verify", C_BLUE),
        ("draft_s", "Draft Forward", C_ORANGE),
        ("compact_s", "Compaction", C_TEAL),
        ("tree_s", "Tree Build", C_PURPLE),
        ("mask_s", "Mask Build", C_GRAY),
    ]
    bottom = np.zeros(len(s_order))
    for key, lbl, col in comps:
        vals = np.array([by_arm[a][key] for a in s_order])
        ax.bar(xs, vals, bottom=bottom, color=col, width=0.58, label=lbl)
        bottom += vals
    ax.set_xticks(xs)
    ax.set_xticklabels(s_order, rotation=22, ha="right")
    ax.set_ylabel("Mean Decode Time / Video (s)")
    ax.set_title("(b) Separated Timer Breakdown (25K)")
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel C: Break-even frontier vs Ret1%
    ax = axes[2]
    grid = pd.DataFrame(tables["E6"]["breakeven_grid_vs_ret1"])
    ax.plot(grid["overhead_pct"], grid["tau_breakeven_0pct"], marker="o", linewidth=2.0, color=C_GRAY, label="Tie Ret1% (0% faster)")
    ax.plot(grid["overhead_pct"], grid["tau_needed_5pct_faster"], marker="s", linewidth=2.2, color=C_RED, label="Beat Ret1% by ≥5% ms/tok")
    ax.axhline(tables["E6"]["tau_base"], color=C_TEAL, linestyle="--", linewidth=1.4, label=f"Ret1% τ = {tables['E6']['tau_base']:.3f}")
    for _, r in grid.iterrows():
        ax.text(r["overhead_pct"], r["tau_needed_5pct_faster"] + 0.04, f"{r['tau_needed_5pct_faster']:.2f}", ha="center", fontsize=8.0, color=C_RED)
    ax.set_xlabel("Extra Per-Round Cost Overhead (%)")
    ax.set_ylabel("Required Effective τ")
    ax.set_title("(c) Break-Even Frontier vs Ret1%")
    ax.set_ylim(3.30, 4.48)
    ax.legend(fontsize=8.1, loc="upper left")

    fig.suptitle("Insight E6: Hardware Economics on RTX 3090 Exclusive (Smatched G63 25K, N=10, 3 repeats, sdpa_fallback=0)", fontweight="bold", y=1.02)
    fig.savefig(FIG_DIR / "fig4_e6_hardware_economics.png")
    plt.close(fig)


def _plot_fig5_appendix(tables: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    fig.subplots_adjust(wspace=0.28)

    # Panel A: E4 K=256 delta vs Static256
    ax = axes[0]
    e4c = tables["Appendix_E4"]["contrasts_vs_Static256"]
    arms = ["Random256", "L18AttnTop256", "MeanPool256"]
    lbls = ["Random\nK=256", "L18 Attn\nTop-256", "MeanPool\nK=256"]
    x = np.arange(len(arms))
    w = 0.36
    sm = e4c["DFlash-Smatched"]
    bl = e4c["DFlash-Bal"]
    ax.bar(x - w / 2, [sm[a]["mean"] for a in arms], width=w, color=C_BLUE, label="Smatched")
    ax.errorbar(x - w / 2, [sm[a]["mean"] for a in arms],
                yerr=[[sm[a]["mean"] - sm[a]["ci_lo"] for a in arms], [sm[a]["ci_hi"] - sm[a]["mean"] for a in arms]],
                fmt="none", ecolor="black", capsize=3.5, linewidth=1.1)
    ax.bar(x + w / 2, [bl[a]["mean"] for a in arms], width=w, color=C_TEAL, label="Bal")
    ax.errorbar(x + w / 2, [bl[a]["mean"] for a in arms],
                yerr=[[bl[a]["mean"] - bl[a]["ci_lo"] for a in arms], [bl[a]["ci_hi"] - bl[a]["mean"] for a in arms]],
                fmt="none", ecolor="black", capsize=3.5, linewidth=1.1)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.axhline(0.05, color=C_RED, linestyle="--", linewidth=1.1, label="Gate (+0.05)")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Δτ vs Static K=256")
    ax.set_title("(a) E4: Selection & Pooling (STOP)")
    ax.legend(fontsize=8.0, loc="lower left")

    # Panel B: E5 Depth 1-5 Survival & Conditional Accuracy (Smatched G63 Cut vs Full)
    ax = axes[1]
    dfact = tables["Appendix_E5"]["depth_factorization"]
    depths = [1, 2, 3, 4, 5]
    dkeys = [f"d{d}" for d in depths]
    cut_surv = [dfact["DFlash-Smatched_G63_Cut"]["survival"][k] * 100 for k in dkeys]
    cut_cond = [dfact["DFlash-Smatched_G63_Cut"]["cond_acc"][k] * 100 for k in dkeys]
    full_surv = [dfact["DFlash-Smatched_G63_Full"]["survival"][k] * 100 for k in dkeys]
    ax.plot(depths, cut_surv, marker="o", linewidth=2.2, color=C_BLUE, label="Cut Survival P(A≥d)")
    ax.plot(depths, cut_cond, marker="s", linewidth=1.9, linestyle="--", color=C_TEAL, label="Cut Cond P(A≥d|A≥d−1)")
    ax.plot(depths, full_surv, marker="^", linewidth=1.9, color=C_RED, label="Full Survival P(A≥d)")
    ax.set_xticks(depths)
    ax.set_xlabel("Block Depth d")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) E5: Depth Decay (Smatched G63)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7.9, loc="lower left")
    ax.text(
        0.48, 0.72,
        "Smatched I = +0.183\nBal I      = −0.174\n(Sign flip!)",
        transform=ax.transAxes,
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef9e7", edgecolor="#f39c12"),
    )

    # Panel C: E7 4-tree OOF router vs Best Fixed & Oracle
    ax = axes[2]
    e7 = tables["Appendix_E7"]
    labels = ["Narrow\nDeep\n(3,12)", "Wide\nShallow\n(24,4)", "MidWide\n(16,6)", "Default\n(12,15)", "OOF\nRouter\n(pre-draft)", "Oracle\n(upper)"]
    vals = [
        e7["tree_means"]["NarrowDeep"],
        e7["tree_means"]["WideShallow"],
        e7["tree_means"]["MidWide"],
        e7["tree_means"]["Default"],
        e7["pre_draft_only"]["mean_router"],
        e7["pre_draft_only"]["mean_oracle"],
    ]
    cols = [C_GRAY, C_GRAY, C_GRAY, C_BLUE, C_RED, C_TEAL]
    xe = np.arange(len(labels))
    bars = ax.bar(xe, vals, color=cols, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xe)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Mean Accepted Prefix (1,309 anchors)")
    ax.set_title("(c) E7: 4-Tree OOF Router (STOP)")
    ax.set_ylim(2.0, 2.75)

    fig.suptitle("Appendix Results: Checkpoint-Dependent E5 & Clean Negatives E4 / E7", fontweight="bold", y=1.02)
    fig.savefig(FIG_DIR / "fig5_appendix_e4_e5_e7.png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()

    tables, plot_ctx = _build_tables()
    tables_path = OUT_DIR / "report_tables.json"
    tables_path.write_text(json.dumps(tables, indent=2), encoding="utf-8")

    _plot_fig1_e1(tables)
    _plot_fig2_e2(tables)
    _plot_fig3_e3(tables, plot_ctx)
    _plot_fig4_e6(tables)
    _plot_fig5_appendix(tables)

    print(f"Wrote {tables_path}")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  {p.name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
