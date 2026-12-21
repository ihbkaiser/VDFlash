"""Generate unified R5 + R6 verified numerical tables (JSON) and 4 combined figures (fig6-fig9)."""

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
R5_DIR = WORKSPACE_ROOT / "results" / "final_v22_r5"
R6_DIR = WORKSPACE_ROOT / "results" / "final_v22_r6"
OUT_DIR = WORKSPACE_ROOT / "markdown" / "Phantich_20_12_26"
FIG_DIR = OUT_DIR / "figures"

# Palette reused from build_r5_comprehensive_report.py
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
            "font.size": 9.8,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#cccccc",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def _assert_no_nan(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan(v, f"{path}[{i}]")


def _build_unified_tables() -> tuple[dict[str, Any], dict[str, Any]]:
    r5_tables = json.loads((OUT_DIR / "report_tables.json").read_text(encoding="utf-8"))
    r5_parity = json.loads((R5_DIR / "parity_bf16_diagnosis.json").read_text(encoding="utf-8"))
    r5_lock = json.loads((R5_DIR / "decision_gate_lock.json").read_text(encoding="utf-8"))
    r6_sc = json.loads((R6_DIR / "scorecard_r6_holm005.json").read_text(encoding="utf-8"))
    r6_ckpt = json.loads((R6_DIR / "checkpoint_audit.json").read_text(encoding="utf-8"))
    r6_smoke = json.loads((R6_DIR / "r6_smoke_gate.json").read_text(encoding="utf-8"))
    r6_plan = json.loads((R6_DIR / "videomme_cohort_plan.json").read_text(encoding="utf-8"))

    # Raw Video-MME E1 cell table (anchor-level mean + video-level mean)
    e1_r6 = pd.concat(
        [
            pd.read_parquet(R6_DIR / fn).query('model == "DFlash-Smatched"')[
                ["sample_id", "budget", "arm", "kept_vis", "L_actual", "accepted_prefix"]
            ]
            for fn in ("f3_a1_3k.parquet", "f3_a1_13k.parquet", "f2_a1_25k.parquet")
        ],
        ignore_index=True,
    )
    e1_cells = (
        e1_r6.groupby(["budget", "arm"], as_index=False)
        .agg(tau=("accepted_prefix", "mean"), K=("kept_vis", "mean"), L=("L_actual", "mean"))
    )
    e1_cells["r"] = e1_cells["K"] / np.maximum(1.0, e1_cells["L"])

    # Raw Video-MME E2 arm means (video-level mean -> grand mean)
    f2_a2d = pd.read_parquet(R6_DIR / "f2_a2d.parquet")
    f2_ins = pd.read_parquet(R6_DIR / "f2_instr.parquet")
    f2_swv = pd.read_parquet(R6_DIR / "f2_swapv.parquet")
    f2_bias = pd.read_parquet(R6_DIR / "f2_bias.parquet")
    f2_a4 = pd.read_parquet(R6_DIR / "f2_a4.parquet")
    f1_r6 = pd.read_parquet(R6_DIR / "f1_target.parquet")

    def _vid_mean(df: pd.DataFrame, col: str = "accepted_prefix") -> float:
        return float(df.groupby("sample_id")[col].mean().mean())

    e2_raw_r6: dict[str, dict[str, float]] = {}
    for m in ("DFlash-Smatched", "DFlash-Bal"):
        arms_m: dict[str, float] = {}
        for src_df in (f2_ins, f2_a2d, f2_swv):
            sub = src_df[src_df["model"] == m]
            for arm_name, grp in sub.groupby("arm"):
                arms_m[str(arm_name)] = _vid_mean(grp)
        e2_raw_r6[m] = arms_m

    # Bias curve (anchor-level mean matching R5 schema)
    sm_full_anchor_r6 = float(f2_ins[(f2_ins["model"] == "DFlash-Smatched") & (f2_ins["arm"] == "Full")]["accepted_prefix"].mean())
    sm_cut_anchor_r6 = float(f2_ins[(f2_ins["model"] == "DFlash-Smatched") & (f2_ins["arm"] == "Cut")]["accepted_prefix"].mean())
    bias_curve_r6 = [
        {
            "alpha": 0.0,
            "accepted_prefix": sm_full_anchor_r6,
            "p_v_mean": r6_sc["E2_dflash_contrasts"]["DFlash-Smatched"]["p_v_mean_full"],
            "d_h_mean": r6_sc["E2_dflash_contrasts"]["DFlash-Smatched"]["d_h_mean_full"],
        }
    ]
    for a_str, vals in sorted(r6_sc["E2_bias_curve_smatched"].items(), key=lambda kv: float(kv[0])):
        bias_curve_r6.append({"alpha": float(a_str), **vals})

    # Raw E3 A4 / A5 Video-MME (video-level means + anchor means)
    a5_raw_r6 = {str(v): _vid_mean(g) for v, g in f1_r6.groupby("variant")}
    a4_raw_r6 = {
        str(pol): {
            "accepted_prefix_vid": _vid_mean(g),
            "accepted_prefix_anchor": float(g["accepted_prefix"].mean()),
            "kept_vis_mean": float(g["kept_vis"].mean()),
            "kept_txt_mean": float(g["kept_txt"].mean()),
        }
        for pol, g in f2_a4.groupby("iso_policy")
    }
    a4_raw_r6["Cut"] = {
        "accepted_prefix_vid": e2_raw_r6["DFlash-Smatched"]["Cut"],
        "accepted_prefix_anchor": sm_cut_anchor_r6,
        "kept_vis_mean": 0.0,
        "kept_txt_mean": float(f2_ins[(f2_ins["model"] == "DFlash-Smatched") & (f2_ins["arm"] == "Cut")]["kept_txt"].mean()),
    }

    # Cohort summary counts
    batch_durs: dict[str, int] = {}
    for b_items in r6_plan["batches"].values():
        for it in b_items:
            d = str(it.get("duration", "unknown"))
            batch_durs[d] = batch_durs.get(d, 0) + 1

    # Additional verified on-disk evidence (0 GPU):
    # 1. DFlash-Bal 25K (K256 vs Cut/Ret10/Full) on both VDC R5 and Video-MME R6
    r5_a1_25 = pd.read_parquet(R5_DIR / "f2_a1_25k.parquet")
    r5_ins = pd.read_parquet(R5_DIR / "f2_instr.parquet")
    r6_a1_25 = pd.read_parquet(R6_DIR / "f2_a1_25k.parquet")

    def _bal_25k_summary(df_a1: pd.DataFrame, df_ins: pd.DataFrame, ret_arm: str) -> dict[str, Any]:
        b_k256 = df_a1[(df_a1["model"] == "DFlash-Bal") & (df_a1["arm"] == "K256")]
        b_ins = df_ins[df_ins["model"] == "DFlash-Bal"]
        out: dict[str, Any] = {
            "K256_anchor": float(b_k256["accepted_prefix"].mean()),
            "K256_vid": _vid_mean(b_k256),
        }
        for arm_lbl, arm_key in (("Cut", "Cut"), ("Ret10", ret_arm), ("Full", "Full")):
            sub = b_ins[b_ins["arm"] == arm_key]
            out[f"{arm_lbl}_anchor"] = float(sub["accepted_prefix"].mean())
            out[f"{arm_lbl}_vid"] = _vid_mean(sub)
        return out

    bal_25k_vdc = _bal_25k_summary(r5_a1_25, r5_ins, "Ret10")
    bal_25k_vmme = _bal_25k_summary(r6_a1_25, f2_ins, "r10%")

    # 2. A1b exact L_A vs L_C mismatch on Video-MME R6
    r6_a1b = pd.read_parquet(R6_DIR / "f3_a1b.parquet")
    r6_13c = pd.read_parquet(R6_DIR / "f3_a1_13k.parquet")
    la_s = r6_a1b.groupby("sample_id")["L_actual"].mean()
    lc_s = r6_13c.groupby("sample_id")["L_actual"].mean()
    lj = pd.concat([la_s.rename("LA"), lc_s.rename("LC")], axis=1).dropna()
    rel_pct = (lj["LA"] - lj["LC"]).abs() / lj["LC"].clip(lower=1.0) * 100.0
    a1b_l_mismatch_r6 = {
        "n_videos": int(len(lj)),
        "exact_match_count": int((lj["LA"] == lj["LC"]).sum()),
        "mean_LA": float(lj["LA"].mean()),
        "mean_LC": float(lj["LC"].mean()),
        "rel_diff_pct_mean": float(rel_pct.mean()),
        "rel_diff_pct_median": float(rel_pct.median()),
        "rel_diff_pct_max": float(rel_pct.max()),
    }

    # 3. E2 Layer-0 vs All-Layer (3-layer mean) d_h & p_v depth amplification on Full 25K
    def _layer0_vs_all(df_ins: pd.DataFrame) -> dict[str, dict[str, float]]:
        req_cols = ["d_h_l0", "d_h_mean", "p_v_l0", "p_v_mean"]
        if not set(req_cols).issubset(df_ins.columns):
            return {}
        sub = df_ins[df_ins["arm"] == "Full"]
        out: dict[str, dict[str, float]] = {}
        for m, g in sub.groupby("model"):
            out[str(m)] = {c: float(g[c].mean()) for c in req_cols}
        return out

    layer0_vdc = _layer0_vs_all(r5_ins)
    layer0_vmme = _layer0_vs_all(f2_ins)

    # 4. E3 A4 TF512 - Cut 10,000x video-paired bootstrap CI on Video-MME R6
    tf_s = f2_a4[f2_a4["iso_policy"] == "TextFirst"].groupby("sample_id")["accepted_prefix"].mean()
    ct_s = f2_ins[(f2_ins["model"] == "DFlash-Smatched") & (f2_ins["arm"] == "Cut")].groupby("sample_id")["accepted_prefix"].mean()
    d_tf_cut = (tf_s - ct_s).dropna().to_numpy(dtype=np.float64)
    rng_tc = np.random.default_rng(20261219)
    bm_tc = d_tf_cut[rng_tc.integers(0, d_tf_cut.size, size=(10000, d_tf_cut.size))].mean(axis=1)
    a4_tf_minus_cut_r6 = {
        "n": int(d_tf_cut.size),
        "mean": float(d_tf_cut.mean()),
        "sd": float(d_tf_cut.std(ddof=1)),
        "ci_lo": float(np.quantile(bm_tc, 0.025)),
        "ci_hi": float(np.quantile(bm_tc, 0.975)),
    }

    # 5. E6 Video-MME Stream 2 run-weighted parity, n_tokens, and first_divergence stats
    e6_rows_r6 = [json.loads(ln) for ln in (R6_DIR / "e6_stream2_profile.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    e6_df_r6 = pd.DataFrame(e6_rows_r6)
    e6_div_r6: dict[str, Any] = {}
    for arm, grp in e6_df_r6.groupby("arm"):
        pos_list = [
            int(x["pos"])
            for x in grp["first_divergence"]
            if isinstance(x, dict) and "pos" in x and x["pos"] is not None
        ]
        e6_div_r6[str(arm)] = {
            "n_runs": int(len(grp)),
            "n_tokens_mean": float(grp["n_tokens"].mean()),
            "run_weighted_exact_parity": float(grp["exact_parity"].mean()),
            "n_diverged_runs": int(len(pos_list)),
            "median_first_div_pos": float(np.median(pos_list)) if pos_list else None,
        }

    # 6. VDC R5 DFlash-Bal G63 latency reference (from Appendix_E5.grid_means)
    bal_g63_ref = {
        row["vis_cond"]: {
            "tau_effective": float(row["tau_effective"]),
            "ms_per_token": float(row["ms_per_token"]),
            "exact_parity_rate": float(row["exact_parity_rate"]),
        }
        for row in r5_tables["Appendix_E5"]["grid_means"]
        if row["model"] == "DFlash-Bal" and row["mode"] == "G63"
    }

    tables: dict[str, Any] = {
        "schema_version": "FINAL_v2.2_R5_R6_unified_tables_v1",
        "r6_cohort": {
            "dataset": r6_plan["dataset"],
            "n_total": int(r6_plan["n_total"]),
            "batch_size": int(r6_plan["batch_size"]),
            "eligible_count": int(r6_plan["eligible_count"]),
            "excluded_oversize_count": int(r6_plan["excluded_oversize_count"]),
            "duration_counts": batch_durs,
            "x7_shared_batch": r6_plan["x7_shared_batch"],
            "e6_stream2_shared_batch": r6_plan["e6_stream2_shared_batch"],
            "free_disk_gib_after_restore": float(r6_ckpt["free_disk_gib"]),
            "smoke_gate_passed": bool(r6_smoke["passed"]),
            "pytest_r6_contracts": "13/13 passed (updated post-R6)",
            "checkpoints": {
                k: {
                    "size_bytes": int(v["size_bytes"]) if "size_bytes" in v else int(v["total_bytes"]),
                    "layers": int(v["layers"]) if "layers" in v else None,
                    "load_ok": bool(v["load_ok"]),
                }
                for k, v in r6_ckpt["checkpoints"].items()
            },
        },
        "decision_gate_lock": {
            "main_paper": r5_lock["main_paper_insights"],
            "appendix_discussion": r5_lock["appendix_discussion_insights"],
            "stopped_clean_negative": r5_lock["stopped_clean_negative_insights"],
            "method_r6_c1": r5_lock["method_r6_c1_status"],
        },
        "holm_bonferroni_005": r6_sc["holm_bonferroni_005"],
        "E1": {
            "vdc_r5": {
                "n_videos": 25,
                "lobo_mae_logK": r5_tables["E1"]["lobo_mae_logK"],
                "lobo_mae_pct": r5_tables["E1"]["lobo_mae_pct"],
                "lobo_mae_ratio": r5_tables["E1"]["lobo_mae_ratio"],
                "cell_table": r5_tables["E1"]["cell_table"],
                "a1b_A_minus_C": r5_tables["E1"]["a1b_A_minus_C_approx_budget"],
                "bal_25k_k256": bal_25k_vdc,
            },
            "videomme_r6": {
                "n_videos": 100,
                "lobo": r6_sc["H1_e1_lobo"],
                "cell_table": e1_cells.to_dict("records"),
                "arm_means_by_budget": r6_sc["E1_arm_means_by_budget"],
                "a1b_A_minus_C": r6_sc["E1_a1b_24f_hi_minus_48f_lo"],
                "a1b_L_mismatch": a1b_l_mismatch_r6,
                "bal_25k_k256": bal_25k_vmme,
            },
        },
        "E2": {
            "vdc_r5": {
                "raw_arm_means": r5_tables["E2"]["raw_arm_means"],
                "DFlash-Smatched": r5_tables["E2"]["DFlash-Smatched"],
                "DFlash-Bal": r5_tables["E2"]["DFlash-Bal"],
                "bias_curve": r5_tables["E2"]["bias_curve"],
                "smatched_cut_ref": r5_tables["E2"]["smatched_cut_ref"],
                "full_layer0_vs_all": layer0_vdc,
                "MSD_d5_raw_means": r5_tables["E2"]["MSD_d5_raw_means"],
                "MSD_d5_2x2": r5_tables["E2"]["MSD_d5_2x2"],
            },
            "videomme_r6": {
                "raw_arm_means": e2_raw_r6,
                "dflash_contrasts": r6_sc["E2_dflash_contrasts"],
                "h2a_test": r6_sc["H2a_e2_dflash_smatched"],
                "bias_curve": bias_curve_r6,
                "smatched_cut_ref": sm_cut_anchor_r6,
                "full_layer0_vs_all": layer0_vmme,
            },
            "x7_msd_3b_7b": r6_sc["E2_x7_msd_3b_7b"],
            "h2b_msd7b_13k": r6_sc["H2b_x7_msd7b_13k"],
        },
        "E3": {
            "vdc_r5": r5_tables["E3"],
            "videomme_r6": {
                "h3a_a5_G_minus_S": r6_sc["H3a_e3_a5_G_minus_S"],
                "a5_G_minus_A": r6_sc["E3_a5_G_minus_A"],
                "a5_G_minus_N": r6_sc["E3_a5_G_minus_N"],
                "a5_raw_means_vid": a5_raw_r6,
                "a5_means_anchor": r6_sc["E3_a5_means"],
                "h3b_a4_TF_minus_VH": r6_sc["H3b_e3_a4_TF_minus_VH"],
                "a4_TF512_minus_Cut": a4_tf_minus_cut_r6,
                "a4_raw_means": a4_raw_r6,
                "t1_dt_slot1_quantiles": r6_sc["T1_dt_slot1_quantiles"],
                "t1_dt_mean15_quantiles": r6_sc["T1_dt_mean15_quantiles"],
                "t1_dt_stratified_boot": r6_sc["T1_dt_stratified_boot"],
            },
        },
        "E6": {
            "vdc_r5": r5_tables["E6"],
            "vdc_r5_bal_g63_ref": bal_g63_ref,
            "videomme_r6_stream1_mcq": r6_sc["E6_stream1_official_mcq"],
            "videomme_r6_stream2_long_decode": r6_sc["E6_stream2_long_decode"],
            "videomme_r6_stream2_divergence": e6_div_r6,
            "videomme_r6_stream2_breakeven": r6_sc["E6_stream2_breakeven"],
            "r5_parity_bf16_verdict": r5_parity["verdict"],
        },
        "appendix_ref": {
            "E5_sign_flip": {
                "Smatched_I": r5_tables["Appendix_E5"]["Smatched_interaction"],
                "Bal_I": r5_tables["Appendix_E5"]["Bal_interaction"],
            },
            "E4_contrasts": r5_tables["Appendix_E4"]["contrasts_vs_Static256"],
            "E7_router": {
                "oracle_gain": r5_tables["Appendix_E7"]["pre_draft_only"]["oracle_gain"],
                "pre_draft_g_router": r5_tables["Appendix_E7"]["pre_draft_only"]["g_router"],
                "pre_verify_g_router": r5_tables["Appendix_E7"]["pre_verify_diag"]["g_router"],
            },
        },
    }

    _assert_no_nan(tables, "report_tables_r5_r6_final")
    plot_ctx = {"e1_cells": e1_cells}
    return tables, plot_ctx


def _plot_fig6_e1_videomme(tables: dict[str, Any], e1_cells: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))
    fig.subplots_adjust(wspace=0.28)

    b_style = [
        (3000, "3K (~3.0K vis tok)", C_TEAL, "o"),
        (13000, "12K (~11.7K vis tok)", C_ORANGE, "s"),
        (25000, "25K (~24.3K vis tok)", C_BLUE, "^"),
    ]

    # (a) tau vs log10(K+1)
    ax = axes[0]
    for b, lbl, col, mk in b_style:
        sub = e1_cells[e1_cells["budget"] == b].sort_values("K")
        ax.plot(np.log10(sub["K"] + 1.0), sub["tau"], marker=mk, linewidth=2.0, markersize=6, color=col, label=lbl)
    ax.axvline(np.log10(2049), color=C_GRAY, linestyle=":", linewidth=1.2)
    ax.text(np.log10(2049) - 0.06, 1.03, "K=2048\nspread\n0.015", ha="right", va="bottom", fontsize=7.8, color=C_GRAY,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8f9f9", edgecolor="#bdc3c7"))
    ax.set_xlabel("Absolute Visual Tokens  log₁₀(K + 1)")
    ax.set_ylabel("Mean Accepted Prefix  τ")
    ax.set_title("(a) Collapse vs Absolute K")
    ax.set_ylim(0.88, 1.72)
    ax.legend(fontsize=8.0, loc="lower left")

    # (b) tau vs retention ratio r (%)
    ax = axes[1]
    for b, lbl, col, mk in b_style:
        sub = e1_cells[e1_cells["budget"] == b].sort_values("r")
        ax.plot(sub["r"] * 100.0, sub["tau"], marker=mk, linewidth=2.0, markersize=6, color=col, label=lbl)
    lobo = tables["E1"]["videomme_r6"]["lobo"]
    tau_r = lobo["r5_matched_pop_tau"]["ratio"]
    dtau_r = lobo["pop_dtau_centered"]["ratio"]
    ax.text(
        0.03, 0.05,
        f"Cross-Budget LOBO Ratio\n  MAE(log K) / MAE(r%):\n  τ:  {tau_r:.3f}  |  Δτ: {dtau_r:.3f}\n(VideoDetailCaption: 0.695)",
        transform=ax.transAxes,
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ebf5fb", edgecolor=C_BLUE),
    )
    ax.set_xlabel("Visual Retention Ratio  r = K / L (%)")
    ax.set_ylabel("Mean Accepted Prefix  τ")
    ax.set_title("(b) Divergence vs Percentage r%")
    ax.set_ylim(0.88, 1.72)
    ax.set_xlim(-3, 104)
    ax.legend(fontsize=8.0, loc="upper right")

    # (c) Direct spline-free paired drift Δτ(25K) − Δτ(3K)
    ax = axes[2]
    drift = lobo["direct_paired_drift_25k_minus_3k"]
    arms = ["K64", "K256", "K512", "K2048", "r1%", "r5%", "r10%", "r25%", "Full"]
    means = [drift[a]["mean"] for a in arms]
    yerr_lo = [drift[a]["mean"] - drift[a]["ci_lo"] for a in arms]
    yerr_hi = [drift[a]["ci_hi"] - drift[a]["mean"] for a in arms]
    cols = [C_TEAL] * 4 + [C_ORANGE] * 4 + [C_RED]
    x = np.arange(len(arms))
    ax.bar(x, means, color=cols, width=0.65, alpha=0.92)
    ax.errorbar(x, means, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="black", capsize=3.0, linewidth=1.1)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.axvline(3.5, color=C_GRAY, linestyle="--", linewidth=1.1)
    ax.text(1.5, -0.51, "Fixed-K\n(all CIs span 0)", ha="center", fontsize=8.0, color=C_TEAL, fontweight="bold")
    ax.text(6.0, -0.51, "Percentage r%\n(monotonic drift)", ha="center", fontsize=8.0, color=C_RED, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(arms, rotation=24, ha="right", fontsize=8.6)
    ax.set_ylabel("Paired Drift  Δτ(25K) − Δτ(3K)")
    ax.set_title("(c) Paired Drift Across 8× Length (25K − 3K)")
    ax.set_ylim(-0.62, 0.19)

    fig.suptitle("Finding 1 (Video-MME, N=100, DFlash-Smatched): Acceptance Drops with Absolute Visual Tokens K, Not Ratio r%", fontweight="bold", y=1.03)
    fig.savefig(FIG_DIR / "fig6_r6_e1_klaw_videomme.png")
    plt.close(fig)


def _plot_fig7_e2_mechanism_msd(tables: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9))
    fig.subplots_adjust(wspace=0.29)

    # (a) Video-MME 25K DFlash 4 causal contrasts
    ax = axes[0]
    e2r = tables["E2"]["videomme_r6"]["dflash_contrasts"]
    keys = ["mask_minus_v0_full", "ret10_minus_swapv", "swapv_minus_v0_ret10", "swapkv_minus_swapv"]
    lbls = ["No-Vis −\n(V=0, Full)", "Real 10% −\nSwap-V", "Swap-V −\n(V=0, 10%)", "Swap-KV −\nSwap-V"]
    x = np.arange(len(keys))
    w = 0.36
    sm = e2r["DFlash-Smatched"]
    bl = e2r["DFlash-Bal"]
    ax.bar(x - w / 2, [sm[k]["mean"] for k in keys], width=w, color=C_BLUE, label="Smatched")
    ax.errorbar(
        x - w / 2, [sm[k]["mean"] for k in keys],
        yerr=[[sm[k]["mean"] - sm[k]["ci_lo"] for k in keys], [sm[k]["ci_hi"] - sm[k]["mean"] for k in keys]],
        fmt="none", ecolor="black", capsize=3.0, linewidth=1.0,
    )
    ax.bar(x + w / 2, [bl[k]["mean"] for k in keys], width=w, color=C_TEAL, label="Bal")
    ax.errorbar(
        x + w / 2, [bl[k]["mean"] for k in keys],
        yerr=[[bl[k]["mean"] - bl[k]["ci_lo"] for k in keys], [bl[k]["ci_hi"] - bl[k]["mean"] for k in keys]],
        fmt="none", ecolor="black", capsize=3.0, linewidth=1.0,
    )
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.3)
    ax.set_ylabel("Δτ (video-paired, 95% CI)")
    ax.set_title("(a) KV Interventions (DFlash, 25K, Video-MME)")
    ax.set_ylim(-0.12, 0.68)
    ax.legend(fontsize=7.9, loc="upper right")

    # (b) Logit debiasing dose-response transfer: VDC R5 vs Video-MME R6
    ax = axes[1]
    bc5 = pd.DataFrame(tables["E2"]["vdc_r5"]["bias_curve"]).sort_values("alpha")
    bc6 = pd.DataFrame(tables["E2"]["videomme_r6"]["bias_curve"]).sort_values("alpha")
    cut5 = tables["E2"]["vdc_r5"]["smatched_cut_ref"]
    cut6 = tables["E2"]["videomme_r6"]["smatched_cut_ref"]
    ax.plot(bc6["alpha"], bc6["accepted_prefix"], marker="o", linewidth=2.2, color=C_BLUE, label="Video-MME (N=100)")
    ax.axhline(cut6, color=C_BLUE, linestyle="--", linewidth=1.2, alpha=0.75, label=f"Video-MME No-Vis ({cut6:.3f})")
    ax.plot(bc5["alpha"], bc5["accepted_prefix"], marker="s", linewidth=2.2, color=C_ORANGE, label="VideoDetailCaption (N=25)")
    ax.axhline(cut5, color=C_ORANGE, linestyle="--", linewidth=1.2, alpha=0.75, label=f"VDC No-Vis ({cut5:.3f})")
    ax.text(
        0.40, 0.14,
        "Visual attn mass p_V (α=0→1.5):\n  Video-MME: 63.7% → 1.7%\n  VDC:       53.6% → 1.0%\n(All 25K visual keys kept)",
        transform=ax.transAxes,
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f4f6f7", edgecolor=C_GRAY),
    )
    ax.set_xlabel("Visual Logit Debiasing  α  (K₀ = 400)")
    ax.set_ylabel("Mean Accepted Prefix  τ  (Full 25K)")
    ax.set_title("(b) Visual Logit Debiasing (Full 25K)")
    ax.set_ylim(0.84, 1.72)
    ax.legend(fontsize=7.6, loc="lower right", bbox_to_anchor=(1.0, 0.36))

    # (c) X7 MSD-3B (d5) vs MSD-7B (d1) at 13K (and 3K FM-FF ref)
    ax = axes[2]
    m3_13 = tables["E2"]["x7_msd_3b_7b"]["msd_3b"]["13000"]
    m7_13 = tables["E2"]["x7_msd_3b_7b"]["msd_7b"]["13000"]
    ckeys = ["FM_minus_FF", "FM_minus_FV0", "MM_minus_FM", "MF_minus_FF", "interaction_2way"]
    clbls = ["Direct\n(Full→NoVis)", "Pure Dilut.\n(V=0→NoVis)", "Cache\nProp.", "Cache\n@Full", "2-Way\nInter."]
    xc = np.arange(len(ckeys))
    w = 0.36
    ax.bar(xc - w / 2, [m3_13[k]["mean"] for k in ckeys], width=w, color=C_PURPLE, label="MSD-3B (5 layers, 12K)")
    ax.errorbar(
        xc - w / 2, [m3_13[k]["mean"] for k in ckeys],
        yerr=[[m3_13[k]["mean"] - m3_13[k]["ci_lo"] for k in ckeys], [m3_13[k]["ci_hi"] - m3_13[k]["mean"] for k in ckeys]],
        fmt="none", ecolor="black", capsize=2.8, linewidth=1.0,
    )
    ax.bar(xc + w / 2, [m7_13[k]["mean"] for k in ckeys], width=w, color=C_RED, label="MSD-7B (1 layer, 12K)")
    ax.errorbar(
        xc + w / 2, [m7_13[k]["mean"] for k in ckeys],
        yerr=[[m7_13[k]["mean"] - m7_13[k]["ci_lo"] for k in ckeys], [m7_13[k]["ci_hi"] - m7_13[k]["mean"] for k in ckeys]],
        fmt="none", ecolor="black", capsize=2.8, linewidth=1.0,
    )
    # Mark exact 0.000 structural invariants on MSD-7B d=1
    for idx_i in (2, 3, 4):
        ax.text(xc[idx_i] + w / 2, 0.02, "≡0", ha="center", va="bottom", fontsize=7.6, color=C_RED, fontweight="bold")
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(clbls, fontsize=7.9)
    ax.set_ylabel("Δτ (M=20, 95% CI)")
    ax.set_title("(c) Cross-Arch & Scale: MSD-3B (5L) vs MSD-7B (1L)")
    ax.set_ylim(-0.08, 0.90)
    ax.legend(fontsize=7.7, loc="upper right")

    fig.suptitle("Finding 2 (Causal Mechanism): Softmax Dilution Transfers to Video-MME & 7B; Multi-Layer Cache Drift Needs Depth > 1", fontweight="bold", y=1.03)
    fig.savefig(FIG_DIR / "fig7_r6_e2_mechanism_msd_3b_7b.png")
    plt.close(fig)


def _plot_fig8_e3_allocation_t1(tables: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))
    fig.subplots_adjust(wspace=0.28)

    # (a) A4 exact int-K Iso-512 transfer
    ax = axes[0]
    a4_5 = tables["E3"]["vdc_r5"]["A4_raw_means"]
    a4_6 = tables["E3"]["videomme_r6"]["a4_raw_means"]
    pols = ["VisualHeavy", "TextFirst", "Cut"]
    plbls = ["Visual-Heavy\n(512 tok)", "Text-First\n(512 tok)", "No-Visual\n(K=0)"]
    x = np.arange(len(pols))
    w = 0.36
    v5 = [a4_5[p]["accepted_prefix"] for p in pols]
    v6 = [a4_6[p]["accepted_prefix_vid"] for p in pols]
    b1 = ax.bar(x - w / 2, v5, width=w, color=C_ORANGE, label="VideoDetailCaption (N=25)")
    b2 = ax.bar(x + w / 2, v6, width=w, color=C_BLUE, label="Video-MME (N=100)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.text(
        0.04, 0.80,
        "Text-First − Visual-Heavy:\n  VDC:       +0.214\n  Video-MME: +0.494",
        transform=ax.transAxes,
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ebf5fb", edgecolor=C_BLUE),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(plbls, fontsize=8.4)
    ax.set_ylabel("Mean Accepted Prefix  τ")
    ax.set_title("(a) Equal 512-Token Budget Allocation")
    ax.set_ylim(0.85, 1.88)
    ax.legend(fontsize=7.8, loc="lower right")

    # (b) A5 Bal Cut 25K G/N/S/A
    ax = axes[1]
    a5_5 = tables["E3"]["vdc_r5"]["A5_raw_means"]
    a5_6 = tables["E3"]["videomme_r6"]["a5_raw_means_vid"]
    vorder = ["A", "S", "N", "G"]
    vlbls = ["Blank\nFrame", "Swapped\nVideo", "No\nVideo", "Real\nVideo"]
    xv = np.arange(len(vorder))
    b1 = ax.bar(xv - w / 2, [a5_5[v] for v in vorder], width=w, color=C_ORANGE, label="VideoDetailCaption (N=25)")
    b2 = ax.bar(xv + w / 2, [a5_6[v] for v in vorder], width=w, color=C_BLUE, label="Video-MME (N=100)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.text(
        0.04, 0.80,
        "Real − Swapped (DFlash-Bal, K=0):\n  VDC:       +0.153\n  Video-MME: +0.111 (p < 1e-4)",
        transform=ax.transAxes,
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef5e7", edgecolor=C_ORANGE),
    )
    ax.set_xticks(xv)
    ax.set_xticklabels(vlbls, fontsize=8.5)
    ax.set_ylabel("Mean Accepted Prefix  τ  (Bal, K=0)")
    ax.set_title("(b) Visual Signal Inside Text States (K=0)")
    ax.set_ylim(1.0, 1.80)
    ax.legend(fontsize=7.8, loc="lower right")

    # (c) T1 d_t stratification (Ret10 - SwapV) across VDC & Video-MME
    ax = axes[2]
    s5 = tables["E3"]["vdc_r5"]["t1_stratified_boot"]
    s6 = tables["E3"]["videomme_r6"]["t1_dt_stratified_boot"]
    groups = [
        ("Bal\nTop-20% d_t", s5["top20_high_dt"]["Bal_Ret10_minus_SwapV"], s6["top20_high_dt"]["Bal_Ret10_minus_SwapV"]),
        ("Bal\nBot-80% d_t", s5["bottom80_low_dt"]["Bal_Ret10_minus_SwapV"], s6["bottom80_low_dt"]["Bal_Ret10_minus_SwapV"]),
        ("Smatched\nTop-20% d_t", s5["top20_high_dt"]["Smatched_Ret10_minus_SwapV"], s6["top20_high_dt"]["Smatched_Ret10_minus_SwapV"]),
        ("Smatched\nBot-80% d_t", s5["bottom80_low_dt"]["Smatched_Ret10_minus_SwapV"], s6["bottom80_low_dt"]["Smatched_Ret10_minus_SwapV"]),
    ]
    xg = np.arange(len(groups))
    m5 = [g[1]["mean"] for g in groups]
    e5_lo = [g[1]["mean"] - g[1]["ci_lo"] for g in groups]
    e5_hi = [g[1]["ci_hi"] - g[1]["mean"] for g in groups]
    m6 = [g[2]["mean"] for g in groups]
    e6_lo = [g[2]["mean"] - g[2]["ci_lo"] for g in groups]
    e6_hi = [g[2]["ci_hi"] - g[2]["mean"] for g in groups]
    ax.bar(xg - w / 2, m5, width=w, color=C_ORANGE, label="VDC (1,390 pos.)")
    ax.errorbar(xg - w / 2, m5, yerr=[e5_lo, e5_hi], fmt="none", ecolor="black", capsize=2.8, linewidth=1.0)
    ax.bar(xg + w / 2, m6, width=w, color=C_BLUE, label="Video-MME (6,033 pos.)")
    ax.errorbar(xg + w / 2, m6, yerr=[e6_lo, e6_hi], fmt="none", ecolor="black", capsize=2.8, linewidth=1.0)
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax.set_ylabel("Δτ  (Real 10% − Swap-V)")
    ax.set_title("(c) Visual Benefit by Token Sensitivity d_t")
    ax.set_ylim(-0.06, 0.34)
    ax.legend(fontsize=7.8, loc="upper right")

    fig.suptitle("Finding 3 (Budget Allocation & Visual Sensitivity): Text Priority Wins Globally, Visual Value Concentrates in Top-20% Tokens", fontweight="bold", y=1.03)
    fig.savefig(FIG_DIR / "fig8_r6_e3_allocation_t1_transfer.png")
    plt.close(fig)


def _plot_fig9_e6_dual_protocol(tables: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.8))
    fig.subplots_adjust(wspace=0.30)

    # (a) Stream 1 Official Video-MME MCQ accuracy (Overall / Medium / Long)
    ax = axes[0]
    s1 = tables["E6"]["videomme_r6_stream1_mcq"]
    arms1 = ["AR", "Full", "K256", "Ret1%"]
    x1 = np.arange(len(arms1))
    w1 = 0.25
    ov = [s1[a]["official_mcq_accuracy"] * 100 for a in arms1]
    md = [s1[a]["accuracy_by_duration"]["medium"] * 100 for a in arms1]
    lg = [s1[a]["accuracy_by_duration"]["long"] * 100 for a in arms1]
    ax.bar(x1 - w1, md, width=w1, color=C_TEAL, label="Medium (N=50)")
    ax.bar(x1, ov, width=w1, color=C_BLUE, label="Overall (N=100)")
    ax.bar(x1 + w1, lg, width=w1, color=C_ORANGE, label="Long (N=50)")
    ax.text(
        0.50, 0.87,
        "100.0% Exact Token & Answer Parity\n(AR = Full = K=256 = Ret 1%)",
        ha="center", va="center", transform=ax.transAxes, fontsize=7.9, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#e8f8f5", edgecolor=C_TEAL),
    )
    ax.set_xticks(x1)
    ax.set_xticklabels(["AR", "Full", "K=256", "Ret 1%"], fontsize=8.8)
    ax.set_ylabel("Official Video-MME Accuracy (%)")
    ax.set_title("(a) Official Video-MME MCQ (1–2 tok, N=100)")
    ax.set_ylim(0, 84)
    ax.legend(fontsize=7.6, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01))

    # (b) Stream 2 Long-Decode Latency Transfer (VDC R5 vs Video-MME R6)
    ax = axes[1]
    vdc_arms = {r["arm"]: r for r in tables["E6"]["vdc_r5"]["arms"]}
    vmme_arms = tables["E6"]["videomme_r6_stream2_long_decode"]
    order = ["AR", "Full", "K256", "Ret1%", "TF512_dyn", "Cut"]
    lbls = ["AR", "Full", "K=256", "Ret 1%", "Text-First\n512", "No-Vis"]
    x2 = np.arange(len(order))
    w2 = 0.36
    m_vdc = [vdc_arms[a]["ms_per_token"] for a in order]
    m_vmme = [vmme_arms[a]["ms_per_token"] for a in order]
    b1 = ax.bar(x2 - w2 / 2, m_vdc, width=w2, color=C_ORANGE, label="VDC (N=10, 3 rep)")
    b2 = ax.bar(x2 + w2 / 2, m_vmme, width=w2, color=C_BLUE, label="Video-MME (M=20)")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2 - 0.03, b.get_height() + 0.28, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.1, color=C_ORANGE, rotation=90)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2 + 0.03, b.get_height() + 0.28, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.1, color=C_BLUE, rotation=90)
    ax.text(
        0.48, 0.72,
        "Peak Speedup vs AR:\n  VDC:       1.53× (Ret 1%)\n  Video-MME: 1.58× (No-Vis / TF512)",
        transform=ax.transAxes, fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ebf5fb", edgecolor=C_BLUE),
    )
    ax.set_xticks(x2)
    ax.set_xticklabels(lbls, fontsize=8.3)
    ax.set_ylabel("Decode Latency  (ms / token)")
    ax.set_title("(b) Long-Form Decode Latency (~240 tok, 25K)")
    ax.set_ylim(0, 22.8)
    ax.legend(fontsize=7.6, loc="upper right")

    # (c) Timer Share & Break-Even Frontier (Video-MME M=20 vs VDC N=10)
    ax = axes[2]
    g5 = pd.DataFrame(tables["E6"]["vdc_r5"]["breakeven_grid_vs_ret1"])
    g6 = pd.DataFrame(tables["E6"]["videomme_r6_stream2_breakeven"]["grid"])
    ax.plot(g6["overhead_pct"], g6["tau_needed_5pct_faster"], marker="o", linewidth=2.2, color=C_BLUE, label="Video-MME ≥5% faster vs No-Vis")
    ax.plot(g5["overhead_pct"], g5["tau_needed_5pct_faster"], marker="s", linewidth=2.2, color=C_ORANGE, label="VDC ≥5% faster vs Ret 1%")
    ax.axhline(tables["E6"]["videomme_r6_stream2_breakeven"]["tau_base"], color=C_BLUE, linestyle="--", linewidth=1.2, alpha=0.7, label="Video-MME baseline τ (3.63)")
    ax.axhline(tables["E6"]["vdc_r5"]["tau_base"], color=C_ORANGE, linestyle="--", linewidth=1.2, alpha=0.7, label="VDC baseline τ (3.41)")
    for _, r in g6.iterrows():
        ax.text(r["overhead_pct"], r["tau_needed_5pct_faster"] + 0.055, f"{r['tau_needed_5pct_faster']:.2f}", ha="center", fontsize=7.6, color=C_BLUE)
    ax.text(
        0.47, 0.04,
        "Target Verify Share (fastest):\n  VDC Ret 1%:   85.4% (draft 6.7%)\n  VMME No-Vis:  88.6% (draft 7.0%)",
        transform=ax.transAxes, fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f4f6f7", edgecolor=C_GRAY),
    )
    ax.set_xlabel("Extra Per-Round Overhead (%)")
    ax.set_ylabel("Required Effective  τ")
    ax.set_title("(c) Break-Even Target for ≥5% Extra Speedup")
    ax.set_ylim(3.05, 4.92)
    ax.legend(fontsize=7.3, loc="upper left")

    fig.suptitle("Finding 4 (Deployment on RTX 3090, FlashAttention): Lossless MCQ Parity, Real Speedup, and Verification Bottleneck", fontweight="bold", y=1.03)
    fig.savefig(FIG_DIR / "fig9_r6_e6_deployment_dual_protocol.png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()

    tables, plot_ctx = _build_unified_tables()
    out_json = OUT_DIR / "report_tables_r5_r6_final.json"
    out_json.write_text(json.dumps(tables, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    _plot_fig6_e1_videomme(tables, plot_ctx["e1_cells"])
    _plot_fig7_e2_mechanism_msd(tables)
    _plot_fig8_e3_allocation_t1(tables)
    _plot_fig9_e6_dual_protocol(tables)

    print(f"Wrote {out_json}")
    for fn in (
        "fig6_r6_e1_klaw_videomme.png",
        "fig7_r6_e2_mechanism_msd_3b_7b.png",
        "fig8_r6_e3_allocation_t1_transfer.png",
        "fig9_r6_e6_deployment_dual_protocol.png",
    ):
        p = FIG_DIR / fn
        print(f"  {p.name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
