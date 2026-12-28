"""Analyze Option 1 Text vs Visual effective collapse threshold results and generate report/figures."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.analyze.Validate_Sparrow_hypothesises.text_collapse.common import (
    ALL_MODEL_KEYS,
    ALL_TRACKS,
    DEFAULT_RESULTS_DIR,
    FREE_GEN_BINS,
    FREE_TRACKS,
    MM_TRACKS,
    MODEL_REGISTRY,
    REP_CLEAN_THRESHOLD,
    estimate_effective_threshold,
    free_bins_for_track,
    holm_bonferroni,
    paired_bootstrap_ci,
)


def _load_all_raw(run_dir: Path, mode: str = "core") -> pd.DataFrame:
    raw_dir = run_dir / "raw"
    if not raw_dir.is_dir():
        return pd.DataFrame()
    parts = [pd.read_parquet(p) for p in sorted(raw_dir.glob(f"*_{mode}.parquet"))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _load_visual_refs() -> dict[str, dict[str, Any]]:
    """Load visual collapse reference points from prior finalized artifacts."""
    refs: dict[str, dict[str, Any]] = {}
    ld_path = WORKSPACE_ROOT / "results/logit_debias_cross_arch_20261223/summary.json"
    if ld_path.is_file():
        data = json.loads(ld_path.read_text(encoding="utf-8"))
        for k, entry in (data.get("models") or {}).items():
            refs[str(k)] = {"logit_debias": entry}
    msd_csv = WORKSPACE_ROOT / "markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/msd_sweep_sdpa.csv"
    if msd_csv.is_file():
        df = pd.read_csv(msd_csv)
        for mk, grp in df.groupby("checkpoint"):
            refs.setdefault(str(mk), {})["msd_sweep"] = grp[grp["arm"] == "Full"][
                ["budget", "tau_proposal", "tau_effective"]
            ].to_dict("records")
    return refs


def _summarize_fixed_track(
    df: pd.DataFrame,
    track: str,
    model_key: str,
    boot_reps: int,
) -> dict[str, Any]:
    sub = df[(df["track"] == track) & (df["model_key"] == model_key)].copy()
    if sub.empty:
        return {"present": False}

    # Check target_sha256 pairing across arms for identical (sample_id, length)
    sha_mismatch = 0
    for (_sid, _L), g in sub.groupby(["sample_id", "length"]):
        if g["target_sha256"].nunique() > 1:
            sha_mismatch += 1

    # Baseline tau at L=400 (or smallest L present)
    lengths = sorted(int(x) for x in sub["length"].unique())
    base_L = 400 if 400 in lengths else lengths[0]
    full_base = sub[(sub["arm"] == "Full") & (sub["length"] == base_L)]
    tau_base = float(full_base["accepted_prefix"].mean()) if not full_base.empty else float("nan")

    rows: list[dict[str, Any]] = []
    for L in lengths:
        gL = sub[sub["length"] == L]
        g_full = gL[gL["arm"] == "Full"]
        if g_full.empty:
            continue
        tau_full = float(g_full["accepted_prefix"].mean())
        rho = float(tau_full / tau_base) if (math.isfinite(tau_base) and tau_base > 0) else float("nan")

        # Paired sample-level Δ_dil = CutOld-KeepPos - Full
        sf = g_full.groupby("sample_id")["accepted_prefix"].mean()
        g_kp = gL[gL["arm"] == "CutOld-KeepPos"]
        g_rp = gL[gL["arm"] == "CutOld-ResetPos"]
        dil_ci = {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_two_sided": 1.0, "n": int(len(sf))}
        rope_ci = {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_two_sided": 1.0, "n": 0}
        if not g_kp.empty:
            sk = g_kp.groupby("sample_id")["accepted_prefix"].mean()
            common = sorted(set(sf.index) & set(sk.index))
            dil_ci = paired_bootstrap_ci(
                [sk[s] for s in common], [sf[s] for s in common], reps=boot_reps
            )
            if not g_rp.empty:
                sr = g_rp.groupby("sample_id")["accepted_prefix"].mean()
                common_r = sorted(set(sk.index) & set(sr.index))
                rope_ci = paired_bootstrap_ci(
                    [sr[s] for s in common_r], [sk[s] for s in common_r], reps=boot_reps
                )

        # Cross-modality CutVis-KeepText effect: Full - CutVis-KeepText
        g_cv = gL[gL["arm"] == "CutVis-KeepText"]
        cv_ci = None
        if not g_cv.empty:
            scv = g_cv.groupby("sample_id")["accepted_prefix"].mean()
            common_cv = sorted(set(sf.index) & set(scv.index))
            cv_ci = paired_bootstrap_ci(
                [sf[s] for s in common_cv], [scv[s] for s in common_cv], reps=boot_reps
            )

        rows.append(
            {
                "length": int(L),
                "n_samples": int(g_full["sample_id"].nunique()),
                "n_anchors": int(len(g_full)),
                "tau_full": round(tau_full, 4),
                "tau_eff_full": round(tau_full + 1.0, 4),
                "rho": round(rho, 4) if math.isfinite(rho) else None,
                "tau_keeppos": round(float(g_kp["accepted_prefix"].mean()), 4) if not g_kp.empty else None,
                "tau_resetpos": round(float(g_rp["accepted_prefix"].mean()), 4) if not g_rp.empty else None,
                "d_dil_mean": round(dil_ci["mean"], 4) if math.isfinite(dil_ci["mean"]) else None,
                "d_dil_ci_lo": round(dil_ci["ci_lo"], 4) if math.isfinite(dil_ci["ci_lo"]) else None,
                "d_dil_ci_hi": round(dil_ci["ci_hi"], 4) if math.isfinite(dil_ci["ci_hi"]) else None,
                "d_dil_p": round(dil_ci["p_two_sided"], 6),
                "d_rope_mean": round(rope_ci["mean"], 4) if math.isfinite(rope_ci["mean"]) else None,
                "d_rope_ci_lo": round(rope_ci["ci_lo"], 4) if math.isfinite(rope_ci["ci_lo"]) else None,
                "d_rope_ci_hi": round(rope_ci["ci_hi"], 4) if math.isfinite(rope_ci["ci_hi"]) else None,
                "d_rope_p": round(rope_ci["p_two_sided"], 6),
                "full_minus_cutvis": (
                    {k: round(v, 4) for k, v in cv_ci.items() if k != "n"} if cv_ci else None
                ),
                "p_old_l0": round(float(g_full["p_old_l0"].mean()), 4) if g_full["p_old_l0"].notna().any() else None,
                "p_old_mean": round(float(g_full["p_old_mean"].mean()), 4) if g_full["p_old_mean"].notna().any() else None,
                "d_h_old_mean": round(float(g_full["d_h_old_mean"].mean()), 4) if g_full["d_h_old_mean"].notna().any() else None,
                "h_old_mean": round(float(g_full["h_old_mean"].mean()), 4) if g_full["h_old_mean"].notna().any() else None,
                "k_eff_old_mean": round(float(g_full["k_eff_old_mean"].mean()), 1) if g_full["k_eff_old_mean"].notna().any() else None,
                "p_sink_mean": round(float(g_full["p_sink_mean"].mean()), 4) if g_full["p_sink_mean"].notna().any() else None,
                "p_vis400_mean": round(float(g_full["p_vis400_mean"].mean()), 4) if g_full["p_vis400_mean"].notna().any() else None,
                "max_abs_err": float(g_full["max_abs_err"].max()) if g_full["max_abs_err"].notna().any() else None,
                "target_entropy": round(float(g_full["target_entropy"].mean()), 4) if g_full["target_entropy"].notna().any() else None,
                "rep_8": round(float(g_full["rep_8"].mean()), 4) if g_full["rep_8"].notna().any() else None,
            }
        )

    thresh = estimate_effective_threshold(
        [r["length"] for r in rows],
        [r["rho"] if r["rho"] is not None else float("nan") for r in rows],
        [r["d_dil_mean"] if r["d_dil_mean"] is not None else float("nan") for r in rows],
        [r["d_dil_ci_lo"] if r["d_dil_ci_lo"] is not None else float("nan") for r in rows],
    )
    max_row = rows[-1] if rows else {}
    return {
        "present": True,
        "base_length": base_L,
        "tau_base": round(tau_base, 4) if math.isfinite(tau_base) else None,
        "sha_mismatch": int(sha_mismatch),
        "lengths": rows,
        "thresholds": thresh,
        "max_length": max_row.get("length"),
        "max_d_dil": max_row.get("d_dil_mean"),
        "max_d_dil_ci_lo": max_row.get("d_dil_ci_lo"),
        "max_d_dil_p": max_row.get("d_dil_p", 1.0),
        "max_d_rope": max_row.get("d_rope_mean"),
        "max_d_rope_ci_lo": max_row.get("d_rope_ci_lo"),
        "max_rho": max_row.get("rho"),
    }


def _summarize_free_track(
    df: pd.DataFrame,
    track: str,
    model_key: str,
    boot_reps: int,
    *,
    clean_only: bool,
) -> dict[str, Any]:
    sub = df[(df["track"] == track) & (df["model_key"] == model_key)].copy()
    if clean_only and not sub.empty:
        sub = sub[sub["rep_8"] <= REP_CLEAN_THRESHOLD]
    if sub.empty:
        return {"present": False, "clean_only": clean_only}

    bins = [f"{lo}-{hi}" for lo, hi in free_bins_for_track(track)]
    rows: list[dict[str, Any]] = []
    for b in bins:
        gb = sub[sub["gen_bin"] == b]
        gf = gb[gb["arm"] == "Full"]
        if gf.empty:
            continue
        gk = gb[gb["arm"] == "CutOld-KeepPos"]
        gr = gb[gb["arm"] == "CutOld-ResetPos"]
        sf = gf.groupby("sample_id")["accepted_prefix"].mean()
        dil_ci = {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
        rope_ci = {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
        if not gk.empty:
            sk = gk.groupby("sample_id")["accepted_prefix"].mean()
            cm = sorted(set(sf.index) & set(sk.index))
            if cm:
                dil_ci = paired_bootstrap_ci([sk[s] for s in cm], [sf[s] for s in cm], reps=boot_reps)
            if not gr.empty:
                sr = gr.groupby("sample_id")["accepted_prefix"].mean()
                cmr = sorted(set(sk.index) & set(sr.index))
                if cmr:
                    rope_ci = paired_bootstrap_ci([sr[s] for s in cmr], [sk[s] for s in cmr], reps=boot_reps)
        rows.append(
            {
                "gen_bin": b,
                "n_samples": int(gf["sample_id"].nunique()),
                "n_anchors": int(len(gf)),
                "tau_full": round(float(gf["accepted_prefix"].mean()), 4),
                "tau_keeppos": round(float(gk["accepted_prefix"].mean()), 4) if not gk.empty else None,
                "tau_resetpos": round(float(gr["accepted_prefix"].mean()), 4) if not gr.empty else None,
                "d_dil_mean": round(dil_ci["mean"], 4) if math.isfinite(dil_ci["mean"]) else None,
                "d_dil_ci_lo": round(dil_ci["ci_lo"], 4) if math.isfinite(dil_ci["ci_lo"]) else None,
                "d_dil_ci_hi": round(dil_ci["ci_hi"], 4) if math.isfinite(dil_ci["ci_hi"]) else None,
                "d_rope_mean": round(rope_ci["mean"], 4) if math.isfinite(rope_ci["mean"]) else None,
                "p_old_mean": round(float(gf["p_old_mean"].mean()), 4) if gf["p_old_mean"].notna().any() else None,
                "rep_8": round(float(gf["rep_8"].mean()), 4),
            }
        )
    return {"present": True, "clean_only": clean_only, "bins": rows}


def _classify_pair(entry: dict[str, Any]) -> str:
    if not entry.get("present"):
        return "MISSING"
    d_dil = entry.get("max_d_dil")
    d_dil_lo = entry.get("max_d_dil_ci_lo")
    d_rope = entry.get("max_d_rope")
    d_rope_lo = entry.get("max_d_rope_ci_lo")
    rho = entry.get("max_rho")
    dil_pos = (d_dil is not None and d_dil >= 0.10 and (d_dil_lo is None or d_dil_lo > 0.0))
    rope_pos = (d_rope is not None and d_rope >= 0.10 and (d_rope_lo is None or d_rope_lo > 0.0))
    if dil_pos and not rope_pos:
        return "K2_SOFTMAX_DILUTION"
    if rope_pos and not dil_pos:
        return "K3_ROPE_OOD"
    if dil_pos and rope_pos:
        return "K2_K3_BOTH"
    if (d_dil is None or d_dil < 0.05 or (d_dil_lo is not None and d_dil_lo <= 0.0)) and (rho is None or rho > 0.85):
        return "K1_VISUAL_SPECIFIC"
    return "K4_MILD_OR_MIXED"


def _compute_cprobe_triggers(summary_fixed: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    triggers: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    # Always include mandatory reference controls
    for mk, tr in (("dflash_smatched", "1_pure"), ("msd_d5", "1_pure")):
        triggers.append({"model_key": mk, "track": tr, "reason": "mandatory_reference", "run_kv_ratio_probe": False})
        seen.add((mk, tr))

    for tr in ("1_pure", "1_mm", "2b_pure", "2b_mm"):
        for mk in ALL_MODEL_KEYS:
            entry = summary_fixed.get(tr, {}).get(mk, {})
            if not entry.get("present"):
                continue
            fire = False
            run_kv = False
            reasons: list[str] = []
            for r in entry.get("lengths", []):
                if int(r["length"]) < 13000:
                    continue
                dd = r.get("d_dil_mean")
                dl = r.get("d_dil_ci_lo")
                rh = r.get("rho")
                if dd is not None and dd >= 0.05 and (dl is None or dl > 0.0):
                    fire = True
                    reasons.append(f"d_dil@{r['length']}={dd:.3f}")
                if dd is not None and dd >= 0.10:
                    run_kv = True
                if rh is not None and rh <= 0.90:
                    fire = True
                    reasons.append(f"rho@{r['length']}={rh:.3f}")
            if fire:
                if (mk, tr) in seen:
                    for t in triggers:
                        if (t["model_key"], t["track"]) == (mk, tr):
                            t["run_kv_ratio_probe"] = bool(t["run_kv_ratio_probe"] or run_kv)
                            t["reason"] += ";" + ",".join(reasons)
                else:
                    triggers.append(
                        {"model_key": mk, "track": tr, "reason": ",".join(reasons), "run_kv_ratio_probe": run_kv}
                    )
                    seen.add((mk, tr))
    return triggers


def _plot_figE_multiturn(
    fig_dir: Path,
    summary_fixed: dict[str, dict[str, Any]],
    summary_free_clean: dict[str, dict[str, Any]],
    ref_fixed: dict[str, dict[str, Any]] | None = None,
    ref_free_clean: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Fig E: Coherent multi-turn self-generation (2a_mt_pure) up to 12K tokens across 6 models."""
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=True)
    bin_mid = {
        "0-200": 100, "200-400": 300, "400-800": 600, "800-1500": 1150,
        "1500-3000": 2250, "3000-4096": 3550, "3000-6000": 4500,
        "6000-9000": 7500, "9000-12288": 10644,
    }
    for ax, mk in zip(axes.flat, ALL_MODEL_KEYS):
        ax.axvspan(3000, 29000, color="#FEE2E2", alpha=0.28, zorder=0)
        ent_mt = summary_free_clean.get("2a_mt_pure", {}).get(mk, {})
        y_vals: list[float] = []
        if ent_mt.get("present") and ent_mt.get("bins"):
            bins = ent_mt["bins"]
            xs = [bin_mid.get(b["gen_bin"], 1000) for b in bins]
            ys_f = [b["tau_full"] for b in bins]
            y_vals.extend(ys_f)
            ax.plot(
                xs, ys_f, marker="o", markersize=5.2, lw=2.2, color="#1E3A8A",
                label="2A-MT tự sinh (giữ đoạn cũ)", zorder=5,
            )
            for b, xv, yv in zip(bins, xs, ys_f):
                lo_val = int(str(b["gen_bin"]).split("-")[0])
                if lo_val >= 3000:
                    ax.annotate(
                        f"n={b['n_samples']}", xy=(xv, yv), xytext=(0, -12),
                        textcoords="offset points", ha="center", fontsize=6.8, color="#1E3A8A",
                    )
            xs_k = [bin_mid.get(b["gen_bin"], 1000) for b in bins if b["tau_keeppos"] is not None]
            ys_k = [b["tau_keeppos"] for b in bins if b["tau_keeppos"] is not None]
            if xs_k:
                y_vals.extend(ys_k)
                ax.plot(
                    xs_k, ys_k, marker="*", markersize=7.0, lw=1.7, linestyle=":", color="#15803D",
                    label="2A-MT cắt cũ (KeepPos)", zorder=5,
                )
            xs_r = [bin_mid.get(b["gen_bin"], 1000) for b in bins if b["tau_resetpos"] is not None]
            ys_r = [b["tau_resetpos"] for b in bins if b["tau_resetpos"] is not None]
            if xs_r:
                y_vals.extend(ys_r)
                ax.plot(
                    xs_r, ys_r, marker="s", markersize=4.4, lw=1.6, linestyle="--", color="#0284C7",
                    label="2A-MT cắt cũ (ResetPos)", zorder=4,
                )

        # Overlay 2b_pure and 2a_pure references if available
        ent_2b = summary_fixed.get("2b_pure", {}).get(mk, {})
        if not ent_2b.get("present") and ref_fixed:
            ent_2b = ref_fixed.get("2b_pure", {}).get(mk, {})
        if ent_2b.get("present") and ent_2b.get("lengths"):
            ys_2b = [r["tau_full"] for r in ent_2b["lengths"]]
            y_vals.extend(ys_2b)
            ax.plot(
                [r["length"] for r in ent_2b["lengths"]], ys_2b,
                marker="^", markersize=4.4, lw=1.6, color="#009E73", alpha=0.72,
                label="2B replay (ref, tới 25K)", zorder=3,
            )

        ent_2a = summary_free_clean.get("2a_pure", {}).get(mk, {})
        if not ent_2a.get("present") and ref_free_clean:
            ent_2a = ref_free_clean.get("2a_pure", {}).get(mk, {})
        if ent_2a.get("present") and ent_2a.get("bins"):
            ys_2a = [b["tau_full"] for b in ent_2a["bins"]]
            y_vals.extend(ys_2a)
            ax.plot(
                [bin_mid.get(b["gen_bin"], 1000) for b in ent_2a["bins"]], ys_2a,
                marker="D", markersize=4.0, lw=1.4, linestyle="-.", color="#9333EA", alpha=0.75,
                label="2A single-turn (ref, ≤4K)", zorder=3,
            )

        spec = MODEL_REGISTRY[mk]
        ax.set_title(f"{spec['label']} ({spec['layers']} lớp, Target {spec['target_scale']})")
        ax.set_xscale("log")
        ax.set_xlim(90, 29000)
        ax.set_ylim(0.0, (max(y_vals) * 1.22) if y_vals else 4.0)
        ax.set_xticks([200, 400, 1500, 3000, 6000, 12000, 25000])
        ax.set_xticklabels(["200", "400", "1.5K", "3K", "6K", "12K", "25K"])
        ax.grid(True, alpha=0.3)

    handles, labels = [], []
    for ax in axes.flat:
        h, l = ax.get_legend_handles_labels()
        if len(h) > len(handles):
            handles, labels = h, l
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=9.0)
    fig.supxlabel("Generated Token Position / Length (tokens, log scale)", fontsize=10.5, y=0.01)
    fig.supylabel("τ — accepted_prefix_tokens", fontsize=10.5, x=0.008)
    fig.suptitle(
        "Fig E: Coherent Multi-Turn Self-Generation (2a_mt_pure, up to 12K tokens)",
        fontsize=12.9, fontweight="bold", y=1.055,
    )
    fig.tight_layout(rect=(0.018, 0.025, 1.0, 0.93))
    pE = fig_dir / "figE_2a_multiturn_collapse.png"
    fig.savefig(pE, dpi=200)
    plt.close(fig)
    return str(pE)


def _plot_figures(
    run_dir: Path,
    summary_fixed: dict[str, dict[str, Any]],
    summary_free_clean: dict[str, dict[str, Any]],
    vis_refs: dict[str, dict[str, Any]],
    cprobe_df: pd.DataFrame,
    ref_fixed: dict[str, dict[str, Any]] | None = None,
    ref_free_clean: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Fig A: rho(L) across 6 models (Text tracks vs Visual reference)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True, sharey=True)
    colors = {"1_pure": "#1f77b4", "1_mm": "#17becf", "2b_pure": "#2ca02c", "2b_mm": "#ff7f0e"}
    labels = {"1_pure": "1-Pure (Prefill)", "1_mm": "1-MM (V400+Prefill)", "2b_pure": "2B-Pure (Asst)", "2b_mm": "2B-MM (V400+Asst)"}
    for ax, mk in zip(axes.flat, ALL_MODEL_KEYS):
        for tr in ("1_pure", "1_mm", "2b_pure", "2b_mm"):
            ent = summary_fixed.get(tr, {}).get(mk, {})
            if not ent.get("present"):
                continue
            ls = [r["length"] for r in ent["lengths"] if r["rho"] is not None]
            rs = [r["rho"] for r in ent["lengths"] if r["rho"] is not None]
            if ls:
                ax.plot(ls, rs, marker="o", linewidth=1.8, color=colors[tr], label=labels[tr])
        # Overlay visual MSD sweep retention if available
        msd_ref = vis_refs.get(mk, {}).get("msd_sweep")
        if msd_ref:
            rdf = pd.DataFrame(msd_ref).sort_values("budget")
            b400 = rdf[rdf["budget"] == 400]["tau_proposal"]
            if not b400.empty and float(b400.iloc[0]) > 0:
                ax.plot(
                    rdf["budget"], rdf["tau_proposal"] / float(b400.iloc[0]),
                    linestyle="--", marker="s", color="#d62728", linewidth=2.0, label="Visual (ref)",
                )
        ax.axhline(0.85, color="gray", linestyle=":", linewidth=1.0)
        ax.set_xscale("log")
        ax.set_title(MODEL_REGISTRY[mk]["label"])
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.15, 1.35)
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.supxlabel("Context Length L (tokens, log scale)")
    fig.supylabel("Retention Ratio ρ(L) = τ(L) / τ(400)")
    fig.suptitle("Fig A: Effective Threshold — Long Text vs Long Visual Across 6 Models", fontsize=13)
    fig.tight_layout()
    pA = fig_dir / "figA_rho_text_vs_visual.png"
    fig.savefig(pA, dpi=200)
    plt.close(fig)
    saved.append(str(pA))

    # Fig B: Delta_dil vs Delta_rope at max_L
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, tr in zip(axes, ("1_pure", "2b_pure")):
        x = np.arange(len(ALL_MODEL_KEYS))
        dd_vals, dd_err_lo, dd_err_hi = [], [], []
        dr_vals, dr_err_lo, dr_err_hi = [], [], []
        for mk in ALL_MODEL_KEYS:
            ent = summary_fixed.get(tr, {}).get(mk, {})
            if ent.get("present") and ent["lengths"]:
                last = ent["lengths"][-1]
                d = last["d_dil_mean"] or 0.0
                dd_vals.append(d)
                dd_err_lo.append(max(0.0, d - (last["d_dil_ci_lo"] if last["d_dil_ci_lo"] is not None else d)))
                dd_err_hi.append(max(0.0, (last["d_dil_ci_hi"] if last["d_dil_ci_hi"] is not None else d) - d))
                r = last["d_rope_mean"] or 0.0
                dr_vals.append(r)
                dr_err_lo.append(max(0.0, r - (last["d_rope_ci_lo"] if last["d_rope_ci_lo"] is not None else r)))
                dr_err_hi.append(max(0.0, (last["d_rope_ci_hi"] if last["d_rope_ci_hi"] is not None else r) - r))
            else:
                dd_vals.append(0.0); dd_err_lo.append(0.0); dd_err_hi.append(0.0)
                dr_vals.append(0.0); dr_err_lo.append(0.0); dr_err_hi.append(0.0)
        w = 0.36
        ax.bar(x - w / 2, dd_vals, w, yerr=[dd_err_lo, dd_err_hi], label="Δ_dil (KeepPos − Full)", color="#d62728", capsize=3)
        ax.bar(x + w / 2, dr_vals, w, yerr=[dr_err_lo, dr_err_hi], label="Δ_rope (ResetPos − KeepPos)", color="#1f77b4", capsize=3)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.axhline(0.10, color="gray", linestyle=":", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_REGISTRY[k]["label"] for k in ALL_MODEL_KEYS], rotation=20, fontsize=9)
        ax.set_title(f"Track: {tr} (at max L)")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.supylabel("Δτ (accepted_prefix_tokens)")
    fig.suptitle("Fig B: Decomposition into Softmax Dilution (Δ_dil) vs 1D RoPE OOD (Δ_rope)", fontsize=13)
    fig.tight_layout()
    pB = fig_dir / "figB_dil_vs_rope_decomposition.png"
    fig.savefig(pB, dpi=200)
    plt.close(fig)
    saved.append(str(pB))

    # Fig C: Attention mechanics (p_old, K_eff_old, p_vis400)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for mk in ALL_MODEL_KEYS:
        ent = summary_fixed.get("1_pure", {}).get(mk, {})
        if ent.get("present"):
            ls = [r["length"] for r in ent["lengths"] if r["p_old_mean"] is not None]
            po = [r["p_old_mean"] for r in ent["lengths"] if r["p_old_mean"] is not None]
            ke = [r["k_eff_old_mean"] for r in ent["lengths"] if r["k_eff_old_mean"] is not None]
            lk = [r["length"] for r in ent["lengths"] if r["k_eff_old_mean"] is not None]
            if ls:
                axes[0].plot(ls, po, marker="o", label=MODEL_REGISTRY[mk]["label"])
            if lk:
                axes[1].plot(lk, ke, marker="o", label=MODEL_REGISTRY[mk]["label"])
        ent_mm = summary_fixed.get("1_mm", {}).get(mk, {})
        if ent_mm.get("present"):
            lm = [r["length"] for r in ent_mm["lengths"] if r["p_vis400_mean"] is not None]
            pv = [r["p_vis400_mean"] for r in ent_mm["lengths"] if r["p_vis400_mean"] is not None]
            if lm:
                axes[2].plot(lm, pv, marker="s", label=MODEL_REGISTRY[mk]["label"])
    titles = ("p_old mass (1-Pure)", "K_eff_old = exp(H_old) (1-Pure)", "p_vis400 mass as L_text grows (1-MM)")
    for ax, ttl in zip(axes, titles):
        ax.set_xscale("log")
        ax.set_title(ttl)
        ax.grid(True, alpha=0.3)
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.suptitle("Fig C: Attention Telemetry Across Context Length L", fontsize=13)
    fig.tight_layout()
    pC = fig_dir / "figC_attention_mechanics.png"
    fig.savefig(pC, dpi=200)
    plt.close(fig)
    saved.append(str(pC))

    # Fig D: Free-running 2A (clean) vs Replay 2B + C-Probe bias curve if present
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    bin_mid = {"0-200": 100, "200-400": 300, "400-800": 600, "800-1500": 1150, "1500-3000": 2250, "3000-4096": 3550}
    for mk in ("dflash_bal", "dflash_smatched", "msd_d1", "msd_d5"):
        ent_2a = summary_free_clean.get("2a_pure", {}).get(mk, {})
        if ent_2a.get("present"):
            xs = [bin_mid[b["gen_bin"]] for b in ent_2a["bins"]]
            ys = [b["tau_full"] for b in ent_2a["bins"]]
            axes[0].plot(xs, ys, marker="o", linestyle="-", label=f"{MODEL_REGISTRY[mk]['label']} (2A)")
        ent_2b = summary_fixed.get("2b_pure", {}).get(mk, {})
        if ent_2b.get("present"):
            xs2 = [r["length"] for r in ent_2b["lengths"]]
            ys2 = [r["tau_full"] for r in ent_2b["lengths"]]
            axes[0].plot(xs2, ys2, marker="^", linestyle="--", alpha=0.7, label=f"{MODEL_REGISTRY[mk]['label']} (2B)")
    axes[0].set_xscale("log")
    axes[0].set_title("2A Free-Running (clean rep8<=0.15) vs 2B Replay")
    axes[0].set_xlabel("Generated Token Position / Length")
    axes[0].set_ylabel("τ_proposal")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)

    if not cprobe_df.empty:
        bq = cprobe_df[cprobe_df["scope"].isin(("query_only", "cache_and_query", "cprobe_ref"))]
        for (mk, tr, sc), g in bq.groupby(["model_key", "track", "scope"]):
            if sc == "cprobe_ref":
                continue
            pts = g.groupby("alpha")["accepted_prefix"].mean().sort_index()
            if not pts.empty:
                axes[1].plot(pts.index, pts.values, marker="o", label=f"{MODEL_REGISTRY[mk]['label']} {tr} ({sc})")
        axes[1].set_title("C-Probe: Text Logit Debiasing Δb = -α log(K_old/400)")
        axes[1].set_xlabel("α")
        axes[1].set_ylabel("τ_proposal")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=7)
    else:
        axes[1].text(0.5, 0.5, "No C-Probe data", ha="center", va="center")
        axes[1].set_title("C-Probe (not yet run)")
    fig.suptitle("Fig D: Long-Generation Alignment (2A vs 2B) & Causal Probe", fontsize=13)
    fig.tight_layout()
    pD = fig_dir / "figD_2a_vs_2b_and_cprobe.png"
    fig.savefig(pD, dpi=200)
    plt.close(fig)
    saved.append(str(pD))

    if any(v.get("present") for v in summary_free_clean.get("2a_mt_pure", {}).values()):
        saved.append(
            _plot_figE_multiturn(
                fig_dir,
                summary_fixed,
                summary_free_clean,
                ref_fixed=ref_fixed,
                ref_free_clean=ref_free_clean,
            )
        )
    return saved


def _render_markdown(
    summary: dict[str, Any],
    out_path: Path,
    *,
    is_final_report: bool,
) -> None:
    lines: list[str] = []
    title = (
        "# Báo cáo Thực nghiệm: Text Dài vs Visual Dài — Ngưỡng Sụp đổ Hiệu dụng (Option 1)"
        if is_final_report
        else "# Summary: Text Collapse Threshold Campaign (Option 1)"
    )
    lines.append(title)
    lines.append("")
    lines.append(f"- **Stage:** `{summary['stage']}`")
    lines.append(f"- **Bootstrap reps:** `{summary['bootstrap_reps']}` (paired by sample, Holm-Bonferroni α=0.05 across 6 models)")
    lines.append(f"- **Total core rows:** `{summary['n_core_rows']}` | **Total C-Probe rows:** `{summary['n_cprobe_rows']}`")
    lines.append("")

    for tr in ("1_pure", "1_mm", "2b_pure", "2b_mm"):
        tdict = summary["fixed_tracks"].get(tr, {})
        if not any(v.get("present") for v in tdict.values()):
            continue
        lines.append(f"## Track `{tr}`")
        lines.append("")
        lines.append(
            "| Model | Base τ(400) | Max L | τ(max L) | ρ(max L) | Δ_dil [95% CI] | Δ_rope [95% CI] | p_holm (Δ_dil) | K_eff_thresh | p_old(max) | K_eff_old(max) | p_vis400(max) | Verdict |"
        )
        lines.append("|---|---:|---:|---:|---:|---|---|---:|---|---:|---:|---:|---|")
        for mk in ALL_MODEL_KEYS:
            ent = tdict.get(mk, {})
            if not ent.get("present"):
                continue
            last = ent["lengths"][-1]
            dil_s = f"{last['d_dil_mean']:+.4f} [{last['d_dil_ci_lo']:+.4f}, {last['d_dil_ci_hi']:+.4f}]" if last["d_dil_mean"] is not None else "—"
            rop_s = f"{last['d_rope_mean']:+.4f} [{last['d_rope_ci_lo']:+.4f}, {last['d_rope_ci_hi']:+.4f}]" if last["d_rope_mean"] is not None else "—"
            kt = ent["thresholds"]["k_eff_thresh_any"]
            kt_s = f"{kt:.0f}" if kt is not None else f"> {last['length']}"
            lines.append(
                f"| `{MODEL_REGISTRY[mk]['label']}` | {ent['tau_base']} | {last['length']} | {last['tau_full']} "
                f"| {last['rho']} | {dil_s} | {rop_s} | {ent.get('p_holm_dil', '—')} | `{kt_s}` "
                f"| {last['p_old_mean']} | {last['k_eff_old_mean']} | {last['p_vis400_mean']} | `{ent['verdict']}` |"
            )
        lines.append("")

    for tr in ("2a_pure", "2a_mt_pure", "2a_mm"):
        tdict = summary["free_tracks_clean"].get(tr, {})
        if not any(v.get("present") for v in tdict.values()):
            continue
        lines.append(f"## Track `{tr}` (Clean windows: `rep_8 ≤ {REP_CLEAN_THRESHOLD}`)")
        lines.append("")
        lines.append("| Model | Bin | n_samples | n_anchors | τ(Full) | τ(KeepPos) | τ(ResetPos) | Δ_dil [95% CI] | p_old | rep_8 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for mk in ALL_MODEL_KEYS:
            ent = tdict.get(mk, {})
            if not ent.get("present"):
                continue
            for b in ent["bins"]:
                ds = f"{b['d_dil_mean']:+.4f} [{b['d_dil_ci_lo']:+.4f}, {b['d_dil_ci_hi']:+.4f}]" if b["d_dil_mean"] is not None else "—"
                lines.append(
                    f"| `{MODEL_REGISTRY[mk]['label']}` | `{b['gen_bin']}` | {b['n_samples']} | {b['n_anchors']} "
                    f"| {b['tau_full']} | {b['tau_keeppos']} | {b['tau_resetpos']} | {ds} | {b['p_old_mean']} | {b['rep_8']} |"
                )
        lines.append("")

    if summary.get("cprobe_summary"):
        lines.append("## C-Probe (Causal Verification)")
        lines.append("")
        lines.append("| Model | Track | Length | Scope | Arm | τ_proposal | p_old | D_h_old |")
        lines.append("|---|---|---:|---|---|---:|---:|---:|")
        for r in summary["cprobe_summary"]:
            lines.append(
                f"| `{MODEL_REGISTRY[r['model_key']]['label']}` | `{r['track']}` | {r['length']} "
                f"| `{r['scope']}` | `{r['arm']}` | {r['tau']:.4f} | {r['p_old']} | {r['d_h_old']} |"
            )
        lines.append("")

    if summary.get("figures"):
        lines.append("## Figures")
        lines.append("")
        for fp in summary["figures"]:
            lines.append(f"- `{fp}`")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--stage", choices=("rung0", "rung1", "final"), required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--reference-summary", type=Path, default=None)
    parser.add_argument("--no-legacy-report", action="store_true")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.resolve()
    core_df = _load_all_raw(run_dir, "core")
    cprobe_df = _load_all_raw(run_dir, "cprobe")
    if core_df.empty:
        raise RuntimeError(f"No core parquet files found in {run_dir / 'raw'}")

    fixed_tracks: dict[str, dict[str, Any]] = {}
    for tr in ("1_pure", "1_mm", "2b_pure", "2b_mm"):
        tmap: dict[str, Any] = {}
        pvals: list[float] = []
        pkeys: list[str] = []
        for mk in ALL_MODEL_KEYS:
            ent = _summarize_fixed_track(core_df, tr, mk, args.bootstrap_reps)
            ent["verdict"] = _classify_pair(ent)
            tmap[mk] = ent
            if ent.get("present"):
                pvals.append(float(ent.get("max_d_dil_p", 1.0)))
                pkeys.append(mk)
        if pvals:
            adj = holm_bonferroni(pvals)
            for mk, pa in zip(pkeys, adj):
                tmap[mk]["p_holm_dil"] = round(float(pa), 6)
        fixed_tracks[tr] = tmap

    free_clean: dict[str, dict[str, Any]] = {}
    free_all: dict[str, dict[str, Any]] = {}
    for tr in ("2a_pure", "2a_mt_pure", "2a_mm"):
        free_clean[tr] = {
            mk: _summarize_free_track(core_df, tr, mk, args.bootstrap_reps, clean_only=True)
            for mk in ALL_MODEL_KEYS
        }
        free_all[tr] = {
            mk: _summarize_free_track(core_df, tr, mk, args.bootstrap_reps, clean_only=False)
            for mk in ALL_MODEL_KEYS
        }

    # Check BF16 identity guardrail
    errs = core_df["max_abs_err"].dropna() if "max_abs_err" in core_df.columns else pd.Series([], dtype=float)
    max_bf16_err = float(errs.max()) if not errs.empty else None
    sha_mismatches = sum(
        int(v.get("sha_mismatch", 0))
        for tmap in fixed_tracks.values()
        for v in tmap.values()
    )

    cprobe_summary: list[dict[str, Any]] = []
    if not cprobe_df.empty:
        for (mk, tr, L, sc, arm), g in cprobe_df.groupby(["model_key", "track", "length", "scope", "arm"]):
            cprobe_summary.append(
                {
                    "model_key": str(mk),
                    "track": str(tr),
                    "length": int(L),
                    "scope": str(sc),
                    "arm": str(arm),
                    "tau": float(g["accepted_prefix"].mean()),
                    "p_old": round(float(g["p_old_mean"].mean()), 4) if g["p_old_mean"].notna().any() else None,
                    "d_h_old": round(float(g["d_h_old_mean"].mean()), 4) if g["d_h_old_mean"].notna().any() else None,
                }
            )

    ref_fixed: dict[str, dict[str, Any]] | None = None
    ref_free_clean: dict[str, dict[str, Any]] | None = None
    if args.reference_summary is not None and args.reference_summary.is_file():
        ref_payload = json.loads(args.reference_summary.read_text(encoding="utf-8"))
        ref_fixed = ref_payload.get("fixed_tracks")
        ref_free_clean = ref_payload.get("free_tracks_clean")

    vis_refs = _load_visual_refs()
    figures = (
        _plot_figures(
            run_dir,
            fixed_tracks,
            free_clean,
            vis_refs,
            cprobe_df,
            ref_fixed=ref_fixed,
            ref_free_clean=ref_free_clean,
        )
        if args.stage in ("rung1", "final")
        else []
    )
    triggers = _compute_cprobe_triggers(fixed_tracks)

    summary = {
        "stage": args.stage,
        "bootstrap_reps": int(args.bootstrap_reps),
        "n_core_rows": int(len(core_df)),
        "n_cprobe_rows": int(len(cprobe_df)),
        "max_bf16_err": max_bf16_err,
        "sha_mismatches": sha_mismatches,
        "fixed_tracks": fixed_tracks,
        "free_tracks_clean": free_clean,
        "free_tracks_all": free_all,
        "cprobe_triggers": triggers,
        "cprobe_summary": cprobe_summary,
        "figures": figures,
    }

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "cprobe_triggers.json").write_text(json.dumps(triggers, indent=2), encoding="utf-8")
    if args.stage == "rung1":
        gate = {
            "status": "ok" if (sha_mismatches == 0 and (max_bf16_err is None or max_bf16_err < 1e-3)) else "warn",
            "max_bf16_err": max_bf16_err,
            "sha_mismatches": sha_mismatches,
            "n_triggers": len(triggers),
        }
        (run_dir / "rung1_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")

    _render_markdown(summary, run_dir / "summary.md", is_final_report=False)
    has_fixed_1pure = any(v.get("present") for v in fixed_tracks.get("1_pure", {}).values())
    if args.stage == "final" and has_fixed_1pure and not args.no_legacy_report:
        report_path = WORKSPACE_ROOT / "markdown/24_12_26/Bao_cao_Text_vs_Visual_Collapse_Threshold.md"
        _render_markdown(summary, report_path, is_final_report=True)
        print(f"[analyze] Wrote final report -> {report_path}", flush=True)

    print(
        f"[analyze:{args.stage}] core_rows={len(core_df)} cprobe_rows={len(cprobe_df)} "
        f"max_bf16_err={max_bf16_err} sha_mismatches={sha_mismatches} triggers={len(triggers)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
