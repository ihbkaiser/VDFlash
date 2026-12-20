"""Stage 2 (FINAL v2.2 R6) Statistical Synthesis: 10,000x Video-Paired Bootstrap + Holm 0.05.

Evaluates the 5 pre-locked primary hypotheses from ``decision_gate_lock.json``:
  - H1  (E1 Video-MME 3K/13K/25K): LOBO MAE_logK / MAE_pct <= 0.80
  - H2a (E2 Video-MME 25K DFlash Smatched): Mask - V0_Full >= +0.10
  - H2b (E2 X7 MSD-7B 13K): FM - FF >= +0.10 AND FM - FV0 >= +0.10
  - H3a (E3 Video-MME 25K A5 Bal Cut): G - S >= +0.10
  - H3b (E3 Video-MME 25K A4 Smatched int-K): TF512 - VH512 >= +0.05

Also summarizes E6 transfer (Stream 1 official MCQ accuracy/parity/latency vs Stream 2
long-decode ms/tok, separated timers, break-even validation), T1 d_t stratification, and
MSD-3B vs MSD-7B (3K vs 13K) 2x2 mechanism table.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.analyze_r5_scorecard import (
    _paired_bootstrap_ci,
    _piecewise_linear_predict,
)


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Compute exact Holm-Bonferroni step-down adjusted p-values and rejection decisions."""
    items = sorted(((k, float(v)) for k, v in p_values.items()), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    rejected_so_far = True
    for rank, (key, p_raw) in enumerate(items):
        adj = min(1.0, (m - rank) * p_raw)
        running_max = max(running_max, adj)
        crit = alpha / (m - rank)
        is_rej = bool(rejected_so_far and (p_raw <= crit))
        if not is_rej:
            rejected_so_far = False
        out[key] = {
            "p_raw": p_raw,
            "p_holm": running_max,
            "crit_alpha": crit,
            "rank": rank + 1,
            "reject_h0": is_rej,
        }
    return out


def _one_sided_boot_p_ge(diffs: np.ndarray, threshold: float, *, reps: int = 10000, seed: int = 20261219) -> dict[str, float]:
    """One-sided bootstrap test for H0: E[diff] <= threshold vs H1: E[diff] > threshold."""
    vals = np.asarray(diffs, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"n": 0, "mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_one_sided": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(reps, vals.size))
    means = vals[idx].mean(axis=1)
    # Shift-to-null bootstrap p-value with +1 continuity correction (never exact 0)
    p_val = float((np.sum((means - vals.mean()) >= (vals.mean() - threshold)) + 1.0) / (reps + 1.0))
    return {
        "n": int(vals.size),
        "mean": float(vals.mean()),
        "sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "ci_lo": float(np.quantile(means, 0.025)),
        "ci_hi": float(np.quantile(means, 0.975)),
        "p_one_sided": p_val,
    }


def _assert_no_nan(obj: Any, path: str = "root") -> None:
    """Recursively assert that JSON payload contains zero NaN or Inf floats."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan(v, f"{path}[{i}]")


def _pop_lobo_with_boot(
    M: np.ndarray,
    budgets_c: np.ndarray,
    logK_c: np.ndarray,
    r_c: np.ndarray,
    budgets: list[int],
    *,
    knots: int = 4,
    lam: float = 1e-3,
    boot_reps: int = 2000,
    seed: int = 20261219,
) -> dict[str, Any]:
    """R5-matched population-curve LOBO with video-paired bootstrap refitting splines."""
    n_vids = M.shape[0]

    def _eval_vec(y_vec: np.ndarray) -> tuple[float, float, float, dict[str, dict[str, float]]]:
        mk_list: list[float] = []
        mp_list: list[float] = []
        per_b: dict[str, dict[str, float]] = {}
        for hb in budgets:
            tr = budgets_c != hb
            te = budgets_c == hb
            if tr.sum() < 4 or te.sum() < 1:
                continue
            pk = _piecewise_linear_predict(logK_c[tr], y_vec[tr], logK_c[te], knots=knots, lam=lam)
            pr = _piecewise_linear_predict(r_c[tr], y_vec[tr], r_c[te], knots=knots, lam=lam)
            ek = float(np.abs(pk - y_vec[te]).mean())
            ep = float(np.abs(pr - y_vec[te]).mean())
            mk_list.append(ek)
            mp_list.append(ep)
            per_b[str(int(hb))] = {"mae_logk": ek, "mae_pct": ep}
        mk = float(np.mean(mk_list)) if mk_list else float("nan")
        mp = float(np.mean(mp_list)) if mp_list else float("nan")
        ratio = (mk / mp) if (mp > 0 and np.isfinite(mk)) else float("nan")
        return mk, mp, ratio, per_b

    y0 = M.mean(axis=0)
    mk_pt, mp_pt, ratio_pt, per_b_pt = _eval_vec(y0)

    rng = np.random.default_rng(seed)
    ratios = np.empty(boot_reps, dtype=np.float64)
    for rep in range(boot_reps):
        idx = rng.integers(0, n_vids, size=n_vids)
        yb = M[idx].mean(axis=0)
        _, _, ratios[rep], _ = _eval_vec(yb)
    ratios = ratios[np.isfinite(ratios)]
    p_one_sided = float((np.sum(ratios >= 0.80) + 1.0) / (ratios.size + 1.0)) if ratios.size else 1.0
    return {
        "n_videos": int(n_vids),
        "budgets": [int(b) for b in budgets],
        "mae_logk": mk_pt,
        "mae_pct": mp_pt,
        "ratio": ratio_pt,
        "per_budget_mae": per_b_pt,
        "boot_reps": int(ratios.size),
        "ratio_ci_lo": float(np.quantile(ratios, 0.025)) if ratios.size else float("nan"),
        "ratio_ci_hi": float(np.quantile(ratios, 0.975)) if ratios.size else float("nan"),
        "ratio_boot_median": float(np.median(ratios)) if ratios.size else float("nan"),
        "p_one_sided_le_080": p_one_sided,
    }


def _raw_per_video_lobo_sensitivity(
    sub_all: pd.DataFrame,
    budgets: list[int],
    *,
    reps: int = 2000,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Uncentered per-video LOBO sensitivity (retains inter-video variance)."""
    sub = sub_all[sub_all["kept_vis"] > 0].copy()
    sub["logK"] = np.log1p(sub["kept_vis"])
    sub["pct"] = sub["kept_vis"] / np.maximum(1.0, sub["L_actual"])

    err_k: list[float] = []
    err_p: list[float] = []
    for b in budgets:
        tr = sub[sub["budget"] != b]
        te = sub[sub["budget"] == b]
        if tr.empty or te.empty:
            continue
        pk = _piecewise_linear_predict(tr["logK"].to_numpy(), tr["tau"].to_numpy(), te["logK"].to_numpy(), knots=4, lam=1e-2)
        pp = _piecewise_linear_predict(tr["pct"].to_numpy(), tr["tau"].to_numpy(), te["pct"].to_numpy(), knots=4, lam=1e-2)
        yk = te["tau"].to_numpy()
        err_k.extend(np.abs(yk - pk).tolist())
        err_p.extend(np.abs(yk - pp).tolist())
    mk_pt = float(np.mean(err_k)) if err_k else float("nan")
    mp_pt = float(np.mean(err_p)) if err_p else float("nan")
    ratio_pt = (mk_pt / mp_pt) if (mp_pt > 0 and np.isfinite(mk_pt)) else float("nan")

    vids = sorted(sub["sample_id"].unique().tolist())
    vid_idx_map = {v: i for i, v in enumerate(vids)}
    b_arrays: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for b in budgets:
        vb = sub[sub["budget"] == b]
        b_arrays[b] = (
            vb["sample_id"].map(vid_idx_map).to_numpy(),
            vb["logK"].to_numpy(dtype=np.float64),
            vb["pct"].to_numpy(dtype=np.float64),
            vb["tau"].to_numpy(dtype=np.float64),
        )

    rng = np.random.default_rng(seed)
    boot_reps = min(reps, 2000)
    ratios = np.empty(boot_reps, dtype=np.float64)
    for r in range(boot_reps):
        sampled = rng.integers(0, len(vids), size=len(vids))
        counts = np.bincount(sampled, minlength=len(vids)).astype(np.float64)
        ek_sum = 0.0
        ep_sum = 0.0
        for b in budgets:
            tr_xk, tr_xp, tr_y, tr_w = [], [], [], []
            for ob, (vi, xk, xp, y) in b_arrays.items():
                if ob != b:
                    tr_xk.append(xk)
                    tr_xp.append(xp)
                    tr_y.append(y)
                    tr_w.append(counts[vi])
            xk_tr = np.concatenate(tr_xk)
            xp_tr = np.concatenate(tr_xp)
            y_tr = np.concatenate(tr_y)
            w_tr = np.concatenate(tr_w)
            keep_tr = w_tr > 0
            vi_te, xk_te, xp_te, y_te = b_arrays[b]
            w_te = counts[vi_te]
            keep_te = w_te > 0
            if not keep_tr.any() or not keep_te.any():
                continue

            def _fit_pred_w(xt: np.ndarray, yt: np.ndarray, wt: np.ndarray, xe: np.ndarray) -> np.ndarray:
                knots = np.unique(np.quantile(xt, np.linspace(0.15, 0.85, 4)))
                pt = np.column_stack([np.ones_like(xt), xt, *[np.maximum(0.0, xt - k) for k in knots]])
                pe = np.column_stack([np.ones_like(xe), xe, *[np.maximum(0.0, xe - k) for k in knots]])
                wpt = pt * wt[:, None]
                reg = np.eye(pt.shape[1]) * 1e-2
                reg[0, 0] = 0.0
                coef = np.linalg.solve(wpt.T @ pt + reg, wpt.T @ yt)
                return pe @ coef

            pk = _fit_pred_w(xk_tr[keep_tr], y_tr[keep_tr], w_tr[keep_tr], xk_te[keep_te])
            pp = _fit_pred_w(xp_tr[keep_tr], y_tr[keep_tr], w_tr[keep_tr], xp_te[keep_te])
            ek_sum += float(np.sum(w_te[keep_te] * np.abs(y_te[keep_te] - pk)))
            ep_sum += float(np.sum(w_te[keep_te] * np.abs(y_te[keep_te] - pp)))
        ratios[r] = (ek_sum / ep_sum) if ep_sum > 0 else np.nan
    ratios = ratios[np.isfinite(ratios)]
    return {
        "n_videos": len(vids),
        "mae_logk": mk_pt,
        "mae_pct": mp_pt,
        "ratio": ratio_pt,
        "boot_reps": int(ratios.size),
        "ratio_ci_lo": float(np.quantile(ratios, 0.025)) if ratios.size else float("nan"),
        "ratio_ci_hi": float(np.quantile(ratios, 0.975)) if ratios.size else float("nan"),
        "p_one_sided_le_080": float((np.sum(ratios >= 0.80) + 1.0) / (ratios.size + 1.0)) if ratios.size else 1.0,
        "note": "Uncentered per-video spline fit includes inter-video baseline SD (~0.45) and masks cross-budget curve collapse.",
    }


def _e1_lobo_eval(df_e1: pd.DataFrame, *, reps: int = 10000, seed: int = 20261219) -> dict[str, Any]:
    """Evaluate E1 LOBO using R5-matched population curves (tau & video-centered dtau), sensitivity, and direct drift."""
    vm = df_e1.groupby(["sample_id", "budget", "arm"], as_index=False).agg(
        tau=("accepted_prefix", "mean"),
        kept_vis=("kept_vis", "mean"),
        L_actual=("L_actual", "mean"),
    )
    budgets = sorted(vm["budget"].unique().tolist())
    vids = sorted(vm["sample_id"].unique().tolist())

    # Video-centered dtau = tau - tau_Cut within each (sample_id, budget)
    has_cut = (vm["arm"] == "Cut").any()
    if has_cut:
        cut_df = vm[vm["arm"] == "Cut"][["sample_id", "budget", "tau"]].rename(columns={"tau": "tau_cut"})
        vm = vm.merge(cut_df, on=["sample_id", "budget"], how="inner")
        vm["dtau"] = vm["tau"] - vm["tau_cut"]
    else:
        vm["dtau"] = vm["tau"]

    cells = vm.groupby(["budget", "arm"], as_index=False).agg(K=("kept_vis", "mean"), L=("L_actual", "mean"))
    cells["r"] = cells["K"] / np.maximum(1.0, cells["L"])
    cs_cells = cells[cells["K"] <= 2048].reset_index(drop=True)
    col_tuples = list(zip(cs_cells["budget"], cs_cells["arm"]))

    piv_tau = vm.pivot_table(index="sample_id", columns=["budget", "arm"], values="tau").reindex(vids)
    piv_dtau = vm.pivot_table(index="sample_id", columns=["budget", "arm"], values="dtau").reindex(vids)
    M_tau = piv_tau[col_tuples].to_numpy(dtype=np.float64)
    M_dtau = piv_dtau[col_tuples].to_numpy(dtype=np.float64)

    budgets_c = cs_cells["budget"].to_numpy()
    logK_c = np.log1p(cs_cells["K"].to_numpy(dtype=np.float64))
    r_c = cs_cells["r"].to_numpy(dtype=np.float64)

    boot_reps = min(reps, 2000)
    r5_pop_tau = _pop_lobo_with_boot(M_tau, budgets_c, logK_c, r_c, budgets, knots=4, lam=1e-3, boot_reps=boot_reps, seed=seed)
    pop_dtau = _pop_lobo_with_boot(M_dtau, budgets_c, logK_c, r_c, budgets, knots=4, lam=1e-3, boot_reps=boot_reps, seed=seed)
    raw_sens = _raw_per_video_lobo_sensitivity(vm, budgets, reps=boot_reps, seed=seed)

    # Spline-free direct video-paired cross-budget drift: dtau(25K) - dtau(3K)
    drift_out: dict[str, Any] = {}
    if has_cut and 3000 in budgets and 25000 in budgets:
        drift_arms = ("K64", "K256", "K512", "K2048", "r1%", "r5%", "r10%", "r25%", "Full")
        arm_diffs: dict[str, np.ndarray] = {}
        for arm in drift_arms:
            if (3000, arm) in piv_dtau.columns and (25000, arm) in piv_dtau.columns:
                d_vec = (piv_dtau[(25000, arm)] - piv_dtau[(3000, arm)]).dropna().to_numpy(dtype=np.float64)
                arm_diffs[arm] = d_vec
                drift_out[arm] = _paired_bootstrap_ci(d_vec, reps=reps, seed=seed)
        pct_keys = [k for k in ("r5%", "r10%", "r25%") if k in arm_diffs]
        fix_keys = [k for k in ("K64", "K256", "K512", "K2048") if k in arm_diffs]
        if pct_keys and fix_keys:
            pct_abs = np.mean([np.abs(arm_diffs[k]) for k in pct_keys], axis=0)
            fix_abs = np.mean([np.abs(arm_diffs[k]) for k in fix_keys], axis=0)
            drift_out["abs_drift_pct_r5_r10_r25_minus_fixed_K64_to_K2048"] = _paired_bootstrap_ci(
                pct_abs - fix_abs, reps=reps, seed=seed
            )

    return {
        **pop_dtau,
        "primary_estimator": "pop_dtau_centered (R5 population-curve LOBO on dtau=tau-tau_Cut, common support K<=2048)",
        "pop_dtau_centered": pop_dtau,
        "r5_matched_pop_tau": r5_pop_tau,
        "raw_per_video_sensitivity": raw_sens,
        "direct_paired_drift_25k_minus_3k": drift_out,
    }


def _compute_stream1_summary(s1: pd.DataFrame) -> dict[str, Any]:
    """Summarize Stream 1 official Video-MME MCQ with unified prefill latency and duration split."""
    df = s1.copy()
    has_p = "prefill_s" in df.columns
    has_tp = "target_prefill_time_s" in df.columns
    if has_p and has_tp:
        df["prefill_unified_s"] = df["prefill_s"].fillna(df["target_prefill_time_s"])
    elif has_p:
        df["prefill_unified_s"] = df["prefill_s"]
    elif has_tp:
        df["prefill_unified_s"] = df["target_prefill_time_s"]
    else:
        df["prefill_unified_s"] = np.nan

    s1_sum: dict[str, Any] = {}
    for arm, grp in df.groupby("arm"):
        fb_total = 0
        if "fa_dispatch_stats" in grp.columns:
            fb_total = int(
                sum((x or {}).get("sdpa_fallback", 0) for x in grp["fa_dispatch_stats"] if isinstance(x, dict))
            )
        acc_by_dur: dict[str, float] = {}
        if "duration" in grp.columns:
            for dur, dgrp in grp.groupby("duration"):
                acc_by_dur[str(dur)] = float(dgrp["is_correct"].mean())
        s1_sum[str(arm)] = {
            "n": int(len(grp)),
            "official_mcq_accuracy": float(grp["is_correct"].mean()),
            "accuracy_by_duration": acc_by_dur,
            "letter_agree_with_ar": float(grp["letter_agree_with_ar"].mean()),
            "exact_token_parity": float(grp["exact_parity"].mean()),
            "ms_per_token_mean": float(grp["ms_per_token"].mean()),
            "prefill_s_mean": float(grp["prefill_unified_s"].mean()),
            "sdpa_fallback_total": fb_total,
        }
    return s1_sum


def _video_paired_contrast(df: pd.DataFrame, col: str, a_val: str, b_val: str, *, val_col: str = "accepted_prefix") -> np.ndarray:
    piv = df.groupby(["sample_id", col])[val_col].mean().unstack()
    if a_val not in piv.columns or b_val not in piv.columns:
        return np.array([], dtype=np.float64)
    sub = piv[[a_val, b_val]].dropna()
    return (sub[a_val] - sub[b_val]).to_numpy(dtype=np.float64)


def run_r6_analysis(output_dir: Path) -> dict[str, Any]:
    results: dict[str, Any] = {"schema_version": "FINAL_v2.2_r6_scorecard_v1", "bootstrap_reps": 10000, "seed": 20261219}
    p_family: dict[str, float] = {}

    # 1. H1 — E1 Video-MME (3K + 13K_C + 25K)
    e1_parts = []
    for fn in ("f3_a1_3k.parquet", "f3_a1_13k.parquet", "f2_a1_25k.parquet"):
        p = output_dir / fn
        if p.is_file():
            d = pd.read_parquet(p)
            d = d[d["model"] == "DFlash-Smatched"]
            e1_parts.append(d[["sample_id", "budget", "arm", "kept_vis", "L_actual", "accepted_prefix"]])
    if e1_parts:
        df_e1 = pd.concat(e1_parts, ignore_index=True)
        h1 = _e1_lobo_eval(df_e1)
        results["H1_e1_lobo"] = h1
        p_family["H1"] = h1["p_one_sided_le_080"]
        results["E1_arm_means_by_budget"] = (
            df_e1.groupby(["budget", "arm"])["accepted_prefix"].mean().unstack().round(4).to_dict("index")
        )

    # A1b (24f hi-res 13K_A vs 48f lo-res 13K_C)
    if (output_dir / "f3_a1b.parquet").is_file() and (output_dir / "f3_a1_13k.parquet").is_file():
        df_a = pd.read_parquet(output_dir / "f3_a1b.parquet")
        df_c = pd.read_parquet(output_dir / "f3_a1_13k.parquet")
        a1b_cmp = {}
        for arm in ("Cut", "K256", "r10%", "Full"):
            ga = df_a[df_a["arm"] == arm].groupby("sample_id")["accepted_prefix"].mean()
            gc = df_c[df_c["arm"] == arm].groupby("sample_id")["accepted_prefix"].mean()
            joined = pd.concat([ga.rename("A"), gc.rename("C")], axis=1).dropna()
            a1b_cmp[arm] = _paired_bootstrap_ci((joined["A"] - joined["C"]).to_numpy())
        results["E1_a1b_24f_hi_minus_48f_lo"] = a1b_cmp

    # 2. H2a — E2 Video-MME 25K DFlash
    if (output_dir / "f2_a2d.parquet").is_file() and (output_dir / "f2_instr.parquet").is_file():
        a2d = pd.read_parquet(output_dir / "f2_a2d.parquet")
        instr = pd.read_parquet(output_dir / "f2_instr.parquet")
        swapv = pd.read_parquet(output_dir / "f2_swapv.parquet") if (output_dir / "f2_swapv.parquet").is_file() else pd.DataFrame()
        e2_out: dict[str, Any] = {}
        for mname in ("DFlash-Smatched", "DFlash-Bal"):
            am = a2d[a2d["model"] == mname]
            im = instr[instr["model"] == mname]
            svm = swapv[swapv["model"] == mname] if not swapv.empty else pd.DataFrame()
            mv0 = _video_paired_contrast(am, "arm", "Mask", "V0_Full")
            r10_s = im[im["arm"] == "r10%"].groupby("sample_id")["accepted_prefix"].mean()
            sv_s = svm.groupby("sample_id")["accepted_prefix"].mean() if not svm.empty else pd.Series(dtype=float)
            v0r_s = am[am["arm"] == "V0_Ret10"].groupby("sample_id")["accepted_prefix"].mean()
            skv_s = am[am["arm"] == "SwapKV_Ret10"].groupby("sample_id")["accepted_prefix"].mean()
            j_r_sv = pd.concat([r10_s.rename("r10"), sv_s.rename("sv")], axis=1).dropna()
            j_sv_v0 = pd.concat([sv_s.rename("sv"), v0r_s.rename("v0")], axis=1).dropna()
            j_skv_sv = pd.concat([skv_s.rename("skv"), sv_s.rename("sv")], axis=1).dropna()
            dil_f = im[im["arm"] == "Full"]
            e2_out[mname] = {
                "mask_minus_v0_full": _paired_bootstrap_ci(mv0),
                "ret10_minus_swapv": _paired_bootstrap_ci((j_r_sv["r10"] - j_r_sv["sv"]).to_numpy()) if not j_r_sv.empty else None,
                "swapv_minus_v0_ret10": _paired_bootstrap_ci((j_sv_v0["sv"] - j_sv_v0["v0"]).to_numpy()) if not j_sv_v0.empty else None,
                "swapkv_minus_swapv": _paired_bootstrap_ci((j_skv_sv["skv"] - j_skv_sv["sv"]).to_numpy()) if not j_skv_sv.empty else None,
                "d_h_mean_full": float(dil_f["d_h_mean"].mean()) if "d_h_mean" in dil_f.columns and not dil_f.empty else None,
                "p_v_mean_full": float(dil_f["p_v_mean"].mean()) if "p_v_mean" in dil_f.columns and not dil_f.empty else None,
                "o_v0_id_err_max": float(dil_f["o_v0_id_err_max"].max()) if "o_v0_id_err_max" in dil_f.columns and not dil_f.empty else None,
            }
            if mname == "DFlash-Smatched":
                h2a_t = _one_sided_boot_p_ge(mv0, 0.10)
                results["H2a_e2_dflash_smatched"] = h2a_t
                p_family["H2a"] = h2a_t["p_one_sided"]
        results["E2_dflash_contrasts"] = e2_out

    if (output_dir / "f2_bias.parquet").is_file():
        bd = pd.read_parquet(output_dir / "f2_bias.parquet")
        results["E2_bias_curve_smatched"] = (
            bd.groupby("alpha")[["accepted_prefix", "p_v_mean", "d_h_mean"]].mean().round(4).to_dict("index")
        )

    # 3. H2b — X7 MSD-7B 13K (+ full 3B vs 7B, 3K vs 13K table)
    x7_summary: dict[str, Any] = {}
    for mtag in ("msd_3b", "msd_7b"):
        p = output_dir / f"x7_{mtag}.parquet"
        if not p.is_file():
            continue
        xd = pd.read_parquet(p)
        x7_summary[mtag] = {}
        for b in sorted(xd["budget"].unique().tolist()):
            xb = xd[xd["budget"] == b]
            fm_ff = _video_paired_contrast(xb, "arm", "FM", "FF")
            fm_fv0 = _video_paired_contrast(xb, "arm", "FM", "FV0")
            mm_fm = _video_paired_contrast(xb, "arm", "MM", "FM")
            mf_ff = _video_paired_contrast(xb, "arm", "MF", "FF")
            piv = xb.groupby(["sample_id", "arm"])["accepted_prefix"].mean().unstack()
            inter = (piv["MM"] - piv["FM"] - (piv["MF"] - piv["FF"])).dropna().to_numpy() if {"MM", "FM", "MF", "FF"}.issubset(piv.columns) else np.array([])
            x7_summary[mtag][str(int(b))] = {
                "arm_means": {a: float(piv[a].mean()) for a in ("FF", "FV0", "MF", "FM", "MM") if a in piv.columns},
                "FM_minus_FF": _paired_bootstrap_ci(fm_ff),
                "FM_minus_FV0": _paired_bootstrap_ci(fm_fv0),
                "MM_minus_FM": _paired_bootstrap_ci(mm_fm),
                "MF_minus_FF": _paired_bootstrap_ci(mf_ff),
                "interaction_2way": _paired_bootstrap_ci(inter),
                "peak_reserved_gib_max": float(xb["peak_reserved_gib"].max()) if "peak_reserved_gib" in xb.columns else None,
            }
            if mtag == "msd_7b" and int(b) == 13000:
                t1 = _one_sided_boot_p_ge(fm_ff, 0.10)
                t2 = _one_sided_boot_p_ge(fm_fv0, 0.10)
                # Intersection-union test: max p-value covers "both >= +0.10"
                results["H2b_x7_msd7b_13k"] = {
                    "FM_minus_FF": t1,
                    "FM_minus_FV0": t2,
                    "p_one_sided_iut": max(t1["p_one_sided"], t2["p_one_sided"]),
                }
                p_family["H2b"] = max(t1["p_one_sided"], t2["p_one_sided"])
    if x7_summary:
        results["E2_x7_msd_3b_7b"] = x7_summary

    # 4. H3a — E3 A5 Bal Cut 25K (G - S) + T1 d_t stratification
    if (output_dir / "f1_target.parquet").is_file():
        f1 = pd.read_parquet(output_dir / "f1_target.parquet")
        gs = _video_paired_contrast(f1, "variant", "G", "S")
        ga = _video_paired_contrast(f1, "variant", "G", "A")
        gn = _video_paired_contrast(f1, "variant", "G", "N")
        h3a_t = _one_sided_boot_p_ge(gs, 0.10)
        h3a_gt0 = _one_sided_boot_p_ge(gs, 0.0)
        h3a_t["p_one_sided_gt_0"] = h3a_gt0["p_one_sided"]
        results["H3a_e3_a5_G_minus_S"] = h3a_t
        p_family["H3a"] = h3a_t["p_one_sided"]
        results["E3_a5_means"] = f1.groupby("variant")["accepted_prefix"].mean().round(4).to_dict()
        results["E3_a5_G_minus_A"] = _paired_bootstrap_ci(ga)
        results["E3_a5_G_minus_N"] = _paired_bootstrap_ci(gn)

        # T1 d_t_slot1 & d_t_mean15 quantiles (computed from variant == 'S' matching R5)
        f1_s = f1[f1["variant"] == "S"].copy()
        f1_s["d_t_slot1"] = f1_s["d_t_slots"].apply(
            lambda x: float(x[0]) if x is not None and len(x) >= 1 else np.nan
        )
        f1_s["d_t_mean15"] = f1_s["d_t_slots"].apply(
            lambda x: float(np.mean(x)) if x is not None and len(x) >= 1 else np.nan
        )
        t1_df = f1_s[["sample_id", "anchor", "d_t_slot1", "d_t_mean15"]].dropna()
        if not t1_df.empty:
            dt1_arr = t1_df["d_t_slot1"].to_numpy(dtype=np.float64)
            dt15_arr = t1_df["d_t_mean15"].to_numpy(dtype=np.float64)
            thr_q80 = float(np.quantile(dt1_arr, 0.80))
            results["T1_dt_slot1_quantiles"] = {
                "n_anchors": int(dt1_arr.size),
                "p10": float(np.quantile(dt1_arr, 0.10)),
                "p25": float(np.quantile(dt1_arr, 0.25)),
                "p50": float(np.quantile(dt1_arr, 0.50)),
                "p75": float(np.quantile(dt1_arr, 0.75)),
                "p80": thr_q80,
                "p90": float(np.quantile(dt1_arr, 0.90)),
            }
            results["T1_dt_mean15_quantiles"] = {
                "n_anchors": int(dt15_arr.size),
                "p10": float(np.quantile(dt15_arr, 0.10)),
                "p25": float(np.quantile(dt15_arr, 0.25)),
                "p50": float(np.quantile(dt15_arr, 0.50)),
                "p75": float(np.quantile(dt15_arr, 0.75)),
                "p80": float(np.quantile(dt15_arr, 0.80)),
                "p90": float(np.quantile(dt15_arr, 0.90)),
            }
            if (output_dir / "f2_instr.parquet").is_file() and (output_dir / "f2_swapv.parquet").is_file():
                ins_t1 = pd.read_parquet(output_dir / "f2_instr.parquet")
                swv_t1 = pd.read_parquet(output_dir / "f2_swapv.parquet")
                strat_out: dict[str, Any] = {}
                for bucket_name, cond in (
                    ("top20_high_dt", t1_df["d_t_slot1"] >= thr_q80),
                    ("bottom80_low_dt", t1_df["d_t_slot1"] < thr_q80),
                ):
                    idx = t1_df[cond][["sample_id", "anchor"]]
                    b_res: dict[str, Any] = {"n_anchors": int(len(idx)), "q80_threshold_slot1": thr_q80}
                    for mtag, key_name in (("DFlash-Bal", "Bal_Ret10_minus_SwapV"), ("DFlash-Smatched", "Smatched_Ret10_minus_SwapV")):
                        a_s = (
                            ins_t1[(ins_t1["model"] == mtag) & (ins_t1["arm"] == "r10%")]
                            .merge(idx, on=["sample_id", "anchor"])
                            .groupby("sample_id")["accepted_prefix"]
                            .mean()
                        )
                        b_s = (
                            swv_t1[swv_t1["model"] == mtag]
                            .merge(idx, on=["sample_id", "anchor"])
                            .groupby("sample_id")["accepted_prefix"]
                            .mean()
                        )
                        j = pd.concat([a_s.rename("a"), b_s.rename("b")], axis=1).dropna()
                        b_res[key_name] = _paired_bootstrap_ci((j["a"] - j["b"]).to_numpy(dtype=np.float64))
                    strat_out[bucket_name] = b_res
                results["T1_dt_stratified_boot"] = strat_out

    # 5. H3b — E3 A4 exact int-K TF512 - VH512
    if (output_dir / "f2_a4.parquet").is_file():
        a4 = pd.read_parquet(output_dir / "f2_a4.parquet")
        tf_vh = _video_paired_contrast(a4, "iso_policy", "TextFirst", "VisualHeavy")
        h3b_t = _one_sided_boot_p_ge(tf_vh, 0.05)
        results["H3b_e3_a4_TF_minus_VH"] = h3b_t
        p_family["H3b"] = h3b_t["p_one_sided"]
        results["E3_a4_means"] = a4.groupby("iso_policy")[["accepted_prefix", "kept_vis", "kept_txt"]].mean().round(4).to_dict("index")

    # 6. Holm-Bonferroni alpha=0.05 across all available primary hypotheses
    results["holm_bonferroni_005"] = holm_bonferroni(p_family, alpha=0.05)

    # 7. E6 Transfer: Stream 1 Official MCQ + Stream 2 Long-Decode
    s1_path = output_dir / "stream1_mcq.jsonl"
    if s1_path.is_file():
        s1_rows = [json.loads(ln) for ln in s1_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if s1_rows:
            results["E6_stream1_official_mcq"] = _compute_stream1_summary(pd.DataFrame(s1_rows))

    e6_path = output_dir / "e6_stream2_profile.jsonl"
    if e6_path.is_file():
        e6_rows = [json.loads(ln) for ln in e6_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if e6_rows:
            e6 = pd.DataFrame(e6_rows)
            cont_cols = [
                "ms_per_token",
                "tau_effective",
                "rounds",
                "speculative_decode_time_s",
                "target_prefill_time_s",
                "target_verifier_time_s",
                "draft_forward_time_s",
                "path_compaction_time_s",
                "tree_build_time_s",
                "mask_build_time_s",
                "draft_kv_read_bytes_total",
                "draft_kv_resident_bytes",
                "target_kv_bytes_peak",
                "cuda_peak_allocated_bytes",
                "cuda_peak_reserved_bytes",
            ]
            agg_dict: dict[str, tuple[str, str]] = {c: (c, "median") for c in cont_cols if c in e6.columns}
            agg_dict["exact_parity"] = ("exact_parity", "mean")
            per_v = e6.groupby(["sample_id", "arm"], as_index=False).agg(**agg_dict)
            ar_ms = float(per_v[per_v["arm"] == "AR"]["ms_per_token"].mean())
            e6_sum: dict[str, Any] = {}
            spec_candidates: list[tuple[str, float, float, float]] = []
            for arm, grp in per_v.groupby("arm"):
                arm_s = str(arm)
                ms = float(grp["ms_per_token"].mean())
                raw_arm = e6[e6["arm"] == arm_s]
                fb_total = 0
                if "fa_dispatch_stats" in raw_arm.columns:
                    fb_total = int(
                        sum((x or {}).get("sdpa_fallback", 0) for x in raw_arm["fa_dispatch_stats"] if isinstance(x, dict))
                    )
                entry: dict[str, Any] = {
                    "n_videos": int(len(grp)),
                    "ms_per_token": ms,
                    "speedup_vs_ar": (ar_ms / ms) if ms > 0 else float("nan"),
                    "tau_effective": float(grp["tau_effective"].mean()),
                    "target_prefill_s": float(grp["target_prefill_time_s"].mean()) if "target_prefill_time_s" in grp else 0.0,
                    "exact_parity_rate": float(grp["exact_parity"].mean()),
                    "sdpa_fallback_total": fb_total,
                }
                if arm_s != "AR":
                    rounds_m = float(grp["rounds"].mean())
                    dec_s = float(grp["speculative_decode_time_s"].mean())
                    verify_s = float(grp["target_verifier_time_s"].mean())
                    draft_s = float(grp["draft_forward_time_s"].mean())
                    compact_s = float(grp["path_compaction_time_s"].mean())
                    tree_s = float(grp["tree_build_time_s"].mean())
                    mask_s = float(grp["mask_build_time_s"].mean())
                    cost_rd_ms = (dec_s * 1000.0) / max(rounds_m, 1e-6)
                    denom = max(dec_s, 1e-9)
                    entry.update(
                        {
                            "rounds_mean": rounds_m,
                            "spec_decode_s": dec_s,
                            "cost_per_round_ms": cost_rd_ms,
                            "verify_s": verify_s,
                            "draft_s": draft_s,
                            "compact_s": compact_s,
                            "tree_s": tree_s,
                            "mask_s": mask_s,
                            "verify_share_pct": 100.0 * verify_s / denom,
                            "draft_share_pct": 100.0 * draft_s / denom,
                            "compact_share_pct": 100.0 * compact_s / denom,
                            "tree_share_pct": 100.0 * tree_s / denom,
                            "mask_share_pct": 100.0 * mask_s / denom,
                            "draft_kv_read_mib": float(grp["draft_kv_read_bytes_total"].mean() / (1024**2)),
                            "draft_kv_resident_mib": float(grp["draft_kv_resident_bytes"].mean() / (1024**2)),
                            "target_kv_peak_mib": float(grp["target_kv_bytes_peak"].mean() / (1024**2)),
                            "peak_alloc_gib": float(grp["cuda_peak_allocated_bytes"].mean() / (1024**3)),
                            "peak_res_gib": float(grp["cuda_peak_reserved_bytes"].mean() / (1024**3)),
                        }
                    )
                    spec_candidates.append((arm_s, ms, entry["tau_effective"], cost_rd_ms))
                e6_sum[arm_s] = entry
            results["E6_stream2_long_decode"] = e6_sum
            if spec_candidates:
                best_arm, best_ms, tau_base, c_base = min(spec_candidates, key=lambda t: t[1])
                results["E6_stream2_breakeven"] = {
                    "fastest_g63_baseline": best_arm,
                    "fastest_ms_per_token": best_ms,
                    "tau_base": tau_base,
                    "cost_per_round_ms_base": c_base,
                    "grid": [
                        {
                            "overhead_pct": int(ov * 100),
                            "tau_breakeven_0pct": float(tau_base * (1.0 + ov)),
                            "tau_needed_5pct_faster": float((tau_base / 0.95) * (1.0 + ov)),
                            "delta_tau_needed_5pct": float((tau_base / 0.95) * (1.0 + ov) - tau_base),
                        }
                        for ov in (0.0, 0.05, 0.10, 0.20)
                    ],
                }

    # Validate zero NaN / Inf before persisting
    _assert_no_nan(results, "scorecard_r6_holm005")
    (output_dir / "scorecard_r6_holm005.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Scorecard Stage 2 / R6 — Holm-Bonferroni α=0.05 (Video-MME + X7)",
        "",
        "| Hypothesis | Insight | Primary Contrast | Estimate [95% CI] | Gate | p_raw | p_holm | Reject H0 |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    hm = results["holm_bonferroni_005"]
    if "H1" in hm:
        h = results["H1_e1_lobo"]
        h_tau = h["r5_matched_pop_tau"]
        lines.append(
            f"| H1 | E1 | Pop Δτ LOBO MAE(logK)/MAE(%) (raw τ: {h_tau['ratio']:.3f}) | "
            f"{h['ratio']:.3f} [{h['ratio_ci_lo']:.3f}, {h['ratio_ci_hi']:.3f}] | <= 0.80 | "
            f"{hm['H1']['p_raw']:.4g} | {hm['H1']['p_holm']:.4g} | {hm['H1']['reject_h0']} |"
        )
    if "H2a" in hm:
        h = results["H2a_e2_dflash_smatched"]
        lines.append(f"| H2a | E2 | Smatched Mask - V0_Full | {h['mean']:+.3f} [{h['ci_lo']:+.3f}, {h['ci_hi']:+.3f}] | >= +0.10 | {hm['H2a']['p_raw']:.4g} | {hm['H2a']['p_holm']:.4g} | {hm['H2a']['reject_h0']} |")
    if "H2b" in hm:
        h = results["H2b_x7_msd7b_13k"]
        t1, t2 = h["FM_minus_FF"], h["FM_minus_FV0"]
        lines.append(f"| H2b | E2 | MSD-7B 13K FM-FF / FM-FV0 | {t1['mean']:+.3f} / {t2['mean']:+.3f} | both >= +0.10 | {hm['H2b']['p_raw']:.4g} | {hm['H2b']['p_holm']:.4g} | {hm['H2b']['reject_h0']} |")
    if "H3a" in hm:
        h = results["H3a_e3_a5_G_minus_S"]
        lines.append(f"| H3a | E3 | Bal Cut G - S (p>0: {h['p_one_sided_gt_0']:.4g}) | {h['mean']:+.3f} [{h['ci_lo']:+.3f}, {h['ci_hi']:+.3f}] | >= +0.10 | {hm['H3a']['p_raw']:.4g} | {hm['H3a']['p_holm']:.4g} | {hm['H3a']['reject_h0']} |")
    if "H3b" in hm:
        h = results["H3b_e3_a4_TF_minus_VH"]
        lines.append(f"| H3b | E3 | Smatched int-K TF512 - VH512 | {h['mean']:+.3f} [{h['ci_lo']:+.3f}, {h['ci_hi']:+.3f}] | >= +0.05 | {hm['H3b']['p_raw']:.4g} | {hm['H3b']['p_holm']:.4g} | {hm['H3b']['reject_h0']} |")

    if "H1_e1_lobo" in results:
        h = results["H1_e1_lobo"]
        rs = h["raw_per_video_sensitivity"]
        lines.extend(
            [
                "",
                "## E1 LOBO Estimator Transparency",
                f"- Pop Δτ (primary, common support K<=2048): MAE_logK={h['mae_logk']:.4f}, MAE_pct={h['mae_pct']:.4f}, ratio={h['ratio']:.3f} [{h['ratio_ci_lo']:.3f}, {h['ratio_ci_hi']:.3f}]",
                f"- R5-matched Pop τ (common support K<=2048): MAE_logK={h['r5_matched_pop_tau']['mae_logk']:.4f}, MAE_pct={h['r5_matched_pop_tau']['mae_pct']:.4f}, ratio={h['r5_matched_pop_tau']['ratio']:.3f}",
                f"- Uncentered per-video sensitivity (inter-video SD): MAE_logK={rs['mae_logk']:.4f}, MAE_pct={rs['mae_pct']:.4f}, ratio={rs['ratio']:.3f}",
            ]
        )

    if "T1_dt_stratified_boot" in results:
        st = results["T1_dt_stratified_boot"]
        lines.extend(
            [
                "",
                "## T1 d_t_slot1 Stratification (Video-MME, variant == 'S')",
                "",
                "| Bucket | N anchors | Bal Ret10 − SwapV [95% CI] | Smatched Ret10 − SwapV [95% CI] |",
                "|---|---:|---|---|",
            ]
        )
        for bk in ("top20_high_dt", "bottom80_low_dt"):
            b = st[bk]
            bl = b["Bal_Ret10_minus_SwapV"]
            sm = b["Smatched_Ret10_minus_SwapV"]
            lines.append(
                f"| {bk} | {b['n_anchors']} | {bl['mean']:+.3f} [{bl['ci_lo']:+.3f}, {bl['ci_hi']:+.3f}] | "
                f"{sm['mean']:+.3f} [{sm['ci_lo']:+.3f}, {sm['ci_hi']:+.3f}] |"
            )

    if "E6_stream1_official_mcq" in results:
        lines.extend(
            [
                "",
                "## Stream 1 Official Video-MME MCQ (NOT Stream 2)",
                "",
                "| Arm | N | Accuracy | Medium | Long | Letter Agree w/ AR | Exact Token Parity | Prefill (s) | ms/tok | sdpa_fb |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, v in results["E6_stream1_official_mcq"].items():
            med_a = v["accuracy_by_duration"].get("medium", float("nan"))
            lng_a = v["accuracy_by_duration"].get("long", float("nan"))
            lines.append(
                f"| {arm} | {v['n']} | {v['official_mcq_accuracy']:.3f} | {med_a:.3f} | {lng_a:.3f} | "
                f"{v['letter_agree_with_ar']:.3f} | {v['exact_token_parity']:.3f} | "
                f"{v['prefill_s_mean']:.2f} | {v['ms_per_token_mean']:.2f} | {v['sdpa_fallback_total']} |"
            )
    if "E6_stream2_long_decode" in results:
        lines.extend(
            [
                "",
                "## Stream 2 Long-Decode Profiling (NON-OFFICIAL, Batch 1 M=20)",
                "",
                "| Arm | N | ms/tok | Speedup vs AR | τ_eff | ms/round | Verify% | Draft% | KV Read (MiB) | Exact Parity | sdpa_fb |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, v in results["E6_stream2_long_decode"].items():
            if arm == "AR":
                lines.append(f"| AR | {v['n_videos']} | {v['ms_per_token']:.2f} | 1.00x | 1.000 | — | — | — | — | {v['exact_parity_rate']:.3f} | {v['sdpa_fallback_total']} |")
            else:
                lines.append(
                    f"| {arm} | {v['n_videos']} | {v['ms_per_token']:.2f} | {v['speedup_vs_ar']:.2f}x | "
                    f"{v['tau_effective']:.3f} | {v['cost_per_round_ms']:.2f} | {v['verify_share_pct']:.1f}% | "
                    f"{v['draft_share_pct']:.1f}% | {v['draft_kv_read_mib']:.1f} | {v['exact_parity_rate']:.3f} | {v['sdpa_fallback_total']} |"
                )

    md_text = "\n".join(lines) + "\n"
    (output_dir / "scorecard_r6_holm005.md").write_text(md_text, encoding="utf-8")
    (output_dir / "table2_transfer_limits.md").write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r6"))
    args = parser.parse_args(argv)
    run_r6_analysis(args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
