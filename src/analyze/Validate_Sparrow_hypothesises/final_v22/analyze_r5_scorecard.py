"""CPU Decision Gate analyzer: F2-B4 (4-tree OOF router) + 10,000x bootstrap Scorecard E1–E7."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
GLANCE_ROOT = WORKSPACE_ROOT / "externals" / "GLANCE"
for _p in (WORKSPACE_ROOT, GLANCE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from glance.tree import build_budget_tree, children_of


LOCKED_TREES: tuple[tuple[str, int, int], ...] = (
    ("Default", 12, 15),
    ("WideShallow", 24, 4),
    ("MidWide", 16, 6),
    ("NarrowDeep", 3, 12),
)


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    *,
    reps: int = 10000,
    seed: int = 20261219,
) -> dict[str, float]:
    vals = np.asarray(diffs, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(reps, vals.size))
    means = vals[idx].mean(axis=1)
    return {
        "n": int(vals.size),
        "mean": float(vals.mean()),
        "sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "ci_lo": float(np.quantile(means, 0.025)),
        "ci_hi": float(np.quantile(means, 0.975)),
    }


def _piecewise_linear_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, knots: int = 4, lam: float = 1e-3) -> np.ndarray:
    """Pure-numpy natural-ish piecewise-linear spline ridge regression (no scipy/sklearn)."""
    qs = np.linspace(0.15, 0.85, knots)
    knot_vals = np.unique(np.quantile(x_tr, qs))

    def _phi(x: np.ndarray) -> np.ndarray:
        cols = [np.ones_like(x), x]
        for kv in knot_vals:
            cols.append(np.maximum(0.0, x - kv))
        return np.column_stack(cols)

    p_tr = _phi(x_tr)
    p_te = _phi(x_te)
    reg = np.eye(p_tr.shape[1]) * lam
    reg[0, 0] = 0.0
    w = np.linalg.solve(p_tr.T @ p_tr + reg, p_tr.T @ y_tr)
    return p_te @ w


def _ridge_multiclass_router(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Pure-numpy standardized ridge router predicting per-tree expected accepted prefix."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.where(X_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr.std(axis=0, keepdims=True))
    Xt = np.column_stack([np.ones(X_tr.shape[0]), (X_tr - mu) / sd])
    Xe = np.column_stack([np.ones(X_te.shape[0]), (X_te - mu) / sd])
    reg = np.eye(Xt.shape[1]) * lam
    reg[0, 0] = 0.0
    W = np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ Y_tr)
    return (Xe @ W).argmax(axis=1)


def _score_tree_on_anchor(topk_ids: np.ndarray, topk_logp: np.ndarray, expected: np.ndarray, branch_k: int, depth_cap: int) -> tuple[int, list[int]]:
    nodes = build_budget_tree(topk_ids, topk_logp, 63, branch_k=branch_k, depth_cap=depth_cap)
    children = children_of(nodes)
    cursor = -1
    depth = 0
    while depth < len(expected):
        tok = int(expected[depth])
        hit = next((c for c in children.get(cursor, []) if nodes[c].token == tok), None)
        if hit is None:
            break
        cursor = hit
        depth += 1
    npd = [0] * len(expected)
    for n in nodes:
        if 1 <= n.depth <= len(expected):
            npd[n.depth - 1] += 1
    return depth, npd


def run_f2_b4_cpu(output_dir: Path, sample_ids: list[str], cohort_entries: dict[str, Any]) -> dict[str, Any]:
    """Run 100 CPU tree-video evaluations over 4 locked 63-node trees (0 GPU)."""
    top24_dir = output_dir / "f2_cut_top24"
    rows: list[dict[str, Any]] = []
    for sid in sample_ids:
        npz_path = top24_dir / f"{sid}.npz"
        if not npz_path.is_file():
            continue
        data = np.load(npz_path)
        anchors = data["anchors"]
        t24_ids = data["top24_ids"]
        t24_lp = data["top24_logp"].astype(np.float32)
        target_ids = data["target_ids"]
        L = float(cohort_entries[sid]["L_25k"])
        dur = float(cohort_entries[sid]["duration_s"])
        prev_acc_by_tree = {t[0]: -1.0 for t in LOCKED_TREES}
        for i, a in enumerate(anchors):
            a_int = int(a)
            expected = target_ids[a_int + 1 : a_int + 16]
            if len(expected) < 15:
                continue
            # Strictly pre-draft online features ONLY (0 future leakage, no d_t or target margin!)
            log_L = float(np.log1p(L))
            log_dur = float(np.log1p(dur))
            ans_pos = float(a_int) / max(1.0, len(target_ids))
            # Secondary pre-verify draft-marginal entropy (available right after draft forward, before verify!)
            p_slot1 = np.exp(t24_lp[i, 0])
            draft_ent1 = float(-(p_slot1 * t24_lp[i, 0]).sum())
            draft_gap1 = float(t24_lp[i, 0, 0] - t24_lp[i, 0, 1])

            prev_acc_cur = prev_acc_by_tree["Default"]
            default_acc_cur: float | None = None
            for t_name, bk, dcap in LOCKED_TREES:
                acc, npd = _score_tree_on_anchor(t24_ids[i], t24_lp[i], expected, bk, dcap)
                rows.append(
                    {
                        "sample_id": sid,
                        "anchor": a_int,
                        "tree": t_name,
                        "accepted_prefix": int(acc),
                        "log_L": log_L,
                        "log_dur": log_dur,
                        "ans_pos": ans_pos,
                        "prev_acc_default": prev_acc_cur,
                        "draft_ent1": draft_ent1,
                        "draft_gap1": draft_gap1,
                        "nodes_d1": npd[0],
                        "nodes_d2": npd[1],
                        "nodes_d4": npd[3],
                    }
                )
                if t_name == "Default":
                    default_acc_cur = float(acc)
            if default_acc_cur is not None:
                prev_acc_by_tree["Default"] = default_acc_cur
    df = pd.DataFrame(rows)
    if df.empty:
        return {"status": "missing"}
    df.to_parquet(output_dir / "f2_b4_cpu.parquet", index=False)

    # Pivot to anchor x tree matrix
    piv = df.pivot_table(index=["sample_id", "anchor", "log_L", "log_dur", "ans_pos", "prev_acc_default", "draft_ent1", "draft_gap1"], columns="tree", values="accepted_prefix").reset_index()
    tree_names = [t[0] for t in LOCKED_TREES]
    Y = piv[tree_names].to_numpy(dtype=np.float64)
    assert not np.isnan(Y).any(), "NaN found in pivoted E7 tree matrix"
    vids = sorted(piv["sample_id"].unique().tolist())
    # Deterministic 5-fold video-split CV
    fold_map = {v: i % 5 for i, v in enumerate(vids)}
    folds = piv["sample_id"].map(fold_map).to_numpy()
    default_col = tree_names.index("Default")
    oracle_win_rate_vs_default = float((Y.max(axis=1) > Y[:, default_col]).mean())
    depth_coverage = (
        df.groupby("tree")[["nodes_d1", "nodes_d2", "nodes_d4"]]
        .mean()
        .round(3)
        .to_dict("index")
    )

    def _eval_router(feat_cols: list[str]) -> dict[str, Any]:
        X = piv[feat_cols].to_numpy(dtype=np.float64)
        oof_router = np.zeros(len(piv), dtype=np.float64)
        oof_fixed = np.zeros(len(piv), dtype=np.float64)
        oof_oracle = Y.max(axis=1)
        chosen_fixed: list[str] = []
        for f in range(5):
            tr = folds != f
            te = folds == f
            best_f = int(Y[tr].mean(axis=0).argmax())
            chosen_fixed.append(tree_names[best_f])
            oof_fixed[te] = Y[te, best_f]
            pred_t = _ridge_multiclass_router(X[tr], Y[tr], X[te], lam=10.0)
            oof_router[te] = Y[te][np.arange(te.sum()), pred_t]
        tmp_df = pd.DataFrame({"sample_id": piv["sample_id"], "r": oof_router, "f": oof_fixed, "o": oof_oracle})
        v_gain = (tmp_df.groupby("sample_id")["r"].mean() - tmp_df.groupby("sample_id")["f"].mean()).to_numpy()
        v_oracle = (tmp_df.groupby("sample_id")["o"].mean() - tmp_df.groupby("sample_id")["f"].mean()).to_numpy()
        router_win_rate_vs_fixed = float((oof_router > oof_fixed).mean())
        router_regret_vs_oracle = float((oof_oracle - oof_router).mean())
        return {
            "g_router": _paired_bootstrap_ci(v_gain),
            "oracle_gain": _paired_bootstrap_ci(v_oracle),
            "chosen_fixed_per_fold": chosen_fixed,
            "mean_router": float(oof_router.mean()),
            "mean_best_fixed": float(oof_fixed.mean()),
            "mean_oracle": float(oof_oracle.mean()),
            "router_win_rate_vs_fixed": router_win_rate_vs_fixed,
            "router_regret_vs_oracle": router_regret_vs_oracle,
        }

    return {
        "status": "ok",
        "n_anchors": int(len(piv)),
        "tree_means": {t: float(piv[t].mean()) for t in tree_names},
        "depth_coverage": depth_coverage,
        "oracle_win_rate_vs_default": oracle_win_rate_vs_default,
        "pre_draft_only": _eval_router(["log_L", "log_dur", "ans_pos", "prev_acc_default"]),
        "pre_verify_diag": _eval_router(["log_L", "log_dur", "ans_pos", "prev_acc_default", "draft_ent1", "draft_gap1"]),
    }


def _load_hist_smatched_pct(hist_dir: Path, sample_ids: list[str], budget: int) -> pd.DataFrame:
    rows = []
    for sid in sample_ids:
        fp = hist_dir / "DFlash-Smatched" / f"{sid}.v{budget}.jsonl.gz"
        if not fp.is_file():
            continue
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("record_type") == "arm_anchor" and r.get("text_arm") == "T_P100":
                    v_map = {"V_00": "Cut", "V_01": "r1%", "V_05": "r5%", "V_10": "r10%", "V_25": "r25%", "V_100": "Full"}
                    va = r.get("visual_arm")
                    if va in v_map:
                        rows.append({
                            "sample_id": sid, "budget": budget, "anchor": int(r["anchor"]),
                            "arm": v_map[va], "kept_vis": int(r["kept_vis"]),
                            "accepted_prefix": int(r["accepted_prefix"]),
                        })
    return pd.DataFrame(rows)


def _load_hist_bal_a3(hist_dir: Path, sample_ids: list[str]) -> dict[str, Any]:
    diffs = []
    for sid in sample_ids:
        fp = hist_dir / "DFlash-Bal" / f"{sid}.v25000.jsonl.gz"
        if not fp.is_file():
            continue
        r32, u32 = [], []
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("record_type") == "arm_anchor" and r.get("visual_arm") == "V_100" and int(r["anchor"]) >= 32:
                    if r.get("text_arm") == "T_R32":
                        r32.append(int(r["accepted_prefix"]))
                    elif r.get("text_arm") == "T_UNIFORM32":
                        u32.append(int(r["accepted_prefix"]))
        if r32 and u32:
            diffs.append(float(np.mean(r32) - np.mean(u32)))
    return _paired_bootstrap_ci(np.asarray(diffs))


def analyze_all(output_dir: Path) -> dict[str, Any]:
    cohort = json.loads((output_dir / "cohort_r5.json").read_text(encoding="utf-8"))
    sids: list[str] = cohort["sample_ids"]
    entries: dict[str, Any] = cohort["entries"]
    hist_dir = WORKSPACE_ROOT / "results/visual_text_cross_replay_full"

    scorecard: dict[str, Any] = {"version": "FINAL_v2.2_R5", "n_replay": len(sids), "n_systems": len(cohort["systems_ids"])}

    # --- E1: K-law LOBO (3K / 13K C / 25K) + A1b ---
    parts_e1 = []
    for b in (3000, 25000):
        parts_e1.append(_load_hist_smatched_pct(hist_dir, sids, b))
    if (output_dir / "f2_a1_25k.parquet").is_file():
        df_a1_25 = pd.read_parquet(output_dir / "f2_a1_25k.parquet")
        parts_e1.append(df_a1_25[df_a1_25["model"] == "DFlash-Smatched"][["sample_id", "budget", "anchor", "arm", "kept_vis", "accepted_prefix"]])
    if (output_dir / "f3_a1_3k.parquet").is_file():
        df_3k = pd.read_parquet(output_dir / "f3_a1_3k.parquet")
        parts_e1.append(df_3k[["sample_id", "budget", "anchor", "arm", "kept_vis", "accepted_prefix"]])
    if (output_dir / "f3_a1_13k.parquet").is_file():
        df_13c = pd.read_parquet(output_dir / "f3_a1_13k.parquet")
        parts_e1.append(df_13c[["sample_id", "budget", "anchor", "arm", "kept_vis", "accepted_prefix"]])
    e1_all = pd.concat(parts_e1, ignore_index=True) if parts_e1 else pd.DataFrame()
    e1_res: dict[str, Any] = {}
    if not e1_all.empty:
        # Compute cell means per (budget, arm) -> actual kept_vis and mean ratio r
        by_b_arm = e1_all.groupby(["budget", "arm"], as_index=False).agg(tau=("accepted_prefix", "mean"), K=("kept_vis", "mean"))
        l_max = e1_all.groupby("budget")["kept_vis"].max().to_dict()
        by_b_arm["r"] = by_b_arm.apply(lambda row: row["K"] / max(1.0, l_max[row["budget"]]), axis=1)
        # LOBO across 3 budgets (common support K <= 2048 or full K)
        mae_k, mae_r = [], []
        for hold_b in (3000, 13000, 25000):
            tr = by_b_arm[(by_b_arm["budget"] != hold_b) & (by_b_arm["K"] <= 2048)]
            te = by_b_arm[(by_b_arm["budget"] == hold_b) & (by_b_arm["K"] <= 2048)]
            if len(tr) >= 4 and len(te) >= 1:
                pk = _piecewise_linear_predict(np.log1p(tr["K"].to_numpy()), tr["tau"].to_numpy(), np.log1p(te["K"].to_numpy()))
                pr = _piecewise_linear_predict(tr["r"].to_numpy(), tr["tau"].to_numpy(), te["r"].to_numpy())
                mae_k.append(float(np.abs(pk - te["tau"].to_numpy()).mean()))
                mae_r.append(float(np.abs(pr - te["tau"].to_numpy()).mean()))
        e1_res["lobo_mae_logK"] = float(np.mean(mae_k)) if mae_k else float("nan")
        e1_res["lobo_mae_pct"] = float(np.mean(mae_r)) if mae_r else float("nan")
        e1_res["lobo_mae_ratio"] = (e1_res["lobo_mae_logK"] / max(1e-9, e1_res["lobo_mae_pct"])) if mae_r else float("nan")
        e1_res["cell_table"] = by_b_arm.to_dict("records")
    if (output_dir / "f3_a1b.parquet").is_file() and (output_dir / "f3_a1_13k.parquet").is_file():
        df_a = pd.read_parquet(output_dir / "f3_a1b.parquet")
        df_c = pd.read_parquet(output_dir / "f3_a1_13k.parquet")
        a_m = df_a.groupby(["sample_id", "arm"])["accepted_prefix"].mean()
        c_m = df_c[df_c["arm"].isin(["Cut", "K256", "r10%", "Full"])].groupby(["sample_id", "arm"])["accepted_prefix"].mean()
        a1b_cmp = {}
        for arm in ("Cut", "K256", "r10%", "Full"):
            d = [(a_m.get((s, arm), np.nan) - c_m.get((s, arm), np.nan)) for s in sids]
            a1b_cmp[arm] = _paired_bootstrap_ci(np.asarray(d))
        e1_res["a1b_A_minus_C_approx_budget"] = a1b_cmp
    scorecard["E1"] = e1_res

    # --- E2: Competition + SwapV + Bias + MSD 2x2 ---
    e2_res: dict[str, Any] = {}
    if (output_dir / "f2_a2d.parquet").is_file() and (output_dir / "f2_swapv.parquet").is_file():
        a2d = pd.read_parquet(output_dir / "f2_a2d.parquet")
        swv = pd.read_parquet(output_dir / "f2_swapv.parquet")
        ins = pd.read_parquet(output_dir / "f2_instr.parquet")
        for m in ("DFlash-Smatched", "DFlash-Bal"):
            g_a = a2d[a2d["model"] == m].groupby(["sample_id", "arm"])["accepted_prefix"].mean()
            g_s = swv[swv["model"] == m].groupby(["sample_id", "arm"])["accepted_prefix"].mean()
            g_i = ins[ins["model"] == m].groupby(["sample_id", "arm"])["accepted_prefix"].mean()
            e2_res[m] = {
                "Mask_minus_V0_Full": _paired_bootstrap_ci(np.array([g_a[(s, "Mask")] - g_a[(s, "V0_Full")] for s in sids if (s, "Mask") in g_a and (s, "V0_Full") in g_a])),
                "Ret10_real_minus_SwapV": _paired_bootstrap_ci(np.array([g_i[(s, "Ret10")] - g_s[(s, "SwapV_Ret10")] for s in sids if (s, "Ret10") in g_i and (s, "SwapV_Ret10") in g_s])),
                "SwapV_minus_V0_Ret10": _paired_bootstrap_ci(np.array([g_s[(s, "SwapV_Ret10")] - g_a[(s, "V0_Ret10")] for s in sids if (s, "SwapV_Ret10") in g_s and (s, "V0_Ret10") in g_a])),
                "SwapKV_minus_SwapV": _paired_bootstrap_ci(np.array([g_a[(s, "SwapKV_Ret10")] - g_s[(s, "SwapV_Ret10")] for s in sids if (s, "SwapKV_Ret10") in g_a and (s, "SwapV_Ret10") in g_s])),
                "o_v0_id_err_max": float(ins[ins["model"] == m]["o_v0_id_err_max"].max()),
                "full_d_h_mean": float(ins[(ins["model"] == m) & (ins["arm"] == "Full")]["d_h_mean"].mean()),
                "full_p_v_mean": float(ins[(ins["model"] == m) & (ins["arm"] == "Full")]["p_v_mean"].mean()),
            }
    if (output_dir / "f2_bias.parquet").is_file():
        fb = pd.read_parquet(output_dir / "f2_bias.parquet")
        e2_res["bias_curve"] = fb.groupby("alpha")[["accepted_prefix", "p_v_mean", "d_h_mean"]].mean().reset_index().to_dict("records")
    if (output_dir / "a2m_msd.parquet").is_file():
        am = pd.read_parquet(output_dir / "a2m_msd.parquet")
        ga = am.groupby(["sample_id", "arm"])["accepted_prefix"].mean()
        sys_s = sorted(am["sample_id"].unique().tolist())
        e2_res["MSD_d5_2x2"] = {
            "FM_minus_FF": _paired_bootstrap_ci(np.array([ga[(s, "FM")] - ga[(s, "FF")] for s in sys_s])),
            "MM_minus_FM": _paired_bootstrap_ci(np.array([ga[(s, "MM")] - ga[(s, "FM")] for s in sys_s])),
            "FM_minus_FV0": _paired_bootstrap_ci(np.array([ga[(s, "FM")] - ga[(s, "FV0")] for s in sys_s])),
            "interaction_2way": _paired_bootstrap_ci(np.array([(ga[(s, "MM")] - ga[(s, "FM")]) - (ga[(s, "MF")] - ga[(s, "FF")]) for s in sys_s])),
        }
    scorecard["E2"] = e2_res

    # --- E3: Text vs Visual (A5 + A4 int-K + A3 hist) ---
    e3_res: dict[str, Any] = {"A3_Bal_Recent32_minus_Uniform32_hist": _load_hist_bal_a3(hist_dir, sids)}
    if (output_dir / "f1_target.parquet").is_file():
        f1 = pd.read_parquet(output_dir / "f1_target.parquet")
        gf1 = f1.groupby(["sample_id", "variant"])["accepted_prefix"].mean()
        e3_res["A5_G_minus_S"] = _paired_bootstrap_ci(np.array([gf1[(s, "G")] - gf1[(s, "S")] for s in sids if (s, "G") in gf1 and (s, "S") in gf1]))
        e3_res["A5_G_minus_A"] = _paired_bootstrap_ci(np.array([gf1[(s, "G")] - gf1[(s, "A")] for s in sids if (s, "G") in gf1 and (s, "A") in gf1]))
        e3_res["A5_G_minus_N"] = _paired_bootstrap_ci(np.array([gf1[(s, "G")] - gf1[(s, "N")] for s in sids if (s, "G") in gf1 and (s, "N") in gf1]))
    if (output_dir / "f2_a4.parquet").is_file():
        a4 = pd.read_parquet(output_dir / "f2_a4.parquet")
        ga4 = a4.groupby(["sample_id", "iso_policy"])["accepted_prefix"].mean()
        e3_res["A4_TF512_minus_VH512_intK"] = _paired_bootstrap_ci(np.array([ga4[(s, "TextFirst")] - ga4[(s, "VisualHeavy")] for s in sids if (s, "TextFirst") in ga4 and (s, "VisualHeavy") in ga4]))
        if (output_dir / "f2_instr.parquet").is_file():
            ins = pd.read_parquet(output_dir / "f2_instr.parquet")
            gc_s = ins[(ins["model"] == "DFlash-Smatched") & (ins["arm"] == "Cut")].groupby("sample_id")["accepted_prefix"].mean()
            e3_res["A4_TF512_minus_Cut"] = _paired_bootstrap_ci(np.array([ga4[(s, "TextFirst")] - gc_s[s] for s in sids if (s, "TextFirst") in ga4 and s in gc_s]))
    scorecard["E3"] = e3_res

    # --- E4: B1 K=256 vs Static K256 ---
    e4_res: dict[str, Any] = {}
    if (output_dir / "f2_b1.parquet").is_file() and (output_dir / "f2_a1_25k.parquet").is_file():
        b1 = pd.read_parquet(output_dir / "f2_b1.parquet")
        a1 = pd.read_parquet(output_dir / "f2_a1_25k.parquet")
        for m in ("DFlash-Smatched", "DFlash-Bal"):
            gb = b1[b1["model"] == m].groupby(["sample_id", "arm"])["accepted_prefix"].mean()
            gk = a1[(a1["model"] == m) & (a1["arm"] == "K256")].groupby("sample_id")["accepted_prefix"].mean()
            e4_res[m] = {
                arm: _paired_bootstrap_ci(np.array([gb[(s, arm)] - gk[s] for s in sids if (s, arm) in gb and s in gk]))
                for arm in ("Random256", "L18AttnTop256", "MeanPool256")
            }
    scorecard["E4"] = e4_res

    # --- E5 & E6: F4-B2 / F4-B3 ---
    e5_res: dict[str, Any] = {}
    e6_res: dict[str, Any] = {}
    if (output_dir / "f4_b3_profile.jsonl").is_file():
        b3_raw = [json.loads(l) for l in (output_dir / "f4_b3_profile.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        b3 = pd.DataFrame(b3_raw)
        agg_spec: dict[str, tuple[str, str]] = {
            "ms_per_token": ("ms_per_token", "median"),
            "tau_effective": ("tau_effective", "mean"),
            "rounds_mean": ("rounds", "mean"),
            "decode_s": ("decode_s", "median"),
            "prefill_s": ("prefill_s", "median"),
            "spec_decode_s": ("speculative_decode_time_s", "median"),
            "target_prefill_s": ("target_prefill_time_s", "median"),
            "draft_s": ("draft_forward_time_s", "mean"),
            "tree_s": ("tree_build_time_s", "mean"),
            "mask_s": ("mask_build_time_s", "mean"),
            "verify_s": ("target_verifier_time_s", "mean"),
            "compact_s": ("path_compaction_time_s", "mean"),
            "exact_parity": ("exact_parity", "mean"),
        }
        present_agg = {k: v for k, v in agg_spec.items() if v[0] in b3.columns}
        arms_df = b3.groupby("arm", as_index=False).agg(**present_agg)
        spec_arms = arms_df[arms_df["arm"] != "AR"].copy()
        if not spec_arms.empty and "spec_decode_s" in spec_arms.columns and "rounds_mean" in spec_arms.columns:
            spec_arms["cost_per_round_ms"] = (spec_arms["spec_decode_s"] * 1000.0) / spec_arms["rounds_mean"].clip(lower=1e-6)
            best_idx = spec_arms["ms_per_token"].idxmin()
            tau_base = float(spec_arms.loc[best_idx, "tau_effective"])
            c_base = float(spec_arms.loc[best_idx, "cost_per_round_ms"])
            best_name = str(spec_arms.loc[best_idx, "arm"])
            spec_arms["tau_needed_5pct"] = (tau_base / 0.95) * (spec_arms["cost_per_round_ms"] / max(c_base, 1e-9))
            arms_df = arms_df.merge(spec_arms[["arm", "cost_per_round_ms", "tau_needed_5pct"]], on="arm", how="left")
            e6_res["fastest_g63_baseline"] = best_name
            e6_res["tau_base"] = tau_base
            e6_res["cost_per_round_ms_base"] = c_base
        e6_res["arms"] = arms_df.to_dict("records")
        if (output_dir / "f4_b2_tree.jsonl").is_file():
            all_b2_rows = [json.loads(l) for l in (output_dir / "f4_b2_tree.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            b2 = pd.DataFrame(all_b2_rows)
            # Merge Smatched G63 Full/Cut medians from B3
            b3_g63 = b3[b3["arm"].isin(["Full", "Cut"])].groupby(["sample_id", "arm"])["tau_effective"].median()
            b2_g = b2.groupby(["sample_id", "arm"])["tau_effective"].mean()
            sys_s = sorted(b2["sample_id"].unique().tolist())
            e5_res["Smatched_G63_vs_Linear16_interaction"] = _paired_bootstrap_ci(
                np.array([
                    (b3_g63[(s, "Cut")] - b3_g63[(s, "Full")]) - (b2_g[(s, "DFlash-Smatched_linear_Cut")] - b2_g[(s, "DFlash-Smatched_linear_Full")])
                    for s in sys_s
                ])
            )
            e5_res["Bal_G63_vs_Linear16_interaction"] = _paired_bootstrap_ci(
                np.array([
                    (b2_g[(s, "DFlash-Bal_G63_Cut")] - b2_g[(s, "DFlash-Bal_G63_Full")]) - (b2_g[(s, "DFlash-Bal_linear_Cut")] - b2_g[(s, "DFlash-Bal_linear_Full")])
                    for s in sys_s
                ])
            )
            # Depth-factorization breakdown (survival P(A>=d), conditional acc, pruned vs out-of-topk)
            depth_summary: dict[str, Any] = {}
            b3_fc_rows = [
                {**r, "arm": f"DFlash-Smatched_G63_{r['arm']}"}
                for r in b3_raw
                if r.get("arm") in ("Full", "Cut") and int(r.get("repeat", -1)) == 0
            ]
            by_arm_dd: dict[str, list[dict[str, Any]]] = {}
            for r in all_b2_rows + b3_fc_rows:
                dd = r.get("depth_diagnostics") or []
                by_arm_dd.setdefault(str(r["arm"]), []).extend(dd)
            for arm_k, dd_list in sorted(by_arm_dd.items()):
                if not dd_list:
                    continue
                n_r = len(dd_list)
                accs = np.array([int(d["accepted_depth"]) for d in dd_list], dtype=np.int32)
                surv = {f"d{d}": float((accs >= d).mean()) for d in range(1, 6)}
                cond = {}
                for d in range(1, 6):
                    prev_ok = int((accs >= (d - 1)).sum()) if d > 1 else n_r
                    cond[f"d{d}"] = float((accs >= d).sum() / max(1, prev_ok))
                causes = [str(d.get("reject_cause", "")) for d in dd_list]
                pruned_d25 = sum(
                    1 for d in dd_list
                    if d.get("reject_cause") == "in_topk_pruned_by_tree"
                    and d.get("first_reject_depth") in (2, 3, 4, 5)
                )
                ootk_d25 = sum(
                    1 for d in dd_list
                    if d.get("reject_cause") == "out_of_topk"
                    and d.get("first_reject_depth") in (2, 3, 4, 5)
                )
                depth_summary[arm_k] = {
                    "n_rounds": n_r,
                    "survival": surv,
                    "cond_acc": cond,
                    "pruned_rate_all": float(sum(c == "in_topk_pruned_by_tree" for c in causes) / n_r),
                    "out_of_topk_rate_all": float(sum(c == "out_of_topk" for c in causes) / n_r),
                    "d2_5_pruned_count": int(pruned_d25),
                    "d2_5_out_of_topk_count": int(ootk_d25),
                }
            e5_res["depth_factorization"] = depth_summary
    scorecard["E5"] = e5_res
    scorecard["E6"] = e6_res

    # --- E7: CPU 4-Tree OOF Router ---
    scorecard["E7"] = run_f2_b4_cpu(output_dir, sids, entries)

    # Save JSON + concise Markdown Scorecard
    (output_dir / "scorecard_e1_e7.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    lines = [
        "# Scorecard E1–E7 (FINAL v2.2 — R5 Decision Gate)",
        "",
        f"- **Cohort:** N={len(sids)} replay (4:3 + 16:9 48f landscape), N={len(cohort['systems_ids'])} systems (RTX 3090 exclusive)",
        "- **Bootstrap:** 10,000x video-paired, seed=20261219",
        "",
        "| Insight | Primary Metric | Value [95% CI] | Gate Threshold |",
        "|---|---|---|---|",
    ]
    if e1_res:
        lines.append(f"| E1 | LOBO MAE ratio (logK / %) | {e1_res.get('lobo_mae_ratio', float('nan')):.3f} | <= 0.80 |")
    if "DFlash-Smatched" in e2_res:
        mv = e2_res["DFlash-Smatched"]["Mask_minus_V0_Full"]
        lines.append(f"| E2 | Smatched Mask - V0_Full | {mv['mean']:+.3f} [{mv['ci_lo']:+.3f}, {mv['ci_hi']:+.3f}] | >= +0.10 |")
    if "A4_TF512_minus_VH512_intK" in e3_res:
        tv = e3_res["A4_TF512_minus_VH512_intK"]
        lines.append(f"| E3 | TF512 - VH512 (exact int-K) | {tv['mean']:+.3f} [{tv['ci_lo']:+.3f}, {tv['ci_hi']:+.3f}] | >= +0.05 |")
    if "DFlash-Smatched" in e4_res:
        mp = e4_res["DFlash-Smatched"]["MeanPool256"]
        l18 = e4_res["DFlash-Smatched"]["L18AttnTop256"]
        lines.append(f"| E4 | Smatched MeanPool256 / L18 vs Static K256 | MP {mp['mean']:+.3f} / L18 {l18['mean']:+.3f} | >= +0.05 |")
    if "Smatched_G63_vs_Linear16_interaction" in e5_res:
        si = e5_res["Smatched_G63_vs_Linear16_interaction"]
        lines.append(f"| E5 | Smatched I(G63 vs Lin16, Cut-Full) | {si['mean']:+.3f} [{si['ci_lo']:+.3f}, {si['ci_hi']:+.3f}] | >= +0.10 |")
    if e6_res.get("arms"):
        lines.append(f"| E6 | Table 1 profiling arms | {len(e6_res['arms'])} arms logged | Always keep |")
    if scorecard["E7"].get("status") == "ok":
        gr = scorecard["E7"]["pre_draft_only"]["g_router"]
        og = scorecard["E7"]["pre_draft_only"]["oracle_gain"]
        lines.append(f"| E7 | OOF G_router (oracle {og['mean']:+.3f}) | {gr['mean']:+.3f} [{gr['ci_lo']:+.3f}, {gr['ci_hi']:+.3f}] | >= +0.08 |")
    (output_dir / "scorecard_e1_e7.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return scorecard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r5"))
    args = parser.parse_args(argv)
    analyze_all(args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
