"""Analyze cross-architecture visual logit debiasing results (+ R5 DFlash-Smatched reference)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 20261223,
) -> tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean_pt = float(arr.mean())
    if arr.size == 1:
        return mean_pt, mean_pt, mean_pt
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return mean_pt, float(lo), float(hi)


def _video_means(df: pd.DataFrame, arm_col: str, arm_val: str) -> pd.Series:
    sub = df[df[arm_col] == arm_val]
    return sub.groupby("sample_id")["accepted_prefix"].mean()


def _summarize_model_df(
    df: pd.DataFrame,
    *,
    model_key: str,
    full_arm: str,
    cut_arm: str,
    fm_arm: str | None,
    expected_n: int,
    seed: int,
) -> dict[str, Any]:
    sids = sorted(df["sample_id"].astype(str).unique().tolist())
    n_nan = int(df["accepted_prefix"].isna().sum())
    assert n_nan == 0, f"{model_key}: found {n_nan} NaNs in accepted_prefix"

    vm_full = _video_means(df, "arm", full_arm)
    vm_cut = _video_means(df, "arm", cut_arm)
    vm_fm = _video_means(df, "arm", fm_arm) if fm_arm is not None else None

    full_anchor = float(df[df["arm"] == full_arm]["accepted_prefix"].mean())
    cut_anchor = float(df[df["arm"] == cut_arm]["accepted_prefix"].mean())
    fm_anchor = float(df[df["arm"] == fm_arm]["accepted_prefix"].mean()) if fm_arm is not None else None

    denom_cut = cut_anchor - full_anchor
    denom_fm = (fm_anchor - full_anchor) if fm_anchor is not None else None

    arm_order = []
    for a in df["arm"].unique().tolist():
        sub = df[df["arm"] == a]
        scope = str(sub["scope"].iloc[0])
        alpha_v = float(sub["alpha"].iloc[0]) if pd.notna(sub["alpha"].iloc[0]) else float("nan")
        arm_order.append((scope, alpha_v if np.isfinite(alpha_v) else 999.0, a))
    # Sort: ref first, then query_only by alpha, then cache_and_query by alpha
    scope_rank = {"ref": 0, "query_only": 1, "cache_and_query": 2}
    arm_order.sort(key=lambda t: (scope_rank.get(t[0], 9), t[1], t[2]))

    rows_out: list[dict[str, Any]] = []
    for idx_a, (scope, _al_sort, arm) in enumerate(arm_order):
        sub = df[df["arm"] == arm]
        tau_anchor = float(sub["accepted_prefix"].mean())
        vm = sub.groupby("sample_id")["accepted_prefix"].mean()
        tau_video = float(vm.mean())
        common_f = vm.index.intersection(vm_full.index)
        common_c = vm.index.intersection(vm_cut.index)
        d_full, d_full_lo, d_full_hi = _paired_bootstrap_ci(
            (vm.loc[common_f] - vm_full.loc[common_f]).to_numpy(), seed=seed + idx_a
        )
        d_cut, d_cut_lo, d_cut_hi = _paired_bootstrap_ci(
            (vm.loc[common_c] - vm_cut.loc[common_c]).to_numpy(), seed=seed + 100 + idx_a
        )
        rec_cut = ((tau_anchor - full_anchor) / denom_cut * 100.0) if abs(denom_cut) > 1e-9 else float("nan")
        rec_fm = (
            ((tau_anchor - full_anchor) / denom_fm * 100.0)
            if (denom_fm is not None and abs(denom_fm) > 1e-9)
            else float("nan")
        )
        def _nanmean(col: str) -> float | None:
            if col not in sub.columns:
                return None
            vals = pd.to_numeric(sub[col], errors="coerce").dropna()
            return float(vals.mean()) if len(vals) else None

        alpha_val = sub["alpha"].iloc[0]
        rows_out.append(
            {
                "scope": scope,
                "arm": arm,
                "alpha": (float(alpha_val) if pd.notna(alpha_val) and np.isfinite(float(alpha_val)) else None),
                "n_anchors": int(len(sub)),
                "tau_anchor": round(tau_anchor, 4),
                "tau_video": round(tau_video, 4),
                "d_vs_full": round(d_full, 4),
                "d_vs_full_ci95": [round(d_full_lo, 4), round(d_full_hi, 4)],
                "d_vs_cut": round(d_cut, 4),
                "d_vs_cut_ci95": [round(d_cut_lo, 4), round(d_cut_hi, 4)],
                "recovery_vs_cut_pct": round(rec_cut, 1) if np.isfinite(rec_cut) else None,
                "recovery_vs_fm_pct": round(rec_fm, 1) if np.isfinite(rec_fm) else None,
                "p_v_l0": round(_nanmean("p_v_l0"), 4) if _nanmean("p_v_l0") is not None else None,
                "p_v_mean": round(_nanmean("p_v_mean"), 4) if _nanmean("p_v_mean") is not None else None,
                "p_v_last": round(_nanmean("p_v_last"), 4) if _nanmean("p_v_last") is not None else None,
                "d_h_l0": round(_nanmean("d_h_l0"), 3) if _nanmean("d_h_l0") is not None else None,
                "d_h_mean": round(_nanmean("d_h_mean"), 3) if _nanmean("d_h_mean") is not None else None,
            }
        )

    return {
        "model_key": model_key,
        "n_videos": len(sids),
        "expected_n": expected_n,
        "complete": len(sids) == expected_n,
        "budget": int(df["budget"].iloc[0]),
        "layers": int(df["layers"].iloc[0]),
        "target_scale": str(df["target_scale"].iloc[0]),
        "full_arm": full_arm,
        "cut_arm": cut_arm,
        "fm_arm": fm_arm,
        "arms": rows_out,
    }


def _load_r5_smatched_ref(r5_dir: Path) -> pd.DataFrame:
    f_instr = pd.read_parquet(r5_dir / "f2_instr.parquet")
    f_instr = f_instr[f_instr["model"] == "DFlash-Smatched"].copy()
    f_bias = pd.read_parquet(r5_dir / "f2_bias.parquet")
    f_bias = f_bias[f_bias["model"] == "DFlash-Smatched"].copy()

    parts = []
    for arm_n, new_n in (("Full", "Full"), ("Cut", "Cut")):
        sub = f_instr[f_instr["arm"] == arm_n].copy()
        sub["scope"] = "ref"
        sub["arm"] = new_n
        sub["alpha"] = 0.0 if arm_n == "Full" else float("nan")
        sub["layers"] = 3
        sub["target_scale"] = "3B"
        parts.append(sub)
    fb = f_bias.copy()
    fb["scope"] = "query_only"
    fb["arm"] = fb["alpha"].map(lambda a: f"Bias_{float(a):.2f}")
    fb["layers"] = 3
    fb["target_scale"] = "3B"
    parts.append(fb)
    return pd.concat(parts, ignore_index=True)


def _parity_checks(out_dir: Path, r5_dir: Path) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    f_instr = pd.read_parquet(r5_dir / "f2_instr.parquet")
    bal_ref = f_instr[f_instr["model"] == "DFlash-Bal"]
    bal_p = out_dir / "dflash_bal.parquet"
    if bal_p.is_file():
        bal_new = pd.read_parquet(bal_p)
        common_sids = set(bal_new["sample_id"]).intersection(set(bal_ref["sample_id"]))
        for arm in ("Full", "Cut"):
            r_v = float(bal_ref[(bal_ref["sample_id"].isin(common_sids)) & (bal_ref["arm"] == arm)]["accepted_prefix"].mean())
            n_v = float(bal_new[(bal_new["sample_id"].isin(common_sids)) & (bal_new["arm"] == arm)]["accepted_prefix"].mean())
            checks[f"DFlash-Bal_{arm}"] = {
                "n_common": len(common_sids),
                "r5": round(r_v, 4),
                "new": round(n_v, 4),
                "abs_diff": round(abs(n_v - r_v), 5),
                "ok": abs(n_v - r_v) <= 0.005,
            }

    msd_ref = pd.read_parquet(r5_dir / "a2m_msd.parquet")
    d5_p = out_dir / "msd_d5.parquet"
    if d5_p.is_file():
        d5_new = pd.read_parquet(d5_p)
        common_sids = set(d5_new["sample_id"]).intersection(set(msd_ref["sample_id"]))
        for arm in ("FF", "FV0", "FM", "MF", "MM"):
            r_v = float(msd_ref[(msd_ref["sample_id"].isin(common_sids)) & (msd_ref["arm"] == arm)]["accepted_prefix"].mean())
            n_v = float(d5_new[(d5_new["sample_id"].isin(common_sids)) & (d5_new["arm"] == arm)]["accepted_prefix"].mean())
            checks[f"MSD-d5_{arm}"] = {
                "n_common": len(common_sids),
                "r5": round(r_v, 4),
                "new": round(n_v, 4),
                "abs_diff": round(abs(n_v - r_v), 5),
                "ok": abs(n_v - r_v) <= 0.005,
            }
    return checks


def _render_md(summary: dict[str, Any]) -> str:
    lines = [
        "# Cross-Architecture Visual Logit Debiasing Summary",
        "",
        f"Formula: $\\Delta b = -\\alpha \\log(K / K_0)$, $K_0 = 400$ (VDC).",
        "",
        "## Parity Checks vs `results/final_v22_r5/`",
        "",
        "| Check | N common | R5 | New | |Diff| | Pass |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for k, v in summary["parity_checks"].items():
        lines.append(
            f"| `{k}` | {v['n_common']} | {v['r5']:.4f} | {v['new']:.4f} | {v['abs_diff']:.5f} | {'OK' if v['ok'] else 'FAIL'} |"
        )
    lines.append("")

    for mkey, m in summary["models"].items():
        lines.extend(
            [
                f"## {mkey} ({m['layers']}L, Target {m['target_scale']}, B={m['budget']}, N={m['n_videos']}/{m['expected_n']})",
                "",
                "| Scope | Arm | alpha | tau (anchor) | tau (video) | d vs Full [95% CI] | Rec vs Cut/MM (%) | Rec vs FM (%) | p_V L0 | p_V mean | D_h mean |",
                "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in m["arms"]:
            al_s = "—" if r["alpha"] is None else f"{r['alpha']:.2f}"
            rc_s = "—" if r["recovery_vs_cut_pct"] is None else f"{r['recovery_vs_cut_pct']:.1f}%"
            rf_s = "—" if r["recovery_vs_fm_pct"] is None else f"{r['recovery_vs_fm_pct']:.1f}%"
            pl0_s = "—" if r["p_v_l0"] is None else f"{r['p_v_l0']*100:.1f}%"
            pm_s = "—" if r["p_v_mean"] is None else f"{r['p_v_mean']*100:.1f}%"
            dh_s = "—" if r["d_h_mean"] is None else f"{r['d_h_mean']:+.3f}"
            ci = r["d_vs_full_ci95"]
            lines.append(
                f"| `{r['scope']}` | `{r['arm']}` | {al_s} | {r['tau_anchor']:.4f} | {r['tau_video']:.4f} | "
                f"{r['d_vs_full']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {rc_s} | {rf_s} | {pl0_s} | {pm_s} | {dh_s} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/logit_debias_cross_arch_20261223"),
    )
    parser.add_argument(
        "--r5-dir",
        type=Path,
        default=Path("results/final_v22_r5"),
    )
    args = parser.parse_args(argv)
    out_dir = args.output_dir.resolve()
    r5_dir = args.r5_dir.resolve()

    summary: dict[str, Any] = {
        "parity_checks": _parity_checks(out_dir, r5_dir),
        "models": {},
    }

    # Reference DFlash-Smatched from R5
    ref_df = _load_r5_smatched_ref(r5_dir)
    summary["models"]["DFlash-Smatched (R5 ref)"] = _summarize_model_df(
        ref_df, model_key="DFlash-Smatched", full_arm="Full", cut_arm="Cut", fm_arm=None, expected_n=25, seed=20261223
    )

    specs = (
        ("dflash_bal", "DFlash-Bal", "Full", "Cut", None, 25),
        ("msd_d1", "MSD-d1", "FF", "FM", "FM", 10),
        ("msd_d3", "MSD-d3", "FF", "MM", "FM", 10),
        ("msd_d5", "MSD-d5", "FF", "MM", "FM", 10),
        ("msd_7b", "MSD-7B", "FF", "FM", "FM", 10),
    )
    for i, (fname, label, full_a, cut_a, fm_a, exp_n) in enumerate(specs):
        p = out_dir / f"{fname}.parquet"
        if not p.is_file():
            continue
        df = pd.read_parquet(p)
        summary["models"][label] = _summarize_model_df(
            df,
            model_key=label,
            full_arm=full_a,
            cut_arm=cut_a,
            fm_arm=fm_a,
            expected_n=exp_n,
            seed=20261223 + (i + 1) * 1000,
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = _render_md(summary)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
