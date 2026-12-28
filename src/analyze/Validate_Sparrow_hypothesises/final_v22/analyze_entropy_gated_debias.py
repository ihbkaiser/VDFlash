"""Analyze Entropy-Gated vs Constant visual logit debiasing stratified by R5 d_t."""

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


def _load_dt_table(r5_dir: Path) -> tuple[pd.DataFrame, float]:
    f1 = pd.read_parquet(r5_dir / "f1_target.parquet")
    f1_s = f1[f1["variant"] == "S"].copy()
    f1_s["d_t_slot1"] = f1_s["d_t_slots"].apply(
        lambda x: float(x[0]) if x is not None and len(x) > 0 else np.nan
    )
    t1_df = f1_s[["sample_id", "anchor", "d_t_slot1"]].dropna().copy()
    t1_df["sample_id"] = t1_df["sample_id"].astype(str)
    t1_df["anchor"] = t1_df["anchor"].astype(int)
    thr_q80 = float(np.quantile(t1_df["d_t_slot1"], 0.80))
    return t1_df, thr_q80


def _paired_video_diff(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    seed: int,
) -> dict[str, Any]:
    va = df_a.groupby("sample_id")["accepted_prefix"].mean()
    vb = df_b.groupby("sample_id")["accepted_prefix"].mean()
    common = va.index.intersection(vb.index)
    pt, lo, hi = _paired_bootstrap_ci((va.loc[common] - vb.loc[common]).to_numpy(), seed=seed)
    return {
        "n_videos": int(len(common)),
        "mean": round(pt, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
    }


def _load_const_refs(
    model_key: str,
    r5_dir: Path,
    const_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[float, pd.DataFrame]]:
    r5_instr = pd.read_parquet(r5_dir / "f2_instr.parquet")
    if model_key == "dflash_bal":
        c_df = pd.read_parquet(const_dir / "dflash_bal.parquet")
        ref_full = r5_instr[(r5_instr["model"] == "DFlash-Bal") & (r5_instr["arm"] == "Full")].copy()
        ref_cut = c_df[c_df["arm"] == "Cut"].copy()
        const_by_alpha = {
            round(float(a), 2): c_df[(c_df["scope"] == "query_only") & (c_df["alpha"].round(2) == round(float(a), 2))].copy()
            for a in sorted(c_df[c_df["scope"] == "query_only"]["alpha"].dropna().unique())
        }
    else:
        f_bias = pd.read_parquet(r5_dir / "f2_bias.parquet")
        f_bias = f_bias[f_bias["model"] == "DFlash-Smatched"].copy()
        ref_full = r5_instr[(r5_instr["model"] == "DFlash-Smatched") & (r5_instr["arm"] == "Full")].copy()
        ref_cut = r5_instr[(r5_instr["model"] == "DFlash-Smatched") & (r5_instr["arm"] == "Cut")].copy()
        const_by_alpha = {
            round(float(a), 2): f_bias[f_bias["alpha"].round(2) == round(float(a), 2)].copy()
            for a in sorted(f_bias["alpha"].dropna().unique())
        }
    return ref_full, ref_cut, const_by_alpha


def _analyze_model(
    model_key: str,
    label: str,
    ent_path: Path,
    r5_dir: Path,
    const_dir: Path,
    t1_df: pd.DataFrame,
    thr_q80: float,
    base_seed: int,
) -> dict[str, Any]:
    ent_df = pd.read_parquet(ent_path)
    ent_df["sample_id"] = ent_df["sample_id"].astype(str)
    ent_df["anchor"] = ent_df["anchor"].astype(int)
    n_nan = int(ent_df["accepted_prefix"].isna().sum())
    assert n_nan == 0, f"{label}: found {n_nan} NaNs in accepted_prefix"

    ref_full, ref_cut, const_by_alpha = _load_const_refs(model_key, r5_dir, const_dir)
    for d in [ref_full, ref_cut, *const_by_alpha.values()]:
        d["sample_id"] = d["sample_id"].astype(str)
        d["anchor"] = d["anchor"].astype(int)

    new_full = ent_df[ent_df["arm"] == "Full"].copy()
    common_sids = set(new_full["sample_id"]).intersection(set(ref_full["sample_id"]))
    rf_m = float(ref_full[ref_full["sample_id"].isin(common_sids)]["accepted_prefix"].mean())
    nf_m = float(new_full[new_full["sample_id"].isin(common_sids)]["accepted_prefix"].mean())
    parity = {
        "n_common": len(common_sids),
        "r5_full": round(rf_m, 4),
        "new_full": round(nf_m, 4),
        "abs_diff": round(abs(nf_m - rf_m), 5),
        "ok": abs(nf_m - rf_m) <= 0.005,
    }

    slice_keys = {
        "All": None,
        "Top20_dt": t1_df[t1_df["d_t_slot1"] >= thr_q80][["sample_id", "anchor"]],
        "Bot80_dt": t1_df[t1_df["d_t_slot1"] < thr_q80][["sample_id", "anchor"]],
    }

    def _slice(df: pd.DataFrame, idx_df: pd.DataFrame | None) -> pd.DataFrame:
        return df if idx_df is None else df.merge(idx_df, on=["sample_id", "anchor"], how="inner")

    alphas = sorted(round(float(a), 2) for a in ent_df["alpha"].dropna().unique())
    slices_out: dict[str, Any] = {}

    for s_idx, (s_name, s_keys) in enumerate(slice_keys.items()):
        f_sub = _slice(new_full, s_keys)
        c_sub = _slice(ref_cut, s_keys)
        rows = []
        best_ent_a, best_ent_tau = None, -1.0
        best_con_a, best_con_tau = None, -1.0

        for a_i, al in enumerate(alphas):
            arm_name = "Full" if al == 0.0 else f"EntBias_{al:.2f}"
            e_sub = _slice(ent_df[ent_df["arm"] == arm_name], s_keys)
            con_sub = _slice(const_by_alpha[al], s_keys) if al in const_by_alpha else None
            e_tau = float(e_sub["accepted_prefix"].mean())
            con_tau = float(con_sub["accepted_prefix"].mean()) if con_sub is not None and len(con_sub) else None
            if al > 0.0 and e_tau > best_ent_tau:
                best_ent_tau, best_ent_a = e_tau, al
            if al > 0.0 and con_tau is not None and con_tau > best_con_tau:
                best_con_tau, best_con_a = con_tau, al

            row: dict[str, Any] = {
                "alpha": al,
                "arm": arm_name,
                "n_anchors": int(len(e_sub)),
                "ent_tau": round(e_tau, 4),
                "const_tau": round(con_tau, 4) if con_tau is not None else None,
                "d_ent_vs_full": _paired_video_diff(e_sub, f_sub, seed=base_seed + s_idx * 100 + a_i),
                "d_ent_vs_cut": _paired_video_diff(e_sub, c_sub, seed=base_seed + s_idx * 100 + 30 + a_i),
                "d_ent_vs_const": (
                    _paired_video_diff(e_sub, con_sub, seed=base_seed + s_idx * 100 + 60 + a_i)
                    if con_sub is not None and len(con_sub)
                    else None
                ),
                "h_vis_l0": round(float(e_sub["h_vis_l0"].mean()), 3),
                "h_vis_mean": round(float(e_sub["h_vis_mean"].mean()), 3),
                "k_eff_vis_l0": round(float(e_sub["k_eff_vis_l0"].mean()), 1),
                "k_eff_vis_mean": round(float(e_sub["k_eff_vis_mean"].mean()), 1),
                "delta_b_l0": round(float(e_sub["delta_b_l0"].mean()), 3),
                "delta_b_mean": round(float(e_sub["delta_b_mean"].mean()), 3),
                "frac_gated_zero_l0": round(float(e_sub["frac_gated_zero_l0"].mean()), 4),
                "frac_gated_zero_mean": round(float(e_sub["frac_gated_zero_mean"].mean()), 4),
                "p_v_l0": round(float(e_sub["p_v_l0"].mean()), 4),
                "p_v_mean": round(float(e_sub["p_v_mean"].mean()), 4),
                "d_h_mean": round(float(e_sub["d_h_mean"].mean()), 3),
            }
            rows.append(row)

        best_diff = None
        if best_ent_a is not None and best_con_a is not None:
            be_df = _slice(ent_df[ent_df["arm"] == f"EntBias_{best_ent_a:.2f}"], s_keys)
            bc_df = _slice(const_by_alpha[best_con_a], s_keys)
            best_diff = _paired_video_diff(be_df, bc_df, seed=base_seed + s_idx * 100 + 95)

        slices_out[s_name] = {
            "n_anchors": int(len(f_sub)),
            "full_tau": round(float(f_sub["accepted_prefix"].mean()), 4),
            "cut_tau": round(float(c_sub["accepted_prefix"].mean()), 4),
            "best_ent_alpha": best_ent_a,
            "best_ent_tau": round(best_ent_tau, 4) if best_ent_a is not None else None,
            "best_const_alpha": best_con_a,
            "best_const_tau": round(best_con_tau, 4) if best_con_a is not None else None,
            "d_best_ent_vs_best_const": best_diff,
            "rows": rows,
        }

    return {
        "model": label,
        "n_videos": int(ent_df["sample_id"].nunique()),
        "L_mean": round(float(ent_df.groupby("sample_id")["L_actual"].first().mean()), 1),
        "log_L_mean": round(float(np.log(ent_df.groupby("sample_id")["L_actual"].first()).mean()), 3),
        "parity": parity,
        "slices": slices_out,
    }


def _render_md(summary: dict[str, Any]) -> str:
    lines = [
        "# Entropy-Gated vs Constant Visual Logit Debiasing (VDC 25K)",
        "",
        "Formula: $\\Delta b(t, h) = -\\alpha \\max(0, H_{\\mathcal{V}}(t, h) - \\log K_0)$, $K_0 = 400$.",
        f"Canonical R5 Top-20% $d_t$ threshold (`slot 1`, Q80): `{summary['thr_q80_slot1']:.4f}`.",
        "",
        "## Parity Checks vs `results/final_v22_r5/`",
        "",
        "| Model | N common | R5 Full | New Full | |Diff| | Pass |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for mk, m in summary["models"].items():
        p = m["parity"]
        lines.append(
            f"| `{mk}` | {p['n_common']} | {p['r5_full']:.4f} | {p['new_full']:.4f} | {p['abs_diff']:.5f} | {'OK' if p['ok'] else 'FAIL'} |"
        )
    lines.append("")

    for mk, m in summary["models"].items():
        lines.append(f"## {mk} (N={m['n_videos']}, L_mean={m['L_mean']}, log(L)≈{m['log_L_mean']})")
        lines.append("")
        for s_name in ("All", "Top20_dt", "Bot80_dt"):
            sl = m["slices"][s_name]
            bdiff = sl["d_best_ent_vs_best_const"]
            bdiff_s = (
                f"`{bdiff['mean']:+.4f} [{bdiff['ci95'][0]:+.4f}, {bdiff['ci95'][1]:+.4f}]`"
                if bdiff
                else "—"
            )
            lines.extend(
                [
                    f"### Slice: `{s_name}` (`n_anchors={sl['n_anchors']}`, `Full={sl['full_tau']:.4f}`, `Cut={sl['cut_tau']:.4f}`, best Ent `α={sl['best_ent_alpha']}` vs best Const `α={sl['best_const_alpha']}` → {bdiff_s})",
                    "",
                    "| alpha | Ent tau | Const tau | Ent − Const [95% CI] | Ent − Full [95% CI] | H_V (L0/mean) | K_eff_vis (L0/mean) | delta_b mean | fgz (L0/mean) | p_V mean |",
                    "|---:|---:|---:|---|---|---:|---:|---:|---:|---:|",
                ]
            )
            for r in sl["rows"]:
                ct = "—" if r["const_tau"] is None else f"{r['const_tau']:.4f}"
                ec = (
                    "—"
                    if r["d_ent_vs_const"] is None
                    else f"{r['d_ent_vs_const']['mean']:+.4f} [{r['d_ent_vs_const']['ci95'][0]:+.4f}, {r['d_ent_vs_const']['ci95'][1]:+.4f}]"
                )
                ef = f"{r['d_ent_vs_full']['mean']:+.4f} [{r['d_ent_vs_full']['ci95'][0]:+.4f}, {r['d_ent_vs_full']['ci95'][1]:+.4f}]"
                lines.append(
                    f"| {r['alpha']:.2f} | {r['ent_tau']:.4f} | {ct} | {ec} | {ef} | "
                    f"{r['h_vis_l0']:.2f}/{r['h_vis_mean']:.2f} | {r['k_eff_vis_l0']:.0f}/{r['k_eff_vis_mean']:.0f} | "
                    f"{r['delta_b_mean']:+.3f} | {r['frac_gated_zero_l0']*100:.1f}%/{r['frac_gated_zero_mean']*100:.1f}% | "
                    f"{r['p_v_mean']*100:.1f}% |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/entropy_gated_debias_20261223"))
    parser.add_argument("--r5-dir", type=Path, default=Path("results/final_v22_r5"))
    parser.add_argument("--const-dir", type=Path, default=Path("results/logit_debias_cross_arch_20261223"))
    args = parser.parse_args(argv)

    out_dir = args.output_dir.resolve()
    r5_dir = args.r5_dir.resolve()
    const_dir = args.const_dir.resolve()
    t1_df, thr_q80 = _load_dt_table(r5_dir)

    summary: dict[str, Any] = {
        "thr_q80_slot1": round(thr_q80, 6),
        "models": {},
    }
    for i, (mkey, label) in enumerate((("dflash_bal", "DFlash-Bal"), ("dflash_smatched", "DFlash-Smatched"))):
        p = out_dir / f"{mkey}.parquet"
        if not p.is_file():
            continue
        summary["models"][label] = _analyze_model(
            mkey, label, p, r5_dir, const_dir, t1_df, thr_q80, base_seed=20261223 + i * 5000
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = _render_md(summary)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
