"""Plot 2D Visual x Text heatmaps, inverse-symmetry curves, interaction CIs, Iso-KV, and Free-Running figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_ORDER: tuple[str, ...] = (
    "DFlash-Bal",
    "DFlash-Smatched",
    "DFlash-E2",
    "DFlash-V10",
    "DSpark-Bal",
    "MSD-d1",
    "MSD-d3",
    "MSD-d5",
    "Sparrow-3B",
    "ViSpec-3B",
)

VISUAL_ORDER: tuple[str, ...] = (
    "V_100",
    "V_50",
    "V_25",
    "V_10",
    "V_05",
    "V_02",
    "V_01",
    "V_00",
    "V_IMGADPT",
    "V_NO_IMG",
)

TEXT_ORDER_PCT: tuple[str, ...] = ("T_P100", "T_P75", "T_P50", "T_P25", "T_P10", "T_P05")
TEXT_ORDER_FULL: tuple[str, ...] = (
    "T_P100",
    "T_P75",
    "T_P50",
    "T_P25",
    "T_P10",
    "T_P05",
    "T_R128",
    "T_R64",
    "T_R32",
    "T_R16",
    "T_R8",
    "T_R0",
    "T_NOPROMPT_FULLGEN",
    "T_NOPROMPT_R64",
    "T_SINK16_R16",
    "T_UNIFORM32",
    "T_RANDOM32",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _ordered(values: set[str] | list[str], preferred: tuple[str, ...]) -> list[str]:
    rank = {name: i for i, name in enumerate(preferred)}
    return sorted(set(values), key=lambda x: (rank.get(x, len(preferred)), x))


def _lookup_matrix(rows: list[dict[str, str]]) -> dict[tuple[str, int, str, str], dict[str, float]]:
    out: dict[tuple[str, int, str, str], dict[str, float]] = {}
    for r in rows:
        out[(r["model"], int(r["budget"]), r["visual_arm"], r["text_arm"])] = {
            "mean": float(r["tau_eff_mean"]),
            "low": float(r["ci95_low"]),
            "high": float(r["ci95_high"]),
            "hit1": float(r.get("hit_top1_mean", 0.0)),
            "jsd": float(r.get("jsd_bits_mean", 0.0)),
            "n": float(r["n_samples"]),
        }
    return out


def plot_heatmaps(
    matrix_rows: list[dict[str, str]],
    out_dir: Path,
    budget: int,
) -> Path | None:
    """Plot 2D Visual x Text delta-tau_eff heatmaps per model for a given visual budget."""
    b_rows = [r for r in matrix_rows if int(r["budget"]) == budget]
    if not b_rows:
        return None
    models = _ordered([r["model"] for r in b_rows], MODEL_ORDER)
    v_arms = _ordered([r["visual_arm"] for r in b_rows], VISUAL_ORDER)
    t_arms = _ordered([r["text_arm"] for r in b_rows], TEXT_ORDER_FULL)
    lookup = _lookup_matrix(b_rows)

    ncols = min(5, max(1, len(models)))
    nrows = (len(models) + ncols - 1) // ncols
    fig_w = max(14.0, 3.8 * ncols)
    fig_h = max(4.5, 3.6 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False, constrained_layout=True)

    vmin, vmax = -1.8, 1.8
    im = None
    for idx, model in enumerate(models):
        ax = axes[idx // ncols][idx % ncols]
        m_v = _ordered([r["visual_arm"] for r in b_rows if r["model"] == model], VISUAL_ORDER)
        m_t = _ordered([r["text_arm"] for r in b_rows if r["model"] == model], TEXT_ORDER_FULL)
        base_key = (model, budget, m_v[0], "T_P100") if m_v else None
        base_tau = lookup[base_key]["mean"] if base_key in lookup else 0.0

        delta_grid = np.full((len(m_v), len(m_t)), np.nan, dtype=float)
        raw_grid = np.full((len(m_v), len(m_t)), np.nan, dtype=float)
        for i, va in enumerate(m_v):
            for j, ta in enumerate(m_t):
                entry = lookup.get((model, budget, va, ta))
                if entry is not None:
                    raw_grid[i, j] = entry["mean"]
                    delta_grid[i, j] = entry["mean"] - base_tau

        im = ax.imshow(delta_grid, cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_title(f"{model} (base={base_tau:.2f})", fontsize=9, fontweight="bold")
        ax.set_yticks(range(len(m_v)))
        ax.set_yticklabels(m_v, fontsize=7)
        ax.set_xticks(range(len(m_t)))
        ax.set_xticklabels(m_t, rotation=55, ha="right", fontsize=6)

        for i in range(len(m_v)):
            for j in range(len(m_t)):
                if not np.isnan(raw_grid[i, j]):
                    dval = delta_grid[i, j]
                    color = "white" if abs(dval) > 1.0 else "black"
                    ax.text(j, i, f"{raw_grid[i, j]:.2f}", ha="center", va="center", fontsize=5.2, color=color)

    for idx in range(len(models), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
        cbar.set_label(r"$\Delta \tau_{\mathrm{eff}}$ vs baseline $(V_{\max}, T_{P100})$", fontsize=9)
    fig.suptitle(f"2D Visual x Text Retention Surface (Budget = {budget} visual tokens)", fontsize=12, fontweight="bold")
    out_path = out_dir / f"fig1_heatmap_b{budget}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_inverse_symmetry_marginals(
    matrix_rows: list[dict[str, str]],
    out_dir: Path,
    budget: int,
) -> Path | None:
    """Plot EXP2 (Text-cut at fixed V) vs EXP3 (Visual-cut at fixed T) marginal slopes side-by-side."""
    b_rows = [r for r in matrix_rows if int(r["budget"]) == budget]
    if not b_rows:
        return None
    models = _ordered([r["model"] for r in b_rows], MODEL_ORDER)
    lookup = _lookup_matrix(b_rows)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(models), 10)))

    fig, (ax_t, ax_v) = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)

    # Left: Text-cut slope (V_100 fixed, T_P100 -> T_P05)
    t_axis = list(TEXT_ORDER_PCT)
    x_t = np.arange(len(t_axis))
    for m_idx, model in enumerate(models):
        v_anchor = "V_IMGADPT" if (model, budget, "V_IMGADPT", "T_P100") in lookup else "V_100"
        base = lookup.get((model, budget, v_anchor, "T_P100"))
        if base is None:
            continue
        ys, yerr_l, yerr_h, xs = [], [], [], []
        for xi, ta in enumerate(t_axis):
            e = lookup.get((model, budget, v_anchor, ta))
            if e is None:
                continue
            xs.append(xi)
            ys.append(e["mean"] - base["mean"])
            yerr_l.append(max(0.0, e["mean"] - e["low"]))
            yerr_h.append(max(0.0, e["high"] - e["mean"]))
        if xs:
            ax_t.errorbar(xs, ys, yerr=[yerr_l, yerr_h], marker="o", lw=1.8, capsize=3, color=colors[m_idx], label=model)

    ax_t.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax_t.set_xticks(x_t)
    ax_t.set_xticklabels(t_axis)
    ax_t.set_ylabel(r"$\Delta \tau_{\mathrm{eff}}$ vs $(V_{\max}, T_{P100})$")
    ax_t.set_xlabel("Text Retention Level (at Full Visual)")
    ax_t.set_title("Text Cut (EXP2-Matched): Suffix Collapse Test", fontweight="bold")
    ax_t.grid(alpha=0.25)

    # Right: Visual-cut slope (T_P100 fixed, V_100 -> V_00; ViSpec mapped V_IMGADPT->V_100, V_NO_IMG->V_00)
    v_axis = [v for v in VISUAL_ORDER if v not in ("V_IMGADPT", "V_NO_IMG")]
    x_v = np.arange(len(v_axis))
    for m_idx, model in enumerate(models):
        v_map = {"V_100": "V_IMGADPT", "V_00": "V_NO_IMG"} if (model, budget, "V_IMGADPT", "T_P100") in lookup else {}
        base = lookup.get((model, budget, v_map.get("V_100", "V_100"), "T_P100"))
        if base is None:
            continue
        ys, yerr_l, yerr_h, xs = [], [], [], []
        for xi, va in enumerate(v_axis):
            e = lookup.get((model, budget, v_map.get(va, va), "T_P100"))
            if e is None:
                continue
            xs.append(xi)
            ys.append(e["mean"] - base["mean"])
            yerr_l.append(max(0.0, e["mean"] - e["low"]))
            yerr_h.append(max(0.0, e["high"] - e["mean"]))
        if xs:
            ax_v.errorbar(xs, ys, yerr=[yerr_l, yerr_h], marker="s", lw=1.8, capsize=3, color=colors[m_idx], label=model)

    ax_v.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax_v.set_xticks(x_v)
    ax_v.set_xticklabels(v_axis)
    ax_v.set_ylabel(r"$\Delta \tau_{\mathrm{eff}}$ vs $(V_{100}, T_{P100})$")
    ax_v.set_xlabel("Visual Retention Level (at Full Text)")
    ax_v.set_title("Visual Cut (EXP3-Matched): Visual Pruning Effect", fontweight="bold")
    ax_v.grid(alpha=0.25)
    ax_v.legend(loc="best", fontsize=7.5, ncol=2)

    fig.suptitle(f"EXP2 vs EXP3 Inverse Symmetry Across Models (Budget = {budget})", fontsize=12, fontweight="bold")
    out_path = out_dir / f"fig2_inverse_symmetry_b{budget}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_interaction_and_roles(
    interaction_rows: list[dict[str, str]],
    role_rows: list[dict[str, str]],
    out_dir: Path,
    budget: int,
) -> Path | None:
    """Plot 2x2 Visual x Text interaction CIs and Token-Role hit@1 sensitivity."""
    inter_b = [r for r in interaction_rows if int(r["budget"]) == budget and r["v_cut"] in ("V_00", "V_NO_IMG") and r["t_cut"] in ("T_P10", "T_R16")]
    role_b = [r for r in role_rows if int(r["budget"]) == budget]
    if not inter_b and not role_b:
        return None

    fig, (ax_i, ax_r) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    if inter_b:
        inter_models = _ordered([r["model"] for r in inter_b], MODEL_ORDER)
        y_pos = np.arange(len(inter_models))
        for offset, t_cut, col, marker in ((-0.15, "T_P10", "#1f77b4", "o"), (0.15, "T_R16", "#d62728", "^")):
            sub = {r["model"]: r for r in inter_b if r["t_cut"] == t_cut}
            xs, ys, xl, xh = [], [], [], []
            for yi, m in enumerate(inter_models):
                if m in sub:
                    r = sub[m]
                    val = float(r["interaction_mean"])
                    lo = float(r["ci95_low"])
                    hi = float(r["ci95_high"])
                    ys.append(yi + offset)
                    xs.append(val)
                    xl.append(max(0.0, val - lo))
                    xh.append(max(0.0, hi - val))
            if xs:
                ax_i.errorbar(xs, ys, xerr=[xl, xh], fmt=marker, color=col, capsize=3, label=f"V_00 x {t_cut}")
        ax_i.axvline(0.0, color="black", ls="--", lw=1.0)
        ax_i.set_yticks(y_pos)
        ax_i.set_yticklabels(inter_models, fontsize=8)
        ax_i.invert_yaxis()
        ax_i.set_xlabel("Interaction $\\Delta\\Delta\\tau$ (95% Bootstrap CI)")
        ax_i.set_title("2x2 Visual x Text Interaction Contrast", fontweight="bold")
        ax_i.grid(alpha=0.25)
        ax_i.legend(loc="best", fontsize=8)
    else:
        ax_i.text(0.5, 0.5, "No Interaction Data", ha="center", va="center")

    if role_b:
        # Compare hit@1 for (V_100, T_P100), (V_00, T_P100), (V_100, T_P10) aggregated by role
        arm_targets = [
            ("V_100", "T_P100", "Full (V100, TP100)", "#2ca02c"),
            ("V_00", "T_P100", "Visual Cut (V00, TP100)", "#ff7f0e"),
            ("V_100", "T_P10", "Text Cut (V100, TP10)", "#d62728"),
        ]
        roles = sorted({r["token_role"] for r in role_b})
        x = np.arange(len(roles))
        width = 0.25
        for idx, (va, ta, label, col) in enumerate(arm_targets):
            vals = []
            for role in roles:
                hits, pos = 0.0, 0.0
                for r in role_b:
                    if r["visual_arm"] == va and r["text_arm"] == ta and r["token_role"] == role:
                        p = float(r["positions"])
                        pos += p
                        hits += p * float(r["hit_top1"])
                vals.append((hits / pos) if pos > 0 else 0.0)
            ax_r.bar(x + (idx - 1) * width, vals, width=width, color=col, label=label)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels(roles, rotation=20, ha="right", fontsize=8)
        ax_r.set_ylabel("Weighted Top-1 Agreement")
        ax_r.set_title("Token-Role Hit@1 Under Visual vs Text Cut", fontweight="bold")
        ax_r.grid(axis="y", alpha=0.25)
        ax_r.legend(loc="best", fontsize=8)
    else:
        ax_r.text(0.5, 0.5, "No Token-Role Data", ha="center", va="center")

    fig.suptitle(f"Channel Asymmetry Mechanism Diagnostics (Budget = {budget})", fontsize=12, fontweight="bold")
    out_path = out_dir / f"fig3_interaction_roles_b{budget}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_iso_kv_and_free_running(
    iso_rows: list[dict[str, str]],
    fr_rows: list[dict[str, str]],
    out_dir: Path,
    budget: int,
) -> Path | None:
    """Plot Iso-KV Pareto allocation and Stage 2 Free-Running verification."""
    iso_b = [r for r in iso_rows if int(r["budget"]) == budget]
    fr_b = [r for r in fr_rows if int(r["budget"]) == budget]
    if not iso_b and not fr_b:
        return None

    fig, (ax_iso, ax_fr) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    if iso_b:
        # Compare TextFirst - VisualHeavy across models at iso_budget=512 (or mean across budgets)
        models = _ordered([r["model"] for r in iso_b], MODEL_ORDER)
        policies = ["TextFirst", "Balanced", "VisualHeavy", "TextOnly"]
        iso_target_b = 512 if any(int(r["iso_budget"]) == 512 for r in iso_b) else int(iso_b[0]["iso_budget"])
        sub_b = {(r["model"], r["iso_policy"]): r for r in iso_b if int(r["iso_budget"]) == iso_target_b}
        x = np.arange(len(models))
        width = 0.2
        pal = {"TextFirst": "#1f77b4", "Balanced": "#2ca02c", "VisualHeavy": "#ff7f0e", "TextOnly": "#9467bd"}
        for pidx, pol in enumerate(policies):
            ys = [float(sub_b[(m, pol)]["tau_eff_mean"]) if (m, pol) in sub_b else 0.0 for m in models]
            ax_iso.bar(x + (pidx - 1.5) * width, ys, width=width, color=pal[pol], label=pol)
        ax_iso.set_xticks(x)
        ax_iso.set_xticklabels(models, rotation=35, ha="right", fontsize=8)
        ax_iso.set_ylabel(r"$\tau_{\mathrm{eff}}$")
        ax_iso.set_title(f"Iso-KV Allocation (KV Budget = {iso_target_b} tokens)", fontweight="bold")
        ax_iso.grid(axis="y", alpha=0.25)
        ax_iso.legend(loc="best", fontsize=8)
    else:
        ax_iso.text(0.5, 0.5, "No Iso-KV Data", ha="center", va="center")

    if fr_b:
        models = _ordered([r["model"] for r in fr_b], MODEL_ORDER)
        arms = sorted({r["arm"] for r in fr_b})
        sub_f = {(r["model"], r["arm"]): r for r in fr_b}
        x = np.arange(len(models))
        width = 0.8 / max(1, len(arms))
        for aidx, arm in enumerate(arms):
            ys = [float(sub_f[(m, arm)]["tau_eff_mean"]) if (m, arm) in sub_f else 0.0 for m in models]
            ax_fr.bar(x + (aidx - (len(arms) - 1) / 2.0) * width, ys, width=width, label=arm)
        ax_fr.set_xticks(x)
        ax_fr.set_xticklabels(models, rotation=25, ha="right", fontsize=8)
        ax_fr.set_ylabel(r"Free-Running $\tau_{\mathrm{eff}}$")
        ax_fr.set_title("Stage 2 Free-Running Verification (vdflash_fa)", fontweight="bold")
        ax_fr.grid(axis="y", alpha=0.25)
        ax_fr.legend(loc="best", fontsize=7)
    else:
        ax_fr.text(0.5, 0.5, "No Free-Running Data", ha="center", va="center")

    fig.suptitle(f"Iso-KV Pareto & Free-Running Verification (Visual Budget = {budget})", fontsize=12, fontweight="bold")
    out_path = out_dir / f"fig4_isokv_freerunning_b{budget}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def generate_all_plots(run_dir: Path) -> dict[str, Any]:
    """Read Stage 3 CSV summaries from <run_dir>/analysis and emit PNG figures into <run_dir>/analysis/plots."""
    analysis_dir = run_dir / "analysis"
    plots_dir = analysis_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    matrix_rows = _read_csv(analysis_dir / "cross_matrix_summary.csv")
    interaction_rows = _read_csv(analysis_dir / "interaction_ci.csv")
    iso_rows = _read_csv(analysis_dir / "iso_kv_pareto.csv")
    role_rows = _read_csv(analysis_dir / "token_role_cross_breakdown.csv")
    fr_rows = _read_csv(analysis_dir / "free_running_summary.csv")

    budgets = sorted({int(r["budget"]) for r in matrix_rows} | {int(r["budget"]) for r in fr_rows})
    generated: list[str] = []
    for b in budgets:
        for fig_path in (
            plot_heatmaps(matrix_rows, plots_dir, b),
            plot_inverse_symmetry_marginals(matrix_rows, plots_dir, b),
            plot_interaction_and_roles(interaction_rows, role_rows, plots_dir, b),
            plot_iso_kv_and_free_running(iso_rows, fr_rows, plots_dir, b),
        ):
            if fig_path is not None:
                generated.append(str(fig_path))

    manifest = {"plots_dir": str(plots_dir), "budgets": budgets, "files": generated}
    (plots_dir / "plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    res = generate_all_plots(args.run_dir.resolve())
    print(f"[vt-cross-plot] {json.dumps(res)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
