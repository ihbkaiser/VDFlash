"""Build consolidated MSD Depth-Sweep (Depth 1 vs 3 vs 5) diagnostic report."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.report_msd_sparrow_diagnostics import (
    BUDGETS,
    SWEEP_ARMS,
    _attn_metric,
    _bootstrap_ci,
    _compute_free_slot_and_iter_stats,
    _extract_arm_metrics,
    _fmt_est,
    _load_heldout_quality,
    _paired_arm_contrast,
    _read_jsonl,
    _save_fig,
    _strip_arm_prefix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HELDOUT_DATASETS = ("videochair", "vidhalluc", "mvbench")
FA_BUDGETS = (13000, 25000)


@dataclass(frozen=True)
class CheckpointSpec:
    """Metadata and storage mapping for one MSD depth checkpoint."""

    key: str
    label: str
    short: str
    depth: int
    rope_mode: str
    global_step: int | str | None
    arm_prefix: str
    color: str
    marker: str
    linestyle: str


DEFAULT_SPECS: tuple[CheckpointSpec, ...] = (
    CheckpointSpec(
        key="msd_d1",
        label="MSD-d1 (1L, 1D-RoPE)",
        short="MSD-d1",
        depth=1,
        rope_mode="1d",
        global_step=None,
        arm_prefix="MSD_",
        color="#d62728",
        marker="o",
        linestyle="--",
    ),
    CheckpointSpec(
        key="msd_d3",
        label="MSD-d3 (3L, M-RoPE, 80k)",
        short="MSD-d3",
        depth=3,
        rope_mode="mrope",
        global_step=80000,
        arm_prefix="D3_",
        color="#1f77b4",
        marker="s",
        linestyle="-",
    ),
    CheckpointSpec(
        key="msd_d5",
        label="MSD-d5 (5L, M-RoPE, 48k)",
        short="MSD-d5",
        depth=5,
        rope_mode="mrope",
        global_step=48000,
        arm_prefix="D5_",
        color="#2ca02c",
        marker="^",
        linestyle="-",
    ),
)


SPECS_20261217: tuple[CheckpointSpec, ...] = (
    CheckpointSpec(
        key="msd_d1",
        label="MSD-d1 (1L, 1D-RoPE, ep40)",
        short="MSD-d1",
        depth=1,
        rope_mode="1d",
        global_step="epoch 40",
        arm_prefix="MSD_",
        color="#d62728",
        marker="o",
        linestyle="--",
    ),
    CheckpointSpec(
        key="msd_d3",
        label="MSD-d3 (3L, 1D-RoPE, ep40)",
        short="MSD-d3",
        depth=3,
        rope_mode="1d",
        global_step="epoch 40",
        arm_prefix="D3_",
        color="#1f77b4",
        marker="s",
        linestyle="-",
    ),
    CheckpointSpec(
        key="msd_d5",
        label="MSD-d5 (5L, 1D-RoPE, ep40)",
        short="MSD-d5",
        depth=5,
        rope_mode="1d",
        global_step="epoch 40",
        arm_prefix="D5_",
        color="#2ca02c",
        marker="^",
        linestyle="-",
    ),
)

PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "20261216": {
        "specs": DEFAULT_SPECS,
        "d1_root": REPO_ROOT / "results/checkpoint_diagnostics_20261208/shared",
        "d3d5_root": REPO_ROOT / "results/checkpoint_diagnostics_msd_d3_d5_20261216/shared",
        "report_dir": REPO_ROOT / "markdown/Baocao_Tong_Hop_MSD_Depth1_3_5_20261216",
    },
    "20261217": {
        "specs": SPECS_20261217,
        "d1_root": REPO_ROOT / "results/checkpoint_diagnostics_20261208/shared",
        "d3d5_root": REPO_ROOT / "results/checkpoint_diagnostics_msd_d3_d5_20261217/shared",
        "report_dir": REPO_ROOT / "markdown/Baocao_Tong_Hop_MSD_Depth1_3_5_20261217",
    },
}


def _gpu_short(gpu: str | None) -> str:
    if not gpu:
        return "N/D"
    if "3090" in gpu:
        return "RTX 3090"
    if "A4000" in gpu:
        return "RTX A4000"
    if "L4" in gpu:
        return "L4"
    return gpu


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _root_for(spec: CheckpointSpec, d1_root: Path, d3d5_root: Path) -> Path:
    return d1_root if spec.key == "msd_d1" else d3d5_root


def _mean_ci(values: list[float]) -> dict[str, Any]:
    return _bootstrap_ci([float(v) for v in values if v is not None])


def _collect_vdc_data(
    specs: tuple[CheckpointSpec, ...],
    d1_root: Path,
    d3d5_root: Path,
) -> tuple[dict[tuple[str, str, int, str], dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect Group 1A (SDPA) and 1A-FA metrics, paired contrasts, and S1/S2 stats."""
    metrics_map: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    slot_rows: list[dict[str, Any]] = []

    jobs: list[tuple[str, int, tuple[str, ...]]] = [
        ("sdpa", b, SWEEP_ARMS) for b in BUDGETS
    ] + [("fa", b, ("Full", "Cut")) for b in FA_BUDGETS]

    for backend, budget, arms in jobs:
        dir_name = f"vdc50_{budget}_{backend}"
        # Cross-depth paired contrast on d3d5 shared root.
        d3d5_samples = _read_jsonl(d3d5_root / dir_name / "samples.jsonl")
        if d3d5_samples:
            d3d5_sum = _read_json(d3d5_root / dir_name / "summary.json")
            gpu_tag = _gpu_short(d3d5_sum.get("gpu_name"))
            for arm in ("Full", "Cut", "Zero"):
                if arm not in arms and arm != "Zero":
                    continue
                for metric_key in ("tau_effective", "tau_proposal", "dsr", "esr", "parity"):
                    est = _paired_arm_contrast(
                        d3d5_samples, f"D5_{arm}", f"D3_{arm}", metric_key
                    )
                    if est is not None:
                        contrast_rows.append(
                            {
                                "dataset": f"vdc_{backend}",
                                "budget": budget,
                                "gpu": gpu_tag,
                                "contrast": f"D5_{arm} - D3_{arm}",
                                "metric": metric_key,
                                "n": est["n"],
                                "mean": est["mean"],
                                "lo": est["lo"],
                                "hi": est["hi"],
                            }
                        )

        for spec in specs:
            root = _root_for(spec, d1_root, d3d5_root)
            sample_path = root / dir_name / "samples.jsonl"
            if not sample_path.is_file():
                continue
            raw_rows = _read_jsonl(sample_path)
            if not raw_rows:
                continue
            summary = _read_json(root / dir_name / "summary.json")
            gpu_tag = _gpu_short(summary.get("gpu_name"))
            peak_vram = summary.get("peak_allocated_memory_gb")
            stripped = _strip_arm_prefix(raw_rows, spec.arm_prefix)

            for arm in arms:
                est = _extract_arm_metrics(stripped, arm)
                if est is None:
                    continue
                est["gpu"] = gpu_tag
                est["peak_vram_gb"] = peak_vram
                metrics_map[(spec.key, backend, budget, arm)] = est
                csv_rows.append(
                    {
                        "checkpoint": spec.key,
                        "depth": spec.depth,
                        "backend": backend,
                        "budget": budget,
                        "gpu": gpu_tag,
                        "arm": arm,
                        "n": est["n"],
                        "tau_proposal": est["tau_proposal"]["mean"],
                        "tau_proposal_lo": est["tau_proposal"]["lo"],
                        "tau_proposal_hi": est["tau_proposal"]["hi"],
                        "tau_effective": est["tau_effective"]["mean"],
                        "tau_effective_lo": est["tau_effective"]["lo"],
                        "tau_effective_hi": est["tau_effective"]["hi"],
                        "esr": est["esr"]["mean"],
                        "esr_lo": est["esr"]["lo"],
                        "esr_hi": est["esr"]["hi"],
                        "dsr": est["dsr"]["mean"],
                        "dsr_lo": est["dsr"]["lo"],
                        "dsr_hi": est["dsr"]["hi"],
                        "parity": est["parity"],
                        "visual_kept": est["visual_kept"],
                        "kv_mib": est["kv_mib"],
                        "peak_vram_gb": peak_vram,
                    }
                )
            # Within-checkpoint Cut - Full paired delta.
            for metric_key in ("tau_effective", "dsr", "esr"):
                cf = _paired_arm_contrast(stripped, "Cut", "Full", metric_key)
                if cf is not None:
                    contrast_rows.append(
                        {
                            "dataset": f"vdc_{backend}",
                            "budget": budget,
                            "gpu": gpu_tag,
                            "contrast": f"{spec.key}: Cut - Full",
                            "metric": metric_key,
                            "n": cf["n"],
                            "mean": cf["mean"],
                            "lo": cf["lo"],
                            "hi": cf["hi"],
                        }
                    )
            if backend == "sdpa":
                for arm in ("Full", "Cut"):
                    s_rows, _ = _compute_free_slot_and_iter_stats(
                        stripped, arm, budget, spec.depth
                    )
                    for sr in s_rows:
                        sr["checkpoint"] = spec.key
                        slot_rows.append(sr)

    # Paired FA - SDPA contrast within each checkpoint at 13K/25K.
    for budget in FA_BUDGETS:
        for spec in specs:
            root = _root_for(spec, d1_root, d3d5_root)
            sdpa_p = root / f"vdc50_{budget}_sdpa" / "samples.jsonl"
            fa_p = root / f"vdc50_{budget}_fa" / "samples.jsonl"
            if not (sdpa_p.is_file() and fa_p.is_file()):
                continue
            sdpa_rows = {
                r["sample_id"]: r
                for r in _strip_arm_prefix(_read_jsonl(sdpa_p), spec.arm_prefix)
            }
            fa_rows = {
                r["sample_id"]: r
                for r in _strip_arm_prefix(_read_jsonl(fa_p), spec.arm_prefix)
            }
            shared_ids = sorted(set(sdpa_rows) & set(fa_rows))
            if not shared_ids:
                continue
            for arm in ("Full", "Cut"):
                merged = [
                    {
                        "sample_id": sid,
                        "target_output_sha256": sdpa_rows[sid].get("target_output_sha256", ""),
                        "arms": {
                            "SDPA": sdpa_rows[sid]["arms"].get(arm),
                            "FA": fa_rows[sid]["arms"].get(arm),
                        },
                    }
                    for sid in shared_ids
                    if arm in sdpa_rows[sid].get("arms", {})
                    and arm in fa_rows[sid].get("arms", {})
                ]
                for metric_key in ("tau_effective", "dsr", "esr"):
                    est = _paired_arm_contrast(merged, "FA", "SDPA", metric_key)
                    if est is not None:
                        contrast_rows.append(
                            {
                                "dataset": f"vdc_fa_vs_sdpa_{arm}",
                                "budget": budget,
                                "gpu": "mixed",
                                "contrast": f"{spec.key}: FA - SDPA ({arm})",
                                "metric": metric_key,
                                "n": est["n"],
                                "mean": est["mean"],
                                "lo": est["lo"],
                                "hi": est["hi"],
                            }
                        )

    return metrics_map, csv_rows, contrast_rows, slot_rows


def _region_metric(row: dict[str, Any], region: str, field: str) -> float | None:
    """Extract attention mass/density from mechanism_evidence or progress row."""
    val = ((row.get("regions") or {}).get(region) or {}).get(field)
    if val not in (None, ""):
        return float(val)
    return _attn_metric(row, f"{region}_{field}", region, field)


def _collect_mechanisms(
    specs: tuple[CheckpointSpec, ...],
    d1_root: Path,
    d3d5_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect Group 1B multi-layer attention and Group 2 replay summary + slots."""
    attn_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    replay_slot_rows: list[dict[str, Any]] = []
    regions = (
        "visual",
        "question_text",
        "other_text",
        "generated_target_hidden",
        "current_draft_query",
    )

    for budget in BUDGETS:
        for spec in specs:
            mech_dir = _root_for(spec, d1_root, d3d5_root) / f"mechanisms_{budget}" / spec.key
            me_path = mech_dir / "mechanism_evidence.json.gz"
            if me_path.is_file():
                with gzip.open(me_path, "rt", encoding="utf-8") as handle:
                    me = json.load(handle)
                by_cond_layer: dict[tuple[str, int], list[dict[str, Any]]] = {}
                for row in me.get("attention", []):
                    if row.get("axis") != "normalized_output_third":
                        continue
                    cond = str(row.get("visual_condition", ""))
                    layer_idx = int(row.get("layer_index", 0))
                    by_cond_layer.setdefault((cond, layer_idx), []).append(row)

                for (cond, layer_idx), rows_cl in sorted(by_cond_layer.items()):
                    out_row: dict[str, Any] = {
                        "checkpoint": spec.key,
                        "depth": spec.depth,
                        "budget": budget,
                        "condition": cond,
                        "layer_index": layer_idx,
                        "n_rows": len(rows_cl),
                    }
                    for reg in regions:
                        masses = [
                            v
                            for r in rows_cl
                            if (v := _region_metric(r, reg, "mass")) is not None
                        ]
                        dens = [
                            v
                            for r in rows_cl
                            if (v := _region_metric(r, reg, "density")) is not None
                        ]
                        out_row[f"{reg}_mass"] = float(np.mean(masses)) if masses else None
                        out_row[f"{reg}_density"] = float(np.mean(dens)) if dens else None
                    attn_rows.append(out_row)

            rs_path = mech_dir / "replay_summary.json"
            if rs_path.is_file():
                rs = _read_json(rs_path)
                for item in rs.get("summary", []):
                    replay_rows.append(
                        {
                            "checkpoint": spec.key,
                            "depth": spec.depth,
                            "budget": budget,
                            "metric": item.get("metric"),
                            "n": item.get("n"),
                            "mean": item.get("mean"),
                            "ci95_low": item.get("ci95_low"),
                            "ci95_high": item.get("ci95_high"),
                        }
                    )

            rslot_path = mech_dir / "replay_slot_summary.csv"
            if rslot_path.is_file():
                with rslot_path.open("r", encoding="utf-8") as handle:
                    for sr in csv.DictReader(handle):
                        def _opt_f(val: Any) -> float | None:
                            return None if val in (None, "") else float(val)

                        replay_slot_rows.append(
                            {
                                "checkpoint": spec.key,
                                "depth": spec.depth,
                                "budget": int(sr["budget"]),
                                "arm": sr["arm"],
                                "slot": int(sr["slot"]),
                                "survival": _opt_f(sr.get("survival")),
                                "hazard": _opt_f(sr.get("hazard")),
                                "hit_at_1": _opt_f(sr.get("hit_at_1")),
                                "jsd_mean": _opt_f(sr.get("jsd_mean")),
                            }
                        )

    return attn_rows, replay_rows, replay_slot_rows


def _collect_heldout(
    specs: tuple[CheckpointSpec, ...],
    d1_root: Path,
    d3d5_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect Group 3 held-out metrics, task quality, and paired D5-D3 contrasts."""
    rows_out: list[dict[str, Any]] = []
    contrasts_out: list[dict[str, Any]] = []

    for ds in HELDOUT_DATASETS:
        d3d5_path = d3d5_root / f"heldout_{ds}" / "samples.jsonl"
        if d3d5_path.is_file():
            shared_rows = _read_jsonl(d3d5_path)
            gpu_tag = _gpu_short(_read_json(d3d5_root / f"heldout_{ds}" / "summary.json").get("gpu_name"))
            for arm in ("Full", "Cut", "Zero"):
                for mkey in ("tau_effective", "dsr", "esr", "parity"):
                    est = _paired_arm_contrast(shared_rows, f"D5_{arm}", f"D3_{arm}", mkey)
                    if est is not None:
                        contrasts_out.append(
                            {
                                "dataset": ds,
                                "budget": "heldout",
                                "gpu": gpu_tag,
                                "contrast": f"D5_{arm} - D3_{arm}",
                                "metric": mkey,
                                "n": est["n"],
                                "mean": est["mean"],
                                "lo": est["lo"],
                                "hi": est["hi"],
                            }
                        )

        for spec in specs:
            hdir = _root_for(spec, d1_root, d3d5_root) / f"heldout_{ds}"
            spath = hdir / "samples.jsonl"
            if not spath.is_file():
                continue
            raw = _read_jsonl(spath)
            if not raw:
                continue
            gpu_tag = _gpu_short(_read_json(hdir / "summary.json").get("gpu_name"))
            stripped = _strip_arm_prefix(raw, spec.arm_prefix)
            for arm in ("Full", "Cut", "Zero"):
                est = _extract_arm_metrics(stripped, arm)
                qual = _load_heldout_quality(stripped, ds, arm)
                if est is None:
                    continue
                row: dict[str, Any] = {
                    "checkpoint": spec.key,
                    "depth": spec.depth,
                    "dataset": ds,
                    "gpu": gpu_tag,
                    "arm": arm,
                    "n": est["n"],
                    "tau_effective": est["tau_effective"]["mean"],
                    "tau_effective_lo": est["tau_effective"]["lo"],
                    "tau_effective_hi": est["tau_effective"]["hi"],
                    "esr": est["esr"]["mean"],
                    "dsr": est["dsr"]["mean"],
                    "parity": est["parity"],
                    "quality_metric": qual["metric"] if qual else "",
                    "ar_quality": qual["ar"]["mean"] if qual else None,
                    "spec_quality": qual["spec"]["mean"] if qual else None,
                    "quality_delta": qual["delta"]["mean"] if qual else None,
                    "ar_rouge_l": (
                        qual["rouge_l"]["ar"]["mean"]
                        if qual and "rouge_l" in qual
                        else None
                    ),
                    "spec_rouge_l": (
                        qual["rouge_l"]["spec"]["mean"]
                        if qual and "rouge_l" in qual
                        else None
                    ),
                }
                rows_out.append(row)

    return rows_out, contrasts_out


def _plot_fig1_sweep(
    specs: tuple[CheckpointSpec, ...],
    metrics_map: dict[tuple[str, str, int, str], dict[str, Any]],
    contrast_rows: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    x_idx = np.arange(len(BUDGETS))

    # Panel A: tau_effective Full & Cut across budgets
    ax = axes[0, 0]
    for spec in specs:
        y_full, err_lo, err_hi, xs = [], [], [], []
        y_cut, xs_cut = [], []
        for i, b in enumerate(BUDGETS):
            m_f = metrics_map.get((spec.key, "sdpa", b, "Full"))
            if m_f:
                xs.append(i)
                v = m_f["tau_effective"]["mean"]
                y_full.append(v)
                err_lo.append(max(0.0, v - m_f["tau_effective"]["lo"]))
                err_hi.append(max(0.0, m_f["tau_effective"]["hi"] - v))
            m_c = metrics_map.get((spec.key, "sdpa", b, "Cut"))
            if m_c:
                xs_cut.append(i)
                y_cut.append(m_c["tau_effective"]["mean"])
        if xs:
            ax.errorbar(
                xs,
                y_full,
                yerr=[err_lo, err_hi],
                color=spec.color,
                marker=spec.marker,
                linestyle="-",
                linewidth=2,
                capsize=3,
                label=f"{spec.short} Full",
            )
        if xs_cut:
            ax.plot(
                xs_cut,
                y_cut,
                color=spec.color,
                marker=spec.marker,
                linestyle=":",
                linewidth=1.8,
                alpha=0.85,
                label=f"{spec.short} Cut",
            )
    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.set_xlabel("Visual Token Budget (SDPA)")
    ax.set_ylabel("τ_effective (tokens/round)")
    ax.set_title("A. Effective Acceptance (τ_eff): Full vs Cut")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)

    # Panel B: Paired Cut - Full delta tau_effective
    ax = axes[0, 1]
    for spec in specs:
        xs, ys, lo_e, hi_e = [], [], [], []
        for i, b in enumerate(BUDGETS):
            match = [
                r
                for r in contrast_rows
                if r["dataset"] == "vdc_sdpa"
                and r["budget"] == b
                and r["contrast"] == f"{spec.key}: Cut - Full"
                and r["metric"] == "tau_effective"
            ]
            if match:
                r0 = match[0]
                xs.append(i)
                ys.append(r0["mean"])
                lo_e.append(max(0.0, r0["mean"] - r0["lo"]))
                hi_e.append(max(0.0, r0["hi"] - r0["mean"]))
        if xs:
            ax.errorbar(
                xs,
                ys,
                yerr=[lo_e, hi_e],
                color=spec.color,
                marker=spec.marker,
                linestyle=spec.linestyle,
                linewidth=2,
                capsize=3,
                label=spec.short,
            )
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--", alpha=0.6)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.set_xlabel("Visual Token Budget (SDPA)")
    ax.set_ylabel("Δτ_effective (Cut − Full)")
    ax.set_title("B. Paired Cut − Full Retention Effect")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel C: DSR SDPA vs FA at 13K and 25K
    ax = axes[1, 0]
    cats = ["13K SDPA", "13K FA", "25K SDPA", "25K FA"]
    cat_specs = [("sdpa", 13000), ("fa", 13000), ("sdpa", 25000), ("fa", 25000)]
    bar_w = 0.24
    cx = np.arange(len(cats))
    for idx, spec in enumerate(specs):
        vals = [
            (metrics_map.get((spec.key, bk, b, "Full")) or {}).get("dsr", {}).get("mean", 0.0)
            for bk, b in cat_specs
        ]
        gpus = [
            (metrics_map.get((spec.key, bk, b, "Full")) or {}).get("gpu", "")
            for bk, b in cat_specs
        ]
        bars = ax.bar(
            cx + (idx - 1) * bar_w,
            vals,
            width=bar_w,
            color=spec.color,
            alpha=0.85,
            label=spec.short,
        )
        for bar, v, g in zip(bars, vals, gpus):
            if v > 0:
                short_g = g.replace("RTX ", "")
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.03,
                    f"{v:.2f}\n({short_g})",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                )
    ax.axhline(1.0, color="black", linewidth=1.0, linestyle="--", alpha=0.6)
    ax.set_xticks(cx)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Decode Speedup Ratio (DSR, Full)")
    ax.set_title("C. Decode Speedup Ratio: SDPA vs vdflash_fa (GPU annotated)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel D: Draft KV cache peak (MiB) across depths
    ax = axes[1, 1]
    for spec in specs:
        xs, ys = [], []
        for i, b in enumerate(BUDGETS):
            m_f = metrics_map.get((spec.key, "sdpa", b, "Full"))
            if m_f and m_f.get("kv_mib") is not None:
                xs.append(i)
                ys.append(m_f["kv_mib"])
        if xs:
            ax.plot(
                xs,
                ys,
                color=spec.color,
                marker=spec.marker,
                linestyle=spec.linestyle,
                linewidth=2,
                label=f"{spec.short} ({spec.depth}L)",
            )
    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.set_xlabel("Visual Token Budget (SDPA, Full)")
    ax.set_ylabel("Peak Draft KV Cache (MiB)")
    ax.set_title("D. Draft KV Footprint Scaling Across Depths")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    _save_fig(fig, fig_dir / "Fig1_depth_tau_speedup_sweep")


def _plot_fig2_paired_d5_d3(
    contrast_rows: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    x_idx = np.arange(len(BUDGETS))

    for ax, metric_key, title, ylabel in [
        (axes[0], "tau_effective", "Paired D5 − D3: Δτ_effective (95% CI)", "Δτ_effective (D5 − D3)"),
        (axes[1], "dsr", "Paired D5 − D3: ΔDSR on Shared GPU (95% CI)", "ΔDSR (D5 − D3)"),
    ]:
        for arm, style, color in [("Full", "-", "#1b9e77"), ("Cut", "--", "#d95f02")]:
            xs, ys, lo_e, hi_e = [], [], [], []
            for i, b in enumerate(BUDGETS):
                hit = [
                    r
                    for r in contrast_rows
                    if r["dataset"] == "vdc_sdpa"
                    and r["budget"] == b
                    and r["contrast"] == f"D5_{arm} - D3_{arm}"
                    and r["metric"] == metric_key
                ]
                if hit:
                    r0 = hit[0]
                    xs.append(i)
                    ys.append(r0["mean"])
                    lo_e.append(max(0.0, r0["mean"] - r0["lo"]))
                    hi_e.append(max(0.0, r0["hi"] - r0["mean"]))
            if xs:
                ax.errorbar(
                    xs,
                    ys,
                    yerr=[lo_e, hi_e],
                    color=color,
                    marker="o",
                    linestyle=style,
                    linewidth=2,
                    capsize=3,
                    label=f"VDC SDPA ({arm})",
                )
        # Overlay 13K/25K FA
        for arm, marker, color in [("Full", "D", "#7570b3"), ("Cut", "X", "#e7298a")]:
            xs, ys, lo_e, hi_e = [], [], [], []
            for i, b in enumerate(BUDGETS):
                if b not in FA_BUDGETS:
                    continue
                hit = [
                    r
                    for r in contrast_rows
                    if r["dataset"] == "vdc_fa"
                    and r["budget"] == b
                    and r["contrast"] == f"D5_{arm} - D3_{arm}"
                    and r["metric"] == metric_key
                ]
                if hit:
                    r0 = hit[0]
                    xs.append(i + 0.12)
                    ys.append(r0["mean"])
                    lo_e.append(max(0.0, r0["mean"] - r0["lo"]))
                    hi_e.append(max(0.0, r0["hi"] - r0["mean"]))
            if xs:
                ax.errorbar(
                    xs,
                    ys,
                    yerr=[lo_e, hi_e],
                    color=color,
                    marker=marker,
                    linestyle="None",
                    capsize=3,
                    label=f"VDC FA ({arm})",
                )
        ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--", alpha=0.6)
        ax.set_xticks(x_idx)
        ax.set_xticklabels([str(b) for b in BUDGETS])
        ax.set_xlabel("Visual Token Budget")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    _save_fig(fig, fig_dir / "Fig2_depth_paired_d5_minus_d3")


def _plot_fig3_attention(
    specs: tuple[CheckpointSpec, ...],
    attn_rows: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    x_idx = np.arange(len(BUDGETS))

    # Panel A: Layer-mean visual mass across budgets (Full vs Cut)
    ax = axes[0]
    for spec in specs:
        for cond, ls in [("full", "-"), ("cut", ":")]:
            xs, ys = [], []
            for i, b in enumerate(BUDGETS):
                sub = [
                    r["visual_mass"]
                    for r in attn_rows
                    if r["checkpoint"] == spec.key
                    and r["budget"] == b
                    and r["condition"] == cond
                    and r["visual_mass"] is not None
                ]
                if sub:
                    xs.append(i)
                    ys.append(float(np.mean(sub)) * 100.0)
            if xs:
                ax.plot(
                    xs,
                    ys,
                    color=spec.color,
                    marker=spec.marker,
                    linestyle=ls,
                    linewidth=2,
                    label=f"{spec.short} {cond.capitalize()}",
                )
    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.set_xlabel("Visual Token Budget")
    ax.set_ylabel("Layer-Mean Visual Attention Mass (%)")
    ax.set_title("A. Visual Attention Mass vs Budget (Layer Mean)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)

    # Panel B: Per-layer visual mass profile at largest available budget
    ax = axes[1]
    avail_budgets = sorted({int(r["budget"]) for r in attn_rows})
    ref_budget = max(avail_budgets) if avail_budgets else 25000
    for spec in specs:
        sub = [
            r
            for r in attn_rows
            if r["checkpoint"] == spec.key
            and r["budget"] == ref_budget
            and r["condition"] == "full"
            and r["visual_mass"] is not None
        ]
        sub.sort(key=lambda r: int(r["layer_index"]))
        if sub:
            ax.plot(
                [int(r["layer_index"]) for r in sub],
                [float(r["visual_mass"]) * 100.0 for r in sub],
                color=spec.color,
                marker=spec.marker,
                linestyle="-",
                linewidth=2,
                label=f"{spec.short} Full (b={ref_budget})",
            )
    ax.set_xlabel("Draft Layer Index")
    ax.set_ylabel("Visual Attention Mass (%)")
    ax.set_title(f"B. Layer-by-Layer Visual Attention Allocation (Budget={ref_budget})")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    _save_fig(fig, fig_dir / "Fig3_depth_attention_mechanisms")


def _plot_fig4_replay_and_slots(
    specs: tuple[CheckpointSpec, ...],
    replay_rows: list[dict[str, Any]],
    slot_rows: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    x_idx = np.arange(len(BUDGETS))

    # Panel A: Replay hit@1 Full vs Cut
    ax = axes[0]
    for spec in specs:
        for metric_key, ls, tag in [("hit_at_1_full", "-", "Full"), ("hit_at_1_cut", ":", "Cut")]:
            xs, ys = [], []
            for i, b in enumerate(BUDGETS):
                hit = [
                    r["mean"]
                    for r in replay_rows
                    if r["checkpoint"] == spec.key and r["budget"] == b and r["metric"] == metric_key
                ]
                if hit and hit[0] is not None:
                    xs.append(i)
                    ys.append(float(hit[0]) * 100.0)
            if xs:
                ax.plot(
                    xs,
                    ys,
                    color=spec.color,
                    marker=spec.marker,
                    linestyle=ls,
                    linewidth=2,
                    label=f"{spec.short} {tag}",
                )
    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.set_xlabel("Visual Token Budget")
    ax.set_ylabel("Teacher-Forced Hit@1 (%)")
    ax.set_title("A. Prefix Replay Hit@1 Across Budgets & Depths")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)

    # Panel B: Free-decode slot survival (Full) at largest available budget
    ax = axes[1]
    avail_budgets = sorted({int(r["budget"]) for r in slot_rows})
    ref_budget = max(avail_budgets) if avail_budgets else 25000
    for spec in specs:
        for arm, ls in [("Full", "-"), ("Cut", ":")]:
            sub = [
                r
                for r in slot_rows
                if r["checkpoint"] == spec.key
                and int(r["budget"]) == ref_budget
                and r["arm"] == arm
                and r.get("survival") not in (None, "")
            ]
            sub.sort(key=lambda r: int(r["slot"]))
            if sub:
                ax.plot(
                    [int(r["slot"]) for r in sub],
                    [float(r["survival"]) * 100.0 for r in sub],
                    color=spec.color,
                    marker=spec.marker,
                    linestyle=ls,
                    linewidth=2,
                    label=f"{spec.short} {arm}",
                )
    ax.set_xlabel("Free-Decode Draft Slot Index")
    ax.set_ylabel("Slot Survival Probability (%)")
    ax.set_title(f"B. Free-Decode Slot Survival Curve (Budget={ref_budget})")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)

    _save_fig(fig, fig_dir / "Fig4_depth_replay_and_slots")


def _plot_fig5_heldout(
    specs: tuple[CheckpointSpec, ...],
    heldout_rows: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    x = np.arange(len(HELDOUT_DATASETS))
    bar_w = 0.22

    # Panel A: Primary task metric vs AR
    ax = axes[0]
    ar_vals = []
    for ds in HELDOUT_DATASETS:
        hits = [r["ar_quality"] for r in heldout_rows if r["dataset"] == ds and r["ar_quality"] is not None]
        ar_vals.append(float(hits[0]) if hits else 0.0)
    ax.bar(x - 1.5 * bar_w, ar_vals, width=bar_w, color="#7f7f7f", label="AR Baseline")
    for idx, spec in enumerate(specs):
        vals = []
        for ds in HELDOUT_DATASETS:
            hits = [
                r["spec_quality"]
                for r in heldout_rows
                if r["checkpoint"] == spec.key and r["dataset"] == ds and r["arm"] == "Full"
            ]
            vals.append(float(hits[0]) if hits and hits[0] is not None else 0.0)
        ax.bar(
            x + (idx - 0.5) * bar_w,
            vals,
            width=bar_w,
            color=spec.color,
            alpha=0.88,
            label=f"{spec.short} Full",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["VideoChair\n(Obj Recall)", "VidHalluc\n(Accuracy)", "MVBench\n(Accuracy)"])
    ax.set_ylabel("Task Quality Score")
    ax.set_title("A. Held-out Task Quality vs AR Baseline")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel B: Held-out tau_effective (Full & Cut)
    ax = axes[1]
    for idx, spec in enumerate(specs):
        vals = []
        for ds in HELDOUT_DATASETS:
            hits = [
                r["tau_effective"]
                for r in heldout_rows
                if r["checkpoint"] == spec.key and r["dataset"] == ds and r["arm"] == "Full"
            ]
            vals.append(float(hits[0]) if hits else 0.0)
        ax.bar(
            x + (idx - 1) * bar_w,
            vals,
            width=bar_w,
            color=spec.color,
            alpha=0.88,
            label=f"{spec.short} Full",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["VideoChair", "VidHalluc", "MVBench"])
    ax.set_ylabel("τ_effective (tokens/round)")
    ax.set_title("B. Held-out Effective Acceptance Across Depths")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    _save_fig(fig, fig_dir / "Fig5_depth_heldout_quality")


def _fmt_num(val: float | None, digits: int = 3, suffix: str = "") -> str:
    if val is None:
        return "N/D"
    return f"{val:.{digits}f}{suffix}"


def _build_markdown(
    specs: tuple[CheckpointSpec, ...],
    metrics_map: dict[tuple[str, str, int, str], dict[str, Any]],
    contrast_rows: list[dict[str, Any]],
    attn_rows: list[dict[str, Any]],
    replay_rows: list[dict[str, Any]],
    heldout_rows: list[dict[str, Any]],
    d1_root: Path,
    d3d5_root: Path,
    report_dir: Path,
    preset: str = "20261216",
) -> tuple[str, dict[str, Any]]:
    """Render consolidated Markdown report and coverage status JSON."""
    lines: list[str] = []
    lines.append("# Báo Cáo Tổng Hợp MSD Depth-Sweep (Depth 1 vs Depth 3 vs Depth 5 — Qwen2.5-VL-3B)")
    lines.append("")
    lines.append(
        "> Tài liệu tổng hợp thực nghiệm chuẩn hóa theo "
        f"[TEMPLATE_CHAN_DOAN_CHECKPOINT.md](file://{REPO_ROOT / 'markdown/TEMPLATE_CHAN_DOAN_CHECKPOINT.md'}) "
        f"cho 3 checkpoint MSD (`msd_d1`, `msd_d3`, `msd_d5`), đối chiếu trực tiếp kết quả cũ trong "
        f"[BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.pdf](file://{REPO_ROOT / 'markdown/6_10_26/BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.pdf'}) "
        f"và báo cáo alignment tại "
        f"[BAO_CAO_LOI_ALIGNMENT_MSD_D3_D5_20261216.md](file://{REPO_ROOT / 'markdown/BAO_CAO_LOI_ALIGNMENT_MSD_D3_D5_20261216.md'})."
    )
    lines.append("")

    # Section 1: Overview & Hardware Caveat
    lines.append("## 1. Cấu Hình Checkpoint, Nguồn Dữ Liệu & Khác Biệt Phần Cứng")
    lines.append("")
    lines.append("| Checkpoint | Depth | RoPE Mode | Tree Config | Training Step / Epoch | Nguồn Dữ Liệu | Báo Cáo Đơn Lẻ |")
    lines.append("| --- | :---: | :---: | --- | :---: | --- | --- |")
    d3d5_tag = "20261217" if preset == "20261217" else "20261216"
    indiv_links = {
        "msd_d1": REPO_ROOT / "markdown/Baocao_MSD_d1_3B_20261208/bao_cao.md",
        "msd_d3": REPO_ROOT / f"markdown/Baocao_MSD_d3_3B_{d3d5_tag}/bao_cao.md",
        "msd_d5": REPO_ROOT / f"markdown/Baocao_MSD_d5_3B_{d3d5_tag}/bao_cao.md",
    }
    for spec in specs:
        src = d1_root if spec.key == "msd_d1" else d3d5_root
        step_str = str(spec.global_step) if spec.global_step is not None else "N/D"
        lines.append(
            f"| `{spec.key}` | {spec.depth}L | `{spec.rope_mode}` | `depth=5, top_k=10, max=59` | {step_str} | "
            f"[{src.parent.name}/{src.name}](file://{src}) | [bao_cao.md](file://{indiv_links[spec.key]}) |"
        )
    lines.append("")
    if preset == "20261217":
        caveat = (
            "> [!WARNING]\n"
            "> **Lưu ý công bằng phần cứng (Hardware Caveat)**: `msd_d3` và `msd_d5` chạy **Shared-AR** trên cùng một GPU tại mỗi phép đo "
            "(nên đối chứng `D5 − D3` hoàn toàn paired trên cả `τ` lẫn `DSR/ESR`): `RTX 3090` cho `400 SDPA`, `25K SDPA/FA` và cả 3 `held-out`; "
            "`RTX A4000` cho `3K SDPA` và `13K SDPA/FA`. Ngược lại, `msd_d1` chạy `400/3K` trên `RTX A4000` và `13K/25K/held-out` trên `NVIDIA L4`. "
            "Mọi so sánh tốc độ (`ESR/DSR`) giữa `d1` và `d3/d5` phải đọc kèm cột GPU; riêng `τ_proposal`, `τ_effective`, `Parity`, `Draft KV`, "
            "`Group 1B`, `Group 2`, và chất lượng `Group 3` là **bất biến phần cứng**."
        )
    else:
        caveat = (
            "> [!WARNING]\n"
            "> **Lưu ý công bằng phần cứng (Hardware Caveat)**: `msd_d3` và `msd_d5` chạy **Shared-AR** trên cùng một GPU tại mỗi budget "
            "(nên đối chứng `D5 − D3` hoàn toàn paired trên cả `τ` lẫn `DSR/ESR`). Ngược lại, `msd_d1` trước đó chạy `400/3K` trên `RTX A4000` "
            "và `13K/25K/heldout` trên `NVIDIA L4`. Mọi so sánh tốc độ (`ESR/DSR`) giữa `d1` và `d3/d5` phải đọc kèm cột GPU; "
            "riêng `τ_proposal`, `τ_effective`, `Parity`, `Draft KV`, `Group 1B`, `Group 2`, và chất lượng `Group 3` là **bất biến phần cứng**."
        )
    lines.append(caveat)
    lines.append("")

    # Section 2: Group 1A + 1A-FA Sweep
    lines.append("## 2. Group 1A (SDPA 400–25K) & Group 1A-FA (`vdflash_fa` 13K/25K)")
    lines.append("")
    lines.append(f"![Fig1: Depth Tau & Speedup Sweep](file://{report_dir / 'figures/Fig1_depth_tau_speedup_sweep.png'})")
    lines.append("")
    lines.append("| Backend | Budget | Checkpoint | GPU | `τ_eff (Full)` | `τ_eff (Cut)` | `DSR (Full)` | `DSR (Cut)` | `ESR (Full)` | `KV Full (MiB)` |")
    lines.append("| --- | ---: | --- | --- | :---: | :---: | :---: | :---: | :---: | ---: |")
    sweep_jobs = [("sdpa", b) for b in BUDGETS] + [("fa", b) for b in FA_BUDGETS]
    for backend, budget in sweep_jobs:
        for spec in specs:
            mf = metrics_map.get((spec.key, backend, budget, "Full"))
            mc = metrics_map.get((spec.key, backend, budget, "Cut"))
            if not mf and not mc:
                continue
            gpu = (mf or mc).get("gpu", "N/D")
            t_f = _fmt_est(mf["tau_effective"]) if mf else "N/D"
            t_c = _fmt_est(mc["tau_effective"]) if mc else "N/D"
            d_f = _fmt_est(mf["dsr"], "x") if mf else "N/D"
            d_c = _fmt_est(mc["dsr"], "x") if mc else "N/D"
            e_f = _fmt_est(mf["esr"], "x") if mf else "N/D"
            kv = _fmt_num(mf.get("kv_mib") if mf else None, digits=2)
            lines.append(
                f"| `{backend}` | {budget} | `{spec.key}` | {gpu} | {t_f} | {t_c} | {d_f} | {d_c} | {e_f} | {kv} |"
            )
    lines.append("")

    # Section 3: Paired D5 - D3 Contrast & Cut - Full Contrast
    lines.append("## 3. Đối Chứng Ghép Cặp (`D5 − D3` & `Cut − Full`)")
    lines.append("")
    lines.append(f"![Fig2: Paired D5 minus D3](file://{report_dir / 'figures/Fig2_depth_paired_d5_minus_d3.png'})")
    lines.append("")
    lines.append("| Dataset | Budget | GPU | Contrast | `Δτ_effective` (95% CI) | `ΔDSR` (95% CI) | `ΔESR` (95% CI) |")
    lines.append("| --- | ---: | --- | --- | :---: | :---: | :---: |")
    paired_keys = sorted(
        {
            (r["dataset"], r["budget"], r["gpu"], r["contrast"])
            for r in contrast_rows
            if r["contrast"].startswith("D5_")
        },
        key=lambda x: (str(x[0]), str(x[1]), str(x[3])),
    )
    for ds, budget, gpu, cname in paired_keys:
        vals = {
            r["metric"]: r
            for r in contrast_rows
            if r["dataset"] == ds and r["budget"] == budget and r["contrast"] == cname
        }
        dt = _fmt_est(vals["tau_effective"]) if "tau_effective" in vals else "N/D"
        dd = _fmt_est(vals["dsr"], "x") if "dsr" in vals else "N/D"
        de = _fmt_est(vals["esr"], "x") if "esr" in vals else "N/D"
        lines.append(f"| `{ds}` | {budget} | {gpu} | `{cname}` | {dt} | {dd} | {de} |")
    lines.append("")
    lines.append("### Đối Chứng Nội Bộ `Cut − Full` Theo Depth (VDC SDPA)")
    lines.append("")
    lines.append("| Budget | Checkpoint | GPU | `Δτ_effective (Cut − Full)` | `ΔDSR (Cut − Full)` | `ΔESR (Cut − Full)` |")
    lines.append("| ---: | --- | --- | :---: | :---: | :---: |")
    for budget in BUDGETS:
        for spec in specs:
            cvals = {
                r["metric"]: r
                for r in contrast_rows
                if r["dataset"] == "vdc_sdpa"
                and r["budget"] == budget
                and r["contrast"] == f"{spec.key}: Cut - Full"
            }
            if not cvals:
                continue
            gpu = next(iter(cvals.values()))["gpu"]
            dt = _fmt_est(cvals["tau_effective"]) if "tau_effective" in cvals else "N/D"
            dd = _fmt_est(cvals["dsr"], "x") if "dsr" in cvals else "N/D"
            de = _fmt_est(cvals["esr"], "x") if "esr" in cvals else "N/D"
            lines.append(f"| {budget} | `{spec.key}` | {gpu} | {dt} | {dd} | {de} |")
    lines.append("")

    # Section 4: Mechanisms 1B & Replay 2
    lines.append("## 4. Cơ Chế Attention Đa Tầng (Group 1B) & Prefix Replay (Group 2)")
    lines.append("")
    lines.append(f"![Fig3: Attention Mechanisms](file://{report_dir / 'figures/Fig3_depth_attention_mechanisms.png'})")
    lines.append("")
    lines.append(f"![Fig4: Replay and Slots](file://{report_dir / 'figures/Fig4_depth_replay_and_slots.png'})")
    lines.append("")
    lines.append("| Checkpoint | Budget | `Visual Mass Full` | `Visual Mass Cut` | `Replay Hit@1 Full` | `Replay Hit@1 Cut` | `ΔHit@1 (Cut−Full)` | `JSD (bits)` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for budget in BUDGETS:
        for spec in specs:
            vm_f = [
                r["visual_mass"]
                for r in attn_rows
                if r["checkpoint"] == spec.key and r["budget"] == budget and r["condition"] == "full" and r["visual_mass"] is not None
            ]
            vm_c = [
                r["visual_mass"]
                for r in attn_rows
                if r["checkpoint"] == spec.key and r["budget"] == budget and r["condition"] == "cut" and r["visual_mass"] is not None
            ]
            rmap = {
                r["metric"]: r["mean"]
                for r in replay_rows
                if r["checkpoint"] == spec.key and r["budget"] == budget
            }
            if not vm_f and not rmap:
                continue
            vf_s = _fmt_num(float(np.mean(vm_f)) * 100.0 if vm_f else None, 2, "%")
            vc_s = _fmt_num(float(np.mean(vm_c)) * 100.0 if vm_c else None, 2, "%")
            hf_s = _fmt_num(rmap.get("hit_at_1_full", None) * 100.0 if rmap.get("hit_at_1_full") is not None else None, 2, "%")
            hc_s = _fmt_num(rmap.get("hit_at_1_cut", None) * 100.0 if rmap.get("hit_at_1_cut") is not None else None, 2, "%")
            dh_s = _fmt_num(rmap.get("delta_hit_cut_minus_full", None) * 100.0 if rmap.get("delta_hit_cut_minus_full") is not None else None, 2, "%")
            jsd_s = _fmt_num(rmap.get("jsd_bits_full_vocab"), 4)
            lines.append(f"| `{spec.key}` | {budget} | {vf_s} | {vc_s} | {hf_s} | {hc_s} | {dh_s} | {jsd_s} |")
    lines.append("")

    # Section 5: Held-out Quality & Speed (Group 3)
    lines.append("## 5. Held-Out Benchmarks (Group 3: VideoChair, VidHalluc, MVBench)")
    lines.append("")
    lines.append(f"![Fig5: Heldout Quality & Acceptance](file://{report_dir / 'figures/Fig5_depth_heldout_quality.png'})")
    lines.append("")
    lines.append("| Dataset | Checkpoint | GPU | Arm | `N` | `τ_eff` | `DSR` | `Parity` | `AR Quality` | `Spec Quality` | `ΔQuality` |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for ds in HELDOUT_DATASETS:
        for spec in specs:
            for arm in ("Full", "Cut", "Zero"):
                hits = [
                    r
                    for r in heldout_rows
                    if r["dataset"] == ds and r["checkpoint"] == spec.key and r["arm"] == arm
                ]
                if not hits:
                    continue
                r0 = hits[0]
                lines.append(
                    f"| `{ds}` | `{spec.key}` | {r0['gpu']} | `{arm}` | {r0['n']} | "
                    f"{_fmt_num(r0['tau_effective'])} | {_fmt_num(r0['dsr'], 3, 'x')} | "
                    f"{_fmt_num(r0['parity'] * 100.0 if r0['parity'] is not None else None, 1, '%')} | "
                    f"{_fmt_num(r0['ar_quality'])} | {_fmt_num(r0['spec_quality'])} | "
                    f"{_fmt_num(r0['quality_delta'])} ({r0['quality_metric']}) |"
                )
    lines.append("")

    # Section 6: Forensic reconciliation vs Oct-6 & 2026-12-16 reports
    d1_400 = metrics_map.get(("msd_d1", "sdpa", 400, "Full"))
    d3_400 = metrics_map.get(("msd_d3", "sdpa", 400, "Full"))
    d5_400 = metrics_map.get(("msd_d5", "sdpa", 400, "Full"))
    d1_25k = metrics_map.get(("msd_d1", "sdpa", 25000, "Full"))
    d3_25k = metrics_map.get(("msd_d3", "sdpa", 25000, "Full"))
    d5_25k = metrics_map.get(("msd_d5", "sdpa", 25000, "Full"))
    d1_25k_cut = metrics_map.get(("msd_d1", "sdpa", 25000, "Cut"))
    d3_25k_cut = metrics_map.get(("msd_d3", "sdpa", 25000, "Cut"))
    d5_25k_cut = metrics_map.get(("msd_d5", "sdpa", 25000, "Cut"))
    if preset == "20261217":
        lines.append("## 6. Đối Soát Lịch Sử & Tổng Hợp Quy Luật Theo Depth (`1L` vs `3L` vs `5L`)")
        lines.append("")
        lines.append("| Hạng mục | Báo cáo cũ (`6_10_26`) | Bộ `M-RoPE` lỗi (`2026-12-16`) | Bộ chuẩn hóa `1D-RoPE, ep40` (`2026-12-17`) |")
        lines.append("| --- | --- | --- | --- |")
        lines.append(
            f"| **Depth 1 (`400 / 25K Full / 25K Cut`)** | Ước lượng `τ ≈ 0.15–0.20` | `3.273 / 1.550 / 3.353` | "
            f"`{_fmt_num(d1_400['tau_effective']['mean'] if d1_400 else None)} / "
            f"{_fmt_num(d1_25k['tau_effective']['mean'] if d1_25k else None)} / "
            f"{_fmt_num(d1_25k_cut['tau_effective']['mean'] if d1_25k_cut else None)}` |"
        )
        lines.append(
            f"| **Depth 3 (`400 / 25K Full / 25K Cut`)** | `τ = 0.000` (bug eval) | `1.131 / 1.114 / 1.127` (lỗi shift) | "
            f"`{_fmt_num(d3_400['tau_effective']['mean'] if d3_400 else None)} / "
            f"{_fmt_num(d3_25k['tau_effective']['mean'] if d3_25k else None)} / "
            f"{_fmt_num(d3_25k_cut['tau_effective']['mean'] if d3_25k_cut else None)}` |"
        )
        lines.append(
            f"| **Depth 5 (`400 / 25K Full / 25K Cut`)** | `τ = 0.379` | `1.195 / 1.183 / 1.158` (lỗi shift) | "
            f"`{_fmt_num(d5_400['tau_effective']['mean'] if d5_400 else None)} / "
            f"{_fmt_num(d5_25k['tau_effective']['mean'] if d5_25k else None)} / "
            f"{_fmt_num(d5_25k_cut['tau_effective']['mean'] if d5_25k_cut else None)}` |"
        )
        lines.append("")
        lines.append(
            "1. **Khôi phục alignment & phân tầng năng lực theo depth:** Khi cả 3 checkpoint dùng chung `DATA_CONTRACT` (`1D-RoPE`, `epoch 40`, "
            "`eagle_msd`), `msd_d5` đạt `τ_effective` cao nhất ở short context (`400 Full`: "
            f"`{_fmt_num(d5_400['tau_effective']['mean'] if d5_400 else None)}` > `d1` "
            f"`{_fmt_num(d1_400['tau_effective']['mean'] if d1_400 else None)}` > `d3` "
            f"`{_fmt_num(d3_400['tau_effective']['mean'] if d3_400 else None)}`) và ở chế độ `Cut` mọi budget (`400–25K`).\n"
            "2. **Visual Context Collapse nặng hơn ở depth sâu khi giữ `Full` context dài:** Từ `400` lên `25K Full`, "
            "`τ_effective` tụt mạnh ở cả 3 depth (`d1`: `3.273 → 1.550`, `d3`: `2.902 → 1.226`, `d5`: `3.703 → 1.269`), "
            "khiến `d1` giữ `τ_effective` cao hơn `d3/d5` tại `13K/25K Full`; cắt visual (`Cut`) hồi phục acceptance lên đỉnh mới "
            "(`d5 25K Cut = 3.924`, `d3 25K Cut = 3.608`).\n"
            "3. **Đánh đổi Draft KV & tốc độ thực (`DSR/ESR`):** Peak Draft KV tại `25K Full` tăng tuyến tính `1 : 3 : 5` "
            "(`24.27 → 72.80 → 121.33 MiB`). Trên cùng GPU (`Shared-AR`), `d5` luôn cao hơn `d3` về `τ_effective` nhưng chậm hơn ở `25K Full` "
            "(`DSR 0.112x` vs `0.128x` SDPA; `0.175x` vs `0.224x` FA) vì chi phí 5 tầng draft, trong khi tại `25K Cut` với `vdflash_fa`, "
            "`d5` và `d3` đều vượt `1.0x` (`ESR 1.019x` / `DSR 1.148x` và `ESR 1.016x` / `DSR 1.141x`)."
        )
        lines.append("")
    else:
        lines.append("## 6. Đối Soát Pháp Y Với Báo Cáo Cũ (`6_10_26/BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.pdf`)")
        lines.append("")
        lines.append("| Hạng mục | Báo cáo cũ (06/10/2026) | Thực đo chuẩn hóa (Template 2026-12-16) | Nguyên nhân sai lệch |")
        lines.append("| --- | --- | --- | --- |")
        lines.append(
            f"| **Depth 3 `τ_effective` (VDC 25K Full)** | `τ = 0.000`, rơi 100% fallback (`延迟`/`用电`) | "
            f"`{_fmt_num(d3_25k['tau_effective']['mean'] if d3_25k else None)}` (Full) | "
            "Code eval cũ dùng KV length sai + mất 1D/M-RoPE alignment & fallback bug |"
        )
        lines.append(
            f"| **Depth 3 Speedup (VDC)** | `5.09x` dù `τ = 0.000` | "
            f"`DSR = {_fmt_num(d3_25k['dsr']['mean'] if d3_25k else None, 3, 'x')}` (SDPA RTX 3090) | "
            "Báo cáo cũ mâu thuẫn vật lý: `τ=0` không thể nhanh gấp 5x nếu thực sự verify AR |"
        )
        lines.append(
            f"| **Depth 5 `τ_effective` (VDC 25K Full)** | `τ = 0.379` (VDC), `0.384` (VidHalluc) | "
            f"`{_fmt_num(d5_25k['tau_effective']['mean'] if d5_25k else None)}` (Full) | "
            "Tree spec M-RoPE đúng + `training_state.pt` đúng khôi phục tỷ lệ accept thật của checkpoint |"
        )
        lines.append(
            f"| **Depth 1 baseline `τ_effective` (VDC 25K Full)** | Ước lượng `τ ≈ 0.15–0.20` | "
            f"`{_fmt_num(d1_25k['tau_effective']['mean'] if d1_25k else None)}` (Full) | "
            "`msd_d1` được train đúng EAGLE-shift (1D RoPE) nên vượt xa cả `d3` lẫn `d5` |"
        )
        lines.append(
            "| **Vì sao `d3`/`d5` vẫn thua `d1`** | Khẳng định `d5` là *Sweet Spot* | "
            "`d1` > `d5` > `d3` về `τ_eff` và `Hit@1` | "
            "Weight `d3`/`d5` bản thân bị lỗi shifted target alignment trong lúc train (`cos(h_t) ≈ 0.90–0.93`, chi tiết tại [BAO_CAO_LOI_ALIGNMENT_MSD_D3_D5_20261216.md](file://"
            f"{REPO_ROOT / 'markdown/BAO_CAO_LOI_ALIGNMENT_MSD_D3_D5_20261216.md'})) |"
        )
        lines.append("")

    # Coverage check
    missing: list[str] = []
    for spec in specs:
        for b in BUDGETS:
            m = metrics_map.get((spec.key, "sdpa", b, "Full"))
            if not m or m["n"] < 50:
                missing.append(f"{spec.key}:sdpa:{b}")
        for b in FA_BUDGETS:
            m = metrics_map.get((spec.key, "fa", b, "Full"))
            if not m or m["n"] < 50:
                missing.append(f"{spec.key}:fa:{b}")
        for ds, exp_n in [("videochair", 100), ("vidhalluc", 100), ("mvbench", 500)]:
            hits = [r for r in heldout_rows if r["checkpoint"] == spec.key and r["dataset"] == ds and r["arm"] == "Full"]
            if not hits or hits[0]["n"] < exp_n:
                missing.append(f"{spec.key}:{ds}")

    status = "COMPLETE" if not missing else "INCOMPLETE"
    lines.append("## 7. Trạng Thái Bao Phủ Dữ Liệu")
    lines.append("")
    lines.append(f"- Trạng thái tổng hợp: **`{status}`**")
    lines.append(f"- Missing cells: `{missing}`")
    lines.append("")

    progress = {"status": status, "missing_cells": missing}
    return "\n".join(lines) + "\n", progress


def build_synthesis(
    d1_root: Path,
    d3d5_root: Path,
    report_dir: Path,
    specs: tuple[CheckpointSpec, ...] = DEFAULT_SPECS,
    preset: str = "20261216",
) -> dict[str, Any]:
    """Run complete multi-depth aggregation, figures, CSV tables, and Markdown report."""
    report_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = report_dir / "tables"
    fig_dir = report_dir / "figures"

    metrics_map, vdc_csv, vdc_contrasts, slot_rows = _collect_vdc_data(
        specs, d1_root, d3d5_root
    )
    attn_rows, replay_rows, replay_slot_rows = _collect_mechanisms(
        specs, d1_root, d3d5_root
    )
    heldout_rows, heldout_contrasts = _collect_heldout(specs, d1_root, d3d5_root)
    all_contrasts = vdc_contrasts + heldout_contrasts

    _write_csv(
        tables_dir / "depth_sweep_vdc_summary.csv",
        vdc_csv,
        [
            "checkpoint", "depth", "backend", "budget", "gpu", "arm", "n",
            "tau_proposal", "tau_proposal_lo", "tau_proposal_hi",
            "tau_effective", "tau_effective_lo", "tau_effective_hi",
            "esr", "esr_lo", "esr_hi", "dsr", "dsr_lo", "dsr_hi",
            "parity", "visual_kept", "kv_mib", "peak_vram_gb",
        ],
    )
    _write_csv(
        tables_dir / "depth_paired_contrasts.csv",
        all_contrasts,
        ["dataset", "budget", "gpu", "contrast", "metric", "n", "mean", "lo", "hi"],
    )
    _write_csv(
        tables_dir / "depth_attention_layers.csv",
        attn_rows,
        [
            "checkpoint", "depth", "budget", "condition", "layer_index", "n_rows",
            "visual_mass", "visual_density", "question_text_mass", "question_text_density",
            "other_text_mass", "other_text_density", "generated_target_hidden_mass",
            "generated_target_hidden_density", "current_draft_query_mass", "current_draft_query_density",
        ],
    )
    _write_csv(
        tables_dir / "depth_replay_summary.csv",
        replay_rows,
        ["checkpoint", "depth", "budget", "metric", "n", "mean", "ci95_low", "ci95_high"],
    )
    _write_csv(
        tables_dir / "depth_heldout_summary.csv",
        heldout_rows,
        [
            "checkpoint", "depth", "dataset", "gpu", "arm", "n",
            "tau_effective", "tau_effective_lo", "tau_effective_hi",
            "esr", "dsr", "parity", "quality_metric", "ar_quality",
            "spec_quality", "quality_delta", "ar_rouge_l", "spec_rouge_l",
        ],
    )

    _plot_fig1_sweep(specs, metrics_map, all_contrasts, fig_dir)
    _plot_fig2_paired_d5_d3(all_contrasts, fig_dir)
    _plot_fig3_attention(specs, attn_rows, fig_dir)
    _plot_fig4_replay_and_slots(specs, replay_rows, slot_rows, fig_dir)
    _plot_fig5_heldout(specs, heldout_rows, fig_dir)

    md_text, progress = _build_markdown(
        specs,
        metrics_map,
        all_contrasts,
        attn_rows,
        replay_rows,
        heldout_rows,
        d1_root,
        d3d5_root,
        report_dir,
        preset=preset,
    )
    (report_dir / "bao_cao_tong_hop_msd.md").write_text(md_text, encoding="utf-8")
    (report_dir / "progress_synthesis.json").write_text(
        json.dumps(progress, indent=2), encoding="utf-8"
    )
    return progress


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build consolidated MSD D1 vs D3 vs D5 report.")
    parser.add_argument(
        "--preset",
        choices=tuple(PRESET_DEFAULTS),
        default="20261217",
        help="Preset cohort to synthesize (default: 20261217).",
    )
    parser.add_argument("--d1-root", type=Path, default=None)
    parser.add_argument("--d3d5-root", type=Path, default=None)
    parser.add_argument("--report-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PRESET_DEFAULTS[args.preset]
    progress = build_synthesis(
        args.d1_root or cfg["d1_root"],
        args.d3d5_root or cfg["d3d5_root"],
        args.report_dir or cfg["report_dir"],
        specs=cfg["specs"],
        preset=args.preset,
    )
    print(json.dumps(progress, indent=2))


if __name__ == "__main__":
    main()
