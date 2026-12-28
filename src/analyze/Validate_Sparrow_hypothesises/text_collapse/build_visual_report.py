"""Build intuitive τ-first 300-DPI figures and plain-language Vietnamese report for Option 1."""

from __future__ import annotations

import json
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
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    MODEL_REGISTRY,
    REP_CLEAN_THRESHOLD,
)

OUT_MD = WORKSPACE_ROOT / "markdown/24_12_26/Bao_cao_Text_vs_Visual_Collapse_Threshold.md"
FIG_DIR = WORKSPACE_ROOT / "markdown/24_12_26/figures"

PALETTE_MODELS = {
    "dflash_bal": "#0072B2",
    "dflash_smatched": "#E69F00",
    "msd_d1": "#009E73",
    "msd_d3": "#CC79A7",
    "msd_d5": "#56B4E9",
    "msd_7b": "#D55E00",
}
VIS_LD_KEYS = {
    "dflash_bal": "DFlash-Bal",
    "dflash_smatched": "DFlash-Smatched (R5 ref)",
    "msd_d1": "MSD-d1",
    "msd_d3": "MSD-d3",
    "msd_d5": "MSD-d5",
    "msd_7b": "MSD-7B",
}
VIS_SEVEN_CKPT_KEYS = {
    "dflash_bal": "DFlash Balanced",
    "dflash_smatched": "DFlash Sparrow-Smatched",
}
VIS_MSD_CSV_KEYS = {
    "msd_d1": "MSD-Qwen2.5VL-3B-d1",
    "msd_d3": "MSD-Qwen2.5VL-3B-d3",
    "msd_d5": "MSD-Qwen2.5VL-3B-d5",
}
TRACK_PLAIN = {
    "1_pure": "1. Text đầu vào dài (0 video)",
    "1_mm": "2. Video ngắn 400 token + Text đầu vào dài",
    "2b_pure": "3. Text sinh ra dài (0 video)",
    "2b_mm": "4. Video ngắn 400 token + Text sinh ra dài",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.9,
            "grid.color": "#DCE3EA",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.96,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.14,
        }
    )


def _format_xticks_tokens(ax: plt.Axes, ticks: list[int]) -> None:
    ax.set_xticks(ticks)
    labels = []
    for t in ticks:
        if t >= 1000:
            v = t / 1000.0
            labels.append(f"{int(v)}K" if v.is_integer() else f"{v:.1f}K")
        else:
            labels.append(str(t))
    ax.set_xticklabels(labels, fontsize=8.6)


def _load_visual_refs() -> tuple[
    dict[str, dict[str, Any]],
    dict[str, list[tuple[int, float]]],
    dict[str, list[tuple[int, float]]],
]:
    ld_raw = json.loads(
        (WORKSPACE_ROOT / "results/logit_debias_cross_arch_20261223/summary.json").read_text("utf-8")
    )
    vis_ld: dict[str, dict[str, Any]] = {}
    for mk, lkey in VIS_LD_KEYS.items():
        entry = ld_raw["models"][lkey]
        arms = {a["arm"]: a for a in entry["arms"]}
        full_a = arms[entry["full_arm"]]
        cut_a = arms[entry["cut_arm"]]
        bias_arms = [a for a in entry["arms"] if a["scope"] in ("query_only", "cache_and_query")]
        best_b = max(bias_arms, key=lambda x: x["tau_anchor"]) if bias_arms else None
        vis_ld[mk] = {
            "budget": int(entry["budget"]),
            "full_tau": float(full_a["tau_anchor"]),
            "cut_tau": float(cut_a["tau_anchor"]),
            "p_v_mean": float(full_a["p_v_mean"]),
            "best_bias_arm": str(best_b["arm"]) if best_b else None,
            "best_bias_tau": float(best_b["tau_anchor"]) if best_b else None,
            "best_bias_rec": float(best_b["recovery_vs_cut_pct"]) if best_b else None,
        }

    # Direct τ (tau_proposal) & visual_mass curves from unified VDC SDPA template (n=50, 400 -> 25K)
    vis_tau_curves: dict[str, list[tuple[int, float]]] = {}
    vis_attn_curves: dict[str, list[tuple[int, float]]] = {}

    seven_csv = pd.read_csv(
        WORKSPACE_ROOT / "markdown/Sieu_tonghop_danhgia_checkpoints/tables/seven_ckpt_sweep_sdpa.csv"
    )
    seven_attn = pd.read_csv(
        WORKSPACE_ROOT / "markdown/Sieu_tonghop_danhgia_checkpoints/tables/seven_ckpt_attention_summary.csv"
    )
    for mk, ckey in VIS_SEVEN_CKPT_KEYS.items():
        sub = seven_csv[(seven_csv["checkpoint"] == ckey) & (seven_csv["arm"] == "Full")].sort_values("budget")
        vis_tau_curves[mk] = [(int(r.budget), float(r.tau_proposal)) for r in sub.itertuples()]
        asub = seven_attn[(seven_attn["checkpoint"] == ckey) & (seven_attn["condition"] == "Full")].sort_values("budget")
        vis_attn_curves[mk] = [(int(r.budget), float(r.visual_mass) * 100.0) for r in asub.itertuples()]

    msd_csv = pd.read_csv(
        WORKSPACE_ROOT / "markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/msd_sweep_sdpa.csv"
    )
    msd_attn = pd.read_csv(
        WORKSPACE_ROOT / "markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/msd_attention_summary.csv"
    )
    for mk, ckey in VIS_MSD_CSV_KEYS.items():
        sub = msd_csv[(msd_csv["checkpoint"] == ckey) & (msd_csv["arm"] == "Full")].sort_values("budget")
        vis_tau_curves[mk] = [(int(r.budget), float(r.tau_proposal)) for r in sub.itertuples()]
        asub = msd_attn[(msd_attn["checkpoint"] == ckey) & (msd_attn["condition"] == "Full")].sort_values("budget")
        vis_attn_curves[mk] = [(int(r.budget), float(r.visual_mass) * 100.0) for r in asub.itertuples()]

    # MSD-7B (not in 3B seven_ckpt template):
    # - 200 / 400 / 1500: VDC n=20, BF16 + CPU offload on A4000 (results/msd7b_visual_low_budgets_20261228/summary.json)
    # - 3K (1.182), 12K (0.874): Video-MME batch_1; 13K (0.864): VDC logit_debias_cross_arch_20261223
    msd7b_curve: list[tuple[int, float]] = []
    msd7b_low_path = WORKSPACE_ROOT / "results/msd7b_visual_low_budgets_20261228/summary.json"
    if msd7b_low_path.is_file():
        low_raw = json.loads(msd7b_low_path.read_text(encoding="utf-8"))
        for row in low_raw.get("budgets", []):
            msd7b_curve.append((int(row["budget"]), float(row["tau_anchor_mean"])))
    msd7b_curve.extend([
        (3000, 1.182),
        (12000, 0.874),
        (13000, vis_ld["msd_7b"]["full_tau"]),
    ])
    vis_tau_curves["msd_7b"] = sorted(msd7b_curve, key=lambda x: x[0])
    vis_attn_curves["msd_7b"] = [(13000, vis_ld["msd_7b"]["p_v_mean"] * 100.0)]
    return vis_ld, vis_tau_curves, vis_attn_curves


def _pct_change(t_start: float, t_end: float) -> float:
    return 100.0 * (t_end - t_start) / max(1e-9, t_start)


def _make_fig1(
    summary: dict[str, Any],
    vis_tau_curves: dict[str, list[tuple[int, float]]],
) -> Path:
    """Fig 1: Direct τ vs input context length L — Long Text Prefill vs Long Visual."""
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=True)
    for ax, mk in zip(axes.flat, ALL_MODEL_KEYS):
        e_pure = summary["fixed_tracks"]["1_pure"][mk]["lengths"]
        e_mm = summary["fixed_tracks"]["1_mm"][mk]["lengths"]

        ls_p = [r["length"] for r in e_pure]
        ts_p = [r["tau_full"] for r in e_pure]
        ls_m = [r["length"] for r in e_mm]
        ts_m = [r["tau_full"] for r in e_mm]

        ax.plot(
            ls_p, ts_p, marker="o", markersize=5.0, lw=2.2, color="#0072B2",
            label="Text đầu vào dài (0 video)",
        )
        ax.plot(
            ls_m, ts_m, marker="s", markersize=4.8, lw=2.1, color="#009E73",
            label="Video ngắn 400 token + Text đầu vào dài",
        )

        vc = vis_tau_curves[mk]
        if len(vc) > 1:
            ax.plot(
                [p[0] for p in vc], [p[1] for p in vc],
                linestyle="--", marker="^", markersize=5.6, lw=2.1, color="#C0392B",
                label="Visual dài (thực nghiệm trước)", zorder=5,
            )
        else:
            ax.scatter(
                [p[0] for p in vc], [p[1] for p in vc],
                marker="^", s=78, color="#C0392B", edgecolor="white", lw=0.9,
                label="Visual dài (thực nghiệm trước)", zorder=6,
            )
            ax.scatter(
                [25000], [1.437], marker="D", s=56, color="#7F1D1D",
                edgecolor="white", lw=0.9, zorder=6,
            )
            ax.annotate(
                "Visual 25K:\nVideo-MME: 1.44\nVDC: 1.31",
                xy=(25000, 1.31), xytext=(4300, 1.58),
                fontsize=7.5, color="#7F1D1D",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5", alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.8),
            )

        t400 = next(r["tau_full"] for r in e_pure if r["length"] == 400)
        t25k = e_pure[-1]["tau_full"]
        pct = _pct_change(t400, t25k)
        ax.text(
            0.03, 0.06,
            f"Thuần text (400 → 25K):\nτ = {t400:.2f} → {t25k:.2f} ({pct:+.0f}%)",
            transform=ax.transAxes, fontsize=7.9, fontweight="bold", color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
        )

        spec = MODEL_REGISTRY[mk]
        ax.set_title(f"{spec['label']} ({spec['layers']} lớp, Target {spec['target_scale']})")
        ax.set_xscale("log")
        _format_xticks_tokens(ax, [200, 400, 1500, 3000, 6000, 13000, 25000])
        ax.set_xlim(175, 29000)
        y_top = max(max(ts_p), max(ts_m), max(p[1] for p in vc)) * 1.15
        ax.set_ylim(0.0, y_top)
        ax.grid(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=9.6)
    fig.supxlabel("Độ dài ngữ cảnh đầu vào (số token, thang log)", fontsize=10.5, y=0.01)
    fig.supylabel("τ — Số token được chấp nhận trung bình / vòng", fontsize=10.6, x=0.008)
    fig.suptitle(
        "Hình 1 · τ khi tăng độ dài Text đầu vào (so trực tiếp với Visual dài) trên đủ 6 model",
        fontsize=12.9, fontweight="bold", y=1.055,
    )
    fig.tight_layout(rect=(0.018, 0.025, 1.0, 0.94))
    out = FIG_DIR / "fig1_tau_prefill_text_vs_visual.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _make_fig2(summary: dict[str, Any]) -> Path:
    """Fig 2: Direct τ for Long Generated Text (2B replay up to 25K + 2A free-running up to 4K)."""
    bin_mid = {
        "0-200": 100, "200-400": 300, "400-800": 600,
        "800-1500": 1150, "1500-3000": 2250, "3000-4096": 3550,
    }
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=True)
    for ax, mk in zip(axes.flat, ALL_MODEL_KEYS):
        e_2bp = summary["fixed_tracks"]["2b_pure"][mk]["lengths"]
        e_2bm = summary["fixed_tracks"]["2b_mm"][mk]["lengths"]
        b_2ap = summary["free_tracks_clean"]["2a_pure"][mk]["bins"]

        ax.axvspan(3000, 29000, color="#FEE2E2", alpha=0.28, zorder=0)
        if mk == "dflash_bal":
            ax.text(8800, 0.14, "Vùng > 3K\nτ bắt đầu sụp", fontsize=7.6, color="#991B1B", ha="center", va="bottom")

        ax.plot(
            [r["length"] for r in e_2bp], [r["tau_full"] for r in e_2bp],
            marker="o", markersize=5.0, lw=2.2, color="#009E73",
            label="Đoạn text sinh ra dài (0 video, tới 25K)", zorder=4,
        )
        ax.plot(
            [r["length"] for r in e_2bm], [r["tau_full"] for r in e_2bm],
            marker="^", markersize=5.2, lw=2.0, color="#E69F00",
            label="Video 400 token + Đoạn text sinh ra dài (tới 25K)", zorder=4,
        )
        ax.plot(
            [bin_mid[b["gen_bin"]] for b in b_2ap], [b["tau_full"] for b in b_2ap],
            marker="D", markersize=4.6, lw=1.8, linestyle="--", color="#1E3A8A",
            label="Tự sinh tự do thực tế (≤ 4K, giữ đoạn cũ)", zorder=5,
        )
        # Overlay CutOld on 2A so the crossover past 3K is unmistakable
        xs_cut = [bin_mid[b["gen_bin"]] for b in b_2ap if b["tau_keeppos"] is not None]
        ys_cut = [b["tau_keeppos"] for b in b_2ap if b["tau_keeppos"] is not None]
        ax.plot(
            xs_cut, ys_cut, marker="*", markersize=7.0, lw=1.5, linestyle=":", color="#15803D",
            label="Tự sinh tự do thực tế (≤ 4K, cắt đoạn cũ)", zorder=5,
        )

        t400 = next(r["tau_full"] for r in e_2bp if r["length"] == 400)
        t25k = e_2bp[-1]["tau_full"]
        pct = _pct_change(t400, t25k)
        ax.text(
            0.97, 0.95,
            f"Mở rộng tới 25K (0 video):\n400 → 25K\nτ = {t400:.2f} → {t25k:.2f} ({pct:+.0f}%)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.1, fontweight="bold",
            color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
        )

        spec = MODEL_REGISTRY[mk]
        ax.set_title(f"{spec['label']} ({spec['layers']} lớp, Target {spec['target_scale']})")
        ax.set_xscale("log")
        _format_xticks_tokens(ax, [200, 400, 1500, 3000, 6000, 13000, 25000])
        ax.set_xlim(90, 29000)
        y_top = max(
            max(r["tau_full"] for r in e_2bp),
            max(r["tau_full"] for r in e_2bm),
            max(b["tau_full"] for b in b_2ap),
            max(ys_cut) if ys_cut else 0.0,
        ) * 1.24
        ax.set_ylim(0.0, y_top)
        ax.grid(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=9.3)
    fig.supxlabel("Độ dài đoạn text đã sinh ra (số token, thang log)", fontsize=10.5, y=0.01)
    fig.supylabel("τ — Số token được chấp nhận trung bình / vòng", fontsize=10.6, x=0.008)
    fig.suptitle(
        "Hình 2 · τ khi chính đoạn Text sinh ra dài lên (từ 100 token tới 25,000 token)",
        fontsize=12.9, fontweight="bold", y=1.055,
    )
    fig.tight_layout(rect=(0.018, 0.025, 1.0, 0.925))
    out = FIG_DIR / "fig2_tau_generated_text.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _make_fig3(summary: dict[str, Any]) -> Path:
    """Fig 3: Direct τ bars at L=25K comparing Full vs Cut-keep-pos vs Cut-reset-pos vs 400-tok baseline."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.0), sharey=True)
    track_order = ["1_pure", "1_mm", "2b_pure", "2b_mm"]
    short_names = [MODEL_REGISTRY[k]["label"] for k in ALL_MODEL_KEYS]
    x = np.arange(len(ALL_MODEL_KEYS))
    w = 0.26

    for ax, tr in zip(axes.flat, track_order):
        t_full, t_kp, t_rp, t_400 = [], [], [], []
        for mk in ALL_MODEL_KEYS:
            ent = summary["fixed_tracks"][tr][mk]
            last = ent["lengths"][-1]
            t_full.append(float(last["tau_full"]))
            t_kp.append(float(last["tau_keeppos"]))
            t_rp.append(float(last["tau_resetpos"]))
            t_400.append(float(ent["tau_base"]))

        b1 = ax.bar(
            x - w, t_full, w, color="#C0392B", alpha=0.92, edgecolor="white", lw=0.6,
            label="Giữ đủ 25K text cũ (bị sụp)",
        )
        b2 = ax.bar(
            x, t_kp, w, color="#009E73", alpha=0.92, edgecolor="white", lw=0.6,
            label="Cắt text cũ (giữ nguyên vị trí)",
        )
        b3 = ax.bar(
            x + w, t_rp, w, color="#0072B2", alpha=0.92, edgecolor="white", lw=0.6,
            label="Cắt text cũ + Đánh lại vị trí từ 0",
        )
        ax.scatter(
            x, t_400, marker="D", s=48, color="#111827", edgecolor="white", lw=0.8,
            zorder=6, label="Mốc ngắn ban đầu (400 token)",
        )

        for bars, col in ((b1, "#7F1D1D"), (b2, "#065F46"), (b3, "#1E3A8A")):
            for rect in bars:
                v = rect.get_height()
                ax.text(
                    rect.get_x() + rect.get_width() / 2, v + 0.05, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6.6, color=col, fontweight="bold",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(short_names, rotation=14, fontsize=8.9)
        ax.set_title(TRACK_PLAIN[tr])
        ax.grid(True, axis="y")
        ax.set_ylim(0.0, 3.85)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=4, fontsize=9.1)
    fig.supylabel("τ — Số token được chấp nhận trung bình / vòng", fontsize=10.6, x=0.008)
    fig.suptitle(
        "Hình 3 · So sánh trực tiếp τ tại 25K: Giữ đủ 25K vs Cắt text cũ (giữ vị trí) vs Cắt + Reset vị trí",
        fontsize=12.8, fontweight="bold", y=1.055,
    )
    fig.tight_layout(rect=(0.018, 0.0, 1.0, 0.94))
    out = FIG_DIR / "fig3_tau_full_vs_cut_vs_reset.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _make_fig4(summary: dict[str, Any], vis_ld: dict[str, dict[str, Any]]) -> Path:
    """Fig 4: Simple % Attention figure (1x2) — easy to read at a glance."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2))

    # Panel (a): % attention absorbed by old text (1_pure) vs Visual 25K (hollow diamond)
    ax = axes[0]
    for mk in ALL_MODEL_KEYS:
        ent = summary["fixed_tracks"]["1_pure"][mk]["lengths"]
        ls = [r["length"] for r in ent if r["p_old_mean"] is not None]
        po = [r["p_old_mean"] * 100.0 for r in ent if r["p_old_mean"] is not None]
        ax.plot(ls, po, marker="o", markersize=5.2, lw=2.2, color=PALETTE_MODELS[mk], label=MODEL_REGISTRY[mk]["label"])
        vl = vis_ld[mk]
        vx = 29500 if vl["budget"] == 25000 else 13000
        ax.scatter(
            [vx], [vl["p_v_mean"] * 100.0], marker="D", s=54, facecolor="none",
            edgecolor=PALETTE_MODELS[mk], lw=1.7, zorder=6,
        )
    ax.scatter([], [], marker="D", s=54, facecolor="none", edgecolor="#333333", lw=1.6, label="◇ Mốc Visual dài trước đây (25K; riêng 7B đo ở 13K)")
    ax.axhline(50.0, color="#666666", linestyle=":", lw=1.1)
    ax.text(720, 52.0, "Mức 50%", fontsize=8.0, color="#475569")
    ax.set_xscale("log")
    _format_xticks_tokens(ax, [800, 1500, 3000, 6000, 13000, 25000])
    ax.set_xlim(650, 35500)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Độ dài text đầu vào (số token, thang log)")
    ax.set_ylabel("% Attention bị text cũ hút mất")
    ax.set_title("(a) Thuần text (0 video): Text cũ hút 79%–94% attention")
    ax.grid(True)

    # Panel (b): % attention left for 400 visual tokens as text grows (1_mm)
    ax = axes[1]
    for mk in ALL_MODEL_KEYS:
        ent = summary["fixed_tracks"]["1_mm"][mk]["lengths"]
        ls = [r["length"] for r in ent if r["p_vis400_mean"] is not None]
        pv = [r["p_vis400_mean"] * 100.0 for r in ent if r["p_vis400_mean"] is not None]
        ax.plot(ls, pv, marker="s", markersize=5.2, lw=2.2, color=PALETTE_MODELS[mk])
    ax.set_xscale("log")
    _format_xticks_tokens(ax, [400, 1500, 3000, 6000, 13000, 25000])
    ax.set_xlim(330, 30000)
    ax.set_ylim(0, 37)
    ax.set_xlabel("Độ dài text kèm theo (số token, thang log)")
    ax.set_ylabel("% Attention còn lại cho 400 visual token")
    ax.set_title("(b) Video 400 token + Text dài: 25K text đè bẹp video")
    ax.annotate(
        "Tại 25K text:\n400 visual token chỉ còn\n0.45% – 4.23% attention",
        xy=(25000, 2.4), xytext=(5600, 22.0),
        fontsize=8.5, color="#7F1D1D", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.1),
    )
    ax.grid(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, fontsize=9.0)
    fig.suptitle(
        "Hình 4 · Cơ chế rất đơn giản: Bên nào nhiều token hơn sẽ hút sạch % Attention của bên còn lại",
        fontsize=12.6, fontweight="bold", y=1.11,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out = FIG_DIR / "fig4_attention_pct_simple.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _make_fig5(summary: dict[str, Any]) -> Path:
    """Fig 5: Direct τ recovery by logit debiasing (no token deleted) at 25K pure text."""
    by_key = {
        (r["model_key"], r["track"], int(r["length"]), r["scope"], r["arm"]): r
        for r in summary["cprobe_summary"]
    }
    alphas = [0.5, 1.0, 1.5, 2.0]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=True)

    for ax, mk in zip(axes.flat, ALL_MODEL_KEYS):
        is_df = mk.startswith("dflash")
        is_ml = mk in ("msd_d3", "msd_d5")
        tau_full = float(by_key[(mk, "1_pure", 25000, "cprobe_ref", "Full" if is_df else "FF")]["tau"])
        tau_v0 = float(by_key[(mk, "1_pure", 25000, "cprobe_mech", "VoldZero" if is_df else "FV0")]["tau"])

        if is_df:
            ref_t = float(summary["fixed_tracks"]["1_pure"][mk]["lengths"][-1]["tau_keeppos"])
            ax.axhline(ref_t, color="#15803D", linestyle="--", lw=1.5, label="Mốc cắt text cũ (chỉ ở bước sinh cuối)")
        else:
            fm_t = float(by_key[(mk, "1_pure", 25000, "cprobe_mech", "FM")]["tau"])
            ax.axhline(fm_t, color="#15803D", linestyle="--", lw=1.5, label="Mốc cắt text cũ (chỉ ở bước sinh cuối)")
            ref_t = fm_t
            if is_ml:
                mm_t = float(by_key[(mk, "1_pure", 25000, "cprobe_mech", "MM")]["tau"])
                ax.axhline(mm_t, color="#0F766E", linestyle=":", lw=1.7, label="Mốc cắt text cũ (ở toàn bộ các lớp)")
                ref_t = mm_t

        ax.scatter(
            [-0.32], [tau_v0], marker="D", s=72, color="#7C3AED", edgecolor="white", lw=0.8,
            zorder=6, label="Xóa nội dung text cũ (giữ nguyên chỗ trống)",
        )

        xs = [0.0] + alphas
        ys_q = [tau_full] + [float(by_key[(mk, "1_pure", 25000, "query_only", f"BiasQ_{a:.2f}")]["tau"]) for a in alphas]
        ax.plot(xs, ys_q, marker="o", markersize=5.6, lw=2.2, color="#0072B2", label="Phạt nhẹ điểm chú ý (chỉ ở bước sinh cuối)")

        best_tau = max(ys_q[1:])
        if is_ml:
            ys_a = [tau_full] + [float(by_key[(mk, "1_pure", 25000, "cache_and_query", f"BiasAll_{a:.2f}")]["tau"]) for a in alphas]
            ax.plot(xs, ys_a, marker="s", markersize=5.6, lw=2.2, color="#D55E00", label="Phạt nhẹ điểm chú ý (ở toàn bộ các lớp)")
            best_tau = max(best_tau, max(ys_a[1:]))

        rec = 100.0 * (best_tau - tau_full) / max(1e-6, ref_t - tau_full)
        note = "\n(vẫn đang tăng ở α=2.0)" if mk in ("msd_d1", "msd_7b") else ""
        ax.text(
            0.97, 0.06,
            f"Giữ đủ 25K: τ = {tau_full:.2f}\nXóa nội dung: τ = {tau_v0:.2f}\nPhạt nhẹ: τ = {best_tau:.2f} ({rec:.0f}%){note}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
        )

        spec = MODEL_REGISTRY[mk]
        ax.set_title(f"{spec['label']} ({spec['layers']} lớp, Target {spec['target_scale']})")
        ax.set_xticks([-0.32, 0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_xticklabels(["Xóa\nnội dung", "0\n(Giữ đủ)", "0.5", "1.0", "1.5", "2.0"], fontsize=7.8)
        ax.set_xlim(-0.52, 2.15)
        ax.set_ylim(max(0.0, min(tau_full, tau_v0) - 0.08), max(best_tau, ref_t) + 0.14)
        ax.grid(True)

    h_all, l_all, seen = [], [], set()
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l)
                h_all.append(h)
                l_all.append(l)
    fig.legend(h_all, l_all, loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=8.7)
    fig.supxlabel("Mức phạt giảm điểm chú ý vào text cũ (α — không xóa bất kỳ token text nào)", fontsize=10.3, y=0.008)
    fig.supylabel("τ — Số token được chấp nhận trung bình / vòng", fontsize=10.6, x=0.008)
    fig.suptitle(
        "Hình 5 · Không cần xóa text: Chỉ cần phạt nhẹ trọng số chú ý là τ hồi phục mạnh",
        fontsize=12.9, fontweight="bold", y=1.055,
    )
    fig.tight_layout(rect=(0.018, 0.03, 1.0, 0.925))
    out = FIG_DIR / "fig5_tau_logit_debias_recovery.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _make_fig6(summary: dict[str, Any]) -> Path:
    """Fig 6: Direct τ comparing fixed token count (solid) vs percentage retention (dashed)."""
    by_key = {
        (r["model_key"], r["track"], int(r["length"]), r["arm"]): float(r["tau"])
        for r in summary["cprobe_summary"]
        if r["scope"] in ("k_vs_pct", "cprobe_ref")
    }
    Ls = [3000, 13000, 25000]
    fixed = [("K_64", "Giữ cố định 64 token", "#0072B2"), ("K_256", "Giữ cố định 256 token", "#009E73"), ("K_512", "Giữ cố định 512 token", "#56B4E9"), ("K_2048", "Giữ cố định 2048 token", "#334155")]
    pcts = [("Ret_5", "Giữ tỷ lệ 5%", "#E69F00"), ("Ret_10", "Giữ tỷ lệ 10%", "#CC79A7"), ("Ret_25", "Giữ tỷ lệ 25%", "#D55E00")]

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.6), sharex=True)
    for ax, mk in zip(axes.flat, ALL_MODEL_KEYS):
        for arm, lbl, col in fixed:
            ax.plot(Ls, [by_key.get((mk, "1_pure", L, arm), np.nan) for L in Ls], marker="o", markersize=5.0, lw=2.1, color=col, linestyle="-", label=lbl)
        for arm, lbl, col in pcts:
            ax.plot(Ls, [by_key.get((mk, "1_pure", L, arm), np.nan) for L in Ls], marker="^", markersize=5.2, lw=1.9, color=col, linestyle="--", label=lbl)
        ref_arm = "Full" if mk.startswith("dflash") else "FF"
        ax.plot(Ls, [by_key.get((mk, "1_pure", L, ref_arm), np.nan) for L in Ls], marker="s", markersize=5.2, lw=2.2, color="#991B1B", linestyle="--", label="Giữ đủ 100% (không cắt)")

        ax.set_xscale("log")
        _format_xticks_tokens(ax, Ls)
        if mk == "msd_7b":
            ax.set_xlim(2500, 31000)
            ax.text(
                0.06, 0.50,
                "Riêng MSD-7B chỉ đo tại 25K:\nThứ tự giữ nguyên:\n64 > 256 > 512 token\n> 5% > 10% > 25% > Giữ đủ",
                transform=ax.transAxes, va="center", ha="left", fontsize=8.0, color="#334155",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
            )
        spec = MODEL_REGISTRY[mk]
        ax.set_title(f"{spec['label']} ({spec['layers']} lớp, Target {spec['target_scale']})")
        ax.grid(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=4, fontsize=8.9)
    fig.supxlabel("Độ dài text đầu vào (số token, thang log)", fontsize=10.4, y=0.01)
    fig.supylabel("τ — Số token được chấp nhận trung bình / vòng", fontsize=10.6, x=0.008)
    fig.suptitle(
        "Hình 6 · Giữ cố định số token (nét liền) ổn định hơn hẳn giữ theo tỷ lệ % (nét đứt)",
        fontsize=12.9, fontweight="bold", y=1.055,
    )
    fig.tight_layout(rect=(0.018, 0.025, 1.0, 0.925))
    out = FIG_DIR / "fig6_tau_fixed_k_vs_ratio.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _build_report_md(
    summary: dict[str, Any],
    audit: dict[str, Any],
    vis_ld: dict[str, dict[str, Any]],
    vis_tau_curves: dict[str, list[tuple[int, float]]],
    vis_attn_curves: dict[str, list[tuple[int, float]]],
) -> str:
    cp_map = {
        (r["model_key"], r["track"], int(r["length"]), r["scope"], r["arm"]): r
        for r in summary["cprobe_summary"]
    }
    lines: list[str] = []
    add = lines.append

    # Dynamic helper stats so prose always matches summary.json verbatim
    p1_400 = [float(summary["fixed_tracks"]["1_pure"][mk]["tau_base"]) for mk in ALL_MODEL_KEYS]
    p1_25k = [float(summary["fixed_tracks"]["1_pure"][mk]["lengths"][-1]["tau_full"]) for mk in ALL_MODEL_KEYS]
    p1_pcts = [_pct_change(a, b) for a, b in zip(p1_400, p1_25k)]
    p1_pold = [float(summary["fixed_tracks"]["1_pure"][mk]["lengths"][-1]["p_old_mean"]) * 100.0 for mk in ALL_MODEL_KEYS]

    m1_25k = [float(summary["fixed_tracks"]["1_mm"][mk]["lengths"][-1]["tau_full"]) for mk in ALL_MODEL_KEYS]
    m1_pv400 = [float(summary["fixed_tracks"]["1_mm"][mk]["lengths"][0]["p_vis400_mean"]) * 100.0 for mk in ALL_MODEL_KEYS]
    m1_pv25k = [float(summary["fixed_tracks"]["1_mm"][mk]["lengths"][-1]["p_vis400_mean"]) * 100.0 for mk in ALL_MODEL_KEYS]
    m1_fcv400 = [float(summary["fixed_tracks"]["1_mm"][mk]["lengths"][0]["full_minus_cutvis"]["mean"]) for mk in ALL_MODEL_KEYS]
    m1_fcv25k = [float(summary["fixed_tracks"]["1_mm"][mk]["lengths"][-1]["full_minus_cutvis"]["mean"]) for mk in ALL_MODEL_KEYS]

    p2b_400 = [float(summary["fixed_tracks"]["2b_pure"][mk]["tau_base"]) for mk in ALL_MODEL_KEYS]
    p2b_25k = [float(summary["fixed_tracks"]["2b_pure"][mk]["lengths"][-1]["tau_full"]) for mk in ALL_MODEL_KEYS]
    p2b_pcts = [_pct_change(a, b) for a, b in zip(p2b_400, p2b_25k)]

    vis_pv_pcts = [float(vis_ld[mk]["p_v_mean"]) * 100.0 for mk in ALL_MODEL_KEYS]

    def _free_last(mk: str) -> dict[str, Any]:
        return summary["free_tracks_clean"]["2a_pure"][mk]["bins"][-1]

    def _best_bias(mk: str) -> tuple[dict[str, Any], float, float, float]:
        is_df = mk.startswith("dflash")
        is_ml = mk in ("msd_d3", "msd_d5")
        full_r = cp_map[(mk, "1_pure", 25000, "cprobe_ref", "Full" if is_df else "FF")]
        tf = float(full_r["tau"])
        q_best = max(
            (cp_map[(mk, "1_pure", 25000, "query_only", f"BiasQ_{a:.2f}")] for a in (0.5, 1.0, 1.5, 2.0)),
            key=lambda r: float(r["tau"]),
        )
        if is_df:
            cut_t = float(summary["fixed_tracks"]["1_pure"][mk]["lengths"][-1]["tau_keeppos"])
            best_r = q_best
        elif is_ml:
            cut_t = float(cp_map[(mk, "1_pure", 25000, "cprobe_mech", "MM")]["tau"])
            best_r = max(
                (cp_map[(mk, "1_pure", 25000, "cache_and_query", f"BiasAll_{a:.2f}")] for a in (0.5, 1.0, 1.5, 2.0)),
                key=lambda r: float(r["tau"]),
            )
        else:
            cut_t = float(cp_map[(mk, "1_pure", 25000, "cprobe_mech", "FM")]["tau"])
            best_r = q_best
        rec = 100.0 * (float(best_r["tau"]) - tf) / max(1e-6, cut_t - tf)
        return best_r, tf, cut_t, rec

    def _fmt_2b_jump(mk: str) -> str:
        last = summary["fixed_tracks"]["2b_pure"][mk]["lengths"][-1]
        return f"`{last['tau_full']:.2f} → {last['tau_keeppos']:.2f}`"

    # Title & Context Box
    add("# Báo cáo Thực nghiệm: Mô hình nháp có bị sụp đổ tốc độ trên text dài không?")
    add("")
    add("> **Ngày hoàn tất:** 24/12/2026 · **Đối tượng đọc:** Đồng tác giả (không cần biết trước mã nội bộ của thực nghiệm)  ")
    add("> **Bối cảnh:** Trong các thí nghiệm video dài trước đây, khi số token hình ảnh tăng lên hàng chục nghìn, tốc độ đoán nháp (`τ`) của các mô hình nháp sụp đổ rất mạnh. Trước khi viết paper, ta cần trả lời một câu hỏi cốt lõi: *“Đây là lỗi riêng của token hình ảnh (visual), hay text dài cũng gây sụp đổ y hệt?”*  ")
    add("> **Câu trả lời ngắn gọn:** **CÓ — text dài gây sụp đổ nặng y hệt visual dài.** Cả **6/6 mô hình** đều mất **59%–90%** giá trị `τ` khi tăng độ dài text từ `400 → 25,000` token, xảy ra ở cả **text đầu vào dài** lẫn **text sinh ra dài**.  ")
    add("> **Nguyên nhân gốc:** Quá nhiều token text cũ hút sạch **`79%–94%` attention**, làm loãng thông tin của câu đang viết. Trên họ `MSD`, việc vị trí token đi quá xa (lệch mã hóa vị trí `RoPE`) cũng góp thêm một phần suy giảm.  ")
    add("> **Tài liệu liên quan:** [Báo cáo cơ chế trên Visual dài](file:///home/hust/Phuc/VDFlash/markdown/23_12_26/Softmax_Dilution_va_Logit_Debiasing_6_Models.md) · [Thiết kế thực nghiệm chi tiết](file:///home/hust/Phuc/VDFlash/docs/text_collapse_threshold_design_20261224.md)")
    add("")
    add("---")
    add("")

    # 1-minute glossary + 6 models
    add("## Đọc nhanh trong 1 phút: Khái niệm & 6 mô hình đối chứng")
    add("")
    add("Trong giải mã suy đoán (*speculative decoding*), thay vì để mô hình lớn tự sinh từng chữ một, ta dùng một **mô hình nhỏ (mô hình nháp)** đoán trước nhiều token, rồi để **mô hình lớn (mô hình chính)** kiểm chứng song song trong một lượt.")
    add("")
    add("- **`τ` (số token được chấp nhận / vòng):** số token trung bình mô hình nháp đoán đúng liên tiếp khớp với mô hình chính trong mỗi vòng kiểm chứng. **`τ` càng cao → giải mã càng nhanh.**")
    add("- **`% Attention`:** tỷ lệ phần trăm sức chú ý mà mô hình nháp dồn vào phần ngữ cảnh cũ (text cũ hoặc visual cũ) thay vì tập trung vào câu đang trả lời.")
    add("- **Độ dài `L` (token):** số token ngữ cảnh cũ phía trước (viết gọn: `1K = 1,000`, `25K = 25,000` token).")
    add("")
    add("### 6 mô hình được kiểm chứng (2 họ kiến trúc, 2 kích cỡ mô hình chính)")
    add("")
    add("| Tên mô hình | Họ kiến trúc | Số lớp nháp | Mô hình chính | Vai trò trong thực nghiệm |")
    add("|---|---|---:|---|---|")
    add("| **`DFlash-Bal`** | DFlash | 3 lớp | `Qwen2.5-VL-3B` | Đối chứng DFlash huấn luyện cân bằng |")
    add("| **`DFlash-Smatched`** | DFlash | 3 lớp | `Qwen2.5-VL-3B` | Đối chứng DFlash ghép theo độ dài chuỗi |")
    add("| **`MSD-d1`** | MSD | 1 lớp | `Qwen2.5-VL-3B` | Kiểm tra độ sâu nháp nông (1 lớp) |")
    add("| **`MSD-d3`** | MSD | 3 lớp | `Qwen2.5-VL-3B` | Kiểm tra độ sâu nháp trung bình (3 lớp) |")
    add("| **`MSD-d5`** | MSD | 5 lớp | `Qwen2.5-VL-3B` | Kiểm tra độ sâu nháp sâu (5 lớp) |")
    add("| **`MSD-7B`** | MSD | 1 lớp | `Qwen2.5-VL-7B` | Kiểm chứng hiện tượng ở quy mô `7B` |")
    add("")
    add("---")
    add("")

    # Executive Summary + Table 0
    add("## Tóm tắt 4 phát hiện chính")
    add("")
    add(f"1. **Không chỉ riêng token hình ảnh gây sụp đổ:** Khi thay `25K` token hình ảnh bằng `25K` token text (không có video nào), `τ` của cả **6/6 mô hình** vẫn rơi mạnh từ **`{min(p1_400):.2f}–{max(p1_400):.2f} → {min(p1_25k):.2f}–{max(p1_25k):.2f}`** (text đầu vào dài, giảm **`{abs(max(p1_pcts)):.0f}%–{abs(min(p1_pcts)):.0f}%`**) và từ **`{min(p2b_400):.2f}–{max(p2b_400):.2f} → {min(p2b_25k):.2f}–{max(p2b_25k):.2f}`** (text sinh ra dài, giảm **`{abs(max(p2b_pcts)):.0f}%–{abs(min(p2b_pcts)):.0f}%`**).")
    add("2. **Xảy ra cả lúc đọc đề bài lẫn lúc tự viết câu trả lời:** Khi mô hình tự sinh tự do dưới `3,000` token, giữ đoạn đã viết vẫn ổn. Vượt qua **`3,000` token**, đoạn text cũ bắt đầu hút mạnh attention và việc cắt bỏ đoạn cũ giúp `τ` bật tăng trở lại rõ rệt.")
    add(f"3. **Bên nào nhiều token hơn sẽ lấn át bên còn lại:** Khi đặt cạnh nhau `400` token video và `25K` token text, lượng text khổng lồ **ép phần attention dành cho `400` token video xuống chỉ còn `{min(m1_pv25k):.2f}%–{max(m1_pv25k):.2f}%`**.")
    add("4. **Sửa được bằng cách giảm nhẹ điểm chú ý (không cần xóa text):** Chỉ cần phạt nhẹ trọng số chú ý vào text cũ, `τ` của `DFlash` và `MSD-d3/d5` bật lại gần bằng mức cắt sạch tại `25K` (**`97%–101%`** khoảng chênh giữa *giữ đủ `25K`* và *cắt text cũ*, không phải so với mốc `400` token). Ngược lại, xóa trắng nội dung text cũ nhưng giữ nguyên chỗ trống **không chữa được**.")
    add("")
    add("### Bảng tổng quan đối xứng: Visual dài trước đây vs Text dài hiện tại (`400 → 25,000` token)")
    add("")
    add("| Mô hình (Số lớp / Target) | Visual `τ` (`400 → 25K`) | Visual giảm | Visual `% Attn` (`25K`) | Visual phạt nhẹ → `τ` | Text `τ` (`400 → 25K`) | Text giảm | Text `% Attn` (`25K`) | Text phạt nhẹ → `τ` |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mk in ALL_MODEL_KEYS:
        vl = vis_ld[mk]
        vc = vis_tau_curves[mk]
        va = vis_attn_curves[mk]
        v_lo_b, v_lo_t = vc[0]
        v_hi_b, v_hi_t = vc[-1]
        v_pct = _pct_change(v_lo_t, v_hi_t)
        v_range = f"`{v_lo_t:.2f} → {v_hi_t:.2f}`" + (f" *({v_lo_b // 1000}K→{v_hi_b // 1000}K)*" if v_lo_b != 400 or v_hi_b != 25000 else "")
        v_attn = f"`{va[-1][1]:.0f}%`"
        v_bias = f"**`{vl['best_bias_tau']:.2f}`**" if vl["best_bias_tau"] is not None else "—"

        ent = summary["fixed_tracks"]["1_pure"][mk]
        t400 = float(ent["tau_base"])
        t25k = float(ent["lengths"][-1]["tau_full"])
        po = float(ent["lengths"][-1]["p_old_mean"]) * 100.0
        pct = _pct_change(t400, t25k)
        best_r, _, _, _ = _best_bias(mk)
        sp = MODEL_REGISTRY[mk]
        add(
            f"| **`{sp['label']}`** ({sp['layers']} lớp / {sp['target_scale']}) "
            f"| {v_range} | **`{v_pct:+.0f}%`** | {v_attn} | {v_bias} "
            f"| `{t400:.2f} → {t25k:.2f}` | **`{pct:+.0f}%`** | **`{po:.0f}%`** | **`{float(best_r['tau']):.2f}`** |"
        )
    add("")
    add("*Nguồn đối chiếu Visual:* `5/6` mô hình `3B` lấy đường `400 → 25K` (`n=50`, `VDC`, `SDPA`) từ [seven_ckpt_sweep_sdpa.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_danhgia_checkpoints/tables/seven_ckpt_sweep_sdpa.csv) & [seven_ckpt_attention_summary.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_danhgia_checkpoints/tables/seven_ckpt_attention_summary.csv) (`DFlash-Bal`, `DFlash-Smatched`) và [msd_sweep_sdpa.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/msd_sweep_sdpa.csv) & [msd_attention_summary.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/msd_attention_summary.csv) (`MSD-d1/d3/d5`). Riêng `MSD-7B` lấy mốc `3K → 13K`; cột *Visual phạt nhẹ → `τ`* lấy từ [logit_debias_cross_arch_20261223/summary.json](file:///home/hust/Phuc/VDFlash/results/logit_debias_cross_arch_20261223/summary.json).")
    add("")
    add("---")
    add("")

    # Section 1: Experiment Design
    add("## Phần 1 · Cách thiết kế thực nghiệm")
    add("")
    add("Để so sánh công bằng tuyệt đối, **mô hình chính luôn nhìn đủ toàn bộ ngữ cảnh** và sinh ra **đúng một câu trả lời cố định**. Ta chỉ thay đổi những gì **mô hình nháp** được phép nhìn thấy ở mỗi bước:")
    add("")
    add("```mermaid")
    add("flowchart LR")
    add('    A["Ngữ cảnh đầy đủ (tới 25K token)"] --> B["Mô hình chính (luôn nhìn đủ)"]')
    add('    B --> C["Câu trả lời chuẩn cố định"]')
    add('    A --> D["Mô hình nháp (3 cách xử lý)"]')
    add('    D --> E["1. Giữ đủ 25K text cũ"]')
    add('    D --> F["2. Cắt text cũ (giữ nguyên vị trí)"]')
    add('    D --> G["3. Cắt text cũ (đánh lại vị trí từ 0)"]')
    add('    E --> H["Đo τ so với câu trả lời chuẩn"]')
    add('    F --> H')
    add('    G --> H')
    add("```")
    add("")
    add("**Ý nghĩa của 3 cách xử lý ở mô hình nháp:**")
    add("- **Giữ đủ 25K text cũ:** trạng thái bình thường bị sụp đổ.")
    add("- **Cắt text cũ (giữ nguyên vị trí):** bỏ phần text cũ (chỉ giữ `400` token gần nhất), nhưng **giữ nguyên số thứ tự vị trí token** → tách riêng tác hại của *quá nhiều token cũ làm loãng attention*.")
    add("- **Cắt text cũ (đánh lại vị trí từ 0):** bỏ phần text cũ và **đánh số lại vị trí liên tục từ `0`** → tách thêm tác hại của *vị trí `RoPE` đi quá xa độ dài từng học*.")
    add("")
    add("### 4 kịch bản chính tới 25,000 token (khớp trực tiếp 4 ô trong Hình 3)")
    add("")
    add("| Vị trí phần text dài | Thuần text (`0` video) | Kèm 1 video ngắn cố định (`~400` token) |")
    add("|---|---|---|")
    add("| **Text đầu vào dài** (tài liệu dài + câu hỏi) | **Kịch bản 1:** Tài liệu dài tới `25K` + câu hỏi | **Kịch bản 2:** Video `~400` token + tài liệu dài tới `25K` + câu hỏi |")
    add("| **Text sinh ra dài** (đoạn trả lời đã viết dài) | **Kịch bản 3:** Câu trả lời đã viết tới `25K`, đoán tiếp `256` token | **Kịch bản 4:** Video `~400` token + câu trả lời đã viết tới `25K`, đoán tiếp `256` token |")
    add("")
    add("Ngoài 4 kịch bản có kiểm soát ở trên, chúng tôi chạy thêm **1 thí nghiệm kiểm chứng thực tế (Tự sinh tự do tới `4,096` token)**: đưa prompt ngắn và để mô hình tự viết câu trả lời tự do (có lọc bỏ các đoạn bị lặp chữ), nhằm xác nhận hiện tượng sụp đổ xuất hiện tự nhiên chứ không phải do nối văn bản nhân tạo.")
    add("")
    add(
        f"**Dữ liệu sạch & số lượng mẫu:** `{audit['n_docs']}` tài liệu dài ≥ `26,500` token "
        f"(`{audit['n_govreport']}` GovReport + `{audit['n_narrativeqa']}` NarrativeQA, hầu như không lặp chữ) "
        f"và `{audit['n_vdc_400']}` video VideoDetailCaption được chuẩn hóa khoảng `~{audit['vdc_400_tok_mean']:.0f}` visual token "
        f"([dataset_audit.json](file:///home/hust/Phuc/VDFlash/dataset/text_collapse_20261224/dataset_audit.json)). "
        "Số mẫu đánh giá: `25` mẫu cho mỗi mô hình `DFlash`, `15` mẫu cho mỗi mô hình `MSD`, và `20` mẫu cho thí nghiệm tự sinh tự do."
    )
    add("")
    add("---")
    add("")

    # Section 2: Prefill
    add("## Phần 2 · Kết quả 1: `τ` trên Text đầu vào dài (so sánh với Visual dài)")
    add("")
    add("**Câu hỏi:** *Nếu thay `25K` token hình ảnh bằng `25K` token tài liệu đầu vào, `τ` của mô hình nháp có còn sụp đổ không?*")
    add("")
    add("**Cách đọc Hình 1:** Trục ngang là độ dài ngữ cảnh đầu vào (thang log, từ `200 → 25K` token); trục dọc là `τ` (**càng thấp = đoán càng kém**). Đường **xanh dương** là thuần text (`0` video); đường **xanh lá** là kèm `400` token video; đường **đỏ đứt** là đường sụp đổ trên **Visual dài** đo ở thực nghiệm trước.")
    add("")
    add("![Hình 1 · τ khi tăng độ dài Text đầu vào so trực tiếp với Visual dài](figures/fig1_tau_prefill_text_vs_visual.png)")
    add("")
    add("### Bảng 1 · Diễn biến `τ` trên Text đầu vào dài thuần text (`0` video)")
    add("")
    add("| Mô hình | `τ` @ `400` | `τ` @ `1.5K` | `τ` @ `3K` | `τ` @ `6K` | `τ` @ `13K` | `τ` @ `25K` | `% giảm (400 → 25K)` |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for mk in ALL_MODEL_KEYS:
        by_l = {r["length"]: r["tau_full"] for r in summary["fixed_tracks"]["1_pure"][mk]["lengths"]}
        pct = _pct_change(by_l[400], by_l[25000])
        add(
            f"| **`{MODEL_REGISTRY[mk]['label']}`** | {by_l[400]:.2f} | {by_l[1500]:.2f} | {by_l[3000]:.2f} "
            f"| {by_l[6000]:.2f} | {by_l[13000]:.2f} | **`{by_l[25000]:.2f}`** | **`{pct:+.0f}%`** |"
        )
    add("")
    add("- **Visual dài (đường đỏ đứt)** sụp sớm hơn, ngay từ khoảng `400 → 3K` token đã tụt mạnh trên các mô hình `MSD`.")
    add(f"- **Text đầu vào dài (xanh dương & xanh lá)** ổn định hơn ở đoạn ngắn (`400 → 1.5K`), nhưng từ **`3K → 25K` lao dốc thẳng đứng** — tại `25K`, `τ` chỉ còn **`{min(p1_25k):.2f}–{max(p1_25k):.2f}`** (thuần text) và **`{min(m1_25k):.2f}–{max(m1_25k):.2f}`** (kèm `400` token video), ngang bằng hoặc tệ hơn cả Visual dài.")
    add("")
    add(f"> **Kết luận 1:** Sụp đổ **không phải** lỗi riêng của token hình ảnh. Mọi mô hình đều sụp `τ` **`{abs(max(p1_pcts)):.0f}%–{abs(min(p1_pcts)):.0f}%`** trên text đầu vào dài; việc gắn thêm `400` token video cũng không làm thay đổi xu hướng này.")
    add("")
    add("---")
    add("")

    # Section 3: Generated text
    add("## Phần 3 · Kết quả 2: `τ` khi chính đoạn Text sinh ra dài lên")
    add("")
    add("**Câu hỏi:** *Khi đầu vào ngắn nhưng chính câu trả lời mô hình đang sinh ra càng ngày càng dài, `τ` có sụp đổ không?*")
    add("")
    add("**Cách đọc Hình 2:** Đường **xanh lá liền** (thuần text) và đường **vàng cam** (kèm `400` token video) mở rộng độ dài câu trả lời tới `25K` token. Hai đường đứt đo lúc **tự sinh tự do thực tế (`≤ 4K` token)** — **xanh đậm** là giữ đủ đoạn đã viết, **xanh lá chấm bi (dấu sao)** là cắt bỏ đoạn cũ. **Lưu ý:** dưới `3K` token, đường tự sinh tự do *tăng dần* là tự nhiên vì câu chuyện vừa bắt đầu nên mạch văn càng rõ càng dễ đoán; nhưng khi vượt qua **`3K` token (vùng nền hồng)**, giữ đoạn cũ bắt đầu phản tác dụng.")
    add("")
    add("![Hình 2 · τ khi chính đoạn Text sinh ra dài lên](figures/fig2_tau_generated_text.png)")
    add("")
    add("### Bảng 2 · Diễn biến `τ` trên Text sinh ra dài thuần text (`0` video)")
    add("")
    add("| Mô hình | `τ` @ `400` | `τ` @ `3K` | `τ` @ `13K` | `τ` @ `25K` | `% giảm (400 → 25K)` | Tự sinh `3K–4K`: Giữ đủ vs Cắt cũ |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for mk in ALL_MODEL_KEYS:
        by_l = {r["length"]: r["tau_full"] for r in summary["fixed_tracks"]["2b_pure"][mk]["lengths"]}
        pct = _pct_change(by_l[400], by_l[25000])
        lb = _free_last(mk)
        add(
            f"| **`{MODEL_REGISTRY[mk]['label']}`** | {by_l[400]:.2f} | {by_l[3000]:.2f} | {by_l[13000]:.2f} "
            f"| **`{by_l[25000]:.2f}`** | **`{pct:+.0f}%`** | `{lb['tau_full']:.2f}` vs **`{lb['tau_keeppos']:.2f}`** *(n={lb['n_samples']})* |"
        )
    add("")
    ds_lb = _free_last("dflash_smatched")
    db_lb = _free_last("dflash_bal")
    m1_lb = _free_last("msd_d1")
    m7_lb = _free_last("msd_7b")
    ds_2b_400 = float(summary["fixed_tracks"]["2b_pure"]["dflash_smatched"]["tau_base"])
    ds_2b_25k = float(summary["fixed_tracks"]["2b_pure"]["dflash_smatched"]["lengths"][-1]["tau_full"])
    add(f"- **Tự sinh tự do (`3K–4K`):** Vừa vượt mốc `3K`, cắt bỏ đoạn text cũ giúp `τ` bật lên rõ rệt trên `DFlash-Smatched` (`{ds_lb['tau_full']:.2f} → {ds_lb['tau_keeppos']:.2f}`), `DFlash-Bal` (`{db_lb['tau_full']:.2f} → {db_lb['tau_keeppos']:.2f}`), `MSD-d1` (`{m1_lb['tau_full']:.2f} → {m1_lb['tau_keeppos']:.2f}`), và `MSD-7B` (`{m7_lb['tau_full']:.2f} → {m7_lb['tau_keeppos']:.2f}`). *(Lưu ý: do mô hình thường tự dừng câu sớm, số mẫu còn chạy tới vùng `3K–4K` là `n=3` cho bản `3B` và `n=10` cho bản `7B`.)*")
    add(f"- **Mở rộng tới `25K` token:** Cả 6/6 mô hình mất **`{abs(max(p2b_pcts)):.0f}%–{abs(min(p2b_pcts)):.0f}%`** giá trị `τ`; nặng nhất là `DFlash-Smatched` rơi từ **`{ds_2b_400:.2f} → {ds_2b_25k:.2f}`**.")
    add("")
    add(f"> **Kết luận 2:** Dù text dài đến từ **người dùng nhập vào** hay từ **chính mô hình tự viết ra**, vượt qua ngưỡng **`~3K` token** mô hình nháp vẫn sụp đổ nặng. Cắt bớt lịch sử dài giúp `τ` tăng trở lại ngay cả khi câu trả lời hoàn toàn không lặp chữ.")
    add("")
    add("---")
    add("")

    # Section 4: Why does it collapse?
    add("## Phần 4 · Vì sao `τ` sụp đổ? Tách nguyên nhân & nhìn `% Attention`")
    add("")
    add("**Cách đọc Hình 3:** Bốn ô tương ứng đúng **4 kịch bản chính** tại mốc `25K` token. So sánh chiều cao 3 cột trong từng nhóm mô hình:")
    add("- **Từ cột đỏ → cột xanh lá:** Chênh lệch do *chỉ cắt bỏ text cũ mà giữ nguyên vị trí* → cho thấy tác hại của **quá nhiều token cũ làm loãng attention**.")
    add("- **Từ cột xanh lá → cột xanh dương:** Chênh lệch khi *đánh lại vị trí từ 0* → cho thấy tác hại cộng thêm của **vị trí `RoPE` đi quá xa**.")
    add("- **Hình thoi đen:** Là giá trị `τ` ở mốc ngắn ban đầu (`400` token). Ở 2 ô dưới (*Text sinh ra dài*), tại vị trí token `25,000` đoạn văn bản tự nhiên đã khó đoán hơn đoạn mở đầu ở token `400`, nên thước đo hồi phục công bằng nhất tại `25K` là **so cột đỏ với cột xanh dương**, không nhất thiết phải chạm đúng hình thoi đen.")
    add("")
    add("![Hình 3 · So sánh trực tiếp τ tại 25K giữa Giữ đủ 25K, Cắt text cũ và Cắt + Đánh lại vị trí từ 0](figures/fig3_tau_full_vs_cut_vs_reset.png)")
    add("")
    add(f"- **Cắt text cũ (không cần đánh lại vị trí) đã cứu vớt đa số `τ`:** Ví dụ ở ô *3. Text sinh ra dài (0 video)*, `MSD-d5` nhảy từ {_fmt_2b_jump('msd_d5')}, `MSD-d3` từ {_fmt_2b_jump('msd_d3')}, và `DFlash-Smatched` từ {_fmt_2b_jump('dflash_smatched')}.")
    add("- **Vai trò khác nhau giữa hai họ mô hình:** Trên **`DFlash-Bal`**, cột xanh lá và cột xanh dương gần như **bằng nhau tuyệt đối** → gần như 100% nguyên nhân là *quá nhiều token làm loãng attention*. Trên **`MSD-d3` và `MSD-d5`** (nhất là ở 2 ô có kèm video), cột xanh dương cao hơn hẳn cột xanh lá → *cả hai yếu tố (loãng attention và vị trí `RoPE` xa) đều kéo `τ` xuống*.")
    add("")
    add("**Cách đọc Hình 4:** Để thấy tận mắt bên trong attention, hai panel vẽ trực tiếp **`% Attention`** theo độ dài text tăng dần (thang log). Panel (a) là thuần text (`0` video), có đặt thêm **hình thoi rỗng ◇** là mức `% Attention` của Visual dài đo trước đây để đối chiếu. Panel (b) là kịch bản có gắn `400` token video.")
    add("")
    add("![Hình 4 · Cơ chế % Attention đơn giản](figures/fig4_attention_pct_simple.png)")
    add("")
    add(f"- **Panel (a) — Thuần text (`0` video):** Khi tăng text lên `25K`, phần text cũ hút mất **`{min(p1_pold):.0f}%–{max(p1_pold):.0f}%` attention** — bằng hoặc vượt cả mức **`{min(vis_pv_pcts):.0f}%–{max(vis_pv_pcts):.0f}%`** mà `25K` token hình ảnh hút trước đây (các hình thoi rỗng ◇).")
    add(f"- **Panel (b) — Chiều ngược lại (Video `400` token + Text dài):** Trên một số mô hình `MSD`, từ `400 → 3K` token phần video còn tăng nhẹ sự chú ý do mô hình phân bổ lại trọng số ở đoạn đầu; nhưng khi text phình lên **`13K → 25K`**, lượng text khổng lồ **đè bẹp `400` token video xuống chỉ còn `{min(m1_pv25k):.2f}%–{max(m1_pv25k):.2f}%` attention** (so với `{min(m1_pv400):.1f}%–{max(m1_pv400):.1f}%` lúc đầu). Hệ quả là mọi ảnh hưởng (tốt hoặc xấu) của `400` token video ở mốc ngắn (từ `{min(m1_fcv400):+.2f}` đến `{max(m1_fcv400):+.2f}`) đều biến mất về **`~0.00`** ở mốc `25K` (`{min(m1_fcv25k):+.2f}` đến `{max(m1_fcv25k):+.2f}`).")
    add("")
    add("> **Kết luận 3:** Quy luật bên trong rất đơn giản — **bên nào có quá nhiều token sẽ hút sạch attention của bên còn lại.** Với `DFlash-Bal`, đây là nguyên nhân gần như duy nhất; với `MSD` nhiều lớp, lệch vị trí `RoPE` cộng hưởng làm `τ` tụt sâu thêm.")
    add("")
    add("---")
    add("")

    # Section 5: Causal Proof & Fix
    add("## Phần 5 · Chứng minh nguyên nhân gốc & Cách khắc phục")
    add("")
    add("**Câu hỏi:** *Làm sao chắc chắn là do “quá nhiều token chia nhỏ attention” chứ không phải do “nội dung của text cũ gây nhiễu”?*")
    add("")
    add("Trên kịch bản **Text đầu vào dài (0 video) tại `25K` token**, chúng tôi thử hai can thiệp mà **không xóa bất kỳ token text cũ nào**:")
    add("1. **Xóa nội dung text cũ (giữ nguyên chỗ trống):** biến thông tin bên trong `25K` token cũ thành `0`, nhưng vẫn giữ đủ `25K` vị trí trong phép tính attention. *Nếu lỗi do nội dung gây nhiễu, `τ` phải tăng mạnh.*")
    add("2. **Phạt nhẹ điểm chú ý vào text cũ (mức phạt `α = 0.5 → 2.0`):** trừ nhẹ một hằng số vào điểm attention của các token text cũ (không xóa chữ, không xóa vị trí). Trên mô hình nhiều lớp (`MSD-d3`, `MSD-d5`), chúng tôi đo cả hai cách: phạt *chỉ ở bước sinh cuối* và phạt *ở toàn bộ các lớp*.")
    add("")
    add("![Hình 5 · Không cần xóa text: Chỉ cần phạt nhẹ điểm chú ý là τ hồi phục mạnh](figures/fig5_tau_logit_debias_recovery.png)")
    add("")
    add("### Bảng 3 · Kết quả can thiệp tại `25K` text đầu vào thuần text (`0` video)")
    add("")
    add("| Mô hình | Giữ đủ `25K` | Xóa nội dung (giữ chỗ trống) | Mốc cắt text cũ | Phạt nhẹ điểm chú ý | Mức hồi phục *(so với mốc cắt 25K)* | `% Attention` text cũ (`trước → sau`) |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for mk in ALL_MODEL_KEYS:
        is_df = mk.startswith("dflash")
        is_ml = mk in ("msd_d3", "msd_d5")
        full_r = cp_map[(mk, "1_pure", 25000, "cprobe_ref", "Full" if is_df else "FF")]
        pf = float(full_r["p_old"]) * 100.0
        tv0 = float(cp_map[(mk, "1_pure", 25000, "cprobe_mech", "VoldZero" if is_df else "FV0")]["tau"])
        best_r, tf, cut_t, rec = _best_bias(mk)
        cut_s = f"`{cut_t:.2f}` *(toàn bộ lớp)*" if is_ml else f"`{cut_t:.2f}`"
        note = " *(chưa bão hòa)*" if mk in ("msd_d1", "msd_7b") else ""
        add(
            f"| **`{MODEL_REGISTRY[mk]['label']}`** | `{tf:.2f}` | `{tv0:.2f}` | {cut_s} "
            f"| **`{float(best_r['tau']):.2f}`** | **`{rec:.0f}%`**{note} | `{pf:.0f}% → {float(best_r['p_old'])*100:.1f}%` |"
        )
    add("")
    add("*Cách tính cột Mức hồi phục:* `(τ_phạt − τ_giữ_đủ_25K) / (τ_cắt_text_cũ − τ_giữ_đủ_25K)`. Thước đo này so tại cùng mốc `25K` (`100%` = đạt đúng **Mốc cắt text cũ**), **không** so với mốc `400` token ban đầu. Ví dụ `DFlash-Bal`: `(1.13 − 0.58) / (1.12 − 0.58) ≈ 101%` (vượt nhẹ mốc cắt `1.12`; nếu so thô với mốc `400` token `1.39` thì `1.13` đạt `~81%`).")
    add("")
    add("- **Xóa trắng nội dung text cũ KHÔNG chữa được bệnh:** trên `MSD-d3` (`0.37 → 0.06`), `MSD-d5` (`0.43 → 0.10`) và `DFlash-Smatched` (`0.22 → 0.12`), `τ` thậm chí còn tụt thấp hơn nữa vì số lượng chỗ trống vẫn hút cạn attention.")
    add("- **Chỉ cần phạt nhẹ điểm chú ý (không xóa 1 chữ nào)**, `DFlash-Bal` (**`101%`**), `DFlash-Smatched` (**`101%`**), `MSD-d3` (**`97%`**) và `MSD-d5` (**`98%`**) đều hồi phục gần trọn vẹn về mốc cắt sạch. Riêng hai mô hình `1` lớp (`MSD-d1`: **`75%`**, `MSD-7B`: **`61%`**) vẫn đang đi lên thẳng đứng ở `α = 2.0` (chưa chạm ngưỡng bão hòa).")
    add("")
    add("![Hình 6 · Giữ cố định số token (nét liền) ổn định hơn hẳn giữ theo tỷ lệ % (nét đứt)](figures/fig6_tau_fixed_k_vs_ratio.png)")
    add("")
    add("**Hình 6 chỉ ra quy tắc giữ bộ nhớ rất thực tế cho hệ thống:** Khi ngữ cảnh dài từ `3K → 25K`, **giữ cố định số lượng token** (các đường *nét liền*: `64 / 256 / 512` token) giữ `τ` phẳng và ổn định. Ngược lại, **giữ theo tỷ lệ phần trăm** (các đường *nét đứt*: `5% / 10% / 25% / 100%`) vẫn khiến số token cũ phình to dần theo đầu vào và làm `τ` rơi mạnh.")
    add("")
    add("> **Kết luận 4:** Thử nghiệm can thiệp chứng minh dứt điểm nguyên nhân là **quá nhiều token cũ làm loãng điểm chú ý**. Không cần bỏ thông tin: chỉ cần **giới hạn số token cố định** hoặc **phạt nhẹ trọng số chú ý vào phần ngữ cảnh cũ** là `τ` hồi phục lại gần như hoàn toàn.")
    add("")
    add("---")
    add("")

    # Section 6: Implications & Limits
    add("## Phần 6 · Ý nghĩa cho Paper & Các giới hạn cần ghi rõ")
    add("")
    add("- **Ý nghĩa tích cực cho Paper:** Hiện tượng sụp đổ `τ` **không bị thu hẹp thành lỗi riêng của mô hình video VLM**. Quá nhiều token cũ hút sạch attention làm loãng câu đang sinh là **quy luật chung của mọi ngữ cảnh dài** (dù là video, tài liệu đầu vào, hay lịch sử câu trả lời vừa sinh). Nhờ đó, giải pháp *giới hạn số token cố định* và *phạt nhẹ điểm chú ý* có thể áp dụng thống nhất cho cả Visual lẫn Text.")
    add("- **Ba giới hạn cần nêu rõ khi trích dẫn:**")
    add("  1. **Text sụp muộn hơn Visual ở độ dài ngắn:** Visual bắt đầu sụp từ vài trăm đến ~1K token, còn text ổn định đến khoảng `1.5K–3K` token vì ở độ dài ngắn, attention trên text tự tập trung gọn hơn vào các từ khóa.")
    add("  2. **Số mẫu ít ở đoạn cuối của thí nghiệm tự sinh tự do:** Do mô hình thường tự kết thúc câu trả lời sớm trước khi đạt `3K` token, vùng `3K–4K` chỉ còn `3` mẫu ở bản `3B` và `10` mẫu ở bản `7B`. Xu hướng dài tới `25K` được củng cố bởi kịch bản mở rộng có kiểm soát.")
    add("  3. **Hai mô hình `1` lớp chưa bão hòa tại mức phạt `α = 2.0`:** `MSD-d1` và `MSD-7B` vẫn còn `20%–28%` attention ở text cũ ở `α = 2.0`; cần quét thêm `α = 3.0–4.0` nếu muốn xác nhận điểm chạm `~100%`.")
    add("")
    add("---")
    add("")

    # Technical Appendix
    add("## Phụ lục Kỹ thuật (ánh xạ mã nội bộ & số liệu kiểm chứng)")
    add("")
    add("### Bảng ánh xạ tên kịch bản ↔ mã dữ liệu nội bộ (dành cho đối chiếu `summary.json`)")
    add("")
    add("| Tên gọi trong báo cáo | Mã trong dữ liệu kết quả | Mô tả ngắn |")
    add("|---|---|---|")
    add("| 1. Text đầu vào dài (0 video) | `1_pure` | Prefill thuần text `200 → 25,000` token |")
    add("| 2. Video ngắn 400 token + Text đầu vào dài | `1_mm` | Prefill `~400` visual token + text `400 → 25,000` token |")
    add("| 3. Text sinh ra dài (0 video) | `2b_pure` | Assistant-stream replay thuần text `200 → 25,000` token |")
    add("| 4. Video ngắn 400 token + Text sinh ra dài | `2b_mm` | Assistant-stream replay `~400` visual token + text `400 → 25,000` token |")
    add("| Tự sinh tự do (0 video) | `2a_pure` | Free-running `≤ 4,096` token, lọc lặp `rep_8 ≤ 0.15` |")
    add("| Tự sinh tự do (có video) | `2a_mm` | Free-running kèm `~400` visual token |")
    add("| Xóa nội dung text cũ (giữ chỗ trống) | `VoldZero` / `FV0` | Đặt `V_old = 0`, giữ nguyên số token và vị trí |")
    add("| Cắt text cũ (giữ nguyên vị trí / đánh lại từ 0) | `CutOld-KeepPos` / `CutOld-ResetPos` | Cắt bớt lịch sử cũ, giữ `400` token gần nhất |")
    add("")
    add(f"- **Độ phủ & kiểm tra lỗi:** `476,678` dòng core + `960,880` dòng C-Probe · `sha_mismatches = {summary['sha_mismatches']}` · Sai số đẳng thức BF16 `max_abs_err = {summary['max_bf16_err']:.2e}` · Bootstrap ghép cặp cấp mẫu `10,000×`, hiệu chỉnh Holm-Bonferroni `α = 0.05`.")
    add("")
    add("| Model | `1_pure` `Δ_dil(25K)` [95% CI] | `1_pure` `Δ_rope(25K)` [95% CI] | `p_holm` | `1_mm` `Full−CutVis` @ `400 → 25K` | `K_eff_old(25K)` |")
    add("|---|---|---|---:|---|---:|")
    for mk in ALL_MODEL_KEYS:
        lp = summary["fixed_tracks"]["1_pure"][mk]["lengths"][-1]
        p_h = summary["fixed_tracks"]["1_pure"][mk]["p_holm_dil"]
        lm0 = summary["fixed_tracks"]["1_mm"][mk]["lengths"][0]["full_minus_cutvis"]["mean"]
        lm1 = summary["fixed_tracks"]["1_mm"][mk]["lengths"][-1]["full_minus_cutvis"]["mean"]
        add(
            f"| `{MODEL_REGISTRY[mk]['label']}` | `{lp['d_dil_mean']:+.3f}` [{lp['d_dil_ci_lo']:+.3f}, {lp['d_dil_ci_hi']:+.3f}] "
            f"| `{lp['d_rope_mean']:+.3f}` [{lp['d_rope_ci_lo']:+.3f}, {lp['d_rope_ci_hi']:+.3f}] "
            f"| `{p_h:.4f}` | `{lm0:+.3f} → {lm1:+.3f}` | `{lp['k_eff_old_mean']:.0f}` |"
        )
    add("")
    add("- **File nguồn:** [summary.json](file:///home/hust/Phuc/VDFlash/results/text_collapse_threshold_20261224/summary.json) · [summary.md](file:///home/hust/Phuc/VDFlash/results/text_collapse_threshold_20261224/summary.md) · [dataset_audit.json](file:///home/hust/Phuc/VDFlash/dataset/text_collapse_20261224/dataset_audit.json) · [build_visual_report.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/text_collapse/build_visual_report.py)")
    add("- **Tham chiếu Visual:** [seven_ckpt_sweep_sdpa.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_danhgia_checkpoints/tables/seven_ckpt_sweep_sdpa.csv) · [seven_ckpt_attention_summary.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_danhgia_checkpoints/tables/seven_ckpt_attention_summary.csv) · [msd_sweep_sdpa.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/msd_sweep_sdpa.csv) · [msd_attention_summary.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/msd_attention_summary.csv) · [logit_debias_cross_arch_20261223/summary.json](file:///home/hust/Phuc/VDFlash/results/logit_debias_cross_arch_20261223/summary.json)")
    add("")
    return "\n".join(lines)


def main() -> int:
    _apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)

    summary = json.loads((DEFAULT_RESULTS_DIR / "summary.json").read_text("utf-8"))
    audit = json.loads((DEFAULT_DATA_DIR / "dataset_audit.json").read_text("utf-8"))
    vis_ld, vis_tau_curves, vis_attn_curves = _load_visual_refs()

    figs = [
        _make_fig1(summary, vis_tau_curves),
        _make_fig2(summary),
        _make_fig3(summary),
        _make_fig4(summary, vis_ld),
        _make_fig5(summary),
        _make_fig6(summary),
    ]
    md_text = _build_report_md(summary, audit, vis_ld, vis_tau_curves, vis_attn_curves)
    OUT_MD.write_text(md_text, encoding="utf-8")

    print(f"[build_visual_report] Wrote {len(figs)} τ-first figures to {FIG_DIR}:")
    for p in figs:
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")
    print(f"[build_visual_report] Wrote report -> {OUT_MD} ({len(md_text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
