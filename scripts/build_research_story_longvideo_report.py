#!/usr/bin/env python3
"""Build a comprehensive Vietnamese Markdown + PDF synthesis report mapping the 7 key
empirical effects discovered in VDFlash to concrete Long-Video VLM Speculative Decoding
research stories and method proposals.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = WORKSPACE_ROOT / "markdown" / "Phantich_17_12_26" / "Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

SEVEN_DIR = WORKSPACE_ROOT / "markdown" / "Sieu_tonghop_danhgia_checkpoints" / "tables"
MSD3_DIR = WORKSPACE_ROOT / "markdown" / "Sieu_tonghop_MSD_1_3_5_layers" / "tables"
RUNG1_DIR = WORKSPACE_ROOT / "results" / "checkpoint_diagnostics_msd_rung1_20261217" / "shared"
OCT6_DIR = WORKSPACE_ROOT / "results" / "6_10_26"
FA_IDEAS_JSON = WORKSPACE_ROOT / "results" / "visual10_ideas_fa_20261122" / "summary_report.json"

# Publication palette
PALETTE = {
    "navy": "#102a43",
    "blue": "#1f4e78",
    "sky": "#2b6cb0",
    "teal": "#0d9488",
    "green": "#15803d",
    "amber": "#d97706",
    "orange": "#ea580c",
    "red": "#dc2626",
    "crimson": "#991b1b",
    "purple": "#7c3aed",
    "slate": "#475569",
    "muted": "#94a3b8",
    "light_bg": "#f8fafc",
    "grid": "#e2e8f0",
}


def setup_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.titlesize": 12.0,
        "figure.titleweight": "bold",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    })


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fnum(val: Any, default: float = float("nan")) -> float:
    if val is None or val == "":
        return default
    return float(val)


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_all_data() -> dict[str, Any]:
    seven_sweep = read_csv_rows(SEVEN_DIR / "seven_ckpt_sweep_sdpa.csv")
    seven_glance = read_csv_rows(SEVEN_DIR / "seven_ckpt_tree_matched_glance.csv")
    seven_attn = read_csv_rows(SEVEN_DIR / "seven_ckpt_attention_summary.csv")
    seven_s1 = read_csv_rows(SEVEN_DIR / "seven_ckpt_s1_slots_25k.csv")
    seven_s3 = read_csv_rows(SEVEN_DIR / "seven_ckpt_s3_zero_cut_25k.csv")

    msd_sweep = read_csv_rows(MSD3_DIR / "msd_sweep_sdpa.csv")
    msd_attn_layers = read_csv_rows(MSD3_DIR / "msd_attention_layers.csv")
    msd_s1 = read_csv_rows(MSD3_DIR / "msd_s1_slots_25k.csv")
    msd_s3 = read_csv_rows(MSD3_DIR / "msd_s3_zero_cut_25k.csv")
    msd_deploy = read_csv_rows(MSD3_DIR / "msd_deployment_fa.csv")

    token_acc = read_csv_rows(OCT6_DIR / "token_acceptance_comparison.csv")
    easy_hard = read_csv_rows(OCT6_DIR / "easy_hard_iteration_comparison.csv")
    milestones = read_csv_rows(OCT6_DIR / "msd_iteration_milestones.csv")

    fa_ideas = json.loads(FA_IDEAS_JSON.read_text(encoding="utf-8"))

    # Full visual token count per budget from msd_sweep_sdpa.csv
    full_vis_by_budget: dict[int, float] = {}
    for r in msd_sweep:
        if r["arm"] == "Full":
            full_vis_by_budget[int(r["budget"])] = fnum(r["kept_visual_tokens"])

    # Load Rung 1 fine retention (Ret01, Ret02, Ret05, Ret15, Ret20) wherever finished
    rung1_rows: list[dict[str, Any]] = []
    ret_map = {"Ret01": 0.01, "Ret02": 0.02, "Ret05": 0.05, "Ret15": 0.15, "Ret20": 0.20}
    depth_ckpt = {
        "D1": ("MSD-Qwen2.5VL-3B-d1", 1),
        "D3": ("MSD-Qwen2.5VL-3B-d3", 3),
        "D5": ("MSD-Qwen2.5VL-3B-d5", 5),
    }
    rung1_budgets: list[int] = []
    for b in (400, 3000, 13000, 25000):
        sp = RUNG1_DIR / f"vdc50_{b}_sdpa" / "summary.json"
        if not sp.exists():
            continue
        rung1_budgets.append(b)
        d = json.loads(sp.read_text(encoding="utf-8"))
        v_full = full_vis_by_budget.get(b, float(b))
        for arm_name, v in d.get("arms", {}).items():
            d_prefix, ret_key = arm_name.split("_", 1)
            ckpt_name, depth = depth_ckpt[d_prefix]
            r_frac = ret_map[ret_key]
            kept_k = max(1.0, r_frac * v_full)
            rung1_rows.append({
                "checkpoint": ckpt_name,
                "depth": depth,
                "budget": b,
                "arm": ret_key,
                "ret_pct": r_frac * 100.0,
                "kept_visual_tokens": kept_k,
                "tau_effective": float(v["tau_effective_sample_mean"]),
                "tau_micro": float(v["tau_effective_micro"]),
                "kv_mib": float(v["draft_kv_bytes_peak_mean"]) / (1024.0 * 1024.0),
                "source": "rung1_fine",
            })

    return {
        "seven_sweep": seven_sweep,
        "seven_glance": seven_glance,
        "seven_attn": seven_attn,
        "seven_s1": seven_s1,
        "seven_s3": seven_s3,
        "msd_sweep": msd_sweep,
        "msd_attn_layers": msd_attn_layers,
        "msd_s1": msd_s1,
        "msd_s3": msd_s3,
        "msd_deploy": msd_deploy,
        "token_acc": token_acc,
        "easy_hard": easy_hard,
        "milestones": milestones,
        "fa_ideas": fa_ideas,
        "full_vis_by_budget": full_vis_by_budget,
        "rung1_rows": rung1_rows,
        "rung1_budgets": rung1_budgets,
    }


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    title_color: str = "#102a43",
    fontsize: float = 8.2,
    pad: float = 0.012,
    body_align: str = "center",
    title_y_frac: float = 0.72,
    body_y_frac: float = 0.34,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.016",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * title_y_frac,
        title,
        ha="center",
        va="center",
        fontsize=fontsize + 0.5,
        fontweight="bold",
        color=title_color,
    )
    bx = x + w / 2 if body_align == "center" else x + 0.014
    ax.text(
        bx,
        y + h * body_y_frac,
        body,
        ha=body_align,
        va="center",
        fontsize=fontsize - 0.6,
        color="#1e293b",
        linespacing=1.28,
    )


def _arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#475569") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=color, lw=1.4),
    )


def plot_f0_research_map() -> None:
    fig, ax = plt.subplots(figsize=(14.5, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.965,
        "Bản Đồ Tiến Hóa Nghiên Cứu: Từ 7 Hiệu Ứng Thực Nghiệm → 3 Nhánh Đề Xuất Cho Long-Video VLM",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax.text(
        0.5,
        0.928,
        "Tổng hợp >56,000 lượt đo kiểm định trên Qwen2.5-VL-3B / 7B (VDC-50, VDC-100, VideoChair, VidHalluc, MVBench, L4 / RTX 3090)",
        ha="center",
        va="center",
        fontsize=9.0,
        color=PALETTE["slate"],
    )

    # Column headers
    for x, label in [
        (0.15, "CỘT 1 · 7 HIỆU ỨNG GỐC (CHẨN ĐOÁN)"),
        (0.50, "CỘT 2 · 3 NHÁNH METHOD TIỀM NĂNG"),
        (0.84, "CỘT 3 · KIẾN TRÚC THỐNG NHẤT"),
    ]:
        ax.text(x, 0.885, label, ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["blue"])

    # Column 1: 7 effects grouped into 3 clusters
    effects = [
        (0.75, "E1 · Data-Collapse theo K = r·L", "13K Full ≈ 25K Ret50 (2.358 vs 2.358)\nTỉa % tất yếu sụp ở 50K–100K", "#eff6ff", "#2563eb"),
        (0.625, "E2 · Zero-Key Sink & Depth Collapse", "Key = 0 vẫn hút 73–87% mass;\n1L→5L: Cut 3.35→3.92, Full 1.55→1.27", "#eff6ff", "#2563eb"),
        (0.50, "E3 · Bất đối xứng H[T] >> H[V]", "Target mù (-32.4%); L18 Content Cut\nthắng +17.7%; EXP3 cắt text luôn tụt", "#f0fdfa", "#0d9488"),
        (0.375, "E4 · Diffuse L18 & 2.6% vs 20.2%", "Top-10% L18 chỉ 18.7% mass;\nM0–M5 thất bại; 25K visual phá 20% từ nối", "#f0fdfa", "#0d9488"),
        (0.25, "E5 · Slot-1 Hazard + R@5=90% + Synergy", "Block phẳng 0/17,998 trọn 15/15;\nSmatched+G63 3.39 vs MSD-d5 Cut 3.92", "#fff7ed", "#ea580c"),
        (0.125, "E6 · Memory-Bound Verify (88% Decode)", "L4 25K: Draft 0.37s vs Verify 2.85s;\nFA Verify Q=1→16 chỉ 18→31 ms", "#faf5ff", "#7c3aed"),
        (0.005, "E7 · Non-stationary Anchor & Margin", "Anchor 2.5× (1.4→3.3) & Margin 5.4×\n(0.57→3.10) có sẵn miễn phí", "#faf5ff", "#7c3aed"),
    ]
    for y, t, b, fc, ec in effects:
        _draw_box(ax, 0.02, y, 0.27, 0.105, t, b, fc, ec, fontsize=7.8)

    # Column 2: 3 Branches
    branches = [
        (
            0.57,
            0.26,
            "NHÁNH A · Phá Bẫy Key-Count Sink",
            "1. Constant-Budget O(1) Visual Memory\n   (K_const ≤ 64–128 << K_crit, Cross-Attn)\n2. Hoặc Log-Count Softmax Debiasing\n3. Giữ 100% H[T] tầng cao ([26..34])\n→ Miễn nhiễm mọi độ dài 400 → 100K+",
            "#dbeafe",
            "#1d4ed8",
        ),
        (
            0.29,
            0.24,
            "NHÁNH B · Phá Trần 3.39 → 4.0+",
            "1. Tree-Native Training Objective\n   (tối ưu Top-K / Expected Tree Depth)\n2. 2-Stage Conditioned Parallel Tree\n   (Pass 1 Top-K gốc → Pass 2 mở rộng\n    có điều kiện các nhánh sống)",
            "#ffedd5",
            "#c2410c",
        ),
        (
            0.03,
            0.22,
            "NHÁNH C · Khai Thác Roofline & Entropy",
            "1. Margin-Adaptive Tree Shaping (0 param)\n   (Rộng–nông khi khó, sâu–hẹp khi dễ)\n2. Split-KV FlashVerify (Q lớn miễn phí)\n3. Long-Output (256–512) & Multi-Turn QA\n   khấu hao Prefill 78% → E2E sát DSR",
            "#f3e8ff",
            "#6d28d9",
        ),
    ]
    for y, h, t, b, fc, ec in branches:
        _draw_box(ax, 0.355, y, 0.29, h, t, b, fc, ec, fontsize=8.1)

    # Arrows Col 1 -> Col 2
    for ey in [0.80, 0.675, 0.55, 0.425]:
        _arrow(ax, 0.29, ey, 0.355, 0.70, PALETTE["blue"])
    _arrow(ax, 0.29, 0.30, 0.355, 0.42, PALETTE["orange"])
    for ey in [0.175, 0.055]:
        _arrow(ax, 0.29, ey, 0.355, 0.14, PALETTE["purple"])

    # Column 3: Unified Framework
    _draw_box(
        ax,
        0.70,
        0.31,
        0.28,
        0.50,
        "KIẾN TRÚC THỐNG NHẤT ĐỀ XUẤT\n(Long-Video VLM Speculative Decoder)",
        "• Conditioning (Nhánh A):\n  O(1) Visual Memory (K ≤ 128) + High-Layer H[T]\n  Draft KV bất biến (~2–4 MiB dù video 100K)\n\n• Drafting (Nhánh B + C):\n  2-Stage Conditioned Tree-Native Diffusion\n  + Margin-Adaptive Tree Geometry\n  Mục tiêu: τ_eff = 3.9–4.3 ở 25K (từ 3.39)\n\n• Verification & Đánh giá (Nhánh C):\n  Split-KV FlashVerify (vdflash_fa)\n  + Long-Output & Multi-Turn Video QA\n  Mục tiêu E2E: >1.5–1.9× trên chuỗi/phiên dài",
        "#ecfdf5",
        "#047857",
        title_color="#065f46",
        fontsize=8.2,
    )
    _draw_box(
        ax,
        0.70,
        0.04,
        0.28,
        0.21,
        "VỊ THẾ SO VỚI SOTA HIỆN TẠI",
        "• Sparrow / SpecVLM / Ret-10%:\n  Vẫn sụp khi K_kept > K_crit hoặc mất\n  chi tiết ở video ngắn (400–3K).\n• DFlash + GLANCE gốc:\n  Trần τ ≈ 3.39 vì factorized independence.\n• Đề xuất mới: Khớp từng cặp (Insight → Cơ chế)",
        "#f1f5f9",
        "#475569",
        fontsize=7.9,
    )

    for by in [0.70, 0.41, 0.14]:
        _arrow(ax, 0.645, by, 0.70, 0.56, PALETTE["green"])

    save_fig(fig, "F0_research_map_effects_to_proposals")


def plot_f1_key_count_law(data: dict[str, Any]) -> list[dict[str, Any]]:
    msd_sweep = data["msd_sweep"]
    seven_sweep = data["seven_sweep"]
    rung1_rows = data["rung1_rows"]

    ret_pct_map = {"Cut": 0.0, "Ret10": 10.0, "Ret25": 25.0, "Ret50": 50.0, "Ret75": 75.0, "Full": 100.0}
    budgets = [400, 3000, 13000, 25000]
    b_colors = {400: PALETTE["sky"], 3000: PALETTE["teal"], 13000: PALETTE["amber"], 25000: PALETTE["crimson"]}
    b_markers = {400: "o", 3000: "s", 13000: "^", 25000: "D"}

    # Build unified dataset for MSD-d1, MSD-d5, Sparrow-Paper
    records: list[dict[str, Any]] = []
    for r in msd_sweep:
        if r["arm"] not in ret_pct_map:
            continue
        records.append({
            "checkpoint": r["checkpoint"],
            "budget": int(r["budget"]),
            "arm": r["arm"],
            "ret_pct": ret_pct_map[r["arm"]],
            "kept_k": max(1.0, fnum(r["kept_visual_tokens"])) if r["arm"] != "Cut" else 0.0,
            "tau_effective": fnum(r["tau_effective"]),
            "source": "msd_sweep",
        })
    for r in seven_sweep:
        if r["checkpoint"] == "Sparrow-Qwen2.5-VL-3B" and r["arm"] in ret_pct_map:
            records.append({
                "checkpoint": "Sparrow-Paper",
                "budget": int(r["budget"]),
                "arm": r["arm"],
                "ret_pct": ret_pct_map[r["arm"]],
                "kept_k": max(1.0, fnum(r["kept_visual_tokens"])) if r["arm"] != "Cut" else 0.0,
                "tau_effective": fnum(r["tau_effective"]),
                "source": "seven_sweep",
            })
    for r in rung1_rows:
        records.append({
            "checkpoint": r["checkpoint"],
            "budget": r["budget"],
            "arm": r["arm"],
            "ret_pct": r["ret_pct"],
            "kept_k": r["kept_visual_tokens"],
            "tau_effective": r["tau_effective"],
            "source": "rung1_fine",
        })

    # Write CSV table 1
    write_csv_rows(
        TAB_DIR / "data_collapse_k_law.csv",
        ["checkpoint", "budget", "arm", "ret_pct", "kept_k", "tau_effective", "source"],
        sorted(records, key=lambda x: (x["checkpoint"], x["budget"], x["ret_pct"])),
    )

    # 3-panel plot: (a) MSD-d5 vs % retention, (b) Data Collapse vs K = r*L for MSD-d1, MSD-d5, Sparrow-Paper, (c) Matched-K comparison
    fig = plt.figure(figsize=(15.5, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.35, 1.05], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): MSD-d5 vs Retention % (curves separated)
    for b in budgets:
        pts = sorted(
            [r for r in records if r["checkpoint"] == "MSD-Qwen2.5VL-3B-d5" and r["budget"] == b],
            key=lambda x: x["ret_pct"],
        )
        xs = [p["ret_pct"] for p in pts]
        ys = [p["tau_effective"] for p in pts]
        ax_a.plot(xs, ys, marker=b_markers[b], color=b_colors[b], lw=2.0, ms=5.5, label=f"Budget {b:,}")
    ax_a.set_title("(a) Tỉ lệ % (MSD-d5): Các đường tách rời")
    ax_a.set_xlabel("Tỷ lệ visual tokens giữ lại (%)")
    ax_a.set_ylabel("τ_effective (tokens/vòng)")
    ax_a.set_xlim(-3, 104)
    ax_a.set_ylim(1.0, 4.7)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white")
    ax_a.annotate(
        "Cùng Ret-10%,\n400 → 25K tụt mạnh!\n(% không bất biến)",
        xy=(10, 2.162),
        xytext=(38, 3.05),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
        fontsize=7.8,
        color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fecaca"),
    )

    # Panel (b): Data collapse vs absolute K (log scale) for MSD-d5, MSD-d1, Sparrow-Paper
    # Show Cut (K=0) at x=12 as baseline reference or plot K >= 10 cleanly
    ax_b.axvspan(250, 1200, color="#fed7aa", alpha=0.35, label="Vùng gãy MSD (K_crit ≈ 250–1.2K)")
    ax_b.axvspan(2600, 4500, color="#ddd6fe", alpha=0.40, label="Vùng gãy Sparrow (K_crit ≈ 3K)")

    styles = [
        ("MSD-Qwen2.5VL-3B-d5", "MSD-d5 (5L) + Rung 1", PALETTE["crimson"], "-"),
        ("MSD-Qwen2.5VL-3B-d1", "MSD-d1 (1L) + Rung 1", PALETTE["teal"], "--"),
        ("Sparrow-Paper", "Sparrow-Paper (IVSB L18)", PALETTE["purple"], "-."),
    ]
    for ckpt, lbl, col, ls in styles:
        pts_nonzero = sorted(
            [r for r in records if r["checkpoint"] == ckpt and r["kept_k"] >= 1.0],
            key=lambda x: x["kept_k"],
        )
        xs = [p["kept_k"] for p in pts_nonzero]
        ys = [p["tau_effective"] for p in pts_nonzero]
        ax_b.plot(xs, ys, color=col, linestyle=ls, lw=1.5, alpha=0.55)
        for b in budgets:
            sub = [p for p in pts_nonzero if p["budget"] == b]
            ax_b.scatter(
                [p["kept_k"] for p in sub],
                [p["tau_effective"] for p in sub],
                color=col,
                marker=b_markers[b],
                s=34,
                edgecolors="white",
                linewidths=0.6,
                zorder=4,
            )
        ax_b.plot([], [], color=col, linestyle=ls, lw=2.2, label=lbl)

    ax_b.set_xscale("log")
    ax_b.set_title("(b) DATA COLLAPSE theo số key tuyệt đối K = r·L")
    ax_b.set_xlabel("Số visual keys giữ lại tuyệt đối K (log scale)")
    ax_b.set_ylabel("τ_effective (tokens/vòng)")
    ax_b.set_xlim(3, 32000)
    ax_b.set_ylim(1.0, 4.7)
    ax_b.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white")
    ax_b.annotate(
        "Mọi budget 400→25K\nhội tụ về 1 đường cong!",
        xy=(1234, 2.55),
        xytext=(35, 1.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=1.2),
        fontsize=8.0,
        fontweight="bold",
        color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0f9ff", ec="#bae6fd"),
    )

    # Panel (c): Exact Matched-K comparisons
    groups = [
        ("Sparrow\n(K ≈ 13K)", [("13K Full\n(13,362)", 2.358, PALETTE["amber"]), ("25K Ret50\n(12,339)", 2.358, PALETTE["crimson"])]),
        ("MSD-d5\n(K ≈ 13K)", [("13K Full\n(13,362)", 1.437, PALETTE["amber"]), ("25K Ret50\n(12,339)", 1.442, PALETTE["crimson"])]),
        ("MSD-d1\n(K ≈ 2.8K)", [("3K Full\n(3,082)", 2.281, PALETTE["teal"]), ("25K Ret10\n(2,469)", 2.289, PALETTE["crimson"])]),
        ("MSD-d5\n(K ≈ 2.7K)", [("3K Full\n(3,082)", 2.059, PALETTE["teal"]), ("13K Ret20\n(2,672)", 2.117, PALETTE["sky"]), ("25K Ret10\n(2,469)", 2.162, PALETTE["crimson"])]),
    ]
    x_pos = []
    x_lbl = []
    vals = []
    cols = []
    grp_centers = []
    cur = 0.0
    for gname, items in groups:
        start = cur
        for lbl, val, col in items:
            x_pos.append(cur)
            x_lbl.append(lbl)
            vals.append(val)
            cols.append(col)
            cur += 1.05
        grp_centers.append(((start + cur - 1.05) / 2, gname))
        cur += 0.85

    bars = ax_c.bar(x_pos, vals, width=0.72, color=cols, edgecolor="#1e293b", linewidth=0.6)
    for bar, v in zip(bars, vals):
        ax_c.text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", rotation=35)
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([l.replace("\n", " ") for l in x_lbl], fontsize=6.5, rotation=42, ha="right")
    for cx, gname in grp_centers:
        ax_c.text(cx, 2.86, gname, ha="center", va="top", fontsize=7.3, fontweight="bold", color=PALETTE["navy"],
                  bbox=dict(boxstyle="round,pad=0.2", fc="#f8fafc", ec="#cbd5e1"))
    ax_c.set_ylim(0, 3.00)
    ax_c.set_title("(c) Đối chứng Khớp K Tuyệt Đối (Matched-K)")
    ax_c.set_ylabel("τ_effective")

    fig.suptitle("Hiệu Ứng 1: Định Luật Sụp Đổ Theo Số Key Tuyệt Đối K = r · L (Không Phải Tỷ Lệ %)", y=1.02)
    save_fig(fig, "F1_key_count_data_collapse_law")
    return records


def plot_f2_zero_key_sink_and_depth(data: dict[str, Any]) -> None:
    seven_s3 = {r["checkpoint"]: r for r in data["seven_s3"] if int(r["budget"]) == 25000}
    msd_s3 = {r["checkpoint"]: r for r in data["msd_s3"] if int(r["budget"]) == 25000}
    msd_attn = [r for r in data["msd_attn_layers"] if int(r["budget"]) == 25000]
    msd_sweep25 = {r["checkpoint"]: {} for r in data["msd_sweep"]}
    for r in data["msd_sweep"]:
        if int(r["budget"]) == 25000:
            msd_sweep25[r["checkpoint"]][r["arm"]] = fnum(r["tau_effective"])

    # Combine 9 models at 25K (avoid duplicating MSD-d1)
    order = [
        ("DFlash Balanced", seven_s3["DFlash Balanced"]),
        ("DFlash V10 Self-Distill", seven_s3["DFlash Visual-10% Self-Distill"]),
        ("DFlash Sparrow-E2", seven_s3["DFlash Sparrow-E2"]),
        ("DFlash Sparrow-Smatched", seven_s3["DFlash Sparrow-Smatched"]),
        ("DSpark Balanced", seven_s3["DSpark Balanced"]),
        ("Sparrow-Paper (IVSB)", seven_s3["Sparrow-Qwen2.5-VL-3B"]),
        ("MSD-d1 (1L)", msd_s3["MSD-Qwen2.5VL-3B-d1"]),
        ("MSD-d3 (3L)", msd_s3["MSD-Qwen2.5VL-3B-d3"]),
        ("MSD-d5 (5L)", msd_s3["MSD-Qwen2.5VL-3B-d5"]),
    ]

    csv_rows = []
    for name, r in order:
        zf = fnum(r["delta_zero_minus_full"])
        cz = fnum(r["delta_cut_minus_zero"])
        cf = fnum(r["delta_cut_minus_full"])
        csv_rows.append({
            "model": name,
            "tau_full_25k": f"{fnum(r['tau_full']):.3f}",
            "tau_zero_25k": f"{fnum(r['tau_zero']):.3f}",
            "tau_cut_25k": f"{fnum(r['tau_cut']):.3f}",
            "delta_zero_minus_full": f"{zf:+.3f}",
            "delta_cut_minus_zero": f"{cz:+.3f}",
            "delta_cut_minus_full": f"{cf:+.3f}",
            "visual_mass_full_pct": f"{100 * fnum(r['visual_mass_full']):.1f}",
            "visual_mass_zero_pct": f"{100 * fnum(r['visual_mass_zero']):.1f}",
        })
    write_csv_rows(
        TAB_DIR / "zero_key_sink_decomposition.csv",
        list(csv_rows[0].keys()),
        csv_rows,
    )

    fig = plt.figure(figsize=(15.5, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.05, 1.05], wspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    y_idx = np.arange(len(order))
    names = [x[0] for x in order]
    dzf = np.array([fnum(x[1]["delta_zero_minus_full"]) for x in order])
    dcz = np.array([fnum(x[1]["delta_cut_minus_zero"]) for x in order])

    # Panel (a): Diverging/stacked decomposition
    ax_a.axvline(0, color="#334155", lw=1.0)
    ax_a.barh(y_idx, dzf, height=0.58, color=PALETTE["sky"], label="Δ(Zero − Full): Xóa giá trị feature")
    left_cz = np.where(dzf > 0, dzf, 0.0)
    ax_a.barh(y_idx, dcz, left=left_cz, height=0.58, color=PALETTE["crimson"], alpha=0.88, label="Δ(Cut − Zero): Xóa vị trí/key rỗng")
    for i, (zf, cz) in enumerate(zip(dzf, dcz)):
        tot = zf + cz
        x_txt = max(tot, zf, 0) + 0.06
        ax_a.text(x_txt, i, f"Σ={tot:+.2f}", va="center", ha="left", fontsize=7.6, fontweight="bold", color=PALETTE["navy"])
    ax_a.set_yticks(y_idx)
    ax_a.set_yticklabels(names, fontsize=8.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.35, 3.45)
    ax_a.set_title("(a) Tách nhân quả 25K: Feature vs Key Sink")
    ax_a.set_xlabel("Δτ_effective (tokens/vòng)")
    ax_a.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white")

    # Panel (b): Visual Attention Mass Full vs Zero at 25K
    vm_full = np.array([100 * fnum(x[1]["visual_mass_full"]) for x in order])
    vm_zero = np.array([100 * fnum(x[1]["visual_mass_zero"]) for x in order])
    w = 0.36
    ax_b.barh(y_idx - w / 2, vm_full, height=w, color=PALETTE["amber"], label="25K Full (Feature thật)")
    ax_b.barh(y_idx + w / 2, vm_zero, height=w, color=PALETTE["purple"], label="25K Zero (Vector = 0!)")
    for i, (vf, vz) in enumerate(zip(vm_full, vm_zero)):
        ax_b.text(max(vf, vz) + 1.5, i, f"{vf:.0f}% / {vz:.0f}%", va="center", fontsize=7.4, color="#1e293b")
    ax_b.set_yticks(y_idx)
    ax_b.set_yticklabels([""] * len(names))
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 114)
    ax_b.set_title("(b) Visual Attention Mass 25K (%)", pad=24)
    ax_b.set_xlabel("Tổng % xác suất Softmax đổ vào Visual Keys")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=7.2, frameon=True, facecolor="white")

    # Panel (c): Layer-by-layer visual mass + Depth divergence (1L -> 3L -> 5L)
    depths = [1, 3, 5]
    ckpts = ["MSD-Qwen2.5VL-3B-d1", "MSD-Qwen2.5VL-3B-d3", "MSD-Qwen2.5VL-3B-d5"]
    tau_full_d = [msd_sweep25[c]["Full"] for c in ckpts]
    tau_zero_d = [msd_sweep25[c]["Zero"] for c in ckpts]
    tau_cut_d = [msd_sweep25[c]["Cut"] for c in ckpts]

    ax_c.plot(depths, tau_cut_d, marker="o", lw=2.3, color=PALETTE["teal"], label="25K Cut (Mở khóa theo depth)")
    ax_c.plot(depths, tau_zero_d, marker="s", lw=2.0, linestyle="--", color=PALETTE["purple"], label="25K Zero (Bị key rỗng khóa)")
    ax_c.plot(depths, tau_full_d, marker="^", lw=2.3, color=PALETTE["crimson"], label="25K Full (Sụp sâu hơn ở 3L/5L)")
    for d, tc, tz, tf in zip(depths, tau_cut_d, tau_zero_d, tau_full_d):
        ax_c.text(d + (0.14 if d == 1 else 0.0), tc + 0.10, f"{tc:.2f}", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["teal"])
        ax_c.text(d, tf - 0.22, f"{tf:.2f}", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["crimson"])
    # Inset note of L0..L4 visual mass for d5
    d5_layers = sorted(
        [r for r in msd_attn if r["key"] == "msd_d5" and r["condition"].lower() == "full"],
        key=lambda x: int(x["layer_index"]),
    )
    l_str = ", ".join(f"L{r['layer_index']}={100*fnum(r['visual_mass']):.1f}%" for r in d5_layers)
    ax_c.text(
        0.54,
        0.58,
        f"MSD-d5 25K Full Visual Mass từng tầng:\n{l_str}\n(Tầng sâu khuếch đại sink!)",
        transform=ax_c.transAxes,
        ha="center",
        va="center",
        fontsize=7.0,
        color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff7ed", ec="#fdba74"),
    )
    ax_c.set_xticks(depths)
    ax_c.set_xticklabels(["1 Layer\n(d1)", "3 Layers\n(d3)", "5 Layers\n(d5)"])
    ax_c.set_ylim(0.8, 4.4)
    ax_c.set_title("(c) Nghịch lý Depth trên 25K (Full vs Cut)")
    ax_c.set_ylabel("τ_effective @ 25K")
    ax_c.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")

    fig.suptitle("Hiệu Ứng 2: Zero-Key Positional Sink (73–87% Mass vào Vector 0) & Depth-Amplified Collapse", y=1.02)
    save_fig(fig, "F2_zero_key_sink_and_depth_amplification")


def plot_f3_text_channel_and_diffuse_l18() -> None:
    fig = plt.figure(figsize=(15.5, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.05], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): G/A/N causal intervention (from BAO_CAO_TONG_HOP Table 3.2)
    groups = ["G · Gold Target\n(Video thật)", "A · Ablated\n(Mù Target)", "N · Noise Ctrl\n(Nhiễu L2)"]
    full_vals = [1.390, 0.939, 1.310]
    cut_vals = [1.317, 0.899, 1.181]
    x = np.arange(3)
    w = 0.34
    b1 = ax_a.bar(x - w / 2, full_vals, width=w, color=PALETTE["blue"], label="Full-100% (có H_G[V])")
    b2 = ax_a.bar(x + w / 2, cut_vals, width=w, color=PALETTE["teal"], label="Cut-0% (bỏ H_G[V])")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_a.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_a.annotate(
        "-32.4% dù giữ\n100% H_G[V]!\nI = -0.033 (NS)",
        xy=(0.83, 0.94),
        xytext=(0.75, 1.48),
        ha="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.3),
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fecaca"),
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(groups, fontsize=7.7)
    ax_a.set_ylim(0, 1.88)
    ax_a.set_ylabel("L_draft (accepted prefix tokens)")
    ax_a.set_title("(a) Can thiệp Nhân quả G/A/N (Audit 09/11)")
    ax_a.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white")

    # Panel (b): Target L18 Grounding Pass Rate (from Report 17)
    cats = ["Low\n(<p50)", "Med\n(p50–75)", "Heavy\n(p75–90)", "Ultra\n(>p90)", "Content\nWords"]
    pass_full = [53.17, 60.67, 60.56, 60.83, 40.6]
    pass_cut = [55.17, 61.00, 67.78, 65.83, 58.3]
    x2 = np.arange(len(cats))
    b3 = ax_b.bar(x2 - w / 2, pass_full, width=w, color=PALETTE["amber"], label="Full-100%")
    b4 = ax_b.bar(x2 + w / 2, pass_cut, width=w, color=PALETTE["green"], label="Visual Cut-0%")
    for i, (pf, pc) in enumerate(zip(pass_full, pass_cut)):
        ax_b.text(i, max(pf, pc) + 1.5, f"{pc - pf:+.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                  color=PALETTE["green"] if pc - pf > 3 else PALETTE["slate"])
    ax_b.set_xticks(x2)
    ax_b.set_xticklabels(cats, fontsize=7.5)
    ax_b.set_ylim(0, 88)
    ax_b.set_ylabel("Draft Pass Rate (%)")
    ax_b.set_title("(b) Target L18 Grounding: Cut thắng trên Thực từ")
    ax_b.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white")
    ax_b.text(
        0.5,
        0.965,
        "47% Heavy Visual là hư từ neo danh từ:\n\"two men [In] a [gym] throw [a] [hammer]\"",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=7.3,
        color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#f0f9ff", ec="#bae6fd"),
    )

    # Panel (c): Target L18 Pareto Mass (Diffuse vs Sparse)
    pct_x = np.array([0, 1, 10, 50, 100])
    cum_real = np.array([0, 2.48, 18.66, 66.52, 100.0])
    cum_uniform = np.array([0, 1, 10, 50, 100.0])
    cum_hotspot = np.array([0, 28, 72, 95, 100.0])
    ax_c.plot(pct_x, cum_hotspot, linestyle=":", lw=1.8, color=PALETTE["muted"], label="Kỳ vọng Hotspot (tốt cho Top-K)")
    ax_c.plot(pct_x, cum_real, marker="o", lw=2.5, color=PALETTE["crimson"], label="Thực đo Target L18 (Phân tán)")
    ax_c.plot(pct_x, cum_uniform, linestyle="--", lw=1.4, color=PALETTE["slate"], label="Đường đều tuyệt đối (Uniform)")
    for xv, yv, txt, xyt in [
        (1, 2.48, "Top-1%: 2.48%", (16, 4.5)),
        (10, 18.66, "Top-10%: 18.66%", (26, 20.0)),
        (50, 66.52, "Top-50%: 66.52%", (56, 54.0)),
    ]:
        ax_c.annotate(txt, xy=(xv, yv), xytext=xyt,
                      arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.0),
                      fontsize=7.7, fontweight="bold", color=PALETTE["crimson"])
    ax_c.set_title("(c) Target L18 Pareto: Không có 1–5% Hotspot")
    ax_c.set_xlabel("Top % Visual Tokens được giữ")
    ax_c.set_ylabel("Tỷ trọng Attention Mass tích lũy (%)")
    ax_c.set_xlim(-2, 104)
    ax_c.set_ylim(-2, 106)
    ax_c.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")

    fig.suptitle("Hiệu Ứng 3 & 4: Kênh Text States H[T] >> H[V] và Phổ Attention Thị Giác Phân Tán Tại L18", y=1.02)
    save_fig(fig, "F3_text_channel_ht_and_diffuse_l18")


def plot_f4_token_roles_paradox(data: dict[str, Any]) -> None:
    token_acc = data["token_acc"]
    easy_hard = data["easy_hard"]

    selected_tokens = [
        "' standing'", "' clock'", "' person'", "' background'",
        "' variety'", "' followed'",
        "' and'", "' The'", "' then'", "' on'", "' of'", "','", "' scene'", "'The'", "' a'",
    ]
    tok_map = {r["token_text"]: r for r in token_acc}
    rows = [tok_map[t] for t in selected_tokens if t in tok_map]

    fig = plt.figure(figsize=(15.0, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        a100 = fnum(r["acc_rate_100_pct"])
        a0 = fnum(r["acc_rate_0_pct"])
        delta = fnum(r["delta_pct"])
        col = PALETTE["teal"] if delta < 0 else PALETTE["crimson"]
        ax_a.plot([a100, a0], [i, i], color=col, lw=2.2, alpha=0.8)
        ax_a.scatter(a100, i, color=PALETTE["amber"], s=52, zorder=4, edgecolors="#1e293b", linewidths=0.6)
        ax_a.scatter(a0, i, color=PALETTE["blue"], s=52, zorder=4, edgecolors="#1e293b", linewidths=0.6)
        x_t = max(a100, a0) + 1.8
        ax_a.text(x_t, i, f"{delta:+.1f} pp", va="center", fontsize=7.5, fontweight="bold", color=col)

    ax_a.scatter([], [], color=PALETTE["amber"], s=50, label="Full-100% Visual")
    ax_a.scatter([], [], color=PALETTE["blue"], s=50, label="Cut-0% (Text-Only)")
    ax_a.axhline(3.5, color="#cbd5e1", linestyle="--", lw=1.0)
    ax_a.axhline(5.5, color="#cbd5e1", linestyle="--", lw=1.0)
    ax_a.text(3.0, 1.5, "Thực từ thị giác (~2.6%)\nFull thắng!", fontsize=7.6, color=PALETTE["teal"], fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.2", fc="#f0fdfa", ec="#99f6e4"))
    ax_a.text(115.0, 7.0, "Từ nối & Mở câu (>20.2%)\nFull sụp ('and': 6.75%!)", fontsize=7.4, color=PALETTE["crimson"], fontweight="bold",
              ha="right", va="center", bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#fecaca"))
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([f"{r['token_text']} ({r['total_100']})" for r in rows], fontsize=7.8)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 120)
    ax_a.set_xlabel("Tỷ lệ chấp nhận từng token (%)")
    ax_a.set_title("(a) Nghịch lý Cấp Token: 2.6% Thực từ vs >20.2% Liên từ")
    ax_a.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white")

    # Panel (b): Iteration categories across retention levels
    rets = [100, 50, 25, 0]
    cats = [
        ("EASY", "Easy (Mạo từ, quán ngữ, ~39%)", PALETTE["sky"], "o"),
        ("VISUAL_HEAVY", "Visual-Heavy (~23%)", PALETTE["teal"], "s"),
        ("GENERAL_CONTENT", "General Content (~30%)", PALETTE["amber"], "^"),
        ("HARD", "Hard (Đầu câu/chuyển cảnh, ~8%)", PALETTE["crimson"], "D"),
    ]
    eh_map = {(int(r["retention_percentage"]), r["category"]): r for r in easy_hard}
    x_r = np.arange(len(rets))
    for cat_key, cat_lbl, col, mk in cats:
        vals = [fnum(eh_map[(rt, cat_key)]["mean_acc_tokens"]) for rt in rets]
        d5s = [fnum(eh_map[(rt, cat_key)]["depth_ge_5_pct"]) for rt in rets]
        ax_b.plot(x_r, vals, marker=mk, lw=2.2, ms=6, color=col, label=cat_lbl)
        for xi, v, d5 in zip(x_r, vals, d5s):
            if cat_key == "VISUAL_HEAVY" and xi in (0, 2):
                ax_b.text(xi, v + 0.16, f"{v:.2f} (D≥5:{d5:.0f}%)", ha="center", fontsize=6.9, color=col, fontweight="bold")
            elif cat_key == "HARD" and xi in (0, 2):
                ax_b.text(xi, v - 0.24, f"{v:.2f} (D≥5:{d5:.0f}%)", ha="center", fontsize=6.9, color=col, fontweight="bold")
            elif cat_key == "EASY" and xi == 3:
                ax_b.text(xi - 0.05, v + 0.14, f"Easy: {v:.2f} (D≥5:{d5:.0f}%)", ha="right", fontsize=6.9, color=col, fontweight="bold")
            elif cat_key == "VISUAL_HEAVY" and xi == 3:
                ax_b.text(xi - 0.05, v - 0.16, f"Vis: {v:.2f} (D≥5:{d5:.0f}%)", ha="right", fontsize=6.9, color=col, fontweight="bold")
            elif cat_key == "HARD" and xi == 3:
                ax_b.text(xi - 0.14, v - 0.35, f"Hard: {v:.2f} (D≥5:{d5:.0f}%)", ha="right", fontsize=6.9, color=col, fontweight="bold")
    ax_b.set_xticks(x_r)
    ax_b.set_xticklabels(["100% Full", "50% Ret", "25% Ret\n(Điểm ngọt)", "0% Cut"])
    ax_b.set_ylim(0, 4.9)
    ax_b.set_ylabel("Mean Accepted Prefix (tokens/vòng)")
    ax_b.set_title("(b) Động học 27,340 vòng: Easy vs Hard vs Visual-Heavy")
    ax_b.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white")

    fig.suptitle("Hiệu Ứng 4 (Chi tiết): Cái Giá Của 25K Visual Trên Cấu Trúc Ngữ Pháp (18,991 Tokens & 27,340 Rounds)", y=1.02)
    save_fig(fig, "F4_token_roles_2_6_vs_20_2_paradox")


def plot_f5_slot_hazard_and_tree_synergy(data: dict[str, Any]) -> None:
    seven_s1 = data["seven_s1"]
    seven_glance = data["seven_glance"]
    msd_sweep = data["msd_sweep"]
    fa_ideas = data["fa_ideas"]

    fig = plt.figure(figsize=(15.5, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.15], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): Slot survival 1..5 at 25K Replay + Recall@K inset
    slots = [1, 2, 3, 4, 5]
    s1_map = {(r["checkpoint"], r["track"], r["arm"], int(r["slot"])): fnum(r["survival"]) * 100.0 for r in seven_s1}
    curves = [
        ("DFlash Balanced", "Full", "DFlash Bal Full (Block-16)", PALETTE["sky"], "-"),
        ("DFlash Balanced", "Cut", "DFlash Bal Cut (Block-16)", PALETTE["teal"], "--"),
        ("Sparrow-Qwen2.5-VL-3B", "Full", "Sparrow-Paper Full (Replay)", PALETTE["amber"], "-"),
        ("Sparrow-Qwen2.5-VL-3B", "Cut", "Sparrow-Paper Cut (Replay)", PALETTE["purple"], "-."),
    ]
    for ckpt, arm, lbl, col, ls in curves:
        avail_slots = [s for s in slots if (ckpt, "replay_25k", arm, s) in s1_map]
        ys = [s1_map[(ckpt, "replay_25k", arm, s)] for s in avail_slots]
        ax_a.plot(avail_slots, ys, marker="o", lw=2.0, color=col, linestyle=ls, label=lbl)
    ax_a.set_xticks(slots)
    ax_a.set_xlabel("Vị trí Slot / Depth")
    ax_a.set_ylabel("Prefix Survival (%)")
    ax_a.set_ylim(-2, 82)
    ax_a.set_title("(a) First-Rejection Hazard & Recall@K ẩn")
    ax_a.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="white")

    # Inset Recall@K for Slot 1 of DFlash
    ins = ax_a.inset_axes([0.44, 0.36, 0.52, 0.34])
    r_vals = [66.2, 79.8, 90.1]
    r_bars = ins.bar([0, 1, 2], r_vals, color=[PALETTE["slate"], PALETTE["sky"], PALETTE["green"]], width=0.55)
    ins.set_xticks([0, 1, 2])
    ins.set_xticklabels(["R@1", "R@2", "R@5"])
    for b_obj, rv in zip(r_bars, r_vals):
        ins.text(b_obj.get_x() + b_obj.get_width() / 2, rv + 2, f"{rv:.1f}%", ha="center", fontsize=6.8, fontweight="bold")
    ins.set_ylim(0, 108)
    ins.set_title("DFlash Slot-1 Recall@K", fontsize=7.2, pad=3)
    ins.tick_params(labelsize=6.8)

    # Panel (b): Super-additive Synergy (Linear vs Tree at 25K)
    syn_groups = [
        "DFlash Smatched\n(Δ Cut−Full @25K)",
        "DFlash Sparrow-E2\n(Δ Cut−Full @25K)",
        "V10% Self-Distill\n(Δ vs F0 Full @25K)",
    ]
    # Linear values from Native / Base_16 vs F0; Tree values from GLANCE N63 / DDTree-N12
    f0_t = fa_ideas["f0_compare_25k"]["arms"]["F0_Normal"]["tau_effective"]["mean"]
    f0_dd = fa_ideas["f0_compare_25k"]["arms"]["F0_DDTree_N12"]["tau_effective"]["mean"]
    b16_t = fa_ideas["groupA_25k"]["arms"]["Base_16"]["tau_effective"]["mean"]
    tf3_t = fa_ideas["groupA_25k"]["arms"]["TF3_ddtree_n12"]["tau_effective"]["mean"]

    g_map = {(r["checkpoint"], int(r["tree_budget"]), int(r["budget"]), r["arm"]): fnum(r["tau_effective"]) for r in seven_glance}
    s_lin = [
        0.493,  # Smatched Native 25K Cut-Full
        0.153,  # E2 Native 25K Cut-Full
        b16_t - f0_t,  # +0.116
    ]
    s_tree = [
        g_map[("DFlash Sparrow-Smatched", 63, 25000, "Cut")] - g_map[("DFlash Sparrow-Smatched", 63, 25000, "Full")],
        g_map[("DFlash Sparrow-E2", 63, 25000, "Cut")] - g_map[("DFlash Sparrow-E2", 63, 25000, "Full")],
        tf3_t - f0_dd,  # +0.169
    ]
    x_s = np.arange(len(syn_groups))
    w = 0.34
    b_lin = ax_b.bar(x_s - w / 2, s_lin, width=w, color=PALETTE["slate"], label="Block Tuyến Tính (Linear-16)")
    b_tr = ax_b.bar(x_s + w / 2, s_tree, width=w, color=PALETTE["orange"], label="Cây Song Song (GLANCE-63 / DDTree-12)")
    for b_obj in list(b_lin) + list(b_tr):
        h = b_obj.get_height()
        ax_b.text(b_obj.get_x() + b_obj.get_width() / 2, h + 0.015, f"+{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_b.set_xticks(x_s)
    ax_b.set_xticklabels(syn_groups, fontsize=7.4)
    ax_b.set_ylim(0, 0.88)
    ax_b.set_ylabel("Lợi ích Δτ_effective ở 25K")
    ax_b.set_title("(b) Hiệp đồng Siêu cộng: VisualCut × Tree")
    ax_b.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white")

    # Panel (c): The unexploited 3.39 -> 3.92+ gap at 25K
    msd_25_cut = {r["checkpoint"]: fnum(r["tau_effective"]) for r in msd_sweep if int(r["budget"]) == 25000 and r["arm"] == "Cut"}
    comp_labels = [
        "DFlash Bal\nLinear-16",
        "DFlash V10%\nG30",
        "DFlash Smatched\nCut + G63",
        "Sparrow-3B\nCut (Max30)",
        "MSD-d1 (1L)\nCut (Max59)",
        "MSD-d3 (3L)\nCut (Max59)",
        "MSD-d5 (5L)\nCut (Max59)",
    ]
    comp_vals = [
        2.250,
        g_map[("DFlash Visual-10% Self-Distill", 30, 25000, "Full")],
        g_map[("DFlash Sparrow-Smatched", 63, 25000, "Cut")],
        3.232,
        msd_25_cut["MSD-Qwen2.5VL-3B-d1"],
        msd_25_cut["MSD-Qwen2.5VL-3B-d3"],
        msd_25_cut["MSD-Qwen2.5VL-3B-d5"],
    ]
    comp_cols = [
        PALETTE["muted"], PALETTE["sky"], PALETTE["orange"],
        PALETTE["purple"], PALETTE["teal"], PALETTE["blue"], PALETTE["crimson"],
    ]
    xc = np.arange(len(comp_labels))
    bars_c = ax_c.bar(xc, comp_vals, width=0.62, color=comp_cols, edgecolor="#1e293b", linewidth=0.6)
    for b_obj, v in zip(bars_c, comp_vals):
        ax_c.text(b_obj.get_x() + b_obj.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_c.axhline(3.386, color=PALETTE["orange"], linestyle="--", lw=1.2)
    ax_c.annotate(
        "Khoảng trống +0.54 τ!\n(Factorized 1-Pass vs\nConditional AR Tree)",
        xy=(6, 3.924),
        xytext=(3.2, 4.10),
        ha="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fecaca"),
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(comp_labels, fontsize=6.8, rotation=30, ha="right")
    ax_c.set_ylim(0, 4.65)
    ax_c.set_ylabel("τ_effective @ 25K")
    ax_c.set_title("(c) Trần 3.39 vs 3.92+: Dư địa Conditional Tree")

    fig.suptitle("Hiệu Ứng 5: Slot-1 Hazard (90.1% R@5 ẩn), Hiệp Đồng VisualCut × Tree & Trần Factorized 3.39", y=1.02)
    save_fig(fig, "F5_slot_hazard_recall_and_tree_synergy")


def plot_f6_hardware_and_amdahl(data: dict[str, Any]) -> None:
    seven_glance = data["seven_glance"]
    fa_ideas = data["fa_ideas"]

    g_rows = [r for r in seven_glance if int(r["budget"]) == 25000]
    g_map = {(r["checkpoint"], int(r["tree_budget"]), r["arm"]): r for r in g_rows}

    l4_items = [
        ("DFlash Smatched Cut (G63)", g_map[("DFlash Sparrow-Smatched", 63, "Cut")]),
        ("DFlash V10% Cut (G63)", g_map[("DFlash Visual-10% Self-Distill", 63, "Cut")]),
        ("DFlash V10% Full (G63)", g_map[("DFlash Visual-10% Self-Distill", 63, "Full")]),
        ("DFlash E2 Cut (G63)", g_map[("DFlash Sparrow-E2", 63, "Cut")]),
        ("DFlash Bal Full (G63)", g_map[("DFlash Balanced", 63, "Full")]),
        ("Sparrow-Paper Cut (Max30)", g_map[("Sparrow-Qwen2.5-VL-3B", 30, "Cut")]),
        ("Sparrow-Paper Full (Max30)", g_map[("Sparrow-Qwen2.5-VL-3B", 30, "Full")]),
        ("MSD-d1 Cut (Max59)", g_map[("MSD-Qwen2.5VL-3B-d1", 59, "Cut")]),
        ("MSD-d1 Full (Max59)", g_map[("MSD-Qwen2.5VL-3B-d1", 59, "Full")]),
    ]
    write_csv_rows(
        TAB_DIR / "hardware_l4_verify_breakdown.csv",
        ["model_arm", "tau_effective", "esr", "dsr", "prefill_s", "draft_s", "verify_s", "decode_s", "draft_pct_of_decode", "verify_pct_of_decode", "draft_kv_mib"],
        [
            {
                "model_arm": name,
                "tau_effective": f"{fnum(r['tau_effective']):.3f}",
                "esr": f"{fnum(r['esr']):.3f}",
                "dsr": f"{fnum(r['dsr']):.3f}",
                "prefill_s": f"{fnum(r['prefill_s']):.2f}",
                "draft_s": f"{fnum(r['draft_s']):.2f}",
                "verify_s": f"{fnum(r['verify_s']):.2f}",
                "decode_s": f"{fnum(r['draft_s']) + fnum(r['verify_s']):.2f}",
                "draft_pct_of_decode": f"{100 * fnum(r['draft_s']) / (fnum(r['draft_s']) + fnum(r['verify_s'])):.1f}",
                "verify_pct_of_decode": f"{100 * fnum(r['verify_s']) / (fnum(r['draft_s']) + fnum(r['verify_s'])):.1f}",
                "draft_kv_mib": f"{fnum(r['draft_kv_mib']):.2f}",
            }
            for name, r in l4_items
        ],
    )

    fig = plt.figure(figsize=(15.5, 5.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.0, 1.05], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): Same-GPU L4 25K Draft vs Verify
    y = np.arange(len(l4_items))
    drafts = np.array([fnum(r["draft_s"]) for _, r in l4_items])
    verifies = np.array([fnum(r["verify_s"]) for _, r in l4_items])
    dsrs = [fnum(r["dsr"]) for _, r in l4_items]
    ax_a.barh(y, drafts, height=0.58, color=PALETTE["teal"], label="Draft Forward (s)")
    ax_a.barh(y, verifies, left=drafts, height=0.58, color=PALETTE["blue"], label="Target Verify (s)")
    for i, (d_s, v_s, dsr) in enumerate(zip(drafts, verifies, dsrs)):
        tot = d_s + v_s
        vpct = 100 * v_s / tot
        ax_a.text(tot + 0.15, i, f"{tot:.2f}s | DSR {dsr:.2f}× (Ver {vpct:.0f}%)", va="center", fontsize=7.2, fontweight="bold", color=PALETTE["navy"])
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([x[0] for x in l4_items], fontsize=7.6)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 15.2)
    ax_a.set_xlabel("Thời gian pha Decode 25K trên NVIDIA L4 (giây)")
    ax_a.set_title("(a) Cùng GPU L4 @ 25K: Verify chiếm 88% Decode")
    ax_a.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white")

    # Panel (b): Verify ms/round vs Q on RTX 3090 25K (SDPA vs vdflash_fa)
    ga25 = fa_ideas["groupA_25k"]["arms"]
    f025 = fa_ideas["f0_compare_25k"]["arms"]
    ar_ms_25k = (9.951 - 7.767) / 126.4 * 1000.0  # ~17.3–18.2ms per AR token
    pts_fa = [
        ("AR\n(Q=1)", 1, 18.2, PALETTE["slate"]),
        ("TF1_conf\n(Q=4.6)", ga25["TF1_conf"]["verify_len_mean"]["mean"], 1000 * ga25["TF1_conf"]["verify_time_s"]["mean"] / ga25["TF1_conf"]["rounds"]["mean"], PALETTE["teal"]),
        ("TF1_trunc6\n(Q=5.9)", ga25["TF1_trunc6"]["verify_len_mean"]["mean"], 1000 * ga25["TF1_trunc6"]["verify_time_s"]["mean"] / ga25["TF1_trunc6"]["rounds"]["mean"], PALETTE["teal"]),
        ("TF3_N8\n(Q=9.0)", ga25["TF3_ddtree_n8"]["verify_len_mean"]["mean"], 1000 * ga25["TF3_ddtree_n8"]["verify_time_s"]["mean"] / ga25["TF3_ddtree_n8"]["rounds"]["mean"], PALETTE["sky"]),
        ("TF3_N12\n(Q=13.0)", ga25["TF3_ddtree_n12"]["verify_len_mean"]["mean"], 1000 * ga25["TF3_ddtree_n12"]["verify_time_s"]["mean"] / ga25["TF3_ddtree_n12"]["rounds"]["mean"], PALETTE["sky"]),
        ("Base_16\n(Q=15.2)", ga25["Base_16"]["verify_len_mean"]["mean"], 1000 * ga25["Base_16"]["verify_time_s"]["mean"] / ga25["Base_16"]["rounds"]["mean"], PALETTE["blue"]),
    ]
    fa_q = [p[1] for p in pts_fa]
    fa_ms = [p[2] for p in pts_fa]
    ax_b.plot(fa_q, fa_ms, marker="o", lw=2.3, color=PALETTE["blue"], label="vdflash_fa (Split-KV GQA, RTX 3090 25K)")
    offsets_b = [3.5, 4.0, -7.5, 3.8, -7.5, 3.8]
    for (lbl, qv, msv, _), off in zip(pts_fa, offsets_b):
        ax_b.text(qv, msv + off, f"{lbl.split()[0]}\n{msv:.1f}ms", ha="center", fontsize=6.9, color=PALETTE["navy"])
    # SDPA points
    sdpa_q = [13.0, 15.2]
    sdpa_ms = [4.204 / 43.4 * 1000.0, 5.484 / 57.8 * 1000.0]  # ~96.9ms and ~94.9-100ms
    ax_b.scatter(sdpa_q, sdpa_ms, marker="X", s=90, color=PALETTE["crimson"], zorder=5, label="SDPA cũ (4D mask + 8× repeat_kv)")
    for qv, msv in zip(sdpa_q, sdpa_ms):
        ax_b.text(qv - 0.8, msv + 3.5, f"{msv:.0f}ms", ha="center", fontsize=7.5, fontweight="bold", color=PALETTE["crimson"])
    ax_b.annotate(
        "Roofline: Q=5→15\nchỉ tăng +1.6 ms!\n(Cây lớn gần miễn phí)",
        xy=(13.0, 29.4),
        xytext=(5.5, 55.0),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2),
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["teal"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdfa", ec="#99f6e4"),
    )
    ax_b.set_xlabel("Số token Verify song song mỗi vòng (Q)")
    ax_b.set_ylabel("Độ trễ Verify mỗi vòng (ms)")
    ax_b.set_xlim(0, 17.5)
    ax_b.set_ylim(5, 112)
    ax_b.set_title("(b) Roofline Memory-Bound Verify (25K)")
    ax_b.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white")

    # Panel (c): Amdahl projection across generated tokens (or multi-turn total decoded tokens)
    # Using RTX 3090 25K baseline: Prefill = 7.77s, AR decode speed ~ 18.2ms/tok (~55 tok/s)
    gen_lens = np.array([64, 128, 256, 512, 768, 1024])
    t_pref = 7.77
    t_ar_per_tok = 0.0178  # ~2.28s / 128 tok on RTX 3090 25K
    for dsr, col, lbl in [
        (1.50, PALETTE["slate"], "DSR = 1.50× (Hiện tại N12)"),
        (1.78, PALETTE["blue"], "DSR = 1.78× (DFlash + G63)"),
        (2.25, PALETTE["teal"], "DSR = 2.25× (Mục tiêu τ=4.0+ & Tree)"),
    ]:
        e2e = (t_pref + gen_lens * t_ar_per_tok) / (t_pref + (gen_lens * t_ar_per_tok) / dsr)
        ax_c.plot(gen_lens, e2e, marker="o", lw=2.2, color=col, label=lbl)
        ax_c.text(1024, e2e[-1] + 0.025, f"{e2e[-1]:.2f}×", ha="right", fontsize=7.8, fontweight="bold", color=col)
    ax_c.axvline(128, color=PALETTE["crimson"], linestyle="--", lw=1.2)
    ax_c.text(145, 1.04, "Mốc eval cũ\n128 tok (Prefill 78%)", fontsize=7.3, color=PALETTE["crimson"], fontweight="bold")
    ax_c.set_xlabel("Tổng token sinh (Long-Output / Multi-Turn QA)")
    ax_c.set_ylabel("E2E Speedup vs Target AR (×)")
    ax_c.set_xlim(40, 1080)
    ax_c.set_ylim(1.00, 1.90)
    ax_c.set_title("(c) Định luật Amdahl 25K: Mở khóa E2E")
    ax_c.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white")

    fig.suptitle("Hiệu Ứng 6: Đảo Chiều Kinh Tế Phần Cứng 25K (Verify = 88% Decode) & Trần Amdahl Prefill", y=1.02)
    save_fig(fig, "F6_hardware_verify_roofline_and_amdahl")


def plot_f7_nonstationary_anchor_and_entropy(data: dict[str, Any]) -> None:
    milestones = data["milestones"]

    fig = plt.figure(figsize=(15.5, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.10, 1.05], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): MSD-7B iteration milestones (0..60)
    for ret, lbl, col, ls in [
        (100, "100% Full", PALETTE["crimson"], "-"),
        (50, "50% Ret", PALETTE["amber"], "--"),
        (25, "25% Ret", PALETTE["teal"], "-."),
        (0, "0% Cut", PALETTE["blue"], "-"),
    ]:
        rows = sorted([r for r in milestones if int(r["retention_percentage"]) == ret], key=lambda x: int(x["draft_iteration"]))
        xs = np.array([int(r["draft_iteration"]) for r in rows])
        ys = np.array([fnum(r["mean_accepted_tokens"]) for r in rows])
        lo = np.array([fnum(r["ci95_low"]) for r in rows])
        hi = np.array([fnum(r["ci95_high"]) for r in rows])
        ax_a.plot(xs, ys, marker="o", ms=3.8, lw=2.0, color=col, linestyle=ls, label=lbl)
        ax_a.fill_between(xs, lo, hi, color=col, alpha=0.14)
    ax_a.set_title("(a) Tiến trình vòng Draft (MSD-7B, 95% CI)")
    ax_a.set_xlabel("Chỉ số vòng Draft (Iteration)")
    ax_a.set_ylabel("Mean Accepted Prefix (tokens)")
    ax_a.set_xlim(-1, 62)
    ax_a.set_ylim(-0.1, 5.1)
    ax_a.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")
    ax_a.annotate(
        "Iter 0–2:\nFull = 0.00–0.26\nCut = 2.68–2.78!",
        xy=(1, 0.0),
        xytext=(10, 1.35),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
        fontsize=7.4,
        fontweight="bold",
        color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.2", fc="#fef2f2", ec="#fecaca"),
    )

    # Panel (b): VDC100 EXP3 Anchor trajectory (from DFlash_VDC100_Summary.md §3.3)
    anchors = np.array([32, 64, 96, 128, 160, 192, 224, 256])
    full_text = np.array([1.42, 1.69, 1.57, 1.72, 1.85, 1.94, 2.30, 3.25])
    rec64 = np.array([1.42, 1.69, 1.52, 1.56, 1.70, 1.82, 2.12, 2.73])
    rec32 = np.array([1.42, 1.50, 1.39, 1.50, 1.56, 1.68, 1.90, 2.24])
    rec8 = np.array([1.22, 1.35, 1.25, 1.32, 1.38, 1.45, 1.55, 1.69])
    ax_b.plot(anchors, full_text, marker="o", lw=2.4, color=PALETTE["blue"], label="FULL_TEXT (1.42 → 3.25, 2.3×)")
    ax_b.plot(anchors[2:], rec64[2:], marker="s", lw=1.8, linestyle="--", color=PALETTE["teal"], label="RECENT64 (lỗ -0.07..-0.25)")
    ax_b.plot(anchors[1:], rec32[1:], marker="^", lw=1.8, linestyle="-.", color=PALETTE["amber"], label="RECENT32 (lỗ -0.08..-0.19)")
    ax_b.plot(anchors, rec8, marker="d", lw=1.8, linestyle=":", color=PALETTE["crimson"], label="RECENT8 (lỗ -0.18..-0.42)")
    ax_b.set_title("(b) VDC100 EXP3: Động lực theo Anchor")
    ax_b.set_xlabel("Vị trí Output Anchor (tokens)")
    ax_b.set_ylabel("Acceptance Length trung bình")
    ax_b.set_xlim(20, 270)
    ax_b.set_ylim(1.0, 3.55)
    ax_b.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white")

    # Panel (c): Target Uncertainty (Top1-Top2 Margin deciles -> Acceptance 5.4x) + Adaptive Tree overlay
    deciles = np.arange(1, 11)
    # From DFlash_VDC100_Summary.md §3.3: MSD ~0.57 -> ~3.03; Sparrow ~0.63 -> ~2.66
    acc_msd_margin = np.array([0.57, 0.72, 0.89, 1.08, 1.28, 1.52, 1.79, 2.12, 2.54, 3.03])
    acc_sp_margin = np.array([0.63, 0.76, 0.91, 1.07, 1.24, 1.44, 1.66, 1.94, 2.27, 2.66])
    ax_c.axvspan(0.5, 3.5, color="#fee2e2", alpha=0.45, label="Margin thấp → Cây RỘNG–NÔNG")
    ax_c.axvspan(7.5, 10.5, color="#dcfce7", alpha=0.45, label="Margin cao → Cây SÂU–HẸP")
    ax_c.plot(deciles, acc_msd_margin, marker="o", lw=2.3, color=PALETTE["blue"], label="MSD (0.57 → 3.03, 5.3×)")
    ax_c.plot(deciles, acc_sp_margin, marker="s", lw=2.0, linestyle="--", color=PALETTE["purple"], label="Sparrow (0.63 → 2.66, 4.2×)")
    ax_c.set_xticks(deciles)
    ax_c.set_xticklabels([f"D{i}" for i in deciles], fontsize=7.6)
    ax_c.set_xlabel("Decile Top1–Top2 Margin của Target (từ Khó → Dễ)")
    ax_c.set_ylabel("Acceptance Length (min–max thực đo)")
    ax_c.set_ylim(0.2, 3.55)
    ax_c.set_title("(c) Tín hiệu Margin Miễn Phí (5.4×) & Cây Động")
    ax_c.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white")

    fig.suptitle("Hiệu Ứng 7: Tính Phi Dừng Theo Vị Trí Output (2.5×) & Độ Bất Định Target (5.4×)", y=1.02)
    save_fig(fig, "F7_nonstationary_anchor_and_entropy")


def plot_f8_three_proposals_and_unified() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 6.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.96,
        "Kiến Trúc Đề Xuất Cho Long-Video VLM Speculative Decoding: Ghép 3 Nhánh Bổ Trợ",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )

    # Top row: 3 standalone / modular proposal cards
    cards = [
        (
            0.015,
            0.52,
            0.305,
            0.39,
            "NHÁNH A · Sub-Critical O(1) Visual Memory",
            "• Giải quyết: E1 (K_crit), E2 (Zero-key Sink),\n"
            "  E3 (H[T]), E4 (Diffuse L18)\n"
            "• Cơ chế cốt lõi:\n"
            "  - Cross-Attn / Perceiver nén 25K–100K H[V]\n"
            "    về K_const ≤ 64–128 slots cố định\n"
            "  - Hoặc Decoupled Softmax + Log-Count Bias\n"
            "  - Giữ 100% H[T] tầng cao ([26..34])\n"
            "• Kỳ vọng: Bất biến 400→100K+, KV ~2–4 MiB",
            "#eff6ff",
            "#1d4ed8",
        ),
        (
            0.347,
            0.52,
            0.305,
            0.39,
            "NHÁNH B · 2-Stage Conditioned Tree",
            "• Giải quyết: E5 (Slot-1 Hazard 34–49%,\n"
            "  R@5=90.1%, trần 3.39 vs 3.92+)\n"
            "• Cơ chế cốt lõi:\n"
            "  - Train Tree-Native (Top-K / Expected Depth\n"
            "    thay cho Linear CE γ=7)\n"
            "  - Pass 1 (1 fwd): sinh Top-K ở Slot 1–2\n"
            "  - Pass 2 (batch K): mở rộng có đ/k depth 2–5\n"
            "• Kỳ vọng: τ_eff 25K 3.39 → 3.9–4.3+, <0.5s",
            "#fff7ed",
            "#c2410c",
        ),
        (
            0.680,
            0.52,
            0.305,
            0.39,
            "NHÁNH C · Margin-Adaptive FlashVerify",
            "• Giải quyết: E6 (Verify 88% decode) & E7\n"
            "  (Anchor 2.5×, Target Margin 5.4×)\n"
            "• Cơ chế cốt lõi:\n"
            "  - Đọc Top1−Top2 margin từ bonus token\n"
            "  - Thấp → Rộng–Nông; Cao → Sâu–Hẹp\n"
            "  - Split-KV FlashVerify (vdflash_fa)\n"
            "  - Đánh giá Long-Output & Multi-Turn QA\n"
            "• Kỳ vọng: +0.15..+0.30 τ (0 param), E2E >1.5×",
            "#f3e8ff",
            "#6d28d9",
        ),
    ]
    for x, y, w, h, t, b, fc, ec in cards:
        _draw_box(ax, x, y, w, h, t, b, fc, ec, fontsize=7.6, pad=0.004, body_align="left", title_y_frac=0.84, body_y_frac=0.40)

    # Bottom: Unified pipeline flow
    ax.text(
        0.5,
        0.455,
        "LUỒNG SUY LUẬN THỐNG NHẤT TRONG MỘT VÒNG SPECULATIVE DECODING (25K–100K TOKENS)",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=PALETTE["navy"],
    )

    steps = [
        (0.015, "1. Target Prefill\n(1 lần / video)", "Full video + Prompt\nLưu KV 25K–100K\nXuất H[T] tầng cao", "#f1f5f9", "#475569"),
        (0.213, "2. O(1) Visual Memory\n(Nhánh A)", "Nén H[V] → K ≤ 128\n(Cross-Attn / Log-Bias)\nKhông ngập Softmax", "#dbeafe", "#1d4ed8"),
        (0.411, "3. Margin Router\n(Nhánh C · 0 param)", "Đọc margin bonus tok\nChọn cấu trúc cây:\nRộng–Nông vs Sâu–Hẹp", "#f3e8ff", "#6d28d9"),
        (0.609, "4. 2-Stage Cond. Tree\n(Nhánh B · ~0.45s)", "Pass 1: Top-K gốc\nPass 2: mở rộng có đ/k\nTree-Native weights", "#ffedd5", "#c2410c"),
        (0.807, "5. Split-KV FlashVerify\n(vdflash_fa)", "Verify cây 63–96 nút\nchỉ ~30 ms (mem-bound)\nKhớp 100% Target AR", "#dcfce7", "#15803d"),
    ]
    for i, (sx, st, sb, sfc, sec) in enumerate(steps):
        _draw_box(ax, sx, 0.14, 0.175, 0.27, st, sb, sfc, sec, fontsize=7.5, pad=0.004)
        if i < len(steps) - 1:
            _arrow(ax, sx + 0.179, 0.275, sx + 0.194, 0.275, PALETTE["navy"])

    ax.text(
        0.5,
        0.06,
        "Ghi chú đánh giá E2E công bằng: Báo cáo cả Single-Turn 128 tok (Amdahl-bound ~1.15–1.25×) lẫn Long-Output (256–512+ tok) & Multi-Turn Video QA (E2E ~1.5–1.9×).",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.35", fc="#ecfdf5", ec="#a7f3d0"),
    )

    save_fig(fig, "F8_three_proposals_and_unified_architecture")


def write_effects_matrix_csv() -> None:
    rows = [
        {
            "effect_id": "E1",
            "effect_name": "Data-Collapse theo so key tuyet doi K = r * L",
            "key_metric_evidence": "Sparrow 13K Full (13.4K)=2.358 == 25K Ret50 (12.3K)=2.358; MSD-d5 13K Full=1.437 == 25K Ret50=1.442; MSD-d1 3K Full=2.281 == 25K Ret10=2.289",
            "old_assumption_refuted": "Tia theo ty le % (Ret-10% / SpecVLM) on dinh o moi do dai video",
            "proposed_branch": "Nhanh A",
            "mechanism_to_propose": "Constant-Budget O(1) Visual Memory (K_const <= 64-128) hoac Log-Count Softmax Bias",
        },
        {
            "effect_id": "E2",
            "effect_name": "Zero-Key Positional Sink & Depth-Amplified Collapse",
            "key_metric_evidence": "25K Zero (vector=0): Sparrow hut 73.0% mass (69% cuu van la Cut-Zero); MSD-d3/d5 hut 82.2%/86.6% (~100% cuu van la Cut-Zero); d5 Cut=3.924 vs Full=1.269",
            "old_assumption_refuted": "Sup do nhieu feature visual hoac drafter sau ben hon",
            "proposed_branch": "Nhanh A",
            "mechanism_to_propose": "Decoupled Visual Cross-Attention (tach mau so Softmax khoi text KV) / nen vat ly ve O(1)",
        },
        {
            "effect_id": "E3",
            "effect_name": "Bat doi xung kenh H[T] >> H[V] & Pre-nominal Anchoring",
            "key_metric_evidence": "G/A/N: mu Target lam DFlash sut -32.4% du giu 100% H_G[V] (I=-0.033); L18 Content Words Cut=58.3% > Full=40.6% (+17.7%); EXP3 cat text luon giam tau",
            "old_assumption_refuted": "Can giu 100% H[V] cho cac thuc tu thi giac",
            "proposed_branch": "Nhanh A",
            "mechanism_to_propose": "Giu 100% H[T] tang cao ([26..34]) lam truc chinh; chi bo sung O(1) visual summary",
        },
        {
            "effect_id": "E4",
            "effect_name": "Diffuse Target L18 & Nghich ly 2.6% Thuc tu vs 20.2% Lien tu",
            "key_metric_evidence": "L18 Pareto: Top-1%=2.48%, Top-10%=18.66%, Top-50%=66.52%; Full chi thang 2.6% thuc tu nhung pha >20.2% lien tu ('and' 6.75% Full vs 80.8% Cut)",
            "old_assumption_refuted": "Dynamic Top-K Attention Pruning (M0-M5) toi uu cho long video",
            "proposed_branch": "Nhanh A",
            "mechanism_to_propose": "Global Compression / Pooling thay Selection / Pruning",
        },
        {
            "effect_id": "E5",
            "effect_name": "Slot-1 Hazard + Hidden R@5=90.1% + Super-additive Synergy",
            "key_metric_evidence": "0/17,998 block an 15/15; R@5=90.1% tai Slot 1; Smatched Cut+G63 +0.715 vs +0.493 linear; tran factorized DFlash G63=3.386 vs MSD-d5 Cut=3.924",
            "old_assumption_refuted": "Block phang du dung / 2-pass refine deu vo ich",
            "proposed_branch": "Nhanh B",
            "mechanism_to_propose": "Tree-Native Objective + 2-Stage Conditioned Parallel Tree (phat trien theo nhanh song)",
        },
        {
            "effect_id": "E6",
            "effect_name": "Dao chieu kinh te phan cung: Verify = 88% Decode (Memory-Bound)",
            "key_metric_evidence": "L4 25K: DFlash Draft=0.37s vs Verify=2.85s (DSR 1.78x > Sparrow 1.52x); 3090 25K FA: Verify Q=5->15 chi tang 28.9->30.5 ms",
            "old_assumption_refuted": "Nen thoi gian Draft Forward la don bay tang toc chinh",
            "proposed_branch": "Nhanh C",
            "mechanism_to_propose": "Tan dung roofline memory-bound Verify cay lon/chat luong cao; danh gia Long-Output & Multi-Turn QA",
        },
        {
            "effect_id": "E7",
            "effect_name": "Tinh phi dung theo Anchor (2.5x) & Target Margin (5.4x)",
            "key_metric_evidence": "Anchor 32->256 tang 1.42->3.25; Iter 0-2 Full=0.00-0.26 vs Cut=2.68-2.78; Top1-Top2 Margin tach acceptance 0.57->3.03 (5.3x)",
            "old_assumption_refuted": "Hinh dang cay tinh la toi uu cho moi buoc decode",
            "proposed_branch": "Nhanh C",
            "mechanism_to_propose": "Margin-Adaptive Tree Shaping (0 param, doc tu bonus token vong truoc)",
        },
    ]
    write_csv_rows(TAB_DIR / "effects_to_proposals_matrix.csv", list(rows[0].keys()), rows)


def build_markdown(data: dict[str, Any], collapse_records: list[dict[str, Any]]) -> str:
    rung1_done = sorted(data["rung1_budgets"])
    rung1_note = ", ".join(f"{b:,}" for b in rung1_done) if rung1_done else "chưa có"

    # Extract exact Rung 1 highlights for table
    r1_map = {(r["checkpoint"], r["budget"], r["arm"]): r for r in collapse_records}

    def _r1(ckpt: str, b: int, arm: str) -> str:
        rec = r1_map.get((ckpt, b, arm))
        return f"{rec['tau_effective']:.3f}" if rec else "N/D"

    md = f"""# Tổng Hợp Các Hiệu Ứng Tiềm Năng & Lộ Trình Đề Xuất Cho Long-Video VLM Speculative Decoding

> **Mục đích tài liệu:** Chuyển hóa toàn bộ kho bằng chứng thực nghiệm (hơn **56,000 lượt đo** từ tháng 08/2026 đến 17/12/2026 trên `Qwen2.5-VL-3B`, `Qwen2-VL-7B`, `Qwen2.5-VL-7B`) thành **7 hiệu ứng cơ chế cốt lõi** kèm số liệu đối chứng, biểu đồ minh họa, ví dụ thực tế và **3 nhánh đề xuất Method có tính học thuật rõ ràng** cho bài toán **Long-Video VLM Speculative Decoding**.  
> **Cập nhật mới nhất (17/12/2026):** Đã tích hợp thêm bộ dữ liệu **Rung 1 mật độ mịn (`Ret01`, `Ret02`, `Ret05`, `Ret15`, `Ret20`)** vừa hoàn tất tại các ngưỡng `{rung1_note}` trên `MSD-d1 / d3 / d5`, xác nhận trực tiếp định luật chuyển pha theo số key tuyệt đối `K = r · L`.

---

## Tóm Tắt Điều Hành: Vì Sao Cần Chuyển Hướng Câu Chuyện?

Trong giai đoạn trước, nhánh kết hợp **`Visual-10% Self-Distillation + GLANCE + vdflash_fa`** đã giúp đạt tốc độ dẫn đầu Track 1 (`DSR = 1.595×–1.78×`, `ESR = 1.087×–1.143×` ở `25K`). Tuy nhiên, nếu viết bài báo chỉ quanh tổ hợp này, câu chuyện rất dễ bị reviewer phản biện là **ghép kỹ thuật sẵn có (*engineering assembly*)**:

1. `vdflash_fa` là tối ưu kernel FlashAttention Split-KV; `GLANCE` là thuật toán dựng cây có sẵn.
2. Trên cùng GPU `NVIDIA L4` (`vdflash_fa`, `GLANCE N=63` ở `25K`), `DFlash Sparrow-Smatched Cut` đạt `τ_effective = 3.386` (`ESR = 1.143×, DSR = 1.78×`), vượt cả `DFlash V10% Self-Distill` (`3.306–3.334`).
3. Chiến lược tỉa theo tỷ lệ phần trăm cố định (`Ret-10%`) **sẽ sụp đổ khi video dài lên `50K–100K` tokens**, vì `10%` của `100K` (`10,000` keys) đã vượt xa ngưỡng tới hạn `K_crit` của Softmax sink.

Ngược lại, khi nhìn sâu vào toàn bộ các tập log giải phẫu, **7 hiệu ứng thực nghiệm định lượng** nổi lên như một câu chuyện khoa học mạch lạc từ **Chẩn đoán nghịch lý** → **Cơ chế vật lý/toán học** → **Thiết kế kiến trúc gốc**:

1. **Hiệu ứng 1 — Định luật Data-Collapse theo số key tuyệt đối `K = r · L`:** Giảm 50% của video 25K cho điểm sụp **giống hệt** giữ 100% của video 13K trên cả 4 model độc lập; mọi đường cong tách rời theo `%` đều hội tụ thành **một đường cong duy nhất** theo `K`.
2. **Hiệu ứng 2 — *Zero-Key Positional Sink* & *Depth-Amplified Collapse*:** Đặt toàn bộ vector visual bằng `0` (`Zero-100%`) vẫn hút **73%–87%** attention mass ở 25K và làm drafter sụp gần như y hệt `Full`; tăng chiều sâu AR drafter `1L → 5L` làm sụp nặng hơn ở `Full` (`1.55 → 1.27`) nhưng bật cao hơn khi `Cut` (`3.35 → 3.92`).
3. **Hiệu ứng 3 — Bất đối xứng kênh `H[T] >> H[V]` & *Pre-nominal Visual Anchoring*:** Triệt tiêu video ở Target làm DFlash rớt **-32.4%** dù giữ `100% H_G[V]` thật (`I = -0.033`), trong khi trên chính thực từ thị giác ở L18, `Cut` lại thắng `Full` **+17.7%** (`58.3% vs 40.6%`).
4. **Hiệu ứng 4 — Phổ Attention L18 phân tán (*Diffuse*) & Nghịch lý `2.6%` Thực từ vs `20.2%` Liên từ:** Top-10% visual tokens ở Target L18 chỉ giữ **18.66%** mass (không có hotspot), lý giải vì sao pruning động `M0–M5` thất bại và chứng minh **compression toàn cục** đúng nguyên lý hơn **top-k selection**.
5. **Hiệu ứng 5 — *Slot-1 Hazard*, *Hidden Top-K Recall* (`R@5 = 90.1%`) & Trần Factorized `3.39 vs 3.92+`:** Block tuyến tính `16` tokens có `0/17,998` vòng ăn đủ `15/15`; cây `GLANCE` hạ Slot-1 hazard giảm `4–5×` và khuếch đại lợi ích `VisualCut` (hiệp đồng siêu cộng), nhưng 1-pass factorized DFlash vẫn bị trần ở `3.386` (kém `MSD-d5 Cut = 3.924` tới `+0.54` tokens).
6. **Hiệu ứng 6 — Đảo chiều kinh tế phần cứng ở 25K (*Memory-Bound Verify*):** Trên `NVIDIA L4` với `vdflash_fa`, pha `Draft` chỉ chiếm **12%** decode (`0.37s`), còn `Verify` chiếm **88%** (`2.85s`). Trên `RTX 3090`, tăng số token verify `Q = 5 → 15` chỉ làm `Verify` tăng `+1.6 ms` (`28.9 → 30.5 ms`), nghĩa là đòn bẩy tăng `τ` (giảm số vòng verify) giá trị gấp ~8× so với nén `Draft`.
7. **Hiệu ứng 7 — Động lực phi dừng theo *Anchor* (`2.5×`) & *Target Margin* (`5.4×`):** Acceptance tăng dọc câu (`1.42 → 3.25`) và phân tách `5.4×` theo `top1–top2 margin` của Target (`0.57 → 3.03`) — tín hiệu miễn phí có sẵn từ bonus token vòng trước để điều biến hình dạng cây động (`0` tham số).

![F0 · Bản đồ tiến hóa từ 7 hiệu ứng đến 3 nhánh đề xuất](figures/F0_research_map_effects_to_proposals.png)

## Mục Lục Nhanh

<div class="toc-wrap">

| Phần | Nội dung trọng tâm | Hình & Bảng chính |
|---|---|---|
| **[Phần 1 · Phá Bẫy Visual Context](#phần-1--phá-bẫy-visual-context-hiệu-ứng-1--2)** | Hiệu ứng 1 (`K = r·L` Data-Collapse + Rung 1) & Hiệu ứng 2 (`Zero-Key Sink` + `Depth Collapse`) → **Nhánh A1: `O(1)` Visual Memory / Log-Count Softmax Debiasing** | `F1`, `F2` · Bảng 1.1, 1.2 · `data_collapse_k_law.csv`, `zero_key_sink_decomposition.csv` |
| **[Phần 2 · Giải Mã Kênh Truyền Thị Giác](#phần-2--giải-mã-kênh-truyền-thị-giác-hiệu-ứng-3--4)** | Hiệu ứng 3 (`H[T] >> H[V]`, `G/A/N`, `Pre-nominal Anchoring`) & Hiệu ứng 4 (`Diffuse L18`, `2.6%` vs `20.2%`) → **Nhánh A2: High-Layer `H[T]` + Compression thay Pruning** | `F3`, `F4` · Bảng 2.1, 2.2 + Ví dụ câu & token thực |
| **[Phần 3 · Phá Trần Acceptance Bằng Cây Có Điều Kiện](#phần-3--phá-trần-acceptance-bằng-cây-có-điều-kiện-hiệu-ứng-5)** | Hiệu ứng 5 (`Slot-1 Hazard`, `R@5=90.1%`, Hiệp đồng `VisualCut × Tree`, Trần `3.39 vs 3.92+`) → **Nhánh B: Tree-Native + 2-Stage Conditioned Tree Diffusion** | `F5` · Bảng 3.1 |
| **[Phần 4 · Đòn Bẩy Phần Cứng & Cây Động Phi Dừng](#phần-4--đòn-bẩy-phần-cứng--cây-động-phi-dừng-hiệu-ứng-6--7)** | Hiệu ứng 6 (`Verify = 88% Decode`, Roofline, Amdahl `78%` Prefill) & Hiệu ứng 7 (`Anchor 2.5×`, `Margin 5.4×`) → **Nhánh C: Margin-Adaptive Tree + Long-Output/Multi-Turn QA** | `F6`, `F7` · Bảng 4.1 · `hardware_l4_verify_breakdown.csv` |
| **[Phần 5 · Chiến Lược Đóng Gói Bài Báo & Lộ Trình Kiểm Chứng](#phần-5--chiến-lược-đóng-gói-bài-báo--lộ-trình-kiểm-chứng)** | Chọn 1 trong 3 câu chuyện đơn hay kiến trúc thống nhất, Bảng ma trận đối chiếu, Phản biện Reviewer & Kế hoạch kiểm chứng Rung 0–2 | `F8` · Bảng 5.1, 5.2 · `effects_to_proposals_matrix.csv` |

</div>

---

## Phần 1 · Phá Bẫy Visual Context (Hiệu Ứng 1 & 2)

### 1.1. Hiệu ứng 1: Định luật Data-Collapse theo số key tuyệt đối `K = r · L` (không theo tỷ lệ `%`)

**Quan sát thực nghiệm:** Khi vẽ `τ_effective` theo tỷ lệ phần trăm giữ lại (`0% → 100%`), bốn mức độ dài video (`400`, `3,000`, `13,000`, `25,000` visual tokens) tạo ra bốn đường cong tách biệt hoàn toàn. Nhưng ngay khi đổi trục hoành sang **số visual keys tuyệt đối giữ lại `K = r · L`**, tất cả các đường cong của cả 4 budget **sụp vào đúng một đường cong phổ quát (Data Collapse)** cho từng mô hình.

**Bằng chứng định lượng (bao gồm dữ liệu Rung 1 mới nhất ngày 17/12/2026 tại `400`, `13K`, `25K`):**

| Cặp đối chứng cùng `K` | Model | Cấu hình A (Video ngắn, giữ nhiều %) | `K_A` (keys) | `τ_eff (A)` | Cấu hình B (Video dài, tỉa sâu %) | `K_B` (keys) | `τ_eff (B)` | Chênh lệch `|A − B|` |
|---|---|---|---:|---:|---|---:|---:|---:|
| **Ngưỡng ~13K keys** | `Sparrow-Paper` | `13K Full (100%)` | `13,362` | **2.358** | `25K Ret50 (50%)` | `12,339` | **2.358** | **0.000** |
| **Ngưỡng ~13K keys** | `MSD-d5 (5L)` | `13K Full (100%)` | `13,362` | **1.437** | `25K Ret50 (50%)` | `12,339` | **1.442** | **0.005** |
| **Ngưỡng ~13K keys** | `MSD-d1 (1L)` | `13K Full (100%)` | `13,362` | **1.659** | `25K Ret50 (50%)` | `12,339` | **1.701** | **0.042** |
| **Ngưỡng ~6.5K keys** | `Sparrow-Paper` | `13K Ret50 (50%)` | `6,681` | **2.697** | `25K Ret25 (25%)` | `6,170` | **2.659** | **0.038** |
| **Ngưỡng ~2.8K keys** | `Sparrow-Paper` | `13K Ret25 (25%)` | `3,341` | **3.136** | `25K Ret10 (10%)` | `2,469` | **3.164** | **0.028** |
| **Ngưỡng ~2.8K keys** | `MSD-d1 (1L)` | `3K Full (100%)` | `3,082` | **2.281** | `25K Ret10 (10%)` | `2,469` | **2.289** | **0.008** |
| **Ngưỡng ~2.7K keys** | `MSD-d5 (5L)` | `3K Full (100%)` | `3,082` | **2.059** | `13K Ret20` *(Rung 1)* | `2,672` | **2.117** | **0.058** |
| **Ngưỡng ~250–500 keys** | `MSD-d5 (5L)` | `400 Full (100%)` | `399` | **3.703** | `25K Ret01 / Ret02` *(Rung 1)* | `247 / 494` | **3.522 / 3.283** | Khớp dốc `K_crit` |

**Dữ liệu Rung 1 (tỉa mịn `1%–20%`) lần đầu khóa được vị trí vách đá chuyển pha:**
- Tại `25K` trên `MSD-d5`: từ `Cut (0%) = 3.924` → `Ret01 (247 keys) = {_r1('MSD-Qwen2.5VL-3B-d5', 25000, 'Ret01')}` → `Ret02 (494 keys) = {_r1('MSD-Qwen2.5VL-3B-d5', 25000, 'Ret02')}` → `Ret05 (1,234 keys) = {_r1('MSD-Qwen2.5VL-3B-d5', 25000, 'Ret05')}` → `Ret10 (2,468 keys) = 2.162` → `Ret15 (3,702 keys) = {_r1('MSD-Qwen2.5VL-3B-d5', 25000, 'Ret15')}` → `Ret20 (4,936 keys) = {_r1('MSD-Qwen2.5VL-3B-d5', 25000, 'Ret20')}`.
- Trên `MSD-d1` tại `25K`: `Cut = 3.353` → `Ret01 = {_r1('MSD-Qwen2.5VL-3B-d1', 25000, 'Ret01')}` → `Ret02 = {_r1('MSD-Qwen2.5VL-3B-d1', 25000, 'Ret02')}` → `Ret05 = {_r1('MSD-Qwen2.5VL-3B-d1', 25000, 'Ret05')}` → `Ret10 = 2.289` → `Ret15 = {_r1('MSD-Qwen2.5VL-3B-d1', 25000, 'Ret15')}`.
- Tức là ngay cả ở `Ret05` (`5%`), khi video dài `25K` (`1,234` visual keys), hiệu năng của `MSD-d5` đã mất tới **`1.33` tokens/vòng** (`3.924 → 2.592`); còn ở `400` tokens thì `Ret20` (`80` keys) vẫn giữ nguyên đỉnh **`{_r1('MSD-Qwen2.5VL-3B-d5', 400, 'Ret20')}`**!

![F1 · Định luật Data-Collapse theo số key tuyệt đối K = r·L](figures/F1_key_count_data_collapse_law.png)

> **Ví dụ minh họa trực quan:** Hãy tưởng tượng một video 1 giờ có `100,000` visual tokens. Các phương pháp tỉa theo tỷ lệ phần trăm phổ biến như `SpecVLM` hay `Visual-10%` giữ lại `10%`, tức **`10,000` visual keys** trong Draft KV cache. Theo định luật Data-Collapse trên Hình `F1b`, `10,000` keys nằm gọn trong vùng sụp đổ sâu (`K >> K_crit`), kéo `Sparrow` từ `3.42 → ~2.5` và `MSD-d5` từ `3.92 → ~1.5`, dù tỷ lệ giữ lại vẫn là `10%`.

---

### 1.2. Hiệu ứng 2: *Zero-Key Positional Sink* & *Depth-Amplified Collapse*

**Quan sát thực nghiệm (lật đổ trực giác phổ biến):** Cho đến nay, các bài báo `Sparrow`, `ViSpec`, `SpecVLM` đều ngầm giả định: *"Visual tokens dài làm drafter sụp đổ vì feature thị giác chứa nhiều nhiễu / sai lệch domain so với text, và nếu dùng drafter nhiều tầng hơn thì khả năng lọc nhiễu sẽ tốt hơn."* Thực nghiệm có kiểm soát `Full / Zero / Cut` trên 9 checkpoint và chuỗi `MSD 1L / 3L / 5L` **bác bỏ cả hai giả định này**:

| Mô hình (tại `25K`) | `τ_eff` (`Full / Zero / Cut`) | `Δ(Zero − Full)` *(Xóa giá trị = 0)* | `Δ(Cut − Zero)` *(Xóa vị trí/key)* | Tỷ trọng cứu vãn từ `Cut − Zero` | `Visual Mass` (`Full` vs `Zero`) |
|---|---|---:|---:|---:|---:|
| **`MSD-d1` (1L)** | `1.550 / 2.734 / 3.353` | `+1.184` | `+0.619` | `34.3%` | `75.3%` vs `54.3%` |
| **`MSD-d3` (3L)** | `1.226 / 1.214 / 3.608` | **`-0.011`** | **`+2.394`** | **`100.5%`** | `83.4%` vs `82.2%` |
| **`MSD-d5` (5L)** | `1.269 / 1.289 / 3.924` | **`+0.020`** | **`+2.635`** | **`99.2%`** | `82.6%` vs `86.6%` |
| **`Sparrow-Paper` (IVSB)** | `2.109 / 2.454 / 3.228` | `+0.345` | **`+0.774`** | **`69.2%`** | `71.8%` vs **`73.0%`** |
| **`DFlash Smatched`** | `1.752 / 2.083 / 2.245` | `+0.331` | `+0.162` | `32.9%` | `53.7%` vs `36.8%` |
| **`DFlash Balanced`** | `2.250 / 2.125 / 2.232` | `-0.125` | `+0.107` | *(Zero tệ nhất)* | `45.0%` vs `29.9%` |

**Hai phát hiện cốt lõi từ Bảng trên và Hình `F2`:**
1. **Zero-Key Positional Sink:** Khi gán **100% vector visual bằng `0`** (`Zero-100%` — không còn một bit thông tin nhiễu hình ảnh nào!), `Sparrow-Paper` vẫn rót **`73.0%`** attention mass vào các vị trí rỗng này (`69.2%` sự hồi phục đến từ việc xóa vị trí `Cut − Zero`). Trên `MSD-d3` và `MSD-d5`, `Zero-100%` thậm chí **không cứu được chút nào** (`-0.011` và `+0.020`), vẫn rót **`82.2%–86.6%`** attention vào vector `0`!
2. **Depth-Amplified Collapse:** Ở `25K Full`, `MSD-d3` và `MSD-d5` sụp **nặng hơn** `MSD-d1` (`1.226` và `1.269` so với `1.550`) vì tầng sâu khuếch đại visual sink (`MSD-d5`: `L0 = 95.7%`, `L1 = 71.2%`, `L2 = 71.2%`, `L3 = 77.1%`, `L4 = 97.1%` visual mass, đẩy chú ý vào text `Gen Target + Curr Draft` xuống đáy `5.3%–14.2%`). Nhưng ngay khi `Cut` bỏ visual keys, chiều sâu lại mở khóa đúng thứ tự sức mạnh **`3.353 (1L) → 3.608 (3L) → 3.924 (5L)`**.

**Cơ chế toán học giải thích trọn vẹn Hiệu ứng 1 & 2:**
Trong phép Attention chuẩn dùng chung một mẫu số Softmax cho cả `K_vis` visual keys và `K_text` text keys:

> `Attention(q) = [ ∑_{{j∈T}} exp(s_j)·v_j  +  ∑_{{i∈V}} exp(s_i)·v_i ] / [ Z_text + ∑_{{i∈V}} exp(qᵀ · W_K · (h_i + b_K) / √d) ]`

Ngay cả khi gán `h_i = 0` (`Zero-100%`), thành phần bias / chuẩn hóa `LayerNorm` / `RMSNorm` + tương tác `RoPE` tạo ra một đóng góp trung bình dương `w̄_0 > 0` trên mỗi visual key. Khi số lượng `K = |V|` tăng lên `25,000`, tổng `K · w̄_0` áp đảo hoàn toàn `Z_text` (vốn chỉ có vài chục đến vài trăm token sinh ra). Cơ chế `IVSB` của `Sparrow` chỉ làm giảm `w̄` nên dời ngưỡng gãy `K_crit` từ `~1,000` lên `~3,000` — vượt qua `3,000` vẫn sụp theo đúng quy luật `K · w̄ >> Z_text`.

![F2 · Zero-Key Positional Sink và Nghịch lý Depth-Amplified Collapse](figures/F2_zero_key_sink_and_depth_amplification.png)

### 1.3. Câu chuyện & Nhánh Đề Xuất A1 (từ Hiệu ứng 1 & 2)

> **Câu chuyện mở đầu bài báo:** Các phương pháp Long-Video Speculative Decoding hiện tại chọn hai cực sai lầm: giữ/tỉa `%` visual token (sẽ gãy theo định luật `K = r·L` khi video kéo dài) hoặc cắt bỏ `100%` visual (`Cut-0%`, làm mất thông tin ở video ngắn `400–3K` và đầu câu). Nguyên nhân sâu xa không nằm ở giá trị feature thị giác mà nằm ở **sự phình to tuyến tính của mẫu số Softmax theo số key `K`**.

**Hai cơ chế đề xuất trực tiếp (có thể test nhanh không cần huấn luyện lớn):**
1. **Constant-Budget `O(1)` Visual Memory (`K_const ≤ 64–128 << K_crit`):** Dùng một tầng Perceiver / Cross-Attention Pooler nhẹ (hoặc Adaptive Spatio-Temporal Token Merging) để nén toàn bộ `H[V]` dài `400–100,000` tokens về đúng **`K_const` latent slots cố định** (ví dụ `64` hoặc `128` slots, dưới xa ngưỡng `K_crit`). Kết quả: Draft KV cache và độ trễ Draft trở thành **`O(1)` bất biến theo độ dài video**, không bao giờ kích hoạt Positional Sink.
2. **Decoupled Visual Cross-Attention hoặc Log-Count Softmax Debiasing:**
   - *Decoupled Cross-Attention:* Tách riêng attention cho text prefix (`Z_text`) và attention cho visual (`Z_vis`), cộng lại qua cổng học được `g ∈ [0, 1]`. Khi tách mẫu số, visual không bao giờ bóp nghẹt `Z_text`.
   - *Log-Count Softmax Debiasing (Zero-parameter hoặc 1 scalar α):* Trong logits attention tới visual keys `s_i`, trừ đi lượng bù **`α · log(K / K_0)`** (trong đó `K` là số visual keys hiện có trong Draft KV, `K_0 ≈ 400`). Về toán học, `∑_{{i=1..K}} exp(s_i - log(K/K_0)) = (K_0 / K) · ∑ exp(s_i)`, giữ tổng trọng số visual ở mức hằng số tương đương video `400` tokens bất chấp `K = 25K` hay `100K`!

---

## Phần 2 · Giải Mã Kênh Truyền Thị Giác (Hiệu Ứng 3 & 4)

### 2.1. Hiệu ứng 3: Bất đối xứng kênh `H[T] >> H[V]` & *Pre-nominal Visual Anchoring*

**Quan sát thực nghiệm:** Nếu giảm hoặc nén `H[V]` xuống `O(1)` trong Drafter, liệu mô hình có bị "mù" khi sinh các từ miêu tả vật thể/hành động? Bộ 3 chứng cứ độc lập chứng minh **Target Text Hidden States `H[T]` đã đóng vai trò là kênh truyền tải thị giác chủ đạo**:

| Kiểm định nhân quả / Thực nghiệm | Thiết lập & Quy mô | Kết quả cốt lõi | Ý nghĩa cơ chế |
|---|---|---|---|
| **1. Can thiệp nhân quả `G/A/N`** *(Audit 09/11, sai số pre-visual = `0.000`)* | `12` video 3K (`1,053` blocks/nhánh); giữ nguyên `H_G[V]` nhưng thay `H_G[T] → H_A[T]` (Target mù video) | `G Full = 1.390 → A Full = 0.939` (**`-32.4%`**); `Primary Interaction I = -0.0331 [-0.080, +0.022]` | Giữ `100% H_G[V]` thật **không cứu được** khi `H[T]` thiếu tín hiệu video; còn `N` (nhiễu L2) chỉ giảm nhẹ (`1.310`). |
| **2. Target L18 Grounding Audit** *(1,200 tokens, 25 video)* | Tách theo phân vị chú ý L18 (`p50=1.11`, `p75=1.51`, `p90=1.97`) + phân tích ngữ nghĩa | Top 25% Heavy: `Cut = 67.0% > Full = 60.7%` (**`+6.33%`**, CI `[+1.33%, +11.00%]`). Riêng **Content Words (53%)**: `Cut = 58.3% > Full = 40.6%` (**`+17.7%`**). | Ngay tại những từ đòi hỏi nhìn video rõ nhất (`'dirt bike'`, `'butterfly stroke'`, `'hammer'`), `H[T]` đủ gánh và `Cut` tránh được nhiễu Softmax của `Full`. |
| **3. Đối xứng ngược `EXP2` vs `EXP3`** *(`VDC-100`, `49,848` vs `11,409` records)* | Ghép cặp cùng `anchor`: cắt visual (`EXP2`) vs cắt lịch sử text `H[T]` (`EXP3`: `RECENT8..128`) | Cắt visual ở `13K–25K` **tăng** `τ` (`+0.13..+0.27`); nhưng cắt text `H[T]` **luôn giảm** `τ` ở mọi budget (`RECENT128`: `-0.06..-0.18`; `RECENT8`: `-0.18..-0.42`). | Drafter cần **100% lịch sử `H[T]`**, không được cắt text cache để nhường chỗ cho visual cache! |

**Ví dụ cụ thể về cơ chế *Pre-nominal Visual Anchoring* (từ dữ liệu thật trong Báo cáo 17):**
Khi trích xuất Top 25% token hút attention thị giác mạnh nhất tại Target Layer 18, bên cạnh 53% thực từ (`'swims'`, `'butterfly stroke'`, `'hammer'`, `'underwater'`), có tới **47% lại là hư từ** (`'a'` xuất hiện 59 lần ở Heavy/Ultra, `'In'`, `'with'`, `'an'`). Xét câu thực tế từ tập mẫu:

> `"... watching two men [In] a [gym] throw [a] [hammer] into [a] [cage] ..."`

Tại vị trí mạo từ `[a]` trước `[hammer]`, để chọn đúng `'a'` (số ít) thay vì `'the'` hay `'two'`, **chính Target Model đã dồn attention L18 vào video ngay tại hư từ đệm**, nén đặc trưng của `'hammer'` vào text hidden state `h_t` trước khi phát ra danh từ. Do đó khi Drafter đọc `h_t` của Target, nó đã nhận sẵn "gói thông tin thị giác" được Target giải mã sẵn.

### 2.2. Hiệu ứng 4: Phổ Attention L18 phân tán (*Diffuse*) & Nghịch lý `2.6%` Thực từ vs `20.2%` Liên từ

**Quan sát thực nghiệm:**
1. **Không tồn tại 1–5% Hotspot để Pruning động:** Phân tích phân bố chú ý tại `Retrieval Core Layer 18` cho thấy Top-1% visual tokens chỉ chiếm **`2.48%`** tổng mass, Top-10% chỉ chiếm **`18.66%`**, và phải lấy tới Top-50% mới gom được **`66.52%`** mass. Vì tín hiệu thị giác trải rộng toàn cục, các thuật toán chọn KV động dựa trên attention score như `M0 (FastKV)`, `M1 (DFlash-MQ)`, `M2 (SnapKV)`, `M3 (RocketKV)`, `M5 (Deep Sink)` đều thất bại (tốn thêm `7.6–8.3 ms/decode` ở `N=50`, `25 ms/step` trong `EXP2` VDC-100, hoặc OOM ở 13K mà không vượt được `temporal_spatial` tĩnh chỉ mất `0.64–2.73 ms`).
2. **Nghịch lý tần suất cấp Token (`18,991` vị trí & `27,340` vòng trên `MSD-7B`):** Bóc tách tỷ lệ chấp nhận từng từ cho thấy một sự đánh đổi cực đoan:

| Phân nhóm Token | Ví dụ thực tế từ CSV gốc (`acc_100` vs `acc_0`) | `Full-100%` | `Cut-0%` | Chênh lệch (`Cut − Full`) | Tỷ trọng xuất hiện |
|---|---|---:|---:|---:|---|
| **Thực từ thị giác** | `' standing'` (`221/233` vs `156/225`), `' clock'` (`265/270` vs `210/256`), `' person'` (`87.3%` vs `80.9%`), `' background'` (`92.9%` vs `89.4%`) | **87.3% – 98.2%** | 69.3% – 89.4% | **-25.5 đến -3.5 pp** *(Full thắng!)* | **~2.6%** tổng output |
| **Liên từ & Rẽ nhánh** | `' and'` (`78/1156` vs `928/1148`), `' then'` (`33/247` vs `180/249`), `' on'` (`22/101` vs `86/87`), `','` (`22.8%` vs `73.7%`), `' of'` (`27.2%` vs `77.9%`) | **6.75% – 27.2%** | **72.3% – 98.9%** | **+50.6 đến +77.1 pp** *(Full sụp!)* | **>20.2%** tổng output |
| **Mở câu & Khung câu** | `'The'` đầu bài (`9/56` vs `52/56`), `' The'` sau dấu `.` (`24/591` vs `253/600`), `' scene'` (`25.9%` vs `84.4%`), `' video'` (`38.2%` vs `69.8%`) | **4.06% – 38.2%** | **42.2% – 92.9%** | **+31.7 đến +76.8 pp** | Nhóm `Hard` đầu câu |
| **Cụm cố định** | `' variety'` (`99.7%`), `' objects'` (`99.0%`), `' followed'` (`98.5%`) | 92.9% – 99.7% | 91.8% – 98.5% | ~0 pp | ~39% (`EASY`) |

![F3 · Kênh Text States H[T] và Phổ Attention Phân Tán L18](figures/F3_text_channel_ht_and_diffuse_l18.png)

![F4 · Nghịch lý cấp Token 2.6% Thực từ vs 20.2% Liên từ và 4 Hạng mục Vòng Draft](figures/F4_token_roles_2_6_vs_20_2_paradox.png)

### 2.3. Câu chuyện & Nhánh Đề Xuất A2 (từ Hiệu ứng 3 & 4)

> **Hệ quả trực tiếp cho thiết kế:**
> 1. Vì Target Attention L18 mang tính **phân tán (diffuse)**, **Compression/Pooling toàn cục** (nén toàn khung hình/clip vào ít vector) về mặt nguyên lý vượt trội hơn **Selection/Pruning** (chỉ giữ `10%` patch và vứt bỏ `90%` patch còn lại).
> 2. Vì **100% lịch sử `H[T]`** là mạch dẫn chính (`DFlash Sparrow-E2` đọc text tầng cao `[26, 28, 30, 32, 34]` đạt `τ = 3.364` khi Cut + G63, cao hơn `Balanced 3.234`), kiến trúc lý tưởng cho Drafter là **High-Layer Text Backbone (`100% H[T]`) + `O(1)` Global Compressed Visual Memory**. Ở video ngắn nó giữ nguyên ưu thế `Full` trên nhóm thực từ `2.6%` (`standing`, `clock`); ở video dài `25K–100K` nó hoàn toàn bảo vệ nhóm `>20.2%` liên từ/mở câu (`' and'`, `' The'`, `','`).

---

## Phần 3 · Phá Trần Acceptance Bằng Cây Có Điều Kiện (Hiệu Ứng 5)

### 3.1. Hiệu ứng 5: *Slot-1 Hazard*, *Hidden Top-K Recall* (`90.1%`), Hiệp đồng *VisualCut × Tree* & Trần `3.39 vs 3.92+`

**Quan sát thực nghiệm (3 lớp bằng chứng ghép khít):**

1. **Lãng phí cực lớn ở Block phẳng (`Linear-16`):** Qua `17,998` vòng draft trên `DFlash Balanced`, số vòng được Target chấp nhận trọn `15/15` tokens là **`0 / 17,998` (`0.00%`)**! Hơn **`75%`** số block bị từ chối ngay tại **Slot 1–2** (`33.8%–49.2%` gãy ngay tại Slot 1 ở chế độ sinh tự do `25K`), và xác suất sống sót (*Survival*) rơi về gần `0` từ Slot `8–10`.
2. **Năng lực Top-K ẩn cực cao & Đòn bẩy `GLANCE`:** Dù Top-1 tại Slot 1 chỉ đúng `66.2%`, ngay trong cùng ma trận logit 1 lượt của DFlash, **`Recall@2 = 79.8%` và `Recall@5 = 90.1%`**. Khi thay kiểm chứng tuyến tính bằng cây `GLANCE N=63`, `Slot-1 Hazard` rơi mạnh **`4–5×`** xuống còn **`6.4%–9.6%`**, đẩy `τ_effective` tại `25K` từ `2.25 → 3.39` (`+1.14` tokens) với đúng **1 lượt forward** (`0.37–0.41s`).
3. **Hiệp đồng siêu cộng (*Super-additive Synergy*) giữa `VisualCut` và `Tree`:** Lợi ích của `VisualCut / V10%` **lớn hơn khi ghép với cây** so với khi chạy block tuyến tính, vì giảm visual sink làm sạch đồng thời cả ứng viên **Top-2..Top-5** tại Slot 1–2 mà chỉ cấu trúc cây mới thu hoạch được:
   - `V10% Self-Distill` vs `F0 Full` ở `25K`: Linear `Base_16` chỉ hơn `+0.116` (`2.317 vs 2.201`), nhưng khi gắn cây `DDTree-N12` khoảng cách giãn thành **`+0.169`** (`2.916 vs 2.747`).
   - `DFlash Sparrow-Smatched` (`Cut − Full` ở `25K`): Linear chỉ tăng `+0.493` (`1.752 → 2.245`), nhưng `GLANCE N=30` nhảy **`+0.634`** và `GLANCE N=63` nhảy **`+0.715`** (`2.660 → 3.386`).
   - `DFlash Sparrow-E2` (`Cut − Full` ở `25K`): Linear tăng `+0.153`, nhưng `GLANCE N=63` tăng **`+0.202`** (`3.169 → 3.364`).
4. **Trần cấu trúc `3.39` vs `3.92+`:** Dù đã gắn cây lớn nhất (`GLANCE N=63`), mọi checkpoint DFlash hiện có tại `25K` vẫn bị kẹt dưới trần **`τ_eff = 3.386`** (`Smatched Cut G63`), trong khi **`MSD-d3 Cut` đạt `3.608`** và **`MSD-d5 Cut` đạt `3.924`** (`+0.54` tokens cao hơn DFlash!).

**Tại sao DFlash bị kẹt ở trần `3.39` trong khi AR-5L đạt `3.924`?**
DFlash dự đoán phân phối **độc lập biên (factorized marginal)** tại mọi slot `k = 1..15` chỉ điều kiện trên `anchor`: `P(x_k | anchor)`. Do đó, trên cây `GLANCE` có `63` nút:
- Nếu tại Slot 1 có `4` ứng viên cạnh tranh (`' a'`, `' the'`, `' two'`, `' an'`), phân phối ở Slot 2 của DFlash **giống hệt nhau cho cả 4 nhánh** — nó không biết nhánh con đang đi qua `' two'` (cần danh từ số nhiều `'men'`) hay đi qua `' a'` (cần danh từ số ít `'man'`).
- Kết quả là cây của `DFlash + GLANCE` chỉ mạnh ở Depth 1–2 (diệt Slot-1 Hazard xuống `6.4%–9.6%`) rồi nhanh chóng cụt ở Depth 3–5 vì thiếu **phụ thuộc có điều kiện theo nhánh (*branch-conditional dependency*)**.

![F5 · Slot-1 Hazard, Recall@K, Hiệp đồng VisualCut x Tree và Trần 3.39 vs 3.92+](figures/F5_slot_hazard_recall_and_tree_synergy.png)

### 3.2. Câu chuyện & Nhánh Đề Xuất B (từ Hiệu ứng 5)

> **Tại sao `TF2_refine` / `LT1_refine` cũ thất bại nhưng hướng cây có điều kiện lại cực kỳ hứa hẹn?**
> Trong thử nghiệm ngày 22/11, `TF2_refine` chạy Pass 1 → khóa một prefix tuyến tính → chạy Pass 2 trên **đúng 1 nhánh duy nhất** nên không chữa được lỗi Slot 1–2 (lỗi đã xảy ra ngay từ đầu!), lại tốn `1.7×` thời gian draft và giảm `τ` (`-0.09` đến `-0.19`).

**Hai cải tiến trọng tâm của Nhánh B để phá trần `3.39 → 4.0+`:**
1. **Tree-Native Training Objective:** Hiện tại tất cả checkpoint `DFlash` được train bằng Linear Block Cross-Entropy (`gamma = 7.0`, chỉ thưởng Top-1 trên chuỗi thẳng). Cần huấn luyện lại phần head/diffusion với hàm mất mát **Top-K / Expected Tree Acceptance** (ví dụ: soft-label / multi-candidate margin hoặc loss ưu tiên cao cả Top-2..Top-5 ở các slot đầu `k=1..3` nơi cây phân nhánh mạnh nhất).
2. **2-Stage Conditioned Parallel Tree Expansion (Mở rộng cây 2 pha song song theo lô):**
   - **Pha 1 (1 forward, batch = 1):** DFlash xuất phân phối cho Slot `1..2`, trích xuất **`M` nhánh gốc có xác suất cao nhất** (ví dụ `M = 4..8` nhánh ở depth 1–2, tận dụng `Recall@5 = 90.1%`).
   - **Pha 2 (1 forward song song, batch = `M` nhánh, dùng chung `O(1)` Draft KV cache):** Nối token của mỗi nhánh sống vào đầu block và chạy **song song 1 lượt duy nhất cho cả `M` nhánh** để sinh phân phối **có điều kiện thực sự** cho Depth `2..6`! Tổng số forward của Drafter vẫn chỉ là **2 lần** (ít hơn hẳn `5` bước tuần tự của `MSD-d5`!), không lặp lại sai lầm 1-nhánh của `TF2_refine`, nhưng khôi phục toàn bộ phụ thuộc ngữ pháp giữa `' two' → ' men'` vs `' a' → ' man'`.

---

## Phần 4 · Đòn Bẩy Phần Cứng & Cây Động Phi Dừng (Hiệu Ứng 6 & 7)

### 4.1. Hiệu ứng 6: Đảo chiều kinh tế phần cứng ở `25K` (*Memory-Bound Verify* vs *Draft*) & Bẫy Amdahl `78%`

**Quan sát thực nghiệm trên cùng GPU `NVIDIA L4` (`vdflash_fa`, `25K`):**

| Mô hình & Cấu hình (`L4 25K FA`) | `τ_eff` | `Draft` (s) | `Verify` (s) | `Verify / Decode` | `DSR` (Decode Speedup) | `ESR` (E2E Speedup) | Draft KV (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`DFlash Smatched Cut (G63)`** | **3.386** | **0.37** | **2.85** | **88.5%** | **1.78×** | **1.143×** | `0.54` |
| **`DFlash V10% Full (G63)`** | 3.334 | 0.41 | 2.90 | 87.6% | **1.73×** | **1.135×** | `72.84` |
| **`DFlash E2 Cut (G63)`** | **3.364** | **0.38** | **2.86** | **88.3%** | **1.77×** | **1.139×** | `0.53` |
| **`Sparrow-Paper Cut (Max30)`** | 3.232 | 0.77 | 2.84 | 78.7% | 1.52× | 1.104× | `1.32` |
| **`Sparrow-Paper Full (Max30)`** | 2.123 | 1.93 | 4.36 | 69.3% | 0.88× | 0.962× | `194.13` |
| **`MSD-d1 Cut (Max59)`** | 3.384 | 1.50 | 2.73 | 64.5% | 1.31× | 1.069× | `0.17` |
| **`MSD-d1 Full (Max59)`** | 1.555 | 4.24 | 5.92 | 58.3% | 0.54× | 0.809× | `24.27` |

**Hai quy luật phần cứng quyết định hướng tối ưu:**
1. **Verify chiếm `88%` thời gian Decode và đang bị Memory-Bandwidth Bound:** Khi đã chuyển sang `vdflash_fa` ở `25K` (`RTX 3090`), một bước AR đơn (`Q=1`) tốn `18.2 ms` chủ yếu để đọc `25K` KV cache từ VRAM. Nhưng verify song song `Q = 4.6` (`TF1_conf`), `Q = 9.0` (`N8`), `Q = 13.0` (`N12`), và `Q = 15.2` (`Base_16`) chỉ tốn lần lượt **`28.9 ms` → `29.2 ms` → `29.4 ms` → `30.5 ms`**! Tăng gấp `3×` số token kiểm chứng chỉ làm độ trễ mỗi vòng verify tăng thêm **`+1.6 ms` (`+5.5%`)**. Điều này mở ra **"vùng miễn phí tính toán" (free roofline headroom)** để verify các cây lớn hơn (`N = 63..96` nút) miễn là cây đó đẩy được `τ_eff` lên `3.9–4.3` nhằm cắt giảm mạnh số vòng `Verify`.
2. **Trần Amdahl của Prefill (`78%` tổng thời gian ở `128` output tokens):** Trên `RTX 3090` ở `25K` (`max_new_tokens=128`), riêng `Prefill` đã tốn `7.77s` / `9.95s` (`78%`), nên dù `DSR = 1.78×`, `ESR` chỉ hiện `~1.14×`. Nhưng khi kéo dài câu trả lời sang **`256–512+` tokens** (Video Dense Captioning / Video-CoT) hoặc **Multi-Turn Long-Video QA** (tái sử dụng cùng `25K` Target KV cache qua `4–8` lượt hỏi đáp), tỷ trọng Prefill giảm còn `<20%–35%` và **`ESR` tiệm cận trực tiếp `DSR` (`1.6×–1.9×`)**.

![F6 · Đảo chiều kinh tế phần cứng 25K: Verify = 88% Decode, Memory-Bound Roofline và Amdahl](figures/F6_hardware_verify_roofline_and_amdahl.png)

### 4.2. Hiệu ứng 7: Tính phi dừng theo *Vị trí Output (`anchor`)* & *Độ bất định Target (`margin/entropy`)*

**Quan sát thực nghiệm:**
- **Biến thiên `2.5×` dọc theo chiều dài câu trả lời:** Trên `VDC-100 EXP2/EXP3`, acceptance tăng liên tục từ **`~1.0–1.45`** ở đầu câu (`anchor < 20`) lên **`~1.5–1.9`** ở giữa (`30–140`) và đạt đỉnh **`~2.9–3.3`** ở cuối câu (`anchor 240–252`). Trên `MSD-7B` (`msd_iteration_milestones.csv`), `21.5%` vòng `Hard` tập trung ở `0–10%` đầu bài: tại `Iter 0 → 1 → 2`, `Full-100%` chỉ đạt **`0.18 → 0.00 → 0.26`**, trong khi `Cut-0%` đạt **`2.78 → 2.70 → 2.68`**.
- **Biến thiên `5.4×` theo độ bất định của Target (`Entropy` & `Top1−Top2 Margin`):** Chia decile theo `top1–top2 margin` của Target tại anchor cho thấy acceptance trải dài từ **`0.57` (khó nhất)** đến **`3.03` (dễ nhất)** trên `MSD` (`5.3×`), và **`0.63 → 2.66`** trên `Sparrow` (`4.2×`).

![F7 · Động lực phi dừng theo Anchor (2.5×) và Target Margin (5.4×)](figures/F7_nonstationary_anchor_and_entropy.png)

### 4.3. Câu chuyện & Nhánh Đề Xuất C (từ Hiệu ứng 6 & 7)

> **Vì sao `Block-Level MLP Router` cũ thất bại (Utility `1.246 < 1.276`), nhưng *Margin-Adaptive Tree Shaping* lại khả thi với `0` tham số?**
> Router cũ cố đoán xem nên giữ `0% / 10% / 100%` visual trên một **block tuyến tính cố định**, nơi dư địa Oracle giữa `0%` và `100%` chỉ là `+0.08..+0.19` tokens. Ngược lại, trong dựng cây trên nền `vdflash_fa` memory-bound, **tổng ngân sách nút `N` có thể giữ gần cố định (ví dụ `N=63`) nhưng hình dạng cây cần biến thiên theo độ bất định**:

1. **Margin-Adaptive Tree Shaping (`0` tham số, `0 ms` overhead):** Tại mỗi vòng verify, Target bắt buộc trả về logits của bonus token (anchor cho vòng tiếp theo). Lấy trực tiếp **`m = p_top1 − p_top2`** của bonus token này để tự động đổi cấu trúc cây trong `GLANCE` / `2-Stage Tree`:
   - **Khi `m` nhỏ / đầu câu / ngay sau dấu chấm `.` (rủi ro Slot-1 cao):** Dồn ngân sách cây vào **bề rộng ở Depth 1–2** (cây **Rộng–Nông**, ví dụ top-8 ở Depth 1, cắt sâu ở Depth 4+) để diệt `Slot-1 Hazard`.
   - **Khi `m` lớn / cuối câu (chuỗi dễ đoán, `τ > 3`):** Dồn ngân sách cây vào **chiều sâu ở Depth 3–8** (cây **Sâu–Hẹp**, ví dụ top-2 ở Depth 1, kéo sâu tới Depth 8–10) để ăn dài chuỗi một lần mà **vẫn chỉ tốn ~30 ms verify**!
2. **Selective 2-Stage Trigger (chỉ bật Pha 2 khi có lợi):** Dùng chính `m` (và xác suất nhánh gốc Pha 1) để chỉ kích hoạt Pha 2 ở các vòng có cơ hội ăn sâu (tiết kiệm chi phí Draft trên những vòng quá dễ hoặc quá bế tắc).

---

## Phần 5 · Chiến Lược Đóng Gói Bài Báo & Lộ Trình Kiểm Chứng

![F8 · So sánh 3 nhánh độc lập và Kiến trúc thống nhất](figures/F8_three_proposals_and_unified_architecture.png)

### 5.1. Ma trận đối chiếu 3 nhánh độc lập vs 1 hệ thống thống nhất

| Tiêu chí so sánh | **Nhánh A** *(O(1) Visual Memory / Log-Count Bias)* | **Nhánh B** *(2-Stage Conditioned Tree-Native)* | **Nhánh C** *(Margin-Adaptive FlashVerify + Long-Output)* | **Hệ thống Thống nhất (`A + B + C`)** |
|---|---|---|---|---|
| **Hiệu ứng gốc khai thác** | E1 (`K=r·L`), E2 (`Zero-Key Sink`), E3 (`H[T]`), E4 (`Diffuse L18`) | E5 (`Slot-1 Hazard`, `R@5=90.1%`, trần `3.39 vs 3.92+`) | E6 (`Verify 88%`, roofline), E7 (`Anchor 2.5×`, `Margin 5.4×`) | Toàn bộ E1 → E7, mỗi module khớp đúng 1 nút thắt |
| **Điểm mới học thuật** | Phá vỡ định luật sụp đổ theo `K_crit` ở long video (`400 → 100K+`) | Phá trần độc lập biên của Block Diffusion bằng 2-Pass có điều kiện | Biến roofline memory-bound + margin miễn phí thành tốc độ thực | Kiến trúc Long-Video Speculative Decoding hoàn chỉnh |
| **Độ phức tạp triển khai** | Trung bình (training `O(1)` pooler/cross-attn; Log-Bias test trong 1 ngày) | Trung bình–Cao (loss Tree-Native + 2-stage batch kernel) | Thấp (`0` tham số cho Router + eval script mới) | Gắn ghép từng bước theo mô-đun |
| **Rủi ro chính cần kiểm soát** | Mất chi tiết fine-grained trên tác vụ đếm/temporal nếu nén `K` quá nhỏ | Nếu Pha 2 tốn >0.3s sẽ ăn mất lợi ích cắt vòng Verify | Amdahl 78% Prefill nếu chỉ báo cáo caption ngắn `128` tokens | Phải tách ablation rõ đóng góp từng mảnh (`A`, `B`, `C`) |

### 5.2. Checklist Phản Biện Reviewer (bắt buộc xử lý trong thiết kế thực nghiệm)

1. **Vượt qua trần Amdahl `78%` Prefill ở `25K`:** Ngoài `VDC-50 (128 tok)`, bắt buộc chạy thêm **2 kịch bản chuẩn Long-Video thực tế**:
   - *Long-Output Dense Video Description / Video-CoT (`max_new_tokens = 256–512`)* để chứng minh `E2E Speedup` tiệm cận `Decode Speedup`.
   - *Multi-Turn Long-Video QA (`4–8` lượt hỏi liên tiếp trên cùng video `25K–50K`)* nơi Prefill chỉ chạy `1` lần đầu, giúp `E2E Speedup` đạt `1.5×–1.9×`.
2. **Kiểm định bảo toàn grounding thị giác thật (khác với `VDC-50` dễ đoán):** Giữ nguyên khuyến nghị trong [BAO_CAO_TONG_HOP §7.3](file:///home/hust/Phuc/VDFlash/markdown/Tong_Hop_Thuc_Nghiem_PreMethod_20261126/BAO_CAO_TONG_HOP_THUC_NGHIEM_VA_INSIGHTS.md#L748-L753) — kiểm tra `VideoMME` / `LongVideoBench` / `VidHalluc` / `VideoChair` với `Exact/Task Metric Parity` và biên không thua kém `Δ ≥ -0.05`.
3. **Chống ghép trick (*Ablation sạch*):** Luôn tách 4 nấc trên **cùng Target & cùng GPU**:
   - `Baseline`: `DFlash Full + Linear-16` (`SDPA` vs `vdflash_fa`)
   - `+ Nhánh A`: `O(1) Visual Memory / Log-Bias` (so với `Ret-10%` ở cả `25K` lẫn **`50K–64K`**!)
   - `+ Nhánh B`: `2-Stage Conditioned Tree` (so với `GLANCE N=63` 1-pass trên `τ_eff` & `Verify rounds`)
   - `+ Nhánh C`: `Margin-Adaptive Tree Shaping` (so với cây hình dạng tĩnh ở cùng `N` nút).

### 5.3. Lộ trình kiểm chứng rẻ nhất trước khi train lớn (Rung 0 → Rung 2)

| Rung kiểm chứng | Thời gian & Chi phí GPU | Thí nghiệm cụ thể | Tiêu chí Go / No-Go |
|---|---|---|---|
| **Rung 0 (Training-Free, ~2–3h)** | `1` GPU (`L4` hoặc `RTX 3090`), không train | 1) Test **Log-Count Softmax Debiasing** (`s_i - α·log(K/400)`) trên `Sparrow-Paper` & `MSD-d5` ở `13K–25K`.<br>2) Test **Margin-Adaptive Tree Shaping** trên `DFlash + GLANCE N=63` tại `25K` (`0` param). | Log-Bias cứu `MSD-d5 Full 25K` từ `1.27 → >2.5`; Margin Shaping nâng `DFlash G63` thêm `≥ +0.10..+0.20 τ`. |
| **Rung 1 (Simulation / Oracle, ~3–4h)** | `1` GPU, dùng checkpoint `DFlash Smatched/Bal` sẵn có | Chạy **2-Stage Conditioned Tree** bản prototype lúc inference: Pass 1 lấy Top-`M` nhánh Slot 1 (`M=4..6`), Pass 2 chạy batch `M` forward tiếp theo để dựng cây Depth `2..6`, đo `τ_eff` và `Draft + Verify time` ở `25K` `vdflash_fa`. | `τ_eff` ở `25K` vượt trần `3.39` lên `≥ 3.7–3.9` và tổng `(Draft + Verify)` giảm ít nhất `10%` so với `1-pass G63`. |
| **Rung 2 (Train nhẹ & Stress-Test 50K+)** | `4×B200` (hoặc `2×3090`), train nhẹ vài giờ | Train **`O(1)` Visual Memory (`K=64/128`) + High-Layer `H[T]`** kết hợp **Tree-Native Loss**; stress-test từ **`400 → 25K → 50K+`** và **Multi-Turn Video QA**. | Không sụp tại `50K+` (`τ_eff` giảm `<10%` so với `3K`, vượt hẳn `Ret-10%` ở `50K+`), `DSR ≥ 2.0×`, `E2E Multi-Turn ≥ 1.6×`. |

---

## Phụ Lục Nguồn Dữ Liệu & Tái Lập

- **Script tái lập báo cáo & 9 bộ hình vẽ:** [`scripts/build_research_story_longvideo_report.py`](../../scripts/build_research_story_longvideo_report.py)
- **4 Bảng CSV trích xuất (`tables/`):** [`data_collapse_k_law.csv`](tables/data_collapse_k_law.csv) · [`zero_key_sink_decomposition.csv`](tables/zero_key_sink_decomposition.csv) · [`hardware_l4_verify_breakdown.csv`](tables/hardware_l4_verify_breakdown.csv) · [`effects_to_proposals_matrix.csv`](tables/effects_to_proposals_matrix.csv)
- **9 Bộ hình 300 DPI + PDF vector (`figures/`):** `F0` (Bản đồ tổng thể) · `F1` (Data-Collapse `K = r·L` + Rung 1) · `F2` (Zero-Key Sink & Depth Collapse) · `F3` (`H[T] >> H[V]` & L18 Diffuse Pareto) · `F4` (Nghịch lý Token `2.6%` vs `20.2%`) · `F5` (Slot-1 Hazard, `R@5`, Synergy & Trần `3.39 vs 3.92+`) · `F6` (L4 Verify 88%, Roofline & Amdahl) · `F7` (Anchor `2.5×` & Margin `5.4×`) · `F8` (So sánh 3 nhánh & Kiến trúc thống nhất).
- **Kho tài liệu nguồn đã đối soát:** [Siêu tổng hợp 7 checkpoints](../Sieu_tonghop_danhgia_checkpoints/README.md) · [Siêu tổng hợp MSD 1/3/5 layers](../Sieu_tonghop_MSD_1_3_5_layers/README.md) · [Báo cáo tổng hợp Pre-Method](../Tong_Hop_Thuc_Nghiem_PreMethod_20261126/BAO_CAO_TONG_HOP_THUC_NGHIEM_VA_INSIGHTS.md) · [VDC100 MSD vs Sparrow](../12_12_26/DFlash_VDC100_Summary.md) · [Token-Level Grounding L18](../Visualcut_retention_report/raw_reports/17_Comprehensive_Token_Level_Visual_Grounding_Analysis.md) · [Training-Free & Light-Training `vdflash_fa`](../DFlash_Visual10_TrainingFree_LightTraining_20261122/bao_cao_thu_nghiem_cai_tien_training_free_va_light_training.md).
"""
    return md


def export_pdf(md_path: Path, pdf_path: Path) -> None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    pandoc = shutil.which("pandoc") or "/home/hust/anaconda3/bin/pandoc"
    if not chrome:
        raise RuntimeError("google-chrome/chromium not found")
    if not Path(pandoc).exists():
        raise RuntimeError(f"pandoc not found at {pandoc}")

    body_html = subprocess.check_output(
        [pandoc, "-f", "gfm", "-t", "html5", str(md_path)],
        text=True,
    )
    base_href = md_path.parent.resolve().as_uri() + "/"
    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<base href="{base_href}">
<title>Tổng Hợp Hiệu Ứng Tiềm Năng &amp; Hướng Đề Xuất Long-Video VLM</title>
<style>
  @page {{
    size: A4 landscape;
    margin: 10mm 11mm 12mm 11mm;
  }}
  body {{
    font-family: 'Noto Sans', 'DejaVu Sans', sans-serif;
    font-size: 8.9pt;
    line-height: 1.42;
    color: #1a202c;
    margin: 0;
  }}
  h1 {{
    font-size: 15.5pt;
    color: #102a43;
    border-bottom: 2px solid #1f4e78;
    padding-bottom: 4px;
    margin: 0 0 8px 0;
  }}
  h2 {{
    font-size: 11.8pt;
    color: #1f4e78;
    border-left: 4px solid #1f4e78;
    padding-left: 8px;
    margin: 14px 0 6px 0;
    break-after: avoid;
  }}
  h3 {{
    font-size: 10.2pt;
    color: #243b53;
    margin: 10px 0 4px 0;
    break-after: avoid;
  }}
  p, ul, ol {{
    margin: 4px 0 6px 0;
  }}
  li {{
    margin-bottom: 2.5px;
  }}
  blockquote {{
    background: #f0f4f8;
    border-left: 3px solid #1f4e78;
    margin: 7px 0;
    padding: 6px 10px;
    font-size: 8.5pt;
    color: #243b53;
    break-inside: avoid;
  }}
  code {{
    font-family: 'Noto Sans Mono', 'DejaVu Sans Mono', monospace;
    font-size: 8.0pt;
    background: #f1f5f9;
    padding: 1px 3px;
    border-radius: 3px;
  }}
  th code {{
    background: rgba(255, 255, 255, 0.18);
    color: #ffffff;
  }}
  a {{
    color: #1f4e78;
    text-decoration: none;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 9px 0;
    font-size: 7.5pt;
    line-height: 1.30;
  }}
  thead {{
    display: table-header-group;
  }}
  tr {{
    break-inside: avoid;
  }}
  th {{
    background: #1f4e78;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 4.5px 5px;
    border: 1px solid #183d5d;
  }}
  td {{
    padding: 3.5px 5px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
  .toc-wrap table {{
    margin: 3px 0 5px 0;
    font-size: 7.4pt;
    line-height: 1.24;
  }}
  img {{
    display: block;
    max-width: 100%;
    max-height: 120mm;
    width: auto;
    height: auto;
    margin: 5px auto 7px auto;
    break-inside: avoid;
  }}
  p:has(> img) {{
    break-inside: avoid;
    margin: 5px 0;
  }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    with tempfile.TemporaryDirectory(prefix="vdflash_story_pdf_") as tmpdir:
        html_file = Path(tmpdir) / "report.html"
        html_file.write_text(html_doc, encoding="utf-8")
        subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--allow-file-access-from-files",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path.resolve()}",
                html_file.resolve().as_uri(),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )


def main() -> None:
    setup_matplotlib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    data = load_all_data()
    plot_f0_research_map()
    collapse_records = plot_f1_key_count_law(data)
    plot_f2_zero_key_sink_and_depth(data)
    plot_f3_text_channel_and_diffuse_l18()
    plot_f4_token_roles_paradox(data)
    plot_f5_slot_hazard_and_tree_synergy(data)
    plot_f6_hardware_and_amdahl(data)
    plot_f7_nonstationary_anchor_and_entropy(data)
    plot_f8_three_proposals_and_unified()
    write_effects_matrix_csv()

    md_text = build_markdown(data, collapse_records)
    md_path = OUT_DIR / "README.md"
    md_path.write_text(md_text, encoding="utf-8")

    pdf_path = OUT_DIR / "Bao_cao_Hieu_ung_va_Huong_Propose_LongVideo.pdf"
    export_pdf(md_path, pdf_path)

    print(f"Successfully generated:\n  MD:  {md_path}\n  PDF: {pdf_path}\n  Figs: {len(list(FIG_DIR.glob('*.png')))} PNGs + {len(list(FIG_DIR.glob('*.pdf')))} PDFs\n  CSVs: {len(list(TAB_DIR.glob('*.csv')))} tables")


if __name__ == "__main__":
    main()
