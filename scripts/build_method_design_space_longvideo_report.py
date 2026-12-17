#!/usr/bin/env python3
"""Build Part 2 companion report: From the 3 Argumentation Axes to Model & Method Design Space
for Long-Video VLM Speculative Decoding.

Continues directly from:
  markdown/Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217/README.md
"""

from __future__ import annotations

import csv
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
OUT_DIR = WORKSPACE_ROOT / "markdown" / "Phantich_17_12_26" / "Thiet_ke_Method_va_Khong_gian_De_xuat_LongVideo_20261217"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

SEVEN_DIR = WORKSPACE_ROOT / "markdown" / "Sieu_tonghop_danhgia_checkpoints" / "tables"
MSD3_DIR = WORKSPACE_ROOT / "markdown" / "Sieu_tonghop_MSD_1_3_5_layers" / "tables"

PALETTE = {
    "navy": "#102a43",
    "blue": "#1f4e78",
    "sky": "#2563eb",
    "teal": "#0d9488",
    "green": "#15803d",
    "amber": "#d97706",
    "orange": "#ea580c",
    "crimson": "#b91c1c",
    "purple": "#7c3aed",
    "slate": "#475569",
    "muted": "#94a3b8",
}


def setup_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.9,
        "figure.titlesize": 12.2,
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


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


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
    fontsize: float = 8.0,
    pad: float = 0.004,
    body_align: str = "left",
    title_y_frac: float = 0.80,
    body_y_frac: float = 0.38,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.014",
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
    bx = x + w / 2 if body_align == "center" else x + 0.012
    ax.text(
        bx,
        y + h * body_y_frac,
        body,
        ha=body_align,
        va="center",
        fontsize=fontsize - 0.5,
        color="#1e293b",
        linespacing=1.28,
    )


def _arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#334155") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.48", color=color, lw=1.4),
    )


def load_real_anchors() -> dict[str, Any]:
    seven_attn = read_csv_rows(SEVEN_DIR / "seven_ckpt_attention_summary.csv")
    seven_glance = read_csv_rows(SEVEN_DIR / "seven_ckpt_tree_matched_glance.csv")
    msd_sweep = read_csv_rows(MSD3_DIR / "msd_sweep_sdpa.csv")
    msd_attn = read_csv_rows(MSD3_DIR / "msd_attention_summary.csv")
    return {
        "seven_attn": seven_attn,
        "seven_glance": seven_glance,
        "msd_sweep": msd_sweep,
        "msd_attn": msd_attn,
    }


def plot_m0_blueprint() -> None:
    fig, ax = plt.subplots(figsize=(15.2, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.965,
        "Khung Thiết Kế Model/Method: Ánh Xạ Từ 3 Trục Lập Luận Sang 4 Tầng Kiến Trúc & Anti-Patterns",
        ha="center",
        va="center",
        fontsize=12.4,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax.text(
        0.5,
        0.930,
        "Nối tiếp trực tiếp Báo cáo Phần 1 (Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217) — Định hình không gian thiết kế trước khi chốt 1 kiến trúc duy nhất",
        ha="center",
        va="center",
        fontsize=8.6,
        color=PALETTE["slate"],
    )

    # Column headers
    for x, lbl in [
        (0.145, "3 TRỤC LẬP LUẬN (TỪ PHẦN 1)"),
        (0.495, "4 TẦNG THIẾT KẾ MODEL / METHOD"),
        (0.845, "RÀNG BUỘC & ANTI-PATTERNS BỊ LOẠI"),
    ]:
        ax.text(x, 0.888, lbl, ha="center", va="center", fontsize=9.1, fontweight="bold", color=PALETTE["blue"])

    # Left: 3 Axes
    axes_cards = [
        (
            0.015, 0.62, 0.26, 0.23,
            "TRỤC 1 · Cơ chế Sụp đổ (E1, E2)",
            "• Data-Collapse theo K = r · L\n  (13K Full == 25K Ret50)\n• Zero-Key Sink: key=0 hút 73–87%\n• Depth Paradox: 1L→5L sụp sâu hơn\n  ở Full (1.55→1.27), bật ở Cut (3.92)",
            "#eff6ff", "#1d4ed8",
        ),
        (
            0.015, 0.34, 0.26, 0.24,
            "TRỤC 2 · Kênh Thông tin (E3, E4)",
            "• H[T] >> H[V]: Target mù (-32.4%)\n  dù giữ 100% H_G[V] (I = -0.033)\n• L18 Content Words: Cut +17.7%\n  & Pre-nominal Visual Anchoring\n• L18 phân tán (Top-10% = 18.7%)",
            "#f0fdfa", "#0d9488",
        ),
        (
            0.015, 0.04, 0.26, 0.26,
            "TRỤC 3 · Kinh tế Giải mã (E5–E7)",
            "• Verify = 88% decode (L4 25K)\n• Roofline: Q=5→15 chỉ +1.6 ms\n• Slot-1 R@5 = 90.1%, nhưng\n  factorized kẹt trần 3.39 vs 3.92+\n• Phi dừng: Anchor 2.5×, Margin 5.4×",
            "#fff7ed", "#c2410c",
        ),
    ]
    for x, y, w, h, t, b, fc, ec in axes_cards:
        _draw_box(ax, x, y, w, h, t, b, fc, ec, fontsize=7.6, title_y_frac=0.84, body_y_frac=0.40)

    # Middle: 4 Design Layers
    layers = [
        (
            0.33, 0.67, 0.33, 0.18,
            "TẦNG 1 · Visual Attention & Quy mô KV",
            "• Tùy chọn 1A: O(1) Latent Bottleneck (K ≤ 64–128)\n• Tùy chọn 1B: Decoupled Cross-Attn (tách Z_vis/Z_text)\n• Tùy chọn 1C: Log-Count Softmax Bias (-α·log(K/K_0))",
            "#dbeafe", "#1d4ed8",
        ),
        (
            0.33, 0.46, 0.33, 0.18,
            "TẦNG 2 · Feature Conditioning & Nén",
            "• Tùy chọn 2A: Asymmetric Taps (100% H[T] [26..34] + L13–21)\n• Tùy chọn 2B: Global Pooling / Merging (thay Top-K pruning)\n• Tùy chọn 2C: Text-State Visual Distillation trên H[T]",
            "#ccfbf1", "#0f766e",
        ),
        (
            0.33, 0.25, 0.33, 0.18,
            "TẦNG 3 · Drafting Paradigm & Hàm Loss",
            "• Tùy chọn 3A: 2-Stage Conditioned Tree (2 fwd, batch M)\n• Tùy chọn 3B: Tree-Native Objective (Top-K / Exp. Depth)\n• Tùy chọn 3C: Lightweight Branch-Conditioning Head",
            "#ffedd5", "#c2410c",
        ),
        (
            0.33, 0.04, 0.33, 0.18,
            "TẦNG 4 · Runtime Tree & Verification",
            "• Tùy chọn 4A: Margin-Adaptive Tree Shaping (0 param)\n• Tùy chọn 4B: Split-KV FlashVerify (vdflash_fa, Q lớn)\n• Tùy chọn 4C: Long-Output (256–512) & Multi-Turn QA",
            "#f3e8ff", "#6d28d9",
        ),
    ]
    for x, y, w, h, t, b, fc, ec in layers:
        _draw_box(ax, x, y, w, h, t, b, fc, ec, fontsize=7.5, title_y_frac=0.81, body_y_frac=0.37)

    # Right: Anti-patterns + Code Hooks
    _draw_box(
        ax, 0.715, 0.45, 0.27, 0.40,
        "ANTI-PATTERNS ĐÃ BỊ BÁC BỎ",
        "✗ Tỉa theo tỷ lệ % (Ret-10%, SpecVLM):\n  L=100K → 10K keys vẫn vượt K_crit!\n\n✗ Chỉ chỉnh feature (IVSB) chung Softmax:\n  Chỉ dời K_crit 1K→3K, sụp ở 13K–25K.\n\n✗ Pruning động Top-K (M0–M5, SnapKV):\n  L18 phân tán → tốn 8–25ms, OOM 13K.\n\n✗ Cắt lịch sử Text H[T] (RECENT8..128):\n  Luôn làm giảm τ ở mọi budget.\n\n✗ Verify chuỗi phẳng / 2-pass 1 nhánh:\n  0/17,998 trọn 15/15; TF2_refine tụt τ.",
        "#fef2f2", "#b91c1c", title_color="#991b1b", fontsize=7.4, title_y_frac=0.91, body_y_frac=0.45,
    )
    _draw_box(
        ax, 0.715, 0.04, 0.27, 0.37,
        "ĐIỂM TÍCH HỢP TRONG CODEBASE",
        "• dflash.py :: extract_context_feature\n  → Tầng 2 (Asymmetric Taps + Pooling)\n\n• dflash.py :: Qwen3DFlashAttention\n  → Tầng 1 (Log-Bias / Decoupled Cross)\n\n• dflash.py :: DFlashDraftModel\n  → Tầng 1 & 3 (O(1) Pooler / 2-Stage)\n\n• glance/tree.py :: build_budget_tree\n  → Tầng 4 (Margin-Adaptive branch_k)\n\n• fa_backend.py :: vdflash_fa_forward\n  → Tầng 4 (Split-KV FlashVerify)",
        "#f8fafc", "#475569", fontsize=7.3, title_y_frac=0.90, body_y_frac=0.44,
    )

    # Arrows Left -> Mid
    _arrow(ax, 0.28, 0.75, 0.325, 0.76, PALETTE["sky"])
    _arrow(ax, 0.28, 0.46, 0.325, 0.55, PALETTE["teal"])
    _arrow(ax, 0.28, 0.20, 0.325, 0.34, PALETTE["orange"])
    _arrow(ax, 0.28, 0.12, 0.325, 0.13, PALETTE["purple"])

    # Arrows Mid -> Right (code hooks)
    for my in [0.76, 0.55, 0.34, 0.13]:
        _arrow(ax, 0.665, my, 0.71, 0.24 if my < 0.4 else 0.62, PALETTE["muted"])

    save_fig(fig, "M0_3axes_to_4layers_design_blueprint")


def plot_m1_axis1_debiasing_and_kv(data: dict[str, Any]) -> None:
    seven_attn = data["seven_attn"]
    msd_attn = data["msd_attn"]

    # Extract real Visual Mass at 400, 3K, 13K, 25K Full
    budgets_real = np.array([399, 3082, 13362, 24679], dtype=float)
    vm_msd5 = [100 * float(r["visual_mass"]) for r in sorted(
        [x for x in msd_attn if x["checkpoint"] == "MSD-Qwen2.5VL-3B-d5" and x["condition"] == "Full"],
        key=lambda z: int(z["budget"]),
    )]
    vm_sparrow = [100 * float(r["visual_mass"]) for r in sorted(
        [x for x in seven_attn if x["checkpoint"] == "Sparrow-Qwen2.5-VL-3B" and x["condition"] == "Full"],
        key=lambda z: int(z["budget"]),
    )]
    vm_dflash = [100 * float(r["visual_mass"]) for r in sorted(
        [x for x in seven_attn if x["checkpoint"] == "DFlash Balanced" and x["condition"] == "Full"],
        key=lambda z: int(z["budget"]),
    )]

    # Analytical KV cache scaling table (MiB) for Qwen2.5-VL-3B bf16 (2 bytes/elem, 2 tensors K+V, head_dim=128)
    # Per token KV bytes = 2 (K,V) * 2 (bf16) * num_layers * num_kv_heads * 128
    # + fixed ~128 text tokens
    def kv_mib(n_vis: float, n_layers: int, n_kv_heads: int, n_text: float = 180.0) -> float:
        return (n_vis + n_text) * 2 * 2 * n_layers * n_kv_heads * 128 / (1024.0 * 1024.0)

    ctx_grid = [400, 3000, 13000, 25000, 50000, 100000]
    kv_rows = []
    for L in ctx_grid:
        kv_rows.append({
            "video_tokens_L": L,
            "sparrow_full_16kv_mib": f"{kv_mib(L, 1, 16):.2f}",
            "msd_d5_full_2kv_mib": f"{kv_mib(L, 5, 2):.2f}",
            "dflash_3l_full_2kv_mib": f"{kv_mib(L, 3, 2):.2f}",
            "dflash_3l_ret10_mib": f"{kv_mib(0.10 * L, 3, 2):.2f}",
            "dflash_3l_ret10_kept_keys": int(round(0.10 * L)),
            "o1_bottleneck_k128_3l_mib": f"{kv_mib(128, 3, 2):.2f}",
            "o1_bottleneck_k64_3l_mib": f"{kv_mib(64, 3, 2):.2f}",
            "cut_0pct_3l_mib": f"{kv_mib(0, 3, 2):.2f}",
        })
    write_csv_rows(TAB_DIR / "kv_scaling_400_to_100k.csv", list(kv_rows[0].keys()), kv_rows)

    fig = plt.figure(figsize=(15.5, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.12, 1.05], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): Softmax Visual Mass Model + real data + Debiased / O(1)
    k_grid = np.logspace(2.2, 5.0, 200)  # 160 -> 100,000
    # Softmax partition model: m(K) = (K * w) / (1 + K * w)
    m_msd = 100.0 * (k_grid / (k_grid + 2600.0))
    m_sparrow_ivsb = 100.0 * (k_grid / (k_grid + 10000.0))
    m_debias = np.full_like(k_grid, 18.0)  # stabilized at K_0 = 400 equivalent
    m_o1 = np.full_like(k_grid, 11.5)      # K_const = 64-128

    ax_a.plot(k_grid, m_msd, color=PALETTE["crimson"], lw=1.6, alpha=0.55, linestyle="--", label="Mô hình Softmax chung (K·w / (Z_T + K·w))")
    ax_a.scatter(budgets_real, vm_msd5, color=PALETTE["crimson"], marker="D", s=46, zorder=5, label="Thực đo MSD-d5 Full (17% → 83%)")
    ax_a.scatter(budgets_real, vm_sparrow, color=PALETTE["purple"], marker="^", s=48, zorder=5, label="Thực đo Sparrow IVSB (0.5% → 72%)")
    ax_a.scatter(budgets_real, vm_dflash, color=PALETTE["amber"], marker="o", s=42, zorder=5, label="Thực đo DFlash Bal (15% → 45%)")
    ax_a.plot(k_grid, m_debias, color=PALETTE["sky"], lw=2.3, linestyle="-", label="Đề xuất 1C: Log-Count Bias (α·log(K/K₀))")
    ax_a.plot(k_grid, m_o1, color=PALETTE["teal"], lw=2.3, linestyle="-.", label="Đề xuất 1A: O(1) Bottleneck (K ≤ 128)")
    ax_a.axvspan(25000, 100000, color="#fee2e2", alpha=0.35)
    ax_a.text(52000, 92, "Vùng 50K–100K\n(Ret-10% vẫn tràn!)", ha="center", fontsize=7.3, fontweight="bold", color=PALETTE["crimson"])
    ax_a.set_xscale("log")
    ax_a.set_xlim(200, 110000)
    ax_a.set_ylim(-2, 105)
    ax_a.set_xlabel("Độ dài Video L (visual tokens, log scale)")
    ax_a.set_ylabel("Visual Attention Mass trong Drafter (%)")
    ax_a.set_title("(a) Bão hòa Softmax vs Khóa Bất Biến O(1)")
    ax_a.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="white")

    # Panel (b): Draft KV Cache scaling 400 -> 100K
    L_arr = np.array(ctx_grid, dtype=float)
    ax_b.plot(L_arr, [kv_mib(L, 1, 16) for L in L_arr], marker="^", lw=2.0, color=PALETTE["purple"], label="Sparrow Full (1L, 16KV MHA)")
    ax_b.plot(L_arr, [kv_mib(L, 5, 2) for L in L_arr], marker="D", lw=2.0, color=PALETTE["crimson"], label="MSD-d5 Full (5L, 2KV GQA)")
    ax_b.plot(L_arr, [kv_mib(L, 3, 2) for L in L_arr], marker="o", lw=2.0, color=PALETTE["amber"], label="DFlash Full (3L, 2KV GQA)")
    ax_b.plot(L_arr, [kv_mib(0.10 * L, 3, 2) for L in L_arr], marker="s", lw=2.0, linestyle="--", color=PALETTE["sky"], label="DFlash Ret-10% (vẫn tăng O(L)!)")
    ax_b.plot(L_arr, [kv_mib(128, 3, 2) for L in L_arr], marker="*", ms=8, lw=2.5, color=PALETTE["teal"], label="O(1) Bottleneck K=128 (3L: 0.9 MiB!)")
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlabel("Độ dài Video L (visual tokens, log scale)")
    ax_b.set_ylabel("Draft KV Cache (MiB, log scale)")
    ax_b.set_title("(b) Draft KV Scaling: 400 → 100,000 tokens")
    ax_b.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white")
    ax_b.annotate(
        "Tại L=100K:\nRet-10% = 10,000 keys (30 MiB)\nO(1) K=128 = 128 keys (0.9 MiB!)",
        xy=(100000, kv_mib(128, 3, 2)),
        xytext=(5500, 0.42),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2),
        fontsize=7.2,
        fontweight="bold",
        color=PALETTE["teal"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdfa", ec="#99f6e4"),
    )
    ax_b.set_ylim(0.25, 1200)

    # Panel (c): 3 Concrete Axis-1 Mechanism Cards
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    ax_c.axis("off")
    ax_c.set_title("(c) 3 Cơ chế Khóa Softmax (Trục 1)", pad=8)
    _draw_box(
        ax_c, 0.02, 0.68, 0.96, 0.28,
        "1A · O(1) Latent Bottleneck (K ≤ 128)",
        "• Perceiver / Cross-Attn nén L → K_const slots\n• Tách hệ tọa độ 25K RoPE → hết Positional Sink\n• Draft KV & Compute hoàn toàn O(1) tới 100K+",
        "#f0fdfa", "#0d9488", fontsize=7.3, title_y_frac=0.80, body_y_frac=0.35,
    )
    _draw_box(
        ax_c, 0.02, 0.35, 0.96, 0.28,
        "1B · Decoupled Cross-Attention",
        "• Self-Attn chỉ chạy trên H[T] (Z_text sạch 100%)\n• Visual Cross-Attn riêng (Z_vis) + cổng tanh(α)\n• Bảo đảm K visual không bao giờ cướp mass text",
        "#eff6ff", "#1d4ed8", fontsize=7.3, title_y_frac=0.80, body_y_frac=0.35,
    )
    _draw_box(
        ax_c, 0.02, 0.02, 0.96, 0.28,
        "1C · Log-Count Softmax Bias (0-train)",
        "• s'_i = s_i − α · log(K / K₀) trên visual keys\n• Cân bằng mật độ Softmax về mức video K₀≈400\n• Dùng làm Smoking-Gun test Rung 0 (3 dòng code)",
        "#fff7ed", "#c2410c", fontsize=7.3, title_y_frac=0.80, body_y_frac=0.35,
    )

    fig.suptitle("Trục 1 → Thiết Kế Tầng 1: Khóa Bất Biến Mẫu Số Softmax & Draft KV O(1) Cho Video 400 → 100K", y=1.02)
    save_fig(fig, "M1_axis1_softmax_debiasing_and_kv_scaling")


def plot_m2_axis2_asymmetric_conditioning() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.955,
        "Trục 2 → Thiết Kế Tầng 2: Modality-Asymmetric Conditioning & Nén Toàn Cục (Thay Cho Top-K Pruning)",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color=PALETTE["navy"],
    )

    # Top half: Old broken paradigm
    _draw_box(
        ax, 0.02, 0.55, 0.96, 0.35,
        "KIẾN TRÚC CŨ (ĐÃ BỊ DỮ LIỆU BÁC BỎ): SYMMETRIC TAPS + TOP-K ATTENTION PRUNING",
        "",
        "#fef2f2", "#dc2626", title_color="#991b1b", fontsize=8.4, title_y_frac=0.89, body_y_frac=0.45,
    )
    old_steps = [
        (0.04, "Target 36 Layers\n(Full Video 25K)", "Trộn chung 5 tầng đều\n[1,9,17,25,33] cho cả\nVisual lẫn Text", "#ffffff", "#dc2626"),
        (0.28, "Dynamic Top-K Selector\n(M0–M5 / SnapKV)", "L18 phân tán (Top-10% = 18.7%)\n→ Vứt mất 81% tín hiệu ảnh!\nTốn 8–25 ms/step, OOM 13K", "#fee2e2", "#b91c1c"),
        (0.52, "Shared Draft KV\n(2,500–25,000 vis keys)", "Vẫn tỉ lệ O(L) khi video dài\nVisual keys tranh mẫu số\nvới Text keys → Phá 20% từ nối", "#fee2e2", "#b91c1c"),
        (0.76, "Hệ quả thực nghiệm", "M0–M5 thua tĩnh; MLP Router\nthua tĩnh (1.246 < 1.276);\nCut-0% lại lỗ ở 400–3K", "#ffffff", "#991b1b"),
    ]
    for i, (ox, ot, ob, ofc, oec) in enumerate(old_steps):
        _draw_box(ax, ox, 0.58, 0.20, 0.24, ot, ob, ofc, oec, fontsize=7.3, body_align="center", title_y_frac=0.77, body_y_frac=0.33)
        if i < 3:
            _arrow(ax, ox + 0.205, 0.70, ox + 0.235, 0.70, PALETTE["crimson"])

    # Bottom half: Proposed Asymmetric Paradigm
    _draw_box(
        ax, 0.02, 0.04, 0.96, 0.46,
        "KIẾN TRÚC ĐỀ XUẤT (TRỤC 2): MODALITY-ASYMMETRIC TAPS + GLOBAL O(1) COMPRESSION",
        "",
        "#ecfdf5", "#047857", title_color="#065f46", fontsize=8.4, title_y_frac=0.92, body_y_frac=0.45,
    )
    # Two parallel streams inside proposed box
    _draw_box(
        ax, 0.04, 0.27, 0.25, 0.16,
        "Luồng A · 100% Text States H[T]",
        "Trích tầng sâu [26, 28, 30, 32, 34]\n(Hấp thụ visual qua Pre-nominal Anchoring;\nG/A/N chứng minh kênh chính -32.4%)",
        "#dbeafe", "#1d4ed8", fontsize=7.2, body_align="center", title_y_frac=0.78, body_y_frac=0.33,
    )
    _draw_box(
        ax, 0.04, 0.07, 0.25, 0.16,
        "Luồng B · Mid-Layer Visual H[V]",
        "Trích đỉnh truy xuất thị giác [13..21]\n(Không lấy tầng cuối vì cosine mất 85–95%,\nkhông cắt bỏ khung hình nào trước nén)",
        "#ccfbf1", "#0d9488", fontsize=7.2, body_align="center", title_y_frac=0.78, body_y_frac=0.33,
    )

    _draw_box(
        ax, 0.34, 0.27, 0.25, 0.16,
        "Giữ Nguyên 100% Lịch Sử Text",
        "TUYỆT ĐỐI không cắt RECENT8..128\n(EXP3: cắt text luôn giảm τ mọi budget)\nChiếu qua Text FC (10,240 → 2,048)",
        "#eff6ff", "#1d4ed8", fontsize=7.2, body_align="center", title_y_frac=0.78, body_y_frac=0.33,
    )
    _draw_box(
        ax, 0.34, 0.07, 0.25, 0.16,
        "Global O(1) Compression (K ≤ 128)",
        "Perceiver Queries / Spatio-Temporal Pool\nGom 100% frame phân tán về K_const slots\n(Tốn <1 ms 1 lần sau Prefill, 0 RoPE sink)",
        "#f0fdfa", "#0d9488", fontsize=7.2, body_align="center", title_y_frac=0.78, body_y_frac=0.33,
    )

    _draw_box(
        ax, 0.65, 0.09, 0.31, 0.32,
        "Drafter Conditioning Hợp Nhất",
        "• Trục Self-Attn: 100% H[T] sạch (Z_text nguyên vẹn)\n• Giao diện Visual: K_const ≤ 128 slots hoặc\n  Decoupled Cross-Attn + Gate tanh(α)\n• Bảo toàn 2.6% thực từ ở video ngắn (400–3K)\n• Bảo vệ hoàn toàn >20.2% liên từ ở 25K–100K\n• Code hook: extract_context_feature() trong dflash.py",
        "#ffffff", "#047857", title_color="#065f46", fontsize=7.4, body_align="left", title_y_frac=0.86, body_y_frac=0.40,
    )

    _arrow(ax, 0.294, 0.35, 0.336, 0.35, PALETTE["sky"])
    _arrow(ax, 0.294, 0.15, 0.336, 0.15, PALETTE["teal"])
    _arrow(ax, 0.594, 0.35, 0.646, 0.29, PALETTE["sky"])
    _arrow(ax, 0.594, 0.15, 0.646, 0.21, PALETTE["teal"])

    save_fig(fig, "M2_axis2_asymmetric_conditioning_architecture")


def plot_m3_axis3_2stage_tree(data: dict[str, Any]) -> None:
    seven_glance = data["seven_glance"]
    msd_sweep = data["msd_sweep"]

    fig = plt.figure(figsize=(15.5, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.05], wspace=0.22)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel (a): Diagram of 1-Pass Factorized vs 5-Step AR vs 2-Stage Conditioned Tree
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.axis("off")
    ax_a.set_title("(a) Giải phẫu Lỗi Độc lập Biên & Cơ chế 2-Stage Conditioned Tree", pad=8)

    _draw_box(
        ax_a, 0.02, 0.68, 0.96, 0.28,
        "1. 1-Pass Factorized GLANCE (Hiện tại: Draft 0.37s, nhưng trần τ = 3.39)",
        "Anchor: '... watching'  →  Slot 1 Top-2: ['two', 'a']\n"
        "• Vấn đề: Slot 2 sinh độc lập P(x₂|anchor) → CẢ HAI nhánh đều nối chung ['man', 'person']!\n"
        "  Nhánh 'two' → 'man' (SAI NGỮ PHÁP!) bị reject ở Depth 2 → Cây cụt, kẹt trần 3.39.",
        "#fef2f2", "#dc2626", title_color="#991b1b", fontsize=7.3, title_y_frac=0.80, body_y_frac=0.35,
    )
    _draw_box(
        ax_a, 0.02, 0.35, 0.96, 0.28,
        "2. 5-Step AR Tree (MSD-d5 Cut: τ = 3.92, nhưng Draft chậm 4–11×)",
        "• Mỗi độ sâu phải chạy 1 forward nối tiếp (5 lần): 'two' → 'men' → 'in' → 'a' → 'gym'\n"
        "• Điểm mạnh: Mỗi nhánh con điều kiện đúng vào cha → τ đạt 3.92 (cao hơn +0.54).\n"
        "• Điểm yếu: 5 bước nối tiếp + 5 tầng làm Draft tốn 0.79–9.09s (RTX 3090) / 1.50–4.24s (L4).",
        "#fff7ed", "#d97706", title_color="#92400e", fontsize=7.3, title_y_frac=0.80, body_y_frac=0.35,
    )
    _draw_box(
        ax_a, 0.02, 0.02, 0.96, 0.28,
        "3. Đề xuất 3A · 2-Stage Conditioned Tree (2 Fwd, ~0.5s, τ → 3.9–4.3)",
        "• Pass 1 (batch=1, 1 fwd): DFlash xuất Slot 1–2, chọn M=4–6 nhánh gốc (R@5=90.1%: 'two', 'a', ...)\n"
        "• Pass 2 (batch=M song song, 1 fwd chung O(1) KV): Nhánh 'two' → 'men in a'; nhánh 'a' → 'man throwing'\n"
        "• Khác hẳn TF2_refine (chỉ sửa 1 nhánh tuyến tính): Sửa đúng phân nhánh gốc trong 2 lượt forward!",
        "#ecfdf5", "#047857", title_color="#065f46", fontsize=7.3, title_y_frac=0.80, body_y_frac=0.35,
    )

    # Panel (b): Trade-off Frontier on NVIDIA L4 @ 25K (Draft Time vs tau_effective)
    g25 = {(r["checkpoint"], int(r["tree_budget"]), r["arm"]): r for r in seven_glance if int(r["budget"]) == 25000}
    pts = [
        ("DFlash Smatched Cut\n(G63, 1-pass)", g25[("DFlash Sparrow-Smatched", 63, "Cut")], PALETTE["orange"], "o"),
        ("DFlash E2 Cut (G63)", g25[("DFlash Sparrow-E2", 63, "Cut")], PALETTE["sky"], "o"),
        ("DFlash V10 Full (G63)", g25[("DFlash Visual-10% Self-Distill", 63, "Full")], PALETTE["teal"], "o"),
        ("DFlash Bal Full (G63)", g25[("DFlash Balanced", 63, "Full")], PALETTE["blue"], "o"),
        ("Sparrow Cut (3-step AR)", g25[("Sparrow-Qwen2.5-VL-3B", 30, "Cut")], PALETTE["purple"], "^"),
        ("Sparrow Full (3-step AR)", g25[("Sparrow-Qwen2.5-VL-3B", 30, "Full")], PALETTE["purple"], "v"),
        ("MSD-d1 Cut (5-step AR)", g25[("MSD-Qwen2.5VL-3B-d1", 59, "Cut")], PALETTE["crimson"], "s"),
        ("MSD-d1 Full (5-step AR)", g25[("MSD-Qwen2.5VL-3B-d1", 59, "Full")], PALETTE["crimson"], "x"),
    ]
    for lbl, r, col, mk in pts:
        dx = float(r["draft_s"])
        ty = float(r["tau_effective"])
        dsr = float(r["dsr"])
        scatter_kw: dict[str, Any] = dict(color=col, marker=mk, s=75, zorder=5)
        if mk != "x":
            scatter_kw["edgecolors"] = "#1e293b"
        ax_b.scatter(dx, ty, **scatter_kw)
        if "Smatched Cut" in lbl:
            ax_b.annotate(f"{lbl}\nτ={ty:.2f}, DSR={dsr:.2f}×", xy=(dx, ty), xytext=(0.95, 3.60),
                          arrowprops=dict(arrowstyle="->", color=col, lw=1.1), fontsize=7.2, fontweight="bold", color=col)
        elif "Sparrow Cut" in lbl:
            ax_b.annotate(f"{lbl}\nτ={ty:.2f}, DSR={dsr:.2f}×", xy=(dx, ty), xytext=(1.15, 2.78),
                          arrowprops=dict(arrowstyle="->", color=col, lw=1.1), fontsize=7.1, color=col)
        elif "MSD-d1 Cut" in lbl:
            ax_b.annotate(f"{lbl}\nτ={ty:.2f}, DSR={dsr:.2f}×", xy=(dx, ty), xytext=(2.15, 3.45),
                          arrowprops=dict(arrowstyle="->", color=col, lw=1.1), fontsize=7.1, color=col)
        elif "Sparrow Full" in lbl or "MSD-d1 Full" in lbl:
            ax_b.text(dx - 0.12, ty + 0.12, f"{lbl.split()[0]} Full\n(τ={ty:.2f})", ha="right", fontsize=6.8, color=col)

    # Shaded Target Zone for 2-Stage Conditioned Tree
    target_box = FancyBboxPatch(
        (0.42, 3.85), 0.34, 0.48,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor="#dcfce7", edgecolor="#15803d", linewidth=1.8, linestyle="--", alpha=0.85, zorder=4,
    )
    ax_b.add_patch(target_box)
    ax_b.annotate(
        "VÙNG MỤC TIÊU NHÁNH B\n2-Stage Conditioned Tree\nDraft ~0.50–0.65s | τ ≈ 3.9–4.3 → DSR > 2.0×",
        xy=(0.78, 4.10),
        xytext=(1.35, 4.16),
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.4),
        fontsize=7.3,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#15803d"),
        zorder=6,
    )
    ax_b.annotate(
        "", xy=(0.56, 3.84), xytext=(0.38, 3.42),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=PALETTE["green"], lw=2.0),
    )

    ax_b.set_xlim(0.1, 4.6)
    ax_b.set_ylim(1.3, 4.55)
    ax_b.set_xlabel("Tổng thời gian pha Draft trên NVIDIA L4 @ 25K (giây — càng thấp càng tốt)")
    ax_b.set_ylabel("τ_effective @ 25K (tokens/vòng — càng cao càng tốt)")
    ax_b.set_title("(b) Biên Pareto L4 @ 25K: Phá Trần 3.39 Lên Vùng 4.0+")

    fig.suptitle("Trục 3 → Thiết Kế Tầng 3: 2-Stage Conditioned Parallel Tree & Tree-Native Objective", y=1.02)
    save_fig(fig, "M3_axis3_2stage_conditioned_tree_vs_baselines")


def plot_m4_margin_adaptive_and_verify_leverage() -> None:
    fig = plt.figure(figsize=(15.5, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.26)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel (a): Margin-Adaptive Tree Geometry schematic
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.axis("off")
    ax_a.set_title("(a) Margin-Adaptive Tree Shaping (0 Tham Số, Cùng Budget N=63)", pad=8)

    _draw_box(
        ax_a, 0.02, 0.76, 0.96, 0.20,
        "Tín hiệu Đầu vào Miễn Phí (từ Bonus Token vòng Verify trước)",
        "m = p_top1(anchor) − p_top2(anchor)  ∈ [0, 1]   (Độ phân tách thực đo trên VDC-100: 5.4× acceptance!)\n"
        "Kết hợp vị trí tiến trình câu (anchor) & dấu câu liền trước ('.' / 'video' / 'scene')",
        "#f0f9ff", "#0284c7", fontsize=7.4, body_align="center", title_y_frac=0.77, body_y_frac=0.30,
    )
    _draw_box(
        ax_a, 0.02, 0.38, 0.46, 0.32,
        "Chế độ 1 · Margin Thấp (m < 0.25)\nĐầu câu / Sau dấu '.' / Bất định cao",
        "→ CÂY RỘNG – NÔNG (Wide–Shallow)\n"
        "• Tăng branch_k ở Depth 1–2 (vd: 8→4→2)\n"
        "• Cắt depth tối đa về 4–5 (tránh phí nút sâu)\n"
        "• Mục tiêu: Diệt Slot-1 Hazard (34% → <6%)\n"
        "• Không cần bật Pass 2 nếu entropy quá phẳng",
        "#fef2f2", "#dc2626", title_color="#991b1b", fontsize=7.2, title_y_frac=0.80, body_y_frac=0.33,
    )
    _draw_box(
        ax_a, 0.52, 0.38, 0.46, 0.32,
        "Chế độ 2 · Margin Cao (m ≥ 0.60)\nCuối câu (anchor > 150) / Quán ngữ",
        "→ CÂY SÂU – HẸP (Deep–Narrow)\n"
        "• Giảm branch_k ở Depth 1 (vd: 2→2→2)\n"
        "• Kéo chiều sâu tới Depth 7–10 (ăn dài!)\n"
        "• Mục tiêu: Đẩy τ lên 5–8 tokens/vòng\n"
        "• Bật Pass 2 có chọn lọc cho 2 nhánh dẫn đầu",
        "#ecfdf5", "#15803d", title_color="#065f46", fontsize=7.2, title_y_frac=0.80, body_y_frac=0.33,
    )
    _draw_box(
        ax_a, 0.02, 0.03, 0.96, 0.29,
        "Vì sao khác hoàn toàn MLP Router cũ (đã thất bại 1.246 < 1.276)?",
        "• Router cũ đổi tỷ lệ % visual (0/10/100%) trên block phẳng → dư địa Oracle rất nhỏ (+0.08..+0.19 τ).\n"
        "• Margin-Adaptive Router giữ nguyên O(1) KV, chỉ điều phối HÌNH DẠNG CÂY trên đúng ngân sách N=63 nút\n"
        "  (cùng chi phí Verify ~30 ms trên vdflash_fa), đánh thẳng vào biên độ biến thiên 5.4× của độ khó token!\n"
        "• Code hook: build_budget_tree(topk_ids, topk_logp, budget=63, branch_k=adaptive_k(m)) trong glance/tree.py.",
        "#f3e8ff", "#6d28d9", title_color="#5b21b6", fontsize=7.2, title_y_frac=0.83, body_y_frac=0.38,
    )
    _arrow(ax_a, 0.25, 0.755, 0.25, 0.705, PALETTE["crimson"])
    _arrow(ax_a, 0.75, 0.755, 0.75, 0.705, PALETTE["green"])

    # Panel (b): Verify Leverage Sensitivity Curve (DSR vs tau_eff on L4 & RTX 3090 @ 25K)
    # Using exact measured L4 AR decode = 20.34 - 14.70 = 5.64s (128 tok), Verify/rnd ~ 75ms on L4, Draft/rnd ~ 10ms (1-pass) / 16ms (2-stage)
    # Using exact measured RTX 3090 AR decode = 9.95 - 7.77 = 2.18s (126.4 tok), Verify/rnd ~ 30ms, Draft/rnd ~ 3.5ms (1-pass) / 6.0ms (2-stage)
    tau_grid = np.linspace(2.0, 4.6, 100)
    dsr_l4_1p = 5.64 / ((128.0 / tau_grid) * (0.075 + 0.010))
    dsr_l4_2p = 5.64 / ((128.0 / tau_grid) * (0.075 + 0.016))
    dsr_3090_1p = 2.18 / ((126.4 / tau_grid) * (0.030 + 0.0035))
    dsr_3090_2p = 2.18 / ((126.4 / tau_grid) * (0.030 + 0.0060))

    ax_b.plot(tau_grid, dsr_l4_1p, lw=2.2, color=PALETTE["blue"], label="NVIDIA L4 25K (1-pass: 10ms draft + 75ms ver)")
    ax_b.plot(tau_grid, dsr_l4_2p, lw=2.2, linestyle="--", color=PALETTE["teal"], label="NVIDIA L4 25K (2-stage: 16ms draft + 75ms ver)")
    ax_b.plot(tau_grid, dsr_3090_1p, lw=2.0, color=PALETTE["amber"], label="RTX 3090 25K (1-pass: 3.5ms draft + 30ms ver)")
    ax_b.plot(tau_grid, dsr_3090_2p, lw=2.0, linestyle="--", color=PALETTE["crimson"], label="RTX 3090 25K (2-stage: 6.0ms draft + 30ms ver)")

    # Annotate break-even & target gain
    ax_b.axvline(3.39, color=PALETTE["slate"], linestyle=":", lw=1.4)
    ax_b.axvline(4.10, color=PALETTE["green"], linestyle=":", lw=1.4)
    ax_b.text(3.36, 1.12, "Trần 1-pass\n(τ=3.39)", ha="right", fontsize=7.4, fontweight="bold", color=PALETTE["slate"])
    ax_b.text(4.13, 1.12, "Mục tiêu 2-Stage\n(τ=4.10 → DSR ~2.0–2.1×)", ha="left", fontsize=7.4, fontweight="bold", color=PALETTE["green"])
    ax_b.annotate(
        "Thêm +6ms Draft\nnhưng tăng +0.7 τ\n→ Lãi ròng +18% DSR!",
        xy=(4.10, float(5.64 / ((128.0 / 4.10) * 0.091))),
        xytext=(2.35, 2.02),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.3),
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["teal"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdfa", ec="#99f6e4"),
    )
    ax_b.set_xlim(2.0, 4.65)
    ax_b.set_ylim(1.0, 2.55)
    ax_b.set_xlabel("Độ dài chấp nhận hiệu dụng τ_effective @ 25K")
    ax_b.set_ylabel("Decode Speedup (DSR × so với Target AR)")
    ax_b.set_title("(b) Mô hình Kinh tế 25K: Lãi ròng khi Đánh đổi +6ms Draft lấy +0.7 τ")
    ax_b.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white")

    fig.suptitle("Trục 3 → Thiết Kế Tầng 4: Margin-Adaptive Tree Shaping & Đòn Bẩy Kinh Tế Cắt Vòng Verify", y=1.02)
    save_fig(fig, "M4_axis3_margin_adaptive_and_verify_leverage")


def plot_m5_three_candidate_systems() -> None:
    fig, ax = plt.subplots(figsize=(15.4, 6.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.96,
        "So Sánh 3 Hệ Thống Ứng Viên Để Chốt Hướng Bài Báo (Tránh Ôm Quá Nhiều Component)",
        ha="center",
        va="center",
        fontsize=12.2,
        fontweight="bold",
        color=PALETTE["navy"],
    )

    cands = [
        (
            0.015,
            "ỨNG VIÊN 1 · 'Constant-Vis / SoftCap'\n(Mũi khoan: Trục 1 + Trục 2 · Cơ chế)",
            "• Trọng tâm bài báo: Chứng minh định luật K=r·L +\n  Zero-Key Sink + Diffuse L18, rồi đề xuất giao diện\n  visual bất biến O(1) cho Long-Video VLM SD.\n\n"
            "• Kiến trúc tối giản (2 mảnh sạch):\n"
            "  1) High-Layer 100% H[T] ([26..34]) + Mid-Layer\n     Global O(1) Bottleneck (K_const ≤ 64–128)\n  2) Decoupled Cross-Attn (hoặc Log-Count Bias)\n     áp dụng được cho CẢ AR (MSD) lẫn Diffusion!\n\n"
            "• Ưu điểm: Câu chuyện khoa học SẮC NHẤT (9.5/10),\n  không phụ thuộc GLANCE/FA, thuyết phục ở 50K–100K.\n"
            "• Rủi ro: Tốc độ đỉnh ở 25K vẫn giới hạn nếu không\n  kết hợp cây verify.",
            "#eff6ff", "#1d4ed8", "#1e3a8a",
        ),
        (
            0.348,
            "ỨNG VIÊN 2 · 'CondTree-Diff'\n(Mũi khoan: Trục 3 · Giải mã & Hệ thống)",
            "• Trọng tâm bài báo: Phá trần độc lập biên (3.39 →\n  4.0+) của Block-Diffusion ở video dài, tận dụng\n  roofline memory-bound Verify (88% decode).\n\n"
            "• Kiến trúc tối giản (3 mảnh đồng bộ):\n"
            "  1) Tree-Native Objective (tối ưu Top-K / Exp. Depth)\n  2) 2-Stage Conditioned Parallel Tree (2 fwd, batch M)\n  3) Margin-Adaptive Tree Geometry (0 param) +\n     Split-KV FlashVerify (vdflash_fa)\n\n"
            "• Ưu điểm: Speedup tuyệt đối CAO NHẤT ở 25K\n  (DSR > 2.0×, Multi-Turn E2E > 1.7×).\n"
            "• Rủi ro: Cần code batched 2-stage kernel + train\n  Tree-Native loss; dễ bị hỏi về tính tổng quát 100K.",
            "#fff7ed", "#c2410c", "#9a3412",
        ),
        (
            0.681,
            "ỨNG VIÊN 3 · 'LongV-Spec' (Thống nhất)\n(Ghép tối giản: Trục 1 + 2 + 3)",
            "• Trọng tâm bài báo: Kiến trúc đầu–cuối đầu tiên\n  giải đồng thời cả Visual Sink (L→100K) lẫn\n  Verify Bottleneck (τ→4.0+) cho Long-Video VLM.\n\n"
            "• Công thức ghép gọn (không dư thừa):\n"
            "  - Conditioning: O(1) Visual Bottleneck (K=64–128)\n    + 100% H[T] tầng cao (từ Ứng viên 1)\n  - Drafting: 2-Stage Cond. Tree + Margin Shaping\n    (từ Ứng viên 2)\n  - Verify: Split-KV vdflash_fa + Multi-Turn QA\n\n"
            "• Ưu điểm: Phủ kín mọi góc phản biện Reviewer.\n"
            "• Rủi ro: Khối lượng ablation lớn (phải chứng minh\n  từng mảnh A, B, C đều đóng góp độc lập, p<0.05).",
            "#ecfdf5", "#047857", "#065f46",
        ),
    ]
    for x, t, b, fc, ec, tc in cands:
        _draw_box(ax, x, 0.16, 0.304, 0.74, t, b, fc, ec, title_color=tc, fontsize=7.5, title_y_frac=0.90, body_y_frac=0.43)

    ax.text(
        0.5,
        0.07,
        "Khuyến nghị chiến lược: KHÔNG chốt ngay Ứng viên 3 trước khi chạy cổng kiểm chứng Rung 0–1 (tốn <1 ngày GPU). Hãy để số liệu Rung 0–1 quyết định chọn Ứng viên 1, 2 hay 3!",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.35", fc="#fefce8", ec="#facc15"),
    )

    save_fig(fig, "M5_three_candidate_paper_systems")


def plot_m6_decision_tree() -> None:
    fig, ax = plt.subplots(figsize=(15.2, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.955,
        "Cây Quyết Định Thực Nghiệm (Rung 0 → Rung 2): Chọn Đúng Method Trong < 1 Ngày GPU Trước Khi Train Lớn",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color=PALETTE["navy"],
    )

    # Row 1: Rung 0 (2 parallel cheap checks)
    _draw_box(
        ax, 0.03, 0.65, 0.43, 0.24,
        "RUNG 0A · Smoking-Gun Trục 1 (~2h · 0 Train)",
        "• Test Log-Count Bias (-α·log(K/400)) trên MSD-d5 & Sparrow @ 25K Full\n"
        "• Test Data-Collapse K=r·L trên DFlash Smatched/Bal (400 → 25K / 40K)\n"
        "• Cổng Go: Log-Bias cứu MSD-d5 Full từ 1.27 → ≥ 2.50 (không xóa key nào!)",
        "#eff6ff", "#1d4ed8", fontsize=7.5, title_y_frac=0.80, body_y_frac=0.36,
    )
    _draw_box(
        ax, 0.54, 0.65, 0.43, 0.24,
        "RUNG 0B · Kiểm Chứng Nhanh Trục 3 (~3h · 0 Train)",
        "• Test Margin-Adaptive Tree Shaping (branch_k theo p1−p2) trên DFlash G63\n"
        "• Prototype 2-Stage Conditioned Tree (batch M=4..6 nhánh gốc) @ 25K FA\n"
        "• Cổng Go: τ_eff 25K vượt 3.39 → ≥ 3.75 VÀ tổng (Draft+Verify) giảm ≥ 10%",
        "#fff7ed", "#c2410c", fontsize=7.5, title_y_frac=0.80, body_y_frac=0.36,
    )

    # Row 2: Decision outcomes -> Rung 1
    _draw_box(
        ax, 0.03, 0.34, 0.29, 0.22,
        "Kịch bản 1 · Rung 0A THẮNG ĐẬM",
        "→ CHỌN ỨNG VIÊN 1 (Constant-Vis)\n"
        "• Rung 1: Train O(1) Visual Bottleneck\n  (K=64/128) + Decoupled Cross-Attn\n• Stress-test 400 → 25K → 64K–100K\n  (so thẳng với Ret-10% & Sparrow)",
        "#dbeafe", "#1d4ed8", fontsize=7.3, title_y_frac=0.81, body_y_frac=0.35,
    )
    _draw_box(
        ax, 0.355, 0.34, 0.29, 0.22,
        "Kịch bản 2 · CẢ 0A & 0B CÙNG THẮNG",
        "→ CHỌN ỨNG VIÊN 3 (LongV-Spec)\n"
        "• Rung 1: Train O(1) Visual Memory +\n  Tree-Native Objective (chung 1 ckpt)\n• Ablation 4 nấc sạch trên cùng L4/3090\n  (Base → +O(1) → +2-Stage → +Margin)",
        "#dcfce7", "#15803d", title_color="#065f46", fontsize=7.3, title_y_frac=0.81, body_y_frac=0.35,
    )
    _draw_box(
        ax, 0.68, 0.34, 0.29, 0.22,
        "Kịch bản 3 · Rung 0B THẮNG ĐẬM",
        "→ CHỌN ỨNG VIÊN 2 (CondTree-Diff)\n"
        "• Rung 1: Train Tree-Native Loss trên\n  nền DFlash E2/Smatched (Cut / K=64)\n• Tối ưu batched 2-Stage kernel +\n  Margin-Adaptive Tree @ 25K FA",
        "#ffedd5", "#c2410c", fontsize=7.3, title_y_frac=0.81, body_y_frac=0.35,
    )

    # Row 3: Rung 2 Full Paper Evaluation Contract
    _draw_box(
        ax, 0.03, 0.04, 0.94, 0.22,
        "RUNG 2 · HỢP ĐỒNG ĐÁNH GIÁ CHÍNH THỨC CHO PAPER (CHUNG CHO CẢ 3 ỨNG VIÊN)",
        "1. Length Scaling & Stress-Test: VDC-50 (400 / 3K / 13K / 25K) + Long-Video Stress-Test (50K–64K tokens) trên cùng GPU (vdflash_fa).\n"
        "2. Vượt trần Amdahl Prefill 78%: Báo cáo đồng thời Single-Turn (128 tok), Long-Output (256–512 tok) & Multi-Turn Long-Video QA (4–8 lượt dùng chung KV).\n"
        "3. Bảo toàn Grounding & Đa quy mô: VideoChair, VidHalluc, MVBench + 1 tập Long-Video Temporal/Counting (LongVideoBench / VideoMME), biên Δ ≥ -0.05; mở rộng 3B & 7B.",
        "#f8fafc", "#334155", fontsize=7.5, title_y_frac=0.82, body_y_frac=0.36,
    )

    _arrow(ax, 0.17, 0.645, 0.17, 0.565, PALETTE["sky"])
    _arrow(ax, 0.36, 0.645, 0.47, 0.565, PALETTE["green"])
    _arrow(ax, 0.64, 0.645, 0.53, 0.565, PALETTE["green"])
    _arrow(ax, 0.82, 0.645, 0.82, 0.565, PALETTE["orange"])
    for rx in [0.17, 0.50, 0.82]:
        _arrow(ax, rx, 0.335, rx, 0.265, PALETTE["slate"])

    save_fig(fig, "M6_decision_tree_rung0_to_rung2")


def write_supporting_csvs() -> None:
    design_rows = [
        {
            "axis": "Truc 1 (Key-Count Sink)",
            "design_layer": "Tang 1: Visual Attention & KV",
            "option_id": "1A",
            "option_name": "Constant-Budget O(1) Visual Bottleneck",
            "mechanism": "Perceiver / Cross-Attn Pooler nen L -> K_const <= 64-128 slots, tach khoi 25K RoPE",
            "complexity_vs_L": "O(1) KV & O(1) Draft",
            "training_needed": "Nhe (pooler + fine-tune)",
            "code_hook": "src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py :: DFlashDraftModel",
        },
        {
            "axis": "Truc 1 (Key-Count Sink)",
            "design_layer": "Tang 1: Visual Attention & KV",
            "option_id": "1B",
            "option_name": "Decoupled Visual Cross-Attention",
            "mechanism": "Self-Attn rieng tren H[T] (Z_text sach) + Cross-Attn rieng tren H[V] qua cong tanh(alpha)",
            "complexity_vs_L": "O(L) hoac O(1) neu ghep 1A",
            "training_needed": "Trung binh (them cross-attn)",
            "code_hook": "src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py :: Qwen3DFlashDecoderLayer",
        },
        {
            "axis": "Truc 1 (Key-Count Sink)",
            "design_layer": "Tang 1: Visual Attention & KV",
            "option_id": "1C",
            "option_name": "Log-Count Softmax Debiasing",
            "mechanism": "Tru bias -alpha * log(K / K_0) vao attention logits cua visual keys",
            "complexity_vs_L": "Khong giam KV, khoa Softmax O(1)",
            "training_needed": "0 (Training-Free / 1 scalar)",
            "code_hook": "src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py :: Qwen3DFlashAttention",
        },
        {
            "axis": "Truc 2 (H[T] >> H[V] & Diffuse)",
            "design_layer": "Tang 2: Conditioning & Nen",
            "option_id": "2A",
            "option_name": "Modality-Asymmetric Layer Tapping",
            "mechanism": "100% H[T] tu tang sau [26..34] + H[V] tu tang giua [13..21]",
            "complexity_vs_L": "0 overhead",
            "training_needed": "Co san pattern E2 / train nhe",
            "code_hook": "src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py :: extract_context_feature",
        },
        {
            "axis": "Truc 2 (H[T] >> H[V] & Diffuse)",
            "design_layer": "Tang 2: Conditioning & Nen",
            "option_id": "2B",
            "option_name": "Global Spatio-Temporal Compression",
            "mechanism": "Adaptive Pooling / Token Merging gom 100% frame thay vi vut 90% patch",
            "complexity_vs_L": "<1 ms 1 lan sau Prefill",
            "training_needed": "0 hoac nhe",
            "code_hook": "src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py :: extract_context_feature",
        },
        {
            "axis": "Truc 2 (H[T] >> H[V] & Diffuse)",
            "design_layer": "Tang 2: Conditioning & Nen",
            "option_id": "2C",
            "option_name": "Text-State Visual Distillation",
            "mechanism": "Self-distill student dung H[T] + K_const summary bam teacher Full-visual",
            "complexity_vs_L": "0 overhead luc inference",
            "training_needed": "Nhe (~150-500 steps)",
            "code_hook": "src/train_Dflash_SpecForge/specforge/algorithms/common/dflash_self_distill.py",
        },
        {
            "axis": "Truc 3 (Verify 88% & Tran 3.39)",
            "design_layer": "Tang 3: Drafting & Loss",
            "option_id": "3A",
            "option_name": "2-Stage Conditioned Parallel Tree",
            "mechanism": "Pass 1 chon Top-M nhanh goc Slot 1-2 -> Pass 2 batch M nhanh sinh co d/k Depth 2-6",
            "complexity_vs_L": "2 forward (~0.5s L4 @25K)",
            "training_needed": "0 (prototype) / nhe (toi uu)",
            "code_hook": "src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py + externals/GLANCE/glance/tree.py",
        },
        {
            "axis": "Truc 3 (Verify 88% & Tran 3.39)",
            "design_layer": "Tang 3: Drafting & Loss",
            "option_id": "3B",
            "option_name": "Tree-Native Training Objective",
            "mechanism": "Loss toi uu Top-K Recall / Expected Tree Depth o Slot 1-3 thay Linear CE gamma=7",
            "complexity_vs_L": "0 overhead luc inference",
            "training_needed": "Train/post-train draft",
            "code_hook": "src/train_VLM/losses.py + dflash_self_distill.py",
        },
        {
            "axis": "Truc 3 (Roofline & Margin 5.4x)",
            "design_layer": "Tang 4: Runtime Tree & Verify",
            "option_id": "4A",
            "option_name": "Margin-Adaptive Tree Shaping",
            "mechanism": "Doc p1-p2 tu bonus token vong truoc -> Margin thap: Rong-Nong; Margin cao: Sau-Hep",
            "complexity_vs_L": "0 param, <0.1 ms/vong",
            "training_needed": "0 (Training-Free)",
            "code_hook": "externals/GLANCE/glance/tree.py :: build_budget_tree",
        },
    ]
    write_csv_rows(TAB_DIR / "design_axes_to_options.csv", list(design_rows[0].keys()), design_rows)

    cand_rows = [
        {
            "candidate": "Ung vien 1: Constant-Vis / SoftCap",
            "core_axes": "Truc 1 + Truc 2",
            "components": "High-Layer H[T] [26..34] + O(1) Visual Bottleneck (K<=128) + Decoupled Cross-Attn / Log-Bias",
            "novelty_score_10": 9.5,
            "implementation_risk": "Thap-Trung binh",
            "target_25k_tau": "3.4-3.6 (DFlash G63) / 3.8-4.0 (MSD-d5)",
            "target_100k_stability": "Bat bien O(1) (<1 MiB KV)",
            "best_venue_fit": "ICML / NeurIPS / ICLR (Mechanism + Method)",
        },
        {
            "candidate": "Ung vien 2: CondTree-Diff",
            "core_axes": "Truc 3",
            "components": "Tree-Native Loss + 2-Stage Conditioned Parallel Tree + Margin-Adaptive Tree + vdflash_fa",
            "novelty_score_10": 8.8,
            "implementation_risk": "Trung binh-Cao",
            "target_25k_tau": "3.9-4.3 (DSR > 2.0x)",
            "target_100k_stability": "Phu thuoc Cut/V10 nen",
            "best_venue_fit": "MLSys / ICML / CVPR (Systems + Decoding)",
        },
        {
            "candidate": "Ung vien 3: LongV-Spec (Unified)",
            "core_axes": "Truc 1 + 2 + 3",
            "components": "O(1) Visual Bottleneck + High-Layer H[T] + 2-Stage Cond. Tree + Margin Shaping + vdflash_fa",
            "novelty_score_10": 9.3,
            "implementation_risk": "Cao (ablation rong)",
            "target_25k_tau": "4.0-4.3+ (DSR > 2.0x, Multi-Turn E2E > 1.7x)",
            "target_100k_stability": "Bat bien O(1) toi 100K+",
            "best_venue_fit": "NeurIPS / ICLR / CVPR (Full Long-Video Framework)",
        },
    ]
    write_csv_rows(TAB_DIR / "candidate_systems_comparison.csv", list(cand_rows[0].keys()), cand_rows)

    gate_rows = [
        {
            "rung": "Rung 0A",
            "experiment": "Log-Count Softmax Bias (-alpha*log(K/400)) tren MSD-d5 & Sparrow @ 25K Full",
            "gpu_budget": "~2h (1 GPU, 0 train)",
            "go_criterion": "MSD-d5 Full 25K bat tu 1.27 -> >= 2.50 ma khong xoa key",
            "decision_if_pass": "Khoa smoking-gun Truc 1 -> uu tien Ung vien 1 hoac 3",
        },
        {
            "rung": "Rung 0B-1",
            "experiment": "Margin-Adaptive Tree Shaping (branch_k theo bonus margin) tren DFlash G63 @ 25K",
            "gpu_budget": "~1.5h (1 GPU, 0 train)",
            "go_criterion": "Tang >= +0.10..+0.20 tau o cung N=63 nut, 0 them verify latency",
            "decision_if_pass": "Tich hop mien phi vao moi ung vien",
        },
        {
            "rung": "Rung 0B-2",
            "experiment": "Prototype 2-Stage Conditioned Tree (Pass 1 Top-M -> Pass 2 batch M) @ 25K FA",
            "gpu_budget": "~2h (1 GPU, 0 train)",
            "go_criterion": "tau_eff vuot 3.39 -> >= 3.75 va (Draft+Verify) giam >= 10%",
            "decision_if_pass": "Mo khoa Ung vien 2 hoac 3 (phat trien Tree-Native loss)",
        },
        {
            "rung": "Rung 1",
            "experiment": "Train nhe module thang cong Rung 0 (O(1) Bottleneck / Tree-Native) + stress-test 50K+",
            "gpu_budget": "0.5-1 ngay (4xB200 hoac 2x3090)",
            "go_criterion": "Khong sup tai 50K+ (vuot Ret-10%) va DSR >= 2.0x @ 25K",
            "decision_if_pass": "Chot 1 kien truc duy nhat cho Rung 2 full paper",
        },
        {
            "rung": "Rung 2",
            "experiment": "Full eval: VDC-50 (400-50K), Long-Output 512 tok, Multi-Turn QA, VideoChair/VidHalluc/LongVideoBench, 3B+7B",
            "gpu_budget": "2-3 ngay",
            "go_criterion": "E2E Multi-Turn >= 1.6x, Task Parity trong bien Delta >= -0.05",
            "decision_if_pass": "San sang viet paper",
        },
    ]
    write_csv_rows(TAB_DIR / "rung0_to_rung2_decision_gates.csv", list(gate_rows[0].keys()), gate_rows)


def build_markdown() -> str:
    return """# Thiết Kế Không Gian Model & Đề Xuất Method Cho Long-Video VLM Speculative Decoding

> **Tài liệu Phần 2 (Nối tiếp Phần 1):** Tài liệu này tiếp nối trực tiếp báo cáo phân tích hiện tượng và 7 hiệu ứng thực nghiệm tại [Phần 1 · Tổng hợp Hiệu ứng & Hướng Propose](../Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217/README.md) ([PDF Phần 1](../Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217/Bao_cao_Hieu_ung_va_Huong_Propose_LongVideo.pdf)).  
> **Mục tiêu:** Chưa khóa cứng sớm vào một mô hình duy nhất; thay vào đó, chuyển hóa chính xác **3 Trục lập luận từ Phần 1** thành **4 tầng thiết kế kiến trúc**, **9 tùy chọn cơ chế kèm công thức & điểm cắm codebase**, **3 Hệ thống Ứng viên** để lựa chọn hướng bài báo, và **Cây quyết định thực nghiệm Rung 0 → Rung 2** tốn chưa tới 1 ngày GPU trước khi huấn luyện quy mô lớn.

---

## Tóm Tắt Điều Hành & Bản Đồ 4 Tầng Thiết Kế

Phần 1 đã chứng minh 7 hiệu ứng thực nghiệm hội tụ về đúng **3 Trục lập luận** — và mỗi trục đặt ra những ràng buộc thiết kế cực kỳ cụ thể đối với bất kỳ kiến trúc Long-Video VLM Speculative Decoding nào:

1. **Trục 1 (Cơ chế sụp đổ `K = r · L` & `Zero-Key Sink`) → Tầng 1 (`Visual Attention & Quy mô KV`):** Mọi cơ chế tỉa theo `%` đều tất yếu sụp ở `50K–100K` tokens. Kiến trúc mới **bắt buộc** giữ tổng đóng góp visual vào mẫu số Softmax ở mức hằng số `O(1)` theo độ dài video `L` — thông qua **`O(1)` Latent Bottleneck (`K_const ≤ 64–128`)**, **Decoupled Cross-Attention**, hoặc **Log-Count Softmax Debiasing**.
2. **Trục 2 (Kênh `H[T] >> H[V]` & Phổ `Diffuse L18`) → Tầng 2 (`Conditioning & Nén`):** Phải giữ **`100%` lịch sử `H[T]`** (ưu tiên các tầng sâu `[26..34]`), và thay mọi bộ chọn cứng Top-K (`M0–M5`) bằng **Global Compression / Pooling toàn cục** trên đặc trưng thị giác tầng giữa (`L13–L21`).
3. **Trục 3 (Kinh tế `Verify = 88%` decode, Trần `3.39 vs 3.92+` & Phi dừng `Anchor/Margin`) → Tầng 3 & 4 (`Drafting, Loss & Runtime Tree`):** Tăng `τ_eff` để cắt số vòng `Verify` mang lại đòn bẩy tốc độ gấp ~8× nén `Draft`. Cần vượt trần độc lập biên của 1-pass Diffusion bằng **2-Stage Conditioned Parallel Tree + Tree-Native Loss**, kết hợp **Margin-Adaptive Tree Shaping (`0` tham số)** khai thác biến thiên `5.4×` của độ bất định Target.

![M0 · Ánh xạ từ 3 Trục lập luận sang 4 Tầng thiết kế và Anti-Patterns](figures/M0_3axes_to_4layers_design_blueprint.png)

## Mục Lục Nhanh

<div class="toc-wrap">

| Phần | Chủ đề trọng tâm | Hình & Bảng chính |
|---|---|---|
| **[Phần 1 · Tầng 1 (Từ Trục 1)](#phần-1--tầng-1-thiết-kế-visual-attention--quy-mô-kv-o1-từ-trục-1)** | Phá bẫy `K_crit` & `Zero-Key Sink`: 3 cơ chế (`1A` Bottleneck, `1B` Decoupled Cross-Attn, `1C` Log-Count Bias) + Bảng scaling KV tới `100K` | `M1` · Bảng 1.1, 1.2 · `kv_scaling_400_to_100k.csv` |
| **[Phần 2 · Tầng 2 (Từ Trục 2)](#phần-2--tầng-2-thiết-kế-conditioning-bất-đối-xứng--nén-toàn-cục-từ-trục-2)** | Kiến trúc `Modality-Asymmetric Taps` (`100% H[T]` tầng cao + `L13–21` Global Pooling) & `Text-State Visual Distillation` | `M2` · Bảng 2.1 |
| **[Phần 3 · Tầng 3 (Từ Trục 3a)](#phần-3--tầng-3-thiết-kế-bộ-sinh-2-stage-conditioned-tree--tree-native-loss-từ-trục-3)** | Phá trần factorized `3.39 → 4.0+`: thuật toán 2-Stage song song theo lô + Hàm mất mát Tree-Native + Biên Pareto L4 | `M3` · Bảng 3.1 |
| **[Phần 4 · Tầng 4 (Từ Trục 3b)](#phần-4--tầng-4-thiết-kế-runtime-margin-adaptive-tree--flashverify-từ-trục-3)** | `Margin-Adaptive Tree Shaping (0 param)`, mô hình lãi ròng khi đánh đổi `+6 ms Draft` lấy `+0.7 τ`, và hợp đồng đánh giá vượt Amdahl | `M4` · Bảng 4.1 |
| **[Phần 5 · Chốt Ứng Viên & Cây Quyết Định](#phần-5--so-sánh-3-hệ-thống-ứng-viên--cây-quyết-định-rung-0--rung-2)** | Chọn giữa `Ứng viên 1 (Constant-Vis)`, `Ứng viên 2 (CondTree-Diff)` hay `Ứng viên 3 (LongV-Spec)` + Cổng Go/No-Go `<1` ngày GPU | `M5`, `M6` · Bảng 5.1, 5.2 · `candidate_systems_comparison.csv`, `rung0_to_rung2_decision_gates.csv` |

</div>

---

## Phần 1 · Tầng 1: Thiết Kế Visual Attention & Quy Mô KV `O(1)` (Từ Trục 1)

### 1.1. Nguyên tắc bất biến & Những hướng đã bị loại
Phần 1 chỉ ra định luật sụp đổ phụ thuộc **tổng số visual keys `K = r · L`** (`Sparrow: 13K Full == 25K Ret50 = 2.358`; `MSD-d5: 13K Full = 1.437 ≈ 25K Ret50 = 1.442`) và ngay cả vector `= 0` vẫn hút `73%–87%` attention mass. Do đó:
- **Loại bỏ vĩnh viễn:** mọi phương án tỉa theo tỷ lệ `%` (`Ret-10%`, `SpecVLM`) vì ở `L = 100K`, `10%` vẫn tạo ra **`10,000` keys** (đã vượt xa `K_crit ≈ 250–3,000`).
- **Yêu cầu kiến trúc:** Hoặc **khóa cứng số lượng visual keys `K_const ≪ K_crit`**, hoặc **tách mẫu số Softmax của visual khỏi text**, hoặc **khử thiên lệch số lượng key trực tiếp trong logits Softmax**.

### 1.2. Ba tùy chọn thiết kế cụ thể cho Tầng 1

| Tùy chọn | Công thức / Cấu trúc toán học | Chi phí KV & Compute theo `L` | Độ khó & Chi phí train | Điểm tích hợp trong repo |
|---|---|---|---|---|
| **1A · Constant-Budget `O(1)` Visual Bottleneck** | Dùng `K_const ∈ {64, 128}` learnable queries `Q_lat` (Perceiver / 1-layer Cross-Attn) hoặc Adaptive Spatio-Temporal Pooling nén `H[V] ∈ R^(L×d)` thành `M_vis ∈ R^(K_const×d)`. **Không gán tọa độ 25K M-RoPE** cho `M_vis` (chỉ dùng 1D slot embedding cố định). | **KV = `O(1)` (`0.9 MiB` mãi mãi)**<br>Draft Forward = `O(1)` | Nhẹ (train pooler + post-train drafter ~300–1,000 steps) | `DFlashDraftModel` trong [`dflash.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py) |
| **1B · Decoupled Visual Cross-Attention** | Tách mỗi tầng Drafter thành 2 phép attention nối tiếp:<br>1) `h' = h + SelfAttn(h, KV_text)` (mẫu số `Z_text` **sạch 100%**)<br>2) `h'' = h' + tanh(α) · CrossAttn(h', KV_vis)` (mẫu số `Z_vis` riêng, khởi tạo `α = 0` giống Flamingo). | `KV_vis` có thể giữ `O(L)` hoặc ghép `1A` thành `O(1)`; **không bao giờ cướp mass khỏi `Z_text`** | Trung bình (thêm block Cross-Attn ở các tầng Draft) | `Qwen3DFlashDecoderLayer` trong [`dflash.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py) |
| **1C · Log-Count Softmax Debiasing** | Giữ nguyên kiến trúc Attention hiện có, nhưng trừ một độ lệch logarit vào attention logits của các visual keys `i ∈ V`:<br>`s'_i = s_i − α · log(max(K, K_0) / K_0)` với `K_0 ≈ 400`, `α ∈ [0.8, 1.2]`. | **0 thay đổi kiến trúc**; tổng trọng số visual `∑ exp(s'_i)` được chuẩn hóa về đúng mức video `K_0 = 400` | **`0` train** (Training-Free hoặc học 1 scalar `α` mỗi head) | `Qwen3DFlashAttention` trong [`dflash.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py) & [`msd.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/msd.py) |

### 1.3. Đối chiếu Quy mô Draft KV Cache từ `400 → 100,000` tokens (`Qwen2.5-VL-3B`, `bf16`)

| Độ dài Video `L` | `Sparrow Full` (1L, 16KV MHA) | `MSD-d5 Full` (5L, 2KV) | `DFlash Full` (3L, 2KV) | `DFlash Ret-10%` (MiB / số keys) | **`O(1)` Bottleneck `K=128`** (3L) | **`O(1)` Bottleneck `K=64`** (3L) |
|---:|---:|---:|---:|---|---:|---:|
| **`400`** | `4.53 MiB` | `2.83 MiB` | `1.70 MiB` | `0.64 MiB` (`40` keys) | `0.90 MiB` | `0.71 MiB` |
| **`3,000`** | `24.84 MiB` | `15.53 MiB` | `9.32 MiB` | `1.41 MiB` (`300` keys) | `0.90 MiB` | `0.71 MiB` |
| **`13,000`** | `102.97 MiB` | `64.36 MiB` | `38.61 MiB` | `4.34 MiB` (`1,300` keys) | `0.90 MiB` | `0.71 MiB` |
| **`25,000`** | `196.72 MiB` | `122.95 MiB` | `73.77 MiB` | `7.85 MiB` (`2,500` keys) | `0.90 MiB` | `0.71 MiB` |
| **`50,000`** | `392.03 MiB` | `245.02 MiB` | `147.01 MiB` | `15.18 MiB` (**`5,000` keys > `K_crit`!**) | **`0.90 MiB`** | **`0.71 MiB`** |
| **`100,000`** | `782.66 MiB` | `489.16 MiB` | `293.49 MiB` | `29.82 MiB` (**`10,000` keys >> `K_crit`!**) | **`0.90 MiB`** | **`0.71 MiB`** |

![M1 · Khóa bất biến Softmax và Draft KV Scaling 400 đến 100K](figures/M1_axis1_softmax_debiasing_and_kv_scaling.png)

> **Điểm sáng cho bài báo:** Tùy chọn **1C (Log-Count Bias)** là thí nghiệm *Smoking-Gun* lý tưởng (mất ~2 giờ trên 1 GPU, 0 train) để chứng minh nhân quả cho Trục 1. Sau đó, **1A (`O(1)` Bottleneck)** — hoặc **1A kết hợp 1B (Decoupled Cross-Attn trên `K ≤ 128` slots)** — là giải pháp sản xuất hoàn hảo vì giải quyết đồng thời cả **Softmax Sink** lẫn **bùng nổ Draft KV / latency** tại `50K–100K`.

---

## Phần 2 · Tầng 2: Thiết Kế Conditioning Bất Đối Xứng & Nén Toàn Cục (Từ Trục 2)

### 2.1. Tại sao phải tách luồng Text vs Visual và thay Selection bằng Compression?
Từ Phần 1:
- Can thiệp `G/A/N` chứng minh **Target Text States `H[T]`** mang lượng thông tin thị giác áp đảo (`-32.4%` nếu Target mù, ngay cả khi Drafter vẫn giữ `100% H_G[V]`); còn `EXP3` chứng minh **cắt bất kỳ phần nào của lịch sử text `H[T]` (`RECENT8..128`) đều làm tụt `τ`**.
- Ngược lại, Target L18 chú ý vào visual theo kiểu **phân tán toàn cục** (`Top-10%` chỉ chứa `18.66%` mass), nên việc **chọn cứng 10% patch và vứt bỏ 90% patch** (`M0–M5`, `SnapKV`, `FastKV`) vừa chậm (`8–25 ms/step`) vừa làm mất >80% ngữ cảnh thị giác.

### 2.2. Ba tùy chọn thiết kế cụ thể cho Tầng 2

| Tùy chọn | Cơ chế thiết kế | Đóng góp cụ thể | Ghi chú kỹ thuật & Code hook |
|---|---|---|---|
| **2A · Modality-Asymmetric Layer Tapping** | Tách 2 nguồn trích feature từ Target `Qwen2.5-VL-3B` (36 tầng):<br>• **Text stream:** lấy **`100% H[T]`** từ 5 tầng sâu **`[26, 28, 30, 32, 34]`** qua Linear FC (`10,240 → 2,048`) — nơi Target đã tích hợp xong thông tin thị giác qua *Pre-nominal Anchoring*.<br>• **Visual stream:** chỉ lấy 5 tầng giữa **`[13, 15, 17, 19, 21]`** (vùng đỉnh Visual Attention Mass `L8–L21`, trước khi cosine hướng gốc mất `85–95%` ở tầng cuối). | Đã có tiền đề thực nghiệm mạnh từ `DFlash Sparrow-E2` (`25K Cut + G63 = 3.364` > `Balanced 3.234`, `Visual Mass Full 25K = 39.0%` thấp nhất nhóm DFlash). | Mở rộng `extract_context_feature()` trong [`dflash.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py) |
| **2B · Global Spatio-Temporal Compression** | Thay cho chọn thưa `temporal_spatial` (vứt 90% patch), áp dụng **Adaptive 3D Grid Pooling (T×H×W → T'×H'×W' = 64–128 slots)** hoặc **Token Merging theo độ tương đồng cục bộ** trên toàn bộ `100%` frame, chạy đúng **1 lần duy nhất sau Prefill** (`< 1 ms`). | Bảo toàn thông tin toàn cảnh cho nhóm **2.6% thực từ** (`standing`, `clock`, `person`) ở video ngắn mà không tạo nhiễu cho **>20.2% liên từ** (`and`, `The`, `,`) ở video dài. | Tiền xử lý 1 lần trong prefill hook của `DFlashDraftModel` |
| **2C · Text-State Visual Distillation** | Khởi tạo Student từ checkpoint Full-visual, ép Student đọc `100% H[T] + K_const` summary slots để khớp phân phối của Teacher Full-visual + Target CE (nhưng thêm cổng **Gated-KD**: chỉ học KL tại các vị trí Teacher dự đoán đúng Target). | Khắc phục hoàn toàn hiện tượng hụt nhẹ ở `400–3K` (`-0.08..-0.16 τ`) khi nén/cắt visual. | Mở rộng [`dflash_self_distill.py`](../../src/train_Dflash_SpecForge/specforge/algorithms/common/dflash_self_distill.py) |

![M2 · Kiến trúc Modality-Asymmetric Conditioning và Nén toàn cục thay cho Top-K Pruning](figures/M2_axis2_asymmetric_conditioning_architecture.png)

---

## Phần 3 · Tầng 3: Thiết Kế Bộ Sinh *2-Stage Conditioned Tree* & *Tree-Native Loss* (Từ Trục 3)

### 3.1. Khoảng trống `3.39 → 3.92+`: Khác biệt giữa *Factorized* và *Branch-Conditional*
Trên `NVIDIA L4` ở `25K` (`vdflash_fa`), `DFlash Smatched Cut + GLANCE N=63` chỉ tốn `0.37s` cho toàn bộ pha Draft (nhanh gấp `2.1×` Sparrow và `4.1×` MSD-d1), nhưng `τ_eff` bị khóa ở **`3.386`** — kém **`MSD-d5 Cut (3.924)`** tới **`+0.54` tokens/vòng**. Nguyên nhân gốc là sự độc lập biên của Block-Diffusion: mọi nhánh con ở Depth 2–3 chia sẻ cùng một phân phối `P(x_k | anchor)`, dẫn tới các tổ hợp sai cú pháp giữa Depth 1 và Depth 2 (ví dụ `'two' → 'man'` thay vì `'two' → 'men'`).

### 3.2. Ba tùy chọn thiết kế cụ thể cho Tầng 3

| Tùy chọn | Cơ chế hoạt động | Tại sao vượt qua giới hạn cũ? | Chi phí & Rủi ro |
|---|---|---|---|
| **3A · 2-Stage Conditioned Parallel Tree** *(Đòn bẩy mạnh nhất)* | **Pass 1 (`batch = 1`):** Chạy 1 lượt DFlash trên `anchor` → lấy phân phối Slot 1 (`R@5 = 90.1%`), chọn **`M` ứng viên gốc hàng đầu** (`M ∈ {4, 6, 8}`, vd: `['two', 'a', 'the', 'an']`).<br>**Pass 2 (`batch = M` song song, dùng chung `O(1)` Draft KV):** Ghép từng ứng viên gốc làm anchor mới cho mỗi phần tử trong batch `M`, chạy **1 lượt forward song song duy nhất** để sinh phân phối **có điều kiện thực sự `P(x_{2..6} | anchor, x_1^{(m)})`** cho từng nhánh → nạp vào `build_budget_tree` dựng cây tổng `N = 63` nút. | • Chỉ cần **2 lượt forward** (thay vì `5` bước tuần tự của AR-5L).<br>• Khác hoàn toàn `TF2_refine` cũ (chỉ sửa 1 nhánh tuyến tính nên vẫn chết ở Slot 1): Pass 2 phân nhánh ngay trên **Top-`M` gốc sống**, khôi phục hoàn toàn phụ thuộc ngữ pháp giữa cha và con! | Tăng Draft từ `~0.37s → ~0.55–0.62s` (L4), nhưng nếu đẩy `τ` từ `3.39 → 4.0+` sẽ cắt `Verify` từ `2.85s → ~2.35s` (**lãi ròng ~15–20% tốc độ decode!**). |
| **3B · Tree-Native Training Objective** | Thay Linear Block CE (`w_k = exp(-(k-1)/7)`, chỉ thưởng Top-1 thẳng hàng) bằng hàm mất mát khớp với verify cây:<br>1) **Early-Slot Steep Weighting (`γ = 2.0–3.0`)** + **Top-K / Soft-Target Calibration** (giữ xác suất sắc nét cho cả Top-2..Top-5 ở Slot 1–2 thay vì làm phân phối quá nhọn chỉ vào Top-1).<br>2) **Prefix-Revealed Branch Training:** Với xác suất `p = 0.5`, cho lộ `m ∈ {1, 2}` token đầu (cả token đúng lẫn nhiễu Top-2) để khớp chính xác phân phối đầu vào của **Pass 2** trong `3A`! | Loại bỏ hiện tượng lệch mục tiêu (*train-test mismatch*) giữa lúc train tuyến tính và lúc verify bằng cây `GLANCE` / `2-Stage`. | Không thêm bất kỳ độ trễ nào lúc inference; tận dụng thẳng pipeline post-training nhẹ `150–500` steps. |
| **3C · Lightweight Branch-Conditioning Head** *(Phương án thay thế cho 3A)* | Giữ **1 pass duy nhất** trên backbone 3 tầng DFlash, nhưng gắn thêm một đầu phụ trợ **1-layer Tiny Causal/Markov Transformer** (dimension nhỏ `d' = 512`, chỉ chạy trên `M` nhánh con × `4` depth, không nhìn 25K KV!) để điều kiện hóa cục bộ Depth `2..5` theo ứng viên Depth 1. | Tránh luôn Pass 2 qua backbone 3 tầng; khắc phục lỗi của `DSpark` cũ (vốn dùng `Markov Head` nhưng không gắn được với cây `GLANCE`). | Cần huấn luyện đầu phụ trợ mới; sức biểu diễn có điều kiện có thể thấp hơn `3A`. |

![M3 · So sánh 1-Pass Factorized vs 5-Step AR vs 2-Stage Conditioned Tree và Biên Pareto L4](figures/M3_axis3_2stage_conditioned_tree_vs_baselines.png)

---

## Phần 4 · Tầng 4: Thiết Kế Runtime *Margin-Adaptive Tree* & *FlashVerify* (Từ Trục 3)

### 4.1. Khai thác tín hiệu miễn phí `top1 − top2 margin` & Roofline `vdflash_fa`
Phần 1 phát hiện 2 tính chất phần cứng và thống kê khớp nhau hoàn hảo:
1. Trên `vdflash_fa` ở `25K` (`RTX 3090`), tăng số token verify `Q = 5 → 15` chỉ làm độ trễ tăng `+1.6 ms` (`28.9 → 30.5 ms`), và trên `L4` pha `Verify` chiếm **`88%`** thời gian decode (`2.85s` vs `Draft 0.37s`).
2. Độ dài chấp nhận biến thiên **`5.4×`** theo `top1–top2 margin` của Target (`0.57 → 3.03`) và **`2.5×`** theo tiến trình câu (`anchor 32 → 256`: `1.42 → 3.25`).

### 4.2. Hai cơ chế Runtime (0 tham số) & Quy chuẩn Đánh giá Vượt Trần Amdahl

| Thành phần Tầng 4 | Cơ chế cài đặt chi tiết | Điểm cắm Code & Lợi ích dự kiến |
|---|---|---|
| **4A · Margin-Adaptive Tree Shaping** *(Training-Free, 0 param)* | Ở cuối mỗi vòng Verify, Target trả về logits của bonus token (anchor mới). Tính miễn phí **`m = p_top1 − p_top2`**, truyền vào hàm dựng cây:<br>• **`m < 0.25`** (đầu câu, sau `.`, chuyển cảnh): **Cây Rộng–Nông** (`branch_k = 8`, `max_depth = 4`, dồn nút vào Depth 1–2 để diệt Slot-1 Hazard).<br>• **`0.25 ≤ m < 0.60`**: **Cây Cân bằng** (`branch_k = 4`, `max_depth = 6`).<br>• **`m ≥ 0.60`** (cuối câu, quán ngữ chắc chắn): **Cây Sâu–Hẹp** (`branch_k = 2`, `max_depth = 10`, ăn chuỗi dài; chỉ cần chạy Pass 2 với `M = 2` nhánh!). | Chỉnh trực tiếp `branch_k` / giới hạn depth trong `build_budget_tree()` tại [`externals/GLANCE/glance/tree.py`](../../externals/GLANCE/glance/tree.py). Chi phí `< 0.1 ms/vòng`, cùng tổng `N = 63` nút verify. |
| **4B · Split-KV FlashVerify (`vdflash_fa`)** | Bắt buộc dùng [`fa_backend.py`](../../src/train_VLM/fa_backend.py) cho cả Target Verify (giữ nguyên 2 KV heads GQA, gộp exact FP32 LSE) lẫn Draft Forward. Mở rộng kiểm thử xem ngưỡng roofline `N = 63 → 96` trên `RTX 3090 / L4 / H200` nằm ở đâu. | Biến mỗi `+0.5..+0.7 τ_eff` thành **`+15%..+22%` Decode Speedup** thực đo. |
| **4C · Kịch bản Đánh giá Vượt Trần Amdahl Prefill (`78%`)** | Ở `25K` với `max_new_tokens = 128`, Prefill (`7.77s` trên `3090`, `14.70s` trên `L4`) khóa E2E quanh `1.14×`. Bài báo cần đánh giá song song **3 chế độ**:<br>1) *Single-Turn 128 tok* (so trực tiếp bảng baseline cũ),<br>2) *Long-Output Dense Caption / Video-CoT (`256–512` tok)*,<br>3) *Multi-Turn Long-Video QA (`4–8` lượt hỏi trên cùng KV video `25K–50K`)* — nơi `E2E Speedup` tiệm cận trực tiếp `DSR` (`1.6×–1.9×`). | Hóa giải triệt để câu hỏi phản biện chí mạng nhất của Reviewer về ý nghĩa thực tế của speedup trên video dài. |

![M4 · Margin-Adaptive Tree Shaping và Mô hình kinh tế đánh đổi Draft-Verify ở 25K](figures/M4_axis3_margin_adaptive_and_verify_leverage.png)

---

## Phần 5 · So Sánh 3 Hệ Thống Ứng Viên & Cây Quyết Định (Rung 0 → Rung 2)

Thay vì nhồi nhét tất cả 9 tùy chọn vào một kiến trúc nặng nề, bảng và hình dưới đây đóng gói thành **3 Hệ thống Ứng viên rõ nét** — mỗi ứng viên tương ứng với một định vị bài báo khác nhau:

![M5 · So sánh 3 Hệ thống Ứng viên để chọn hướng bài báo](figures/M5_three_candidate_paper_systems.png)

### 5.1. Bảng đối chiếu 3 Hệ thống Ứng viên

| Tiêu chí | **Ứng viên 1 · `Constant-Vis / SoftCap`** *(Mũi khoan Trục 1 + 2)* | **Ứng viên 2 · `CondTree-Diff`** *(Mũi khoan Trục 3)* | **Ứng viên 3 · `LongV-Spec`** *(Ghép tối giản Trục 1 + 2 + 3)* |
|---|---|---|---|
| **Thành phần cốt lõi** | `High-Layer H[T] [26..34]` + **`O(1)` Visual Bottleneck (`K ≤ 128`)** + `Decoupled Cross-Attn` (kèm `Log-Count Bias` làm baseline 0-train) | **`Tree-Native Loss`** + **`2-Stage Conditioned Parallel Tree`** + **`Margin-Adaptive Tree Shaping`** + `vdflash_fa` | Ghép đúng 1 mảnh tốt nhất mỗi tầng: `O(1)` Bottleneck + `2-Stage Cond. Tree` + `Margin Shaping` + `vdflash_fa` |
| **Điểm mới học thuật** | **Cao nhất về cơ chế (9.5/10):** Định luật `K=r·L` + `Zero-Key Sink` + giao diện `O(1)` dùng chung cho cả AR (`MSD`) lẫn Diffusion (`DFlash`). | **Cao nhất về tốc độ thực (8.8/10):** Phá trần factorized `3.39 → 4.0+` của Diffusion, đạt `DSR > 2.0×` ở `25K`. | **Toàn diện nhất (9.3/10):** Giải trọn chuỗi từ `Visual Sink` tới `Verify Bottleneck` ở `400 → 100K`. |
| **Rủi ro & Chi phí kỹ thuật** | Thấp–Trung bình; cực sạch để viết ablation và bảo vệ trước Reviewer lý thuyết. | Trung bình–Cao; cần tối ưu batched Pass 2 để giữ tổng `Draft < 0.6s`. | Cao hơn (khối lượng ablation lớn: phải chứng minh từng mảnh A, B, C đều có ý nghĩa thống kê độc lập). |
| **Hội nghị mục tiêu phù hợp** | **ICML / NeurIPS / ICLR** (Discovery + Principled Mechanism) | **MLSys / ICML / CVPR** (Fast Long-Video Decoding) | **NeurIPS / ICLR / CVPR** (Flagship Long-Video VLM Framework) |

### 5.2. Cây Quyết Định Thực Nghiệm Rung 0 → Rung 2 (`< 1` ngày GPU để chốt phương án)

Không cần đoán bằng cảm tính — chạy đúng **3 phép kiểm chứng Rung 0 (tổng ~5.5 giờ trên 1 GPU, 0 giờ train)** để số liệu tự chỉ ra Ứng viên thắng cuộc:

| Rung | Thí nghiệm kiểm chứng | Thời gian & Tài nguyên | Tiêu chí Go / No-Go | Quyết định rút ra |
|---|---|---|---|---|
| **Rung 0A** *(Trục 1)* | 1) Áp **Log-Count Softmax Bias** (`s_i − α·log(K/400)`) lên `MSD-d5` & `Sparrow` ở `25K Full`.<br>2) Quét `K = r·L` trên `DFlash Smatched / Bal` (`400 → 25K / 40K`). | `~2h` trên `1` GPU (`0` train) | `MSD-d5 Full 25K` bật từ `1.27 → ≥ 2.50` mà **không xóa key nào**. | **PASS** → Khóa *smoking-gun* Trục 1, đẩy mạnh **Ứng viên 1** (hoặc **3**). |
| **Rung 0B-1** *(Trục 3)* | Gắn **Margin-Adaptive Tree Shaping** (`branch_k` theo `p_top1 − p_top2` bonus token) vào `DFlash + GLANCE N=63` tại `25K`. | `~1.5h` trên `1` GPU (`0` train) | Tăng `≥ +0.10..+0.20 τ_eff` ở đúng `N=63` nút, `0` tăng `verify/round`. | **PASS** → Tích hợp miễn phí vào mọi hệ thống cuối. |
| **Rung 0B-2** *(Trục 3)* | Chạy prototype **2-Stage Conditioned Tree** (`Pass 1` chọn Top-`M` nhánh gốc `M=4..6` → `Pass 2` batch `M` nhánh) trên `DFlash Smatched/Bal Cut` tại `25K vdflash_fa`. | `~2h` trên `1` GPU (`0` train) | `τ_eff` vượt trần `3.39 → ≥ 3.75` **VÀ** tổng `(Draft + Verify)` giảm **`≥ 10%`** so với 1-pass `G63`. | **PASS** → Mở khóa **Ứng viên 2** (hoặc **3** nếu 0A cũng PASS). |
| **Rung 1** *(Train nhẹ)* | Huấn luyện nhẹ kiến trúc thắng cổng Rung 0 (`O(1)` Visual Bottleneck / `Tree-Native Loss`) và stress-test tại **`50K–64K`**. | `0.5–1` ngày (`4×B200` / `2×3090`) | Không sụp ở `50K+` (vượt xa `Ret-10%`), `DSR ≥ 2.0×` ở `25K`. | Chốt duy nhất 1 kiến trúc chính thức. |
| **Rung 2** *(Full Paper)* | Chạy đủ bảng: `VDC-50 (400–50K)`, **Long-Output (`512` tok)**, **Multi-Turn QA (`4–8` lượt)**, `VideoChair`, `VidHalluc`, `MVBench`, `LongVideoBench/VideoMME`, đối xứng `3B` & `7B`. | `2–3` ngày | `Multi-Turn E2E ≥ 1.6×`, Task Parity trong biên không thua kém `Δ ≥ -0.05`. | Hoàn tất toàn bộ số liệu bài báo. |

![M6 · Cây quyết định thực nghiệm Rung 0 đến Rung 2](figures/M6_decision_tree_rung0_to_rung2.png)

---

## Phụ Lục Nguồn Liên Kết & Tái Lập

- **Tài liệu Phần 1 (Phân tích Hiện tượng & 7 Hiệu ứng):** [README.md](../Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217/README.md) · [PDF Phần 1](../Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217/Bao_cao_Hieu_ung_va_Huong_Propose_LongVideo.pdf)
- **Script tái lập Phần 2 & 7 bộ hình vẽ (`M0–M6`):** [`scripts/build_method_design_space_longvideo_report.py`](../../scripts/build_method_design_space_longvideo_report.py)
- **4 Bảng CSV thiết kế (`tables/`):** [`design_axes_to_options.csv`](tables/design_axes_to_options.csv) · [`kv_scaling_400_to_100k.csv`](tables/kv_scaling_400_to_100k.csv) · [`candidate_systems_comparison.csv`](tables/candidate_systems_comparison.csv) · [`rung0_to_rung2_decision_gates.csv`](tables/rung0_to_rung2_decision_gates.csv)
- **7 Bộ hình 300 DPI + PDF vector (`figures/`):** `M0` (Bản đồ 3 Trục → 4 Tầng & Anti-Patterns) · `M1` (Tầng 1: Softmax Debiasing & KV Scaling tới `100K`) · `M2` (Tầng 2: Asymmetric Conditioning & Global Compression) · `M3` (Tầng 3: 2-Stage Conditioned Tree & Pareto L4) · `M4` (Tầng 4: Margin-Adaptive Tree & Mô hình Kinh tế Verify) · `M5` (3 Hệ thống Ứng viên) · `M6` (Cây Quyết định Rung 0 → Rung 2).
- **Mã nguồn tích hợp mục tiêu:** [`dflash.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py) · [`msd.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/msd.py) · [`dflash_self_distill.py`](../../src/train_Dflash_SpecForge/specforge/algorithms/common/dflash_self_distill.py) · [`tree.py`](../../externals/GLANCE/glance/tree.py) · [`fa_backend.py`](../../src/train_VLM/fa_backend.py).
"""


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
<title>Thiết Kế Không Gian Model &amp; Đề Xuất Method Long-Video VLM (Phần 2)</title>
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
    font-size: 7.9pt;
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
    with tempfile.TemporaryDirectory(prefix="vdflash_method_pdf_") as tmpdir:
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

    data = load_real_anchors()
    plot_m0_blueprint()
    plot_m1_axis1_debiasing_and_kv(data)
    plot_m2_axis2_asymmetric_conditioning()
    plot_m3_axis3_2stage_tree(data)
    plot_m4_margin_adaptive_and_verify_leverage()
    plot_m5_three_candidate_systems()
    plot_m6_decision_tree()
    write_supporting_csvs()

    md_path = OUT_DIR / "README.md"
    md_path.write_text(build_markdown(), encoding="utf-8")
    pdf_path = OUT_DIR / "Bao_cao_Thiet_ke_Method_va_Khong_gian_De_xuat_LongVideo.pdf"
    export_pdf(md_path, pdf_path)

    print(
        f"Built Part 2 Method Design Report:\n"
        f"  MD:   {md_path}\n"
        f"  PDF:  {pdf_path}\n"
        f"  Figs: {len(list(FIG_DIR.glob('*.png')))} PNGs + {len(list(FIG_DIR.glob('*.pdf')))} PDFs\n"
        f"  CSVs: {len(list(TAB_DIR.glob('*.csv')))} tables"
    )


if __name__ == "__main__":
    main()
