#!/usr/bin/env python3
"""Build explanatory mechanism diagram and PDF report for Visual x Text Cross-Grid analysis."""

from __future__ import annotations

import argparse
import base64
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    facecolor: str,
    edgecolor: str,
    title_color: str,
    fontsize_title: float = 10.5,
    fontsize_body: float = 8.7,
) -> None:
    """Draw a rounded card with header and left-aligned bullet lines."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.014",
        linewidth=1.7,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=2,
    )
    ax.add_patch(patch)

    title_y = y + h - 0.032
    ax.text(
        x + 0.014,
        title_y,
        title,
        fontsize=fontsize_title,
        fontweight="bold",
        color=title_color,
        va="top",
        ha="left",
        zorder=3,
    )

    ax.plot(
        [x + 0.012, x + w - 0.012],
        [title_y - 0.034, title_y - 0.034],
        color=edgecolor,
        linewidth=0.8,
        alpha=0.45,
        zorder=3,
    )

    body_text = "\n".join(lines)
    ax.text(
        x + 0.014,
        title_y - 0.048,
        body_text,
        fontsize=fontsize_body,
        color="#1e293b",
        va="top",
        ha="left",
        linespacing=1.42,
        zorder=3,
    )


def _draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#475569",
    rad: float = 0.0,
) -> None:
    """Draw clean connecting arrow between cards."""
    arrow = FancyArrowPatch(
        p1,
        p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=7,head_width=4.5",
        linewidth=1.8,
        color=color,
        zorder=4,
    )
    ax.add_patch(arrow)


def generate_mechanism_diagram(out_png: Path) -> None:
    """Create fig0 conceptual + quantitative mechanism diagram explaining EXP2 vs EXP3 insight."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(16.5, 9.2), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    # Header
    ax.text(
        0.5,
        0.968,
        "Sơ Đồ Cơ Chế: Đối Xứng Ngược (EXP2 vs EXP3) & Bất Đối Xứng Kênh H[T] >> H[V]",
        fontsize=15.5,
        fontweight="bold",
        color="#0f172a",
        ha="center",
        va="top",
    )
    ax.text(
        0.5,
        0.928,
        "Tổng hợp từ Pilot N=10 (200 file Stage 1 + 80 dòng Stage 2 Free-Running, 10 model / 4 họ kiến trúc trên Qwen2.5-VL-3B, b ∈ {3000, 25000})",
        fontsize=10.2,
        color="#475569",
        ha="center",
        va="top",
    )

    # Column labels
    col_headers = [
        (0.165, "CỘT 1 · ĐỐI XỨNG NGƯỢC 2D (b = 25,000)", "#1d4ed8"),
        (0.500, "CỘT 2 · CƠ CHẾ NHÂN QUẢ & PHÂN RÃ TOKEN", "#6d28d9"),
        (0.835, "CỘT 3 · KIỂM CHỨNG ISO-KV & HỆ QUẢ THIẾT KẾ", "#047857"),
    ]
    for cx, label, col_color in col_headers:
        ax.text(
            cx,
            0.884,
            label,
            fontsize=10.2,
            fontweight="bold",
            color=col_color,
            ha="center",
            va="center",
        )

    # Column 1: Inverse Symmetry Observations
    _draw_box(
        ax,
        x=0.018,
        y=0.580,
        w=0.295,
        h=0.275,
        title="Trục EXP3: Cắt Visual (V_100 → V_00) ⇒ TĂNG τ_eff",
        lines=[
            "• MSD-d5: 1.114 → 2.569 (+1.455) | hit@1: 0.039 → 0.585",
            "• MSD-d3: 1.080 → 2.334 (+1.254) | MSD-d1: +0.614",
            "• Sparrow-3B: 1.610 → 2.188 (+0.578) | JSD = 0.564 bits",
            "• DFlash-Smatched: 1.849 → 2.403 (+0.554)",
            "• ViSpec-3B (V_NO_IMG): 1.664 → 1.986 (+0.322)",
            "→ Xóa visual thừa tháo nút cổ chai Softmax sink.",
        ],
        facecolor="#eff6ff",
        edgecolor="#2563eb",
        title_color="#1e40af",
    )

    _draw_box(
        ax,
        x=0.018,
        y=0.290,
        w=0.295,
        h=0.260,
        title="Trục EXP2: Cắt Text (T_P100 → T_R0) ⇒ SỤP τ_eff",
        lines=[
            "• DFlash (b=25K): rơi từ 1.85–2.25 → 1.06–1.10 (-0.78..-1.19)",
            "• DFlash (b=3K): rơi từ 2.31–2.44 → 1.07–1.12 (-1.24..-1.36)",
            "• hit@1 DFlash/DSpark tụt về 0.022–0.053 (JSD ≤ 0.845 bits)",
            "• Sparrow-3B (3K, T_P10): 2.283 → 1.726 (-0.557)",
            "• ViSpec-3B (25K, T_P10): 1.664 → 1.272 (-0.392)",
            "→ Drafter phụ thuộc sống còn vào ngữ cảnh Text gần.",
        ],
        facecolor="#fef2f2",
        edgecolor="#dc2626",
        title_color="#991b1b",
    )

    _draw_box(
        ax,
        x=0.018,
        y=0.035,
        w=0.295,
        h=0.225,
        title="Phản Chứng DSpark-Bal (Vẫn Tuân Thủ H[T] >> H[V])",
        lines=[
            "• Model duy nhất giảm khi cắt Visual: 1.982 → 1.840 (-0.142)",
            "• Ở b=3000: giảm nhẹ 1.997 → 1.941 (-0.057)",
            "• NHƯNG tại Iso-KV=512 (25K):",
            "  TextFirst (1.874) >> VisualHeavy (1.708) (+0.166 τ_eff)",
            "→ Dù dùng được visual, mật độ tin/token Text vẫn vượt trội.",
        ],
        facecolor="#fffbeb",
        edgecolor="#d97706",
        title_color="#92400e",
    )

    # Column 2: Causal Mechanism
    _draw_box(
        ax,
        x=0.355,
        y=0.492,
        w=0.292,
        h=0.363,
        title="Bẫy Che Khuất & Tương Tác Âm 2×2 (ΔΔτ < 0)",
        lines=[
            "ΔΔτ = [τ(V_00,T_cut)−τ(V_00,T_P100)] − [τ(V_100,T_cut)−τ(V_100,T_P100)]",
            "",
            "1. Bẫy che khuất ở V_100 (b=25K) trên MSD-d3 / MSD-d5:",
            "   • Nhiễu visual đè τ_eff sát sàn (1.080 / 1.114), khiến Text-cut",
            "     tại V_100 tưởng như vô hại (-0.002 / -0.030).",
            "   • Khi cắt Visual (V_00 → 2.334 / 2.569), cắt Text (T_R0)",
            "     lập tức gây sụt thật -0.466 và -0.570.",
            "2. CI95% của ΔΔτ tách khỏi 0 (< 0) ở 8/10 model (b=25K):",
            "   • Sparrow-3B: -0.553 [-0.636, -0.481]",
            "   • MSD-d1:     -0.518 [-0.593, -0.451]",
            "   • ViSpec-3B:  -0.355 [-0.395, -0.311]",
            "   • DFlash-Sm.: -0.267 [-0.359, -0.194] | Bal: -0.190",
        ],
        facecolor="#f5f3ff",
        edgecolor="#7c3aed",
        title_color="#5b21b6",
        fontsize_body=8.05,
    )

    _draw_box(
        ax,
        x=0.355,
        y=0.035,
        w=0.292,
        h=0.405,
        title="Phân Rã Theo Vai Trò Token (Token Roles, b=25K)",
        lines=[
            "So với baseline (V_100, T_P100), hai phép cắt tác động trái chiều:",
            "",
            "▸ Visual Cut (V_00, T_P100) — GIẢI PHÓNG CÚ PHÁP:",
            "   • branching_connector:    0.243 → 0.278 (+0.035)",
            "   • formulaic_collocation:  0.087 → 0.134 (+0.047)",
            "   • sentence_starter:       0.332 → 0.345 (+0.013)",
            "   • other:                  0.103 → 0.122 (+0.019)",
            "   • visual_content:         0.114 → 0.109 (gần như bất biến)",
            "",
            "▸ Text Cut (V_100, T_P10) — SUY THOÁI ĐỒNG LOẠT:",
            "   • Giảm cả 5 nhóm: connector → 0.226, formulaic → 0.075,",
            "     sentence_starter → 0.316, other → 0.082, visual → 0.105.",
            "→ Khớp hoàn toàn với bằng chứng N=50 sẵn có (MSD-7B/DFlash-3B).",
        ],
        facecolor="#ecfeff",
        edgecolor="#0891b2",
        title_color="#155e75",
        fontsize_body=8.15,
    )

    # Column 3: Iso-KV & Architectural Takeaways
    _draw_box(
        ax,
        x=0.688,
        y=0.455,
        w=0.294,
        h=0.400,
        title="Kiểm Chứng Iso-KV=512 & Free-Running (vdflash_fa)",
        lines=[
            "Ép cùng ngân sách KV = 512 tokens (TextFirst vs VisualHeavy):",
            "",
            "▸ Stage 1 (b=25K) — TextFirst thắng 5/5 model (+0.17..+0.27):",
            "   • DFlash-Bal:      2.366 vs 2.138 | Smatched: 2.395 vs 2.124",
            "   • DFlash-E2:       2.362 vs 2.151 | V10:      2.423 vs 2.198",
            "   • DSpark-Bal:      1.874 vs 1.708",
            "",
            "▸ Stage 2 Free-Running (vdflash_fa, 3/3 DFlash):",
            "   • b=3000:  TF = 2.424 / 2.364 / 2.466 vs VH = 2.211 / 2.187 / 2.245",
            "   • b=25000: TF = 2.268 / 2.334 / 2.292 vs VH = 2.183 / 2.158 / 2.157",
            "   • Tại 25K, Iso512_TextFirst VƯỢT CẢ full-context V100_T100",
            "     (DFlash-E2: 2.334 vs 2.099; DFlash-Bal: 2.268 vs 2.236).",
        ],
        facecolor="#ecfdf5",
        edgecolor="#059669",
        title_color="#065f46",
        fontsize_body=8.1,
    )

    _draw_box(
        ax,
        x=0.688,
        y=0.035,
        w=0.294,
        h=0.380,
        title="Hệ Quả Thiết Kế Kiến Trúc Cho Long-Video VLM",
        lines=[
            "1. Bảo toàn 100% kênh Text gần & high-layer H[T]:",
            "   Mỗi slot Text KV đóng góp thông tin dự báo cao hơn nhiều",
            "   một slot Visual KV ở mọi kiến trúc đã khảo sát.",
            "2. Visual KV phải bị chặn cứng K_const << K_crit (O(1)):",
            "   Hoặc nén toàn cục / thay thế bằng thông tin thị giác đã được",
            "   chắt lọc vào H[T] của Target thay vì giữ visual keys thô.",
            "3. Điều chỉnh phạm vi kiểm chứng paper-ready:",
            "   • Pilot N=10 đã khóa chắc hướng hiệu ứng & cơ chế.",
            "   • Đang chạy bản tinh gọn VDC50 (9 model, MSD-d1/Sparrow core)",
            "     để siết CI95% cho các ô biên (DFlash-Bal, E2, Free-Run 25K).",
        ],
        facecolor="#f8fafc",
        edgecolor="#475569",
        title_color="#1e293b",
        fontsize_body=8.2,
    )

    # Arrows linking Column 1 -> Column 2 -> Column 3 (never crossing boxes)
    _draw_arrow(ax, (0.319, 0.715), (0.349, 0.715), color="#2563eb")
    _draw_arrow(ax, (0.319, 0.425), (0.349, 0.560), color="#dc2626")
    # Route amber arrow cleanly through the horizontal corridor between Column 2 cards
    ax.plot(
        [0.319, 0.334, 0.334, 0.668, 0.668],
        [0.145, 0.145, 0.466, 0.466, 0.525],
        color="#d97706",
        linewidth=1.8,
        zorder=4,
    )
    _draw_arrow(ax, (0.668, 0.525), (0.682, 0.525), color="#d97706")
    _draw_arrow(ax, (0.653, 0.675), (0.682, 0.675), color="#7c3aed")
    _draw_arrow(ax, (0.653, 0.240), (0.682, 0.240), color="#0891b2")
    _draw_arrow(ax, (0.835, 0.449), (0.835, 0.421), color="#059669")

    plt.tight_layout(pad=0.35)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def copy_empirical_figures(src_plots_dir: Path, dst_figures_dir: Path) -> list[str]:
    """Copy the 8 Stage 3 empirical plots into the report figures directory."""
    dst_figures_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for png in sorted(src_plots_dir.glob("*.png")):
        target = dst_figures_dir / png.name
        shutil.copy2(png, target)
        copied.append(png.name)
    return copied


def _embed_local_images_as_data_uri(html_text: str, base_dir: Path) -> str:
    """Inline local image files so HeadlessChrome renders deterministically without path issues."""
    import re

    def _repl(match: re.Match[str]) -> str:
        prefix, src, suffix = match.group(1), match.group(2), match.group(3)
        if src.startswith(("http://", "https://", "data:")):
            return match.group(0)
        img_path = (base_dir / src).resolve()
        if not img_path.exists():
            return match.group(0)
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
        return f"{prefix}data:{mime};base64,{b64}{suffix}"

    return re.sub(r'(<img\b[^>]*\bsrc=")([^"]+)(")', _repl, html_text)


def render_markdown_to_pdf(md_path: Path, pdf_path: Path, chrome_bin: str = "google-chrome") -> None:
    """Convert markdown report into A4-landscape styled PDF via Pandoc + HeadlessChrome."""
    pandoc_bin = shutil.which("pandoc") or "/home/hust/anaconda3/bin/pandoc"
    pandoc_res = subprocess.run(
        [pandoc_bin, str(md_path), "-f", "gfm", "-t", "html5"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    body_html = _embed_local_images_as_data_uri(pandoc_res.stdout, md_path.parent)

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<title>Báo Cáo Thực Nghiệm Cross-Grid Visual × Text Retention (Pilot N=10)</title>
<style>
  @page {{
    size: A4 landscape;
    margin: 10mm 11mm 12mm 11mm;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "DejaVu Sans", "Noto Sans", Arial, sans-serif;
    font-size: 9.2pt;
    line-height: 1.46;
    color: #1e293b;
    background: #ffffff;
    margin: 0;
    padding: 0;
  }}
  h1 {{
    font-size: 14.5pt;
    color: #0f172a;
    border-bottom: 2.5px solid #2563eb;
    padding-bottom: 5px;
    margin: 0 0 8px 0;
  }}
  h2 {{
    font-size: 12.5pt;
    color: #1e40af;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 3px;
    margin: 14px 0 6px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.6pt;
    color: #0f172a;
    margin: 11px 0 4px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h4 {{
    font-size: 9.6pt;
    color: #334155;
    margin: 8px 0 4px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p {{
    margin: 4px 0 6px 0;
  }}
  ul, ol {{
    margin: 4px 0 6px 0;
    padding-left: 18px;
  }}
  li {{
    margin-bottom: 3px;
  }}
  blockquote {{
    margin: 7px 0;
    padding: 6px 10px;
    background: #f8fafc;
    border-left: 3.5px solid #2563eb;
    color: #334155;
  }}
  code {{
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    color: #6d28d9;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 9px 0;
    font-size: 8.0pt;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  th {{
    background: #1e40af;
    color: #ffffff;
    font-weight: 700;
    text-align: left;
    padding: 4.5px 6px;
    border: 1px solid #1e40af;
  }}
  td {{
    padding: 4px 6px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  hr {{
    border: 0;
    border-top: 1px solid #cbd5e1;
    margin: 10px 0;
  }}
  img {{
    display: block;
    max-width: 100%;
    max-height: 152mm;
    width: auto;
    height: auto;
    margin: 5px auto 4px auto;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  h2.section-break {{
    break-before: page;
    page-break-before: always;
  }}
  p:has(> img) {{
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .figure-pair {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    align-items: start;
    break-inside: avoid;
    page-break-inside: avoid;
    margin: 6px 0;
  }}
  .figure-card {{
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 5px;
    background: #ffffff;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .figure-card img {{
    margin: 0 auto 4px auto;
    border: none;
    max-height: 122mm;
  }}
  .figure-caption {{
    font-size: 7.9pt;
    color: #475569;
    text-align: center;
    line-height: 1.35;
  }}
  .page-break {{
    break-before: page;
    page-break-before: always;
  }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""

    html_tmp = pdf_path.with_suffix(".html")
    html_tmp.write_text(html_doc, encoding="utf-8")
    try:
        subprocess.run(
            [
                chrome_bin,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path.resolve()}",
                html_tmp.resolve().as_uri(),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    finally:
        if html_tmp.exists():
            html_tmp.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Visual x Text Cross-Grid figures and PDF report.")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("markdown/Phantich_18_12_26"),
    )
    parser.add_argument(
        "--markdown-name",
        default="Bao_cao_Visual_vs_Text_Retention_Cross_Pilot_N10.md",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=Path("results/visual_text_cross_replay_pilot/analysis/plots"),
    )
    parser.add_argument("--skip-pdf", action="store_true")
    args = parser.parse_args()

    figures_dir = args.report_dir / "figures"
    copied = copy_empirical_figures(args.plots_dir, figures_dir)
    mech_png = figures_dir / "fig0_inverse_symmetry_mechanism.png"
    generate_mechanism_diagram(mech_png)
    print(f"Copied {len(copied)} empirical plots and generated {mech_png}")

    if not args.skip_pdf:
        md_path = args.report_dir / args.markdown_name
        pdf_path = md_path.with_suffix(".pdf")
        render_markdown_to_pdf(md_path, pdf_path)
        print(f"Generated PDF: {pdf_path} ({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
