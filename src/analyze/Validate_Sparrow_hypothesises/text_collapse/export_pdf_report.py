#!/usr/bin/env python3
"""Export Bao_cao_Text_vs_Visual_Collapse_Threshold.md to a polished, offline A4 PDF via headless Chrome."""

from __future__ import annotations

import argparse
import html
from pathlib import Path
import re
import subprocess
import sys

import markdown


DEFAULT_INPUT = Path("markdown/24_12_26/Bao_cao_Text_vs_Visual_Collapse_Threshold.md")
DEFAULT_OUTPUT = Path("markdown/24_12_26/Bao_cao_Text_vs_Visual_Collapse_Threshold.pdf")

FLOWCHART_SVG = """
<div class="diagram-card">
  <svg viewBox="0 0 780 226" width="100%" xmlns="http://www.w3.org/2000/svg"
       style="font-family: 'Noto Sans', 'DejaVu Sans', sans-serif; display: block;">
    <defs>
      <marker id="arr-dark" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
      <marker id="arr-red" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#C0392B"/>
      </marker>
      <marker id="arr-green" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#009E73"/>
      </marker>
      <marker id="arr-blue" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#0072B2"/>
      </marker>
    </defs>

    <!-- Subtle background lane -->
    <rect x="2" y="2" width="776" height="222" rx="10" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>

    <!-- Group label for Target vs Draft -->
    <text x="186" y="12" font-size="9" font-weight="700" fill="#1E3A8A" letter-spacing="0.4">NHÁNH ĐỐI CHỨNG CHUẨN</text>
    <text x="186" y="114" font-size="9" font-weight="700" fill="#475569" letter-spacing="0.4">NHÁNH KIỂM CHỨNG</text>

    <!-- Node A: Full Context -->
    <rect x="10" y="79" width="140" height="68" rx="8" fill="#0F172A" stroke="#0F172A" stroke-width="1.2"/>
    <text x="80" y="108" text-anchor="middle" font-size="11.2" font-weight="700" fill="#FFFFFF">Ngữ cảnh đầy đủ</text>
    <text x="80" y="126" text-anchor="middle" font-size="10.0" fill="#CBD5E1">(tới 25K token)</text>

    <!-- Node B: Target Model -->
    <rect x="186" y="20" width="160" height="54" rx="8" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.5"/>
    <text x="266" y="43" text-anchor="middle" font-size="11.2" font-weight="700" fill="#1E3A8A">Mô hình chính</text>
    <text x="266" y="60" text-anchor="middle" font-size="9.8" fill="#1D4ED8">(luôn nhìn đủ)</text>

    <!-- Node C: Fixed Answer -->
    <rect x="374" y="20" width="228" height="54" rx="8" fill="#EEF2FF" stroke="#4F46E5" stroke-width="1.4"/>
    <text x="488" y="43" text-anchor="middle" font-size="11.2" font-weight="700" fill="#312E81">Câu trả lời chuẩn cố định</text>
    <text x="488" y="60" text-anchor="middle" font-size="9.6" fill="#4338CA">(dùng chung cho cả 3 phép thử)</text>

    <!-- Node D: Draft Model -->
    <rect x="186" y="124" width="140" height="62" rx="8" fill="#FFFFFF" stroke="#475569" stroke-width="1.5"/>
    <text x="256" y="151" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0F172A">Mô hình nháp</text>
    <text x="256" y="168" text-anchor="middle" font-size="9.8" fill="#475569">(3 cách xử lý)</text>

    <!-- Node E: Full 25K -->
    <rect x="374" y="88" width="228" height="36" rx="18" fill="#FEF2F2" stroke="#C0392B" stroke-width="1.5"/>
    <text x="488" y="110" text-anchor="middle" font-size="10.4" font-weight="700" fill="#991B1B">1. Giữ đủ 25K text cũ</text>

    <!-- Node F: Cut keep pos -->
    <rect x="374" y="136" width="228" height="36" rx="18" fill="#ECFDF5" stroke="#009E73" stroke-width="1.5"/>
    <text x="488" y="158" text-anchor="middle" font-size="10.4" font-weight="700" fill="#065F46">2. Cắt text cũ (giữ nguyên vị trí)</text>

    <!-- Node G: Cut reset pos -->
    <rect x="374" y="182" width="228" height="36" rx="18" fill="#EFF6FF" stroke="#0072B2" stroke-width="1.5"/>
    <text x="488" y="204" text-anchor="middle" font-size="10.4" font-weight="700" fill="#1E3A8A">3. Cắt text cũ (đánh lại vị trí từ 0)</text>

    <!-- Node H: Fair τ comparison -->
    <rect x="638" y="80" width="132" height="72" rx="8" fill="#0F172A" stroke="#1E3A8A" stroke-width="1.4"/>
    <text x="704" y="106" text-anchor="middle" font-size="10.8" font-weight="700" fill="#FFFFFF">Đo τ công bằng</text>
    <text x="704" y="123" text-anchor="middle" font-size="9.6" fill="#CBD5E1">trên cùng 1</text>
    <text x="704" y="137" text-anchor="middle" font-size="9.6" fill="#CBD5E1">câu trả lời</text>

    <!-- Connectors -->
    <path d="M 150 99 C 168 99, 166 47, 184 47" fill="none" stroke="#475569" stroke-width="1.5" marker-end="url(#arr-dark)"/>
    <path d="M 150 129 C 168 129, 166 155, 184 155" fill="none" stroke="#475569" stroke-width="1.5" marker-end="url(#arr-dark)"/>
    <line x1="346" y1="47" x2="371" y2="47" stroke="#475569" stroke-width="1.5" marker-end="url(#arr-dark)"/>

    <path d="M 326 142 C 348 142, 348 106, 371 106" fill="none" stroke="#C0392B" stroke-width="1.5" marker-end="url(#arr-red)"/>
    <line x1="326" y1="154" x2="371" y2="154" stroke="#009E73" stroke-width="1.5" marker-end="url(#arr-green)"/>
    <path d="M 326 168 C 348 168, 348 200, 371 200" fill="none" stroke="#0072B2" stroke-width="1.5" marker-end="url(#arr-blue)"/>

    <path d="M 602 47 C 620 47, 620 96, 635 96" fill="none" stroke="#475569" stroke-width="1.4" stroke-dasharray="4,3" marker-end="url(#arr-dark)"/>
    <path d="M 602 106 L 635 110" fill="none" stroke="#C0392B" stroke-width="1.4" marker-end="url(#arr-red)"/>
    <path d="M 602 154 L 635 124" fill="none" stroke="#009E73" stroke-width="1.4" marker-end="url(#arr-green)"/>
    <path d="M 602 200 C 620 200, 620 138, 635 138" fill="none" stroke="#0072B2" stroke-width="1.4" marker-end="url(#arr-blue)"/>
  </svg>
  <div class="fig-caption">Sơ đồ thiết kế công bằng: chỉ thay đổi ngữ cảnh đầu vào của mô hình nháp, giữ cố định mô hình chính và câu trả lời chuẩn. Ba màu đỏ / xanh lá / xanh dương khớp trực tiếp với ba cột trong Hình 3.</div>
</div>
"""

CSS = """
  @page {
    size: A4;
    margin: 15mm 13mm 16mm 13mm;
    @top-left {
      content: "Báo cáo Thực nghiệm · Mô hình nháp trên Text dài vs Visual dài";
      font-family: "Noto Sans", "DejaVu Sans", sans-serif;
      font-size: 7.3pt;
      color: #64748B;
      border-bottom: 0.6pt solid #CBD5E1;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }
    @top-center {
      content: "";
      border-bottom: 0.6pt solid #CBD5E1;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }
    @top-right {
      content: "VDFlash · 24/12/2026";
      font-family: "Noto Sans", "DejaVu Sans", sans-serif;
      font-size: 7.3pt;
      font-weight: 600;
      color: #475569;
      border-bottom: 0.6pt solid #CBD5E1;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }
    @bottom-left {
      content: "Tài liệu trình bày đồng tác giả · Nguồn dữ liệu đã kiểm chứng";
      font-family: "Noto Sans", "DejaVu Sans", sans-serif;
      font-size: 7.1pt;
      color: #94A3B8;
      border-top: 0.5pt solid #E2E8F0;
      padding-top: 3pt;
    }
    @bottom-center {
      content: "";
      border-top: 0.5pt solid #E2E8F0;
      padding-top: 3pt;
    }
    @bottom-right {
      content: "Trang " counter(page) " / " counter(pages);
      font-family: "Noto Sans", "DejaVu Sans", sans-serif;
      font-size: 7.4pt;
      font-weight: 600;
      color: #475569;
      border-top: 0.5pt solid #E2E8F0;
      padding-top: 3pt;
    }
  }

  @page :first {
    margin-top: 11mm;
    @top-left { content: none; border-bottom: none; }
    @top-center { content: none; border-bottom: none; }
    @top-right { content: none; border-bottom: none; }
  }

  * {
    box-sizing: border-box;
  }

  body {
    font-family: "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 8.95pt;
    line-height: 1.46;
    color: #1E293B;
    background: #FFFFFF;
    margin: 0;
    padding: 0;
  }

  /* Cover-style Hero Banner (Page 1) */
  .hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
    color: #FFFFFF;
    border-radius: 10px;
    padding: 15px 20px 13px 20px;
    margin-bottom: 10px;
    break-inside: avoid;
  }
  .hero-eyebrow {
    font-size: 7.5pt;
    font-weight: 700;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    color: #93C5FD;
    margin-bottom: 4px;
  }
  .hero-title {
    font-size: 16.0pt;
    font-weight: 800;
    line-height: 1.22;
    margin: 0 0 5px 0;
    color: #FFFFFF;
  }
  .hero-subtitle {
    font-size: 8.8pt;
    line-height: 1.38;
    color: #E2E8F0;
    margin: 0;
  }

  /* 4-Card KPI Strip */
  .kpi-grid {
    display: table;
    border-spacing: 7px 0;
    margin: 0 -7px 9px -7px;
    width: calc(100% + 14px);
    break-inside: avoid;
  }
  .kpi-card {
    display: table-cell;
    width: 25%;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #2563EB;
    border-radius: 7px;
    padding: 6.5px 9px;
    vertical-align: top;
  }
  .kpi-card.kpi-red { border-top-color: #C0392B; }
  .kpi-card.kpi-amber { border-top-color: #D97706; }
  .kpi-card.kpi-green { border-top-color: #059669; }
  .kpi-val {
    font-size: 12.6pt;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.2;
    margin-bottom: 2px;
  }
  .kpi-card.kpi-red .kpi-val { color: #991B1B; }
  .kpi-card.kpi-amber .kpi-val { color: #92400E; }
  .kpi-card.kpi-green .kpi-val { color: #065F46; }
  .kpi-label {
    font-size: 7.4pt;
    color: #475569;
    line-height: 1.3;
  }

  /* Executive Context Box */
  .exec-box {
    background: #EFF6FF;
    border-left: 4px solid #2563EB;
    border-radius: 0 7px 7px 0;
    padding: 7.5px 12px;
    margin: 0 0 9px 0;
    font-size: 8.35pt;
    line-height: 1.42;
    color: #1E293B;
    break-inside: avoid;
  }
  .exec-box p {
    margin: 0 0 3px 0;
    text-align: left;
  }
  .exec-box p:last-child {
    margin-bottom: 0;
  }
  .exec-box a {
    color: #1D4ED8;
    text-decoration: none;
    font-weight: 600;
  }

  /* Headings */
  h2 {
    font-size: 11.9pt;
    font-weight: 800;
    color: #0F172A;
    border-bottom: 1.8px solid #1E3A8A;
    padding-bottom: 3.5px;
    margin: 12px 0 6.5px 0;
    break-after: avoid;
    page-break-after: avoid;
  }
  h2.section-break {
    break-before: page;
    page-break-before: always;
    margin-top: 0;
  }
  h2.appendix-heading {
    break-before: page;
    page-break-before: always;
    margin-top: 0;
  }
  h3 {
    font-size: 9.7pt;
    font-weight: 700;
    color: #1E3A8A;
    margin: 8.5px 0 4px 0;
    break-after: avoid;
    page-break-after: avoid;
  }

  p {
    margin: 0 0 6.5px 0;
    text-align: left;
  }
  ul, ol {
    margin: 0 0 7px 0;
    padding-left: 18px;
  }
  li {
    margin-bottom: 3.2px;
  }
  li > ul, li > ol {
    margin-top: 2px;
    margin-bottom: 3px;
  }

  strong {
    color: #0F172A;
  }
  a {
    color: #1D4ED8;
    text-decoration: none;
  }

  code {
    font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
    font-size: 8.1pt;
    background: #F1F5F9;
    color: #0F172A;
    padding: 0.8px 3.5px;
    border-radius: 3px;
  }

  /* Takeaway Callout */
  blockquote.takeaway {
    background: #ECFDF5;
    border-left: 4px solid #059669;
    border-radius: 0 7px 7px 0;
    padding: 8px 13px;
    margin: 8px 0 11px 0;
    font-size: 8.85pt;
    line-height: 1.46;
    color: #064E3B;
    break-inside: avoid;
  }
  blockquote.takeaway p {
    margin: 0;
  }
  blockquote.takeaway strong {
    color: #065F46;
  }
  blockquote.takeaway code {
    background: #D1FAE5;
    color: #064E3B;
  }

  blockquote {
    background: #F8FAFC;
    border-left: 3.5px solid #64748B;
    border-radius: 0 6px 6px 0;
    padding: 7px 12px;
    margin: 8px 0;
    font-size: 8.8pt;
    break-inside: avoid;
  }

  /* Clean Academic Tables */
  table {
    border-collapse: collapse;
    width: 100%;
    margin: 7px 0 10px 0;
    font-size: 8.1pt;
    line-height: 1.32;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  thead {
    display: table-header-group;
  }
  tr {
    break-inside: avoid;
    page-break-inside: avoid;
  }
  th {
    background: #EFF6FF;
    color: #1E3A8A;
    font-weight: 700;
    padding: 5px 6px;
    border-top: 1.4px solid #1E3A8A;
    border-bottom: 1.2px solid #93C5FD;
    text-align: left;
  }
  td {
    padding: 3.8px 5.5px;
    border-bottom: 0.7px solid #E2E8F0;
    vertical-align: top;
  }
  td:first-child {
    white-space: nowrap;
  }
  table.wrap-first td:first-child {
    white-space: normal;
  }
  tbody tr:nth-child(even) td {
    background: #F8FAFC;
  }
  tbody tr:last-child td {
    border-bottom: 1.2px solid #94A3B8;
  }
  th code, td code {
    font-size: 7.7pt;
    padding: 0.5px 2.5px;
    background: #EEF2F6;
  }

  /* Figures & SVG Diagrams */
  figure.fig-card {
    margin: 7px 0 9px 0;
    padding: 6px 6px 5px 6px;
    background: #FFFFFF;
    border: 0.9px solid #CBD5E1;
    border-radius: 7px;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  figure.fig-card img {
    display: block;
    margin: 0 auto;
    max-width: 100%;
    max-height: 104mm;
    width: auto;
    height: auto;
    object-fit: contain;
  }
  figure.fig-card.fig-wide img {
    max-height: 92mm;
  }
  figcaption, .fig-caption {
    font-size: 7.8pt;
    color: #475569;
    font-style: italic;
    margin-top: 4px;
    line-height: 1.32;
    text-align: center;
  }

  .diagram-card {
    margin: 6px 0 8px 0;
    padding: 5px 5px 4px 5px;
    background: #FFFFFF;
    border: 0.9px solid #CBD5E1;
    border-radius: 7px;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .diagram-card svg {
    max-width: 96%;
    margin: 0 auto;
  }

  hr {
    border: 0;
    height: 0.8px;
    background: #E2E8F0;
    margin: 12px 0;
  }

  /* Avoid extra page breaks or tiny trailing rules */
  .compact-note {
    font-size: 8.2pt;
    color: #475569;
  }
"""


def _extract_header_and_body(raw_md: str) -> tuple[str, str, str]:
    """Split '# Title', opening executive blockquote, and remainder markdown."""
    lines = raw_md.splitlines()
    title = ""
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and lines[i].startswith("# "):
        title = lines[i][2:].strip()
        i += 1
    while i < len(lines) and not lines[i].strip():
        i += 1

    quote_lines: list[str] = []
    while i < len(lines) and lines[i].startswith(">"):
        quote_lines.append(lines[i][1:].lstrip())
        i += 1
    while i < len(lines) and (not lines[i].strip() or lines[i].strip() == "---"):
        i += 1

    exec_md = "\n".join(quote_lines).strip()
    body_md = "\n".join(lines[i:]).strip()
    return title, exec_md, body_md


def _normalize_lists(md_text: str) -> str:
    """Ensure blank line before top-level and nested lists so Python-Markdown never folds them inline."""
    out: list[str] = []
    list_re = re.compile(r"^(\s*)(?:[-*]|\d+\.)\s+")
    in_fence = False
    for line in md_text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        m_curr = list_re.match(line)
        if m_curr and out:
            prev = out[-1]
            m_prev = list_re.match(prev)
            if prev.strip() and not m_prev:
                out.append("")
            elif m_prev and len(m_curr.group(1)) > len(m_prev.group(1)):
                # Nested list right after parent item: Python-Markdown needs a blank line & 4-space indent
                out.append("")
        if m_curr and m_curr.group(1) == "  ":
            line = "    " + line[2:]
        out.append(line)
    return "\n".join(out)


def _build_html(md_path: Path) -> str:
    raw_md = md_path.read_text(encoding="utf-8")
    title, exec_md, body_md = _extract_header_and_body(raw_md)

    # Convert opening executive blockquote cleanly to HTML
    exec_html = markdown.markdown(exec_md, extensions=["sane_lists"])

    # Replace fenced ```mermaid blocks with crisp inline SVG placeholder
    mermaid_token = "MERMAID_SVG_PLACEHOLDER_0"
    body_md = re.sub(
        r"```mermaid\s*\n.*?\n```",
        mermaid_token,
        body_md,
        flags=re.DOTALL,
    )

    # Ensure lists immediately after text/bold-colon lines render as real HTML lists
    body_md = _normalize_lists(body_md)

    # Convert Markdown images to semantic <figure> cards with absolute file:// URLs
    def _replace_img(match: re.Match[str]) -> str:
        alt = match.group(1).strip()
        src = match.group(2).strip()
        if not src.startswith(("http://", "https://", "file://", "/")):
            abs_img = (md_path.parent / src).resolve()
            src = f"file://{abs_img}"
        cls = "fig-card fig-wide" if ("fig3_" in src or "fig4_" in src) else "fig-card"
        esc_alt = html.escape(alt, quote=True)
        return (
            f'<figure class="{cls}">'
            f'<img src="{src}" alt="{esc_alt}"/>'
            f"<figcaption>{html.escape(alt)}</figcaption>"
            f"</figure>"
        )

    body_md = re.sub(r"!\[(.*?)\]\((.*?)\)", _replace_img, body_md)

    # Render main body Markdown -> HTML (no global nl2br to keep paragraphs/tables clean)
    body_html = markdown.markdown(
        body_md,
        extensions=["tables", "fenced_code", "sane_lists"],
    )

    # Restore inline SVG diagram (unwrap <p>...</p> if markdown wrapped it)
    body_html = body_html.replace(f"<p>{mermaid_token}</p>", FLOWCHART_SVG)
    body_html = body_html.replace(mermaid_token, FLOWCHART_SVG)

    # Style conclusion blockquotes (> **Kết luận ...:**) as emerald takeaway cards
    body_html = re.sub(
        r"<blockquote>(\s*<p><strong>Kết luận)",
        r'<blockquote class="takeaway">\1',
        body_html,
    )

    # Allow wrapping on descriptive first columns (scenario tables, not model tables)
    body_html = re.sub(
        r"<table>(\s*<thead>\s*<tr>\s*<th>(?:Vị trí phần text dài|Tên gọi trong báo cáo)</th>)",
        r'<table class="wrap-first">\1',
        body_html,
    )

    # Clean chapter breaks: Phần 2, 3, 4 start fresh so figure + caption + table stay together
    body_html = re.sub(
        r"<h2>(Phần [234]\b.*?)</h2>",
        r'<h2 class="section-break">\1</h2>',
        body_html,
    )
    # Keep "Cách đọc Hình 4:" paragraph attached to Hình 4
    body_html = re.sub(
        r"<p>(<strong>Cách đọc Hình 4:)",
        r'<p style="break-after: avoid; page-break-after: avoid;">\1',
        body_html,
    )
    body_html = re.sub(
        r"<h2>(Phụ lục Kỹ thuật.*?)</h2>",
        r'<h2 class="appendix-heading">\1</h2>',
        body_html,
    )

    # Strip horizontal rules immediately before h2 headings (keeps pages airy and avoids orphan dividers)
    body_html = re.sub(r"<hr\s*/?>\s*(<h2\b)", r"\1", body_html)

    # Wrap inline file:// source paths in clickable labels without overflowing
    hero_html = f"""
    <div class="hero-banner">
      <div class="hero-eyebrow">Báo cáo Nghiên cứu · VDFlash · 24/12/2026 · Dành cho Đồng tác giả</div>
      <h1 class="hero-title">{html.escape(title)}</h1>
      <p class="hero-subtitle">Kiểm chứng trên 6 mô hình nháp (DFlash &amp; MSD, Target 3B &amp; 7B) · So sánh trực tiếp Visual dài vs Text dài (tới 25,000 token)</p>
    </div>
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-val">6 / 6 mô hình</div>
        <div class="kpi-label">Đều sụp đổ τ mạnh trên text dài (cả đầu vào lẫn sinh ra)</div>
      </div>
      <div class="kpi-card kpi-red">
        <div class="kpi-val">-59% → -90%</div>
        <div class="kpi-label">Mức giảm τ khi tăng độ dài text từ 400 → 25K token</div>
      </div>
      <div class="kpi-card kpi-amber">
        <div class="kpi-val">79% – 94%</div>
        <div class="kpi-label">% Attention bị text cũ hút mất tại mốc 25K token</div>
      </div>
      <div class="kpi-card kpi-green">
        <div class="kpi-val">97% – 101%</div>
        <div class="kpi-label">Hồi phục τ bằng phạt nhẹ chú ý (DFlash &amp; MSD-d3/d5)</div>
      </div>
    </div>
    <div class="exec-box">
      {exec_html}
    </div>
    """

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>{CSS}</style>
</head>
<body>
{hero_html}
{body_html}
</body>
</html>
"""


def export_pdf(md_path: Path, pdf_path: Path) -> None:
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown report not found: {md_path}")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_content = _build_html(md_path)
    tmp_html = pdf_path.with_suffix(".temp.html")
    tmp_html.write_text(html_content, encoding="utf-8")
    try:
        cmd = [
            "google-chrome",
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            "--allow-file-access-from-files",
            "--virtual-time-budget=5000",
            f"--print-to-pdf={pdf_path.resolve()}",
            f"file://{tmp_html.resolve()}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"google-chrome failed ({res.returncode}):\n{res.stderr}")
        if not pdf_path.exists() or pdf_path.stat().st_size == 0:
            raise RuntimeError(f"PDF output missing or empty: {pdf_path}")
    finally:
        if tmp_html.exists():
            tmp_html.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Markdown report to polished A4 PDF.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Source Markdown report path")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Destination PDF path")
    args = parser.parse_args()

    export_pdf(args.input.resolve(), args.output.resolve())
    size_kb = args.output.resolve().stat().st_size / 1024.0
    print(f"[export_pdf_report] Wrote {args.output.resolve()} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
