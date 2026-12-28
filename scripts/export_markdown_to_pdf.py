#!/usr/bin/env python3
"""Export Markdown research reports to polished, offline A4 PDFs with MathJax and inline SVG diagrams."""

from __future__ import annotations

import argparse
import html
from pathlib import Path
import re
import subprocess
import sys

import markdown


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MATHJAX = REPO_ROOT / "scripts/assets/tex-chtml-full.js"

# Self-contained SVG replacement for the 4-pillar sprint Mermaid diagram in Tong_hop_Ket_qua_Nghien_cuu_Sprint.md
FOUR_PILLAR_SVG = """
<div class="diagram-card">
  <svg viewBox="0 0 820 318" width="100%" xmlns="http://www.w3.org/2000/svg"
       style="font-family: 'Noto Sans', 'DejaVu Sans', sans-serif; display: block;">
    <defs>
      <marker id="arr-slate" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
      <marker id="arr-blue" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#1E3A8A"/>
      </marker>
      <marker id="arr-green" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
      </marker>
    </defs>

    <!-- Soft backdrop -->
    <rect x="2" y="2" width="816" height="314" rx="10" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>

    <!-- Row 1: Q0 -->
    <rect x="195" y="16" width="430" height="44" rx="8" fill="#0F172A" stroke="#0F172A" stroke-width="1.2"/>
    <text x="410" y="34" text-anchor="middle" font-size="10.8" font-weight="700" fill="#93C5FD">HIỆN TƯỢNG BAN ĐẦU</text>
    <text x="410" y="50" text-anchor="middle" font-size="10.4" font-weight="600" fill="#FFFFFF">τ sụp mạnh khi ngữ cảnh video dài (3K → 25K token)</text>

    <!-- Row 2: P1 -->
    <rect x="165" y="80" width="490" height="44" rx="8" fill="#EFF6FF" stroke="#1E3A8A" stroke-width="1.5"/>
    <text x="410" y="98" text-anchor="middle" font-size="10.4" font-weight="700" fill="#1E3A8A">Trụ cột 1 · Softmax Dilution qua khóa K &amp; Logit Debiasing</text>
    <text x="410" y="114" text-anchor="middle" font-size="9.5" fill="#1E40AF">Constant &amp; Entropy-Gated Δb xuyên 6 mô hình (DFlash &amp; MSD, 3B &amp; 7B)</text>

    <!-- Row 3: P2, P3, P4 -->
    <rect x="18" y="148" width="246" height="52" rx="8" fill="#FFFFFF" stroke="#1E3A8A" stroke-width="1.3"/>
    <text x="141" y="167" text-anchor="middle" font-size="9.9" font-weight="700" fill="#0F172A">Trụ cột 2 · Giá trị Visual Token</text>
    <text x="141" y="182" text-anchor="middle" font-size="9.0" fill="#475569">Visual token có mang thông tin hữu ích?</text>
    <text x="141" y="194" text-anchor="middle" font-size="8.6" font-weight="600" fill="#1D4ED8">(6 nhóm bằng chứng · đuôi nặng Top20_dt)</text>

    <rect x="287" y="148" width="246" height="52" rx="8" fill="#FFFFFF" stroke="#1E3A8A" stroke-width="1.3"/>
    <text x="410" y="167" text-anchor="middle" font-size="9.9" font-weight="700" fill="#0F172A">Trụ cột 3 · Text dài vs Visual dài</text>
    <text x="410" y="182" text-anchor="middle" font-size="9.0" fill="#475569">Lỗi riêng của Visual hay quy luật chung?</text>
    <text x="410" y="194" text-anchor="middle" font-size="8.6" font-weight="600" fill="#1D4ED8">(Prefill &amp; Generated 25K · 6 mô hình)</text>

    <rect x="556" y="148" width="246" height="52" rx="8" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.3"/>
    <text x="679" y="167" text-anchor="middle" font-size="9.9" font-weight="700" fill="#1E3A8A">Trụ cột 4 · Huấn luyện Video Phase-2</text>
    <text x="679" y="182" text-anchor="middle" font-size="9.0" fill="#475569">Chẩn đoán MSD 1L / 3L / 5L (ep 20)</text>
    <text x="679" y="194" text-anchor="middle" font-size="8.6" font-weight="600" fill="#1E40AF">(1,593 video · 15,600 ca Shared-AR)</text>

    <!-- Row 4: C (Convergence) -->
    <rect x="280" y="218" width="260" height="32" rx="16" fill="#1E3A8A" stroke="#0F172A" stroke-width="1.1"/>
    <text x="410" y="238" text-anchor="middle" font-size="10.2" font-weight="700" fill="#FFFFFF">Hội tụ nguyên lý thiết kế</text>

    <!-- Row 5: D1 & D2 -->
    <rect x="44" y="268" width="346" height="38" rx="8" fill="#ECFDF5" stroke="#059669" stroke-width="1.4"/>
    <text x="217" y="284" text-anchor="middle" font-size="9.5" font-weight="700" fill="#065F46">Khử dilution có chọn lọc</text>
    <text x="217" y="298" text-anchor="middle" font-size="8.8" fill="#047857">(Entropy-Gated / Content Gating) để bảo toàn tín hiệu</text>

    <rect x="430" y="268" width="346" height="38" rx="8" fill="#ECFDF5" stroke="#059669" stroke-width="1.4"/>
    <text x="603" y="284" text-anchor="middle" font-size="9.5" font-weight="700" fill="#065F46">Bounded-K / Ret10 / Cut bắt buộc trên GPU thực</text>
    <text x="603" y="298" text-anchor="middle" font-size="8.8" fill="#047857">để giữ Draft KV &amp; compute O(1), đạt ESR &gt; 1.0× </text>

    <!-- Arrows -->
    <line x1="410" y1="60" x2="410" y2="78" stroke="#475569" stroke-width="1.5" marker-end="url(#arr-slate)"/>

    <!-- P1 -> P2 and P3 -->
    <path d="M 330 124 C 330 136, 141 132, 141 146" fill="none" stroke="#1E3A8A" stroke-width="1.4" marker-end="url(#arr-blue)"/>
    <line x1="410" y1="124" x2="410" y2="146" stroke="#1E3A8A" stroke-width="1.4" marker-end="url(#arr-blue)"/>

    <!-- P2, P3, P4 -> C -->
    <path d="M 141 200 C 141 218, 250 234, 278 234" fill="none" stroke="#475569" stroke-width="1.4" marker-end="url(#arr-slate)"/>
    <line x1="410" y1="200" x2="410" y2="216" stroke="#475569" stroke-width="1.4" marker-end="url(#arr-slate)"/>
    <path d="M 679 200 C 679 218, 570 234, 542 234" fill="none" stroke="#475569" stroke-width="1.4" marker-end="url(#arr-slate)"/>

    <!-- C -> D1 and D2 -->
    <path d="M 340 250 C 340 260, 217 256, 217 266" fill="none" stroke="#059669" stroke-width="1.5" marker-end="url(#arr-green)"/>
    <path d="M 480 250 C 480 260, 603 256, 603 266" fill="none" stroke="#059669" stroke-width="1.5" marker-end="url(#arr-green)"/>
  </svg>
  <div class="fig-caption">Sơ đồ mạch câu hỏi nghiên cứu 4 trụ cột trong Sprint 23–28/12/2026 và sự hội tụ về nguyên lý thiết kế hệ thống.</div>
</div>
"""

CSS = """
  @page {
    size: A4;
    margin: 14mm 11mm 15mm 11mm;
    @top-left {
      content: "__HEADER_TITLE__";
      font-family: "Noto Sans", "DejaVu Sans", sans-serif;
      font-size: 7.0pt;
      color: #64748B;
      border-bottom: 0.6pt solid #CBD5E1;
      padding-bottom: 2.5pt;
      margin-bottom: 5pt;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 140mm;
    }
    @top-center {
      content: "";
      border-bottom: 0.6pt solid #CBD5E1;
      padding-bottom: 2.5pt;
      margin-bottom: 5pt;
    }
    @top-right {
      content: "VDFlash · 28/12/2026";
      font-family: "Noto Sans", "DejaVu Sans", sans-serif;
      font-size: 7.0pt;
      font-weight: 600;
      color: #475569;
      border-bottom: 0.6pt solid #CBD5E1;
      padding-bottom: 2.5pt;
      margin-bottom: 5pt;
      white-space: nowrap;
    }
    @bottom-left {
      content: "Báo cáo nghiên cứu nội bộ · markdown/28_12_26";
      font-family: "Noto Sans", "DejaVu Sans", sans-serif;
      font-size: 6.9pt;
      color: #94A3B8;
      border-top: 0.5pt solid #E2E8F0;
      padding-top: 2.5pt;
    }
    @bottom-center {
      content: "";
      border-top: 0.5pt solid #E2E8F0;
      padding-top: 2.5pt;
    }
    @bottom-right {
      content: "Trang " counter(page) " / " counter(pages);
      font-family: "Noto Sans", "DejaVu Sans", sans-serif;
      font-size: 7.2pt;
      font-weight: 600;
      color: #475569;
      border-top: 0.5pt solid #E2E8F0;
      padding-top: 2.5pt;
    }
  }

  @page :first {
    margin-top: 10mm;
    @top-left { content: none; border-bottom: none; }
    @top-center { content: none; border-bottom: none; }
    @top-right { content: none; border-bottom: none; }
  }

  * {
    box-sizing: border-box;
  }

  body {
    font-family: "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 8.65pt;
    line-height: 1.44;
    color: #1E293B;
    background: #FFFFFF;
    margin: 0;
    padding: 0;
  }

  /* Hero Banner */
  .hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
    color: #FFFFFF;
    border-radius: 9px;
    padding: 14px 18px 13px 18px;
    margin-bottom: 9px;
    break-inside: avoid;
  }
  .hero-eyebrow {
    font-size: 7.2pt;
    font-weight: 700;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    color: #93C5FD;
    margin-bottom: 4px;
  }
  .hero-title {
    font-size: 14.8pt;
    font-weight: 800;
    line-height: 1.24;
    margin: 0;
    color: #FFFFFF;
  }

  /* Opening Metadata Box */
  .exec-box {
    background: #EFF6FF;
    border-left: 4px solid #2563EB;
    border-radius: 0 7px 7px 0;
    padding: 7.5px 12px;
    margin: 0 0 11px 0;
    font-size: 8.0pt;
    line-height: 1.40;
    color: #1E293B;
    break-inside: avoid;
  }
  .exec-box p {
    margin: 0 0 3px 0;
    text-align: left;
    overflow-wrap: anywhere;
  }
  .exec-box p:last-child {
    margin-bottom: 0;
  }
  .exec-box ul {
    margin: 2px 0 2px 0;
    padding-left: 16px;
  }
  .exec-box li {
    margin-bottom: 1.8px;
    overflow-wrap: anywhere;
  }
  .exec-box a {
    color: #1D4ED8;
    text-decoration: none;
    font-weight: 600;
  }

  /* Headings */
  h2 {
    font-size: 11.4pt;
    font-weight: 800;
    color: #0F172A;
    border-bottom: 1.7px solid #1E3A8A;
    padding-bottom: 3px;
    margin: 13px 0 6.5px 0;
    break-after: avoid;
    page-break-after: avoid;
  }
  h3 {
    font-size: 9.5pt;
    font-weight: 700;
    color: #1E3A8A;
    margin: 9.5px 0 4px 0;
    break-after: avoid;
    page-break-after: avoid;
  }
  h4 {
    font-size: 8.75pt;
    font-weight: 700;
    color: #334155;
    margin: 7.5px 0 3px 0;
    break-after: avoid;
    page-break-after: avoid;
  }

  p {
    margin: 0 0 5.5px 0;
    text-align: left;
    overflow-wrap: break-word;
  }
  ul, ol {
    margin: 0 0 6.5px 0;
    padding-left: 17px;
  }
  li {
    margin-bottom: 2.8px;
    overflow-wrap: break-word;
  }
  li > ul, li > ol {
    margin-top: 2px;
    margin-bottom: 2px;
  }

  strong {
    color: #0F172A;
  }
  a {
    color: #1D4ED8;
    text-decoration: none;
    overflow-wrap: anywhere;
  }

  code {
    font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
    font-size: 0.87em;
    background: #F1F5F9;
    color: #0F172A;
    padding: 0.6px 2.8px;
    border-radius: 3px;
    overflow-wrap: anywhere;
  }
  pre {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 7.6pt;
    line-height: 1.38;
    white-space: pre-wrap;
    word-break: break-word;
    break-inside: avoid;
    margin: 7px 0 9px 0;
  }
  pre code {
    background: transparent;
    padding: 0;
    font-size: inherit;
  }

  blockquote {
    background: #ECFDF5;
    border-left: 3.5px solid #059669;
    border-radius: 0 6px 6px 0;
    padding: 6.5px 11px;
    margin: 7px 0 9px 0;
    font-size: 8.3pt;
    line-height: 1.40;
    color: #064E3B;
    break-inside: avoid;
  }
  blockquote p {
    margin: 0;
  }
  blockquote strong {
    color: #065F46;
  }

  /* Tables: NO break-inside: avoid on whole table so long tables paginate cleanly */
  table {
    border-collapse: collapse;
    width: 100%;
    table-layout: auto;
    margin: 6px 0 9px 0;
    font-size: 7.35pt;
    line-height: 1.28;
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
    padding: 3.8px 4.5px;
    border-top: 1.3px solid #1E3A8A;
    border-bottom: 1.1px solid #93C5FD;
    border-left: 0.4px solid #E2E8F0;
    border-right: 0.4px solid #E2E8F0;
    text-align: left;
    vertical-align: bottom;
    overflow-wrap: break-word;
  }
  td {
    padding: 3.0px 4.2px;
    border-bottom: 0.6px solid #E2E8F0;
    border-left: 0.4px solid #F1F5F9;
    border-right: 0.4px solid #F1F5F9;
    vertical-align: top;
    overflow-wrap: break-word;
  }
  tbody tr:nth-child(even) td {
    background: #F8FAFC;
  }
  tbody tr:last-child td {
    border-bottom: 1.2px solid #94A3B8;
  }
  th code, td code {
    font-size: 0.90em;
    padding: 0.3px 1.8px;
    background: #EEF2F6;
    overflow-wrap: break-word;
    word-break: break-word;
  }

  /* Compact styling for wide tables (>= 8 columns) */
  table.wide-table {
    font-size: 6.35pt;
    line-height: 1.24;
    table-layout: fixed;
    width: 100%;
  }
  table.wide-table th {
    padding: 2.8px 2.8px;
    overflow-wrap: anywhere;
    word-break: break-word;
  }
  table.wide-table td {
    padding: 2.3px 2.6px;
    overflow-wrap: anywhere;
    word-break: break-word;
  }
  table.wide-table th code, table.wide-table td code {
    font-size: 0.92em;
    padding: 0.1px 1.2px;
    background: transparent;
    overflow-wrap: anywhere;
  }

  /* MathJax spacing */
  mjx-container {
    font-size: 96% !important;
  }
  .math-block {
    margin: 7px 0 8px 0;
    padding: 5px 8px;
    background: #F8FAFC;
    border: 0.6px solid #E2E8F0;
    border-radius: 5px;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
    overflow-x: hidden;
  }
  .math-block mjx-container {
    margin: 0 !important;
    font-size: 96% !important;
  }

  /* Inline SVG Diagrams & Figures */
  .diagram-card {
    margin: 6px 0 10px 0;
    padding: 6px 6px 5px 6px;
    background: #FFFFFF;
    border: 0.9px solid #CBD5E1;
    border-radius: 7px;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .fig-caption {
    font-size: 7.4pt;
    color: #475569;
    font-style: italic;
    margin-top: 4px;
    line-height: 1.3;
    text-align: center;
  }
  figure.fig-card {
    margin: 7px 0 9px 0;
    padding: 5px;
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
    max-height: 105mm;
    width: auto;
    height: auto;
    object-fit: contain;
  }

  hr {
    border: 0;
    height: 0.7px;
    background: #E2E8F0;
    margin: 10px 0;
  }
"""


def _extract_header_and_body(raw_md: str) -> tuple[str, str, str]:
    """Split '# Title', opening metadata blockquote, and remainder markdown."""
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
            elif m_prev and len(m_curr.group(1)) != len(m_prev.group(1)):
                out.append("")
        if m_curr and m_curr.group(1) == "  ":
            line = "    " + line[2:]
        out.append(line)
    return "\n".join(out)


def _protect_and_render_markdown(md_text: str, md_dir: Path) -> str:
    """Protect code and LaTeX math before Python-Markdown parsing, then restore safely."""
    mermaid_svgs: list[str] = []

    def _replace_mermaid(match: re.Match[str]) -> str:
        block = match.group(0)
        token = f"MERMAIDSVGPH{len(mermaid_svgs)}ENDPH"
        if "Trụ cột 1" in block and "Trụ cột 4" in block:
            mermaid_svgs.append(FOUR_PILLAR_SVG)
        else:
            escaped = html.escape(match.group(1).strip())
            mermaid_svgs.append(f"<pre><code>{escaped}</code></pre>")
        return f"\n\n{token}\n\n"

    text = re.sub(r"```mermaid\s*\n(.*?)```", _replace_mermaid, md_text, flags=re.DOTALL)

    # Protect fenced code blocks first
    fenced_blocks: list[str] = []

    def _save_fenced(match: re.Match[str]) -> str:
        token = f"FENCEDCODEPH{len(fenced_blocks)}ENDPH"
        fenced_blocks.append(match.group(0))
        return f"\n\n{token}\n\n"

    text = re.sub(r"```.*?```", _save_fenced, text, flags=re.DOTALL)

    # Protect inline code spans before math matching so `$` inside backticks is untouched
    inline_codes: list[str] = []

    def _save_inline_code(match: re.Match[str]) -> str:
        token = f"INLINECODEPH{len(inline_codes)}ENDPH"
        inline_codes.append(match.group(0))
        return token

    text = re.sub(r"`[^`\n]+`", _save_inline_code, text)

    # Normalize list spacing outside fenced blocks (already replaced by placeholders)
    text = _normalize_lists(text)

    # Convert relative images into <figure> cards
    def _replace_img(match: re.Match[str]) -> str:
        alt = match.group(1).strip()
        src = match.group(2).strip()
        if not src.startswith(("http://", "https://", "file://", "/")):
            abs_img = (md_dir / src).resolve()
            src = f"file://{abs_img}"
        esc_alt = html.escape(alt, quote=True)
        return (
            f'<figure class="fig-card">'
            f'<img src="{src}" alt="{esc_alt}"/>'
            f"<figcaption>{html.escape(alt)}</figcaption>"
            f"</figure>"
        )

    text = re.sub(r"!\[(.*?)\]\((.*?)\)", _replace_img, text)

    # Protect display math $$...$$
    display_maths: list[str] = []

    def _save_display_math(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        token = f"DISPLAYMATHPH{len(display_maths)}ENDPH"
        display_maths.append(inner)
        return f"\n\n{token}\n\n"

    text = re.sub(r"\$\$(.*?)\$\$", _save_display_math, text, flags=re.DOTALL)

    # Protect inline math $...$ (single-line, avoid lone currency spaces)
    inline_maths: list[str] = []

    def _save_inline_math(match: re.Match[str]) -> str:
        inner = match.group(1)
        token = f"INLINEMATHPH{len(inline_maths)}ENDPH"
        inline_maths.append(inner)
        return token

    text = re.sub(r"(?<!\\)\$(?!\s)([^\$\n]+?)(?<!\s)(?<!\\)\$", _save_inline_math, text)

    # Restore inline code right before markdown rendering (safe from math regex now)
    for idx, code_str in enumerate(inline_codes):
        text = text.replace(f"INLINECODEPH{idx}ENDPH", code_str)

    # Render Markdown -> HTML
    html_body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists"],
    )

    # Restore fenced code blocks rendered individually
    for idx, fenced_str in enumerate(fenced_blocks):
        rendered_code = markdown.markdown(fenced_str, extensions=["fenced_code"])
        token = f"FENCEDCODEPH{idx}ENDPH"
        html_body = html_body.replace(f"<p>{token}</p>", rendered_code)
        html_body = html_body.replace(token, rendered_code)

    # Restore inline math with HTML-escaped &, <, > so browser parser preserves equations for MathJax
    for idx, inner in enumerate(inline_maths):
        safe_math = f"${html.escape(inner, quote=False)}$"
        html_body = html_body.replace(f"INLINEMATHPH{idx}ENDPH", safe_math)

    # Restore display math wrapped in .math-block
    for idx, inner in enumerate(display_maths):
        safe_math = f'<div class="math-block">$${html.escape(inner, quote=False)}$$</div>'
        token = f"DISPLAYMATHPH{idx}ENDPH"
        html_body = html_body.replace(f"<p>{token}</p>", safe_math)
        html_body = html_body.replace(token, safe_math)

    # Restore inline SVG diagrams
    for idx, svg_html in enumerate(mermaid_svgs):
        token = f"MERMAIDSVGPH{idx}ENDPH"
        html_body = html_body.replace(f"<p>{token}</p>", svg_html)
        html_body = html_body.replace(token, svg_html)

    # Tag wide tables (>= 8 columns) for compact A4 fit
    def _tag_wide_table(match: re.Match[str]) -> str:
        table_html = match.group(0)
        thead_match = re.search(r"<thead>(.*?)</thead>", table_html, flags=re.DOTALL)
        if thead_match:
            n_cols = len(re.findall(r"<th\b", thead_match.group(1)))
            if n_cols >= 8:
                return table_html.replace("<table>", '<table class="wide-table">', 1)
        return table_html

    html_body = re.sub(r"<table>.*?</table>", _tag_wide_table, html_body, flags=re.DOTALL)

    # Drop orphan horizontal rules right before h2
    html_body = re.sub(r"<hr\s*/?>\s*(<h2\b)", r"\1", html_body)

    return html_body


def _build_html(md_path: Path, mathjax_path: Path) -> str:
    raw_md = md_path.read_text(encoding="utf-8")
    title, exec_md, body_md = _extract_header_and_body(raw_md)
    # Strip raw LaTeX delimiters from the plain-CSS @top-left running header
    plain_title = re.sub(r"\$([^$]+)\$", r"\1", title)
    header_title = plain_title.replace("\\", "\\\\").replace('"', '\\"')
    if len(header_title) > 78:
        header_title = header_title[:75].rstrip() + "..."

    # Separate adjacent bold metadata labels when source markdown omits line breaks
    if exec_md:
        exec_md = exec_md.replace("23/12/2026**Trạng thái bằng chứng:**", "23/12/2026\n\n**Trạng thái bằng chứng:**")
        exec_md = exec_md.replace(").**Nguồn dữ liệu gốc:**", ").\n\n**Nguồn dữ liệu gốc:**")
    exec_html = _protect_and_render_markdown(exec_md, md_path.parent) if exec_md else ""
    body_html = _protect_and_render_markdown(body_md, md_path.parent)

    exec_section = f'<div class="exec-box">{exec_html}</div>' if exec_html else ""
    css = CSS.replace("__HEADER_TITLE__", header_title)

    # Render title itself with MathJax support just in case, escape HTML chars
    title_html = html.escape(title, quote=False)

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>{html.escape(title, quote=True)}</title>
<style>{css}</style>
<script>
window.MathJax = {{
  tex: {{
    inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
    displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']]
  }},
  chtml: {{
    scale: 0.96
  }},
  options: {{
    skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
  }}
}};
</script>
<script type="text/javascript" id="MathJax-script" src="file://{mathjax_path.resolve()}"></script>
</head>
<body>
  <div class="hero-banner">
    <div class="hero-eyebrow">Báo cáo Nghiên cứu · VDFlash · 28/12/2026</div>
    <h1 class="hero-title">{title_html}</h1>
  </div>
  {exec_section}
  {body_html}
</body>
</html>
"""


def export_pdf(md_path: Path, pdf_path: Path, mathjax_path: Path) -> None:
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown report not found: {md_path}")
    if not mathjax_path.exists():
        raise FileNotFoundError(f"MathJax asset not found: {mathjax_path}")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_content = _build_html(md_path, mathjax_path)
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
            "--virtual-time-budget=12000",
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
    parser = argparse.ArgumentParser(description="Export Markdown report(s) to offline A4 PDF via headless Chrome.")
    parser.add_argument("inputs", nargs="*", type=Path, help="Markdown report path(s)")
    parser.add_argument("--input", dest="flag_inputs", action="append", type=Path, help="Markdown report path")
    parser.add_argument("--output", type=Path, default=None, help="Output PDF path (single input only)")
    parser.add_argument("--mathjax", type=Path, default=DEFAULT_MATHJAX, help="Local MathJax JS file")
    args = parser.parse_args()

    md_paths = list(args.inputs or []) + list(args.flag_inputs or [])
    if not md_paths:
        parser.error("Provide at least one Markdown input file.")
    if args.output is not None and len(md_paths) != 1:
        parser.error("--output can only be used with a single input file.")

    mathjax_path = args.mathjax.resolve()
    for raw_md in md_paths:
        md_path = raw_md.resolve()
        pdf_path = args.output.resolve() if args.output is not None else md_path.with_suffix(".pdf")
        export_pdf(md_path, pdf_path, mathjax_path)
        size_kb = pdf_path.stat().st_size / 1024.0
        print(f"[export_markdown_to_pdf] Wrote {pdf_path} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
