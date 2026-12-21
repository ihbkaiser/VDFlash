"""Render the Vietnamese Markdown insights report to a publication-grade PDF via headless Chrome."""

from __future__ import annotations

import argparse
import base64
from pathlib import Path
import re
import subprocess
import tempfile


MATH_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        r"$o_{V=0} = (1 - p_V) \cdot o_{\text{No-Vis}}$",
        '<span class="math"><i>o</i><sub>V=0</sub> = (1 &minus; <i>p</i><sub>V</sub>) &middot; <i>o</i><sub>No-Vis</sub></span>',
    ),
    (
        r"$p_V = \sigma(D_h)$",
        '<span class="math"><i>p</i><sub>V</sub> = &sigma;(<i>D</i><sub>h</sub>)</span>',
    ),
    (
        r"$\Delta b = -\alpha \log(K / K_0)$",
        '<span class="math">&Delta;<i>b</i> = &minus;&alpha; log(<i>K</i> / <i>K</i><sub>0</sub>)</span>',
    ),
    (
        r"$K_0 = 400$",
        '<span class="math"><i>K</i><sub>0</sub> = 400</span>',
    ),
    (
        r"$d_t = \log p_{\text{Target}}(y_t \mid V_{\text{thật}}, y_{<t}) - \log p_{\text{Target}}(y_t \mid V_{\text{tráo}}, y_{<t})$",
        '<span class="math"><i>d</i><sub><i>t</i></sub> = log <i>p</i><sub>Target</sub>(<i>y</i><sub><i>t</i></sub> | <i>V</i><sub>thật</sub>, <i>y</i><sub>&lt;<i>t</i></sub>) &minus; log <i>p</i><sub>Target</sub>(<i>y</i><sub><i>t</i></sub> | <i>V</i><sub>tráo</sub>, <i>y</i><sub>&lt;<i>t</i></sub>)</span>',
    ),
    (
        r"$d_t$",
        '<span class="math"><i>d</i><sub><i>t</i></sub></span>',
    ),
    (
        r"$y_t$",
        '<span class="math"><i>y</i><sub><i>t</i></sub></span>',
    ),
    (
        r"$D_h$",
        '<span class="math"><i>D</i><sub><i>h</i></sub></span>',
    ),
    (
        r"$p_V$",
        '<span class="math"><i>p</i><sub>V</sub></span>',
    ),
    (
        r"$\tau \ge (\tau_{\text{base}}/0.95)\times(1+\text{overhead})$",
        '<span class="math">&tau; &ge; (&tau;<sub>base</sub> / 0.95) &times; (1 + overhead)</span>',
    ),
)

CSS_STYLES = r"""
@page {
  size: A4 portrait;
  margin: 11.5mm 10mm 11.5mm 10mm;
  @top-right {
    content: "Long-Video VLM Speculative Decoding \2014 Báo cáo Phân tích Thực nghiệm";
    font-family: "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 7.0pt;
    color: #6c7a89;
    padding-bottom: 2mm;
  }
  @bottom-center {
    content: "Trang " counter(page) " / " counter(pages);
    font-family: "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 7.2pt;
    color: #5f6a6a;
  }
}

@page :first {
  margin-top: 9mm;
  @top-right {
    content: none;
  }
}

* {
  box-sizing: border-box;
}

body {
  font-family: "Noto Sans", "DejaVu Sans", sans-serif;
  font-size: 7.95pt;
  line-height: 1.33;
  color: #1f2933;
  margin: 0;
  padding: 0;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}

.doc-header {
  background: linear-gradient(135deg, #163a5f 0%, #1f4e79 65%, #23618e 100%);
  color: #ffffff;
  padding: 13px 18px 11px 18px;
  border-radius: 6px;
  margin-bottom: 9px;
  border-bottom: 3.5px solid #1b9e77;
}

.doc-header .doc-kicker {
  font-size: 7.0pt;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #a9dfbf;
  font-weight: 700;
  margin-bottom: 4px;
}

.doc-header h1 {
  font-size: 13.8pt;
  line-height: 1.25;
  margin: 0 0 6px 0;
  color: #ffffff;
  border: none;
  padding: 0;
}

.doc-header h1 code {
  background: rgba(255, 255, 255, 0.20);
  color: #ffffff;
  border: none;
  padding: 0 3px;
}

.doc-header .doc-meta {
  font-size: 7.5pt;
  line-height: 1.38;
  color: #e6eef6;
  margin: 0;
}

.doc-header .doc-meta p {
  margin: 1.5px 0;
}

.doc-header code {
  background: rgba(255, 255, 255, 0.16);
  color: #ffffff;
  border: none;
  padding: 0 3px;
}

.doc-header .file-ref {
  color: #d6eaf8;
  font-weight: 600;
  border-bottom: 1px dotted rgba(214, 234, 248, 0.6);
}

h1, h2, h3, h4 {
  color: #1f4e79;
  font-weight: 700;
  break-after: avoid;
  page-break-after: avoid;
}

h2 {
  font-size: 10.6pt;
  margin: 11px 0 4.5px 0;
  padding: 0 0 2.5px 0;
  border-bottom: 1.6px solid #1f4e79;
}

h2 code, h3 code {
  background: rgba(31, 78, 121, 0.08);
  color: #163a5f;
  border: none;
  padding: 0 2.5px;
}

h3 {
  font-size: 9.0pt;
  margin: 7.5px 0 3px 0;
  color: #16446b;
}

p {
  margin: 3px 0 4px 0;
  text-align: left;
  orphans: 3;
  widows: 3;
}

ul, ol {
  margin: 2.5px 0 4.5px 0;
  padding-left: 16px;
}

li {
  margin: 1.4px 0;
}

hr {
  border: none;
  border-top: 0.8px solid #d5dde5;
  margin: 7px 0;
}

blockquote {
  background: #f0f5fa;
  border-left: 3.5px solid #1b9e77;
  margin: 5px 0 7px 0;
  padding: 5.5px 10px;
  border-radius: 0 4px 4px 0;
  color: #1f3347;
  font-size: 8.0pt;
  break-inside: avoid;
  page-break-inside: avoid;
}

blockquote p {
  margin: 0;
}

code {
  font-family: "Noto Sans Mono", "DejaVu Sans Mono", monospace;
  font-size: 0.86em;
  background: #f2f4f7;
  color: #173a5e;
  border: 0.4px solid #e1e6ec;
  border-radius: 2px;
  padding: 0 2.5px;
}

.file-ref {
  font-family: "Noto Sans Mono", "DejaVu Sans Mono", monospace;
  font-size: 0.85em;
  color: #1f4e79;
  font-weight: 600;
}

.math {
  font-family: "Noto Serif", "DejaVu Serif", serif;
  font-size: 8.6pt;
  color: #112a45;
  white-space: nowrap;
}

/* Tables */
table {
  width: 100%;
  border-collapse: collapse;
  margin: 4.5px 0 7px 0;
  font-size: 7.25pt;
  line-height: 1.26;
  table-layout: auto;
  word-break: normal;
  overflow-wrap: break-word;
  break-inside: avoid;
  page-break-inside: avoid;
}

table.table-medium {
  font-size: 6.75pt;
  line-height: 1.23;
}

table.table-wide {
  font-size: 6.1pt;
  line-height: 1.2;
}

thead {
  display: table-header-group;
}

tr {
  break-inside: avoid;
  page-break-inside: avoid;
}

th {
  background: #1f4e79;
  color: #ffffff;
  font-weight: 700;
  padding: 3.6px 4.2px;
  border: 0.5px solid #1a4368;
  text-align: left;
  vertical-align: middle;
  word-break: normal;
  overflow-wrap: normal;
}

th code {
  background: rgba(255, 255, 255, 0.16);
  color: #ffffff;
  border: none;
  padding: 0 2px;
  font-size: 0.9em;
}

table.table-medium th {
  padding: 3.2px 3.4px;
}

table.table-wide th {
  padding: 2.9px 2.3px;
  text-align: center;
}

table.table-wide th:first-child,
table.table-wide th:nth-child(2) {
  text-align: left;
}

td {
  padding: 3.0px 4.2px;
  border: 0.5px solid #d5dde5;
  vertical-align: top;
}

table.table-medium td {
  padding: 2.6px 3.4px;
}

table.table-wide td {
  padding: 2.4px 2.3px;
  white-space: nowrap;
}

table td code {
  font-size: 0.89em;
  padding: 0 1.6px;
  background: #f4f6f8;
  border: none;
  color: #163a5f;
}

table.table-wide td code,
table.table-medium td code {
  background: transparent;
  padding: 0;
}

tbody tr:nth-child(even) {
  background: #f7f9fb;
}

td[style*="text-align: right"],
th[style*="text-align: right"] {
  text-align: right !important;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

/* Figures */
figure {
  margin: 5px 0 6.5px 0;
  padding: 4.5px 5px 4px 5px;
  border: 0.7px solid #d5dde5;
  border-radius: 4px;
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
}

figure img {
  display: block;
  width: 95%;
  height: auto;
  margin: 0 auto;
}

figcaption {
  font-size: 7.1pt;
  color: #4a5568;
  margin-top: 3px;
  padding-top: 2.5px;
  border-top: 0.5px solid #e6ebf0;
  line-height: 1.25;
  text-align: center;
}

figcaption strong {
  color: #1f4e79;
}

h2 + figure {
  margin-top: 4px;
}

p > em:only-child {
  color: #3e4c59;
  font-size: 7.8pt;
}
"""


def _preprocess_markdown(md_text: str) -> str:
    out = md_text
    for raw_tex, html_math in MATH_REPLACEMENTS:
        out = out.replace(raw_tex, html_math)
    return out


def _replace_figures_html(html: str, base_dir: Path) -> str:
    fig_counter = 0

    def _replace_fig(match: re.Match[str]) -> str:
        nonlocal fig_counter
        tag_body = match.group(1)
        src_m = re.search(r'src="([^"]+)"', tag_body)
        alt_m = re.search(r'alt="([^"]*)"', tag_body)
        if not src_m:
            return match.group(0)
        src = src_m.group(1)
        alt = alt_m.group(1) if alt_m else ""
        if src.startswith(("http://", "https://", "data:")):
            img_src = src
        else:
            img_path = (base_dir / src).resolve()
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing image referenced in markdown: {img_path}")
            mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            img_src = f"data:{mime};base64,{b64}"
        fig_counter += 1
        return (
            f'<figure><img src="{img_src}" alt="{alt}">'
            f"<figcaption><strong>Hình {fig_counter}.</strong> {alt}</figcaption></figure>"
        )

    # Handle both pandoc <figure><img ...><figcaption>...</figcaption></figure> and <p><img ...></p>
    out = re.sub(r"<figure>\s*<img\s+([^>]+?)/?>\s*(?:<figcaption[^>]*>.*?</figcaption>\s*)?</figure>", _replace_fig, html, flags=re.DOTALL)
    out = re.sub(r"<p>\s*<img\s+([^>]+?)/?>\s*</p>", _replace_fig, out, flags=re.DOTALL)
    return out


def _strip_local_links(html: str) -> str:
    def _replace_link(match: re.Match[str]) -> str:
        href = match.group(1)
        inner = match.group(2)
        if href.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)
        return f'<span class="file-ref">{inner}</span>'

    return re.sub(r'<a\s+href="([^"]+)">(.*?)</a>', _replace_link, html, flags=re.DOTALL)


def _classify_tables(html: str) -> str:
    def _add_cls(match: re.Match[str]) -> str:
        table_html = match.group(0)
        thead_m = re.search(r"<thead>(.*?)</thead>", table_html, flags=re.DOTALL)
        if not thead_m:
            return table_html
        n_cols = len(re.findall(r"<th\b", thead_m.group(1)))
        if n_cols >= 9:
            return re.sub(r"<table\b", '<table class="table-wide"', table_html, count=1)
        if n_cols >= 6:
            return re.sub(r"<table\b", '<table class="table-medium"', table_html, count=1)
        return table_html

    return re.sub(r"<table\b.*?</table>", _add_cls, html, flags=re.DOTALL)


def _wrap_header_banner(html: str) -> str:
    m = re.match(r"\s*(<h1\b[^>]*>.*?</h1>)\s*(<p>.*?</p>)\s*", html, flags=re.DOTALL)
    if not m:
        return html
    h1_html = m.group(1)
    meta_html = m.group(2)
    rest = html[m.end() :]
    banner = (
        '<div class="doc-header">'
        '<div class="doc-kicker">Video-VLM Speculative Decoding &middot; Tài liệu Phân tích gửi Nhóm Đồng tác giả</div>'
        f"{h1_html}"
        f'<div class="doc-meta">{meta_html}</div>'
        "</div>\n"
    )
    return banner + rest


def _markdown_to_html_pandoc(md_pre: str) -> str:
    res = subprocess.run(
        ["pandoc", "--from=gfm-tex_math_dollars", "--to=html5", "--no-highlight"],
        input=md_pre,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"pandoc failed (rc={res.returncode}):\n{res.stderr}")
    return res.stdout


def build_html(md_path: Path) -> str:
    md_text = md_path.read_text(encoding="utf-8")
    md_pre = _preprocess_markdown(md_text)
    body_html = _markdown_to_html_pandoc(md_pre)
    if "$" in body_html:
        raise ValueError("Unrendered LaTeX '$' syntax detected in generated HTML.")
    body_html = _replace_figures_html(body_html, md_path.parent)
    body_html = _strip_local_links(body_html)
    body_html = _classify_tables(body_html)
    body_html = _wrap_header_banner(body_html)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="vi">\n<head>\n<meta charset="utf-8">\n'
        "<title>Phân tích Thực nghiệm &amp; Bốn Phát hiện Cốt lõi — Speculative Decoding cho Video-VLM Ngữ cảnh Dài</title>\n"
        f"<style>{CSS_STYLES}</style>\n"
        f"</head>\n<body>\n{body_html}\n</body>\n</html>\n"
    )


def render_pdf(md_path: Path, pdf_path: Path, html_out: Path | None = None) -> None:
    html_doc = build_html(md_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    def _run_chrome(html_file: Path) -> None:
        cmd = [
            "google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            f"file://{html_file}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Chrome PDF rendering failed (rc={res.returncode}):\n{res.stderr}")
        if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
            raise RuntimeError(f"PDF output missing or empty: {pdf_path}")

    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(html_doc, encoding="utf-8")
        _run_chrome(html_out.resolve())
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_html = Path(tmp_dir) / "report.html"
            tmp_html.write_text(html_doc, encoding="utf-8")
            _run_chrome(tmp_html.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("markdown/Phantich_20_12_26/Bao_cao_Hoan_thien_Insights_E1_E2_E3_E6.md"),
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--html-out", type=Path, default=None)
    args = parser.parse_args()

    md_path = args.input.resolve()
    pdf_path = args.output.resolve() if args.output else md_path.with_suffix(".pdf")
    render_pdf(md_path, pdf_path, args.html_out.resolve() if args.html_out else None)
    print(f"Wrote PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
