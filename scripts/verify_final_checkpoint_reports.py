"""Check final report structure, numerical coverage, plots and local links."""
from collections import Counter
import json
import math
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

from PIL import Image

from scripts.finalize_checkpoint_reports import FIGURES, sections
from scripts.report_checkpoint_coverage import ARTIFACT, CAMPAIGN, PACK, REPORTS, read_csv

LINK = re.compile(r"!?\[[^\]\n]*\]\(([^)\n]+)\)")


def check_links(file):
    failures = []
    for target in LINK.findall(file.read_text()):
        url = urlsplit(target)
        if url.scheme or not url.path:
            continue
        decoded = unquote(url.path)
        if not (file.parent / decoded).exists():
            failures.append((str(file), target))
    return failures


def check_figures(folder):
    for code in FIGURES:
        candidates = list((folder / "figures").glob(f"{code}*_campaign*.pdf"))
        assert len(candidates) == 1, (folder, code, candidates)
        pdf, = candidates
        with pdf.open("rb") as handle:
            assert handle.read(5) == b"%PDF-", pdf
        with Image.open(pdf.with_suffix(".png")) as image:
            dpi = image.info["dpi"]
            assert all(abs(value - 300) < 0.1 for value in dpi), (pdf, dpi)
            assert image.width > 400 and image.height > 350, pdf
            image.verify()


def main():
    total = 0
    links = []
    for _, dirname in REPORTS.items():
        folder = PACK / dirname
        artifact = ARTIFACT / dirname
        audit = json.loads((artifact / "coverage_audit.json").read_text())
        progress = json.loads((artifact / "progress.json").read_text())
        assert audit["executed_or_reused"] == 5200 and audit["missing_execution_cases"] == 0
        assert progress["report_status"] == "INCOMPLETE" and progress["evidence_gaps"]
        assert progress["included_figures"] == list(FIGURES)
        total += audit["executed_or_reused"]

        main_report = folder / "bao_cao.md"
        report = sections(main_report.read_text())
        assert list(report) == list(range(1, 12)), dirname
        for frag in ("timing.md", "mechanisms.md", "iterations.md"):
            path = folder / frag
            for number, text in sections(path.read_text()).items():
                # The assembler only collapses extra blank lines and appends S3.
                norm = lambda value: re.sub(r"\n{3,}", "\n\n", value)
                assert norm(report[number]).startswith(norm(text)), (dirname, frag, number)

        timing = read_csv(folder / "tables/campaign_timing_summary.csv")
        counts = Counter(row["group"] for row in timing)
        assert counts == {"sweep": 24, "zero": 4, "deployment": 6, "heldout": 9}, (dirname, counts)
        assert sum(int(row["n"]) for row in timing) == 3800, dirname
        for row in timing:
            for metric in ("esr", "dsr"):
                value = float(row[metric])
                assert math.isfinite(value) and value > 0, (dirname, row["run_id"], metric)
            assert Path(row["source"]).is_file(), row["source"]
        joins = [json.loads(line) for line in (artifact / "timing_links.jsonl").read_text().splitlines()]
        assert len(joins) == 1600 and not any(row["eligible_for_exact_case_timing"] for row in joins)
        assert dict(Counter(row["status"] for row in joins)) == audit["timing_link_status"], dirname
        check_figures(folder)
        for path in folder.glob("*.md"):
            links.extend(check_links(path))
        print(f"{dirname}: 11 report sections, 43 timing cells, 8 PNG/PDF pairs, 5,200 audited cases.")
    assert total == 26000
    assert len(list(CAMPAIGN.glob("p*/cleanup_manifest.json"))) == 58
    for path in PACK.glob("*.md"):
        links.extend(check_links(path))
    if links:
        for file, target in links:
            print(f"Missing link: {file} -> {target}")
        raise SystemExit(1)
    print("Verified 26,000 cases, 40 PNG/PDF pairs and local report links.")


if __name__ == "__main__":
    main()
