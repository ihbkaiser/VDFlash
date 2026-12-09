"""Assemble the audited timing, mechanism and iteration sections for five checkpoints."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re

from scripts.report_checkpoint_coverage import ARTIFACT, CAMPAIGN, PACK, REPORTS, read_csv, write_csv, write_json

BUDGETS = (400, 3000, 13000, 25000)
CLEAN_TRACE_CELLS = {"Balanced": 8, "E2": 24, "Self-Distill": 4, "Smatched": 24, "DSpark": 0}
GROUP_NAMES = {
    "sweep": "1A · Sweep VDC50", "zero": "1B · Zero timing", "deployment": "1A-FA · Triển khai",
    "attention": "1B · Attention", "replay_pair": "2 · Replay Full/Cut (cặp)", "heldout": "3 · Held-out",
}
FIGURES = {
    "F1": "Cut và Zero", "F2": "Sweep retention", "F3": "Attention",
    "F4": "Timing triển khai", "F5": "Fixed trajectory replay", "F6": "Held-out",
    "S1": "First rejection theo slot", "S2": "Draft iteration và output progress",
}
TICK = chr(96)


def load(path):
    return json.loads(path.read_text())


def rel(path, folder):
    return os.path.relpath(path, start=folder)


def link(label, path, folder):
    return f"[{label}]({rel(path, folder)})"


def budget_label(budget):
    return "400" if int(budget) == 400 else f"{int(budget) // 1000}K"


def sections(text):
    matches = list(re.finditer(r"(?m)^## (\d+)\. ", text))
    return {
        int(match[1]): text[match.start():matches[index + 1].start() if index + 1 < len(matches) else None].strip()
        for index, match in enumerate(matches)
    }


def fmt(row, metric, suffix=""):
    value = row.get(metric)
    if value in (None, ""):
        return "N/D"
    phrase = f"{float(value):.3f}{suffix}"
    if row.get(metric + "_lo") not in (None, "") and row.get(metric + "_hi") not in (None, ""):
        phrase += f" [{float(row[metric + '_lo']):.3f}, {float(row[metric + '_hi']):.3f}]"
    return phrase


def evidence_gaps(model, audit, available_quality, full_quality):
    gaps = []
    for group in ("sweep", "zero", "deployment", "heldout"):
        count = sum(cell["followup"] for cell in audit["cells"] if cell["component"] == group)
        if count:
            gaps.append(dict(group=group, unit="case", affected=count,
                             missing="Chuỗi thời gian/metric theo video cho CI vô điều kiện",
                             retained="Trung bình theo arm, log rút gọn, CI ghép cặp nếu nguồn có lưu"))
    count = 24 - CLEAN_TRACE_CELLS[model]
    if count:
        gaps.append(dict(group="S1/S2", unit="budget × arm", affected=count,
                         missing="Trace vòng/slot native từ sinh tự do ở chính các ô sweep",
                         retained="Replay Full/Cut theo quỹ đạo cố định và attention theo round/vị trí tuyệt đối"))
    n_attention = sum(cell["followup"] for cell in audit["cells"] if cell["component"] == "attention")
    gaps.append(dict(group="1B/F3/S2", unit="case", affected=n_attention,
                     missing="Trace attention theo video × layer × progress để kiểm CI theo video",
                     retained="Summary từng video gộp layer và bảng layer × round × vị trí đã gộp mẫu"))
    if full_quality > available_quality:
        gaps.append(dict(group="3/F6", unit="dataset × arm × metric", affected=full_quality - available_quality,
                         missing="Điểm và quality delta từ output/reference đã ghép đúng phiên",
                         retained="Timing, parity và cỡ mẫu theo arm"))
    missing_exact = sum(audit["timing_link_status"].values())
    gaps.append(dict(group="1B/2", unit="case link", affected=missing_exact,
                     missing="Hash input/mask/trajectory tương thích để nối timing ở mức ca",
                     retained="Liên kết theo khóa cohort, budget, arm và trạng thái hash"))
    return gaps


def render_scorecard(model, timing, contrasts, replay, quality):
    sweep = {(int(row["budget"]), row["arm"]): row for row in timing if row["group"] == "sweep"}
    matched = [row for row in contrasts if row["scope"] == "same_run_sample_paired" and row["group"] == "sweep"
               and row["left"] == "Cut" and row["right"] == "Full" and row["metric"] == "tau_effective" and row["lo"]]
    success = sum(float(row["lo"]) > -0.05 for row in matched)
    c1 = "PASS" if success == len(BUDGETS) else ("CHƯA ĐẠT TIÊU CHÍ" if len(matched) == len(BUDGETS) else "CHƯA ĐỦ CI")
    c1_evidence = (
        f"{success}/{len(matched)} budget có cận dưới Δτ effective > −0,05. "
        f"Có CI ghép cặp toàn cohort ở {len(matched)}/4 budget. Xem mục 3."
    ) if matched else "Chưa có CI ghép cặp toàn cohort. CI trên tập parity được lưu riêng ở mục 3."
    hit = next(row for row in replay if int(row["budget"]) == 25000 and row["metric"] == "target_hit_top_1")
    jsd = next(row for row in replay if int(row["budget"]) == 25000 and row["metric"] == "jsd_bits_full_vocab")
    c2_evidence = (f"Replay 25K, N={hit['sample_count']}. JSD {float(jsd['mean']):.4f} bit. "
                   f"ΔHit@1 Cut − Full {100 * float(hit['delta_cut_minus_full_mean']):+.2f} "
                   f"[{100 * float(hit['ci95_low']):+.2f}, {100 * float(hit['ci95_high']):+.2f}] điểm %. Xem mục 6.")
    base = float(sweep[400, "Full"]["tau_effective"])
    c3_evidence = (
        f"Full có τ effective ở 13K/25K bằng {float(sweep[13000, 'Full']['tau_effective']) / base:.3f}×/"
        f"{float(sweep[25000, 'Full']['tau_effective']) / base:.3f}× so với 400. "
        f"Trace sinh tự do đủ {CLEAN_TRACE_CELLS[model]}/24 ô. Xem mục 8."
    )
    fa = [row for row in timing if row["group"] == "deployment"]
    best = max(fa, key=lambda row: float(row["esr"]))
    with_ci = [row for row in fa if row.get("esr_lo")]
    above = sum(float(row["esr_lo"]) > 1 for row in with_ci)
    c4_evidence = (f"{above}/{len(with_ci)} ô có CI đạt cận dưới ESR >1×. "
                   f"Hiện có CI ở {len(with_ci)}/6 ô. ESR điểm cao nhất {fmt(best, 'esr', '×')} "
                   f"tại {budget_label(best['budget'])} {best['arm']}. Xem mục 4."
                   if with_ci else f"ESR điểm cao nhất {fmt(best, 'esr', '×')} tại "
                   f"{budget_label(best['budget'])} {best['arm']}. Chưa có CI toàn cohort để xác nhận ESR >1×.")
    scored = sum(row["spec"] != "" for row in quality)
    heldout = [row for row in timing if row["group"] == "heldout"]
    parity = [float(row["parity"]) for row in heldout]
    c5_evidence = f"Parity theo ô held-out {min(parity):.1%}–{max(parity):.1%}. Có {scored}/{len(quality)} ô điểm chất lượng. Xem mục 7."
    rows = [
        ("C1 · Chịu Cut", c1, c1_evidence),
        ("C2 · Sử dụng visual", "OBSERVED", c2_evidence),
        ("C3 · Context dài và vị trí", "OBSERVED", c3_evidence),
        ("C4 · Tăng tốc thực tế", "OBSERVED" if with_ci else "CHƯA ĐỦ CI", c4_evidence),
        ("C5 · Chất lượng và output contract", "OBSERVED" if scored == len(quality) else "PARTIAL", c5_evidence),
    ]
    scorecard = "\n".join(["| Tiêu chí | Trạng thái | Bằng chứng |", "|---|---|---|", *[
        f"| {label} | {status} | {reason} |" for label, status, reason in rows
    ]])
    hlow, hhigh = float(hit["ci95_low"]), float(hit["ci95_high"])
    if hhigh < 0:
        response = "Cut làm giảm Hit@1 trong replay 25K trên cohort này."
    elif hlow > 0:
        response = "Cut làm tăng Hit@1 trong replay 25K trên cohort này."
    else:
        response = "CI của ΔHit@1 25K chứa 0. Hướng tác động còn chưa phân định."
    synthesis = [
        "## 9. Diễn giải tổng hợp",
        ("**Đổi giá trị visual và acceptance.** " + c2_evidence + " " + response +
         " JSD đo sự dịch chuyển phân phối. Hit@1 đo ích lợi dự đoán token trên quỹ đạo replay."),
        ("**Độ dài context và vị trí lỗi.** " + c3_evidence +
         " Dùng hazard của sinh tự do và hazard replay như hai phép đo riêng."),
        (f"**Hiệu năng triển khai.** Ở {budget_label(best['budget'])} {best['arm']} trên {best['gpu']} "
         f"({best['backend']}), τ proposal {fmt(best, 'tau_proposal')}, "
         f"τ effective {fmt(best, 'tau_effective')}, ESR {fmt(best, 'esr', '×')}, "
         f"DSR {fmt(best, 'dsr', '×')}. {c4_evidence}"),
        ("**Policy và chất lượng.** " + c5_evidence +
         " Chỉ chọn policy cho phạm vi đã đo. Các ô thiếu quality hoặc CI giữ trạng thái chưa phân định."),
    ]
    if best.get("spec_decode_s") and best.get("spec_total_s"):
        decode_share = float(best["spec_decode_s"]) / float(best["spec_total_s"])
        synthesis[3] += (f" Decode chiếm {decode_share:.1%} thời gian sinh speculative trung bình trong ô này. "
                         "Xem breakdown ở mục 4 trước khi quy phần chênh lệch cho một thành phần cụ thể.")
    return scorecard, "\n\n".join(synthesis), scored, best


def backends_table(audit):
    groups = defaultdict(list)
    for job in audit["followup_receipts"]:
        cfg = load(CAMPAIGN / job / "run_config.json")
        if "gpu_name" not in cfg or "attention_implementation" not in cfg:
            continue
        key = (cfg["gpu_name"], cfg["attention_implementation"], cfg["torch_version"],
               cfg["torch_cuda_version"], cfg["max_new_tokens"])
        groups[key].append(job)
    if not groups:
        return ""
    lines = ["| GPU | Backend | Torch | CUDA | Max token | Job timing bổ sung |", "|---|---|---|---|---:|---|"]
    for key, jobs in sorted(groups.items()):
        lines.append("| " + " | ".join(str(item) for item in (*key, ", ".join(jobs))) + " |")
    return "\n".join(lines)


def artifacts(folder):
    lines = ["| Hình | PDF | PNG 300 dpi |", "|---|---|---|"]
    for code, title in FIGURES.items():
        found = [path for path in (folder / "figures").glob(f"{code}*_campaign*.pdf")]
        if len(found) != 1:
            raise ValueError(f"Expected one campaign version of {code} in {folder}, found {found}")
        pdf = found[0]
        png = pdf.with_suffix(".png")
        if not png.is_file():
            raise FileNotFoundError(png)
        lines.append(f"| {code} · {title} | {link('PDF', pdf, folder)} | {link('PNG', png, folder)} |")
    return "\n".join(lines)


def build(model, dirname):
    folder = PACK / dirname
    artifact = ARTIFACT / dirname
    audit = load(artifact / "coverage_audit.json")
    campaign_cfg = load(artifact / "run_config.json")
    final_path = folder / "bao_cao.md"
    archive = folder / "bao_cao_20261205.md"
    if not archive.is_file():
        old = final_path.read_text()
        first, body = old.split("\n", 1)
        archive.write_text(first + "\n\n*Bản lịch sử ngày 05/12/2026.* [Bản tổng hợp hiện tại](bao_cao.md)\n" + body)
    old_text = archive.read_text()
    original = sections(old_text)
    data = {}
    for source in ("timing.md", "mechanisms.md", "iterations.md"):
        data.update(sections((folder / source).read_text()))
    if set(data) != {3, 4, 5, 6, 7, 8}:
        raise ValueError(f"Missing or unexpected report sections in {dirname}: {sorted(data)}")
    timing = read_csv(folder / "tables/campaign_timing_summary.csv")
    contrasts = read_csv(folder / "tables/campaign_timing_contrasts.csv")
    replay = read_csv(folder / "tables/campaign_replay_summary.csv")
    quality = read_csv(folder / "tables/campaign_timing_quality.csv")
    scorecard, synthesis, scored, best = render_scorecard(model, timing, contrasts, replay, quality)
    gaps = evidence_gaps(model, audit, scored, len(quality))
    write_csv(folder / "tables/campaign_evidence_gaps.csv", gaps)
    title = old_text.splitlines()[0]
    metadata = next(line for line in original[1].splitlines() if line.startswith("**Phiên bản**"))
    totals = defaultdict(Counter)
    for cell in audit["cells"]:
        totals[cell["component"]].update({key: cell[key] for key in ("expected", "reused", "followup", "audited")})
    table = ["| Nhóm | Mục tiêu | Tái dùng | Chạy bù | Đã audit |", "|---|---:|---:|---:|---:|"]
    for group, label in GROUP_NAMES.items():
        counts = totals[group]
        table.append(f"| {label} | {counts['expected']} | {counts['reused']} | {counts['followup']} | {counts['audited']} |")
    cfg = campaign_cfg["assets_hashed_at_report_build"]
    setup = original[2]
    if model == "DSpark":
        setup = re.sub(r"(?m)^\| GPU \| Backend \| Torch.*\n\| ---.*\n\|(?: {2}\|){6}\n", "", setup)
    protocol = "\n\n".join(
        text for text in (setup, "### Timing chạy bù đã audit", backends_table(audit),
        f"SHA-256 trọng số kiểm lại lúc tổng hợp là {TICK}{cfg['checkpoint']['sha256']}{TICK}. "
        f"SHA-256 draft config là {TICK}{cfg['config']['sha256']}{TICK}. "
        f"Xem {link('run config và provenance chung', artifact / 'run_config.json', folder)} "
        "để phân biệt các phiên, GPU và backend.") if text
    )
    if model == "DSpark":
        protocol += (
            "\n\nCác lượt Zero 400/3K/13K dùng snapshot Hugging Face đã xác minh byte của trọng số, "
            "tokenizer và processor khớp bản local. Giữ provenance và phiên timing riêng khi đối chiếu. "
            + link("Audit khôi phục DSpark", CAMPAIGN / "dspark_replay_recovery_provenance.json", folder)
            + "\n\nChecksum hiện tại thuộc training state. Báo cáo A100 lưu trữ ghi checksum của tệp "
              "weight-only. Toàn bộ 5.200 ca/cặp trong ma trận DSpark hiện tại lấy từ chiến dịch chạy bổ sung."
        )

    optional = ("### S3 · Text-state\n\nS3 không được kích hoạt trong phạm vi cơ sở. "
                "Nguồn lịch sử và phạm vi cũ nằm trong [bản ngày 05/12](bao_cao_20261205.md#8-insight-bổ-sung--slot-draft-iteration-và-text-state).")
    links = sum(audit["timing_link_status"].values())
    limits = [
        "## 10. Giới hạn và kết luận",
        (f"**Nghiệm thu thực thi.** Đủ {audit['executed_or_reused']:,} ca hoặc cặp "
         f"({audit['reused']:,} tái dùng, {audit['new']:,} chạy bù), không còn ca thiếu trong manifest. "
         "Kết quả áp dụng cho checkpoint, cohort và runtime đã ghi ở từng bảng."),
        ("**Nghiệm thu bằng chứng.** Dữ liệu dọn theo summary trước khi dựng báo cáo đã làm mất một số "
         "giá trị từng video để tính CI, điểm held-out, trace và hash. Báo cáo giữ INCOMPLETE theo điều kiện §8. "
         f"Trong {links:,} liên kết theo khóa video/budget/arm có 0 liên kết xác minh đủ input, mask và quỹ đạo ở mức ca. "
         "Các bảng timing sạch cung cấp bối cảnh; số đo capture/replay giữ phạm vi riêng."),
        (
            f"{link('Danh sách ô và trường cần khôi phục', folder / 'tables/campaign_evidence_gaps.csv', folder)} · "
            f"{link('Audit coverage và checksum nguồn', artifact / 'coverage_audit.json', folder)} · "
            f"{link('Timing links theo ca', artifact / 'timing_links.jsonl', folder)}"
        ),
    ]
    appendix = [
        "## 11. Phụ lục tái lập",
        artifacts(folder),
        "[Bản báo cáo và nguồn lịch sử](bao_cao_20261205.md) · [Provenance nguồn cũ](provenance.json)",
        " · ".join([
            link("Manifest ca đã audit", artifact / "expected_cases.jsonl", folder),
            link("Coverage theo ô", folder / "tables/campaign_coverage.csv", folder),
            link("Coverage toàn chiến dịch", CAMPAIGN / "coverage_report.md", folder),
            link("Log DSpark", CAMPAIGN / "phase-4.log", folder),
        ]),
        "### Dựng lại từ repo root",
        "\n".join([
            TICK * 3 + "bash",
            ".venv/bin/python -m scripts.report_checkpoint_coverage",
            ".venv/bin/python -m scripts.report_checkpoint_timing",
            ".venv/bin/python -m scripts.report_checkpoint_mechanisms",
            ".venv/bin/python -m scripts.report_checkpoint_iterations",
            ".venv/bin/python -m scripts.finalize_checkpoint_reports",
            TICK * 3,
        ]),
    ]
    body = [
        title,
        "**Thực nghiệm đã audit đủ. Báo cáo INCOMPLETE theo §8 của template.** Cập nhật ngày 07/12/2026. "
        "Các bảng và hình dùng toàn bộ bằng chứng còn lưu. Ô thiếu CI hoặc bằng chứng ghi N/D và có lý do ở mục 10.",
        "## 1. Checkpoint và scorecard", metadata,
        "\n".join(table), scorecard, protocol,
        data[3], data[4], data[5], data[6], data[7], data[8], optional, synthesis,
        "\n\n".join(limits), "\n\n".join(appendix),
    ]
    final_path.write_text("\n\n".join(body).replace("\n\n\n", "\n\n") + "\n")
    write_json(artifact / "progress.json", {
        "execution_status": "AUDITED",
        "report_status": "INCOMPLETE",
        "included_figures": list(FIGURES),
        "execution_cases": audit["executed_or_reused"],
        "remaining_execution_cases_in_manifest": 0,
        "evidence_gaps": gaps,
        "s3_activated": False,
    })
    return audit, best


def _build_cross_checkpoint_tables(summary_rows):
    scorecard_lines = [
        "## 1. Đối chiếu Scorecard C1–C5 và Replay 25K",
        "",
        "| Checkpoint | C1 · Chịu Cut | C2 · Replay 25K (JSD / ΔHit@1 Cut−Full) | C3 · τ 13K/25K vs 400 (Full) | C4 · ESR FA cao nhất | C5 · Held-out (quality / parity) |",
        "|---|---|---|---|---|---|",
    ]
    fa_lines = [
        "## 2. Bảng triển khai 13K và 25K (vdflash_fa · Full / Ret10 / Cut)",
        "",
        "| Checkpoint | 13K Full (τ / ESR) | 13K Ret10 (τ / ESR) | 13K Cut (τ / ESR) | 25K Full (τ / ESR) | 25K Ret10 (τ / ESR) | 25K Cut (τ / ESR) |",
        "|---|---|---|---|---|---|---|",
    ]
    sdpa_lines = [
        "## 3. Bảng Sweep SDPA 13K và 25K (Full / Ret10 / Cut)",
        "",
        "| Checkpoint | 13K Full (τ / ESR) | 13K Ret10 (τ / ESR) | 13K Cut (τ / ESR) | 25K Full (τ / ESR) | 25K Ret10 (τ / ESR) | 25K Cut (τ / ESR) |",
        "|---|---|---|---|---|---|---|",
    ]

    def cell_tau_esr(lookup, budget, arm):
        row = lookup.get((budget, arm))
        if not row:
            return "N/D"
        return f"{fmt(row, 'tau_effective')} / {fmt(row, 'esr', '×')}"

    for item in summary_rows:
        name = item["name"]
        dirname = item["dirname"]
        label = f"[{name}]({dirname}/bao_cao.md)"
        timing = item["timing"]
        replay = item["replay"]
        quality = item["quality"]
        contrasts = item["contrasts"]

        sweep = {(int(r["budget"]), r["arm"]): r for r in timing if r["group"] == "sweep"}
        fa = {(int(r["budget"]), r["arm"]): r for r in timing if r["group"] == "deployment"}
        matched = [
            r for r in contrasts
            if r["scope"] == "same_run_sample_paired" and r["group"] == "sweep"
            and r["left"] == "Cut" and r["right"] == "Full" and r["metric"] == "tau_effective" and r["lo"]
        ]
        success = sum(float(r["lo"]) > -0.05 for r in matched)
        c1 = "PASS" if success == len(BUDGETS) else ("CHƯA ĐẠT" if len(matched) == len(BUDGETS) else "CHƯA ĐỦ CI")

        hit = next(r for r in replay if int(r["budget"]) == 25000 and r["metric"] == "target_hit_top_1")
        jsd = next(r for r in replay if int(r["budget"]) == 25000 and r["metric"] == "jsd_bits_full_vocab")
        c2 = (f"{float(jsd['mean']):.4f} bit / "
              f"{100 * float(hit['delta_cut_minus_full_mean']):+.2f} "
              f"[{100 * float(hit['ci95_low']):+.2f}, {100 * float(hit['ci95_high']):+.2f}] pp")

        base = float(sweep[400, "Full"]["tau_effective"])
        c3 = (f"{float(sweep[13000, 'Full']['tau_effective']) / base:.3f}× / "
              f"{float(sweep[25000, 'Full']['tau_effective']) / base:.3f}×")

        best = item["best"]
        c4 = f"{fmt(best, 'esr', '×')} ({budget_label(best['budget'])} {best['arm']})"

        scored = sum(r["spec"] != "" for r in quality)
        heldout = [r for r in timing if r["group"] == "heldout"]
        parity = [float(r["parity"]) for r in heldout]
        c5 = f"{scored}/{len(quality)} ô · {min(parity):.1%}–{max(parity):.1%}"

        scorecard_lines.append(f"| {label} | {c1} | {c2} | {c3} | {c4} | {c5} |")
        fa_lines.append(
            f"| {label} | {cell_tau_esr(fa, 13000, 'Full')} | {cell_tau_esr(fa, 13000, 'Ret10')} | "
            f"{cell_tau_esr(fa, 13000, 'Cut')} | {cell_tau_esr(fa, 25000, 'Full')} | "
            f"{cell_tau_esr(fa, 25000, 'Ret10')} | {cell_tau_esr(fa, 25000, 'Cut')} |"
        )
        sdpa_lines.append(
            f"| {label} | {cell_tau_esr(sweep, 13000, 'Full')} | {cell_tau_esr(sweep, 13000, 'Ret10')} | "
            f"{cell_tau_esr(sweep, 13000, 'Cut')} | {cell_tau_esr(sweep, 25000, 'Full')} | "
            f"{cell_tau_esr(sweep, 25000, 'Ret10')} | {cell_tau_esr(sweep, 25000, 'Cut')} |"
        )

    return ["", *scorecard_lines, "", *fa_lines, "", *sdpa_lines]


def main():
    index = [
        "# Tổng hợp đánh giá năm checkpoint",
        "Đã nghiệm thu **58/58 job chạy bổ sung**. Tính cả kết quả tái dùng, mỗi checkpoint có **5.200 ca/cặp** (tổng **26.000 ca/cặp**). "
        "Năm báo cáo đã cập nhật đủ 11 mục, bảng số liệu và 40 cặp hình PDF/PNG 300 dpi. Trạng thái template ghi INCOMPLETE do thiếu một phần bằng chứng từng mẫu sau cleanup.",
        "| Checkpoint | Ca/cặp tái dùng | Ca/cặp chạy bù | Đã audit | ESR FA điểm cao nhất | Thiếu bằng chứng |",
        "|---|---:|---:|---:|---|---|",
    ]
    summary_rows = []
    for model, dirname in REPORTS.items():
        audit, best = build(model, dirname)
        folder = PACK / dirname
        name = load(folder / "provenance.json")["checkpoint"]
        summary_rows.append({
            "model": model,
            "dirname": dirname,
            "name": name,
            "audit": audit,
            "best": best,
            "timing": read_csv(folder / "tables/campaign_timing_summary.csv"),
            "contrasts": read_csv(folder / "tables/campaign_timing_contrasts.csv"),
            "replay": read_csv(folder / "tables/campaign_replay_summary.csv"),
            "quality": read_csv(folder / "tables/campaign_timing_quality.csv"),
        })
        index.append(f"| [{name}]({dirname}/bao_cao.md) | {audit['reused']} | {audit['new']} | "
                     f"{audit['executed_or_reused']} | {fmt(best, 'esr', '×')} ở {budget_label(best['budget'])} {best['arm']} | "
                     f"[Gaps]({dirname}/tables/campaign_evidence_gaps.csv) |")
        print(f"Updated {dirname}: 11 sections, 8 figure pairs, {audit['executed_or_reused']} audited cases.")
    index.extend(_build_cross_checkpoint_tables(summary_rows))
    index.extend([
        "",
        "ESR điểm dùng AR cùng phiên trên GPU ghi trong từng bảng. Các giá trị trong ngoặc vuông là CI 95% khi có. Không so sánh trực tiếp speedup giữa các phiên khác GPU hoặc backend nếu không có AR ghép cùng phiên.",
        "",
        f"{link('Audit 58/58 job và nguồn', CAMPAIGN / 'coverage_report.md', PACK)} · "
        "[Kế hoạch chạy bù](KE_HOACH_THUC_NGHIEM_BO_SUNG_5_CHECKPOINT.md) · "
        "[Template](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md)",
    ])
    (PACK / "README.md").write_text("\n\n".join(index[:2]) + "\n\n" + "\n".join(index[2:]) + "\n")


if __name__ == "__main__":
    main()
