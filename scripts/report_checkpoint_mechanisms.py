"""Rebuild the attention and fixed-trajectory replay sections from audited artifacts.

Run from the repository root with python -m scripts.report_checkpoint_mechanisms.
Historical Sparrow attention uses the archived zstd stream without expanding it on disk.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import subprocess

import numpy as np

from scripts.audit_checkpoint_followup import replay_slot_rows
from src.analyze.Validate_Sparrow_hypothesises.analyze_dflash_distribution_replay import _aggregate


CAMPAIGN = Path("results/checkpoint_followup_campaign_20261205")
REPORTS = Path("markdown/Sieu_tonghop_danhgia_checkpoints")
BALANCED_REPLAY = Path("results/adaptive_retention_collection_20261120/replay")
MODELS = {
    "Balanced": ("DFlash_Balanced", (5, 9, 13, 17), (29, 32)),
    "E2": ("DFlash_Sparrow_E2", (6, 10, 14, 18), ()),
    "Smatched": ("DFlash_Sparrow_Smatched", (8, 12, 16, 20), ()),
    "Self-Distill": ("DFlash_Visual10_Self_Distill", (7, 11, 15, 19), (30, 31, 33, 34)),
    "DSpark": ("DSpark_Balanced", (38, 39, 40, 41), (55, 56, 57, 58)),
}
ARMS = dict(full="Full", zero="Zero", cut="Cut", retained_75="Ret75",
            retained_50="Ret50", retained_25="Ret25")
REGIONS = {
    "visual": "Visual",
    "question_text": "Câu hỏi",
    "answer_hint": "Gợi ý",
    "other_text": "Text khác",
    "other_prompt_context": "Prompt khác",
    "generated_target_hidden": "Target đã sinh",
    "cached_draft": "Draft cache",
    "current_draft_query": "Draft hiện tại",
}
BUDGETS = (400, 3000, 13000, 25000)
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261204


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        yield from csv.DictReader(source)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, mean=None, ci95_low=None, ci95_high=None)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(values), size=(BOOTSTRAP_REPS, len(values))
    )
    low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
    return dict(n=len(values), mean=values.mean(), ci95_low=low, ci95_high=high)


def to_float(value):
    return float(value) if value not in (None, "") else np.nan


def archive(model):
    return Path(f"results/sparrow_{model.lower()}_3b_eval_20261204")


def job_path(number):
    return CAMPAIGN / f"p{4 if number >= 38 else 2}-{number:03d}"


def attention_case_groups(job, include):
    source = job / "analysis/case_attention_summary.csv"
    config_path = job / "run_config.json"
    config = read_json(config_path) if config_path.is_file() else {}
    groups = defaultdict(dict)
    for row in read_csv(source):
        if row["visual_condition"] not in include:
            continue
        if row["status"] not in ("ok", "mismatch"):
            raise ValueError(f"Invalid attention case in {source}: {row['row_id']}")
        arm = ARMS[row["visual_condition"]]
        key = int(row["target_visual_tokens"]), arm
        sample = row["sample_id"]
        if sample in groups[key]:
            raise ValueError(f"Duplicate attention case in {source}: {key}, {sample}")
        groups[key][sample] = row
    return groups, source, config


def deployed_attention_layers(path):
    """Reduce compacted cells to equal-weight forward means by layer."""
    sums = defaultdict(lambda: np.zeros(4 + 2 * len(REGIONS)))
    for row in read_csv(path):
        key = int(row["target_visual_tokens"]), ARMS[row["visual_condition"]], int(row["layer_index"])
        count = int(row["n_forward_records"])
        fields = ["mean_query_count", "mean_key_count", "mean_valid_query_head_rows"]
        fields += [f"mean_{kind}_{region}_by_head"
                   for kind in ("mass", "density") for region in REGIONS]
        sums[key] += count * np.array([1, *(float(row[field]) for field in fields)])
    return sums


def archived_attention_layers(path):
    """Read regional head means from the original stream, omitting large query matrices."""
    sums = defaultdict(lambda: np.zeros(4 + 3 * len(REGIONS)))
    with subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            prefix, delimiter, _ = line.partition(b',"region_mass_by_query_head":')
            if not delimiter:
                raise ValueError(f"Unexpected attention JSONL layout in {path}")
            row = json.loads(prefix + b"}")
            condition = row["visual_condition"]
            if condition not in ("full", "zero", "cut"):
                continue
            key = row["target_visual_tokens"], ARMS[condition], row["layer_index"]
            regions = list(row["region_key_counts"])
            if regions != list(REGIONS):
                raise ValueError(f"Unexpected attention regions in {path}: {regions}")
            sums[key] += np.r_[
                1, row["query_count"], row["key_count"], row["valid_query_head_rows"],
                np.mean(row["region_mass_by_head"], axis=0),
                np.mean(row["region_density_by_head"], axis=0),
                list(row["region_key_counts"].values()),
            ]
        if proc.wait():
            raise RuntimeError(f"Could not read {path}")
    return sums


def attention_layers(sums, source, cohort_size, run_id):
    rows = []
    for (budget, arm, layer), values in sorted(sums.items()):
        count = int(values[0])
        mean = values / count
        for index, region in enumerate(REGIONS):
            mass, density = mean[4 + index], mean[4 + len(REGIONS) + index]
            exact_keys = len(mean) == 4 + 3 * len(REGIONS)
            region_keys = mean[4 + 2 * len(REGIONS) + index] if exact_keys else None
            if arm == "Cut" and region == "visual":
                region_keys = 0
            rows.append(dict(
                budget=budget, arm=arm, layer=layer, region=region, n_cohort_videos=cohort_size,
                n_forward_records=count, mean_query_count=mean[1], mean_total_key_count=mean[2],
                mean_valid_query_head_rows=mean[3], mean_region_key_count=region_keys,
                mass=mass, density_by_forward=density if region_keys != 0 else None,
                aggregation="equal_weight_forward_head_means", capture_run_id=run_id, source=str(source),
            ))
    return rows


def build_attention(model, numbers):
    summary, contrasts, layers = [], [], []
    jobs = [(job_path(number), set(ARMS), "campaign") for number in numbers]
    if model in ("E2", "Smatched"):
        jobs.append((archive(model) / "visualcut_attention", {"full", "zero", "cut"}, "archived"))
    for job, arms, protocol in jobs:
        groups, source, config = attention_case_groups(job, arms)
        model_archive = protocol == "archived"
        run_id = config["run_id"]
        layer_source = job / "analysis" / (
            "attention_forward_summaries.jsonl.zst" if model_archive
            else "attention_round_position_summary.csv"
        )
        layer_sums = (archived_attention_layers if model_archive else deployed_attention_layers)(layer_source)
        layers += attention_layers(layer_sums, layer_source, 50, run_id)

        for (budget, arm), cases in sorted(groups.items()):
            if len(cases) != 50:
                raise ValueError(f"Wrong attention cohort size in {source}: {budget}, {arm}")
            metrics = ("tau_proposal", "tau_effective", "attention_entropy",
                       "attention_normalized_entropy", *(f"{r}_{m}" for r in REGIONS for m in ("mass", "density")))
            for metric in metrics:
                stats = bootstrap([to_float(cases[sample][metric]) for sample in sorted(cases)])
                summary.append(dict(
                    budget=budget, arm=arm, selector=config["visual_selector"] if arm.startswith("Ret") else "",
                    cohort_size=len(cases), metric=metric, **stats, capture_run_id=run_id,
                    protocol=protocol, source=str(source),
                ))

        for budget in BUDGETS:
            present = [arm for arm in ARMS.values() if (budget, arm) in groups]
            for reference, arm in combinations(present, 2):
                if (reference, arm) == ("Zero", "Cut"):
                    reference, arm = arm, reference
                current, baseline = groups[budget, arm], groups[budget, reference]
                if current.keys() != baseline.keys():
                    raise ValueError(f"Unpaired attention sample IDs in {source}: {budget}")
                if any(current[s]["target_output_hash"] != baseline[s]["target_output_hash"]
                       for s in current):
                    raise ValueError(f"Attention target trajectory varies by arm in {source}: {budget}")
                for metric in ("tau_proposal", "tau_effective", "visual_mass", "visual_density",
                               "generated_target_hidden_mass"):
                    stats = bootstrap([to_float(current[s][metric]) - to_float(baseline[s][metric])
                                       for s in sorted(current)])
                    contrasts.append(dict(
                        budget=budget, contrast=f"{arm}-{reference}", arm=arm, reference=reference,
                        metric=metric, **stats, capture_run_id=run_id, protocol=protocol, source=str(source),
                    ))
    return summary, contrasts, layers


def audit_replay_counts(rows, expected):
    grouped = defaultdict(dict)
    for row in rows:
        budget, arm, slot = int(row["budget"]), ARMS[row["arm"]], int(row["slot"])
        sample = row["sample_id"]
        counts = [int(row[field]) for field in ("valid", "reached", "accepted", "first_rejected", "hit_top_1")]
        valid, reached, accepted, rejected, hit = counts
        key = budget, arm, slot
        if sample in grouped[key] or sample not in expected:
            raise ValueError(f"Unexpected replay slot row: {key}, {sample}")
        if not 0 <= accepted <= min(hit, reached) <= valid or not 0 <= hit <= valid:
            raise ValueError(f"Impossible replay counts: {key}, {sample}, {counts}")
        if reached != accepted + rejected or (slot == 1 and valid != reached):
            raise ValueError(f"Inconsistent replay risk set: {key}, {sample}, {counts}")
        grouped[key][sample] = counts
    for (budget, arm, slot), rows in grouped.items():
        other = "Full" if arm == "Cut" else "Cut"
        paired = grouped[budget, other, slot]
        if rows.keys() != paired.keys() or any(rows[s][0] != paired[s][0] for s in rows):
            raise ValueError(f"Replay arms disagree about valid slots: {budget}, {arm}, {slot}")
        if slot == 1 and rows.keys() != expected:
            raise ValueError(f"Replay slot 1 cohort mismatch: {budget}, {arm}")
        if slot > 1:
            prev = grouped[budget, arm, slot - 1]
            if any(rows[s][1] > prev[s][2] for s in rows):
                raise ValueError(f"Replay prefix grew after rejection: {budget}, {arm}, {slot}")
    return grouped


SLOT_METRICS = {"survival": (2, 0), "hazard": (3, 1), "hit1": (4, 0)}


def ratio(counts, metric):
    numerator, denominator = SLOT_METRICS[metric]
    return counts[numerator] / counts[denominator] if counts[denominator] else np.nan


def build_replay(model, numbers):
    summary, slots, contrasts = [], [], []
    jobs = [(job_path(number), "campaign") for number in numbers]
    if model in ("E2", "Smatched"):
        jobs.append((archive(model) / "replay_merged_200", "archived_128"))
    if model == "Balanced":
        jobs.append((BALANCED_REPLAY, "archived_256"))

    for job, protocol in jobs:
        config = read_json(job / "run_config.json")
        run_id = config["run_id"]
        meta = dict(
            replay_run_id=run_id, protocol=protocol, max_new_tokens=config["max_new_tokens"],
            target_backend=config["target_attention"], draft_backend=config["draft_attention"],
        )
        expected = set(config["selected_sample_ids"])
        source = job / "analysis/summary.json"
        if protocol == "archived_256":
            aggregate = _aggregate(job, bootstrap_reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)
            source = job / "pairs"
        else:
            aggregate = read_json(source)
        if set(aggregate["selected_sample_ids"]) != expected or len(expected) != 50:
            raise ValueError(f"Wrong replay cohort in {job}")
        if aggregate["pair_count"] != 50 * len(config["budgets"]):
            raise ValueError(f"Wrong replay pair count in {job}")
        for row in aggregate["summary_rows"]:
            summary.append(dict(
                budget=row["target_visual_tokens"], **row, **meta,
                bootstrap_reps=aggregate["bootstrap"]["replicates"],
                bootstrap_seed=aggregate["bootstrap"]["seed"], source=str(source),
            ))

        if protocol == "campaign":
            source = job / "analysis/slot_risk_by_sample.csv"
            raw_counts = read_csv(source)
        else:
            source = job / "pairs"
            raw_counts = replay_slot_rows(sorted(source.glob("*.jsonl.gz")))
        grouped = audit_replay_counts(raw_counts, expected)
        for (budget, arm, slot), rows in sorted(grouped.items()):
            valid, reached, accepted, rejects, hit = np.asarray(list(rows.values())).sum(axis=0)
            for metric in SLOT_METRICS:
                stats = bootstrap([ratio(rows[s], metric) for s in sorted(rows)])
                slots.append(dict(
                    budget=budget, arm=arm, slot=slot, metric=metric, **stats,
                    n_valid_videos=len(rows), n_risk_videos=sum(r[1] > 0 for r in rows.values()),
                    valid_blocks=valid, risk_set_count=reached, accepted_prefix=accepted,
                    first_rejections=rejects, hit_top_1_count=hit, **meta, source=str(source),
                ))
                if arm == "Cut":
                    full = grouped[budget, "Full", slot]
                    delta = bootstrap([ratio(rows[s], metric) - ratio(full[s], metric)
                                       for s in sorted(rows)])
                    contrasts.append(dict(
                        budget=budget, slot=slot, contrast="Cut-Full", metric=metric,
                        **delta, **meta, source=str(source),
                    ))
    return summary, slots, contrasts


ARM_COLORS = dict(Full="#245473", Zero="#8a6c10", Cut="#a33849", Ret75="#267a6a",
                  Ret50="#795ca9", Ret25="#59616f")
BUDGET_LABELS = ("400", "3K", "13K", "25K")


def interval_line(axis, x, means, lows, highs, **kwargs):
    means = np.asarray(means, dtype=float)
    lows, highs = np.asarray(lows, dtype=float), np.asarray(highs, dtype=float)
    line, = axis.plot(x, means, lw=1.9, marker="o", ms=4, **kwargs)
    axis.fill_between(x, lows, highs, color=line.get_color(), alpha=.12)


def budget_axis(axis):
    axis.set_xticks(range(len(BUDGETS)), labels=BUDGET_LABELS)
    axis.set_xlabel("Budget visual")


def save_figure(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})


def attention_figure(model, path, summary, layers):
    import matplotlib.pyplot as plt

    index = {(r["budget"], r["arm"], r["metric"]): r for r in summary}
    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.1), layout="constrained")
    fig.suptitle(f"F3 · Phân bổ attention của {model}", fontsize=18, fontweight="bold")

    def series(axis, arm, metric, label, color=None):
        rows = [index[budget, arm, metric] for budget in BUDGETS]
        interval_line(axis, range(len(BUDGETS)), *([r[k] for r in rows]
                      for k in ("mean", "ci95_low", "ci95_high")), label=label, color=color)

    for region in ("visual", "question_text", "other_text", "other_prompt_context",
                   "generated_target_hidden", "current_draft_query"):
        series(axes[0, 0], "Full", f"{region}_mass", REGIONS[region])
    axes[0, 0].set_title("Vùng attention · Full", loc="left")
    axes[0, 0].set_ylabel("Mass")
    axes[0, 0].legend(ncol=2, fontsize=8)

    panels = ((axes[0, 1], "visual_mass", "Visual mass"),
              (axes[0, 2], "visual_density", "Visual density / key"),
              (axes[1, 2], "generated_target_hidden_mass", "Mass trên target đã sinh"))
    for axis, metric, label in panels:
        for arm, color in ARM_COLORS.items():
            if metric == "visual_density" and arm == "Cut":
                continue
            series(axis, arm, metric, arm, color)
        axis.set_title(label, loc="left")
    axes[0, 1].legend(ncol=3, fontsize=8)
    axes[0, 2].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    for axis in [*axes[0], axes[1, 2]]:
        budget_axis(axis)

    matrix_index = {(r["arm"], r["layer"], r["region"]): r["mass"] for r in layers
                    if r["budget"] == 25000 and r["arm"] in ("Full", "Cut")}
    layer_ids = sorted({layer for _, layer, _ in matrix_index})
    arrays = [np.array([[matrix_index[arm, layer, region] for region in REGIONS]
                        for layer in layer_ids]) for arm in ("Full", "Cut")]
    vmax = max(a.max() for a in arrays)
    for axis, arm, mass in zip(axes[1, :2], ("Full", "Cut"), arrays):
        image = axis.imshow(mass, vmin=0, vmax=vmax, aspect="auto", cmap="Blues")
        axis.set_xticks(range(len(REGIONS)), REGIONS.values(), rotation=38, ha="right", fontsize=8)
        axis.set_yticks(range(len(layer_ids)), layer_ids)
        axis.set_title(f"25K · {arm}", loc="left")
        axis.set_ylabel("Tầng draft")
        for layer_index, row in enumerate(mass):
            for region_index, value in enumerate(row):
                axis.text(region_index, layer_index, f"{value:.2f}", ha="center", va="center",
                          fontsize=7.5, color="white" if value > vmax * .63 else "#13243a")
    fig.colorbar(image, ax=axes[1, :2], shrink=.8, label="Mass", pad=.03)
    save_figure(fig, path)
    plt.close(fig)


def replay_figure(model, path, summary, slots):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.0), layout="constrained")
    fig.suptitle(f"F5 · Full/Cut trên quỹ đạo cố định của {model}", fontsize=18, fontweight="bold")
    budget_positions = {budget: index for index, budget in enumerate(BUDGETS)}
    style = {"campaign": ("#245473", "128 token · bổ sung"),
             "archived_128": ("#267a6a", "128 token · lưu trữ"),
             "archived_256": ("#a33849", "256 token · lịch sử")}
    for axis, metric, title in ((axes[0, 0], "jsd_bits_full_vocab", "JSD · bit"),
                                (axes[0, 1], "top1_changed", "Tỷ lệ đổi top-1")):
        for protocol, (color, label) in style.items():
            rows = sorted((r for r in summary if r["metric"] == metric and r["protocol"] == protocol),
                          key=lambda r: r["budget"])
            if not rows:
                continue
            x = [budget_positions[r["budget"]] for r in rows]
            y = np.array([r["mean"] for r in rows])
            low = np.array([r["ci95_low"] for r in rows])
            high = np.array([r["ci95_high"] for r in rows])
            axis.errorbar(x, y, yerr=[y - low, high - y], fmt="o", color=color, capsize=3, label=label)
        axis.set_title(title, loc="left")
        budget_axis(axis)
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set_ylim(bottom=0)

    source_25k = next(r for r in summary if r["budget"] == 25000)["max_new_tokens"]
    slot_panels = ((axes[0, 2], "hit1", "Hit@1 · mọi slot hợp lệ"),
                   (axes[1, 0], "survival", "Prefix survival"),
                   (axes[1, 1], "hazard", "First-rejection hazard"),
                   (axes[1, 2], "risk_set_count", "Số block còn trong risk set"))
    for axis, metric, title in slot_panels:
        risk_set = metric == "risk_set_count"
        for arm in ("Full", "Cut"):
            rows = [r for r in slots if r["budget"] == 25000 and r["arm"] == arm
                    and r["metric"] == ("hazard" if risk_set else metric)]
            x = [r["slot"] for r in rows]
            if risk_set:
                axis.plot(x, [r["risk_set_count"] for r in rows], marker="o", ms=4,
                          color=ARM_COLORS[arm], label=arm)
            else:
                interval_line(axis, x, *([r[k] for r in rows] for k in ("mean", "ci95_low", "ci95_high")),
                              label=arm, color=ARM_COLORS[arm])
            axis.set_xticks(x)
        axis.set_ylim(bottom=0, top=None if risk_set else 1)
        axis.set_title(f"{title} · 25K", loc="left")
        axis.set_xlabel(f"Slot draft · cap {source_25k} token")
    axes[0, 2].legend(fontsize=8)
    save_figure(fig, path)
    plt.close(fig)


def budget_label(budget):
    return BUDGET_LABELS[BUDGETS.index(budget)]


def fmt_interval(row, mean="mean", lo="ci95_low", hi="ci95_high", precision=3):
    if row[mean] is None or row[mean] == "":
        return "N/A"
    value = float(row[mean])
    if row[lo] is None or row[lo] == "":
        return f"{value:.{precision}f}"
    return f"{value:.{precision}f} [{float(row[lo]):.{precision}f}, {float(row[hi]):.{precision}f}]"



def timing_context(root):
    source = root / "tables/campaign_timing_summary.csv"
    metrics = ("tau_proposal", "tau_effective", "esr", "dsr")
    groups = {"Full": "sweep", "Cut": "sweep", "Zero": "zero"}
    index = {}
    for row in read_csv(source):
        if row["dataset"] == "vdc" and row["group"] == groups.get(row["arm"]):
            key = int(row["budget"]), row["arm"]
            if key in index:
                raise ValueError(f"Duplicate timing row in {source}: {key}")
            index[key] = row
    lines = [
        "### Sinh tự do VDC cho Full, Zero và Cut", "",
        "| Budget | Arm | N timing | τ proposal | τ effective | ESR × | DSR × | Phiên timing |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for budget in BUDGETS:
        for arm in groups:
            timing = index[budget, arm]
            row = [budget_label(budget), arm, timing["n"]]
            row.extend(fmt_interval(timing, metric, f"{metric}_lo", f"{metric}_hi")
                       for metric in metrics)
            row.append(f"`{timing['run_id']}` · {timing['backend']}")
            lines.append("| " + " | ".join(row) + " |")
    return [*lines, ""]


def write_section(model, root, attention, replay):
    a_summary, a_contrasts, _ = attention
    r_summary, r_slots, r_contrasts = replay
    attn = {(r["budget"], r["arm"], r["metric"]): r for r in a_summary}
    attn_delta = {(r["budget"], r["contrast"]): r for r in a_contrasts if r["metric"] == "tau_effective"}
    rep = {(r["budget"], r["metric"]): r for r in r_summary}
    slot_one = {r["budget"]: r for r in r_contrasts if r["slot"] == 1 and r["metric"] == "hit1"}
    audit_link = ("../../../results/checkpoint_followup_campaign_20261205/final_reports/"
                  f"{root.name}/timing_links.jsonl")

    lines = [
        "## 5. Nhóm 1B · VisualCut và attention", "",
        "Zero giữ vị trí visual và triệt giá trị feature visual ở drafter. Cut bỏ các vị trí "
        "visual khỏi drafter. Ret75, Ret50 và Ret25 giữ một phần vị trí bằng selector "
        "temporal_spatial. Có 50 video tại mỗi ô budget × arm, tổng 1.200 capture.", "",
        "Bốn chỉ số sinh tự do τ proposal, τ effective, ESR và DSR theo đúng budget/arm "
        "nằm trong bảng timing VDC, với run ID và backend của phép đo. Audit liên kết exact "
        "ghi 0/1.600 khóa cơ chế có đủ bằng chứng ghép timing sạch cho checkpoint này. "
        "Bảng dưới đây trích ba arm can thiệp. Các chỉ số timing mô tả cohort và "
        "cấu hình timing tương ứng. Các arm Ret có đủ bốn chỉ số trong CSV nguồn. "
        f"[Bảng timing VDC](tables/campaign_timing_summary.csv) · [Audit liên kết]({audit_link})", "",
    ]
    lines.extend(timing_context(root))
    if model in ("E2", "Smatched"):
        lines.extend([
            "Full, Zero và Cut dùng 600 capture eager lưu trữ ngày 04/12. "
            "Các arm Ret dùng 600 capture mới. Các contrast dưới đây ghép ca trong "
            "cùng phiên capture và cùng quỹ đạo AR. Dữ liệu prefix lịch sử có bảng nguồn riêng. "
            "[Audit capture lưu trữ](tables/attention_audit.csv)", "",
        ])
    lines.extend([
        "| Budget | Zero − Full · Δτ effective capture | Cut − Full · Δτ effective capture | "
        "Zero − Cut · Δτ effective capture |",
        "|---|---:|---:|---:|",
    ])
    for budget in BUDGETS:
        row = [fmt_interval(attn_delta[budget, label]) for label in ("Zero-Full", "Cut-Full", "Zero-Cut")]
        lines.append(f"| {budget_label(budget)} | " + " | ".join(row) + " |")
    lines.extend([
        "", "| Budget | Arm | Visual mass | Visual density/key | Mass trên target đã sinh |",
        "|---|---|---:|---:|---:|",
    ])
    for budget in BUDGETS:
        for arm in ARMS.values():
            metrics = ("visual_mass", "visual_density", "generated_target_hidden_mass")
            row = [fmt_interval(attn[budget, arm, metric], precision=6 if metric == "visual_density" else 3)
                   for metric in metrics]
            lines.append(f"| {budget_label(budget)} | {arm} | " + " | ".join(row) + " |")
    mass_low = attn[400, "Full", "visual_mass"]["mean"]
    mass_high = attn[25000, "Full", "visual_mass"]["mean"]
    density_low = attn[400, "Full", "visual_density"]["mean"]
    density_high = attn[25000, "Full", "visual_density"]["mean"]
    zero_25k = attn[25000, "Zero", "visual_mass"]["mean"]
    generated_full = attn[25000, "Full", "generated_target_hidden_mass"]["mean"]
    generated_cut = attn[25000, "Cut", "generated_target_hidden_mass"]["mean"]
    lines.extend([
        "", f"Trong capture Full từ 400 đến 25K, visual mass đổi từ {mass_low:.3f} lên "
        f"{mass_high:.3f}, còn density/key đổi từ {density_low:.2e} xuống {density_high:.2e}. "
        f"Ở 25K, Zero vẫn nhận {zero_25k:.3f} visual mass. Mass trên target đã sinh là "
        f"{generated_full:.3f} ở Full và {generated_cut:.3f} ở Cut. Các số đo này mô tả "
        "phân bổ attention khi giá trị hoặc vị trí visual thay đổi. "
        "Replay bên dưới đo hướng thay đổi của dự đoán trên target cố định.", "",
        "Mass cấp video lấy tổng trọng số của vùng chia cho số hàng query–head hợp lệ. "
        "Density cấp video lấy tổng trọng số chia cho tổng số key vùng qua các hàng đó. "
        "Cut có 0 visual key nên visual density là N/A. Bảng cấp video lấy trung bình đều "
        "theo video, với CI percentile 95% từ 2.000 lượt bootstrap. Contrast tính hiệu "
        "trong từng video trước khi lấy trung bình.", "",
        "F3 dùng CI cấp video cho các đường budget. Heatmap lấy trung bình đều theo "
        "forward của mass đã gộp head/query, với cùng thang màu cho Full và Cut. "
        "Bảng theo layer ghi số forward, số query và tổng số key trung bình. "
        "Bản nén mới giữ density từng nhóm forward, bỏ ID video và số key riêng từng "
        "vùng nên heatmap dùng thống kê mô tả cấp forward. "
        "[Tổng hợp capture](tables/campaign_attention_summary.csv) · "
        "[Contrast capture](tables/campaign_attention_contrasts.csv) · "
        "[Mass, density và số key theo layer](tables/campaign_attention_by_layer.csv)", "",
        "![F3 · Phân bổ attention theo budget và layer](figures/F3_campaign_attention.png)", "",
        "[PDF F3](figures/F3_campaign_attention.pdf)", "",
        "## 6. Nhóm 2 · Fixed-trajectory replay", "",
        "Mỗi budget có 50 cặp Full/Cut. Hai nhánh trong một cặp dùng chung target greedy IDs, "
        "vị trí proposal, lịch anchor và mask theo vòng Full. Cut bỏ visual key ở drafter, "
        "target giữ visual context. JSD lấy trên toàn bộ vocabulary theo đơn vị bit. "
        "Hit@1 so argmax của proposal với token target tại vị trí replay. "
        "Bảng sinh tự do ở mục 5 cung cấp τ proposal, τ effective, ESR, DSR và run ID "
        "của Full/Cut trên các lượt timing riêng. "
        f"[Bảng timing VDC](tables/campaign_timing_summary.csv) · [Audit liên kết]({audit_link})", "",
    ])
    if model == "Balanced":
        lines.extend([
            "400 và 13K dùng replay bổ sung với cap 128 token. 3K và 25K "
            "tái dùng cặp cố định lưu trữ với cap 256 token. Các điểm khác cap biểu thị "
            "hai protocol. Panel theo slot của 25K dùng protocol 256 token. "
            "[Audit replay lưu trữ](tables/replay_audit.csv)", "",
        ])
    elif model in ("E2", "Smatched"):
        lines.extend([
            "200 cặp dùng replay lưu trữ cap 128 token. Risk set và CI theo slot được "
            "tính lại trực tiếp từ các cặp gốc. [Audit replay lưu trữ](tables/replay_audit.csv)", "",
        ])
    elif model == "DSpark":
        lines.extend([
            "Bốn budget dùng replay DSpark cap 128 token theo đường proposal Markov. "
            "Job 400 và 13K phục hồi bằng bản target local đã được xác nhận trùng weights "
            "và các asset model/processor với bản snapshot. "
            "[Provenance phục hồi](../../../results/checkpoint_followup_campaign_20261205/dspark_replay_recovery_provenance.json)", "",
        ])
    elif model == "Self-Distill":
        lines.extend([
            "Hai arm Full/Cut đều dùng checkpoint student và cap 128 token. "
            "Replay Ret10 với teacher tháng 11 giữ phạm vi trong audit lịch sử. "
            "[Audit Ret10 lịch sử](tables/selfdistill_legacy_replay_audit.csv)", "",
        ])
    lines.extend([
        "| Budget | Cap token | N cặp | JSD bit | Top-1 changed | Hit@1 Full | Hit@1 Cut | "
        "Δ Hit@1 | Δ Hit@1 slot 1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for budget in BUDGETS:
        jsd, top1, hit = [rep[budget, metric] for metric in ("jsd_bits_full_vocab", "top1_changed", "target_hit_top_1")]
        row = [
            budget_label(budget), str(jsd["max_new_tokens"]), str(jsd["sample_count"]),
            fmt_interval(jsd), fmt_interval(top1),
            fmt_interval(hit, "full_mean", "full_ci95_low", "full_ci95_high"),
            fmt_interval(hit, "cut_mean", "cut_ci95_low", "cut_ci95_high"),
            fmt_interval(hit, "delta_cut_minus_full_mean"), fmt_interval(slot_one[budget]),
        ]
        lines.append("| " + " | ".join(row) + " |")
    jsd_25k = rep[25000, "jsd_bits_full_vocab"]
    hit_25k = rep[25000, "target_hit_top_1"]
    slot3 = {r["arm"]: r for r in r_slots if r["budget"] == 25000 and r["metric"] == "survival" and r["slot"] == 3}
    lines.extend([
        "", f"Ở 25K, JSD là {fmt_interval(jsd_25k)} bit và Δ Hit@1 Cut − Full là "
        f"{fmt_interval(hit_25k, 'delta_cut_minus_full_mean')}. Tại slot 1 hiệu là "
        f"{fmt_interval(slot_one[25000])}. Prefix survival qua slot 3 là "
        f"{slot3['Full']['mean']:.3f} với Full và {slot3['Cut']['mean']:.3f} với Cut. "
        "JSD định lượng thay đổi phân phối. Hit@1 và survival cho biết hướng thay đổi "
        "của dự đoán đúng và của prefix trên lịch anchor đã cố định.", "",
        "Prefix survival tại slot k dùng số block khớp target qua k chia cho số block "
        "có slot k hợp lệ. First-rejection hazard chia số từ chối đầu tiên tại k cho "
        "risk set, gồm block có k hợp lệ và đã vượt mọi slot trước đó. Hit@1 tính trên "
        "mọi block có slot hợp lệ, gồm các slot sau lần từ chối đầu tiên. Cuối quỹ đạo "
        "chỉ đếm các slot quan sát được. Hazard hết risk set ghi N/A. "
        "Các tỷ lệ lấy trung bình trong video trước khi bootstrap video. Contrast "
        "chỉ dùng video có mẫu số dương ở cả hai arm. "
        "[Tổng hợp replay](tables/campaign_replay_summary.csv) · "
        "[Risk set và thống kê slot](tables/campaign_replay_slots.csv) · "
        "[Contrast slot](tables/campaign_replay_slot_contrasts.csv)", "",
        "![F5 · Phân phối proposal và rủi ro theo slot](figures/F5_campaign_replay.png)", "",
        "[PDF F5](figures/F5_campaign_replay.pdf)", "",
    ])
    (root / "mechanisms.md").write_text("\n".join(lines), encoding="utf-8")


def emit(model, attention, replay):
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    root = REPORTS / MODELS[model][0]
    named = dict(zip(("attention_summary", "attention_contrasts", "attention_by_layer",
                      "replay_summary", "replay_slots", "replay_slot_contrasts"), [*attention, *replay]))
    for name, rows in named.items():
        write_csv(root / f"tables/campaign_{name}.csv", rows)
    attention_figure(model, root / "figures/F3_campaign_attention", attention[0], attention[2])
    replay_figure(model, root / "figures/F5_campaign_replay", replay[0], replay[1])
    write_section(model, root, attention, replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append", help="Repeat to select multiple models.")
    args = parser.parse_args()
    models = args.model or MODELS
    with ProcessPoolExecutor(max_workers=min(len(models), 5)) as workers:
        pending = {}
        for model in models:
            _, attention_jobs, replay_jobs = MODELS[model]
            pending[model] = (
                workers.submit(build_attention, model, attention_jobs),
                workers.submit(build_replay, model, replay_jobs),
            )
        for model, (attention, replay) in pending.items():
            emit(model, attention.result(), replay.result())
            print(f"Wrote {model} mechanisms", flush=True)


if __name__ == "__main__":
    main()
