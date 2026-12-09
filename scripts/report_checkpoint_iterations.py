"""Build S1/S2 report tables and figures from preserved VDC50 artifacts."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from scripts.audit_checkpoint_followup import replay_slot_rows

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CAMPAIGN = RESULTS / "checkpoint_followup_campaign_20261205"
REUSE = RESULTS / "checkpoint_diagnostics_reuse_20261205"
REPORTS = ROOT / "markdown" / "Sieu_tonghop_danhgia_checkpoints"

CANDIDATES = {
    "Balanced": "DFlash_Balanced",
    "E2": "DFlash_Sparrow_E2",
    "Smatched": "DFlash_Sparrow_Smatched",
    "Self-Distill": "DFlash_Visual10_Self_Distill",
    "DSpark": "DSpark_Balanced",
}
SPARROW_RUNS = {
    label: RESULTS / f"sparrow_{label.lower()}_3b_eval_20261204"
    for label in ("E2", "Smatched")
}
MODEL_NAMES = dict(balanced="Balanced", e2="E2", smatched="Smatched",
                   sdistill="Self-Distill", dspark="DSpark")
ARM_NAMES = {
    "full": "Full", "zero": "Zero", "cut": "Cut",
    "retained_75": "Ret75", "retained_50": "Ret50", "retained_25": "Ret25",
}
COLORS = {
    "Full": "#16437a", "Ret75": "#6591d4", "Ret50": "#00695c",
    "Ret25": "#5e6c2f", "Ret10": "#a66c00", "Cut": "#b34531", "Zero": "#836195",
}
BUDGETS = (400, 3000, 13000, 25000)
COUNT_FIELDS = ("valid", "reached", "accepted", "first_rejected", "hit_top_1")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def audited_sources(model, component, filename):
    """Read only the retained source named and hashed in each receipt."""
    for path in sorted(CAMPAIGN.glob("p*/audit_receipt.json")):
        audit = json.loads(path.read_text())
        if audit["component"] != component or model not in audit["checkpoints"]:
            continue
        hashes = audit["compaction"]["preserved_source_sha256"]
        source, = [name for name in audit["sources"] if Path(name).name == filename]
        source_path = ROOT / source
        digest = hashlib.sha256()
        with source_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != hashes[source]:
            raise ValueError(f"Hash mismatch: {source_path}")
        yield audit, source_path


def valid_rounds(arm):
    """Align verified rounds with emitted output, excluding all censored rounds."""
    accepted = arm["accepted_draft_tokens_per_round"]
    capacities = arm["proposal_capacity_per_round"]
    effective = arm["effective_tokens_per_round"]
    eligible = arm["valid_acceptance_rounds"]
    output_tokens = arm["spec_output_tokens"]
    if (len({len(accepted), len(capacities), len(effective), len(eligible)}) != 1
            or sum(eligible) != arm["rounds"]
            or sum(a for a, keep in zip(accepted, eligible) if keep) != arm["accepted_draft_tokens"]
            or sum(effective) + 1 != output_tokens):
        raise ValueError("Round trace does not reconcile with case counters")
    position = 1
    for index, (length, cap, emitted, keep) in enumerate(
        zip(accepted, capacities, effective, eligible), 1
    ):
        if keep:
            if not 0 <= length <= cap or emitted != length + 1:
                raise ValueError("Unexpected capacity or commit count in valid round")
            yield index, min(3, 1 + 3 * position // output_tokens), length, cap, emitted
        position += emitted


def free_decode(model):
    """Read historical clean SDPA traces after their per-case reuse audit."""
    mapping = {
        "Balanced": ("E2", "Bal_"),
        "E2": ("E2", "E2_"),
        "Smatched": ("Smatched", "Smatched_"),
        "Self-Distill": ("E2", "SDist_"),
    }
    if model not in mapping:
        return [], [], []
    run, prefix = mapping[model]
    slots = defaultdict(Counter)
    rounds = defaultdict(Counter)
    case_tau = defaultdict(dict)
    for budget in BUDGETS:
        source = SPARROW_RUNS[run] / f"vdc50_{budget}_sdpa" / "samples.jsonl"
        config = json.loads(source.with_name("run_config.json").read_text())
        seen = set()
        for row in json_lines(source):
            sample_id = row["sample_id"]
            if sample_id in seen:
                raise ValueError(f"Duplicate sample {sample_id} in {source}")
            seen.add(sample_id)
            for name, arm in row["arms"].items():
                label = name.removeprefix(prefix)
                if not name.startswith(prefix) or label not in COLORS:
                    continue
                if (arm["target_output_sha256"] != row["target_output_sha256"]
                        or (label.startswith("Ret") and arm["visual_selector"] != "temporal_spatial")):
                    raise ValueError(f"Unexpected contract: {source} {sample_id} {name}")
                key = (budget, label, sample_id, source)
                case_tau[key] = dict(tau_effective=arm["tau_effective"],
                                     spec_tokens=arm["spec_output_tokens"],
                                     first_divergence=arm["first_divergence_pos"],
                                     parity=arm["parity"])
                for index, third, length, cap, emitted in valid_rounds(arm):
                    for axis, bin_number in (("absolute_round", index),
                                             ("normalized_output_third", third)):
                        count = rounds[budget, label, axis, bin_number, source]
                        count.update(n_rounds=1, accepted_tokens=length, committed_tokens=emitted,
                                     zero_rounds=length == 0, full_rounds=length == cap)
                        count[f"L={length}"] += 1
                        count[sample_id] = 1
                    for slot in range(1, cap + 1):
                        counter = slots[budget, label, sample_id, source, slot]
                        counter.update(valid=1, reached=length >= slot - 1, accepted=length >= slot,
                                       first_rejected=length == slot - 1)
        if len(seen) != 50 or config["attention_implementation"] != "sdpa":
            raise ValueError(f"Unexpected VDC50 contract: {source}")
    slot_rows = [
        dict(budget=budget, arm=arm, sample_id=sample, source=str(path.relative_to(ROOT)),
             slot=slot, **count)
        for (budget, arm, sample, path, slot), count in slots.items()
    ]
    iteration_rows = []
    for (budget, arm, axis, index, source), count in sorted(rounds.items()):
        n = count["n_rounds"]
        iteration_rows.append(dict(
            evidence="free_decode_20261204_sdpa", budget=budget, arm=arm, axis=axis, index=index,
            n_videos=sum(k.startswith("v_") for k in count), n_rounds=n,
            n_accepted_tokens=count["accepted_tokens"], n_committed_tokens=count["committed_tokens"],
            tau_proposal=count["accepted_tokens"] / n, tau_effective=count["committed_tokens"] / n,
            zero_prefix_fraction=count["zero_rounds"] / n,
            full_block_fraction=count["full_rounds"] / n,
            prefix_histogram=json.dumps({i: count[f"L={i}"] for i in range(16)}),
            source=str(source.relative_to(ROOT)),
        ))
    return slot_rows, iteration_rows, case_tau


def replay_counts(model):
    """Combine compact follow-up counters and audited earlier raw replay by budget."""
    rows = []
    for audit, source in audited_sources(model, "replay_pair", "slot_risk_by_sample.csv"):
        if audit["checkpoints"] == [model]:
            rows.extend({**row, "source": str(source.relative_to(ROOT)),
                         "evidence": "fixed_ar_followup"}
                        for row in read_csv(source))
    previous = [
        row for row in read_csv(REUSE / "replay_audit.csv")
        if row["checkpoint"] == model and row["decision"] == "native_fixed_trajectory"
    ]
    paths = [ROOT / row["source"] for row in previous]
    sources = {row["budget"]: str(Path(row["source"]).parent) for row in previous}
    for row in replay_slot_rows(paths):
        rows.append({**row, "source": sources[str(row["budget"])],
                     "evidence": "fixed_ar_historical"})
    for row in rows:
        row["arm"] = ARM_NAMES.get(row["arm"], row["arm"])
    for budget in BUDGETS:
        cell = [row for row in rows if int(row["budget"]) == budget]
        full = {(row["sample_id"], int(row["slot"])) for row in cell if row["arm"] == "Full"}
        cut = {(row["sample_id"], int(row["slot"])) for row in cell if row["arm"] == "Cut"}
        if full != cut or len(cell) != 2 * len(full) or len({s for s, _ in full}) != 50:
            raise ValueError(f"Unexpected replay coverage: {model} budget {budget}")
        full_valid = {(row["sample_id"], int(row["slot"])): int(row["valid"])
                      for row in cell if row["arm"] == "Full"}
        if any(full_valid[row["sample_id"], int(row["slot"])] != int(row["valid"])
               for row in cell if row["arm"] == "Cut"):
            raise ValueError(f"Unmatched eligible replay blocks: {model} budget {budget}")
    return rows


def slot_summary(rows):
    by_cell = defaultdict(list)
    for row in rows:
        by_cell[row["evidence"], int(row["budget"]), row["arm"], int(row["slot"]),
                row["source"]].append(row)
    for (evidence, budget, arm, slot, source), cases in sorted(by_cell.items()):
        totals = {key: sum(int(row.get(key, 0)) for row in cases) for key in COUNT_FIELDS}
        valid, reached, accepted, rejected, hit = totals.values()
        if not 0 <= rejected == reached - accepted <= reached <= valid or hit > valid:
            raise ValueError(f"Invalid risk set: {source} {arm} slot {slot}")
        yield dict(evidence=evidence, budget=budget, arm=arm, slot=slot, n_videos=len(cases),
                   n_reached_videos=sum(int(row["reached"]) > 0 for row in cases),
                   valid=valid, reached=reached, accepted=accepted, first_rejected=rejected,
                   first_rejected_fraction=rejected / valid,
                   hazard=rejected / reached if reached else None, survival=accepted / valid,
                   hit_top_1=hit / valid if not evidence.startswith("free") else None, source=source)


ATTENTION_REGIONS = ("visual", "question_text", "answer_hint", "other_text",
                     "other_prompt_context", "generated_target_hidden", "cached_draft",
                     "current_draft_query")


def compact_attention(model):
    """Aggregate compact forward means by layer and unnormalized output position."""
    groups = defaultdict(Counter)
    for audit, source in audited_sources(model, "attention", "attention_round_position_summary.csv"):
        if audit["checkpoints"] != [model]:
            continue
        for row in read_csv(source):
            if MODEL_NAMES[row["checkpoint_name"]] != model:
                raise ValueError(f"Checkpoint mismatch: {source}")
            position = int(row["answer_position_start"])
            n = int(row["n_forward_records"])
            for axis, index in (("absolute_round", int(row["round_index"]) + 1),
                                ("absolute_output_32_token_bin", position // 32 + 1)):
                key = (int(row["target_visual_tokens"]), ARM_NAMES[row["visual_condition"]],
                       int(row["layer_index"]), axis, index, source)
                group = groups[key]
                group["n"] += n
                group["query"] += n * float(row["mean_query_count"])
                group["key"] += n * float(row["mean_key_count"])
                for region in ATTENTION_REGIONS:
                    for metric in ("mass", "density"):
                        name = f"{metric}_{region}"
                        value = row[f"mean_{name}_by_head"]
                        if value:
                            group[name] += n * float(value)
                            group[f"n_{name}"] += n
    yield from attention_rows(groups, "attention_followup_compact")


def historical_attention(model):
    """Rebuild normalized output thirds for native historical Sparrow captures."""
    run = SPARROW_RUNS[model] / "visualcut_attention"
    capture = [
        row for row in read_csv(REUSE / "attention_audit.csv")
        if row["checkpoint"] == model and row["decision"] == "native_mechanism"
    ]
    audit_by_path = defaultdict(dict)
    for row in capture:
        audit_by_path[ROOT / row["source"]][int(row["source_line"])] = row
    expected = {}
    for journal, lines in audit_by_path.items():
        for line_no, row in enumerate(json_lines(journal), 1):
            if line_no in lines:
                if row["sample_id"] != lines[line_no]["sample_id"]:
                    raise ValueError(f"Sample ID mismatch: {journal}:{line_no}")
                expected[row["row_id"]] = (len(row["speculative_output_ids"]),
                                             row["attention_capture"]["record_count"])
    groups = defaultdict(Counter)
    seen_records = Counter()
    source = run / "analysis" / "attention_forward_summaries.jsonl.zst"
    with subprocess.Popen(["zstd", "-dc", str(source)], stdout=subprocess.PIPE) as process:
        for line in process.stdout:
            # The large per-query matrix follows the per-head fields we use.
            # Skip it during JSON parsing, keeping the two stored head matrices.
            head, sep, _ = line.partition(b',"region_mass_by_query_head":')
            if not sep:
                raise ValueError(f"Unexpected historical forward schema: {source}")
            row_id = json.loads(head.split(b",", 1)[0] + b"}")["row_id"]
            if row_id not in expected:
                continue
            row = json.loads(head + b"}")
            seen_records[row_id] += 1
            tokens, _ = expected[row_id]
            position = row["answer_position_start"]
            if not 0 <= position < tokens:
                raise ValueError(f"Forward outside speculative output: {row_id}")
            key = (row["target_visual_tokens"], ARM_NAMES[row["visual_condition"]],
                   row["layer_index"], "normalized_output_third",
                   1 + 3 * position // tokens, source)
            group = groups[key]
            group["n"] += 1
            group["query"] += row["query_count"]
            group["key"] += row["key_count"]
            group[row["sample_id"]] = 1
            for index, region in enumerate(row["region_key_counts"]):
                for metric in ("mass", "density"):
                    name = f"{metric}_{region}"
                    group[name] += fmean(head_values[index] for head_values in row[f"region_{metric}_by_head"])
                    group[f"n_{name}"] += 1
        if process.wait():
            raise RuntimeError(f"Could not decompress {source}")
    if dict(seen_records) != {case: count for case, (_, count) in expected.items()}:
        raise ValueError(f"Forward record counts do not match case journals: {source}")
    yield from attention_rows(groups, "attention_historical")


def attention_rows(groups, evidence):
    for (budget, arm, layer, axis, index, source), group in sorted(groups.items()):
        n = group["n"]
        values = {}
        for region in ATTENTION_REGIONS:
            for metric in ("mass", "density"):
                name = f"{metric}_{region}"
                values[f"mean_{name}"] = group[name] / group[f"n_{name}"] if group[f"n_{name}"] else None
        yield dict(evidence=evidence, budget=budget, arm=arm, axis=axis, index=index, layer=layer,
                   n_videos=sum(k.startswith("v_") for k in group) or None, n_forward_records=n,
                   mean_query_count=group["query"] / n, mean_key_count=group["key"] / n,
                   **values, source=str(source.relative_to(ROOT)))


def write_csv(path, rows):
    columns = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def save_figure(figure, path):
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight",
                   metadata={"CreationDate": None, "ModDate": None})
    figure.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)


def curve(ax, rows, x, y, arm, **kwargs):
    points = sorted((r[x], r[y]) for r in rows if r["arm"] == arm and r[y] is not None)
    if points:
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=COLORS[arm], label=arm, lw=1.5, **kwargs)


def legend(figure):
    handles = {}
    for ax in figure.axes:
        elements, names = ax.get_legend_handles_labels()
        for handle, name in zip(elements, names):
            handles.setdefault(name, handle)
    labels = [name for name in COLORS if name in handles]
    figure.legend([handles[name] for name in labels], labels, loc="outside lower center",
                  ncols=len(labels), frameon=False)


def plot_s1(model, rows, destination):
    sources = [("fixed_ar", "Replay · lịch anchor cố định")]
    if any(r["evidence"].startswith("free") for r in rows):
        sources.insert(0, ("free_decode", "Sinh tự do · SDPA 04/12"))
    metrics = (("hazard", "Hazard"), ("survival", "Survival"),
               ("first_rejected_fraction", "First reject /\nblock đủ slot"),
               ("reached", "Block tới slot"))
    slots = max(r["slot"] for r in rows)
    fig, axes = plt.subplots(len(metrics) * len(sources), 4, squeeze=False,
                             figsize=(13, 2.1 * len(metrics) * len(sources)),
                             layout="constrained")
    for i, (source, description) in enumerate(sources):
        for column, budget in enumerate(BUDGETS):
            cell = [r for r in rows if r["evidence"].startswith(source) and r["budget"] == budget]
            for j, (metric, metric_label) in enumerate(metrics):
                ax = axes[len(metrics) * i + j, column]
                for arm in COLORS:
                    curve(ax, cell, "slot", metric, arm, marker=".", markersize=3)
                if j == 0:
                    ax.set_title(f"{budget:,} · {description}", fontsize=9)
                ax.set_xlim(.7, slots + .3)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
                if metric == "reached":
                    ax.set_yscale("symlog", linthresh=1)
                    ax.set_ylim(bottom=0)
                    ax.set_xlabel("Slot")
                else:
                    ax.set_ylim(0, .6 if metric == "first_rejected_fraction" else 1)
                    ax.yaxis.set_major_formatter(PercentFormatter(1))
                if column == 0:
                    ax.set_ylabel(metric_label)
                ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"S1 · First rejection theo slot | {model}", fontweight="bold")
    legend(fig)
    save_figure(fig, destination)


def plot_s2(model, rows, destination):
    free = [r for r in rows if r["evidence"].startswith("free_decode")]
    captured = [r for r in rows if r["evidence"] == "attention_followup_compact"
                and r["axis"] == "absolute_output_32_token_bin"]
    historical = [r for r in rows if r["evidence"] == "attention_historical"]
    last_layer = max(r["layer"] for r in captured)
    def select_layer(rows, budget, layer):
        return [r for r in rows if r["budget"] == budget and r["layer"] == layer]

    fig, axes = plt.subplots(3 + 3 * bool(free) + bool(historical), 4, squeeze=False,
                             figsize=(13, 6.4 + 6.3 * bool(free) + 2.0 * bool(historical)),
                             layout="constrained")
    for column, budget in enumerate(BUDGETS):
        axes[0, column].set_title(f"Budget {budget:,}")
        at_budget = [r for r in free if r["budget"] == budget]
        layer_rows = select_layer(captured, budget, last_layer)
        reference = "Full" if any(r["arm"] == "Full" for r in layer_rows) else "Ret50"
        row_index = 0
        if free:
            for axis, x_label in (("absolute_round", "Vòng tuyệt đối"),
                                   ("normalized_output_third", "Phần output")):
                ax = axes[row_index, column]
                cell = [r for r in at_budget if r["axis"] == axis]
                for arm in COLORS:
                    curve(ax, cell, "index", "tau_effective", arm,
                          marker="o" if axis == "normalized_output_third" else None,
                          markersize=3)
                ax.set_xlabel(x_label)
                if axis == "normalized_output_third":
                    ax.set_xticks([1, 2, 3], ["Đầu", "Giữa", "Cuối"])
                extrema = [r["tau_effective"] for r in free if r["axis"] == axis]
                ax.set_ylim(min(extrema) - .06, max(extrema) + .06)
                if column == 0:
                    ax.set_ylabel("τ effective\nSinh tự do SDPA")
                row_index += 1
            ax = axes[row_index, column]
            thirds = [r for r in at_budget if r["axis"] == "normalized_output_third"]
            for arm in COLORS:
                curve(ax, thirds, "index", "zero_prefix_fraction", arm, marker="o", markersize=3)
                curve(ax, thirds, "index", "full_block_fraction", arm, ls="--")
            ax.set_ylim(-.02, .55)
            ax.set_xticks([1, 2, 3], ["Đầu", "Giữa", "Cuối"])
            ax.set_title("Prefix rỗng (liền) · nhận hết (đứt)", fontsize=9)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            if column == 0:
                ax.set_ylabel("Tỷ lệ vòng")
            row_index += 1
        for key, ylabel in (("mean_mass_visual", "Mass visual"),
                            ("mean_density_visual", "Density visual/key")):
            ax = axes[row_index, column]
            for arm in COLORS:
                curve(ax, layer_rows, "index", key, arm, marker="o", markersize=3)
            ax.set_xticks([1, 2, 3, 4], ["0–31", "32–63", "64–95", "96–127"])
            if key == "mean_mass_visual":
                ax.set_title(f"Capture bổ sung · tầng {last_layer + 1}", fontsize=9)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            else:
                ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
            if column == 0:
                ax.set_ylabel(ylabel)
            ax.set_xlabel("Vị trí bắt đầu block")
            row_index += 1
        ax = axes[row_index, column]
        samples = [r for r in captured if r["budget"] == budget and r["arm"] == reference]
        for layer in range(last_layer + 1):
            layer_points = sorted((r["index"], r["mean_mass_visual"])
                                  for r in samples if r["layer"] == layer)
            if layer_points:
                xs, ys = zip(*layer_points)
                ax.plot(xs, ys, marker=".", lw=1.2, color=plt.cm.viridis(layer / max(last_layer, 1)))
                ax.annotate(f"L{layer + 1}", (xs[-1], ys[-1]), xytext=(2, 0),
                            textcoords="offset points", fontsize=7)
        ax.set_title(f"Capture bổ sung · {reference}", fontsize=9)
        ax.set_xlim(.9, 4.5)
        ax.set_xticks([1, 2, 3, 4], ["0–31", "32–63", "64–95", "96–127"])
        ax.set_xlabel("Vị trí bắt đầu block")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        if column == 0:
            ax.set_ylabel("Mass visual\ntheo tầng")
        if historical:
            ax = axes[row_index + 1, column]
            for arm in COLORS:
                curve(ax, select_layer(historical, budget, last_layer), "index",
                      "mean_mass_visual", arm, marker="o", markersize=3)
            ax.set_title(f"Capture 04/12 · tầng {last_layer + 1}", fontsize=9)
            ax.set_xticks([1, 2, 3], ["Đầu", "Giữa", "Cuối"])
            ax.set_xlabel("Phần output")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            if column == 0:
                ax.set_ylabel("Mass visual")
    for ax in fig.axes:
        ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"S2 · Draft iteration và attention | {model}", fontweight="bold")
    legend(fig)
    save_figure(fig, destination)


def slot_one_table(rows, arms=("Full", "Cut")):
    lines = [
        "| Budget | Quỹ đạo | Arm | Video tới slot | Block tới slot | First reject | Hazard |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    scope = dict(free_decode_20261204_sdpa="Sinh tự do", fixed_ar_followup="Replay bổ sung",
                 fixed_ar_historical="Replay lịch sử")
    for budget in BUDGETS:
        for row in rows:
            if row["budget"] == budget and row["slot"] == 1 and row["arm"] in arms:
                lines.append(
                    f"| {budget:,} | {scope[row['evidence']]} | {row['arm']} | "
                    f"{row['n_reached_videos']} | {row['reached']} | {row['first_rejected']} | "
                    f"{row['hazard']:.1%} |"
                )
    return "\n".join(lines)


def case_table(cases, directory):
    lines = []
    for budget in (13000, 25000):
        by_arm = defaultdict(dict)
        for (b, arm, sample, source), row in cases:
            if b == budget and arm in ("Full", "Cut") and row["tau_effective"] is not None:
                by_arm[arm][sample] = (row, source)
        shared = sorted(
            by_arm["Full"].keys() & by_arm["Cut"].keys(),
            key=lambda s: (by_arm["Cut"][s][0]["tau_effective"] - by_arm["Full"][s][0]["tau_effective"], s),
        )
        if not shared:
            continue
        reference = os.path.relpath(by_arm["Full"][shared[0]][1], directory)
        for label, sample in (("Giảm nhiều nhất", shared[0]),
                              ("Hạng giữa", shared[(len(shared) - 1) // 2]),
                              ("Tăng nhiều nhất", shared[-1])):
            full = by_arm["Full"][sample][0]
            cut = by_arm["Cut"][sample][0]
            delta = cut["tau_effective"] - full["tau_effective"]
            div_full = full["first_divergence"]
            div_cut = cut["first_divergence"]
            lines.append(
                f"| {budget:,} | {label} | [{sample}]({reference}) | {delta:+.3f} | "
                f"{full['spec_tokens']} / {cut['spec_tokens']} | "
                f"{div_full if div_full is not None else 'Khớp'} / "
                f"{div_cut if div_cut is not None else 'Khớp'} |"
            )
    if not lines:
        return ""
    return "\n".join([
        "Ví dụ sinh tự do 13K và 25K chọn theo thứ hạng Δτ effective Cut − Full trên "
        "các video ghép được. Dùng thứ tự ID để xử lý đồng hạng. Vị trí phân kỳ so với "
        "AR được giữ theo chỉ số trong trace.",
        "",
        "| Budget | Hạng Δτ | Video | Δτ | Token Full / Cut | Phân kỳ Full / Cut |",
        "|---:|---|---|---:|---:|---|",
        *lines,
    ])


def write_fragment(model, slots, iterations, cases, directory):
    free_arms = [arm for arm in COLORS
                 if any(row["arm"] == arm and row["evidence"].startswith("free") for row in slots)]
    free_scope = {
        "Balanced": "Full và Cut. Còn thiếu Ret75, Ret50, Ret25, Ret10 và Zero.",
        "E2": "Full, Ret75, Ret50, Ret25, Ret10 và Cut. Còn thiếu Zero.",
        "Smatched": "Full, Ret75, Ret50, Ret25, Ret10 và Cut. Còn thiếu Zero.",
        "Self-Distill": "Ret10. Còn thiếu Full, Ret75, Ret50, Ret25, Cut và Zero.",
    }
    if free_arms:
        free_intro = f"Trace sinh tự do SDPA ngày 04/12 có 50 video mỗi arm ở bốn budget cho {free_scope[model]}"
    else:
        free_intro = "Chưa có trace sinh tự do DSpark cấp vòng/slot cho bốn budget."
    only_retention = model in SPARROW_RUNS
    capture_arms = "Ret75/Ret50/Ret25" if only_retention else "Full/Zero/Cut/Ret75/Ret50/Ret25"
    anchor_jobs = sorted({str(Path(r["source"]).parent.parent.name) for r in slots
                          if r["evidence"] == "fixed_ar_followup"})
    historical = [r for r in slots if r["evidence"] == "fixed_ar_historical"]
    prior_budgets = sorted({r["budget"] for r in historical})
    replay_scope = []
    replay_note = (
        "Replay Balanced lịch sử ở 3K và 25K dùng tối đa 256 token sinh. Các replay bổ sung "
        "dùng tối đa 128 token, vì vậy độ phủ anchor khác giữa các budget. "
        if model == "Balanced" else ""
    )
    if anchor_jobs:
        replay_scope.append("job bổ sung " + ", ".join(anchor_jobs))
    if prior_budgets:
        replay_scope.append("replay lịch sử ở " + ", ".join(f"{b:,}" for b in prior_budgets))
    end = case_table(cases, directory)
    position_status = (
        "Có thêm ba phần đầu/giữa/cuối theo vị trí bắt đầu block chia cho độ dài output "
        "sinh tự do của từng ca trong capture lịch sử Full/Zero/Cut của Sparrow. "
        "Bảng cung cấp số video và forward đóng góp."
        if only_retention else
        "Chưa xác định được ba phần chuẩn hóa của capture bổ sung vì thiếu độ dài output theo ca."
    )
    table_arms = ("Ret10", "Full", "Cut") if model == "Self-Distill" else ("Full", "Cut")
    selected = "Ret10" if model == "Self-Distill" else "Full"
    late = {r["index"]: r["tau_effective"] for r in iterations
            if r["evidence"].startswith("free") and r["axis"] == "normalized_output_third"
            and r["budget"] == 25000 and r["arm"] == selected}
    tau_example = (f"Ở 25K, {selected} có τ effective {late[1]:.3f}, {late[2]:.3f} và "
                   f"{late[3]:.3f} lần lượt ở đầu, giữa và cuối output." if late else "")
    capture_example = "Ret50" if only_retention else "Full"
    captured = [r for r in iterations if r["evidence"] == "attention_followup_compact"
                and r["axis"] == "absolute_output_32_token_bin" and r["budget"] == 25000
                and r["arm"] == capture_example]
    last_layer = max(r["layer"] for r in captured)
    last_mass = {r["index"]: r["mean_mass_visual"] for r in captured if r["layer"] == last_layer}
    attention_example = (
        f"Ở 25K, trong capture {capture_example}, mass visual của tầng {last_layer + 1} "
        f"là {last_mass[1]:.1%} ở dải đầu và {last_mass[4]:.1%} ở dải cuối."
    )
    paragraphs = [
        "## 8. Insight bổ sung · Slot và draft iteration",
        "### S1 · First rejection theo slot",
        free_intro + " Replay Full/Cut có 50 video mỗi budget trên lịch anchor AR cố định từ "
        + " và ".join(replay_scope) + ". " + replay_note
        + "Hai quỹ đạo được trình bày riêng.",
        "Ở slot k, survival là số block nhận ít nhất k proposal chia cho số block đủ "
        "slot k. Hazard là số từ chối lần đầu ở k chia cho số block đủ slot k và đã "
        "nhận k−1 proposal. Trace SDPA dùng cờ hợp lệ để loại vòng bị giới hạn độ dài "
        "hoặc EOS. Replay chỉ tính các vị trí có token đích ghi nhận, kể cả block cuối bị cắt.",
        slot_one_table(slots, table_arms),
        "![S1 · First rejection theo slot](figures/S1_campaign_slots.png)\n\n"
        "[PDF](figures/S1_campaign_slots.pdf) · [Bảng mọi slot](tables/campaign_slots.csv). "
        "Bảng có số block đủ slot, số block trong risk set, số first rejection, survival "
        "và Hit@1 của replay. Giá trị hazard để trống khi risk set bằng 0.",
        end,
        "### S2 · Tiến trình sinh và attention theo tầng",
        "Sweep SDPA lưu τ proposal và τ effective theo vòng tuyệt đối và theo ba phần "
        "đầu/giữa/cuối của output trên các arm đã xác định ở S1. τ effective đếm token "
        "commit trong các vòng hợp lệ, gồm một token của target. Bảng kèm số vòng "
        "và số video, số token, phân phối độ dài prefix và tỷ lệ chấp nhận hết block. "
        + tau_example if free_arms else
        "Summary sweep DSpark giữ τ toàn lượt. Thiếu bộ đếm commit và cờ hợp lệ theo vòng "
        "để xác định τ theo vòng hoặc ba phần output.",
        f"Capture bổ sung {capture_arms} giữ attention mass/density theo tầng, vòng và vị trí "
        "bắt đầu block. Các dải 0–31, 32–63, 64–95 và 96–127 là vị trí token tuyệt đối. "
        "Mỗi forward có trọng số bằng nhau khi gộp trong dải. Bảng kèm số forward, "
        "số key/query trung bình và đủ các vùng attention. " + position_status + " " + attention_example,
        "![S2 · Draft iteration và attention](figures/S2_campaign_iterations.png)\n\n"
        "[PDF](figures/S2_campaign_iterations.pdf) · [Bảng vòng và attention](tables/campaign_iterations.csv).",
        "Lượt timing bổ sung chỉ còn summary cấp nhóm sau khi nén. Các tệp capture bổ sung "
        "lưu số forward theo tọa độ nhưng thiếu ID ca theo forward, token commit và cờ "
        "EOS/censor. Vì vậy các ô S1/S2 sinh tự do ngoài phạm vi trên, latency từng vòng "
        "và speedup theo đoạn chưa có số đo. Các ví dụ từ trace sạch dùng chỉ số phân kỳ "
        "và chiều dài sinh. Chưa có đề xuất token ID theo slot kèm nhãn visual và nguồn "
        "nhãn để phân tích lỗi theo từ hoặc ghép strata.",
    ]
    (directory / "iterations.md").write_text("\n\n".join(p for p in paragraphs if p) + "\n",
                                              encoding="utf-8")


def report(model, historical=None):
    directory = REPORTS / CANDIDATES[model]
    free_slots, iterations, cases = free_decode(model)
    slots = list(slot_summary([*[{**row, "evidence": "free_decode_20261204_sdpa"}
                                for row in free_slots], *replay_counts(model)]))
    iterations.extend(compact_attention(model))
    if model in SPARROW_RUNS:
        iterations.extend(historical if historical is not None else historical_attention(model))
    write_csv(directory / "tables" / "campaign_slots.csv", slots)
    write_csv(directory / "tables" / "campaign_iterations.csv", iterations)
    plot_s1(model, slots, directory / "figures" / "S1_campaign_slots")
    plot_s2(model, iterations, directory / "figures" / "S2_campaign_iterations")
    write_fragment(model, slots, iterations, cases.items() if cases else (), directory)
    print(f"{model}: {len(slots)} slot rows and {len(iterations)} iteration/attention rows",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=CANDIDATES, action="append",
                        help="Select one or more checkpoints (defaults to all).")
    args = parser.parse_args()
    for model in args.checkpoint or CANDIDATES:
        report(model)


if __name__ == "__main__":
    main()
