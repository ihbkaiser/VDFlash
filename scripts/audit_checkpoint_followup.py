"""Audit exact case coverage and assemble a compact per-job result inventory."""
import csv
from collections import Counter, defaultdict
import gzip
import math
import json
from pathlib import Path
import subprocess
import sys

from scripts.plan_checkpoint_followup import CAPTURE_ARMS, MODELS, job_signature, read_jsonl


def expected_pairs(job, labels):
    return {(sample, label) for sample in job["sample_ids"] for label in labels}


def check_exact(actual, expected):
    if len(actual) != len(set(actual)) or set(actual) != expected:
        missing = sorted(expected - set(actual))[:5]
        extra = sorted(set(actual) - expected)[:5]
        raise ValueError(f"Job coverage mismatch, missing={missing}, extra={extra}, rows={len(actual)}")


def audit_timing(job, output):
    rows = read_jsonl(output / "samples.jsonl")
    labels = [f"{MODELS[model]}_{arm}" for model, arm in job["arms"]]
    check_exact([(row["sample_id"], label) for row in rows for label in row["arms"]],
                expected_pairs(job, labels))
    if len(rows) != len(job["sample_ids"]):
        raise ValueError("Expected one timing row and one AR per sample")
    contract = json.loads((output / "run_config.json").read_text())
    for row in rows:
        for label, arm in row["arms"].items():
            for metric in ("esr", "dsr"):
                value = arm.get(metric)
                if value is None or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid {metric} for {row['sample_id']} {label}: {value}")
            for metric in ("tau_proposal", "tau_effective"):
                value = arm.get(metric)
                if (arm["rounds"] and (value is None or not math.isfinite(value))) or (
                    not arm["rounds"] and value is not None
                ):
                    raise ValueError(f"Invalid {metric} for {row['sample_id']} {label}")
            if arm["target_output_sha256"] != row["target_output_sha256"]:
                raise ValueError("Speculative arm and AR disagree on the paired AR hash")
            if label.endswith("_Zero") and (
                not arm.get("zero_visual") or arm["visual_tokens_retained"] != row["visual_tokens_total"]
            ):
                raise ValueError("Zero must keep every visual position")
    if job["backend"] is not None and contract["attention_implementation"] != job["backend"]:
        raise ValueError("Timing backend differs from the job")
    return [output / "summary.json", output / "samples.jsonl"]


def audit_attention(job, output):
    paths = sorted((output / "tasks").glob("*/cases.jsonl"))
    labels = [CAPTURE_ARMS[arm] for _, arm in job["arms"]]
    rows = [row for path in paths for row in read_jsonl(path)
            if row.get("status") in {"ok", "mismatch"} and row.get("attention_capture", {}).get("record_count")]
    check_exact([(r["sample_id"], r["visual_condition"]) for r in rows], expected_pairs(job, labels))
    subprocess.run([sys.executable, "-m",
                    "src.analyze.Validate_Sparrow_hypothesises.analyze_dflash_visualcut_attention",
                    "--run-dir", str(output), "--require-complete", "--compress-forward"], check=True)
    return [output / "analysis" / "audit_and_summary.json",
            output / "analysis" / "case_attention_summary.csv"]


def replay_block_counts(hits):
    reached = True
    rows = []
    for hit in hits:
        rows.append((int(reached), int(reached and hit), int(reached and not hit)))
        reached = reached and hit
    return rows


def replay_slot_rows(paths):
    """Count only eligible slots and keep one row per sample for paired bootstrap."""
    for path in paths:
        blocks = defaultdict(dict)
        with gzip.open(path, "rt") as stream:
            metadata = json.loads(next(stream))
            for line in stream:
                row = json.loads(line)
                if row["record_type"] == "position":
                    block = blocks[row["block_index"]]
                    slot = int(row["draft_slot_in_block"])
                    if slot in block:
                        raise ValueError(f"Duplicate slot {slot} in {path}")
                    block[slot] = row
        for arm in ("full", "cut"):
            by_slot = defaultdict(Counter)
            for block in blocks.values():
                slots = sorted(block)
                if slots != list(range(1, len(slots) + 1)):
                    raise ValueError(f"Non-contiguous slots in {path}")
                hits = [bool(block[s][f"{arm}_metrics"]["target_hit_top_1"]) for s in slots]
                for slot, hit, (reached, accepted, rejected) in zip(slots, hits, replay_block_counts(hits)):
                    by_slot[slot].update(valid=1, reached=reached, accepted=accepted,
                                         first_rejected=rejected, hit_top_1=int(hit))
            for slot, counts in sorted(by_slot.items()):
                yield dict(sample_id=metadata["sample_id"], budget=metadata["target_visual_tokens"],
                           arm=arm, slot=slot, **counts)


def audit_replay(job, output):
    actual = []
    paths = sorted((output / "pairs").glob("*.jsonl.gz"))
    for path in paths:
        with gzip.open(path, "rt") as stream:
            metadata = json.loads(next(stream))
        actual.append((metadata["sample_id"], metadata["target_visual_tokens"]))
    check_exact(actual, {(sample, job["budget"]) for sample in job["sample_ids"]})
    subprocess.run([sys.executable, "-m",
                    "src.analyze.Validate_Sparrow_hypothesises.analyze_dflash_distribution_replay",
                    "--run-dir", str(output), "--bootstrap-reps", "2000", "--seed", "20261204"], check=True)
    slot_path = output / "analysis" / "slot_risk_by_sample.csv"
    with slot_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ("sample_id", "budget", "arm", "slot", "valid", "reached",
                                        "accepted", "first_rejected", "hit_top_1"))
        writer.writeheader()
        writer.writerows(replay_slot_rows(paths))
    return [output / "analysis" / "summary.json", output / "analysis" / "sample_means.csv", slot_path]


def audit_job(job, output):
    output = Path(output)
    sources = {"paired_timing": audit_timing, "dspark": audit_timing, "attention": audit_attention,
               "replay_pair": audit_replay}[job["runner"]](job, output)
    receipt = {
        "job_id": job["job_id"], "phase": job["phase"],
        "job_signature": job_signature(job),
        "sample_count": len(job["sample_ids"]), "case_count": len(job["sample_ids"]) * len(job["arms"]),
        "component": job["component"], "checkpoints": sorted({model for model, _ in job["arms"]}),
        "sources": [str(path) for path in sources],
    }
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(path)
    temporary = output / "audit_receipt.json.tmp"
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(output / "audit_receipt.json")
    return receipt


def write_report(jobs, output_root, destination):
    """Report verified full jobs. Keep smoke receipts outside completion counts."""
    import os
    from scripts.plan_checkpoint_followup import job_complete

    sections = ["# Tiến độ thực nghiệm bổ sung\n",
                "Báo cáo tổng hợp theo manifest. Số ca replay được đếm theo cặp.\n"]
    for model in MODELS:
        expected = complete = 0
        lines = ["| Job | Nhóm | Dataset | Budget | Ca mục tiêu | Ca đạt audit | Nguồn |",
                 "|---|---|---|---:|---:|---:|---|"]
        for job in jobs:
            arms = sum(key == model for key, _ in job["arms"])
            if not arms:
                continue
            count = arms * len(job["sample_ids"])
            expected += count
            output_dir = output_root / job["job_id"]
            passed = job_complete(job, output_dir)
            actual = count if passed else 0
            complete += actual
            source = ""
            if passed:
                rel = os.path.relpath(output_dir / "audit_receipt.json", destination.parent)
                source = f"[Audit và bảng nguồn]({rel})"
            lines.append(f"| {job['job_id']} | {job['component']} | {job['dataset']} | "
                         f"{job['budget'] or ''} | {count} | {actual} | {source} |")
        sections.extend([f"## {model}\n", f"Đã nghiệm thu {complete}/{expected} ca hoặc cặp cần bổ sung.\n",
                         "\n".join(lines) + "\n"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(sections))
