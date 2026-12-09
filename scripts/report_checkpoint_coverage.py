"""Audit the final five checkpoint reports against saved experimental evidence."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

from scripts.compact_checkpoint_followup import _sha256
from scripts.plan_checkpoint_followup import CAPTURE_ARMS, build_jobs, job_complete, read_jsonl

CAMPAIGN = Path("results/checkpoint_followup_campaign_20261205")
HISTORY = Path("results/checkpoint_diagnostics_reuse_20261205")
PACK = Path("markdown/Sieu_tonghop_danhgia_checkpoints")
ARTIFACT = CAMPAIGN / "final_reports"
REPORTS = {
    "Balanced": "DFlash_Balanced",
    "E2": "DFlash_Sparrow_E2",
    "Self-Distill": "DFlash_Visual10_Self_Distill",
    "Smatched": "DFlash_Sparrow_Smatched",
    "DSpark": "DSpark_Balanced",
}
COMPONENTS = {
    "sweep": 1200, "zero": 200, "deployment": 300,
    "attention": 1200, "replay_pair": 200, "heldout": 2100,
}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def case_key(model, group, dataset, budget, arm, sample):
    return model, group, dataset, int(budget), arm, sample


def add_case(ledger, key, **proof):
    if key in ledger:
        raise ValueError(f"Duplicate evidence for {key}")
    ledger[key] = proof


def legacy_cases(ledger):
    for row in read_jsonl(HISTORY / "retained_metrics_by_sample.jsonl"):
        if row["evidence"] != "four_metrics":
            continue
        group = "zero" if row["arm"] == "Zero" else row["group"]
        key = case_key(row["checkpoint"], group, row["dataset"], row["budget"],
                       row["arm"], row["sample_id"])
        add_case(ledger, key, origin="reused", run_id=Path(row["source"]).parent.name,
                 source=row["source"], source_row=row["source_line"],
                 ar_sha256=row["ar_output_hash"], spec_sha256=row["spec_output_hash"],
                 backend=row["backend"], gpu=row["gpu"], max_new_tokens=row["max_new_tokens"])

    raw_rows = {}
    for row in read_csv(HISTORY / "attention_audit.csv"):
        if row["decision"] != "native_mechanism":
            continue
        path = Path(row["source"])
        if path not in raw_rows:
            raw_rows[path] = read_jsonl(path)
        raw = raw_rows[path][int(row["source_line"]) - 1]
        key = case_key(row["checkpoint"], "attention", "vdc", row["budget"],
                       row["arm"], row["sample_id"])
        add_case(ledger, key, origin="reused", run_id=raw["run_id"], source=str(path),
                 source_row=int(row["source_line"]), ar_sha256=raw["target_output_hash"],
                 spec_sha256=raw["speculative_output_hash"], backend=row["capture_target_backend"],
                 gpu=row["capture_gpu"], max_new_tokens=raw["max_new_tokens"])

    for row in read_csv(HISTORY / "replay_audit.csv"):
        if row["decision"] != "native_fixed_trajectory":
            continue
        path = Path(row["source"])
        with gzip.open(path, "rt") as stream:
            raw = json.loads(next(stream))
        key = case_key(row["checkpoint"], "replay_pair", "vdc", row["budget"],
                       "Full/Cut", row["sample_id"])
        add_case(ledger, key, origin="reused", run_id=path.parent.parent.name, source=str(path),
                 ar_sha256=raw["target_greedy_ids_sha256"], max_new_tokens=raw["max_new_tokens"],
                 replay_capture_ar_match=row["same_ar_as_capture"] == "True")


def added_cases(ledger, jobs):
    verified_sources = {}
    reverse_capture = {value: name for name, value in CAPTURE_ARMS.items()}
    for job in jobs:
        job_id = job["job_id"]
        root = CAMPAIGN / job_id
        if not job_complete(job, root):
            raise ValueError(f"Audit is missing or invalid: {job_id}")
        receipt_path = root / "audit_receipt.json"
        receipt = json.loads(receipt_path.read_text())
        compact = receipt["compaction"]
        if compact["profile"] != "summary_only":
            raise ValueError(f"Unexpected retention profile: {job_id}")
        hashes = compact["preserved_source_sha256"]
        if set(hashes) != set(receipt["sources"]):
            raise ValueError(f"Receipt and preserved source inventory differ: {job_id}")
        if hashes != {source: _sha256(Path(source)) for source in hashes}:
            raise ValueError(f"Preserved source hash mismatch: {job_id}")
        verified_sources[job_id] = {"receipt": str(receipt_path), "sha256": _sha256(receipt_path),
                                    "sources_sha256": hashes}
        run_config = json.loads((root / "run_config.json").read_text())
        if job["runner"] == "attention":
            rows = read_csv(root / "analysis/case_attention_summary.csv")
            keys = [(r["sample_id"], reverse_capture[r["visual_condition"]]) for r in rows]
            cases = dict(zip(keys, rows))
            expected = {(sample, arm) for sample in job["sample_ids"] for _, arm in job["arms"]}
            if len(rows) != len(cases) or set(cases) != expected:
                raise ValueError(f"Compacted attention coverage mismatch: {job_id}")
        else:
            cases = {}
        if job["runner"] == "replay_pair":
            rows = read_csv(root / "analysis/sample_means.csv")
            if {row["sample_id"] for row in rows} != set(job["sample_ids"]):
                raise ValueError(f"Compacted replay coverage mismatch: {job_id}")

        for model, arm in job["arms"]:
            for sample in job["sample_ids"]:
                key = case_key(model, job["component"], job["dataset"], job["budget"], arm, sample)
                case = cases.get((sample, arm), {})
                source = (
                    root / "analysis/case_attention_summary.csv" if case else
                    root / "analysis/sample_means.csv" if job["runner"] == "replay_pair" else
                    root / "summary.json"
                )
                add_case(ledger, key, origin="followup", run_id=job_id, source=str(source),
                         source_row=case.get("row_id"), ar_sha256=case.get("target_output_hash"),
                         spec_sha256=case.get("speculative_output_hash"),
                         backend=run_config.get("attention_implementation") or run_config.get("target_attention"),
                         gpu=run_config.get("gpu_name") or run_config.get("gpu_properties"),
                         max_new_tokens=run_config.get("max_new_tokens", run_config.get("requested_max_new_tokens")))
    return verified_sources


def match_hash(first, second):
    return first == second if first and second else None


def timing_links(ledger):
    links = defaultdict(list)
    for (model, kind, dataset, budget, arms, sample), mechanism in sorted(ledger.items()):
        if kind not in {"attention", "replay_pair"}:
            continue
        for arm in arms.split("/"):
            timing = ledger[case_key(model, "zero" if arm == "Zero" else "sweep",
                                     dataset, budget, arm, sample)]
            ar_match = match_hash(mechanism.get("ar_sha256"), timing.get("ar_sha256"))
            spec_match = match_hash(mechanism.get("spec_sha256"), timing.get("spec_sha256"))
            cap_limit, timing_limit = mechanism.get("max_new_tokens"), timing.get("max_new_tokens")
            if cap_limit is not None and timing_limit is not None and cap_limit != timing_limit:
                status = "generation_limit_differs"
            elif ar_match is False:
                status = "ar_output_differs"
            elif kind == "attention" and spec_match is False:
                status = "spec_output_differs"
            elif ar_match is None or (kind == "attention" and spec_match is None):
                status = "paired_hash_unavailable"
            else:
                status = "output_hash_match_input_mask_unverified"
            links[model].append(dict(
                checkpoint=model, component=kind, dataset=dataset, budget=budget, arm=arm, sample_id=sample,
                timing_run_id=timing["run_id"], timing_source=timing["source"],
                timing_source_row=timing.get("source_row"),
                timing_backend=timing.get("backend"), timing_gpu=timing.get("gpu"),
                mechanism_run_id=mechanism["run_id"], mechanism_source=mechanism["source"],
                mechanism_source_row=mechanism.get("source_row"),
                mechanism_max_new_tokens=cap_limit, timing_max_new_tokens=timing_limit,
                ar_output_sha256_matches=ar_match, speculative_output_sha256_matches=spec_match,
                historical_replay_ar_matches_capture=mechanism.get("replay_capture_ar_match"),
                status=status, eligible_for_exact_case_timing=False,
            ))
    return links


def ledger_rows(model, ledger):
    labels = ("checkpoint", "component", "dataset", "budget", "arm", "sample_id")
    return [dict(zip(labels, key)) | value for key, value in sorted(ledger.items()) if key[0] == model]


def checkpoint_assets():
    phase = json.loads((CAMPAIGN / "phase-4-inputs.json").read_text())
    cache_path = ARTIFACT / "checkpoint_assets.json"
    cached = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    result = {}
    for model, config in phase["config"]["models"].items():
        result[model] = {}
        for name in ("checkpoint", "config"):
            path = Path(config[name])
            stat = path.stat()
            identity = {"source": str(path), "resolved": str(path.resolve()),
                        "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            old = cached.get(model, {}).get(name, {})
            digest = old.get("sha256") if all(old.get(k) == v for k, v in identity.items()) else None
            result[model][name] = identity | {"sha256": digest or _sha256(path)}
    write_json(cache_path, result)
    return result


def main():
    gaps = read_jsonl(HISTORY / "candidate_gap_manifest.jsonl")
    jobs = build_jobs(gaps, read_jsonl(HISTORY / "paper_13k_25k_gap_manifest.jsonl"))
    ledger = {}
    legacy_cases(ledger)
    receipts = added_cases(ledger, jobs)
    links = timing_links(ledger)
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    assets = checkpoint_assets()
    for model, dirname in REPORTS.items():
        rows = ledger_rows(model, ledger)
        dest = ARTIFACT / dirname
        dest.mkdir(parents=True, exist_ok=True)
        report = PACK / dirname
        by_cell = defaultdict(Counter)
        for row in rows:
            key = tuple(row[k] for k in ("component", "dataset", "budget", "arm"))
            by_cell[key][row["origin"]] += 1
        coverage = []
        for (component, dataset, budget, arm), count in sorted(by_cell.items()):
            expected = 500 if dataset == "mvbench" else 100 if dataset != "vdc" else 50
            if count.total() != expected:
                raise ValueError(f"Expected {expected} cases for {(model, component, dataset, budget, arm)}")
            coverage.append(dict(component=component, dataset=dataset, budget=budget, arm=arm,
                                 expected=expected, reused=count["reused"], followup=count["followup"],
                                 audited=count.total(), missing=0))
        totals = Counter(row["component"] for row in rows)
        if totals != COMPONENTS:
            raise ValueError(f"Unexpected matrix coverage for {model}: {totals}")
        model_jobs = {row["run_id"] for row in rows if row["origin"] == "followup"}
        link_statuses = dict(Counter(row["status"] for row in links[model]))
        audit = {
            "checkpoint": model,
            "execution_status": "AUDITED",
            "executed_or_reused": len(rows),
            "reused": sum(row["origin"] == "reused" for row in rows),
            "new": sum(row["origin"] == "followup" for row in rows),
            "missing_execution_cases": 0,
            "components": dict(sorted(totals.items())),
            "timing_link_status": link_statuses,
            "exact_mechanism_timing_links": 0,
            "zero_followup_receipts": sorted({row["run_id"] for row in rows if row["component"] == "zero"}),
            "followup_receipts": {job_id: receipts[job_id] for job_id in sorted(model_jobs)},
            "cells": coverage,
        }
        write_json(dest / "coverage_audit.json", audit)
        write_jsonl(dest / "expected_cases.jsonl", rows)
        write_jsonl(dest / "timing_links.jsonl", links[model])
        write_csv(report / "tables/campaign_coverage.csv", coverage)
        write_json(dest / "run_config.json", {
            "scope": "checkpoint_followup_campaign_20261205",
            "model": model,
            "assets_hashed_at_report_build": assets[model],
            "execution_configs": [str(CAMPAIGN / f"phase-{phase}-inputs.json") for phase in (1, 2, 3, 4)],
            "reuse_sources": str(HISTORY / "timing_provenance.csv"),
            "checkpoint_provenance": str(report / "provenance.json"),
            "dspark_target_recovery": str(CAMPAIGN / "dspark_replay_recovery_provenance.json") if model == "DSpark" else None,
        })
        print(f"{model}: {len(rows)} cases, {audit['new']} follow-up, {len(links[model])} timing joins by key.")
    if len(ledger) != 26000 or len(receipts) != 58:
        raise ValueError(f"Unexpected campaign coverage: {len(ledger)} cases / {len(receipts)} audited follow-up jobs")
    print("Verified 26,000 cases across five checkpoints and all 58 follow-up receipts.")


if __name__ == "__main__":
    main()
