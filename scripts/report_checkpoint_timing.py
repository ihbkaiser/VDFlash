"""Build the five checkpoint timing sections from preserved December evidence."""

import csv
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "results/checkpoint_followup_campaign_20261205"
RECOVERY = ROOT / "results/checkpoint_evidence_recovery_20261207"
PACK = ROOT / "results/checkpoint_diagnostics_report_pack_20261205"
REPORTS = ROOT / "markdown/Sieu_tonghop_danhgia_checkpoints"
MODELS = {
    "balanced": "DFlash_Balanced",
    "e2": "DFlash_Sparrow_E2",
    "sdistill": "DFlash_Visual10_Self_Distill",
    "smatched": "DFlash_Sparrow_Smatched",
    "dspark": "DSpark_Balanced",
}
BUDGETS = (400, 3000, 13000, 25000)
BUDGET_LABELS = ("400", "3K", "13K", "25K")
ARMS = ("Cut", "Ret10", "Ret25", "Ret50", "Ret75", "Full")
SHORT = ("Full", "Ret10", "Cut")
RETENTION = dict(zip(ARMS, (0, 10, 25, 50, 75, 100))) | {"Zero": 100}
DATASETS = {"videochair": "VideoChair", "vidhalluc": "VidHalluc", "mvbench": "MVBench"}
QUALITY = (
    ("videochair", "rouge_l_max", "VideoChair · ROUGE-L"),
    ("videochair", "gt_object_recall", "VideoChair · object recall"),
    ("vidhalluc", "accuracy", "VidHalluc · accuracy"),
    ("mvbench", "accuracy", "MVBench · accuracy"),
)
METRICS = ("tau_proposal", "tau_effective", "esr", "dsr")
DETAILS = (
    "ar_total_s", "spec_total_s", "ar_decode_s", "spec_decode_s", "ar_prefill_s",
    "spec_prefill_s", "selection_s", "draft_forward_s", "verify_s", "visual_tokens",
    "kept_visual_tokens", "draft_kv_bytes_peak", "ar_tokens", "spec_tokens",
    "first_divergence_pos", "input_prepare_s", "target_kv_bytes_peak",
)
CI_FIELDS = ("mean", "lo", "hi")
BOOTSTRAP_SEED = 20261204
BOOTSTRAP_REPS = 2000
COLORS = {
    "Full": "#2464a0", "Ret10": "#128276", "Cut": "#ab3a59", "Zero": "#676d77",
    400: "#2464a0", 3000: "#128276", 13000: "#b06b21", 25000: "#ab3a59",
}
PROGRESS = re.compile(r"^\[\d+/(\d+)\] (\S+) vis=(\d+) AR=[\d.]+s (.+) \([\d.]+s\)$")
ARM_LOG = re.compile(r"(\w+):tau=(n/a|[\d.]+)/p=([01])")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def link(folder, source, label):
    return f"[{label}]({os.path.relpath(ROOT / source, folder)})"


def cell_key(row):
    return row["group"], row["dataset"], int(row["budget"]), row["arm"]


def average(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return mean(values) if values else None


def cluster_estimate(observations):
    """Resample videos and keep the point estimate weighted by valid samples."""
    totals = defaultdict(lambda: [0.0, 0])
    for cluster, value in observations:
        stats = totals[cluster]
        if value is not None:
            stats[0] += value
            stats[1] += 1
    if not totals:
        return dict(n=0, mean=None, lo=None, hi=None)
    sums, counts = np.asarray([totals[key] for key in sorted(totals)]).T
    n = int(counts.sum())
    if not n:
        return dict(n=0, mean=None, lo=None, hi=None)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(totals), size=(BOOTSTRAP_REPS, len(totals)),
    )
    draws_count = counts[draws].sum(axis=1)
    defined = draws_count > 0
    estimates = sums[draws][defined].sum(axis=1) / draws_count[defined]
    lo, hi = np.quantile(estimates, (.025, .975))
    return dict(n=n, mean=float(sums.sum() / n), lo=float(lo), hi=float(hi))


def store_estimate(row, metric, stats):
    row[metric + "_n"] = stats["n"]
    for suffix, field in zip(("", "_lo", "_hi"), CI_FIELDS):
        row[metric + suffix] = stats[field]


def pair_timing_samples(left, right):
    left_by_id = {row["sample_id"]: row for row in left}
    right_by_id = {row["sample_id"]: row for row in right}
    assert len(left_by_id) == len(left) and len(right_by_id) == len(right)
    fields = ("ar_output_hash", "video_cluster", "prompt_tokens", "visual_tokens")
    pairs = []
    for sid in sorted(left_by_id.keys() & right_by_id.keys()):
        a, b = left_by_id[sid], right_by_id[sid]
        if a["ar_output_hash"] and all(a[field] == b[field] for field in fields):
            pairs.append((a, b))
    return pairs


def paired_timing_estimate(paired, metric):
    return cluster_estimate(
        (left["video_cluster"], left[metric] - right[metric]
         if left[metric] is not None and right[metric] is not None else None)
        for left, right in paired
    )


def score_predictions(dataset, meta, prediction):
    from src.analyze.Validate_Sparrow_hypothesises.analyze_visual10_selfdistill_report import (
        score_videochair_sample,
        score_vidhalluc_prediction,
    )
    from src.infer.qwen25vl_dflash_compare import score_mvbench_prediction

    if dataset == "videochair":
        return score_videochair_sample(meta, prediction)
    if dataset == "vidhalluc":
        return {"accuracy": float(score_vidhalluc_prediction(meta, prediction))}
    if dataset == "mvbench":
        return {"accuracy": float(score_mvbench_prediction(meta, prediction)["correct"])}
    raise ValueError(f"No held-out scorer for {dataset}")


def provenance(path, config, job_id, peak):
    return {
        "source": rel(path),
        "source_sha256": sha(path),
        "run_id": job_id,
        "run_config": rel(path.with_name("run_config.json")),
        "run_config_sha256": sha(path.with_name("run_config.json")),
        "backend": config["attention_implementation"],
        "gpu": config["gpu_name"],
        "manifest_sha256": config["manifest_sha256"],
        "calibration_sha256": config.get("calibration_sha256"),
        "target_model_fingerprint": config["target_model_fingerprint"],
        "target_config_sha256": config["target_config_sha256"],
        "target_model_revision": config["target_model_revision"],
        "max_new_tokens": config["max_new_tokens"],
        "nframes": config["nframes"],
        "min_pixels": config["min_pixels"],
        "max_pixels": config["max_pixels"],
        "warmup_samples": config["warmup_samples"],
        "run_peak_allocated_gib": peak,
    }


def progress_records():
    """Index exact discrete stdout fields by cohort size and native arm list."""
    indexed = defaultdict(dict)
    for path in sorted(CAMPAIGN.glob("phase-*.log")):
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line_no, line in enumerate(stream, 1):
                match = PROGRESS.fullmatch(line.strip())
                if match is None:
                    continue
                size, sample_id, visual_count, arm_text = match.groups()
                arms = {
                    arm: (tau != "n/a", int(parity))
                    for arm, tau, parity in ARM_LOG.findall(arm_text)
                }
                key = (int(size), tuple(sorted(arms)))
                record = (int(visual_count), arms)
                indexed[key].setdefault(sample_id, []).append((record, path, line_no))
    return indexed


def match_progress(indexed, config, budget, data):
    cohort = config["sample_ids"]
    suffix = f"_{budget}" if budget else ""
    matches = indexed[len(cohort), tuple(sorted(data))]
    sample_records = {}
    log_paths = set()
    for sample_id in cohort:
        records = matches.get(sample_id + suffix, [])
        if not records:
            raise ValueError(f"Missing stdout for {sample_id}{suffix}: {list(data)}")
        value, path, _ = records[0]
        if any(c[0] != value for c in records[1:]):
            raise ValueError(f"Ambiguous stdout for {sample_id}{suffix}: {list(data)}")
        sample_records[sample_id] = value
        log_paths.add(rel(path))
    for arm, item in data.items():
        parity = mean(value[1][arm][1] for value in sample_records.values())
        if item["n"] != len(cohort) or not math.isclose(parity, item["greedy_parity_rate"]):
            raise ValueError(f"Stdout count/parity mismatch for {budget} {arm}")
    return sample_records, sorted(log_paths)


def read_campaign(indexed):
    rows = defaultdict(dict)
    contrasts = defaultdict(list)
    cohorts = {}
    for path in sorted(CAMPAIGN.glob("p*/summary.json")):
        summary = read_json(path)
        config_path = path.with_name("run_config.json")
        receipt_path = path.with_name("audit_receipt.json")
        config, audit = read_json(config_path), read_json(receipt_path)
        assert audit["job_id"] == path.parent.name
        assert audit["compaction"]["preserved_source_sha256"][rel(path)] == sha(path)
        assert config["gpu_name"] == summary["gpu_name"]
        count = len(config["sample_ids"])
        assert count == len(set(config["sample_ids"])) == audit["sample_count"]
        assert count * len(config["arms"]) == audit["case_count"]
        assert summary["num_expected"] == summary["num_completed"] == count
        group, dataset = audit["component"], config["dataset"]
        for raw_budget, block in summary["by_visual_budget"].items():
            budget = 0 if raw_budget == "all" else int(raw_budget)
            assert block["num_completed"] == count
            arm_data = block["arms"]
            assert set(arm_data) == {arm["name"] for arm in config["arms"]}
            discrete, logs = match_progress(indexed, config, budget, arm_data)
            visual = [entry[0] for entry in discrete.values()]
            common = provenance(path, config, audit["job_id"], summary["peak_allocated_memory_gb"])
            common.update(audit=rel(receipt_path), progress_logs=";".join(logs))
            cohorts[common["source"]] = set(discrete)
            for name, item in arm_data.items():
                model, arm = name.split("_", maxsplit=1)
                n_tau = sum(entry[1][name][0] for entry in discrete.values())
                tau = item["tau_effective_sample_mean"]
                assert math.isclose(item["tau_proposal_micro"] + 1, item["tau_effective_micro"])
                retained = [math.ceil(n * (RETENTION[arm] / 100)) for n in visual]
                row = {
                    "checkpoint": MODELS[model], "group": group, "dataset": dataset,
                    "budget": budget, "arm": arm, "evidence": "compacted_summary", **common,
                    "n": count, "tau_proposal_n": n_tau, "tau_effective_n": n_tau,
                    "esr_n": count, "dsr_n": count, "tau_effective": tau,
                    "tau_proposal": tau - 1 if tau is not None else None,
                    "tau_effective_micro": item["tau_effective_micro"],
                    "tau_proposal_micro": item["tau_proposal_micro"],
                    "esr": item["esr_mean"], "dsr": item["dsr_mean"],
                    "parity": item["greedy_parity_rate"],
                    "ar_total_s": item["target_time_mean_s"],
                    "spec_total_s": item["speculative_total_time_mean_s"],
                    "spec_decode_s": item["speculative_decode_time_mean_s"],
                    "draft_kv_bytes_peak": item["draft_kv_bytes_peak_mean"],
                    "visual_tokens": mean(visual), "kept_visual_tokens": mean(retained),
                    "visual_tokens_source": "runner_stdout_and_selector_count",
                    "visual_tokens_min": min(visual), "visual_tokens_max": max(visual),
                }
                key = cell_key(row)
                assert key not in rows[model], key
                rows[model][key] = row
            for model, metrics in block["paired_cut_minus_full"].items():
                if not {"Cut", "Full"} <= {a.split("_", 1)[1] for a in arm_data if a.startswith(model + "_")}:
                    continue
                for metric in METRICS:
                    key = "tau_effective" if metric == "tau_proposal" else metric
                    stat = metrics[f"{key}_cut_minus_full"]
                    contrasts[model].append({
                        "group": group, "dataset": dataset, "budget": budget, "left": "Cut",
                        "right": "Full", "metric": metric, "n": stat["n"], "value": stat["mean"],
                        "lo": stat["ci95_low"], "hi": stat["ci95_high"],
                        "scope": "same_run_both_greedy_parity", "left_source": rel(path),
                        "right_source": rel(path), "backend": common["backend"], "gpu": common["gpu"],
                    })
    return rows, contrasts, cohorts


def read_source_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def manifest_video_clusters(config):
    dataset = config["dataset"]
    if dataset == "vdc":
        return {sample_id: sample_id for sample_id in config["sample_ids"]}
    path = Path(config["manifest"])
    assert sha(path) == config["manifest_sha256"], path
    manifest = read_source_rows(path)
    if dataset == "mvbench":
        return {row["sample_id"]: row["video_relpath"] for row in manifest}
    return {str(row.get("source_id", row["video_name"])): row["video_name"] for row in manifest}


def exact_timing_sample(raw, arm, video_cluster, source_line, source_arm):
    """Extract report scalars while retaining pointers to exact native traces."""
    ar_hash = raw["target_output_sha256"]
    spec_hash = arm["spec_output_sha256"]
    assert arm["target_output_sha256"] == ar_hash
    assert arm["parity"] == (ar_hash == spec_hash) == (arm["first_divergence_pos"] is None)
    counts = arm["valid_acceptance_rounds"]
    assert sum(counts) == arm["rounds"]
    assert len(counts) == len(arm["proposal_capacity_per_round"]) == len(arm["full_accepted_draft_tokens_per_round"])
    for metric, trace in (("tau_proposal", "accepted_draft_tokens_per_round"),
                          ("tau_effective", "effective_tokens_per_round")):
        values = [count for count, valid in zip(arm[trace], counts, strict=True) if valid]
        assert arm[metric] == (mean(values) if values else None), (raw["sample_id"], source_arm, metric)
    ar_total, ar_decode = raw["target_generate_time_s"], raw["target_decode_time_s"]
    spec_total, spec_decode = arm["speculative_total_time_s"], arm["speculative_decode_time_s"]
    esr, dsr = ar_total / spec_total, ar_decode / spec_decode
    assert all(math.isfinite(value) and value > 0 for value in (esr, dsr))
    assert math.isclose(esr, arm["esr"]) and math.isclose(dsr, arm["dsr"])
    return {
        "source_line": source_line, "source_arm": source_arm,
        "sample_id": raw["sample_id"], "video_cluster": video_cluster,
        "prompt_tokens": raw["prompt_tokens"], "visual_tokens": raw["visual_tokens_total"],
        "kept_visual_tokens": arm["visual_tokens_retained"], "parity": arm["parity"],
        "tau_proposal": arm["tau_proposal"], "tau_effective": arm["tau_effective"], "esr": esr, "dsr": dsr,
        "ar_total_s": ar_total, "spec_total_s": spec_total, "ar_decode_s": ar_decode,
        "spec_decode_s": spec_decode, "ar_prefill_s": raw["target_prefill_time_s"],
        "spec_prefill_s": arm["target_prefill_time_s"], "selection_s": arm["visual_selection_time_s"],
        "draft_forward_s": arm["draft_forward_time_s"], "verify_s": arm["target_verifier_time_s"],
        "input_prepare_s": raw["input_prepare_time_s"], "target_kv_bytes_peak": arm["target_kv_bytes_peak"],
        "draft_kv_bytes_peak": arm["draft_kv_bytes_peak"], "ar_tokens": raw["target_output_tokens"],
        "spec_tokens": arm["spec_output_tokens"], "first_divergence_pos": arm["first_divergence_pos"],
        "ar_output_hash": ar_hash, "spec_output_hash": spec_hash,
    }


def audited_timing_run(prior_dir, recovery_dir):
    evidence_path = recovery_dir / "evidence_receipt.json"
    evidence = read_json(evidence_path)
    paths = [recovery_dir / name for name in ("samples.jsonl", "summary.json", "run_config.json", "audit_receipt.json")]
    for path in paths:
        assert evidence["source_sha256"].get(rel(path)) == sha(path), path
    samples_path, summary_path, config_path, audit_path = paths
    summary, config, audit = map(read_json, (summary_path, config_path, audit_path))
    prior = read_json(prior_dir / "audit_receipt.json")
    prior_config = read_json(prior_dir / "run_config.json")
    identity = ("job_id", "job_signature")
    audit_fields = (*identity, "component", "checkpoints", "sample_count", "case_count")
    assert all(audit[k] == prior[k] for k in audit_fields), audit_path
    assert all(evidence[k] == audit[k] for k in identity), evidence_path
    assert audit["job_id"] == prior_dir.name == recovery_dir.name
    protocol = (
        "dataset", "sample_ids", "visual_budgets", "arms", "manifest_sha256", "calibration_sha256",
        "max_new_tokens", "nframes", "min_pixels", "max_pixels", "warmup_samples",
        "attention_implementation", "gpu_name", "target_model_fingerprint", "target_model_revision",
        "target_config_sha256",
    )
    for field in protocol:
        assert config[field] == prior_config[field], (config_path, field)
    assert set(config["model_variants"]) == set(prior_config["model_variants"]), config_path
    for name, model in config["model_variants"].items():
        for field in ("checkpoint_size_bytes", "draft_config_sha256"):
            assert model[field] == prior_config["model_variants"][name][field], (config_path, name, field)
    assert summary["gpu_name"] == config["gpu_name"], summary_path
    assert len(config["sample_ids"]) == audit["sample_count"]
    assert len(config["arms"]) * len(config["sample_ids"]) == audit["case_count"]
    return samples_path, summary, config, audit["component"], evidence


def read_recovery():
    rows = defaultdict(dict)
    samples = defaultdict(lambda: defaultdict(list))
    scores = defaultdict(lambda: defaultdict(list))
    cohorts = {}
    for old_summary in sorted(CAMPAIGN.glob("p*/summary.json")):
        run = RECOVERY / old_summary.parent.name
        if not (run / "evidence_receipt.json").is_file():
            continue
        path, summary, config, group, evidence = audited_timing_run(old_summary.parent, run)
        common = provenance(path, config, run.name, summary["peak_allocated_memory_gb"])
        common.update(audit=rel(run / "audit_receipt.json"), evidence_receipt=rel(run / "evidence_receipt.json"),
                      campaign_summary=rel(old_summary))
        dataset = config["dataset"]
        video_clusters = manifest_video_clusters(config)
        run_samples = defaultdict(list)
        cohort_ids = set(config["sample_ids"])
        arm_configs = {arm["name"]: arm for arm in config["arms"]}
        budgets = defaultdict(list)
        for line_number, raw in enumerate(read_source_rows(path), 1):
            budgets[raw["visual_budget"] or 0].append(raw["sample_id"])
            assert set(raw["arms"]) == arm_configs.keys(), (path, line_number)
            ar_scores = (score_predictions(dataset, raw["meta"], raw["target_prediction_text"])
                         if group == "heldout" else {})
            cluster = video_clusters[raw["sample_id"]]
            for name, arm_data in raw["arms"].items():
                model, arm = name.split("_", 1)
                assert arm_data["model_key"] == arm_configs[name]["model_key"] == model
                assert bool(arm_data.get("zero_visual")) == (arm == "Zero")
                key = (group, dataset, raw["visual_budget"] or 0, arm)
                sample = exact_timing_sample(raw, arm_data, cluster, line_number, name)
                run_samples[model, key].append(sample)
                if ar_scores:
                    spec_scores = score_predictions(dataset, raw["meta"], arm_data["spec_prediction_text"])
                    for metric, ar_score in ar_scores.items():
                        scores[model][dataset, metric, arm].append({
                            "dataset": dataset, "metric": metric, "arm": arm, "source": common["source"],
                            "sample_id": sample["sample_id"], "video_cluster": cluster,
                            "source_line": line_number, "source_arm": name,
                            "ar": ar_score, "spec": spec_scores[metric], "delta": spec_scores[metric] - ar_score,
                        })
        assert set(budgets) == set(config["visual_budgets"] or [0]), path
        for ids in budgets.values():
            assert len(ids) == len(cohort_ids) and set(ids) == cohort_ids, path
        assert summary["num_expected"] == summary["num_completed"] == sum(map(len, budgets.values())), path
        cohorts[common["source"]] = cohort_ids
        for (model, key), data in run_samples.items():
            _, _, budget, arm = key
            assert key not in rows[model], key
            row = {
                "checkpoint": MODELS[model], "group": group, "dataset": dataset, "budget": budget,
                "arm": arm, "evidence": "recovered_samples", **common,
                "n": len(data), "n_videos": len({item["video_cluster"] for item in data}),
                "parity": mean(item["parity"] for item in data),
                "visual_tokens_source": "recovered_samples",
                "visual_tokens_min": min(item["visual_tokens"] for item in data),
                "visual_tokens_max": max(item["visual_tokens"] for item in data),
                "esr_below_one_n": sum(item["esr"] < 1 for item in data),
                "first_divergence_n": sum(item["first_divergence_pos"] is not None for item in data),
                **{field: average(data, field) for field in DETAILS},
            }
            native = summary["by_visual_budget"][str(budget) if budget else "all"]["arms"][data[0]["source_arm"]]
            row.update({metric + "_micro": native[metric + "_micro"] for metric in METRICS[:2]})
            for metric in METRICS:
                stats = cluster_estimate((item["video_cluster"], item[metric]) for item in data)
                field = metric + ("_sample_mean" if metric.startswith("tau_") else "_mean")
                if field in native:
                    assert stats["mean"] == native[field] or math.isclose(stats["mean"], native[field]), (path, field)
                store_estimate(row, metric, stats)
            rows[model][key] = row
            samples[model][key] = data
    return rows, samples, scores, cohorts


def load_historical(folder):
    raw = defaultdict(list)
    path = PACK / f"{folder.name}_timing_by_sample.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["evidence"] == "four_metrics":
                    raw[cell_key(row)].append(row)
    included = {}
    for row in read_csv(folder / "tables/metrics_summary.csv"):
        if row["evidence"] != "four_metrics":
            continue
        key = cell_key(row)
        dataset_rows = raw[key]
        path = ROOT / row["source"]
        config = read_json(path.with_name("run_config.json"))
        peak = read_json(path.with_name("summary.json"))["peak_allocated_memory_gb"]
        assert len(dataset_rows) == int(row["n"])
        for metric in METRICS:
            assert math.isclose(average(dataset_rows, metric), float(row[metric]))
        for name in ("budget", "n", "n_videos", *(metric + "_n" for metric in METRICS)):
            row[name] = int(row[name])
        for name in ("parity", *(metric + tail for metric in METRICS for tail in ("", "_lo", "_hi"))):
            row[name] = float(row[name])
        row.update(provenance(path, config, path.parent.name, peak))
        row["checkpoint"] = folder.name
        row.update({field: average(dataset_rows, field) for field in DETAILS})
        row["visual_tokens_source"] = "historical_samples"
        row["visual_tokens_min"] = min(r["visual_tokens"] for r in dataset_rows)
        row["visual_tokens_max"] = max(r["visual_tokens"] for r in dataset_rows)
        row["esr_below_one_n"] = sum(r["esr"] < 1 for r in dataset_rows if r["esr"] is not None)
        included[key] = row
    return included, raw


def validate_matrix(rows, cohorts, raw):
    expected = {
        (group, dataset, budget, arm)
        for group, dataset, budgets, arms in (
            ("sweep", "vdc", BUDGETS, ARMS), ("zero", "vdc", BUDGETS, ("Zero",)),
            ("deployment", "vdc", BUDGETS[-2:], SHORT),
            *(("heldout", ds, (0,), SHORT) for ds in DATASETS),
        )
        for budget in budgets for arm in arms
    }
    assert set(rows) == expected, (expected - rows.keys(), rows.keys() - expected)
    for key, data in raw.items():
        ids = {r["sample_id"] for r in data}
        if len(ids) == rows[key]["n"]:
            cohorts[rows[key]["source"]] = ids
    by_scope = defaultdict(list)
    for (group, dataset, budget, _), row in rows.items():
        by_scope["sweep" if group == "zero" else group, dataset, budget].append(row)
    checks = (
        "backend", "gpu", "manifest_sha256", "calibration_sha256", "max_new_tokens",
        "nframes", "min_pixels", "max_pixels", "warmup_samples",
    )
    for scope, values in by_scope.items():
        base = values[0]
        for row in values[1:]:
            assert all(row[k] == base[k] for k in checks), (scope, row["run_id"], base["run_id"])
            if row["target_model_fingerprint"] != base["target_model_fingerprint"]:
                assert row["group"] == "zero" and row["run_id"] in {"p4-051", "p4-052", "p4-053"}
            assert cohorts[row["source"]] == cohorts[base["source"]], scope


def build_contrasts(folder, rows, native):
    pairs = (
        ("Cut", "Full"), ("Ret10", "Full"), ("Ret10", "Cut"),
        ("Ret25", "Full"), ("Ret50", "Full"), ("Ret75", "Full"),
        ("Zero", "Full"), ("Zero", "Cut"),
    )
    historical = {
        (r["group"], int(r["budget"]), r["left"], r["right"]): r
        for r in read_csv(folder / "tables/paired_contrasts.csv") if r["n"]
    }
    result = list(native)
    for group, budgets in (("sweep", BUDGETS), ("deployment", BUDGETS[-2:])):
        for budget in budgets:
            for left, right in pairs:
                source = rows.get(("zero" if left == "Zero" else group, "vdc", budget, left))
                reference = rows.get((group, "vdc", budget, right))
                if source is None or reference is None or (group == "deployment" and left == "Zero"):
                    continue
                if source["target_model_fingerprint"] != reference["target_model_fingerprint"]:
                    continue
                paired = historical.get((group, budget, left, right))
                if paired:
                    assert source["source"] == reference["source"]
                for metric in METRICS:
                    result.append({
                        "group": group, "dataset": "vdc", "budget": budget,
                        "left": left, "right": right, "metric": metric,
                        "n": int(paired["n"]) if paired else None,
                        "value": float(paired[metric]) if paired else source[metric] - reference[metric],
                        "lo": float(paired[metric + "_lo"]) if paired else None,
                        "hi": float(paired[metric + "_hi"]) if paired else None,
                        "scope": "same_run_sample_paired" if paired else "difference_of_arm_means",
                        "left_source": source["source"], "right_source": reference["source"],
                        "backend": source["backend"], "gpu": source["gpu"],
                    })
    return result


def build_quality(folder, rows):
    previous = {
        (r["dataset"], r["metric"], r["arm"], r["source"]): r
        for r in read_csv(folder / "tables/heldout_quality_summary.csv")
        if r["evidence"] == "four_metrics"
    }
    result = []
    for dataset, metric, _ in QUALITY:
        for arm in SHORT:
            timing = rows["heldout", dataset, 0, arm]
            observed = previous.get((dataset, metric, arm, timing["source"]))
            row = {
                "dataset": dataset, "metric": metric, "arm": arm, "source": timing["source"],
                "gpu": timing["gpu"], "backend": timing["backend"], "n_timing": timing["n"],
                "parity": timing["parity"], "evidence": "scorer_unavailable",
                **dict.fromkeys(("n", "n_videos", "ar", "spec", "delta", "delta_lo", "delta_hi")),
            }
            if observed:
                row.update(observed)
                for field in ("ar", "spec", "delta", "delta_lo", "delta_hi"):
                    row[field] = float(row[field])
            result.append(row)
    return result


def estimate(row, metric, decimals=3, scale=1):
    return interval(row.get(metric), row.get(metric + "_lo"), row.get(metric + "_hi"), decimals, scale)


def interval(value, lo=None, hi=None, decimals=3, scale=1):
    if value is None:
        return "—"
    text = f"{value * scale:.{decimals}f}"
    if lo is not None and hi is not None:
        return f"{text} [{lo * scale:.{decimals}f}, {hi * scale:.{decimals}f}]"
    return text


def table(headers, data):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *["| " + " | ".join(map(str, row)) + " |" for row in data],
    ])


def figure_markdown(index, caption):
    stem = f"F{index}_campaign"
    return f"![{caption}](figures/{stem}.png)\n\n{caption}. [PDF](figures/{stem}.pdf)"


def short_gpu(row):
    return row["gpu"].split()[-1]


def run_link(folder, row):
    source = link(folder, row["source"], row["run_id"])
    return f"{source} · {row['backend']} · {short_gpu(row)}"


def table_metrics(row):
    return [
        row["n"], row["tau_effective_n"], *(estimate(row, m) for m in METRICS),
        f"{100 * row['parity']:.0f}%",
    ]


def report_sections(folder, rows, contrasts, quality):
    parts = ["## 3. Nhóm 1A · Visual retention"]
    parts.append(
        "Target nhận toàn bộ video ở mọi arm. Full và Zero giữ các vị trí visual, Zero đặt feature "
        "visual ở drafter về 0, còn Cut bỏ các vị trí đó. Ret10/25/50/75 dùng selector "
        "`temporal_spatial`. N nhận diện số ca đã audit, N τ đếm ca có vòng xác minh hợp lệ. "
        "ESR và DSR tính tỷ số AR/spec theo từng ca cùng lượt trước khi lấy trung bình. "
        "Các ô có ngoặc vuông mang CI bootstrap 95% từ hồ sơ từng mẫu lịch sử. "
        "Hình và bảng dùng trung bình theo mẫu cho cả hai τ. Với summary nén, "
        "τ proposal = τ effective − 1 do mỗi vòng hợp lệ có một target bonus token. "
        "Các tổng hợp nén giữ số trung bình toàn độ chính xác và thiếu CI từng arm. "
        "N τ và số visual token được đối chiếu từ toàn bộ ID và parity trong log. "
        "Số token giữ của lượt nén được tính từ số token ở log và quy tắc làm tròn lên của selector."
    )
    parts.append(
        "[Bảng nguồn, GPU, N theo metric và SHA-256](tables/campaign_timing_summary.csv) · "
        "[Các contrast và phạm vi ghép](tables/campaign_timing_contrasts.csv)."
    )
    sweep = [
        rows["zero" if arm == "Zero" else "sweep", "vdc", budget, arm]
        for budget in BUDGETS for arm in (*reversed(ARMS), "Zero")
    ]
    parts.append(table(
        ("Budget", "Arm", "Phiên · backend · GPU", "N", "N τ", "τ proposal", "τ effective",
         "ESR ×", "DSR ×", "Parity", "Visual giữ, TB", "KV MiB"),
        ([r["budget"], r["arm"], run_link(folder, r), *table_metrics(r),
          interval(r["kept_visual_tokens"], decimals=1), interval(r["draft_kv_bytes_peak"] / 2**20, decimals=2)]
         for r in sweep),
    ))
    has_target_difference = folder.name == "DSpark_Balanced"
    if has_target_difference:
        parts.append(
            "Zero ở 400, 3K và 13K dùng snapshot HF `66285546…` với fingerprint "
            "`f910b318…` trong p4-051/052/053. Full và Cut ở các budget này dùng target local "
            "fingerprint `d2ec9f65…`. Chỉ báo từng arm ở ba mốc đó. Zero ở 25K dùng cùng "
            "fingerprint target local với sweep nhưng khác lượt chạy."
        )
    parts.append("### Chênh lệch τ theo arm")
    parts.append(
        "Chênh lệch giữ CI khi có ghép từng mẫu và cùng AR ở phiên nguồn. "
        "Các phép trừ trung bình khác lượt hoặc chỉ còn summary được dùng để mô tả. "
        "Bảng bên dưới hiển thị cỡ mẫu ghép khi nguồn còn số đếm. "
        "CI cặp Cut–Full từ summary mới được lưu riêng trong CSV vì routine nguồn chỉ giữ "
        "các ca mà cả hai arm có greedy parity với AR, với N riêng theo metric."
    )
    visible = [
        r for r in contrasts if r["group"] == "sweep" and r["metric"] == "tau_effective"
        and r["scope"] != "same_run_both_greedy_parity"
        and (r["left"] in {"Cut", "Ret10", "Zero"})
    ]
    parts.append(table(
        ("Budget", "Contrast", "N ghép", "Δ τ effective", "Phạm vi"),
        ([r["budget"], f"{r['left']} − {r['right']}", r["n"] or "—",
          interval(r["value"], r["lo"], r["hi"]),
          "Ghép từng ca cùng AR" if r["scope"] == "same_run_sample_paired" else "Hiệu hai trung bình"]
         for r in visible),
    ))
    parts.append(figure_markdown(
        1, "F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. "
           "Điểm rỗng ở panel contrast là hiệu hai trung bình"
    ))
    parts.append(figure_markdown(
        2, "F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. "
           "Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết"
    ))
    parts.append("## 4. Nhóm 1A-FA · Tốc độ triển khai")
    parts.append(
        "Đối chiếu `vdflash_fa` với sweep `sdpa` tại 13K và 25K trên GPU ghi ở từng ô. "
        "Mỗi tỷ số dùng AR của chính lượt. Những ô ESR có cận dưới CI 95% trên 1× "
        "đạt ngưỡng tăng tốc end-to-end của template. Điểm ước lượng quanh 1× chỉ mô tả phiên đo. "
        "Bảng tổng latency dùng timer sinh đầu ra và đơn vị giây."
    )
    fa = [rows["deployment", "vdc", b, arm] for b in BUDGETS[-2:] for arm in SHORT]
    parts.append(table(
        ("Budget", "Arm", "Phiên · backend · GPU", "N", "N τ", "τ proposal", "τ effective",
         "ESR ×", "DSR ×", "Parity", "AR tổng (s)", "Spec tổng (s)", "Spec decode (s)", "KV MiB"),
        ([r["budget"], r["arm"], run_link(folder, r), *table_metrics(r),
          *(interval(r.get(k)) for k in ("ar_total_s", "spec_total_s", "spec_decode_s")),
          interval(r["draft_kv_bytes_peak"] / 2**20, decimals=2)] for r in fa),
    ))
    ci_rows = [r for r in fa if "esr_lo" in r]
    confident = [f"{r['budget']} {r['arm']}" for r in ci_rows if r["esr_lo"] > 1]
    above = [f"{r['budget']} {r['arm']}" for r in fa if "esr_lo" not in r and r["esr"] > 1]
    parts.append(
        f"Cận dưới ESR vượt 1× ở {len(confident)}/{len(ci_rows)} ô có CI"
        + (f" ({', '.join(confident)})" if confident else "") + ". "
        + (f"Có {len(fa) - len(ci_rows)} ô chỉ còn trung bình, gồm {len(above)} ô trên 1×"
           + (f" ({', '.join(above)})" if above else "") + ". " if len(fa) > len(ci_rows) else "")
        + "Bảng dưới giữ phân rã latency đo được và số mẫu có ESR < 1× khi có dữ liệu từng ca. "
          "Peak allocated là số đo toàn phiên, bao gồm các checkpoint cùng nạp nếu có."
    )
    long_rows = [
        rows[group, "vdc", budget, arm]
        for group in ("sweep", "deployment") for budget in BUDGETS[-2:] for arm in SHORT
    ]
    parts.append(table(
        ("Backend", "Budget", "Arm", "Prefill (s)", "Select (s)", "Draft (s)", "Verify (s)",
         "Peak phiên GiB", "N ESR < 1×"),
        ([r["backend"], r["budget"], r["arm"],
          *(interval(r.get(k)) for k in ("spec_prefill_s", "selection_s", "draft_forward_s", "verify_s")),
          interval(r["run_peak_allocated_gib"], decimals=2), r.get("esr_below_one_n", "—")]
         for r in long_rows),
    ))
    parts.append(figure_markdown(
        4, "F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. "
           "Panel latency sử dụng các scope timer riêng"
    ))
    parts.append("## 7. Nhóm 3 · Chất lượng và held-out")
    parts.append(
        "Full, Ret10 và Cut chạy `sdpa` trên RTX A4000 với 12 frame trong config. "
        "Giới hạn sinh lần lượt là 128 token cho VideoChair/VidHalluc và 64 cho MVBench. "
        "Parity là tỷ lệ trùng toàn bộ chuỗi token với AR cùng lượt. "
        "Các trường độ dài đầu ra và điểm tác vụ của lượt bổ sung đã thiếu sau nén. "
        "Các điểm tác vụ bên dưới chỉ lấy từ scorer đúng phiên timing, dùng bootstrap theo cụm video."
    )
    for dataset, label in DATASETS.items():
        heldout = [rows["heldout", dataset, 0, arm] for arm in SHORT]
        parts.append(f"### {label}")
        parts.append(table(
            ("Arm", "Phiên · backend · GPU", "N", "N τ", "τ proposal", "τ effective", "ESR ×",
             "DSR ×", "Parity", "Tokens AR/spec (TB)", "Visual token TB [min, max]"),
            ([r["arm"], run_link(folder, r), *table_metrics(r),
              f"{interval(r.get('ar_tokens'), decimals=1)} / {interval(r.get('spec_tokens'), decimals=1)}",
              f"{r['visual_tokens']:.1f} [{r['visual_tokens_min']}, {r['visual_tokens_max']}]"]
             for r in heldout),
        ))
        parts.append(table(
            ("Metric", "Arm", "N điểm", "AR %", "Spec %", "Δ điểm phần trăm [CI 95%]"),
            ([r["metric"], r["arm"], r["n"] or "—", interval(r["ar"], decimals=2, scale=100),
              interval(r["spec"], decimals=2, scale=100),
              interval(r["delta"], r["delta_lo"], r["delta_hi"], decimals=2, scale=100)]
             for r in quality if r["dataset"] == dataset),
        ))
    parts.append(
        "Các arm MVBench ở cả năm checkpoint đạt 100% parity trong phiên timing. "
        "Với scorer xác định dùng cùng chuỗi đầu ra, parity này kéo theo cùng điểm với AR "
        "cho các ca đó. Ô điểm để trống khi thiếu kết quả scorer số tuyệt đối. "
        "VideoChair và VidHalluc cần dữ liệu dự đoán và scorer cho những arm có lệch token. "
        "[Bảng điểm, nguồn và ô chưa khôi phục](tables/campaign_timing_quality.csv)."
    )
    parts.append(figure_markdown(
        6, "F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm"
    ))
    return "\n\n".join(parts) + "\n"


def plot_point(ax, x, value, lo=None, hi=None, color="#245782", marker="o", hollow=False):
    if value is None:
        return
    ax.plot(
        x, value, marker=marker, color=color, markerfacecolor="white" if hollow else color,
        markersize=5, linestyle="none", zorder=3,
    )
    if lo is not None and hi is not None:
        ax.vlines(x, lo, hi, color=color, linewidth=1.2, zorder=2)
        ax.plot([x, x], [lo, hi], linestyle="none", marker="_", color=color, markersize=6)


def point_series(ax, keys, data, metric, color):
    for x, row in zip(keys, data):
        plot_point(ax, x, row.get(metric), row.get(metric + "_lo"), row.get(metric + "_hi"), color)


def save_figure(fig, folder, index):
    stem = folder / "figures" / f"F{index}_campaign"
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


def plot_f1(folder, rows, contrasts):
    fig, axes = plt.subplots(1, 2, figsize=(11.1, 4.3), layout="constrained")
    fig.suptitle(f"{folder.name.replace('_', ' ')} · Visual context")
    positions = np.arange(len(BUDGETS))
    for arm in (*SHORT, "Zero"):
        series = [rows["zero" if arm == "Zero" else "sweep", "vdc", b, arm] for b in BUDGETS]
        color = COLORS[arm]
        line = "none" if arm == "Zero" else "-"
        symbol = "D" if arm == "Zero" else "o"
        axes[0].plot(positions, [r["tau_effective"] for r in series], lw=1.6,
                     linestyle=line, marker=symbol, ms=4.5, c=color, label=arm)
        for x, row in zip(positions, series):
            plot_point(axes[0], x, row["tau_effective"], row.get("tau_effective_lo"),
                       row.get("tau_effective_hi"), color, marker=symbol)
    axes[0].set_xticks(positions, BUDGET_LABELS)
    axes[0].set_xlabel("VDC50 visual budget")
    axes[0].set_ylabel("Effective tokens per round")
    axes[0].set_title("Free-running mean")
    axes[0].legend(frameon=False, ncols=2, loc="best")

    pair_order = (("Cut", "Full"), ("Zero", "Full"), ("Zero", "Cut"))
    pair_colors = (COLORS["Cut"], COLORS["Zero"], COLORS["Ret10"])
    lookup = {
        (r["budget"], r["left"], r["right"]): r for r in contrasts
        if r["group"] == "sweep" and r["metric"] == "tau_effective"
        and r["scope"] != "same_run_both_greedy_parity"
    }
    y_positions = []
    y_labels = []
    for ix, (budget, label) in enumerate(zip(BUDGETS, BUDGET_LABELS)):
        for offset, ((left, right), color) in enumerate(zip(pair_order, pair_colors)):
            y = ix * 4 + offset
            y_positions.append(y)
            y_labels.append(f"{label} · {left} − {right}")
            cell = lookup.get((budget, left, right))
            if cell is None:
                axes[1].text(0.96, y, "unmatched target", transform=axes[1].get_yaxis_transform(),
                             va="center", ha="right", fontsize=7.5, c=".42")
                continue
            filled = cell["scope"] == "same_run_sample_paired"
            axes[1].plot(cell["value"], y, marker="o", ms=4.5, color=color,
                         markerfacecolor=color if filled else "white", zorder=3)
            if filled:
                axes[1].hlines(y, cell["lo"], cell["hi"], color=color, lw=1.3)
    axes[1].axvline(0, c=".60", ls="--", lw=1)
    axes[1].set_yticks(y_positions, y_labels, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Difference in effective tokens per round")
    axes[1].set_title("Filled: paired 95% CI · Open: difference of means")
    save_figure(fig, folder, 1)


def plot_f2(folder, rows, contrasts):
    fig, axes = plt.subplots(2, 3, figsize=(13.3, 7), layout="constrained")
    fig.suptitle(f"{folder.name.replace('_', ' ')} · SDPA retention")
    position = np.arange(len(ARMS))
    deltas = {
        (r["budget"], r["left"]): r for r in contrasts
        if r["group"] == "sweep" and r["metric"] == "tau_effective" and r["right"] == "Full"
        and r["scope"] != "same_run_both_greedy_parity"
    }
    # Full−Full is exactly zero by definition, independently of the arm's CI.
    deltas.update({(b, "Full"): {"value": 0} for b in BUDGETS})
    fields = ("tau_effective", "esr", "dsr", "value", "kept_visual_tokens", "draft_kv_bytes_peak")
    labels = ("Effective tokens per round", "ESR (×)", "DSR (×)", "Δ effective τ vs Full",
              "Retained visual tokens", "Draft KV peak (MiB)")
    for ax, field, label in zip(axes.flat, fields, labels):
        for budget, budget_label in zip(BUDGETS, BUDGET_LABELS):
            series = [rows["sweep", "vdc", budget, arm] for arm in ARMS]
            if field == "value":
                series = [{field: r["value"], field + "_lo": r.get("lo"), field + "_hi": r.get("hi")}
                          for r in (deltas[budget, arm] for arm in ARMS)]
            if field == "draft_kv_bytes_peak":
                series = [{field: r[field] / 2**20} for r in series]
            color = COLORS[budget]
            ax.plot(position, [r[field] for r in series], color=color, lw=1.3, label=budget_label)
            point_series(ax, position, series, field, color)
        if field in ("esr", "dsr", "value"):
            ax.axhline(0 if field == "value" else 1, c=".55", ls="--", lw=1)
        ax.set_title(label)
        ax.set_xticks(position, ["0", "10", "25", "50", "75", "100"])
        if ax in axes[1]:
            ax.set_xlabel("Visual retention (%)")
    axes[0, 0].legend(title="VDC50 budget", frameon=False, ncols=2, fontsize=8)
    save_figure(fig, folder, 2)


def plot_f4(folder, rows):
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.7), layout="constrained")
    fig.suptitle(f"{folder.name.replace('_', ' ')} · AR-paired deployment timing")
    data = [rows[group, "vdc", b, a] for group in ("sweep", "deployment")
            for b in BUDGETS[-2:] for a in SHORT]
    xs = np.arange(len(data))
    for ax, metric in zip(axes[0, :2], ("esr", "dsr")):
        for x, row in zip(xs, data):
            plot_point(ax, x, row[metric], row.get(metric + "_lo"), row.get(metric + "_hi"),
                       color=COLORS[row["arm"]])
        ax.set_title(f"{metric.upper()} (×)")
        ax.axhline(1, c=".55", ls="--", lw=1)
    for ax, fields, title in (
        (axes[0, 2], (("ar_total_s", "AR total"), ("spec_total_s", "Spec total"),
                      ("spec_decode_s", "Spec decode")), "Latency (s)"),
        (axes[1, 0], (("spec_prefill_s", "Spec prefill"), ("selection_s", "Selection"),
                      ("draft_forward_s", "Draft forward"), ("verify_s", "Verify")), "Detailed timers (s)"),
        (axes[1, 1], (("kv_mib", "Draft KV"),), "Draft KV peak (MiB)"),
        (axes[1, 2], (("run_peak_allocated_gib", "Run peak"),), "Run peak allocated (GiB)"),
    ):
        ax.set_title(title)
        augmented = [r | {"kv_mib": r["draft_kv_bytes_peak"] / 2**20} for r in data]
        available = False
        for (field, label), color in zip(fields, ("#2464a0", "#128276", "#b06b21", "#ab3a59")):
            values = [r.get(field, float("nan")) for r in augmented]
            if np.isfinite(values).any():
                ax.plot(xs, values, c=color, marker="o", ms=4, linestyle="none", label=label)
                available = True
        if available and len(fields) > 1:
            ax.legend(frameon=False, fontsize=8)
        if not available:
            ax.text(.5, .5, "Detailed timers unavailable", transform=ax.transAxes, ha="center", c=".4")
    labels = [
        f"{'FA' if r['group']=='deployment' else 'SDPA'} {r['budget']//1000}K\n"
        f"{r['arm']} · {short_gpu(r)}" for r in data
    ]
    for ax in axes.flat:
        ax.set_xticks(xs, labels, rotation=65, ha="right", fontsize=7)
        ax.set_xlim(-0.5, len(data) - 0.5)
        for boundary in (2.5, 5.5, 8.5):
            ax.axvline(boundary, lw=.7, c=".83", zorder=0)
    save_figure(fig, folder, 4)


def plot_f6(folder, rows, quality):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4), layout="constrained")
    fig.suptitle(f"{folder.name.replace('_', ' ')} · Held-out task scores and speed")
    for ax, (dataset, metric, label) in zip(axes.flat, QUALITY):
        ax.set_title(label)
        ax.axhline(0, c=".57", ls="--", lw=1)
        values = [r for r in quality if (r["dataset"], r["metric"]) == (dataset, metric)]
        available = any(r["delta"] is not None for r in values)
        if not available:
            ax.set_ylim(-1, 1)
        for ix, row in enumerate(values):
            if row["delta"] is None:
                ax.text(ix, .08, "missing", transform=ax.get_xaxis_transform(),
                        ha="center", va="center", c=".48", fontsize=8)
            else:
                plot_point(ax, ix, 100 * row["delta"], 100 * row["delta_lo"],
                           100 * row["delta_hi"], COLORS[row["arm"]])
        ax.set_xticks(range(len(SHORT)), SHORT)
        ax.set_xlim(-.5, 2.5)
        ax.set_ylabel("Δ vs AR (percentage points)")
    for ax, metric, title in ((axes[1, 1], "parity", "Greedy token parity"),
                               (axes[1, 2], "esr", "End-to-end speedup")):
        ax.set_title(title)
        for i, dataset in enumerate(DATASETS):
            for j, arm in enumerate(SHORT):
                x = i + (j - 1) * .16
                row = rows["heldout", dataset, 0, arm]
                if metric == "parity":
                    plot_point(ax, x, row[metric] * 100, color=COLORS[arm])
                else:
                    plot_point(ax, x, row[metric], row.get("esr_lo"), row.get("esr_hi"), color=COLORS[arm])
        ax.set_xticks(range(3), DATASETS.values())
        if metric == "parity":
            ax.set_ylim(0, 105)
            ax.set_ylabel("Exact output match (%)")
        else:
            ax.axhline(1, c=".57", ls="--", lw=1)
            ax.set_ylabel("ESR (×)")
    for arm in SHORT:
        axes[1, 1].plot([], [], marker="o", linestyle="none", color=COLORS[arm], label=arm)
    axes[1, 1].legend(frameon=False, loc="upper left", fontsize=8)
    save_figure(fig, folder, 6)


def main():
    plt.rcParams.update({
        "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .17, "axes.axisbelow": True,
        "figure.titlesize": 14, "pdf.fonttype": 42,
    })
    campaign, paired, cohorts = read_campaign(progress_records())
    for model, name in MODELS.items():
        folder = REPORTS / name
        historical, raw = load_historical(folder)
        assert not historical.keys() & campaign[model].keys()
        rows = historical | campaign[model]
        validate_matrix(rows, cohorts, raw)
        contrasts = build_contrasts(folder, rows, paired[model])
        quality = build_quality(folder, rows)
        optional = dict.fromkeys((
            *(metric + suffix for metric in METRICS for suffix in ("_lo", "_hi")),
            *DETAILS, "n_videos", "audit", "progress_logs", "esr_below_one_n",
            "tau_proposal_micro", "tau_effective_micro",
        ))
        summaries = [row | {key: row.get(key) for key in optional} for row in rows.values()]
        for basename, data in (("summary", summaries), ("contrasts", contrasts), ("quality", quality)):
            write_csv(folder / "tables" / f"campaign_timing_{basename}.csv", data)
        (folder / "timing.md").write_text(report_sections(folder, rows, contrasts, quality), encoding="utf-8")
        plot_f1(folder, rows, contrasts)
        plot_f2(folder, rows, contrasts)
        plot_f4(folder, rows)
        plot_f6(folder, rows, quality)
        print(f"{name}: {len(rows)} timing cells, {sum(r['n'] for r in rows.values())} cases")


if __name__ == "__main__":
    main()
