"""Keep audited checkpoint summaries and remove bulky per-sample artifacts."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

from scripts.plan_checkpoint_followup import build_jobs, job_complete, read_jsonl


GROUP_FIELDS = (
    "checkpoint_name", "target_visual_tokens", "visual_condition", "layer_index",
    "round_index", "answer_position_start",
)
MEAN_FIELDS = (
    "valid_query_head_rows", "query_count", "key_count", "head_count",
    "attention_entropy", "normalized_entropy",
)


def _finite_mean(values):
    valid = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return sum(valid) / len(valid) if valid else None


def _column_means(matrix, region_names):
    columns = defaultdict(list)
    for row in matrix or []:
        for index, name in enumerate(region_names):
            if index < len(row):
                columns[name].append(row[index])
    return {name: _finite_mean(columns[name]) for name in region_names}


def _record_metrics(record, region_names):
    metrics = {
        "valid_query_head_rows": record.get("valid_query_head_rows"),
        "query_count": record.get("query_count"),
        "key_count": record.get("key_count"),
        "head_count": record.get("head_count"),
        "attention_entropy": _finite_mean(record.get("entropy_by_head", [])),
        "normalized_entropy": _finite_mean(record.get("normalized_entropy_by_head", [])),
    }
    for metric_name, field in (("mass", "region_mass_by_head"),
                               ("density", "region_density_by_head"),
                               ("query_mass", "region_mass_by_query_head")):
        matrix = record.get(field, [])
        if metric_name == "query_mass":
            matrix = [head for query in matrix for head in query]
        for region, value in _column_means(matrix, region_names).items():
            suffix = "by_query_head" if metric_name == "query_mass" else "by_head"
            name = "query_mass" if metric_name == "query_mass" else metric_name
            metrics[f"{name}_{region}_{suffix}"] = value
    return metrics


def summarize_attention_forward(path: Path, destination: Path) -> int:
    """Reduce per-forward JSONL to report-level iteration/position means."""
    groups = {}
    region_names = set()
    count = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            regions = list((record.get("region_key_counts") or {}).keys())
            region_names.update(regions)
            key = tuple(record[field] for field in GROUP_FIELDS)
            group = groups.setdefault(key, {"n": 0, "sums": defaultdict(float),
                                            "counts": defaultdict(int)})
            group["n"] += 1
            count += 1
            for metric, value in _record_metrics(record, regions).items():
                if value is None or not math.isfinite(float(value)):
                    continue
                group["sums"][metric] += float(value)
                group["counts"][metric] += 1
    if count == 0:
        raise ValueError(f"No attention forward records in {path}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    regions = sorted(region_names)
    metrics = [*MEAN_FIELDS]
    for metric, suffix in (("mass", "by_head"), ("density", "by_head"),
                           ("query_mass", "by_query_head")):
        metrics.extend(f"{metric}_{region}_{suffix}" for region in regions)
    columns = [*GROUP_FIELDS, "n_forward_records", *[f"mean_{metric}" for metric in metrics]]
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    import csv
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for key, group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
            row = dict(zip(GROUP_FIELDS, key))
            row["n_forward_records"] = group["n"]
            for metric in metrics:
                n = group["counts"].get(metric, 0)
                row[f"mean_{metric}"] = group["sums"][metric] / n if n else ""
            writer.writerow(row)
    temporary.replace(destination)
    return count


def _file_inventory(paths, output_dir):
    files = []
    seen = set()
    for target in paths:
        if target.is_symlink():
            candidates = [target]
        elif target.is_dir():
            candidates = [path for path in target.rglob("*") if path.is_file() or path.is_symlink()]
        elif target.is_file():
            candidates = [target]
        else:
            candidates = []
        for path in candidates:
            if path in seen:
                continue
            seen.add(path)
            try:
                relative = path.relative_to(output_dir).as_posix()
            except ValueError:
                relative = str(path)
            files.append({"path": relative, "bytes": path.lstat().st_size})
    return files


def _remove_targets(paths):
    for target in paths:
        if target.is_symlink() or target.is_file():
            target.unlink(missing_ok=True)
        elif target.is_dir():
            shutil.rmtree(target)


def _prune_targets(job, output_dir):
    runner = job["runner"]
    if runner == "attention":
        return [output_dir / "tasks",
                output_dir / "analysis" / "attention_forward_summaries.jsonl.gz",
                output_dir / "analysis" / "attention_forward_summaries.jsonl"]
    if runner in {"paired_timing", "dspark"}:
        return [output_dir / "samples.jsonl"]
    if runner == "replay_pair":
        return [output_dir / "pairs"]
    raise ValueError(f"Unsupported runner for compaction: {runner}")


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compact_completed_job(job, output_dir):
    """Prune a fully audited job while retaining its aggregate report sources."""
    output_dir = Path(output_dir)
    receipt_path = output_dir / "audit_receipt.json"
    lock_path = output_dir / ".job.lock"
    if not job_complete(job, output_dir) or not lock_path.exists():
        return None
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        if not job_complete(job, output_dir):
            return None
        receipt = json.loads(receipt_path.read_text())
        targets = _prune_targets(job, output_dir)
        if (receipt.get("compaction", {}).get("profile") == "summary_only"
                and not any(target.exists() or target.is_symlink() for target in targets)):
            return {"job_id": job["job_id"], "removed_files": 0,
                    "removed_bytes": 0, "attention_records": None}
        if job["runner"] == "attention":
            forward = output_dir / "analysis" / "attention_forward_summaries.jsonl.gz"
            compact = output_dir / "analysis" / "attention_round_position_summary.csv"
            forward_plain = output_dir / "analysis" / "attention_forward_summaries.jsonl"
            if forward.is_file() and not compact.is_file():
                record_count = summarize_attention_forward(forward, compact)
            elif forward_plain.is_file() and not compact.is_file():
                with forward_plain.open("rb") as source, gzip.open(
                    output_dir / "analysis" / "attention_forward_summaries.tmp.jsonl.gz", "wb"
                ) as destination:
                    shutil.copyfileobj(source, destination)
                temporary = output_dir / "analysis" / "attention_forward_summaries.tmp.jsonl.gz"
                record_count = summarize_attention_forward(temporary, compact)
                temporary.unlink()
            elif compact.is_file():
                record_count = None
            else:
                raise FileNotFoundError(f"No forward attention source or compact summary in {output_dir}")
            original_sources = list(receipt["sources"])
            compact_source = str(compact)
            new_sources = list(dict.fromkeys([*original_sources, compact_source]))
        elif job["runner"] in {"paired_timing", "dspark"}:
            summary = output_dir / "summary.json"
            if not summary.is_file():
                raise FileNotFoundError(summary)
            record_count = None
            original_sources = list(receipt["sources"])
            new_sources = [str(summary)]
        else:
            record_count = None
            original_sources = list(receipt["sources"])
            new_sources = list(original_sources)

        if not all(Path(source).is_file() for source in new_sources):
            raise FileNotFoundError(f"Missing compact report source for {job['job_id']}")
        inventory = _file_inventory(targets, output_dir)
        removed_bytes = sum(item["bytes"] for item in inventory)
        preserved_hashes = {source: _sha256(Path(source)) for source in new_sources}
        compacted_at = datetime.now(timezone.utc).isoformat()
        receipt["sources"] = new_sources
        receipt["compaction"] = {
            "profile": "summary_only",
            "compacted_at_utc": compacted_at,
            "removed_roots": [str(path.relative_to(output_dir)) for path in targets],
            "removed_file_count": len(inventory),
            "removed_bytes": removed_bytes,
            "attention_forward_records_summarized": record_count,
            "preserved_source_sha256": preserved_hashes,
        }
        cleanup_path = output_dir / "cleanup_manifest.json"
        temporary_cleanup = cleanup_path.with_suffix(".json.tmp")
        temporary_cleanup.write_text(json.dumps(receipt["compaction"], indent=2) + "\n")
        temporary_cleanup.replace(cleanup_path)
        temporary_receipt = receipt_path.with_suffix(".json.tmp")
        temporary_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary_receipt.replace(receipt_path)
        _remove_targets(targets)
        return {"job_id": job["job_id"], "removed_files": len(inventory),
                "removed_bytes": removed_bytes, "attention_records": record_count}


def compact_once(jobs, output_root):
    results = []
    for job in jobs:
        result = compact_completed_job(job, output_root / job["job_id"])
        if result and result["removed_files"]:
            results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--priority", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval-seconds", type=float, default=30)
    args = parser.parse_args()
    jobs = build_jobs(read_jsonl(args.gaps), read_jsonl(args.priority))
    while True:
        results = compact_once(jobs, args.output_root)
        for result in results:
            print(json.dumps(result), flush=True)
        complete = all(job_complete(job, args.output_root / job["job_id"])
                       and json.loads((args.output_root / job["job_id"] / "audit_receipt.json").read_text())
                       .get("compaction", {}).get("profile") == "summary_only" for job in jobs)
        if not args.watch or complete:
            return
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
