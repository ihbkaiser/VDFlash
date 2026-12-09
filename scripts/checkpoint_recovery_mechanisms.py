"""Validate and compact per-case attention mechanism evidence before pruning raw forward logs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_tokens(token_ids: list[int]) -> str:
    return _sha256_bytes(b"".join(int(v).to_bytes(8, "big", signed=False) for v in token_ids))


def _sha256_positions(positions: list[int]) -> str:
    payload = json.dumps([int(v) for v in positions], separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(payload)


def _output_third(position: int, output_len: int) -> int:
    if output_len <= 0:
        return 1
    clamped = max(0, min(int(position), output_len - 1))
    return min(3, (clamped * 3) // output_len + 1)


def _case_key(row: dict[str, Any]) -> tuple[str, str, str, int, str]:
    return (
        str(row["row_id"]),
        str(row["checkpoint_name"]),
        str(row["sample_id"]),
        int(row["target_visual_tokens"]),
        str(row["visual_condition"]),
    )


def _load_cases(job_dir: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for path in sorted(job_dir.glob("tasks/**/cases.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def _load_summary_keys(summary_csv: Path) -> set[tuple[str, str, str, int, str]]:
    with summary_csv.open(encoding="utf-8", newline="") as stream:
        return {_case_key(row) for row in csv.DictReader(stream)}


def _aggregate_region_stats(records: list[dict[str, Any]]) -> dict[str, dict[str, float | int | None]]:
    region_names: list[str] = []
    for rec in records:
        for name in rec.get("region_key_counts", {}):
            if name not in region_names:
                region_names.append(name)

    mass_sums: dict[str, float] = defaultdict(float)
    mass_counts: dict[str, int] = defaultdict(int)
    density_sums: dict[str, float] = defaultdict(float)
    density_counts: dict[str, int] = defaultdict(int)
    key_counts: dict[str, int] = defaultdict(int)

    for rec in records:
        rec_regions = list(rec.get("region_key_counts", {}).keys())
        region_idx = {name: idx for idx, name in enumerate(rec_regions)}
        mass_by_head = rec.get("region_mass_by_head") or []
        density_by_head = rec.get("region_density_by_head") or []

        for name, idx in region_idx.items():
            kcount = int(rec["region_key_counts"].get(name, 0))
            key_counts[name] += kcount
            head_masses = [float(head[idx]) for head in mass_by_head if idx < len(head)]
            if head_masses:
                mass_sums[name] += sum(head_masses) / len(head_masses)
                mass_counts[name] += 1
            if kcount > 0:
                head_densities = [float(head[idx]) for head in density_by_head if idx < len(head)]
                if head_densities:
                    density_sums[name] += sum(head_densities) / len(head_densities)
                    density_counts[name] += 1

    out: dict[str, dict[str, float | int | None]] = {}
    for name in region_names:
        out[name] = {
            "key_count_total": key_counts[name],
            "mass": (mass_sums[name] / mass_counts[name]) if mass_counts[name] else None,
            "density": (density_sums[name] / density_counts[name]) if density_counts[name] else None,
        }
    return out


def compact_attention_job(job_dir: Path, *, prune: bool = False) -> Path:
    """Validate raw attention forward logs, write compact evidence sidecar, and optionally prune."""
    analysis_dir = job_dir / "analysis"
    sidecar = analysis_dir / "mechanism_evidence.json.gz"
    forward_path = analysis_dir / "attention_forward_summaries.jsonl.gz"
    receipt_path = job_dir / "audit_receipt.json"
    summary_csv = analysis_dir / "case_attention_summary.csv"

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    compaction = receipt.get("compaction", {})
    preserved = compaction.get("preserved_source_sha256", {})

    if not forward_path.exists() and sidecar.is_file():
        expected_sha = preserved.get(str(sidecar))
        if expected_sha and expected_sha == _sha256_bytes(sidecar.read_bytes()):
            return sidecar
        raise RuntimeError(f"Forward summary missing and sidecar checksum not verified: {sidecar}")

    if not forward_path.is_file():
        raise FileNotFoundError(f"Missing attention forward summaries: {forward_path}")

    cases = _load_cases(job_dir)
    if not cases:
        raise ValueError(f"No cases found under {job_dir / 'tasks'}")

    summary_keys = _load_summary_keys(summary_csv)
    case_by_key = {_case_key(case): case for case in cases}
    missing_in_summary = set(case_by_key) - summary_keys
    if missing_in_summary:
        raise ValueError(f"Cases missing from case_attention_summary.csv: {sorted(missing_in_summary)[:3]}")

    forwards_by_key: dict[tuple[str, str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    with gzip.open(forward_path, "rt", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            forwards_by_key[_case_key(rec)].append(rec)

    for key, case in case_by_key.items():
        expected_count = int((case.get("attention_capture") or {}).get("record_count", 0))
        actual_count = len(forwards_by_key.get(key, []))
        if actual_count != expected_count:
            raise ValueError(
                f"Forward record count mismatch for {key[0]}: expected {expected_count}, got {actual_count}"
            )

    case_records: list[dict[str, Any]] = []
    attention_rows: list[dict[str, Any]] = []

    for key, case in case_by_key.items():
        target_ids = [int(v) for v in case.get("target_output_ids", [])]
        spec_ids = [int(v) for v in case.get("speculative_output_ids", [])]
        retained_positions = [int(v) for v in case.get("visual_positions", [])]
        target_sha = _sha256_tokens(target_ids) if target_ids else case.get("target_output_hash")
        spec_sha = _sha256_tokens(spec_ids) if spec_ids else case.get("speculative_output_hash")

        case_records.append(
            {
                "row_id": case["row_id"],
                "checkpoint_name": case["checkpoint_name"],
                "sample_id": case["sample_id"],
                "target_visual_tokens": int(case["target_visual_tokens"]),
                "visual_condition": case["visual_condition"],
                "status": case.get("status", "ok"),
                "actual_visual_tokens": int(case.get("actual_visual_tokens", 0)),
                "draft_context_visual_tokens": int(case.get("draft_context_visual_tokens", 0)),
                "target_input_fingerprint": case.get("target_input_fingerprint"),
                "prompt_input_ids_sha256": case.get("prompt_input_ids_sha256"),
                "target_output_sha256": target_sha,
                "speculative_output_sha256": spec_sha,
                "retained_visual_positions_sha256": _sha256_positions(retained_positions),
                "output_token_count": len(target_ids),
                "forward_record_count": len(forwards_by_key[key]),
            }
        )

        output_len = len(target_ids)
        by_layer_third: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
        for rec in forwards_by_key[key]:
            layer_index = int(rec["layer_index"])
            third = _output_third(int(rec.get("answer_position_start", 0)), output_len)
            by_layer_third[(layer_index, third)].append(rec)

        for (layer_index, third), recs in sorted(by_layer_third.items()):
            attention_rows.append(
                {
                    "row_id": case["row_id"],
                    "checkpoint_name": case["checkpoint_name"],
                    "sample_id": case["sample_id"],
                    "target_visual_tokens": int(case["target_visual_tokens"]),
                    "visual_condition": case["visual_condition"],
                    "layer_index": layer_index,
                    "axis": "normalized_output_third",
                    "index": third,
                    "forward_count": len(recs),
                    "regions": _aggregate_region_stats(recs),
                }
            )

    evidence = {
        "schema_version": 1,
        "job_id": receipt.get("job_id"),
        "cases": case_records,
        "attention": attention_rows,
    }
    tmp_sidecar = sidecar.with_suffix(".tmp.gz")
    with gzip.open(tmp_sidecar, "wt", encoding="utf-8") as stream:
        json.dump(evidence, stream, separators=(",", ":"))
    tmp_sidecar.replace(sidecar)

    sidecar_sha = _sha256_bytes(sidecar.read_bytes())
    compaction = dict(receipt.get("compaction") or {})
    preserved_map = dict(compaction.get("preserved_source_sha256") or {})
    preserved_map[str(sidecar)] = sidecar_sha
    compaction["preserved_source_sha256"] = preserved_map
    if prune:
        pruned_list = list(compaction.get("pruned_files") or [])
        if str(forward_path) not in pruned_list:
            pruned_list.append(str(forward_path))
        compaction["pruned_files"] = pruned_list
    receipt["compaction"] = compaction
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if prune:
        forward_path.unlink()

    return sidecar


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=True, help="Attention job directory.")
    parser.add_argument("--prune", action="store_true", help="Delete raw forward summaries after verification.")
    args = parser.parse_args(argv)
    try:
        compact_attention_job(args.job_dir, prune=args.prune)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
