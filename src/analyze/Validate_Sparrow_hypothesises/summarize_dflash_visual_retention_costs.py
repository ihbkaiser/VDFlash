"""Summarize per-block measured costs from static retention sweep reports."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from src.infer.adaptive_visual_retention import RETENTION_LEVELS


def summarize_reports(paths: Sequence[Path]) -> dict[str, Any]:
    observations: dict[int, dict[float, list[float]]] = defaultdict(
        lambda: {level: [] for level in RETENTION_LEVELS}
    )
    videos: dict[int, set[str]] = defaultdict(set)
    verification_modes: set[str] = set()
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        verification_modes.add(str(report.get("target_verification_mode", "batched")))
        expected_methods = {f"retention_{level:g}" for level in RETENTION_LEVELS}
        if set(report.get("methods", [])) != expected_methods:
            raise ValueError(f"report is not a complete static retention sweep: {path}")
        for sample in report.get("samples", []):
            bucket = int(sample["prompt"]["visual_token_bucket"])
            sample_id = str(sample.get("sample_id", ""))
            if not sample_id:
                raise ValueError(f"sample has no ID in {path}")
            sample_arms = sample.get("arms", {})
            for retention in RETENTION_LEVELS:
                arm = sample_arms.get(f"retention_{retention:g}")
                if not isinstance(arm, dict) or arm.get("status") != "ok":
                    raise ValueError(
                        f"retention {retention:g} failed for {sample_id} in {path}"
                    )
                if arm.get("matches_target_greedy") is not True:
                    raise ValueError(
                        f"retention {retention:g} changed greedy output for {sample_id}"
                    )
                block_costs = []
                for round_row in arm.get("rounds", []):
                    draft_s = float(round_row["draft_s"])
                    selection_s = float(round_row["selection_s"])
                    if draft_s < 0 or selection_s < 0:
                        raise ValueError("static retention report contains negative timings")
                    block_costs.append((draft_s + selection_s) * 1000.0)
                if not block_costs:
                    raise ValueError(f"no profiled blocks for {sample_id} in {path}")
                observations[bucket][retention].extend(block_costs)
                videos[bucket].add(sample_id)
    if not observations:
        raise ValueError("no static retention timing observations were found")
    if len(verification_modes) != 1:
        raise ValueError("static retention reports use different target verification modes")

    profiles: dict[str, dict[str, float]] = {}
    details: dict[str, Any] = {}
    for bucket in sorted(observations):
        profiles[str(bucket)] = {}
        details[str(bucket)] = {"video_count": len(videos[bucket]), "levels": {}}
        for retention in RETENTION_LEVELS:
            values = observations[bucket][retention]
            if not values:
                raise ValueError(
                    f"visual bucket {bucket} is missing retention {retention:g}"
                )
            median_ms = float(statistics.median(values))
            profiles[str(bucket)][str(float(retention))] = median_ms
            ordered = sorted(values)
            details[str(bucket)]["levels"][str(float(retention))] = {
                "block_count": len(values),
                "median_draft_plus_selection_ms": median_ms,
                "mean_draft_plus_selection_ms": float(statistics.mean(values)),
                "p90_draft_plus_selection_ms": float(
                    ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))]
                ),
            }
    return {
        "measurement_scope": "median_measured_draft_plus_selection_ms_per_block",
        "target_verification_mode": verification_modes.pop(),
        "profiles": profiles,
        "details": details,
        "source_reports": [str(path) for path in paths],
        "retention_levels": list(RETENTION_LEVELS),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = [Path(value).expanduser().resolve(strict=True) for value in args.reports]
    output = Path(args.output).expanduser().resolve()
    payload = summarize_reports(paths)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "visual_buckets": sorted(payload["profiles"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
