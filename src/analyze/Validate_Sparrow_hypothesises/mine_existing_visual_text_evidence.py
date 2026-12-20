"""Mine existing on-disk results for Visual Cut vs Text Cut evidence (0 GPU hours)."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
from pathlib import Path
from statistics import fmean
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parents[3]


def _bootstrap_mean_ci(
    values: Sequence[float],
    *,
    reps: int = 2000,
    seed: int = 20261218,
) -> dict[str, float]:
    if not values:
        return {"n": 0, "mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    n = len(values)
    rng = random.Random(seed)
    estimates = sorted(
        fmean(values[rng.randrange(n)] for _ in range(n))
        for _ in range(reps)
    )
    lo_idx = int((reps - 1) * 0.025)
    hi_idx = int((reps - 1) * 0.975)
    return {
        "n": n,
        "mean": float(fmean(values)),
        "ci95_low": float(estimates[lo_idx]),
        "ci95_high": float(estimates[hi_idx]),
    }


def _extract_tau_effective(row: dict[str, Any]) -> float | None:
    if row.get("tau_effective") is not None:
        return float(row["tau_effective"])
    trace = row.get("acceptance_trace")
    if isinstance(trace, list) and trace:
        return float(sum(trace) / len(trace) + 1.0)
    if row.get("accepted_prefix_tokens") is not None:
        return float(row["accepted_prefix_tokens"]) + 1.0
    return None


def summarize_text_vs_visual_suffix_files(
    *,
    repo_root: Path = REPO_ROOT,
    bootstrap_reps: int = 2000,
) -> list[dict[str, Any]]:
    """Summarize existing 50-video Prompt-Text-Cut (0% Vis) vs Visual-Cut (100% Txt)."""
    sources = [
        ("MSD-7B", "text_cut_zero_visual", repo_root / "results/text_cut_zero_visual/msd_7b/msd_text_cut_vdc.jsonl"),
        ("MSD-7B", "visual_cut_full_text", repo_root / "results/full_suffix_retention/msd_7b/msd_retention_suffix_vdc.jsonl"),
        ("DFlash-3B", "text_cut_zero_visual", repo_root / "results/text_cut_zero_visual/dflash/dflash_text_cut_vdc.jsonl"),
        ("DFlash-3B", "visual_cut_full_text", repo_root / "results/full_suffix_retention/dflash/vdc/dflash_retention_suffix_vdc.jsonl"),
    ]
    summary_rows: list[dict[str, Any]] = []
    for model_label, axis_mode, path in sources:
        if not path.is_file():
            continue
        by_ret: dict[float, dict[str, float]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") not in (None, "ok"):
                continue
            ret = row.get("retention_percentage")
            tau = _extract_tau_effective(row)
            sid = str(row.get("sample_id") or row.get("video_name") or "")
            if ret is None or tau is None or not sid:
                continue
            by_ret.setdefault(float(ret), {})[sid] = tau

        base_map = by_ret.get(100.0, {})
        for ret in sorted(by_ret):
            cur_map = by_ret[ret]
            stats = _bootstrap_mean_ci(list(cur_map.values()), reps=bootstrap_reps)
            common_ids = sorted(set(cur_map) & set(base_map))
            deltas = [cur_map[sid] - base_map[sid] for sid in common_ids]
            delta_stats = _bootstrap_mean_ci(deltas, reps=bootstrap_reps)
            summary_rows.append(
                {
                    "model": model_label,
                    "experiment": axis_mode,
                    "retention_pct": ret,
                    "n_samples": stats["n"],
                    "tau_eff_mean": stats["mean"],
                    "tau_eff_ci95_low": stats["ci95_low"],
                    "tau_eff_ci95_high": stats["ci95_high"],
                    "delta_vs_100_mean": delta_stats["mean"],
                    "delta_vs_100_ci95_low": delta_stats["ci95_low"],
                    "delta_vs_100_ci95_high": delta_stats["ci95_high"],
                    "source_path": str(path.relative_to(repo_root)),
                }
            )
    return summary_rows


def summarize_vdc50_visual_sweeps(
    *,
    repo_root: Path = REPO_ROOT,
    bootstrap_reps: int = 2000,
) -> list[dict[str, Any]]:
    """Summarize existing 9-model VDC50 Free-Running Visual sweeps (400..25K)."""
    campaigns = [
        ("sparrow_e2_eval", repo_root / "results/sparrow_e2_3b_eval_20261204"),
        ("sparrow_smatched_eval", repo_root / "results/sparrow_smatched_3b_eval_20261204"),
        ("msd_d1_sparrow_eval", repo_root / "results/checkpoint_diagnostics_20261208/shared"),
        ("msd_d3_d5_eval", repo_root / "results/checkpoint_diagnostics_msd_d3_d5_20261217/shared"),
        ("msd_rung1_eval", repo_root / "results/checkpoint_diagnostics_msd_rung1_20261217/shared"),
    ]
    rows_out: list[dict[str, Any]] = []
    for campaign_name, base_dir in campaigns:
        if not base_dir.is_dir():
            continue
        for budget in (400, 3000, 13000, 25000):
            sample_file = base_dir / f"vdc50_{budget}_sdpa" / "samples.jsonl"
            if not sample_file.is_file():
                continue
            by_arm: dict[str, list[float]] = {}
            for line in sample_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                arms = rec.get("arms") or {}
                for arm_name, metrics in arms.items():
                    tau = metrics.get("tau_effective")
                    if tau is not None:
                        by_arm.setdefault(arm_name, []).append(float(tau))
            for arm_name in sorted(by_arm):
                stats = _bootstrap_mean_ci(by_arm[arm_name], reps=bootstrap_reps)
                rows_out.append(
                    {
                        "campaign": campaign_name,
                        "budget": budget,
                        "arm": arm_name,
                        "n_samples": stats["n"],
                        "tau_eff_mean": stats["mean"],
                        "tau_eff_ci95_low": stats["ci95_low"],
                        "tau_eff_ci95_high": stats["ci95_high"],
                    }
                )
    return rows_out


TOKEN_ROLE_LEXICON = {
    "visual_content": {
        "standing", "clock", "person", "background", "walking", "sitting",
        "holding", "wearing", "man", "woman", "people", "car", "dog",
        "cat", "water", "room", "table", "chair", "tree", "building",
        "shirt", "red", "blue", "white", "black", "green",
    },
    "branching_connector": {
        "and", "or", "but", "then", "of", "in", "on", "with", "at",
        "to", "from", "by", "as", "into", ",",
    },
    "sentence_starter": {
        "the", "this", "in", "a", "an", "scene", "video", "clip", ".",
    },
    "formulaic_collocation": {
        "variety", "objects", "followed", "transitions", "including",
        "series", "features", "shows", "appears", "seen",
    },
}


def _classify_token_text(token_text: str) -> str:
    stripped = token_text.strip().lower()
    if not stripped:
        return "other"
    for role, vocab in TOKEN_ROLE_LEXICON.items():
        if stripped in vocab:
            return role
    return "other"


def summarize_replay_token_roles(
    *,
    repo_root: Path = REPO_ROOT,
    max_files_per_model: int = 200,
) -> list[dict[str, Any]]:
    """Compute Token-Role Hit@1 (Full vs Cut) from existing replay_merged_200 pairs."""
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct", local_files_only=True
        )
    except Exception:
        return []

    sources = [
        ("DFlash-Sparrow-E2", repo_root / "results/sparrow_e2_3b_eval_20261204/replay_merged_200/pairs"),
        ("DFlash-Sparrow-Smatched", repo_root / "results/sparrow_smatched_3b_eval_20261204/replay_merged_200/pairs"),
    ]
    out_rows: list[dict[str, Any]] = []
    for model_name, pair_dir in sources:
        if not pair_dir.is_dir():
            continue
        files = sorted(pair_dir.glob("*.jsonl.gz"))[:max_files_per_model]
        # (budget, role) -> counts
        counts: dict[tuple[int, str], list[int]] = {}
        tok_cache: dict[int, str] = {}
        for fpath in files:
            with gzip.open(fpath, "rt", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("record_type") != "position":
                        continue
                    budget = int(rec["target_visual_tokens"])
                    tid = int(rec["target_greedy_token_id"])
                    if tid not in tok_cache:
                        tok_cache[tid] = _classify_token_text(
                            tokenizer.decode([tid], skip_special_tokens=False)
                        )
                    role = tok_cache[tid]
                    full_hit = int(rec["full_metrics"]["target_hit_top_1"])
                    cut_hit = int(rec["cut_metrics"]["target_hit_top_1"])
                    bucket = counts.setdefault((budget, role), [0, 0, 0])
                    bucket[0] += 1
                    bucket[1] += full_hit
                    bucket[2] += cut_hit
        for (budget, role), (n_pos, full_hits, cut_hits) in sorted(counts.items()):
            out_rows.append(
                {
                    "model": model_name,
                    "budget": budget,
                    "token_role": role,
                    "positions": n_pos,
                    "full_hit_top1": full_hits / n_pos if n_pos else 0.0,
                    "cut_hit_top1": cut_hits / n_pos if n_pos else 0.0,
                    "delta_cut_minus_full": (cut_hits - full_hits) / n_pos if n_pos else 0.0,
                }
            )
    return out_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results/visual_text_cross_replay/pre_existing_evidence",
    )
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--skip-token-roles", action="store_true")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    text_vs_vis = summarize_text_vs_visual_suffix_files(bootstrap_reps=args.bootstrap_reps)
    visual_sweeps = summarize_vdc50_visual_sweeps(bootstrap_reps=args.bootstrap_reps)
    token_roles = [] if args.skip_token_roles else summarize_replay_token_roles()

    _write_csv(args.output_dir / "text_vs_visual_suffix_50videos.csv", text_vs_vis)
    _write_csv(args.output_dir / "vdc50_9model_visual_sweeps.csv", visual_sweeps)
    _write_csv(args.output_dir / "token_role_full_vs_cut.csv", token_roles)

    summary = {
        "text_vs_visual_suffix_rows": len(text_vs_vis),
        "vdc50_visual_sweep_rows": len(visual_sweeps),
        "token_role_rows": len(token_roles),
        "text_vs_visual_suffix": text_vs_vis,
    }
    (args.output_dir / "pre_existing_evidence_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "text_vs_visual_suffix"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
