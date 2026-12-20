"""Aggregate multi-model Visual x Text cross replay, Interaction CIs, Iso-KV, Token Roles, and Free-Running."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
from pathlib import Path
from statistics import fmean
import sys
from typing import Any, Sequence

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.analyze.Validate_Sparrow_hypothesises.mine_existing_visual_text_evidence import (
    _classify_token_text,
)


def _bootstrap_ci(values: Sequence[float], *, reps: int = 2000, seed: int = 20261218) -> dict[str, float]:
    if not values:
        return {"n": 0, "mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    n = len(values)
    rng = random.Random(seed)
    ests = sorted(fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(reps))
    return {
        "n": n,
        "mean": float(fmean(values)),
        "ci95_low": float(ests[int((reps - 1) * 0.025)]),
        "ci95_high": float(ests[int((reps - 1) * 0.975)]),
    }


def _eligible_anchor_min(text_arm: str) -> int:
    if text_arm == "T_NOPROMPT_R64":
        return 64
    if text_arm in ("T_SINK16_R16", "T_UNIFORM32", "T_RANDOM32"):
        return 32
    if text_arm.startswith("T_R") and text_arm[3:].isdigit():
        return int(text_arm[3:])
    return 0


def compute_interaction_ci(
    sample_means: dict[str, dict[tuple[str, str], float]],
    *,
    v_base: str = "V_100",
    v_cut: str = "V_00",
    t_base: str = "T_P100",
    t_cut: str = "T_P10",
    reps: int = 2000,
    seed: int = 20261218,
) -> dict[str, float]:
    """Compute Interaction = (tau(v_cut,t_cut) - tau(v_cut,t_base)) - (tau(v_base,t_cut) - tau(v_base,t_base))."""
    req = [(v_base, t_base), (v_base, t_cut), (v_cut, t_base), (v_cut, t_cut)]
    vals = []
    for sid in sorted(sample_means):
        m = sample_means[sid]
        if all(k in m for k in req):
            inter = (m[(v_cut, t_cut)] - m[(v_cut, t_base)]) - (m[(v_base, t_cut)] - m[(v_base, t_base)])
            vals.append(inter)
    return _bootstrap_ci(vals, reps=reps, seed=seed)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def analyze_campaign(
    *,
    run_dir: Path,
    bootstrap_reps: int = 2000,
    require_complete: bool = False,
) -> dict[str, Any]:
    out_dir = run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional tokenizer for token-role breakdown
    tokenizer = None
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", local_files_only=True)
    except Exception:
        pass
    tok_role_cache: dict[int, str] = {}

    # (model, budget) -> sample_id -> (v_arm, t_arm) -> list[tau_eff]
    grid_samples: dict[tuple[str, int], dict[str, dict[tuple[str, str], list[float]]]] = {}
    grid_hit1: dict[tuple[str, int], dict[str, dict[tuple[str, str], list[float]]]] = {}
    grid_jsd: dict[tuple[str, int], dict[str, dict[tuple[str, str], list[float]]]] = {}
    # Stratified anchor >= 128 for T_R* fair comparison
    grid_samples_ge128: dict[tuple[str, int], dict[str, dict[tuple[str, str], list[float]]]] = {}
    # Iso-KV: (model, budget) -> sample_id -> (iso_b, iso_pol) -> list[tau_eff]
    iso_samples: dict[tuple[str, int], dict[str, dict[tuple[int, str], list[float]]]] = {}
    # Token roles: (model, budget, v_arm, t_arm, role) -> [total, hits]
    role_counts: dict[tuple[str, int, str, str, str], list[int]] = {}

    model_dirs = [d for d in sorted(run_dir.iterdir()) if d.is_dir() and d.name not in ("analysis", "free_running", "pre_existing_evidence", "logs", "queue")]
    file_count = 0
    for mdir in model_dirs:
        for gz in sorted(mdir.glob("*.jsonl.gz")):
            file_count += 1
            with gzip.open(gz, "rt", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    rtype = rec.get("record_type")
                    if rtype == "arm_anchor":
                        model = str(rec["model"])
                        budget = int(rec["budget"])
                        sid = str(rec["sample_id"])
                        v_arm = str(rec["visual_arm"])
                        t_arm = str(rec["text_arm"])
                        anchor = int(rec["anchor"] if "anchor" in rec else rec["anchor_position"])
                        acc_pref = float(rec["accepted_prefix"] if "accepted_prefix" in rec else rec["accepted_prefix_tokens"])
                        tau_eff = acc_pref + 1.0
                        key = (model, budget)

                        # Respect eligibility for T_R*
                        if anchor >= _eligible_anchor_min(t_arm):
                            grid_samples.setdefault(key, {}).setdefault(sid, {}).setdefault((v_arm, t_arm), []).append(tau_eff)
                            if "hit_top1" in rec:
                                grid_hit1.setdefault(key, {}).setdefault(sid, {}).setdefault((v_arm, t_arm), []).append(float(rec["hit_top1"]))
                            if "jsd_bits" in rec:
                                grid_jsd.setdefault(key, {}).setdefault(sid, {}).setdefault((v_arm, t_arm), []).append(float(rec["jsd_bits"]))
                        if anchor >= 128:
                            grid_samples_ge128.setdefault(key, {}).setdefault(sid, {}).setdefault((v_arm, t_arm), []).append(tau_eff)

                        if tokenizer is not None and "target_slot_ids" in rec and "pred_top1_ids" in rec:
                            for tid, pid in zip(rec["target_slot_ids"], rec["pred_top1_ids"]):
                                tid_i = int(tid)
                                if tid_i not in tok_role_cache:
                                    tok_role_cache[tid_i] = _classify_token_text(tokenizer.decode([tid_i], skip_special_tokens=False))
                                role = tok_role_cache[tid_i]
                                bucket = role_counts.setdefault((model, budget, v_arm, t_arm, role), [0, 0])
                                bucket[0] += 1
                                bucket[1] += int(int(pid) == tid_i)

                    elif rtype == "iso_kv":
                        model = str(rec["model"])
                        budget = int(rec["budget"])
                        sid = str(rec["sample_id"])
                        iso_b = int(rec["iso_budget"])
                        iso_pol = str(rec["iso_policy"])
                        tau_eff = float(rec["accepted_prefix"]) + 1.0
                        iso_samples.setdefault((model, budget), {}).setdefault(sid, {}).setdefault((iso_b, iso_pol), []).append(tau_eff)

    if require_complete and file_count == 0:
        raise RuntimeError(f"No replay files found under {run_dir}")

    # 1. Cross matrix summary
    matrix_rows: list[dict[str, Any]] = []
    interaction_rows: list[dict[str, Any]] = []
    for (model, budget), by_sid in sorted(grid_samples.items()):
        # Flatten sample means
        s_means: dict[str, dict[tuple[str, str], float]] = {
            sid: {arm: fmean(vals) for arm, vals in arms.items()}
            for sid, arms in by_sid.items()
        }
        all_arms = sorted({arm for m in s_means.values() for arm in m})
        for v_arm, t_arm in all_arms:
            vals = [s_means[sid][(v_arm, t_arm)] for sid in sorted(s_means) if (v_arm, t_arm) in s_means[sid]]
            stats = _bootstrap_ci(vals, reps=bootstrap_reps)
            h_vals = [
                fmean(grid_hit1[(model, budget)][sid][(v_arm, t_arm)])
                for sid in sorted(grid_hit1.get((model, budget), {}))
                if (v_arm, t_arm) in grid_hit1[(model, budget)][sid]
            ]
            j_vals = [
                fmean(grid_jsd[(model, budget)][sid][(v_arm, t_arm)])
                for sid in sorted(grid_jsd.get((model, budget), {}))
                if (v_arm, t_arm) in grid_jsd[(model, budget)][sid]
            ]
            matrix_rows.append(
                {
                    "model": model,
                    "budget": budget,
                    "stratum": f"eligible_anchor>={_eligible_anchor_min(t_arm)}",
                    "visual_arm": v_arm,
                    "text_arm": t_arm,
                    "n_samples": stats["n"],
                    "tau_eff_mean": stats["mean"],
                    "ci95_low": stats["ci95_low"],
                    "ci95_high": stats["ci95_high"],
                    "hit_top1_mean": float(fmean(h_vals)) if h_vals else 0.0,
                    "jsd_bits_mean": float(fmean(j_vals)) if j_vals else 0.0,
                }
            )

        # Interaction contrasts
        v_base = "V_IMGADPT" if any(k[0] == "V_IMGADPT" for k in all_arms) and not any(k[0] == "V_100" for k in all_arms) else "V_100"
        v_cuts = ("V_NO_IMG",) if v_base == "V_IMGADPT" else ("V_00", "V_01", "V_10")
        for v_cut in v_cuts:
            for t_cut in ("T_P10", "T_P50", "T_R16", "T_R0"):
                inter = compute_interaction_ci(
                    s_means, v_base=v_base, v_cut=v_cut, t_base="T_P100", t_cut=t_cut, reps=bootstrap_reps
                )
                if inter["n"] > 0:
                    interaction_rows.append(
                        {
                            "model": model,
                            "budget": budget,
                            "v_cut": v_cut,
                            "t_cut": t_cut,
                            "n_samples": inter["n"],
                            "interaction_mean": inter["mean"],
                            "ci95_low": inter["ci95_low"],
                            "ci95_high": inter["ci95_high"],
                        }
                    )

    # 2. Iso-KV summary
    iso_rows: list[dict[str, Any]] = []
    for (model, budget), by_sid in sorted(iso_samples.items()):
        s_means = {sid: {arm: fmean(vals) for arm, vals in arms.items()} for sid, arms in by_sid.items()}
        all_iso = sorted({arm for m in s_means.values() for arm in m})
        for iso_b, iso_pol in all_iso:
            vals = [s_means[sid][(iso_b, iso_pol)] for sid in sorted(s_means) if (iso_b, iso_pol) in s_means[sid]]
            stats = _bootstrap_ci(vals, reps=bootstrap_reps)
            iso_rows.append(
                {
                    "model": model,
                    "budget": budget,
                    "iso_budget": iso_b,
                    "iso_policy": iso_pol,
                    "n_samples": stats["n"],
                    "tau_eff_mean": stats["mean"],
                    "ci95_low": stats["ci95_low"],
                    "ci95_high": stats["ci95_high"],
                }
            )

    # 3. Token roles
    role_rows = [
        {
            "model": m,
            "budget": b,
            "visual_arm": v,
            "text_arm": t,
            "token_role": role,
            "positions": cnt[0],
            "hit_top1": cnt[1] / cnt[0] if cnt[0] else 0.0,
        }
        for (m, b, v, t, role), cnt in sorted(role_counts.items())
    ]

    # 4. Free-Running summary
    fr_rows: list[dict[str, Any]] = []
    fr_dir = run_dir / "free_running"
    if fr_dir.is_dir():
        fr_by_key: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
        for jf in sorted(fr_dir.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("status") != "ok":
                    continue
                for arm_name, am in (rec.get("arms") or {}).items():
                    fr_by_key.setdefault((str(rec["model"]), int(rec["budget"]), arm_name), []).append(am)
        for (m, b, arm_name), items in sorted(fr_by_key.items()):
            taus = [float(x["tau_effective"]) for x in items]
            parities = [float(bool(x["exact_parity"])) for x in items]
            decs = [float(x["decode_s"]) for x in items]
            stats = _bootstrap_ci(taus, reps=bootstrap_reps)
            fr_rows.append(
                {
                    "model": m,
                    "budget": b,
                    "arm": arm_name,
                    "n_samples": stats["n"],
                    "tau_eff_mean": stats["mean"],
                    "ci95_low": stats["ci95_low"],
                    "ci95_high": stats["ci95_high"],
                    "exact_parity_rate": float(fmean(parities)) if parities else 0.0,
                    "decode_s_mean": float(fmean(decs)) if decs else 0.0,
                }
            )

    _write_csv(out_dir / "cross_matrix_summary.csv", matrix_rows)
    _write_csv(out_dir / "interaction_ci.csv", interaction_rows)
    _write_csv(out_dir / "iso_kv_pareto.csv", iso_rows)
    _write_csv(out_dir / "token_role_cross_breakdown.csv", role_rows)
    _write_csv(out_dir / "free_running_summary.csv", fr_rows)

    summary = {
        "files_processed": file_count,
        "matrix_rows": len(matrix_rows),
        "interaction_rows": len(interaction_rows),
        "iso_kv_rows": len(iso_rows),
        "token_role_rows": len(role_rows),
        "free_running_rows": len(fr_rows),
    }
    (out_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    res = analyze_campaign(
        run_dir=args.run_dir.resolve(),
        bootstrap_reps=args.bootstrap_reps,
        require_complete=args.require_complete,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
