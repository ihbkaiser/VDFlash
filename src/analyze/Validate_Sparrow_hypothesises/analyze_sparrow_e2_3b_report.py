"""Analyze Sparrow-E2-3B evaluation results, score Sparrow criteria, and generate report figures."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.analyze.Validate_Sparrow_hypothesises.analyze_visual10_selfdistill_report import (  # noqa: E402
    bootstrap_ci,
    paired_contrast_ci,
    rouge_l_f1,
    score_vidhalluc_prediction,
    score_videochair_sample,
)
from src.infer.qwen25vl_dflash_compare import score_mvbench_prediction  # noqa: E402


DEFAULT_SEED = 20261204
DEFAULT_BOOT_REPS = 2000
BUDGETS = (400, 3000, 13000, 25000)
BUDGET_LABELS = {400: "400", 3000: "3K", 13000: "13K", 25000: "25K"}


@dataclass(frozen=True)
class ReportProfile:
    """Configuration profile parameterizing checkpoint arm prefix and report labels."""

    profile_id: str
    arm_prefix: str
    checkpoint_label: str
    report_filename: str
    bundle_filename: str
    default_results_root: Path
    default_output_dir: Path
    scope_heading: str
    training_caveat: str

    def arm(self, suffix: str) -> str:
        return f"{self.arm_prefix}_{suffix}"

    @property
    def retention_order(self) -> tuple[tuple[str, float], ...]:
        return (
            (self.arm("Full"), 1.0),
            (self.arm("Ret75"), 0.75),
            (self.arm("Ret50"), 0.5),
            (self.arm("Ret25"), 0.25),
            (self.arm("Ret10"), 0.1),
            (self.arm("Cut"), 0.0),
        )


REPORT_PROFILES: dict[str, ReportProfile] = {
    "e2": ReportProfile(
        profile_id="e2",
        arm_prefix="E2",
        checkpoint_label="Sparrow-E2",
        report_filename="bao_cao_sparrow_e2_3b_20261204.md",
        bundle_filename="sparrow_e2_3b_bundle.json",
        default_results_root=Path("results/sparrow_e2_3b_eval_20261204"),
        default_output_dir=Path("markdown/Baocao_Sparrow_E2_3B_20261204"),
        scope_heading="Qwen2.5-VL-3B, Phase 2 `step6372` (`sparrow-version2` / `fixed_mean`)",
        training_caveat=(
            "sparrow-version2 Phase 2 (step6372) ran with SKIP_PREFLIGHT=1 and "
            "SPECFORGE_LLAVA_PROMPT_PROFILE=legacy on llava_dflash_68k_clean_3b.jsonl "
            "(short legacy captions) because preflight_llava_caption.py hardcodes "
            "Qwen2.5-VL-7B-Instruct and >=1000 words."
        ),
    ),
    "smatched": ReportProfile(
        profile_id="smatched",
        arm_prefix="Smatched",
        checkpoint_label="Sparrow-Smatched",
        report_filename="bao_cao_sparrow_smatched_3b_20261204.md",
        bundle_filename="sparrow_smatched_3b_bundle.json",
        default_results_root=Path("results/sparrow_smatched_3b_eval_20261204"),
        default_output_dir=Path("markdown/Baocao_Sparrow_Smatched_3B_20261204"),
        scope_heading="Qwen2.5-VL-3B, Phase 2 `step6372` (`sparrow-smatched` / `balanced` + IVSB L17 + Recursive-1)",
        training_caveat=(
            "outputs-sparrow-dflash-3b Phase 2 (qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3, step6372) "
            "trains DFlash depth-3 on uniform layers [1, 9, 17, 25, 33] with dflash_sparrow=True, "
            "dflash_sparrow_ivsb=True (layer 17), and dflash_sparrow_recursive_steps=1 (weight=1.0). "
            "Archive did not bundle draft_config_phase2-sparrow-depth3.json; inference loads strict=True "
            "with configs/dflash_configs/balanced.json and identical target layers [1, 9, 17, 25, 33]."
        ),
    ),
}


def resolve_report_profile(profile_id: str = "e2") -> ReportProfile:
    try:
        return REPORT_PROFILES[profile_id]
    except KeyError as exc:
        raise ValueError(f"Unknown report profile {profile_id!r}; expected one of {sorted(REPORT_PROFILES)}") from exc


RETENTION_ORDER = REPORT_PROFILES["e2"].retention_order
HISTORICAL_REFERENCES = {
    "training_caveat": REPORT_PROFILES["e2"].training_caveat,
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def _metric_values(rows: list[dict[str, Any]], arm: str, field: str) -> list[float]:
    vals = []
    for row in rows:
        arm_row = row["arms"].get(arm)
        if arm_row is not None and arm_row.get(field) is not None:
            vals.append(float(arm_row[field]))
    return vals


def _compute_paired_eval_summary(
    run_dir: Path,
    dataset_label: str,
    *,
    n_boot: int,
    seed: int,
    profile: ReportProfile | None = None,
) -> dict[str, Any]:
    profile = profile or REPORT_PROFILES["e2"]
    p = profile.arm_prefix
    samples_path = run_dir / "samples.jsonl"
    if not samples_path.is_file():
        raise FileNotFoundError(f"Missing paired eval output: {samples_path}")
    rows = _read_jsonl(samples_path)
    if not rows:
        raise ValueError(f"Empty paired eval file: {samples_path}")

    arm_names = list(rows[0]["arms"].keys())
    ar_times = np.array([float(r["target_generate_time_s"]) for r in rows], dtype=np.float64)
    target_hashes = {str(r["id"]): r.get("target_output_sha256") for r in rows}

    arms_summary: dict[str, Any] = {}
    for arm_idx, arm in enumerate(arm_names):
        arm_seed = seed + arm_idx * 17
        tau_eff = [float(r["arms"][arm]["tau_effective"]) for r in rows if r["arms"][arm].get("tau_effective") is not None]
        tau_prop = [float(r["arms"][arm]["tau_proposal"]) for r in rows if r["arms"][arm].get("tau_proposal") is not None]
        spec_t = np.array([float(r["arms"][arm]["speculative_generate_time_s"]) for r in rows], dtype=np.float64)
        prefill_t = np.array([float(r["arms"][arm].get("target_prefill_time_s", 0.0)) for r in rows], dtype=np.float64)
        draft_t = np.array([float(r["arms"][arm].get("draft_forward_time_s", 0.0)) for r in rows], dtype=np.float64)
        verify_t = np.array([float(r["arms"][arm].get("target_verifier_time_s", 0.0)) for r in rows], dtype=np.float64)
        sel_t = np.array([float(r["arms"][arm].get("visual_selection_time_s", 0.0)) for r in rows], dtype=np.float64)
        draft_kv = np.array([float(r["arms"][arm].get("draft_kv_bytes_peak", 0.0)) for r in rows], dtype=np.float64)
        target_kv = np.array([float(r["arms"][arm].get("target_kv_bytes_peak", 0.0)) for r in rows], dtype=np.float64)
        parity = [1.0 if r["arms"][arm].get("parity") else 0.0 for r in rows]
        div_positions = [
            int(r["arms"][arm]["first_divergence_pos"])
            for r in rows
            if r["arms"][arm].get("first_divergence_pos") is not None
        ]
        esr = np.array(
            [
                float(r["arms"][arm]["esr"])
                if r["arms"][arm].get("esr") is not None
                else float(r["target_generate_time_s"]) / max(float(r["arms"][arm]["speculative_generate_time_s"]), 1e-9)
                for r in rows
            ],
            dtype=np.float64,
        )
        dsr_vals = [
            float(r["arms"][arm]["dsr"])
            if r["arms"][arm].get("dsr") is not None
            else float(max(r["target_generate_time_s"] - r["arms"][arm].get("target_prefill_time_s", 0.0), 1e-4))
            / float(max(r["arms"][arm]["speculative_generate_time_s"] - r["arms"][arm].get("target_prefill_time_s", 0.0), 1e-4))
            for r in rows
        ]

        tot_rounds = sum(int(r["arms"][arm].get("rounds", 0)) for r in rows)
        tot_acc = sum(int(r["arms"][arm].get("accepted_draft_tokens", 0)) for r in rows)
        tot_eff = sum(
            int(eff)
            for r in rows
            for eff, valid in zip(
                r["arms"][arm].get("effective_tokens_per_round", []),
                r["arms"][arm].get("valid_acceptance_rounds", []),
            )
            if valid
        )
        if tot_eff == 0 and tot_rounds > 0:
            tot_eff = sum(sum(r["arms"][arm].get("effective_tokens_per_round", [])) for r in rows)

        arms_summary[arm] = {
            "n_samples": len(rows),
            "tau_effective": bootstrap_ci(tau_eff, n_boot=n_boot, seed=arm_seed + 1),
            "tau_proposal": bootstrap_ci(tau_prop, n_boot=n_boot, seed=arm_seed + 2),
            "tau_effective_micro": (tot_eff / tot_rounds) if tot_rounds else None,
            "tau_proposal_micro": (tot_acc / tot_rounds) if tot_rounds else None,
            "greedy_parity_rate": float(np.mean(parity)) if parity else 0.0,
            "first_divergence_pos_mean": float(np.mean(div_positions)) if div_positions else None,
            "e2e_speedup": bootstrap_ci(esr, n_boot=n_boot, seed=arm_seed + 3),
            "decode_speedup": bootstrap_ci(dsr_vals, n_boot=n_boot, seed=arm_seed + 4),
            "spec_time_s": bootstrap_ci(spec_t, n_boot=n_boot, seed=arm_seed + 5),
            "target_ar_time_s": bootstrap_ci(ar_times, n_boot=n_boot, seed=arm_seed + 6),
            "target_prefill_time_s": bootstrap_ci(prefill_t, n_boot=n_boot, seed=arm_seed + 7),
            "visual_selection_time_s": bootstrap_ci(sel_t, n_boot=n_boot, seed=arm_seed + 8),
            "draft_forward_time_s": bootstrap_ci(draft_t, n_boot=n_boot, seed=arm_seed + 9),
            "target_verifier_time_s": bootstrap_ci(verify_t, n_boot=n_boot, seed=arm_seed + 10),
            "draft_kv_bytes_peak": bootstrap_ci(draft_kv, n_boot=n_boot, seed=arm_seed + 11),
            "target_kv_bytes_peak": bootstrap_ci(target_kv, n_boot=n_boot, seed=arm_seed + 12),
        }

    contrast_specs = [
        (f"{p}_Cut_minus_{p}_Full", f"{p}_Cut", f"{p}_Full"),
        (f"{p}_Ret75_minus_{p}_Full", f"{p}_Ret75", f"{p}_Full"),
        (f"{p}_Ret50_minus_{p}_Full", f"{p}_Ret50", f"{p}_Full"),
        (f"{p}_Ret25_minus_{p}_Full", f"{p}_Ret25", f"{p}_Full"),
        (f"{p}_Ret10_minus_{p}_Full", f"{p}_Ret10", f"{p}_Full"),
        (f"{p}_Ret10_minus_{p}_Cut", f"{p}_Ret10", f"{p}_Cut"),
        (f"{p}_Ret10_minus_{p}_Ret10_prefix", f"{p}_Ret10", f"{p}_Ret10_prefix"),
        (f"{p}_Full_minus_Bal_Full", f"{p}_Full", "Bal_Full"),
        (f"{p}_Ret10_minus_Bal_Full", f"{p}_Ret10", "Bal_Full"),
        (f"{p}_Cut_minus_Bal_Cut", f"{p}_Cut", "Bal_Cut"),
        (f"{p}_Ret10_minus_SDist_Ret10", f"{p}_Ret10", "SDist_Ret10"),
        ("Bal_Cut_minus_Bal_Full", "Bal_Cut", "Bal_Full"),
    ]
    contrasts: dict[str, Any] = {}
    for c_idx, (cname, a_arm, b_arm) in enumerate(contrast_specs):
        if a_arm not in arm_names or b_arm not in arm_names:
            continue
        paired = [
            r
            for r in rows
            if r["arms"][a_arm].get("tau_effective") is not None
            and r["arms"][b_arm].get("tau_effective") is not None
        ]
        if not paired:
            continue
        c_seed = seed + 1000 + c_idx * 13
        tau_a = [float(r["arms"][a_arm]["tau_effective"]) for r in paired]
        tau_b = [float(r["arms"][b_arm]["tau_effective"]) for r in paired]
        prop_a = [float(r["arms"][a_arm].get("tau_proposal", 0.0)) for r in paired]
        prop_b = [float(r["arms"][b_arm].get("tau_proposal", 0.0)) for r in paired]
        esr_a = [
            float(r["arms"][a_arm].get("esr") or (r["target_generate_time_s"] / max(r["arms"][a_arm]["speculative_generate_time_s"], 1e-9)))
            for r in paired
        ]
        esr_b = [
            float(r["arms"][b_arm].get("esr") or (r["target_generate_time_s"] / max(r["arms"][b_arm]["speculative_generate_time_s"], 1e-9)))
            for r in paired
        ]
        dsr_a = [
            float(
                r["arms"][a_arm].get("dsr")
                or (
                    max(r["target_generate_time_s"] - r["arms"][a_arm].get("target_prefill_time_s", 0.0), 1e-4)
                    / max(r["arms"][a_arm]["speculative_generate_time_s"] - r["arms"][a_arm].get("target_prefill_time_s", 0.0), 1e-4)
                )
            )
            for r in paired
        ]
        dsr_b = [
            float(
                r["arms"][b_arm].get("dsr")
                or (
                    max(r["target_generate_time_s"] - r["arms"][b_arm].get("target_prefill_time_s", 0.0), 1e-4)
                    / max(r["arms"][b_arm]["speculative_generate_time_s"] - r["arms"][b_arm].get("target_prefill_time_s", 0.0), 1e-4)
                )
            )
            for r in paired
        ]
        contrasts[cname] = {
            "delta_tau_effective": paired_contrast_ci(tau_a, tau_b, n_boot=n_boot, seed=c_seed),
            "delta_tau_proposal": paired_contrast_ci(prop_a, prop_b, n_boot=n_boot, seed=c_seed + 1),
            "delta_e2e_speedup": paired_contrast_ci(esr_a, esr_b, n_boot=n_boot, seed=c_seed + 2),
            "delta_decode_speedup": paired_contrast_ci(dsr_a, dsr_b, n_boot=n_boot, seed=c_seed + 3),
        }

    # Difference-in-Differences: (<P>_Cut - <P>_Full) - (Bal_Cut - Bal_Full)
    if all(arm in arm_names for arm in (f"{p}_Cut", f"{p}_Full", "Bal_Cut", "Bal_Full")):
        did_vals = [
            (float(r["arms"][f"{p}_Cut"]["tau_effective"]) - float(r["arms"][f"{p}_Full"]["tau_effective"]))
            - (float(r["arms"]["Bal_Cut"]["tau_effective"]) - float(r["arms"]["Bal_Full"]["tau_effective"]))
            for r in rows
            if all(r["arms"][a].get("tau_effective") is not None for a in (f"{p}_Cut", f"{p}_Full", "Bal_Cut", "Bal_Full"))
        ]
        if did_vals:
            contrasts[f"DiD_Cut_drop_{p}_minus_Bal"] = {
                "delta_tau_effective": bootstrap_ci(did_vals, n_boot=n_boot, seed=seed + 2999),
            }

    # Task quality metrics (strictly separate from Exact Parity)
    quality: dict[str, Any] = {}
    ds_type = str(rows[0].get("meta", {}).get("dataset") or dataset_label).lower()
    if "videochair" in ds_type:
        for idx_s, src_name in enumerate(["AR"] + arm_names):
            rouges, recalls, novel = [], [], []
            for r in rows:
                pred = r.get("target_prediction_text", "") if src_name == "AR" else r["arms"][src_name].get("spec_prediction_text", "")
                sc = score_videochair_sample(r.get("meta", {}), pred)
                rouges.append(sc["rouge_l_max"])
                recalls.append(sc["gt_object_recall"])
                novel.append(sc["novel_content_word_ratio"])
            quality[src_name] = {
                "rouge_l_max": bootstrap_ci(rouges, n_boot=n_boot, seed=seed + 3000 + idx_s * 10),
                "gt_object_recall": bootstrap_ci(recalls, n_boot=n_boot, seed=seed + 3001 + idx_s * 10),
                "novel_content_word_ratio": bootstrap_ci(novel, n_boot=n_boot, seed=seed + 3002 + idx_s * 10),
            }
    elif "vidhalluc" in ds_type:
        for idx_s, src_name in enumerate(["AR"] + arm_names):
            overall = []
            by_dim: dict[str, list[float]] = defaultdict(list)
            for r in rows:
                meta = r.get("meta", {})
                pred = r.get("target_prediction_text", "") if src_name == "AR" else r["arms"][src_name].get("spec_prediction_text", "")
                ok = 1.0 if score_vidhalluc_prediction(meta, pred) else 0.0
                overall.append(ok)
                by_dim[str(meta.get("hallucination_dimension", "unknown"))].append(ok)
            quality[src_name] = {
                "accuracy": bootstrap_ci(overall, n_boot=n_boot, seed=seed + 4000 + idx_s * 10),
                "by_dimension": {k: float(np.mean(v)) for k, v in sorted(by_dim.items())},
            }
    elif "mvbench" in ds_type:
        for idx_s, src_name in enumerate(["AR"] + arm_names):
            overall = []
            by_task: dict[str, list[float]] = defaultdict(list)
            for r in rows:
                meta = r.get("meta", {})
                pred = r.get("target_prediction_text", "") if src_name == "AR" else r["arms"][src_name].get("spec_prediction_text", "")
                rec = {"candidates": meta.get("candidates", []), "answer": meta.get("answer", "")}
                ok = 1.0 if score_mvbench_prediction(rec, pred)["correct"] else 0.0
                overall.append(ok)
                by_task[str(meta.get("task", "unknown"))].append(ok)
            quality[src_name] = {
                "accuracy": bootstrap_ci(overall, n_boot=n_boot, seed=seed + 5000 + idx_s * 10),
                "by_task": {k: float(np.mean(v)) for k, v in sorted(by_task.items())},
            }
    else:
        for idx_s, src_name in enumerate(["AR"] + arm_names):
            rouges = []
            for r in rows:
                ref = str(r.get("meta", {}).get("reference_answer") or "")
                pred = r.get("target_prediction_text", "") if src_name == "AR" else r["arms"][src_name].get("spec_prediction_text", "")
                if ref:
                    rouges.append(rouge_l_f1(pred, ref))
            if rouges:
                quality[src_name] = {"rouge_l": bootstrap_ci(rouges, n_boot=n_boot, seed=seed + 6000 + idx_s * 10)}

    summary_meta: dict[str, Any] = {}
    if (run_dir / "summary.json").is_file():
        summary_meta = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    run_cfg: dict[str, Any] = {}
    if (run_dir / "run_config.json").is_file():
        run_cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))

    return {
        "label": dataset_label,
        "n_samples": len(rows),
        "sample_ids": [str(r["id"]) for r in rows],
        "target_output_hashes": target_hashes,
        "gpu_name": summary_meta.get("gpu_name") or run_cfg.get("gpu_name"),
        "attention_implementation": run_cfg.get("attention_implementation"),
        "peak_allocated_memory_gb": summary_meta.get("peak_allocated_memory_gb"),
        "arms": arms_summary,
        "contrasts": contrasts,
        "quality": quality,
    }


def _analyze_visualcut_attention_dir(
    attn_dir: Path,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    analysis_dir = attn_dir / "analysis"
    audit_path = analysis_dir / "audit_and_summary.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"Missing visualcut attention audit: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    cond_rows = _read_csv(analysis_dir / "condition_statistics.csv")
    contrast_rows = _read_csv(analysis_dir / "paired_contrasts.csv")
    case_rows = _read_csv(analysis_dir / "case_attention_summary.csv")

    by_budget_cond: dict[str, dict[str, Any]] = {}
    for row in cond_rows:
        budget = str(row["target_visual_tokens"])
        cond = str(row["visual_condition"])
        by_budget_cond.setdefault(budget, {})[cond] = {
            k: (float(v) if v not in ("", None) else None)
            for k, v in row.items()
            if k not in {"checkpoint_name", "target_visual_tokens", "visual_condition"}
        }

    # Zero vs Cut paired contrasts (value vs position ablation) directly from case_attention_summary.csv
    zero_vs_cut: dict[str, Any] = {}
    cases_by_budget: dict[str, dict[str, dict[str, dict[str, float]]]] = defaultdict(lambda: defaultdict(dict))
    for row in case_rows:
        budget = str(row["target_visual_tokens"])
        cond = str(row["visual_condition"])
        sample_id = str(row["sample_id"])
        cases_by_budget[budget][cond][sample_id] = {
            metric: float(row[metric])
            for metric in (
                "tau_effective",
                "tau_proposal",
                "attention_entropy",
                "attention_normalized_entropy",
                "visual_mass",
                "question_text_mass",
                "answer_hint_mass",
                "generated_target_hidden_mass",
                "cached_draft_mass",
            )
            if row.get(metric) not in ("", None)
        }
    for b_idx, (budget, cond_map) in enumerate(sorted(cases_by_budget.items(), key=lambda item: int(item[0]))):
        zero_samples = cond_map.get("zero", {})
        cut_samples = cond_map.get("cut", {})
        full_samples = cond_map.get("full", {})
        common_zc = sorted(set(zero_samples) & set(cut_samples))
        common_zf = sorted(set(zero_samples) & set(full_samples))
        common_cf = sorted(set(cut_samples) & set(full_samples))
        entry: dict[str, Any] = {}
        for m_idx, metric in enumerate(("tau_effective", "tau_proposal", "visual_mass", "attention_normalized_entropy")):
            if common_zc and all(metric in zero_samples[s] and metric in cut_samples[s] for s in common_zc):
                entry[f"zero_minus_cut.{metric}"] = paired_contrast_ci(
                    [zero_samples[s][metric] for s in common_zc],
                    [cut_samples[s][metric] for s in common_zc],
                    n_boot=n_boot,
                    seed=seed + 7000 + b_idx * 50 + m_idx,
                )
            if common_zf and all(metric in zero_samples[s] and metric in full_samples[s] for s in common_zf):
                entry[f"zero_minus_full.{metric}"] = paired_contrast_ci(
                    [zero_samples[s][metric] for s in common_zf],
                    [full_samples[s][metric] for s in common_zf],
                    n_boot=n_boot,
                    seed=seed + 7100 + b_idx * 50 + m_idx,
                )
            if common_cf and all(metric in cut_samples[s] and metric in full_samples[s] for s in common_cf):
                entry[f"cut_minus_full.{metric}"] = paired_contrast_ci(
                    [cut_samples[s][metric] for s in common_cf],
                    [full_samples[s][metric] for s in common_cf],
                    n_boot=n_boot,
                    seed=seed + 7200 + b_idx * 50 + m_idx,
                )
        zero_vs_cut[budget] = entry

    # Layer-wise region attention breakdown streamed from attention_forward_summaries.jsonl
    layer_stats: dict[str, Any] = {}
    fwd_path = analysis_dir / "attention_forward_summaries.jsonl"
    gzip_path = fwd_path.with_suffix(".jsonl.gz")
    if not fwd_path.is_file() and gzip_path.is_file():
        fwd_path = gzip_path
    if fwd_path.is_file():
        accum: dict[tuple[str, str, int], list[list[float]]] = defaultdict(list)
        # Region order matches analyze_dflash_visualcut_attention.REGIONS
        region_names = (
            "visual",
            "question_text",
            "answer_hint",
            "other_text",
            "other_prompt_context",
            "generated_target_hidden",
            "cached_draft",
            "current_draft_query",
        )
        opener = gzip.open if fwd_path.suffix == ".gz" else open
        with opener(fwd_path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                budget = str(rec["target_visual_tokens"])
                cond = str(rec["visual_condition"])
                layer_idx = int(rec["layer_index"])
                mass_by_head = rec.get("region_mass_by_head") or []
                if mass_by_head:
                    mean_across_heads = np.mean(np.asarray(mass_by_head, dtype=np.float64), axis=0).tolist()
                    accum[(budget, cond, layer_idx)].append(mean_across_heads)
        for (budget, cond, layer_idx), vecs in sorted(accum.items()):
            arr = np.asarray(vecs, dtype=np.float64).mean(axis=0)
            layer_stats.setdefault(budget, {}).setdefault(cond, {})[str(layer_idx)] = {
                name: float(arr[idx]) for idx, name in enumerate(region_names) if idx < arr.size
            }

    return {
        "audit": audit,
        "by_budget_condition": by_budget_cond,
        "paired_contrasts_csv": contrast_rows,
        "zero_vs_cut_contrasts": zero_vs_cut,
        "layer_attention_mass": layer_stats,
    }


def _analyze_replay_dir(
    replay_dir: Path,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    summary_path = replay_dir / "analysis" / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing replay summary: {summary_path}")
    replay_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    by_budget_metrics: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in replay_summary.get("summary_rows", []):
        budget = str(row["target_visual_tokens"])
        metric = str(row["metric"])
        by_budget_metrics[budget][metric] = row

    # Compute slot-level metrics (hit@1, JSD, survival, hazard) directly from pairs/*.jsonl.gz
    pairs_dir = replay_dir / "pairs"
    slot_data: dict[str, dict[str, Any]] = {}
    by_budget_files: dict[int, list[Path]] = defaultdict(list)
    for pf in sorted(pairs_dir.glob("*.jsonl.gz")):
        with gzip.open(pf, "rt", encoding="utf-8") as handle:
            first_line = handle.readline()
            if not first_line.strip():
                continue
            meta = json.loads(first_line)
            by_budget_files[int(meta["target_visual_tokens"])].append(pf)

    for b_idx, (budget, files) in enumerate(sorted(by_budget_files.items())):
        max_slot = 15
        cap_counts = [0] * max_slot
        full_surv = [0] * max_slot
        cut_surv = [0] * max_slot
        slot_hit_full: dict[int, list[float]] = defaultdict(list)
        slot_hit_cut: dict[int, list[float]] = defaultdict(list)
        slot_jsd: dict[int, list[float]] = defaultdict(list)
        video_slot1_full: list[float] = []
        video_slot1_cut: list[float] = []

        for pf in files:
            blocks: dict[int, list[dict[str, Any]]] = defaultdict(list)
            with gzip.open(pf, "rt", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("record_type") != "position":
                        continue
                    blk_idx = int(rec["block_index"])
                    blocks[blk_idx].append(rec)
                    slot = int(rec["draft_slot_in_block"])
                    if slot <= max_slot:
                        slot_hit_full[slot].append(float(rec["full_metrics"]["target_hit_top_1"]))
                        slot_hit_cut[slot].append(float(rec["cut_metrics"]["target_hit_top_1"]))
                        slot_jsd[slot].append(float(rec["pair_metrics"]["jsd_bits_full_vocab"]))

            v_s1_f, v_s1_c = [], []
            for blk_positions in blocks.values():
                ordered = sorted(blk_positions, key=lambda r: int(r["draft_slot_in_block"]))
                prop_len = min(len(ordered), max_slot)
                f_pref = 0
                for pos_rec in ordered:
                    if float(pos_rec["full_metrics"]["target_hit_top_1"]) >= 0.5:
                        f_pref += 1
                    else:
                        break
                c_pref = 0
                for pos_rec in ordered:
                    if float(pos_rec["cut_metrics"]["target_hit_top_1"]) >= 0.5:
                        c_pref += 1
                    else:
                        break
                for slot in range(1, prop_len + 1):
                    cap_counts[slot - 1] += 1
                    if f_pref >= slot:
                        full_surv[slot - 1] += 1
                    if c_pref >= slot:
                        cut_surv[slot - 1] += 1
                if ordered:
                    v_s1_f.append(float(ordered[0]["full_metrics"]["target_hit_top_1"]))
                    v_s1_c.append(float(ordered[0]["cut_metrics"]["target_hit_top_1"]))
            if v_s1_f:
                video_slot1_full.append(float(np.mean(v_s1_f)))
                video_slot1_cut.append(float(np.mean(v_s1_c)))

        hazard_full: dict[str, float | None] = {}
        hazard_cut: dict[str, float | None] = {}
        for s in range(1, max_slot + 1):
            at_risk_f = cap_counts[s - 1] if s == 1 else full_surv[s - 2]
            at_risk_c = cap_counts[s - 1] if s == 1 else cut_surv[s - 2]
            hazard_full[str(s)] = (1.0 - full_surv[s - 1] / at_risk_f) if at_risk_f else None
            hazard_cut[str(s)] = (1.0 - cut_surv[s - 1] / at_risk_c) if at_risk_c else None

        slot_data[str(budget)] = {
            "n_videos": len(files),
            "survival_full": {
                str(s): (full_surv[s - 1] / cap_counts[s - 1] if cap_counts[s - 1] else None)
                for s in range(1, max_slot + 1)
            },
            "survival_cut": {
                str(s): (cut_surv[s - 1] / cap_counts[s - 1] if cap_counts[s - 1] else None)
                for s in range(1, max_slot + 1)
            },
            "hazard_full": hazard_full,
            "hazard_cut": hazard_cut,
            "slot_hit1_full": {
                str(s): (float(np.mean(slot_hit_full[s])) if slot_hit_full[s] else None)
                for s in range(1, max_slot + 1)
            },
            "slot_hit1_cut": {
                str(s): (float(np.mean(slot_hit_cut[s])) if slot_hit_cut[s] else None)
                for s in range(1, max_slot + 1)
            },
            "slot_jsd_bits": {
                str(s): (float(np.mean(slot_jsd[s])) if slot_jsd[s] else None)
                for s in range(1, max_slot + 1)
            },
            "slot1_hit1_cut_minus_full": paired_contrast_ci(
                video_slot1_cut,
                video_slot1_full,
                n_boot=n_boot,
                seed=seed + 8000 + b_idx,
            )
            if video_slot1_full
            else None,
        }

    return {
        "run_id": replay_summary.get("run_id"),
        "pair_count": replay_summary.get("pair_count"),
        "expected_pair_count": replay_summary.get("expected_pair_count"),
        "bootstrap": replay_summary.get("bootstrap"),
        "by_budget_metrics": dict(by_budget_metrics),
        "slot_analysis": slot_data,
    }


def _evaluate_sparrow_scorecard(
    bundle: dict[str, Any],
    *,
    profile: ReportProfile | None = None,
) -> dict[str, Any]:
    """Compute the 5-criterion Sparrow behaviour scorecard from observed metrics."""

    profile = profile or REPORT_PROFILES["e2"]
    p = profile.arm_prefix
    cut_arm = profile.arm("Cut")
    full_arm = profile.arm("Full")
    ret10_arm = profile.arm("Ret10")
    prefix_arm = profile.arm("Ret10_prefix")
    cut_minus_full_key = f"{p}_Cut_minus_{p}_Full"
    ret10_minus_full_key = f"{p}_Ret10_minus_{p}_Full"
    ret10_minus_cut_key = f"{p}_Ret10_minus_{p}_Cut"
    ret10_minus_prefix_key = f"{p}_Ret10_minus_{p}_Ret10_prefix"

    vdc_sdpa = bundle.get("group1_vdc50_sdpa", {})
    vdc_fa = bundle.get("group1_vdc50_fa", {})
    attn = bundle.get("group1b_visualcut_attention")
    replay = bundle.get("group2_replay")
    heldout = bundle.get("group3_heldout", {})

    # Criterion 1: Zero-Visual Robustness / Modality Decoupling
    c1_details: dict[str, Any] = {}
    c1_pass_long = True
    has_long = all(str(b) in vdc_sdpa for b in (13000, 25000))
    for b_str, b_res in vdc_sdpa.items():
        con = b_res.get("contrasts", {})
        c1_details[b_str] = {
            cut_minus_full_key: (con.get(cut_minus_full_key) or {}).get("delta_tau_effective"),
            ret10_minus_full_key: (con.get(ret10_minus_full_key) or {}).get("delta_tau_effective"),
        }
        if b_str in {"13000", "25000"}:
            delta = (con.get(cut_minus_full_key) or {}).get("delta_tau_effective") or {}
            mean_val = delta.get("mean")
            if mean_val is None or mean_val < -0.05:
                c1_pass_long = False
    c1_verdict = (
        "PASS"
        if has_long and c1_pass_long
        else ("FAIL" if has_long else "INCOMPLETE")
    )

    # Criterion 2: Visual Information Usage (vs Visual Collapse / Blind Ignorance)
    c2_details: dict[str, Any] = {}
    c2_signals = 0
    if attn:
        zvc = attn.get("zero_vs_cut_contrasts", {})
        for b_str, entry in zvc.items():
            c2_details.setdefault(b_str, {})["zero_minus_cut_tau"] = entry.get("zero_minus_cut.tau_effective")
            c2_details[b_str]["zero_minus_full_tau"] = entry.get("zero_minus_full.tau_effective")
            c2_details[b_str]["cut_minus_full_tau"] = entry.get("cut_minus_full.tau_effective")
            ci = entry.get("zero_minus_full.tau_effective") or {}
            if ci.get("ci_high") is not None and ci["ci_high"] < 0:
                c2_signals += 1
    if replay:
        for b_str, metrics in replay.get("by_budget_metrics", {}).items():
            jsd = metrics.get("jsd_bits_full_vocab")
            hit1 = metrics.get("target_hit_top_1")
            c2_details.setdefault(b_str, {})["replay_jsd_bits"] = jsd
            c2_details[b_str]["replay_target_hit1_delta"] = (
                {
                    "full_mean": hit1["full_mean"],
                    "cut_mean": hit1["cut_mean"],
                    "delta": hit1["delta_cut_minus_full_mean"],
                    "ci95": [hit1["ci95_low"], hit1["ci95_high"]],
                }
                if hit1
                else None
            )
            if jsd and (jsd.get("mean") or 0.0) > 0.01:
                c2_signals += 1
    for b_str in ("400", "3000", "13000", "25000"):
        b_res = vdc_sdpa.get(b_str)
        if not b_res:
            continue
        r10_vs_cut = (b_res.get("contrasts", {}).get(ret10_minus_cut_key) or {}).get("delta_tau_effective")
        c2_details.setdefault(b_str, {})[f"{ret10_minus_cut_key}_tau"] = r10_vs_cut
        if r10_vs_cut and (r10_vs_cut.get("ci_low") or -1.0) > 0:
            c2_signals += 1
    c2_verdict = (
        "PASS"
        if c2_signals >= 2
        else ("MIXED_OR_BLIND" if vdc_sdpa else "INCOMPLETE")
    )

    # Criterion 3: Long-Context Prefix Robustness & Reduced Dilution (400 -> 25K)
    c3_details: dict[str, Any] = {}
    if "400" in vdc_sdpa and "25000" in vdc_sdpa:
        p_full_400 = vdc_sdpa["400"]["arms"][full_arm]["tau_effective"]["mean"]
        p_full_25k = vdc_sdpa["25000"]["arms"][full_arm]["tau_effective"]["mean"]
        p_ret10_400 = (vdc_sdpa["400"]["arms"].get(ret10_arm) or {}).get("tau_effective", {}).get("mean")
        p_ret10_25k = (vdc_sdpa["25000"]["arms"].get(ret10_arm) or {}).get("tau_effective", {}).get("mean")
        p_cut_400 = (vdc_sdpa["400"]["arms"].get(cut_arm) or {}).get("tau_effective", {}).get("mean")
        p_cut_25k = (vdc_sdpa["25000"]["arms"].get(cut_arm) or {}).get("tau_effective", {}).get("mean")
        r10_vs_prefix_400 = (vdc_sdpa["400"]["contrasts"].get(ret10_minus_prefix_key) or {}).get("delta_tau_effective")
        r10_vs_prefix_3k = (vdc_sdpa.get("3000", {}).get("contrasts", {}).get(ret10_minus_prefix_key) or {}).get("delta_tau_effective")
        c3_details = {
            f"{p}_Full_25k_minus_400": (p_full_25k - p_full_400) if (p_full_400 is not None and p_full_25k is not None) else None,
            f"{p}_Ret10_25k_minus_400": (p_ret10_25k - p_ret10_400) if (p_ret10_400 is not None and p_ret10_25k is not None) else None,
            f"{p}_Cut_25k_minus_400": (p_cut_25k - p_cut_400) if (p_cut_400 is not None and p_cut_25k is not None) else None,
            f"{p}_Ret10_over_Full_ratio_by_budget": {
                b_str: (
                    vdc_sdpa[b_str]["arms"][ret10_arm]["tau_effective"]["mean"]
                    / max(vdc_sdpa[b_str]["arms"][full_arm]["tau_effective"]["mean"], 1e-9)
                )
                for b_str in ("400", "3000", "13000", "25000")
                if b_str in vdc_sdpa
                and ret10_arm in vdc_sdpa[b_str]["arms"]
                and full_arm in vdc_sdpa[b_str]["arms"]
            },
            f"{p}_Ret10_minus_Prefix_400": r10_vs_prefix_400,
            f"{p}_Ret10_minus_Prefix_3000": r10_vs_prefix_3k,
        }
        if attn:
            c3_details["visual_mass_by_budget_full"] = {
                b_str: cond_map.get("full", {}).get("visual_mass_mean")
                for b_str, cond_map in attn.get("by_budget_condition", {}).items()
            }
            c3_details["answer_hint_mass_by_budget_full"] = {
                b_str: cond_map.get("full", {}).get("answer_hint_mass_mean")
                for b_str, cond_map in attn.get("by_budget_condition", {}).items()
            }
        p_drop = c3_details[f"{p}_Full_25k_minus_400"]
        if p_drop is not None:
            c3_verdict = "PASS" if p_drop > -0.25 else "PARTIAL"
        else:
            c3_verdict = "INCOMPLETE"
    else:
        c3_verdict = "INCOMPLETE"

    # Criterion 4: Real Speedup with vdflash_fa at 13K & 25K (target checkpoint only)
    c4_details: dict[str, Any] = {}
    if "13000" in vdc_fa and "25000" in vdc_fa:
        c4_pass = True
        for b_str in ("13000", "25000"):
            arms = {k: v for k, v in vdc_fa[b_str]["arms"].items() if k.startswith(f"{p}_")}
            c4_details[b_str] = {
                arm: {
                    "esr": arms[arm]["e2e_speedup"],
                    "dsr": arms[arm]["decode_speedup"],
                    "draft_forward_ms": (
                        arms[arm]["draft_forward_time_s"]["mean"] * 1000.0
                        if arms[arm]["draft_forward_time_s"]["mean"] is not None
                        else None
                    ),
                    "draft_kv_mib": (
                        arms[arm]["draft_kv_bytes_peak"]["mean"] / (1024**2)
                        if arms[arm]["draft_kv_bytes_peak"]["mean"] is not None
                        else None
                    ),
                }
                for arm in arms
            }
            ret10_esr = (arms.get(ret10_arm) or {}).get("e2e_speedup", {}).get("mean")
            cut_esr = (arms.get(cut_arm) or {}).get("e2e_speedup", {}).get("mean")
            if max(ret10_esr or 0.0, cut_esr or 0.0) <= 1.0:
                c4_pass = False
        c4_verdict = "PASS" if c4_pass else "FAIL"
    else:
        c4_verdict = "INCOMPLETE"

    # Criterion 5: Generalization to Held-Out Video Benchmarks (target checkpoint vs Target AR)
    c5_details: dict[str, Any] = {}
    if all(ds in heldout for ds in ("videochair", "vidhalluc", "mvbench")):
        c5_pass = True
        for ds in ("videochair", "vidhalluc", "mvbench"):
            ds_res = heldout[ds]
            arms = {k: v for k, v in ds_res["arms"].items() if k.startswith(f"{p}_")}
            qual = {k: v for k, v in ds_res.get("quality", {}).items() if k == "AR" or k.startswith(f"{p}_")}
            cut_delta = (ds_res.get("contrasts", {}).get(cut_minus_full_key) or {}).get("delta_tau_effective")
            c5_details[ds] = {
                "tau_effective": {a: arms[a]["tau_effective"] for a in arms},
                "e2e_speedup": {a: arms[a]["e2e_speedup"] for a in arms},
                "parity_rate": {a: arms[a]["greedy_parity_rate"] for a in arms},
                cut_minus_full_key: cut_delta,
                "quality": qual,
            }
            if not cut_delta or cut_delta.get("mean") is None or cut_delta["mean"] < -0.05:
                c5_pass = False
        c5_verdict = "PASS" if c5_pass else "PARTIAL"
    else:
        c5_verdict = "INCOMPLETE"

    criteria = [
        {"id": "C1_zero_visual_robustness", "name": "Modality Decoupling (Cut ≈ Full)", "verdict": c1_verdict, "details": c1_details},
        {"id": "C2_visual_usage", "name": "Visual Usage (Not Blindly Ignoring)", "verdict": c2_verdict, "details": c2_details},
        {"id": "C3_prefix_robustness", "name": "Long-Context Prefix Robustness", "verdict": c3_verdict, "details": c3_details},
        {"id": "C4_real_speedup_fa", "name": "Real Speedup with vdflash_fa", "verdict": c4_verdict, "details": c4_details},
        {"id": "C5_heldout_generalization", "name": "Held-Out Generalization & Quality", "verdict": c5_verdict, "details": c5_details},
    ]
    return {"criteria": criteria}


def _audit_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    vdc_sdpa = bundle.get("group1_vdc50_sdpa", {})
    vdc_fa = bundle.get("group1_vdc50_fa", {})
    heldout = bundle.get("group3_heldout", {})
    attn = bundle.get("group1b_visualcut_attention")
    replay = bundle.get("group2_replay")

    target_hash_consistency: dict[str, Any] = {}
    for b_str in ("13000", "25000"):
        if b_str in vdc_sdpa and b_str in vdc_fa:
            h_sdpa = vdc_sdpa[b_str]["target_output_hashes"]
            h_fa = vdc_fa[b_str]["target_output_hashes"]
            shared = sorted(set(h_sdpa) & set(h_fa))
            matches = sum(1 for sid in shared if h_sdpa[sid] == h_fa[sid])
            target_hash_consistency[f"vdc_{b_str}_sdpa_vs_fa"] = {
                "shared_samples": len(shared),
                "identical_target_output_sha256": matches,
            }

    return {
        "vdc_sdpa_counts": {k: v["n_samples"] for k, v in vdc_sdpa.items()},
        "vdc_fa_counts": {k: v["n_samples"] for k, v in vdc_fa.items()},
        "heldout_counts": {k: v["n_samples"] for k, v in heldout.items()},
        "visualcut_attention_audit": (attn or {}).get("audit"),
        "replay_pair_count": (replay or {}).get("pair_count"),
        "replay_expected_pair_count": (replay or {}).get("expected_pair_count"),
        "target_hash_consistency_sdpa_vs_fa": target_hash_consistency,
    }


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(fig_dir / f"{stem}.png", dpi=300)
    fig.savefig(fig_dir / f"{stem}.pdf")
    plt.close(fig)


def generate_figures(
    bundle: dict[str, Any],
    fig_dir: Path,
    *,
    profile: ReportProfile | None = None,
) -> list[str]:
    profile = profile or REPORT_PROFILES["e2"]
    p = profile.arm_prefix
    lbl = profile.checkpoint_label
    full_arm = profile.arm("Full")
    ret10_arm = profile.arm("Ret10")
    cut_arm = profile.arm("Cut")
    prefix_arm = profile.arm("Ret10_prefix")

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    created: list[str] = []
    vdc = bundle.get("group1_vdc50_sdpa", {})
    budgets = [str(b) for b in BUDGETS if str(b) in vdc]
    b_labels = [BUDGET_LABELS[int(b)] for b in budgets]

    # Figure 1: Visual Cut & Value vs Position Ablation (target checkpoint only)
    if budgets:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        x = np.arange(len(budgets))
        arm_meta = [
            (full_arm, f"{p} Full (100%)", "#1f77b4"),
            (ret10_arm, f"{p} Ret10 (10%)", "#ff7f0e"),
            (cut_arm, f"{p} Cut (0%)", "#2ca02c"),
        ]
        width = 0.24
        y_hi_1 = 2.5
        for idx, (arm, label, color) in enumerate(arm_meta):
            means, lo, hi = [], [], []
            for b in budgets:
                ci = vdc[b]["arms"].get(arm, {}).get("tau_effective", {})
                m = ci.get("mean")
                if m is None:
                    means.append(np.nan)
                    lo.append(0.0)
                    hi.append(0.0)
                else:
                    means.append(m)
                    lo.append(m - ci["ci_low"])
                    hi.append(ci["ci_high"] - m)
                    y_hi_1 = max(y_hi_1, float(ci["ci_high"]))
            axes[0].bar(
                x + (idx - 1.0) * width,
                means,
                width,
                yerr=[lo, hi],
                capsize=3.0,
                label=label,
                color=color,
                alpha=0.9,
            )
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(b_labels)
        axes[0].set_xlabel("Visual Token Budget (VDC50)")
        axes[0].set_ylabel(r"$\tau_{\mathrm{effective}} = 1 + L_{\mathrm{draft}}$")
        axes[0].set_ylim(0.0, max(2.95, y_hi_1 * 1.18))
        axes[0].set_title(f"{lbl}: Full vs Ret10 vs Cut Across Budgets (95% CI)")
        axes[0].legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
        axes[0].grid(axis="y", alpha=0.25)

        attn = bundle.get("group1b_visualcut_attention") or {}
        zvc = attn.get("zero_vs_cut_contrasts", {})
        zvc_budgets = [b for b in budgets if b in zvc]
        if zvc_budgets:
            xz = np.arange(len(zvc_budgets))
            for idx, (key, label, color, marker) in enumerate(
                [
                    ("cut_minus_full.tau_effective", "Cut (0% pos) - Full", "#2ca02c", "o"),
                    ("zero_minus_full.tau_effective", "Zero (val=0) - Full", "#d62728", "s"),
                    ("zero_minus_cut.tau_effective", "Zero - Cut (Position Penalty)", "#9467bd", "^"),
                ]
            ):
                means, lo, hi = [], [], []
                for b in zvc_budgets:
                    ci = zvc[b].get(key) or {}
                    m = ci.get("mean")
                    if m is None:
                        means.append(np.nan)
                        lo.append(0.0)
                        hi.append(0.0)
                    else:
                        means.append(m)
                        lo.append(m - ci["ci_low"])
                        hi.append(ci["ci_high"] - m)
                axes[1].errorbar(
                    xz + (idx - 1) * 0.1,
                    means,
                    yerr=[lo, hi],
                    fmt=f"{marker}-",
                    capsize=3.5,
                    label=label,
                    color=color,
                )
            axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
            axes[1].set_xticks(xz)
            axes[1].set_xticklabels([BUDGET_LABELS[int(b)] for b in zvc_budgets])
            axes[1].set_xlabel("Visual Token Budget (VDC50)")
            axes[1].set_ylabel(r"Paired $\Delta \tau_{\mathrm{effective}}$ (95% CI)")
            axes[1].set_title("Value Ablation (Zero) vs Position Removal (Cut)")
            axes[1].legend(frameon=False, fontsize=8.5)
            axes[1].grid(axis="y", alpha=0.25)
        else:
            axes[1].text(0.5, 0.5, "Group 1B Attention Not Available", ha="center", va="center")
        _save_fig(fig, fig_dir, "fig1_visual_cut_and_value_vs_position")
        created.append("fig1_visual_cut_and_value_vs_position")

    # Figure 2: Retention Sweep Curves (100% -> 0%)
    if budgets:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        pct_points = [100, 75, 50, 25, 10, 0]
        xp = np.arange(len(pct_points))
        b_colors = {"400": "#1f77b4", "3000": "#ff7f0e", "13000": "#2ca02c", "25000": "#d62728"}
        for b in budgets:
            means, lo, hi = [], [], []
            for arm_name, _ in profile.retention_order:
                ci = vdc[b]["arms"].get(arm_name, {}).get("tau_effective", {})
                m = ci.get("mean")
                if m is None:
                    means.append(np.nan)
                    lo.append(0.0)
                    hi.append(0.0)
                else:
                    means.append(m)
                    lo.append(m - ci["ci_low"])
                    hi.append(ci["ci_high"] - m)
            axes[0].errorbar(
                xp,
                means,
                yerr=[lo, hi],
                fmt="o-",
                capsize=3,
                label=f"Budget {BUDGET_LABELS[int(b)]}",
                color=b_colors.get(b, "#333333"),
            )
            if prefix_arm in vdc[b]["arms"]:
                p_ci = vdc[b]["arms"][prefix_arm]["tau_effective"]
                axes[0].scatter(
                    [4.12],
                    [p_ci["mean"]],
                    marker="D",
                    s=45,
                    color=b_colors.get(b, "#333333"),
                    label=f"Prefix 10% ({BUDGET_LABELS[int(b)]})",
                )
        axes[0].set_xticks(xp)
        axes[0].set_xticklabels([f"{pct}%" for pct in pct_points])
        axes[0].set_xlabel("Visual Token Retention (Temporal-Spatial)")
        axes[0].set_ylabel(r"$\tau_{\mathrm{effective}}$ (tokens / round)")
        axes[0].set_title(f"{lbl} Retention Sweep Across 4 Budgets")
        axes[0].legend(frameon=False, fontsize=8, ncol=2)
        axes[0].grid(alpha=0.25)

        contrast_names = [
            (f"{p}_Ret75_minus_{p}_Full", 75),
            (f"{p}_Ret50_minus_{p}_Full", 50),
            (f"{p}_Ret25_minus_{p}_Full", 25),
            (f"{p}_Ret10_minus_{p}_Full", 10),
            (f"{p}_Cut_minus_{p}_Full", 0),
        ]
        xc = np.arange(len(contrast_names))
        for b in budgets:
            means, lo, hi = [], [], []
            for cname, _ in contrast_names:
                ci = (vdc[b].get("contrasts", {}).get(cname) or {}).get("delta_tau_effective") or {}
                m = ci.get("mean")
                if m is None:
                    means.append(np.nan)
                    lo.append(0.0)
                    hi.append(0.0)
                else:
                    means.append(m)
                    lo.append(m - ci["ci_low"])
                    hi.append(ci["ci_high"] - m)
            axes[1].errorbar(
                xc,
                means,
                yerr=[lo, hi],
                fmt="s-",
                capsize=3,
                label=f"Budget {BUDGET_LABELS[int(b)]}",
                color=b_colors.get(b, "#333333"),
            )
        axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        axes[1].axhline(-0.05, color="red", linestyle=":", linewidth=1.2, label="Non-inferiority (-0.05)")
        axes[1].set_xticks(xc)
        axes[1].set_xticklabels([f"{p}%" for _, p in contrast_names])
        axes[1].set_xlabel("Visual Token Retention")
        axes[1].set_ylabel(r"Paired $\Delta \tau_{\mathrm{effective}}$ vs Full (95% CI)")
        axes[1].set_title("Retention Contrasts vs Full (100%)")
        axes[1].legend(frameon=False, fontsize=8)
        axes[1].grid(alpha=0.25)
        _save_fig(fig, fig_dir, "fig2_retention_sweep_curves")
        created.append("fig2_retention_sweep_curves")

    # Figure 3: Attention Dilution & Layer Dynamics
    attn = bundle.get("group1b_visualcut_attention") or {}
    by_bc = attn.get("by_budget_condition", {})
    layer_attn = attn.get("layer_attention_mass", {})
    if by_bc:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        a_budgets = [b for b in [str(x) for x in BUDGETS] if b in by_bc]
        xa = np.arange(len(a_budgets))
        regions_plot = [
            ("visual_mass_mean", "Visual Prompt", "#1f77b4", "o"),
            ("answer_hint_mass_mean", "Answer Hint", "#2ca02c", "s"),
            ("question_text_mass_mean", "Question Text", "#ff7f0e", "^"),
            ("generated_target_hidden_mass_mean", "Generated Target Hidden", "#9467bd", "D"),
            ("cached_draft_mass_mean", "Cached Draft", "#8c564b", "v"),
        ]
        for field, label, color, marker in regions_plot:
            vals = [by_bc[b].get("full", {}).get(field) for b in a_budgets]
            if any(v is not None and v > 1e-4 for v in vals):
                axes[0].plot(xa, vals, marker=marker, label=label, color=color, linewidth=1.8)
        axes[0].set_xticks(xa)
        axes[0].set_xticklabels([BUDGET_LABELS[int(b)] for b in a_budgets])
        axes[0].set_xlabel("Visual Token Budget (Full Condition)")
        axes[0].set_ylabel("Mean Attention Mass")
        axes[0].set_title("Draft Attention Mass Redistribution Across Budgets")
        axes[0].legend(frameon=False, fontsize=8.5)
        axes[0].grid(alpha=0.25)

        target_b = "25000" if "25000" in layer_attn else (a_budgets[-1] if a_budgets else None)
        if target_b and "full" in layer_attn.get(target_b, {}):
            layers = sorted(layer_attn[target_b]["full"].keys(), key=int)
            xl = np.arange(len(layers))
            for reg, label, color in (
                ("visual", "Visual (full)", "#1f77b4"),
                ("question_text", "Question Text (full)", "#ff7f0e"),
                ("answer_hint", "Answer Hint (full)", "#2ca02c"),
                ("generated_target_hidden", "Gen Target Hidden (full)", "#9467bd"),
                ("cached_draft", "Cached Draft (full)", "#8c564b"),
            ):
                vals = [layer_attn[target_b]["full"][lyr].get(reg, 0.0) for lyr in layers]
                if any(v > 1e-4 for v in vals):
                    axes[1].plot(xl, vals, marker="o", label=label, color=color)
            axes[1].set_xticks(xl)
            axes[1].set_xticklabels([f"Layer {l}" for l in layers])
            axes[1].set_ylabel("Mean Attention Mass")
            axes[1].set_title(f"Per-Layer Draft Attention @ {BUDGET_LABELS[int(target_b)]}")
            axes[1].legend(frameon=False, fontsize=8.5)
            axes[1].grid(alpha=0.25)
        else:
            axes[1].text(0.5, 0.5, "Per-layer attention records unavailable", ha="center", va="center")
        _save_fig(fig, fig_dir, "fig3_attention_dilution_by_layer")
        created.append("fig3_attention_dilution_by_layer")

    # Figure 4: Speedup (SDPA vs vdflash_fa) & Draft KV Cache
    if budgets:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        vdc_fa = bundle.get("group1_vdc50_fa", {})
        long_b = [b for b in ("13000", "25000") if b in vdc]
        if long_b:
            x4 = np.arange(len(long_b))
            speed_bars = [
                ("SDPA", vdc, full_arm, f"{p} Full (sdpa)", "#7f7f7f"),
                ("SDPA", vdc, ret10_arm, f"{p} Ret10 (sdpa)", "#1f77b4"),
                ("FA", vdc_fa, full_arm, f"{p} Full (vdflash_fa)", "#ff7f0e"),
                ("FA", vdc_fa, ret10_arm, f"{p} Ret10 (vdflash_fa)", "#2ca02c"),
                ("FA", vdc_fa, cut_arm, f"{p} Cut (vdflash_fa)", "#9467bd"),
            ]
            w = 0.15
            for idx, (_tag, src, arm, label, color) in enumerate(speed_bars):
                means, lo, hi = [], [], []
                for b in long_b:
                    ci = (src.get(b, {}).get("arms", {}).get(arm, {}) or {}).get("e2e_speedup", {})
                    m = ci.get("mean")
                    if m is None:
                        means.append(0.0)
                        lo.append(0.0)
                        hi.append(0.0)
                    else:
                        means.append(m)
                        lo.append(m - ci["ci_low"])
                        hi.append(ci["ci_high"] - m)
                axes[0].bar(x4 + (idx - 2.0) * w, means, w, yerr=[lo, hi], capsize=2.5, label=label, color=color)
            axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
            axes[0].set_xticks(x4)
            axes[0].set_xticklabels([BUDGET_LABELS[int(b)] for b in long_b])
            axes[0].set_ylabel("E2E Speedup vs Target AR (x)")
            axes[0].set_title("SDPA vs vdflash_fa E2E Speedup (13K & 25K)")
            axes[0].legend(frameon=False, fontsize=8, ncol=2)
            axes[0].grid(axis="y", alpha=0.25)

        xk = np.arange(len(budgets))
        w2 = 0.25
        for idx, (arm, label, color) in enumerate(
            [
                (full_arm, f"{p} Full KV (MiB)", "#1f77b4"),
                (ret10_arm, f"{p} Ret10 KV (MiB)", "#2ca02c"),
                (cut_arm, f"{p} Cut KV (MiB)", "#9467bd"),
            ]
        ):
            vals = [
                (vdc[b]["arms"].get(arm, {}).get("draft_kv_bytes_peak", {}).get("mean") or 0.0) / (1024**2)
                for b in budgets
            ]
            axes[1].bar(xk + (idx - 1) * w2, vals, w2, label=label, color=color)
        axes[1].set_xticks(xk)
        axes[1].set_xticklabels(b_labels)
        axes[1].set_xlabel("Visual Token Budget")
        axes[1].set_ylabel("Peak Draft KV Cache (MiB)")
        axes[1].set_title("Draft KV Cache Memory Across Budgets")
        axes[1].legend(frameon=False, fontsize=8.5)
        axes[1].grid(axis="y", alpha=0.25)
        _save_fig(fig, fig_dir, "fig4_speedup_latency_and_kv")
        created.append("fig4_speedup_latency_and_kv")

    # Figure 5: Group 2 Distribution Replay (JSD, Slot Survival, Slot Hit@1)
    replay = bundle.get("group2_replay") or {}
    rep_metrics = replay.get("by_budget_metrics", {})
    slot_data = replay.get("slot_analysis", {})
    if rep_metrics and slot_data:
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
        r_budgets = [b for b in [str(x) for x in BUDGETS] if b in rep_metrics]
        xr = np.arange(len(r_budgets))
        jsd_m = [rep_metrics[b]["jsd_bits_full_vocab"]["mean"] for b in r_budgets]
        jsd_lo = [m - rep_metrics[b]["jsd_bits_full_vocab"]["ci95_low"] for m, b in zip(jsd_m, r_budgets)]
        jsd_hi = [rep_metrics[b]["jsd_bits_full_vocab"]["ci95_high"] - m for m, b in zip(jsd_m, r_budgets)]
        axes[0].bar(xr, jsd_m, 0.45, yerr=[jsd_lo, jsd_hi], capsize=3, color="#1f77b4", alpha=0.9)
        axes[0].set_xticks(xr)
        axes[0].set_xticklabels([BUDGET_LABELS[int(b)] for b in r_budgets])
        axes[0].set_ylabel("Full-Vocab JSD (Cut vs Full, bits)")
        axes[0].set_title("Fixed-Trajectory KL/JSD Across Budgets")
        axes[0].grid(axis="y", alpha=0.25)

        b_last = "25000" if "25000" in slot_data else r_budgets[-1]
        slots = [s for s in range(1, 10) if slot_data[b_last]["survival_full"].get(str(s)) is not None]
        axes[1].plot(
            slots,
            [slot_data[b_last]["survival_full"][str(s)] for s in slots],
            "o-",
            label=f"Full ({BUDGET_LABELS[int(b_last)]})",
            color="#1f77b4",
        )
        axes[1].plot(
            slots,
            [slot_data[b_last]["survival_cut"][str(s)] for s in slots],
            "s--",
            label=f"Cut ({BUDGET_LABELS[int(b_last)]})",
            color="#2ca02c",
        )
        axes[1].set_xticks(slots)
        axes[1].set_xlabel("Draft Slot k")
        axes[1].set_ylabel("Prefix Survival P(L >= k)")
        axes[1].set_title(f"Slot Survival @ {BUDGET_LABELS[int(b_last)]}")
        axes[1].legend(frameon=False, fontsize=8.5)
        axes[1].grid(alpha=0.25)

        axes[2].plot(
            slots,
            [slot_data[b_last]["slot_hit1_full"][str(s)] for s in slots],
            "o-",
            label=f"Full Hit@1",
            color="#1f77b4",
        )
        axes[2].plot(
            slots,
            [slot_data[b_last]["slot_hit1_cut"][str(s)] for s in slots],
            "s--",
            label=f"Cut Hit@1",
            color="#2ca02c",
        )
        axes[2].set_xticks(slots)
        axes[2].set_xlabel("Draft Slot k")
        axes[2].set_ylabel("Target Top-1 Hit Rate")
        axes[2].set_title(f"Slot-by-Slot Top-1 Hit @ {BUDGET_LABELS[int(b_last)]}")
        axes[2].legend(frameon=False, fontsize=8.5)
        axes[2].grid(alpha=0.25)
        _save_fig(fig, fig_dir, "fig5_replay_jsd_and_slot_hazard")
        created.append("fig5_replay_jsd_and_slot_hazard")

    # Figure 6: Held-Out Benchmarks (target checkpoint only) & Scorecard Summary
    held = bundle.get("group3_heldout", {})
    scorecard = bundle.get("sparrow_scorecard", {})
    if held or scorecard:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
        ds_keys = [k for k in ("videochair", "vidhalluc", "mvbench") if k in held]
        if ds_keys:
            xh = np.arange(len(ds_keys))
            w = 0.24
            y_hi_6 = 2.5
            for idx, (arm, label, color) in enumerate(
                [
                    (full_arm, f"{p} Full (100%)", "#1f77b4"),
                    (ret10_arm, f"{p} Ret10 (10%)", "#ff7f0e"),
                    (cut_arm, f"{p} Cut (0%)", "#2ca02c"),
                ]
            ):
                means, lo, hi = [], [], []
                for d in ds_keys:
                    ci = held[d]["arms"].get(arm, {}).get("tau_effective", {})
                    m = ci.get("mean")
                    if m is None:
                        means.append(0.0)
                        lo.append(0.0)
                        hi.append(0.0)
                    else:
                        means.append(m)
                        lo.append(m - ci["ci_low"])
                        hi.append(ci["ci_high"] - m)
                        y_hi_6 = max(y_hi_6, float(ci["ci_high"]))
                axes[0].bar(xh + (idx - 1.0) * w, means, w, yerr=[lo, hi], capsize=3.0, label=label, color=color)
            axes[0].set_xticks(xh)
            axes[0].set_xticklabels([f"{d}\n(N={held[d]['n_samples']})" for d in ds_keys])
            axes[0].set_ylabel(r"$\tau_{\mathrm{effective}}$ (tokens / round)")
            axes[0].set_ylim(0.0, max(2.95, y_hi_6 * 1.18))
            axes[0].set_title(f"{lbl} Held-Out Video Benchmarks")
            axes[0].legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
            axes[0].grid(axis="y", alpha=0.25)

        crit = scorecard.get("criteria", [])
        axes[1].axis("off")
        if crit:
            y_pos = np.linspace(0.85, 0.15, len(crit))
            verdict_colors = {
                "PASS": "#2ca02c",
                "PARTIAL": "#ff7f0e",
                "MIXED_OR_BLIND": "#ff7f0e",
                "FAIL": "#d62728",
                "INCOMPLETE": "#7f7f7f",
            }
            axes[1].set_title("5-Criterion Sparrow Behaviour Scorecard", fontweight="bold")
            for y, item in zip(y_pos, crit):
                v = item["verdict"]
                col = verdict_colors.get(v, "#333333")
                axes[1].text(0.02, y, item["name"], fontsize=10, va="center", ha="left", fontweight="bold")
                axes[1].text(
                    0.96,
                    y,
                    v,
                    fontsize=10,
                    va="center",
                    ha="right",
                    fontweight="bold",
                    color="white",
                    bbox={"boxstyle": "round,pad=0.3", "facecolor": col, "edgecolor": "none"},
                )
        _save_fig(fig, fig_dir, "fig6_heldout_and_sparrow_scorecard")
        created.append("fig6_heldout_and_sparrow_scorecard")

    return created


def _fmt_ci(ci: dict[str, Any] | None, *, decimals: int = 3) -> str:
    if not ci or ci.get("mean") is None:
        return "N/A"
    m = ci["mean"]
    lo = ci.get("ci_low", ci.get("ci95_low"))
    hi = ci.get("ci_high", ci.get("ci95_high"))
    if lo is None or hi is None:
        return f"{m:.{decimals}f}"
    return f"{m:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"


def _write_summary_tables(
    bundle: dict[str, Any],
    out_dir: Path,
    *,
    profile: ReportProfile | None = None,
) -> None:
    profile = profile or REPORT_PROFILES["e2"]
    p = profile.arm_prefix
    vdc_rows: list[dict[str, Any]] = []
    for backend_name, src in (
        ("sdpa", bundle.get("group1_vdc50_sdpa", {})),
        ("vdflash_fa", bundle.get("group1_vdc50_fa", {})),
    ):
        for b_str, b_res in sorted(src.items(), key=lambda kv: int(kv[0])):
            for arm_name, arm_stats in b_res["arms"].items():
                if not arm_name.startswith(f"{p}_"):
                    continue
                vdc_rows.append(
                    {
                        "attention_backend": backend_name,
                        "visual_budget": int(b_str),
                        "arm": arm_name,
                        "n_samples": arm_stats["n_samples"],
                        "tau_proposal_mean": arm_stats["tau_proposal"]["mean"],
                        "tau_effective_mean": arm_stats["tau_effective"]["mean"],
                        "tau_effective_ci_low": arm_stats["tau_effective"]["ci_low"],
                        "tau_effective_ci_high": arm_stats["tau_effective"]["ci_high"],
                        "greedy_parity_rate": arm_stats["greedy_parity_rate"],
                        "esr_mean": arm_stats["e2e_speedup"]["mean"],
                        "dsr_mean": arm_stats["decode_speedup"]["mean"],
                        "draft_kv_mib": (
                            arm_stats["draft_kv_bytes_peak"]["mean"] / (1024**2)
                            if arm_stats["draft_kv_bytes_peak"]["mean"] is not None
                            else None
                        ),
                    }
                )
    _write_csv(out_dir / "vdc50_summary.csv", vdc_rows)

    contrast_rows: list[dict[str, Any]] = []
    target_contrast_keys = {
        f"{p}_Cut_minus_{p}_Full",
        f"{p}_Ret75_minus_{p}_Full",
        f"{p}_Ret50_minus_{p}_Full",
        f"{p}_Ret25_minus_{p}_Full",
        f"{p}_Ret10_minus_{p}_Full",
        f"{p}_Ret10_minus_{p}_Cut",
        f"{p}_Ret10_minus_{p}_Ret10_prefix",
    }
    for scope, src in (
        ("vdc50_sdpa", bundle.get("group1_vdc50_sdpa", {})),
        ("vdc50_fa", bundle.get("group1_vdc50_fa", {})),
        ("heldout", bundle.get("group3_heldout", {})),
    ):
        for key, res in src.items():
            for cname, cdata in res.get("contrasts", {}).items():
                if cname not in target_contrast_keys:
                    continue
                dt = cdata.get("delta_tau_effective") or {}
                contrast_rows.append(
                    {
                        "scope": scope,
                        "bucket_or_dataset": key,
                        "contrast": cname,
                        "n": dt.get("n"),
                        "delta_tau_effective_mean": dt.get("mean"),
                        "ci_low": dt.get("ci_low"),
                        "ci_high": dt.get("ci_high"),
                    }
                )
    _write_csv(out_dir / "paired_contrasts.csv", contrast_rows)

    held_rows: list[dict[str, Any]] = []
    for ds_name, ds_res in bundle.get("group3_heldout", {}).items():
        for arm_name, arm_stats in ds_res["arms"].items():
            if not arm_name.startswith(f"{p}_"):
                continue
            held_rows.append(
                {
                    "dataset": ds_name,
                    "arm": arm_name,
                    "n_samples": arm_stats["n_samples"],
                    "tau_proposal_mean": arm_stats["tau_proposal"]["mean"],
                    "tau_effective_mean": arm_stats["tau_effective"]["mean"],
                    "tau_effective_ci_low": arm_stats["tau_effective"]["ci_low"],
                    "tau_effective_ci_high": arm_stats["tau_effective"]["ci_high"],
                    "greedy_parity_rate": arm_stats["greedy_parity_rate"],
                    "esr_mean": arm_stats["e2e_speedup"]["mean"],
                    "dsr_mean": arm_stats["decode_speedup"]["mean"],
                }
            )
    _write_csv(out_dir / "heldout_summary.csv", held_rows)

    score_rows = [
        {"id": c["id"], "name": c["name"], "verdict": c["verdict"]}
        for c in bundle.get("sparrow_scorecard", {}).get("criteria", [])
    ]
    _write_csv(out_dir / "sparrow_scorecard.csv", score_rows)


def _write_markdown_report(
    bundle: dict[str, Any],
    out_dir: Path,
    *,
    profile: ReportProfile | None = None,
) -> Path:
    profile = profile or REPORT_PROFILES["e2"]
    p = profile.arm_prefix
    lbl = profile.checkpoint_label
    full_arm = profile.arm("Full")
    ret10_arm = profile.arm("Ret10")
    cut_arm = profile.arm("Cut")
    cut_minus_full_key = f"{p}_Cut_minus_{p}_Full"
    ret10_minus_full_key = f"{p}_Ret10_minus_{p}_Full"
    ret10_minus_cut_key = f"{p}_Ret10_minus_{p}_Cut"
    ret10_minus_prefix_key = f"{p}_Ret10_minus_{p}_Ret10_prefix"

    report_path = out_dir / profile.report_filename
    vdc_sdpa = bundle.get("group1_vdc50_sdpa", {})
    vdc_fa = bundle.get("group1_vdc50_fa", {})
    attn = bundle.get("group1b_visualcut_attention") or {}
    replay = bundle.get("group2_replay") or {}
    held = bundle.get("group3_heldout", {})

    lines: list[str] = [
        f"# Báo Cáo Khảo Sát & Chẩn Đoán Hành Vi Sparrow: Checkpoint `{lbl}` ({profile.scope_heading})",
        "",
        "> [!NOTE]",
        f"> **Lưu ý phạm vi & dữ liệu huấn luyện (`{profile.profile_id}`):** Báo cáo này tập trung duy nhất vào checkpoint **{lbl} (Phase 2 `step6372`)** đối chiếu với `Target AR (Qwen2.5-VL-3B-Instruct)` qua các cấu hình ngữ cảnh visual (`Full 100%`, `Ret75/50/25/10%`, `Ret10_prefix`, `Zero`, `Cut 0%`). {profile.training_caveat}",
        "",
        f"## 1. Scorecard 5 Tiêu Chí Hành Vi Sparrow Cho `{lbl}`",
        "",
        "| Tiêu chí | Tên | Kết luận |",
        "| :--- | :--- | :---: |",
    ]
    for c in bundle.get("sparrow_scorecard", {}).get("criteria", []):
        lines.append(f"| `{c['id']}` | {c['name']} | **{c['verdict']}** |")

    lines.extend(["", f"## 2. Nhóm 1A: Hiệu Năng `{lbl}` Trên `VDC50` Theo 4 Budget Visual (`sdpa`)", ""])
    lines.append(f"| Budget | Arm (`{lbl}`) | N | `tau_proposal` (L_draft) | `tau_effective` (1+L_draft, 95% CI) | Parity vs AR | ESR (x) | DSR (x) | Draft KV (MiB) |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for b_str in sorted(vdc_sdpa.keys(), key=int):
        for arm_name, st in vdc_sdpa[b_str]["arms"].items():
            if not arm_name.startswith(f"{p}_"):
                continue
            tp = st["tau_proposal"]["mean"]
            tp_s = f"{tp:.3f}" if tp is not None else "N/A"
            esr_m = st["e2e_speedup"]["mean"]
            dsr_m = st["decode_speedup"]["mean"]
            kv_mib = (st["draft_kv_bytes_peak"]["mean"] / (1024**2)) if st["draft_kv_bytes_peak"]["mean"] is not None else 0.0
            lines.append(
                f"| {b_str} | `{arm_name}` | {st['n_samples']} | {tp_s} | {_fmt_ci(st['tau_effective'])} | "
                f"{st['greedy_parity_rate'] * 100:.1f}% | {esr_m:.3f} | {dsr_m:.3f} | {kv_mib:.2f} |"
            )

    lines.extend(["", f"### Paired Contrasts Nội Tại Của `{lbl}` Trên `VDC50` (`Δτ_effective`, 95% CI)", ""])
    lines.append(f"| Budget | `{cut_arm} - {full_arm}` | `{ret10_arm} - {full_arm}` | `{ret10_arm} - {cut_arm}` | `{ret10_arm} - Prefix` |")
    lines.append("| :---: | :---: | :---: | :---: | :---: |")
    for b_str in sorted(vdc_sdpa.keys(), key=int):
        con = vdc_sdpa[b_str].get("contrasts", {})
        lines.append(
            f"| {b_str} | "
            f"{_fmt_ci((con.get(cut_minus_full_key) or {}).get('delta_tau_effective'))} | "
            f"{_fmt_ci((con.get(ret10_minus_full_key) or {}).get('delta_tau_effective'))} | "
            f"{_fmt_ci((con.get(ret10_minus_cut_key) or {}).get('delta_tau_effective'))} | "
            f"{_fmt_ci((con.get(ret10_minus_prefix_key) or {}).get('delta_tau_effective'))} |"
        )

    if vdc_fa:
        lines.extend(["", f"## 3. Nhóm 1A-FA: Speedup Thực Tế Của `{lbl}` Với `vdflash_fa` (`13K` & `25K`)", ""])
        lines.append(f"| Budget | Arm (`{lbl}`) | `tau_effective` | ESR (x) | DSR (x) | Draft Forward (ms) | Draft KV (MiB) |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
        for b_str in sorted(vdc_fa.keys(), key=int):
            for arm_name, st in vdc_fa[b_str]["arms"].items():
                if not arm_name.startswith(f"{p}_"):
                    continue
                df_ms = (st["draft_forward_time_s"]["mean"] * 1000.0) if st["draft_forward_time_s"]["mean"] is not None else 0.0
                kv_mib = (st["draft_kv_bytes_peak"]["mean"] / (1024**2)) if st["draft_kv_bytes_peak"]["mean"] is not None else 0.0
                lines.append(
                    f"| {b_str} | `{arm_name}` | {_fmt_ci(st['tau_effective'])} | "
                    f"{_fmt_ci(st['e2e_speedup'])} | {_fmt_ci(st['decode_speedup'])} | {df_ms:.1f} | {kv_mib:.2f} |"
                )

    zvc = attn.get("zero_vs_cut_contrasts", {})
    by_bc = attn.get("by_budget_condition", {})
    layer_attn = attn.get("layer_attention_mass", {})
    if zvc and by_bc:
        lines.extend(["", f"## 4. Nhóm 1B: Chẩn Đoán Cơ Chế `{lbl}` — Value (`Zero`) vs Position (`Cut`) & Attention Theo Tầng", ""])
        lines.append("| Budget | `Zero - Full` (`Δτ_eff`) | `Cut - Full` (`Δτ_eff`) | `Zero - Cut` (Position Penalty) | `visual_mass` Full (L0 / L1 / L2) | `gen_target_hidden` (`Full -> Cut`) |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for b_str in sorted(zvc.keys(), key=int):
            entry = zvc[b_str]
            full_st = by_bc.get(b_str, {}).get("full", {})
            cut_st = by_bc.get(b_str, {}).get("cut", {})
            lyrs = layer_attn.get(b_str, {}).get("full", {})
            lyr_str = " / ".join(f"{lyrs[k]['visual']:.3f}" for k in sorted(lyrs.keys(), key=int)) if lyrs else "N/A"
            vm = full_st.get("visual_mass_mean")
            gf = full_st.get("generated_target_hidden_mass_mean")
            gc = cut_st.get("generated_target_hidden_mass_mean")
            vm_s = f"{vm:.4f}" if vm is not None else "N/A"
            g_s = f"{gf:.4f} -> {gc:.4f}" if (gf is not None and gc is not None) else "N/A"
            lines.append(
                f"| {b_str} | {_fmt_ci(entry.get('zero_minus_full.tau_effective'))} | "
                f"{_fmt_ci(entry.get('cut_minus_full.tau_effective'))} | "
                f"{_fmt_ci(entry.get('zero_minus_cut.tau_effective'))} | {vm_s} ({lyr_str}) | {g_s} |"
            )

    rep_m = replay.get("by_budget_metrics", {})
    slot_a = replay.get("slot_analysis", {})
    if rep_m:
        pair_cnt = replay.get("pair_count")
        pair_tag = f"{int(pair_cnt)} Pairs" if pair_cnt is not None else "Replay"
        lines.extend(["", f"## 5. Nhóm 2: Fixed-Trajectory Distribution Replay Của `{lbl}` (`{pair_tag}`)", ""])
        lines.append("| Budget | `JSD(Full, Cut)` (bits) | `Top-1 Changed` | `Hit@1 Full` | `Hit@1 Cut` | `Δ Hit@1 (Cut - Full)` | `Δ Slot-1 Hit@1 (Cut - Full)` |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for b_str in sorted(rep_m.keys(), key=int):
            jsd = rep_m[b_str].get("jsd_bits_full_vocab") or {}
            t1c = rep_m[b_str].get("top1_changed") or {}
            h1 = rep_m[b_str].get("target_hit_top_1") or {}
            s1 = (slot_a.get(b_str) or {}).get("slot1_hit1_cut_minus_full")
            t1c_s = f"{t1c['mean'] * 100:.2f}%" if t1c.get("mean") is not None else "N/A"
            h1_f = f"{h1['full_mean']:.4f}" if h1.get("full_mean") is not None else "N/A"
            h1_c = f"{h1['cut_mean']:.4f}" if h1.get("cut_mean") is not None else "N/A"
            h1_d = _fmt_ci({"mean": h1.get("delta_cut_minus_full_mean"), "ci_low": h1.get("ci95_low"), "ci_high": h1.get("ci95_high")}, decimals=4) if h1 else "N/A"
            lines.append(
                f"| {b_str} | {_fmt_ci(jsd, decimals=5)} | {t1c_s} | {h1_f} | {h1_c} | {h1_d} | {_fmt_ci(s1, decimals=4)} |"
            )

    lines.extend(["", f"## 6. Nhóm 3: Tổng Quát Hóa Của `{lbl}` Trên Held-Out Benchmarks (vs `Target AR`)", ""])
    lines.append(f"| Dataset | Arm (`{lbl}`) | N | `tau_effective` | ESR (x) | Parity vs AR | Chất lượng tác vụ (vs Target AR) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :--- |")
    for ds_name, ds_res in held.items():
        qual = ds_res.get("quality", {})
        for arm_name, st in ds_res["arms"].items():
            if not arm_name.startswith(f"{p}_"):
                continue
            if ds_name == "videochair":
                aq = qual.get("AR", {})
                sq = qual.get(arm_name, {})
                q_str = (
                    f"ROUGE-L {sq.get('rouge_l_max', {}).get('mean', 0.0):.3f} (AR {aq.get('rouge_l_max', {}).get('mean', 0.0):.3f}), "
                    f"GT-Obj {sq.get('gt_object_recall', {}).get('mean', 0.0):.3f} (AR {aq.get('gt_object_recall', {}).get('mean', 0.0):.3f})"
                )
            else:
                aq = qual.get("AR", {})
                sq = qual.get(arm_name, {})
                q_str = (
                    f"Acc {sq.get('accuracy', {}).get('mean', 0.0) * 100:.1f}% "
                    f"(AR {aq.get('accuracy', {}).get('mean', 0.0) * 100:.1f}%)"
                )
            lines.append(
                f"| {ds_name} | `{arm_name}` | {st['n_samples']} | {_fmt_ci(st['tau_effective'])} | "
                f"{_fmt_ci(st['e2e_speedup'])} | {st['greedy_parity_rate'] * 100:.1f}% | {q_str} |"
            )

    lines.extend(["", f"## 7. Kết Luận Hành Vi `{lbl}` (`step6372`)", ""])
    if "400" in vdc_sdpa and "25000" in vdc_sdpa:
        f400 = vdc_sdpa["400"]["arms"][full_arm]["tau_effective"]["mean"]
        f25k = vdc_sdpa["25000"]["arms"][full_arm]["tau_effective"]["mean"]
        r25k = (vdc_sdpa["25000"]["arms"].get(ret10_arm) or {}).get("tau_effective", {}).get("mean")
        c25k = (vdc_sdpa["25000"]["arms"].get(cut_arm) or {}).get("tau_effective", {}).get("mean")
        d13k = ((vdc_sdpa.get("13000", {}).get("contrasts", {}).get(cut_minus_full_key) or {}).get("delta_tau_effective") or {}).get("mean")
        d25k = ((vdc_sdpa["25000"].get("contrasts", {}).get(cut_minus_full_key) or {}).get("delta_tau_effective") or {}).get("mean")
        kv_f25 = (vdc_sdpa["25000"]["arms"][full_arm]["draft_kv_bytes_peak"]["mean"] or 0.0) / (1024**2)
        kv_r25 = ((vdc_sdpa["25000"]["arms"].get(ret10_arm) or {}).get("draft_kv_bytes_peak", {}).get("mean") or 0.0) / (1024**2)
        kv_c25 = ((vdc_sdpa["25000"]["arms"].get(cut_arm) or {}).get("draft_kv_bytes_peak", {}).get("mean") or 0.0) / (1024**2)
        vm25 = (by_bc.get("25000", {}).get("full", {}) or {}).get("visual_mass_mean")
        zf25 = (zvc.get("25000", {}).get("zero_minus_full.tau_effective") or {}).get("mean")
        zc25 = (zvc.get("25000", {}).get("zero_minus_cut.tau_effective") or {}).get("mean")
        fa25_r10_esr = ((vdc_fa.get("25000", {}).get("arms", {}).get(ret10_arm) or {}).get("e2e_speedup") or {}).get("mean")
        fa25_cut_esr = ((vdc_fa.get("25000", {}).get("arms", {}).get(cut_arm) or {}).get("e2e_speedup") or {}).get("mean")
        d13k_s = f"{d13k:+.3f}" if d13k is not None else "N/A"
        d25k_s = f"{d25k:+.3f}" if d25k is not None else "N/A"
        vm25_s = f"{vm25 * 100:.1f}%" if vm25 is not None else "N/A"
        zf25_s = f"{zf25:+.3f}" if zf25 is not None else "N/A"
        zc25_s = f"{zc25:+.3f}" if zc25 is not None else "N/A"
        fa25_s = (
            f"`ESR = {fa25_r10_esr:.3f}x` (`{ret10_arm}`) / `{fa25_cut_esr:.3f}x` (`{cut_arm}`)"
            if (fa25_r10_esr is not None and fa25_cut_esr is not None)
            else "N/A"
        )
        held_name_map = {"videochair": "VideoChair", "vidhalluc": "VidHalluc", "mvbench": "MVBench"}
        held_str = "/".join(held_name_map.get(k, k) for k in held.keys()) if held else "đang chờ held-out"
        lines.extend([
            f"- **Đạt chuẩn kháng `Visual Cut` (Modality Decoupling):** Cắt 100% visual tokens (`{cut_arm}`) không làm sụp đổ $\\tau_{{\\text{{eff}}}}$ ở bất kỳ budget nào (`400 → 25K`), đồng thời tăng rõ rệt ở `13K` (`{d13k_s}`) và `25K` (`{d25k_s}`) cùng trên held-out (`{held_str}`).",
            f"- **Hành vi ở trạng thái `Full 100%` khi visual rất dài (`13K–25K`):** `{full_arm}` suy giảm từ `{f400:.3f}` (`400`) xuống `{f25k:.3f}` (`25K`), với `visual_mass` đạt `{vm25_s}`, `Zero - Full = {zf25_s}` và `Zero - Cut = {zc25_s}` tại `25K`.",
            f"- **Sweet Spot thực thi của `{lbl}`:** Khi dùng `10%` retention (`{ret10_arm} = {r25k:.3f}` ở `25K`) hoặc `0%` (`{cut_arm} = {c25k:.3f}`), `{lbl}` giữ chất lượng tác vụ tương đương `Target AR`, giảm mạnh Draft KV (`{kv_f25:.2f} -> {kv_r25:.2f} / {kv_c25:.2f} MiB`), và đạt {fa25_s} dưới `vdflash_fa` tại `25K`." if (r25k is not None and c25k is not None) else "",
        ])

    lines.extend(["", f"## 8. Hình Minh Họa (`{lbl}`)", ""])
    for fig_name in bundle.get("figures", []):
        lines.append(f"![{fig_name}](figures/{fig_name}.png)")
        lines.append("")

    report_path.write_text("\n".join(line for line in lines if line is not None) + "\n", encoding="utf-8")
    return report_path


def run_analysis(
    *,
    results_root: Path | None = None,
    output_dir: Path | None = None,
    bootstrap_reps: int = DEFAULT_BOOT_REPS,
    seed: int = DEFAULT_SEED,
    allow_partial: bool = False,
    profile_id: str = "e2",
) -> dict[str, Any]:
    profile = resolve_report_profile(profile_id)
    results_root = (results_root or profile.default_results_root).resolve()
    output_dir = (output_dir or profile.default_output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    def _maybe_load(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except FileNotFoundError:
            if allow_partial:
                return None
            raise

    vdc_sdpa: dict[str, Any] = {}
    for b in BUDGETS:
        res = _maybe_load(
            _compute_paired_eval_summary,
            results_root / f"vdc50_{b}_sdpa",
            f"vdc50_{b}_sdpa",
            n_boot=bootstrap_reps,
            seed=seed + b,
            profile=profile,
        )
        if res is not None:
            vdc_sdpa[str(b)] = res

    vdc_fa: dict[str, Any] = {}
    for b in (13000, 25000):
        res = _maybe_load(
            _compute_paired_eval_summary,
            results_root / f"vdc50_{b}_fa",
            f"vdc50_{b}_fa",
            n_boot=bootstrap_reps,
            seed=seed + b + 50,
            profile=profile,
        )
        if res is not None:
            vdc_fa[str(b)] = res

    heldout: dict[str, Any] = {}
    for ds_idx, ds in enumerate(("videochair", "vidhalluc", "mvbench")):
        res = _maybe_load(
            _compute_paired_eval_summary,
            results_root / ds,
            ds,
            n_boot=bootstrap_reps,
            seed=seed + 20000 + ds_idx * 100,
            profile=profile,
        )
        if res is not None:
            heldout[ds] = res

    attn = _maybe_load(
        _analyze_visualcut_attention_dir,
        results_root / "visualcut_attention",
        n_boot=bootstrap_reps,
        seed=seed,
    )
    replay = _maybe_load(
        _analyze_replay_dir,
        results_root / "replay_merged_200",
        n_boot=bootstrap_reps,
        seed=seed,
    )

    bundle: dict[str, Any] = {
        "schema_version": 1,
        "profile": profile.profile_id,
        "arm_prefix": profile.arm_prefix,
        "checkpoint_label": profile.checkpoint_label,
        "bootstrap_replicates": bootstrap_reps,
        "seed": seed,
        "results_root": str(results_root),
        "historical_references": {"training_caveat": profile.training_caveat},
        "group1_vdc50_sdpa": vdc_sdpa,
        "group1_vdc50_fa": vdc_fa,
        "group1b_visualcut_attention": attn,
        "group2_replay": replay,
        "group3_heldout": heldout,
    }
    bundle["audit"] = _audit_bundle(bundle)
    bundle["sparrow_scorecard"] = _evaluate_sparrow_scorecard(bundle, profile=profile)
    bundle["figures"] = generate_figures(bundle, output_dir / "figures", profile=profile)
    bundle["report_markdown"] = str(_write_markdown_report(bundle, output_dir, profile=profile))
    _write_summary_tables(bundle, output_dir, profile=profile)
    bundle_path = output_dir / profile.bundle_filename
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=tuple(sorted(REPORT_PROFILES)),
        default="e2",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--bootstrap-reps", type=int, default=DEFAULT_BOOT_REPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--allow-partial", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profile = resolve_report_profile(args.profile)
    out_dir = (args.output_dir or profile.default_output_dir).resolve()
    bundle = run_analysis(
        results_root=args.results_root,
        output_dir=out_dir,
        bootstrap_reps=args.bootstrap_reps,
        seed=args.seed,
        allow_partial=args.allow_partial,
        profile_id=args.profile,
    )
    print(
        json.dumps(
            {
                "profile": profile.profile_id,
                "output_dir": str(out_dir),
                "report_markdown": bundle["report_markdown"],
                "figures": bundle["figures"],
                "scorecard": [
                    {"id": c["id"], "verdict": c["verdict"]}
                    for c in bundle["sparrow_scorecard"]["criteria"]
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
