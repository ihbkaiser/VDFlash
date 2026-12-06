"""Regression tests for Sparrow-E2-3B eval configs, runners, and report pipeline."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.analyze.Validate_Sparrow_hypothesises import (
    analyze_dflash_distribution_replay as analyze_replay,
    analyze_dflash_visualcut_attention as analyze_vca,
    analyze_sparrow_e2_3b_report as e2_report,
    run_dflash_distribution_replay as run_replay,
    run_dflash_visualcut_attention as run_vca,
    run_visual10_paired_eval as paired_eval,
)


def test_visualcut_attention_parser_accepts_explicit_checkpoint_and_skip_timing_repeat():
    args = run_vca.build_parser().parse_args(
        [
            "--run-id",
            "smoke",
            "--output-dir",
            "results/out",
            "--manifest",
            "dataset/VideoDetailCaption/test.jsonl",
            "--video-root",
            "dataset/VideoDetailCaption",
            "--calibration",
            "cal.jsonl",
            "--cohort-selection",
            "cohort.json",
            "--target-model",
            "Qwen2.5-VL-3B-Instruct",
            "--checkpoint-name",
            "sparrow_e2_d3",
            "--checkpoint-path",
            "artifacts/sparrow.pt",
            "--draft-config",
            "artifacts/e2.json",
            "--skip-timing-repeat",
        ]
    )
    assert args.checkpoint_name == "sparrow_e2_d3"
    assert args.checkpoint_path == Path("artifacts/sparrow.pt")
    assert args.draft_config == Path("artifacts/e2.json")
    assert args.skip_timing_repeat is True
    assert args.checkpoint_root is None
    assert args.config_root is None


def test_visualcut_attention_completed_and_valid_row_accept_skip_timing_repeat(tmp_path):
    shard = tmp_path / "shard.pt.zst"
    shard.write_bytes(b"dummy-shard")
    row = {
        "row_id": "sparrow_e2_d3:s1:400:full",
        "status": "ok",
        "timing_repeat_skipped": True,
        "capture_and_timing_outputs_match": None,
        "attention_capture": {
            "record_count": 3,
            "shards": [{"path": str(shard), "sha256": run_vca._sha256(shard)}],
        },
    }
    assert run_vca._completed(row) is True
    assert analyze_vca._valid_row(row) is True

    row_incomplete = {
        **row,
        "timing_repeat_skipped": False,
        "capture_and_timing_outputs_match": False,
    }
    assert run_vca._completed(row_incomplete) is False
    assert analyze_vca._valid_row(row_incomplete) is False


def test_sparrow_e2_eval_configs_and_variant_arm_specs_parse_cleanly():
    repo_root = Path(__file__).resolve().parents[4]
    cfg_dir = repo_root / "configs" / "sparrow_e2_3b_eval"

    target_cfg = json.loads((cfg_dir / "target_local_3b.json").read_text(encoding="utf-8"))
    assert target_cfg["target_model"].endswith("Qwen2.5-VL-3B-Instruct")
    assert target_cfg["mixed_precision"] == "bf16"

    for fname, expected_budgets, expected_device in (
        ("replay_400_3k_13k_gpu1.json", [400, 3000, 13000], "cuda:1"),
        ("replay_25k_gpu0.json", [25000], "cuda:0"),
    ):
        ns = run_replay._load_config((cfg_dir / fname).resolve())
        assert ns.budgets == expected_budgets
        assert ns.device == expected_device
        assert ns.cohort_size == 50

    variants = [
        paired_eval.parse_model_variant("e2:a.json:a.pt"),
        paired_eval.parse_model_variant("balanced:b.json:b.pt"),
        paired_eval.parse_model_variant("sdistill:b.json:c.pt"),
    ]
    arms = paired_eval.build_arm_specs(
        [
            "E2_Full:e2:full:temporal_spatial",
            "E2_Ret75:e2:0.75:temporal_spatial",
            "E2_Ret10:e2:0.1:temporal_spatial",
            "E2_Ret10_prefix:e2:0.1:prefix",
            "E2_Cut:e2:0.0:temporal_spatial",
            "Bal_Full:balanced:full:temporal_spatial",
            "Bal_Cut:balanced:0.0:temporal_spatial",
            "SDist_Ret10:sdistill:0.1:temporal_spatial",
        ],
        variant_names=[v.name for v in variants],
    )
    assert len(arms) == 8


def _write_synthetic_paired_dir(
    run_dir: Path,
    *,
    dataset: str,
    arms: list[str],
    budget: int | None,
    n_samples: int = 4,
    attn_impl: str = "sdpa",
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(
        json.dumps({"attention_implementation": attn_impl, "gpu_name": "Synthetic GPU"}),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps({"gpu_name": "Synthetic GPU", "peak_allocated_memory_gb": 12.0}),
        encoding="utf-8",
    )
    rows = []
    for i in range(n_samples):
        arm_payloads = {}
        for a_idx, arm in enumerate(arms):
            if "Bal_Cut" in arm:
                tau_prop = 0.9
            elif "E2_" in arm or "Smatched_" in arm:
                tau_prop = 1.6 - 0.005 * a_idx
            else:
                tau_prop = 1.45 - 0.02 * a_idx
            tau_eff = 1.0 + tau_prop
            spec_t = 1.2 + 0.05 * a_idx if attn_impl == "sdpa" else 0.9 + 0.04 * a_idx
            meta_kv = 1024 * 1024 if "Cut" in arm else (10 * 1024 * 1024 if "Ret10" in arm else 50 * 1024 * 1024)
            arm_payloads[arm] = {
                "parity": True,
                "first_divergence_pos": None,
                "tau_proposal": tau_prop,
                "tau_effective": tau_eff,
                "rounds": 4,
                "accepted_draft_tokens": 6,
                "effective_tokens_per_round": [2, 2, 2, 2],
                "valid_acceptance_rounds": [True, True, True, True],
                "speculative_generate_time_s": spec_t,
                "target_prefill_time_s": 0.2,
                "draft_forward_time_s": 0.15,
                "target_verifier_time_s": 0.4,
                "visual_selection_time_s": 0.01,
                "draft_kv_bytes_peak": meta_kv,
                "target_kv_bytes_peak": 500 * 1024 * 1024,
                "esr": 1.6 / spec_t,
                "dsr": (1.6 - 0.2) / max(spec_t - 0.2, 1e-4),
                "spec_prediction_text": "Yes" if dataset == "vidhalluc" else "(A)" if dataset == "mvbench" else "A person walks in a room.",
            }
        meta: dict[str, object] = {"dataset": dataset}
        if dataset == "videochair":
            meta.update({"ground_truth_captions": ["A person walks in a room."], "ground_truth_objects": ["person", "room"]})
        elif dataset == "vidhalluc":
            meta.update({"task_type": "BinaryQA", "answer": "Yes", "choices": {"A": "Yes", "B": "No"}, "hallucination_dimension": "temporal"})
        elif dataset == "mvbench":
            meta.update({"task": "action", "candidates": ["walk", "run"], "answer": "walk"})
        else:
            meta.update({"reference_answer": "A person walks in a room."})
        rows.append(
            {
                "id": f"s{i}:{budget}" if budget is not None else f"s{i}",
                "sample_id": f"s{i}",
                "visual_budget": budget,
                "target_generate_time_s": 1.6,
                "target_output_sha256": f"hash_{i}_{budget}",
                "target_prediction_text": arm_payloads[arms[0]]["spec_prediction_text"],
                "meta": meta,
                "arms": arm_payloads,
            }
        )
    (run_dir / "samples.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_analyze_sparrow_e2_3b_report_end_to_end_on_synthetic_suite(tmp_path):
    results_root = tmp_path / "results"
    out_dir = tmp_path / "report"

    sdpa_arms = [
        "E2_Full",
        "E2_Ret75",
        "E2_Ret50",
        "E2_Ret25",
        "E2_Ret10",
        "E2_Ret10_prefix",
        "E2_Cut",
        "Bal_Full",
        "Bal_Cut",
        "SDist_Ret10",
    ]
    fa_arms = ["E2_Full", "E2_Ret10", "E2_Cut", "Bal_Full", "SDist_Ret10"]
    held_arms = ["E2_Full", "E2_Ret10", "E2_Cut", "Bal_Full", "Bal_Cut", "SDist_Ret10"]

    for b in (400, 3000, 13000, 25000):
        _write_synthetic_paired_dir(results_root / f"vdc50_{b}_sdpa", dataset="vdc", arms=sdpa_arms, budget=b, attn_impl="sdpa")
    for b in (13000, 25000):
        _write_synthetic_paired_dir(results_root / f"vdc50_{b}_fa", dataset="vdc", arms=fa_arms, budget=b, attn_impl="vdflash_fa")
    for ds in ("videochair", "vidhalluc", "mvbench"):
        _write_synthetic_paired_dir(results_root / ds, dataset=ds, arms=held_arms, budget=None)

    # Synthetic Group 1B VisualCut Attention outputs
    attn_analysis = results_root / "visualcut_attention" / "analysis"
    attn_analysis.mkdir(parents=True, exist_ok=True)
    (attn_analysis / "audit_and_summary.json").write_text(
        json.dumps({"rows_total": 48, "rows_valid": 48, "rows_missing": 0}),
        encoding="utf-8",
    )
    cond_rows = []
    case_rows = []
    fwd_lines = []
    for b in (400, 3000, 13000, 25000):
        for cond, tau, vis_mass in (("full", 2.55, 0.30), ("zero", 2.40, 0.15), ("cut", 2.50, 0.0)):
            cond_rows.append(
                {
                    "checkpoint_name": "sparrow_e2_d3",
                    "target_visual_tokens": b,
                    "visual_condition": cond,
                    "tau_effective_mean": tau,
                    "visual_mass_mean": vis_mass,
                    "answer_hint_mass_mean": 0.45,
                    "question_text_mass_mean": 0.15,
                    "generated_target_hidden_mass_mean": 0.08,
                    "cached_draft_mass_mean": 0.02,
                }
            )
            for s in ("s0", "s1"):
                case_rows.append(
                    {
                        "row_id": f"sparrow_e2_d3:{s}:{b}:{cond}",
                        "checkpoint_name": "sparrow_e2_d3",
                        "sample_id": s,
                        "target_visual_tokens": b,
                        "visual_condition": cond,
                        "tau_effective": tau,
                        "tau_proposal": tau - 1.0,
                        "attention_entropy": 2.1,
                        "attention_normalized_entropy": 0.5,
                        "visual_mass": vis_mass,
                        "question_text_mass": 0.15,
                        "answer_hint_mass": 0.45,
                        "generated_target_hidden_mass": 0.08,
                        "cached_draft_mass": 0.02,
                    }
                )
            for lyr in (0, 1, 2):
                fwd_lines.append(
                    json.dumps(
                        {
                            "target_visual_tokens": b,
                            "visual_condition": cond,
                            "layer_index": lyr,
                            "region_mass_by_head": [[vis_mass, 0.15, 0.45, 0.0, 0.0, 0.08, 0.02, 0.0]],
                        }
                    )
                )
    (attn_analysis / "attention_forward_summaries.jsonl").write_text("\n".join(fwd_lines) + "\n", encoding="utf-8")
    for fname, data_rows in (
        ("condition_statistics.csv", cond_rows),
        ("case_attention_summary.csv", case_rows),
        ("paired_contrasts.csv", []),
    ):
        fields = list(data_rows[0].keys()) if data_rows else ["checkpoint_name"]
        with (attn_analysis / fname).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            if data_rows:
                w.writerows(data_rows)

    # Synthetic Group 2 Replay outputs
    replay_dir = results_root / "replay_merged_200"
    (replay_dir / "pairs").mkdir(parents=True, exist_ok=True)
    (replay_dir / "analysis").mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for b in (400, 3000, 13000, 25000):
        summary_rows.append(
            {
                "target_visual_tokens": b,
                "metric": "jsd_bits_full_vocab",
                "full_mean": None,
                "cut_mean": None,
                "delta_cut_minus_full_mean": None,
                "mean": 0.04,
                "ci95_low": 0.03,
                "ci95_high": 0.05,
                "full_ci95_low": None,
                "full_ci95_high": None,
                "cut_ci95_low": None,
                "cut_ci95_high": None,
                "sample_count": 2,
            }
        )
        summary_rows.append(
            {
                "target_visual_tokens": b,
                "metric": "target_hit_top_1",
                "full_mean": 0.65,
                "cut_mean": 0.62,
                "delta_cut_minus_full_mean": -0.03,
                "mean": None,
                "ci95_low": -0.05,
                "ci95_high": -0.01,
                "full_ci95_low": 0.60,
                "full_ci95_high": 0.70,
                "cut_ci95_low": 0.58,
                "cut_ci95_high": 0.66,
                "sample_count": 2,
            }
        )
        with gzip.open(replay_dir / "pairs" / f"s0_v{b}.jsonl.gz", "wt", encoding="utf-8") as gz:
            gz.write(json.dumps({"record_type": "pair_meta", "sample_id": "s0", "target_visual_tokens": b}) + "\n")
            for slot in range(1, 6):
                gz.write(
                    json.dumps(
                        {
                            "record_type": "position",
                            "block_index": 0,
                            "draft_slot_in_block": slot,
                            "paired_state": "ok",
                            "full_metrics": {"target_hit_top_1": 1.0 if slot <= 2 else 0.0},
                            "cut_metrics": {"target_hit_top_1": 1.0 if slot <= 2 else 0.0},
                            "pair_metrics": {"jsd_bits_full_vocab": 0.04},
                        }
                    )
                    + "\n"
                )
            gz.write(json.dumps({"record_type": "pair_status", "status": "ok", "position_count": 5}) + "\n")
    (replay_dir / "analysis" / "summary.json").write_text(
        json.dumps(
            {
                "run_id": "synthetic_replay",
                "pair_count": 8,
                "expected_pair_count": 8,
                "bootstrap": {"replicates": 50},
                "summary_rows": summary_rows,
            }
        ),
        encoding="utf-8",
    )

    bundle = e2_report.run_analysis(
        results_root=results_root,
        output_dir=out_dir,
        bootstrap_reps=50,
        seed=123,
    )
    assert len(bundle["figures"]) == 6
    for stem in bundle["figures"]:
        assert (out_dir / "figures" / f"{stem}.png").is_file()
        assert (out_dir / "figures" / f"{stem}.pdf").is_file()
    assert (out_dir / "sparrow_e2_3b_bundle.json").is_file()
    assert (out_dir / "bao_cao_sparrow_e2_3b_20261204.md").is_file()
    assert (out_dir / "vdc50_summary.csv").is_file()
    assert (out_dir / "sparrow_scorecard.csv").is_file()
    with (out_dir / "vdc50_summary.csv").open(encoding="utf-8") as fh:
        assert all(r["arm"].startswith("E2_") for r in csv.DictReader(fh))
    with (out_dir / "heldout_summary.csv").open(encoding="utf-8") as fh:
        assert all(r["arm"].startswith("E2_") for r in csv.DictReader(fh))
    md_text = (out_dir / "bao_cao_sparrow_e2_3b_20261204.md").read_text(encoding="utf-8")
    assert "Bal_" not in md_text and "SDist_" not in md_text
    verdicts = {c["id"]: c["verdict"] for c in bundle["sparrow_scorecard"]["criteria"]}
    assert verdicts["C1_zero_visual_robustness"] == "PASS"
    assert verdicts["C4_real_speedup_fa"] == "PASS"
    assert verdicts["C5_heldout_generalization"] == "PASS"


def test_paired_eval_progress_formatter_handles_none_tau_effective():
    arms = [
        paired_eval.ArmSpec("E2_Full", "e2", None, "temporal_spatial"),
        paired_eval.ArmSpec("E2_Cut", "e2", 0.0, "temporal_spatial"),
    ]
    row = {
        "arms": {
            "E2_Full": {"tau_effective": None, "parity": True},
            "E2_Cut": {"tau_effective": 2.25, "parity": False},
        }
    }
    assert (
        paired_eval._format_arm_progress_line(arms, row)
        == "E2_Full:tau=n/a/p=1 E2_Cut:tau=2.25/p=0"
    )


def test_analyze_sparrow_smatched_profile_end_to_end_on_synthetic_suite(tmp_path):
    results_root = tmp_path / "results_smatched"
    out_dir = tmp_path / "report_smatched"

    sdpa_arms = [
        "Smatched_Full",
        "Smatched_Ret75",
        "Smatched_Ret50",
        "Smatched_Ret25",
        "Smatched_Ret10",
        "Smatched_Ret10_prefix",
        "Smatched_Cut",
    ]
    fa_arms = ["Smatched_Full", "Smatched_Ret10", "Smatched_Cut"]
    held_arms = ["Smatched_Full", "Smatched_Ret10", "Smatched_Cut"]

    for b in (400, 3000, 13000, 25000):
        _write_synthetic_paired_dir(
            results_root / f"vdc50_{b}_sdpa",
            dataset="vdc",
            arms=sdpa_arms,
            budget=b,
            attn_impl="sdpa",
        )
    for b in (13000, 25000):
        _write_synthetic_paired_dir(
            results_root / f"vdc50_{b}_fa",
            dataset="vdc",
            arms=fa_arms,
            budget=b,
            attn_impl="vdflash_fa",
        )
    for ds in ("videochair", "vidhalluc", "mvbench"):
        _write_synthetic_paired_dir(
            results_root / ds,
            dataset=ds,
            arms=held_arms,
            budget=None,
        )

    bundle = e2_report.run_analysis(
        results_root=results_root,
        output_dir=out_dir,
        bootstrap_reps=40,
        seed=99,
        allow_partial=True,
        profile_id="smatched",
    )
    assert bundle["profile"] == "smatched"
    assert bundle["arm_prefix"] == "Smatched"
    assert (out_dir / "bao_cao_sparrow_smatched_3b_20261204.md").is_file()
    assert (out_dir / "sparrow_smatched_3b_bundle.json").is_file()
    with (out_dir / "vdc50_summary.csv").open(encoding="utf-8") as fh:
        assert all(r["arm"].startswith("Smatched_") for r in csv.DictReader(fh))
    verdicts = {c["id"]: c["verdict"] for c in bundle["sparrow_scorecard"]["criteria"]}
    assert verdicts["C1_zero_visual_robustness"] == "PASS"
    assert verdicts["C4_real_speedup_fa"] == "PASS"
    assert verdicts["C5_heldout_generalization"] == "PASS"
