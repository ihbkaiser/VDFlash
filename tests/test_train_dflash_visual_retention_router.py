import json
from argparse import Namespace

import torch

from src.analyze.Validate_Sparrow_hypothesises.train_dflash_visual_retention_router import (
    _train,
    score_retention_levels,
    split_videos,
)
from src.infer.adaptive_visual_retention import RETENTION_LEVELS
from src.analyze.Validate_Sparrow_hypothesises.summarize_dflash_visual_retention_costs import (
    summarize_reports,
)


def _costs():
    return {level: index * 0.1 for index, level in enumerate(RETENTION_LEVELS)}


def test_utility_ties_prefer_lower_measured_cost():
    prefixes = {str(level): 2 for level in RETENTION_LEVELS}

    label, utilities = score_retention_levels(
        prefixes,
        _costs(),
        token_cost_per_ms=0.0,
    )

    assert label == 0
    assert utilities == [2.0] * 5


def test_video_split_is_disjoint_and_covers_all_ids():
    split = split_videos([f"video-{index}" for index in range(20)], seed=9)

    assert not set(split["train"]) & set(split["validation"])
    assert not set(split["train"]) & set(split["test"])
    assert not set(split["validation"]) & set(split["test"])
    assert set().union(*map(set, split.values())) == {f"video-{i}" for i in range(20)}


def test_training_writes_versioned_router_and_test_baselines(tmp_path):
    replay_path = tmp_path / "tiny.adaptive.pt"
    records = []
    for index in range(10):
        records.append(
            {
                "target_features": torch.full((4,), float(index)),
                "side_features": torch.zeros(5),
                "sample_id": f"sample-{index}",
                "video_id": f"video-{index}",
                "visual_token_bucket": 400,
                "visual_token_count": 20,
                "accepted_prefix_by_retention": {
                    str(level): 2 for level in RETENTION_LEVELS
                },
            }
        )
    torch.save(
        {"format_version": 1, "retention_levels": list(RETENTION_LEVELS), "records": records},
        replay_path,
    )
    costs_path = tmp_path / "costs.json"
    costs_path.write_text(
        json.dumps(
            {
                "profiles": {
                    "400": {
                        str(level): float(index + 1)
                        for index, level in enumerate(RETENTION_LEVELS)
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "router.pt"

    report = _train(
        Namespace(
            replay=[replay_path],
            cost_profile_json=costs_path,
            token_cost_per_ms=0.25,
            output=output_path,
            device="cpu",
            seed=3,
            hidden_size=8,
            epochs=2,
            patience=1,
            batch_size=4,
            learning_rate=1e-3,
        )
    )

    assert output_path.is_file()
    assert output_path.with_suffix(".report.json").is_file()
    assert report["split_video_counts"] == {"train": 6, "validation": 2, "test": 2}
    assert report["static_retention_by_visual_bucket"]["400"] == 0.0
    assert set(report["test_mean_utility_video_balanced"]) == {
        "classifier",
        "static_validation_selected",
        "matched_rate_random_expected",
    }
    assert set(report["test_classifier_utility_difference_ci95_video_bootstrap"]) == {
        "vs_static_validation_selected",
        "vs_matched_rate_random_expected",
    }


def test_cost_summary_uses_measured_per_round_draft_and_selection_time(tmp_path):
    levels = [f"retention_{level:g}" for level in RETENTION_LEVELS]
    report = {
        "methods": levels,
        "target_verification_mode": "sequential",
        "samples": [
            {
                "sample_id": "video-a",
                "prompt": {"visual_token_bucket": 400},
                "arms": {
                    method: {
                        "status": "ok",
                        "matches_target_greedy": True,
                        "rounds": [
                            {"draft_s": 0.001, "selection_s": 0.0001},
                            {"draft_s": 0.003, "selection_s": 0.0001},
                        ],
                    }
                    for method in levels
                },
            }
        ],
    }
    path = tmp_path / "sweep.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    summary = summarize_reports([path])

    assert summary["profiles"]["400"]["0.0"] == 2.1
    assert summary["details"]["400"]["video_count"] == 1
    assert summary["details"]["400"]["levels"]["1.0"]["block_count"] == 2
    assert summary["target_verification_mode"] == "sequential"
