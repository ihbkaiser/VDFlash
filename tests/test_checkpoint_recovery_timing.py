import pytest

from scripts import report_checkpoint_timing as timing


def test_video_cluster_estimate_keeps_a_sample_weighted_point():
    estimate = timing.cluster_estimate(
        [("a", 0.0), ("a", 0.0), ("a", 0.0), ("b", 4.0), ("c", None)]
    )
    assert estimate == {"n": 4, "mean": 1.0, "lo": 0.0, "hi": 4.0}


def test_paired_metrics_match_ar_hash_and_ignore_spec_parity():
    def record(sample, ar_hash, metric, *, parity=True):
        return dict(sample_id=sample, video_cluster=sample, ar_output_hash=ar_hash,
                    prompt_tokens=170, visual_tokens=80, tau_effective=metric, parity=parity)

    left = [record("a", "same", 4, parity=False), record("b", "left", 8),
            record("c", "same-c", None)]
    right = [record("a", "same", 2), record("b", "right", 2), record("c", "same-c", 3)]
    paired = timing.pair_timing_samples(left, right)
    assert [a["sample_id"] for a, _ in paired] == ["a", "c"]
    assert timing.paired_timing_estimate(paired, "tau_effective") == {
        "n": 1, "mean": 2.0, "lo": 2.0, "hi": 2.0,
    }


@pytest.mark.parametrize(
    ("dataset", "meta", "ar", "spec", "metric"),
    [
        ("videochair", {"ground_truth_captions": ["A cat"], "ground_truth_objects": ["cat"]},
         "A cat", "A dog", "gt_object_recall"),
        ("vidhalluc", {"task_type": "BinaryQA", "choices": {"A": "Yes", "B": "No"}, "answer": "Yes"},
         "A. Yes", "B. No", "accuracy"),
        ("mvbench", {"candidates": ["yes", "no"], "answer": "yes"},
         "A. Yes", "B. No", "accuracy"),
    ],
)
def test_heldout_scores_the_actual_ar_and_spec_predictions(dataset, meta, ar, spec, metric):
    assert timing.score_predictions(dataset, meta, ar)[metric] == 1.0
    assert timing.score_predictions(dataset, meta, spec)[metric] == 0.0
