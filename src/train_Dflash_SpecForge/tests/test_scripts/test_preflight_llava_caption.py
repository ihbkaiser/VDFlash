import os
from pathlib import Path
import subprocess
import sys

from scripts.preflight_llava_caption import (
    estimate_feature_storage,
    estimate_resume_write_storage,
)


def test_preflight_counts_ten_persisted_features_and_ten_capture_layers():
    stats = estimate_feature_storage(
        total_tokens=100,
        draft_config={
            "hidden_size": 3584,
            "num_target_layers": 28,
            "dflash_config": {
                "conditioning_type": "modality_specific",
                "projector_type": "separate_linear",
                "target_layer_ids": [18, 20, 22, 24, 26],
                "text_target_layer_ids": [18, 20, 22, 24, 26],
                "visual_target_layer_ids": [9, 11, 13, 15, 17],
            },
        },
        capture_batch_size=1,
        max_length=100,
    )

    assert stats["target_feature_count"] == 5
    assert stats["stored_feature_count"] == 10
    assert stats["capture_layer_count"] == 10
    assert stats["raw_hidden_state_bytes"] == 100 * 10 * 3584 * 2
    assert stats["unpacked_capture_bytes"] == 100 * 10 * 3584 * 2
    assert stats["capture_peak_bytes_upper_bound"] == 100 * 10 * 3584 * 2


def test_preflight_preserves_legacy_feature_estimate():
    stats = estimate_feature_storage(
        total_tokens=10,
        draft_config={
            "hidden_size": 8,
            "dflash_config": {"target_layer_ids": [1, 2, 3, 4, 5]},
        },
    )

    assert stats["target_feature_count"] == 5
    assert stats["capture_layer_count"] == 5
    assert stats["raw_hidden_state_bytes"] == 10 * 5 * 8 * 2


def test_resume_preflight_budgets_only_corrupt_raw10_rows(tmp_path):
    import torch

    from specforge.hidden_state import (
        build_raw10_hidden_state_metadata,
        write_hidden_state_metadata,
    )

    capture_ids = list(range(10))
    config = {
        "hidden_size": 8,
        "num_target_layers": 28,
        "dflash_config": {
            "conditioning_type": "modality_specific",
            "projector_type": "separate_linear",
            "target_layer_ids": [5, 6, 7, 8, 9],
            "visual_target_layer_ids": [0, 1, 2, 3, 4],
            "text_target_layer_ids": [5, 6, 7, 8, 9],
        },
    }
    feature_root = tmp_path / "features"
    row_dir = feature_root / "rows_0-2000"
    row_dir.mkdir(parents=True)
    write_hidden_state_metadata(
        feature_root,
        build_raw10_hidden_state_metadata(
            capture_layer_ids=capture_ids,
            hidden_size=8,
        ),
    )
    for index, length in enumerate((10, 20, 30)):
        record = {
            "input_ids": torch.zeros(length, dtype=torch.int32),
            "loss_mask": torch.zeros(length, dtype=torch.float32),
            "position_ids": torch.zeros(3, length, dtype=torch.int32),
            "hidden_states": torch.zeros(length, 80, dtype=torch.bfloat16),
            "visual_token_mask": torch.zeros(length, dtype=torch.bool),
        }
        row_path = row_dir / f"data_{index}.ckpt"
        if index == 1:
            row_path.write_bytes(b"")
        else:
            torch.save(record, row_path)

    resume = estimate_resume_write_storage(
        sample_lengths=[10, 20, 30],
        draft_config=config,
        feature_root=feature_root,
        capture_ranks=2,
        io_threads=4,
        compress=False,
    )
    full_cache_budget = int(60 * 10 * 8 * 2 * 1.2)

    assert resume["resume_missing_records"] == 0
    assert resume["resume_repaired_records"] == 1
    assert resume["required_free_bytes_with_margin"] == int(
        2 * 20 * 10 * 8 * 2 * 1.2
    )
    assert resume["required_free_bytes_with_margin"] < full_cache_budget


def test_preflight_cli_imports_outside_checkout_with_specforge_path(tmp_path):
    repo_root = Path(__file__).resolve().parents[4]
    specforge_root = repo_root / "src" / "train_Dflash_SpecForge"
    script = specforge_root / "scripts" / "preflight_llava_caption.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(specforge_root)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--resume" in result.stdout
