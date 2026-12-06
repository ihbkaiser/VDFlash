"""Regression tests for fixed-trajectory paired DFlash distribution replay."""

from __future__ import annotations

import json
import inspect
from types import SimpleNamespace

import pytest
import torch

import src.infer.qwen25vl_dflash_compare as compare
from src.analyze.Validate_Sparrow_hypothesises import run_dflash_distribution_replay as replay


def test_distribution_replay_keeps_mask_queries_and_uses_fixed_target_tokens():
    prepare = getattr(compare, "_prepare_distribution_replay_inputs", None)
    assert callable(prepare), "fixed-trajectory replay input helper is missing"

    mask_token_id = 99
    draft_query_ids = torch.tensor([[10, mask_token_id, mask_token_id, mask_token_id]])
    full_proposal_ids = torch.tensor([[20, 21, 22]])

    verification_ids, accepted, valid_proposals = prepare(
        draft_query_ids,
        full_proposal_ids,
        [10, 20, 91, 92],
        answer_offset=0,
        mask_token_id=mask_token_id,
    )

    assert draft_query_ids.tolist() == [[10, mask_token_id, mask_token_id, mask_token_id]]
    assert verification_ids.tolist() == [[10, 20, 91, 92]]
    assert (accepted, valid_proposals) == (1, 3)


def test_distribution_replay_handles_final_short_target_suffix():
    prepare = getattr(compare, "_prepare_distribution_replay_inputs", None)
    assert callable(prepare), "fixed-trajectory replay input helper is missing"

    mask_token_id = 99
    draft_query_ids = torch.tensor([[10, mask_token_id, mask_token_id, mask_token_id]])
    full_proposal_ids = torch.tensor([[20, 21, 22]])

    verification_ids, accepted, valid_proposals = prepare(
        draft_query_ids,
        full_proposal_ids,
        [10, 20],
        answer_offset=0,
        mask_token_id=mask_token_id,
    )

    assert verification_ids.tolist() == [[10, 20, mask_token_id, mask_token_id]]
    assert (accepted, valid_proposals) == (1, 1)


def test_distribution_replay_accepts_v2_config_layer_contract(tmp_path):
    config_path = tmp_path / "sparrow-v2.json"
    config_path.write_text(
        json.dumps(
            {
                "dflash_config": {
                    "conditioning_type": "modality_specific",
                    "projector_type": "separate_linear",
                    "target_layer_ids": [18, 20, 22, 24, 26],
                    "text_target_layer_ids": [18, 20, 22, 24, 26],
                    "visual_target_layer_ids": [9, 11, 13, 15, 17],
                }
            }
        ),
        encoding="utf-8",
    )
    draft = SimpleNamespace(
        conditioning_type="modality_specific",
        projector_type="separate_linear",
        target_layer_ids=[18, 20, 22, 24, 26],
        text_target_layer_ids=[18, 20, 22, 24, 26],
        visual_target_layer_ids=[9, 11, 13, 15, 17],
    )

    contract = replay._validate_draft_layer_contract(draft, config_path)

    assert contract["conditioning_type"] == "modality_specific"
    assert contract["target_layer_ids"] == [18, 20, 22, 24, 26]
    assert contract["visual_target_layer_ids"] == [9, 11, 13, 15, 17]


def test_distribution_replay_rejects_checkpoint_layer_contract_mismatch(tmp_path):
    config_path = tmp_path / "balanced.json"
    config_path.write_text(
        json.dumps(
            {"dflash_config": {"target_layer_ids": [1, 9, 17, 25, 33]}}
        ),
        encoding="utf-8",
    )
    draft = SimpleNamespace(target_layer_ids=[18, 20, 22, 24, 26])

    try:
        replay._validate_draft_layer_contract(draft, config_path)
    except ValueError as exc:
        assert "target_layer_ids" in str(exc)
    else:
        raise AssertionError("replay accepted a checkpoint/config layer mismatch")


def test_distribution_replay_rejects_mixed_projection_checkpoint_metadata(tmp_path):
    config_path = tmp_path / "sparrow-v2.json"
    method = {
        "conditioning_type": "modality_specific",
        "projector_type": "separate_linear",
        "target_layer_ids": [18, 20, 22, 24, 26],
        "text_target_layer_ids": [18, 20, 22, 24, 26],
        "visual_target_layer_ids": [9, 11, 13, 15, 17],
    }
    config_path.write_text(json.dumps({"dflash_config": method}), encoding="utf-8")
    draft = SimpleNamespace(
        conditioning_type="modality_specific",
        projector_type="separate_linear",
        target_layer_ids=method["target_layer_ids"],
        text_target_layer_ids=method["text_target_layer_ids"],
        visual_target_layer_ids=method["visual_target_layer_ids"],
    )
    checkpoint_state = {
        "dflash_hidden_state_metadata": {
            **method,
            "visual_target_layer_ids": [9, 11, 13, 15, 16],
        }
    }

    try:
        replay._validate_draft_layer_contract(
            draft, config_path, checkpoint_state=checkpoint_state
        )
    except ValueError as exc:
        assert "visual_target_layer_ids" in str(exc)
    else:
        raise AssertionError("replay accepted checkpoint metadata from other layers")


def test_distribution_replay_rejects_checkpoint_target_revision_mismatch(tmp_path):
    config_path = tmp_path / "sparrow-v2.json"
    method = {
        "conditioning_type": "modality_specific",
        "projector_type": "separate_linear",
        "target_layer_ids": [18, 20, 22, 24, 26],
        "text_target_layer_ids": [18, 20, 22, 24, 26],
        "visual_target_layer_ids": [9, 11, 13, 15, 17],
    }
    config_path.write_text(json.dumps({"dflash_config": method}), encoding="utf-8")
    draft = SimpleNamespace(
        conditioning_type="modality_specific",
        projector_type="separate_linear",
        target_layer_ids=method["target_layer_ids"],
        text_target_layer_ids=method["text_target_layer_ids"],
        visual_target_layer_ids=method["visual_target_layer_ids"],
    )
    checkpoint_state = {
        "dflash_hidden_state_metadata": {
            **method,
            "feature_layout": "modality_specific_token_packed_v1",
            "target_model_revision": "revision-a",
        }
    }

    try:
        replay._validate_draft_layer_contract(
            draft,
            config_path,
            checkpoint_state=checkpoint_state,
            expected_target_model_revision="revision-b",
        )
    except ValueError as exc:
        assert "target_model_revision" in str(exc)
    else:
        raise AssertionError("replay accepted a checkpoint from another target revision")


def test_distribution_replay_rejects_target_fingerprint_mismatch(tmp_path):
    config_path = tmp_path / "sparrow-v2.json"
    method = {
        "conditioning_type": "modality_specific",
        "projector_type": "separate_linear",
        "target_layer_ids": [18, 20, 22, 24, 26],
        "text_target_layer_ids": [18, 20, 22, 24, 26],
        "visual_target_layer_ids": [9, 11, 13, 15, 17],
    }
    config_path.write_text(json.dumps({"dflash_config": method}), encoding="utf-8")
    draft = SimpleNamespace(
        conditioning_type="modality_specific",
        projector_type="separate_linear",
        target_layer_ids=method["target_layer_ids"],
        text_target_layer_ids=method["text_target_layer_ids"],
        visual_target_layer_ids=method["visual_target_layer_ids"],
    )
    checkpoint_state = {
        "dflash_hidden_state_metadata": {
            **method,
            "feature_layout": "modality_specific_token_packed_v1",
            "target_model_fingerprint": "trained-on-target-a",
        }
    }

    validator_parameters = inspect.signature(
        replay._validate_draft_layer_contract
    ).parameters
    assert "expected_target_model_fingerprint" in validator_parameters
    with pytest.raises(ValueError, match="target_model_fingerprint"):
        replay._validate_draft_layer_contract(
            draft,
            config_path,
            checkpoint_state=checkpoint_state,
            expected_target_model_fingerprint="runtime-target-b",
        )


def test_distribution_replay_hashes_the_same_training_state_file_as_checkpoint_loader(
    tmp_path,
):
    run_root = tmp_path / "run"
    step_dir = run_root / "sparrow-step12"
    step_dir.mkdir(parents=True)
    state_file = step_dir / "training_state.pt"
    state_file.write_bytes(b"cpu-only checkpoint fixture")
    latest = run_root / "sparrow-latest"
    latest.symlink_to(step_dir, target_is_directory=True)

    checkpoint_sha256 = getattr(replay, "_checkpoint_sha256", None)
    assert callable(checkpoint_sha256), "replay checkpoint fingerprint helper is missing"
    expected = replay._sha256(state_file)

    assert checkpoint_sha256(step_dir) == expected
    assert checkpoint_sha256(latest) == expected
    assert checkpoint_sha256(run_root) == expected

    resolve_checkpoint = getattr(replay, "_resolve_checkpoint_state", None)
    assert callable(resolve_checkpoint), "replay checkpoint path resolver is missing"
    resolved = resolve_checkpoint(latest)
    replacement_dir = run_root / "sparrow-step13"
    replacement_dir.mkdir()
    (replacement_dir / "training_state.pt").write_bytes(b"newer checkpoint")
    latest.unlink()
    latest.symlink_to(replacement_dir, target_is_directory=True)
    assert resolved == state_file.resolve()


def test_distribution_replay_normalizes_an_unpinned_target_revision(tmp_path):
    normalize_revision = getattr(replay, "_normalize_optional_revision", None)
    assert callable(normalize_revision), "optional revision normalization is missing"

    assert normalize_revision(None) is None
    assert normalize_revision("") is None
    assert normalize_revision("  ") is None
    assert normalize_revision(" revision-a ") == "revision-a"

    config_path = tmp_path / "replay.json"
    base = {
        "run_id": "revision-test",
        "manifest": "manifest.jsonl",
        "video_root": "videos",
        "calibration": "calibration.json",
        "cohort_selection": "cohort.json",
        "target_model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "target_model_path": "model",
        "checkpoint": "checkpoint",
        "output_dir": "output",
    }
    for value in (None, "", "  "):
        config_path.write_text(
            json.dumps({**base, "target_model_revision": value}), encoding="utf-8"
        )
        assert replay._load_config(config_path).target_model_revision is None


def test_validate_draft_layer_contract_accepts_portable_target_snapshot_and_rejects_modified(
    tmp_path,
):
    from specforge.training.provenance import model_source_identity

    snapshot_a = tmp_path / "snap_a"
    snapshot_b = tmp_path / "snap_b"
    for snap in (snapshot_a, snapshot_b):
        snap.mkdir()
        (snap / "config.json").write_text('{"model_type":"qwen2_5_vl"}', encoding="utf-8")
        (snap / "generation_config.json").write_text("{}", encoding="utf-8")
        (snap / "model.safetensors").write_bytes(b"weights-payload")

    saved_identity = model_source_identity(str(snapshot_a))
    config_path = tmp_path / "draft.json"
    method = {
        "conditioning_type": "modality_specific",
        "projector_type": "fixed_mean",
        "target_layer_ids": [26, 28, 30, 32, 34],
        "text_target_layer_ids": [26, 28, 30, 32, 34],
        "visual_target_layer_ids": [13, 15, 17, 19, 21],
    }
    config_path.write_text(json.dumps({"dflash_config": method}), encoding="utf-8")
    draft = SimpleNamespace(
        conditioning_type="modality_specific",
        projector_type="fixed_mean",
        target_layer_ids=method["target_layer_ids"],
        text_target_layer_ids=method["text_target_layer_ids"],
        visual_target_layer_ids=method["visual_target_layer_ids"],
    )
    checkpoint_state = {
        "dflash_hidden_state_metadata": {
            **method,
            "feature_layout": "modality_specific_token_packed_v1",
            "target_model_fingerprint": "remote-b200-fp",
        },
        "specforge_model_provenance": {"target_model": saved_identity},
    }

    contract = replay._validate_draft_layer_contract(
        draft,
        config_path,
        checkpoint_state=checkpoint_state,
        expected_target_model_fingerprint="local-fp",
        expected_target_model_path=snapshot_b,
    )
    assert contract["visual_target_layer_ids"] == [13, 15, 17, 19, 21]

    (snapshot_b / "config.json").write_text('{"model_type":"changed"}', encoding="utf-8")
    with pytest.raises(ValueError, match="target_model_fingerprint"):
        replay._validate_draft_layer_contract(
            draft,
            config_path,
            checkpoint_state=checkpoint_state,
            expected_target_model_fingerprint="local-fp",
            expected_target_model_path=snapshot_b,
        )
