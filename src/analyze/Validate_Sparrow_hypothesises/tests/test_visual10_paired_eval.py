import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval import (
    ModelVariant,
    _evaluate_sample_all_arms,
    build_arm_specs,
    build_records_for_budgets,
    parse_model_variant,
    _paired_full_cut_contrasts,
    _paired_model_contrasts,
    _recover_completed_sample_ids,
    _write_or_validate_run_contract,
)


def test_parse_model_variant_keeps_config_and_checkpoint_paths(tmp_path):
    config = tmp_path / "v2-config.json"
    checkpoint = tmp_path / "v2" / "training_state.pt"

    variant = parse_model_variant(f"V2:{config}:{checkpoint}")

    assert variant.name == "V2"
    assert variant.draft_config == config
    assert variant.checkpoint == checkpoint


def test_default_arms_cover_full_and_cut_for_each_model_variant():
    arms = build_arm_specs(None, variant_names=["B1", "E1", "E2", "V1", "V2"])

    assert [(arm.name, arm.model_key, arm.visual_retention) for arm in arms] == [
        ("B1_full", "B1", None),
        ("B1_cut", "B1", 0.0),
        ("E1_full", "E1", None),
        ("E1_cut", "E1", 0.0),
        ("E2_full", "E2", None),
        ("E2_cut", "E2", 0.0),
        ("V1_full", "V1", None),
        ("V1_cut", "V1", 0.0),
        ("V2_full", "V2", None),
        ("V2_cut", "V2", 0.0),
    ]


def test_arm_parser_accepts_named_dflash_variants():
    arms = build_arm_specs(
        [
            "V2_full:V2:full:temporal_spatial",
            "V2_cut:V2:0.0:temporal_spatial",
        ],
        variant_names=["V2"],
    )

    assert [arm.visual_retention for arm in arms] == [None, 0.0]


def test_vdc_record_builder_preserves_each_calibrated_budget(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"video_name": "video-1", "question": "Describe it", "answer": "A clip"})
        + "\n",
        encoding="utf-8",
    )
    calibration = tmp_path / "calibration.jsonl"
    calibration.write_text(
        "".join(
            json.dumps(
                {
                    "sample_id": "video-1",
                    "target_visual_tokens": budget,
                    "calibration_status": "ok",
                    "actual_visual_tokens": budget,
                    "candidate_settings": {
                        "frames": 8,
                        "min_pixels": 1024,
                        "max_pixels": 2048,
                    },
                    "video_path": str(tmp_path / "video.mp4"),
                }
            )
            + "\n"
            for budget in (400, 3000)
        ),
        encoding="utf-8",
    )

    records = build_records_for_budgets(
        dataset="vdc",
        manifest=manifest,
        calibration=calibration,
        budgets=[400, 3000],
    )

    assert [record["id"] for record in records] == ["video-1_400", "video-1_3000"]
    assert [record["visual_budget"] for record in records] == [400, 3000]
    assert [record["calibrated_visual_tokens"] for record in records] == [400, 3000]


def test_vdc_record_builder_rejects_partial_budget_coverage(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "".join(
            json.dumps({"video_name": f"video-{index}", "question": "Describe"})
            + "\n"
            for index in range(2)
        ),
        encoding="utf-8",
    )
    calibration = tmp_path / "calibration.jsonl"
    calibration.write_text(
        json.dumps(
            {
                "sample_id": "video-0",
                "target_visual_tokens": 400,
                "calibration_status": "ok",
                "actual_visual_tokens": 400,
                "candidate_settings": {"frames": 2, "min_pixels": 128, "max_pixels": 128},
                "video_path": str(tmp_path / "video-0.mp4"),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    try:
        build_records_for_budgets(
            dataset="vdc",
            manifest=manifest,
            calibration=calibration,
            budgets=[400],
        )
    except ValueError as exc:
        assert "coverage mismatch" in str(exc)
    else:
        raise AssertionError("partial VDC calibration coverage was accepted")


def test_resume_requires_the_same_saved_run_contract(tmp_path):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    contract = {"arms": ["V2_full", "V2_cut"], "budget": 25000}

    path = _write_or_validate_run_contract(output_dir, contract)
    assert json.loads(path.read_text(encoding="utf-8")) == contract
    assert _write_or_validate_run_contract(output_dir, contract) == path

    try:
        _write_or_validate_run_contract(
            output_dir,
            {"arms": ["V2_full", "V2_cut"], "budget": 13000},
        )
    except ValueError as exc:
        assert "different evaluation configuration" in str(exc)
    else:
        raise AssertionError("resume accepted a different evaluation contract")


def test_sample_resume_discards_partial_and_incomplete_jsonl_rows(tmp_path):
    samples = tmp_path / "samples.jsonl"
    samples.write_text(
        json.dumps({"id": "complete", "arms": {"V2_full": {}, "V2_cut": {}}})
        + "\n"
        + json.dumps({"id": "missing-arm", "arms": {"V2_full": {}}})
        + "\n"
        + '{"id":"interrupted","arms":',
        encoding="utf-8",
    )
    arms = build_arm_specs(None, variant_names=["V2"])

    completed = _recover_completed_sample_ids(samples, arms)

    assert completed == {"complete"}
    assert [json.loads(line)["id"] for line in samples.read_text().splitlines()] == [
        "complete"
    ]


def test_paired_cut_contrast_bootstraps_video_level_deltas():
    arms = build_arm_specs(None, variant_names=["V2"])
    rows = [
        {
            "sample_id": "video-a",
            "arms": {
                "V2_full": {"tau_effective": 2.0, "esr": 1.2, "dsr": 1.1, "parity": True},
                "V2_cut": {"tau_effective": 3.0, "esr": 1.3, "dsr": 1.2, "parity": True},
            },
        },
        {
            "sample_id": "video-b",
            "arms": {
                "V2_full": {"tau_effective": 4.0, "esr": 1.0, "dsr": 0.9, "parity": True},
                "V2_cut": {"tau_effective": 3.0, "esr": 1.2, "dsr": 1.0, "parity": True},
            },
        },
    ]

    contrast = _paired_full_cut_contrasts(rows, arms, seed=10)["V2"]

    assert contrast["tau_effective_cut_minus_full"]["n"] == 2
    assert contrast["tau_effective_cut_minus_full"]["mean"] == 0.0
    assert contrast["tau_effective_cut_minus_full"]["ci95_low"] == -1.0
    assert contrast["tau_effective_cut_minus_full"]["ci95_high"] == 1.0


def test_paired_model_contrast_reports_primary_cut_delta():
    arms = build_arm_specs(None, variant_names=["V1", "V2"])
    rows = [
        {
            "sample_id": "video-a",
            "arms": {
                "V1_cut": {"tau_effective": 2.0, "esr": 1.0, "dsr": 0.9, "parity": True},
                "V2_cut": {"tau_effective": 3.0, "esr": 1.2, "dsr": 1.1, "parity": True},
                "V1_full": {"tau_effective": 4.0, "esr": 1.1, "dsr": 1.0, "parity": True},
                "V2_full": {"tau_effective": 4.5, "esr": 1.3, "dsr": 1.1, "parity": True},
            },
        }
    ]

    contrasts = _paired_model_contrasts(rows, arms, seed=10)

    assert contrasts["V2_cut_minus_V1_cut"][
        "tau_effective_left_minus_right"
    ]["mean"] == 1.0
    assert contrasts["V2_cut_minus_V1_cut"][
        "tau_effective_left_minus_right"
    ]["n"] == 1


def test_paired_model_contrast_reports_e2_vs_e1_cut_delta():
    arms = build_arm_specs(None, variant_names=["E1", "E2"])
    rows = [{
        "sample_id": "video-a",
        "arms": {
            "E1_cut": {"tau_effective": 2.0, "esr": 1.0, "dsr": 0.9, "parity": True},
            "E2_cut": {"tau_effective": 3.0, "esr": 1.2, "dsr": 1.1, "parity": True},
            "E1_full": {"tau_effective": 4.0, "esr": 1.1, "dsr": 1.0, "parity": True},
            "E2_full": {"tau_effective": 4.5, "esr": 1.3, "dsr": 1.1, "parity": True},
        },
    }]

    contrasts = _paired_model_contrasts(rows, arms, seed=10)

    assert contrasts["E2_cut_minus_E1_cut"][
        "tau_effective_left_minus_right"
    ]["mean"] == 1.0


def test_paired_model_contrast_excludes_greedy_parity_mismatches():
    arms = build_arm_specs(None, variant_names=["E1", "E2"])
    rows = [
        {
            "arms": {
                "E1_cut": {"tau_effective": 2.0, "parity": True},
                "E2_cut": {"tau_effective": 4.0, "parity": True},
            }
        },
        {
            "arms": {
                "E1_cut": {"tau_effective": 2.0, "parity": True},
                "E2_cut": {"tau_effective": 100.0, "parity": False},
            }
        },
    ]

    contrast = _paired_model_contrasts(rows, arms, seed=10)[
        "E2_cut_minus_E1_cut"]["tau_effective_left_minus_right"]

    assert contrast["n"] == 1
    assert contrast["mean"] == 2.0


def test_paired_tau_contrast_excludes_samples_without_valid_rounds():
    arms = build_arm_specs(None, variant_names=["V1", "V2"])
    rows = [
        {
            "arms": {
                "V1_cut": {"tau_effective": None, "parity": True},
                "V2_cut": {"tau_effective": 4.0, "parity": True},
            }
        }
    ]

    contrast = _paired_model_contrasts(rows, arms, seed=10)[
        "V2_cut_minus_V1_cut"]["tau_effective_left_minus_right"]

    assert contrast["n"] == 0


def test_sample_tau_uses_only_full_nonterminal_acceptance_rounds():
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "answer"

    class _Draft:
        last_speculative_metrics = {
            "accepted_draft_tokens_per_round": [6, 1],
            "full_accepted_draft_tokens_per_round": [6, 1],
            "proposal_capacity_per_round": [15, 1],
            "effective_tokens_per_round": [7, 1],
            "valid_acceptance_rounds": [True, False],
            "speculative_total_time_s": 0.2,
            "speculative_decode_time_s": 0.1,
        }

        def spec_generate(self, *_args, **_kwargs):
            return torch.tensor([[1, 99, 42, 43]])

    adapter = SimpleNamespace(
        model=object(),
        processor=SimpleNamespace(tokenizer=_Tokenizer()),
        visual_token_ids=[{99}],
    )
    arms = build_arm_specs(None, variant_names=["V2"])
    prompt = torch.tensor([[1, 99]])

    with (
        patch(
            "src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval._prepare_inputs",
            return_value=(prompt, torch.ones_like(prompt), torch.arange(2).unsqueeze(0), {}),
        ),
        patch(
            "src.infer.qwen25vl_dflash_compare._target_greedy",
            return_value=(
                torch.tensor([[1, 99, 42, 43]]),
                {"prefill_s": 0.1, "decode_s": 0.1, "end_to_end_s": 0.2},
            ),
        ),
    ):
        row = _evaluate_sample_all_arms(
            adapter=adapter,
            drafts={"V2": _Draft()},
            arms=arms,
            record={
                "id": "video-1",
                "sample_id": "video-1",
                "messages": [{"content": [{"video": "video.mp4"}]}],
            },
            device=torch.device("cpu"),
            max_new_tokens=2,
            stop_ids=[],
        )

    result = row["arms"]["V2_full"]
    assert result["rounds"] == 1
    assert result["accepted_draft_tokens"] == 6
    assert result["tau_effective"] == 7.0


def test_variant_draft_materialization_rejects_wrong_target_before_model_load(tmp_path):
    from specforge.training.provenance import model_source_identity
    from src.analyze.Validate_Sparrow_hypothesises import run_visual10_paired_eval as paired_eval

    target_a = tmp_path / "target-a"
    target_b = tmp_path / "target-b"
    target_a.mkdir()
    target_b.mkdir()
    (target_a / "config.json").write_text("{}", encoding="utf-8")
    (target_b / "config.json").write_text("{}", encoding="utf-8")
    draft_config = (
        paired_eval.WORKSPACE_ROOT
        / "src/Dflash_sparrow/configs/qwen2.5-vl-7b-sparrow-v2.json"
    )
    with draft_config.open(encoding="utf-8") as reader:
        config = json.load(reader)
    checkpoint = tmp_path / "training_state.pt"
    torch.save(
        {
            "draft_state_dict": {},
            "dflash_block_size": config["block_size"],
            "dflash_hidden_state_metadata": {
                "conditioning_type": "modality_specific",
                "projector_type": "separate_linear",
                "target_layer_ids": config["dflash_config"]["text_target_layer_ids"],
                "text_target_layer_ids": config["dflash_config"]["text_target_layer_ids"],
                "visual_target_layer_ids": config["dflash_config"]["visual_target_layer_ids"],
                "feature_layout": "modality_specific_token_packed_v1",
                "target_model_revision": "revision-a",
            },
            "specforge_model_provenance": (
                ("target_model", model_source_identity(str(target_a))),
                ("target_revision", "revision-a"),
            ),
        },
        checkpoint,
    )

    materialize = getattr(paired_eval, "_materialize_variant_draft", None)
    assert callable(materialize), "evaluation must materialize through target provenance validation"
    with pytest.raises(ValueError, match="target model identity mismatch"):
        materialize(
            ModelVariant("V2", draft_config, checkpoint),
            target_model_path=str(target_b),
            target_model_revision="revision-a",
        )


def test_run_contract_tracks_resolved_target_revision_and_local_snapshot(tmp_path):
    from src.analyze.Validate_Sparrow_hypothesises import run_visual10_paired_eval as paired_eval

    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text("{}", encoding="utf-8")
    weights = target / "model.safetensors"
    weights.write_bytes(b"weights-v1")

    target_contract = paired_eval._target_model_contract(
        target_model_path=str(target),
        requested_revision="main",
        resolved_revision="revision-a",
    )
    assert target_contract["target_model_requested_revision"] == "main"
    assert target_contract["target_model_revision"] == "revision-a"
    assert target_contract["target_model_fingerprint"]
    contract = {
        "schema_version": paired_eval.RUN_CONTRACT_SCHEMA_VERSION,
        **target_contract,
    }
    output_dir = tmp_path / "eval"
    paired_eval._write_or_validate_run_contract(output_dir, contract)

    with pytest.raises(ValueError, match="different evaluation configuration"):
        paired_eval._write_or_validate_run_contract(
            output_dir,
            {
                "schema_version": paired_eval.RUN_CONTRACT_SCHEMA_VERSION,
                **paired_eval._target_model_contract(
                    target_model_path=str(target),
                    requested_revision="main",
                    resolved_revision="revision-b",
                ),
            },
        )

    # A changed file size is observable even on filesystems with coarse mtime
    # resolution, without hashing an entire multi-GB target at launch.
    weights.write_bytes(b"weights-version-two")
    changed_snapshot = paired_eval._target_model_contract(
        target_model_path=str(target),
        requested_revision="main",
        resolved_revision="revision-a",
    )
    assert changed_snapshot["target_model_fingerprint"] != target_contract[
        "target_model_fingerprint"
    ]


def test_eval_main_passes_loaded_target_identity_to_draft_materializer(
    tmp_path, monkeypatch
):
    from src.analyze.Validate_Sparrow_hypothesises import run_visual10_paired_eval as paired_eval

    target_model = tmp_path / "target-model"
    target_model.mkdir()
    (target_model / "config.json").write_text("{}", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("{}\n", encoding="utf-8")
    target_config = tmp_path / "target.json"
    target_config.write_text(
        json.dumps({"target_model": str(target_model)}), encoding="utf-8"
    )
    draft_config = tmp_path / "draft.json"
    draft_config.write_text("{}", encoding="utf-8")
    checkpoint = tmp_path / "training_state.pt"
    checkpoint.write_bytes(b"state-placeholder")
    output_dir = tmp_path / "output"
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_visual10_paired_eval.py",
            "--dataset",
            "videochair",
            "--manifest",
            str(manifest),
            "--target-config",
            str(target_config),
            "--model-variant",
            f"V2:{draft_config}:{checkpoint}",
            "--device",
            "cpu",
            "--max-new-tokens",
            "2",
            "--warmup-samples",
            "0",
            "--output-dir",
            str(output_dir),
        ],
    )
    monkeypatch.setattr(
        paired_eval,
        "build_records_for_budgets",
        lambda **_kwargs: [{"id": "video-1", "sample_id": "video-1"}],
    )
    adapter = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(_commit_hash="revision-a")),
        config=SimpleNamespace(_commit_hash="revision-a"),
        requested_model=str(target_model),
        freeze=lambda: None,
    )

    class _StopAfterMaterialize(Exception):
        pass

    observed = {}

    def stop_after_materialize(_state, _config_path, **kwargs):
        observed.update(kwargs)
        raise _StopAfterMaterialize

    monkeypatch.setitem(
        sys.modules,
        "src.train_VLM.fa_backend",
        SimpleNamespace(apply_attn_implementation=lambda *_args, **_kwargs: None),
    )
    with (
        patch(
            "src.train_VLM.target.Qwen25VLTargetAdapter.from_pretrained",
            return_value=adapter,
        ),
        patch("specforge.export.checkpoint_io.resolve_training_state", return_value={}),
        patch(
            "specforge.export.checkpoint_io.materialize_draft",
            side_effect=stop_after_materialize,
        ),
        pytest.raises(_StopAfterMaterialize),
    ):
        paired_eval.main()

    assert observed == {
        "target_model_path": str(target_model),
        "target_model_revision": "revision-a",
    }
