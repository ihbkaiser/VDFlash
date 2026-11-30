import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from specforge.hidden_state import (
    HIDDEN_STATE_METADATA_FILENAME,
    build_hidden_state_metadata,
    load_hidden_state_metadata,
    parse_target_layer_ids,
    resolve_dflash_config,
    validate_hidden_state_metadata,
    write_hidden_state_metadata,
)


def test_parse_target_layer_ids_accepts_an_ordered_five_layer_list():
    assert parse_target_layer_ids("2, 8, 16, 24, 32") == (2, 8, 16, 24, 32)


@pytest.mark.parametrize(
    "value, message",
    [
        ("1,2,3,4", "exactly 5"),
        ("1,2,3,4,4", "unique"),
        ("1,2,-3,4,5", "non-negative"),
        ("1,2,3,4,35", "valid target decoder"),
    ],
)
def test_parse_target_layer_ids_rejects_invalid_layer_lists(value, message):
    kwargs = {"num_target_layers": 36} if "35" in value else {}
    with pytest.raises(ValueError, match=message):
        parse_target_layer_ids(value, **kwargs)


def test_resolve_dflash_config_preserves_default_and_materializes_override(tmp_path):
    source = tmp_path / "draft.json"
    resolved = tmp_path / "phase2-draft.json"
    source.write_text(
        json.dumps(
            {
                "architectures": ["DFlashDraftModel"],
                "hidden_size": 2048,
                "num_target_layers": 36,
                "dflash_config": {"target_layer_ids": [1, 9, 17, 25, 33]},
            }
        ),
        encoding="utf-8",
    )

    payload = resolve_dflash_config(
        source,
        resolved,
        target_layer_ids="2,8,16,24,32",
        phase="phase2",
    )

    assert payload["dflash_config"]["target_layer_ids"] == [2, 8, 16, 24, 32]
    assert json.loads(resolved.read_text(encoding="utf-8")) == payload
    assert resolve_dflash_config(source, tmp_path / "default.json")[
        "dflash_config"
    ]["target_layer_ids"] == [1, 9, 17, 25, 33]


def test_resolve_dflash_config_resizes_draft_but_keeps_five_target_inputs(tmp_path):
    source = tmp_path / "draft.json"
    resolved = tmp_path / "depth3-draft.json"
    source.write_text(
        json.dumps(
            {
                "architectures": ["DFlashDraftModel"],
                "layer_types": ["full_attention"] * 5,
                "num_hidden_layers": 5,
                "num_target_layers": 36,
                "dflash_config": {"target_layer_ids": [1, 9, 17, 25, 33]},
            }
        ),
        encoding="utf-8",
    )

    payload = resolve_dflash_config(
        source,
        resolved,
        draft_num_hidden_layers=3,
        phase="phase1",
    )

    assert payload["num_hidden_layers"] == 3
    assert payload["layer_types"] == ["full_attention"] * 3
    assert payload["dflash_config"]["target_layer_ids"] == [1, 9, 17, 25, 33]
    assert json.loads(source.read_text(encoding="utf-8"))["num_hidden_layers"] == 5


def test_hidden_state_metadata_round_trips_and_detects_layer_mismatch(tmp_path):
    metadata = build_hidden_state_metadata(
        target_layer_ids=[1, 9, 17, 25, 33],
        hidden_size=2048,
        phase="phase1",
        target_model="qwen25-vl-3b",
        dtype="bfloat16",
    )
    write_hidden_state_metadata(tmp_path, metadata)

    assert (tmp_path / HIDDEN_STATE_METADATA_FILENAME).is_file()
    assert load_hidden_state_metadata(tmp_path) == metadata
    validate_hidden_state_metadata(
        tmp_path,
        target_layer_ids=[1, 9, 17, 25, 33],
        hidden_size=2048,
        expected_phase="phase1",
    )
    with pytest.raises(ValueError, match="target_layer_ids"):
        validate_hidden_state_metadata(
            tmp_path,
            target_layer_ids=[2, 8, 16, 24, 32],
            hidden_size=2048,
        )


def test_mixed_hidden_state_metadata_fingerprints_layout_and_manifest(tmp_path):
    from specforge.hidden_state import (
        build_modality_hidden_state_metadata,
        validate_modality_hidden_state_metadata,
    )

    visual_ids = [9, 11, 13, 15, 17]
    text_ids = [18, 20, 22, 24, 26]
    metadata = build_modality_hidden_state_metadata(
        visual_target_layer_ids=visual_ids,
        text_target_layer_ids=text_ids,
        hidden_size=3584,
        phase="phase2",
        target_model="Qwen/Qwen2.5-VL-7B-Instruct",
        target_model_revision="revision-a",
        manifest_sha256="manifest-a",
        preprocessing_fingerprint="processor-a",
        processor_asset_fingerprint="assets-a",
        max_length=3072,
        dtype="bfloat16",
    )
    write_hidden_state_metadata(tmp_path, metadata)

    assert metadata["conditioning_type"] == "modality_specific"
    assert metadata["target_layer_ids"] == text_ids
    assert metadata["capture_layer_ids"] == visual_ids + text_ids
    assert metadata["feature_dim"] == 5 * 3584
    assert metadata["capture_feature_dim"] == 10 * 3584
    assert validate_modality_hidden_state_metadata(
        tmp_path,
        visual_target_layer_ids=visual_ids,
        text_target_layer_ids=text_ids,
        hidden_size=3584,
        expected_phase="phase2",
        expected_target_model_revision="revision-a",
        expected_manifest_sha256="manifest-a",
        expected_preprocessing_fingerprint="processor-a",
        expected_processor_asset_fingerprint="assets-a",
        expected_max_length=3072,
    )["cache_fingerprint"] == metadata["cache_fingerprint"]

    with pytest.raises(ValueError, match="target_model"):
        validate_modality_hidden_state_metadata(
            tmp_path,
            visual_target_layer_ids=visual_ids,
            text_target_layer_ids=text_ids,
            expected_target_model="another/model-snapshot",
        )

    with pytest.raises(ValueError, match="manifest_sha256"):
        validate_modality_hidden_state_metadata(
            tmp_path,
            visual_target_layer_ids=visual_ids,
            text_target_layer_ids=text_ids,
            hidden_size=3584,
            expected_manifest_sha256="manifest-b",
        )

    with pytest.raises(ValueError, match="processor_asset_fingerprint"):
        validate_modality_hidden_state_metadata(
            tmp_path,
            visual_target_layer_ids=visual_ids,
            text_target_layer_ids=text_ids,
            expected_processor_asset_fingerprint="assets-b",
        )


def test_raw10_hidden_state_metadata_can_be_reused_for_other_layer_partitions(tmp_path):
    from specforge.hidden_state import (
        build_raw10_hidden_state_metadata,
        validate_modality_hidden_state_metadata,
    )

    capture_ids = [9, 11, 13, 15, 17, 18, 20, 22, 24, 26]
    metadata = build_raw10_hidden_state_metadata(
        capture_layer_ids=capture_ids,
        hidden_size=3584,
        phase="phase2",
        target_model="Qwen/Qwen2.5-VL-7B-Instruct",
        target_model_revision="revision-a",
        manifest_sha256="manifest-a",
        preprocessing_fingerprint="processor-a",
        processor_asset_fingerprint="assets-a",
        max_length=3072,
        dtype="bfloat16",
    )
    write_hidden_state_metadata(tmp_path, metadata)

    assert metadata["feature_layout"] == "raw10_layer_major_v1"
    assert metadata["capture_layer_ids"] == capture_ids
    assert metadata["feature_dim"] == 10 * 3584
    assert metadata["train_feature_dim"] == 5 * 3584
    assert "visual_target_layer_ids" not in metadata
    alternate_visual = [9, 11, 13, 18, 20]
    alternate_text = [15, 17, 22, 24, 26]
    checked = validate_modality_hidden_state_metadata(
        tmp_path,
        visual_target_layer_ids=alternate_visual,
        text_target_layer_ids=alternate_text,
        hidden_size=3584,
        expected_phase="phase2",
        expected_target_model_revision="revision-a",
        expected_manifest_sha256="manifest-a",
        expected_preprocessing_fingerprint="processor-a",
        expected_processor_asset_fingerprint="assets-a",
        expected_max_length=3072,
    )
    assert checked["cache_fingerprint"] == metadata["cache_fingerprint"]

    with pytest.raises(ValueError, match="capture_layer_ids"):
        validate_modality_hidden_state_metadata(
            tmp_path,
            visual_target_layer_ids=[1, 3, 5, 7, 9],
            text_target_layer_ids=[11, 13, 15, 17, 18],
            hidden_size=3584,
        )


def test_raw10_metadata_rejects_non_bfloat16_storage():
    from specforge.hidden_state import build_raw10_hidden_state_metadata

    with pytest.raises(ValueError, match="bfloat16"):
        build_raw10_hidden_state_metadata(
            capture_layer_ids=[9, 11, 13, 15, 17, 18, 20, 22, 24, 26],
            hidden_size=3584,
            dtype="float16",
        )


def test_target_fingerprint_resolves_symlinks_to_the_same_snapshot(tmp_path):
    from specforge.hidden_state import (
        build_modality_hidden_state_metadata,
        target_model_fingerprint,
        validate_modality_hidden_state_metadata,
    )

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"weights")
    alias = tmp_path / "snapshot-alias"
    alias.symlink_to(snapshot, target_is_directory=True)

    assert target_model_fingerprint(alias) == target_model_fingerprint(snapshot)

    visual_ids = [9, 11, 13, 15, 17]
    text_ids = [18, 20, 22, 24, 26]
    metadata = build_modality_hidden_state_metadata(
        visual_target_layer_ids=visual_ids,
        text_target_layer_ids=text_ids,
        hidden_size=8,
        target_model=str(alias),
    )
    write_hidden_state_metadata(tmp_path / "alias-cache", metadata)
    validate_modality_hidden_state_metadata(
        tmp_path / "alias-cache",
        visual_target_layer_ids=visual_ids,
        text_target_layer_ids=text_ids,
        hidden_size=8,
        expected_target_model=str(snapshot),
    )


def test_mixed_hidden_state_metadata_rejects_homogeneous_cache(tmp_path):
    from specforge.hidden_state import validate_modality_hidden_state_metadata

    legacy = build_hidden_state_metadata(
        target_layer_ids=[9, 11, 13, 15, 17],
        hidden_size=3584,
        phase="phase2",
        expected_count=5,
    )
    write_hidden_state_metadata(tmp_path, legacy)

    with pytest.raises(ValueError, match="modality_specific"):
        validate_modality_hidden_state_metadata(
            tmp_path,
            visual_target_layer_ids=[9, 11, 13, 15, 17],
            text_target_layer_ids=[18, 20, 22, 24, 26],
            hidden_size=3584,
        )


def test_dflash_resume_contract_contains_self_describing_hidden_state_metadata():
    from specforge.algorithms.dflash.providers import resume_contract

    draft_model = SimpleNamespace(
        target_layer_ids=[1, 9, 17, 25, 33],
        config=SimpleNamespace(hidden_size=2048, dtype="bfloat16"),
    )
    training_model = SimpleNamespace(
        block_size=16,
        mask_token_id=151669,
        attention_backend="eager",
        num_anchors=512,
        loss_decay_gamma=7.0,
        loss_type="cross_entropy",
        dpace_alpha=0.0,
    )
    config = SimpleNamespace(
        data=SimpleNamespace(hidden_state_phase="phase2"),
        model=SimpleNamespace(target_model_path="qwen25-vl-3b"),
    )

    metadata = resume_contract(config, draft_model, training_model)[
        "dflash_hidden_state_metadata"
    ]

    assert metadata["target_layer_ids"] == (1, 9, 17, 25, 33)
    assert metadata["feature_dim"] == 5 * 2048
    assert metadata["phase"] == "phase2"


def test_modality_specific_resume_contract_records_projection_and_cache(tmp_path):
    from specforge.hidden_state import (
        build_modality_hidden_state_metadata,
        write_hidden_state_metadata,
    )
    from specforge.algorithms.dflash.providers import resume_contract

    visual_ids = [9, 11, 13, 15, 17]
    text_ids = [18, 20, 22, 24, 26]
    metadata = build_modality_hidden_state_metadata(
        visual_target_layer_ids=visual_ids,
        text_target_layer_ids=text_ids,
        hidden_size=8,
        phase="phase2",
        target_model="target-model",
        target_model_revision="revision-a",
        manifest_sha256="manifest",
    )
    write_hidden_state_metadata(tmp_path, metadata)
    draft_model = SimpleNamespace(
        target_layer_ids=text_ids,
        config=SimpleNamespace(
            hidden_size=8,
            dtype="bfloat16",
            num_hidden_layers=3,
            dflash_config={
                "conditioning_type": "modality_specific",
                "projector_type": "separate_linear",
                "target_layer_ids": text_ids,
                "visual_target_layer_ids": visual_ids,
                "text_target_layer_ids": text_ids,
            },
        ),
    )
    training_model = SimpleNamespace(
        block_size=16,
        mask_token_id=151669,
        attention_backend="eager",
        num_anchors=512,
        loss_decay_gamma=7.0,
        loss_type="cross_entropy",
        dpace_alpha=0.0,
    )
    config = SimpleNamespace(
        data=SimpleNamespace(
            hidden_state_phase="phase2",
            hidden_states_path=str(tmp_path),
        ),
        model=SimpleNamespace(target_model_path="qwen25-vl-7b"),
    )

    contract = resume_contract(config, draft_model, training_model)

    assert contract["dflash_conditioning_type"] == "modality_specific"
    assert contract["dflash_projector_type"] == "separate_linear"
    assert contract["dflash_visual_target_layer_ids"] == tuple(visual_ids)
    assert contract["dflash_text_target_layer_ids"] == tuple(text_ids)
    assert contract["dflash_cache_fingerprint"] == metadata["cache_fingerprint"]
    assert contract["dflash_hidden_state_metadata"]["target_model"] == "target-model"
    assert contract["dflash_hidden_state_metadata"]["target_model_revision"] == "revision-a"
    assert (
        contract["dflash_hidden_state_metadata"]["target_model_fingerprint"]
        == metadata["target_model_fingerprint"]
    )


def test_phase_launchers_expose_independent_layer_overrides():
    root = Path(__file__).parents[1]
    phase1 = (root / "train_qwen25vl_dflash_sharegpt_68k.sh").read_text()
    phase2 = (root / "train_qwen25vl_dflash_llava_68k.sh").read_text()

    assert "SPECFORGE_PHASE1_TARGET_LAYER_IDS" in phase1
    assert "SPECFORGE_PHASE2_TARGET_LAYER_IDS" in phase2
    assert "resolve_dflash_config.py" in phase1
    assert "resolve_dflash_config.py" in phase2


def test_dflash_warm_start_resets_projection_when_layer_semantics_change(tmp_path):
    import torch

    from specforge.training.model_loading import warm_start_draft_model

    class Draft(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(10, 2)
            self.block = torch.nn.Linear(2, 2)

    source = Draft()
    destination = Draft()
    with torch.no_grad():
        source.fc.weight.fill_(7.0)
        source.fc.bias.fill_(7.0)
        source.block.weight.fill_(9.0)
        source.block.bias.fill_(9.0)

    checkpoint = tmp_path / "training_state.pt"
    torch.save(
        {
            "strategy": "dflash",
            "draft_state_dict": source.state_dict(),
            "dflash_hidden_state_metadata": {
                "target_layer_ids": (1, 9, 17, 25, 33),
                "hidden_size": 2,
                "feature_dim": 10,
                "phase": "phase1",
            },
        },
        checkpoint,
    )

    report = warm_start_draft_model(
        destination,
        str(checkpoint),
        draft_config=SimpleNamespace(
            dflash_config={"target_layer_ids": [2, 8, 16, 24, 32]}
        ),
        strategy="dflash",
        warm_start_mode="auto",
    )

    assert torch.equal(destination.block.weight, source.block.weight)
    assert not torch.equal(destination.fc.weight, source.fc.weight)
    assert set(report.reset_keys) == {"fc.weight", "fc.bias"}


def test_phase1_shared_projection_initializes_both_v2_projectors(tmp_path):
    import torch

    from specforge.training.model_loading import warm_start_draft_model

    class Phase1Draft(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(10, 2, bias=False)
            self.block = torch.nn.Linear(2, 2, bias=False)

    class SparrowV2Draft(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual_proj = torch.nn.Linear(10, 2, bias=False)
            self.text_proj = torch.nn.Linear(10, 2, bias=False)
            self.block = torch.nn.Linear(2, 2, bias=False)

    source = Phase1Draft()
    destination = SparrowV2Draft()
    with torch.no_grad():
        source.fc.weight.copy_(torch.arange(20, dtype=torch.float32).reshape(2, 10))
        source.block.weight.fill_(7.0)
    checkpoint = tmp_path / "training_state.pt"
    text_ids = [18, 20, 22, 24, 26]
    torch.save(
        {
            "strategy": "dflash",
            "draft_state_dict": source.state_dict(),
            "dflash_hidden_state_metadata": {
                "target_layer_ids": text_ids,
                "hidden_size": 2,
                "feature_dim": 10,
                "phase": "phase1",
            },
        },
        checkpoint,
    )

    warm_start_draft_model(
        destination,
        str(checkpoint),
        draft_config=SimpleNamespace(
            dflash_config={
                "conditioning_type": "modality_specific",
                "projector_type": "separate_linear",
                "target_layer_ids": text_ids,
                "text_target_layer_ids": text_ids,
                "visual_target_layer_ids": [9, 11, 13, 15, 17],
            }
        ),
        strategy="dflash",
        warm_start_mode="auto",
    )

    assert torch.equal(destination.visual_proj.weight, source.fc.weight)
    assert torch.equal(destination.text_proj.weight, source.fc.weight)
    assert destination.visual_proj.weight.data_ptr() != destination.text_proj.weight.data_ptr()
    assert torch.equal(destination.block.weight, source.block.weight)


def test_sparrow_warm_start_rejects_phase2_or_wrong_target_checkpoint(tmp_path):
    import torch

    from specforge.training.model_loading import warm_start_draft_model

    class Draft(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(10, 2, bias=False)
            self.block = torch.nn.Linear(2, 2, bias=False)

    source = Draft()
    checkpoint = tmp_path / "training_state.pt"
    torch.save(
        {
            "strategy": "dflash",
            "draft_state_dict": source.state_dict(),
            "dflash_hidden_state_metadata": {
                "target_layer_ids": [18, 20, 22, 24, 26],
                "hidden_size": 2,
                "feature_dim": 10,
                "phase": "phase2",
            },
            "dflash_block_size": 16,
            "specforge_model_provenance": (
                ("target_model", ("reference", "model-a")),
                ("target_revision", "revision-a"),
            ),
        },
        checkpoint,
    )

    with pytest.raises(ValueError, match="Phase 1"):
        warm_start_draft_model(
            Draft(),
            str(checkpoint),
            draft_config=SimpleNamespace(
                dflash_config={"target_layer_ids": [18, 20, 22, 24, 26]}
            ),
            strategy="dflash",
            warm_start_mode="auto",
            expected_source_phase="phase1",
            expected_target_provenance={
                "target_model": ("reference", "model-a"),
                "target_revision": "revision-a",
            },
            expected_block_size=16,
        )


def test_sparrow_warm_start_checks_target_revision_and_block_size(tmp_path):
    import torch

    from specforge.training.model_loading import warm_start_draft_model

    class Draft(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(10, 2, bias=False)
            self.block = torch.nn.Linear(2, 2, bias=False)

    checkpoint = tmp_path / "training_state.pt"
    torch.save(
        {
            "strategy": "dflash",
            "draft_state_dict": Draft().state_dict(),
            "dflash_hidden_state_metadata": {
                "target_layer_ids": [18, 20, 22, 24, 26],
                "hidden_size": 2,
                "feature_dim": 10,
                "phase": "phase1",
            },
            "dflash_block_size": 16,
            "specforge_model_provenance": (
                ("target_model", ("reference", "model-a")),
                ("target_revision", "revision-a"),
            ),
        },
        checkpoint,
    )
    config = SimpleNamespace(
        dflash_config={"target_layer_ids": [18, 20, 22, 24, 26]}
    )
    expected_provenance = {
        "target_model": ("reference", "model-a"),
        "target_revision": "revision-b",
    }

    with pytest.raises(ValueError, match="target_revision"):
        warm_start_draft_model(
            Draft(),
            str(checkpoint),
            draft_config=config,
            strategy="dflash",
            warm_start_mode="auto",
            expected_source_phase="phase1",
            expected_target_provenance=expected_provenance,
            expected_block_size=16,
        )
    with pytest.raises(ValueError, match="block_size"):
        warm_start_draft_model(
            Draft(),
            str(checkpoint),
            draft_config=config,
            strategy="dflash",
            warm_start_mode="auto",
            expected_source_phase="phase1",
            expected_target_provenance={
                "target_model": ("reference", "model-a"),
                "target_revision": "revision-a",
            },
            expected_block_size=32,
        )


def test_sparrow_warm_start_rejects_changed_text_layer_contract(tmp_path):
    import torch

    from specforge.training.model_loading import warm_start_draft_model

    class Draft(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(10, 2, bias=False)
            self.block = torch.nn.Linear(2, 2, bias=False)

    text_ids = [18, 20, 22, 24, 26]
    checkpoint = tmp_path / "training_state.pt"
    torch.save(
        {
            "strategy": "dflash",
            "draft_state_dict": Draft().state_dict(),
            "dflash_hidden_state_metadata": {
                "target_layer_ids": text_ids,
                "hidden_size": 2,
                "feature_dim": 10,
                "phase": "phase1",
            },
        },
        checkpoint,
    )

    with pytest.raises(ValueError, match="Sparrow warm-start text target layers"):
        warm_start_draft_model(
            Draft(),
            str(checkpoint),
            draft_config=SimpleNamespace(
                dflash_config={
                    "conditioning_type": "modality_specific",
                    "projector_type": "separate_linear",
                    "target_layer_ids": [17, 19, 23, 25, 27],
                }
            ),
            strategy="dflash",
            warm_start_mode="auto",
        )


def test_dflash_model_provider_binds_sparrow_warm_start_provenance():
    from unittest.mock import patch

    from specforge.algorithms.model_providers import _warm_start

    cfg = SimpleNamespace(
        training=SimpleNamespace(strategy="dflash"),
        model=SimpleNamespace(
            draft_checkpoint_path="/phase1/checkpoint",
            draft_warm_start_mode="auto",
            target_model_path="/models/qwen25vl-7b",
            cache_dir=None,
            trust_remote_code=False,
        ),
    )
    draft_config = SimpleNamespace(
        block_size=16,
        dflash_config={"conditioning_type": "modality_specific"},
    )
    target_config = SimpleNamespace(_commit_hash="revision-a")

    with (
        patch("specforge.training.model_loading.warm_start_draft_model") as warm_start,
        patch(
            "specforge.modeling.target.target_utils.load_target_config",
            return_value=target_config,
        ),
        patch(
            "specforge.training.provenance.model_source_identity",
            return_value=("reference", "/models/qwen25vl-7b"),
        ),
    ):
        _warm_start(cfg, SimpleNamespace(), draft_config)

    kwargs = warm_start.call_args.kwargs
    assert kwargs["expected_source_phase"] == "phase1"
    assert kwargs["expected_block_size"] == 16
    assert kwargs["expected_target_provenance"] == {
        "target_model": ("reference", "/models/qwen25vl-7b"),
        "target_revision": "revision-a",
    }
