import hashlib
import gzip
import json
from pathlib import Path
import struct
import zipfile

import pytest
import torch

from scripts.validate_hidden_state_cache import main
import scripts.validate_hidden_state_cache as cache_validator
from specforge.runtime.data_plane import feature_store
from specforge.hidden_state import (
    build_hidden_state_metadata,
    build_raw10_hidden_state_metadata,
    build_modality_hidden_state_metadata,
    processor_asset_fingerprint,
    validate_modality_hidden_state_cache,
    validate_modality_hidden_state_metadata,
    write_hidden_state_metadata,
)


VISUAL_IDS = [9, 11, 13, 15, 17]
TEXT_IDS = [18, 20, 22, 24, 26]


def _cache(tmp_path: Path, *, count: int = 2):
    feature_root = tmp_path / "hidden_states"
    feature_root.mkdir()
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "".join(json.dumps({"id": index}) + "\n" for index in range(count)),
        encoding="utf-8",
    )
    manifest_sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()
    config = {
        "hidden_size": 8,
        "num_target_layers": 28,
        "dflash_config": {
            "conditioning_type": "modality_specific",
            "projector_type": "separate_linear",
            "target_layer_ids": TEXT_IDS,
            "visual_target_layer_ids": VISUAL_IDS,
            "text_target_layer_ids": TEXT_IDS,
        },
    }
    config_path = tmp_path / "draft.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    metadata = build_modality_hidden_state_metadata(
        visual_target_layer_ids=VISUAL_IDS,
        text_target_layer_ids=TEXT_IDS,
        hidden_size=8,
        phase="phase2",
        manifest_sha256=manifest_sha256,
        max_length=16,
    )
    write_hidden_state_metadata(feature_root, metadata)
    row_dir = feature_root / "rows_0-2000"
    row_dir.mkdir()
    for index in range(count):
        torch.save({"fixture": torch.tensor([index])}, row_dir / f"data_{index}.ckpt")
    completion = {
        "manifest_sha256": manifest_sha256,
        "record_count": count,
        "cache_fingerprint": metadata["cache_fingerprint"],
    }
    (feature_root / "capture_complete.json").write_text(
        json.dumps(completion),
        encoding="utf-8",
    )
    return feature_root, manifest, config_path


def _shared_cache(tmp_path: Path, *, count: int = 2, target_model=None):
    feature_root = tmp_path / "shared_hidden_states"
    feature_root.mkdir()
    manifest = tmp_path / "shared_manifest.jsonl"
    manifest.write_text(
        "".join(json.dumps({"id": index}) + "\n" for index in range(count)),
        encoding="utf-8",
    )
    manifest_sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()
    config = {
        "hidden_size": 8,
        "num_target_layers": 28,
        "dflash_config": {"target_layer_ids": TEXT_IDS},
    }
    config_path = tmp_path / "shared_draft.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    metadata = build_hidden_state_metadata(
        target_layer_ids=TEXT_IDS,
        hidden_size=8,
        phase="phase2",
        target_model=target_model,
    )
    write_hidden_state_metadata(feature_root, metadata)
    row_dir = feature_root / "rows_0-2000"
    row_dir.mkdir()
    for index in range(count):
        torch.save({"fixture": torch.tensor([index])}, row_dir / f"data_{index}.ckpt")
    (feature_root / "capture_complete.json").write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha256,
                "record_count": count,
                "cache_fingerprint": None,
            }
        ),
        encoding="utf-8",
    )
    return feature_root, manifest, config_path


def _corrupt_torch_archive_payload(row_path: Path):
    with zipfile.ZipFile(row_path) as archive:
        info = next(
            member
            for member in archive.infolist()
            if member.filename.endswith("/data/0")
        )
    with row_path.open("r+b") as stream:
        stream.seek(info.header_offset)
        local_header = stream.read(30)
        filename_length, extra_length = struct.unpack_from("<HH", local_header, 26)
        payload_offset = info.header_offset + 30 + filename_length + extra_length
        stream.seek(payload_offset + info.file_size // 2)
        original = stream.read(1)
        stream.seek(payload_offset + info.file_size // 2)
        stream.write(bytes([original[0] ^ 1]))


def test_validates_v2_metadata_and_full_record_coverage(tmp_path, capsys):
    feature_root, manifest, config_path = _cache(tmp_path)

    assert main(
        [
            "--feature-root",
            str(feature_root),
            "--draft-model-config",
            str(config_path),
            "--phase",
            "phase2",
            "--manifest",
            str(manifest),
            "--require-complete",
        ]
    ) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["conditioning_type"] == "modality_specific"
    assert output["record_count"] == 2


def _raw10_cache(tmp_path: Path):
    feature_root = tmp_path / "raw10_features"
    feature_root.mkdir()
    capture_ids = [9, 11, 13, 15, 17, 18, 20, 22, 24, 26]
    visual_ids = [9, 11, 13, 18, 20]
    text_ids = [15, 17, 22, 24, 26]
    manifest = tmp_path / "raw10_manifest.jsonl"
    manifest.write_text(json.dumps({"id": 0}) + "\n", encoding="utf-8")
    manifest_sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()
    config = {
        "hidden_size": 8,
        "num_target_layers": 28,
        "dflash_config": {
            "conditioning_type": "modality_specific",
            "projector_type": "separate_linear",
            "target_layer_ids": text_ids,
            "visual_target_layer_ids": visual_ids,
            "text_target_layer_ids": text_ids,
        },
    }
    config_path = tmp_path / "raw10_draft.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    metadata = build_raw10_hidden_state_metadata(
        capture_layer_ids=capture_ids,
        hidden_size=8,
        phase="phase2",
        manifest_sha256=manifest_sha256,
        max_length=16,
    )
    write_hidden_state_metadata(feature_root, metadata)
    row_dir = feature_root / "rows_0-2000"
    row_dir.mkdir()
    torch.save(
        {
            "input_ids": torch.arange(4, dtype=torch.int32),
            "loss_mask": torch.tensor([0, 0, 1, 1], dtype=torch.float32),
            "position_ids": torch.arange(12, dtype=torch.int32).reshape(3, 4),
            "hidden_states": torch.zeros(4, 80, dtype=torch.bfloat16),
            "visual_token_mask": torch.tensor([False, True, False, True]),
        },
        row_dir / "data_0.ckpt",
    )
    (feature_root / "capture_complete.json").write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha256,
                "record_count": 1,
                "cache_fingerprint": metadata["cache_fingerprint"],
            }
        ),
        encoding="utf-8",
    )

    return feature_root, manifest, config_path, capture_ids


def test_validates_raw10_cache_for_an_alternate_layer_partition(tmp_path, capsys):
    feature_root, manifest, config_path, capture_ids = _raw10_cache(tmp_path)

    assert main(
        [
            "--feature-root",
            str(feature_root),
            "--draft-model-config",
            str(config_path),
            "--phase",
            "phase2",
            "--manifest",
            str(manifest),
            "--require-complete",
        ]
    ) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["feature_layout"] == "raw10_layer_major_v1"
    assert output["feature_dim"] == 80
    assert output["capture_layer_ids"] == capture_ids
    assert output["payload_integrity"] == "validated"


def test_reuse_integrity_marker_scans_once_then_skips_payload_reads(
    tmp_path, capsys, monkeypatch
):
    feature_root, manifest, config_path, _capture_ids = _raw10_cache(tmp_path)
    args = [
        "--feature-root",
        str(feature_root),
        "--draft-model-config",
        str(config_path),
        "--phase",
        "phase2",
        "--manifest",
        str(manifest),
        "--require-complete",
        "--reuse-payload-integrity",
    ]

    assert main(args) == 0
    initial = json.loads(capsys.readouterr().out)
    assert initial["payload_integrity"] == "validated"
    marker_path = feature_root / "payload_integrity.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker["schema_version"] == 1
    assert marker["record_count"] == 1
    assert marker["file_count"] == 1
    assert marker["file_stat_sha256"]

    original_validate = cache_validator.validate_modality_hidden_state_cache
    validation_options = []

    def record_validation_options(*args, **kwargs):
        validation_options.append(
            (kwargs["validate_raw10_records"], kwargs["validate_feature_integrity"])
        )
        return original_validate(*args, **kwargs)

    def unexpected_payload_read(*_args, **_kwargs):
        raise AssertionError("unchanged cache payload should not be read again")

    monkeypatch.setattr(
        cache_validator,
        "validate_modality_hidden_state_cache",
        record_validation_options,
    )
    monkeypatch.setattr(feature_store, "load_feature_file", unexpected_payload_read)
    monkeypatch.setattr(
        feature_store, "validate_feature_file_envelope", unexpected_payload_read
    )
    assert main(args) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["record_count"] == 1
    assert output["payload_integrity"] == "reused"
    assert validation_options == [(False, False)]


def test_reuse_integrity_marker_rescans_changed_cache_and_rejects_bad_crc(tmp_path):
    feature_root, manifest, config_path, _capture_ids = _raw10_cache(tmp_path)
    args = [
        "--feature-root",
        str(feature_root),
        "--draft-model-config",
        str(config_path),
        "--phase",
        "phase2",
        "--manifest",
        str(manifest),
        "--require-complete",
        "--reuse-payload-integrity",
    ]
    assert main(args) == 0

    row_path = feature_root / "rows_0-2000" / "data_0.ckpt"
    with zipfile.ZipFile(row_path) as archive:
        info = next(
            member
            for member in archive.infolist()
            if member.filename.endswith("/data/0")
        )
    with row_path.open("r+b") as stream:
        stream.seek(info.header_offset)
        local_header = stream.read(30)
        filename_length, extra_length = struct.unpack_from("<HH", local_header, 26)
        payload_offset = info.header_offset + 30 + filename_length + extra_length
        stream.seek(payload_offset + info.file_size // 2)
        original = stream.read(1)
        stream.seek(payload_offset + info.file_size // 2)
        stream.write(bytes([original[0] ^ 1]))

    with pytest.raises(ValueError, match="CRC mismatch"):
        main(args)


def test_rejects_raw10_record_with_missing_sequence_tensor(tmp_path):
    feature_root, manifest, config_path, _capture_ids = _raw10_cache(tmp_path)
    row_path = feature_root / "rows_0-2000" / "data_0.ckpt"
    record = torch.load(row_path, weights_only=False)
    del record["position_ids"]
    torch.save(record, row_path)

    with pytest.raises(ValueError, match="position_ids"):
        main(
            [
                "--feature-root",
                str(feature_root),
                "--draft-model-config",
                str(config_path),
                "--phase",
                "phase2",
                "--manifest",
                str(manifest),
                "--require-complete",
            ]
        )


def test_rejects_raw10_record_with_non_bfloat16_hidden_states(tmp_path):
    feature_root, manifest, config_path, _capture_ids = _raw10_cache(tmp_path)
    row_path = feature_root / "rows_0-2000" / "data_0.ckpt"
    record = torch.load(row_path, weights_only=False)
    record["hidden_states"] = record["hidden_states"].float()
    torch.save(record, row_path)

    with pytest.raises(ValueError, match="bfloat16"):
        main(
            [
                "--feature-root",
                str(feature_root),
                "--draft-model-config",
                str(config_path),
                "--phase",
                "phase2",
                "--manifest",
                str(manifest),
                "--require-complete",
            ]
        )


def test_rejects_truncated_raw10_gzip_record(tmp_path):
    feature_root, manifest, config_path, _capture_ids = _raw10_cache(tmp_path)
    source = feature_root / "rows_0-2000" / "data_0.ckpt"
    compressed = source.with_suffix(".ckpt.gz")
    with gzip.open(compressed, "wb") as stream:
        torch.save(torch.load(source, weights_only=False), stream)
    source.unlink()
    compressed.write_bytes(compressed.read_bytes()[:-8])

    with pytest.raises(ValueError, match="invalid raw10 feature record"):
        main(
            [
                "--feature-root",
                str(feature_root),
                "--draft-model-config",
                str(config_path),
                "--phase",
                "phase2",
                "--manifest",
                str(manifest),
                "--require-complete",
            ]
        )


def test_rejects_corrupted_raw10_tensor_storage_crc(tmp_path):
    feature_root, manifest, config_path, _capture_ids = _raw10_cache(tmp_path)
    row_path = feature_root / "rows_0-2000" / "data_0.ckpt"
    _corrupt_torch_archive_payload(row_path)

    with pytest.raises(ValueError, match="CRC mismatch"):
        main(
            [
                "--feature-root",
                str(feature_root),
                "--draft-model-config",
                str(config_path),
                "--phase",
                "phase2",
                "--manifest",
                str(manifest),
                "--require-complete",
            ]
        )


@pytest.mark.parametrize("variant", ["shared", "raw10"])
def test_rejects_complete_cache_with_wrong_requested_count(tmp_path, variant):
    fixture = _shared_cache if variant == "shared" else _raw10_cache
    feature_root, manifest, config_path, *_ = fixture(tmp_path)

    with pytest.raises(ValueError, match="manifest record count mismatch"):
        main([
            "--feature-root", str(feature_root),
            "--draft-model-config", str(config_path),
            "--phase", "phase2",
            "--manifest", str(manifest),
            "--require-complete",
            "--expected-records", "68000",
        ])
    assert not (feature_root / "payload_integrity.json").exists()


def test_shared_cache_requires_matching_target(tmp_path):
    feature_root, manifest, config_path = _shared_cache(
        tmp_path, target_model="snapshot-A"
    )
    args = [
        "--feature-root", str(feature_root),
        "--draft-model-config", str(config_path),
        "--phase", "phase2",
        "--manifest", str(manifest),
        "--require-complete",
    ]
    with pytest.raises(ValueError, match="target_model mismatch"):
        main([*args, "--target-model", "snapshot-B"])
    assert main([*args, "--target-model", "snapshot-A"]) == 0


def test_full_validation_checks_shared_cache_payload_crc(tmp_path):
    feature_root, manifest, config_path = _shared_cache(tmp_path)
    _corrupt_torch_archive_payload(feature_root / "rows_0-2000" / "data_0.ckpt")

    with pytest.raises(ValueError, match="CRC mismatch"):
        main(
            [
                "--feature-root",
                str(feature_root),
                "--draft-model-config",
                str(config_path),
                "--phase",
                "phase2",
                "--manifest",
                str(manifest),
                "--require-complete",
            ]
        )


def test_shared_cache_integrity_marker_is_reused(tmp_path, capsys, monkeypatch):
    feature_root, manifest, config_path = _shared_cache(tmp_path)
    args = [
        "--feature-root",
        str(feature_root),
        "--draft-model-config",
        str(config_path),
        "--phase",
        "phase2",
        "--manifest",
        str(manifest),
        "--require-complete",
        "--reuse-payload-integrity",
    ]

    assert main(args) == 0
    capsys.readouterr()
    assert (feature_root / "payload_integrity.json").is_file()

    def unexpected_payload_read(*_args, **_kwargs):
        raise AssertionError("unchanged shared cache payload should not be read again")

    monkeypatch.setattr(feature_store, "validate_feature_file_envelope", unexpected_payload_read)
    assert main(args) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["payload_integrity"] == "reused"


def test_metadata_only_validation_ignores_incomplete_rows_for_capture_resume(
    tmp_path, capsys
):
    feature_root, manifest, config_path, _capture_ids = _raw10_cache(tmp_path)
    row_path = feature_root / "rows_0-2000" / "data_0.ckpt"
    record = torch.load(row_path, weights_only=False)
    del record["position_ids"]
    torch.save(record, row_path)

    assert main(
        [
            "--feature-root",
            str(feature_root),
            "--draft-model-config",
            str(config_path),
            "--phase",
            "phase2",
            "--manifest",
            str(manifest),
            "--metadata-only",
        ]
    ) == 0
    assert json.loads(capsys.readouterr().out)["feature_layout"] == "raw10_layer_major_v1"


def test_complete_cache_does_not_allow_skipping_payload_integrity(tmp_path):
    feature_root, manifest, config_path, _capture_ids = _raw10_cache(tmp_path)

    with pytest.raises(SystemExit) as error:
        main(
            [
                "--feature-root",
                str(feature_root),
                "--draft-model-config",
                str(config_path),
                "--phase",
                "phase2",
                "--manifest",
                str(manifest),
                "--require-complete",
                "--skip-payload-integrity",
            ]
        )
    assert error.value.code == 2


def test_rejects_partial_cache_when_completeness_is_required(tmp_path):
    feature_root, manifest, config_path = _cache(tmp_path)
    (feature_root / "rows_0-2000" / "data_1.ckpt").unlink()

    with pytest.raises(ValueError, match="coverage"):
        main(
            [
                "--feature-root",
                str(feature_root),
                "--draft-model-config",
                str(config_path),
                "--phase",
                "phase2",
                "--manifest",
                str(manifest),
                "--require-complete",
            ]
        )


def test_rejects_feature_file_that_runtime_reader_would_consume_but_validator_ignores(
    tmp_path,
):
    feature_root, manifest, config_path = _cache(tmp_path)
    stray_dir = feature_root / "unexpected"
    stray_dir.mkdir()
    (stray_dir / "stray.ckpt").write_bytes(b"unexpected feature")

    with pytest.raises(ValueError, match="coverage|feature file|invalid PyTorch archive"):
        main(
            [
                "--feature-root",
                str(feature_root),
                "--draft-model-config",
                str(config_path),
                "--phase",
                "phase2",
                "--manifest",
                str(manifest),
                "--require-complete",
            ]
        )


def test_rejects_empty_feature_record_that_torch_reader_cannot_open(tmp_path):
    feature_root, manifest, config_path = _cache(tmp_path)
    (feature_root / "rows_0-2000" / "data_1.ckpt").write_bytes(b"")

    with pytest.raises(ValueError, match="empty|invalid PyTorch archive"):
        main(
            [
                "--feature-root",
                str(feature_root),
                "--draft-model-config",
                str(config_path),
                "--phase",
                "phase2",
                "--manifest",
                str(manifest),
                "--require-complete",
            ]
        )


def test_rejects_empty_gzip_feature_envelope(tmp_path):
    from specforge.runtime.data_plane.feature_store import validate_feature_file_envelope

    feature_path = tmp_path / "empty.ckpt.gz"
    feature_path.write_bytes(b"")

    with pytest.raises(ValueError, match="compressed feature file"):
        validate_feature_file_envelope(feature_path)


def test_rejects_truncated_gzip_feature_envelope(tmp_path):
    from specforge.runtime.data_plane.feature_store import validate_feature_file_envelope

    feature_path = tmp_path / "truncated.ckpt.gz"
    with gzip.open(feature_path, "wb") as stream:
        torch.save({"value": torch.ones(2)}, stream)
    feature_path.write_bytes(feature_path.read_bytes()[:-8])

    with pytest.raises(ValueError, match="compressed feature file"):
        validate_feature_file_envelope(feature_path)


def test_capture_resume_can_validate_metadata_without_complete_marker(tmp_path):
    feature_root, manifest, config_path = _cache(tmp_path)
    (feature_root / "capture_complete.json").unlink()

    assert main(
        [
            "--feature-root",
            str(feature_root),
            "--draft-model-config",
            str(config_path),
            "--phase",
            "phase2",
            "--manifest",
            str(manifest),
        ]
    ) == 0


def test_rejects_cache_from_another_target_model_path(tmp_path):
    feature_root, manifest, config_path = _cache(tmp_path)

    with pytest.raises(ValueError, match="target_model"):
        main(
            [
                "--feature-root",
                str(feature_root),
                "--draft-model-config",
                str(config_path),
                "--phase",
                "phase2",
                "--manifest",
                str(manifest),
                "--target-model",
                "different-target-snapshot",
            ]
        )


def test_runtime_mixed_cache_validation_requires_completion_marker(tmp_path):
    feature_root, _manifest, _config_path = _cache(tmp_path)
    (feature_root / "capture_complete.json").unlink()

    with pytest.raises(ValueError, match="capture_complete.json is missing"):
        validate_modality_hidden_state_cache(
            feature_root,
            visual_target_layer_ids=VISUAL_IDS,
            text_target_layer_ids=TEXT_IDS,
            hidden_size=8,
            expected_phase="phase2",
        )


def test_rejects_cache_when_target_weight_shards_change_at_the_same_path(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text('{"model_type":"qwen2_5_vl"}', encoding="utf-8")
    weights = target / "model.safetensors"
    weights.write_bytes(b"original target weights")
    feature_root = tmp_path / "features"
    feature_root.mkdir()
    metadata = build_modality_hidden_state_metadata(
        visual_target_layer_ids=VISUAL_IDS,
        text_target_layer_ids=TEXT_IDS,
        hidden_size=8,
        target_model=str(target),
        processor_asset_fingerprint=processor_asset_fingerprint(target),
    )
    write_hidden_state_metadata(feature_root, metadata)

    validate_modality_hidden_state_metadata(
        feature_root,
        visual_target_layer_ids=VISUAL_IDS,
        text_target_layer_ids=TEXT_IDS,
        hidden_size=8,
        expected_target_model=str(target),
    )
    weights.write_bytes(b"replacement target weights with another size")

    with pytest.raises(ValueError, match="target_model_fingerprint"):
        validate_modality_hidden_state_metadata(
            feature_root,
            visual_target_layer_ids=VISUAL_IDS,
            text_target_layer_ids=TEXT_IDS,
            hidden_size=8,
            expected_target_model=str(target),
        )
