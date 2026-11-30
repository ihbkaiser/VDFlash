#!/usr/bin/env python3
"""Validate a hidden-state cache against one phase's resolved DFlash config."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from specforge.hidden_state import (
    processor_asset_fingerprint,
    validate_hidden_state_metadata,
    validate_modality_hidden_state_cache,
    validate_modality_hidden_state_metadata,
)


_PAYLOAD_INTEGRITY_MARKER = "payload_integrity.json"
_PAYLOAD_INTEGRITY_SCHEMA_VERSION = 1


def _manifest_identity(path: str | Path) -> tuple[str, int]:
    manifest_path = Path(path)
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    count = sum(
        1
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    return digest, count


def _feature_file_stat_identity(
    feature_root: Path, feature_files: list[str]
) -> dict[str, str | int]:
    """Fingerprint cache file listings and stat data without reading payloads."""

    root = feature_root.resolve()
    entries = []
    for feature_file in sorted(feature_files):
        path = Path(feature_file).resolve(strict=True)
        relative_path = path.relative_to(root).as_posix()
        stat = path.stat()
        entries.append(
            {
                "path": relative_path,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "ctime_ns": stat.st_ctime_ns,
                "device": stat.st_dev,
                "inode": stat.st_ino,
            }
        )
    digest = hashlib.sha256()
    for entry in entries:
        digest.update(
            json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        digest.update(b"\n")
    return {"file_count": len(entries), "file_stat_sha256": digest.hexdigest()}


def _metadata_fingerprint(metadata: dict) -> str:
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _payload_integrity_marker_matches(
    feature_root: Path,
    *,
    metadata_fingerprint: str,
    manifest_sha256: str,
    record_count: int,
    file_identity: dict[str, str | int],
) -> bool:
    marker_path = feature_root / _PAYLOAD_INTEGRITY_MARKER
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    expected = {
        "schema_version": _PAYLOAD_INTEGRITY_SCHEMA_VERSION,
        "metadata_fingerprint": metadata_fingerprint,
        "manifest_sha256": manifest_sha256,
        "record_count": record_count,
        **file_identity,
    }
    return isinstance(marker, dict) and all(
        marker.get(key) == value for key, value in expected.items()
    )


def _write_payload_integrity_marker(
    feature_root: Path,
    *,
    metadata_fingerprint: str,
    manifest_sha256: str,
    record_count: int,
    file_identity: dict[str, str | int],
) -> None:
    marker = {
        "schema_version": _PAYLOAD_INTEGRITY_SCHEMA_VERSION,
        "metadata_fingerprint": metadata_fingerprint,
        "manifest_sha256": manifest_sha256,
        "record_count": record_count,
        **file_identity,
    }
    marker_path = feature_root / _PAYLOAD_INTEGRITY_MARKER
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{_PAYLOAD_INTEGRITY_MARKER}.",
        suffix=".tmp",
        dir=feature_root,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(marker, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, marker_path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _validate_complete_cache(
    feature_root: Path,
    *,
    manifest_sha256: str,
    manifest_count: int,
    cache_fingerprint: str | None,
    feature_files: list[str],
    validate_feature_integrity: bool,
) -> None:
    marker_path = feature_root / "capture_complete.json"
    if not marker_path.is_file():
        raise ValueError("capture_complete.json is missing; cache capture is incomplete")
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid capture completion marker: {exc}") from exc
    if marker.get("manifest_sha256") != manifest_sha256:
        raise ValueError("capture completion manifest_sha256 mismatch")
    if marker.get("cache_fingerprint") != cache_fingerprint:
        raise ValueError("capture completion cache_fingerprint mismatch")
    if marker.get("record_count") != manifest_count:
        raise ValueError("capture completion record_count does not match manifest")

    from specforge.runtime.data_plane.feature_store import validate_feature_file_envelope

    record_indices = []
    root = feature_root.resolve()
    for feature_path in feature_files:
        relative_path = Path(feature_path).resolve().relative_to(root)
        match = re.fullmatch(
            r"rows_(\d+)-(\d+)/data_(\d+)\.ckpt(?:\.gz)?",
            relative_path.as_posix(),
        )
        if match is None:
            raise ValueError(
                "feature file does not follow the cache record layout "
                f"consumed by the runtime reader: {relative_path}"
            )
        group_start, group_end, index = (int(value) for value in match.groups())
        expected_group_start = (index // 2000) * 2000
        if (group_start, group_end) != (
            expected_group_start,
            expected_group_start + 2000,
        ):
            raise ValueError(f"feature cache record has an invalid row group: {relative_path}")
        if validate_feature_integrity:
            validate_feature_file_envelope(feature_path)
        record_indices.append(index)
    if len(record_indices) != len(set(record_indices)):
        raise ValueError("feature cache contains duplicate record indices")
    expected_indices = set(range(manifest_count))
    saved_indices = set(record_indices)
    if saved_indices != expected_indices:
        missing = sorted(expected_indices - saved_indices)[:10]
        extra = sorted(saved_indices - expected_indices)[:10]
        raise ValueError(
            "feature cache record coverage mismatch: "
            f"missing={missing}, extra={extra}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", required=True)
    parser.add_argument("--draft-model-config", required=True)
    parser.add_argument("--phase", required=True, choices=("phase1", "phase2"))
    parser.add_argument("--manifest")
    parser.add_argument("--expected-records", type=int)
    parser.add_argument("--target-model")
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument(
        "--reuse-payload-integrity",
        action="store_true",
        help=(
            "Reuse a prior full payload validation when cache metadata and file stat "
            "fingerprints match; otherwise perform a full validation."
        ),
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Validate provenance only for capture resume; skip feature rows and completion marker.",
    )
    args = parser.parse_args(argv)
    if args.expected_records is not None:
        if args.expected_records < 1:
            parser.error("--expected-records must be positive")
        if not args.manifest:
            parser.error("--expected-records requires --manifest")
    if args.metadata_only and args.require_complete:
        raise ValueError("--metadata-only cannot be combined with --require-complete")
    if args.reuse_payload_integrity and not args.require_complete:
        raise ValueError("--reuse-payload-integrity requires --require-complete")
    if args.reuse_payload_integrity and args.metadata_only:
        raise ValueError(
            "--reuse-payload-integrity cannot be combined with --metadata-only"
        )

    with open(args.draft_model_config, encoding="utf-8") as handle:
        draft_config = json.load(handle)
    method_config = draft_config.get("dflash_config") or {}
    modality_specific = method_config.get("conditioning_type") == "modality_specific"
    manifest_sha256 = None
    manifest_count = None
    if args.manifest:
        manifest_sha256, manifest_count = _manifest_identity(args.manifest)
        if args.expected_records is not None and manifest_count != args.expected_records:
            raise ValueError(
                "manifest record count mismatch: "
                f"found={manifest_count}, expected={args.expected_records}"
            )
    payload_integrity_status = "not_checked"
    if method_config.get("conditioning_type") == "modality_specific":
        metadata = validate_modality_hidden_state_metadata(
            args.feature_root,
            visual_target_layer_ids=method_config.get(
                "visual_target_layer_ids", []
            ),
            text_target_layer_ids=method_config.get("text_target_layer_ids", []),
            hidden_size=int(draft_config["hidden_size"]),
            expected_phase=args.phase,
            expected_target_model=args.target_model,
            expected_manifest_sha256=manifest_sha256,
            expected_processor_asset_fingerprint=(
                processor_asset_fingerprint(args.target_model)
                if args.target_model
                else None
            ),
            expected_max_length=args.max_length,
        )
    else:
        metadata = validate_hidden_state_metadata(
            args.feature_root,
            target_layer_ids=method_config.get("target_layer_ids", []),
            hidden_size=int(draft_config["hidden_size"]),
            expected_phase=args.phase,
            expected_target_model=args.target_model,
        )

    if args.require_complete and not args.manifest:
        raise ValueError("--require-complete requires --manifest")
    marker_path = Path(args.feature_root) / "capture_complete.json"
    if not args.metadata_only and (args.require_complete or marker_path.exists()):
        if manifest_sha256 is None or manifest_count is None:
            raise ValueError("complete cache validation requires --manifest")
        from specforge.runtime.data_plane.offline_reader import list_feature_files

        feature_root = Path(args.feature_root).expanduser().resolve()
        feature_files = list_feature_files(str(feature_root))
        file_identity = _feature_file_stat_identity(feature_root, feature_files)
        reuse_marker = args.reuse_payload_integrity and _payload_integrity_marker_matches(
            feature_root,
            metadata_fingerprint=_metadata_fingerprint(metadata),
            manifest_sha256=manifest_sha256,
            record_count=manifest_count,
            file_identity=file_identity,
        )
        validate_payloads = not reuse_marker
        if modality_specific:
            metadata = validate_modality_hidden_state_cache(
                feature_root,
                visual_target_layer_ids=method_config.get(
                    "visual_target_layer_ids", []
                ),
                text_target_layer_ids=method_config.get("text_target_layer_ids", []),
                hidden_size=int(draft_config["hidden_size"]),
                expected_phase=args.phase,
                expected_target_model=args.target_model,
                expected_manifest_sha256=manifest_sha256,
                expected_record_count=manifest_count,
                expected_max_length=args.max_length,
                validate_raw10_records=validate_payloads,
                validate_feature_integrity=validate_payloads,
                feature_files=feature_files,
            )
        else:
            _validate_complete_cache(
                feature_root,
                manifest_sha256=manifest_sha256,
                manifest_count=manifest_count,
                cache_fingerprint=metadata.get("cache_fingerprint"),
                feature_files=feature_files,
                validate_feature_integrity=validate_payloads,
            )
        file_identity_after = _feature_file_stat_identity(
            feature_root, list_feature_files(str(feature_root))
        )
        if file_identity_after != file_identity:
            raise ValueError(
                "feature cache files changed during integrity validation; "
                "stop writers and validate the cache again"
            )
        if validate_payloads:
            _write_payload_integrity_marker(
                feature_root,
                metadata_fingerprint=_metadata_fingerprint(metadata),
                manifest_sha256=manifest_sha256,
                record_count=manifest_count,
                file_identity=file_identity_after,
            )
            payload_integrity_status = "validated"
        else:
            payload_integrity_status = "reused"
    print(json.dumps({
        "feature_root": args.feature_root,
        "phase": args.phase,
        "conditioning_type": metadata.get("conditioning_type", "shared"),
        "target_layer_ids": metadata.get(
            "target_layer_ids", metadata.get("capture_layer_ids")
        ),
        "capture_layer_ids": metadata.get("capture_layer_ids"),
        "feature_layout": metadata.get("feature_layout"),
        "feature_dim": metadata.get("feature_dim"),
        "visual_target_layer_ids": metadata.get("visual_target_layer_ids"),
        "record_count": manifest_count,
        "cache_fingerprint": metadata.get("cache_fingerprint"),
        "payload_integrity": payload_integrity_status,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
