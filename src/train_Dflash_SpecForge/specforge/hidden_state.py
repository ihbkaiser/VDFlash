"""Configuration and provenance helpers for offline hidden-state features."""

from __future__ import annotations

import json
import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HIDDEN_STATE_METADATA_FILENAME = "hidden_state_metadata.json"
HIDDEN_STATE_SCHEMA_VERSION = 1
MIXED_HIDDEN_STATE_SCHEMA_VERSION = 3
RAW10_HIDDEN_STATE_SCHEMA_VERSION = 4
RAW10_FEATURE_LAYOUT = "raw10_layer_major_v1"
_PROCESSOR_ASSET_FILENAMES = (
    "config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "sentencepiece.bpe.model",
    "tokenizer.model",
    "chat_template.jinja",
    "image_preprocessor_config.json",
    "video_preprocessor_config.json",
)


def processor_asset_fingerprint(target_model_path: str | os.PathLike[str]) -> str | None:
    """Fingerprint local processor/tokenizer assets without hashing model weights."""

    root = Path(target_model_path).expanduser()
    if not root.is_dir():
        return None
    assets = {}
    for name in _PROCESSOR_ASSET_FILENAMES:
        path = root / name
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        assets[name] = digest.hexdigest()
    encoded = json.dumps(assets, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_target_model_reference(target_model: str | os.PathLike[str] | None):
    if target_model is None:
        return None
    reference = str(target_model)
    local_path = Path(target_model).expanduser()
    try:
        if local_path.exists():
            return str(local_path.resolve())
    except OSError:
        pass
    return reference


def target_model_fingerprint(target_model: str | os.PathLike[str] | None) -> str | None:
    """Fingerprint frozen target weights and descriptors using SpecForge identity rules."""

    if target_model is None:
        return None
    from specforge.training.provenance import model_source_identity

    identity = model_source_identity(_normalize_target_model_reference(target_model))
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def parse_target_layer_ids(
    value: str | Sequence[int],
    *,
    expected_count: int | None = 5,
    num_target_layers: int | None = None,
) -> tuple[int, ...]:
    """Parse and validate ordered target decoder layer IDs.

    Qwen2.5-VL DFlash recipes use five IDs. ``expected_count=None`` is kept for
    shared metadata code that also serves other DFlash-family configurations.
    The logical IDs are zero-based and must leave the following decoder
    boundary available for the Qwen2.5-VL SGLang fallback.
    """

    if isinstance(value, str):
        raw_values = [item.strip() for item in value.split(",")]
        if not value.strip() or any(not item for item in raw_values):
            raise ValueError("target_layer_ids must be comma-separated integers")
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        raw_values = list(value)
    else:
        raise ValueError(
            "target_layer_ids must be a comma-separated string or a sequence"
        )

    layer_ids: list[int] = []
    for raw in raw_values:
        if isinstance(raw, bool):
            raise ValueError("target_layer_ids must contain integers")
        try:
            layer_id = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"target_layer_ids must contain integers, got {raw!r}"
            ) from exc
        if isinstance(raw, float) and raw != layer_id:
            raise ValueError(f"target_layer_ids must contain integers, got {raw!r}")
        layer_ids.append(layer_id)

    if expected_count is not None and len(layer_ids) != expected_count:
        raise ValueError(
            f"target_layer_ids must contain exactly {expected_count} IDs, "
            f"got {len(layer_ids)}"
        )
    if any(layer_id < 0 for layer_id in layer_ids):
        raise ValueError(
            f"target_layer_ids must be non-negative, got {layer_ids!r}"
        )
    if len(set(layer_ids)) != len(layer_ids):
        raise ValueError(f"target_layer_ids must be unique, got {layer_ids!r}")
    if num_target_layers is not None:
        if num_target_layers < 1:
            raise ValueError(
                f"num_target_layers must be positive, got {num_target_layers!r}"
            )
        if any(layer_id + 1 >= num_target_layers for layer_id in layer_ids):
            raise ValueError(
                "target_layer_ids must be valid target decoder layers and leave "
                f"a following decoder boundary (depth={num_target_layers}), "
                f"got {layer_ids!r}"
            )
    return tuple(layer_ids)


def _draft_layer_ids(payload: dict[str, Any]) -> tuple[int, ...]:
    method_config = payload.get("dflash_config") or {}
    if not isinstance(method_config, dict):
        raise ValueError("draft config dflash_config must be an object")
    if "target_layer_ids" not in method_config:
        raise ValueError("draft config does not define target_layer_ids")
    return parse_target_layer_ids(
        method_config["target_layer_ids"],
        num_target_layers=payload.get("num_target_layers"),
    )


def resolve_dflash_config(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    target_layer_ids: str | Sequence[int] | None = None,
    draft_num_hidden_layers: int | None = None,
    phase: str | None = None,
) -> dict[str, Any]:
    """Materialize one phase's DFlash config without mutating the source file.

    ``draft_num_hidden_layers`` changes only the DFlash decoder depth.  It does
    not derive a new target-layer list: this is important for depth ablations
    where every draft must consume the same cached target hidden states.
    """

    source_path = Path(source).expanduser()
    with source_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"draft config {source_path} must contain an object")

    method_config = payload.get("dflash_config")
    if not isinstance(method_config, dict):
        raise ValueError("draft config dflash_config must be an object")
    num_target_layers = payload.get("num_target_layers")
    requested = (
        _draft_layer_ids(payload)
        if target_layer_ids is None
        else parse_target_layer_ids(
            target_layer_ids,
            num_target_layers=num_target_layers,
        )
    )
    resolved = dict(payload)
    resolved_method_config = dict(method_config)
    resolved_method_config["target_layer_ids"] = list(requested)
    resolved["dflash_config"] = resolved_method_config
    if draft_num_hidden_layers is not None:
        if (
            isinstance(draft_num_hidden_layers, bool)
            or not isinstance(draft_num_hidden_layers, int)
            or draft_num_hidden_layers <= 0
        ):
            raise ValueError(
                "draft_num_hidden_layers must be a positive integer, got "
                f"{draft_num_hidden_layers!r}"
            )
        layer_types = list(payload.get("layer_types") or [])
        if layer_types and len(set(layer_types)) > 1:
            raise ValueError(
                "draft_num_hidden_layers cannot resize a mixed layer_types "
                "layout; provide a homogeneous DFlash config"
            )
        layer_type = layer_types[0] if layer_types else "full_attention"
        resolved["num_hidden_layers"] = draft_num_hidden_layers
        resolved["layer_types"] = [layer_type] * draft_num_hidden_layers
    if phase is not None and (not isinstance(phase, str) or not phase.strip()):
        raise ValueError("phase must be a non-empty string when provided")

    destination_path = Path(destination).expanduser()
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination_path.with_name(
        f".{destination_path.name}.{os.getpid()}.tmp"
    )
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(resolved, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, destination_path)
    finally:
        temporary.unlink(missing_ok=True)
    return resolved


def build_hidden_state_metadata(
    *,
    target_layer_ids: str | Sequence[int],
    hidden_size: int,
    phase: str | None = None,
    target_model: str | None = None,
    target_model_revision: str | None = None,
    capture_method: str = "dflash",
    dtype: str | None = "bfloat16",
    layer_indexing: str = "target_decoder_zero_based",
    expected_count: int | None = None,
) -> dict[str, Any]:
    """Build JSON-safe hidden-state provenance for a cache or checkpoint."""

    layer_ids = parse_target_layer_ids(
        target_layer_ids,
        expected_count=expected_count,
    )
    if (
        isinstance(hidden_size, bool)
        or not isinstance(hidden_size, int)
        or hidden_size <= 0
    ):
        raise ValueError(
            f"hidden_size must be a positive integer, got {hidden_size!r}"
        )
    return {
        "target_layer_ids": list(layer_ids),
        "layer_indexing": layer_indexing,
        "num_layers": len(layer_ids),
        "hidden_size": hidden_size,
        "feature_dim": len(layer_ids) * hidden_size,
        "phase": phase or "unspecified",
        "capture_method": capture_method,
        "target_model": _normalize_target_model_reference(target_model),
        "target_model_revision": target_model_revision,
        "dtype": dtype,
        "schema_version": HIDDEN_STATE_SCHEMA_VERSION,
    }


def _metadata_path(root: str | os.PathLike[str]) -> Path:
    return Path(root).expanduser() / HIDDEN_STATE_METADATA_FILENAME


def write_hidden_state_metadata(
    root: str | os.PathLike[str], metadata: dict[str, Any]
) -> Path:
    """Write cache metadata atomically and return its path."""

    path = _metadata_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_hidden_state_metadata(root: str | os.PathLike[str]) -> dict[str, Any]:
    path = _metadata_path(root)
    try:
        with path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
    except FileNotFoundError as exc:
        raise ValueError(
            f"hidden-state metadata is missing at {path}; rebuild the feature cache"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid hidden-state metadata at {path}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"hidden-state metadata at {path} must be an object")
    return metadata


def validate_hidden_state_metadata(
    root: str | os.PathLike[str],
    *,
    target_layer_ids: str | Sequence[int],
    hidden_size: int | None = None,
    expected_phase: str | None = None,
    expected_target_model: str | None = None,
    expected_target_model_revision: str | None = None,
) -> dict[str, Any]:
    """Fail closed when a feature cache does not match the requested run."""

    metadata = load_hidden_state_metadata(root)
    if expected_target_model is not None:
        saved_target = metadata.get("target_model")
        if _normalize_target_model_reference(
            saved_target
        ) != _normalize_target_model_reference(expected_target_model):
            raise ValueError(
                "hidden-state metadata target_model mismatch: "
                f"saved={saved_target!r}, requested={expected_target_model!r}"
            )
        saved_fingerprint = metadata.get("target_model_fingerprint")
        if (
            saved_fingerprint is not None
            and saved_fingerprint != target_model_fingerprint(expected_target_model)
        ):
            raise ValueError("hidden-state metadata target_model_fingerprint mismatch")
    expected_ids = parse_target_layer_ids(target_layer_ids, expected_count=None)
    saved_ids = parse_target_layer_ids(
        metadata.get("target_layer_ids", []),
        expected_count=None,
    )
    if saved_ids != expected_ids:
        raise ValueError(
            "hidden-state metadata target_layer_ids mismatch: "
            f"saved={list(saved_ids)!r}, requested={list(expected_ids)!r}"
        )
    if metadata.get("num_layers") != len(saved_ids):
        raise ValueError(
            "hidden-state metadata num_layers does not match target_layer_ids"
        )
    if hidden_size is not None:
        if metadata.get("hidden_size") != hidden_size:
            raise ValueError(
                "hidden-state metadata hidden_size mismatch: "
                f"saved={metadata.get('hidden_size')!r}, requested={hidden_size!r}"
            )
        expected_feature_dim = len(saved_ids) * hidden_size
        if metadata.get("feature_dim") != expected_feature_dim:
            raise ValueError(
                "hidden-state metadata feature_dim mismatch: "
                f"saved={metadata.get('feature_dim')!r}, "
                f"requested={expected_feature_dim!r}"
            )
    if expected_phase is not None and metadata.get("phase") != expected_phase:
        raise ValueError(
            "hidden-state metadata phase mismatch: "
            f"saved={metadata.get('phase')!r}, requested={expected_phase!r}"
        )
    if (
        expected_target_model_revision is not None
        and metadata.get("target_model_revision") != expected_target_model_revision
    ):
        raise ValueError(
            "hidden-state metadata target_model_revision mismatch: "
            f"saved={metadata.get('target_model_revision')!r}, "
            f"requested={expected_target_model_revision!r}"
        )
    if metadata.get("schema_version") != HIDDEN_STATE_SCHEMA_VERSION:
        raise ValueError(
            "unsupported hidden-state metadata schema_version: "
            f"{metadata.get('schema_version')!r}"
        )
    return metadata


def _mixed_layer_ids(
    value: str | Sequence[int], *, field_name: str
) -> tuple[int, ...]:
    layer_ids = parse_target_layer_ids(value, expected_count=5)
    if tuple(sorted(layer_ids)) != layer_ids:
        raise ValueError(f"{field_name} must be ordered by ascending layer ID")
    return layer_ids


def _mixed_cache_fingerprint(metadata: dict[str, Any]) -> str:
    payload = {key: value for key, value in metadata.items() if key != "cache_fingerprint"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_modality_hidden_state_metadata(
    *,
    visual_target_layer_ids: str | Sequence[int],
    text_target_layer_ids: str | Sequence[int],
    hidden_size: int,
    phase: str | None = None,
    target_model: str | None = None,
    target_model_revision: str | None = None,
    manifest_sha256: str | None = None,
    preprocessing_fingerprint: str | None = None,
    processor_asset_fingerprint: str | None = None,
    max_length: int | None = None,
    dtype: str | None = None,
) -> dict[str, Any]:
    """Build provenance for per-token visual/text mixed hidden-state rows."""

    visual_ids = _mixed_layer_ids(
        visual_target_layer_ids, field_name="visual_target_layer_ids"
    )
    text_ids = _mixed_layer_ids(
        text_target_layer_ids, field_name="text_target_layer_ids"
    )
    if set(visual_ids).intersection(text_ids):
        raise ValueError("visual and text target layer IDs must be disjoint")
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ValueError(f"hidden_size must be a positive integer, got {hidden_size!r}")
    if max_length is not None and (
        isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0
    ):
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")
    capture_ids = tuple(sorted((*visual_ids, *text_ids)))
    metadata: dict[str, Any] = {
        "conditioning_type": "modality_specific",
        "feature_layout": "modality_specific_token_packed_v1",
        "visual_target_layer_ids": list(visual_ids),
        "text_target_layer_ids": list(text_ids),
        # Preserve the legacy alias for warm-start and generic checkpoint code.
        "target_layer_ids": list(text_ids),
        "capture_layer_ids": list(capture_ids),
        "layer_indexing": "qwen25vl_hf_decoder_zero_based",
        "num_layers": len(text_ids),
        "num_capture_layers": len(capture_ids),
        "hidden_size": hidden_size,
        "feature_dim": len(text_ids) * hidden_size,
        "capture_feature_dim": len(capture_ids) * hidden_size,
        "phase": phase or "unspecified",
        "capture_method": "dflash_sparrow_mixed",
        "target_model": _normalize_target_model_reference(target_model),
        "target_model_fingerprint": target_model_fingerprint(target_model),
        "target_model_revision": target_model_revision,
        "manifest_sha256": manifest_sha256,
        "preprocessing_fingerprint": preprocessing_fingerprint,
        "processor_asset_fingerprint": processor_asset_fingerprint,
        "max_length": max_length,
        "visual_mask_definition": "image_video_patch_token_ids; vision delimiters are text",
        "dtype": dtype,
        "schema_version": MIXED_HIDDEN_STATE_SCHEMA_VERSION,
    }
    metadata["cache_fingerprint"] = _mixed_cache_fingerprint(metadata)
    return metadata


def validate_raw10_hidden_state_record(
    record: Mapping[str, Any],
    *,
    capture_layer_ids: str | Sequence[int],
    hidden_size: int,
) -> None:
    """Validate one serialized raw10 Qwen2.5-VL capture row."""

    import torch

    capture_ids = parse_target_layer_ids(capture_layer_ids, expected_count=10)
    if tuple(sorted(capture_ids)) != capture_ids:
        raise ValueError("raw10 capture_layer_ids must be ordered")
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ValueError("raw10 hidden_size must be a positive integer")
    if not isinstance(record, Mapping):
        raise ValueError("raw10 feature record must be a mapping")

    expected = {
        "input_ids": (torch.int32, 1),
        "loss_mask": (torch.float32, 1),
        "position_ids": (torch.int32, 2),
        "hidden_states": (torch.bfloat16, 2),
        "visual_token_mask": (torch.bool, 1),
    }
    tensors: dict[str, torch.Tensor] = {}
    for key, (dtype, ndim) in expected.items():
        value = record.get(key)
        if not torch.is_tensor(value):
            raise ValueError(f"raw10 feature record requires tensor {key}")
        if value.dtype != dtype:
            expected_dtype = str(dtype).removeprefix("torch.")
            saved_dtype = str(value.dtype).removeprefix("torch.")
            raise ValueError(
                f"raw10 {key} must have dtype {expected_dtype}, got {saved_dtype}"
            )
        if value.ndim != ndim:
            raise ValueError(
                f"raw10 {key} must have {ndim} dimensions, got {tuple(value.shape)}"
            )
        tensors[key] = value

    sequence_length = int(tensors["input_ids"].shape[0])
    if sequence_length < 1:
        raise ValueError("raw10 feature record sequence must not be empty")
    expected_shapes = {
        "loss_mask": (sequence_length,),
        "position_ids": (3, sequence_length),
        "hidden_states": (sequence_length, 10 * hidden_size),
        "visual_token_mask": (sequence_length,),
    }
    if tuple(tensors["hidden_states"].shape) != expected_shapes["hidden_states"]:
        raise ValueError(
            "raw10 hidden_states shape mismatch: "
            f"saved={tuple(tensors['hidden_states'].shape)}, "
            f"expected={expected_shapes['hidden_states']} for capture layers {list(capture_ids)}"
        )
    for key in ("loss_mask", "position_ids", "visual_token_mask"):
        if tuple(tensors[key].shape) != expected_shapes[key]:
            raise ValueError(
                f"raw10 {key} shape mismatch: saved={tuple(tensors[key].shape)}, "
                f"expected={expected_shapes[key]}"
            )


def build_raw10_hidden_state_metadata(
    *,
    capture_layer_ids: str | Sequence[int],
    hidden_size: int,
    phase: str | None = None,
    target_model: str | None = None,
    target_model_revision: str | None = None,
    manifest_sha256: str | None = None,
    preprocessing_fingerprint: str | None = None,
    processor_asset_fingerprint: str | None = None,
    max_length: int | None = None,
    dtype: str | None = "bfloat16",
) -> dict[str, Any]:
    """Build config-independent provenance for ten stored Qwen2.5-VL layers."""

    capture_ids = parse_target_layer_ids(capture_layer_ids, expected_count=10)
    if tuple(sorted(capture_ids)) != capture_ids:
        raise ValueError("capture_layer_ids must be ordered by ascending layer ID")
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ValueError(f"hidden_size must be a positive integer, got {hidden_size!r}")
    if max_length is not None and (
        isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0
    ):
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")
    normalized_dtype = str(dtype or "bfloat16").removeprefix("torch.")
    if normalized_dtype != "bfloat16":
        raise ValueError("raw10 hidden-state caches must use bfloat16 storage")

    metadata: dict[str, Any] = {
        "conditioning_type": "modality_specific",
        "feature_layout": RAW10_FEATURE_LAYOUT,
        "capture_layer_ids": list(capture_ids),
        "layer_indexing": "qwen25vl_hf_decoder_zero_based",
        "num_layers": 10,
        "num_capture_layers": 10,
        "hidden_size": hidden_size,
        "feature_dim": 10 * hidden_size,
        "capture_feature_dim": 10 * hidden_size,
        "train_feature_dim": 5 * hidden_size,
        "phase": phase or "unspecified",
        "capture_method": "dflash_sparrow_raw10",
        "target_model": _normalize_target_model_reference(target_model),
        "target_model_fingerprint": target_model_fingerprint(target_model),
        "target_model_revision": target_model_revision,
        "manifest_sha256": manifest_sha256,
        "preprocessing_fingerprint": preprocessing_fingerprint,
        "processor_asset_fingerprint": processor_asset_fingerprint,
        "max_length": max_length,
        "visual_mask_definition": "image_video_patch_token_ids; vision delimiters are text",
        "dtype": "bfloat16",
        "schema_version": RAW10_HIDDEN_STATE_SCHEMA_VERSION,
    }
    metadata["cache_fingerprint"] = _mixed_cache_fingerprint(metadata)
    return metadata


def validate_modality_hidden_state_metadata(
    root: str | os.PathLike[str],
    *,
    visual_target_layer_ids: str | Sequence[int],
    text_target_layer_ids: str | Sequence[int],
    hidden_size: int | None = None,
    expected_phase: str | None = None,
    expected_target_model: str | None = None,
    expected_target_model_revision: str | None = None,
    expected_manifest_sha256: str | None = None,
    expected_preprocessing_fingerprint: str | None = None,
    expected_processor_asset_fingerprint: str | None = None,
    expected_max_length: int | None = None,
) -> dict[str, Any]:
    """Fail closed when a cache is homogeneous or its mixed layout changed."""

    metadata = load_hidden_state_metadata(root)
    if metadata.get("conditioning_type") != "modality_specific":
        raise ValueError("hidden-state metadata must use the modality_specific cache layout")

    visual_ids = _mixed_layer_ids(
        visual_target_layer_ids, field_name="visual_target_layer_ids"
    )
    text_ids = _mixed_layer_ids(
        text_target_layer_ids, field_name="text_target_layer_ids"
    )
    if set(visual_ids).intersection(text_ids):
        raise ValueError("visual and text target layer IDs must be disjoint")
    saved_hidden_size = metadata.get("hidden_size")
    if hidden_size is not None and saved_hidden_size != hidden_size:
        raise ValueError(
            "hidden-state metadata hidden_size mismatch: "
            f"saved={saved_hidden_size!r}, requested={hidden_size!r}"
        )
    if isinstance(saved_hidden_size, bool) or not isinstance(saved_hidden_size, int) or saved_hidden_size <= 0:
        raise ValueError("hidden-state metadata hidden_size must be a positive integer")

    feature_layout = metadata.get("feature_layout")
    if feature_layout == RAW10_FEATURE_LAYOUT:
        if metadata.get("schema_version") != RAW10_HIDDEN_STATE_SCHEMA_VERSION:
            raise ValueError("raw10 hidden-state metadata schema_version mismatch")
        saved_capture_ids = parse_target_layer_ids(
            metadata.get("capture_layer_ids", []), expected_count=10
        )
        if tuple(sorted(saved_capture_ids)) != saved_capture_ids:
            raise ValueError("raw10 metadata capture_layer_ids must be ordered")
        requested_ids = set((*visual_ids, *text_ids))
        if not requested_ids.issubset(saved_capture_ids):
            raise ValueError(
                "raw10 capture_layer_ids do not contain all requested visual/text layers"
            )
        if metadata.get("num_layers") != 10 or metadata.get("num_capture_layers") != 10:
            raise ValueError("raw10 metadata layer counts do not match the stored layout")
        if metadata.get("feature_dim") != 10 * saved_hidden_size:
            raise ValueError("raw10 hidden-state metadata feature_dim mismatch")
        if metadata.get("capture_feature_dim") != 10 * saved_hidden_size:
            raise ValueError("raw10 hidden-state metadata capture_feature_dim mismatch")
        if metadata.get("train_feature_dim") != 5 * saved_hidden_size:
            raise ValueError("raw10 hidden-state metadata train_feature_dim mismatch")
        if str(metadata.get("dtype", "")).removeprefix("torch.") != "bfloat16":
            raise ValueError("raw10 hidden-state metadata dtype must be bfloat16")
    else:
        if metadata.get("schema_version") != MIXED_HIDDEN_STATE_SCHEMA_VERSION:
            raise ValueError("hidden-state metadata must use a supported mixed cache schema")
        saved_visual = _mixed_layer_ids(
            metadata.get("visual_target_layer_ids", []),
            field_name="metadata.visual_target_layer_ids",
        )
        saved_text = _mixed_layer_ids(
            metadata.get("text_target_layer_ids", []),
            field_name="metadata.text_target_layer_ids",
        )
        if saved_visual != visual_ids:
            raise ValueError("hidden-state metadata visual_target_layer_ids mismatch")
        if saved_text != text_ids:
            raise ValueError("hidden-state metadata text_target_layer_ids mismatch")
        if metadata.get("target_layer_ids") != list(saved_text):
            raise ValueError("hidden-state metadata target_layer_ids must match text layer IDs")
        expected_capture_ids = sorted((*visual_ids, *text_ids))
        if metadata.get("capture_layer_ids") != expected_capture_ids:
            raise ValueError("hidden-state metadata capture_layer_ids mismatch")
        if metadata.get("num_layers") != 5 or metadata.get("num_capture_layers") != 10:
            raise ValueError("hidden-state metadata layer counts do not match the mixed layout")
        if metadata.get("feature_dim") != 5 * saved_hidden_size:
            raise ValueError("hidden-state metadata feature_dim mismatch")
        if metadata.get("capture_feature_dim") != 10 * saved_hidden_size:
            raise ValueError("hidden-state metadata capture_feature_dim mismatch")

    saved_target_model = metadata.get("target_model")
    if expected_target_model is not None and _normalize_target_model_reference(
        saved_target_model
    ) != _normalize_target_model_reference(expected_target_model):
        raise ValueError(
            "hidden-state metadata target_model mismatch: "
            f"saved={saved_target_model!r}, requested={expected_target_model!r}"
        )

    checks = (
        ("phase", expected_phase),
        ("target_model_fingerprint", target_model_fingerprint(expected_target_model)),
        ("target_model_revision", expected_target_model_revision),
        ("manifest_sha256", expected_manifest_sha256),
        ("preprocessing_fingerprint", expected_preprocessing_fingerprint),
        ("processor_asset_fingerprint", expected_processor_asset_fingerprint),
        ("max_length", expected_max_length),
    )
    for key, expected in checks:
        if expected is not None and metadata.get(key) != expected:
            raise ValueError(
                f"hidden-state metadata {key} mismatch: "
                f"saved={metadata.get(key)!r}, requested={expected!r}"
            )
    if metadata.get("cache_fingerprint") != _mixed_cache_fingerprint(metadata):
        raise ValueError("hidden-state metadata cache_fingerprint is invalid")
    return metadata


def validate_modality_hidden_state_cache(
    root: str | os.PathLike[str],
    *,
    visual_target_layer_ids: str | Sequence[int],
    text_target_layer_ids: str | Sequence[int],
    hidden_size: int | None = None,
    expected_phase: str | None = None,
    expected_target_model: str | None = None,
    expected_target_model_revision: str | None = None,
    expected_manifest_sha256: str | None = None,
    expected_record_count: int | None = None,
    expected_max_length: int | None = None,
    expected_processor_asset_fingerprint: str | None = None,
    validate_raw10_records: bool = False,
    validate_feature_integrity: bool = True,
    feature_files: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate a complete mixed cache against metadata and runtime file listing."""

    root_path = Path(root).expanduser().absolute()
    if expected_processor_asset_fingerprint is None and expected_target_model is not None:
        expected_processor_asset_fingerprint = processor_asset_fingerprint(
            expected_target_model
        )
    metadata = validate_modality_hidden_state_metadata(
        root_path,
        visual_target_layer_ids=visual_target_layer_ids,
        text_target_layer_ids=text_target_layer_ids,
        hidden_size=hidden_size,
        expected_phase=expected_phase,
        expected_target_model=expected_target_model,
        expected_target_model_revision=expected_target_model_revision,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_processor_asset_fingerprint=expected_processor_asset_fingerprint,
        expected_max_length=expected_max_length,
    )
    marker_path = root_path / "capture_complete.json"
    if not marker_path.is_file():
        raise ValueError("capture_complete.json is missing; mixed cache is incomplete")
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid capture completion marker: {exc}") from exc
    if not isinstance(marker, dict):
        raise ValueError("capture completion marker must be a JSON object")

    manifest_sha256 = metadata.get("manifest_sha256")
    if not isinstance(manifest_sha256, str) or not manifest_sha256:
        raise ValueError("mixed cache metadata has no manifest_sha256")
    if marker.get("manifest_sha256") != manifest_sha256:
        raise ValueError("capture completion manifest_sha256 mismatch")
    if (
        expected_manifest_sha256 is not None
        and marker.get("manifest_sha256") != expected_manifest_sha256
    ):
        raise ValueError("capture completion manifest_sha256 mismatch")
    if marker.get("cache_fingerprint") != metadata.get("cache_fingerprint"):
        raise ValueError("capture completion cache_fingerprint mismatch")

    record_count = marker.get("record_count")
    if isinstance(record_count, bool) or not isinstance(record_count, int) or record_count < 1:
        raise ValueError("capture completion record_count must be a positive integer")
    if expected_record_count is not None and record_count != expected_record_count:
        raise ValueError(
            "capture completion record_count does not match manifest: "
            f"saved={record_count}, expected={expected_record_count}"
        )

    # Match OfflineManifestReader.list_feature_files exactly: every .ckpt file
    # anywhere below the root becomes a training sample. Require those files
    # to be precisely the indexed records emitted by the LLaVA capture writer.
    from specforge.runtime.data_plane.offline_reader import list_feature_files

    if feature_files is None:
        feature_files = list_feature_files(str(root_path))
    else:
        feature_files = [os.fspath(feature_path) for feature_path in feature_files]
    saved_indices: list[int] = []
    raw10 = metadata.get("feature_layout") == RAW10_FEATURE_LAYOUT
    if raw10 and validate_raw10_records:
        from specforge.runtime.data_plane.feature_store import load_feature_file
    if validate_feature_integrity and not (raw10 and validate_raw10_records):
        from specforge.runtime.data_plane.feature_store import validate_feature_file_envelope

    for feature_path in feature_files:
        if validate_feature_integrity and not (raw10 and validate_raw10_records):
            validate_feature_file_envelope(feature_path)
        relative_path = Path(feature_path).relative_to(root_path)
        match = re.fullmatch(r"rows_(\d+)-(\d+)/data_(\d+)\.ckpt(?:\.gz)?", str(relative_path))
        if match is None:
            raise ValueError(
                "feature file does not follow the mixed-cache record layout "
                f"consumed by the runtime reader: {relative_path}"
            )
        group_start, group_end, index = (int(value) for value in match.groups())
        expected_group_start = (index // 2000) * 2000
        if (group_start, group_end) != (expected_group_start, expected_group_start + 2000):
            raise ValueError(f"feature cache record has an invalid row group: {relative_path}")
        if validate_raw10_records and raw10:
            try:
                if not os.fspath(feature_path).endswith(".gz"):
                    from specforge.runtime.data_plane.feature_store import (
                        validate_feature_file_envelope,
                    )

                    validate_feature_file_envelope(feature_path)
                record = load_feature_file(feature_path)
                validate_raw10_hidden_state_record(
                    record,
                    capture_layer_ids=metadata["capture_layer_ids"],
                    hidden_size=int(metadata["hidden_size"]),
                )
            except Exception as exc:
                raise ValueError(
                    f"invalid raw10 feature record {relative_path}: {exc}"
                ) from exc
        saved_indices.append(index)

    if len(saved_indices) != len(set(saved_indices)):
        raise ValueError("feature cache contains duplicate record indices")
    expected_indices = set(range(record_count))
    actual_indices = set(saved_indices)
    if actual_indices != expected_indices:
        missing = sorted(expected_indices - actual_indices)[:10]
        extra = sorted(actual_indices - expected_indices)[:10]
        raise ValueError(
            "feature cache record coverage mismatch: "
            f"missing={missing}, extra={extra}"
        )
    return metadata


__all__ = [
    "HIDDEN_STATE_METADATA_FILENAME",
    "HIDDEN_STATE_SCHEMA_VERSION",
    "MIXED_HIDDEN_STATE_SCHEMA_VERSION",
    "RAW10_HIDDEN_STATE_SCHEMA_VERSION",
    "RAW10_FEATURE_LAYOUT",
    "build_hidden_state_metadata",
    "build_modality_hidden_state_metadata",
    "build_raw10_hidden_state_metadata",
    "load_hidden_state_metadata",
    "parse_target_layer_ids",
    "processor_asset_fingerprint",
    "resolve_dflash_config",
    "target_model_fingerprint",
    "validate_hidden_state_metadata",
    "validate_modality_hidden_state_cache",
    "validate_modality_hidden_state_metadata",
    "validate_raw10_hidden_state_record",
    "write_hidden_state_metadata",
]
