#!/usr/bin/env python3
"""Tokenize a LLaVA manifest and validate feature-cache capacity."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import sys

from tqdm.auto import tqdm

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from specforge.qwen25vl import prepare_training_example

try:
    from Dflash_sparrow.feature_layout import validate_sparrow_v2_config
    from Dflash_sparrow.prompting import (
        augment_sparrow_phase2_prompt,
        require_untruncated_sparrow_phase2_responses,
        validate_sparrow_phase2_response,
    )
except ModuleNotFoundError:
    from src.Dflash_sparrow.feature_layout import validate_sparrow_v2_config
    from src.Dflash_sparrow.prompting import (
        augment_sparrow_phase2_prompt,
        require_untruncated_sparrow_phase2_responses,
        validate_sparrow_phase2_response,
    )


def estimate_feature_storage(
    *,
    total_tokens: int,
    draft_config: dict,
    capture_batch_size: int = 16,
    max_length: int = 3072,
) -> dict[str, int]:
    """Estimate persisted mixed rows and the per-batch ten-layer capture bound."""

    if total_tokens < 0 or capture_batch_size < 1 or max_length < 1:
        raise ValueError("token count, capture batch size, and max length are invalid")
    hidden_size = int(draft_config["hidden_size"])
    method = draft_config.get("dflash_config") or {}
    if method.get("conditioning_type") == "modality_specific":
        layout = validate_sparrow_v2_config(draft_config)
        feature_count = len(layout.text_target_layer_ids)
        capture_layer_count = len(layout.capture_layer_ids)
        stored_feature_count = capture_layer_count
    else:
        feature_count = len(method.get("target_layer_ids", ()))
        capture_layer_count = feature_count
        stored_feature_count = feature_count
    if (
        feature_count < 1
        or capture_layer_count < feature_count
        or stored_feature_count < feature_count
    ):
        raise ValueError("draft config does not define valid hidden-state layer lists")
    return {
        "hidden_size": hidden_size,
        "target_feature_count": feature_count,
        "stored_feature_count": stored_feature_count,
        "capture_layer_count": capture_layer_count,
        "raw_hidden_state_bytes": total_tokens * stored_feature_count * hidden_size * 2,
        "unpacked_capture_bytes": total_tokens * capture_layer_count * hidden_size * 2,
        "capture_peak_bytes_upper_bound": (
            capture_batch_size * max_length * capture_layer_count * hidden_size * 2
        ),
    }


def estimate_resume_write_storage(
    *,
    sample_lengths: list[int],
    draft_config: dict,
    feature_root: str | Path,
    capture_ranks: int,
    io_threads: int,
    compress: bool,
) -> dict[str, int]:
    """Budget only missing rows and concurrent replacement temporaries on resume."""

    if capture_ranks < 1 or io_threads < 1:
        raise ValueError("capture ranks and I/O threads must be positive")
    root = Path(feature_root).expanduser()
    method = draft_config.get("dflash_config") or {}
    modality_specific = method.get("conditioning_type") == "modality_specific"
    layout = validate_sparrow_v2_config(draft_config) if modality_specific else None
    stored_layers = len(layout.capture_layer_ids) if layout is not None else len(
        method.get("target_layer_ids", ())
    )
    hidden_size = int(draft_config["hidden_size"])
    metadata_path = root / "hidden_state_metadata.json"
    metadata = None
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid cache metadata during resume preflight: {exc}") from exc
    existing_files = list(root.glob("rows_*/data_*.ckpt*"))
    if existing_files and metadata is None:
        raise ValueError("resume cache has feature rows but no hidden-state metadata")

    if layout is not None and metadata is not None:
        if metadata.get("feature_layout") != "raw10_layer_major_v1":
            raise ValueError("Sparrow resume requires a raw10 cache; use a new cache root")
        capture_ids = metadata.get("capture_layer_ids")
        if capture_ids != list(layout.capture_layer_ids):
            raise ValueError("resume raw10 capture layer IDs differ from the draft config")
    else:
        capture_ids = None

    from specforge.runtime.data_plane.feature_store import (
        load_feature_file,
        validate_feature_file_envelope,
    )
    from specforge.hidden_state import validate_raw10_hidden_state_record

    expected_suffix = ".ckpt.gz" if compress else ".ckpt"
    other_suffix = ".ckpt" if compress else ".ckpt.gz"
    dirty_indices: list[int] = []
    missing_indices: list[int] = []
    invalid_indices: list[int] = []
    invalid_paths: dict[int, Path] = {}
    for index in range(len(sample_lengths)):
        group_start = (index // 2000) * 2000
        row_dir = root / f"rows_{group_start}-{group_start + 2000}"
        feature_path = row_dir / f"data_{index}{expected_suffix}"
        other_path = row_dir / f"data_{index}{other_suffix}"
        if feature_path.exists() and other_path.exists():
            raise ValueError(f"resume cache has both compressed and uncompressed row {index}")
        if other_path.exists() and not feature_path.exists():
            raise ValueError(
                "resume compression mode differs from existing feature rows; "
                "keep SPECFORGE_COMPRESS unchanged"
            )
        if not feature_path.exists():
            missing_indices.append(index)
            dirty_indices.append(index)
            continue
        try:
            if not feature_path.name.endswith(".gz"):
                validate_feature_file_envelope(feature_path)
            record = load_feature_file(str(feature_path))
            if capture_ids is not None:
                validate_raw10_hidden_state_record(
                    record,
                    capture_layer_ids=capture_ids,
                    hidden_size=hidden_size,
                )
        except Exception:
            dirty_indices.append(index)
            invalid_indices.append(index)
            invalid_paths[index] = feature_path

    max_row_bytes = max(
        (sample_lengths[index] * stored_layers * hidden_size * 2 for index in dirty_indices),
        default=0,
    )
    missing_bytes = sum(
        sample_lengths[index] * stored_layers * hidden_size * 2
        for index in missing_indices
    )
    replacement_growth_bytes = 0
    for index in invalid_indices:
        try:
            current_size = invalid_paths[index].stat().st_size
        except OSError:
            current_size = 0
        estimated_size = sample_lengths[index] * stored_layers * hidden_size * 2
        replacement_growth_bytes += max(0, estimated_size - current_size)
    concurrent_writers = min(len(dirty_indices), capture_ranks * io_threads)
    temporary_bytes = max_row_bytes * concurrent_writers
    write_bytes = missing_bytes + replacement_growth_bytes + temporary_bytes
    required_bytes = int(write_bytes * 1.2)
    return {
        "resume_missing_records": len(missing_indices),
        "resume_repaired_records": len(dirty_indices) - len(missing_indices),
        "resume_write_bytes_upper_bound": write_bytes,
        "required_free_bytes_with_margin": required_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--target-model-path", required=True)
    parser.add_argument("--draft-model-config", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--expected-records", type=int, default=68000)
    parser.add_argument("--image-min-pixels", type=int, default=200704)
    parser.add_argument("--image-max-pixels", type=int, default=200704)
    parser.add_argument("--capture-batch-size", type=int, default=16)
    parser.add_argument("--capture-ranks", type=int, default=1)
    parser.add_argument("--io-threads", type=int, default=8)
    parser.add_argument("--compress", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-low-disk", action="store_true")
    args = parser.parse_args(argv)

    from transformers import AutoConfig, AutoProcessor

    records = [
        json.loads(line)
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.expected_records and len(records) != args.expected_records:
        raise ValueError(f"expected {args.expected_records} records, found {len(records)}")
    target_config = AutoConfig.from_pretrained(args.target_model_path)
    processor = AutoProcessor.from_pretrained(args.target_model_path)
    with Path(args.draft_model_config).open(encoding="utf-8") as handle:
        draft_config = json.load(handle)
    text_config = getattr(target_config, "text_config", target_config)
    hidden_size = int(getattr(text_config, "hidden_size"))
    is_sparrow_phase2 = (
        (draft_config.get("dflash_config") or {}).get("conditioning_type")
        == "modality_specific"
        or any("response_model" in record for record in records)
    )
    target_revision = getattr(target_config, "_commit_hash", None)
    if args.capture_batch_size < 1:
        raise ValueError("--capture-batch-size must be positive")

    total_tokens = 0
    truncated = 0
    minimum_response = None
    sample_lengths: list[int] = []
    progress = tqdm(
        records,
        desc="Preflight LLaVA",
        unit="sample",
        dynamic_ncols=True,
        mininterval=0.5,
    )
    for record in progress:
        if is_sparrow_phase2:
            prompt = record.get("prompt")
            if not isinstance(prompt, str) or augment_sparrow_phase2_prompt(prompt) != prompt:
                raise ValueError(
                    f"record {record.get('id')} is missing the Sparrow Phase 2 "
                    "1000-word prompt instruction"
                )
            validate_sparrow_phase2_response(record.get("response"))
            if record.get("response_model") != "Qwen2.5-VL-7B-Instruct":
                raise ValueError(
                    f"record {record.get('id')} was not generated by the Qwen2.5-VL-7B target"
                )
            if record.get("response_target_revision") != target_revision:
                raise ValueError(
                    f"record {record.get('id')} response target revision does not match "
                    "the capture target snapshot"
                )
        prepared = prepare_training_example(
            processor,
            target_config,
            record,
            image_root=args.image_root,
            max_length=args.max_length,
            image_min_pixels=args.image_min_pixels,
            image_max_pixels=args.image_max_pixels,
        )
        length = int(prepared["input_ids"].shape[-1])
        sample_lengths.append(length)
        total_tokens += length
        truncated += int(bool(prepared["response_truncated"]))
        response_tokens = int(prepared["loss_mask"].sum().item())
        minimum_response = (
            response_tokens
            if minimum_response is None
            else min(minimum_response, response_tokens)
        )
        progress.set_postfix(truncated=truncated, refresh=False)

    if is_sparrow_phase2:
        require_untruncated_sparrow_phase2_responses(truncated)

    storage = estimate_feature_storage(
        total_tokens=total_tokens,
        draft_config=draft_config,
        capture_batch_size=args.capture_batch_size,
        max_length=args.max_length,
    )
    if storage["hidden_size"] != hidden_size:
        raise ValueError(
            "draft and target hidden_size differ: "
            f"{storage['hidden_size']} != {hidden_size}"
        )
    raw_bytes = storage["raw_hidden_state_bytes"]
    required_bytes = int(raw_bytes * 1.2)
    resume_stats = {}
    if args.resume:
        resume_stats = estimate_resume_write_storage(
            sample_lengths=sample_lengths,
            draft_config=draft_config,
            feature_root=args.output_path,
            capture_ranks=args.capture_ranks,
            io_threads=args.io_threads,
            compress=args.compress,
        )
        required_bytes = resume_stats["required_free_bytes_with_margin"]
    output_parent = Path(args.output_path).expanduser().resolve().parent
    free_bytes = shutil.disk_usage(output_parent).free
    stats = {
        "records": len(records),
        "total_tokens": total_tokens,
        "truncated_responses": truncated,
        "minimum_response_tokens": minimum_response,
        **storage,
        **resume_stats,
        "required_free_bytes_with_margin": required_bytes,
        "free_bytes": free_bytes,
    }
    print(json.dumps(stats, ensure_ascii=False, sort_keys=True))
    if not args.allow_low_disk and free_bytes < required_bytes:
        raise OSError(
            f"feature cache requires about {required_bytes} bytes but only "
            f"{free_bytes} bytes are free under {output_parent}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
