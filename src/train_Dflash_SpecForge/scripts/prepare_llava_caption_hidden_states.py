#!/usr/bin/env python3
"""Capture Qwen2.5-VL LLaVA caption features for DFlash or MSD."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import gzip
import hashlib
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
import torch.distributed as dist
from tqdm.auto import tqdm

from specforge.distributed import destroy_distributed, get_dp_group, init_distributed
from specforge.offline_capture import load_offline_capture
from specforge.qwen25vl import prepare_training_example, safe_image_path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from src.Dflash_sparrow.feature_layout import (
    validate_sparrow_v2_config,
    visual_token_ids_from_config,
    visual_token_mask_from_input_ids,
)


def _load_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid manifest JSON at line {line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"manifest line {line_number} is not an object")
            records.append(record)
    return records


def _save_record(path: Path, record: dict[str, torch.Tensor], compress: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        if compress:
            with gzip.open(temporary, "wb", compresslevel=6) as handle:
                torch.save(record, handle)
        else:
            torch.save(record, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _raw10_feature_payload(
    captured_hidden_states: torch.Tensor,
    visual_token_mask: torch.Tensor,
    *,
    capture_layer_ids: list[int],
    feature_layout,
) -> dict[str, torch.Tensor]:
    """Keep the complete ordered ten-layer capture for CPU-side repacking."""

    if tuple(capture_layer_ids) != feature_layout.capture_layer_ids:
        raise ValueError("capture_layer_ids do not match the resolved Sparrow layout")
    if captured_hidden_states.dtype != torch.bfloat16:
        raise ValueError("raw10 hidden states must use bfloat16 storage")
    if captured_hidden_states.ndim != 2:
        raise ValueError("raw10 hidden states must have shape [sequence, channels]")
    if captured_hidden_states.shape[-1] != feature_layout.capture_dim:
        raise ValueError(
            "raw10 hidden width does not match capture layer IDs: "
            f"{captured_hidden_states.shape[-1]} != {feature_layout.capture_dim}"
        )
    if not torch.is_tensor(visual_token_mask) or visual_token_mask.dtype != torch.bool:
        raise ValueError("visual_token_mask must have boolean dtype")
    if tuple(visual_token_mask.shape) != tuple(captured_hidden_states.shape[:-1]):
        raise ValueError("visual_token_mask length must match raw10 hidden states")
    return {
        "hidden_states": captured_hidden_states.cpu().contiguous(),
        "visual_token_mask": visual_token_mask.cpu().contiguous(),
    }


def _output_path(root: Path, index: int, compress: bool) -> Path:
    group_start = (index // 2000) * 2000
    suffix = ".ckpt.gz" if compress else ".ckpt"
    return root / f"rows_{group_start}-{group_start + 2000}" / f"data_{index}{suffix}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-model-path", required=True)
    parser.add_argument("--strategy", choices=("dflash", "msd"), default="dflash")
    parser.add_argument("--draft-model-config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--image-min-pixels", type=int, default=200704)
    parser.add_argument("--image-max-pixels", type=int, default=200704)
    parser.add_argument("--expected-records", type=int, default=68000)
    parser.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="must be 1; use data parallel ranks to scale cache capture",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-preprocess-workers", type=int, default=4)
    parser.add_argument("--preprocess-queue-size", type=int, default=32)
    parser.add_argument("--num-io-threads", type=int, default=4)
    parser.add_argument("--io-queue-size", type=int, default=64)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--compress", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--phase",
        choices=("phase1", "phase2"),
        default="phase2",
        help="Phase provenance recorded in hidden-state metadata.",
    )
    parser.add_argument("--dist-timeout", type=int, default=2000)
    parser.add_argument(
        "--sglang-attention-backend",
        default=None,
        help="Attention backend used by the offline SGLang capture",
    )
    parser.add_argument(
        "--sglang-sampling-backend",
        default=None,
        help="Sampling backend used by the offline SGLang capture",
    )
    parser.add_argument(
        "--sglang-mm-attention-backend",
        default=None,
        help="Multimodal attention backend used by the offline SGLang capture",
    )
    parser.add_argument(
        "--sglang-mem-fraction-static",
        type=float,
        default=0.4,
        help="GPU memory fraction reserved for SGLang weights and KV cache",
    )
    return parser.parse_args()


def _offline_capture_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs = {
        "mem_fraction_static": args.sglang_mem_fraction_static,
    }
    for key in (
        "attention_backend",
        "sampling_backend",
        "mm_attention_backend",
    ):
        value = getattr(args, f"sglang_{key}")
        if value is not None:
            kwargs[key] = value
    return kwargs


def _resolve_capture_layer_ids(
    draft_config: dict[str, Any], *, strategy: str
) -> tuple[list[int], Any | None]:
    if strategy != "dflash":
        return [0], None
    method = draft_config.get("dflash_config") or {}
    if method.get("conditioning_type") == "modality_specific":
        layout = validate_sparrow_v2_config(draft_config)
        return list(layout.capture_layer_ids), layout
    return list(method.get("target_layer_ids", ())), None


def _file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _preprocessing_fingerprint(
    args: argparse.Namespace,
    processor: Any,
    target_config: Any,
    *,
    processor_assets_fingerprint: str | None = None,
    image_source_fingerprint: str | None = None,
) -> str:
    from specforge.hidden_state import processor_asset_fingerprint

    if processor_assets_fingerprint is None:
        processor_assets_fingerprint = processor_asset_fingerprint(
            args.target_model_path
        )
    payload = {
        "max_length": int(args.max_length),
        "image_min_pixels": int(args.image_min_pixels),
        "image_max_pixels": int(args.image_max_pixels),
        "processor_class": type(processor).__qualname__,
        "tokenizer_class": type(processor.tokenizer).__qualname__,
        "target_model_revision": getattr(target_config, "_commit_hash", None),
        "processor_asset_fingerprint": processor_assets_fingerprint,
        "image_source_fingerprint": image_source_fingerprint,
        "image_token_id": getattr(target_config, "image_token_id", None),
        "video_token_id": getattr(target_config, "video_token_id", None),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _image_source_fingerprint(
    records: list[dict[str, Any]],
    image_root: str | os.PathLike[str],
) -> str:
    """Hash the referenced image contents so same-name replacements invalidate cache."""

    image_digests: dict[str, str] = {}
    for record in records:
        relative_path = record.get("image")
        if not isinstance(relative_path, str) or not relative_path:
            raise ValueError("each raw10 manifest record must name an image")
        if relative_path not in image_digests:
            image_digests[relative_path] = _file_sha256(
                safe_image_path(image_root, relative_path)
            )
    encoded = json.dumps(
        list(image_digests.items()), separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _clear_capture_rows(output_root: Path) -> None:
    """Remove feature rows and completion state before changing cache provenance."""

    row_paths = set(output_root.rglob("*.ckpt")) | set(output_root.rglob("*.ckpt.gz"))
    for row_path in row_paths:
        row_path.unlink()
    (output_root / "capture_complete.json").unlink(missing_ok=True)


def _validate_capture_compression_mode(
    output_root: Path,
    *,
    compress: bool,
    overwrite: bool,
) -> bool:
    """Reject a resume that would mix compressed and plain feature rows.

    Returns whether an explicit overwrite must clear rows before capture. This
    check is read-only so every distributed rank can perform it before joining
    the process group.
    """

    if not output_root.is_dir():
        return False
    conflicting_suffix = ".ckpt" if compress else ".ckpt.gz"
    conflicting_rows = sorted(
        path
        for path in output_root.rglob(f"data_*{conflicting_suffix}")
        if path.is_file()
    )
    if not conflicting_rows:
        return False
    if not overwrite:
        raise ValueError(
            "existing feature rows use a different compression mode; resume with "
            "the original --compress setting or pass --overwrite to rebuild the cache"
        )
    return True


def _write_capture_metadata_if_required(
    *,
    output_root: Path,
    strategy: str,
    layer_ids: list[int],
    target_config: Any,
    phase: str,
    target_model_path: str,
    draft_config: dict[str, Any] | None = None,
    manifest_sha256: str | None = None,
    preprocessing_fingerprint: str | None = None,
    processor_assets_fingerprint: str | None = None,
    max_length: int | None = None,
    overwrite: bool = False,
) -> Path | None:
    """Initialize DFlash cache provenance before any feature record is written."""

    if strategy != "dflash":
        return None

    from specforge.hidden_state import (
        HIDDEN_STATE_METADATA_FILENAME,
        build_raw10_hidden_state_metadata,
        build_hidden_state_metadata,
        target_model_fingerprint,
        write_hidden_state_metadata,
    )

    text_config = getattr(target_config, "text_config", target_config)
    method = (draft_config or {}).get("dflash_config") or {}
    if method.get("conditioning_type") == "modality_specific":
        metadata = build_raw10_hidden_state_metadata(
            capture_layer_ids=layer_ids,
            hidden_size=int(text_config.hidden_size),
            phase=phase,
            target_model=target_model_path,
            target_model_revision=getattr(target_config, "_commit_hash", None),
            manifest_sha256=manifest_sha256,
            preprocessing_fingerprint=preprocessing_fingerprint,
            processor_asset_fingerprint=processor_assets_fingerprint,
            max_length=max_length,
            dtype="bfloat16",
        )
    else:
        metadata = build_hidden_state_metadata(
            target_layer_ids=layer_ids,
            hidden_size=int(text_config.hidden_size),
            phase=phase,
            target_model=target_model_path,
            target_model_revision=getattr(target_config, "_commit_hash", None),
            dtype=str(
                getattr(
                    text_config,
                    "torch_dtype",
                    getattr(text_config, "dtype", None),
                )
            ),
            layer_indexing="qwen25vl_hf_decoder_zero_based",
            expected_count=5,
        )
        metadata["target_model_fingerprint"] = target_model_fingerprint(target_model_path)

    metadata_path = output_root / HIDDEN_STATE_METADATA_FILENAME
    existing = None
    if metadata_path.exists():
        try:
            existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            if not overwrite:
                raise
        if existing == metadata and not overwrite:
            return metadata_path
        if (
            not overwrite
            and method.get("conditioning_type") != "modality_specific"
            and isinstance(existing, dict)
            and "target_model_fingerprint" not in existing
            and existing == {
                key: value for key, value in metadata.items()
                if key != "target_model_fingerprint"
            }
        ):
            # A legacy cache only recorded the target path. Preserve that contract.
            return metadata_path
        if existing != metadata and not overwrite:
            raise ValueError(
                "existing hidden-state metadata differs from the requested capture; "
                "use a new cache root or explicitly overwrite it"
            )
    elif not overwrite:
        existing_records = list(output_root.glob("rows_*/data_*.ckpt*"))
        if existing_records:
            raise ValueError(
                "partial feature records exist without capture metadata; "
                "use a new cache root or explicitly overwrite the cache"
            )
    if overwrite and existing != metadata:
        _clear_capture_rows(output_root)
    return write_hidden_state_metadata(output_root, metadata)


def _validate_raw10_capture_file(
    path: Path,
    *,
    capture_layer_ids: list[int],
    hidden_size: int,
) -> None:
    from specforge.hidden_state import validate_raw10_hidden_state_record
    from specforge.runtime.data_plane.feature_store import (
        load_feature_file,
        validate_feature_file_envelope,
    )

    try:
        if not os.fspath(path).endswith(".gz"):
            validate_feature_file_envelope(path)
        record = load_feature_file(os.fspath(path))
        validate_raw10_hidden_state_record(
            record,
            capture_layer_ids=capture_layer_ids,
            hidden_size=hidden_size,
        )
    except Exception as exc:
        raise ValueError(f"invalid raw10 capture record {path}: {exc}") from exc


def _write_capture_completion(
    output_root: Path,
    *,
    manifest_sha256: str,
    record_count: int,
    cache_fingerprint: str | None,
) -> Path:
    payload = {
        "manifest_sha256": manifest_sha256,
        "record_count": int(record_count),
        "cache_fingerprint": cache_fingerprint,
    }
    path = output_root / "capture_complete.json"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _collate_prepared(
    prepared_batch: list[dict[str, Any]],
    *,
    pad_token_id: int,
) -> tuple[dict[str, torch.Tensor], list[dict[str, torch.Tensor]], list[int]]:
    """Right-pad variable-length multimodal samples for one SGLang batch."""

    lengths = [int(item["input_ids"].shape[-1]) for item in prepared_batch]
    max_length = max(lengths)
    batch_size = len(prepared_batch)
    input_template = prepared_batch[0]["input_ids"]
    input_ids = torch.full(
        (batch_size, max_length),
        pad_token_id,
        dtype=input_template.dtype,
    )
    attention_mask = torch.zeros_like(input_ids)
    loss_mask = torch.zeros((batch_size, max_length), dtype=torch.float32)
    position_ids = torch.zeros(
        (3, batch_size, max_length),
        dtype=prepared_batch[0]["position_ids"].dtype,
    )
    multimodal_inputs: list[dict[str, torch.Tensor]] = []

    for row, (prepared, length) in enumerate(zip(prepared_batch, lengths)):
        input_ids[row, :length] = prepared["input_ids"][0]
        attention_mask[row, :length] = prepared["attention_mask"][0]
        loss_mask[row, :length] = prepared["loss_mask"][0]
        positions = prepared["position_ids"]
        if positions.ndim == 3:
            positions = positions[:, 0]
        position_ids[:, row, :length] = positions
        multimodal_inputs.append(prepared["multimodal_inputs"])

    return (
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "loss_mask": loss_mask,
            "position_ids": position_ids,
        },
        multimodal_inputs,
        lengths,
    )


def _iter_prepared_records(
    *,
    indices: range,
    records: list[dict[str, Any]],
    processor: Any,
    processor_factory: Callable[[], Any],
    target_config: Any,
    output_root: Path,
    compress: bool,
    overwrite: bool,
    image_root: str,
    max_length: int,
    image_min_pixels: int,
    image_max_pixels: int,
    num_workers: int,
    queue_size: int,
    existing_record_validator: Callable[[Path], None] | None = None,
) -> Iterator[tuple[int, dict[str, Any], dict[str, Any] | None, Exception | None, bool]]:
    """Prepare records concurrently with bounded CPU/RAM prefetch."""

    worker_state = threading.local()

    def get_processor():
        if num_workers <= 1:
            return processor
        if not hasattr(worker_state, "processor"):
            worker_state.processor = processor_factory()
        return worker_state.processor

    def prepare(index: int):
        record = records[index]
        output_file = _output_path(output_root, index, compress)
        other_compression_file = _output_path(output_root, index, not compress)
        if other_compression_file.exists():
            if not overwrite:
                raise ValueError(
                    "existing feature record uses a different compression mode: "
                    f"{other_compression_file}; pass overwrite=True to rebuild it"
                )
            other_compression_file.unlink()
        if output_file.exists() and not overwrite:
            try:
                if existing_record_validator is not None:
                    existing_record_validator(output_file)
                else:
                    from specforge.runtime.data_plane.feature_store import (
                        validate_feature_file_envelope,
                    )

                    validate_feature_file_envelope(output_file)
            except ValueError:
                # Rebuild a damaged record instead of silently treating it as
                # complete. _save_record publishes the replacement atomically.
                pass
            else:
                return index, record, None, None, True
        try:
            prepared = prepare_training_example(
                get_processor(),
                target_config,
                record,
                image_root=image_root,
                max_length=max_length,
                image_min_pixels=image_min_pixels,
                image_max_pixels=image_max_pixels,
            )
            return index, record, prepared, None, False
        except (FileNotFoundError, ValueError) as exc:
            return index, record, None, exc, False

    if num_workers <= 1:
        for index in indices:
            yield prepare(index)
        return

    index_iterator = iter(indices)
    pending: deque[Future] = deque()
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        while len(pending) < queue_size:
            try:
                pending.append(executor.submit(prepare, next(index_iterator)))
            except StopIteration:
                break
        while pending:
            yield pending.popleft().result()
            try:
                pending.append(executor.submit(prepare, next(index_iterator)))
            except StopIteration:
                pass


def main() -> int:
    args = parse_args()
    if args.tp_size != 1:
        raise ValueError(
            "LLaVA feature capture currently requires --tp-size 1; "
            "scale with data-parallel GPUs"
        )
    if not 0 < args.sglang_mem_fraction_static <= 1:
        raise ValueError("--sglang-mem-fraction-static must be in (0, 1]")
    for name in (
        "batch_size",
        "preprocess_queue_size",
        "num_io_threads",
        "io_queue_size",
    ):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.num_preprocess_workers < 0:
        raise ValueError("--num-preprocess-workers must be non-negative")
    records = _load_jsonl(args.manifest)
    if args.expected_records and len(records) != args.expected_records:
        raise ValueError(
            f"expected {args.expected_records} manifest records, found {len(records)}"
        )
    with open(args.draft_model_config, encoding="utf-8") as handle:
        draft_config = json.load(handle)
    layer_ids, feature_layout = _resolve_capture_layer_ids(
        draft_config,
        strategy=args.strategy,
    )
    manifest_sha256 = _file_sha256(args.manifest)
    output_root = Path(args.output_path).expanduser().resolve()
    compression_mode_changed = _validate_capture_compression_mode(
        output_root,
        compress=args.compress,
        overwrite=args.overwrite,
    )

    init_distributed(timeout=args.dist_timeout, tp_size=args.tp_size)
    dp_group = get_dp_group()
    rank = dist.get_rank(dp_group)
    world_size = dist.get_world_size(dp_group)
    output_root.mkdir(parents=True, exist_ok=True)

    try:
        from transformers import AutoConfig, AutoProcessor

        target_config = AutoConfig.from_pretrained(
            args.target_model_path,
            trust_remote_code=args.trust_remote_code,
        )
        processor = AutoProcessor.from_pretrained(
            args.target_model_path,
            trust_remote_code=args.trust_remote_code,
        )
        if rank == 0:
            if compression_mode_changed:
                _clear_capture_rows(output_root)
            from specforge.hidden_state import processor_asset_fingerprint

            processor_assets_fingerprint = processor_asset_fingerprint(
                args.target_model_path
            )
            preprocessing_fingerprint = _preprocessing_fingerprint(
                args,
                processor,
                target_config,
                processor_assets_fingerprint=processor_assets_fingerprint,
                image_source_fingerprint=(
                    _image_source_fingerprint(records, args.image_root)
                    if feature_layout is not None
                    else None
                ),
            )
            metadata_path = _write_capture_metadata_if_required(
                output_root=output_root,
                strategy=args.strategy,
                layer_ids=layer_ids,
                target_config=target_config,
                phase=args.phase,
                target_model_path=args.target_model_path,
                draft_config=draft_config,
                manifest_sha256=manifest_sha256,
                preprocessing_fingerprint=preprocessing_fingerprint,
                processor_assets_fingerprint=processor_assets_fingerprint,
                max_length=args.max_length,
                overwrite=args.overwrite,
            )
            if args.strategy == "dflash":
                completion_path = output_root / "capture_complete.json"
                completion_path.unlink(missing_ok=True)
        dist.barrier(group=dp_group)
        capture = load_offline_capture(
            args.target_model_path,
            trust_remote_code=args.trust_remote_code,
            enable_return_hidden_states=True,
            disable_cuda_graph=True,
            chunked_prefill_size=-1,
            tp_size=args.tp_size,
            max_running_requests=args.batch_size,
            max_total_tokens=args.batch_size * args.max_length,
            **_offline_capture_kwargs(args),
        )
        capture.set_capture_layers(layer_ids, capture_method=args.strategy)

        processed = 0
        skipped = 0
        local_indices = range(rank, len(records), world_size)
        progress = tqdm(
            total=len(local_indices),
            desc=f"Capture LLaVA (rank {rank} shard)",
            unit="sample",
            dynamic_ncols=True,
            mininterval=0.5,
            disable=rank != 0,
        )
        device = torch.device("cuda", torch.cuda.current_device())
        pad_token_id = processor.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = processor.tokenizer.eos_token_id or 0
        pending_saves: deque[Future] = deque()
        prepared_batch: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
        existing_record_validator = None
        if feature_layout is not None:
            existing_record_validator = lambda path: _validate_raw10_capture_file(
                path,
                capture_layer_ids=layer_ids,
                hidden_size=feature_layout.hidden_size,
            )

        with ThreadPoolExecutor(max_workers=args.num_io_threads) as io_executor:
            def submit_save(path: Path, payload: dict[str, torch.Tensor]) -> None:
                while len(pending_saves) >= args.io_queue_size:
                    pending_saves.popleft().result()
                pending_saves.append(
                    io_executor.submit(_save_record, path, payload, args.compress)
                )

            def capture_batch() -> None:
                nonlocal processed
                if not prepared_batch:
                    return
                prepared_values = [item[2] for item in prepared_batch]
                cpu_batch, media_batch, lengths = _collate_prepared(
                    prepared_values,
                    pad_token_id=int(pad_token_id),
                )
                gpu_batch = {
                    key: value.to(device, non_blocking=True)
                    for key, value in cpu_batch.items()
                }
                gpu_media = [
                    {
                        key: value.to(device, non_blocking=True)
                        for key, value in media.items()
                        if torch.is_tensor(value)
                    }
                    for media in media_batch
                ]
                captured = capture.capture(
                    **gpu_batch,
                    multimodal_inputs=gpu_media,
                )
                for row, ((index, _, prepared), length) in enumerate(
                    zip(prepared_batch, lengths)
                ):
                    hidden = (
                        captured.hidden_states[row, :length]
                        if args.strategy == "dflash"
                        else captured.last_hidden_states[row, :length]
                    )
                    if hidden.ndim != 2:
                        raise ValueError(
                            f"captured hidden states have shape {tuple(hidden.shape)}"
                        )
                    positions = prepared["position_ids"]
                    if positions.ndim == 3:
                        positions = positions[:, 0]
                    payload = {
                        "input_ids": prepared["input_ids"][0].to(torch.int32),
                        "loss_mask": prepared["loss_mask"][0].to(torch.float32),
                        "position_ids": positions.to(torch.int32),
                    }
                    if args.strategy == "dflash":
                        if feature_layout is not None:
                            visual_token_mask = visual_token_mask_from_input_ids(
                                prepared["input_ids"][0],
                                visual_token_ids=visual_token_ids_from_config(
                                    target_config
                                ),
                            )
                            payload.update(
                                _raw10_feature_payload(
                                    hidden,
                                    visual_token_mask,
                                    capture_layer_ids=layer_ids,
                                    feature_layout=feature_layout,
                                )
                            )
                        else:
                            payload["hidden_states"] = hidden.cpu().contiguous()
                    else:
                        from specforge.algorithms.msd.data import (
                            validate_msd_capture_record,
                        )

                        payload.update(
                            target_hidden_state=hidden.cpu().unsqueeze(0).contiguous(),
                            input_embeddings=(
                                captured.input_embeddings[row, :length]
                                .cpu()
                                .unsqueeze(0)
                                .contiguous()
                            ),
                            visual_token_mask=(
                                captured.visual_token_mask[row, :length]
                                .cpu()
                                .to(torch.bool)
                            ),
                        )
                        validate_msd_capture_record(payload)
                    submit_save(
                        _output_path(output_root, index, args.compress),
                        payload,
                    )
                processed += len(prepared_batch)
                progress.update(len(prepared_batch))
                prepared_batch.clear()

            for index, record, prepared, error, exists in _iter_prepared_records(
                indices=local_indices,
                records=records,
                processor=processor,
                processor_factory=lambda: AutoProcessor.from_pretrained(
                    args.target_model_path,
                    trust_remote_code=args.trust_remote_code,
                ),
                target_config=target_config,
                output_root=output_root,
                compress=args.compress,
                overwrite=args.overwrite,
                image_root=args.image_root,
                max_length=args.max_length,
                image_min_pixels=args.image_min_pixels,
                image_max_pixels=args.image_max_pixels,
                num_workers=args.num_preprocess_workers,
                queue_size=args.preprocess_queue_size,
                existing_record_validator=existing_record_validator,
            ):
                if exists:
                    processed += 1
                    progress.update(1)
                elif error is not None:
                    skipped += 1
                    progress.update(1)
                    print(f"[rank={rank}] skip id={record.get('id', index)}: {error}")
                else:
                    prepared_batch.append((index, record, prepared))
                    if len(prepared_batch) >= args.batch_size:
                        capture_batch()
                if rank == 0:
                    progress.set_postfix(
                        processed=processed,
                        skipped=skipped,
                        pending_io=len(pending_saves),
                        refresh=False,
                    )
            capture_batch()
            while pending_saves:
                pending_saves.popleft().result()
        progress.close()
        counts = torch.tensor([processed, skipped], device="cuda", dtype=torch.long)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=dp_group)
        if rank == 0:
            print(
                f"captured={int(counts[0])} skipped={int(counts[1])} "
                f"records={len(records)} output={output_root}"
            )
        dist.barrier(group=dp_group)
        if int(counts[1]) != 0:
            raise RuntimeError(
                f"capture produced {int(counts[1])} skipped records; "
                "the strict 68k pipeline refuses a partial feature set"
            )
        if rank == 0:
            if args.strategy == "dflash":
                metadata = json.loads(
                    (output_root / "hidden_state_metadata.json").read_text(
                        encoding="utf-8"
                    )
                )
                _write_capture_completion(
                    output_root,
                    manifest_sha256=manifest_sha256,
                    record_count=int(counts[0]),
                    cache_fingerprint=metadata.get("cache_fingerprint"),
                )
                print(f"Hidden-state metadata written to {output_root}")
        dist.barrier(group=dp_group)
    finally:
        destroy_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
