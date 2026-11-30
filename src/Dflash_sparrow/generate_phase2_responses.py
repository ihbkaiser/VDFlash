#!/usr/bin/env python3
"""Generate Sparrow Phase 2 long responses with the frozen Qwen-VL target.

Input JSONL rows need ``id``, ``image`` and the original ``prompt``. Any source
``response`` field is deliberately ignored. The output is resumable JSONL plus
a provenance sidecar consumed by ``prepare_llava_caption_manifest.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_SPECFORGE_ROOT = _REPOSITORY_ROOT / "src" / "train_Dflash_SpecForge"
for _import_root in (_REPOSITORY_ROOT, _SPECFORGE_ROOT):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from specforge.qwen25vl import prepare_inference_prompt, safe_image_path
from src.Dflash_sparrow.prompting import (
    SPARROW_PHASE2_MIN_RESPONSE_WORDS,
    SPARROW_PHASE2_RESPONSE_INSTRUCTION,
    SPARROW_PHASE2_RESPONSE_PIPELINE,
    augment_sparrow_phase2_prompt,
    sparrow_phase2_user_content,
    validate_sparrow_phase2_response,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Original LLaVA LCS JSONL")
    parser.add_argument("--output", required=True, help="Generated Phase 2 JSONL")
    parser.add_argument("--target-model-path", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--expected-records", type=int, default=68_000)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--image-min-pixels", type=int, default=200704)
    parser.add_argument("--image-max-pixels", type=int, default=200704)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_source(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank JSONL line at {path}:{line_number}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON at {path}:{line_number}: {exc.msg}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"record at line {line_number} must be a JSON object")
            for key in ("id", "image", "prompt"):
                if key not in row:
                    raise ValueError(f"record at line {line_number} is missing {key!r}")
            record_id = str(row["id"])
            if not record_id or record_id in seen_ids:
                raise ValueError(f"record at line {line_number} has an empty or duplicate id")
            image = str(row["image"])
            prompt = row["prompt"]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"record {record_id} has an empty prompt")
            seen_ids.add(record_id)
            records.append(
                {
                    "id": record_id,
                    "image": image,
                    "original_prompt": prompt,
                    "prompt": augment_sparrow_phase2_prompt(prompt),
                }
            )
    return records


def _source_by_id(records: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {record["id"]: record for record in records}


def _validate_existing_output(
    output_path: Path,
    source_records: dict[str, dict[str, str]],
    *,
    target_revision: str | None,
    max_new_tokens: int,
) -> set[str]:
    completed: set[str] = set()
    if not output_path.exists():
        return completed
    with output_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank output JSONL line at {output_path}:{line_number}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid partial output at {output_path}:{line_number}; "
                    "repair or remove the incomplete final line before resuming"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"output record at line {line_number} must be an object")
            record_id = str(row.get("id", ""))
            source = source_records.get(record_id)
            if source is None or record_id in completed:
                raise ValueError(f"output contains an unknown or duplicate id {record_id!r}")
            for key in ("image", "original_prompt", "prompt"):
                if row.get(key) != source[key]:
                    raise ValueError(f"resumed output record {record_id} changed {key}")
            expected_generation = {
                "response_model": "Qwen2.5-VL-7B-Instruct",
                "response_target_revision": target_revision,
                "response_generation_method": "greedy",
                "response_max_new_tokens": max_new_tokens,
            }
            mismatches = [
                key
                for key, value in expected_generation.items()
                if row.get(key) != value
            ]
            if mismatches:
                raise ValueError(
                    f"resumed output record {record_id} has incompatible generation "
                    "metadata: "
                    + ", ".join(mismatches)
                )
            try:
                validate_sparrow_phase2_response(row.get("response"))
            except ValueError as exc:
                raise ValueError(f"resumed output record {record_id}: {exc}") from exc
            completed.add(record_id)
    return completed


def _generation_metadata_path(output_path: Path) -> Path:
    return output_path.with_suffix(output_path.suffix + ".meta.json")


def _generation_progress_path(output_path: Path) -> Path:
    return output_path.with_suffix(output_path.suffix + ".progress.json")


def _write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_target(target_model_path: str):
    model_kwargs = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "attn_implementation": "sdpa",
        "local_files_only": True,
    }
    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            target_model_path, **model_kwargs
        )
    except (AttributeError, ImportError, ValueError):
        try:
            from transformers import AutoModelForVision2Seq
        except ImportError:
            from transformers import AutoModelForCausalLM as AutoModelForVision2Seq
        model = AutoModelForVision2Seq.from_pretrained(
            target_model_path, **model_kwargs
        )
    return model.eval()


def _generate_response(
    model: Any,
    processor: Any,
    target_config: Any,
    record: dict[str, str],
    *,
    image_root: Path,
    max_new_tokens: int,
    image_min_pixels: int,
    image_max_pixels: int,
) -> str:
    message_record = {
        **record,
        "messages": [
            {
                "role": "user",
                "content": sparrow_phase2_user_content(record["prompt"]),
            }
        ],
    }
    # Validate the resolved image before invoking the large target model.
    safe_image_path(image_root, record["image"])
    prepared = prepare_inference_prompt(
        processor,
        target_config,
        message_record,
        image_root=image_root,
        image_min_pixels=image_min_pixels,
        image_max_pixels=image_max_pixels,
    )
    device = model.get_input_embeddings().weight.device
    input_ids = prepared["input_ids"].to(device)
    generation_inputs = {
        "attention_mask": prepared["attention_mask"].to(device),
        "position_ids": prepared["position_ids"].to(device),
    }
    for key, value in prepared["multimodal_inputs"].items():
        generation_inputs[key] = value.to(device) if torch.is_tensor(value) else value

    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            **generation_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    generated_ids = generated[0, input_ids.shape[-1] :]
    if generated_ids.numel() == 0:
        raise ValueError(f"target generated an empty response for {record['id']}")
    eos_token_id = getattr(processor.tokenizer, "eos_token_id", None)
    if (
        generated_ids.numel() >= max_new_tokens
        and eos_token_id is not None
        and int(generated_ids[-1]) != int(eos_token_id)
    ):
        raise ValueError(
            f"target response for {record['id']} hit --max-new-tokens={max_new_tokens}; "
            "increase the generation limit"
        )
    response = processor.tokenizer.decode(
        generated_ids.detach().cpu().tolist(), skip_special_tokens=True
    ).strip()
    try:
        validate_sparrow_phase2_response(response)
    except ValueError as exc:
        raise ValueError(f"target response for {record['id']}: {exc}") from exc
    return response


def _validate_complete_metadata(
    metadata: dict[str, Any],
    *,
    source_sha256: str,
    target_revision: str | None,
    output_path: Path,
    max_new_tokens: int,
    record_count: int,
) -> None:
    expected = {
        "pipeline": SPARROW_PHASE2_RESPONSE_PIPELINE,
        "phase": "phase2_multimodal",
        "prompt_instruction": SPARROW_PHASE2_RESPONSE_INSTRUCTION,
        "target_model": "Qwen2.5-VL-7B-Instruct",
        "generation_method": "greedy",
        "min_response_words": SPARROW_PHASE2_MIN_RESPONSE_WORDS,
        "source_sha256": source_sha256,
        "target_model_revision": target_revision,
        "max_new_tokens": max_new_tokens,
        "records": record_count,
        "output_sha256": _sha256_file(output_path),
    }
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatches:
        raise ValueError(
            "completed target-response output has incompatible metadata fields: "
            + ", ".join(mismatches)
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.expected_records < 0:
        raise ValueError("--expected-records cannot be negative")
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
    source_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    image_root = Path(args.image_root).expanduser().resolve()
    target_model_path = Path(args.target_model_path).expanduser().resolve()
    if source_path == output_path:
        raise ValueError("input and generated output paths must be different")
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if not image_root.is_dir():
        raise NotADirectoryError(image_root)
    if not target_model_path.is_dir():
        raise NotADirectoryError(target_model_path)

    records = _iter_source(source_path)
    if args.expected_records and len(records) != args.expected_records:
        raise ValueError(
            f"expected {args.expected_records} source records, found {len(records)}"
        )
    source_sha256 = _sha256_file(source_path)
    source_records = _source_by_id(records)
    for record in records:
        safe_image_path(image_root, record["image"])
    metadata_path = _generation_metadata_path(output_path)
    progress_path = _generation_progress_path(output_path)
    if output_path.exists() and not args.resume:
        raise FileExistsError(f"output already exists; pass --resume: {output_path}")

    from transformers import AutoConfig, AutoProcessor

    target_config = AutoConfig.from_pretrained(
        str(target_model_path), local_files_only=True
    )
    if getattr(target_config, "model_type", None) != "qwen2_5_vl":
        raise ValueError(
            "Sparrow Phase 2 response generation requires Qwen2.5-VL; "
            f"found model_type={getattr(target_config, 'model_type', None)!r}"
        )
    target_revision = getattr(target_config, "_commit_hash", None)

    contract = {
        "pipeline": SPARROW_PHASE2_RESPONSE_PIPELINE,
        "phase": "phase2_multimodal",
        "prompt_instruction": SPARROW_PHASE2_RESPONSE_INSTRUCTION,
        "min_response_words": SPARROW_PHASE2_MIN_RESPONSE_WORDS,
        "target_model": "Qwen2.5-VL-7B-Instruct",
        "target_model_revision": target_revision,
        "generation_method": "greedy",
        "max_new_tokens": args.max_new_tokens,
        "source_sha256": source_sha256,
        "records": len(records),
    }

    completed: set[str] = set()
    if metadata_path.exists() and not output_path.exists():
        raise ValueError("target-response metadata exists but the output JSONL is missing")
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        _validate_complete_metadata(
            metadata,
            source_sha256=source_sha256,
            target_revision=target_revision,
            output_path=output_path,
            max_new_tokens=args.max_new_tokens,
            record_count=len(records),
        )
        completed = _validate_existing_output(
            output_path,
            source_records,
            target_revision=target_revision,
            max_new_tokens=args.max_new_tokens,
        )
        if len(completed) != len(records):
            raise ValueError("completed output metadata has incomplete record coverage")
        progress_path.unlink(missing_ok=True)
        print(f"Target responses already complete: {output_path}")
        return 0

    if progress_path.exists():
        if not args.resume:
            raise FileExistsError(f"in-progress output requires --resume: {output_path}")
        progress_contract = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress_contract != contract:
            raise ValueError(
                "in-progress target-response contract changed; use a new output path"
            )
    elif output_path.exists():
        raise ValueError(
            "partial response output has no progress provenance; use a new output path"
        )
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _write_metadata(progress_path, contract)

    if output_path.exists():
        completed = _validate_existing_output(
            output_path,
            source_records,
            target_revision=target_revision,
            max_new_tokens=args.max_new_tokens,
        )

    processor = AutoProcessor.from_pretrained(
        str(target_model_path), local_files_only=True
    )
    model = _load_target(str(target_model_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if output_path.exists() else "w"
    with output_path.open(mode, encoding="utf-8") as handle:
        for record in tqdm(records, desc="Generate Sparrow Phase 2", unit="sample"):
            if record["id"] in completed:
                continue
            response = _generate_response(
                model,
                processor,
                target_config,
                record,
                image_root=image_root,
                max_new_tokens=args.max_new_tokens,
                image_min_pixels=args.image_min_pixels,
                image_max_pixels=args.image_max_pixels,
            )
            output_record = {
                **record,
                "response": response,
                "response_model": "Qwen2.5-VL-7B-Instruct",
                "response_target_revision": target_revision,
                "response_generation_method": "greedy",
                "response_max_new_tokens": args.max_new_tokens,
            }
            handle.write(json.dumps(output_record, ensure_ascii=False) + "\n")
            handle.flush()
            completed.add(record["id"])

    if len(completed) != len(records):
        raise RuntimeError(
            f"generated {len(completed)} of {len(records)} expected records"
        )
    metadata = {
        **contract,
        "output_sha256": _sha256_file(output_path),
    }
    _write_metadata(metadata_path, metadata)
    progress_path.unlink(missing_ok=True)
    print(json.dumps(metadata, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
