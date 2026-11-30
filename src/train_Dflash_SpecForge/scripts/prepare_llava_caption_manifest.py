#!/usr/bin/env python3
"""Validate and normalize the flat LLaVA caption JSONL format.

The source file is intentionally treated as strict JSONL.  A partial final
line is an error: silently training on a smaller set makes the 68k run
irreproducible.  The emitted manifest is still JSONL, but has the structured
Qwen2.5-VL message shape consumed by the multimodal capture script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from src.Dflash_sparrow.prompting import (
    SPARROW_PHASE2_MIN_RESPONSE_WORDS,
    SPARROW_PHASE2_RESPONSE_INSTRUCTION,
    SPARROW_PHASE2_RESPONSE_PIPELINE,
    augment_sparrow_phase2_prompt,
    sparrow_phase2_user_content,
    validate_sparrow_phase2_response,
)


def safe_relative_image_path(value: str) -> str:
    """Return a normalized relative image path or raise for unsafe input."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError("image must be a non-empty string")
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"unsafe image path: {value!r}")
    return str(path)


def _caption_content(prompt: str) -> list[dict[str, str]]:
    """Build one image plus text content, preserving the selected prompt."""

    cleaned = prompt.replace("<image>", "").replace("<Image>", "").strip()
    content: list[dict[str, str]] = [{"type": "image"}]
    if cleaned:
        content.append({"type": "text", "text": cleaned})
    return content


def _iter_source(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank JSONL line at {path}:{line_number}")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON at {path}:{line_number}: {exc.msg}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"record at {path}:{line_number} must be a JSON object"
                )
            yield line_number, value


def _validate_image_sources(
    relative_paths: list[str], *, image_root: Path | None, image_archive: Path | None
) -> None:
    if image_root is not None:
        missing = [path for path in relative_paths if not (image_root / path).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} images are missing under {image_root}; "
                f"first missing path: {missing[0]}"
            )
    if image_archive is not None:
        wanted = set(relative_paths)
        with zipfile.ZipFile(image_archive) as archive:
            names = set()
            for name in archive.namelist():
                if not name or name.endswith("/"):
                    continue
                try:
                    names.add(safe_relative_image_path(name))
                except ValueError:
                    # Unreferenced unsafe members are never extracted.
                    continue
            missing = sorted(wanted - names)
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} images are absent from {image_archive}; "
                    f"first missing path: {missing[0]}"
                )


def _validate_response_generation_metadata(
    source: Path,
    *,
    source_sha256: str,
    record_count: int,
) -> dict[str, Any]:
    metadata_path = source.with_suffix(source.suffix + ".meta.json")
    if not metadata_path.is_file():
        raise ValueError(
            "Sparrow Phase 2 requires target-generated responses; run "
            "src/Dflash_sparrow/generate_phase2_responses.py before building the cache"
        )
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid target-response metadata: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("target-response metadata must be a JSON object")
    if metadata.get("pipeline") != SPARROW_PHASE2_RESPONSE_PIPELINE:
        raise ValueError("manifest source is not marked as target-generated Phase 2 data")
    if metadata.get("phase") != "phase2_multimodal":
        raise ValueError("target-response metadata has the wrong training phase")
    if metadata.get("prompt_instruction") != SPARROW_PHASE2_RESPONSE_INSTRUCTION:
        raise ValueError("target-response metadata has the wrong Sparrow prompt instruction")
    if metadata.get("target_model") != "Qwen2.5-VL-7B-Instruct":
        raise ValueError("Sparrow Phase 2 responses must come from Qwen2.5-VL-7B-Instruct")
    if metadata.get("generation_method") != "greedy":
        raise ValueError("target-response metadata has an unsupported generation method")
    if int(metadata.get("min_response_words", 0)) < SPARROW_PHASE2_MIN_RESPONSE_WORDS:
        raise ValueError("target-response metadata does not require at least 1000 words")
    if metadata.get("output_sha256") != source_sha256:
        raise ValueError("target-response metadata does not match the source JSONL hash")
    if int(metadata.get("records", -1)) != record_count:
        raise ValueError(
            "target-response metadata record count does not match source JSONL"
        )
    return metadata


def prepare_manifest(
    source_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    expected_records: int = 68_000,
    image_root: str | os.PathLike[str] | None = None,
    image_archive: str | os.PathLike[str] | None = None,
    prompt_profile: str = "legacy",
) -> dict[str, Any]:
    source = Path(source_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if image_root is not None and image_archive is not None:
        raise ValueError("pass at most one of image_root or image_archive")
    if prompt_profile not in {"legacy", "sparrow_phase2"}:
        raise ValueError("prompt_profile must be 'legacy' or 'sparrow_phase2'")

    digest = hashlib.sha256()
    records: list[dict[str, Any]] = []
    ids: set[str] = set()
    image_paths: list[str] = []
    with source.open("rb") as raw:
        for chunk in iter(lambda: raw.read(1024 * 1024), b""):
            digest.update(chunk)
    for line_number, source_record in _iter_source(source):
        for key in ("id", "image", "prompt", "response"):
            if key not in source_record:
                raise ValueError(f"record at line {line_number} is missing {key!r}")
        record_id = str(source_record["id"])
        if not record_id:
            raise ValueError(f"record at line {line_number} has an empty id")
        if record_id in ids:
            raise ValueError(f"duplicate id {record_id!r} at line {line_number}")
        image = safe_relative_image_path(source_record["image"])
        original_prompt = source_record.get("original_prompt", source_record["prompt"])
        prompt = source_record["prompt"]
        response = source_record["response"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"record {record_id} has an empty prompt")
        if not isinstance(response, str) or not response.strip():
            raise ValueError(f"record {record_id} has an empty response")
        if prompt_profile == "sparrow_phase2":
            if not isinstance(original_prompt, str) or not original_prompt.strip():
                raise ValueError(f"record {record_id} has an empty original_prompt")
            prompt = augment_sparrow_phase2_prompt(prompt)
            try:
                validate_sparrow_phase2_response(response)
            except ValueError as exc:
                raise ValueError(f"record {record_id}: {exc}") from exc
        ids.add(record_id)
        image_paths.append(image)
        content = (
            sparrow_phase2_user_content(prompt)
            if prompt_profile == "sparrow_phase2"
            else _caption_content(prompt)
        )
        record = {
            "id": record_id,
            "image": image,
            "messages": [
                {"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": response}]},
            ],
            "prompt": prompt,
            "response": response,
            "source_line": line_number,
        }
        if prompt_profile == "sparrow_phase2":
            record["original_prompt"] = original_prompt
        records.append(record)

    if expected_records and len(records) != expected_records:
        raise ValueError(
            f"expected exactly {expected_records} valid records, found {len(records)}"
        )
    response_generation = None
    if prompt_profile == "sparrow_phase2":
        response_generation = _validate_response_generation_metadata(
            source,
            source_sha256=digest.hexdigest(),
            record_count=len(records),
        )
        for record in records:
            record["response_model"] = response_generation["target_model"]
            record["response_target_revision"] = response_generation.get(
                "target_model_revision"
            )
    _validate_image_sources(
        image_paths,
        image_root=Path(image_root).expanduser().resolve() if image_root else None,
        image_archive=Path(image_archive).expanduser().resolve()
        if image_archive
        else None,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": "llava_caption_v1",
        "prompt_profile": prompt_profile,
        "source": str(source),
        "source_sha256": digest.hexdigest(),
        "phase": "phase2_multimodal",
        "prompt_instruction": (
            SPARROW_PHASE2_RESPONSE_INSTRUCTION
            if prompt_profile == "sparrow_phase2"
            else None
        ),
        "response_generation": response_generation,
        "records": len(records),
        "unique_images": len(set(image_paths)),
        "image_root": str(Path(image_root).expanduser().resolve())
        if image_root
        else None,
        "image_archive": str(Path(image_archive).expanduser().resolve())
        if image_archive
        else None,
    }
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=str(output.parent)
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(temporary, output)
        metadata_path = output.with_suffix(output.suffix + ".meta.json")
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    finally:
        temporary.unlink(missing_ok=True)
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, dest="source_path")
    parser.add_argument("--output", required=True, dest="output_path")
    parser.add_argument("--image-root")
    parser.add_argument("--image-archive")
    parser.add_argument("--expected-records", type=int, default=68_000)
    parser.add_argument(
        "--prompt-profile",
        choices=("legacy", "sparrow_phase2"),
        default="legacy",
        help="Use the paper-derived long-response contract for Sparrow Phase 2.",
    )
    args = parser.parse_args(argv)
    metadata = prepare_manifest(
        args.source_path,
        args.output_path,
        expected_records=args.expected_records,
        image_root=args.image_root,
        image_archive=args.image_archive,
        prompt_profile=args.prompt_profile,
    )
    print(json.dumps(metadata, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
