"""Paired GPU evaluation for visual-retention DFlash and Sparrow variants.

Runs Target AR greedy once per sample, then evaluates one or more draft arms
(e.g., F0 base-full, S0 base-10%, C0 base-cut, S_distill distill-10%) on the
exact same GPU, inputs, and preprocessing contract. Supports per-sample JSONL
resume and summarizes aggregate + video-level metrics.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
RUN_CONTRACT_SCHEMA_VERSION = 4
for _root in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from src.infer.qwen25vl_dflash_compare import build_mvbench_prompt
from src.train_VLM.cache_visual10_selfdistill_features import (
    _atomic_json,
    _load_target_config,
)
from src.train_VLM.evaluate_visual10_selfdistill import (
    _prepare_inputs,
    _stop_token_ids,
    _sync,
)


@dataclass(frozen=True)
class ArmSpec:
    name: str
    model_key: str  # "base" or "distill"
    visual_retention: float | None  # None => full visual (100%)
    visual_selector: str  # "temporal_spatial" or "prefix"
    zero_visual: bool = False
    tree_budget: int | None = None


@dataclass(frozen=True)
class ModelVariant:
    name: str
    draft_config: Path
    checkpoint: Path


def _valid_variant_name(value: str) -> bool:
    return bool(value) and all(
        char.isalnum() or char in "_.-" for char in value
    )


def parse_arm_spec(raw: str) -> ArmSpec:
    parts = raw.split(":")
    if len(parts) not in (4, 5):
        raise ValueError(
            f"Invalid arm spec {raw!r}; expected NAME:MODEL:full|zero|FLOAT:temporal_spatial|prefix[:glanceN]"
        )
    name, model_key, retention_raw, selector = parts[:4]
    tree_budget: int | None = None
    if len(parts) == 5:
        tree_tag = parts[4].strip()
        if not tree_tag.startswith("glance") or not tree_tag[len("glance") :].isdigit():
            raise ValueError(f"Invalid tree spec {tree_tag!r} in {raw!r}; expected glance<N>")
        tree_budget = int(tree_tag[len("glance") :])
        if tree_budget <= 0:
            raise ValueError(f"tree_budget must be > 0, got {tree_budget}")
    if not _valid_variant_name(name):
        raise ValueError(f"Invalid arm name {name!r}")
    if not _valid_variant_name(model_key):
        raise ValueError(f"Invalid model key {model_key!r} in {raw!r}")
    if retention_raw in {"full", "zero"}:
        retention: float | None = None
    else:
        retention = float(retention_raw)
        if not 0.0 <= retention <= 1.0:
            raise ValueError(f"Retention must be in [0, 1] or 'full', got {retention_raw!r}")
    if selector not in {"temporal_spatial", "prefix"}:
        raise ValueError(f"Unsupported selector {selector!r} in {raw!r}")
    return ArmSpec(
        name=name,
        model_key=model_key,
        visual_retention=retention,
        visual_selector=selector,
        zero_visual=retention_raw == "zero",
        tree_budget=tree_budget,
    )


def parse_model_variant(raw: str) -> ModelVariant:
    """Parse NAME:CONFIG:CHECKPOINT for one separately configured drafter."""

    parts = raw.split(":", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(
            f"Invalid model variant {raw!r}; expected NAME:CONFIG:CHECKPOINT"
        )
    name, config_path, checkpoint = parts
    if not _valid_variant_name(name):
        raise ValueError(f"Invalid model variant name {name!r}")
    return ModelVariant(name, Path(config_path), Path(checkpoint))


def build_arm_specs(
    raw_arms: list[str] | None,
    *,
    variant_names: list[str],
) -> list[ArmSpec]:
    if raw_arms is not None:
        arms = [parse_arm_spec(item) for item in raw_arms]
    elif variant_names:
        arms = [
            arm
            for name in variant_names
            for arm in (
                ArmSpec(f"{name}_full", name, None, "temporal_spatial"),
                ArmSpec(f"{name}_cut", name, 0.0, "temporal_spatial"),
            )
        ]
    else:
        arms = [
            parse_arm_spec(item)
            for item in (
                "F0:base:full:temporal_spatial",
                "S0:base:0.1:temporal_spatial",
                "C0:base:0.0:temporal_spatial",
                "S_distill:distill:0.1:temporal_spatial",
            )
        ]
    names = [arm.name for arm in arms]
    if len(names) != len(set(names)):
        raise ValueError("arm names must be unique")
    missing = sorted({arm.model_key for arm in arms} - set(variant_names))
    if missing:
        raise ValueError(f"arms reference unknown model variants: {missing}")
    return arms


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_checkpoint_state(path: Path) -> Path:
    from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
        resolve_msd_sparrow_checkpoint_path,
    )

    resolved = resolve_msd_sparrow_checkpoint_path(path)
    if resolved.suffix == ".bin" and resolved.is_file():
        return resolved
    from specforge.export.checkpoint_io import resolve_training_state_path

    return Path(resolve_training_state_path(str(path)))


def _materialize_variant_draft(
    variant: ModelVariant,
    *,
    target_model_path: str,
    target_model_revision: str | None,
):
    """Load one draft only after checking it against the evaluated target."""

    from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
        is_msd_export_config,
        is_sparrow_export_config,
        load_diagnostic_draft_adapter,
    )

    if is_msd_export_config(variant.draft_config) or is_sparrow_export_config(variant.draft_config):
        return load_diagnostic_draft_adapter(variant.checkpoint, variant.draft_config)

    from specforge.export.checkpoint_io import materialize_draft, resolve_training_state

    return materialize_draft(
        resolve_training_state(str(variant.checkpoint)),
        str(variant.draft_config),
        target_model_path=target_model_path,
        target_model_revision=target_model_revision,
    )


def _target_model_contract(
    *,
    target_model_path: str,
    requested_revision: str | None,
    resolved_revision: str | None,
) -> dict[str, Any]:
    """Identify the exact requested and resolved target used by one run."""

    from specforge.hidden_state import target_model_fingerprint

    return {
        "target_model": target_model_path,
        "target_model_requested_revision": requested_revision,
        "target_model_revision": resolved_revision,
        "target_model_fingerprint": target_model_fingerprint(target_model_path),
    }


def _write_or_validate_run_contract(output_dir: Path, contract: dict[str, Any]) -> Path:
    run_config_path = output_dir / "run_config.json"
    samples_path = output_dir / "samples.jsonl"
    if run_config_path.exists():
        saved_contract = json.loads(run_config_path.read_text(encoding="utf-8"))
        if saved_contract != contract:
            raise ValueError(
                "output directory belongs to a different evaluation configuration; "
                "choose a fresh output directory"
            )
    elif samples_path.exists() and samples_path.stat().st_size:
        raise ValueError(
            "samples.jsonl exists without run_config.json; choose a fresh output "
            "directory to avoid mixing evaluation configurations"
        )
    else:
        _atomic_json(run_config_path, contract)
    return run_config_path


def _recover_completed_sample_ids(samples_path: Path, arms: list[ArmSpec]) -> set[str]:
    if not samples_path.is_file():
        return set()
    current_content = samples_path.read_text(encoding="utf-8")
    retained_lines: list[str] = []
    completed_ids: set[str] = set()
    required_arms = {arm.name for arm in arms}
    for line in current_content.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        row_id = row.get("id") if isinstance(row, dict) else None
        row_arms = row.get("arms") if isinstance(row, dict) else None
        if not isinstance(row_id, str) or not isinstance(row_arms, dict):
            continue
        if not required_arms.issubset(row_arms):
            continue
        completed_ids.add(row_id)
        retained_lines.append(json.dumps(row, ensure_ascii=False) + "\n")

    retained_content = "".join(retained_lines)
    if current_content != retained_content:
        temporary = samples_path.with_name(f".{samples_path.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                handle.write(retained_content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, samples_path)
        finally:
            temporary.unlink(missing_ok=True)
    return completed_ids


def _paired_full_cut_contrasts(
    rows: list[dict[str, Any]],
    arms: list[ArmSpec],
    *,
    seed: int = 20261130,
) -> dict[str, Any]:
    from src.analyze.Validate_Sparrow_hypothesises.paper_statistics import summarize

    output: dict[str, Any] = {}
    model_keys = sorted({arm.model_key for arm in arms})
    for model_index, model_key in enumerate(model_keys):
        full_arm = next(
            (arm for arm in arms if arm.model_key == model_key and arm.visual_retention is None),
            None,
        )
        cut_arm = next(
            (arm for arm in arms if arm.model_key == model_key and arm.visual_retention == 0.0),
            None,
        )
        if full_arm is None or cut_arm is None:
            continue
        paired = [
            row
            for row in rows
            if full_arm.name in row.get("arms", {})
            and cut_arm.name in row.get("arms", {})
            and row["arms"][full_arm.name].get("parity") is True
            and row["arms"][cut_arm.name].get("parity") is True
        ]
        deltas: dict[str, list[float]] = {
            "tau_effective_cut_minus_full": [],
            "esr_cut_minus_full": [],
            "dsr_cut_minus_full": [],
        }
        for row in paired:
            full = row["arms"][full_arm.name]
            cut = row["arms"][cut_arm.name]
            if full.get("tau_effective") is not None and cut.get("tau_effective") is not None:
                deltas["tau_effective_cut_minus_full"].append(
                    float(cut["tau_effective"]) - float(full["tau_effective"])
                )
            for metric, field in (("esr_cut_minus_full", "esr"), ("dsr_cut_minus_full", "dsr")):
                if full.get(field) is not None and cut.get(field) is not None:
                    deltas[metric].append(float(cut[field]) - float(full[field]))
        output[model_key] = {
            metric: summarize(values, replicates=2000, seed=seed + model_index * 100 + index)
            for index, (metric, values) in enumerate(deltas.items())
        }
    return output


def _paired_model_contrasts(
    rows: list[dict[str, Any]],
    arms: list[ArmSpec],
    *,
    seed: int = 20261130,
) -> dict[str, Any]:
    from itertools import combinations

    from src.analyze.Validate_Sparrow_hypothesises.paper_statistics import summarize

    arm_by_condition = {
        (arm.model_key, arm.visual_retention): arm
        for arm in arms
        if arm.visual_retention is None or arm.visual_retention == 0.0
    }
    output: dict[str, Any] = {}
    variant_conditions = sorted(
        arm_by_condition,
        key=lambda item: (item[0], item[1] is not None),
    )
    seed_offset = 0
    for (right_model, right_retention), (left_model, left_retention) in combinations(
        variant_conditions, 2
    ):
        if left_model == right_model or left_retention != right_retention:
            continue
        left_arm = arm_by_condition[(left_model, left_retention)]
        right_arm = arm_by_condition[(right_model, right_retention)]
        paired = [
            row
            for row in rows
            if left_arm.name in row.get("arms", {})
            and right_arm.name in row.get("arms", {})
            and row["arms"][left_arm.name].get("parity") is True
            and row["arms"][right_arm.name].get("parity") is True
        ]
        deltas: dict[str, list[float]] = {
            "tau_effective_left_minus_right": [],
            "esr_left_minus_right": [],
            "dsr_left_minus_right": [],
        }
        for row in paired:
            left = row["arms"][left_arm.name]
            right = row["arms"][right_arm.name]
            if left.get("tau_effective") is not None and right.get("tau_effective") is not None:
                deltas["tau_effective_left_minus_right"].append(
                    float(left["tau_effective"]) - float(right["tau_effective"])
                )
            for metric, field in (("esr_left_minus_right", "esr"), ("dsr_left_minus_right", "dsr")):
                if left.get(field) is not None and right.get(field) is not None:
                    deltas[metric].append(float(left[field]) - float(right[field]))
        condition = "full" if left_retention is None else "cut"
        key = f"{left_model}_{condition}_minus_{right_model}_{condition}"
        output[key] = {
            metric: summarize(values, replicates=2000, seed=seed + seed_offset + index)
            for index, (metric, values) in enumerate(deltas.items())
        }
        seed_offset += 100
    return output


def build_records_for_dataset(
    *,
    dataset: str,
    manifest: Path,
    calibration: Path | None = None,
    budget: int | None = None,
    dataset_root: Path | None = None,
    nframes: int = 12,
    min_pixels: int = 200704,
    max_pixels: int = 200704,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    rows = _read_jsonl(manifest)
    if limit is not None:
        rows = rows[:limit]
    records: list[dict[str, Any]] = []

    if dataset == "vdc":
        if calibration is None or budget is None:
            raise ValueError("VDC dataset requires --calibration and --budget")
        vdc_by_id = {row["video_name"]: row for row in rows}
        cal_rows = [
            row
            for row in _read_jsonl(calibration)
            if row.get("target_visual_tokens") == budget
            and row.get("calibration_status") == "ok"
        ]
        # Preserve VDC manifest order
        cal_by_id = {row["sample_id"]: row for row in cal_rows}
        for row in rows:
            sid = row["video_name"]
            if sid not in cal_by_id:
                continue
            cal = cal_by_id[sid]
            cs = cal["candidate_settings"]
            records.append(
                {
                    "id": f"{sid}_{budget}",
                    "sample_id": sid,
                    "visual_budget": int(budget),
                    "calibrated_visual_tokens": int(cal["actual_visual_tokens"]),
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "video",
                                    "video": cal["video_path"],
                                    "nframes": int(cs["frames"]),
                                    "min_pixels": int(cs["min_pixels"]),
                                    "max_pixels": int(cs["max_pixels"]),
                                },
                                {"type": "text", "text": row["question"]},
                            ],
                        }
                    ],
                    "meta": {
                        "dataset": "vdc",
                        "video_name": sid,
                        "reference_answer": row.get("answer"),
                        "duration_sec": row.get("duration_sec"),
                    },
                }
            )
        return records

    root = dataset_root or manifest.parent
    for idx, row in enumerate(rows):
        if dataset == "mvbench":
            sid = str(row.get("sample_id") or f"mvbench_{idx}")
            video_path = Path(row["video_path"])
            if not video_path.exists():
                video_path = root / str(row.get("video_relpath") or row["video"])
            question = build_mvbench_prompt(row)
            meta = {
                "dataset": "mvbench",
                "task": row.get("task"),
                "candidates": row.get("candidates"),
                "answer": row.get("answer"),
            }
        elif dataset == "videochair":
            sid = str(row.get("video_name") or f"videochair_{idx}")
            video_path = root / str(row.get("local_video_path") or f"Test_Videos/{sid}.mp4")
            question = str(row.get("question") or "Please provide a detailed description of the video.")
            meta = {
                "dataset": "videochair",
                "category_name": row.get("category_name"),
                "ground_truth_captions": row.get("ground_truth_captions"),
                "ground_truth_objects": row.get("ground_truth_objects"),
                "answer": row.get("answer"),
            }
        elif dataset == "vidhalluc":
            sid = str(row.get("source_id") or row.get("video_name") or f"vidhalluc_{idx}")
            video_path = root / str(row.get("local_video_path") or f"Test_Videos/{row['video_name']}.mp4")
            question = str(row.get("question") or "")
            choices = row.get("choices")
            if isinstance(choices, dict) and choices:
                opts = "\n".join(f"{k}. {v}" for k, v in choices.items())
                question = f"{question}\nOptions:\n{opts}\nPlease choose the best option directly."
            meta = {
                "dataset": "vidhalluc",
                "hallucination_dimension": row.get("hallucination_dimension"),
                "task_type": row.get("task_type"),
                "choices": choices,
                "answer": row.get("answer"),
            }
        else:
            raise ValueError(f"Unsupported dataset {dataset!r}")

        if not video_path.exists():
            raise FileNotFoundError(f"Missing video for {sid}: {video_path}")

        records.append(
            {
                "id": sid,
                "sample_id": sid,
                "visual_budget": None,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                "video": str(video_path),
                                "nframes": int(nframes),
                                "min_pixels": int(min_pixels),
                                "max_pixels": int(max_pixels),
                            },
                            {"type": "text", "text": question},
                        ],
                    }
                ],
                "meta": meta,
            }
        )
    return records


def build_records_for_budgets(
    *,
    dataset: str,
    manifest: Path,
    budgets: list[int] | None,
    calibration: Path | None = None,
    dataset_root: Path | None = None,
    nframes: int = 12,
    min_pixels: int = 200704,
    max_pixels: int = 200704,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    selected_budgets: list[int | None] = list(budgets or [None])
    expected_vdc_ids: list[str] | None = None
    if dataset == "vdc":
        manifest_rows = _read_jsonl(manifest)
        if limit is not None:
            manifest_rows = manifest_rows[:limit]
        expected_vdc_ids = [str(row["video_name"]) for row in manifest_rows]
        if len(expected_vdc_ids) != len(set(expected_vdc_ids)):
            raise ValueError("VDC manifest contains duplicate video_name values")

    records: list[dict[str, Any]] = []
    for budget in selected_budgets:
        budget_records = build_records_for_dataset(
            dataset=dataset,
            manifest=manifest,
            calibration=calibration,
            budget=budget,
            dataset_root=dataset_root,
            nframes=nframes,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            limit=limit,
        )
        if expected_vdc_ids is not None:
            actual_ids = [str(record["sample_id"]) for record in budget_records]
            if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(
                expected_vdc_ids
            ):
                missing = sorted(set(expected_vdc_ids) - set(actual_ids))[:10]
                extra = sorted(set(actual_ids) - set(expected_vdc_ids))[:10]
                raise ValueError(
                    f"VDC calibration coverage mismatch at budget {budget}: "
                    f"expected={len(expected_vdc_ids)}, actual={len(actual_ids)}, "
                    f"missing={missing}, extra={extra}"
                )
        records.extend(budget_records)
    return records


def _first_divergence(target_ids: list[int], spec_ids: list[int]) -> int | None:
    for idx, (a, b) in enumerate(zip(target_ids, spec_ids)):
        if a != b:
            return idx
    if len(target_ids) != len(spec_ids):
        return min(len(target_ids), len(spec_ids))
    return None


def _link_evidence(input_ids, target_kwargs, position_ids, arms, arm_results, visual_ids):
    """Record prompt and deterministic selector hashes after all timing ends."""
    from specforge.algorithms.common.dflash_self_distill import build_visual_context_keep_mask
    from src.analyze.Validate_Sparrow_hypothesises.dflash_runtime import input_fingerprint

    def hash_ids(values):
        return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()

    ids = input_ids[0].detach().cpu().tolist()
    visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for token_id in visual_ids:
        visual_mask |= input_ids.eq(token_id)
    masks = {}
    for arm in arms:
        key = (arm.visual_retention, arm.visual_selector, arm.zero_visual)
        if key not in masks:
            if arm.zero_visual or arm.visual_retention is None:
                selected = visual_mask
            elif arm.visual_retention == 0:
                selected = torch.zeros_like(visual_mask)
            else:
                keep = build_visual_context_keep_mask(
                    input_ids, position_ids[..., :input_ids.shape[-1]],
                    visual_token_ids=sorted(visual_ids), retention=arm.visual_retention,
                    selector=arm.visual_selector,
                )
                selected = visual_mask & keep
            positions = selected[0].nonzero(as_tuple=False).flatten().tolist()
            masks[key] = len(positions), hash_ids(positions)
        count, mask_hash = masks[key]
        if count != arm_results[arm.name]["visual_tokens_retained"]:
            raise ValueError(f"Recovered visual mask disagrees with timing arm {arm.name}")
        arm_results[arm.name]["retained_visual_positions_sha256"] = mask_hash
    return {
        "prompt_input_ids_sha256": hash_ids(ids),
        "target_input_fingerprint": input_fingerprint({**target_kwargs, "input_ids": input_ids}),
    }


def _evaluate_sample_all_arms(
    *,
    adapter: Qwen25VLTargetAdapter,
    drafts: dict[str, torch.nn.Module],
    arms: list[ArmSpec],
    record: dict[str, Any],
    device: torch.device,
    max_new_tokens: int,
    stop_ids: list[int],
) -> dict[str, Any]:
    prepare_started = time.perf_counter()
    input_ids, attention_mask, position_ids, media = _prepare_inputs(adapter, record)
    _sync(device)
    prepare_seconds = time.perf_counter() - prepare_started

    visual_ids = set().union(*adapter.visual_token_ids)
    visual_count = sum(int((input_ids == token_id).sum().item()) for token_id in visual_ids)
    if visual_count == 0:
        raise ValueError(f"record {record['id']} has no visual placeholder tokens")

    target = adapter.model
    tokenizer = adapter.processor.tokenizer
    prompt_len = int(input_ids.shape[1])

    from src.infer.qwen25vl_dflash_compare import (
        PreparedVideoPrompt,
        _sha256_tokens,
        _target_greedy,
    )

    target_kwargs = dict(media)
    target_kwargs["attention_mask"] = attention_mask
    target_prompt = PreparedVideoPrompt(
        record=record,
        video_path=Path(str(record["messages"][0]["content"][0]["video"])),
        inputs={"input_ids": input_ids, "attention_mask": attention_mask},
        position_ids=position_ids,
        target_kwargs=target_kwargs,
        frame_counts=(),
        video_grid_thw=(),
    )

    with torch.inference_mode():
        target_output, target_timing = _target_greedy(
            target,
            target_prompt,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_ids,
            device=device,
        )

    target_new_tensor = target_output[:, prompt_len:]
    target_new_ids = [int(x) for x in target_new_tensor[0].tolist()]
    target_text = tokenizer.decode(target_new_ids, skip_special_tokens=True)
    target_output_sha256 = _sha256_tokens(target_new_ids)

    arm_results: dict[str, Any] = {}
    for arm in arms:
        draft = drafts[arm.model_key]
        with torch.inference_mode():
            _sync(device)
            spec_started = time.perf_counter()
            if arm.tree_budget is not None:
                from src.analyze.Validate_Sparrow_hypothesises.glance_tree_adapter import (
                    spec_generate_glance_tree,
                )

                spec_output = spec_generate_glance_tree(
                    draft,
                    target,
                    input_ids,
                    tree_budget=arm.tree_budget,
                    max_new_tokens=max_new_tokens,
                    stop_token_ids=stop_ids,
                    temperature=0.0,
                    position_ids=position_ids,
                    target_kwargs=target_kwargs,
                    visual_retention=arm.visual_retention,
                    visual_selector=arm.visual_selector,
                    zero_visual=arm.zero_visual,
                    profile_timing=True,
                )
            else:
                spec_output = draft.spec_generate(
                    target,
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    stop_token_ids=stop_ids,
                    temperature=0.0,
                    position_ids=position_ids,
                    target_kwargs=target_kwargs,
                    visual_retention=arm.visual_retention,
                    visual_selector=arm.visual_selector,
                    profile_timing=True,
                    **({"zero_visual": True} if arm.zero_visual else {}),
                )
            _sync(device)
            spec_seconds = time.perf_counter() - spec_started

        spec_new_tensor = spec_output[:, prompt_len:]
        spec_new_ids = [int(x) for x in spec_new_tensor[0].tolist()]
        parity = target_new_ids == spec_new_ids
        div_pos = None if parity else _first_divergence(target_new_ids, spec_new_ids)
        metrics = dict(getattr(draft, "last_speculative_metrics", {}))
        accepted = [int(v) for v in metrics.get("accepted_draft_tokens_per_round", [])]
        full_accepted = [int(v) for v in metrics.get("full_accepted_draft_tokens_per_round", accepted)]
        capacities = [int(v) for v in metrics.get("proposal_capacity_per_round", accepted)]
        effective = [int(v) for v in metrics.get("effective_tokens_per_round", accepted)]
        valid_rounds = [bool(v) for v in metrics.get("valid_acceptance_rounds", [])]
        round_lengths = {
            len(accepted),
            len(full_accepted),
            len(capacities),
            len(effective),
            len(valid_rounds),
        }
        if len(round_lengths) != 1:
            raise ValueError(
                f"draft {arm.model_key!r} returned inconsistent speculative round metrics"
            )
        valid_indices = [
            index for index, is_valid in enumerate(valid_rounds) if is_valid
        ]
        valid_accepted = [accepted[index] for index in valid_indices]
        valid_effective = [effective[index] for index in valid_indices]
        rounds = len(valid_indices)
        arm_results[arm.name] = {
            "model_key": arm.model_key,
            "visual_retention_requested": arm.visual_retention,
            "visual_selector": arm.visual_selector,
            **({"zero_visual": True} if arm.zero_visual else {}),
            **({"tree_budget": arm.tree_budget} if arm.tree_budget is not None else {}),
            **(
                {"mean_verify_len": float(metrics["mean_verify_len"])}
                if "mean_verify_len" in metrics
                else {}
            ),
            "visual_tokens_retained": int(metrics.get("visual_tokens_retained", visual_count)),
            "visual_retention_actual": float(metrics.get("visual_retention_actual", 1.0)),
            "parity": bool(parity),
            "first_divergence_pos": div_pos,
            "target_output_sha256": target_output_sha256,
            "spec_output_sha256": _sha256_tokens(spec_new_ids),
            "spec_output_tokens": len(spec_new_ids),
            "spec_prediction_text": (
                target_text
                if parity
                else tokenizer.decode(spec_new_ids, skip_special_tokens=True)
            ),
            "rounds": rounds,
            "accepted_draft_tokens": sum(valid_accepted),
            "accepted_draft_tokens_per_round": accepted,
            "full_accepted_draft_tokens_per_round": full_accepted,
            "proposal_capacity_per_round": capacities,
            "effective_tokens_per_round": effective,
            "valid_acceptance_rounds": valid_rounds,
            "tau_proposal": (
                sum(valid_accepted) / rounds if rounds else None
            ),
            "tau_effective": (
                sum(valid_effective) / rounds if rounds else None
            ),
            "speculative_generate_time_s": spec_seconds,
            "speculative_total_time_s": float(
                metrics.get("speculative_total_time_s", spec_seconds)
            ),
            "speculative_decode_time_s": float(
                metrics.get("speculative_decode_time_s", 0.0)
            ),
            "esr": float(target_timing["end_to_end_s"])
            / max(float(metrics.get("speculative_total_time_s", spec_seconds)), 1e-12),
            "dsr": (
                float(target_timing["decode_s"])
                / float(metrics["speculative_decode_time_s"])
                if float(metrics.get("speculative_decode_time_s", 0.0)) > 0
                else None
            ),
            "target_prefill_time_s": float(metrics.get("target_prefill_time_s", 0.0)),
            "visual_selection_time_s": float(metrics.get("visual_selection_time_s", 0.0)),
            "draft_forward_time_s": float(metrics.get("draft_forward_time_s", 0.0)),
            "target_verifier_time_s": float(metrics.get("target_verifier_time_s", 0.0)),
            "target_kv_bytes_peak": int(metrics.get("target_kv_bytes_peak", 0)),
            "draft_kv_bytes_peak": int(metrics.get("draft_kv_bytes_peak", 0)),
            **(
                {"retained_visual_positions_sha256": metrics["retained_visual_positions_sha256"]}
                if "retained_visual_positions_sha256" in metrics
                else {}
            ),
            **(
                {"round_start_positions": metrics["round_start_positions"]}
                if "round_start_positions" in metrics
                else {}
            ),
        }

    evidence = (
        _link_evidence(input_ids, target_kwargs, position_ids, arms, arm_results, visual_ids)
        if os.environ.get("VDFLASH_KEEP_REPLAY_LINKS") == "1" else {}
    )
    return {
        "id": record["id"],
        "sample_id": record["sample_id"],
        "visual_budget": record.get("visual_budget"),
        "prompt_tokens": prompt_len,
        "visual_tokens_total": visual_count,
        "target_output_tokens": len(target_new_ids),
        "target_output_sha256": target_output_sha256,
        "target_prediction_text": target_text,
        "input_prepare_time_s": prepare_seconds,
        "target_generate_time_s": float(target_timing["end_to_end_s"]),
        "target_prefill_time_s": float(target_timing["prefill_s"]),
        "target_decode_time_s": float(target_timing["decode_s"]),
        "meta": record.get("meta", {}),
        "arms": arm_results,
        **evidence,
    }


def _format_arm_progress_line(arms: list[ArmSpec], row: dict[str, Any]) -> str:
    parts = []
    for arm in arms:
        arm_row = row["arms"][arm.name]
        tau = arm_row.get("tau_effective")
        tau_text = "n/a" if tau is None else f"{float(tau):.2f}"
        parts.append(f"{arm.name}:tau={tau_text}/p={int(arm_row['parity'])}")
    return " ".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("vdc", "videochair", "vidhalluc", "mvbench"), required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--budgets", nargs="+", type=int, default=None)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--nframes", type=int, default=12)
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-ids", nargs="+", default=None)
    parser.add_argument("--target-config", required=True, type=Path)
    parser.add_argument("--draft-config", type=Path, default=None)
    parser.add_argument("--base-checkpoint", type=Path, default=None)
    parser.add_argument("--distill-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--model-variant",
        action="append",
        default=None,
        metavar="NAME:CONFIG:CHECKPOINT",
        help="add a separately configured draft variant; repeat for B1/E1/E2/V1/V2",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=None,
        metavar="NAME:MODEL:full|zero|RETENTION:temporal_spatial|prefix",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--warmup-samples", type=int, default=1)
    parser.add_argument("--attn-implementation", choices=("sdpa", "vdflash_fa", "flash_attention_2"), default="sdpa")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    from src.train_VLM.fa_backend import apply_attn_implementation
    from src.train_VLM.target import Qwen25VLTargetAdapter

    model_variants = [
        parse_model_variant(item) for item in (args.model_variant or [])
    ]
    legacy_paths = (
        args.draft_config,
        args.base_checkpoint,
        args.distill_checkpoint,
    )
    if any(path is not None for path in legacy_paths):
        if any(path is None for path in legacy_paths):
            raise ValueError(
                "legacy model loading requires --draft-config, --base-checkpoint, "
                "and --distill-checkpoint together"
            )
        model_variants.extend(
            [
                ModelVariant("base", args.draft_config, args.base_checkpoint),
                ModelVariant("distill", args.draft_config, args.distill_checkpoint),
            ]
        )
    if not model_variants:
        raise ValueError(
            "provide --model-variant NAME:CONFIG:CHECKPOINT or the legacy "
            "draft/base/distill checkpoint arguments"
        )
    variant_names = [variant.name for variant in model_variants]
    if len(variant_names) != len(set(variant_names)):
        raise ValueError("model variant names must be unique")
    resolved_variants: dict[str, ModelVariant] = {}
    for variant in model_variants:
        if not variant.draft_config.is_file():
            raise FileNotFoundError(variant.draft_config)
        if not variant.checkpoint.exists():
            raise FileNotFoundError(variant.checkpoint)
        resolved_variants[variant.name] = ModelVariant(
            variant.name,
            variant.draft_config.resolve(),
            _resolve_checkpoint_state(variant.checkpoint),
        )

    arms = build_arm_specs(args.arms, variant_names=variant_names)
    if args.budgets and args.budget is not None:
        raise ValueError("use either --budget or --budgets, not both")
    evaluation_budgets = args.budgets or (
        [args.budget] if args.budget is not None else []
    )
    if args.dataset == "vdc" and not evaluation_budgets:
        raise ValueError("VDC evaluation requires --budget or --budgets")
    if args.dataset != "vdc" and evaluation_budgets:
        raise ValueError("--budget/--budgets can only be used with --dataset vdc")
    if any(budget <= 0 for budget in evaluation_budgets):
        raise ValueError("visual budgets must be positive")
    if len(evaluation_budgets) != len(set(evaluation_budgets)):
        raise ValueError("visual budgets must be unique")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for the requested evaluation device")
    gpu_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu"
    )

    records = build_records_for_budgets(
        dataset=args.dataset,
        manifest=args.manifest,
        calibration=args.calibration,
        budgets=evaluation_budgets or None,
        dataset_root=args.dataset_root,
        nframes=args.nframes,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        limit=args.limit,
    )
    if args.sample_ids is not None:
        from scripts.plan_checkpoint_followup import select_records

        records = select_records(records, args.sample_ids)
    if not records:
        raise ValueError("No evaluation records found")
    if args.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive when provided")
    if args.warmup_samples < 0:
        raise ValueError("warmup_samples must be non-negative")
    if not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)
    if not args.target_config.is_file():
        raise FileNotFoundError(args.target_config)
    if args.dataset == "vdc" and (
        args.calibration is None or not args.calibration.is_file()
    ):
        raise FileNotFoundError(args.calibration or "--calibration is required for VDC")

    model_contract: dict[str, Any] = {}
    for name, variant in sorted(resolved_variants.items()):
        checkpoint_stat = variant.checkpoint.stat()
        model_contract[name] = {
            "draft_config": str(variant.draft_config),
            "draft_config_sha256": _sha256_file(variant.draft_config),
            "checkpoint_state": str(variant.checkpoint),
            "checkpoint_size_bytes": checkpoint_stat.st_size,
            "checkpoint_mtime_ns": checkpoint_stat.st_mtime_ns,
        }
    run_contract = {
        "schema_version": RUN_CONTRACT_SCHEMA_VERSION,
        "dataset": args.dataset,
        "dataset_root": str(args.dataset_root.resolve()) if args.dataset_root else None,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": _sha256_file(args.manifest),
        "calibration": str(args.calibration.resolve()) if args.calibration else None,
        "calibration_sha256": (
            _sha256_file(args.calibration) if args.calibration else None
        ),
        "visual_budgets": evaluation_budgets,
        "target_config": str(args.target_config.resolve()),
        "target_config_sha256": _sha256_file(args.target_config),
        "model_variants": model_contract,
        "arms": [
            {
                "name": arm.name,
                "model_key": arm.model_key,
                "visual_retention": arm.visual_retention,
                "visual_selector": arm.visual_selector,
                **({"zero_visual": True} if arm.zero_visual else {}),
                **({"tree_budget": arm.tree_budget} if arm.tree_budget is not None else {}),
            }
            for arm in arms
        ],
        "max_new_tokens": args.max_new_tokens,
        "nframes": args.nframes,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "limit": args.limit,
        "warmup_samples": args.warmup_samples,
        "device": args.device,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "attention_implementation": args.attn_implementation,
    }

    target_config = _load_target_config(args.target_config)
    dtype = {
        "no": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[target_config.mixed_precision]

    adapter = Qwen25VLTargetAdapter.from_pretrained(
        target_config,
        device=device,
        dtype=dtype,
    )
    adapter.freeze()
    attn_impl = apply_attn_implementation(adapter.model, args.attn_implementation)
    target_model_path = (
        getattr(adapter, "requested_model", None) or target_config.target_model
    )
    target_model_revision = getattr(adapter.config, "_commit_hash", None)
    run_contract.update(
        _target_model_contract(
            target_model_path=str(target_model_path),
            requested_revision=target_config.target_revision,
            resolved_revision=target_model_revision,
        )
    )

    if args.sample_ids is not None:
        run_contract["sample_ids"] = sorted(args.sample_ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples_jsonl = args.output_dir / "samples.jsonl"
    _write_or_validate_run_contract(args.output_dir, run_contract)
    completed_ids = _recover_completed_sample_ids(samples_jsonl, arms)

    drafts: dict[str, torch.nn.Module] = {}
    needed_models = {arm.model_key for arm in arms}
    for model_key in sorted(needed_models):
        variant = resolved_variants[model_key]
        draft = _materialize_variant_draft(
            variant,
            target_model_path=str(target_model_path),
            target_model_revision=target_model_revision,
        )
        draft.to(device=device, dtype=dtype).eval()
        apply_attn_implementation(draft, attn_impl)
        drafts[model_key] = draft

    stop_ids = _stop_token_ids(adapter.processor.tokenizer)

    # Warmup Target + every Arm on the first sample (excluded from timing)
    if args.warmup_samples > 0:
        for warmup_rec in records[: args.warmup_samples]:
            _evaluate_sample_all_arms(
                adapter=adapter,
                drafts=drafts,
                arms=arms,
                record=warmup_rec,
                device=device,
                max_new_tokens=min(args.max_new_tokens, 16),
                stop_ids=stop_ids,
            )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    remaining = [rec for rec in records if str(rec["id"]) not in completed_ids]
    print(
        f"[{args.dataset} budgets={evaluation_budgets or None} device={args.device}] "
        f"total={len(records)} cached={len(completed_ids)} remaining={len(remaining)}",
        flush=True,
    )

    with samples_jsonl.open("a", encoding="utf-8") as writer:
        for idx, rec in enumerate(remaining, 1):
            t0 = time.perf_counter()
            row = _evaluate_sample_all_arms(
                adapter=adapter,
                drafts=drafts,
                arms=arms,
                record=rec,
                device=device,
                max_new_tokens=args.max_new_tokens,
                stop_ids=stop_ids,
            )
            writer.write(json.dumps(row, ensure_ascii=False) + "\n")
            writer.flush()
            dt = time.perf_counter() - t0
            arm_str = _format_arm_progress_line(arms, row)
            print(
                f"[{idx}/{len(remaining)}] {rec['id']} vis={row['visual_tokens_total']} "
                f"AR={row['target_generate_time_s']:.2f}s {arm_str} ({dt:.1f}s)",
                flush=True,
            )

    # Build final summary from all completed samples
    all_rows_by_id: dict[str, dict[str, Any]] = {}
    for line in samples_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            all_rows_by_id[str(r["id"])] = r
    ordered_rows = [all_rows_by_id[str(rec["id"])] for rec in records if str(rec["id"]) in all_rows_by_id]

    peak_mem_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else None
    )
    summary: dict[str, Any] = {
        "dataset": args.dataset,
        "visual_budget": args.budget,
        "visual_budgets": evaluation_budgets,
        "device": args.device,
        "gpu_name": gpu_name,
        "num_expected": len(records),
        "num_completed": len(ordered_rows),
        "max_new_tokens": args.max_new_tokens,
        "model_variants": model_contract,
        "peak_allocated_memory_gb": peak_mem_gb,
        "arms": {},
        "by_visual_budget": {},
    }

    def summarize_arm_rows(arm: ArmSpec, rows: list[dict[str, Any]]) -> dict[str, Any]:
        arm_rows = [row["arms"][arm.name] for row in rows]
        tot_rounds = sum(a["rounds"] for a in arm_rows)
        tot_acc = sum(a["accepted_draft_tokens"] for a in arm_rows)
        tot_eff = sum(
            effective
            for arm_row in arm_rows
            for effective, is_valid in zip(
                arm_row["effective_tokens_per_round"],
                arm_row["valid_acceptance_rounds"],
            )
            if is_valid
        )
        valid_tau_effective = [
            a["tau_effective"] for a in arm_rows if a.get("tau_effective") is not None
        ]
        valid_esr = [a["esr"] for a in arm_rows if a.get("esr") is not None]
        valid_dsr = [a["dsr"] for a in arm_rows if a.get("dsr") is not None]
        return {
            "n": len(arm_rows),
            "tau_proposal_micro": tot_acc / tot_rounds if tot_rounds else None,
            "tau_effective_micro": tot_eff / tot_rounds if tot_rounds else None,
            "tau_effective_sample_mean": (
                sum(valid_tau_effective) / len(valid_tau_effective)
                if valid_tau_effective
                else None
            ),
            "greedy_parity_rate": (
                sum(1 for a in arm_rows if a["parity"]) / len(arm_rows)
                if arm_rows
                else 0.0
            ),
            "spec_time_mean_s": (
                sum(a["speculative_generate_time_s"] for a in arm_rows) / len(arm_rows)
                if arm_rows
                else 0.0
            ),
            "speculative_total_time_mean_s": (
                sum(a["speculative_total_time_s"] for a in arm_rows) / len(arm_rows)
                if arm_rows
                else 0.0
            ),
            "speculative_decode_time_mean_s": (
                sum(a["speculative_decode_time_s"] for a in arm_rows) / len(arm_rows)
                if arm_rows
                else 0.0
            ),
            "esr_mean": sum(valid_esr) / len(valid_esr) if valid_esr else None,
            "dsr_mean": sum(valid_dsr) / len(valid_dsr) if valid_dsr else None,
            "target_time_mean_s": (
                sum(row["target_generate_time_s"] for row in rows) / len(rows)
                if rows
                else 0.0
            ),
            "draft_kv_bytes_peak_mean": (
                sum(a["draft_kv_bytes_peak"] for a in arm_rows) / len(arm_rows)
                if arm_rows
                else 0.0
            ),
        }

    for arm in arms:
        summary["arms"][arm.name] = summarize_arm_rows(arm, ordered_rows)
    for budget in evaluation_budgets or [None]:
        budget_rows = [row for row in ordered_rows if row.get("visual_budget") == budget]
        budget_expected = sum(
            record.get("visual_budget") == budget for record in records
        )
        key = "all" if budget is None else str(budget)
        summary["by_visual_budget"][key] = {
            "num_expected": budget_expected,
            "num_completed": len(budget_rows),
            "coverage": len(budget_rows) / budget_expected if budget_expected else 0.0,
            "arms": {
                arm.name: summarize_arm_rows(arm, budget_rows) for arm in arms
            },
            "paired_cut_minus_full": _paired_full_cut_contrasts(
                budget_rows,
                arms,
                seed=20261130 + (int(budget) if budget is not None else 0),
            ),
            "paired_same_condition_model_contrasts": _paired_model_contrasts(
                budget_rows,
                arms,
                seed=20301130 + (int(budget) if budget is not None else 0),
            ),
        }
    _atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
