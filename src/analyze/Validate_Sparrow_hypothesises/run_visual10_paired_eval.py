"""Paired multi-arm GPU evaluation for Visual-10% DFlash self-distillation.

Runs Target AR greedy once per sample, then evaluates one or more draft arms
(e.g., F0 base-full, S0 base-10%, C0 base-cut, S_distill distill-10%) on the
exact same GPU, inputs, and preprocessing contract. Supports per-sample JSONL
resume and summarizes aggregate + video-level metrics.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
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
from src.train_VLM.fa_backend import (
    apply_attn_implementation,
    resolve_attn_implementation,
)
from src.train_VLM.target import Qwen25VLTargetAdapter


@dataclass(frozen=True)
class ArmSpec:
    name: str
    model_key: str  # "base" or "distill"
    visual_retention: float | None  # None => full visual (100%)
    visual_selector: str  # "temporal_spatial" or "prefix"


def parse_arm_spec(raw: str) -> ArmSpec:
    parts = raw.split(":")
    if len(parts) != 4:
        raise ValueError(
            f"Invalid arm spec {raw!r}; expected NAME:base|distill:full|FLOAT:temporal_spatial|prefix"
        )
    name, model_key, retention_raw, selector = parts
    if model_key not in {"base", "distill"}:
        raise ValueError(f"Unsupported model_key {model_key!r} in {raw!r}")
    if retention_raw == "full":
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
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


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


def _first_divergence(target_ids: list[int], spec_ids: list[int]) -> int | None:
    for idx, (a, b) in enumerate(zip(target_ids, spec_ids)):
        if a != b:
            return idx
    if len(target_ids) != len(spec_ids):
        return min(len(target_ids), len(spec_ids))
    return None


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

    with torch.inference_mode():
        _sync(device)
        target_started = time.perf_counter()
        target_output = target.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **media,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            temperature=None,
            use_cache=True,
            **({"eos_token_id": stop_ids} if stop_ids else {}),
        )
        _sync(device)
        target_seconds = time.perf_counter() - target_started

    target_new_tensor = target_output[:, prompt_len:]
    target_new_ids = [int(x) for x in target_new_tensor[0].tolist()]
    target_text = tokenizer.decode(target_new_ids, skip_special_tokens=True)

    arm_results: dict[str, Any] = {}
    for arm in arms:
        draft = drafts[arm.model_key]
        with torch.inference_mode():
            _sync(device)
            spec_started = time.perf_counter()
            spec_output = draft.spec_generate(
                target,
                input_ids,
                max_new_tokens=max_new_tokens,
                stop_token_ids=stop_ids,
                temperature=0.0,
                position_ids=position_ids,
                target_kwargs=media,
                visual_retention=arm.visual_retention,
                visual_selector=arm.visual_selector,
                profile_timing=True,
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
        rounds = len(accepted)
        arm_results[arm.name] = {
            "model_key": arm.model_key,
            "visual_retention_requested": arm.visual_retention,
            "visual_selector": arm.visual_selector,
            "visual_tokens_retained": int(metrics.get("visual_tokens_retained", visual_count)),
            "visual_retention_actual": float(metrics.get("visual_retention_actual", 1.0)),
            "parity": bool(parity),
            "first_divergence_pos": div_pos,
            "spec_output_tokens": len(spec_new_ids),
            "spec_prediction_text": (
                target_text
                if parity
                else tokenizer.decode(spec_new_ids, skip_special_tokens=True)
            ),
            "rounds": rounds,
            "accepted_draft_tokens": sum(accepted),
            "accepted_draft_tokens_per_round": accepted,
            "full_accepted_draft_tokens_per_round": full_accepted,
            "proposal_capacity_per_round": capacities,
            "effective_tokens_per_round": effective,
            "tau_proposal": (sum(accepted) / rounds if rounds else 0.0),
            "tau_effective": (sum(effective) / rounds if rounds else 0.0),
            "speculative_generate_time_s": spec_seconds,
            "target_prefill_time_s": float(metrics.get("target_prefill_time_s", 0.0)),
            "visual_selection_time_s": float(metrics.get("visual_selection_time_s", 0.0)),
            "draft_forward_time_s": float(metrics.get("draft_forward_time_s", 0.0)),
            "target_verifier_time_s": float(metrics.get("target_verifier_time_s", 0.0)),
            "target_kv_bytes_peak": int(metrics.get("target_kv_bytes_peak", 0)),
            "draft_kv_bytes_peak": int(metrics.get("draft_kv_bytes_peak", 0)),
        }

    return {
        "id": record["id"],
        "sample_id": record["sample_id"],
        "visual_budget": record.get("visual_budget"),
        "prompt_tokens": prompt_len,
        "visual_tokens_total": visual_count,
        "target_output_tokens": len(target_new_ids),
        "target_prediction_text": target_text,
        "input_prepare_time_s": prepare_seconds,
        "target_generate_time_s": target_seconds,
        "meta": record.get("meta", {}),
        "arms": arm_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("vdc", "videochair", "vidhalluc", "mvbench"), required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--nframes", type=int, default=12)
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--target-config", required=True, type=Path)
    parser.add_argument("--draft-config", required=True, type=Path)
    parser.add_argument("--base-checkpoint", required=True, type=Path)
    parser.add_argument("--distill-checkpoint", required=True, type=Path)
    parser.add_argument(
        "--arms",
        nargs="+",
        default=[
            "F0:base:full:temporal_spatial",
            "S0:base:0.1:temporal_spatial",
            "C0:base:0.0:temporal_spatial",
            "S_distill:distill:0.1:temporal_spatial",
        ],
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--warmup-samples", type=int, default=1)
    parser.add_argument("--attn-implementation", choices=("sdpa", "vdflash_fa", "flash_attention_2"), default="sdpa")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    arms = [parse_arm_spec(item) for item in args.arms]
    records = build_records_for_dataset(
        dataset=args.dataset,
        manifest=args.manifest,
        calibration=args.calibration,
        budget=args.budget,
        dataset_root=args.dataset_root,
        nframes=args.nframes,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        limit=args.limit,
    )
    if not records:
        raise ValueError("No evaluation records found")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples_jsonl = args.output_dir / "samples.jsonl"
    completed_ids: set[str] = set()
    if samples_jsonl.exists():
        for line in samples_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if all(arm.name in row.get("arms", {}) for arm in arms):
                    completed_ids.add(str(row["id"]))
            except json.JSONDecodeError:
                continue

    target_config = _load_target_config(args.target_config)
    device = torch.device(args.device)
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

    from specforge.modeling.auto import AutoDraftModel
    from specforge.training.model_loading import (
        load_draft_config_source,
        warm_start_draft_model,
    )

    drafts: dict[str, torch.nn.Module] = {}
    needed_models = {arm.model_key for arm in arms}
    ckpt_map = {
        "base": str(args.base_checkpoint.resolve()),
        "distill": str(args.distill_checkpoint.resolve()),
    }
    for model_key in sorted(needed_models):
        draft_cfg = load_draft_config_source(str(args.draft_config.resolve()))
        draft_cfg._attn_implementation = attn_impl
        draft = AutoDraftModel.from_config(draft_cfg, torch_dtype=dtype)
        warm_start_draft_model(
            draft,
            ckpt_map[model_key],
            draft_config=draft_cfg,
            strategy="dflash",
            warm_start_mode="strict",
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
        f"[{args.dataset} budget={args.budget} device={args.device}] "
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
            arm_str = " ".join(
                f"{arm.name}:tau={row['arms'][arm.name]['tau_effective']:.2f}/p={int(row['arms'][arm.name]['parity'])}"
                for arm in arms
            )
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
    gpu_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu"
    )
    summary: dict[str, Any] = {
        "dataset": args.dataset,
        "visual_budget": args.budget,
        "device": args.device,
        "gpu_name": gpu_name,
        "num_expected": len(records),
        "num_completed": len(ordered_rows),
        "max_new_tokens": args.max_new_tokens,
        "base_checkpoint": ckpt_map["base"],
        "distill_checkpoint": ckpt_map["distill"],
        "peak_allocated_memory_gb": peak_mem_gb,
        "arms": {},
    }
    for arm in arms:
        arm_rows = [r["arms"][arm.name] for r in ordered_rows]
        tot_rounds = sum(a["rounds"] for a in arm_rows)
        tot_acc = sum(a["accepted_draft_tokens"] for a in arm_rows)
        tot_eff = sum(sum(a["effective_tokens_per_round"]) for a in arm_rows)
        summary["arms"][arm.name] = {
            "tau_proposal_micro": tot_acc / tot_rounds if tot_rounds else 0.0,
            "tau_effective_micro": tot_eff / tot_rounds if tot_rounds else 0.0,
            "tau_effective_sample_mean": (
                sum(a["tau_effective"] for a in arm_rows) / len(arm_rows)
                if arm_rows
                else 0.0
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
            "target_time_mean_s": (
                sum(r["target_generate_time_s"] for r in ordered_rows) / len(ordered_rows)
                if ordered_rows
                else 0.0
            ),
            "draft_kv_bytes_peak_mean": (
                sum(a["draft_kv_bytes_peak"] for a in arm_rows) / len(arm_rows)
                if arm_rows
                else 0.0
            ),
        }
    _atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
