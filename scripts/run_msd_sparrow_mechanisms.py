"""Run Group 1B (Attention) and Group 2 (Fixed-Trajectory Replay) for MSD-3B and Sparrow-3B."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gc
import gzip
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
for _root in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    _capture_target_hidden_layers,
    load_diagnostic_draft_adapter,
    resolve_msd_sparrow_checkpoint_path,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_h21_h31 import build_prompt_regions
from src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval import (
    build_records_for_dataset,
)
from src.infer.qwen25vl_dflash_compare import PreparedVideoPrompt, _sha256_tokens, _target_greedy
from src.train_VLM.cache_visual10_selfdistill_features import _atomic_json, _load_target_config
from src.train_VLM.evaluate_visual10_selfdistill import _prepare_inputs, _stop_token_ids
from src.train_VLM.fa_backend import apply_attn_implementation
from src.train_VLM.target import Qwen25VLTargetAdapter

ATTENTION_CONDITIONS = (
    ("full", 100.0),
    ("zero", 0.0),
    ("cut", 0.0),
    ("retained_75", 75.0),
    ("retained_50", 50.0),
    ("retained_25", 25.0),
)
BOOTSTRAP_SEED = 20261204
BOOTSTRAP_REPS = 2000


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bootstrap_mean_ci(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return {"n": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(arr), size=(BOOTSTRAP_REPS, len(arr)))
    means = arr[draws].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def _aggregate_region_dicts(items: list[dict[str, dict[str, float | int | None]]]) -> dict[str, dict[str, float | int | None]]:
    if not items:
        return {}
    region_names = list(items[0].keys())
    out: dict[str, dict[str, float | int | None]] = {}
    for name in region_names:
        masses = [float(item[name]["mass"]) for item in items if item.get(name, {}).get("mass") is not None]
        densities = [float(item[name]["density"]) for item in items if item.get(name, {}).get("density") is not None]
        kcounts = [int(item[name]["key_count"]) for item in items if name in item]
        out[name] = {
            "key_count_total": sum(kcounts),
            "key_count_mean": (sum(kcounts) / len(kcounts)) if kcounts else 0.0,
            "mass": (sum(masses) / len(masses)) if masses else None,
            "density": (sum(densities) / len(densities)) if densities else None,
        }
    return out


def _summarize_replay_rows(replay_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Summarize per-video replay metrics + per-slot survival/hazard/Hit@1."""
    by_budget: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in replay_rows:
        if row.get("status") == "ok":
            by_budget[int(row["budget"])].append(row)

    summary_rows: list[dict[str, Any]] = []
    slot_summary_rows: list[dict[str, Any]] = []

    for budget, rows in sorted(by_budget.items()):
        jsd_v = []
        top1_v = []
        hit_f_v = []
        hit_c_v = []
        delta_hit_v = []
        slot1_delta_v = []

        slot_buckets: dict[int, dict[str, Any]] = defaultdict(
            lambda: {
                "videos": set(),
                "total": 0,
                "hit_full": 0.0,
                "hit_cut": 0.0,
                "jsd": [],
                "full_risk": 0,
                "full_reject": 0,
                "cut_risk": 0,
                "cut_reject": 0,
            }
        )

        for r in rows:
            slots = r.get("slots", [])
            if not slots:
                continue
            sid = str(r["sample_id"])
            jsd_v.append(float(np.mean([s["jsd_bits_full_vocab"] for s in slots])))
            top1_v.append(float(np.mean([s["top1_changed"] for s in slots])))
            hf = float(np.mean([s["hit_full"] for s in slots]))
            hc = float(np.mean([s["hit_cut"] for s in slots]))
            hit_f_v.append(hf)
            hit_c_v.append(hc)
            delta_hit_v.append(hc - hf)
            s1 = [s for s in slots if int(s["slot"]) == 1]
            if s1:
                slot1_delta_v.append(float(np.mean([s["hit_cut"] - s["hit_full"] for s in s1])))

            for s in slots:
                k = int(s["slot"])
                b = slot_buckets[k]
                b["videos"].add(sid)
                b["total"] += 1
                b["hit_full"] += float(s["hit_full"])
                b["hit_cut"] += float(s["hit_cut"])
                b["jsd"].append(float(s["jsd_bits_full_vocab"]))
                if s["full_in_risk"]:
                    b["full_risk"] += 1
                if s["full_first_reject"]:
                    b["full_reject"] += 1
                if s["cut_in_risk"]:
                    b["cut_risk"] += 1
                if s["cut_first_reject"]:
                    b["cut_reject"] += 1

        for metric_name, vals in (
            ("jsd_bits_full_vocab", jsd_v),
            ("top1_changed", top1_v),
            ("hit_at_1_full", hit_f_v),
            ("hit_at_1_cut", hit_c_v),
            ("delta_hit_cut_minus_full", delta_hit_v),
            ("slot1_hit_delta_cut_minus_full", slot1_delta_v),
        ):
            est = _bootstrap_mean_ci(vals)
            summary_rows.append({"budget": budget, "metric": metric_name, **est})

        for slot_k, b in sorted(slot_buckets.items()):
            for arm_name, rk, rj, hit_sum in (
                ("Full", b["full_risk"], b["full_reject"], b["hit_full"]),
                ("Cut", b["cut_risk"], b["cut_reject"], b["hit_cut"]),
            ):
                surv = ((rk - rj) / b["total"]) if b["total"] else 0.0
                haz = (rj / rk) if rk > 0 else None
                slot_summary_rows.append(
                    {
                        "budget": budget,
                        "arm": arm_name,
                        "slot": slot_k,
                        "videos": len(b["videos"]),
                        "blocks_total": b["total"],
                        "risk_set": rk,
                        "first_rejects": rj,
                        "survival": surv,
                        "hazard": haz,
                        "hit_at_1": (hit_sum / b["total"]) if b["total"] else 0.0,
                        "jsd_mean": float(np.mean(b["jsd"])) if b["jsd"] else 0.0,
                    }
                )

    return summary_rows, slot_summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-variant",
        action="append",
        default=[],
        help="Optional NAME:CONFIG:CHECKPOINT (repeatable) to share Target AR across models.",
    )
    parser.add_argument("--checkpoint-name", default=None)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--draft-config", type=Path, default=None)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("dataset/VideoDetailCaption/test.jsonl"))
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("results/adaptive_retention_collection_20261120/calibration/calibration.jsonl"),
    )
    parser.add_argument("--budgets", type=int, nargs="+", default=[400, 3000, 13000, 25000])
    parser.add_argument("--mode", choices=("attention", "replay", "both"), default="both")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _write_variant_outputs(
    *,
    variant_name: str,
    variant_dir: Path,
    mode: str,
    done_attn: dict[str, dict[str, Any]],
    done_replay: dict[str, dict[str, Any]],
) -> None:
    preserved: dict[str, str] = {}
    if mode in ("attention", "both") and done_attn:
        attn_rows = list(done_attn.values())
        csv_path = variant_dir / "case_attention_summary.csv"
        fieldnames = [
            "row_id",
            "checkpoint_name",
            "sample_id",
            "target_visual_tokens",
            "visual_condition",
            "status",
            "actual_visual_tokens",
            "draft_context_visual_tokens",
            "retained_visual_positions_sha256",
            "target_output_sha256",
            "output_token_count",
            "visual_mass",
            "visual_density",
            "question_mass",
            "generated_target_mass",
            "current_draft_mass",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for r in attn_rows:
                ov = r.get("overall_regions", {})
                writer.writerow(
                    {
                        "row_id": r["row_id"],
                        "checkpoint_name": r["checkpoint_name"],
                        "sample_id": r["sample_id"],
                        "target_visual_tokens": r["target_visual_tokens"],
                        "visual_condition": r["visual_condition"],
                        "status": r["status"],
                        "actual_visual_tokens": r["actual_visual_tokens"],
                        "draft_context_visual_tokens": r["draft_context_visual_tokens"],
                        "retained_visual_positions_sha256": r["retained_visual_positions_sha256"],
                        "target_output_sha256": r["target_output_sha256"],
                        "output_token_count": r["output_token_count"],
                        "visual_mass": (ov.get("visual") or {}).get("mass"),
                        "visual_density": (ov.get("visual") or {}).get("density"),
                        "question_mass": (ov.get("question_text") or {}).get("mass"),
                        "generated_target_mass": (ov.get("generated_target_hidden") or {}).get("mass"),
                        "current_draft_mass": (ov.get("current_draft_query") or {}).get("mass"),
                    }
                )
        preserved[str(csv_path)] = _sha256_file(csv_path)

        sidecar_path = variant_dir / "mechanism_evidence.json.gz"
        sidecar_rows = []
        for r in attn_rows:
            by_layer = r.get("by_layer")
            if isinstance(by_layer, dict) and by_layer:
                for layer_str, ldata in sorted(by_layer.items(), key=lambda kv: int(kv[0])):
                    for third_str, regs in (ldata.get("by_output_third") or {}).items():
                        sidecar_rows.append(
                            {
                                "row_id": r["row_id"],
                                "checkpoint_name": r["checkpoint_name"],
                                "sample_id": r["sample_id"],
                                "target_visual_tokens": r["target_visual_tokens"],
                                "visual_condition": r["visual_condition"],
                                "layer_index": int(layer_str),
                                "axis": "normalized_output_third",
                                "index": int(third_str),
                                "regions": regs,
                            }
                        )
            else:
                for third_str, regs in r.get("by_output_third", {}).items():
                    sidecar_rows.append(
                        {
                            "row_id": r["row_id"],
                            "checkpoint_name": r["checkpoint_name"],
                            "sample_id": r["sample_id"],
                            "target_visual_tokens": r["target_visual_tokens"],
                            "visual_condition": r["visual_condition"],
                            "layer_index": 0,
                            "axis": "normalized_output_third",
                            "index": int(third_str),
                            "regions": regs,
                        }
                    )
        with gzip.open(sidecar_path, "wt", encoding="utf-8") as handle:
            json.dump(
                {
                    "schema_version": 1,
                    "checkpoint_name": variant_name,
                    "cases": [
                        {
                            k: v
                            for k, v in r.items()
                            if k not in ("overall_regions", "by_output_third", "by_position_band", "by_layer")
                        }
                        for r in attn_rows
                    ],
                    "attention": sidecar_rows,
                },
                handle,
                separators=(",", ":"),
            )
        preserved[str(sidecar_path)] = _sha256_file(sidecar_path)

    if mode in ("replay", "both") and done_replay:
        rep_rows = list(done_replay.values())
        rep_gz = variant_dir / "replay_pairs.jsonl.gz"
        with gzip.open(rep_gz, "wt", encoding="utf-8") as handle:
            for r in rep_rows:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        preserved[str(rep_gz)] = _sha256_file(rep_gz)

        summary_rows, slot_summary_rows = _summarize_replay_rows(rep_rows)
        rep_sum_path = variant_dir / "replay_summary.json"
        _atomic_json(rep_sum_path, {"checkpoint_name": variant_name, "summary": summary_rows})
        preserved[str(rep_sum_path)] = _sha256_file(rep_sum_path)

        slot_csv = variant_dir / "replay_slot_summary.csv"
        if slot_summary_rows:
            with slot_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(slot_summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(slot_summary_rows)
            preserved[str(slot_csv)] = _sha256_file(slot_csv)

    _atomic_json(
        variant_dir / "audit_receipt.json",
        {
            "checkpoint_name": variant_name,
            "mode": mode,
            "attention_case_count": len(done_attn),
            "replay_pair_count": len(done_replay),
            "preserved_sha256": preserved,
        },
    )


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    target_cfg = _load_target_config(args.target_config)
    dtype = {"no": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[
        target_cfg.mixed_precision
    ]

    variants: list[tuple[str, Path, Path, Path]] = []
    if args.model_variant:
        for raw in args.model_variant:
            vname, cfg_s, ckpt_s = raw.split(":", 2)
            ckpt_file = resolve_msd_sparrow_checkpoint_path(Path(ckpt_s))
            variants.append((vname, Path(cfg_s), ckpt_file, args.output_dir / vname))
    else:
        if not args.checkpoint_name or not args.checkpoint_path or not args.draft_config:
            raise ValueError("Provide --model-variant or --checkpoint-name/--checkpoint-path/--draft-config")
        ckpt_file = resolve_msd_sparrow_checkpoint_path(args.checkpoint_path)
        variants.append((args.checkpoint_name, args.draft_config, ckpt_file, args.output_dir))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        "variants": {
            vname: {
                "checkpoint_path": str(ckpt_file.resolve()),
                "checkpoint_sha256": _sha256_file(ckpt_file),
                "draft_config": str(cfg_path.resolve()),
                "draft_config_sha256": _sha256_file(cfg_path),
            }
            for vname, cfg_path, ckpt_file, _ in variants
        },
        "target_config": str(args.target_config.resolve()),
        "target_config_sha256": _sha256_file(args.target_config),
        "budgets": [int(b) for b in args.budgets],
        "mode": args.mode,
        "limit": args.limit,
        "max_new_tokens": args.max_new_tokens,
        "attn_implementation": args.attn_implementation,
        "visual_selector": "temporal_spatial",
    }
    cfg_path = args.output_dir / "run_config.json"
    if cfg_path.is_file():
        existing = json.loads(cfg_path.read_text(encoding="utf-8"))
        if existing != run_cfg:
            raise ValueError(f"run_config.json mismatch at {cfg_path}; use a fresh output directory")
    else:
        _atomic_json(cfg_path, run_cfg)

    adapter = Qwen25VLTargetAdapter.from_pretrained(target_cfg, device=device, dtype=dtype)
    adapter.freeze()
    apply_attn_implementation(adapter.model, args.attn_implementation)
    drafts = {
        vname: load_diagnostic_draft_adapter(ckpt_file, cfg_p, device=device, dtype=dtype)
        for vname, cfg_p, ckpt_file, _ in variants
    }
    stop_ids = _stop_token_ids(adapter.processor.tokenizer)
    visual_ids = [
        int(v)
        for v in (
            getattr(adapter.model.config, "image_token_id", None),
            getattr(adapter.model.config, "video_token_id", None),
        )
        if v is not None
    ]

    state_by_var: dict[str, dict[str, Any]] = {}
    for vname, _, _, vdir in variants:
        vdir.mkdir(parents=True, exist_ok=True)
        attn_p = vdir / "attention_cases_progress.jsonl"
        rep_p = vdir / "replay_pairs_progress.jsonl"
        done_attn: dict[str, dict[str, Any]] = {}
        if attn_p.is_file():
            for line in attn_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    done_attn[row["row_id"]] = row
        done_replay: dict[str, dict[str, Any]] = {}
        if rep_p.is_file():
            for line in rep_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    done_replay[row["pair_id"]] = row
        state_by_var[vname] = {
            "dir": vdir,
            "attn_path": attn_p,
            "rep_path": rep_p,
            "done_attn": done_attn,
            "done_replay": done_replay,
        }

    for budget in args.budgets:
        records = build_records_for_dataset(
            dataset="vdc",
            manifest=args.manifest,
            calibration=args.calibration,
            budget=int(budget),
            limit=args.limit,
        )
        for idx, rec in enumerate(records, 1):
            sample_id = str(rec["sample_id"])
            any_needed = False
            per_var_needed: dict[str, tuple[bool, bool]] = {}
            for vname, _, _, _ in variants:
                st = state_by_var[vname]
                pair_id = f"{vname}:{sample_id}:{budget}"
                need_attn = args.mode in ("attention", "both") and any(
                    f"{vname}:{sample_id}:{budget}:{cond}" not in st["done_attn"]
                    for cond, _ in ATTENTION_CONDITIONS
                )
                need_replay = args.mode in ("replay", "both") and pair_id not in st["done_replay"]
                per_var_needed[vname] = (need_attn, need_replay)
                any_needed = any_needed or need_attn or need_replay
            if not any_needed:
                continue

            input_ids, attention_mask, position_ids, media = _prepare_inputs(adapter, rec)
            target_kwargs = dict(media)
            target_kwargs["attention_mask"] = attention_mask
            prompt = PreparedVideoPrompt(
                record=rec,
                video_path=Path(str(rec["messages"][0]["content"][0]["video"])),
                inputs={"input_ids": input_ids, "attention_mask": attention_mask},
                position_ids=position_ids,
                target_kwargs=target_kwargs,
                frame_counts=(),
                video_grid_thw=(),
            )
            with torch.inference_mode():
                target_out, _ = _target_greedy(
                    adapter.model,
                    prompt,
                    max_new_tokens=args.max_new_tokens,
                    stop_token_ids=stop_ids,
                    device=device,
                )
            prompt_len = int(input_ids.shape[1])
            target_new_ids = [int(x) for x in target_out[0, prompt_len:].tolist()]
            target_sha = _sha256_tokens(target_new_ids)
            vis_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for vid in visual_ids:
                vis_mask |= input_ids == vid
            vis_positions = torch.nonzero(vis_mask[0], as_tuple=False).flatten().tolist()
            sample_proxy = type("SampleProxy", (), {"answer": rec.get("meta", {}).get("answer", "")})()
            prompt_regions = build_prompt_regions(
                input_ids, adapter.processor, vis_positions, sample_proxy, "baseline"
            )

            # Run ONE teacher-forced target pass (logits_to_keep=1) shared across all variants & conditions!
            need_embed = any(drafts[vn].needs_embed_capture for vn, _, _, _ in variants)
            mid_idx = next((drafts[vn].mid_layer_idx for vn, _, _, _ in variants if drafts[vn].mid_layer_idx is not None), None)
            full_ids = torch.cat(
                [input_ids, torch.tensor([target_new_ids], dtype=torch.long, device=device)], dim=1
            )
            starts = position_ids[:, :, -1:] + 1
            gen_offsets = torch.arange(len(target_new_ids), device=device).view(1, 1, -1)
            full_pos = torch.cat([position_ids, starts + gen_offsets], dim=-1) if target_new_ids else position_ids
            with torch.inference_mode(), _capture_target_hidden_layers(
                adapter.model, capture_embed=need_embed, capture_mid_layer_idx=mid_idx
            ) as hbuf:
                tf_out = adapter.model(
                    input_ids=full_ids,
                    position_ids=full_pos,
                    use_cache=False,
                    logits_to_keep=1,
                    output_hidden_states=("last" not in hbuf),
                    **media,
                )
            shared_hiddens = (
                hbuf["last"] if "last" in hbuf else tf_out.hidden_states[-1],
                hbuf.get("first"),
                hbuf.get("mid"),
            )
            del tf_out, full_ids, full_pos

            for vname, _, _, _ in variants:
                need_attn, need_replay = per_var_needed[vname]
                if not need_attn and not need_replay:
                    continue
                draft = drafts[vname]
                st = state_by_var[vname]
                pair_id = f"{vname}:{sample_id}:{budget}"
                if need_attn:
                    with st["attn_path"].open("a", encoding="utf-8") as writer:
                        for cond, ret_pct in ATTENTION_CONDITIONS:
                            row_id = f"{vname}:{sample_id}:{budget}:{cond}"
                            if row_id in st["done_attn"]:
                                continue
                            cap = draft.capture_attention_case(
                                target=adapter.model,
                                input_ids=input_ids,
                                position_ids=position_ids,
                                media=media,
                                prompt_regions=prompt_regions,
                                target_output_ids=target_new_ids,
                                visual_condition=cond,
                                retention_percentage=ret_pct,
                                visual_selector="temporal_spatial",
                                precomputed_target_hiddens=shared_hiddens,
                            )
                            all_stats = [s for recs in cap["third_records"].values() for s in recs]
                            overall = _aggregate_region_dicts(all_stats)
                            by_third = {
                                str(t): _aggregate_region_dicts(cap["third_records"][t])
                                for t in (1, 2, 3)
                                if cap["third_records"][t]
                            }
                            by_band = {
                                str(b): _aggregate_region_dicts(cap["band_records"][b])
                                for b in (0, 1, 2, 3)
                                if cap["band_records"][b]
                            }
                            by_layer = {}
                            for layer_idx, l_thirds in sorted((cap.get("third_records_by_layer") or {}).items()):
                                l_all = [s for recs in l_thirds.values() for s in recs]
                                by_layer[str(layer_idx)] = {
                                    "overall_regions": _aggregate_region_dicts(l_all),
                                    "by_output_third": {
                                        str(t): _aggregate_region_dicts(l_thirds[t])
                                        for t in (1, 2, 3)
                                        if l_thirds.get(t)
                                    },
                                }
                            entry = {
                                "row_id": row_id,
                                "checkpoint_name": vname,
                                "sample_id": sample_id,
                                "target_visual_tokens": int(budget),
                                "visual_condition": cond,
                                "retention_percentage": ret_pct,
                                "status": "ok",
                                "actual_visual_tokens": cap["actual_visual_tokens"],
                                "draft_context_visual_tokens": cap["draft_context_visual_tokens"],
                                "retained_visual_positions_sha256": cap["retained_visual_positions_sha256"],
                                "target_output_sha256": target_sha,
                                "output_token_count": cap["output_token_count"],
                                "overall_regions": overall,
                                "by_output_third": by_third,
                                "by_position_band": by_band,
                                **({"by_layer": by_layer} if by_layer else {}),
                            }
                            writer.write(json.dumps(entry, ensure_ascii=False) + "\n")
                            writer.flush()
                            st["done_attn"][row_id] = entry

                if need_replay:
                    rep = draft.replay_fixed_trajectory_pair(
                        target=adapter.model,
                        input_ids=input_ids,
                        position_ids=position_ids,
                        media=media,
                        target_output_ids=target_new_ids,
                        budget=int(budget),
                        precomputed_target_hiddens=shared_hiddens,
                    )
                    rep_entry = {
                        "pair_id": pair_id,
                        "checkpoint_name": vname,
                        "sample_id": sample_id,
                        **rep,
                    }
                    with st["rep_path"].open("a", encoding="utf-8") as writer:
                        writer.write(json.dumps(rep_entry, ensure_ascii=False) + "\n")
                        writer.flush()
                    st["done_replay"][pair_id] = rep_entry

            counts_str = " ".join(
                f"{vn}:a={len(state_by_var[vn]['done_attn'])}/r={len(state_by_var[vn]['done_replay'])}"
                for vn, _, _, _ in variants
            )
            print(f"[mechanisms budget={budget} {idx}/{len(records)}] {sample_id} {counts_str}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    for vname, _, _, vdir in variants:
        st = state_by_var[vname]
        _write_variant_outputs(
            variant_name=vname,
            variant_dir=vdir,
            mode=args.mode,
            done_attn=st["done_attn"],
            done_replay=st["done_replay"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
