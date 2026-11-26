"""Evaluate Track 2 (Qwen2.5-VL-7B-Instruct) official paper baselines.

Supports:
  - ``msd_7b``: Paired 7B Target AR (``vdflash_fa``) + official
    ``lucylyn/MSD-Qwen2.5VL-7B-Instruct`` across ``MSD_7B`` (100% visual),
    ``MSD_cut_0_7B`` (0% visual), ``MSD_cut_10_7B`` (10% temporal_spatial),
    and ``SpecVLM_prune_MSD_7B`` (10% via SpecVLM Stage-I + Stage-II).
  - ``sparrow_7b``: Paired 7B KVCache AR + official
    ``fourss/Sparrow/Sparrow-Qwen2.5-VL-7B-Instruct``.
"""

from __future__ import annotations

import argparse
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

from src.analyze.Validate_Sparrow_hypothesises.paper_baselines_lib import (
    load_and_patch_sparrow_model,
    load_and_patch_vispec_model,
    load_msd_7b_draft,
    run_msd_tree_variant,
)
from src.analyze.Validate_Sparrow_hypothesises.run_paper_3b_baselines import (
    _run_ar_target,
    _summarize_arms,
)
from src.analyze.Validate_Sparrow_hypothesises.runtime import last_position_lm_head
from src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval import (
    _first_divergence,
    build_records_for_dataset,
)
from src.train_VLM.cache_visual10_selfdistill_features import _atomic_json, _load_target_config
from src.train_VLM.evaluate_visual10_selfdistill import _prepare_inputs, _stop_token_ids, _sync
from src.train_VLM.fa_backend import apply_attn_implementation
from src.train_VLM.target import Qwen25VLTargetAdapter


def _run_kv_ar_target(
    *,
    spec_model: Any,
    input_ids: torch.Tensor,
    media: dict[str, Any],
    stop_ids: list[int],
    max_new_tokens: int,
    device: torch.device,
    use_sparrow_kv: bool,
) -> tuple[list[int], float]:
    if use_sparrow_kv:
        from sparrow.model.kv_cache import initialize_past_key_values  # type: ignore[import-not-found]
        from sparrow.model.utils import reset_tree_mode  # type: ignore[import-not-found]
    else:
        from vispec.model.kv_cache import initialize_past_key_values  # type: ignore[import-not-found]
        from vispec.model.utils import reset_tree_mode  # type: ignore[import-not-found]

    past_key_values, _data, current_length_data = initialize_past_key_values(spec_model.base_model)
    current_length_data.zero_()
    reset_tree_mode(spec_model)
    stop_set = set(int(x) for x in stop_ids)

    _sync(device)
    t0 = time.perf_counter()
    outputs = spec_model.base_model(
        input_ids=input_ids,
        past_key_values=past_key_values,
        use_cache=True,
        **media,
    )
    out_tokens: list[int] = []
    for _ in range(max_new_tokens):
        next_tok = outputs.logits[:, -1:].argmax(dim=-1)
        tok_id = int(next_tok.item())
        out_tokens.append(tok_id)
        if tok_id in stop_set or len(out_tokens) >= max_new_tokens:
            break
        outputs = spec_model.base_model(
            input_ids=next_tok.to(input_ids.device),
            use_cache=True,
            past_key_values=past_key_values,
        )
    _sync(device)
    elapsed = time.perf_counter() - t0
    return out_tokens, elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("msd_7b", "sparrow_7b", "vispec_7b"), required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--target-config",
        type=Path,
        default=Path("results/paper_baselines_7b_20261123/target_local_7b.json"),
    )
    parser.add_argument(
        "--msd-checkpoint",
        type=Path,
        default=Path("artifacts/MSD-Qwen2.5VL-7B-Instruct"),
    )
    parser.add_argument(
        "--sparrow-checkpoint",
        type=Path,
        default=Path("artifacts/Sparrow-Qwen2.5-VL-7B/Sparrow-Qwen2.5-VL-7B-Instruct"),
    )
    parser.add_argument(
        "--vispec-checkpoint",
        type=Path,
        default=Path("artifacts/ViSpec-Qwen2.5-VL-7B-Instruct"),
    )
    parser.add_argument("--rope-mode", choices=("1d", "mrope"), default="1d")
    parser.add_argument("--max-pos-embeddings", type=int, default=16384)
    parser.add_argument("--manifest", type=Path, default=Path("dataset/VideoDetailCaption/test.jsonl"))
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("results/adaptive_retention_collection_20261120/calibration/calibration.jsonl"),
    )
    parser.add_argument("--attn-implementation", default="vdflash_fa")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kv-device-map", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "samples.jsonl").write_text("", encoding="utf-8")

    records = build_records_for_dataset(
        dataset="vdc",
        manifest=args.manifest,
        calibration=args.calibration,
        budget=args.budget,
        limit=args.limit,
    )
    if not records:
        raise RuntimeError(f"No calibrated records found for budget={args.budget}")

    target_cfg = _load_target_config(args.target_config)
    adapter = Qwen25VLTargetAdapter.from_pretrained(target_cfg, device=device, dtype=dtype)
    adapter.freeze()

    per_sample: list[dict[str, Any]] = []
    ar_times: list[float] = []
    ar_tokens: list[int] = []

    if args.family in {"sparrow_7b", "vispec_7b"}:
        stop_ids = _stop_token_ids(adapter.processor.tokenizer)
        prepared_records: list[tuple[dict[str, Any], torch.Tensor, dict[str, Any]]] = []
        for rec in records:
            inputs, _ = adapter.prepare_messages(rec["messages"])
            input_ids = inputs["input_ids"].cpu()
            media = {
                k: (v.cpu() if torch.is_tensor(v) else v)
                for k, v in inputs.items()
                if k not in {"input_ids", "attention_mask", "position_ids"}
            }
            prepared_records.append((rec, input_ids, media))
        del adapter
        torch.cuda.empty_cache()

        use_sparrow = args.family == "sparrow_7b"
        if use_sparrow:
            kv_model = load_and_patch_sparrow_model(
                args.sparrow_checkpoint,
                args.kv_device_map,
                base_model_path=target_cfg.target_model,
                max_pos_embeddings=args.max_pos_embeddings,
            )
            arm_label = "Sparrow_7B"
        else:
            kv_model = load_and_patch_vispec_model(
                args.vispec_checkpoint,
                args.kv_device_map,
                base_model_path=target_cfg.target_model,
                max_pos_embeddings=args.max_pos_embeddings,
            )
            arm_label = "ViSpec_7B"
        arm_names = [arm_label]

        for idx, (rec, input_ids_cpu, media_cpu) in enumerate(prepared_records):
            input_ids = input_ids_cpu.to(device)
            media = {
                k: (
                    v.to(device)
                    if (torch.is_tensor(v) and k != "second_per_grid_ts")
                    else v
                )
                for k, v in media_cpu.items()
            }

            with last_position_lm_head(kv_model.base_model, threshold=512), torch.inference_mode():
                if idx == 0:
                    _ = _run_kv_ar_target(
                        spec_model=kv_model,
                        input_ids=input_ids,
                        media=media,
                        stop_ids=stop_ids,
                        max_new_tokens=16,
                        device=device,
                        use_sparrow_kv=use_sparrow,
                    )
                ar_out_ids, ar_s = _run_kv_ar_target(
                    spec_model=kv_model,
                    input_ids=input_ids,
                    media=media,
                    stop_ids=stop_ids,
                    max_new_tokens=args.max_new_tokens,
                    device=device,
                    use_sparrow_kv=use_sparrow,
                )

                _sync(device)
                t0 = time.perf_counter()
                spec_ret = kv_model.specgenerate(
                    input_ids=input_ids,
                    temperature=0.0,
                    max_new_tokens=args.max_new_tokens,
                    max_length=int(input_ids.shape[1]) + args.max_new_tokens + 64,
                    log=True,
                    return_acceptance_len=True,
                    return_decode_time=True,
                    **media,
                )
                _sync(device)
                total_s = time.perf_counter() - t0
                out_ids, _new_tok, last_idx, acc_len_list, decode_time = spec_ret[:5]

            raw_spec_ids = [int(x) for x in out_ids[0, int(input_ids.shape[1]) :].tolist()]
            spec_out_ids = raw_spec_ids[: args.max_new_tokens]
            rounds = int(last_idx) + 1
            tau_eff = len(raw_spec_ids) / max(rounds, 1)
            tau_prop = (sum(float(x) for x in acc_len_list) / len(acc_len_list)) if acc_len_list else 0.0
            decode_s = float(decode_time) if decode_time is not None else total_s
            prefill_s = max(0.0, total_s - decode_s)
            parity = spec_out_ids == ar_out_ids
            vis_tok_id = int(getattr(kv_model.base_model.config, "video_token_id", 151656))
            vis_cnt = int((input_ids == vis_tok_id).sum().item())

            ar_times.append(ar_s)
            ar_tokens.append(len(ar_out_ids))
            sample_row = {
                "id": rec.get("id"),
                "prompt_len": int(input_ids.shape[1]),
                "ar_time_s": ar_s,
                "ar_output_tokens": len(ar_out_ids),
                "arms": {
                    arm_label: {
                        "rounds": rounds,
                        "output_tokens": len(spec_out_ids),
                        "tau_proposal": tau_prop,
                        "tau_effective": tau_eff,
                        "prefill_s": prefill_s,
                        "select_s": 0.0,
                        "draft_s": 0.0,
                        "verify_s": decode_s,
                        "decode_s": decode_s,
                        "total_s": total_s,
                        "e2e_speedup": (ar_s / total_s) if total_s > 0 else 0.0,
                        "decode_speedup": (ar_s / decode_s) if decode_s > 0 else 0.0,
                        "greedy_parity": parity,
                        "first_divergence": None if parity else _first_divergence(ar_out_ids, spec_out_ids),
                        "kept_visual_tokens": 0,
                        "total_visual_tokens": vis_cnt,
                        "draft_kv_len": 0,
                        "mean_verify_len": 30.0,
                    }
                },
            }
            per_sample.append(sample_row)
            with (args.output_dir / "samples.jsonl").open("a", encoding="utf-8") as sf:
                sf.write(json.dumps(sample_row) + "\n")
            torch.cuda.empty_cache()
            r = sample_row["arms"][arm_label]
            print(
                f"[{idx + 1}/{len(records)}] {rec.get('id')} plen={input_ids.shape[1]} "
                f"AR={ar_s:.2f}s | {arm_label}: tau={r['tau_effective']:.2f} "
                f"e2e={r['e2e_speedup']:.2f}x parity={r['greedy_parity']}",
                flush=True,
            )

    else:
        attn_impl = apply_attn_implementation(adapter.model, args.attn_implementation)
        visual_ids = sorted(set().union(*adapter.visual_token_ids))
        stop_ids = _stop_token_ids(adapter.processor.tokenizer)
        msd_draft = load_msd_7b_draft(args.msd_checkpoint, device=device, dtype=dtype)
        msd_modes = [
            ("MSD_7B", "full"),
            ("MSD_cut_0_7B", "cut0"),
            ("MSD_cut_10_7B", "cut10"),
            ("SpecVLM_prune_MSD_7B", "specvlm"),
        ]
        arm_names = [m[0] for m in msd_modes]

        for idx, rec in enumerate(records):
            input_ids, attention_mask, position_ids, media = _prepare_inputs(adapter, rec)
            with torch.inference_mode():
                if idx == 0:
                    _ = _run_ar_target(
                        model=adapter.model,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        media=media,
                        stop_ids=stop_ids,
                        max_new_tokens=16,
                        device=device,
                    )
                ar_out_ids, ar_s = _run_ar_target(
                    model=adapter.model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    media=media,
                    stop_ids=stop_ids,
                    max_new_tokens=args.max_new_tokens,
                    device=device,
                )
                ar_times.append(ar_s)
                ar_tokens.append(len(ar_out_ids))

                arm_results: dict[str, dict[str, Any]] = {}
                for arm_name, vis_mode in msd_modes:
                    res = run_msd_tree_variant(
                        target=adapter.model,
                        draft=msd_draft,
                        input_ids=input_ids,
                        position_ids=position_ids,
                        media=media,
                        visual_ids=visual_ids,
                        stop_ids=stop_ids,
                        max_new_tokens=args.max_new_tokens,
                        device=device,
                        attn_impl=attn_impl,
                        visual_mode=vis_mode,
                        rope_mode=args.rope_mode,
                    )
                    parity = res["output_ids"] == ar_out_ids
                    res["e2e_speedup"] = (ar_s / res["total_s"]) if res["total_s"] > 0 else 0.0
                    res["decode_speedup"] = (ar_s / res["decode_s"]) if res["decode_s"] > 0 else 0.0
                    res["greedy_parity"] = parity
                    res["first_divergence"] = None if parity else _first_divergence(ar_out_ids, res["output_ids"])
                    res.pop("output_ids", None)
                    arm_results[arm_name] = res

            sample_row = {
                "id": rec.get("id"),
                "prompt_len": int(input_ids.shape[1]),
                "ar_time_s": ar_s,
                "ar_output_tokens": len(ar_out_ids),
                "arms": arm_results,
            }
            per_sample.append(sample_row)
            with (args.output_dir / "samples.jsonl").open("a", encoding="utf-8") as sf:
                sf.write(json.dumps(sample_row) + "\n")
            torch.cuda.empty_cache()
            msg_parts = [f"{a}: tau={arm_results[a]['tau_effective']:.2f} e2e={arm_results[a]['e2e_speedup']:.2f}x" for a in arm_names]
            print(
                f"[{idx + 1}/{len(records)}] {rec.get('id')} plen={input_ids.shape[1]} "
                f"AR={ar_s:.2f}s | " + " | ".join(msg_parts),
                flush=True,
            )

    summary = _summarize_arms(
        arm_names,
        per_sample,
        budget=args.budget,
        family=args.family,
        ar_times=ar_times,
        ar_tokens=ar_tokens,
    )
    _atomic_json(args.output_dir / "per_sample.json", per_sample)
    _atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
