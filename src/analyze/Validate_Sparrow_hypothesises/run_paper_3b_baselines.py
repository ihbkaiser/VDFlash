"""Evaluate Track 1 (Qwen2.5-VL-3B-Instruct) paper baselines across budgets.

Supports three baseline families on calibrated VDC50 samples:
  - ``glance``: Target AR + GLANCE best-first budget tree (``GLANCE_N12_Full``,
    ``GLANCE_N63_Full`` on F0; ``GLANCE_N63_V10`` on Visual-10%).
  - ``msd_specvlm``: Target AR + ``MSD_3B`` (100% visual), ``MSD_cut_0`` (0%),
    ``MSD_cut_10`` (10% temporal_spatial), ``SpecVLM_prune_MSD_3B`` (10% via
    SpecVLM Stage-I + Stage-II).
  - ``vispec``: Paired base AR + official ``ViSpec-Qwen2.5-VL-3B-Instruct``.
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

from specforge.modeling.auto import AutoDraftModel
from specforge.training.model_loading import load_draft_config_source, warm_start_draft_model
from src.analyze.Validate_Sparrow_hypothesises.paper_baselines_lib import (
    load_and_patch_vispec_model,
    load_msd_3b_draft,
    run_glance_tree_variant,
    run_msd_tree_variant,
)
from src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval import (
    _first_divergence,
    build_records_for_dataset,
)
from src.train_VLM.cache_visual10_selfdistill_features import _atomic_json, _load_target_config
from src.train_VLM.evaluate_visual10_selfdistill import _prepare_inputs, _stop_token_ids, _sync
from src.train_VLM.fa_backend import apply_attn_implementation
from src.train_VLM.target import Qwen25VLTargetAdapter


def _load_dflash_draft(
    *,
    draft_config_path: Path,
    checkpoint_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    attn_impl: str,
) -> torch.nn.Module:
    draft_cfg = load_draft_config_source(str(draft_config_path.resolve()))
    draft_cfg._attn_implementation = attn_impl
    draft = AutoDraftModel.from_config(draft_cfg, torch_dtype=dtype)
    warm_start_draft_model(
        draft,
        str(checkpoint_path.resolve()),
        draft_config=draft_cfg,
        strategy="dflash",
        warm_start_mode="strict",
    )
    draft = draft.to(device=device, dtype=dtype).eval()
    apply_attn_implementation(draft, attn_impl)
    return draft


def _mean_or_zero(vals: list[float]) -> float:
    return (sum(vals) / len(vals)) if vals else 0.0


def _summarize_arms(
    arm_names: list[str],
    per_sample: list[dict[str, Any]],
    *,
    budget: int,
    family: str,
    ar_times: list[float],
    ar_tokens: list[int],
) -> dict[str, Any]:
    total_ar = sum(ar_times)
    summary: dict[str, Any] = {
        "family": family,
        "n": len(per_sample),
        "visual_budget": int(budget),
        "ar_time_s": total_ar,
        "ar_output_tokens": sum(ar_tokens),
        "arms": {},
    }
    for name in arm_names:
        arm_rows = [r["arms"][name] for r in per_sample]
        total_t = sum(r["total_s"] for r in arm_rows)
        e2e_speedup = (total_ar / total_t) if total_t > 0 else 0.0
        parities = [bool(r["greedy_parity"]) for r in arm_rows]
        summary["arms"][name] = {
            "tau_proposal_mean": _mean_or_zero([r["tau_proposal"] for r in arm_rows]),
            "tau_effective_mean": _mean_or_zero([r["tau_effective"] for r in arm_rows]),
            "e2e_speedup_mean": _mean_or_zero([r["e2e_speedup"] for r in arm_rows]),
            "e2e_speedup_aggregate": e2e_speedup,
            "decode_speedup_mean": _mean_or_zero([r["decode_speedup"] for r in arm_rows]),
            "prefill_s_mean": _mean_or_zero([r["prefill_s"] for r in arm_rows]),
            "select_s_mean": _mean_or_zero([r["select_s"] for r in arm_rows]),
            "draft_s_mean": _mean_or_zero([r["draft_s"] for r in arm_rows]),
            "verify_s_mean": _mean_or_zero([r["verify_s"] for r in arm_rows]),
            "decode_s_mean": _mean_or_zero([r["decode_s"] for r in arm_rows]),
            "total_s_mean": _mean_or_zero([r["total_s"] for r in arm_rows]),
            "total_s_sum": total_t,
            "draft_kv_len_mean": _mean_or_zero([r["draft_kv_len"] for r in arm_rows]),
            "kept_visual_tokens_mean": _mean_or_zero([r["kept_visual_tokens"] for r in arm_rows]),
            "mean_verify_len_mean": _mean_or_zero([r.get("mean_verify_len", 0.0) for r in arm_rows]),
            "greedy_parity_rate": sum(parities) / max(len(parities), 1),
            "output_tokens_sum": sum(r["output_tokens"] for r in arm_rows),
        }
    return summary


def _run_vispec_ar_target(
    *,
    vispec_model: Any,
    input_ids: torch.Tensor,
    media: dict[str, Any],
    stop_ids: list[int],
    max_new_tokens: int,
    device: torch.device,
) -> tuple[list[int], float]:
    """Run autoregressive greedy decoding on ViSpec's KVQwen2_5_VL base_model."""

    from vispec.model.kv_cache import initialize_past_key_values  # type: ignore[import-not-found]
    from vispec.model.utils import reset_tree_mode  # type: ignore[import-not-found]

    past_key_values, _data, current_length_data = initialize_past_key_values(
        vispec_model.base_model
    )
    current_length_data.zero_()
    reset_tree_mode(vispec_model)
    stop_set = set(int(x) for x in stop_ids)

    _sync(device)
    t0 = time.perf_counter()
    outputs = vispec_model.base_model(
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
        outputs = vispec_model.base_model(
            input_ids=next_tok,
            use_cache=True,
            past_key_values=past_key_values,
        )
    _sync(device)
    elapsed = time.perf_counter() - t0
    return out_tokens, elapsed


def _run_ar_target(
    *,
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    media: dict[str, Any],
    stop_ids: list[int],
    max_new_tokens: int,
    device: torch.device,
) -> tuple[list[int], float]:
    _sync(device)
    t0 = time.perf_counter()
    ar_out = model.generate(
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
    elapsed = time.perf_counter() - t0
    tokens = [int(x) for x in ar_out[0, input_ids.shape[1] :].tolist()]
    return tokens, elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("glance", "msd_specvlm", "vispec"), required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--draft-config", type=Path, default=Path("configs/dflash_configs/balanced.json"))
    parser.add_argument("--f0-checkpoint", type=Path, default=None)
    parser.add_argument("--distill-checkpoint", type=Path, default=None)
    parser.add_argument("--msd-checkpoint", type=Path, default=None)
    parser.add_argument("--vispec-checkpoint", type=Path, default=Path("artifacts/ViSpec-Qwen2.5-VL-3B-Instruct"))
    parser.add_argument("--manifest", type=Path, default=Path("dataset/VideoDetailCaption/test.jsonl"))
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("results/adaptive_retention_collection_20261120/calibration/calibration.jsonl"),
    )
    parser.add_argument("--attn-implementation", default="vdflash_fa")
    parser.add_argument("--device", default="cuda:0")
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

    if args.family == "vispec":
        # Prepare identical Qwen2.5-VL inputs on CPU first, then free adapter model weights before loading ViSpec
        stop_ids = _stop_token_ids(adapter.processor.tokenizer)
        prepared_records: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor, dict[str, Any]]] = []
        for rec in records:
            inputs, _ = adapter.prepare_messages(rec["messages"])
            input_ids = inputs["input_ids"].cpu()
            attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids)).cpu()
            media = {
                k: (v.cpu() if torch.is_tensor(v) else v)
                for k, v in inputs.items()
                if k not in {"input_ids", "attention_mask", "position_ids"}
            }
            prepared_records.append((rec, input_ids, attention_mask, media))
        del adapter
        torch.cuda.empty_cache()

        vispec = load_and_patch_vispec_model(
            args.vispec_checkpoint,
            str(device),
            base_model_path=target_cfg.target_model,
        )
        arm_names = ["ViSpec_3B"]

        for idx, (rec, input_ids_cpu, attn_cpu, media_cpu) in enumerate(prepared_records):
            input_ids = input_ids_cpu.to(device)
            attention_mask = attn_cpu.to(device)
            media = {
                k: (
                    v.to(device)
                    if (torch.is_tensor(v) and k != "second_per_grid_ts")
                    else v
                )
                for k, v in media_cpu.items()
            }

            with torch.inference_mode():
                # Warmup sample 0 before timing
                if idx == 0:
                    _ = _run_vispec_ar_target(
                        vispec_model=vispec,
                        input_ids=input_ids,
                        media=media,
                        stop_ids=stop_ids,
                        max_new_tokens=16,
                        device=device,
                    )
                ar_out_ids, ar_s = _run_vispec_ar_target(
                    vispec_model=vispec,
                    input_ids=input_ids,
                    media=media,
                    stop_ids=stop_ids,
                    max_new_tokens=args.max_new_tokens,
                    device=device,
                )

                _sync(device)
                t0 = time.perf_counter()
                out_ids, new_tok, last_idx, acc_len_list, decode_time = vispec.specgenerate(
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

            raw_spec_ids = [int(x) for x in out_ids[0, int(input_ids.shape[1]) :].tolist()]
            spec_out_ids = raw_spec_ids[: args.max_new_tokens]
            rounds = int(last_idx) + 1
            tau_eff = len(raw_spec_ids) / max(rounds, 1)
            tau_prop = (sum(float(x) for x in acc_len_list) / len(acc_len_list)) if acc_len_list else 0.0
            decode_s = float(decode_time) if decode_time is not None else total_s
            prefill_s = max(0.0, total_s - decode_s)
            parity = spec_out_ids == ar_out_ids
            vis_tok_id = int(getattr(vispec.base_model.config, "video_token_id", 151656))
            vis_cnt = int((input_ids == vis_tok_id).sum().item())

            ar_times.append(ar_s)
            ar_tokens.append(len(ar_out_ids))
            sample_row = {
                "id": rec.get("id"),
                "prompt_len": int(input_ids.shape[1]),
                "ar_time_s": ar_s,
                "ar_output_tokens": len(ar_out_ids),
                "arms": {
                    "ViSpec_3B": {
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
            r = sample_row["arms"]["ViSpec_3B"]
            print(
                f"[{idx + 1}/{len(records)}] {rec.get('id')} plen={input_ids.shape[1]} "
                f"AR={ar_s:.2f}s | ViSpec_3B: tau={r['tau_effective']:.2f} "
                f"e2e={r['e2e_speedup']:.2f}x parity={r['greedy_parity']}",
                flush=True,
            )

    else:
        attn_impl = apply_attn_implementation(adapter.model, args.attn_implementation)
        visual_ids = sorted(set().union(*adapter.visual_token_ids))
        stop_ids = _stop_token_ids(adapter.processor.tokenizer)

        if args.family == "glance":
            if args.f0_checkpoint is None:
                raise ValueError("--f0-checkpoint required for --family glance")
            f0_draft = _load_dflash_draft(
                draft_config_path=args.draft_config,
                checkpoint_path=args.f0_checkpoint,
                device=device,
                dtype=dtype,
                attn_impl=attn_impl,
            )
            distill_draft = (
                _load_dflash_draft(
                    draft_config_path=args.draft_config,
                    checkpoint_path=args.distill_checkpoint,
                    device=device,
                    dtype=dtype,
                    attn_impl=attn_impl,
                )
                if args.distill_checkpoint is not None
                else None
            )
            arm_specs: list[tuple[str, torch.nn.Module, int, float | None]] = [
                ("GLANCE_N12_Full", f0_draft, 12, None),
                ("GLANCE_N63_Full", f0_draft, 63, None),
            ]
            if distill_draft is not None:
                arm_specs.append(("GLANCE_N63_V10", distill_draft, 63, 0.1))
            arm_names = [a[0] for a in arm_specs]
        else:
            if args.msd_checkpoint is None:
                raise ValueError("--msd-checkpoint required for --family msd_specvlm")
            msd_draft = load_msd_3b_draft(args.msd_checkpoint, device=device, dtype=dtype)
            msd_modes = [
                ("MSD_3B", "full"),
                ("MSD_cut_0", "cut0"),
                ("MSD_cut_10", "cut10"),
                ("SpecVLM_prune_MSD_3B", "specvlm"),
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
                if args.family == "glance":
                    for arm_name, model_d, tree_b, ret in arm_specs:
                        res = run_glance_tree_variant(
                            target=adapter.model,
                            draft=model_d,
                            input_ids=input_ids,
                            position_ids=position_ids,
                            media=media,
                            visual_ids=visual_ids,
                            stop_ids=stop_ids,
                            max_new_tokens=args.max_new_tokens,
                            device=device,
                            tree_budget=tree_b,
                            branch_k=12,
                            visual_retention=ret,
                        )
                        parity = res["output_ids"] == ar_out_ids
                        res["e2e_speedup"] = (ar_s / res["total_s"]) if res["total_s"] > 0 else 0.0
                        res["decode_speedup"] = (ar_s / res["decode_s"]) if res["decode_s"] > 0 else 0.0
                        res["greedy_parity"] = parity
                        res["first_divergence"] = None if parity else _first_divergence(ar_out_ids, res["output_ids"])
                        res.pop("output_ids", None)
                        arm_results[arm_name] = res
                else:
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
