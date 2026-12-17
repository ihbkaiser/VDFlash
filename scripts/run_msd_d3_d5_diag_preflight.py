#!/usr/bin/env python3
"""Preflight & RoPE alignment verification for MSD Depth 3 and Depth 5 diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn.functional as F

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    _capture_target_hidden_layers,
    load_diagnostic_draft_adapter,
    resolve_msd_sparrow_checkpoint_path,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_h21_h31 import build_prompt_regions
from src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval import (
    build_records_for_dataset,
)
from src.infer.qwen25vl_dflash_compare import PreparedVideoPrompt, _target_greedy
from src.train_VLM.cache_visual10_selfdistill_features import _atomic_json, _load_target_config
from src.train_VLM.evaluate_visual10_selfdistill import _prepare_inputs, _stop_token_ids
from src.train_VLM.fa_backend import apply_attn_implementation
from src.train_VLM.target import Qwen25VLTargetAdapter


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def inspect_checkpoint(ckpt_dir: Path, cfg_path: Path) -> dict[str, Any]:
    state_file = resolve_msd_sparrow_checkpoint_path(ckpt_dir)
    raw = torch.load(state_file, map_location="cpu", weights_only=False)
    sd = raw.get("draft_state_dict", raw) if isinstance(raw, dict) else raw
    layer_indices = sorted(
        {
            int(k.split(".")[1])
            for k in sd
            if k.startswith("layers.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
        }
    )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return {
        "checkpoint_dir": str(ckpt_dir),
        "state_file": str(state_file),
        "state_sha256": sha256_file(state_file),
        "state_size_bytes": state_file.stat().st_size,
        "config_path": str(cfg_path),
        "config_sha256": sha256_file(cfg_path),
        "config_num_hidden_layers": cfg.get("num_hidden_layers"),
        "config_rope_mode": cfg.get("rope_mode"),
        "global_step": raw.get("global_step") if isinstance(raw, dict) else None,
        "epoch": raw.get("epoch") if isinstance(raw, dict) else None,
        "strategy": raw.get("strategy") if isinstance(raw, dict) else None,
        "checkpoint_layer_indices": layer_indices,
        "num_state_keys": len(sd),
    }


def teacher_forced_top1(
    *,
    adapter_draft: Any,
    target: torch.nn.Module,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    target_new_ids: list[int],
    media: dict[str, Any],
    rope_mode: str,
) -> dict[str, float]:
    """Compare teacher-forced next-token Top-1 accuracy under mrope vs 1d."""
    device = input_ids.device
    prompt_len = int(input_ids.shape[1])
    gen_len = len(target_new_ids)
    full_ids = torch.cat(
        [input_ids, torch.tensor([target_new_ids], dtype=torch.long, device=device)], dim=1
    )
    starts = position_ids[:, :, -1:] + 1
    gen_offsets = torch.arange(gen_len, device=device).view(1, 1, -1)
    full_pos = torch.cat([position_ids, starts + gen_offsets], dim=-1)

    with torch.inference_mode(), _capture_target_hidden_layers(target, capture_embed=True) as hbuf:
        out = target(
            input_ids=full_ids,
            position_ids=full_pos,
            use_cache=False,
            logits_to_keep=1,
            output_hidden_states=("last" not in hbuf),
            **media,
        )
    target_last_h = hbuf["last"] if "last" in hbuf else out.hidden_states[-1]
    target_first_h = hbuf["first"]

    visual_ids = [
        int(v)
        for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None))
        if v is not None
    ]
    visual_mask = torch.zeros_like(full_ids, dtype=torch.bool)
    for vid in visual_ids:
        visual_mask |= full_ids == vid

    cond_h = target_last_h[:, :-1, :]
    next_emb = target_first_h[:, 1:, :]
    vis_mask_shifted = visual_mask[:, 1:]
    if rope_mode == "mrope":
        pos_in = full_pos[:, :, :-1]
    else:
        seq_1d = torch.arange(cond_h.shape[1], dtype=torch.long, device=device)
        pos_in = seq_1d.view(1, 1, -1).expand(3, 1, -1).contiguous()

    with torch.inference_mode():
        fused = adapter_draft.draft.prepare_inputs(
            cond_h.to(adapter_draft.draft.fusion_projection.weight.dtype),
            next_emb.to(adapter_draft.draft.fusion_projection.weight.dtype),
            next_emb.to(adapter_draft.draft.fusion_projection.weight.dtype),
            vis_mask_shifted,
        )
        h_pred = fused
        for layer in adapter_draft.draft.layers:
            h_pred = layer(h_pred, None, pos_in)
        lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()
        eval_start = prompt_len - 1
        pred_h_gen = h_pred[:, eval_start:, :]
        logits = lm_head(pred_h_gen)[0]
        pred_ids = logits.argmax(dim=-1)
        true_ids = full_ids[0, prompt_len:]
        top1 = float((pred_ids == true_ids).float().mean().item())
        top5_idx = logits.topk(5, dim=-1).indices
        top5 = float((top5_idx == true_ids.unsqueeze(-1)).any(dim=-1).float().mean().item())
        cos = float(
            F.cosine_similarity(
                pred_h_gen.float(), target_last_h[:, prompt_len:, :].float(), dim=-1
            ).mean().item()
        )
    return {"top1_acc": top1, "top5_acc": top5, "cosine_sim": cos}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--d3-dir",
        type=Path,
        default=Path("dataset/qwen25vl-3b-msd-checkpoints/qwen25vl-3b-msd-depth3-latest/qwen25vl-3b-msd-depth3-latest"),
    )
    parser.add_argument(
        "--d5-dir",
        type=Path,
        default=Path("dataset/qwen25vl-3b-msd-checkpoints/qwen25vl-3b-msd-depth5-latest/qwen25vl-3b-msd-depth5-latest"),
    )
    parser.add_argument(
        "--d3-config",
        type=Path,
        default=Path("configs/msd_depth3_depth5_eval/qwen2.5-vl-3b-msd-depth3.json"),
    )
    parser.add_argument(
        "--d5-config",
        type=Path,
        default=Path("configs/msd_depth3_depth5_eval/qwen2.5-vl-3b-msd-depth5.json"),
    )
    parser.add_argument("--target-config", type=Path, default=Path("configs/sparrow_e2_3b_eval/target_local_3b.json"))
    parser.add_argument("--manifest", type=Path, default=Path("dataset/VideoDetailCaption/test.jsonl"))
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("results/adaptive_retention_collection_20261120/calibration/calibration.jsonl"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("results/checkpoint_diagnostics_msd_d3_d5_preflight/preflight.json"))
    args = parser.parse_args()

    print("=== 1. Inspecting Checkpoints & Manifests ===", flush=True)
    meta = {
        "msd_d3": inspect_checkpoint(args.d3_dir, args.d3_config),
        "msd_d5": inspect_checkpoint(args.d5_dir, args.d5_config),
    }
    print(json.dumps(meta, indent=2), flush=True)

    device = torch.device(args.device)
    target_cfg = _load_target_config(args.target_config)
    dtype = {"no": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[target_cfg.mixed_precision]

    adapter = Qwen25VLTargetAdapter.from_pretrained(target_cfg, device=device, dtype=dtype)
    adapter.freeze()
    apply_attn_implementation(adapter.model, "sdpa")
    stop_ids = _stop_token_ids(adapter.processor.tokenizer)
    visual_ids = [
        int(v)
        for v in (getattr(adapter.model.config, "image_token_id", None), getattr(adapter.model.config, "video_token_id", None))
        if v is not None
    ]

    drafts = {
        "msd_d3": load_diagnostic_draft_adapter(args.d3_dir, args.d3_config, device=device, dtype=dtype),
        "msd_d5": load_diagnostic_draft_adapter(args.d5_dir, args.d5_config, device=device, dtype=dtype),
    }

    records = build_records_for_dataset(
        dataset="vdc",
        manifest=args.manifest,
        calibration=args.calibration,
        budget=400,
        limit=args.limit,
    )

    sample_checks: list[dict[str, Any]] = []
    for rec in records:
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
            ar_out, _ = _target_greedy(
                adapter.model, prompt, max_new_tokens=args.max_new_tokens, stop_token_ids=stop_ids, device=device
            )
        prompt_len = int(input_ids.shape[1])
        target_new_ids = [int(x) for x in ar_out[0, prompt_len:].tolist()]

        vis_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for vid in visual_ids:
            vis_mask |= input_ids == vid
        vis_pos = torch.nonzero(vis_mask[0], as_tuple=False).flatten().tolist()
        sample_proxy = type("SampleProxy", (), {"answer": rec.get("meta", {}).get("answer", "")})()
        prompt_regions = build_prompt_regions(input_ids, adapter.processor, vis_pos, sample_proxy, "baseline")

        per_model: dict[str, Any] = {}
        for mname, d in drafts.items():
            tf_mrope = teacher_forced_top1(
                adapter_draft=d,
                target=adapter.model,
                input_ids=input_ids,
                position_ids=position_ids,
                target_new_ids=target_new_ids,
                media=media,
                rope_mode="mrope",
            )
            tf_1d = teacher_forced_top1(
                adapter_draft=d,
                target=adapter.model,
                input_ids=input_ids,
                position_ids=position_ids,
                target_new_ids=target_new_ids,
                media=media,
                rope_mode="1d",
            )
            spec_res: dict[str, Any] = {}
            for arm_lbl, ret, zero in (("Full", None, False), ("Ret10", 0.1, False), ("Cut", 0.0, False), ("Zero", None, True)):
                with torch.inference_mode():
                    spec_out = d.spec_generate(
                        adapter.model,
                        input_ids,
                        max_new_tokens=args.max_new_tokens,
                        stop_token_ids=stop_ids,
                        position_ids=position_ids,
                        target_kwargs=target_kwargs,
                        visual_retention=ret,
                        visual_selector="temporal_spatial",
                        zero_visual=zero,
                    )
                spec_ids = [int(x) for x in spec_out[0, prompt_len:].tolist()]
                m = d.last_speculative_metrics
                valid_r = [i for i, v in enumerate(m["valid_acceptance_rounds"]) if v]
                tau_p = sum(m["accepted_draft_tokens_per_round"][i] for i in valid_r) / len(valid_r) if valid_r else 0.0
                tau_e = sum(m["effective_tokens_per_round"][i] for i in valid_r) / len(valid_r) if valid_r else 0.0
                spec_res[arm_lbl] = {
                    "parity": spec_ids == target_new_ids,
                    "tau_proposal": tau_p,
                    "tau_effective": tau_e,
                    "rounds": len(valid_r),
                    "visual_tokens_retained": m["visual_tokens_retained"],
                }

            cap = d.capture_attention_case(
                target=adapter.model,
                input_ids=input_ids,
                position_ids=position_ids,
                media=media,
                prompt_regions=prompt_regions,
                target_output_ids=target_new_ids,
                visual_condition="full",
                retention_percentage=100.0,
            )
            rep = d.replay_fixed_trajectory_pair(
                target=adapter.model,
                input_ids=input_ids,
                position_ids=position_ids,
                media=media,
                target_output_ids=target_new_ids,
                budget=400,
            )
            per_model[mname] = {
                "tf_mrope": tf_mrope,
                "tf_1d": tf_1d,
                "spec_400": spec_res,
                "attn_layers_captured": sorted(cap["third_records_by_layer"].keys()),
                "replay_slots": len(rep.get("slots", [])),
                "replay_slot1_jsd": rep["slots"][0]["jsd_bits_full_vocab"] if rep.get("slots") else None,
            }
            print(
                f"[{rec['sample_id']}][{mname}] TF_mrope top1={tf_mrope['top1_acc']:.3f} vs TF_1d top1={tf_1d['top1_acc']:.3f} | "
                f"Full tau_eff={spec_res['Full']['tau_effective']:.2f} (parity={spec_res['Full']['parity']}) | "
                f"Cut tau_eff={spec_res['Cut']['tau_effective']:.2f} (parity={spec_res['Cut']['parity']}) | "
                f"layers={per_model[mname]['attn_layers_captured']}",
                flush=True,
            )

        sample_checks.append({"sample_id": rec["sample_id"], "target_tokens": len(target_new_ids), "models": per_model})

    payload = {"checkpoints": meta, "samples": sample_checks}
    _atomic_json(args.out, payload)
    print(f"Preflight report saved to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
