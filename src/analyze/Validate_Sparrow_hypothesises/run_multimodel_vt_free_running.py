"""Stage 2 Free-Running verification for Visual x Text & Iso-KV arms using vdflash_fa."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
VISPEC_ROOT = WORKSPACE_ROOT / "externals" / "ViSpec"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.paper_baselines_lib import (
    load_and_patch_vispec_model,
)
from src.analyze.Validate_Sparrow_hypothesises.run_paper_3b_baselines import (
    _run_vispec_ar_target,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_experiments import _prepare_prompt
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay import (
    _build_prompt_record,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_h21_h31 import _load_records
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.analyze.Validate_Sparrow_hypothesises.vispec_cross_adapter import (
    vispec_text_retention_context,
)
from src.infer.qwen25vl_dflash_compare import (
    _eos_token_ids,
    _load_draft,
    _load_target,
    _resolve_dtype,
    _sha256_tokens,
    _target_greedy,
)
from src.train_VLM.fa_backend import apply_attn_implementation


FREE_RUNNING_ARMS: tuple[dict[str, Any], ...] = (
    {"name": "V100_T100", "visual_retention": None, "text_policy": "T_P100"},
    {"name": "V100_TP10", "visual_retention": None, "text_policy": "T_P10"},
    {"name": "V00_TP10", "visual_retention": 0.0, "text_policy": "T_P10"},
    {"name": "Iso512_TextFirst", "iso_budget": 512, "iso_policy": "TextFirst"},
    {"name": "Iso512_VisualHeavy", "iso_budget": 512, "iso_policy": "VisualHeavy"},
)


def make_dflash_text_callback(
    *,
    prompt_visual_kept: int,
    prompt_text_count: int,
    text_policy: str,
):
    """Build dynamic context_keep_callback for DFlashDraftModel.spec_generate."""

    def _callback(retained_prompt_count: int, gen_count: int, total_len: int) -> torch.Tensor | None:
        if text_policy == "T_P100" or total_len <= 0:
            return None
        # In DFlash spec_generate, retained prompt positions [0..retained_prompt_count)
        # contain prompt_visual_kept + prompt_text_count (ordered as in prompt),
        # and [retained_prompt_count..total_len) are generated text tokens.
        # Approximate visual vs text split cleanly: if prompt_visual_kept == 0, all
        # [0..total_len) are text; otherwise we keep all prompt slots when keeping prompt_text
        # and truncate generated + excess prompt text.
        if text_policy.startswith("T_P"):
            pct = float(text_policy[3:]) / 100.0
            total_txt = prompt_text_count + gen_count
            keep_txt = max(1, round(total_txt * pct))
            # Keep all visual slots (first retained_prompt_count - prompt_text_count if any)
            # and keep only the most recent keep_txt tokens from [prompt_text + gen]
            if keep_txt >= total_txt:
                return None
            # Keep suffix of generated tokens + tail of prompt text if needed
            gen_start = retained_prompt_count
            kept_gen = min(gen_count, keep_txt)
            rem_prompt_txt = max(0, keep_txt - kept_gen)
            parts = []
            if prompt_visual_kept > 0:
                # Keep all retained visual indices (located before the final assistant text tokens)
                # Using exact visual mask is handled in Replay; here in Free-Running we keep
                # [0..prompt_visual_kept) if visual_retention==0 -> 0.
                parts.append(torch.arange(0, prompt_visual_kept, dtype=torch.long))
            if rem_prompt_txt > 0:
                p_start = max(0, retained_prompt_count - rem_prompt_txt)
                parts.append(torch.arange(p_start, retained_prompt_count, dtype=torch.long))
            if kept_gen > 0:
                parts.append(torch.arange(total_len - kept_gen, total_len, dtype=torch.long))
            return torch.cat(parts, dim=0).unique(sorted=True) if parts else torch.tensor([total_len - 1])
        if text_policy.startswith("T_R"):
            k = int(text_policy[3:])
            if gen_count <= k:
                return None
            drop = gen_count - k
            prefix = torch.arange(0, retained_prompt_count, dtype=torch.long)
            tail = torch.arange(retained_prompt_count + drop, total_len, dtype=torch.long)
            return torch.cat((prefix, tail), dim=0)
        return None

    return _callback


def run_free_running(config_path: Path, *, budget_filter: int | None = None, device_override: str | None = None) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    device_str = device_override or str(cfg.get("device", "cuda:0"))
    device = torch.device(device_str)
    dtype = _resolve_dtype(str(cfg.get("dtype", "bf16")), device)
    configure_video_reader(str(cfg.get("video_reader", "decord")))

    out_dir = Path(cfg["output_dir"]) / "free_running"
    out_dir.mkdir(parents=True, exist_ok=True)
    check_free_disk_gib(out_dir, float(cfg.get("min_free_gib", 5.0)))

    all_records = _load_records(
        Path(cfg["manifest"]), Path(cfg["video_root"]), Path(cfg["calibration"]), "vdc"
    )
    by_id = {str(r["sample_id"]): r for r in all_records}
    cohort_ids = json.loads(Path(cfg["cohort_selection"]).read_text(encoding="utf-8"))["sample_ids"]
    limit = cfg.get("free_running_limit", cfg.get("sample_limit", 25))
    if limit is not None:
        cohort_ids = cohort_ids[: int(limit)]

    budgets = [int(budget_filter)] if budget_filter is not None else [int(b) for b in cfg.get("free_running_budgets", [3000, 25000])]
    max_new_tokens = int(cfg.get("max_new_tokens", 256))
    attn_impl = str(cfg.get("free_running_attention", "vdflash_fa"))

    processor, target, _ = _load_target(
        str(cfg["target_model"]),
        device=device,
        dtype=dtype,
        attention="sdpa",
        device_map=device_str,
    )
    if attn_impl == "vdflash_fa":
        try:
            apply_attn_implementation(target, "vdflash_fa")
        except Exception as exc:
            print(f"[warn] vdflash_fa fallback to sdpa on {device_str}: {exc}", flush=True)
            attn_impl = "sdpa"

    stop_ids = _eos_token_ids(processor, target)
    visual_ids = {
        int(v)
        for v in (
            getattr(target.config, "image_token_id", None),
            getattr(target.config, "video_token_id", None),
        )
        if v is not None
    }

    # Run DFlash models from free_running_models
    fr_models = cfg.get("free_running_models", [])
    completed = 0
    for m in fr_models:
        m_name = m["name"]
        m_type = m.get("type", "dflash")
        m_out = out_dir / f"{m_name}.b{budgets[0] if len(budgets)==1 else 'all'}.jsonl"
        done_keys: set[tuple[str, int]] = set()
        if m_out.is_file():
            for line in m_out.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("status") == "ok":
                        done_keys.add((str(rec["sample_id"]), int(rec["budget"])))

        pending_pairs = [(sid, b) for sid in cohort_ids for b in budgets if (sid, b) not in done_keys]
        if not pending_pairs:
            continue

        if m_type == "dflash":
            draft, _ = _load_draft(str(m["checkpoint"]), str(m["draft_config"]), device=device, dtype=dtype)
            draft.config._attn_implementation = "sdpa"
        elif m_type == "vispec":
            # Free standalone target before loading ViSpec, which embeds its own base_model copy.
            if target is not None:
                del target
                target = None
                gc.collect()
                torch.cuda.empty_cache()
            max_pos = 8192 if max(budgets) <= 4000 else 28672
            vispec = load_and_patch_vispec_model(
                m["checkpoint"],
                device_str,
                base_model_path=cfg["target_model"],
                max_pos_embeddings=max_pos,
            )
            draft = vispec
        else:
            continue

        prompt_target = draft.base_model if target is None else target
        for sid in cohort_ids:
            for b in budgets:
                if (sid, b) in done_keys:
                    continue
                check_free_disk_gib(out_dir, float(cfg.get("min_free_gib", 5.0)))
                prompt_rec = _build_prompt_record(by_id[sid])
                prompt_obj, _, _, _ = _prepare_prompt(
                    processor=processor,
                    target=prompt_target,
                    sample=prompt_rec,
                    video_root=str(cfg["video_root"]),
                    device=device,
                    target_visual_tokens=b,
                    allow_out_of_tolerance=False,
                    video_reader=str(cfg.get("video_reader", "decord")),
                )
                input_ids = prompt_obj.inputs["input_ids"].to(device=device, dtype=torch.long)
                position_ids = prompt_obj.position_ids.to(device=device)
                prompt_len = int(input_ids.shape[1])
                vis_cnt = sum(int((input_ids == vid).sum().item()) for vid in visual_ids)
                prompt_txt_cnt = prompt_len - vis_cnt

                with torch.inference_mode():
                    if m_type == "vispec":
                        target_new, target_decode_s = _run_vispec_ar_target(
                            vispec_model=draft,
                            input_ids=input_ids,
                            media=prompt_obj.target_kwargs,
                            stop_ids=list(stop_ids),
                            max_new_tokens=max_new_tokens,
                            device=device,
                        )
                        target_timing = {"decode_s": target_decode_s}
                    else:
                        target_out, target_timing = _target_greedy(
                            target,
                            prompt_obj,
                            max_new_tokens=max_new_tokens,
                            stop_token_ids=stop_ids,
                            device=device,
                        )
                        target_new = [int(x) for x in target_out[0, prompt_len:].tolist()]
                target_sha = _sha256_tokens(target_new)

                arm_metrics: dict[str, Any] = {}
                if m_type == "dflash":
                    for arm in FREE_RUNNING_ARMS:
                        if "iso_budget" in arm:
                            iso_b = int(arm["iso_budget"])
                            if arm["iso_policy"] == "TextFirst":
                                vis_ret = max(0.0, min(1.0, (iso_b - prompt_txt_cnt - 128) / max(1, vis_cnt)))
                                t_pol = "T_P100"
                            else:
                                vis_ret = max(0.0, min(1.0, (iso_b - prompt_txt_cnt - 8) / max(1, vis_cnt)))
                                t_pol = "T_R8"
                        else:
                            vis_ret = arm["visual_retention"]
                            t_pol = arm["text_policy"]

                        kept_vis = vis_cnt if vis_ret is None else math.ceil(float(vis_ret) * vis_cnt)
                        cb = make_dflash_text_callback(
                            prompt_visual_kept=kept_vis,
                            prompt_text_count=prompt_txt_cnt,
                            text_policy=t_pol,
                        )
                        with torch.inference_mode():
                            spec_out = draft.spec_generate(
                                target,
                                input_ids,
                                max_new_tokens=max_new_tokens,
                                stop_token_ids=stop_ids,
                                temperature=0.0,
                                position_ids=position_ids,
                                target_kwargs=prompt_obj.target_kwargs,
                                visual_retention=vis_ret,
                                visual_selector="temporal_spatial",
                                profile_timing=True,
                                context_keep_callback=cb,
                            )
                        spec_new = [int(x) for x in spec_out[0, prompt_len:].tolist()]
                        m_dict = dict(getattr(draft, "last_speculative_metrics", {}))
                        eff = m_dict.get("effective_tokens_per_round", [])
                        acc = m_dict.get("accepted_draft_tokens_per_round", [])
                        arm_metrics[arm["name"]] = {
                            "tau_effective": (sum(eff) / len(eff)) if eff else 0.0,
                            "tau_proposal": (sum(acc) / len(acc)) if acc else 0.0,
                            "exact_parity": spec_new == target_new,
                            "decode_s": float(m_dict.get("speculative_decode_time_s", 0.0)),
                            "rounds": len(eff),
                        }
                else:
                    # ViSpec Free-Running: T_P100 vs T_R16 vs T_R8
                    for t_name, t_pol in (("V_IMGADPT_T_FULL", None), ("V_IMGADPT_T_R16", "recent:16"), ("V_IMGADPT_T_R8", "recent:8")):
                        with torch.inference_mode(), vispec_text_retention_context(
                            draft.spec_layer, prompt_text_count=prompt_txt_cnt + 2, policy=t_pol
                        ):
                            out_ids, new_tok, last_idx, acc_list, dec_s = draft.specgenerate(
                                input_ids=input_ids,
                                temperature=0.0,
                                max_new_tokens=max_new_tokens,
                                max_length=prompt_len + max_new_tokens + 64,
                                log=True,
                                return_acceptance_len=True,
                                return_decode_time=True,
                                **prompt_obj.target_kwargs,
                            )
                        raw_spec = [int(x) for x in out_ids[0, prompt_len:].tolist()]
                        spec_new = raw_spec[:max_new_tokens]
                        rounds = int(last_idx) + 1
                        tau_p = (sum(float(x) for x in acc_list) / len(acc_list)) if acc_list else 0.0
                        arm_metrics[t_name] = {
                            "tau_effective": (len(raw_spec) / max(rounds, 1)) if raw_spec else 0.0,
                            "tau_proposal": tau_p,
                            "exact_parity": spec_new == target_new,
                            "decode_s": float(dec_s),
                            "rounds": rounds,
                        }

                row = {
                    "status": "ok",
                    "model": m_name,
                    "sample_id": sid,
                    "budget": int(b),
                    "attn_impl": attn_impl,
                    "target_output_tokens": len(target_new),
                    "target_output_sha256": target_sha,
                    "target_decode_s": float(target_timing.get("decode_s", 0.0)),
                    "arms": arm_metrics,
                }
                with m_out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
                completed += 1
                print(f"[free-run] {m_name} {sid} b={b} arms={len(arm_metrics)}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()

        del draft
        gc.collect()
        torch.cuda.empty_cache()

    return {"completed_samples": completed, "output_dir": str(out_dir)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)
    res = run_free_running(args.config.resolve(), budget_filter=args.budget, device_override=args.device)
    print(f"[free-run-done] {json.dumps(res)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
