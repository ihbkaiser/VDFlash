"""Wave R6-2 (Parallel Dual-GPU): X7 MSD-3B (cuda:1) vs MSD-7B (cuda:0) on Batch 1 (M=20, 3K/13K_C).

Reuses the exact shared-2-cache 2x2 mechanism engine from ``run_a2m_msd.py``:
  - Cache Full -> FF, FM, FV0
  - Cache Mask -> MF, MM

MSD-3B reuses locked Stream 2 greedy trajectories from R6-F3 Batch 1.
MSD-7B generates canonical 7B Stream 2 greedy trajectories (max_new_tokens=256) once and
saves them to ``results/final_v22_r6/trajs/traj_{3k,13k_C}_7b_batch1.jsonl.gz``.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd
import torch
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.build_cohort import CHECKPOINTS
from src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_f3_a4000 import (
    append_r6_traj,
    load_r6_trajs,
)
from src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_videomme_data import LAYOUT_SPECS
from src.analyze.Validate_Sparrow_hypothesises.final_v22.run_a2m_msd import (
    _eval_msd_arms_on_shared_cache,
)
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    MSDSpecAdapter,
    _capture_target_hidden_layers,
    load_diagnostic_draft_adapter,
    msd_shifted_visual_mask,
)
from src.analyze.Validate_Sparrow_hypothesises.paper_baselines_lib import load_msd_7b_draft
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.qwen25vl_dflash_compare import (
    _eos_token_ids,
    _load_target,
    _sha256_tokens,
    _target_greedy,
    prepare_video_prompt,
)

MSD_7B_DIR = WORKSPACE_ROOT / "artifacts" / "MSD-Qwen2.5VL-7B-Instruct"


def _load_x7_pair(model_tag: str, device: torch.device, device_str: str, dtype: torch.dtype):
    if model_tag == "msd_3b":
        processor, target, _ = _load_target(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            device=device,
            dtype=dtype,
            attention="sdpa",
            device_map=device_str,
        )
        adapter = load_diagnostic_draft_adapter(
            WORKSPACE_ROOT / CHECKPOINTS["MSD-d5"],
            WORKSPACE_ROOT / CHECKPOINTS["MSD-d5-cfg"],
            device=device,
            dtype=dtype,
        )
        return processor, target, adapter, "MSD-3B-d5"
    if model_tag == "msd_7b":
        processor, target, _ = _load_target(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            device=device,
            dtype=dtype,
            attention="sdpa",
            device_map=device_str,
        )
        draft = load_msd_7b_draft(MSD_7B_DIR, device=device, dtype=dtype)
        # MSDSpecAdapter always uses target_embed; free duplicate embedding table (~1.1 GiB BF16).
        draft.embed_tokens = None  # type: ignore[assignment]
        torch.cuda.empty_cache()
        adapter = MSDSpecAdapter(
            draft,
            MSD_7B_DIR / "pytorch_model.bin",
            MSD_7B_DIR / "config.json",
            rope_mode="1d",
        )
        return processor, target, adapter, "MSD-7B-d1"
    raise ValueError(f"Unsupported model tag: {model_tag}")


def _capture_target_h_safe(
    target: Any,
    full_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    media: dict[str, Any],
    *,
    capture_to_cpu: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.inference_mode():
        with _capture_target_hidden_layers(target, capture_embed=True) as hbuf:
            _ = target(
                input_ids=full_ids,
                position_ids=pos_ids,
                use_cache=False,
                logits_to_keep=1,
                **media,
            )
    t_last = hbuf["last"]
    t_first = hbuf["first"]
    if capture_to_cpu:
        t_last = t_last.detach().cpu()
        t_first = t_first.detach().cpu()
    return t_last, t_first


def run_x7(
    output_dir: Path,
    model_tag: str,
    *,
    batch_idx: int = 1,
    device_str: str = "cuda:0",
    anchor_stride: int = 4,
    limit: int | None = None,
) -> None:
    check_free_disk_gib(output_dir, 15.0)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16

    manifest = json.loads((output_dir / "batches" / f"batch_{batch_idx}_manifest.json").read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = manifest["items"]
    if limit is not None:
        items = items[:limit]

    traj_dir = output_dir / "trajs"
    traj_dir.mkdir(parents=True, exist_ok=True)
    if model_tag == "msd_3b":
        # Direct reuse of R6-F3 canonical 3B trajectories (zero redundant greedy decode!)
        traj_paths = {
            "3K": traj_dir / f"traj_3k_batch{batch_idx}.jsonl.gz",
            "13K_C": traj_dir / f"traj_13k_C_batch{batch_idx}.jsonl.gz",
        }
    else:
        traj_paths = {
            "3K": traj_dir / f"traj_3k_7b_batch{batch_idx}.jsonl.gz",
            "13K_C": traj_dir / f"traj_13k_C_7b_batch{batch_idx}.jsonl.gz",
        }
    trajs_loaded = {k: load_r6_trajs(p) for k, p in traj_paths.items()}

    out_path = output_dir / (f"x7_{model_tag}_smoke.parquet" if limit is not None else f"x7_{model_tag}.parquet")
    all_rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, int]] = set()
    if limit is None and out_path.is_file():
        prev = pd.read_parquet(out_path)
        all_rows.extend(prev.to_dict("records"))
        done_keys = {(str(r["sample_id"]), int(r["budget"])) for r in all_rows}

    processor, target, adapter, model_label = _load_x7_pair(model_tag, device, device_str, dtype)
    target_embed = target.get_input_embeddings()
    target_lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()
    stop_ids = _eos_token_ids(processor, target)
    vis_ids = [
        int(v)
        for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None))
        if v is not None
    ]
    is_7b = model_tag == "msd_7b"

    for item in items:
        sid = str(item["sample_id"])
        mp4_path = WORKSPACE_ROOT / item["mp4_path"]
        rec = {"id": sid, "video_path": str(mp4_path), "question": item["stream2_prompt"]}

        for spec_key, budget_int in (("3K", 3000), ("13K_C", 13000)):
            if (sid, budget_int) in done_keys:
                continue
            t0 = time.perf_counter()
            check_free_disk_gib(output_dir, 15.0)
            torch.cuda.reset_peak_memory_stats(device)
            spec = LAYOUT_SPECS[spec_key]
            nf = min(spec["frames"], int(item["num_frames"]))
            p_obj = prepare_video_prompt(
                processor=processor,
                target=target,
                record=rec,
                video_root=mp4_path.parent,
                device=device,
                num_frames=nf,
                video_min_pixels=spec["pixels"],
                video_max_pixels=spec["pixels"],
                video_reader="decord",
            )
            input_ids = p_obj.inputs["input_ids"].to(device)
            prompt_len = int(input_ids.shape[1])

            if sid not in trajs_loaded[spec_key]:
                with torch.inference_mode():
                    gen_out, _ = _target_greedy(
                        target, p_obj, max_new_tokens=256, stop_token_ids=stop_ids, device=device
                    )
                g_ids = [int(x) for x in gen_out[0, prompt_len:].tolist()]
                vm_tmp = torch.zeros_like(input_ids, dtype=torch.bool)
                for vid in vis_ids:
                    vm_tmp |= input_ids == vid
                t_rec = {
                    "record_type": "r6_x7_traj",
                    "model": model_label,
                    "sample_id": sid,
                    "batch_idx": int(batch_idx),
                    "protocol": "stream2_explain_nonofficial",
                    "budget": int(budget_int),
                    "layout_id": spec_key,
                    "prompt_length": prompt_len,
                    "visual_count": int(vm_tmp.sum().item()),
                    "video_grid_thw": p_obj.video_grid_thw,
                    "target_greedy_ids": g_ids,
                    "target_greedy_ids_sha256": _sha256_tokens(g_ids),
                }
                append_r6_traj(traj_paths[spec_key], t_rec)
                trajs_loaded[spec_key][sid] = t_rec
                del gen_out
                torch.cuda.empty_cache()

            target_ids = [int(x) for x in trajs_loaded[spec_key][sid]["target_greedy_ids"]]
            gen_len = len(target_ids)
            if gen_len < 2:
                print(f"[X7 {model_label}] SKIP {sid} {spec_key}: gen_len={gen_len}", flush=True)
                del p_obj
                continue

            pos_ids = p_obj.position_ids.to(device)
            starts = pos_ids[:, :, -1:] + 1
            all_pos = torch.cat((pos_ids, starts + torch.arange(gen_len + 32, device=device).view(1, 1, -1)), dim=-1)
            full_ids = torch.cat((input_ids, torch.tensor([target_ids], dtype=torch.long, device=device)), dim=1)
            media = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in p_obj.target_kwargs.items()
                if k != "attention_mask"
            }

            try:
                t_last, t_first = _capture_target_h_safe(
                    target, full_ids, all_pos[..., : prompt_len + gen_len], media,
                    capture_to_cpu=is_7b,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                gc.collect()
                print(f"[X7 {model_label}] OOM retry with CPU capture on {sid} {spec_key}", flush=True)
                t_last, t_first = _capture_target_h_safe(
                    target, full_ids, all_pos[..., : prompt_len + gen_len], media,
                    capture_to_cpu=True,
                )
            del full_ids, media, p_obj
            torch.cuda.empty_cache()

            # Move captured states back to GPU right before draft fused input prep (already tiny vs target activations).
            t_last_gpu = t_last.to(device=device, dtype=dtype)
            t_first_gpu = t_first.to(device=device, dtype=dtype)
            del t_last, t_first

            vis_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for vid in vis_ids:
                vis_mask |= input_ids == vid
            shifted_vm = msd_shifted_visual_mask(vis_mask)[0]
            shifted_vis_indices = torch.nonzero(shifted_vm, as_tuple=False).flatten()
            full_keep = torch.arange(prompt_len, dtype=torch.long, device=device)
            anchor_tok = torch.tensor([[target_ids[0]]], dtype=torch.long, device=device)
            draft_pos, prefill_pos, gen_pos_base = adapter._draft_position_plan(
                all_pos=all_pos,
                prompt_len=prompt_len,
                keep_pos=full_keep,
                tail_len=gen_len + int(adapter.tree_depth) + 4,
                device=device,
            )
            p_fused = adapter._prefill_fused_inputs(
                target_embed=target_embed,
                input_ids=input_ids,
                keep_pos=full_keep,
                anchor=anchor_tok,
                target_last_h=t_last_gpu[:, :prompt_len, :],
                target_first_h=t_first_gpu[:, :prompt_len, :],
                target_mid_h=None,
                visual_mask=vis_mask,
                zero_visual=False,
            )
            del t_first_gpu
            torch.cuda.empty_cache()

            anchors = list(range(0, gen_len - 1, anchor_stride))
            sample_rows: list[dict[str, Any]] = []
            with torch.inference_mode():
                for cache_kind, use_mask, arm_defs in (
                    ("Full", False, (("FF", False, False), ("FM", True, False), ("FV0", False, True))),
                    ("Mask", True, (("MF", False, False), ("MM", True, False))),
                ):
                    base_c = DynamicCache()
                    kbm = shifted_vm[: prompt_len - 1] if use_mask else None
                    qvis = shifted_vm[: prompt_len - 1] if use_mask else None
                    adapter._layer_forward_cached(
                        p_fused[:, : prompt_len - 1, :],
                        position_ids=prefill_pos[..., : prompt_len - 1],
                        past_key_values=base_c,
                        key_block_mask=kbm,
                        query_is_visual=qvis,
                        chunk_size=2048,
                    )
                    rows_c = _eval_msd_arms_on_shared_cache(
                        adapter=adapter,
                        base_cache=base_c,
                        cache_use_mask=use_mask,
                        cache_kind=cache_kind,
                        arm_defs=arm_defs,
                        p_fused_last_row=p_fused[:, prompt_len - 1 : prompt_len, :],
                        prefill_pos_last_row=prefill_pos[..., prompt_len - 1 : prompt_len],
                        prompt_len=prompt_len,
                        gen_len=gen_len,
                        target_last_h=t_last_gpu,
                        target_embed=target_embed,
                        target_lm_head=target_lm_head,
                        draft_pos=draft_pos,
                        gen_pos_base=gen_pos_base,
                        target_ids=target_ids,
                        anchor_offsets=anchors,
                        shifted_vis_mask_1d=shifted_vm,
                        shifted_vis_indices=shifted_vis_indices,
                        sample_id=sid,
                        device=device,
                    )
                    sample_rows.extend(rows_c)
                    del base_c
                    torch.cuda.empty_cache()

            peak_g = torch.cuda.max_memory_reserved(device) / (1024**3)
            vis_cnt = int(vis_mask.sum().item())
            for r in sample_rows:
                r["model"] = model_label
                r["budget"] = int(budget_int)
                r["layout_id"] = spec_key
                r["L_actual"] = vis_cnt
                r["batch_idx"] = int(batch_idx)
                r["peak_reserved_gib"] = round(peak_g, 3)

            all_rows.extend(sample_rows)
            pd.DataFrame(all_rows).to_parquet(out_path, index=False)
            done_keys.add((sid, budget_int))
            arm_means = {
                a: round(sum(x["accepted_prefix"] for x in sample_rows if x["arm"] == a) / max(1, sum(1 for x in sample_rows if x["arm"] == a)), 3)
                for a in ("FF", "FM", "FV0", "MF", "MM")
            }
            print(
                f"[X7 {model_label}] DONE {sid} {spec_key} (L={vis_cnt}) peak={peak_g:.2f}G "
                f"elapsed={time.perf_counter()-t0:.1f}s arms={arm_means}",
                flush=True,
            )
            del t_last_gpu, p_fused, input_ids, vis_mask
            gc.collect()
            torch.cuda.empty_cache()

    print(f"[X7-{model_tag}-COMPLETE] rows={len(all_rows)} out={out_path}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("msd_3b", "msd_7b"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r6"))
    parser.add_argument("--batch-idx", type=int, default=1)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--anchor-stride", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    dev = args.device or ("cuda:0" if args.model == "msd_7b" else "cuda:1")
    run_x7(
        args.output_dir.resolve(),
        args.model,
        batch_idx=args.batch_idx,
        device_str=dev,
        anchor_stride=args.anchor_stride,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
