#!/usr/bin/env python3
"""Run MSD-7B Visual sweep at ~200, ~400, ~1500 tokens on RTX A4000 (BF16 + CPU offload).

Keeps exact BF16 precision matching the 3K/12K/13K RTX 3090 points.
Offloads only ``model.visual`` (runs once in prefill) and the last N language layers to CPU RAM,
keeping ``embed_tokens``, ``lm_head``, ``norm``, early/mid layers, and the MSD-7B draft on GPU.
Saves per-run progress to parquet for full resumability.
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
from transformers import AutoConfig, AutoProcessor, DynamicCache, Qwen2_5_VLForConditionalGeneration

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.run_a2m_msd import (
    _eval_msd_arms_on_shared_cache,
)
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    MSDSpecAdapter,
    _capture_target_hidden_layers,
    msd_shifted_visual_mask,
)
from src.analyze.Validate_Sparrow_hypothesises.paper_baselines_lib import load_msd_7b_draft
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.qwen25vl_dflash_compare import (
    _eos_token_ids,
    _target_greedy,
    prepare_video_prompt,
)

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MSD_7B_DIR = WORKSPACE_ROOT / "artifacts" / "MSD-Qwen2.5VL-7B-Instruct"
VDC_ROOT = WORKSPACE_ROOT / "dataset" / "VideoDetailCaption"

# Calibrated for ~200, ~400, ~1500 visual tokens (temporal_patch_size=2, 784 px/token).
BUDGET_SPECS: tuple[tuple[int, int, int], ...] = (
    (200, 2, 156800),
    (400, 4, 156800),
    (1500, 6, 392000),
)


def _build_device_map(model_id: str, cpu_layers: int) -> dict[str, int | str]:
    """Explicit BF16 device map: offload visual + last ``cpu_layers`` LM layers to CPU."""
    cfg = AutoConfig.from_pretrained(model_id)
    n_layers = int(getattr(cfg, "num_hidden_layers", None) or cfg.text_config.num_hidden_layers)
    n_gpu = max(1, n_layers - cpu_layers)

    # transformers 4.52.4 Qwen2.5-VL module hierarchy:
    # model.visual, model.language_model.{embed_tokens,layers.i,norm,rotary_emb}, lm_head
    dmap: dict[str, int | str] = {
        "model.visual": "cpu",
        "model.language_model.embed_tokens": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.norm": 0,
        "lm_head": 0,
    }
    for i in range(n_layers):
        dmap[f"model.language_model.layers.{i}"] = 0 if i < n_gpu else "cpu"
    return dmap


def _load_vdc_samples(limit: int) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with (VDC_ROOT / "test.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            mp4 = VDC_ROOT / raw["local_video_path"]
            if not mp4.is_file():
                continue
            samples.append(
                {
                    "sample_id": str(raw["video_name"]),
                    "mp4_path": mp4,
                    "question": str(raw["question"]),
                    "total_frames": int(raw.get("total_frames", 60)),
                }
            )
            if len(samples) >= limit:
                break
    return samples


def _write_summary(df: pd.DataFrame, out_dir: Path) -> None:
    if df.empty:
        return
    rows = []
    for b, g in df.groupby("budget"):
        sample_means = g.groupby("sample_id")["accepted_prefix"].mean()
        rows.append(
            {
                "budget": int(b),
                "n_samples": int(sample_means.shape[0]),
                "n_anchors": int(g.shape[0]),
                "L_actual_mean": round(float(g["L_actual"].mean()), 1),
                "tau_anchor_mean": round(float(g["accepted_prefix"].mean()), 4),
                "tau_sample_mean": round(float(sample_means.mean()), 4),
                "peak_reserved_gib_max": round(float(g["peak_reserved_gib"].max()), 3),
                "elapsed_s_mean": round(float(g.groupby("sample_id")["elapsed_s"].first().mean()), 2),
            }
        )
    summary = {
        "model": "MSD-7B-d1",
        "dataset": "VideoDetailCaption (test.jsonl)",
        "dtype": "bfloat16",
        "arm": "FF",
        "budgets": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=WORKSPACE_ROOT / "results" / "msd7b_visual_low_budgets_20261228",
    )
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--cpu-layers", type=int, default=4)
    parser.add_argument("--anchor-stride", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / "msd7b_vdc_200_400_1500.parquet"

    configure_video_reader("decord")
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    all_rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, int]] = set()
    if out_parquet.is_file():
        prev = pd.read_parquet(out_parquet)
        all_rows.extend(prev.to_dict("records"))
        done_keys = {(str(r["sample_id"]), int(r["budget"])) for r in all_rows}
        print(f"[MSD7B-LOW] Resuming with {len(done_keys)} completed (sample, budget) pairs.", flush=True)

    samples = _load_vdc_samples(args.num_samples)
    print(f"[MSD7B-LOW] Loaded {len(samples)} local VDC samples | cpu_layers={args.cpu_layers}", flush=True)

    t_load0 = time.perf_counter()
    dmap = _build_device_map(MODEL_ID, cpu_layers=args.cpu_layers)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    target = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        attn_implementation="sdpa",
        device_map=dmap,
        low_cpu_mem_usage=True,
    )
    target.eval()

    draft = load_msd_7b_draft(MSD_7B_DIR, device=device, dtype=dtype)
    draft.embed_tokens = None  # type: ignore[assignment]
    torch.cuda.empty_cache()
    adapter = MSDSpecAdapter(
        draft,
        MSD_7B_DIR / "pytorch_model.bin",
        MSD_7B_DIR / "config.json",
        rope_mode="1d",
    )
    target_embed = target.get_input_embeddings()
    target_lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()
    stop_ids = _eos_token_ids(processor, target)
    vis_ids = [
        int(v)
        for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None))
        if v is not None
    ]
    print(
        f"[MSD7B-LOW] Loaded in {time.perf_counter() - t_load0:.1f}s | "
        f"alloc={torch.cuda.memory_allocated(device)/1024**3:.2f}G "
        f"reserved={torch.cuda.memory_reserved(device)/1024**3:.2f}G",
        flush=True,
    )

    total_pairs = len(samples) * len(BUDGET_SPECS)
    done_count = len(done_keys)

    for s_idx, item in enumerate(samples):
        sid = item["sample_id"]
        mp4_path = item["mp4_path"]
        rec = {"id": sid, "video_path": str(mp4_path), "question": item["question"]}

        for budget_int, nf_raw, pixels in BUDGET_SPECS:
            if (sid, budget_int) in done_keys:
                continue
            t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            nf = min(nf_raw, max(2, item["total_frames"]))
            if nf % 2 == 1:
                nf -= 1

            p_obj = prepare_video_prompt(
                processor=processor,
                target=target,
                record=rec,
                video_root=mp4_path.parent,
                device=device,
                num_frames=nf,
                video_min_pixels=pixels,
                video_max_pixels=pixels,
                video_reader="decord",
            )
            input_ids = p_obj.inputs["input_ids"].to(device)
            prompt_len = int(input_ids.shape[1])
            vis_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for vid in vis_ids:
                vis_mask |= input_ids == vid
            vis_cnt = int(vis_mask.sum().item())

            tg0 = time.perf_counter()
            with torch.inference_mode():
                gen_out, _ = _target_greedy(
                    target,
                    p_obj,
                    max_new_tokens=args.max_new_tokens,
                    stop_token_ids=stop_ids,
                    device=device,
                )
            t_greedy = time.perf_counter() - tg0
            target_ids = [int(x) for x in gen_out[0, prompt_len:].tolist()]
            gen_len = len(target_ids)
            del gen_out
            torch.cuda.empty_cache()

            if gen_len < 2:
                print(f"[MSD7B-LOW] SKIP {sid} B={budget_int}: gen_len={gen_len}", flush=True)
                del p_obj, input_ids, vis_mask
                continue

            th0 = time.perf_counter()
            pos_ids = p_obj.position_ids.to(device)
            starts = pos_ids[:, :, -1:] + 1
            all_pos = torch.cat((pos_ids, starts + torch.arange(gen_len + 32, device=device).view(1, 1, -1)), dim=-1)
            full_ids = torch.cat((input_ids, torch.tensor([target_ids], dtype=torch.long, device=device)), dim=1)
            media = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in p_obj.target_kwargs.items()
                if k != "attention_mask"
            }
            with torch.inference_mode():
                with _capture_target_hidden_layers(target, capture_embed=True) as hbuf:
                    _ = target(
                        input_ids=full_ids,
                        position_ids=all_pos[..., : prompt_len + gen_len],
                        use_cache=False,
                        logits_to_keep=1,
                        **media,
                    )
            t_last = hbuf["last"].detach().to(device=device, dtype=dtype)
            t_first = hbuf["first"].detach().to(device=device, dtype=dtype)
            t_cap = time.perf_counter() - th0
            del full_ids, media, p_obj
            torch.cuda.empty_cache()

            te0 = time.perf_counter()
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
                target_last_h=t_last[:, :prompt_len, :],
                target_first_h=t_first[:, :prompt_len, :],
                target_mid_h=None,
                visual_mask=vis_mask,
                zero_visual=False,
            )
            del t_first
            anchors = list(range(0, max(1, gen_len - 1), args.anchor_stride))
            with torch.inference_mode():
                base_c = DynamicCache()
                adapter._layer_forward_cached(
                    p_fused[:, : prompt_len - 1, :],
                    position_ids=prefill_pos[..., : prompt_len - 1],
                    past_key_values=base_c,
                    key_block_mask=None,
                    query_is_visual=None,
                    chunk_size=2048,
                )
                rows_c = _eval_msd_arms_on_shared_cache(
                    adapter=adapter,
                    base_cache=base_c,
                    cache_use_mask=False,
                    cache_kind="Full",
                    arm_defs=(("FF", False, False),),
                    p_fused_last_row=p_fused[:, prompt_len - 1 : prompt_len, :],
                    prefill_pos_last_row=prefill_pos[..., prompt_len - 1 : prompt_len],
                    prompt_len=prompt_len,
                    gen_len=gen_len,
                    target_last_h=t_last,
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
            t_eval = time.perf_counter() - te0
            peak_g = torch.cuda.max_memory_reserved(device) / (1024**3)
            elapsed = time.perf_counter() - t0
            tau_ff = sum(r["accepted_prefix"] for r in rows_c) / max(1, len(rows_c))

            for r in rows_c:
                r["model"] = "MSD-7B-d1"
                r["budget"] = int(budget_int)
                r["L_actual"] = vis_cnt
                r["prompt_len"] = prompt_len
                r["gen_len"] = gen_len
                r["t_greedy_s"] = round(t_greedy, 2)
                r["t_cap_s"] = round(t_cap, 2)
                r["t_eval_s"] = round(t_eval, 2)
                r["elapsed_s"] = round(elapsed, 2)
                r["peak_reserved_gib"] = round(peak_g, 3)

            all_rows.extend(rows_c)
            df_now = pd.DataFrame(all_rows)
            df_now.to_parquet(out_parquet, index=False)
            _write_summary(df_now, out_dir)
            done_keys.add((sid, budget_int))
            done_count += 1
            print(
                f"[MSD7B-LOW] ({done_count}/{total_pairs}) s={s_idx+1} {sid} B={budget_int} "
                f"L={vis_cnt} gen={gen_len} tau={tau_ff:.4f} "
                f"greedy={t_greedy:.1f}s cap={t_cap:.1f}s eval={t_eval:.1f}s "
                f"total={elapsed:.1f}s peak={peak_g:.2f}G",
                flush=True,
            )
            del base_c, t_last, p_fused, input_ids, vis_mask
            gc.collect()
            torch.cuda.empty_cache()

    df_final = pd.DataFrame(all_rows)
    _write_summary(df_final, out_dir)
    print(f"[MSD7B-LOW-COMPLETE] rows={len(all_rows)} out={out_parquet}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
