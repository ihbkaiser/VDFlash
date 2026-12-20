"""Stage 2 (FINAL v2.2 R6) F3 on RTX A4000: Video-MME 3K + 13K-C + 13K-A (A1b) for E1.

Generates and saves canonical locked Stream 2 greedy trajectories (max_new_tokens=256)
for 3K, 13K_C, and 13K_A. Batch 1's 3K and 13K_C trajectories are directly reused by
R6-X7 MSD-3B without running Target greedy decode twice.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.build_cohort import CHECKPOINTS
from src.analyze.Validate_Sparrow_hypothesises.final_v22.dflash_mech_ops import (
    _target_layer_indices_for_draft,
    advance_dflash_cache,
    capture_target_layers_no_full_stack,
    pack_captured_context_feature,
)
from src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_videomme_data import LAYOUT_SPECS
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import _crop_cache
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
    partition_prompt_context_indices,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.adaptive_visual_retention import (
    build_visual_nested_order,
    select_visual_context_indices,
)
from src.infer.qwen25vl_dflash_compare import (
    _eos_token_ids,
    _load_draft,
    _load_target,
    _sha256_tokens,
    _target_greedy,
    prepare_video_prompt,
)

# Full 10-arm E1 grid for 3K and 13K_C
ARMS_E1_10: tuple[tuple[str, str, float], ...] = (
    ("Cut", "k", 0),
    ("K64", "k", 64),
    ("K256", "k", 256),
    ("K512", "k", 512),
    ("K2048", "k", 2048),
    ("r1%", "r", 0.01),
    ("r5%", "r", 0.05),
    ("r10%", "r", 0.10),
    ("r25%", "r", 0.25),
    ("Full", "r", 1.00),
)

# A1b (24f hi-res) 4-arm comparison against 13K_C (48f lo-res) and 25K (48f hi-res)
ARMS_A1B_4: tuple[tuple[str, str, float], ...] = (
    ("Cut", "k", 0),
    ("K256", "k", 256),
    ("r10%", "r", 0.10),
    ("Full", "r", 1.00),
)


def _eval_slice(logits: torch.Tensor, expected: list[int]) -> dict[str, Any]:
    rem = int(logits.shape[0])
    target_t = torch.as_tensor(expected[:rem], dtype=torch.long, device=logits.device)
    lp = F.log_softmax(logits.float(), dim=-1)
    top5 = torch.topk(lp, k=5, dim=-1).indices
    top1 = top5[:, 0]
    m_t = top1 == target_t
    matches = [int(x) for x in m_t.tolist()]
    acc = 0
    for m in matches:
        if m:
            acc += 1
        else:
            break
    hit5 = (top5 == target_t[:, None]).any(dim=-1)
    return {
        "accepted_prefix": int(acc),
        "proposal_matches": matches,
        "hit_top1": float(m_t.float().mean().item()),
        "hit_top5": float(hit5.float().mean().item()),
        "target_logp_mean": float(lp.gather(1, target_t[:, None]).squeeze(1).mean().item()),
    }


def _merge_parquets(part_dir: Path, pat: str, out_path: Path) -> int:
    files = sorted(part_dir.glob(pat))
    if not files:
        return 0
    merged = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    merged.to_parquet(out_path, index=False)
    return len(merged)


def load_r6_trajs(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ids = [int(x) for x in r["target_greedy_ids"]]
            sha = _sha256_tokens(ids)
            if sha != r["target_greedy_ids_sha256"]:
                raise RuntimeError(f"Trajectory SHA256 mismatch in {path} for {r.get('sample_id')}")
            out[str(r["sample_id"])] = r
    return out


def append_r6_traj(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


@torch.inference_mode()
def _replay_smatched_arms(
    *,
    smatched: Any,
    target: Any,
    target_embed: Any,
    layer_ids: list[int],
    smatched_lids: list[int],
    prompt_obj: Any,
    target_ids: list[int],
    vis_ids: list[int],
    arm_specs: tuple[tuple[str, str, float], ...],
    sample_id: str,
    batch_idx: int,
    budget: int,
    layout_id: str,
    anchor_stride: int,
    device: torch.device,
    dtype: torch.dtype,
) -> list[dict[str, Any]]:
    input_ids = prompt_obj.inputs["input_ids"].to(device)
    prompt_len = int(input_ids.shape[1])
    gen_len = len(target_ids)
    pos_ids = prompt_obj.position_ids.to(device)
    starts = pos_ids[:, :, -1:] + 1
    all_pos = torch.cat(
        (pos_ids, starts + torch.arange(gen_len + 32, device=device).view(1, 1, -1)),
        dim=-1,
    )
    full_ids = torch.cat(
        (input_ids, torch.tensor([target_ids], dtype=torch.long, device=device)),
        dim=1,
    )
    media = {
        k: v.to(device) if torch.is_tensor(v) else v
        for k, v in prompt_obj.target_kwargs.items()
        if k != "attention_mask"
    }

    with capture_target_layers_no_full_stack(target, layer_ids) as hbuf:
        _ = target(
            input_ids=full_ids,
            position_ids=all_pos[..., : prompt_len + gen_len],
            use_cache=False,
            logits_to_keep=1,
            **media,
        )
    packed_h = pack_captured_context_feature(hbuf["layers"], smatched_lids, device="cpu", dtype=dtype)
    del full_ids, media
    torch.cuda.empty_cache()

    vis_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for vid in vis_ids:
        vis_mask |= input_ids == vid
    vis_idx_cpu, prompt_txt_idx_cpu = partition_prompt_context_indices(vis_mask.cpu())
    vis_set = set(int(x) for x in vis_idx_cpu.tolist())
    prompt_txt_idx = prompt_txt_idx_cpu.to(device)
    nested = build_visual_nested_order(
        context_length=prompt_len,
        visual_positions=vis_idx_cpu,
        position_ids=all_pos[..., :prompt_len].cpu(),
    )
    vis_subsets: dict[str, torch.Tensor] = {}
    for arm_name, mode, val in arm_specs:
        if mode == "k":
            idx_p = select_visual_context_indices(
                context_length=prompt_len,
                visual_positions=vis_idx_cpu,
                position_ids=all_pos[..., :prompt_len].cpu(),
                keep_visual_count=int(val),
                precomputed_order=nested,
            )
        else:
            idx_p = select_visual_context_indices(
                context_length=prompt_len,
                visual_positions=vis_idx_cpu,
                position_ids=all_pos[..., :prompt_len].cpu(),
                retention=float(val),
                precomputed_order=nested,
            )
        vis_subsets[arm_name] = torch.tensor(
            [x for x in idx_p.tolist() if x in vis_set],
            dtype=torch.long,
            device=device,
        )

    d_cache = DynamicCache()
    advance_dflash_cache(
        smatched, d_cache, packed_h, all_pos, target_embed, 0, prompt_len,
        device=device, draft_dtype=dtype,
    )
    cached_end = prompt_len
    block_size = int(smatched.block_size)
    mask_id = int(smatched.mask_token_id)
    attns = [layer.self_attn for layer in smatched.layers]
    anchors = list(range(0, max(0, gen_len - 1), anchor_stride))
    vis_count_actual = int(vis_idx_cpu.numel())
    rows: list[dict[str, Any]] = []

    for a in anchors:
        start = prompt_len + a
        rem = min(block_size - 1, gen_len - 1 - a)
        if rem <= 0:
            continue
        advance_dflash_cache(
            smatched, d_cache, packed_h, all_pos, target_embed, cached_end, start,
            device=device, draft_dtype=dtype,
        )
        cached_end = start
        gen_txt_idx = torch.arange(prompt_len, start, dtype=torch.long, device=device)
        all_txt_idx = torch.cat((prompt_txt_idx, gen_txt_idx), dim=0)
        block_ids = torch.full((1, block_size), mask_id, dtype=torch.long, device=device)
        block_ids[0, 0] = target_ids[a]
        noise_emb = target_embed(block_ids).to(dtype=dtype)
        block_pos = all_pos[..., start : start + block_size]
        empty_ctx = packed_h[:, :0, :].to(device=device, dtype=dtype)
        exp = target_ids[a + 1 : a + 1 + rem]

        for arm_name, _, _ in arm_specs:
            vs = vis_subsets[arm_name]
            keep_idx = torch.cat((vs, all_txt_idx), dim=0).sort().values
            for attn in attns:
                attn.context_keep_indices = keep_idx
            try:
                dh = smatched(
                    target_hidden=empty_ctx,
                    noise_embedding=noise_emb,
                    position_ids=block_pos,
                    past_key_values=d_cache,
                    use_cache=True,
                    is_causal=False,
                )
            finally:
                for attn in attns:
                    attn.context_keep_indices = None
                _crop_cache(d_cache, start)
            logits = smatched._compute_draft_logits(target, dh, block_ids)[0, :rem]
            ev = _eval_slice(logits, exp)
            rows.append(
                {
                    "model": "DFlash-Smatched",
                    "batch_idx": int(batch_idx),
                    "sample_id": sample_id,
                    "budget": int(budget),
                    "layout_id": layout_id,
                    "L_actual": vis_count_actual,
                    "arm": arm_name,
                    "anchor": int(a),
                    "rem": int(rem),
                    "kept_vis": int(vs.numel()),
                    "kept_txt": int(all_txt_idx.numel()),
                    **ev,
                }
            )

    del d_cache, packed_h
    torch.cuda.empty_cache()
    return rows


def run_r6_f3(
    output_dir: Path,
    batch_idx: int,
    *,
    device_str: str = "cuda:1",
    anchor_stride: int = 4,
    limit: int | None = None,
) -> None:
    check_free_disk_gib(output_dir, 15.0)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16

    manifest_path = output_dir / "batches" / f"batch_{batch_idx}_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = manifest["items"]
    if limit is not None:
        items = items[:limit]

    part_dir = output_dir / "f3_parts"
    traj_dir = output_dir / "trajs"
    part_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)

    traj_paths = {
        "3K": traj_dir / f"traj_3k_batch{batch_idx}.jsonl.gz",
        "13K_C": traj_dir / f"traj_13k_C_batch{batch_idx}.jsonl.gz",
        "13K_A": traj_dir / f"traj_13k_A_batch{batch_idx}.jsonl.gz",
    }
    trajs_loaded = {k: load_r6_trajs(p) for k, p in traj_paths.items()}

    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        device=device,
        dtype=dtype,
        attention="sdpa",
        device_map=device_str,
    )
    target_embed = target.get_input_embeddings()
    stop_ids = _eos_token_ids(processor, target)
    vis_ids = [
        int(v)
        for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None))
        if v is not None
    ]
    smatched, _ = _load_draft(
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched"]),
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched-cfg"]),
        device=device,
        dtype=dtype,
    )
    smatched.config._attn_implementation = "sdpa"
    layer_ids = _target_layer_indices_for_draft(smatched)
    smatched_lids = list(smatched.target_layer_ids)

    layout_runs = (
        ("3K", 3000, "3K", ARMS_E1_10, "a1_3k"),
        ("13K_C", 13000, "13K_C", ARMS_E1_10, "a1_13k"),
        ("13K_A", 13000, "13K_A", ARMS_A1B_4, "a1b"),
    )

    for item in items:
        sid = str(item["sample_id"])
        done_file = part_dir / f"b{batch_idx}_{sid}.done"
        if done_file.is_file():
            continue
        t0 = time.perf_counter()
        check_free_disk_gib(output_dir, 15.0)
        torch.cuda.reset_peak_memory_stats(device)
        mp4_path = WORKSPACE_ROOT / item["mp4_path"]
        rec = {
            "id": sid,
            "video_path": str(mp4_path),
            "question": item["stream2_prompt"],
        }
        counts: dict[str, int] = {}
        for spec_key, budget_int, layout_id, arm_specs, tag in layout_runs:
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
            if sid not in trajs_loaded[spec_key]:
                with torch.inference_mode():
                    gen_out, _ = _target_greedy(
                        target,
                        p_obj,
                        max_new_tokens=256,
                        stop_token_ids=stop_ids,
                        device=device,
                    )
                pl = int(p_obj.inputs["input_ids"].shape[1])
                g_ids = [int(x) for x in gen_out[0, pl:].tolist()]
                vm = torch.zeros_like(p_obj.inputs["input_ids"], dtype=torch.bool)
                for vid in vis_ids:
                    vm |= p_obj.inputs["input_ids"] == vid
                t_rec = {
                    "record_type": "r6_traj",
                    "sample_id": sid,
                    "batch_idx": int(batch_idx),
                    "protocol": "stream2_explain_nonofficial",
                    "budget": int(budget_int),
                    "layout_id": layout_id,
                    "prompt_length": pl,
                    "visual_count": int(vm.sum().item()),
                    "video_grid_thw": p_obj.video_grid_thw,
                    "target_greedy_ids": g_ids,
                    "target_greedy_ids_sha256": _sha256_tokens(g_ids),
                }
                append_r6_traj(traj_paths[spec_key], t_rec)
                trajs_loaded[spec_key][sid] = t_rec
                torch.cuda.empty_cache()

            t_ids = [int(x) for x in trajs_loaded[spec_key][sid]["target_greedy_ids"]]
            rows = _replay_smatched_arms(
                smatched=smatched,
                target=target,
                target_embed=target_embed,
                layer_ids=layer_ids,
                smatched_lids=smatched_lids,
                prompt_obj=p_obj,
                target_ids=t_ids,
                vis_ids=vis_ids,
                arm_specs=arm_specs,
                sample_id=sid,
                batch_idx=batch_idx,
                budget=budget_int,
                layout_id=layout_id,
                anchor_stride=anchor_stride,
                device=device,
                dtype=dtype,
            )
            pd.DataFrame(rows).to_parquet(part_dir / f"b{batch_idx}_{sid}.{tag}.parquet", index=False)
            counts[tag] = len(rows)
            del p_obj
            gc.collect()
            torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t0
        peak_g = torch.cuda.max_memory_reserved(device) / (1024**3)
        done_file.write_text(
            json.dumps({"sample_id": sid, "batch_idx": batch_idx, "counts": counts, "elapsed_s": round(elapsed, 2), "peak_gib": round(peak_g, 2)}),
            encoding="utf-8",
        )
        print(f"[R6-F3] B{batch_idx} DONE {sid} counts={counts} elapsed={elapsed:.1f}s peak={peak_g:.2f}G", flush=True)

    if limit is None:
        summary = {
            "f3_a1_3k.parquet": _merge_parquets(part_dir, "*.a1_3k.parquet", output_dir / "f3_a1_3k.parquet"),
            "f3_a1_13k.parquet": _merge_parquets(part_dir, "*.a1_13k.parquet", output_dir / "f3_a1_13k.parquet"),
            "f3_a1b.parquet": _merge_parquets(part_dir, "*.a1b.parquet", output_dir / "f3_a1b.parquet"),
        }
        (output_dir / f"f3_batch{batch_idx}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[R6-F3-BATCH{batch_idx}-COMPLETE] {json.dumps(summary)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r6"))
    parser.add_argument("--batch-idx", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--anchor-stride", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    run_r6_f3(
        args.output_dir.resolve(),
        args.batch_idx,
        device_str=args.device,
        anchor_stride=args.anchor_stride,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
