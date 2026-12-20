"""Wave 1a (RTX A4000): F3 (500 ca = F3-Traj 50 + A1-3K 100 + A1-13K 250 + A1b 100)."""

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
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import _crop_cache
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay import _build_prompt_record
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_experiments import _prepare_prompt
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_h21_h31 import _load_records
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
    load_locked_trajectories,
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


FIXED_KS_E1 = (64, 256, 512, 2048)
ARMS_13K_C = (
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
ARMS_13K_A = (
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
    all_pos = torch.cat((pos_ids, starts + torch.arange(gen_len + 32, device=device).view(1, 1, -1)), dim=-1)
    full_ids = torch.cat((input_ids, torch.tensor([target_ids], dtype=torch.long, device=device)), dim=1)
    media = {k: v.to(device) if torch.is_tensor(v) else v for k, v in prompt_obj.target_kwargs.items() if k != "attention_mask"}

    with capture_target_layers_no_full_stack(target, layer_ids) as hbuf:
        _ = target(
            input_ids=full_ids, position_ids=all_pos[..., : prompt_len + gen_len],
            use_cache=False, logits_to_keep=1, **media,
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
        context_length=prompt_len, visual_positions=vis_idx_cpu, position_ids=all_pos[..., :prompt_len].cpu()
    )
    vis_subsets: dict[str, torch.Tensor] = {}
    for arm_name, mode, val in arm_specs:
        if mode == "k":
            idx_p = select_visual_context_indices(
                context_length=prompt_len, visual_positions=vis_idx_cpu,
                position_ids=all_pos[..., :prompt_len].cpu(),
                keep_visual_count=int(val), precomputed_order=nested,
            )
        else:
            idx_p = select_visual_context_indices(
                context_length=prompt_len, visual_positions=vis_idx_cpu,
                position_ids=all_pos[..., :prompt_len].cpu(),
                retention=float(val), precomputed_order=nested,
            )
        vis_subsets[arm_name] = torch.tensor([x for x in idx_p.tolist() if x in vis_set], dtype=torch.long, device=device)

    d_cache = DynamicCache()
    advance_dflash_cache(
        smatched, d_cache, packed_h, all_pos, target_embed, 0, prompt_len,
        device=device, draft_dtype=dtype,
    )
    cached_end = prompt_len
    block_size = int(smatched.block_size)
    mask_id = int(smatched.mask_token_id)
    attns = [layer.self_attn for layer in smatched.layers]
    anchors = list(range(0, gen_len - 1, anchor_stride))
    actual_L = int(vis_idx_cpu.numel())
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
        expected = target_ids[a + 1 : a + 1 + rem]

        for arm_name, _mode, _val in arm_specs:
            kv_t = vis_subsets[arm_name]
            keep_idx = torch.cat((kv_t, all_txt_idx), dim=0).sort().values
            for attn in attns:
                attn.context_keep_indices = keep_idx
            try:
                dh = smatched(
                    target_hidden=empty_ctx, noise_embedding=noise_emb,
                    position_ids=block_pos, past_key_values=d_cache,
                    use_cache=True, is_causal=False,
                )
            finally:
                for attn in attns:
                    attn.context_keep_indices = None
                _crop_cache(d_cache, start)
            logits = smatched._compute_draft_logits(target, dh, block_ids)[0, :rem]
            ev = _eval_slice(logits, expected)
            rows.append(
                {
                    "sample_id": sample_id,
                    "budget": int(budget),
                    "layout_id": layout_id,
                    "actual_visual_tokens": actual_L,
                    "anchor": int(a),
                    "rem": int(rem),
                    "arm": arm_name,
                    "kept_vis": int(kv_t.numel()),
                    "kept_txt": int(all_txt_idx.numel()),
                    **ev,
                }
            )
    del d_cache, packed_h
    return rows


def run_f3_a4000(output_dir: Path, device_str: str = "cuda:1", anchor_stride: int = 4) -> None:
    check_free_disk_gib(output_dir, 10.0)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16
    cohort = json.loads((output_dir / "cohort_r5.json").read_text(encoding="utf-8"))
    sample_ids: list[str] = cohort["sample_ids"]
    entries: dict[str, Any] = cohort["entries"]

    pairs_dir = WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/replay/pairs"
    trajs_3k = load_locked_trajectories(pairs_dir, key_mode="legacy", verify_sha256=True)
    all_recs = _load_records(
        WORKSPACE_ROOT / "dataset/VideoDetailCaption/test.jsonl",
        WORKSPACE_ROOT / "dataset/VideoDetailCaption",
        WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/calibration/calibration.jsonl",
        "vdc",
    )
    by_id = {str(r["sample_id"]): r for r in all_recs}
    video_root = str(WORKSPACE_ROOT / "dataset/VideoDetailCaption")

    part_dir = output_dir / "f3_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    traj13k_path = output_dir / "f3_traj13k.jsonl.gz"

    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct", device=device, dtype=dtype, attention="sdpa", device_map=device_str
    )
    target_embed = target.get_input_embeddings()
    stop_ids = _eos_token_ids(processor, target)
    vis_ids = [int(v) for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None)) if v is not None]

    # Step 1: F3-Traj (50 ca = 25 videos x 2 layouts: 13k_48f_lo [C] & 13k_24f_hi [A])
    existing_traj13k: dict[tuple[str, str], dict[str, Any]] = {}
    if traj13k_path.is_file():
        with gzip.open(traj13k_path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    m = json.loads(line)
                    existing_traj13k[(str(m["sample_id"]), str(m["layout_id"]))] = m

    new_traj_written = False
    for sid in sample_ids:
        ent = entries[sid]
        prompt_rec = _build_prompt_record(by_id[sid])
        for layout_id, settings in (("13k_48f_lo", ent["settings_13k_C"]), ("13k_24f_hi", ent["settings_13k_A"])):
            if (sid, layout_id) in existing_traj13k:
                continue
            check_free_disk_gib(output_dir, 10.0)
            t0 = time.perf_counter()
            prompt_obj = prepare_video_prompt(
                processor, target, prompt_rec, video_root=video_root, device=device,
                num_frames=int(settings["frames"]),
                video_min_pixels=int(settings["min_pixels"]),
                video_max_pixels=int(settings["max_pixels"]),
                video_reader="decord",
            )
            inp = prompt_obj.inputs["input_ids"].to(device)
            pl = int(inp.shape[1])
            vis_mask = torch.zeros_like(inp, dtype=torch.bool)
            for vid in vis_ids:
                vis_mask |= inp == vid
            vis_pos = torch.nonzero(vis_mask[0], as_tuple=False).flatten().tolist()
            grid_thw = prompt_obj.target_kwargs["video_grid_thw"].detach().cpu().tolist()
            ar_out, _ = _target_greedy(target, prompt_obj, max_new_tokens=256, stop_token_ids=stop_ids, device=device)
            gen_ids = [int(x) for x in ar_out[0, pl:].tolist()]
            rec = {
                "record_type": "pair_meta",
                "sample_id": sid,
                "target_visual_tokens": 13000,
                "layout_id": layout_id,
                "target_id": "Qwen/Qwen2.5-VL-3B-Instruct",
                "settings": settings,
                "video_grid_thw": grid_thw,
                "prompt_length": pl,
                "actual_visual_tokens": len(vis_pos),
                "visual_positions": vis_pos,
                "target_greedy_ids": gen_ids,
                "target_greedy_ids_sha256": _sha256_tokens(gen_ids),
            }
            existing_traj13k[(sid, layout_id)] = rec
            new_traj_written = True
            print(f"[F3-Traj] {sid} {layout_id} L={len(vis_pos)} gen={len(gen_ids)} grid={grid_thw} ({time.perf_counter()-t0:.1f}s)", flush=True)
            del prompt_obj, ar_out
            gc.collect()
            torch.cuda.empty_cache()

    if new_traj_written or not traj13k_path.is_file():
        tmp = traj13k_path.with_suffix(".gz.tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for key in sorted(existing_traj13k):
                f.write(json.dumps(existing_traj13k[key], separators=(",", ":")) + "\n")
        tmp.replace(traj13k_path)

    # Load Smatched for replay branches
    smatched, _ = _load_draft(
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched"]),
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched-cfg"]),
        device=device, dtype=dtype,
    )
    smatched.config._attn_implementation = "sdpa"
    layer_ids = _target_layer_indices_for_draft(smatched)
    smatched_lids = list(smatched.target_layer_ids)

    arms_3k = tuple((f"K{k}", "k", float(k)) for k in FIXED_KS_E1)
    for sid in sample_ids:
        ent = entries[sid]
        prompt_rec = _build_prompt_record(by_id[sid])

        # F3-A1-3K (100 ca = 4 Fixed-K x 25)
        f3k = part_dir / f"{sid}.a1_3k.parquet"
        if not f3k.is_file():
            p3, _, _, _ = _prepare_prompt(
                processor=processor, target=target, sample=prompt_rec,
                video_root=video_root, device=device, target_visual_tokens=3000,
                allow_out_of_tolerance=False, video_reader="decord",
            )
            rows_3k = _replay_smatched_arms(
                smatched=smatched, target=target, target_embed=target_embed,
                layer_ids=layer_ids, smatched_lids=smatched_lids, prompt_obj=p3,
                target_ids=trajs_3k[(sid, 3000)]["target_greedy_ids"], vis_ids=vis_ids,
                arm_specs=arms_3k, sample_id=sid, budget=3000, layout_id="3k_canonical",
                anchor_stride=anchor_stride, device=device, dtype=dtype,
            )
            pd.DataFrame(rows_3k).to_parquet(f3k, index=False)
            print(f"[F3-A1-3K] DONE {sid} rows={len(rows_3k)}", flush=True)
            del p3
            gc.collect()
            torch.cuda.empty_cache()

        # F3-A1-13K layout C (250 ca = 10 arms x 25)
        f13c = part_dir / f"{sid}.a1_13k_c.parquet"
        if not f13c.is_file():
            sc = ent["settings_13k_C"]
            pc = prepare_video_prompt(
                processor, target, prompt_rec, video_root=video_root, device=device,
                num_frames=int(sc["frames"]), video_min_pixels=int(sc["min_pixels"]),
                video_max_pixels=int(sc["max_pixels"]), video_reader="decord",
            )
            rows_c = _replay_smatched_arms(
                smatched=smatched, target=target, target_embed=target_embed,
                layer_ids=layer_ids, smatched_lids=smatched_lids, prompt_obj=pc,
                target_ids=existing_traj13k[(sid, "13k_48f_lo")]["target_greedy_ids"], vis_ids=vis_ids,
                arm_specs=ARMS_13K_C, sample_id=sid, budget=13000, layout_id="13k_48f_lo",
                anchor_stride=anchor_stride, device=device, dtype=dtype,
            )
            pd.DataFrame(rows_c).to_parquet(f13c, index=False)
            print(f"[F3-A1-13K] DONE {sid} rows={len(rows_c)}", flush=True)
            del pc
            gc.collect()
            torch.cuda.empty_cache()

        # F3-A1b layout A (100 ca = 4 arms x 25)
        f13a = part_dir / f"{sid}.a1b_a.parquet"
        if not f13a.is_file():
            sa = ent["settings_13k_A"]
            pa = prepare_video_prompt(
                processor, target, prompt_rec, video_root=video_root, device=device,
                num_frames=int(sa["frames"]), video_min_pixels=int(sa["min_pixels"]),
                video_max_pixels=int(sa["max_pixels"]), video_reader="decord",
            )
            rows_a = _replay_smatched_arms(
                smatched=smatched, target=target, target_embed=target_embed,
                layer_ids=layer_ids, smatched_lids=smatched_lids, prompt_obj=pa,
                target_ids=existing_traj13k[(sid, "13k_24f_hi")]["target_greedy_ids"], vis_ids=vis_ids,
                arm_specs=ARMS_13K_A, sample_id=sid, budget=13000, layout_id="13k_24f_hi",
                anchor_stride=anchor_stride, device=device, dtype=dtype,
            )
            pd.DataFrame(rows_a).to_parquet(f13a, index=False)
            print(f"[F3-A1b] DONE {sid} rows={len(rows_a)}", flush=True)
            del pa
            gc.collect()
            torch.cuda.empty_cache()

    summary = {
        "f3_a1_3k.parquet": _merge_parquets(part_dir, "*.a1_3k.parquet", output_dir / "f3_a1_3k.parquet"),
        "f3_a1_13k.parquet": _merge_parquets(part_dir, "*.a1_13k_c.parquet", output_dir / "f3_a1_13k.parquet"),
        "f3_a1b.parquet": _merge_parquets(part_dir, "*.a1b_a.parquet", output_dir / "f3_a1b.parquet"),
        "f3_traj13k_count": len(existing_traj13k),
    }
    (output_dir / "f3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[F3-COMPLETE] {json.dumps(summary)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r5"))
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--anchor-stride", type=int, default=4)
    args = parser.parse_args(argv)
    run_f3_a4000(args.output_dir.resolve(), args.device, args.anchor_stride)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
