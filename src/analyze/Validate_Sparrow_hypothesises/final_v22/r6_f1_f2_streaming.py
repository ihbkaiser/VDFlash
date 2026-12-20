"""Stage 2 (FINAL v2.2 R6) F1+F2 Streaming (cuda:0) + Stream 1 Official MCQ (cuda:0 excl).

Strict dual-protocol separation:
  - Stage ``f1f2``: Stream 2 (custom explanation QA, NON-OFFICIAL) at 25K for E1, E2, E3:
      * R6-F1: A5 Bal Cut 25K (G/A/N/S) + T1 target sensitivity d_t (no L18 attention).
      * R6-F2: Smatched (10-arm E1 + Mask/V0_Full/V0_Ret10/SwapKV/SwapV + 3-alpha Bias + TF512/VH512)
               + Bal (Full/r10%/K256/Mask/V0_Full/V0_Ret10/SwapKV/SwapV, reusing Cut G from F1).
      * Skips E4 (B1), E7 (top-24 dump), and L18 attention capture.
      * Variable-prompt_len donor fix: asserts identical vis_idx and visual M-RoPE across recipient
        and donor, while slicing donor packed_h strictly to donor's own prompt_len.
  - Stage ``stream1_mcq``: Stream 1 (official 1-letter Video-MME MCQ QA) on RTX 3090 exclusive
      with ``vdflash_fa`` (sdpa_fallback=0), AR / Full / Ret1% / K256 (max_new_tokens=16, G63).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
GLANCE_ROOT = WORKSPACE_ROOT / "externals" / "GLANCE"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, GLANCE_ROOT, SPARROW_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.build_cohort import CHECKPOINTS
from src.analyze.Validate_Sparrow_hypothesises.final_v22.dflash_mech_ops import (
    _target_layer_indices_for_draft,
    advance_dflash_cache,
    build_a5_media_variant,
    capture_target_layers_no_full_stack,
    compute_t1_target_token_logp,
    pack_captured_context_feature,
)
from src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_f3_a4000 import (
    append_r6_traj,
    load_r6_trajs,
)
from src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_videomme_data import (
    LAYOUT_SPECS,
    parse_mcq_letter,
)
from src.analyze.Validate_Sparrow_hypothesises.final_v22.run_f1_f2_streaming import (
    _eval_logits_detailed,
    _merge_parquets,
    _project_ret_visual_kv,
    _save_rows_parquet,
)
from src.analyze.Validate_Sparrow_hypothesises.final_v22.run_f4_systems import (
    _check_gpu1_idle,
    _run_one_arm,
)
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import _crop_cache
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    build_iso_kv_context_indices,
    check_free_disk_gib,
    partition_prompt_context_indices,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.adaptive_visual_retention import (
    build_visual_nested_order,
    select_visual_context_indices,
    visual_selection_metadata,
)
from src.infer.qwen25vl_dflash_compare import (
    _eos_token_ids,
    _load_draft,
    _load_target,
    _sha256_tokens,
    _target_greedy,
    prepare_video_prompt,
)
from src.train_VLM.fa_backend import apply_attn_implementation

FIXED_KS_E1 = (64, 256, 512, 2048)
PCT_RS_E1 = (0.01, 0.05, 0.25)  # r10% and Full collected in instr; Cut collected in instr/F1
BIAS_ALPHAS_R6 = (0.5, 1.0, 1.5)
BIAS_K0 = 400.0


def assert_donor_visual_alignment(rec_data: dict[str, Any], donor_data: dict[str, Any]) -> None:
    """Assert recipient and donor share identical visual token indices and spatial H/W M-RoPE.

    Note: Qwen2.5-VL scales temporal M-RoPE (axis 0) by each video's fps/duration, so videos
    with identical ``video_grid_thw`` still differ in ``pos[0]`` on Video-MME. Donor K is
    therefore rotated into the recipient's temporal M-RoPE frame inside ``_project_ret_visual_kv``.
    """
    if not torch.equal(rec_data["vis_idx"], donor_data["vis_idx"]):
        raise RuntimeError(
            f"Donor vis_idx mismatch: rec={rec_data['sample_id']} (n={rec_data['vis_idx'].numel()}) "
            f"vs donor={donor_data['sample_id']} (n={donor_data['vis_idx'].numel()})"
        )
    vidx = rec_data["vis_idx"]
    rec_hw = rec_data["all_positions"][1:, :, vidx]
    don_hw = donor_data["all_positions"][1:, :, vidx]
    if not torch.equal(rec_hw, don_hw):
        raise RuntimeError(
            f"Donor spatial H/W M-RoPE mismatch: rec={rec_data['sample_id']} vs donor={donor_data['sample_id']}"
        )


@torch.inference_mode()
def _extract_r6_video_g(
    *,
    item: dict[str, Any],
    batch_idx: int,
    processor: Any,
    target: Any,
    stop_ids: list[int],
    layer_ids: list[int],
    smatched_layer_ids: list[int],
    trajs: dict[str, dict[str, Any]],
    traj_path: Path,
    vis_ids: list[int],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Load 25K Stream 2 prompt, ensure locked greedy trajectory, and run 1 Target G pass."""
    sid = str(item["sample_id"])
    mp4_path = WORKSPACE_ROOT / item["mp4_path"]
    spec = LAYOUT_SPECS["25K"]
    nf = min(spec["frames"], int(item["num_frames"]))
    rec = {"id": sid, "video_path": str(mp4_path), "question": item["stream2_prompt"]}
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
    input_ids_cpu = p_obj.inputs["input_ids"].detach().cpu().to(torch.long)
    prompt_len = int(input_ids_cpu.shape[1])

    if sid not in trajs:
        gen_out, _ = _target_greedy(
            target,
            p_obj,
            max_new_tokens=256,
            stop_token_ids=stop_ids,
            device=device,
        )
        g_ids = [int(x) for x in gen_out[0, prompt_len:].tolist()]
        vm_tmp = torch.zeros_like(input_ids_cpu, dtype=torch.bool)
        for vid in vis_ids:
            vm_tmp |= input_ids_cpu == vid
        t_rec = {
            "record_type": "r6_traj",
            "sample_id": sid,
            "batch_idx": int(batch_idx),
            "protocol": "stream2_explain_nonofficial",
            "budget": 25000,
            "layout_id": "25K",
            "prompt_length": prompt_len,
            "visual_count": int(vm_tmp.sum().item()),
            "video_grid_thw": p_obj.video_grid_thw,
            "target_greedy_ids": g_ids,
            "target_greedy_ids_sha256": _sha256_tokens(g_ids),
        }
        append_r6_traj(traj_path, t_rec)
        trajs[sid] = t_rec
        torch.cuda.empty_cache()

    target_ids = [int(x) for x in trajs[sid]["target_greedy_ids"]]
    gen_len = len(target_ids)
    pos_ids_cpu = p_obj.position_ids.detach().cpu()
    starts = pos_ids_cpu[:, :, -1:] + 1
    all_pos_cpu = torch.cat(
        (pos_ids_cpu, starts + torch.arange(gen_len + 32, dtype=torch.long).view(1, 1, -1)),
        dim=-1,
    )
    vis_mask_cpu = torch.zeros_like(input_ids_cpu, dtype=torch.bool)
    for vid in vis_ids:
        vis_mask_cpu |= input_ids_cpu == vid
    vis_idx_cpu, prompt_txt_idx_cpu = partition_prompt_context_indices(vis_mask_cpu)
    pv_cpu = p_obj.target_kwargs["pixel_values_videos"].detach().cpu()
    grid_thw_cpu = p_obj.target_kwargs["video_grid_thw"].detach().cpu()

    full_ids = torch.cat(
        (input_ids_cpu, torch.tensor([target_ids], dtype=torch.long)), dim=1
    ).to(device)
    media = {
        k: v.to(device) if torch.is_tensor(v) else v
        for k, v in p_obj.target_kwargs.items()
        if k != "attention_mask"
    }
    # Single Target G forward capturing 5 draft layers + T1 token logp (no L18 attention).
    with capture_target_layers_no_full_stack(target, layer_ids) as hbuf:
        out_g = target(
            input_ids=full_ids,
            position_ids=all_pos_cpu[..., : prompt_len + gen_len].to(device),
            use_cache=False,
            logits_to_keep=gen_len + 1,
            **media,
        )
    packed_h = pack_captured_context_feature(hbuf["layers"], smatched_layer_ids, device="cpu", dtype=dtype)
    t1_logp_g = compute_t1_target_token_logp(out_g.logits[0], target_ids, prompt_len, gen_len)
    nested_order = build_visual_nested_order(
        context_length=prompt_len,
        visual_positions=vis_idx_cpu,
        position_ids=all_pos_cpu[..., :prompt_len],
    )
    del out_g, full_ids, media, p_obj
    torch.cuda.empty_cache()
    return {
        "sample_id": sid,
        "batch_idx": int(batch_idx),
        "input_ids": input_ids_cpu,
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "target_ids": target_ids,
        "all_positions": all_pos_cpu,
        "vis_idx": vis_idx_cpu,
        "prompt_txt_idx": prompt_txt_idx_cpu,
        "nested_order": nested_order,
        "pv_cpu": pv_cpu,
        "grid_thw_cpu": grid_thw_cpu,
        "packed_h": packed_h,
        "t1_logp_g": t1_logp_g,
    }


@torch.inference_mode()
def _run_r6_f1_on_recipient(
    *,
    rec_data: dict[str, Any],
    donor_data: dict[str, Any],
    target: Any,
    target_embed: Any,
    bal: Any,
    smatched_layer_ids: list[int],
    anchor_offsets: list[int],
    device: torch.device,
    draft_dtype: torch.dtype,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run A5 Bal Cut 25K (G/A/N/S) + T1 d_t using identical teacher-forced path."""
    sid = rec_data["sample_id"]
    batch_idx = rec_data["batch_idx"]
    prompt_len = rec_data["prompt_len"]
    gen_len = rec_data["gen_len"]
    target_ids = rec_data["target_ids"]
    all_positions = rec_data["all_positions"].to(device)
    prompt_txt_idx = rec_data["prompt_txt_idx"].to(device)
    input_ids = rec_data["input_ids"].to(device)
    full_ids = torch.cat((input_ids, torch.tensor([target_ids], dtype=torch.long, device=device)), dim=1)
    base_media = {
        "pixel_values_videos": rec_data["pv_cpu"].to(device),
        "video_grid_thw": rec_data["grid_thw_cpu"].to(device),
    }
    donor_pv_gpu = donor_data["pv_cpu"].to(device)
    block_size = int(bal.block_size)
    mask_token_id = int(bal.mask_token_id)
    bal_attns = [layer.self_attn for layer in bal.layers]

    f1_rows: list[dict[str, Any]] = []
    bal_cut_g_rows: list[dict[str, Any]] = []
    t1_logp_s: list[float] | None = None

    for var in ("G", "A", "N", "S"):
        if var == "G":
            packed_h = rec_data["packed_h"]
            t1_lp_var = rec_data["t1_logp_g"]
        else:
            media_v = build_a5_media_variant(
                base_media, variant=var, donor_pixel_values_videos=(donor_pv_gpu if var == "S" else None)
            )
            with capture_target_layers_no_full_stack(target, smatched_layer_ids) as hbuf:
                out_v = target(
                    input_ids=full_ids,
                    position_ids=all_positions[..., : prompt_len + gen_len],
                    use_cache=False,
                    logits_to_keep=gen_len + 1,
                    **media_v,
                )
            packed_h = pack_captured_context_feature(hbuf["layers"], smatched_layer_ids, device="cpu", dtype=draft_dtype)
            t1_lp_var = compute_t1_target_token_logp(out_v.logits[0], target_ids, prompt_len, gen_len)
            if var == "S":
                t1_logp_s = t1_lp_var
            del out_v, media_v

        d_cache = DynamicCache()
        advance_dflash_cache(
            bal, d_cache, packed_h, all_positions, target_embed, 0, prompt_len,
            device=device, draft_dtype=draft_dtype,
        )
        cached_end = prompt_len
        for anchor_offset in anchor_offsets:
            start = prompt_len + anchor_offset
            rem = min(block_size - 1, gen_len - 1 - anchor_offset)
            if rem <= 0:
                continue
            advance_dflash_cache(
                bal, d_cache, packed_h, all_positions, target_embed, cached_end, start,
                device=device, draft_dtype=draft_dtype,
            )
            cached_end = start
            gen_txt_idx = torch.arange(prompt_len, start, dtype=torch.long, device=device)
            keep_cut = torch.cat((prompt_txt_idx, gen_txt_idx), dim=0)
            block_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device=device)
            block_ids[0, 0] = target_ids[anchor_offset]
            noise_emb = target_embed(block_ids).to(dtype=draft_dtype)
            block_pos = all_positions[..., start : start + block_size]
            empty_ctx = packed_h[:, :0, :].to(device=device, dtype=draft_dtype)
            for a in bal_attns:
                a.context_keep_indices = keep_cut
            try:
                dh = bal(
                    target_hidden=empty_ctx, noise_embedding=noise_emb,
                    position_ids=block_pos, past_key_values=d_cache,
                    use_cache=True, is_causal=False,
                )
            finally:
                for a in bal_attns:
                    a.context_keep_indices = None
                _crop_cache(d_cache, start)
            logits = bal._compute_draft_logits(target, dh, block_ids)[0, :rem]
            expected_slice = target_ids[anchor_offset + 1 : anchor_offset + 1 + rem]
            ev = _eval_logits_detailed(logits, expected_slice)
            t1_g_slots = rec_data["t1_logp_g"][anchor_offset + 1 : anchor_offset + 1 + rem]
            t1_s_slots = (
                t1_logp_s[anchor_offset + 1 : anchor_offset + 1 + rem]
                if (t1_logp_s is not None and var == "S")
                else None
            )
            f1_rows.append(
                {
                    "batch_idx": int(batch_idx),
                    "sample_id": sid,
                    "donor_id": donor_data["sample_id"],
                    "variant": var,
                    "anchor": int(anchor_offset),
                    "rem": int(rem),
                    "t1_logp_g_slots": t1_g_slots,
                    "t1_logp_var_slots": t1_lp_var[anchor_offset + 1 : anchor_offset + 1 + rem],
                    "d_t_slots": (
                        [g - s for g, s in zip(t1_g_slots, t1_s_slots)]
                        if t1_s_slots is not None
                        else None
                    ),
                    **ev,
                }
            )
            if var == "G":
                bal_cut_g_rows.append(
                    {
                        "batch_idx": int(batch_idx),
                        "model": "DFlash-Bal",
                        "sample_id": sid,
                        "budget": 25000,
                        "anchor": int(anchor_offset),
                        "rem": int(rem),
                        "arm": "Cut",
                        "kept_vis": 0,
                        "kept_txt": int(keep_cut.numel()),
                        **ev,
                    }
                )
        del d_cache
        if var != "G":
            del packed_h
    del donor_pv_gpu, base_media
    torch.cuda.empty_cache()

    if t1_logp_s is not None:
        for row in f1_rows:
            if row["variant"] == "G":
                a = row["anchor"]
                rem = row["rem"]
                row["d_t_slots"] = [
                    rec_data["t1_logp_g"][a + s] - t1_logp_s[a + s] for s in range(1, rem + 1)
                ]
    return f1_rows, bal_cut_g_rows


@torch.inference_mode()
def _run_r6_dflash_branch_set(
    *,
    model_name: str,
    draft: Any,
    target: Any,
    target_embed: Any,
    rec_data: dict[str, Any],
    donor_data: dict[str, Any],
    anchor_offsets: list[int],
    device: torch.device,
    draft_dtype: torch.dtype,
    is_smatched: bool,
    bal_cut_g_cache: list[dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Run R6-F2 (E1+E2+E3 only; no E4 B1, no E7 top-24) on one shared Draft KV bank."""
    assert_donor_visual_alignment(rec_data, donor_data)

    sid = rec_data["sample_id"]
    batch_idx = rec_data["batch_idx"]
    prompt_len = rec_data["prompt_len"]
    gen_len = rec_data["gen_len"]
    target_ids = rec_data["target_ids"]
    all_positions = rec_data["all_positions"].to(device)
    vis_idx_cpu = rec_data["vis_idx"]
    vis_idx = vis_idx_cpu.to(device)
    prompt_txt_idx = rec_data["prompt_txt_idx"].to(device)
    nested = rec_data["nested_order"]
    packed_h = rec_data["packed_h"]
    vis_count = int(vis_idx.numel())
    block_size = int(draft.block_size)
    mask_token_id = int(draft.mask_token_id)
    attns = [layer.self_attn for layer in draft.layers]
    vis_set = set(int(x) for x in vis_idx_cpu.tolist())

    ret10_prompt = select_visual_context_indices(
        context_length=prompt_len,
        visual_positions=vis_idx_cpu,
        position_ids=rec_data["all_positions"][..., :prompt_len],
        retention=0.10,
        precomputed_order=nested,
    )
    ret10_vis_cpu = torch.tensor([x for x in ret10_prompt.tolist() if x in vis_set], dtype=torch.long)
    ret10_vis = ret10_vis_cpu.to(device)
    ret10_meta = visual_selection_metadata(ret10_vis_cpu, rec_data["all_positions"][..., :prompt_len], prompt_len)

    fixed_k_vis: dict[int, torch.Tensor] = {}
    pct_vis: dict[float, torch.Tensor] = {}
    if is_smatched:
        for k in FIXED_KS_E1:
            kp = select_visual_context_indices(
                context_length=prompt_len,
                visual_positions=vis_idx_cpu,
                position_ids=rec_data["all_positions"][..., :prompt_len],
                keep_visual_count=k,
                precomputed_order=nested,
            )
            fixed_k_vis[k] = torch.tensor([x for x in kp.tolist() if x in vis_set], dtype=torch.long, device=device)
        for r in PCT_RS_E1:
            rp = select_visual_context_indices(
                context_length=prompt_len,
                visual_positions=vis_idx_cpu,
                position_ids=rec_data["all_positions"][..., :prompt_len],
                retention=r,
                precomputed_order=nested,
            )
            pct_vis[r] = torch.tensor([x for x in rp.tolist() if x in vis_set], dtype=torch.long, device=device)
    else:
        kp = select_visual_context_indices(
            context_length=prompt_len,
            visual_positions=vis_idx_cpu,
            position_ids=rec_data["all_positions"][..., :prompt_len],
            keep_visual_count=256,
            precomputed_order=nested,
        )
        fixed_k_vis[256] = torch.tensor([x for x in kp.tolist() if x in vis_set], dtype=torch.long, device=device)

    # CRITICAL VARIABLE-PROMPT_LEN + TEMPORAL-ROPE FIX:
    # Slice donor packed_h strictly to donor's own prompt_len, and apply recipient's
    # M-RoPE positions so donor K sits in recipient's temporal frame (V has no RoPE).
    donor_plen = int(donor_data["prompt_len"])
    donor_ret10_kv = _project_ret_visual_kv(
        draft,
        donor_data["packed_h"][:, :donor_plen, :],
        ret10_vis_cpu,
        rec_data["all_positions"],
        device=device,
        dtype=draft_dtype,
    )
    donor_ret10_kv_gpu = {
        li: (k.to(device=device), v.to(device=device)) for li, (k, v) in donor_ret10_kv.items()
    }

    d_cache = DynamicCache()
    advance_dflash_cache(
        draft, d_cache, packed_h, all_positions, target_embed, 0, prompt_len,
        device=device, draft_dtype=draft_dtype,
    )
    cached_end = prompt_len

    rows_a1: list[dict[str, Any]] = []
    rows_a2d: list[dict[str, Any]] = []
    rows_swapv: list[dict[str, Any]] = []
    rows_bias: list[dict[str, Any]] = []
    rows_instr: list[dict[str, Any]] = []
    rows_a4: list[dict[str, Any]] = []

    def _clear_attn_hooks() -> None:
        for a in attns:
            a.context_keep_indices = None
            a.kv_override_fn = None
            a.visual_logit_bias = None
            a.dilution_stats_sink = None
            a.dilution_vis_mask = None

    def _run_arm(
        *,
        keep_idx: torch.Tensor,
        noise_emb: torch.Tensor,
        block_pos: torch.Tensor,
        block_ids: torch.Tensor,
        empty_ctx: torch.Tensor,
        start: int,
        kv_override_fn=None,
        visual_logit_bias=None,
        collect_dilution: bool = False,
        dilution_vis_mask: torch.Tensor | None = None,
        expected_slice: list[int],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        dil_sink: list[dict[str, Any]] = []
        for a in attns:
            a.context_keep_indices = keep_idx
            a.kv_override_fn = kv_override_fn
            a.visual_logit_bias = visual_logit_bias
            if collect_dilution and dilution_vis_mask is not None:
                a.dilution_stats_sink = dil_sink
                a.dilution_vis_mask = dilution_vis_mask
        try:
            dh = draft(
                target_hidden=empty_ctx,
                noise_embedding=noise_emb,
                position_ids=block_pos,
                past_key_values=d_cache,
                use_cache=True,
                is_causal=False,
            )
        finally:
            _clear_attn_hooks()
            _crop_cache(d_cache, start)
        logits = draft._compute_draft_logits(target, dh, block_ids)[0, : len(expected_slice)]
        ev = _eval_logits_detailed(logits, expected_slice, return_top24=False)
        return ev, dil_sink

    def _summarize_dil(dil_sink: list[dict[str, Any]]) -> dict[str, float]:
        if not dil_sink:
            return {}
        return {
            "d_h_mean": float(np.nanmean([d["d_h_mean"] for d in dil_sink])),
            "d_h_l0": float(dil_sink[0]["d_h_mean"]),
            "p_v_mean": float(np.mean([d["p_v_mean"] for d in dil_sink])),
            "p_v_l0": float(dil_sink[0]["p_v_mean"]),
            "o_v0_id_err_max": float(max(d["max_abs_err"] for d in dil_sink)),
        }

    def _vis_pos_in_keep(keep_idx_t: torch.Tensor, vis_set_t: torch.Tensor) -> torch.Tensor:
        return torch.nonzero(torch.isin(keep_idx_t, vis_set_t), as_tuple=False).flatten()

    bal_cut_by_anchor = (
        {int(r["anchor"]): r for r in bal_cut_g_cache} if bal_cut_g_cache is not None else {}
    )
    n_ret10 = int(ret10_vis.numel())
    pct_labels = {0.01: "r1%", 0.05: "r5%", 0.25: "r25%"}

    for anchor_offset in anchor_offsets:
        start = prompt_len + anchor_offset
        rem = min(block_size - 1, gen_len - 1 - anchor_offset)
        if rem <= 0:
            continue
        advance_dflash_cache(
            draft, d_cache, packed_h, all_positions, target_embed, cached_end, start,
            device=device, draft_dtype=draft_dtype,
        )
        cached_end = start
        gen_txt_idx = torch.arange(prompt_len, start, dtype=torch.long, device=device)
        all_txt_idx = torch.cat((prompt_txt_idx, gen_txt_idx), dim=0)
        block_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device=device)
        block_ids[0, 0] = target_ids[anchor_offset]
        noise_emb = target_embed(block_ids).to(dtype=draft_dtype)
        block_pos = all_positions[..., start : start + block_size]
        empty_ctx = packed_h[:, :0, :].to(device=device, dtype=draft_dtype)
        expected_slice = target_ids[anchor_offset + 1 : anchor_offset + 1 + rem]

        base_row = {
            "batch_idx": int(batch_idx),
            "model": model_name,
            "sample_id": sid,
            "budget": 25000,
            "layout_id": "25K",
            "L_actual": vis_count,
            "anchor": int(anchor_offset),
            "rem": int(rem),
        }

        keep_full = torch.arange(start, dtype=torch.long, device=device)
        keep_cut = all_txt_idx
        keep_ret10 = torch.cat((ret10_vis, all_txt_idx), dim=0).sort().values
        full_vis_pos_in_keep = vis_idx
        ret10_vis_pos_in_keep = _vis_pos_in_keep(keep_ret10, ret10_vis)
        full_dil_mask = torch.zeros(int(keep_full.numel()) + block_size, dtype=torch.bool, device=device)
        full_dil_mask[full_vis_pos_in_keep] = True
        ret10_dil_mask = torch.zeros(int(keep_ret10.numel()) + block_size, dtype=torch.bool, device=device)
        ret10_vis_pos_len = int(keep_ret10.numel()) + block_size
        del ret10_vis_pos_len
        ret10_dil_mask[ret10_vis_pos_in_keep] = True

        # 1. Full & Ret10 (with dilution stats) + Cut
        ev_full, dil_full = _run_arm(
            keep_idx=keep_full, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
            empty_ctx=empty_ctx, start=start, collect_dilution=True, dilution_vis_mask=full_dil_mask,
            expected_slice=expected_slice,
        )
        rows_instr.append({**base_row, "arm": "Full", "kept_vis": vis_count, "kept_txt": int(all_txt_idx.numel()), **ev_full, **_summarize_dil(dil_full)})

        ev_ret10, dil_ret10 = _run_arm(
            keep_idx=keep_ret10, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
            empty_ctx=empty_ctx, start=start, collect_dilution=True, dilution_vis_mask=ret10_dil_mask,
            expected_slice=expected_slice,
        )
        rows_instr.append({**base_row, "arm": "r10%", "kept_vis": n_ret10, "kept_txt": int(all_txt_idx.numel()), "index_hash": ret10_meta["index_hash"], **ev_ret10, **_summarize_dil(dil_ret10)})

        if is_smatched:
            ev_cut, _ = _run_arm(
                keep_idx=keep_cut, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                empty_ctx=empty_ctx, start=start, expected_slice=expected_slice,
            )
            rows_instr.append({**base_row, "arm": "Cut", "kept_vis": 0, "kept_txt": int(all_txt_idx.numel()), **ev_cut})
            cut_prefix = ev_cut["accepted_prefix"]
            cut_hit1 = ev_cut["hit_top1"]
            # Also record Full, r10%, Cut directly into A1 25K table for unified 10-arm E1 LOBO
            rows_a1.append({**base_row, "arm": "Full", "kept_vis": vis_count, "kept_txt": int(all_txt_idx.numel()), **ev_full})
            rows_a1.append({**base_row, "arm": "r10%", "kept_vis": n_ret10, "kept_txt": int(all_txt_idx.numel()), **ev_ret10})
            rows_a1.append({**base_row, "arm": "Cut", "kept_vis": 0, "kept_txt": int(all_txt_idx.numel()), **ev_cut})
        else:
            ev_cut_cached = bal_cut_by_anchor.get(int(anchor_offset))
            if ev_cut_cached is None:
                ev_cut_cached, _ = _run_arm(
                    keep_idx=keep_cut, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                    empty_ctx=empty_ctx, start=start, expected_slice=expected_slice,
                )
            cut_prefix = ev_cut_cached["accepted_prefix"]
            cut_hit1 = ev_cut_cached["hit_top1"]

        # 2. E1 Fixed-K + Percentage arms (Smatched gets full 10-arm grid; Bal gets K256)
        ks_here = FIXED_KS_E1 if is_smatched else (256,)
        for k in ks_here:
            kv_t = fixed_k_vis[k]
            keep_k = torch.cat((kv_t, all_txt_idx), dim=0).sort().values
            ev_k, _ = _run_arm(
                keep_idx=keep_k, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                empty_ctx=empty_ctx, start=start, expected_slice=expected_slice,
            )
            rows_a1.append({**base_row, "arm": f"K{k}", "kept_vis": int(kv_t.numel()), "kept_txt": int(all_txt_idx.numel()), **ev_k})

        if is_smatched:
            for r in PCT_RS_E1:
                rv_t = pct_vis[r]
                keep_r = torch.cat((rv_t, all_txt_idx), dim=0).sort().values
                ev_r, _ = _run_arm(
                    keep_idx=keep_r, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                    empty_ctx=empty_ctx, start=start, expected_slice=expected_slice,
                )
                rows_a1.append({**base_row, "arm": pct_labels[r], "kept_vis": int(rv_t.numel()), "kept_txt": int(all_txt_idx.numel()), **ev_r})

        # 3. E2: Mask (= Cut), V0_Full, V0_Ret10, SwapKV_Ret10, SwapV_Ret10
        rows_a2d.append({**base_row, "arm": "Mask", "kept_vis": 0, "kept_txt": int(all_txt_idx.numel()), "accepted_prefix": cut_prefix, "hit_top1": cut_hit1})

        def _v0_full_fn(_li, k_t, v_t, _ql):
            v_new = v_t.clone()
            v_new[:, :, full_vis_pos_in_keep, :] = 0
            return k_t, v_new

        def _v0_ret10_fn(_li, k_t, v_t, _ql):
            v_new = v_t.clone()
            v_new[:, :, ret10_vis_pos_in_keep, :] = 0
            return k_t, v_new

        def _swap_kv_fn(li, k_t, v_t, _ql):
            dk, dv = donor_ret10_kv_gpu[li]
            k_new = k_t.clone()
            v_new = v_t.clone()
            k_new[:, :, ret10_vis_pos_in_keep, :] = dk
            v_new[:, :, ret10_vis_pos_in_keep, :] = dv
            return k_new, v_new

        def _swap_v_fn(li, k_t, v_t, _ql):
            _dk, dv = donor_ret10_kv_gpu[li]
            v_new = v_t.clone()
            v_new[:, :, ret10_vis_pos_in_keep, :] = dv
            return k_t, v_new

        for arm_n, k_idx, fn in (
            ("V0_Full", keep_full, _v0_full_fn),
            ("V0_Ret10", keep_ret10, _v0_ret10_fn),
            ("SwapKV_Ret10", keep_ret10, _swap_kv_fn),
        ):
            ev_d, _ = _run_arm(
                keep_idx=k_idx, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                empty_ctx=empty_ctx, start=start, kv_override_fn=fn, expected_slice=expected_slice,
            )
            rows_a2d.append({**base_row, "arm": arm_n, "donor_id": donor_data["sample_id"], **ev_d})

        ev_sv, _ = _run_arm(
            keep_idx=keep_ret10, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
            empty_ctx=empty_ctx, start=start, kv_override_fn=_swap_v_fn, expected_slice=expected_slice,
        )
        rows_swapv.append({**base_row, "arm": "SwapV_Ret10", "donor_id": donor_data["sample_id"], **ev_sv})

        # 4. E2 Logit Debiasing dose-response (Smatched only, locked K0=400, alpha in {0.5, 1.0, 1.5})
        if is_smatched:
            log_ratio = math.log(max(1.0, vis_count / BIAS_K0))
            for alpha in BIAS_ALPHAS_R6:
                bval = -float(alpha) * log_ratio
                ev_b, dil_b = _run_arm(
                    keep_idx=keep_full, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                    empty_ctx=empty_ctx, start=start, visual_logit_bias=(full_vis_pos_in_keep, bval),
                    collect_dilution=True, dilution_vis_mask=full_dil_mask, expected_slice=expected_slice,
                )
                rows_bias.append({**base_row, "alpha": float(alpha), "k0": BIAS_K0, "bias_value": bval, **ev_b, **_summarize_dil(dil_b)})

        # 5. E3 A4 exact integer-K Iso512 (Smatched only)
        if is_smatched:
            for iso_pol in ("TextFirst", "VisualHeavy"):
                keep_iso, kv_v, kv_t = build_iso_kv_context_indices(
                    prompt_len=prompt_len, visual_idx=vis_idx, prompt_text_idx=prompt_txt_idx,
                    gen_text_idx=gen_txt_idx, position_ids=all_positions, budget=512, policy=iso_pol,
                )
                ev_iso, _ = _run_arm(
                    keep_idx=keep_iso, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                    empty_ctx=empty_ctx, start=start, expected_slice=expected_slice,
                )
                rows_a4.append({**base_row, "iso_policy": iso_pol, "kept_vis": kv_v, "kept_txt": kv_t, **ev_iso})

    del d_cache, donor_ret10_kv_gpu, donor_ret10_kv
    return {
        "a1": rows_a1,
        "a2d": rows_a2d,
        "swapv": rows_swapv,
        "bias": rows_bias,
        "instr": rows_instr,
        "a4": rows_a4,
    }


def run_r6_f1_f2(
    output_dir: Path,
    batch_idx: int,
    *,
    device_str: str = "cuda:0",
    anchor_stride: int = 4,
    limit: int | None = None,
) -> None:
    check_free_disk_gib(output_dir, 15.0)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16

    manifest = json.loads((output_dir / "batches" / f"batch_{batch_idx}_manifest.json").read_text(encoding="utf-8"))
    by_id = {str(x["sample_id"]): x for x in manifest["items"]}
    pair_cycles: list[dict[str, Any]] = manifest["pair_cycles"]
    if limit is not None:
        # Limit to the first cycle(s) covering at least `limit` videos (keeping donor pairs intact!)
        picked_cycles: list[dict[str, Any]] = []
        n_seen = 0
        for cyc in pair_cycles:
            picked_cycles.append(cyc)
            n_seen += len(cyc["members"])
            if n_seen >= limit:
                break
        pair_cycles = picked_cycles

    part_dir = output_dir / "f1_f2_parts"
    traj_dir = output_dir / "trajs"
    part_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)
    traj_path = traj_dir / f"traj_25k_batch{batch_idx}.jsonl.gz"
    trajs = load_r6_trajs(traj_path)

    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct", device=device, dtype=dtype, attention="sdpa", device_map=device_str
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
        device=device, dtype=dtype,
    )
    bal, _ = _load_draft(
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Bal"]),
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Bal-cfg"]),
        device=device, dtype=dtype,
    )
    smatched.config._attn_implementation = "sdpa"
    bal.config._attn_implementation = "sdpa"
    layer_ids = _target_layer_indices_for_draft(smatched)
    smatched_lids = list(smatched.target_layer_ids)

    def _done(sid: str) -> bool:
        return (part_dir / f"b{batch_idx}_{sid}.done").is_file()

    def _process(rec_data: dict[str, Any], donor_data: dict[str, Any]) -> None:
        sid = rec_data["sample_id"]
        if _done(sid):
            return
        t0 = time.perf_counter()
        check_free_disk_gib(output_dir, 15.0)
        torch.cuda.reset_peak_memory_stats(device)
        anchors = list(range(0, max(0, rec_data["gen_len"] - 1), anchor_stride))
        f1_rows, bal_cut_g = _run_r6_f1_on_recipient(
            rec_data=rec_data, donor_data=donor_data, target=target, target_embed=target_embed,
            bal=bal, smatched_layer_ids=smatched_lids, anchor_offsets=anchors,
            device=device, draft_dtype=dtype,
        )
        sm_res = _run_r6_dflash_branch_set(
            model_name="DFlash-Smatched", draft=smatched, target=target, target_embed=target_embed,
            rec_data=rec_data, donor_data=donor_data, anchor_offsets=anchors,
            device=device, draft_dtype=dtype, is_smatched=True,
        )
        bal_res = _run_r6_dflash_branch_set(
            model_name="DFlash-Bal", draft=bal, target=target, target_embed=target_embed,
            rec_data=rec_data, donor_data=donor_data, anchor_offsets=anchors,
            device=device, draft_dtype=dtype, is_smatched=False, bal_cut_g_cache=bal_cut_g,
        )
        prefix = part_dir / f"b{batch_idx}_{sid}"
        _save_rows_parquet(Path(f"{prefix}.f1.parquet"), f1_rows)
        _save_rows_parquet(Path(f"{prefix}.a1.parquet"), sm_res["a1"] + bal_res["a1"])
        _save_rows_parquet(Path(f"{prefix}.a2d.parquet"), sm_res["a2d"] + bal_res["a2d"])
        _save_rows_parquet(Path(f"{prefix}.swapv.parquet"), sm_res["swapv"] + bal_res["swapv"])
        _save_rows_parquet(Path(f"{prefix}.bias.parquet"), sm_res["bias"])
        _save_rows_parquet(Path(f"{prefix}.instr.parquet"), sm_res["instr"] + bal_res["instr"] + bal_cut_g)
        _save_rows_parquet(Path(f"{prefix}.a4.parquet"), sm_res["a4"])
        elapsed = time.perf_counter() - t0
        peak_g = torch.cuda.max_memory_reserved(device) / (1024**3)
        o_v0_errs = [r["o_v0_id_err_max"] for r in (sm_res["instr"] + bal_res["instr"]) if "o_v0_id_err_max" in r]
        err_max = max(o_v0_errs) if o_v0_errs else 0.0
        Path(f"{prefix}.done").write_text(
            json.dumps({"sample_id": sid, "batch_idx": batch_idx, "donor_id": donor_data["sample_id"], "o_v0_err_max": err_max, "elapsed_s": round(elapsed, 2), "peak_gib": round(peak_g, 2)}),
            encoding="utf-8",
        )
        print(f"[R6-F1+F2] B{batch_idx} DONE {sid} (donor={donor_data['sample_id']}) o_v0_err={err_max:.2e} elapsed={elapsed:.1f}s peak={peak_g:.2f}G", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    for cyc in pair_cycles:
        members: list[str] = cyc["members"]
        if all(_done(m) for m in members):
            continue
        if len(members) == 2:
            a, b = members
            da = _extract_r6_video_g(
                item=by_id[a], batch_idx=batch_idx, processor=processor, target=target,
                stop_ids=stop_ids, layer_ids=layer_ids, smatched_layer_ids=smatched_lids,
                trajs=trajs, traj_path=traj_path, vis_ids=vis_ids, device=device, dtype=dtype,
            )
            db = _extract_r6_video_g(
                item=by_id[b], batch_idx=batch_idx, processor=processor, target=target,
                stop_ids=stop_ids, layer_ids=layer_ids, smatched_layer_ids=smatched_lids,
                trajs=trajs, traj_path=traj_path, vis_ids=vis_ids, device=device, dtype=dtype,
            )
            _process(da, db)
            _process(db, da)
            del da, db
        elif len(members) == 3:
            c0, c1, c2 = members
            d0 = _extract_r6_video_g(
                item=by_id[c0], batch_idx=batch_idx, processor=processor, target=target,
                stop_ids=stop_ids, layer_ids=layer_ids, smatched_layer_ids=smatched_lids,
                trajs=trajs, traj_path=traj_path, vis_ids=vis_ids, device=device, dtype=dtype,
            )
            d1 = _extract_r6_video_g(
                item=by_id[c1], batch_idx=batch_idx, processor=processor, target=target,
                stop_ids=stop_ids, layer_ids=layer_ids, smatched_layer_ids=smatched_lids,
                trajs=trajs, traj_path=traj_path, vis_ids=vis_ids, device=device, dtype=dtype,
            )
            _process(d0, d1)
            del d0
            gc.collect()
            d2 = _extract_r6_video_g(
                item=by_id[c2], batch_idx=batch_idx, processor=processor, target=target,
                stop_ids=stop_ids, layer_ids=layer_ids, smatched_layer_ids=smatched_lids,
                trajs=trajs, traj_path=traj_path, vis_ids=vis_ids, device=device, dtype=dtype,
            )
            _process(d1, d2)
            del d1
            gc.collect()
            if not _done(c2):
                d0 = _extract_r6_video_g(
                    item=by_id[c0], batch_idx=batch_idx, processor=processor, target=target,
                    stop_ids=stop_ids, layer_ids=layer_ids, smatched_layer_ids=smatched_lids,
                    trajs=trajs, traj_path=traj_path, vis_ids=vis_ids, device=device, dtype=dtype,
                )
                _process(d2, d0)
                del d0
            del d2
        gc.collect()
        torch.cuda.empty_cache()

    if limit is None:
        merges = (
            ("*.f1.parquet", "f1_target.parquet"),
            ("*.a1.parquet", "f2_a1_25k.parquet"),
            ("*.a2d.parquet", "f2_a2d.parquet"),
            ("*.swapv.parquet", "f2_swapv.parquet"),
            ("*.bias.parquet", "f2_bias.parquet"),
            ("*.instr.parquet", "f2_instr.parquet"),
            ("*.a4.parquet", "f2_a4.parquet"),
        )
        summary = {out_n: _merge_parquets(part_dir, pat, output_dir / out_n) for pat, out_n in merges}
        (output_dir / f"f1_f2_batch{batch_idx}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[R6-F1+F2-BATCH{batch_idx}-COMPLETE] {json.dumps(summary)}", flush=True)


def run_stream1_mcq(
    output_dir: Path,
    batch_idx: int,
    *,
    device_str: str = "cuda:0",
    limit: int | None = None,
) -> None:
    """Run Stream 1 OFFICIAL 1-letter Video-MME MCQ QA (AR/Full/Ret1%/K256, G63, vdflash_fa)."""
    check_free_disk_gib(output_dir, 15.0)
    if not _check_gpu1_idle():
        print("[Stream1 WARN] Waiting for cuda:1 to be idle for exclusive timing...", flush=True)
        for _ in range(60):
            if _check_gpu1_idle():
                break
            time.sleep(3)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16

    manifest = json.loads((output_dir / "batches" / f"batch_{batch_idx}_manifest.json").read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = manifest["items"]
    if limit is not None:
        items = items[:limit]

    out_path = output_dir / "stream1_mcq.jsonl"
    done_keys: set[tuple[str, str]] = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((str(r["sample_id"]), str(r["arm"])))

    spec = LAYOUT_SPECS["25K"]
    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct", device=device, dtype=dtype, attention="sdpa", device_map=device_str
    )
    resolved_attn = apply_attn_implementation(target, "vdflash_fa")
    stop_ids = _eos_token_ids(processor, target)
    smatched, _ = _load_draft(
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched"]),
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched-cfg"]),
        device=device, dtype=dtype,
    )
    smatched.config._attn_implementation = "sdpa"

    # Warmup vdflash_fa kernel once
    from src.analyze.Validate_Sparrow_hypothesises.glance_tree_adapter import spec_generate_glance_tree

    w_item = items[0]
    w_mp4 = WORKSPACE_ROOT / w_item["mp4_path"]
    w_p = prepare_video_prompt(
        processor=processor,
        target=target,
        record={"id": w_item["sample_id"], "video_path": str(w_mp4), "question": w_item["stream1_prompt"]},
        video_root=w_mp4.parent,
        device=device,
        num_frames=min(LAYOUT_SPECS["3K"]["frames"], int(w_item["num_frames"])),
        video_min_pixels=LAYOUT_SPECS["3K"]["pixels"],
        video_max_pixels=LAYOUT_SPECS["3K"]["pixels"],
        video_reader="decord",
    )
    with torch.inference_mode():
        _ = spec_generate_glance_tree(
            smatched, target, w_p.inputs["input_ids"].to(device), tree_budget=63, branch_k=12,
            max_new_tokens=8, stop_token_ids=stop_ids, position_ids=w_p.position_ids.to(device),
            target_kwargs=w_p.target_kwargs, profile_timing=True,
        )
    torch.cuda.synchronize(device)
    del w_p

    arms = (
        ("Full", {}),
        ("Ret1%", {"visual_retention": 0.01}),
        ("K256", {"visual_keep_k": 256}),
    )
    max_new = 16
    tok = processor.tokenizer

    for item in items:
        sid = str(item["sample_id"])
        if all((sid, a) in done_keys for a in ("AR", "Full", "Ret1%", "K256")):
            continue
        mp4_path = WORKSPACE_ROOT / item["mp4_path"]
        p_obj = prepare_video_prompt(
            processor=processor,
            target=target,
            record={"id": sid, "video_path": str(mp4_path), "question": item["stream1_prompt"]},
            video_root=mp4_path.parent,
            device=device,
            num_frames=min(spec["frames"], int(item["num_frames"])),
            video_min_pixels=spec["pixels"],
            video_max_pixels=spec["pixels"],
            video_reader="decord",
        )
        pl = int(p_obj.inputs["input_ids"].shape[1])
        ar_out, ar_m = _target_greedy(target, p_obj, max_new_tokens=max_new, stop_token_ids=stop_ids, device=device)
        ar_new = [int(x) for x in ar_out[0, pl:].tolist()]
        ar_text = tok.decode(ar_new, skip_special_tokens=True).strip()
        ar_letter = parse_mcq_letter(ar_text)
        gold = str(item["answer"]).strip().upper()
        ar_dec_s = float(ar_m.get("decode_s") or ar_m.get("decode_time_s") or ar_m.get("end_to_end_s") or 0.0)
        ar_pre_s = float(ar_m.get("prefill_s") or ar_m.get("prefill_time_s") or 0.0)

        with out_path.open("a", encoding="utf-8") as f:
            if (sid, "AR") not in done_keys:
                f.write(
                    json.dumps(
                        {
                            "batch_idx": int(batch_idx),
                            "protocol": "stream1_official_mcq",
                            "sample_id": sid,
                            "duration": item["duration"],
                            "domain": item["domain"],
                            "task_type": item["task_type"],
                            "question_id": item["question_id"],
                            "gold_answer": gold,
                            "arm": "AR",
                            "raw_text": ar_text,
                            "pred_letter": ar_letter,
                            "is_correct": (ar_letter == gold),
                            "letter_agree_with_ar": True,
                            "exact_parity": True,
                            "n_tokens": len(ar_new),
                            "prefill_s": ar_pre_s,
                            "decode_s": ar_dec_s,
                            "ms_per_token": (ar_dec_s * 1000.0 / len(ar_new)) if ar_new else 0.0,
                            "resolved_attn": resolved_attn,
                        }
                    )
                    + "\n"
                )
                done_keys.add((sid, "AR"))

            for arm_name, kw in arms:
                if (sid, arm_name) in done_keys:
                    continue
                res = _run_one_arm(
                    draft=smatched,
                    target=target,
                    prompt_obj=p_obj,
                    ar_ref=ar_new,
                    stop_ids=stop_ids,
                    max_new=max_new,
                    mode="G63",
                    kwargs=kw,
                    device=device,
                )
                # Decode actual predicted text using draft's last output tokens if parity, else run short decode
                # Note: _run_one_arm doesn't return spec_new directly; re-derive text safely via quick decode hook
                spec_inp = p_obj.inputs["input_ids"].to(device)
                if res["exact_parity"]:
                    spec_text = ar_text
                else:
                    with torch.inference_mode():
                        so = spec_generate_glance_tree(
                            smatched, target, spec_inp, tree_budget=63, branch_k=12,
                            max_new_tokens=max_new, stop_token_ids=stop_ids, temperature=0.0,
                            position_ids=p_obj.position_ids.to(device), target_kwargs=p_obj.target_kwargs,
                            profile_timing=False, **kw,
                        )
                    spec_text = tok.decode([int(x) for x in so[0, pl:].tolist()], skip_special_tokens=True).strip()
                pred_letter = parse_mcq_letter(spec_text)
                fa_fb = int(res["fa_dispatch_stats"].get("sdpa_fallback", 0))
                if fa_fb > 0:
                    raise RuntimeError(f"sdpa_fallback={fa_fb} detected in Stream 1 {sid} {arm_name}")
                f.write(
                    json.dumps(
                        {
                            "batch_idx": int(batch_idx),
                            "protocol": "stream1_official_mcq",
                            "sample_id": sid,
                            "duration": item["duration"],
                            "domain": item["domain"],
                            "task_type": item["task_type"],
                            "question_id": item["question_id"],
                            "gold_answer": gold,
                            "arm": arm_name,
                            "raw_text": spec_text,
                            "pred_letter": pred_letter,
                            "is_correct": (pred_letter == gold),
                            "letter_agree_with_ar": (pred_letter == ar_letter),
                            "resolved_attn": resolved_attn,
                            **res,
                        }
                    )
                    + "\n"
                )
                done_keys.add((sid, arm_name))
        print(
            f"[Stream1] B{batch_idx} {sid} gold={gold} ar={ar_letter} ({len(ar_new)} tok)",
            flush=True,
        )
        del p_obj
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[Stream1-BATCH{batch_idx}-COMPLETE] wrote {out_path}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r6"))
    parser.add_argument("--batch-idx", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--stage", choices=("f1f2", "stream1_mcq"), required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--anchor-stride", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    out_dir = args.output_dir.resolve()
    if args.stage == "f1f2":
        run_r6_f1_f2(out_dir, args.batch_idx, device_str=args.device, anchor_stride=args.anchor_stride, limit=args.limit)
    else:
        run_stream1_mcq(out_dir, args.batch_idx, device_str=args.device, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
