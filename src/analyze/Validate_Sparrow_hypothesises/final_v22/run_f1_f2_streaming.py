"""Wave 1a (RTX 3090): Fused Pair-Cycle RAM streaming F1 (100 ca) + F2 (825 ca)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import random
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
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.build_cohort import CHECKPOINTS
from src.analyze.Validate_Sparrow_hypothesises.final_v22.dflash_mech_ops import (
    _target_layer_indices_for_draft,
    advance_dflash_cache,
    build_a5_media_variant,
    build_pooled_visual_kv_bank,
    capture_target_layers_no_full_stack,
    compute_t1_target_token_logp,
    pack_captured_context_feature,
)
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    _crop_cache,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay import (
    _build_prompt_record,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_experiments import _prepare_prompt
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_h21_h31 import _load_records
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    build_iso_kv_context_indices,
    check_free_disk_gib,
    load_locked_trajectories,
    partition_prompt_context_indices,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.adaptive_visual_retention import (
    build_visual_nested_order,
    select_visual_context_indices,
    visual_selection_metadata,
)
from src.infer.qwen25vl_dflash_compare import _load_draft, _load_target


FIXED_KS_E1 = (64, 256, 512, 2048)
BIAS_ALPHAS = (0.5, 0.75, 1.0, 1.25, 1.5)
BIAS_K0 = 400.0
TOP_K_SAVE = 24


def _eval_logits_detailed(
    logits: torch.Tensor,
    expected_slice: list[int],
    *,
    return_top24: bool = False,
) -> dict[str, Any]:
    """Compute prefix acceptance, per-slot matches, hit@1/5, and per-slot target logp."""
    rem = int(logits.shape[0])
    target_t = torch.as_tensor(expected_slice[:rem], dtype=torch.long, device=logits.device)
    lp = F.log_softmax(logits.float(), dim=-1)
    top5 = torch.topk(lp, k=5, dim=-1).indices
    top1 = top5[:, 0]
    matches_t = top1 == target_t
    matches = [int(x) for x in matches_t.tolist()]
    acc = 0
    for m in matches:
        if m:
            acc += 1
        else:
            break
    hit5 = (top5 == target_t[:, None]).any(dim=-1)
    slot_logp = [float(x) for x in lp.gather(1, target_t[:, None]).squeeze(1).tolist()]
    out: dict[str, Any] = {
        "accepted_prefix": int(acc),
        "proposal_matches": matches,
        "hit_top1": float(matches_t.float().mean().item()),
        "hit_top5": float(hit5.float().mean().item()),
        "target_logp_mean": float(sum(slot_logp) / max(1, len(slot_logp))),
        "slot_logp": slot_logp,
    }
    if return_top24:
        t24 = torch.topk(lp, k=TOP_K_SAVE, dim=-1)
        out["top24_ids"] = t24.indices.detach().cpu().to(torch.int32).numpy()
        out["top24_logp"] = t24.values.detach().cpu().to(torch.float16).numpy()
    return out


def _project_ret_visual_kv(
    draft: Any,
    packed_h_prompt: torch.Tensor,
    vis_positions_prompt: torch.Tensor,
    all_positions: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Project donor's selected visual KV rows after projection, k_norm, and M-RoPE."""
    from specforge.modeling.draft.dflash import apply_rotary_pos_emb

    vp_cpu = vis_positions_prompt.detach().cpu().to(dtype=torch.long)
    h_vis = packed_h_prompt.index_select(1, vp_cpu).to(device=device, dtype=dtype)
    proj = draft._project_target_hidden(h_vis)
    pos_vis = all_positions.to(device="cpu")[..., vp_cpu].to(device=device)
    cos, sin = draft.rotary_emb(proj, pos_vis)
    out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for layer_idx, layer in enumerate(draft.layers):
        attn = layer.self_attn
        k_p = attn.k_proj(proj).view(1, -1, attn.config.num_key_value_heads, attn.head_dim)
        v_p = attn.v_proj(proj).view(1, -1, attn.config.num_key_value_heads, attn.head_dim)
        k_p = attn.k_norm(k_p).transpose(1, 2)
        v_p = v_p.transpose(1, 2)
        _, k_rot = apply_rotary_pos_emb(k_p, k_p, cos, sin)
        out[layer_idx] = (k_rot.detach().cpu(), v_p.detach().cpu())
    return out


@torch.inference_mode()
def _extract_video_g(
    *,
    sid: str,
    by_id: dict[str, Any],
    processor: Any,
    target: Any,
    layer_ids: list[int],
    smatched_layer_ids: list[int],
    trajs: dict[tuple[str, int], dict[str, Any]],
    vis_ids: list[int],
    device: torch.device,
    dtype: torch.dtype,
    video_root: str,
) -> dict[str, Any]:
    """Load video prompt + run 1 Target G pass capturing 5 layers, L18 scores, and T1 logp."""
    prompt_obj, _, _, _ = _prepare_prompt(
        processor=processor, target=target, sample=_build_prompt_record(by_id[sid]),
        video_root=video_root, device=device, target_visual_tokens=25000,
        allow_out_of_tolerance=False, video_reader="decord",
    )
    traj = trajs[(sid, 25000)]
    target_ids = traj["target_greedy_ids"]
    input_ids_cpu = prompt_obj.inputs["input_ids"].detach().cpu().to(torch.long)
    prompt_len = int(input_ids_cpu.shape[1])
    gen_len = len(target_ids)
    pos_ids_cpu = prompt_obj.position_ids.detach().cpu()
    starts = pos_ids_cpu[:, :, -1:] + 1
    all_pos_cpu = torch.cat(
        (pos_ids_cpu, starts + torch.arange(gen_len + 32, dtype=torch.long).view(1, 1, -1)),
        dim=-1,
    )
    vis_mask_cpu = torch.zeros_like(input_ids_cpu, dtype=torch.bool)
    for vid in vis_ids:
        vis_mask_cpu |= input_ids_cpu == vid
    vis_idx_cpu, prompt_txt_idx_cpu = partition_prompt_context_indices(vis_mask_cpu)
    # Keep pixel_values_videos on CPU so <= 2 videos stay in CPU RAM cleanly.
    pv_cpu = prompt_obj.target_kwargs["pixel_values_videos"].detach().cpu()
    grid_thw_cpu = prompt_obj.target_kwargs["video_grid_thw"].detach().cpu()

    full_ids = torch.cat(
        (input_ids_cpu, torch.tensor([target_ids], dtype=torch.long)), dim=1
    ).to(device)
    media = {
        k: v.to(device) if torch.is_tensor(v) else v
        for k, v in prompt_obj.target_kwargs.items()
        if k != "attention_mask"
    }
    with capture_target_layers_no_full_stack(
        target,
        layer_ids,
        capture_l18_prompt_q_pos=prompt_len - 1,
        l18_layer_idx=17,
        l18_visual_positions=vis_idx_cpu,
    ) as hbuf:
        out = target(
            input_ids=full_ids,
            position_ids=all_pos_cpu[..., : prompt_len + gen_len].to(device),
            use_cache=False,
            logits_to_keep=gen_len + 1,
            **media,
        )
    packed_h = pack_captured_context_feature(hbuf["layers"], smatched_layer_ids, device="cpu", dtype=dtype)
    try:
        packed_h = packed_h.pin_memory()
    except Exception:
        pass
    l18_scores = hbuf["l18_vis_scores"]  # [L] CPU float32
    t1_logp_g = compute_t1_target_token_logp(out.logits[0], target_ids, prompt_len, gen_len)
    del out, full_ids, media, prompt_obj
    torch.cuda.empty_cache()

    nested = build_visual_nested_order(
        context_length=prompt_len,
        visual_positions=vis_idx_cpu,
        position_ids=all_pos_cpu[..., :prompt_len],
    )
    return {
        "sample_id": sid,
        "input_ids": input_ids_cpu,
        "all_positions": all_pos_cpu,
        "vis_mask": vis_mask_cpu,
        "vis_idx": vis_idx_cpu,
        "prompt_txt_idx": prompt_txt_idx_cpu,
        "nested_order": nested,
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "target_ids": target_ids,
        "packed_h": packed_h,
        "l18_scores": l18_scores,
        "t1_logp_g": t1_logp_g,
        "pv_cpu": pv_cpu,
        "grid_thw_cpu": grid_thw_cpu,
    }


@torch.inference_mode()
def _run_dflash_branch_set(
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
) -> dict[str, Any]:
    """Run all F2 arms on one DFlash model using a single dense full KV bank."""
    sid = rec_data["sample_id"]
    prompt_len = rec_data["prompt_len"]
    gen_len = rec_data["gen_len"]
    target_ids = rec_data["target_ids"]
    all_positions = rec_data["all_positions"].to(device)
    vis_idx = rec_data["vis_idx"].to(device)
    vis_idx_cpu = rec_data["vis_idx"]
    prompt_txt_idx = rec_data["prompt_txt_idx"].to(device)
    nested = rec_data["nested_order"]
    packed_h = rec_data["packed_h"]
    vis_count = int(vis_idx.numel())
    block_size = int(draft.block_size)
    mask_token_id = int(draft.mask_token_id)
    attns = [layer.self_attn for layer in draft.layers]

    # Build visual subsets once (canonical adaptive_visual_retention.py)
    ret10_prompt = select_visual_context_indices(
        context_length=prompt_len, visual_positions=vis_idx_cpu,
        position_ids=rec_data["all_positions"][..., :prompt_len],
        retention=0.10, precomputed_order=nested,
    )
    vis_set = set(int(x) for x in vis_idx_cpu.tolist())
    ret10_vis_cpu = torch.tensor([x for x in ret10_prompt.tolist() if x in vis_set], dtype=torch.long)
    ret10_vis = ret10_vis_cpu.to(device)
    ret10_meta = visual_selection_metadata(ret10_vis_cpu, rec_data["all_positions"][..., :prompt_len], prompt_len)

    fixed_k_vis: dict[int, torch.Tensor] = {}
    for k in FIXED_KS_E1:
        kp = select_visual_context_indices(
            context_length=prompt_len, visual_positions=vis_idx_cpu,
            position_ids=rec_data["all_positions"][..., :prompt_len],
            keep_visual_count=k, precomputed_order=nested,
        )
        fixed_k_vis[k] = torch.tensor([x for x in kp.tolist() if x in vis_set], dtype=torch.long, device=device)

    # E4 B1 subsets (K=256)
    rng_r = random.Random(20261219 + sum(ord(c) for c in sid))
    rand_local = sorted(rng_r.sample(range(vis_count), min(256, vis_count)))
    b1_rand_vis = vis_idx.index_select(0, torch.tensor(rand_local, dtype=torch.long, device=device))
    l18_scores = rec_data["l18_scores"]
    topk_local = torch.topk(l18_scores, k=min(256, vis_count)).indices.sort().values
    b1_l18_vis = vis_idx.index_select(0, topk_local.to(device))
    rep_local_k256 = nested[: min(256, vis_count)].sort().values
    # Convert prompt positions -> local visual offsets [0..vis_count-1]
    pos_to_local = {int(p): i for i, p in enumerate(vis_idx_cpu.tolist())}
    rep_local_offsets = torch.tensor([pos_to_local[int(p)] for p in rep_local_k256.tolist()], dtype=torch.long)
    # Build pooled KV bank (post-hidden_norm, pre-k_proj/v_proj, exact rep M-RoPE)
    vis_h_full = packed_h.index_select(1, vis_idx_cpu).to(device=device, dtype=draft_dtype)
    proj_vis_full = draft._project_target_hidden(vis_h_full)[0]  # [L, H]
    del vis_h_full
    pooled_info = build_pooled_visual_kv_bank(
        draft, proj_vis_full, vis_idx, all_positions, rep_local_offsets, device=device
    )
    pooled_kv = pooled_info["kv"]
    pool_sizes = pooled_info["cluster_sizes"]
    del proj_vis_full

    # Donor Ret10 projected visual K/V (same grid & exact same positions!)
    donor_ret10_kv = _project_ret_visual_kv(
        draft, donor_data["packed_h"][:, :prompt_len, :], ret10_vis_cpu,
        donor_data["all_positions"], device=device, dtype=draft_dtype,
    )
    donor_ret10_kv_gpu = {
        li: (k.to(device=device), v.to(device=device)) for li, (k, v) in donor_ret10_kv.items()
    }

    # Build shared dense KV bank for Full prompt
    d_cache = DynamicCache()
    advance_dflash_cache(
        draft, d_cache, packed_h, all_positions, target_embed, 0, prompt_len,
        device=device, draft_dtype=draft_dtype,
    )
    cached_end = prompt_len

    # Prepare output buffers
    rows_a1: list[dict[str, Any]] = []
    rows_a2d: list[dict[str, Any]] = []
    rows_swapv: list[dict[str, Any]] = []
    rows_bias: list[dict[str, Any]] = []
    rows_instr: list[dict[str, Any]] = []
    rows_a4: list[dict[str, Any]] = []
    rows_b1: list[dict[str, Any]] = []
    cut_top24_ids: list[np.ndarray] = []
    cut_top24_logp: list[np.ndarray] = []
    cut_top24_anchors: list[int] = []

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
        return_top24: bool = False,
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
        ev = _eval_logits_detailed(logits, expected_slice, return_top24=return_top24)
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

    # Pre-build override callbacks for Ret10/Full/Pooled interventions
    n_ret10 = int(ret10_vis.numel())
    n_vis_full = vis_count
    # Note: in sorted keep_idx = cat(vis, prompt_txt, gen_txt).sort(), visual slots are
    # contiguous or mapped via mask; build exact boolean position masks over keep_idx!
    def _vis_pos_in_keep(keep_idx_t: torch.Tensor, vis_set_t: torch.Tensor) -> torch.Tensor:
        return torch.nonzero(torch.isin(keep_idx_t, vis_set_t), as_tuple=False).flatten()

    # For Full/Ret10 prompt, visual positions never change across anchors; cache prompt-prefix positions.
    full_vis_set = vis_idx
    ret10_vis_set = ret10_vis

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
        block_pos = all_positions[..., start : start + block_size].to(device=device)
        empty_ctx = packed_h[:, :0, :].to(device=device, dtype=draft_dtype)
        expected_slice = target_ids[anchor_offset + 1 : anchor_offset + 1 + rem]

        base_row = {"model": model_name, "sample_id": sid, "budget": 25000, "anchor": int(anchor_offset), "rem": int(rem)}

        # Keep index templates
        keep_full = torch.arange(start, dtype=torch.long, device=device)
        keep_cut = all_txt_idx
        keep_ret10 = torch.cat((ret10_vis, all_txt_idx), dim=0).sort().values
        full_vis_pos_in_keep = vis_idx
        ret10_vis_pos_in_keep = _vis_pos_in_keep(keep_ret10, ret10_vis_set)
        full_dil_mask = torch.zeros(int(keep_full.numel()) + block_size, dtype=torch.bool, device=device)
        full_dil_mask[full_vis_pos_in_keep] = True
        ret10_dil_mask = torch.zeros(int(keep_ret10.numel()) + block_size, dtype=torch.bool, device=device)
        ret10_dil_mask[ret10_vis_pos_in_keep] = True

        # 1. F2-Instr: Full, Ret10 (both models), Cut (Smatched only; Bal Cut reused from F1)
        ev_full, dil_full = _run_arm(
            keep_idx=keep_full, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
            empty_ctx=empty_ctx, start=start, collect_dilution=True, dilution_vis_mask=full_dil_mask,
            expected_slice=expected_slice,
        )
        rows_instr.append({**base_row, "arm": "Full", "kept_vis": n_vis_full, "kept_txt": int(all_txt_idx.numel()), **ev_full, **_summarize_dil(dil_full)})

        ev_ret10, dil_ret10 = _run_arm(
            keep_idx=keep_ret10, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
            empty_ctx=empty_ctx, start=start, collect_dilution=True, dilution_vis_mask=ret10_dil_mask,
            expected_slice=expected_slice,
        )
        rows_instr.append({**base_row, "arm": "Ret10", "kept_vis": n_ret10, "kept_txt": int(all_txt_idx.numel()), "index_hash": ret10_meta["index_hash"], **ev_ret10, **_summarize_dil(dil_ret10)})

        if is_smatched:
            ev_cut, _ = _run_arm(
                keep_idx=keep_cut, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                empty_ctx=empty_ctx, start=start, return_top24=(rem == block_size - 1),
                expected_slice=expected_slice,
            )
            t24_ids = ev_cut.pop("top24_ids", None)
            t24_lp = ev_cut.pop("top24_logp", None)
            if t24_ids is not None:
                cut_top24_ids.append(t24_ids)
                cut_top24_logp.append(t24_lp)
                cut_top24_anchors.append(int(anchor_offset))
            rows_instr.append({**base_row, "arm": "Cut", "kept_vis": 0, "kept_txt": int(all_txt_idx.numel()), **ev_cut})
            cut_prefix = ev_cut["accepted_prefix"]
            cut_hit1 = ev_cut["hit_top1"]
        else:
            ev_cut_cached = None
            if bal_cut_g_cache is not None:
                for cr in bal_cut_g_cache:
                    if int(cr["anchor"]) == int(anchor_offset):
                        ev_cut_cached = cr
                        break
            if ev_cut_cached is None:
                ev_cut_cached, _ = _run_arm(
                    keep_idx=keep_cut, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                    empty_ctx=empty_ctx, start=start, expected_slice=expected_slice,
                )
            cut_prefix = ev_cut_cached["accepted_prefix"]
            cut_hit1 = ev_cut_cached["hit_top1"]

        # 2. F2-A1: Smatched x {64, 256, 512, 2048} + Bal x {256}
        ks_here = FIXED_KS_E1 if is_smatched else (256,)
        for k in ks_here:
            kv_t = fixed_k_vis[k]
            keep_k = torch.cat((kv_t, all_txt_idx), dim=0).sort().values
            ev_k, _ = _run_arm(
                keep_idx=keep_k, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                empty_ctx=empty_ctx, start=start, expected_slice=expected_slice,
            )
            rows_a1.append({**base_row, "arm": f"K{k}", "kept_vis": int(kv_t.numel()), "kept_txt": int(all_txt_idx.numel()), **ev_k})

        # 3. F2-A2D: Mask, V0_Full, V0_Ret10, SwapKV_Ret10 + F2-SwapV: SwapV_Ret10
        # Mask equals Cut mathematically (zero visual keys in denominator) — record explicitly.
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

        # 4. F2-Bias (Smatched only, 5 alpha values at K0=400 on Full visual bank)
        if is_smatched:
            log_ratio = math.log(max(1.0, vis_count / BIAS_K0))
            for alpha in BIAS_ALPHAS:
                bval = -float(alpha) * log_ratio
                ev_b, dil_b = _run_arm(
                    keep_idx=keep_full, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                    empty_ctx=empty_ctx, start=start, visual_logit_bias=(full_vis_pos_in_keep, bval),
                    collect_dilution=True, dilution_vis_mask=full_dil_mask, expected_slice=expected_slice,
                )
                rows_bias.append({**base_row, "alpha": float(alpha), "k0": BIAS_K0, "bias_value": bval, **ev_b, **_summarize_dil(dil_b)})

        # 5. F2-A4 (Smatched only: exact integer-K TF512 vs VH512)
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

        # 6. F2-B1 (E4 K=256: Random, L18 Attn-TopK, Mean-Pooling)
        for b1_name, v_sub, is_pool in (
            ("Random256", b1_rand_vis, False),
            ("L18AttnTop256", b1_l18_vis, False),
            ("MeanPool256", fixed_k_vis[256], True),
        ):
            keep_b1 = torch.cat((v_sub, all_txt_idx), dim=0).sort().values
            if is_pool:
                p_vis_pos = _vis_pos_in_keep(keep_b1, v_sub)

                def _pool_fn(li, k_t, v_t, _ql):
                    pk, pv = pooled_kv[li]
                    k_new = k_t.clone()
                    v_new = v_t.clone()
                    k_new[:, :, p_vis_pos, :] = pk
                    v_new[:, :, p_vis_pos, :] = pv
                    return k_new, v_new

                ev_b1, _ = _run_arm(
                    keep_idx=keep_b1, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                    empty_ctx=empty_ctx, start=start, kv_override_fn=_pool_fn, expected_slice=expected_slice,
                )
            else:
                ev_b1, _ = _run_arm(
                    keep_idx=keep_b1, noise_emb=noise_emb, block_pos=block_pos, block_ids=block_ids,
                    empty_ctx=empty_ctx, start=start, expected_slice=expected_slice,
                )
            extra = {"pool_size_mean": float(np.mean(pool_sizes)), "pool_size_max": int(max(pool_sizes))} if is_pool else {}
            rows_b1.append({**base_row, "arm": b1_name, "kept_vis": int(v_sub.numel()), **ev_b1, **extra})

    del d_cache, donor_ret10_kv_gpu, donor_ret10_kv, pooled_kv
    return {
        "a1": rows_a1,
        "a2d": rows_a2d,
        "swapv": rows_swapv,
        "bias": rows_bias,
        "instr": rows_instr,
        "a4": rows_a4,
        "b1": rows_b1,
        "cut_top24": (
            {
                "anchors": np.asarray(cut_top24_anchors, dtype=np.int32),
                "top24_ids": np.stack(cut_top24_ids, axis=0),
                "top24_logp": np.stack(cut_top24_logp, axis=0),
                "target_ids": np.asarray(target_ids, dtype=np.int32),
            }
            if is_smatched and cut_top24_ids
            else None
        ),
    }


@torch.inference_mode()
def _run_f1_on_recipient(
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

        # Evaluate DFlash-Bal Cut 25K (reuse Bal Cut G for F2-Instr!)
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
            block_pos = all_positions[..., start : start + block_size].to(device=device)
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
            # Exact T1 alignment: slot s (1..rem) predicts target_ids[anchor_offset + s]
            t1_g_slots = rec_data["t1_logp_g"][anchor_offset + 1 : anchor_offset + 1 + rem]
            t1_s_slots = t1_logp_s[anchor_offset + 1 : anchor_offset + 1 + rem] if (t1_logp_s is not None and var == "S") else None
            row = {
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
            f1_rows.append(row)
            if var == "G":
                bal_cut_g_rows.append(
                    {
                        "model": "DFlash-Bal", "sample_id": sid, "budget": 25000,
                        "anchor": int(anchor_offset), "rem": int(rem), "arm": "Cut",
                        "kept_vis": 0, "kept_txt": int(keep_cut.numel()), **ev,
                    }
                )
        del d_cache
        if var != "G":
            del packed_h
    del donor_pv_gpu, base_media
    torch.cuda.empty_cache()

    # Backfill d_t_slots onto G rows now that S is finished
    if t1_logp_s is not None:
        for row in f1_rows:
            if row["variant"] == "G":
                a = row["anchor"]
                rem = row["rem"]
                row["d_t_slots"] = [
                    rec_data["t1_logp_g"][a + s] - t1_logp_s[a + s] for s in range(1, rem + 1)
                ]
    return f1_rows, bal_cut_g_rows


def _save_rows_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)


def _merge_parquets(part_dir: Path, pattern: str, out_path: Path) -> int:
    files = sorted(part_dir.glob(pattern))
    if not files:
        return 0
    dfs = [pd.read_parquet(f) for f in files]
    merged = pd.concat(dfs, ignore_index=True)
    merged.to_parquet(out_path, index=False)
    return len(merged)


def run_f1_f2_streaming(output_dir: Path, device_str: str = "cuda:0", anchor_stride: int = 4) -> None:
    check_free_disk_gib(output_dir, 10.0)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16
    cohort = json.loads((output_dir / "cohort_r5.json").read_text(encoding="utf-8"))
    pair_cycles: list[dict[str, Any]] = cohort["pair_cycles"]
    donor_map: dict[str, str] = cohort["donor_map"]

    pairs_dir = WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/replay/pairs"
    trajs = load_locked_trajectories(pairs_dir, key_mode="legacy", verify_sha256=True)
    all_recs = _load_records(
        WORKSPACE_ROOT / "dataset/VideoDetailCaption/test.jsonl",
        WORKSPACE_ROOT / "dataset/VideoDetailCaption",
        WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/calibration/calibration.jsonl",
        "vdc",
    )
    by_id = {str(r["sample_id"]): r for r in all_recs}

    part_dir = output_dir / "f1_f2_parts"
    top24_dir = output_dir / "f2_cut_top24"
    part_dir.mkdir(parents=True, exist_ok=True)
    top24_dir.mkdir(parents=True, exist_ok=True)

    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct", device=device, dtype=dtype, attention="sdpa", device_map=device_str
    )
    target_embed = target.get_input_embeddings()
    vis_ids = [int(v) for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None)) if v is not None]

    smatched, _ = _load_draft(str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched"]), str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched-cfg"]), device=device, dtype=dtype)
    bal, _ = _load_draft(str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Bal"]), str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Bal-cfg"]), device=device, dtype=dtype)
    smatched.config._attn_implementation = "sdpa"
    bal.config._attn_implementation = "sdpa"
    layer_ids = _target_layer_indices_for_draft(smatched)
    smatched_lids = list(smatched.target_layer_ids)

    video_root = str(WORKSPACE_ROOT / "dataset/VideoDetailCaption")

    def _done(sid: str) -> bool:
        return (part_dir / f"{sid}.done").is_file()

    def _process_recipient(rec_data: dict[str, Any], donor_data: dict[str, Any]) -> None:
        sid = rec_data["sample_id"]
        if _done(sid):
            return
        t0 = time.perf_counter()
        check_free_disk_gib(output_dir, 10.0)
        anchors = list(range(0, rec_data["gen_len"] - 1, anchor_stride))
        f1_rows, bal_cut_g = _run_f1_on_recipient(
            rec_data=rec_data, donor_data=donor_data, target=target, target_embed=target_embed,
            bal=bal, smatched_layer_ids=smatched_lids, anchor_offsets=anchors,
            device=device, draft_dtype=dtype,
        )
        sm_res = _run_dflash_branch_set(
            model_name="DFlash-Smatched", draft=smatched, target=target, target_embed=target_embed,
            rec_data=rec_data, donor_data=donor_data, anchor_offsets=anchors,
            device=device, draft_dtype=dtype, is_smatched=True,
        )
        bal_res = _run_dflash_branch_set(
            model_name="DFlash-Bal", draft=bal, target=target, target_embed=target_embed,
            rec_data=rec_data, donor_data=donor_data, anchor_offsets=anchors,
            device=device, draft_dtype=dtype, is_smatched=False, bal_cut_g_cache=bal_cut_g,
        )
        _save_rows_parquet(part_dir / f"{sid}.f1.parquet", f1_rows)
        _save_rows_parquet(part_dir / f"{sid}.a1.parquet", sm_res["a1"] + bal_res["a1"])
        _save_rows_parquet(part_dir / f"{sid}.a2d.parquet", sm_res["a2d"] + bal_res["a2d"])
        _save_rows_parquet(part_dir / f"{sid}.swapv.parquet", sm_res["swapv"] + bal_res["swapv"])
        _save_rows_parquet(part_dir / f"{sid}.bias.parquet", sm_res["bias"])
        _save_rows_parquet(part_dir / f"{sid}.instr.parquet", sm_res["instr"] + bal_res["instr"] + bal_cut_g)
        _save_rows_parquet(part_dir / f"{sid}.a4.parquet", sm_res["a4"])
        _save_rows_parquet(part_dir / f"{sid}.b1.parquet", sm_res["b1"] + bal_res["b1"])
        if sm_res["cut_top24"] is not None:
            np.savez_compressed(top24_dir / f"{sid}.npz", **sm_res["cut_top24"])
        (part_dir / f"{sid}.done").write_text(json.dumps({"sample_id": sid, "elapsed_s": round(time.perf_counter() - t0, 2)}), encoding="utf-8")
        print(f"[F1+F2] DONE {sid} (donor={donor_data['sample_id']}) elapsed={time.perf_counter() - t0:.1f}s peak={torch.cuda.max_memory_reserved(device)/1024**3:.2f}G", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    for cyc in pair_cycles:
        members: list[str] = cyc["members"]
        if all(_done(m) for m in members):
            continue
        if len(members) == 2:
            a, b = members
            data_a = _extract_video_g(
                sid=a, by_id=by_id, processor=processor, target=target, layer_ids=layer_ids,
                smatched_layer_ids=smatched_lids, trajs=trajs, vis_ids=vis_ids,
                device=device, dtype=dtype, video_root=video_root,
            )
            data_b = _extract_video_g(
                sid=b, by_id=by_id, processor=processor, target=target, layer_ids=layer_ids,
                smatched_layer_ids=smatched_lids, trajs=trajs, vis_ids=vis_ids,
                device=device, dtype=dtype, video_root=video_root,
            )
            _process_recipient(data_a, data_b)
            _process_recipient(data_b, data_a)
            del data_a, data_b
        elif len(members) == 3:
            # Strict <= 2 videos in RAM: (c0,c1)->run c0, drop c0, load c2->run c1, drop c1, reload c0->run c2.
            c0, c1, c2 = members
            d0 = _extract_video_g(
                sid=c0, by_id=by_id, processor=processor, target=target, layer_ids=layer_ids,
                smatched_layer_ids=smatched_lids, trajs=trajs, vis_ids=vis_ids,
                device=device, dtype=dtype, video_root=video_root,
            )
            d1 = _extract_video_g(
                sid=c1, by_id=by_id, processor=processor, target=target, layer_ids=layer_ids,
                smatched_layer_ids=smatched_lids, trajs=trajs, vis_ids=vis_ids,
                device=device, dtype=dtype, video_root=video_root,
            )
            _process_recipient(d0, d1)
            del d0
            gc.collect()
            d2 = _extract_video_g(
                sid=c2, by_id=by_id, processor=processor, target=target, layer_ids=layer_ids,
                smatched_layer_ids=smatched_lids, trajs=trajs, vis_ids=vis_ids,
                device=device, dtype=dtype, video_root=video_root,
            )
            _process_recipient(d1, d2)
            del d1
            gc.collect()
            if not _done(c2):
                d0 = _extract_video_g(
                    sid=c0, by_id=by_id, processor=processor, target=target, layer_ids=layer_ids,
                    smatched_layer_ids=smatched_lids, trajs=trajs, vis_ids=vis_ids,
                    device=device, dtype=dtype, video_root=video_root,
                )
                _process_recipient(d2, d0)
                del d0
            del d2
        gc.collect()
        torch.cuda.empty_cache()

    # Merge into canonical FINAL v2.2 parquet outputs
    merges = (
        ("*.f1.parquet", "f1_target.parquet"),
        ("*.a1.parquet", "f2_a1_25k.parquet"),
        ("*.a2d.parquet", "f2_a2d.parquet"),
        ("*.swapv.parquet", "f2_swapv.parquet"),
        ("*.bias.parquet", "f2_bias.parquet"),
        ("*.instr.parquet", "f2_instr.parquet"),
        ("*.a4.parquet", "f2_a4.parquet"),
        ("*.b1.parquet", "f2_b1.parquet"),
    )
    summary = {out_n: _merge_parquets(part_dir, pat, output_dir / out_n) for pat, out_n in merges}
    (output_dir / "f1_f2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[F1+F2-COMPLETE] {json.dumps(summary)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r5"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--anchor-stride", type=int, default=4)
    args = parser.parse_args(argv)
    run_f1_f2_streaming(args.output_dir.resolve(), args.device, args.anchor_stride)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
