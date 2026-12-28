"""Evaluate DFlash (Bal/Smatched) and MSD (d1/d3/d5/7B) on Option 1 Text vs Visual tracks.

Supports:
  --mode core   : Full, CutOld-KeepPos, CutOld-ResetPos (+ CutVis-KeepText on MM tracks at 400/max_L)
  --mode cprobe : Conditional causal probes (V_old=0, Delta-b sweep, MSD 2x2, optional K vs %r)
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
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.dflash_mech_ops import (
    _target_layer_indices_for_draft,
    advance_dflash_cache,
    capture_target_layers_no_full_stack,
    pack_captured_context_feature,
)
from src.analyze.Validate_Sparrow_hypothesises.final_v22.run_logit_debias_cross_arch import (
    _eval_prefix_logits,
    _is_small_gpu,
)
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    MSDSpecAdapter,
    _capture_target_hidden_layers,
    _crop_cache,
    load_diagnostic_draft_adapter,
    msd_shifted_visual_mask,
)
from src.analyze.Validate_Sparrow_hypothesises.paper_baselines_lib import load_msd_7b_draft
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
)
from src.analyze.Validate_Sparrow_hypothesises.text_collapse.common import (
    ALL_TRACKS,
    ALPHAS_ALL,
    ALPHAS_QUERY,
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    FREE_MT_TRACKS,
    FREE_TRACKS,
    K0,
    MM_TRACKS,
    MODEL_REGISTRY,
    RET_FIXED_K,
    RET_FRACS,
    SINK_TOKENS,
    W_LOCAL,
    build_msd_position_plans,
    build_reset_position_ids,
    free_bins_for_track,
    gen_bin_label,
    make_keep_subset_indices,
    parse_lengths,
    sample_eval_anchors,
    summarize_dilution_sink,
    window_rep_for_pos,
)
from src.analyze.Validate_Sparrow_hypothesises.text_collapse.prompt_builder import (
    build_mm_prompt,
    build_pure_prompt,
    load_doc_pool,
    load_manifest,
)
from src.analyze.Validate_Sparrow_hypothesises.text_collapse.run_trajectories import (
    load_trajs,
    traj_file_path,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.qwen25vl_dflash_compare import _load_draft, _load_target


GROUP_MODELS: dict[str, tuple[str, ...]] = {
    "dflash_3b": ("dflash_bal", "dflash_smatched"),
    "msd_3b": ("msd_d1", "msd_d3", "msd_d5"),
    "msd_7b": ("msd_7b",),
}


def _raw_parquet_path(output_dir: Path, track: str, model_key: str, mode: str) -> Path:
    return output_dir / "raw" / f"{track}_{model_key}_{mode}.parquet"


def _load_existing(out_path: Path) -> tuple[list[dict[str, Any]], set[tuple[str, int]]]:
    if not out_path.is_file():
        return [], set()
    df = pd.read_parquet(out_path)
    rows = df.to_dict("records")
    done = {(str(r["sample_id"]), int(r["length"])) for r in rows}
    return rows, done


def _save_parquet(out_path: Path, rows: list[dict[str, Any]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_path, index=False)


def _clear_dflash_hooks(attns: list[Any]) -> None:
    for a in attns:
        a.context_keep_indices = None
        a.kv_override_fn = None
        a.visual_logit_bias = None
        a.entropy_gated_visual_bias = None
        a.entropy_stats_sink = None
        a.dilution_stats_sink = None
        a.dilution_vis_mask = None
        a.dilution_extra_masks = None


def _make_zero_v_override(zero_positions: torch.Tensor):
    zp = zero_positions.clone()

    def _override(_layer_idx: int, k: torch.Tensor, v: torch.Tensor, _q_len: int):
        if zp.numel() == 0:
            return k, v
        v2 = v.clone()
        idx = zp.to(device=v.device, dtype=torch.long)
        idx = idx[idx < int(v2.shape[-2])]
        if idx.numel() > 0:
            v2[..., idx, :] = 0
        return k, v2

    return _override


def _make_extra_masks(
    total_len: int,
    vis_mask_1d: torch.Tensor | None,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    extra: dict[str, torch.Tensor] = {}
    sink = torch.zeros(total_len, dtype=torch.bool, device=device)
    sink[: min(SINK_TOKENS, total_len)] = True
    extra["sink"] = sink
    if vis_mask_1d is not None and bool(vis_mask_1d.any().item()):
        vm = torch.zeros(total_len, dtype=torch.bool, device=device)
        m_len = min(total_len, int(vis_mask_1d.shape[0]))
        vm[:m_len] = vis_mask_1d[:m_len].to(device=device, dtype=torch.bool)
        extra["vis400"] = vm
    return extra


@torch.inference_mode()
def _eval_dflash_one_sample(
    *,
    model_key: str,
    draft: Any,
    target: Any,
    target_embed: Any,
    packed_h: torch.Tensor,
    all_pos: torch.Tensor,
    prompt_len: int,
    old_start: int,
    old_end: int,
    vis_mask_1d: torch.Tensor,
    traj: dict[str, Any],
    track: str,
    length: int,
    max_length_for_cutvis: int,
    mode: str,
    run_kv_ratio_probe: bool,
    anchor_stride: int,
    device: torch.device,
    dtype: torch.dtype,
) -> list[dict[str, Any]]:
    spec = MODEL_REGISTRY[model_key]
    attns = [layer.self_attn for layer in draft.layers]
    block_size = int(draft.block_size)
    mask_token_id = int(draft.mask_token_id)
    target_ids = [int(x) for x in traj["target_greedy_ids"]]
    gen_len = len(target_ids)
    if gen_len <= 1:
        return []

    is_mm = track in MM_TRACKS
    is_free = track in FREE_TRACKS
    gen_bins = free_bins_for_track(track)
    sid = str(traj["sample_id"])
    t_sha = str(traj["target_sha256"])
    win_rep = traj.get("windowed_rep", [])
    step_ent = traj.get("step_entropies", [])
    step_mar = traj.get("step_margins", [])
    vis_count = int(traj.get("vis_count", 0))
    vis_idx = torch.nonzero(vis_mask_1d, as_tuple=False).flatten()
    nonvis_prompt_idx = torch.nonzero(~vis_mask_1d, as_tuple=False).flatten()

    anchor_pairs = sample_eval_anchors(
        gen_len,
        anchor_stride,
        block_size - 1,
        traj.get("assistant_spans") if is_free else None,
    )
    empty_ctx = packed_h[:, :0, :].to(device=device, dtype=dtype)
    rows: list[dict[str, Any]] = []

    def _run_dflash_arm(
        *,
        arm_name: str,
        scope: str,
        alpha_val: float,
        bval: float,
        cache: DynamicCache,
        pos_tensor: torch.Tensor,
        start_pos: int,
        rem: int,
        block_ids: torch.Tensor,
        noise_emb: torch.Tensor,
        expected_slice: list[int],
        keep_idx: torch.Tensor | None,
        old_mask_full: torch.Tensor | None,
        old_pos_bias: torch.Tensor | None,
        zero_v_pos: torch.Tensor | None,
        extra_masks: dict[str, torch.Tensor] | None,
        collect_dil: bool,
        a_off: int,
        k_old_cur: int,
        k_kept_cur: int,
    ) -> dict[str, Any]:
        dil_sink: list[dict[str, Any]] = []
        block_pos = pos_tensor[..., start_pos : start_pos + block_size]
        for a_mod in attns:
            a_mod.context_keep_indices = keep_idx
            a_mod.kv_override_fn = (
                _make_zero_v_override(zero_v_pos) if (zero_v_pos is not None and zero_v_pos.numel() > 0) else None
            )
            a_mod.visual_logit_bias = (
                (old_pos_bias, float(bval))
                if (old_pos_bias is not None and old_pos_bias.numel() > 0 and math.isfinite(bval) and bval != 0.0)
                else None
            )
            if collect_dil and old_mask_full is not None:
                a_mod.dilution_stats_sink = dil_sink
                a_mod.dilution_vis_mask = old_mask_full
                a_mod.dilution_extra_masks = extra_masks
        try:
            dh = draft(
                target_hidden=empty_ctx,
                noise_embedding=noise_emb,
                position_ids=block_pos,
                past_key_values=cache,
                use_cache=True,
                is_causal=False,
            )
        finally:
            _clear_dflash_hooks(attns)
            _crop_cache(cache, start_pos)
        logits = draft._compute_draft_logits(target, dh, block_ids)[0, :rem]
        ev = _eval_prefix_logits(logits, expected_slice)
        dil = summarize_dilution_sink(dil_sink)
        return {
            "model": spec["label"],
            "model_key": model_key,
            "family": "dflash",
            "layers": int(spec["layers"]),
            "target_scale": spec["target_scale"],
            "track": track,
            "mode": mode,
            "scope": scope,
            "arm": arm_name,
            "alpha": float(alpha_val),
            "bias_value": float(bval),
            "sample_id": sid,
            "length": int(length),
            "prompt_len": int(prompt_len),
            "k_old": int(k_old_cur),
            "k_kept": int(k_kept_cur),
            "vis_count": int(vis_count),
            "anchor": int(a_off),
            "gen_bin": gen_bin_label(a_off, gen_bins) if is_free else f"L={length}",
            "rem": int(rem),
            "target_sha256": t_sha,
            "rep_8": window_rep_for_pos(win_rep, a_off, "rep_8"),
            "rep_4": window_rep_for_pos(win_rep, a_off, "rep_4"),
            "target_entropy": (
                float(step_ent[a_off])
                if a_off < len(step_ent) and step_ent[a_off] is not None
                else float("nan")
            ),
            "target_top1_margin": (
                float(step_mar[a_off])
                if a_off < len(step_mar) and step_mar[a_off] is not None
                else float("nan")
            ),
            "accepted_prefix": int(ev["accepted_prefix"]),
            "tau_eff": float(ev["accepted_prefix"] + 1),
            "hit_top1": float(ev["hit_top1"]),
            "target_logp_mean": float(ev["target_logp_mean"]),
            **dil,
        }

    # Branch A: Free-running 2A (dynamic M_old(a) grows with anchor a)
    if is_free:
        c_full = DynamicCache()
        advance_dflash_cache(
            draft, c_full, packed_h, all_pos, target_embed, 0, prompt_len, device=device, draft_dtype=dtype
        )
        cached_end = prompt_len
        for a_off, rem in anchor_pairs:
            start = prompt_len + a_off
            if rem <= 0:
                continue
            advance_dflash_cache(
                draft, c_full, packed_h, all_pos, target_embed, cached_end, start, device=device, draft_dtype=dtype
            )
            cached_end = start
            dyn_old_start = prompt_len
            dyn_old_end = prompt_len + max(0, a_off - W_LOCAL)
            k_old_cur = dyn_old_end - dyn_old_start
            block_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device=device)
            block_ids[0, 0] = target_ids[a_off]
            noise_emb = target_embed(block_ids).to(dtype=dtype)
            exp_slice = target_ids[a_off + 1 : a_off + 1 + rem]

            old_mask_full = torch.zeros(start + block_size, dtype=torch.bool, device=device)
            if k_old_cur > 0:
                old_mask_full[dyn_old_start:dyn_old_end] = True
            extra_full = _make_extra_masks(start + block_size, vis_mask_1d if is_mm else None, device)
            rows.append(
                _run_dflash_arm(
                    arm_name="Full", scope="core", alpha_val=0.0, bval=0.0,
                    cache=c_full, pos_tensor=all_pos, start_pos=start, rem=rem,
                    block_ids=block_ids, noise_emb=noise_emb, expected_slice=exp_slice,
                    keep_idx=None, old_mask_full=old_mask_full, old_pos_bias=None,
                    zero_v_pos=None, extra_masks=extra_full, collect_dil=(k_old_cur > 0 or is_mm),
                    a_off=a_off, k_old_cur=k_old_cur, k_kept_cur=k_old_cur,
                )
            )
            if k_old_cur > 0:
                keep_idx, reset_pos = build_reset_position_ids(
                    all_pos[..., : start + block_size], dyn_old_start, dyn_old_end, prompt_len=start
                )
                rows.append(
                    _run_dflash_arm(
                        arm_name="CutOld-KeepPos", scope="core", alpha_val=float("nan"), bval=float("nan"),
                        cache=c_full, pos_tensor=all_pos, start_pos=start, rem=rem,
                        block_ids=block_ids, noise_emb=noise_emb, expected_slice=exp_slice,
                        keep_idx=keep_idx, old_mask_full=None, old_pos_bias=None,
                        zero_v_pos=None, extra_masks=None, collect_dil=False,
                        a_off=a_off, k_old_cur=k_old_cur, k_kept_cur=0,
                    )
                )
                # Build compact local cache with contiguous ResetPos (<= prompt_len + W_LOCAL tokens)
                keep_len = int(keep_idx.numel())
                packed_cut = packed_h.index_select(1, keep_idx.to(device=packed_h.device))
                c_rst = DynamicCache()
                advance_dflash_cache(
                    draft, c_rst, packed_cut, reset_pos, target_embed, 0, keep_len,
                    device=device, draft_dtype=dtype,
                )
                rows.append(
                    _run_dflash_arm(
                        arm_name="CutOld-ResetPos", scope="core", alpha_val=float("nan"), bval=float("nan"),
                        cache=c_rst, pos_tensor=reset_pos, start_pos=keep_len, rem=rem,
                        block_ids=block_ids, noise_emb=noise_emb, expected_slice=exp_slice,
                        keep_idx=None, old_mask_full=None, old_pos_bias=None,
                        zero_v_pos=None, extra_masks=None, collect_dil=False,
                        a_off=a_off, k_old_cur=k_old_cur, k_kept_cur=0,
                    )
                )
                del c_rst, packed_cut
        del c_full
        torch.cuda.empty_cache()
        return rows

    # Branch B: Fixed-length tracks (1_pure, 1_mm, 2b_pure, 2b_mm)
    k_old = max(0, old_end - old_start)
    old_idx = torch.arange(old_start, old_end, dtype=torch.long, device=device)
    log_ratio = math.log(max(1.0, float(k_old) / K0)) if k_old > 0 else 0.0

    # Pre-build caches once per sample (HUGE speedup vs rebuilding per anchor!)
    c_full = DynamicCache()
    advance_dflash_cache(
        draft, c_full, packed_h, all_pos, target_embed, 0, prompt_len, device=device, draft_dtype=dtype
    )
    cached_end_full = prompt_len

    c_rst: DynamicCache | None = None
    reset_pos_all: torch.Tensor | None = None
    cut_prompt_len = prompt_len
    keep_prompt_cut: torch.Tensor | None = None
    if k_old > 0:
        keep_prompt_cut, reset_pos_all = build_reset_position_ids(
            all_pos, old_start, old_end, prompt_len=prompt_len
        )
        cut_prompt_len = int(keep_prompt_cut.numel())
        packed_cut = torch.cat(
            (
                packed_h.index_select(1, keep_prompt_cut.to(device=packed_h.device)),
                packed_h[:, prompt_len:, :],
            ),
            dim=1,
        )
        c_rst = DynamicCache()
        advance_dflash_cache(
            draft, c_rst, packed_cut, reset_pos_all, target_embed, 0, cut_prompt_len,
            device=device, draft_dtype=dtype,
        )
        del packed_cut
    cached_end_rst = cut_prompt_len

    for a_off, rem in anchor_pairs:
        start = prompt_len + a_off
        if rem <= 0:
            continue
        advance_dflash_cache(
            draft, c_full, packed_h, all_pos, target_embed, cached_end_full, start,
            device=device, draft_dtype=dtype,
        )
        cached_end_full = start
        block_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device=device)
        block_ids[0, 0] = target_ids[a_off]
        noise_emb = target_embed(block_ids).to(dtype=dtype)
        exp_slice = target_ids[a_off + 1 : a_off + 1 + rem]
        gen_idx = torch.arange(prompt_len, start, dtype=torch.long, device=device)
        old_mask_full = torch.zeros(start + block_size, dtype=torch.bool, device=device)
        if k_old > 0:
            old_mask_full[old_start:old_end] = True
        extra_full = _make_extra_masks(start + block_size, vis_mask_1d if is_mm else None, device)

        if mode == "core":
            rows.append(
                _run_dflash_arm(
                    arm_name="Full", scope="core", alpha_val=0.0, bval=0.0,
                    cache=c_full, pos_tensor=all_pos, start_pos=start, rem=rem,
                    block_ids=block_ids, noise_emb=noise_emb, expected_slice=exp_slice,
                    keep_idx=None, old_mask_full=old_mask_full, old_pos_bias=None,
                    zero_v_pos=None, extra_masks=extra_full, collect_dil=(k_old > 0 or is_mm),
                    a_off=a_off, k_old_cur=k_old, k_kept_cur=k_old,
                )
            )
            if k_old > 0 and keep_prompt_cut is not None and c_rst is not None and reset_pos_all is not None:
                keep_all_cur = torch.cat((keep_prompt_cut, gen_idx), dim=0)
                rows.append(
                    _run_dflash_arm(
                        arm_name="CutOld-KeepPos", scope="core", alpha_val=float("nan"), bval=float("nan"),
                        cache=c_full, pos_tensor=all_pos, start_pos=start, rem=rem,
                        block_ids=block_ids, noise_emb=noise_emb, expected_slice=exp_slice,
                        keep_idx=keep_all_cur, old_mask_full=None, old_pos_bias=None,
                        zero_v_pos=None, extra_masks=None, collect_dil=False,
                        a_off=a_off, k_old_cur=k_old, k_kept_cur=0,
                    )
                )
                start_rst = cut_prompt_len + a_off
                advance_dflash_cache(
                    draft, c_rst,
                    torch.cat((packed_h[:, :cut_prompt_len, :], packed_h[:, prompt_len:, :]), dim=1),
                    reset_pos_all, target_embed, cached_end_rst, start_rst,
                    device=device, draft_dtype=dtype,
                )
                cached_end_rst = start_rst
                rows.append(
                    _run_dflash_arm(
                        arm_name="CutOld-ResetPos", scope="core", alpha_val=float("nan"), bval=float("nan"),
                        cache=c_rst, pos_tensor=reset_pos_all, start_pos=start_rst, rem=rem,
                        block_ids=block_ids, noise_emb=noise_emb, expected_slice=exp_slice,
                        keep_idx=None, old_mask_full=None, old_pos_bias=None,
                        zero_v_pos=None, extra_masks=None, collect_dil=False,
                        a_off=a_off, k_old_cur=k_old, k_kept_cur=0,
                    )
                )
            if is_mm and vis_idx.numel() > 0 and (length == 400 or length == max_length_for_cutvis):
                keep_no_vis = torch.cat((nonvis_prompt_idx, gen_idx), dim=0)
                rows.append(
                    _run_dflash_arm(
                        arm_name="CutVis-KeepText", scope="cross_modal", alpha_val=float("nan"), bval=float("nan"),
                        cache=c_full, pos_tensor=all_pos, start_pos=start, rem=rem,
                        block_ids=block_ids, noise_emb=noise_emb, expected_slice=exp_slice,
                        keep_idx=keep_no_vis, old_mask_full=None, old_pos_bias=None,
                        zero_v_pos=None, extra_masks=None, collect_dil=False,
                        a_off=a_off, k_old_cur=k_old, k_kept_cur=k_old,
                    )
                )
        else:  # cprobe
            rows.append(
                _run_dflash_arm(
                    arm_name="Full", scope="cprobe_ref", alpha_val=0.0, bval=0.0,
                    cache=c_full, pos_tensor=all_pos, start_pos=start, rem=rem,
                    block_ids=block_ids, noise_emb=noise_emb, expected_slice=exp_slice,
                    keep_idx=None, old_mask_full=old_mask_full, old_pos_bias=None,
                    zero_v_pos=None, extra_masks=extra_full, collect_dil=(k_old > 0),
                    a_off=a_off, k_old_cur=k_old, k_kept_cur=k_old,
                )
            )
            if k_old > 0:
                rows.append(
                    _run_dflash_arm(
                        arm_name="VoldZero", scope="cprobe_mech", alpha_val=float("nan"), bval=float("nan"),
                        cache=c_full, pos_tensor=all_pos, start_pos=start, rem=rem,
                        block_ids=block_ids, noise_emb=noise_emb, expected_slice=exp_slice,
                        keep_idx=None, old_mask_full=old_mask_full, old_pos_bias=None,
                        zero_v_pos=old_idx, extra_masks=extra_full, collect_dil=True,
                        a_off=a_off, k_old_cur=k_old, k_kept_cur=k_old,
                    )
                )
                for alpha in ALPHAS_QUERY:
                    bval = -float(alpha) * log_ratio
                    rows.append(
                        _run_dflash_arm(
                            arm_name=f"BiasQ_{alpha:.2f}", scope="query_only", alpha_val=alpha, bval=bval,
                            cache=c_full, pos_tensor=all_pos, start_pos=start, rem=rem,
                            block_ids=block_ids, noise_emb=noise_emb, expected_slice=exp_slice,
                            keep_idx=None, old_mask_full=old_mask_full, old_pos_bias=old_idx,
                            zero_v_pos=None, extra_masks=extra_full, collect_dil=True,
                            a_off=a_off, k_old_cur=k_old, k_kept_cur=k_old,
                        )
                    )
                if run_kv_ratio_probe:
                    for kk in RET_FIXED_K:
                        ko, kp = make_keep_subset_indices(old_start, old_end, prompt_len, keep_k=kk, device=device)
                        rows.append(
                            _run_dflash_arm(
                                arm_name=f"K_{kk}", scope="k_vs_pct", alpha_val=float("nan"), bval=float("nan"),
                                cache=c_full, pos_tensor=all_pos, start_pos=start, rem=rem,
                                block_ids=block_ids, noise_emb=noise_emb, expected_slice=exp_slice,
                                keep_idx=torch.cat((kp, gen_idx), dim=0), old_mask_full=None, old_pos_bias=None,
                                zero_v_pos=None, extra_masks=None, collect_dil=False,
                                a_off=a_off, k_old_cur=k_old, k_kept_cur=int(ko.numel()),
                            )
                        )
                    for fr in RET_FRACS:
                        ko, kp = make_keep_subset_indices(old_start, old_end, prompt_len, keep_frac=fr, device=device)
                        rows.append(
                            _run_dflash_arm(
                                arm_name=f"Ret_{int(round(fr*100))}", scope="k_vs_pct", alpha_val=float("nan"), bval=float("nan"),
                                cache=c_full, pos_tensor=all_pos, start_pos=start, rem=rem,
                                block_ids=block_ids, noise_emb=noise_emb, expected_slice=exp_slice,
                                keep_idx=torch.cat((kp, gen_idx), dim=0), old_mask_full=None, old_pos_bias=None,
                                zero_v_pos=None, extra_masks=None, collect_dil=False,
                                a_off=a_off, k_old_cur=k_old, k_kept_cur=int(ko.numel()),
                            )
                        )
    del c_full
    if c_rst is not None:
        del c_rst
    torch.cuda.empty_cache()
    return rows


def _build_msd_free_cut_inputs(
    *,
    adapter: MSDSpecAdapter,
    p_fused_full: torch.Tensor,
    t_last_gpu: torch.Tensor,
    target_ids: list[int],
    target_embed: Any,
    prompt_len: int,
    anchor_a: int,
    dyn_old_end: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor, int]]]:
    """Build exact compact cut inputs and position plans for MSD free-running ``CutOld``.

    Before evaluating anchor ``anchor_a > 0``, ``c_full`` holds tokens
    ``[0, prompt_len + anchor_a - 1)`` (total ``prompt_len + anchor_a - 1`` tokens),
    NOT token ``prompt_len + anchor_a - 1`` which is the query itself.
    """
    cache_end = int(prompt_len) + int(anchor_a) - 1
    old_end_eff = max(int(prompt_len), min(int(dyn_old_end), cache_end))
    keep_all = torch.cat(
        (
            torch.arange(0, int(prompt_len), dtype=torch.long, device=device),
            torch.arange(old_end_eff, cache_end, dtype=torch.long, device=device),
        ),
        dim=0,
    )
    local_start = old_end_eff - int(prompt_len)
    if local_start < int(anchor_a) - 1:
        g_cond_loc = t_last_gpu[:, int(prompt_len) + local_start : cache_end, :]
        g_tok_loc = torch.tensor([target_ids[local_start + 1 : int(anchor_a)]], dtype=torch.long, device=device)
        g_fused_loc = adapter._step_fused_inputs(
            cond_hidden=g_cond_loc, next_token_ids=g_tok_loc, target_embed=target_embed
        )
        cut_fused = torch.cat((p_fused_full, g_fused_loc), dim=1)
    else:
        cut_fused = p_fused_full
    plans = build_msd_position_plans(cache_end, keep_all, int(adapter.tree_depth) + 4, device)
    return cut_fused, keep_all, plans


@torch.inference_mode()
def _eval_msd_arms(
    *,
    model_key: str,
    adapter: MSDSpecAdapter,
    base_cache: DynamicCache,
    cache_use_mask: bool,
    cache_bias_val: float | None,
    arm_defs: list[tuple[str, str, float, float, bool, bool, bool]],
    # (scope, arm_name, alpha, bval, q_block, zero_v, collect_dil)
    p_fused_last_row: torch.Tensor,
    prefill_pos_last_row: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    target_last_h: torch.Tensor,
    target_embed: Any,
    target_lm_head: Any,
    draft_pos: torch.Tensor,
    gen_pos_base: int,
    target_ids: list[int],
    anchor_offsets: list[int],
    mask_1d: torch.Tensor,
    mask_indices: torch.Tensor,
    extra_masks_base: dict[str, torch.Tensor] | None,
    meta: dict[str, Any],
    device: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    tree_depth = int(adapter.tree_depth)
    committed_root = False
    cached_gen = 0
    win_rep = meta.pop("_win_rep", [])
    step_ent = meta.pop("_step_ent", [])
    step_mar = meta.pop("_step_mar", [])

    def _pad_bool(m: torch.Tensor, total_len: int) -> torch.Tensor:
        if int(m.shape[0]) >= total_len:
            return m[:total_len]
        return torch.cat((m, torch.zeros(total_len - int(m.shape[0]), dtype=torch.bool, device=device)), dim=0)

    is_free_meta = meta["track"] in FREE_TRACKS
    gen_bins = free_bins_for_track(meta["track"])
    for a, rem in anchor_offsets:
        if rem <= 0:
            continue
        if a > 0:
            if not committed_root:
                cur_len = int(base_cache.get_seq_length())
                mr = _pad_bool(mask_1d, cur_len + 1)
                r_qvis = torch.zeros(1, dtype=torch.bool, device=device) if (cache_use_mask or cache_bias_val is not None) else None
                adapter._layer_forward_cached(
                    p_fused_last_row,
                    position_ids=prefill_pos_last_row,
                    past_key_values=base_cache,
                    key_block_mask=(mr if cache_use_mask else None),
                    query_is_visual=r_qvis,
                    visual_logit_bias=((mr, float(cache_bias_val)) if cache_bias_val is not None else None),
                )
                committed_root = True
            if a - 1 > cached_gen:
                cond_adv = target_last_h[:, prompt_len + cached_gen : prompt_len + a - 1, :]
                tok_adv = torch.tensor([target_ids[cached_gen + 1 : a]], dtype=torch.long, device=device)
                adv_pos = draft_pos[..., gen_pos_base + cached_gen : gen_pos_base + a - 1]
                adv_q = int(tok_adv.shape[1])
                cur_len = int(base_cache.get_seq_length())
                ma = _pad_bool(mask_1d, cur_len + adv_q)
                a_qvis = torch.zeros(adv_q, dtype=torch.bool, device=device) if (cache_use_mask or cache_bias_val is not None) else None
                adapter._layer_forward_cached(
                    adapter._step_fused_inputs(cond_hidden=cond_adv, next_token_ids=tok_adv, target_embed=target_embed),
                    position_ids=adv_pos,
                    past_key_values=base_cache,
                    key_block_mask=(ma if cache_use_mask else None),
                    query_is_visual=a_qvis,
                    visual_logit_bias=((ma, float(cache_bias_val)) if cache_bias_val is not None else None),
                )
                cached_gen = a - 1

        if a == 0:
            cond = target_last_h[:, prompt_len - 1 : prompt_len, :]
            tok = torch.tensor([[target_ids[0]]], dtype=torch.long, device=device)
            step_pos = draft_pos[..., gen_pos_base - 1 : gen_pos_base]
        else:
            cond = target_last_h[:, prompt_len + a - 1 : prompt_len + a, :]
            tok = torch.tensor([[target_ids[a]]], dtype=torch.long, device=device)
            step_pos = draft_pos[..., gen_pos_base + a - 1 : gen_pos_base + a]

        entry_len = int(base_cache.get_seq_length())
        exp = target_ids[a + 1 : a + 1 + rem]

        for scope, arm_name, alpha_val, bval, q_block, zero_v, collect_dil in arm_defs:
            zvi = mask_indices if zero_v else None
            use_vb = (not q_block) and (not zero_v) and math.isfinite(bval) and (bval != 0.0 or collect_dil)
            q_qvis = torch.zeros(1, dtype=torch.bool, device=device) if (q_block or use_vb) else None
            dil_sink: list[dict[str, Any]] = []
            try:
                block_logits = []
                m0 = _pad_bool(mask_1d, entry_len + 1)
                cur_h = adapter._layer_forward_cached(
                    adapter._step_fused_inputs(cond_hidden=cond, next_token_ids=tok, target_embed=target_embed),
                    position_ids=step_pos,
                    past_key_values=base_cache,
                    key_block_mask=(m0 if q_block else None),
                    query_is_visual=q_qvis,
                    zero_value_indices=zvi,
                    visual_logit_bias=((m0, float(bval)) if use_vb else None),
                    dilution_stats_sink=(dil_sink if (collect_dil and use_vb) else None),
                    dilution_extra_masks=(extra_masks_base if (collect_dil and use_vb) else None),
                )
                block_logits.append(target_lm_head(cur_h)[0, 0].float())
                for s_idx in range(1, rem):
                    tok_s = torch.tensor([[target_ids[a + s_idx]]], dtype=torch.long, device=device)
                    pos_s = draft_pos[..., gen_pos_base + a + s_idx - 1 : gen_pos_base + a + s_idx]
                    ms = _pad_bool(mask_1d, int(base_cache.get_seq_length()) + 1)
                    cur_h = adapter._layer_forward_cached(
                        adapter._step_fused_inputs(cond_hidden=cur_h, next_token_ids=tok_s, target_embed=target_embed),
                        position_ids=pos_s,
                        past_key_values=base_cache,
                        key_block_mask=(ms if q_block else None),
                        query_is_visual=q_qvis,
                        zero_value_indices=zvi,
                        visual_logit_bias=((ms, float(bval)) if (use_vb and bval != 0.0) else None),
                    )
                    block_logits.append(target_lm_head(cur_h)[0, 0].float())
                logits_t = torch.stack(block_logits, dim=0)
            finally:
                _crop_cache(base_cache, entry_len)

            ev = _eval_prefix_logits(logits_t, exp)
            dil = summarize_dilution_sink(dil_sink)
            rows.append(
                {
                    **meta,
                    "scope": scope,
                    "arm": arm_name,
                    "alpha": float(alpha_val),
                    "bias_value": float(bval),
                    "anchor": int(a),
                    "gen_bin": gen_bin_label(a, gen_bins) if is_free_meta else f"L={meta['length']}",
                    "rem": int(rem),
                    "rep_8": window_rep_for_pos(win_rep, a, "rep_8"),
                    "rep_4": window_rep_for_pos(win_rep, a, "rep_4"),
                    "target_entropy": (
                        float(step_ent[a])
                        if a < len(step_ent) and step_ent[a] is not None
                        else float("nan")
                    ),
                    "target_top1_margin": (
                        float(step_mar[a])
                        if a < len(step_mar) and step_mar[a] is not None
                        else float("nan")
                    ),
                    "accepted_prefix": int(ev["accepted_prefix"]),
                    "tau_eff": float(ev["accepted_prefix"] + 1),
                    "hit_top1": float(ev["hit_top1"]),
                    "target_logp_mean": float(ev["target_logp_mean"]),
                    **dil,
                }
            )
    return rows


@torch.inference_mode()
def _eval_msd_one_sample(
    *,
    model_key: str,
    adapter: MSDSpecAdapter,
    target_embed: Any,
    target_lm_head: Any,
    input_ids: torch.Tensor,
    t_last_gpu: torch.Tensor,
    t_first_gpu: torch.Tensor,
    prompt_len: int,
    old_start: int,
    old_end: int,
    vis_mask_1d: torch.Tensor,
    traj: dict[str, Any],
    track: str,
    length: int,
    max_length_for_cutvis: int,
    mode: str,
    run_kv_ratio_probe: bool,
    anchor_stride: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    spec = MODEL_REGISTRY[model_key]
    n_layers = int(spec["layers"])
    multi_layer = n_layers > 1
    is_mm = track in MM_TRACKS
    is_free = track in FREE_TRACKS
    target_ids = [int(x) for x in traj["target_greedy_ids"]]
    gen_len = len(target_ids)
    if gen_len <= 1:
        return []
    gen_bins = free_bins_for_track(track)
    anchor_pairs = sample_eval_anchors(
        gen_len,
        anchor_stride,
        int(adapter.tree_depth),
        traj.get("assistant_spans") if is_free else None,
    )
    anchor_tok = torch.tensor([[target_ids[0]]], dtype=torch.long, device=device)
    vis_count = int(traj.get("vis_count", 0))
    dummy_vm = torch.zeros_like(input_ids, dtype=torch.bool)
    tail_len = gen_len + int(adapter.tree_depth) + 4

    def _base_meta(k_old_cur: int, k_kept_cur: int) -> dict[str, Any]:
        return {
            "model": spec["label"],
            "model_key": model_key,
            "family": "msd",
            "layers": n_layers,
            "target_scale": spec["target_scale"],
            "track": track,
            "mode": mode,
            "sample_id": str(traj["sample_id"]),
            "length": int(length),
            "prompt_len": int(prompt_len),
            "k_old": int(k_old_cur),
            "k_kept": int(k_kept_cur),
            "vis_count": int(vis_count),
            "target_sha256": str(traj["target_sha256"]),
            "_win_rep": traj.get("windowed_rep", []),
            "_step_ent": traj.get("step_entropies", []),
            "_step_mar": traj.get("step_margins", []),
        }

    # Precompute full fused prefill once
    full_keep = torch.arange(prompt_len, dtype=torch.long, device=device)
    p_fused_full = adapter._prefill_fused_inputs(
        target_embed=target_embed,
        input_ids=input_ids,
        keep_pos=full_keep,
        anchor=anchor_tok,
        target_last_h=t_last_gpu[:, :prompt_len, :],
        target_first_h=t_first_gpu[:, :prompt_len, :],
        target_mid_h=None,
        visual_mask=dummy_vm,
        zero_visual=False,
    )
    rows: list[dict[str, Any]] = []

    # Branch A: Free-running 2A (dynamic M_old(a))
    if is_free:
        draft_pos_f, prefill_pos_f, gen_base_f = adapter._draft_position_plan(
            all_pos=torch.empty(0), prompt_len=prompt_len, keep_pos=full_keep, tail_len=tail_len, device=device
        )
        c_full = DynamicCache()
        adapter._layer_forward_cached(
            p_fused_full[:, : prompt_len - 1, :],
            position_ids=prefill_pos_f[..., : prompt_len - 1],
            past_key_values=c_full,
            chunk_size=2048,
        )
        committed_root = False
        cached_gen = 0
        tree_depth = int(adapter.tree_depth)
        shifted_vis = msd_shifted_visual_mask(vis_mask_1d.unsqueeze(0))[0] if is_mm else None
        for a, rem in anchor_pairs:
            if rem <= 0:
                continue
            if a > 0:
                if not committed_root:
                    adapter._layer_forward_cached(
                        p_fused_full[:, prompt_len - 1 : prompt_len, :],
                        position_ids=prefill_pos_f[..., prompt_len - 1 : prompt_len],
                        past_key_values=c_full,
                    )
                    committed_root = True
                if a - 1 > cached_gen:
                    cond_adv = t_last_gpu[:, prompt_len + cached_gen : prompt_len + a - 1, :]
                    tok_adv = torch.tensor([target_ids[cached_gen + 1 : a]], dtype=torch.long, device=device)
                    adv_pos = draft_pos_f[..., gen_base_f + cached_gen : gen_base_f + a - 1]
                    adapter._layer_forward_cached(
                        adapter._step_fused_inputs(cond_hidden=cond_adv, next_token_ids=tok_adv, target_embed=target_embed),
                        position_ids=adv_pos,
                        past_key_values=c_full,
                    )
                    cached_gen = a - 1

            dyn_old_start = prompt_len
            dyn_old_end = prompt_len + max(0, a - W_LOCAL)
            k_old_cur = dyn_old_end - dyn_old_start
            cur_len = int(c_full.get_seq_length())
            old_m = torch.zeros(cur_len + 1, dtype=torch.bool, device=device)
            if k_old_cur > 0:
                old_m[dyn_old_start:dyn_old_end] = True
            extra_m = _make_extra_masks(cur_len + 1, shifted_vis if is_mm else None, device)
            # 1) Full
            if a == 0:
                cond = t_last_gpu[:, prompt_len - 1 : prompt_len, :]
                tok = torch.tensor([[target_ids[0]]], dtype=torch.long, device=device)
                step_pos = draft_pos_f[..., gen_base_f - 1 : gen_base_f]
            else:
                cond = t_last_gpu[:, prompt_len + a - 1 : prompt_len + a, :]
                tok = torch.tensor([[target_ids[a]]], dtype=torch.long, device=device)
                step_pos = draft_pos_f[..., gen_base_f + a - 1 : gen_base_f + a]
            exp = target_ids[a + 1 : a + 1 + rem]

            # Full arm
            dil_sink: list[dict[str, Any]] = []
            try:
                bl = []
                cur_h = adapter._layer_forward_cached(
                    adapter._step_fused_inputs(cond_hidden=cond, next_token_ids=tok, target_embed=target_embed),
                    position_ids=step_pos, past_key_values=c_full,
                    query_is_visual=torch.zeros(1, dtype=torch.bool, device=device),
                    visual_logit_bias=(old_m, 0.0) if (k_old_cur > 0 or is_mm) else None,
                    dilution_stats_sink=(dil_sink if (k_old_cur > 0 or is_mm) else None),
                    dilution_extra_masks=(extra_m if (k_old_cur > 0 or is_mm) else None),
                )
                bl.append(target_lm_head(cur_h)[0, 0].float())
                for s_idx in range(1, rem):
                    tok_s = torch.tensor([[target_ids[a + s_idx]]], dtype=torch.long, device=device)
                    pos_s = draft_pos_f[..., gen_base_f + a + s_idx - 1 : gen_base_f + a + s_idx]
                    cur_h = adapter._layer_forward_cached(
                        adapter._step_fused_inputs(cond_hidden=cur_h, next_token_ids=tok_s, target_embed=target_embed),
                        position_ids=pos_s, past_key_values=c_full,
                    )
                    bl.append(target_lm_head(cur_h)[0, 0].float())
                ev_f = _eval_prefix_logits(torch.stack(bl, dim=0), exp)
            finally:
                _crop_cache(c_full, cur_len)
            bm = _base_meta(k_old_cur, k_old_cur)
            wr = bm.pop("_win_rep"); se = bm.pop("_step_ent"); sm = bm.pop("_step_mar")
            rows.append({
                **bm, "scope": "core", "arm": "Full", "alpha": 0.0, "bias_value": 0.0,
                "anchor": int(a), "gen_bin": gen_bin_label(a, gen_bins), "rem": int(rem),
                "rep_8": window_rep_for_pos(wr, a, "rep_8"), "rep_4": window_rep_for_pos(wr, a, "rep_4"),
                "target_entropy": float(se[a]) if a < len(se) and se[a] is not None else float("nan"),
                "target_top1_margin": float(sm[a]) if a < len(sm) and sm[a] is not None else float("nan"),
                "accepted_prefix": int(ev_f["accepted_prefix"]), "tau_eff": float(ev_f["accepted_prefix"] + 1),
                "hit_top1": float(ev_f["hit_top1"]), "target_logp_mean": float(ev_f["target_logp_mean"]),
                **summarize_dilution_sink(dil_sink),
            })

            # 2) CutOld-KeepPos & 3) CutOld-ResetPos (exact compact local prefix cache, O(prompt_len + W_LOCAL))
            if k_old_cur > 0:
                cut_fused, _keep_all, plans = _build_msd_free_cut_inputs(
                    adapter=adapter,
                    p_fused_full=p_fused_full,
                    t_last_gpu=t_last_gpu,
                    target_ids=target_ids,
                    target_embed=target_embed,
                    prompt_len=prompt_len,
                    anchor_a=a,
                    dyn_old_end=dyn_old_end,
                    device=device,
                )
                for arm_name, pkey in (("CutOld-KeepPos", "keeppos"), ("CutOld-ResetPos", "resetpos")):
                    d_pos_c, p_pos_c, g_base_c = plans[pkey]
                    c_cut = DynamicCache()
                    adapter._layer_forward_cached(cut_fused, position_ids=p_pos_c, past_key_values=c_cut, chunk_size=2048)
                    bl_c = []
                    if pkey == "resetpos":
                        step_pos_c = d_pos_c[..., g_base_c : g_base_c + 1]
                    else:
                        step_pos_c = draft_pos_f[..., gen_base_f + a - 1 : gen_base_f + a]
                    cur_h = adapter._layer_forward_cached(
                        adapter._step_fused_inputs(cond_hidden=cond, next_token_ids=tok, target_embed=target_embed),
                        position_ids=step_pos_c, past_key_values=c_cut,
                    )
                    bl_c.append(target_lm_head(cur_h)[0, 0].float())
                    for s_idx in range(1, rem):
                        tok_s = torch.tensor([[target_ids[a + s_idx]]], dtype=torch.long, device=device)
                        if pkey == "resetpos":
                            pos_s = d_pos_c[..., g_base_c + s_idx : g_base_c + s_idx + 1]
                        else:
                            pos_s = draft_pos_f[..., gen_base_f + a - 1 + s_idx : gen_base_f + a + s_idx]
                        cur_h = adapter._layer_forward_cached(
                            adapter._step_fused_inputs(cond_hidden=cur_h, next_token_ids=tok_s, target_embed=target_embed),
                            position_ids=pos_s, past_key_values=c_cut,
                        )
                        bl_c.append(target_lm_head(cur_h)[0, 0].float())
                    ev_c = _eval_prefix_logits(torch.stack(bl_c, dim=0), exp)
                    del c_cut
                    bm_c = _base_meta(k_old_cur, 0)
                    wr_c = bm_c.pop("_win_rep"); se_c = bm_c.pop("_step_ent"); sm_c = bm_c.pop("_step_mar")
                    rows.append({
                        **bm_c, "scope": "core", "arm": arm_name, "alpha": float("nan"), "bias_value": float("nan"),
                        "anchor": int(a), "gen_bin": gen_bin_label(a, gen_bins), "rem": int(rem),
                        "rep_8": window_rep_for_pos(wr_c, a, "rep_8"), "rep_4": window_rep_for_pos(wr_c, a, "rep_4"),
                        "target_entropy": float(se_c[a]) if a < len(se_c) and se_c[a] is not None else float("nan"),
                        "target_top1_margin": float(sm_c[a]) if a < len(sm_c) and sm_c[a] is not None else float("nan"),
                        "accepted_prefix": int(ev_c["accepted_prefix"]), "tau_eff": float(ev_c["accepted_prefix"] + 1),
                        "hit_top1": float(ev_c["hit_top1"]), "target_logp_mean": float(ev_c["target_logp_mean"]),
                        **summarize_dilution_sink([]),
                    })
                del cut_fused
        del c_full, p_fused_full
        torch.cuda.empty_cache()
        return rows

    # Branch B: Fixed-length tracks (1_pure, 1_mm, 2b_pure, 2b_mm)
    k_old = max(0, old_end - old_start)
    old_mask_raw = torch.zeros((1, prompt_len), dtype=torch.bool, device=device)
    if k_old > 0:
        old_mask_raw[0, old_start:old_end] = True
    # Note: MSD shifts prefill by 1 token, so track exact shifted mask!
    shifted_old_mask = msd_shifted_visual_mask(old_mask_raw)[0]
    shifted_old_idx = torch.nonzero(shifted_old_mask, as_tuple=False).flatten()
    shifted_vis_mask = msd_shifted_visual_mask(vis_mask_1d.unsqueeze(0))[0] if is_mm else None
    extra_base = _make_extra_masks(prompt_len + gen_len + 16, shifted_vis_mask, device)
    log_ratio = math.log(max(1.0, float(k_old) / K0)) if k_old > 0 else 0.0
    draft_pos_f, prefill_pos_f, gen_base_f = adapter._draft_position_plan(
        all_pos=torch.empty(0), prompt_len=prompt_len, keep_pos=full_keep, tail_len=tail_len, device=device
    )

    if mode == "core":
        # 1) Full (with dilution + entropy + sink + vis400 telemetry)
        c_full = DynamicCache()
        adapter._layer_forward_cached(
            p_fused_full[:, : prompt_len - 1, :],
            position_ids=prefill_pos_f[..., : prompt_len - 1],
            past_key_values=c_full,
            chunk_size=2048,
        )
        rows.extend(
            _eval_msd_arms(
                model_key=model_key, adapter=adapter, base_cache=c_full,
                cache_use_mask=False, cache_bias_val=None,
                arm_defs=[("core", "Full", 0.0, 0.0, False, False, (k_old > 0 or is_mm))],
                p_fused_last_row=p_fused_full[:, prompt_len - 1 : prompt_len, :],
                prefill_pos_last_row=prefill_pos_f[..., prompt_len - 1 : prompt_len],
                prompt_len=prompt_len, gen_len=gen_len, target_last_h=t_last_gpu,
                target_embed=target_embed, target_lm_head=target_lm_head,
                draft_pos=draft_pos_f, gen_pos_base=gen_base_f, target_ids=target_ids,
                anchor_offsets=anchor_pairs, mask_1d=shifted_old_mask, mask_indices=shifted_old_idx,
                extra_masks_base=extra_base, meta=_base_meta(k_old, k_old), device=device,
            )
        )
        del c_full
        torch.cuda.empty_cache()

        # 2) CutOld-KeepPos & 3) CutOld-ResetPos (exact physical token removal!)
        if k_old > 0:
            keep_pos = torch.cat(
                (
                    torch.arange(0, old_start, dtype=torch.long, device=device),
                    torch.arange(old_end, prompt_len, dtype=torch.long, device=device),
                ),
                dim=0,
            )
            p_fused_cut = p_fused_full.index_select(1, keep_pos)
            keep_len = int(keep_pos.numel())
            plans = build_msd_position_plans(prompt_len, keep_pos, tail_len, device)
            for arm_name, pkey in (("CutOld-KeepPos", "keeppos"), ("CutOld-ResetPos", "resetpos")):
                d_pos_c, p_pos_c, g_base_c = plans[pkey]
                c_cut = DynamicCache()
                adapter._layer_forward_cached(
                    p_fused_cut[:, : keep_len - 1, :],
                    position_ids=p_pos_c[..., : keep_len - 1],
                    past_key_values=c_cut,
                    chunk_size=2048,
                )
                rows.extend(
                    _eval_msd_arms(
                        model_key=model_key, adapter=adapter, base_cache=c_cut,
                        cache_use_mask=False, cache_bias_val=None,
                        arm_defs=[("core", arm_name, float("nan"), float("nan"), False, False, False)],
                        p_fused_last_row=p_fused_cut[:, keep_len - 1 : keep_len, :],
                        prefill_pos_last_row=p_pos_c[..., keep_len - 1 : keep_len],
                        prompt_len=prompt_len, gen_len=gen_len, target_last_h=t_last_gpu,
                        target_embed=target_embed, target_lm_head=target_lm_head,
                        draft_pos=d_pos_c, gen_pos_base=g_base_c, target_ids=target_ids,
                        anchor_offsets=anchor_pairs, mask_1d=torch.zeros(1, dtype=torch.bool, device=device),
                        mask_indices=torch.empty(0, dtype=torch.long, device=device),
                        extra_masks_base=None, meta=_base_meta(k_old, 0), device=device,
                    )
                )
                del c_cut
            del p_fused_cut
            torch.cuda.empty_cache()

        # 4) CutVis-KeepText (MM tracks only at L=400 and L=max_L)
        if is_mm and bool(vis_mask_1d.any().item()) and (length == 400 or length == max_length_for_cutvis):
            keep_nv = torch.nonzero(~vis_mask_1d, as_tuple=False).flatten()
            p_fused_nv = p_fused_full.index_select(1, keep_nv)
            nv_len = int(keep_nv.numel())
            plans_nv = build_msd_position_plans(prompt_len, keep_nv, tail_len, device)
            d_pos_nv, p_pos_nv, g_base_nv = plans_nv["keeppos"]
            c_nv = DynamicCache()
            adapter._layer_forward_cached(
                p_fused_nv[:, : nv_len - 1, :],
                position_ids=p_pos_nv[..., : nv_len - 1],
                past_key_values=c_nv,
                chunk_size=2048,
            )
            rows.extend(
                _eval_msd_arms(
                    model_key=model_key, adapter=adapter, base_cache=c_nv,
                    cache_use_mask=False, cache_bias_val=None,
                    arm_defs=[("cross_modal", "CutVis-KeepText", float("nan"), float("nan"), False, False, False)],
                    p_fused_last_row=p_fused_nv[:, nv_len - 1 : nv_len, :],
                    prefill_pos_last_row=p_pos_nv[..., nv_len - 1 : nv_len],
                    prompt_len=prompt_len, gen_len=gen_len, target_last_h=t_last_gpu,
                    target_embed=target_embed, target_lm_head=target_lm_head,
                    draft_pos=d_pos_nv, gen_pos_base=g_base_nv, target_ids=target_ids,
                    anchor_offsets=anchor_pairs, mask_1d=torch.zeros(1, dtype=torch.bool, device=device),
                    mask_indices=torch.empty(0, dtype=torch.long, device=device),
                    extra_masks_base=None, meta=_base_meta(k_old, k_old), device=device,
                )
            )
            del c_nv, p_fused_nv
            torch.cuda.empty_cache()

    else:  # cprobe
        c_full = DynamicCache()
        adapter._layer_forward_cached(
            p_fused_full[:, : prompt_len - 1, :],
            position_ids=prefill_pos_f[..., : prompt_len - 1],
            past_key_values=c_full,
            chunk_size=2048,
        )
        full_arms: list[tuple[str, str, float, float, bool, bool, bool]] = [
            ("cprobe_ref", "FF", 0.0, 0.0, False, False, (k_old > 0)),
        ]
        if k_old > 0:
            full_arms.append(("cprobe_mech", "FV0", float("nan"), float("nan"), False, True, False))
            full_arms.append(("cprobe_mech", "FM", float("nan"), float("nan"), True, False, False))
            for alpha in ALPHAS_QUERY:
                full_arms.append(("query_only", f"BiasQ_{alpha:.2f}", alpha, -alpha * log_ratio, False, False, True))
        rows.extend(
            _eval_msd_arms(
                model_key=model_key, adapter=adapter, base_cache=c_full,
                cache_use_mask=False, cache_bias_val=None, arm_defs=full_arms,
                p_fused_last_row=p_fused_full[:, prompt_len - 1 : prompt_len, :],
                prefill_pos_last_row=prefill_pos_f[..., prompt_len - 1 : prompt_len],
                prompt_len=prompt_len, gen_len=gen_len, target_last_h=t_last_gpu,
                target_embed=target_embed, target_lm_head=target_lm_head,
                draft_pos=draft_pos_f, gen_pos_base=gen_base_f, target_ids=target_ids,
                anchor_offsets=anchor_pairs, mask_1d=shifted_old_mask, mask_indices=shifted_old_idx,
                extra_masks_base=extra_base, meta=_base_meta(k_old, k_old), device=device,
            )
        )
        del c_full
        torch.cuda.empty_cache()

        if multi_layer and k_old > 0:
            c_mask = DynamicCache()
            adapter._layer_forward_cached(
                p_fused_full[:, : prompt_len - 1, :],
                position_ids=prefill_pos_f[..., : prompt_len - 1],
                past_key_values=c_mask,
                key_block_mask=shifted_old_mask[: prompt_len - 1],
                query_is_visual=shifted_old_mask[: prompt_len - 1],
                chunk_size=2048,
            )
            rows.extend(
                _eval_msd_arms(
                    model_key=model_key, adapter=adapter, base_cache=c_mask,
                    cache_use_mask=True, cache_bias_val=None,
                    arm_defs=[
                        ("cprobe_mech", "MF", float("nan"), float("nan"), False, False, False),
                        ("cprobe_mech", "MM", float("nan"), float("nan"), True, False, False),
                    ],
                    p_fused_last_row=p_fused_full[:, prompt_len - 1 : prompt_len, :],
                    prefill_pos_last_row=prefill_pos_f[..., prompt_len - 1 : prompt_len],
                    prompt_len=prompt_len, gen_len=gen_len, target_last_h=t_last_gpu,
                    target_embed=target_embed, target_lm_head=target_lm_head,
                    draft_pos=draft_pos_f, gen_pos_base=gen_base_f, target_ids=target_ids,
                    anchor_offsets=anchor_pairs, mask_1d=shifted_old_mask, mask_indices=shifted_old_idx,
                    extra_masks_base=extra_base, meta=_base_meta(k_old, 0), device=device,
                )
            )
            del c_mask
            torch.cuda.empty_cache()

            for alpha in ALPHAS_ALL:
                bval = -float(alpha) * log_ratio
                c_ba = DynamicCache()
                adapter._layer_forward_cached(
                    p_fused_full[:, : prompt_len - 1, :],
                    position_ids=prefill_pos_f[..., : prompt_len - 1],
                    past_key_values=c_ba,
                    query_is_visual=shifted_old_mask[: prompt_len - 1],
                    visual_logit_bias=(shifted_old_mask[: prompt_len - 1], bval),
                    chunk_size=1024,
                )
                rows.extend(
                    _eval_msd_arms(
                        model_key=model_key, adapter=adapter, base_cache=c_ba,
                        cache_use_mask=False, cache_bias_val=bval,
                        arm_defs=[("cache_and_query", f"BiasAll_{alpha:.2f}", alpha, bval, False, False, True)],
                        p_fused_last_row=p_fused_full[:, prompt_len - 1 : prompt_len, :],
                        prefill_pos_last_row=prefill_pos_f[..., prompt_len - 1 : prompt_len],
                        prompt_len=prompt_len, gen_len=gen_len, target_last_h=t_last_gpu,
                        target_embed=target_embed, target_lm_head=target_lm_head,
                        draft_pos=draft_pos_f, gen_pos_base=gen_base_f, target_ids=target_ids,
                        anchor_offsets=anchor_pairs, mask_1d=shifted_old_mask, mask_indices=shifted_old_idx,
                        extra_masks_base=extra_base, meta=_base_meta(k_old, k_old), device=device,
                    )
                )
                del c_ba
                torch.cuda.empty_cache()

        if run_kv_ratio_probe and k_old > 0:
            subset_specs: list[tuple[str, int | None, float | None]] = [
                (f"K_{kk}", kk, None) for kk in RET_FIXED_K
            ] + [(f"Ret_{int(round(fr*100))}", None, fr) for fr in RET_FRACS]
            for arm_name, kk, fr in subset_specs:
                ko, kp = make_keep_subset_indices(old_start, old_end, prompt_len, keep_k=kk, keep_frac=fr, device=device)
                p_sub = p_fused_full.index_select(1, kp)
                sub_len = int(kp.numel())
                plans_s = build_msd_position_plans(prompt_len, kp, tail_len, device)
                d_pos_s, p_pos_s, g_base_s = plans_s["keeppos"]
                c_sub = DynamicCache()
                adapter._layer_forward_cached(
                    p_sub[:, : sub_len - 1, :],
                    position_ids=p_pos_s[..., : sub_len - 1],
                    past_key_values=c_sub,
                    chunk_size=2048,
                )
                rows.extend(
                    _eval_msd_arms(
                        model_key=model_key, adapter=adapter, base_cache=c_sub,
                        cache_use_mask=False, cache_bias_val=None,
                        arm_defs=[("k_vs_pct", arm_name, float("nan"), float("nan"), False, False, False)],
                        p_fused_last_row=p_sub[:, sub_len - 1 : sub_len, :],
                        prefill_pos_last_row=p_pos_s[..., sub_len - 1 : sub_len],
                        prompt_len=prompt_len, gen_len=gen_len, target_last_h=t_last_gpu,
                        target_embed=target_embed, target_lm_head=target_lm_head,
                        draft_pos=d_pos_s, gen_pos_base=g_base_s, target_ids=target_ids,
                        anchor_offsets=anchor_pairs, mask_1d=torch.zeros(1, dtype=torch.bool, device=device),
                        mask_indices=torch.empty(0, dtype=torch.long, device=device),
                        extra_masks_base=None, meta=_base_meta(k_old, int(ko.numel())), device=device,
                    )
                )
                del c_sub, p_sub
            torch.cuda.empty_cache()

    del p_fused_full
    torch.cuda.empty_cache()
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-group", choices=tuple(GROUP_MODELS.keys()), required=True)
    parser.add_argument("--track", choices=ALL_TRACKS, required=True)
    parser.add_argument("--lengths", type=str, default="")
    parser.add_argument("--mode", choices=("core", "cprobe"), default="core")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--anchor-stride", type=int, default=None)
    parser.add_argument("--run-kv-ratio-probe", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args(argv)

    configure_video_reader("decord")
    data_dir = args.data_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    check_free_disk_gib(out_dir, 8.0)

    group = args.model_group
    track = args.track
    mode = args.mode
    is_mm = track in MM_TRACKS
    is_free = track in FREE_TRACKS
    is_7b = group == "msd_7b"
    target_tag = "7b" if is_7b else "3b"
    anchor_stride = int(
        args.anchor_stride
        if args.anchor_stride is not None
        else (64 if track in FREE_MT_TRACKS else (32 if is_free else 4))
    )
    model_keys = GROUP_MODELS[group]
    req_lengths = [0] if is_free else parse_lengths(args.lengths)
    if not req_lengths:
        raise ValueError(f"--lengths required for non-free track {track}")
    max_len_cutvis = max(req_lengths)

    manifest = load_manifest(data_dir, track)
    if args.limit is not None:
        manifest = manifest[: args.limit]
    doc_pool = {} if is_free else load_doc_pool(data_dir)
    trajs = load_trajs(traj_file_path(out_dir, target_tag, track))

    out_paths = {mk: _raw_parquet_path(out_dir, track, mk, mode) for mk in model_keys}
    stores: dict[str, tuple[list[dict[str, Any]], set[tuple[str, int]]]] = {
        mk: _load_existing(out_paths[mk]) for mk in model_keys
    }

    work: list[tuple[dict[str, Any], int, list[str]]] = []
    for row in manifest:
        sid = str(row["sample_id"])
        for L in req_lengths:
            if (sid, int(L)) not in trajs:
                raise RuntimeError(f"Missing locked trajectory for target={target_tag} track={track} sid={sid} L={L}")
            pending_mks = [mk for mk in model_keys if (sid, int(L)) not in stores[mk][1]]
            if pending_mks:
                work.append((row, int(L), pending_mks))

    if not work:
        print(f"[eval:{group}:{track}:{mode}] Already complete.", flush=True)
        return 0

    device = torch.device(args.device)
    dtype = torch.bfloat16
    capture_to_cpu = is_7b or _is_small_gpu(device)
    target_name = "Qwen/Qwen2.5-VL-7B-Instruct" if is_7b else "Qwen/Qwen2.5-VL-3B-Instruct"
    processor, target, _ = _load_target(
        target_name, device=device, dtype=dtype, attention="sdpa", device_map=args.device
    )
    target_embed = target.get_input_embeddings()
    target_lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()

    drafts: dict[str, Any] = {}
    if group == "dflash_3b":
        for mk in model_keys:
            sp = MODEL_REGISTRY[mk]
            d, _ = _load_draft(sp["checkpoint"], sp["config"], device=device, dtype=dtype)
            d.config._attn_implementation = "sdpa"
            drafts[mk] = d
        dflash_layer_ids = sorted(
            {lid for d in drafts.values() for lid in _target_layer_indices_for_draft(d)}
        )
    elif group == "msd_3b":
        for mk in model_keys:
            sp = MODEL_REGISTRY[mk]
            drafts[mk] = load_diagnostic_draft_adapter(
                Path(sp["checkpoint"]), Path(sp["config"]), device=device, dtype=dtype
            )
    else:
        sp = MODEL_REGISTRY["msd_7b"]
        raw_d = load_msd_7b_draft(Path(sp["checkpoint"]), device=device, dtype=dtype)
        raw_d.embed_tokens = None  # type: ignore[assignment]
        torch.cuda.empty_cache()
        drafts["msd_7b"] = MSDSpecAdapter(
            raw_d, Path(sp["checkpoint"]) / "pytorch_model.bin", Path(sp["config"]), rope_mode="1d"
        )

    # Group work by sample_id to reuse decoded video
    by_sid: dict[str, list[tuple[dict[str, Any], int, list[str]]]] = {}
    for item in work:
        by_sid.setdefault(str(item[0]["sample_id"]), []).append(item)

    done_items = 0
    total_items = len(work)
    for sid, items in by_sid.items():
        cached_vid = None
        for row, L, pending_mks in sorted(items, key=lambda x: x[1]):
            t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            traj = trajs[(sid, L)]
            target_ids = [int(x) for x in traj["target_greedy_ids"]]
            gen_len = len(target_ids)
            doc_tokens = None if is_free else doc_pool[str(row["doc_id"])]

            if is_mm:
                built, cached_vid = build_mm_prompt(
                    processor=processor, target=target, track=track, manifest_row=row,
                    doc_tokens=doc_tokens, length=(None if is_free else L),
                    device=device, cached_video=cached_vid,
                )
            else:
                built = build_pure_prompt(
                    tokenizer=processor.tokenizer, track=track, manifest_row=row,
                    doc_tokens=doc_tokens, length=(None if is_free else L), device=device,
                )

            input_ids = built.input_ids
            prompt_len = built.prompt_len
            vis_mask_1d = built.vis_mask[0]
            pos_ids = built.position_ids
            starts = pos_ids[:, :, -1:] + 1
            all_pos = torch.cat(
                (pos_ids, starts + torch.arange(gen_len + 32, device=device).view(1, 1, -1)), dim=-1
            )
            full_ids = torch.cat(
                (input_ids, torch.tensor([target_ids], dtype=torch.long, device=device)), dim=1
            )
            fwd_kwargs: dict[str, Any] = {
                "input_ids": full_ids,
                "position_ids": all_pos[..., : prompt_len + gen_len],
                "use_cache": False,
                "logits_to_keep": 1,
                **{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in built.media.items()},
            }
            if built.mm_token_type_ids is not None:
                mm_ext = torch.zeros((1, gen_len), dtype=torch.long, device=device)
                fwd_kwargs["mm_token_type_ids"] = torch.cat((built.mm_token_type_ids.to(device), mm_ext), dim=1)

            if group == "dflash_3b":
                with capture_target_layers_no_full_stack(target, dflash_layer_ids) as hbuf:
                    _ = target(**fwd_kwargs)
                del full_ids, fwd_kwargs
                torch.cuda.empty_cache()
                for mk in pending_mks:
                    d = drafts[mk]
                    packed_h = pack_captured_context_feature(
                        hbuf["layers"], list(d.target_layer_ids),
                        device=("cpu" if capture_to_cpu else device), dtype=dtype,
                    )
                    new_rows = _eval_dflash_one_sample(
                        model_key=mk, draft=d, target=target, target_embed=target_embed,
                        packed_h=packed_h, all_pos=all_pos, prompt_len=prompt_len,
                        old_start=built.old_start, old_end=built.old_end, vis_mask_1d=vis_mask_1d,
                        traj=traj, track=track, length=L, max_length_for_cutvis=max_len_cutvis,
                        mode=mode, run_kv_ratio_probe=args.run_kv_ratio_probe,
                        anchor_stride=anchor_stride, device=device, dtype=dtype,
                    )
                    stores[mk][0].extend(new_rows)
                    stores[mk][1].add((sid, L))
                    _save_parquet(out_paths[mk], stores[mk][0])
                    del packed_h
                del hbuf
            else:
                with _capture_target_hidden_layers(target, capture_embed=True) as hbuf:
                    _ = target(**fwd_kwargs)
                t_last = hbuf["last"].detach().cpu() if capture_to_cpu else hbuf["last"]
                t_first = hbuf["first"].detach().cpu() if capture_to_cpu else hbuf["first"]
                del full_ids, fwd_kwargs, hbuf
                torch.cuda.empty_cache()
                t_last_gpu = t_last.to(device=device, dtype=dtype)
                t_first_gpu = t_first.to(device=device, dtype=dtype)
                del t_last, t_first
                for mk in pending_mks:
                    new_rows = _eval_msd_one_sample(
                        model_key=mk, adapter=drafts[mk], target_embed=target_embed,
                        target_lm_head=target_lm_head, input_ids=input_ids,
                        t_last_gpu=t_last_gpu, t_first_gpu=t_first_gpu, prompt_len=prompt_len,
                        old_start=built.old_start, old_end=built.old_end, vis_mask_1d=vis_mask_1d,
                        traj=traj, track=track, length=L, max_length_for_cutvis=max_len_cutvis,
                        mode=mode, run_kv_ratio_probe=args.run_kv_ratio_probe,
                        anchor_stride=anchor_stride, device=device,
                    )
                    stores[mk][0].extend(new_rows)
                    stores[mk][1].add((sid, L))
                    _save_parquet(out_paths[mk], stores[mk][0])
                del t_last_gpu, t_first_gpu

            done_items += 1
            peak_g = torch.cuda.max_memory_reserved(device) / (1024**3)
            print(
                f"[eval:{group}:{track}:{mode}] {done_items}/{total_items} DONE {sid} L={L} "
                f"plen={prompt_len} k_old={built.old_end - built.old_start} vis={built.vis_count} "
                f"mks={pending_mks} peak={peak_g:.2f}G dt={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            del built, all_pos, input_ids, vis_mask_1d
            torch.cuda.empty_cache()
        cached_vid = None
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[eval:{group}:{track}:{mode}-COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
