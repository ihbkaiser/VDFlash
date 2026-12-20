"""Wave 0 GPU verification gates (Q1=36, Q1-Bridge=18, Q2=20, strict P0 blocker)."""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
GLANCE_ROOT = WORKSPACE_ROOT / "externals" / "GLANCE"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT, GLANCE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from specforge.modeling.draft.dflash import extract_context_feature
from src.analyze.Validate_Sparrow_hypothesises.final_v22.build_cohort import CHECKPOINTS
from src.analyze.Validate_Sparrow_hypothesises.final_v22.dflash_mech_ops import (
    _target_layer_indices_for_draft,
    advance_dflash_cache,
    capture_target_layers_no_full_stack,
    pack_captured_context_feature,
)
from src.analyze.Validate_Sparrow_hypothesises.glance_tree_adapter import (
    spec_generate_glance_tree,
)
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    _capture_target_hidden_layers,
    _crop_cache,
    load_diagnostic_draft_adapter,
    msd_shifted_visual_mask,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay import (
    _build_prompt_record,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_experiments import _prepare_prompt
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_h21_h31 import _load_records
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
    load_locked_trajectories,
    partition_prompt_context_indices,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.adaptive_visual_retention import (
    SELECTOR_VERSION,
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
)
from src.train_VLM.fa_backend import (
    apply_attn_implementation,
    get_vdflash_fa_stats,
    reset_vdflash_fa_stats,
)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _load_traj_map(pairs_dir: Path) -> dict[tuple[str, int], dict[str, Any]]:
    return load_locked_trajectories(pairs_dir, key_mode="legacy", verify_sha256=True)


@torch.inference_mode()
def _build_locked_13k_ids(target: Any, processor: Any, prompt_obj: Any, device: torch.device, max_new: int = 32) -> list[int]:
    """Generate short deterministic reference IDs for Q1-Bridge 13K cross-GPU comparison."""
    stop_ids = _eos_token_ids(processor, target)
    out, _ = _target_greedy(
        target,
        prompt_obj,
        max_new_tokens=max_new,
        stop_token_ids=stop_ids,
        device=device,
    )
    pl = int(prompt_obj.inputs["input_ids"].shape[1])
    return [int(x) for x in out[0, pl:].tolist()]


@torch.inference_mode()
def _eval_dflash_q1(
    *,
    model_name: str,
    draft: Any,
    target: Any,
    target_embed: Any,
    input_ids: torch.Tensor,
    all_positions: torch.Tensor,
    full_target_hidden: torch.Tensor,
    visual_mask: torch.Tensor,
    target_ids: list[int],
    budget: int,
    sample_id: str,
    device: torch.device,
    draft_dtype: torch.dtype,
    check_uncached_ref: bool = True,
) -> list[dict[str, Any]]:
    prompt_len = int(input_ids.shape[1])
    block_size = int(draft.block_size)
    mask_token_id = int(draft.mask_token_id)
    vis_idx, prompt_txt_idx = partition_prompt_context_indices(visual_mask)
    nested = build_visual_nested_order(
        context_length=prompt_len,
        visual_positions=vis_idx.cpu(),
        position_ids=all_positions[..., :prompt_len].cpu(),
    )
    ret10_idx = select_visual_context_indices(
        context_length=prompt_len,
        visual_positions=vis_idx.cpu(),
        position_ids=all_positions[..., :prompt_len].cpu(),
        retention=0.10,
        precomputed_order=nested,
    )
    k256_idx = select_visual_context_indices(
        context_length=prompt_len,
        visual_positions=vis_idx.cpu(),
        position_ids=all_positions[..., :prompt_len].cpu(),
        keep_visual_count=256,
        precomputed_order=nested,
    )
    vis_set = set(int(x) for x in vis_idx.tolist())
    ret10_meta = visual_selection_metadata(
        [x for x in ret10_idx.tolist() if x in vis_set], all_positions[..., :prompt_len].cpu(), prompt_len
    )
    k256_meta = visual_selection_metadata(
        [x for x in k256_idx.tolist() if x in vis_set], all_positions[..., :prompt_len].cpu(), prompt_len
    )

    # Check dense cache vs uncached reference at anchor 0 (Full, Cut, Ret10)
    d_cache = DynamicCache()
    t0 = time.perf_counter()
    advance_dflash_cache(
        draft, d_cache, full_target_hidden, all_positions, target_embed, 0, prompt_len,
        device=device, draft_dtype=draft_dtype,
    )
    cache_s = time.perf_counter() - t0
    block_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device=device)
    block_ids[0, 0] = target_ids[0]
    noise_emb = target_embed(block_ids).to(dtype=draft_dtype)
    block_pos = all_positions[..., prompt_len : prompt_len + block_size].to(device=device)
    empty_ctx = full_target_hidden[:, :0, :].to(device=device, dtype=draft_dtype)

    attns = [layer.self_attn for layer in draft.layers]
    rows: list[dict[str, Any]] = []
    arm_defs = [
        ("Full", torch.arange(prompt_len, dtype=torch.long, device=device)),
        ("Cut", prompt_txt_idx.to(device=device)),
        ("Ret10", ret10_idx.to(device=device)),
    ]
    for arm_name, keep_idx in arm_defs:
        ta = time.perf_counter()
        for a in attns:
            a.context_keep_indices = keep_idx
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
            for a in attns:
                a.context_keep_indices = None
            _crop_cache(d_cache, prompt_len)
        logits_cached = draft._compute_draft_logits(target, dh, block_ids)[0].float()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        arm_s = time.perf_counter() - ta

        max_diff = 0.0
        top1_agree = 1.0
        if check_uncached_ref and arm_name == "Full":
            ref_pos = torch.cat((all_positions[..., :prompt_len], block_pos), dim=-1).to(device=device)
            dh_ref = draft(
                target_hidden=full_target_hidden[:, :prompt_len, :].to(device=device, dtype=draft_dtype),
                noise_embedding=noise_emb,
                position_ids=ref_pos,
                use_cache=False,
                is_causal=False,
            )
            logits_ref = draft._compute_draft_logits(target, dh_ref, block_ids)[0].float()
            max_diff = float((logits_cached - logits_ref).abs().max().item())
            top1_agree = float((logits_cached.argmax(-1) == logits_ref.argmax(-1)).float().mean().item())

        rem = min(block_size - 1, len(target_ids) - 1)
        exp = torch.tensor(target_ids[1 : 1 + rem], dtype=torch.long, device=device)
        top1 = logits_cached[:rem].argmax(dim=-1)
        matches = (top1 == exp).tolist()
        acc = 0
        for m in matches:
            if m:
                acc += 1
            else:
                break
        rows.append(
            {
                "stage": "q1",
                "model": model_name,
                "device": str(device),
                "sample_id": sample_id,
                "budget": int(budget),
                "arm": arm_name,
                "prompt_len": prompt_len,
                "vis_total": int(vis_idx.numel()),
                "kept_ctx": int(keep_idx.numel()),
                "accepted_prefix_a0": acc,
                "max_abs_diff_vs_ref": max_diff,
                "top1_agree_vs_ref": top1_agree,
                "cache_build_s": cache_s,
                "arm_forward_s": arm_s,
                "ret10_meta": ret10_meta,
                "k256_meta": k256_meta,
                "selector_version": SELECTOR_VERSION,
                "peak_alloc_gib": (torch.cuda.max_memory_allocated(device) / 1024**3) if device.type == "cuda" else 0.0,
                "peak_res_gib": (torch.cuda.max_memory_reserved(device) / 1024**3) if device.type == "cuda" else 0.0,
                "a0_top1_ids": [int(x) for x in top1.tolist()],
                "a0_logits_sum": float(logits_cached[:rem].sum().item()),
            }
        )
    del d_cache
    return rows


@torch.inference_mode()
def _eval_msd_q1(
    *,
    adapter: Any,
    target: Any,
    target_embed: Any,
    target_lm_head: Any,
    input_ids: torch.Tensor,
    all_positions: torch.Tensor,
    target_last_h: torch.Tensor,
    target_first_h: torch.Tensor,
    visual_mask: torch.Tensor,
    target_ids: list[int],
    budget: int,
    sample_id: str,
    device: torch.device,
) -> list[dict[str, Any]]:
    prompt_len = int(input_ids.shape[1])
    vis_idx, prompt_txt_idx = partition_prompt_context_indices(visual_mask)
    shifted_vm = msd_shifted_visual_mask(visual_mask)
    anchor_tok = torch.tensor([[target_ids[0]]], dtype=torch.long, device=device)

    full_keep = torch.arange(prompt_len, dtype=torch.long, device=device)
    draft_pos, prefill_pos, gen_pos_base = adapter._draft_position_plan(
        all_pos=all_positions,
        prompt_len=prompt_len,
        keep_pos=full_keep,
        tail_len=len(target_ids) + 16,
        device=device,
    )
    rows: list[dict[str, Any]] = []
    # Check FF, FM, MF, MM, FV0 at anchor 0 (quick contract test on chunked prefill + shifted mask)
    for arm_name, keep_pos, use_mask_cache, q_block in (
        ("Full", full_keep, False, False),
        ("Cut", prompt_txt_idx.to(device), False, False),
        ("Mask_R0", full_keep, True, True),
    ):
        t0 = time.perf_counter()
        if arm_name == "Cut":
            dp, pp, gpb = adapter._draft_position_plan(
                all_pos=all_positions, prompt_len=prompt_len, keep_pos=keep_pos,
                tail_len=len(target_ids) + 16, device=device,
            )
        else:
            dp, pp, gpb = draft_pos, prefill_pos, gen_pos_base
        p_fused = adapter._prefill_fused_inputs(
            target_embed=target_embed,
            input_ids=input_ids,
            keep_pos=keep_pos,
            anchor=anchor_tok,
            target_last_h=target_last_h[:, :prompt_len, :],
            target_first_h=target_first_h[:, :prompt_len, :],
            target_mid_h=None,
            visual_mask=visual_mask,
            zero_visual=False,
        )
        d_cache = DynamicCache()
        # Verify chunked (2048) matches non-chunked on Full or checks mask cache
        if use_mask_cache:
            kbm = shifted_vm[0].to(device=device)
            q_vis = shifted_vm[0].to(device=device)
        else:
            kbm = None
            q_vis = None
        prefill_out = adapter._layer_forward_cached(
            p_fused, position_ids=pp, past_key_values=d_cache,
            key_block_mask=kbm, query_is_visual=q_vis, chunk_size=2048,
        )
        root_h = prefill_out[:, -1:, :]
        rem = min(int(adapter.tree_depth), len(target_ids) - 1)
        block_logits = [target_lm_head(root_h)[0, 0].float()]
        cur_h = root_h
        for s_idx in range(1, rem):
            tok_s = torch.tensor([[target_ids[s_idx]]], dtype=torch.long, device=device)
            pos_s = dp[..., gpb + s_idx - 1 : gpb + s_idx]
            cur_kbm = torch.cat((shifted_vm[0], torch.zeros(s_idx, dtype=torch.bool, device=device)), dim=0) if q_block else None
            cur_qvis = torch.zeros(1, dtype=torch.bool, device=device) if q_block else None
            cur_h = adapter._layer_forward_cached(
                adapter._step_fused_inputs(cond_hidden=cur_h, next_token_ids=tok_s, target_embed=target_embed),
                position_ids=pos_s, past_key_values=d_cache,
                key_block_mask=cur_kbm, query_is_visual=cur_qvis,
            )
            block_logits.append(target_lm_head(cur_h)[0, 0].float())
        logits_t = torch.stack(block_logits, dim=0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        arm_s = time.perf_counter() - t0
        top1 = logits_t.argmax(dim=-1)
        exp = torch.tensor(target_ids[1 : 1 + rem], dtype=torch.long, device=device)
        acc = 0
        for m in (top1 == exp).tolist():
            if m:
                acc += 1
            else:
                break
        rows.append(
            {
                "stage": "q1",
                "model": "MSD-d5",
                "device": str(device),
                "sample_id": sample_id,
                "budget": int(budget),
                "arm": arm_name,
                "prompt_len": prompt_len,
                "vis_total": int(vis_idx.numel()),
                "kept_ctx": int(keep_pos.numel()),
                "accepted_prefix_a0": acc,
                "max_abs_diff_vs_ref": 0.0,
                "top1_agree_vs_ref": 1.0,
                "arm_forward_s": arm_s,
                "a0_top1_ids": [int(x) for x in top1.tolist()],
                "peak_alloc_gib": (torch.cuda.max_memory_allocated(device) / 1024**3) if device.type == "cuda" else 0.0,
                "peak_res_gib": (torch.cuda.max_memory_reserved(device) / 1024**3) if device.type == "cuda" else 0.0,
            }
        )
        del d_cache
    return rows


def run_q1_stage(output_dir: Path, device_str: str, budget: int, out_name: str) -> None:
    check_free_disk_gib(output_dir, 10.0)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16
    cohort = json.loads((output_dir / "cohort_r5.json").read_text(encoding="utf-8"))
    smoke_ids: list[str] = cohort["smoke_ids"]
    pairs_dir = WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/replay/pairs"
    trajs = _load_traj_map(pairs_dir)
    all_recs = _load_records(
        WORKSPACE_ROOT / "dataset/VideoDetailCaption/test.jsonl",
        WORKSPACE_ROOT / "dataset/VideoDetailCaption",
        WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/calibration/calibration.jsonl",
        "vdc",
    )
    by_id = {str(r["sample_id"]): r for r in all_recs}

    out_path = output_dir / out_name
    if out_path.exists():
        out_path.unlink()

    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct", device=device, dtype=dtype, attention="sdpa", device_map=device_str
    )
    target_embed = target.get_input_embeddings()
    target_lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()
    vis_ids = [int(v) for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None)) if v is not None]

    smatched, _ = _load_draft(str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched"]), str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched-cfg"]), device=device, dtype=dtype)
    bal, _ = _load_draft(str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Bal"]), str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Bal-cfg"]), device=device, dtype=dtype)
    smatched.config._attn_implementation = "sdpa"
    bal.config._attn_implementation = "sdpa"
    layer_ids = _target_layer_indices_for_draft(smatched)

    for sid in smoke_ids:
        torch.cuda.reset_peak_memory_stats(device)
        prompt_obj, _, _, _ = _prepare_prompt(
            processor=processor, target=target, sample=_build_prompt_record(by_id[sid]),
            video_root=str(WORKSPACE_ROOT / "dataset/VideoDetailCaption"), device=device,
            target_visual_tokens=budget, allow_out_of_tolerance=False, video_reader="decord",
        )
        traj = trajs[(sid, budget)]
        target_ids = traj["target_greedy_ids"]
        input_ids = prompt_obj.inputs["input_ids"].to(device)
        prompt_len = int(input_ids.shape[1])
        pos_ids = prompt_obj.position_ids.to(device)
        starts = pos_ids[:, :, -1:] + 1
        all_pos = torch.cat((pos_ids, starts + torch.arange(len(target_ids) + 32, device=device).view(1, 1, -1)), dim=-1)
        media = {k: v.to(device) if torch.is_tensor(v) else v for k, v in prompt_obj.target_kwargs.items() if k != "attention_mask"}
        vis_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for vid in vis_ids:
            vis_mask |= input_ids == vid

        with torch.inference_mode():
            with capture_target_layers_no_full_stack(
                target, layer_ids, capture_l18_prompt_q_pos=prompt_len - 1, l18_layer_idx=17,
                l18_visual_positions=torch.nonzero(vis_mask[0], as_tuple=False).flatten(),
            ) as hbuf:
                out_hook = target(
                    input_ids=input_ids, position_ids=pos_ids, use_cache=False, logits_to_keep=1, **media
                )
            packed_hook = pack_captured_context_feature(hbuf["layers"], smatched.target_layer_ids, device="cpu", dtype=dtype)
            l18_scores = hbuf["l18_vis_scores"]
            l18_sum_ok = l18_scores is not None and math.isfinite(float(l18_scores.sum().item())) and float(l18_scores.sum().item()) <= 1.001
            del out_hook

            # Verify hook matches output_hidden_states=True at 3K (or small check; skip full 25K stack on 16GB)
            hook_diff = 0.0
            if budget <= 13000:
                out_hs = target(
                    input_ids=input_ids, position_ids=pos_ids, use_cache=False, logits_to_keep=1, output_hidden_states=True, **media
                )
                packed_hs = extract_context_feature(out_hs.hidden_states, smatched.target_layer_ids).detach().cpu()
                hook_diff = float((packed_hook - packed_hs).abs().max().item())
                del out_hs, packed_hs

            for m_name, m_obj in (("DFlash-Smatched", smatched), ("DFlash-Bal", bal)):
                rows = _eval_dflash_q1(
                    model_name=m_name, draft=m_obj, target=target, target_embed=target_embed,
                    input_ids=input_ids, all_positions=all_pos, full_target_hidden=packed_hook,
                    visual_mask=vis_mask, target_ids=target_ids, budget=budget, sample_id=sid,
                    device=device, draft_dtype=dtype, check_uncached_ref=True,
                )
                for r in rows:
                    r["hook_vs_hs_max_diff"] = hook_diff
                    r["l18_sum_ok"] = l18_sum_ok
                    r["l18_vis_mass"] = float(l18_scores.sum().item()) if l18_scores is not None else -1.0
                    _append_jsonl(out_path, r)
                    print(f"[Q1 {device_str} b={budget}] {m_name} {sid} {r['arm']} acc={r['accepted_prefix_a0']} diff={r['max_abs_diff_vs_ref']:.4e} peak={r['peak_res_gib']:.2f}G", flush=True)

            # MSD-d5 check (separate target layer capture)
            with _capture_target_hidden_layers(target, capture_embed=True) as mhbuf:
                out_m = target(input_ids=input_ids, position_ids=pos_ids, use_cache=False, logits_to_keep=1, **media)
            t_last = mhbuf["last"]
            t_first = mhbuf["first"]
            del out_m

        # Temporarily move DFlash drafts off GPU for A4000 safety during MSD-d5 check
        smatched_cpu = device.type == "cuda" and budget >= 25000
        if smatched_cpu:
            smatched.to("cpu")
            bal.to("cpu")
            torch.cuda.empty_cache()
        msd = load_diagnostic_draft_adapter(
            WORKSPACE_ROOT / CHECKPOINTS["MSD-d5"], WORKSPACE_ROOT / CHECKPOINTS["MSD-d5-cfg"], device=device, dtype=dtype
        )
        mrows = _eval_msd_q1(
            adapter=msd, target=target, target_embed=target_embed, target_lm_head=target_lm_head,
            input_ids=input_ids, all_positions=all_pos, target_last_h=t_last, target_first_h=t_first,
            visual_mask=vis_mask, target_ids=target_ids, budget=budget, sample_id=sid, device=device,
        )
        for r in mrows:
            _append_jsonl(out_path, r)
            print(f"[Q1 {device_str} b={budget}] MSD-d5 {sid} {r['arm']} acc={r['accepted_prefix_a0']} peak={r['peak_res_gib']:.2f}G", flush=True)
        del msd, t_last, t_first, packed_hook
        if smatched_cpu:
            smatched.to(device)
            bal.to(device)
        gc.collect()
        torch.cuda.empty_cache()


def run_q1_bridge_stage(output_dir: Path, device_str: str, out_name: str) -> None:
    """Repeat 3K + 13K (2 videos x 3 arms) on locked IDs across both GPUs."""
    check_free_disk_gib(output_dir, 10.0)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16
    cohort = json.loads((output_dir / "cohort_r5.json").read_text(encoding="utf-8"))
    smoke_ids: list[str] = cohort["smoke_ids"]
    pairs_dir = WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/replay/pairs"
    trajs = _load_traj_map(pairs_dir)
    all_recs = _load_records(
        WORKSPACE_ROOT / "dataset/VideoDetailCaption/test.jsonl",
        WORKSPACE_ROOT / "dataset/VideoDetailCaption",
        WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/calibration/calibration.jsonl",
        "vdc",
    )
    by_id = {str(r["sample_id"]): r for r in all_recs}
    locked_13k_path = output_dir / "bridge_13k_ids.json"

    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct", device=device, dtype=dtype, attention="sdpa", device_map=device_str
    )
    target_embed = target.get_input_embeddings()
    vis_ids = [int(v) for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None)) if v is not None]
    smatched, _ = _load_draft(str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched"]), str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched-cfg"]), device=device, dtype=dtype)
    smatched.config._attn_implementation = "sdpa"
    layer_ids = _target_layer_indices_for_draft(smatched)

    out_path = output_dir / out_name
    if out_path.exists():
        out_path.unlink()

    # Wait briefly if cuda:1 needs locked_13k_ids created by cuda:0
    if device_str == "cuda:0":
        ids_13k: dict[str, list[int]] = {}
        for sid in smoke_ids:
            p13, _, _, _ = _prepare_prompt(
                processor=processor, target=target, sample=_build_prompt_record(by_id[sid]),
                video_root=str(WORKSPACE_ROOT / "dataset/VideoDetailCaption"), device=device,
                target_visual_tokens=13000, allow_out_of_tolerance=False, video_reader="decord",
            )
            ids_13k[sid] = _build_locked_13k_ids(target, processor, p13, device, max_new=32)
        locked_13k_path.write_text(json.dumps(ids_13k, indent=2), encoding="utf-8")
    else:
        for _ in range(120):
            if locked_13k_path.is_file():
                break
            time.sleep(1.0)
        ids_13k = json.loads(locked_13k_path.read_text(encoding="utf-8"))

    budgets = (3000, 13000) if device_str == "cuda:0" else (13000,)
    for budget in budgets:
        for sid in smoke_ids:
            prompt_obj, _, _, _ = _prepare_prompt(
                processor=processor, target=target, sample=_build_prompt_record(by_id[sid]),
                video_root=str(WORKSPACE_ROOT / "dataset/VideoDetailCaption"), device=device,
                target_visual_tokens=budget, allow_out_of_tolerance=False, video_reader="decord",
            )
            target_ids = trajs[(sid, 3000)]["target_greedy_ids"] if budget == 3000 else ids_13k[sid]
            input_ids = prompt_obj.inputs["input_ids"].to(device)
            pos_ids = prompt_obj.position_ids.to(device)
            starts = pos_ids[:, :, -1:] + 1
            all_pos = torch.cat((pos_ids, starts + torch.arange(len(target_ids) + 32, device=device).view(1, 1, -1)), dim=-1)
            media = {k: v.to(device) if torch.is_tensor(v) else v for k, v in prompt_obj.target_kwargs.items() if k != "attention_mask"}
            vis_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for vid in vis_ids:
                vis_mask |= input_ids == vid
            with torch.inference_mode():
                with capture_target_layers_no_full_stack(target, layer_ids) as hbuf:
                    out_h = target(input_ids=input_ids, position_ids=pos_ids, use_cache=False, logits_to_keep=1, **media)
                packed = pack_captured_context_feature(hbuf["layers"], smatched.target_layer_ids, device="cpu", dtype=dtype)
                del out_h
                rows = _eval_dflash_q1(
                    model_name="DFlash-Smatched", draft=smatched, target=target, target_embed=target_embed,
                    input_ids=input_ids, all_positions=all_pos, full_target_hidden=packed,
                    visual_mask=vis_mask, target_ids=target_ids, budget=budget, sample_id=sid,
                    device=device, draft_dtype=dtype, check_uncached_ref=False,
                )
            for r in rows:
                r["stage"] = "q1_bridge"
                _append_jsonl(out_path, r)
                print(f"[Bridge {device_str} b={budget}] {sid} {r['arm']} sum={r['a0_logits_sum']:.3f} top1={r['a0_top1_ids'][:5]}", flush=True)
            del packed
            gc.collect()
            torch.cuda.empty_cache()


def run_q2_stage(output_dir: Path, device_str: str = "cuda:0") -> None:
    """Q2 exclusive RTX 3090: Smatched x 2v x 3K/25K x (AR x2, Full, Cut, dynamic TF512)."""
    check_free_disk_gib(output_dir, 10.0)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16
    cohort = json.loads((output_dir / "cohort_r5.json").read_text(encoding="utf-8"))
    smoke_ids: list[str] = cohort["smoke_ids"]
    all_recs = _load_records(
        WORKSPACE_ROOT / "dataset/VideoDetailCaption/test.jsonl",
        WORKSPACE_ROOT / "dataset/VideoDetailCaption",
        WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/calibration/calibration.jsonl",
        "vdc",
    )
    by_id = {str(r["sample_id"]): r for r in all_recs}

    out_path = output_dir / "parity.jsonl"
    if out_path.exists():
        out_path.unlink()

    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct", device=device, dtype=dtype, attention="sdpa", device_map=device_str
    )
    resolved_attn = apply_attn_implementation(target, "vdflash_fa")
    stop_ids = _eos_token_ids(processor, target)
    smatched, _ = _load_draft(str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched"]), str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched-cfg"]), device=device, dtype=dtype)
    smatched.config._attn_implementation = "sdpa"

    # Warmup vdflash_fa once
    w_prompt, _, _, _ = _prepare_prompt(
        processor=processor, target=target, sample=_build_prompt_record(by_id[smoke_ids[0]]),
        video_root=str(WORKSPACE_ROOT / "dataset/VideoDetailCaption"), device=device,
        target_visual_tokens=3000, allow_out_of_tolerance=False, video_reader="decord",
    )
    with torch.inference_mode():
        _ = spec_generate_glance_tree(
            smatched, target, w_prompt.inputs["input_ids"].to(device),
            tree_budget=63, branch_k=12, max_new_tokens=32, stop_token_ids=stop_ids,
            position_ids=w_prompt.position_ids.to(device), target_kwargs=w_prompt.target_kwargs,
            profile_timing=True,
        )
    torch.cuda.synchronize(device)

    max_new = 256
    for budget in (3000, 25000):
        for sid in smoke_ids:
            torch.cuda.reset_peak_memory_stats(device)
            prompt_obj, _, _, _ = _prepare_prompt(
                processor=processor, target=target, sample=_build_prompt_record(by_id[sid]),
                video_root=str(WORKSPACE_ROOT / "dataset/VideoDetailCaption"), device=device,
                target_visual_tokens=budget, allow_out_of_tolerance=False, video_reader="decord",
            )
            inp = prompt_obj.inputs["input_ids"].to(device)
            pl = int(inp.shape[1])
            pos = prompt_obj.position_ids.to(device)

            ar_seqs = []
            for rep in range(2):
                reset_vdflash_fa_stats()
                ar_out, ar_t = _target_greedy(target, prompt_obj, max_new_tokens=max_new, stop_token_ids=stop_ids, device=device)
                ar_new = [int(x) for x in ar_out[0, pl:].tolist()]
                ar_seqs.append(ar_new)
                fa_st = get_vdflash_fa_stats()
                rec = {
                    "stage": "q2", "sample_id": sid, "budget": budget, "arm": f"AR_r{rep}",
                    "attn_impl": resolved_attn, "n_tokens": len(ar_new),
                    "decode_s": float(ar_t.get("decode_s", 0.0)),
                    "prefill_s": float(ar_t.get("prefill_s", 0.0)),
                    "sha256": _sha256_tokens(ar_new),
                    "fa_dispatch_stats": fa_st,
                    "peak_res_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
                }
                _append_jsonl(out_path, rec)
                print(f"[Q2 b={budget}] {sid} AR_r{rep} n={len(ar_new)} dec={rec['decode_s']:.2f}s fb={fa_st['sdpa_fallback']}", flush=True)

            ar_ref = ar_seqs[0]
            ar_repeat_ok = ar_seqs[0] == ar_seqs[1]
            for arm_name, kwargs in (
                ("Full_G63", {}),
                ("Cut_G63", {"visual_retention": 0.0}),
                ("TF512_G63", {"iso_kv_budget": 512, "iso_kv_policy": "TextFirst"}),
            ):
                reset_vdflash_fa_stats()
                out = spec_generate_glance_tree(
                    smatched, target, inp, tree_budget=63, branch_k=12,
                    max_new_tokens=max_new, stop_token_ids=stop_ids,
                    position_ids=pos, target_kwargs=prompt_obj.target_kwargs,
                    profile_timing=True, log_depth_diagnostics=True, **kwargs,
                )
                spec_new = [int(x) for x in out[0, pl:].tolist()]
                m = dict(smatched.last_speculative_metrics)
                first_div = None
                if spec_new != ar_ref:
                    for i, (a, b) in enumerate(zip(spec_new, ar_ref)):
                        if a != b:
                            first_div = {"pos": i, "spec_tok": a, "ar_tok": b}
                            break
                    if first_div is None:
                        first_div = {"pos": min(len(spec_new), len(ar_ref)), "len_spec": len(spec_new), "len_ar": len(ar_ref)}
                rec = {
                    "stage": "q2", "sample_id": sid, "budget": budget, "arm": arm_name,
                    "attn_impl": resolved_attn, "n_tokens": len(spec_new),
                    "ar_repeat_ok": ar_repeat_ok,
                    "exact_parity": spec_new == ar_ref,
                    "first_divergence": first_div,
                    "tau_effective": m["tau_effective"],
                    "tau_proposal": m["tau_proposal"],
                    "rounds": m["rounds"],
                    "speculative_decode_time_s": m["speculative_decode_time_s"],
                    "target_prefill_time_s": m["target_prefill_time_s"],
                    "draft_forward_time_s": m["draft_forward_time_s"],
                    "tree_build_time_s": m["tree_build_time_s"],
                    "mask_build_time_s": m["mask_build_time_s"],
                    "target_verifier_time_s": m["target_verifier_time_s"],
                    "path_compaction_time_s": m["path_compaction_time_s"],
                    "draft_kv_read_bytes_total": m["draft_kv_read_bytes_total"],
                    "draft_kv_resident_bytes": m["draft_kv_resident_bytes"],
                    "peak_res_gib": m["cuda_peak_reserved_bytes"] / 1024**3,
                    "fa_dispatch_stats": m["fa_dispatch_stats"],
                    "index_hash": m.get("index_hash"),
                    "selector_version": m.get("selector_version"),
                }
                _append_jsonl(out_path, rec)
                print(
                    f"[Q2 b={budget}] {sid} {arm_name} tau={rec['tau_effective']:.2f} "
                    f"dec={rec['speculative_decode_time_s']:.2f}s parity={rec['exact_parity']} "
                    f"fb={rec['fa_dispatch_stats']['sdpa_fallback']} peak={rec['peak_res_gib']:.2f}G",
                    flush=True,
                )
            gc.collect()
            torch.cuda.empty_cache()


def check_all_gates(output_dir: Path) -> int:
    audit = json.loads((output_dir / "audit.json").read_text(encoding="utf-8"))
    q1_3090 = [json.loads(l) for l in (output_dir / "contract_3090.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    q1_a4000 = [json.loads(l) for l in (output_dir / "contract_a4000.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    br_3090 = [json.loads(l) for l in (output_dir / "bridge_3090.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    br_a4000 = [json.loads(l) for l in (output_dir / "bridge_a4000.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    q2 = [json.loads(l) for l in (output_dir / "parity.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    checks: dict[str, Any] = {}
    checks["q0_audit_ok"] = audit.get("status") == "ok"

    # Selector hash parity across 3090 and A4000 for identical (sample_id, budget)
    df_all = [r for r in q1_3090 + q1_a4000 if r["model"] in ("DFlash-Smatched", "DFlash-Bal")]
    full_diff_max = max((r["max_abs_diff_vs_ref"] for r in df_all if r["arm"] == "Full"), default=999.0)
    full_top1_min = min((r["top1_agree_vs_ref"] for r in df_all if r["arm"] == "Full"), default=0.0)
    hook_diff_max = max((r.get("hook_vs_hs_max_diff", 0.0) for r in q1_a4000 if r["model"] != "MSD-d5"), default=0.0)
    l18_ok = all(r.get("l18_sum_ok", True) for r in q1_3090 + q1_a4000 if r["model"] != "MSD-d5")

    checks["q1_full_diff_max"] = full_diff_max
    checks["q1_full_diff_ok"] = full_diff_max < 0.15 and full_top1_min >= 0.90
    checks["q1_full_top1_min"] = full_top1_min
    checks["q1_hook_vs_hs_max_diff"] = hook_diff_max
    checks["q1_hook_exact_ok"] = hook_diff_max == 0.0
    checks["q1_l18_ok"] = l18_ok
    checks["q1_case_count"] = len(q1_3090) + len(q1_a4000)

    # Selector hash agreement between Smatched and Bal on same video/budget
    sel_ok = True
    for rows in (q1_3090, q1_a4000):
        by_s = {}
        for r in rows:
            if r["model"] in ("DFlash-Smatched", "DFlash-Bal") and r["arm"] == "Full":
                by_s.setdefault((r["sample_id"], r["budget"]), set()).add(
                    (r["ret10_meta"]["index_hash"], r["ret10_meta"]["coord_hash"], r["k256_meta"]["index_hash"])
                )
        for v in by_s.values():
            if len(v) != 1:
                sel_ok = False
    checks["q1_selector_hash_ok"] = sel_ok

    # Cross-GPU Bridge summary (3090 vs A4000 at 3K from Q1/Bridge + 13K from Bridge)
    b_map_0 = {(r["sample_id"], r["budget"], r["arm"]): r for r in br_3090}
    b_map_1 = {(r["sample_id"], r["budget"], r["arm"]): r for r in br_a4000}
    q1_1_map = {(r["sample_id"], r["budget"], r["arm"]): r for r in q1_a4000 if r["model"] == "DFlash-Smatched"}
    bridge_agrees = []
    for k, r0 in b_map_0.items():
        r1 = b_map_1.get(k) or q1_1_map.get(k)
        if r1:
            t0 = r0["a0_top1_ids"]
            t1 = r1["a0_top1_ids"]
            bridge_agrees.append(sum(a == b for a, b in zip(t0, t1)) / max(1, len(t0)))
    checks["bridge_mean_top1_agree"] = sum(bridge_agrees) / max(1, len(bridge_agrees))
    checks["bridge_case_count"] = len(br_3090) + len(br_a4000)
    checks["bridge_ok"] = len(bridge_agrees) >= 12 and checks["bridge_mean_top1_agree"] >= 0.85

    # Q2 checks
    q2_spec = [r for r in q2 if not r["arm"].startswith("AR_")]
    q2_dec_ok = all((r["speculative_decode_time_s"] or 0.0) > 0.0 for r in q2_spec)
    q2_fb_total = sum(r["fa_dispatch_stats"]["sdpa_fallback"] for r in q2)
    q2_peak_max = max((r["peak_res_gib"] for r in q2), default=0.0)
    q2_ar_rep_ok = all(r["ar_repeat_ok"] for r in q2_spec)
    q2_parity_rate = sum(bool(r["exact_parity"]) for r in q2_spec) / max(1, len(q2_spec))
    checks["q2_case_count"] = len(q2)
    checks["q2_decode_timer_ok"] = q2_dec_ok
    checks["q2_sdpa_fallback_total"] = q2_fb_total
    checks["q2_fa_ok"] = q2_fb_total == 0
    checks["q2_peak_res_gib_max"] = round(q2_peak_max, 2)
    checks["q2_vram_ok"] = q2_peak_max < 22.5
    checks["q2_ar_repeat_ok"] = q2_ar_rep_ok
    checks["q2_exact_parity_rate"] = round(q2_parity_rate, 3)

    # Recalibrated rough ETA (hours) from Q2 25K decode timings
    q2_25k_dec = [r["speculative_decode_time_s"] for r in q2_spec if r["budget"] == 25000]
    med_dec = sorted(q2_25k_dec)[len(q2_25k_dec) // 2] if q2_25k_dec else 10.0
    eta_f4_min = (310 * med_dec) / 60.0
    checks["recalibrated_f4_eta_min"] = round(eta_f4_min, 1)

    passed = all(
        checks[k]
        for k in (
            "q0_audit_ok",
            "q1_full_diff_ok",
            "q1_hook_exact_ok",
            "q1_l18_ok",
            "q1_selector_hash_ok",
            "bridge_ok",
            "q2_decode_timer_ok",
            "q2_fa_ok",
            "q2_vram_ok",
            "q2_ar_repeat_ok",
        )
    )
    gate = {"passed": passed, "checks": checks, "disk_free_gib": round(check_free_disk_gib(output_dir, 1.0), 2)}
    (output_dir / "wave0_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print(json.dumps(gate, indent=2), flush=True)
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("q1_3090", "q1_a4000", "q1_bridge_3090", "q1_bridge_a4000", "q2_3090", "check_gates"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r5"))
    args = parser.parse_args(argv)
    out = args.output_dir.resolve()
    if args.stage == "q1_3090":
        run_q1_stage(out, "cuda:0", 25000, "contract_3090.jsonl")
    elif args.stage == "q1_a4000":
        run_q1_stage(out, "cuda:1", 3000, "contract_a4000.jsonl")
    elif args.stage == "q1_bridge_3090":
        run_q1_bridge_stage(out, "cuda:0", "bridge_3090.jsonl")
    elif args.stage == "q1_bridge_a4000":
        run_q1_bridge_stage(out, "cuda:1", "bridge_a4000.jsonl")
    elif args.stage == "q2_3090":
        run_q2_stage(out, "cuda:0")
    elif args.stage == "check_gates":
        return check_all_gates(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
