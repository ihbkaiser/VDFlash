"""Benchmark Group A training-free decoding & visual-selection ideas on Visual-10% DFlash.

Compares on identical GPU, inputs, and Target AR baseline:
  - Base_16: standard Visual-10% (temporal_spatial) + 16-token linear verify
  - TF1_trunc6: Visual-10% + fixed truncated verify (anchor + 5 draft tokens = 6)
  - TF1_conf: Visual-10% + confidence-truncated verify (cum_prob >= 0.03, K in [3, 8])
  - TF2_refine: Visual-10% + 2-step self-conditioned prefix refinement (reuse draft KV)
  - TF3_ddtree_n8: Visual-10% + compact DDTree (budget=8 nodes, 9 verify tokens)
  - TF3_ddtree_n12: Visual-10% + compact DDTree (budget=12 nodes, 13 verify tokens)
  - TF4_query_guided: Query-guided hybrid 10% (5% temporal_spatial + 5% query-sim) + 16-token linear
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
for _root in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from specforge.algorithms.common.dflash_self_distill import (
    build_visual_context_keep_mask,
)
from specforge.modeling.auto import AutoDraftModel
from specforge.modeling.draft.dflash import extract_context_feature
from specforge.training.model_loading import (
    load_draft_config_source,
    warm_start_draft_model,
)
from src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval import (
    _first_divergence,
    build_records_for_dataset,
)
from src.infer.qwen25vl_ddtree import (
    build_ddtree_tree,
    compact_dynamic_cache,
    follow_verified_tree,
)
from src.train_VLM.cache_visual10_selfdistill_features import (
    _atomic_json,
    _load_target_config,
)
from src.train_VLM.evaluate_visual10_selfdistill import (
    _prepare_inputs,
    _stop_token_ids,
    _sync,
)
from src.train_VLM.fa_backend import (
    apply_attn_implementation,
    resolve_attn_implementation,
)
from src.train_VLM.target import Qwen25VLTargetAdapter


def select_query_guided_keep_positions(
    *,
    input_ids: torch.Tensor,
    prompt_positions: torch.Tensor,
    target_hidden_full: torch.Tensor,
    visual_token_ids: list[int],
    retention: float = 0.1,
) -> tuple[torch.Tensor, int, int]:
    """Select K = ceil(retention * N_v) visual tokens: 50% temporal_spatial + 50% query-sim."""

    visual_mask = torch.zeros_like(input_ids[0], dtype=torch.bool)
    for tid in visual_token_ids:
        visual_mask |= input_ids[0] == int(tid)
    visual_positions = torch.nonzero(visual_mask, as_tuple=False).flatten()
    total_visual = int(visual_positions.numel())
    keep_total = min(total_visual, math.ceil(retention * total_visual))
    keep_uniform = max(1, keep_total // 2)
    uniform_fraction = keep_uniform / total_visual

    uniform_mask = build_visual_context_keep_mask(
        input_ids,
        prompt_positions,
        visual_token_ids=visual_token_ids,
        retention=uniform_fraction,
        selector="temporal_spatial",
    )[0]
    uniform_visual = torch.nonzero(uniform_mask & visual_mask, as_tuple=False).flatten()
    # In case ceil(uniform_fraction * N_v) differed by 1
    if uniform_visual.numel() > keep_uniform:
        uniform_visual = uniform_visual[:keep_uniform]

    need_sim = keep_total - int(uniform_visual.numel())
    if need_sim > 0:
        query_vec = F.normalize(target_hidden_full[0, -1, :].float(), dim=-1)
        vis_vecs = F.normalize(
            target_hidden_full[0, visual_positions, :].float(), dim=-1
        )
        scores = torch.mv(vis_vecs, query_vec)
        chosen_set = set(int(x) for x in uniform_visual.tolist())
        # Mask out already-selected uniform positions
        avail_mask = torch.tensor(
            [int(pos) not in chosen_set for pos in visual_positions.tolist()],
            device=scores.device,
            dtype=torch.bool,
        )
        scores = scores.masked_fill(~avail_mask, -1e9)
        _, top_local = torch.topk(scores, k=need_sim)
        sim_visual = visual_positions[top_local]
        selected_visual = torch.cat([uniform_visual, sim_visual], dim=0)
    else:
        selected_visual = uniform_visual

    final_mask = ~visual_mask
    final_mask[selected_visual] = True
    keep_positions = torch.nonzero(final_mask, as_tuple=False).flatten()
    return keep_positions, total_visual, int(selected_visual.numel())


def _run_linear_variant(
    *,
    target: torch.nn.Module,
    draft: torch.nn.Module,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    media: dict[str, Any],
    visual_ids: list[int],
    stop_ids: list[int],
    max_new_tokens: int,
    device: torch.device,
    mode: str,
    verify_horizon: int = 15,
    cum_prob_threshold: float | None = None,
    min_horizon: int = 3,
    max_horizon: int = 8,
    refine_conf_threshold: float = 0.70,
    refine_max_lock: int = 3,
    visual_retention: float = 0.1,
) -> dict[str, Any]:
    """Run Base_16, TF1_trunc6, TF1_conf, TF2_refine, or TF4_query_guided."""

    prompt_len = int(input_ids.shape[1])
    max_len = prompt_len + max_new_tokens
    block_size = int(draft.block_size)
    starts = position_ids[:, :, -1:] + 1
    offsets = torch.arange(max_new_tokens + block_size, device=device).view(1, 1, -1)
    all_pos = torch.cat([position_ids, starts + offsets], dim=-1)

    t_cache = DynamicCache()
    d_cache = DynamicCache()
    target_embed = target.get_input_embeddings()
    lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()
    stop_set = set(stop_ids)

    _sync(device)
    total_t0 = time.perf_counter()

    prefill_t0 = time.perf_counter()
    out = target(
        input_ids=input_ids,
        position_ids=all_pos[..., :prompt_len],
        past_key_values=t_cache,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
        **media,
    )
    _sync(device)
    prefill_s = time.perf_counter() - prefill_t0

    th_full = extract_context_feature(out.hidden_states, draft.target_layer_ids)
    anchor = out.logits[:, -1:, :].argmax(dim=-1)

    _sync(device)
    sel_t0 = time.perf_counter()
    if mode == "query_guided":
        keep_pos, vis_total, vis_ret = select_query_guided_keep_positions(
            input_ids=input_ids,
            prompt_positions=all_pos[..., :prompt_len],
            target_hidden_full=th_full,
            visual_token_ids=visual_ids,
            retention=0.1,
        )
    else:
        keep_mask = build_visual_context_keep_mask(
            input_ids,
            all_pos[..., :prompt_len],
            visual_token_ids=visual_ids,
            retention=visual_retention,
            selector="temporal_spatial",
        )
        keep_pos = torch.nonzero(keep_mask[0], as_tuple=False).flatten()
        vis_mask = torch.zeros_like(input_ids[0], dtype=torch.bool)
        for tid in visual_ids:
            vis_mask |= input_ids[0] == tid
        vis_total = int(vis_mask.sum().item())
        vis_ret = int((vis_mask & keep_mask[0]).sum().item())
    _sync(device)
    sel_s = time.perf_counter() - sel_t0

    retained_cnt = int(keep_pos.numel())
    th = th_full.index_select(1, keep_pos)
    prompt_keep_pos = all_pos[..., :prompt_len].index_select(-1, keep_pos)

    output_ids = torch.full(
        (1, max_len + block_size), draft.mask_token_id, dtype=torch.long, device=device
    )
    output_ids[:, :prompt_len] = input_ids
    output_ids[:, prompt_len : prompt_len + 1] = anchor

    start = prompt_len
    th_start = None
    draft_s = 0.0
    verify_s = 0.0
    acc_list: list[int] = []
    eff_list: list[int] = []
    verify_lens: list[int] = []
    refine_triggered = 0

    while start < max_len:
        if max_len - start <= 1:
            break
        round_start = start
        cap = min(block_size - 1, max_len - round_start - 1)
        block_ids = output_ids[:, start : start + block_size].clone()
        block_pos = all_pos[..., start : start + block_size]
        noise = target_embed(block_ids)

        if th_start is None:
            ctx_pos = prompt_keep_pos
        else:
            ctx_pos = all_pos[..., th_start:start]
        d_pos = torch.cat([ctx_pos, block_pos], dim=-1)

        _sync(device)
        d_t0 = time.perf_counter()
        dh = draft(
            target_hidden=th,
            noise_embedding=noise,
            position_ids=d_pos,
            past_key_values=d_cache,
            use_cache=True,
            is_causal=False,
        )
        d_cache_len = retained_cnt + start - prompt_len
        d_cache.crop(d_cache_len)
        d_logits = lm_head(dh[:, -(block_size - 1) :, :])
        probs_1 = F.softmax(d_logits[0].float(), dim=-1)
        top_probs_1, draft_tokens = probs_1.max(dim=-1)

        if mode == "refine":
            # Lock contiguous prefix 1..m with prob >= refine_conf_threshold
            lock_m = 0
            for k in range(min(refine_max_lock, block_size - 1)):
                if float(top_probs_1[k].item()) >= refine_conf_threshold:
                    lock_m += 1
                else:
                    break
            if lock_m >= 1:
                refine_triggered += 1
                block_ids_2 = block_ids.clone()
                block_ids_2[0, 1 : 1 + lock_m] = draft_tokens[:lock_m]
                noise_2 = target_embed(block_ids_2)
                empty_ctx = torch.empty(
                    1, 0, th.shape[-1], device=device, dtype=th.dtype
                )
                dh_2 = draft(
                    target_hidden=empty_ctx,
                    noise_embedding=noise_2,
                    position_ids=block_pos,
                    past_key_values=d_cache,
                    use_cache=True,
                    is_causal=False,
                )
                d_cache.crop(d_cache_len)
                d_logits_2 = lm_head(dh_2[:, -(block_size - 1) :, :])
                tokens_2 = d_logits_2[0].argmax(dim=-1)
                draft_tokens = torch.cat([draft_tokens[:lock_m], tokens_2[lock_m:]], dim=0)
                probs_1 = F.softmax(d_logits_2[0].float(), dim=-1)
                top_probs_1, _ = probs_1.max(dim=-1)

        block_ids[0, 1:] = draft_tokens
        if cum_prob_threshold is not None:
            cum = torch.cumprod(top_probs_1, dim=0)
            keep_h = int((cum >= cum_prob_threshold).sum().item())
            horizon_used = max(min_horizon, min(max_horizon, keep_h))
        else:
            horizon_used = verify_horizon
        horizon_used = min(horizon_used, cap)
        verify_len = 1 + horizon_used
        verify_lens.append(verify_len)
        _sync(device)
        draft_s += time.perf_counter() - d_t0

        v_ids = block_ids[:, :verify_len]
        v_pos = block_pos[..., :verify_len]

        _sync(device)
        v_t0 = time.perf_counter()
        v_out = target(
            input_ids=v_ids,
            position_ids=v_pos,
            past_key_values=t_cache,
            use_cache=True,
            output_hidden_states=True,
        )
        _sync(device)
        verify_s += time.perf_counter() - v_t0

        post = v_out.logits.argmax(dim=-1)
        acc_len = int((v_ids[:, 1:] == post[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item())
        output_ids[:, start : start + acc_len + 1] = v_ids[:, : acc_len + 1]
        output_ids[:, start + acc_len + 1] = post[:, acc_len]
        start += acc_len + 1
        t_cache.crop(start)
        th = extract_context_feature(v_out.hidden_states, draft.target_layer_ids)[
            :, : acc_len + 1, :
        ]
        th_start = start - (acc_len + 1)

        acc_in_out = min(acc_len, cap)
        bonus_fits = round_start + acc_in_out + 1 < max_len
        acc_list.append(acc_in_out)
        eff_list.append(acc_in_out + int(bonus_fits))
        if any(int(x) in stop_set for x in output_ids[0, prompt_len:start+1].tolist()):
            break

    _sync(device)
    total_s = time.perf_counter() - total_t0
    gen_ids = output_ids[:, prompt_len:max_len]
    gen_ids = gen_ids[:, gen_ids[0] != draft.mask_token_id]
    out_list = [int(x) for x in gen_ids[0].tolist()]
    for i, tid in enumerate(out_list):
        if tid in stop_set:
            out_list = out_list[: i + 1]
            break

    rounds = len(acc_list)
    return {
        "output_ids": out_list,
        "rounds": rounds,
        "tau_proposal": sum(acc_list) / rounds if rounds else 0.0,
        "tau_effective": sum(eff_list) / rounds if rounds else 0.0,
        "total_time_s": total_s,
        "prefill_time_s": prefill_s,
        "selection_time_s": sel_s,
        "draft_time_s": draft_s,
        "verify_time_s": verify_s,
        "verify_len_mean": sum(verify_lens) / len(verify_lens) if verify_lens else 0.0,
        "refine_triggered": refine_triggered,
        "visual_tokens_total": vis_total,
        "visual_tokens_retained": vis_ret,
    }


def _run_ddtree_variant(
    *,
    target: torch.nn.Module,
    draft: torch.nn.Module,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    media: dict[str, Any],
    visual_ids: list[int],
    stop_ids: list[int],
    max_new_tokens: int,
    device: torch.device,
    tree_budget: int,
    visual_retention: float = 0.1,
) -> dict[str, Any]:
    """Run Visual-10% + Compact Best-First DDTree verification."""

    prompt_len = int(input_ids.shape[1])
    max_len = prompt_len + max_new_tokens
    block_size = int(draft.block_size)
    starts = position_ids[:, :, -1:] + 1
    offsets = torch.arange(max_new_tokens + block_size + tree_budget, device=device).view(1, 1, -1)
    all_pos = torch.cat([position_ids, starts + offsets], dim=-1)

    t_cache = DynamicCache()
    d_cache = DynamicCache()
    target_embed = target.get_input_embeddings()
    lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()
    stop_set = set(stop_ids)
    target_dtype = getattr(target, "dtype", torch.bfloat16)

    _sync(device)
    total_t0 = time.perf_counter()

    prefill_t0 = time.perf_counter()
    out = target(
        input_ids=input_ids,
        position_ids=all_pos[..., :prompt_len],
        past_key_values=t_cache,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
        **media,
    )
    _sync(device)
    prefill_s = time.perf_counter() - prefill_t0

    th_full = extract_context_feature(out.hidden_states, draft.target_layer_ids)
    anchor = out.logits[:, -1:, :].argmax(dim=-1)

    _sync(device)
    sel_t0 = time.perf_counter()
    keep_mask = build_visual_context_keep_mask(
        input_ids,
        all_pos[..., :prompt_len],
        visual_token_ids=visual_ids,
        retention=visual_retention,
        selector="temporal_spatial",
    )
    keep_pos = torch.nonzero(keep_mask[0], as_tuple=False).flatten()
    _sync(device)
    sel_s = time.perf_counter() - sel_t0

    retained_cnt = int(keep_pos.numel())
    th = th_full.index_select(1, keep_pos)
    prompt_keep_pos = all_pos[..., :prompt_len].index_select(-1, keep_pos)

    output_ids = torch.full(
        (1, max_len + tree_budget + block_size),
        draft.mask_token_id,
        dtype=torch.long,
        device=device,
    )
    output_ids[:, :prompt_len] = input_ids
    output_ids[:, prompt_len : prompt_len + 1] = anchor

    start = prompt_len
    th_start = None
    draft_s = 0.0
    verify_s = 0.0
    acc_list: list[int] = []
    eff_list: list[int] = []
    verify_lens: list[int] = []

    while start < max_len:
        if max_len - start <= 1:
            break
        round_start = start
        cap = min(block_size - 1, max_len - round_start - 1)
        block_ids = output_ids[:, start : start + block_size].clone()
        block_pos = all_pos[..., start : start + block_size]
        noise = target_embed(block_ids)

        if th_start is None:
            ctx_pos = prompt_keep_pos
        else:
            ctx_pos = all_pos[..., th_start:start]
        d_pos = torch.cat([ctx_pos, block_pos], dim=-1)

        _sync(device)
        d_t0 = time.perf_counter()
        dh = draft(
            target_hidden=th,
            noise_embedding=noise,
            position_ids=d_pos,
            past_key_values=d_cache,
            use_cache=True,
            is_causal=False,
        )
        d_cache.crop(retained_cnt + start - prompt_len)
        d_logits = lm_head(dh[:, -(block_size - 1) :, :])[0]
        # Limit horizon to remaining capacity
        node_toks_cpu, node_depths_cpu, _parents, child_maps, vis = build_ddtree_tree(
            d_logits[:cap], tree_budget
        )
        node_toks = node_toks_cpu.to(device=device)
        node_depths = node_depths_cpu.to(device=device)
        cur_len = 1 + int(node_toks.numel())
        verify_lens.append(cur_len)

        v_ids = torch.cat([block_ids[:, :1], node_toks.unsqueeze(0)], dim=1)
        v_pos = torch.cat(
            [all_pos[..., start : start + 1], all_pos.index_select(-1, start + node_depths)],
            dim=-1,
        )
        tree_mask = torch.full(
            (1, 1, cur_len, start + cur_len),
            torch.finfo(target_dtype).min,
            dtype=target_dtype,
            device=device,
        )
        tree_mask[..., :start] = 0
        tree_mask[..., start : start + cur_len].masked_fill_(
            vis.to(device=device).view(1, 1, cur_len, cur_len), 0
        )
        _sync(device)
        draft_s += time.perf_counter() - d_t0

        _sync(device)
        v_t0 = time.perf_counter()
        v_out = target(
            input_ids=v_ids,
            position_ids=v_pos,
            attention_mask=tree_mask,
            past_key_values=t_cache,
            cache_position=torch.arange(start, start + cur_len, device=device),
            use_cache=True,
            output_hidden_states=True,
        )
        _sync(device)
        verify_s += time.perf_counter() - v_t0

        post = v_out.logits.argmax(dim=-1)
        acc_idx, nxt = follow_verified_tree(child_maps, post)
        acc_t = torch.tensor(acc_idx, dtype=torch.long, device=device)
        emitted = len(acc_idx)
        output_ids[:, start : start + emitted] = v_ids.index_select(1, acc_t)
        output_ids[:, start + emitted] = int(nxt)
        compact_dynamic_cache(t_cache, start, acc_idx)
        th = extract_context_feature(v_out.hidden_states, draft.target_layer_ids).index_select(
            1, acc_t
        )
        th_start = start
        start += emitted

        acc_proposals = min(emitted - 1, cap)
        bonus_fits = round_start + acc_proposals + 1 < max_len
        acc_list.append(acc_proposals)
        eff_list.append(acc_proposals + int(bonus_fits))
        if any(int(x) in stop_set for x in output_ids[0, prompt_len:start+1].tolist()):
            break

    _sync(device)
    total_s = time.perf_counter() - total_t0
    gen_ids = output_ids[:, prompt_len:max_len]
    gen_ids = gen_ids[:, gen_ids[0] != draft.mask_token_id]
    out_list = [int(x) for x in gen_ids[0].tolist()]
    for i, tid in enumerate(out_list):
        if tid in stop_set:
            out_list = out_list[: i + 1]
            break

    rounds = len(acc_list)
    return {
        "output_ids": out_list,
        "rounds": rounds,
        "tau_proposal": sum(acc_list) / rounds if rounds else 0.0,
        "tau_effective": sum(eff_list) / rounds if rounds else 0.0,
        "total_time_s": total_s,
        "prefill_time_s": prefill_s,
        "selection_time_s": sel_s,
        "draft_time_s": draft_s,
        "verify_time_s": verify_s,
        "verify_len_mean": sum(verify_lens) / len(verify_lens) if verify_lens else 0.0,
        "refine_triggered": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--draft-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("dataset/VideoDetailCaption/test.jsonl"))
    parser.add_argument("--calibration", type=Path, default=Path("results/adaptive_retention_collection_20261120/calibration/calibration.jsonl"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--warmup-samples", type=int, default=1)
    parser.add_argument("--f0-checkpoint", type=Path, default=None, help="Optional Phase 2 F0 checkpoint for paired normal DFlash comparison")
    parser.add_argument("--only-f0-compare", action="store_true", help="Run compact 4-arm paired comparison against normal F0 DFlash")
    parser.add_argument("--attn-implementation", choices=("sdpa", "vdflash_fa", "flash_attention_2"), default="sdpa")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    records = build_records_for_dataset(
        dataset="vdc",
        manifest=args.manifest,
        calibration=args.calibration,
        budget=args.budget,
        limit=args.limit,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples_jsonl = args.output_dir / "samples.jsonl"

    if args.only_f0_compare:
        if args.f0_checkpoint is None:
            raise ValueError("--only-f0-compare requires --f0-checkpoint")
        arm_names = ["F0_Normal", "F0_DDTree_N12", "Base_16", "TF3_ddtree_n12"]
    else:
        arm_names = [
            "Base_16",
            "TF1_trunc6",
            "TF1_conf",
            "TF2_refine",
            "TF3_ddtree_n8",
            "TF3_ddtree_n12",
            "TF4_query_guided",
        ]
        if args.f0_checkpoint is not None:
            arm_names = ["F0_Normal"] + arm_names
    completed: set[str] = set()
    if samples_jsonl.exists():
        for line in samples_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    row = json.loads(line)
                    if all(a in row.get("arms", {}) for a in arm_names):
                        completed.add(str(row["id"]))
                except json.JSONDecodeError:
                    pass

    target_config = _load_target_config(args.target_config)
    device = torch.device(args.device)
    dtype = torch.bfloat16
    adapter = Qwen25VLTargetAdapter.from_pretrained(target_config, device=device, dtype=dtype)
    adapter.freeze()
    attn_impl = apply_attn_implementation(adapter.model, args.attn_implementation)
    visual_ids = sorted(set().union(*adapter.visual_token_ids))
    stop_ids = _stop_token_ids(adapter.processor.tokenizer)

    draft_cfg = load_draft_config_source(str(args.draft_config.resolve()))
    draft_cfg._attn_implementation = attn_impl
    draft = AutoDraftModel.from_config(draft_cfg, torch_dtype=dtype)
    warm_start_draft_model(
        draft,
        str(args.checkpoint.resolve()),
        draft_config=draft_cfg,
        strategy="dflash",
        warm_start_mode="strict",
    )
    draft.to(device=device, dtype=dtype).eval()
    apply_attn_implementation(draft, attn_impl)

    f0_draft = None
    if args.f0_checkpoint is not None:
        f0_draft = AutoDraftModel.from_config(draft_cfg, torch_dtype=dtype)
        warm_start_draft_model(
            f0_draft,
            str(args.f0_checkpoint.resolve()),
            draft_config=draft_cfg,
            strategy="dflash",
            warm_start_mode="strict",
        )
        f0_draft.to(device=device, dtype=dtype).eval()
        apply_attn_implementation(f0_draft, attn_impl)
    print(f"[attn] target={attn_impl} draft={attn_impl}", flush=True)

    def eval_one(rec: dict[str, Any], max_toks: int) -> dict[str, Any]:
        input_ids, attention_mask, position_ids, media = _prepare_inputs(adapter, rec)
        prompt_len = int(input_ids.shape[1])
        with torch.inference_mode():
            _sync(device)
            t0 = time.perf_counter()
            ar_out = adapter.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **media,
                max_new_tokens=max_toks,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                use_cache=True,
                **({"eos_token_id": stop_ids} if stop_ids else {}),
            )
            _sync(device)
            ar_s = time.perf_counter() - t0
            ar_ids = [int(x) for x in ar_out[0, prompt_len:].tolist()]

            common = dict(
                target=adapter.model,
                draft=draft,
                input_ids=input_ids,
                position_ids=position_ids,
                media=media,
                visual_ids=visual_ids,
                stop_ids=stop_ids,
                max_new_tokens=max_toks,
                device=device,
            )
            if args.only_f0_compare:
                assert f0_draft is not None
                common_f0 = {**common, "draft": f0_draft}
                res = {
                    "F0_Normal": _run_linear_variant(**common_f0, mode="base", verify_horizon=15, visual_retention=1.0),
                    "F0_DDTree_N12": _run_ddtree_variant(**common_f0, tree_budget=12, visual_retention=1.0),
                    "Base_16": _run_linear_variant(**common, mode="base", verify_horizon=15, visual_retention=0.1),
                    "TF3_ddtree_n12": _run_ddtree_variant(**common, tree_budget=12, visual_retention=0.1),
                }
            else:
                res = {}
                if f0_draft is not None:
                    res["F0_Normal"] = _run_linear_variant(**{**common, "draft": f0_draft}, mode="base", verify_horizon=15, visual_retention=1.0)
                res.update(
                    {
                        "Base_16": _run_linear_variant(**common, mode="base", verify_horizon=15),
                        "TF1_trunc6": _run_linear_variant(**common, mode="base", verify_horizon=5),
                        "TF1_conf": _run_linear_variant(**common, mode="base", cum_prob_threshold=0.03, min_horizon=3, max_horizon=8),
                        "TF2_refine": _run_linear_variant(**common, mode="refine", verify_horizon=15, refine_conf_threshold=0.70, refine_max_lock=3),
                        "TF3_ddtree_n8": _run_ddtree_variant(**common, tree_budget=8),
                        "TF3_ddtree_n12": _run_ddtree_variant(**common, tree_budget=12),
                        "TF4_query_guided": _run_linear_variant(**common, mode="query_guided", verify_horizon=15),
                    }
                )
        arms_out: dict[str, Any] = {}
        for name, r in res.items():
            o_ids = r.pop("output_ids")
            parity = o_ids == ar_ids
            arms_out[name] = {
                **r,
                "parity": parity,
                "first_divergence_pos": None if parity else _first_divergence(ar_ids, o_ids),
                "output_tokens": len(o_ids),
            }
        return {
            "id": rec["id"],
            "sample_id": rec["sample_id"],
            "visual_budget": args.budget,
            "target_generate_time_s": ar_s,
            "target_output_tokens": len(ar_ids),
            "arms": arms_out,
        }

    for wrec in records[: args.warmup_samples]:
        eval_one(wrec, min(args.max_new_tokens, 16))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    remaining = [r for r in records if str(r["id"]) not in completed]
    print(f"[Group A TF ideas budget={args.budget} device={args.device}] total={len(records)} rem={len(remaining)}", flush=True)
    with samples_jsonl.open("a", encoding="utf-8") as w:
        for idx, rec in enumerate(remaining, 1):
            t0 = time.perf_counter()
            row = eval_one(rec, args.max_new_tokens)
            w.write(json.dumps(row, ensure_ascii=False) + "\n")
            w.flush()
            dt = time.perf_counter() - t0
            summary_line = " ".join(
                f"{a}:{row['arms'][a]['tau_effective']:.2f}/{row['arms'][a]['total_time_s']:.2f}s"
                for a in arm_names
            )
            print(f"[{idx}/{len(remaining)}] {rec['id']} AR={row['target_generate_time_s']:.2f}s {summary_line} ({dt:.1f}s)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
