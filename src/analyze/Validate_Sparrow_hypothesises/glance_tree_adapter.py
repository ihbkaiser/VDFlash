"""GLANCE best-first tree decoding adapter for DFlash block-diffusion models.

Runs one parallel DFlash forward pass per round to obtain per-offset marginal
logits, builds a prefix-closed candidate tree via upstream GLANCE
(``externals/GLANCE/glance/tree.py``), verifies the packed tree on the target
in one ancestor-masked pass (compatible with ``vdflash_fa`` and ``sdpa``), and
records ``last_speculative_metrics`` compatible with ``run_visual10_paired_eval``.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
GLANCE_ROOT = WORKSPACE_ROOT / "externals" / "GLANCE"
for _extra in (WORKSPACE_ROOT, SPECFORGE_ROOT, GLANCE_ROOT):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from glance.tree import build_budget_tree, children_of, tree_mask as glance_tree_mask
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    _compact_dynamic_cache,
    _crop_cache,
    _dynamic_cache_bytes,
    _resolve_target_lm_head,
)


def _collect_visual_token_ids(target: torch.nn.Module) -> list[int]:
    visual_ids: set[int] = set()
    for cfg in (getattr(target, "config", None), getattr(getattr(target, "config", None), "text_config", None)):
        if cfg is None:
            continue
        for attr in ("image_token_id", "image_token_index", "video_token_id", "video_token_index"):
            val = getattr(cfg, attr, None)
            if val is not None:
                visual_ids.add(int(val))
    return sorted(visual_ids)


def _build_full_position_ids(
    position_ids: Optional[torch.LongTensor],
    num_input_tokens: int,
    total_slots: int,
    device: torch.device,
) -> torch.LongTensor:
    if position_ids is None:
        return torch.arange(total_slots, device=device, dtype=torch.long).unsqueeze(0)
    pos = position_ids.to(device=device, dtype=torch.long)
    extra = total_slots - num_input_tokens
    if pos.ndim == 2:
        if pos.shape != (1, num_input_tokens):
            raise ValueError(f"2-D position_ids must match [1, {num_input_tokens}], got {tuple(pos.shape)}")
        cont = torch.arange(int(pos[:, -1].item()) + 1, int(pos[:, -1].item()) + 1 + extra, device=device).view(1, -1)
        return torch.cat([pos, cont], dim=1)
    if pos.ndim == 3 and pos.shape[0] == 3:
        if pos.shape[1:] != (1, num_input_tokens):
            raise ValueError(f"3-D position_ids must match [3, 1, {num_input_tokens}], got {tuple(pos.shape)}")
        starts = pos[:, :, -1:] + 1
        offsets = torch.arange(extra, device=device).view(1, 1, -1)
        return torch.cat([pos, starts + offsets], dim=-1)
    raise ValueError(f"Unsupported position_ids shape {tuple(pos.shape)}")


@torch.inference_mode()
def spec_generate_glance_tree(
    draft: torch.nn.Module,
    target: torch.nn.Module,
    input_ids: torch.LongTensor,
    *,
    tree_budget: int,
    branch_k: int = 12,
    depth_cap: Optional[int] = None,
    max_new_tokens: int = 128,
    stop_token_ids: Optional[Sequence[int]] = None,
    temperature: float = 0.0,
    position_ids: Optional[torch.LongTensor] = None,
    target_kwargs: Optional[dict[str, Any]] = None,
    visual_retention: Optional[float] = None,
    visual_keep_k: Optional[int] = None,
    iso_kv_budget: Optional[int] = None,
    iso_kv_policy: Optional[str] = None,
    visual_selector: str = "temporal_spatial",
    zero_visual: bool = False,
    profile_timing: bool = False,
    log_depth_diagnostics: bool = False,
) -> torch.LongTensor:
    """Run one-pass DFlash block drafting with GLANCE best-first budget-N tree verify."""
    if temperature != 0.0:
        raise ValueError("spec_generate_glance_tree currently supports greedy decoding (temperature=0.0) only")
    if zero_visual and (visual_retention is not None or visual_keep_k is not None or iso_kv_budget is not None):
        raise ValueError("Zero keeps all visual positions and cannot be combined with retention/keep_k/iso_kv")
    if sum(x is not None for x in (visual_retention, visual_keep_k, iso_kv_budget)) > 1:
        raise ValueError("Specify at most one of visual_retention, visual_keep_k, or iso_kv_budget")
    if iso_kv_budget is not None and iso_kv_policy is None:
        iso_kv_policy = "TextFirst"
    if int(tree_budget) <= 0:
        raise ValueError(f"tree_budget must be > 0, got {tree_budget}")
    if input_ids.shape[0] != 1:
        raise ValueError("GLANCE tree inference currently supports batch size 1")

    draft.eval()
    target_device = next(target.parameters()).device
    target_dtype = getattr(target, "dtype", None) or next(target.parameters()).dtype
    num_input_tokens = int(input_ids.shape[1])
    max_length = num_input_tokens + int(max_new_tokens)
    block_size = int(draft.block_size)
    stop_set = set(int(x) for x in (stop_token_ids or ()))

    def sync() -> None:
        if profile_timing and target_device.type == "cuda":
            torch.cuda.synchronize(target_device)

    total_started = time.perf_counter()
    output_ids = torch.full(
        (1, max_length + int(tree_budget) + block_size + 8),
        int(draft.mask_token_id),
        dtype=torch.long,
        device=target_device,
    )
    output_ids[:, :num_input_tokens] = input_ids
    full_pos = _build_full_position_ids(position_ids, num_input_tokens, output_ids.shape[1], target_device)

    t_cache = DynamicCache()
    d_cache = DynamicCache()
    target_kv_bytes_peak = 0
    draft_kv_bytes_peak = 0

    embed_fn = getattr(target, "get_input_embeddings", None)
    target_embed = embed_fn() if callable(embed_fn) else target.model.embed_tokens
    lm_head = _resolve_target_lm_head(target)

    def forward_target(**kwargs: Any):
        try:
            return target(**kwargs)
        except TypeError as exc:
            if "logits_to_keep" not in str(exc):
                raise
            kwargs.pop("logits_to_keep", None)
            return target(**kwargs)

    sync()
    prefill_started = time.perf_counter()
    prefill_kwargs = dict(target_kwargs or {})
    prefill_kwargs.update(
        {
            "input_ids": input_ids,
            "position_ids": full_pos[..., :num_input_tokens],
            "past_key_values": t_cache,
            "use_cache": True,
            "logits_to_keep": 1,
            "output_hidden_states": True,
        }
    )
    prefill_out = forward_target(**prefill_kwargs)
    target_kv_bytes_peak = max(target_kv_bytes_peak, _dynamic_cache_bytes(t_cache))
    target_hidden, target_hidden_visual_mask = draft._extract_target_context(
        prefill_out.hidden_states, input_ids, target
    )
    sync()
    target_prefill_time = time.perf_counter() - prefill_started

    from src.train_VLM.fa_backend import get_vdflash_fa_stats, reset_vdflash_fa_stats
    reset_vdflash_fa_stats()

    visual_selection_time = 0.0
    draft_prompt_positions = None
    retained_context_count = num_input_tokens
    visual_context_counts: dict[str, Any] | None = None
    iso_kv_state = None
    if visual_retention is not None or visual_keep_k is not None or iso_kv_budget is not None or zero_visual:
        sync()
        sel_started = time.perf_counter()
        from src.infer.adaptive_visual_retention import (
            build_dynamic_iso_kv_state,
            select_visual_context_indices,
            visual_selection_metadata,
        )

        sorted_visual_ids = _collect_visual_token_ids(target)
        prompt_positions = full_pos[..., :num_input_tokens]
        target_visual_mask = target_hidden_visual_mask
        if target_visual_mask is None:
            target_visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for token_id in sorted_visual_ids:
                target_visual_mask |= input_ids == token_id
        visual_positions_cpu = torch.nonzero(target_visual_mask[0], as_tuple=False).flatten().cpu()
        if zero_visual:
            draft_prompt_positions = torch.arange(num_input_tokens, dtype=torch.long, device=target_device)
            kept_visual_cpu = visual_positions_cpu
        elif iso_kv_budget is not None:
            iso_kv_state = build_dynamic_iso_kv_state(
                context_length=num_input_tokens,
                visual_positions=visual_positions_cpu,
                position_ids=prompt_positions.cpu(),
                iso_budget=int(iso_kv_budget),
                iso_policy=str(iso_kv_policy or "TextFirst"),
            )
            draft_prompt_positions = iso_kv_state["prompt_keep_indices"].to(target_device)
            kept_visual_cpu = iso_kv_state["kept_vis_max"]
        elif visual_keep_k is not None:
            if visual_selector != "temporal_spatial":
                raise ValueError(f"visual_keep_k requires temporal_spatial selector, got {visual_selector}")
            draft_prompt_positions = select_visual_context_indices(
                context_length=num_input_tokens,
                visual_positions=visual_positions_cpu,
                position_ids=prompt_positions.cpu(),
                keep_visual_count=int(visual_keep_k),
            ).to(target_device)
            keep_m = torch.zeros(num_input_tokens, dtype=torch.bool, device=target_device)
            keep_m[draft_prompt_positions] = True
            kept_visual_cpu = torch.nonzero(target_visual_mask[0] & keep_m, as_tuple=False).flatten().cpu()
        elif float(visual_retention) == 0.0:
            context_keep_mask = torch.ones_like(input_ids, dtype=torch.bool)
            for token_id in sorted_visual_ids:
                context_keep_mask &= input_ids != int(token_id)
            draft_prompt_positions = torch.nonzero(context_keep_mask[0], as_tuple=False).flatten()
            kept_visual_cpu = visual_positions_cpu[:0]
        elif float(visual_retention) >= 1.0:
            draft_prompt_positions = torch.arange(num_input_tokens, dtype=torch.long, device=target_device)
            kept_visual_cpu = visual_positions_cpu
        elif visual_selector == "temporal_spatial":
            draft_prompt_positions = select_visual_context_indices(
                context_length=num_input_tokens,
                visual_positions=visual_positions_cpu,
                position_ids=prompt_positions.cpu(),
                retention=float(visual_retention),
            ).to(target_device)
            keep_m = torch.zeros(num_input_tokens, dtype=torch.bool, device=target_device)
            keep_m[draft_prompt_positions] = True
            kept_visual_cpu = torch.nonzero(target_visual_mask[0] & keep_m, as_tuple=False).flatten().cpu()
        else:
            from specforge.algorithms.common.dflash_self_distill import build_visual_context_keep_mask

            context_keep_mask = build_visual_context_keep_mask(
                input_ids,
                prompt_positions,
                visual_token_ids=sorted_visual_ids,
                retention=float(visual_retention),
                selector=visual_selector,
            )
            draft_prompt_positions = torch.nonzero(context_keep_mask[0], as_tuple=False).flatten()
            kept_visual_cpu = torch.nonzero(
                target_visual_mask[0] & context_keep_mask[0], as_tuple=False
            ).flatten().cpu()

        retained_context_count = int(draft_prompt_positions.numel())
        visual_total = int(target_visual_mask.sum().item())
        visual_retained = int(kept_visual_cpu.numel())
        sel_meta = visual_selection_metadata(
            kept_visual_cpu, prompt_positions.cpu(), num_input_tokens
        )
        visual_context_counts = {
            "visual_tokens_total": visual_total,
            "visual_tokens_retained": visual_retained,
            "visual_retention_actual": (visual_retained / visual_total if visual_total else 1.0),
            **sel_meta,
        }
        if zero_visual:
            if not visual_total:
                raise ValueError("Zero requires visual tokens in the draft prompt")
            target_hidden = target_hidden.masked_fill(
                target_visual_mask.to(target_hidden.device).unsqueeze(-1), 0
            )
        else:
            target_hidden = target_hidden.index_select(
                1, draft_prompt_positions.to(target_hidden.device)
            )
        if target_hidden_visual_mask is not None:
            target_hidden_visual_mask = target_hidden_visual_mask.index_select(
                1, draft_prompt_positions.to(target_hidden_visual_mask.device)
            )
        draft_prompt_positions = draft_prompt_positions.to(full_pos.device)
        sync()
        visual_selection_time = time.perf_counter() - sel_started

    sync()
    decode_started = time.perf_counter()
    first_tok = prefill_out.logits[:, -1:, :].argmax(dim=-1)
    output_ids[:, num_input_tokens : num_input_tokens + 1] = first_tok
    prefill_emitted_stop = bool(stop_set and int(first_tok.item()) in stop_set)

    acceptance_lengths: list[int] = []
    accepted_draft_lengths: list[int] = []
    full_accepted_draft_lengths: list[int] = []
    proposal_capacities: list[int] = []
    valid_acceptance_rounds: list[bool] = []
    verify_lens: list[int] = []
    draft_gather_time = 0.0
    draft_forward_time = 0.0
    tree_build_time = 0.0
    mask_build_time = 0.0
    target_verifier_time = 0.0
    path_compaction_time = 0.0
    draft_kv_read_bytes_total = 0
    depth_diagnostics: list[dict[str, Any]] = []
    target_hidden_position_start: int | None = None
    start = num_input_tokens

    while start < max_length and not prefill_emitted_stop:
        if max_length - start <= 1:
            break
        round_start = start
        proposal_capacity = min(block_size - 1, max_length - round_start - 1)
        block_output_ids = output_ids[:, start : start + block_size].clone()
        block_position_ids = full_pos[..., start : start + block_size]
        noise_embedding = target_embed(block_output_ids)

        if draft_prompt_positions is not None and target_hidden_position_start is None:
            draft_context_positions = full_pos[..., :num_input_tokens].index_select(
                -1, draft_prompt_positions
            )
            draft_context_hidden = target_hidden
            draft_context_visual_mask = target_hidden_visual_mask
        elif draft_prompt_positions is not None:
            context_start = int(target_hidden_position_start)
            context_end = context_start + target_hidden.shape[1]
            if context_end != start:
                raise RuntimeError(
                    f"verified target features do not end at next draft anchor: {context_end} != {start}"
                )
            draft_context_positions = full_pos[..., context_start:context_end]
            draft_context_hidden = target_hidden
            draft_context_visual_mask = target_hidden_visual_mask
        else:
            draft_context_positions = None
            draft_context_hidden = target_hidden
            draft_context_visual_mask = target_hidden_visual_mask

        if draft_context_positions is not None:
            draft_position_ids = torch.cat([draft_context_positions, block_position_ids], dim=-1)
        else:
            draft_cache_seen = int(d_cache.get_seq_length())
            draft_position_ids = full_pos[..., draft_cache_seen : start + block_size]

        draft_cache_len_pre = (
            retained_context_count + start - num_input_tokens
            if draft_prompt_positions is not None
            else start
        )
        keep_idx = None
        if iso_kv_state is not None:
            g0 = time.perf_counter()
            from src.infer.adaptive_visual_retention import select_dynamic_iso_kv_indices
            keep_idx, _kv_v, _kv_t = select_dynamic_iso_kv_indices(
                iso_kv_state,
                gen_count=start - num_input_tokens,
                device=target_device,
            )
            draft_gather_time += time.perf_counter() - g0
        active_kv_tokens = int(keep_idx.numel()) if keep_idx is not None else int(draft_cache_len_pre)
        draft_layers = getattr(draft, "layers", ())
        draft_cfg = getattr(draft, "config", None)
        if draft_cfg is not None and len(draft_layers) > 0:
            n_kvh = int(getattr(draft_cfg, "num_key_value_heads", 0))
            hd = int(getattr(draft_cfg, "head_dim", draft_cfg.hidden_size // max(1, draft_cfg.num_attention_heads)))
            draft_kv_read_bytes_total += (
                active_kv_tokens * len(draft_layers) * 2 * n_kvh * hd * int(noise_embedding.element_size())
            )

        sync()
        dt0 = time.perf_counter()
        if keep_idx is not None:
            for layer in draft_layers:
                if getattr(layer, "self_attn", None) is not None:
                    layer.self_attn.context_keep_indices = keep_idx
        try:
            draft_hidden = draft(
                target_hidden=draft_context_hidden,
                visual_token_mask=draft_context_visual_mask,
                noise_embedding=noise_embedding,
                position_ids=draft_position_ids,
                past_key_values=d_cache,
                use_cache=True,
                is_causal=False,
            )
        finally:
            if keep_idx is not None:
                for layer in draft_layers:
                    if getattr(layer, "self_attn", None) is not None:
                        layer.self_attn.context_keep_indices = None
        draft_kv_bytes_peak = max(draft_kv_bytes_peak, _dynamic_cache_bytes(d_cache))
        draft_cache_length = (
            retained_context_count + start - num_input_tokens
            if draft_prompt_positions is not None
            else start
        )
        _crop_cache(d_cache, draft_cache_length)

        d_logits = lm_head(draft_hidden[:, -(block_size - 1) :, :])[0][:proposal_capacity]
        eff_k = min(int(branch_k), int(d_logits.shape[-1]))
        top = torch.topk(F.log_softmax(d_logits.float(), dim=-1), eff_k, dim=-1)
        top_ids_cpu = top.indices.cpu()
        top_vals_cpu = top.values.cpu()
        sync()
        draft_forward_time += time.perf_counter() - dt0

        tb0 = time.perf_counter()
        nodes = build_budget_tree(
            top_ids_cpu, top_vals_cpu, int(tree_budget), eff_k, depth_cap=depth_cap
        )
        node_toks = torch.tensor([n.token for n in nodes], dtype=torch.long, device=target_device)
        node_depths = torch.tensor([n.depth for n in nodes], dtype=torch.long, device=target_device)
        cur_len = 1 + len(nodes)
        verify_lens.append(cur_len)
        tree_build_time += time.perf_counter() - tb0

        mb0 = time.perf_counter()
        v_ids = torch.cat([block_output_ids[:, :1], node_toks.unsqueeze(0)], dim=1)
        v_pos = torch.cat(
            [full_pos[..., start : start + 1], full_pos.index_select(-1, start + node_depths)],
            dim=-1,
        )
        t_mask = glance_tree_mask(start, nodes, target_device, target_dtype)
        sync()
        mask_build_time += time.perf_counter() - mb0

        vt0 = time.perf_counter()
        v_out = forward_target(
            input_ids=v_ids,
            position_ids=v_pos,
            attention_mask=t_mask,
            past_key_values=t_cache,
            cache_position=torch.arange(start, start + cur_len, device=target_device),
            use_cache=True,
            output_hidden_states=True,
        )
        target_kv_bytes_peak = max(target_kv_bytes_peak, _dynamic_cache_bytes(t_cache))
        post = v_out.logits[0].argmax(dim=-1)
        sync()
        target_verifier_time += time.perf_counter() - vt0

        pc0 = time.perf_counter()
        children = children_of(nodes)
        path: list[int] = []
        cursor = -1
        while True:
            tok = int(post[0 if cursor == -1 else cursor + 1].item())
            hit = next((c for c in children.get(cursor, []) if nodes[c].token == tok), None)
            if hit is None:
                bonus = tok
                break
            path.append(hit)
            cursor = hit

        acc_idx = [0] + [i + 1 for i in path]
        acc_t = torch.tensor(acc_idx, dtype=torch.long, device=target_device)
        emitted = len(acc_idx)
        output_ids[:, start : start + emitted] = v_ids.index_select(1, acc_t)
        output_ids[:, start + emitted] = bonus
        _compact_dynamic_cache(t_cache, start, acc_idx)

        acceptance_length = len(path)
        start += emitted
        target_hidden, target_hidden_visual_mask = draft._extract_target_context(
            v_out.hidden_states, v_ids, target
        )
        target_hidden = target_hidden.index_select(1, acc_t)
        if target_hidden_visual_mask is not None:
            target_hidden_visual_mask = target_hidden_visual_mask.index_select(1, acc_t)
        sync()
        path_compaction_time += time.perf_counter() - pc0

        if log_depth_diagnostics:
            npd = [0] * int(proposal_capacity)
            for n in nodes:
                if 1 <= n.depth <= proposal_capacity:
                    npd[n.depth - 1] += 1
            if acceptance_length < proposal_capacity:
                rej_d = int(acceptance_length) + 1
                dl_row = d_logits[rej_d - 1].float()
                rej_rank = int((dl_row > dl_row[bonus]).sum().item())
                in_topk = any(int(x) == bonus for x in top_ids_cpu[rej_d - 1].tolist())
                rej_cause = "in_topk_pruned_by_tree" if in_topk else "out_of_topk"
                vp = v_out.logits[0, 0 if cursor == -1 else cursor + 1].float().softmax(dim=-1)
                top2_v = torch.topk(vp, k=2).values
                v_margin = float((top2_v[0] - top2_v[1]).item())
            else:
                rej_d = None
                rej_rank = None
                rej_cause = "full_block_accepted"
                v_margin = None
            depth_diagnostics.append(
                {
                    "round": len(accepted_draft_lengths),
                    "accepted_depth": int(acceptance_length),
                    "first_reject_depth": rej_d,
                    "verified_nodes": int(cur_len),
                    "nodes_per_depth": npd,
                    "reject_token_draft_rank": rej_rank,
                    "reject_cause": rej_cause,
                    "verifier_margin_at_reject": v_margin,
                    "active_draft_kv_tokens": active_kv_tokens,
                }
            )

        accepted_in_output = min(acceptance_length, proposal_capacity)
        bonus_fits = round_start + accepted_in_output + 1 < max_length
        round_output_end = min(round_start + acceptance_length + 2, max_length)
        round_output = output_ids[0, round_start + 1 : round_output_end]
        emitted_count = int(round_output.numel())
        if stop_set:
            for offset, token_id in enumerate(round_output.tolist()):
                if token_id in stop_set:
                    emitted_count = offset + 1
                    break
        accepted_in_output = min(accepted_in_output, emitted_count)
        effective_in_output = min(accepted_in_output + int(bonus_fits), emitted_count)
        acceptance_lengths.append(effective_in_output)
        accepted_draft_lengths.append(accepted_in_output)
        full_accepted_draft_lengths.append(min(acceptance_length, emitted_count))
        proposal_capacities.append(proposal_capacity)

        emitted_round_tokens = round_output[:emitted_count].tolist()
        round_emitted_stop = bool(stop_set) and any(tok in stop_set for tok in emitted_round_tokens)
        round_reached_limit = round_start + 1 + emitted_count >= max_length
        valid_acceptance_rounds.append(
            proposal_capacity == block_size - 1
            and not round_emitted_stop
            and not round_reached_limit
        )
        target_hidden_position_start = start - emitted
        if stop_set and any(int(x) in stop_set for x in output_ids[0, num_input_tokens : start + 1].tolist()):
            break

    sync()
    speculative_decode_time = time.perf_counter() - decode_started
    output_ids = output_ids[:, :max_length]
    output_ids = output_ids[:, output_ids[0] != int(draft.mask_token_id)]
    if stop_set:
        gen_tail = output_ids[0, num_input_tokens:].tolist()
        for offset, token_id in enumerate(gen_tail):
            if int(token_id) in stop_set:
                output_ids = output_ids[:, : num_input_tokens + offset + 1]
                break

    rounds = len(accepted_draft_lengths)
    draft.last_speculative_metrics = {
        "rounds": rounds,
        "tree_budget": int(tree_budget),
        "branch_k": int(branch_k),
        "depth_cap": int(depth_cap) if depth_cap is not None else None,
        "mean_verify_len": (sum(verify_lens) / len(verify_lens)) if verify_lens else 0.0,
        "accepted_draft_tokens_per_round": accepted_draft_lengths,
        "full_accepted_draft_tokens_per_round": full_accepted_draft_lengths,
        "proposal_capacity_per_round": proposal_capacities,
        "effective_tokens_per_round": acceptance_lengths,
        "valid_acceptance_rounds": valid_acceptance_rounds,
        "tau_proposal": (sum(accepted_draft_lengths) / rounds) if rounds else 0.0,
        "tau_effective": (sum(acceptance_lengths) / rounds) if rounds else 0.0,
        "target_prefill_time_s": target_prefill_time if profile_timing else None,
        "visual_selection_time_s": visual_selection_time,
        "draft_gather_time_s": draft_gather_time if profile_timing else None,
        "draft_forward_time_s": draft_forward_time if profile_timing else None,
        "tree_build_time_s": tree_build_time if profile_timing else None,
        "mask_build_time_s": mask_build_time if profile_timing else None,
        "target_verifier_time_s": target_verifier_time if profile_timing else None,
        "path_compaction_time_s": path_compaction_time if profile_timing else None,
        "speculative_decode_time_s": speculative_decode_time if profile_timing else None,
        "speculative_total_time_s": (time.perf_counter() - total_started) if profile_timing else None,
        "target_kv_bytes_peak": target_kv_bytes_peak,
        "draft_kv_bytes_peak": draft_kv_bytes_peak,
        "draft_kv_resident_bytes": _dynamic_cache_bytes(d_cache),
        "draft_kv_read_bytes_total": int(draft_kv_read_bytes_total),
        "cuda_peak_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(target_device))
            if target_device.type == "cuda"
            else 0
        ),
        "cuda_peak_reserved_bytes": (
            int(torch.cuda.max_memory_reserved(target_device))
            if target_device.type == "cuda"
            else 0
        ),
        "fa_dispatch_stats": get_vdflash_fa_stats(),
        **(
            {"depth_diagnostics": depth_diagnostics}
            if log_depth_diagnostics
            else {}
        ),
        **(visual_context_counts or {}),
    }
    return output_ids
