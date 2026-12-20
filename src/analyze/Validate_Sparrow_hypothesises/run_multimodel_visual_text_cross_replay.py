"""Run multi-model Visual x Text cross-retention replay over locked 256-token VDC50 trajectories."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from specforge.modeling.draft.dflash import extract_context_feature
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    _capture_target_hidden_layers,
    _crop_cache,
    _jsd_bits_from_logits,
    load_diagnostic_draft_adapter,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_experiments import (
    _prepare_prompt,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay import (
    _build_prompt_record,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_h21_h31 import _load_records
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.adaptive_visual_retention import select_visual_context_indices
from src.infer.qwen25vl_dflash_compare import (
    _load_draft,
    _load_target,
    _resolve_dtype,
    _sha256_tokens,
)


VISUAL_LEVELS_FULL: tuple[tuple[str, float], ...] = (
    ("V_100", 1.00),
    ("V_50", 0.50),
    ("V_25", 0.25),
    ("V_10", 0.10),
    ("V_05", 0.05),
    ("V_02", 0.02),
    ("V_01", 0.01),
    ("V_00", 0.00),
)

VISUAL_LEVELS_CORE: tuple[tuple[str, float], ...] = (
    ("V_100", 1.00),
    ("V_50", 0.50),
    ("V_25", 0.25),
    ("V_10", 0.10),
    ("V_05", 0.05),
    ("V_01", 0.01),
    ("V_00", 0.00),
)

TEXT_LEVELS_FULL: tuple[str, ...] = (
    "T_P100",
    "T_P75",
    "T_P50",
    "T_P25",
    "T_P10",
    "T_P05",
    "T_R128",
    "T_R64",
    "T_R32",
    "T_R16",
    "T_R8",
    "T_R0",
    "T_NOPROMPT_FULLGEN",
    "T_NOPROMPT_R64",
    "T_SINK16_R16",
    "T_UNIFORM32",
    "T_RANDOM32",
)

TEXT_LEVELS_CORE: tuple[str, ...] = (
    "T_P100",
    "T_P75",
    "T_P50",
    "T_P25",
    "T_P10",
    "T_R64",
    "T_R16",
    "T_R0",
    "T_NOPROMPT_FULLGEN",
)

TOKEN_ROLE_CORE_VISUAL = {"V_100", "V_25", "V_10", "V_01", "V_00"}
TOKEN_ROLE_CORE_TEXT = {"T_P100", "T_P50", "T_P10", "T_R64", "T_R16"}

ISO_KV_BUDGETS: tuple[int, ...] = (256, 512, 1024)
ISO_KV_POLICIES: tuple[str, ...] = ("TextFirst", "Balanced", "VisualHeavy", "TextOnly")


def check_free_disk_gib(path: Path, min_free_gib: float) -> float:
    usage = shutil.disk_usage(str(path))
    free_gib = usage.free / (1024**3)
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Insufficient disk space at {path}: {free_gib:.2f} GiB free < {min_free_gib:.2f} GiB"
        )
    return free_gib


def partition_prompt_context_indices(
    visual_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split prompt positions [0..prompt_len-1] into visual and prompt_text indices."""
    if visual_mask.ndim == 2:
        vmask = visual_mask[0]
    else:
        vmask = visual_mask
    visual_idx = torch.nonzero(vmask, as_tuple=False).flatten().to(dtype=torch.long)
    prompt_text_idx = torch.nonzero(~vmask, as_tuple=False).flatten().to(dtype=torch.long)
    return visual_idx, prompt_text_idx


def select_text_context_indices(
    *,
    prompt_text_idx: torch.Tensor,
    gen_text_idx: torch.Tensor,
    policy: str,
    seed: int = 20261218,
) -> torch.Tensor:
    """Select retained text indices according to percentage, window, or ablation policy."""
    p_len = int(prompt_text_idx.numel())
    g_len = int(gen_text_idx.numel())
    all_txt = torch.cat((prompt_text_idx, gen_text_idx), dim=0)

    if policy in ("T_P100", "T_FULL"):
        return all_txt
    if policy.startswith("T_P"):
        pct = float(policy[3:]) / 100.0
        n_keep = max(1, round(int(all_txt.numel()) * pct))
        return all_txt[-n_keep:]
    if policy == "T_RANDOM32":
        if g_len <= 32:
            kept_gen = gen_text_idx
        else:
            rng = random.Random(seed + g_len)
            chosen = sorted(rng.sample(range(g_len), 32))
            kept_gen = gen_text_idx.index_select(
                0, torch.tensor(chosen, dtype=torch.long, device=gen_text_idx.device)
            )
        return torch.cat((prompt_text_idx, kept_gen), dim=0)
    if policy.startswith("T_R") and policy[3:].isdigit():
        k = int(policy[3:])
        kept_gen = gen_text_idx[-k:] if (k > 0 and g_len > 0) else gen_text_idx[:0]
        return torch.cat((prompt_text_idx, kept_gen), dim=0)
    if policy == "T_NOPROMPT_FULLGEN":
        kept_prompt = prompt_text_idx[-2:] if p_len >= 2 else prompt_text_idx
        return torch.cat((kept_prompt, gen_text_idx), dim=0)
    if policy == "T_NOPROMPT_R64":
        kept_prompt = prompt_text_idx[-2:] if p_len >= 2 else prompt_text_idx
        kept_gen = gen_text_idx[-64:] if g_len > 0 else gen_text_idx[:0]
        return torch.cat((kept_prompt, kept_gen), dim=0)
    if policy == "T_SINK16_R16":
        if g_len <= 32:
            kept_gen = gen_text_idx
        else:
            kept_gen = torch.cat((gen_text_idx[:16], gen_text_idx[-16:]), dim=0)
        return torch.cat((prompt_text_idx, kept_gen), dim=0)
    if policy == "T_UNIFORM32":
        if g_len <= 32:
            kept_gen = gen_text_idx
        else:
            step_idx = torch.linspace(0, g_len - 1, steps=32, device=gen_text_idx.device).long()
            kept_gen = gen_text_idx.index_select(0, step_idx.unique(sorted=True))
        return torch.cat((prompt_text_idx, kept_gen), dim=0)
    raise ValueError(f"Unsupported text policy: {policy}")


def build_iso_kv_context_indices(
    *,
    prompt_len: int,
    visual_idx: torch.Tensor,
    prompt_text_idx: torch.Tensor,
    gen_text_idx: torch.Tensor,
    position_ids: torch.Tensor,
    budget: int,
    policy: str,
) -> tuple[torch.Tensor, int, int]:
    """Build context indices obeying len(indices) <= budget."""
    if policy == "TextFirst":
        text_idx = torch.cat((prompt_text_idx, gen_text_idx), dim=0)
        if int(text_idx.numel()) > budget:
            text_idx = text_idx[-budget:]
        rem_vis = max(0, budget - int(text_idx.numel()))
    elif policy == "Balanced":
        kept_gen = gen_text_idx[-32:] if int(gen_text_idx.numel()) > 0 else gen_text_idx[:0]
        text_idx = torch.cat((prompt_text_idx, kept_gen), dim=0)
        if int(text_idx.numel()) > budget:
            text_idx = text_idx[-budget:]
        rem_vis = max(0, budget - int(text_idx.numel()))
    elif policy == "VisualHeavy":
        kept_gen = gen_text_idx[-8:] if int(gen_text_idx.numel()) > 0 else gen_text_idx[:0]
        text_idx = torch.cat((prompt_text_idx, kept_gen), dim=0)
        if int(text_idx.numel()) > budget:
            text_idx = text_idx[-budget:]
        rem_vis = max(0, budget - int(text_idx.numel()))
    elif policy == "TextOnly":
        text_idx = torch.cat((prompt_text_idx, gen_text_idx), dim=0)
        if int(text_idx.numel()) > budget:
            text_idx = text_idx[-budget:]
        rem_vis = 0
    else:
        raise ValueError(f"Unsupported Iso-KV policy: {policy}")

    if rem_vis > 0 and int(visual_idx.numel()) > 0:
        selected_prompt = select_visual_context_indices(
            context_length=prompt_len,
            visual_positions=visual_idx.cpu(),
            position_ids=position_ids[..., :prompt_len].cpu(),
            keep_visual_count=int(rem_vis),
        )
        vis_set = set(int(x) for x in visual_idx.tolist())
        kept_vis_list = [int(x) for x in selected_prompt.tolist() if int(x) in vis_set]
        vis_kept = torch.tensor(kept_vis_list, dtype=torch.long, device=visual_idx.device)
    else:
        vis_kept = visual_idx[:0]

    combined = torch.cat((vis_kept, text_idx), dim=0).sort().values
    return combined, int(vis_kept.numel()), int(text_idx.numel())


def build_visual_text_grid(mode: str = "full") -> list[tuple[str, float, str]]:
    """Return list of (vis_name, vis_retention, text_name) pairs."""
    vis_levels = VISUAL_LEVELS_FULL if mode == "full" else VISUAL_LEVELS_CORE
    txt_levels = TEXT_LEVELS_FULL if mode == "full" else TEXT_LEVELS_CORE
    grid: list[tuple[str, float, str]] = []
    for v_name, v_ret in vis_levels:
        for t_name in txt_levels:
            grid.append((v_name, v_ret, t_name))
    return grid


def load_locked_trajectories(
    pairs_dir: Path,
    *,
    key_mode: str = "legacy",
    verify_sha256: bool = True,
) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Index locked Target greedy trajectories with SHA256 and collision checks.

    ``key_mode="legacy"`` keys by ``(sample_id, budget)`` for backward
    compatibility. ``key_mode="strict"`` requires and keys by
    ``(sample_id, budget, layout_id, target_id)`` to prevent A1b collisions.
    """
    if key_mode not in ("legacy", "strict"):
        raise ValueError(f"Unsupported key_mode: {key_mode}")
    index: dict[tuple[Any, ...], dict[str, Any]] = {}
    for path in sorted(pairs_dir.glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            first_line = handle.readline()
            if not first_line.strip():
                continue
            meta = json.loads(first_line)
            if meta.get("record_type") != "pair_meta":
                continue
            sid = str(meta["sample_id"])
            budget = int(meta["target_visual_tokens"])
            target_ids = [int(x) for x in meta["target_greedy_ids"]]
            sha_expected = str(meta["target_greedy_ids_sha256"])
            if verify_sha256:
                sha_actual = _sha256_tokens(target_ids)
                if sha_actual != sha_expected:
                    raise ValueError(
                        f"Trajectory SHA256 mismatch in {path}: {sha_actual} != {sha_expected}"
                    )
            layout_id = str(meta.get("layout_id", ""))
            target_id = str(meta.get("target_id", meta.get("target_model", "")))
            if key_mode == "strict":
                if not layout_id or not target_id:
                    raise ValueError(
                        f"Strict trajectory key requires layout_id and target_id in {path}"
                    )
                key: tuple[Any, ...] = (sid, budget, layout_id, target_id)
            else:
                key = (sid, budget)
            if key in index:
                raise ValueError(f"Duplicate trajectory key {key} found in {path} (already in {index[key]['path']})")
            index[key] = {
                "path": path,
                "sample_id": sid,
                "budget": budget,
                "layout_id": layout_id,
                "target_id": target_id,
                "target_greedy_ids": target_ids,
                "target_greedy_ids_sha256": sha_expected,
                "prompt_length": int(meta["prompt_length"]),
                "visual_positions": [int(x) for x in meta["visual_positions"]],
                "video_grid_thw": meta.get("video_grid_thw"),
            }
    return index


def _write_gzip_records(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.partial")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def _read_gzip_status(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            first = json.loads(handle.readline())
            return first.get("status")
    except Exception:
        return None


def _evaluate_logits_vs_target(
    logits: torch.Tensor,
    baseline_logits: torch.Tensor | None,
    target_ids: Sequence[int],
) -> tuple[int, list[int], float, float, float, list[int]]:
    """Compute accepted prefix, per-slot matches, hit@1/5, target logp, and JSD on GPU."""
    rem = int(logits.shape[0])
    target_t = torch.as_tensor(target_ids[:rem], dtype=torch.long, device=logits.device)
    lp = F.log_softmax(logits.float(), dim=-1)
    top5 = torch.topk(lp, k=5, dim=-1).indices
    top1 = top5[:, 0]
    matches_t = top1 == target_t
    matches = [int(x) for x in matches_t.tolist()]
    accepted = 0
    for m in matches:
        if m:
            accepted += 1
        else:
            break
    hit5 = (top5 == target_t[:, None]).any(dim=-1)
    mean_hit1 = float(matches_t.float().mean().item())
    mean_hit5 = float(hit5.float().mean().item())
    mean_logp = float(lp.gather(1, target_t[:, None]).squeeze(1).mean().item())

    if baseline_logits is not None:
        jsd = float(_jsd_bits_from_logits(baseline_logits[:rem], logits[:rem]).mean().item())
    else:
        jsd = 0.0
    return accepted, matches, mean_hit1, mean_hit5, mean_logp, jsd, [int(x) for x in top1.tolist()]


@torch.inference_mode()
def _run_dflash_model_on_sample(
    *,
    model_spec: dict[str, Any],
    draft: Any,
    target: Any,
    target_embed: Any,
    target_lm_head: Any,
    input_ids: torch.Tensor,
    all_positions: torch.Tensor,
    all_hidden_states: Sequence[torch.Tensor],
    visual_mask: torch.Tensor,
    target_ids: list[int],
    anchor_offsets: list[int],
    anchor_target_stats: dict[int, tuple[float, float]],
    visual_subsets: dict[str, torch.Tensor],
    grid: list[tuple[str, float, str]],
    include_zero_visual: bool,
    include_iso_kv: bool,
    budget: int,
    sample_id: str,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Run full 2D grid on one DFlash/DSpark model using dense draft_cache reuse."""
    prompt_len = int(input_ids.shape[1])
    gen_len = len(target_ids)
    block_size = int(draft.block_size)
    mask_token_id = int(draft.mask_token_id)
    draft_dtype = next(draft.parameters()).dtype

    # Extract exact target hidden states required by this draft model
    if getattr(draft, "conditioning_type", None) == "modality_specific":
        vis_h = extract_context_feature(all_hidden_states, draft.visual_target_layer_ids)
        txt_h = extract_context_feature(all_hidden_states, draft.text_target_layer_ids)
        full_vis_mask = torch.cat(
            [visual_mask, torch.zeros((1, gen_len), dtype=torch.bool, device=visual_mask.device)],
            dim=1,
        )
        full_target_hidden = torch.where(
            full_vis_mask.to(device=vis_h.device).unsqueeze(-1), vis_h, txt_h
        )
        del vis_h, txt_h
    else:
        full_target_hidden = extract_context_feature(all_hidden_states, draft.target_layer_ids)
        full_vis_mask = None

    full_target_hidden = full_target_hidden.to(device=device, dtype=draft_dtype)
    visual_idx, prompt_txt_idx = partition_prompt_context_indices(visual_mask)

    # Pre-populate dense draft_cache up to prompt_len (build zero_cache later to save VRAM)
    draft_cache = DynamicCache()
    draft_attns = [getattr(layer, "self_attn", None) for layer in getattr(draft, "layers", ())]
    for attn in draft_attns:
        if attn is not None:
            attn.context_keep_indices = None

    def _advance_cache(cache: DynamicCache, cur_len: int, next_len: int, zero_vis: bool = False) -> None:
        if next_len <= cur_len:
            return
        chunk_h = full_target_hidden[:, cur_len:next_len, :]
        if zero_vis and cur_len < prompt_len:
            end_vis = min(prompt_len, next_len)
            local_vmask = visual_mask[:, cur_len:end_vis]
            if cur_len + local_vmask.shape[1] < next_len:
                pad = torch.zeros((1, next_len - end_vis), dtype=torch.bool, device=visual_mask.device)
                local_vmask = torch.cat((local_vmask, pad), dim=1)
            chunk_h = chunk_h.masked_fill(local_vmask.to(chunk_h.device).unsqueeze(-1), 0)
        dummy_noise = target_embed(
            torch.full((1, 1), mask_token_id, dtype=torch.long, device=device)
        ).to(dtype=draft_dtype)
        pos_ids = torch.cat(
            (all_positions[..., cur_len:next_len], all_positions[..., next_len : next_len + 1]),
            dim=-1,
        ).to(device=device)
        vmask_chunk = full_vis_mask[:, cur_len:next_len].to(device=device) if full_vis_mask is not None else None
        draft(
            target_hidden=chunk_h,
            noise_embedding=dummy_noise,
            position_ids=pos_ids,
            visual_token_mask=vmask_chunk,
            past_key_values=cache,
            use_cache=True,
            is_causal=False,
        )
        _crop_cache(cache, next_len)

    # Pre-populate prompt [0..prompt_len)
    _advance_cache(draft_cache, 0, prompt_len, zero_vis=False)

    records: list[dict[str, Any]] = [
        {
            "record_type": "meta",
            "status": "ok",
            "model": model_spec["name"],
            "sample_id": sample_id,
            "budget": int(budget),
            "prompt_length": prompt_len,
            "visual_tokens_total": int(visual_idx.numel()),
            "prompt_text_tokens": int(prompt_txt_idx.numel()),
            "gen_length": gen_len,
        }
    ]

    cached_end = prompt_len
    base_logits_by_anchor: dict[int, torch.Tensor] = {}

    for anchor_offset in anchor_offsets:
        start = prompt_len + anchor_offset
        rem = min(block_size - 1, gen_len - 1 - anchor_offset)
        if rem <= 0:
            continue

        _advance_cache(draft_cache, cached_end, start, zero_vis=False)
        cached_end = start

        gen_txt_idx = torch.arange(prompt_len, start, dtype=torch.long, device=device)
        block_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device=device)
        block_ids[0, 0] = target_ids[anchor_offset]
        noise_emb = target_embed(block_ids).to(dtype=draft_dtype)
        block_pos = all_positions[..., start : start + block_size].to(device=device)
        empty_ctx = full_target_hidden[:, :0, :]
        empty_vmask = full_vis_mask[:, :0] if full_vis_mask is not None else None
        expected_slice = target_ids[anchor_offset + 1 : anchor_offset + 1 + rem]

        def _eval_arm(cache: DynamicCache, keep_idx: torch.Tensor) -> torch.Tensor:
            for attn in draft_attns:
                if attn is not None:
                    attn.context_keep_indices = keep_idx
            try:
                dh = draft(
                    target_hidden=empty_ctx,
                    noise_embedding=noise_emb,
                    position_ids=block_pos,
                    visual_token_mask=empty_vmask,
                    past_key_values=cache,
                    use_cache=True,
                    is_causal=False,
                )
            finally:
                for attn in draft_attns:
                    if attn is not None:
                        attn.context_keep_indices = None
                _crop_cache(cache, start)
            return draft._compute_draft_logits(target, dh, block_ids)[0, :rem]

        # 1. Baseline (V_100, T_P100)
        base_keep = torch.cat((visual_subsets["V_100"], prompt_txt_idx, gen_txt_idx), dim=0).sort().values
        base_logits = _eval_arm(draft_cache, base_keep)
        if include_zero_visual:
            base_logits_by_anchor[anchor_offset] = base_logits.detach().cpu()
        t_ent, t_margin = anchor_target_stats.get(anchor_offset, (0.0, 0.0))

        # Cache text selections per anchor across all visual arms
        text_cache: dict[str, torch.Tensor] = {}
        for _, _, t_name in grid:
            if t_name not in text_cache:
                text_cache[t_name] = select_text_context_indices(
                    prompt_text_idx=prompt_txt_idx,
                    gen_text_idx=gen_txt_idx,
                    policy=t_name,
                )

        for v_name, _v_ret, t_name in grid:
            v_idx = visual_subsets[v_name]
            t_idx = text_cache[t_name]
            if v_name == "V_100" and t_name == "T_P100":
                logits = base_logits
                jsd_ref = None
            else:
                keep_idx = torch.cat((v_idx, t_idx), dim=0).sort().values
                logits = _eval_arm(draft_cache, keep_idx)
                jsd_ref = base_logits

            acc, matches, hit1, hit5, logp, jsd, top1_ids = _evaluate_logits_vs_target(
                logits, jsd_ref, expected_slice
            )
            row: dict[str, Any] = {
                "record_type": "arm_anchor",
                "model": model_spec["name"],
                "sample_id": sample_id,
                "budget": int(budget),
                "anchor": int(anchor_offset),
                "visual_arm": v_name,
                "text_arm": t_name,
                "accepted_prefix": int(acc),
                "proposal_matches": matches,
                "hit_top1": hit1,
                "hit_top5": hit5,
                "target_logp": logp,
                "jsd_bits": jsd,
                "kept_vis": int(v_idx.numel()),
                "kept_txt": int(t_idx.numel()),
                "target_entropy": t_ent,
                "target_margin": t_margin,
            }
            if v_name in TOKEN_ROLE_CORE_VISUAL and t_name in TOKEN_ROLE_CORE_TEXT:
                row["target_slot_ids"] = expected_slice
                row["pred_top1_ids"] = top1_ids
            records.append(row)

        if include_iso_kv and budget >= 13000:
            for iso_b in ISO_KV_BUDGETS:
                for iso_pol in ISO_KV_POLICIES:
                    keep_idx, kv_v, kv_t = build_iso_kv_context_indices(
                        prompt_len=prompt_len,
                        visual_idx=visual_idx,
                        prompt_text_idx=prompt_txt_idx,
                        gen_text_idx=gen_txt_idx,
                        position_ids=all_positions,
                        budget=iso_b,
                        policy=iso_pol,
                    )
                    logits = _eval_arm(draft_cache, keep_idx)
                    acc, matches, hit1, hit5, logp, jsd, _ = _evaluate_logits_vs_target(
                        logits, base_logits, expected_slice
                    )
                    records.append(
                        {
                            "record_type": "iso_kv",
                            "model": model_spec["name"],
                            "sample_id": sample_id,
                            "budget": int(budget),
                            "anchor": int(anchor_offset),
                            "iso_budget": int(iso_b),
                            "iso_policy": iso_pol,
                            "accepted_prefix": int(acc),
                            "proposal_matches": matches,
                            "hit_top1": hit1,
                            "hit_top5": hit5,
                            "target_logp": logp,
                            "jsd_bits": jsd,
                            "kept_vis": kv_v,
                            "kept_txt": kv_t,
                            "target_entropy": t_ent,
                            "target_margin": t_margin,
                        }
                    )

    del draft_cache
    if include_zero_visual:
        torch.cuda.empty_cache()
        zero_cache = DynamicCache()
        _advance_cache(zero_cache, 0, prompt_len, zero_vis=True)
        zero_cached_end = prompt_len
        for anchor_offset in anchor_offsets:
            start = prompt_len + anchor_offset
            rem = min(block_size - 1, gen_len - 1 - anchor_offset)
            if rem <= 0:
                continue
            _advance_cache(zero_cache, zero_cached_end, start, zero_vis=True)
            zero_cached_end = start
            gen_txt_idx = torch.arange(prompt_len, start, dtype=torch.long, device=device)
            block_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device=device)
            block_ids[0, 0] = target_ids[anchor_offset]
            noise_emb = target_embed(block_ids).to(dtype=draft_dtype)
            block_pos = all_positions[..., start : start + block_size].to(device=device)
            empty_ctx = full_target_hidden[:, :0, :]
            empty_vmask = full_vis_mask[:, :0] if full_vis_mask is not None else None
            expected_slice = target_ids[anchor_offset + 1 : anchor_offset + 1 + rem]
            t_ent, t_margin = anchor_target_stats.get(anchor_offset, (0.0, 0.0))
            base_logits_ref = base_logits_by_anchor[anchor_offset].to(device=device)
            for t_name in ("T_P100", "T_P50", "T_P10", "T_R16"):
                t_idx = select_text_context_indices(
                    prompt_text_idx=prompt_txt_idx, gen_text_idx=gen_txt_idx, policy=t_name
                )
                keep_idx = torch.cat((visual_subsets["V_100"], t_idx), dim=0).sort().values
                for attn in draft_attns:
                    if attn is not None:
                        attn.context_keep_indices = keep_idx
                try:
                    dh = draft(
                        target_hidden=empty_ctx,
                        noise_embedding=noise_emb,
                        position_ids=block_pos,
                        visual_token_mask=empty_vmask,
                        past_key_values=zero_cache,
                        use_cache=True,
                        is_causal=False,
                    )
                finally:
                    for attn in draft_attns:
                        if attn is not None:
                            attn.context_keep_indices = None
                    _crop_cache(zero_cache, start)
                logits = draft._compute_draft_logits(target, dh, block_ids)[0, :rem]
                acc, matches, hit1, hit5, logp, jsd, _ = _evaluate_logits_vs_target(
                    logits, base_logits_ref, expected_slice
                )
                records.append(
                    {
                        "record_type": "arm_anchor",
                        "model": model_spec["name"],
                        "sample_id": sample_id,
                        "budget": int(budget),
                        "anchor": int(anchor_offset),
                        "visual_arm": "V_ZERO",
                        "text_arm": t_name,
                        "accepted_prefix": int(acc),
                        "proposal_matches": matches,
                        "hit_top1": hit1,
                        "hit_top5": hit5,
                        "target_logp": logp,
                        "jsd_bits": jsd,
                        "kept_vis": int(visual_subsets["V_100"].numel()),
                        "kept_txt": int(t_idx.numel()),
                        "target_entropy": t_ent,
                        "target_margin": t_margin,
                    }
                )
        del zero_cache

    return records


@torch.inference_mode()
def _run_ar_tree_model_on_sample(
    *,
    model_spec: dict[str, Any],
    adapter: Any,
    target: Any,
    target_embed: Any,
    target_lm_head: Any,
    input_ids: torch.Tensor,
    all_positions: torch.Tensor,
    target_last_h: torch.Tensor,
    target_first_h: torch.Tensor | None,
    target_mid_h: torch.Tensor | None,
    visual_mask: torch.Tensor,
    target_ids: list[int],
    anchor_offsets: list[int],
    anchor_target_stats: dict[int, tuple[float, float]],
    visual_subsets: dict[str, torch.Tensor],
    grid: list[tuple[str, float, str]],
    budget: int,
    sample_id: str,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Run Visual x Text cross grid on MSD-d1/d3/d5 or Sparrow-3B over locked trajectory."""
    prompt_len = int(input_ids.shape[1])
    gen_len = len(target_ids)
    visual_idx, prompt_txt_idx = partition_prompt_context_indices(visual_mask)
    num_layers = int(getattr(getattr(adapter.draft, "config", None), "num_hidden_layers", 1))
    is_single_layer = num_layers == 1
    tree_depth = int(adapter.tree_depth)
    anchor_tok = torch.tensor([[target_ids[0]]], dtype=torch.long, device=device)

    records: list[dict[str, Any]] = [
        {
            "record_type": "meta",
            "status": "ok",
            "model": model_spec["name"],
            "sample_id": sample_id,
            "budget": int(budget),
            "prompt_length": prompt_len,
            "visual_tokens_total": int(visual_idx.numel()),
            "prompt_text_tokens": int(prompt_txt_idx.numel()),
            "gen_length": gen_len,
        }
    ]

    def _eval_ar_block(
        *,
        cache: DynamicCache,
        draft_pos: torch.Tensor,
        gen_pos_base: int,
        anchor_offset: int,
        keep_idx: torch.Tensor | None,
    ) -> torch.Tensor:
        rem = min(tree_depth, gen_len - 1 - anchor_offset)
        entry_len = int(cache.get_seq_length())
        adapter.context_keep_indices = keep_idx
        try:
            # Evaluate root exactly once at its own position (never duplicate cached token).
            # At anchor_offset == 0, prefill already committed [0..prompt_len - 1]
            # (with shifted target_ids[0]), so position prompt_len - 1 is the root.
            # At anchor_offset > 0, caller keeps cache ending before prompt_len + anchor_offset - 1.
            if anchor_offset == 0:
                cond = target_last_h[:, prompt_len - 1 : prompt_len, :]
                tok = torch.tensor([[target_ids[0]]], dtype=torch.long, device=device)
                step_pos = draft_pos[..., gen_pos_base - 1 : gen_pos_base]
            else:
                cond = target_last_h[:, prompt_len + anchor_offset - 1 : prompt_len + anchor_offset, :]
                tok = torch.tensor([[target_ids[anchor_offset]]], dtype=torch.long, device=device)
                step_pos = draft_pos[..., gen_pos_base + anchor_offset - 1 : gen_pos_base + anchor_offset]

            block_logits = []
            cur_h = adapter._layer_forward_cached(
                adapter._step_fused_inputs(cond_hidden=cond, next_token_ids=tok, target_embed=target_embed),
                position_ids=step_pos,
                past_key_values=cache,
            )
            block_logits.append(target_lm_head(cur_h)[0, 0].float())
            for s_idx in range(1, rem):
                tok_s = torch.tensor([[target_ids[anchor_offset + s_idx]]], dtype=torch.long, device=device)
                pos_s = draft_pos[..., gen_pos_base + anchor_offset + s_idx - 1 : gen_pos_base + anchor_offset + s_idx]
                cur_h = adapter._layer_forward_cached(
                    adapter._step_fused_inputs(cond_hidden=cur_h, next_token_ids=tok_s, target_embed=target_embed),
                    position_ids=pos_s,
                    past_key_values=cache,
                )
                block_logits.append(target_lm_head(cur_h)[0, 0].float())
            return torch.stack(block_logits, dim=0)
        finally:
            adapter.context_keep_indices = None
            _crop_cache(cache, entry_len)

    if is_single_layer:
        # 1L exact dense cache + context_keep_indices
        full_keep = torch.arange(prompt_len, dtype=torch.long, device=device)
        draft_pos, prefill_pos, gen_pos_base = adapter._draft_position_plan(
            all_pos=all_positions,
            prompt_len=prompt_len,
            keep_pos=full_keep,
            tail_len=gen_len + tree_depth + 4,
            device=device,
        )
        d_cache = DynamicCache()
        p_fused = adapter._prefill_fused_inputs(
            target_embed=target_embed,
            input_ids=input_ids,
            keep_pos=full_keep,
            anchor=anchor_tok,
            target_last_h=target_last_h[:, :prompt_len, :],
            target_first_h=target_first_h[:, :prompt_len, :] if target_first_h is not None else None,
            target_mid_h=target_mid_h[:, :prompt_len, :] if target_mid_h is not None else None,
            visual_mask=visual_mask,
            zero_visual=False,
        )
        # Keep only [0..prompt_len - 1) in persistent cache so anchor_offset==0 root is never duplicated
        if prompt_len > 1:
            adapter._layer_forward_cached(p_fused[:, : prompt_len - 1, :], position_ids=prefill_pos[..., : prompt_len - 1], past_key_values=d_cache)
        cached_gen_end = 0

        for anchor_offset in anchor_offsets:
            rem = min(tree_depth, gen_len - 1 - anchor_offset)
            if rem <= 0:
                continue
            if anchor_offset > cached_gen_end:
                if cached_gen_end == 0:
                    # Commit the final prompt row (root for offset 0) before generated rows
                    adapter._layer_forward_cached(
                        p_fused[:, prompt_len - 1 : prompt_len, :],
                        position_ids=prefill_pos[..., prompt_len - 1 : prompt_len],
                        past_key_values=d_cache,
                    )
                    if anchor_offset > 1:
                        cond_adv = target_last_h[:, prompt_len : prompt_len + anchor_offset - 1, :]
                        tok_adv = torch.tensor([target_ids[1 : anchor_offset]], dtype=torch.long, device=device)
                        adv_pos = draft_pos[..., gen_pos_base : gen_pos_base + anchor_offset - 1]
                        adapter._layer_forward_cached(
                            adapter._step_fused_inputs(cond_hidden=cond_adv, next_token_ids=tok_adv, target_embed=target_embed),
                            position_ids=adv_pos,
                            past_key_values=d_cache,
                        )
                else:
                    cond_adv = target_last_h[:, prompt_len + cached_gen_end - 1 : prompt_len + anchor_offset - 1, :]
                    tok_adv = torch.tensor([target_ids[cached_gen_end : anchor_offset]], dtype=torch.long, device=device)
                    adv_pos = draft_pos[..., gen_pos_base + cached_gen_end - 1 : gen_pos_base + anchor_offset - 1]
                    adapter._layer_forward_cached(
                        adapter._step_fused_inputs(cond_hidden=cond_adv, next_token_ids=tok_adv, target_embed=target_embed),
                        position_ids=adv_pos,
                        past_key_values=d_cache,
                    )
                cached_gen_end = anchor_offset

            gen_txt_idx = (
                torch.arange(prompt_len, prompt_len + anchor_offset - 1, dtype=torch.long, device=device)
                if anchor_offset > 1
                else torch.empty(0, dtype=torch.long, device=device)
            )
            eff_prompt_txt = prompt_txt_idx[prompt_txt_idx < prompt_len - 1] if anchor_offset == 0 else prompt_txt_idx
            expected_slice = target_ids[anchor_offset + 1 : anchor_offset + 1 + rem]
            t_ent, t_margin = anchor_target_stats.get(anchor_offset, (0.0, 0.0))

            base_keep = torch.cat((visual_subsets["V_100"], eff_prompt_txt, gen_txt_idx), dim=0).sort().values
            base_logits = _eval_ar_block(
                cache=d_cache, draft_pos=draft_pos, gen_pos_base=gen_pos_base,
                anchor_offset=anchor_offset, keep_idx=base_keep,
            )

            for v_name, _v_ret, t_name in grid:
                v_idx = visual_subsets[v_name]
                t_idx = select_text_context_indices(
                    prompt_text_idx=eff_prompt_txt, gen_text_idx=gen_txt_idx, policy=t_name
                )
                if v_name == "V_100" and t_name == "T_P100":
                    logits = base_logits
                    jsd_ref = None
                else:
                    keep_idx = torch.cat((v_idx, t_idx), dim=0).sort().values
                    logits = _eval_ar_block(
                        cache=d_cache, draft_pos=draft_pos, gen_pos_base=gen_pos_base,
                        anchor_offset=anchor_offset, keep_idx=keep_idx,
                    )
                    jsd_ref = base_logits
                acc, matches, hit1, hit5, logp, jsd, _ = _evaluate_logits_vs_target(
                    logits, jsd_ref, expected_slice
                )
                records.append(
                    {
                        "record_type": "arm_anchor",
                        "model": model_spec["name"],
                        "sample_id": sample_id,
                        "budget": int(budget),
                        "anchor": int(anchor_offset),
                        "visual_arm": v_name,
                        "text_arm": t_name,
                        "accepted_prefix": int(acc),
                        "proposal_matches": matches,
                        "hit_top1": hit1,
                        "hit_top5": hit5,
                        "target_logp": logp,
                        "jsd_bits": jsd,
                        "kept_vis": int(v_idx.numel()),
                        "kept_txt": int(t_idx.numel()),
                        "target_entropy": t_ent,
                        "target_margin": t_margin,
                    }
                )
    else:
        # Multi-layer AR (MSD-d3 / d5): build prompt cache per (Visual arm, kept prompt_text subset)
        # so T_NOPROMPT_* and T_P* never leak dropped prompt text tokens.
        by_vis_prompt: dict[tuple[str, tuple[int, ...]], list[str]] = {}
        empty_gen = torch.empty(0, dtype=torch.long, device=device)
        for v_name, _v_ret, t_name in grid:
            # Determine prompt_text subset using anchor 0 vs later anchor policy
            if t_name.startswith("T_NOPROMPT"):
                pt_sel = select_text_context_indices(
                    prompt_text_idx=prompt_txt_idx, gen_text_idx=empty_gen, policy=t_name
                )
                pt_key = tuple(int(x) for x in pt_sel.tolist())
            else:
                pt_key = tuple(int(x) for x in prompt_txt_idx.tolist())
            by_vis_prompt.setdefault((v_name, pt_key), []).append(t_name)

        base_logits_by_anchor: dict[int, torch.Tensor] = {}
        vp_order = sorted(by_vis_prompt.keys(), key=lambda x: (x[0] != "V_100", len(x[1]) != int(prompt_txt_idx.numel()), x[0]))
        for v_name, pt_key in vp_order:
            v_idx = visual_subsets[v_name]
            pt_idx_cur = torch.tensor(pt_key, dtype=torch.long, device=device)
            keep_prompt = torch.cat((v_idx, pt_idx_cur), dim=0).sort().values
            # Prefill prompt up to prompt_len - 1 so anchor_offset == 0 never duplicates root token
            prefill_keep_no_root = keep_prompt[keep_prompt < prompt_len - 1]
            draft_pos, prefill_pos, gen_pos_base = adapter._draft_position_plan(
                all_pos=all_positions,
                prompt_len=prompt_len,
                keep_pos=keep_prompt,
                tail_len=gen_len + tree_depth + 4,
                device=device,
            )
            prompt_cache = DynamicCache()
            p_fused = adapter._prefill_fused_inputs(
                target_embed=target_embed,
                input_ids=input_ids,
                keep_pos=keep_prompt,
                anchor=anchor_tok,
                target_last_h=target_last_h[:, :prompt_len, :],
                target_first_h=target_first_h[:, :prompt_len, :] if target_first_h is not None else None,
                target_mid_h=target_mid_h[:, :prompt_len, :] if target_mid_h is not None else None,
                visual_mask=visual_mask,
                zero_visual=False,
            )
            has_root_in_prompt = int(keep_prompt.numel()) > 0 and int(keep_prompt[-1].item()) == prompt_len - 1
            no_root_len = int(prefill_keep_no_root.numel())
            if no_root_len > 0:
                adapter._layer_forward_cached(
                    p_fused[:, :no_root_len, :], position_ids=prefill_pos[..., :no_root_len], past_key_values=prompt_cache
                )
            prompt_kv_len = int(prompt_cache.get_seq_length())

            for anchor_offset in anchor_offsets:
                rem = min(tree_depth, gen_len - 1 - anchor_offset)
                if rem <= 0:
                    continue
                gen_txt_idx = torch.arange(prompt_len, prompt_len + anchor_offset, dtype=torch.long, device=device)
                expected_slice = target_ids[anchor_offset + 1 : anchor_offset + 1 + rem]
                t_ent, t_margin = anchor_target_stats.get(anchor_offset, (0.0, 0.0))

                for t_name in by_vis_prompt[(v_name, pt_key)]:
                    t_idx = select_text_context_indices(
                        prompt_text_idx=pt_idx_cur, gen_text_idx=gen_txt_idx, policy=t_name
                    )
                    kept_gen = t_idx[t_idx >= prompt_len] - prompt_len
                    # Forward root row (for offset > 0) + kept generated tokens strictly before root
                    try:
                        if anchor_offset > 0:
                            if has_root_in_prompt:
                                adapter._layer_forward_cached(
                                    p_fused[:, no_root_len:, :],
                                    position_ids=prefill_pos[..., no_root_len:],
                                    past_key_values=prompt_cache,
                                )
                            kept_gen_prev = kept_gen[kept_gen < anchor_offset - 1]
                            if kept_gen_prev.numel() > 0:
                                g_pos_orig = kept_gen_prev
                                cond_g = target_last_h[:, prompt_len + g_pos_orig, :]
                                tok_g = torch.tensor(
                                    [[target_ids[int(p) + 1] for p in g_pos_orig.tolist()]],
                                    dtype=torch.long,
                                    device=device,
                                )
                                pos_g = draft_pos.index_select(-1, gen_pos_base + g_pos_orig)
                                adapter._layer_forward_cached(
                                    adapter._step_fused_inputs(
                                        cond_hidden=cond_g, next_token_ids=tok_g, target_embed=target_embed
                                    ),
                                    position_ids=pos_g,
                                    past_key_values=prompt_cache,
                                )
                        logits = _eval_ar_block(
                            cache=prompt_cache, draft_pos=draft_pos, gen_pos_base=gen_pos_base,
                            anchor_offset=anchor_offset, keep_idx=None,
                        )
                    finally:
                        _crop_cache(prompt_cache, prompt_kv_len)

                    if v_name == "V_100" and t_name == "T_P100":
                        base_logits_by_anchor[anchor_offset] = logits
                        jsd_ref = None
                    else:
                        jsd_ref = base_logits_by_anchor.get(anchor_offset)
                    acc, matches, hit1, hit5, logp, jsd, _ = _evaluate_logits_vs_target(
                        logits, jsd_ref, expected_slice
                    )
                    records.append(
                        {
                            "record_type": "arm_anchor",
                            "model": model_spec["name"],
                            "sample_id": sample_id,
                            "budget": int(budget),
                            "anchor": int(anchor_offset),
                            "visual_arm": v_name,
                            "text_arm": t_name,
                            "accepted_prefix": int(acc),
                            "proposal_matches": matches,
                            "hit_top1": hit1,
                            "hit_top5": hit5,
                            "target_logp": logp,
                            "jsd_bits": jsd,
                            "kept_vis": int(v_idx.numel()),
                            "kept_txt": int(t_idx.numel()),
                            "target_entropy": t_ent,
                            "target_margin": t_margin,
                        }
                    )

    return records


def run_campaign(config_path: Path, *, group_filter: str | None = None, budget_filter: int | None = None, device_override: str | None = None) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    device_str = device_override or str(cfg.get("device", "cuda:0"))
    device = torch.device(device_str)
    dtype = _resolve_dtype(str(cfg.get("dtype", "bf16")), device)
    configure_video_reader(str(cfg.get("video_reader", "decord")))

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    min_free_gib = float(cfg.get("min_free_gib", 5.0))
    check_free_disk_gib(output_dir, min_free_gib)

    trajectories = load_locked_trajectories(Path(cfg["trajectory_pairs_dir"]))
    all_records = _load_records(
        Path(cfg["manifest"]), Path(cfg["video_root"]), Path(cfg["calibration"]), "vdc"
    )
    by_id = {str(r["sample_id"]): r for r in all_records}
    cohort_ids = json.loads(Path(cfg["cohort_selection"]).read_text(encoding="utf-8"))["sample_ids"]
    sample_limit = cfg.get("sample_limit")
    if sample_limit is not None:
        cohort_ids = cohort_ids[: int(sample_limit)]

    budgets = [int(budget_filter)] if budget_filter is not None else [int(b) for b in cfg["budgets"]]
    anchor_stride = int(cfg.get("anchor_stride", 4))

    model_groups: dict[str, list[dict[str, Any]]] = cfg["model_groups"]
    groups_to_run = [group_filter] if group_filter else list(model_groups.keys())

    processor = None
    target = None
    target_embed = None
    target_lm_head = None
    visual_ids: list[int] = []
    if any(g != "group_c_vispec" for g in groups_to_run):
        processor, target, _ = _load_target(
            str(cfg["target_model"]),
            device=device,
            dtype=dtype,
            attention=str(cfg.get("target_attention", "sdpa")),
            device_map=device_str,
        )
        target_embed = target.get_input_embeddings()
        target_lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()
        visual_ids = [
            int(v)
            for v in (
                getattr(target.config, "image_token_id", None),
                getattr(target.config, "video_token_id", None),
            )
            if v is not None
        ]

    completed_files = 0
    for group_name in groups_to_run:
        models = model_groups[group_name]
        loaded_models: dict[str, Any] = {}
        load_target_device = torch.device("cpu") if device.type == "cuda" and len(models) > 1 else device
        for m in models:
            if group_name == "group_a_dflash_dspark":
                draft, _ = _load_draft(
                    str(m["checkpoint"]), str(m["draft_config"]), device=load_target_device, dtype=dtype
                )
                draft.config._attn_implementation = str(cfg.get("draft_attention", "sdpa"))
                loaded_models[m["name"]] = draft
            elif group_name == "group_b_msd_sparrow":
                adapter = load_diagnostic_draft_adapter(
                    m["checkpoint"], m["draft_config"], device=load_target_device, dtype=dtype
                )
                loaded_models[m["name"]] = adapter
            elif group_name == "group_c_vispec":
                from src.analyze.Validate_Sparrow_hypothesises.vispec_cross_adapter import (
                    ViSpecCrossAdapter,
                )
                vis_adapter = ViSpecCrossAdapter.from_pretrained(
                    m["checkpoint"], base_model_path=cfg["target_model"], device=device_str
                )
                loaded_models[m["name"]] = vis_adapter
                if target is None:
                    from transformers import AutoProcessor
                    processor = AutoProcessor.from_pretrained(str(cfg["target_model"]))
                    target = vis_adapter.base_model
                    target_embed = target.get_input_embeddings()
                    target_lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()
                    visual_ids = [
                        int(v)
                        for v in (
                            getattr(target.config, "image_token_id", None),
                            getattr(target.config, "video_token_id", None),
                        )
                        if v is not None
                    ]

        # Prefetch video preparation on CPU in background
        pairs_to_eval = [(sid, b) for sid in cohort_ids for b in budgets if (sid, b) in trajectories]

        def _prep(item: tuple[str, int]) -> tuple[str, int, Any]:
            sid, b = item
            prompt_rec = _build_prompt_record(by_id[sid])
            prompt_obj, _, _, _ = _prepare_prompt(
                processor=processor,
                target=target,
                sample=prompt_rec,
                video_root=str(cfg["video_root"]),
                device=device,
                target_visual_tokens=b,
                allow_out_of_tolerance=False,
                video_reader=str(cfg.get("video_reader", "decord")),
            )
            return sid, b, prompt_obj

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_prep, pairs_to_eval[0]) if pairs_to_eval else None
            for idx, item in enumerate(pairs_to_eval):
                sid, b = item
                # Check if all models in this group already finished this (sid, b)
                pending_models = [
                    m for m in models
                    if _read_gzip_status(output_dir / m["name"] / f"{sid}.v{b}.jsonl.gz") != "ok"
                ]
                _, _, prompt_obj = future.result()
                if idx + 1 < len(pairs_to_eval):
                    future = pool.submit(_prep, pairs_to_eval[idx + 1])
                if not pending_models:
                    continue

                check_free_disk_gib(output_dir, min_free_gib)
                traj = trajectories[(sid, b)]
                target_ids = traj["target_greedy_ids"]
                input_ids = prompt_obj.inputs["input_ids"].to(device=device, dtype=torch.long)
                prompt_len = int(input_ids.shape[1])
                gen_len = len(target_ids)
                if gen_len < 4:
                    continue

                # Build full position_ids and run 1 teacher-forced Target pass (WORKFLOW_NOTES §10)
                pos_ids = prompt_obj.position_ids.to(device=device)
                starts = pos_ids[:, :, -1:] + 1
                tail_offsets = torch.arange(gen_len + 32, device=device).view(1, 1, -1)
                all_positions = torch.cat((pos_ids, starts + tail_offsets), dim=-1)
                full_ids = torch.cat(
                    (input_ids, torch.tensor([target_ids], dtype=torch.long, device=device)),
                    dim=1,
                )
                media = {
                    k: v.to(device=device) if torch.is_tensor(v) else v
                    for k, v in prompt_obj.target_kwargs.items()
                    if k != "attention_mask"
                }

                with torch.inference_mode():
                    if group_name == "group_b_msd_sparrow":
                        with _capture_target_hidden_layers(
                            target, capture_embed=True, capture_mid_layer_idx=17
                        ) as hbuf:
                            out = target(
                                input_ids=full_ids,
                                position_ids=all_positions[..., : prompt_len + gen_len],
                                use_cache=False,
                                logits_to_keep=gen_len + 1,
                                output_hidden_states=("last" not in hbuf),
                                **media,
                            )
                        t_last_h = hbuf["last"] if "last" in hbuf else out.hidden_states[-1]
                        t_first_h = hbuf.get("first")
                        t_mid_h = hbuf.get("mid")
                    elif group_name == "group_c_vispec":
                        from vispec.model.kv_cache import initialize_past_key_values
                        vis_pkv, *_ = initialize_past_key_values(target)
                        out = target(
                            input_ids=full_ids,
                            position_ids=all_positions[..., : prompt_len + gen_len],
                            past_key_values=vis_pkv,
                            use_cache=True,
                            output_hidden_states=True,
                            **media,
                        )
                        all_h = (out.hidden_states[-1].detach().cpu(),)
                        del vis_pkv
                    else:
                        out = target(
                            input_ids=full_ids,
                            position_ids=all_positions[..., : prompt_len + gen_len],
                            use_cache=False,
                            logits_to_keep=gen_len + 1,
                            output_hidden_states=True,
                            **media,
                        )
                        needed_layers = sorted(
                            {
                                idx_l
                                for m_obj in loaded_models.values()
                                for lid in (
                                    list(getattr(m_obj, "target_layer_ids", ()))
                                    + list(getattr(m_obj, "visual_target_layer_ids", ()))
                                    + list(getattr(m_obj, "text_target_layer_ids", ()))
                                )
                                for idx_l in (int(lid), int(lid) + 1)
                            }
                        )
                        all_h_dict = {lid: out.hidden_states[lid].detach().cpu() for lid in needed_layers if lid < len(out.hidden_states)}
                        max_lid = max(needed_layers) if needed_layers else 0
                        all_h = [all_h_dict.get(i) for i in range(max_lid + 1)]

                    # Compute exact target entropy & top1-top2 margin at anchor positions
                    anchor_offsets = list(range(0, gen_len - 1, anchor_stride))
                    anchor_stats: dict[int, tuple[float, float]] = {}
                    logits_tail = out.logits[0]
                    tail_start = max(0, logits_tail.shape[0] - (gen_len + 1))
                    logits_seq = logits_tail[tail_start : tail_start + gen_len - 1, :].float()
                    probs_seq = F.softmax(logits_seq, dim=-1)
                    logp_seq = F.log_softmax(logits_seq, dim=-1)
                    ent_seq = -(probs_seq * logp_seq).sum(dim=-1) / math.log(2.0)
                    top2_seq = torch.topk(probs_seq, k=2, dim=-1).values
                    margin_seq = top2_seq[:, 0] - top2_seq[:, 1]
                    for a in anchor_offsets:
                        anchor_stats[a] = (float(ent_seq[a].item()), float(margin_seq[a].item()))
                    del out, logits_tail, logits_seq, probs_seq, logp_seq
                    torch.cuda.empty_cache()

                visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
                for vid in visual_ids:
                    visual_mask |= input_ids == vid
                vis_idx, _ = partition_prompt_context_indices(visual_mask)

                # Precompute Visual subsets once per sample
                visual_subsets: dict[str, torch.Tensor] = {}
                vis_levels_needed = VISUAL_LEVELS_FULL
                for v_name, v_ret in vis_levels_needed:
                    if v_ret >= 1.0:
                        visual_subsets[v_name] = vis_idx
                    elif v_ret <= 0.0:
                        visual_subsets[v_name] = vis_idx[:0]
                    else:
                        sel_prompt = select_visual_context_indices(
                            context_length=prompt_len,
                            visual_positions=vis_idx.cpu(),
                            position_ids=all_positions[..., :prompt_len].cpu(),
                            retention=v_ret,
                        )
                        vis_set = set(int(x) for x in vis_idx.tolist())
                        visual_subsets[v_name] = torch.tensor(
                            [int(x) for x in sel_prompt.tolist() if int(x) in vis_set],
                            dtype=torch.long,
                            device=device,
                        )

                for m_spec in pending_models:
                    m_name = m_spec["name"]
                    grid_mode = str(m_spec.get("grid_mode", "full"))
                    grid = build_visual_text_grid(grid_mode)
                    out_file = output_dir / m_name / f"{sid}.v{b}.jsonl.gz"

                    if group_name == "group_a_dflash_dspark":
                        model_obj = loaded_models[m_name].to(device=device)
                        try:
                            recs = _run_dflash_model_on_sample(
                                model_spec=m_spec,
                                draft=model_obj,
                                target=target,
                                target_embed=target_embed,
                                target_lm_head=target_lm_head,
                                input_ids=input_ids,
                                all_positions=all_positions,
                                all_hidden_states=all_h,
                                visual_mask=visual_mask,
                                target_ids=target_ids,
                                anchor_offsets=anchor_offsets,
                                anchor_target_stats=anchor_stats,
                                visual_subsets=visual_subsets,
                                grid=grid,
                                include_zero_visual=bool(m_spec.get("include_zero_visual", True)),
                                include_iso_kv=bool(m_spec.get("include_iso_kv", True)),
                                budget=b,
                                sample_id=sid,
                                device=device,
                            )
                        finally:
                            if len(models) > 1:
                                model_obj.to(device="cpu")
                                torch.cuda.empty_cache()
                    elif group_name == "group_b_msd_sparrow":
                        model_obj = loaded_models[m_name].to(device=device)
                        try:
                            recs = _run_ar_tree_model_on_sample(
                                model_spec=m_spec,
                                adapter=model_obj,
                                target=target,
                                target_embed=target_embed,
                                target_lm_head=target_lm_head,
                                input_ids=input_ids,
                                all_positions=all_positions,
                                target_last_h=t_last_h,
                                target_first_h=t_first_h,
                                target_mid_h=t_mid_h,
                                visual_mask=visual_mask,
                                target_ids=target_ids,
                                anchor_offsets=anchor_offsets,
                                anchor_target_stats=anchor_stats,
                                visual_subsets=visual_subsets,
                                grid=grid,
                                budget=b,
                                sample_id=sid,
                                device=device,
                            )
                        finally:
                            if len(models) > 1:
                                model_obj.to(device="cpu")
                                torch.cuda.empty_cache()
                    else:
                        # Group C: ViSpec
                        vis_adapter = loaded_models[m_name]
                        recs = [
                            {
                                "record_type": "meta",
                                "status": "ok",
                                "model": m_name,
                                "sample_id": sid,
                                "budget": int(b),
                            }
                        ]
                        for vis_ablate in (False, True):
                            rows = vis_adapter.replay_text_grid_on_trajectory(
                                input_ids=input_ids,
                                target_output_ids=target_ids,
                                target_last_h=all_h[-1].to(device=device),
                                visual_mask=visual_mask,
                                text_policies=TEXT_LEVELS_CORE,
                                anchors=anchor_offsets,
                                visual_ablated=vis_ablate,
                            )
                            for r in rows:
                                recs.append({"record_type": "arm_anchor", "model": m_name, "sample_id": sid, "budget": int(b), **r})

                    _write_gzip_records(out_file, recs)
                    completed_files += 1
                    print(
                        f"[vt-cross] {group_name} {m_name} {sid} b={b} -> {len(recs)} rows",
                        flush=True,
                    )

                if group_name == "group_b_msd_sparrow":
                    del t_last_h, t_first_h, t_mid_h
                else:
                    del all_h
                gc.collect()
                torch.cuda.empty_cache()

        for mod in loaded_models.values():
            del mod
        loaded_models.clear()
        gc.collect()
        torch.cuda.empty_cache()

    return {"completed_files": completed_files, "output_dir": str(output_dir)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--group", type=str, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)
    res = run_campaign(
        args.config.resolve(),
        group_filter=args.group,
        budget_filter=args.budget,
        device_override=args.device,
    )
    print(f"[vt-cross-done] {json.dumps(res)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
