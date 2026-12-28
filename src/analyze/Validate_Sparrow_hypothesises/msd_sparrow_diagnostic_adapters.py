"""Unified diagnostic adapters for MSD-3B (depth-1) and Sparrow-3B tree drafters.

Supports all five diagnostic groups in ``markdown/TEMPLATE_CHAN_DOAN_CHECKPOINT.md``:
  - 1A / 1A-FA / 3: ``spec_generate`` + ``last_speculative_metrics`` compatible with
    ``run_visual10_paired_eval.py`` across ``Full``, ``Ret75/50/25/10``, ``Zero``,
    and ``Cut`` on both ``sdpa`` and ``vdflash_fa``.
  - 1B: Memory-safe single-layer draft attention mass/density capture by region and
    ``normalized_output_third`` (``mechanism_evidence.json.gz`` schema).
  - 2: Fixed-trajectory ``Full`` vs ``Cut`` distribution replay (full-vocab JSD,
    top-1 changed, Hit@1, prefix survival, first-rejection hazard, risk set).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _path in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from specforge.algorithms.common.dflash_self_distill import build_visual_context_keep_mask
from specforge.modeling.draft.msd import MSDConfig, MSDDraftModel, _rotate_half, decouple_msd_inputs
from src.analyze.Validate_Sparrow_hypothesises.paper_baselines_lib import (
    _strip_state_dict_prefix,
    _tree_ancestors_mask,
    cached_msd_forward,
)


def _jsd_bits_from_logits(full_logits: torch.Tensor, cut_logits: torch.Tensor) -> torch.Tensor:
    ln2 = math.log(2.0)
    full_lp = F.log_softmax(full_logits.float(), dim=-1)
    cut_lp = F.log_softmax(cut_logits.float(), dim=-1)
    full_p = full_lp.exp()
    cut_p = cut_lp.exp()
    log_mix = torch.logaddexp(full_lp, cut_lp) - ln2
    t1 = torch.where(full_p > 0, full_p * (full_lp - log_mix), torch.zeros_like(full_p)).sum(dim=-1)
    t2 = torch.where(cut_p > 0, cut_p * (cut_lp - log_mix), torch.zeros_like(cut_p)).sum(dim=-1)
    return (0.5 * (t1 + t2) / ln2).clamp(0.0, 1.0)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _sha256_tokens(token_ids: Sequence[int]) -> str:
    payload = b"".join(int(v).to_bytes(8, "big", signed=False) for v in token_ids)
    return hashlib.sha256(payload).hexdigest()


def _sha256_positions(positions: Sequence[int]) -> str:
    payload = json.dumps([int(v) for v in positions], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _output_third(position: int, output_len: int) -> int:
    if output_len <= 0:
        return 1
    clamped = max(0, min(int(position), output_len - 1))
    return min(3, (clamped * 3) // output_len + 1)


def is_msd_export_config(config_path: Path) -> bool:
    payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return payload.get("model_type") == "msd"


def is_sparrow_export_config(config_path: Path) -> bool:
    payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return (
        payload.get("model_type") == "qwen2_5_vl"
        and int(payload.get("num_hidden_layers", 0)) == 1
        and "Qwen2_5_VLForConditionalGeneration" in (payload.get("architectures") or ())
    )


def resolve_msd_sparrow_checkpoint_path(path: Path) -> Path:
    resolved = Path(path)
    if resolved.is_dir():
        for name in ("pytorch_model.bin", "training_state.pt"):
            candidate = resolved / name
            if candidate.is_file():
                return candidate
        from specforge.export.checkpoint_io import resolve_training_state_path

        return Path(resolve_training_state_path(str(resolved)))
    return resolved


def _resolve_target_lm_layers(target: nn.Module) -> nn.ModuleList:
    if hasattr(target, "model") and hasattr(target.model, "language_model"):
        return target.model.language_model.layers
    if hasattr(target, "language_model") and hasattr(target.language_model, "layers"):
        return target.language_model.layers
    if hasattr(target, "model") and hasattr(target.model, "layers"):
        return target.model.layers
    raise AttributeError("Could not locate decoder layers on target model")


def _resolve_target_embed(target: nn.Module) -> nn.Module:
    return target.get_input_embeddings()


def _resolve_target_lm_head(target: nn.Module) -> nn.Module:
    head = getattr(target, "lm_head", None)
    return head if head is not None else target.get_output_embeddings()


def _iter_cache_layers(cache: DynamicCache | None) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if cache is None:
        return []
    layers = getattr(cache, "layers", None)
    if layers is not None:
        pairs = []
        for layer in layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if torch.is_tensor(k) and torch.is_tensor(v):
                pairs.append((k, v))
        return pairs
    key_cache = getattr(cache, "key_cache", ())
    val_cache = getattr(cache, "value_cache", ())
    return [(k, v) for k, v in zip(key_cache, val_cache) if torch.is_tensor(k) and torch.is_tensor(v)]


def _dynamic_cache_bytes(cache: DynamicCache | None) -> int:
    return sum(
        int(k.numel() * k.element_size() + v.numel() * v.element_size())
        for k, v in _iter_cache_layers(cache)
    )


def _compact_dynamic_cache(cache: DynamicCache, prefix_len: int, keep_indices: list[int]) -> None:
    """In-place select winning tree path slots after `prefix_len` in DynamicCache."""
    pairs = _iter_cache_layers(cache)
    if not pairs:
        return
    keep_t = torch.tensor(
        [prefix_len + idx for idx in keep_indices],
        dtype=torch.long,
        device=pairs[0][0].device,
    )
    new_len = prefix_len + len(keep_indices)
    layers = getattr(cache, "layers", None)
    if layers is not None:
        for layer in layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if not torch.is_tensor(k) or not torch.is_tensor(v):
                continue
            if len(keep_indices) > 0:
                k[:, :, prefix_len:new_len, :] = k.index_select(2, keep_t)
                v[:, :, prefix_len:new_len, :] = v.index_select(2, keep_t)
            layer.keys = k[:, :, :new_len, :]
            layer.values = v[:, :, :new_len, :]
    else:
        for layer_idx in range(len(cache.key_cache)):
            k = cache.key_cache[layer_idx]
            v = cache.value_cache[layer_idx]
            if len(keep_indices) > 0:
                k[:, :, prefix_len:new_len, :] = k.index_select(2, keep_t)
                v[:, :, prefix_len:new_len, :] = v.index_select(2, keep_t)
            cache.key_cache[layer_idx] = k[:, :, :new_len, :]
            cache.value_cache[layer_idx] = v[:, :, :new_len, :]
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = new_len


@contextmanager
def _capture_target_hidden_layers(
    target: nn.Module,
    *,
    capture_embed: bool = False,
    capture_mid_layer_idx: int | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    """Capture embed_tokens, intermediate decoder layer, and final norm without all 37 layers."""
    buf: dict[str, torch.Tensor] = {}
    handles = []
    try:
        lm_layers = _resolve_target_lm_layers(target)
        embed = _resolve_target_embed(target)
        norm = getattr(getattr(target, "model", target), "language_model", None)
        norm_mod = getattr(norm, "norm", None) if norm is not None else getattr(getattr(target, "model", target), "norm", None)

        if capture_embed:
            # Attach embed hook as fallback for unit-test mocks, and layer-0 pre-hook
            # so real Qwen2.5-VL captures post-vision-scatter hidden_states[0].
            handles.append(
                embed.register_forward_hook(
                    lambda _m, _i, out: buf.setdefault("first", out.detach())
                )
            )
            handles.append(
                lm_layers[0].register_forward_pre_hook(
                    lambda _m, args: buf.__setitem__("first", args[0].detach())
                )
            )
        if capture_mid_layer_idx is not None:
            handles.append(
                lm_layers[capture_mid_layer_idx].register_forward_hook(
                    lambda _m, _i, out: buf.__setitem__(
                        "mid", (out[0] if isinstance(out, tuple) else out).detach()
                    )
                )
            )
        if norm_mod is not None:
            handles.append(
                norm_mod.register_forward_hook(
                    lambda _m, _i, out: buf.__setitem__("last", out.detach())
                )
            )
        yield buf
    finally:
        for handle in handles:
            handle.remove()


def _select_keep_mask(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    visual_mask: torch.Tensor,
    visual_ids: Sequence[int],
    *,
    visual_retention: float | None,
    visual_selector: str,
    zero_visual: bool,
) -> torch.Tensor:
    if zero_visual or visual_retention is None:
        return torch.ones_like(input_ids, dtype=torch.bool)
    retention = float(visual_retention)
    if retention >= 1.0:
        return torch.ones_like(input_ids, dtype=torch.bool)
    if retention <= 0.0:
        return ~visual_mask
    if visual_selector == "prefix":
        keep = torch.ones_like(input_ids, dtype=torch.bool)
        vis_pos = torch.nonzero(visual_mask[0], as_tuple=False).flatten()
        n_keep = max(1, math.ceil(int(vis_pos.numel()) * retention)) if vis_pos.numel() > 0 else 0
        if n_keep < vis_pos.numel():
            keep[0, vis_pos[n_keep:]] = False
        return keep
    return build_visual_context_keep_mask(
        input_ids,
        position_ids,
        visual_token_ids=list(visual_ids),
        retention=retention,
        selector=visual_selector,
    )


def _compute_region_attention_stats(
    query: torch.Tensor,
    key: torch.Tensor,
    attn_mask: torch.Tensor | None,
    region_key_indices: dict[str, torch.Tensor],
    *,
    head_dim: int,
    chunk_queries: int = 64,
) -> dict[str, dict[str, float | int | None]]:
    """Compute exact softmax attention mass and density per key region in query chunks."""
    _, n_heads, q_len, _ = query.shape
    n_kv = key.shape[1]
    if n_heads != n_kv:
        key = key.repeat_interleave(n_heads // n_kv, dim=1)
    scale = 1.0 / math.sqrt(head_dim)
    key_t = key.float().transpose(-2, -1)

    mass_acc = {name: 0.0 for name in region_key_indices}
    valid_q = 0
    for start in range(0, q_len, chunk_queries):
        end = min(q_len, start + chunk_queries)
        q_chunk = query[:, :, start:end, :].float()
        scores = torch.matmul(q_chunk, key_t) * scale
        if attn_mask is not None:
            m_chunk = attn_mask[:, :, start:end, : key.shape[2]]
            if m_chunk.dtype == torch.bool:
                scores = scores.masked_fill(~m_chunk, float("-inf"))
            else:
                scores = scores + m_chunk.float()
        probs = torch.softmax(scores, dim=-1)  # [1, H, qc, K]
        for name, idx_t in region_key_indices.items():
            if idx_t.numel() > 0:
                mass_acc[name] += float(probs.index_select(-1, idx_t).sum(dim=-1).mean(dim=1).sum().item())
        valid_q += end - start

    stats: dict[str, dict[str, float | int | None]] = {}
    for name, idx_t in region_key_indices.items():
        k_cnt = int(idx_t.numel())
        mean_mass = (mass_acc[name] / valid_q) if valid_q > 0 else 0.0
        stats[name] = {
            "key_count": k_cnt,
            "mass": mean_mass,
            "density": (mean_mass / k_cnt) if k_cnt > 0 else None,
        }
    return stats


class _BaseTreeDraftAdapter(nn.Module):
    """Shared tree-draft adapter implementing speculative decoding, 1B attention, and 2 replay."""

    tree_depth: int = 5
    tree_top_k: int = 10
    tree_max_nodes: int = 59
    needs_embed_capture: bool = False
    mid_layer_idx: int | None = None
    rope_mode: str = "1d"

    def __init__(self, checkpoint_path: Path, config_path: Path, *, rope_mode: str = "1d") -> None:
        super().__init__()
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = Path(config_path)
        self.rope_mode = str(rope_mode)
        self.last_speculative_metrics: dict[str, Any] = {}

    def _draft_position_plan(
        self,
        *,
        all_pos: torch.Tensor,
        prompt_len: int,
        keep_pos: torch.Tensor,
        tail_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        if self.rope_mode == "mrope":
            prefill_pos = all_pos[..., :prompt_len].index_select(-1, keep_pos)
            return all_pos, prefill_pos, prompt_len
        draft_prefix_len = int(keep_pos.numel())
        all_draft_pos = self._build_1d_positions(draft_prefix_len + tail_len, device)
        return all_draft_pos, all_draft_pos[..., :draft_prefix_len], draft_prefix_len

    def _capture_chunk_all_layers(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        past_key_values: DynamicCache,
        full_mask: torch.Tensor,
        region_idx: dict[str, torch.Tensor],
    ) -> list[dict[str, dict[str, float | int | None]]] | None:
        del hidden_states, position_ids, past_key_values, full_mask, region_idx
        return None

    def _prefill_fused_inputs(
        self,
        *,
        target_embed: nn.Module,
        input_ids: torch.Tensor,
        keep_pos: torch.Tensor,
        anchor: torch.Tensor,
        target_last_h: torch.Tensor,
        target_first_h: torch.Tensor | None,
        target_mid_h: torch.Tensor | None,
        visual_mask: torch.Tensor,
        zero_visual: bool,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _step_fused_inputs(
        self,
        *,
        cond_hidden: torch.Tensor,
        next_token_ids: torch.Tensor,
        target_embed: nn.Module,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _layer_forward_cached(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        past_key_values: DynamicCache,
        sub_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _compute_layer_qkv(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        past_key_values: DynamicCache,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        raise NotImplementedError

    def _build_1d_positions(self, total_len: int, device: torch.device) -> torch.Tensor:
        return torch.arange(total_len, dtype=torch.long, device=device).view(1, -1)

    def _build_eagle2_tree(
        self,
        *,
        target_embed: nn.Module,
        lm_head: nn.Module,
        d_cache: DynamicCache,
        root_hidden: torch.Tensor,
        round_start_draft_pos: int,
        all_draft_pos: torch.Tensor,
        max_depth: int,
    ) -> tuple[list[int], list[int], list[int]]:
        eff_depth = min(int(self.tree_depth), int(max_depth))
        if eff_depth <= 0 or self.tree_max_nodes <= 0:
            return [], [], []

        entry_kv_len = int(d_cache.get_seq_length())
        device = root_hidden.device
        all_candidates: list[dict[str, Any]] = []
        past_tree_slots: list[int] = []

        try:
            root_logits = lm_head(root_hidden)[0, 0].float()
            eff_k = min(int(self.tree_top_k), int(root_logits.shape[-1]))
            vals, idxs = torch.topk(F.log_softmax(root_logits, dim=-1), eff_k, dim=-1)
            frontier: list[int] = []
            for rank in range(eff_k):
                cid = len(all_candidates)
                all_candidates.append(
                    {
                        "token": int(idxs[rank].item()),
                        "depth": 1,
                        "parent": -1,
                        "cum_logp": float(vals[rank].item()),
                        "parent_hidden": root_hidden[0, 0],
                        "ancestors": [],
                    }
                )
                frontier.append(cid)

            for d in range(1, eff_depth):
                if not frontier:
                    break
                m = len(frontier)
                cur_slot_base = len(past_tree_slots)
                tok_tensor = torch.tensor(
                    [[all_candidates[c]["token"] for c in frontier]],
                    dtype=torch.long,
                    device=device,
                )
                q_cond = torch.stack(
                    [all_candidates[c]["parent_hidden"] for c in frontier], dim=0
                ).unsqueeze(0)
                q_fused = self._step_fused_inputs(
                    cond_hidden=q_cond, next_token_ids=tok_tensor, target_embed=target_embed
                )
                q_pos = all_draft_pos[..., round_start_draft_pos + d - 1 : round_start_draft_pos + d].expand(
                    *all_draft_pos.shape[:-1], m
                )

                sub_mask = torch.zeros((1, 1, m, cur_slot_base + m), dtype=torch.bool, device=device)
                new_slots: list[int] = []
                for row, cid in enumerate(frontier):
                    for prev_slot in all_candidates[cid]["ancestors"]:
                        sub_mask[0, 0, row, prev_slot] = True
                    sub_mask[0, 0, row, cur_slot_base + row] = True
                    new_slots.append(cur_slot_base + row)
                    past_tree_slots.append(cur_slot_base + row)

                d_out = self._layer_forward_cached(
                    q_fused, position_ids=q_pos, past_key_values=d_cache, sub_mask=sub_mask
                )
                logits_m = lm_head(d_out)[0].float()
                logp_m = F.log_softmax(logits_m, dim=-1)
                next_vals, next_idxs = torch.topk(logp_m, eff_k, dim=-1)

                next_pool: list[int] = []
                for row, parent_cid in enumerate(frontier):
                    parent_cum = float(all_candidates[parent_cid]["cum_logp"])
                    parent_anc = all_candidates[parent_cid]["ancestors"] + [new_slots[row]]
                    parent_h = d_out[0, row]
                    for rank in range(eff_k):
                        cid = len(all_candidates)
                        all_candidates.append(
                            {
                                "token": int(next_idxs[row, rank].item()),
                                "depth": d + 1,
                                "parent": parent_cid,
                                "cum_logp": parent_cum + float(next_vals[row, rank].item()),
                                "parent_hidden": parent_h,
                                "ancestors": parent_anc,
                            }
                        )
                        next_pool.append(cid)

                next_pool.sort(key=lambda c: (-all_candidates[c]["cum_logp"], c))
                frontier = next_pool[:eff_k]
        finally:
            _crop_cache(d_cache, entry_kv_len)

        ranked = sorted(
            range(len(all_candidates)),
            key=lambda c: (-all_candidates[c]["cum_logp"], all_candidates[c]["depth"], c),
        )[: int(self.tree_max_nodes)]
        ordered = sorted(ranked, key=lambda c: (all_candidates[c]["depth"], c))
        remap: dict[int, int] = {-1: -1}
        tokens: list[int] = []
        depths: list[int] = []
        parents: list[int] = []
        for old_idx in ordered:
            parent_old = all_candidates[old_idx]["parent"]
            if parent_old not in remap:
                continue
            remap[old_idx] = len(tokens)
            tokens.append(all_candidates[old_idx]["token"])
            depths.append(all_candidates[old_idx]["depth"])
            parents.append(remap[parent_old])
        return tokens, depths, parents

    @torch.inference_mode()
    def spec_generate(
        self,
        target: nn.Module,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        stop_token_ids: Sequence[int] = (),
        temperature: float = 0.0,
        position_ids: torch.Tensor | None = None,
        target_kwargs: Mapping[str, Any] | None = None,
        visual_retention: float | None = None,
        visual_selector: str = "temporal_spatial",
        profile_timing: bool = True,
        zero_visual: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        del temperature, profile_timing, kwargs
        device = input_ids.device
        target_dtype = getattr(target, "dtype", torch.bfloat16)
        prompt_len = int(input_ids.shape[1])
        max_len = prompt_len + int(max_new_tokens)

        media = {k: v for k, v in (target_kwargs or {}).items() if k != "attention_mask"}
        if position_ids is None:
            position_ids, _ = target.model.get_rope_index(
                input_ids=input_ids,
                image_grid_thw=media.get("image_grid_thw"),
                video_grid_thw=media.get("video_grid_thw"),
                attention_mask=(target_kwargs or {}).get("attention_mask"),
            )
        starts = position_ids[:, :, -1:] + 1
        offsets = torch.arange(
            max_new_tokens + self.tree_depth + self.tree_max_nodes + 16, device=device
        ).view(1, 1, -1)
        all_pos = torch.cat([position_ids, starts + offsets], dim=-1)

        visual_ids = [
            int(v)
            for v in (
                getattr(target.config, "image_token_id", None),
                getattr(target.config, "video_token_id", None),
            )
            if v is not None
        ]
        visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for vid in visual_ids:
            visual_mask |= input_ids == vid
        total_vis_cnt = int(visual_mask.sum().item())

        stop_set = set(int(x) for x in stop_token_ids)
        target_embed = _resolve_target_embed(target)
        lm_head = _resolve_target_lm_head(target)

        _sync(device)
        total_t0 = time.perf_counter()

        t_cache = DynamicCache()
        prefill_t0 = time.perf_counter()
        with _capture_target_hidden_layers(
            target,
            capture_embed=self.needs_embed_capture,
            capture_mid_layer_idx=self.mid_layer_idx,
        ) as hbuf:
            out = target(
                input_ids=input_ids,
                position_ids=all_pos[..., :prompt_len],
                past_key_values=t_cache,
                use_cache=True,
                logits_to_keep=1,
                output_hidden_states=("last" not in hbuf),
                **media,
            )
        _sync(device)
        prefill_s = time.perf_counter() - prefill_t0
        target_last_h = hbuf["last"] if "last" in hbuf else out.hidden_states[-1]
        target_first_h = hbuf.get("first")
        target_mid_h = hbuf.get("mid")
        anchor = out.logits[:, -1:, :].argmax(dim=-1)
        del out

        sel_t0 = time.perf_counter()
        keep_mask = _select_keep_mask(
            input_ids,
            all_pos[..., :prompt_len],
            visual_mask,
            visual_ids,
            visual_retention=visual_retention,
            visual_selector=visual_selector,
            zero_visual=zero_visual,
        )
        keep_pos = torch.nonzero(keep_mask[0], as_tuple=False).flatten()
        kept_vis_cnt = int(visual_mask[0, keep_pos].sum().item())
        _sync(device)
        sel_s = time.perf_counter() - sel_t0

        draft_prefix_len = int(keep_pos.numel())
        all_draft_pos, prefill_pos, gen_pos_base = self._draft_position_plan(
            all_pos=all_pos,
            prompt_len=prompt_len,
            keep_pos=keep_pos,
            tail_len=max_new_tokens + self.tree_depth + self.tree_max_nodes + 16,
            device=device,
        )

        d_cache = DynamicCache()
        draft_t0 = time.perf_counter()
        prefill_fused = self._prefill_fused_inputs(
            target_embed=target_embed,
            input_ids=input_ids,
            keep_pos=keep_pos,
            anchor=anchor,
            target_last_h=target_last_h,
            target_first_h=target_first_h,
            target_mid_h=target_mid_h,
            visual_mask=visual_mask,
            zero_visual=zero_visual,
        )
        d_out_prefill = self._layer_forward_cached(
            prefill_fused,
            position_ids=prefill_pos,
            past_key_values=d_cache,
        )
        _sync(device)
        draft_s = time.perf_counter() - draft_t0
        root_hidden = d_out_prefill[:, -1:, :]

        output_ids = torch.full(
            (1, max_len + self.tree_depth + self.tree_max_nodes + 16),
            -1,
            dtype=torch.long,
            device=device,
        )
        output_ids[:, :prompt_len] = input_ids
        output_ids[:, prompt_len : prompt_len + 1] = anchor

        start = prompt_len
        draft_cursor = gen_pos_base
        verify_s = 0.0
        target_kv_peak = _dynamic_cache_bytes(t_cache)
        draft_kv_peak = _dynamic_cache_bytes(d_cache)

        accepted_per_round: list[int] = []
        capacity_per_round: list[int] = []
        effective_per_round: list[int] = []
        valid_rounds: list[bool] = []
        round_start_positions: list[int] = []
        draft_s_per_round: list[float] = []
        verify_s_per_round: list[float] = []

        anchor_tok = int(anchor.item())
        if anchor_tok in stop_set or max_new_tokens <= 1:
            valid_rounds.append(False)
            accepted_per_round.append(0)
            capacity_per_round.append(0)
            effective_per_round.append(0)
            round_start_positions.append(0)
            draft_s_per_round.append(draft_s)
            verify_s_per_round.append(0.0)
            start = prompt_len + 1
        else:
            while start < max_len:
                if max_len - start <= 1:
                    break
                round_start = start
                cap = min(self.tree_depth, max_len - round_start - 1)
                round_start_positions.append(round_start - prompt_len)

                _sync(device)
                dt0 = time.perf_counter()
                toks, depths, parents = self._build_eagle2_tree(
                    target_embed=target_embed,
                    lm_head=lm_head,
                    d_cache=d_cache,
                    root_hidden=root_hidden,
                    round_start_draft_pos=draft_cursor,
                    all_draft_pos=all_draft_pos,
                    max_depth=cap,
                )
                cur_len = 1 + len(toks)
                if toks:
                    node_toks = torch.tensor(toks, dtype=torch.long, device=device)
                    node_depths = torch.tensor(depths, dtype=torch.long, device=device)
                    v_ids = torch.cat([output_ids[:, start : start + 1], node_toks.unsqueeze(0)], dim=1)
                    v_pos = torch.cat(
                        [all_pos[..., start : start + 1], all_pos.index_select(-1, start + node_depths)],
                        dim=-1,
                    )
                    t_mask = _tree_ancestors_mask(
                        n_prefix=start, parents=parents, device=device, dtype=target_dtype
                    )
                else:
                    v_ids = output_ids[:, start : start + 1]
                    v_pos = all_pos[..., start : start + 1]
                    t_mask = None
                _sync(device)
                d_round_s = time.perf_counter() - dt0

                _sync(device)
                vt0 = time.perf_counter()
                v_out = target(
                    input_ids=v_ids,
                    position_ids=v_pos,
                    attention_mask=t_mask,
                    past_key_values=t_cache,
                    cache_position=torch.arange(start, start + cur_len, device=device),
                    use_cache=True,
                    output_hidden_states=True,
                )
                _sync(device)
                v_round_s = time.perf_counter() - vt0
                verify_s += v_round_s

                post = v_out.logits[0].argmax(dim=-1)
                children: dict[int, list[int]] = {i: [] for i in range(-1, len(parents))}
                for idx_n, p in enumerate(parents):
                    children[p].append(idx_n)

                path: list[int] = []
                cursor = -1
                while True:
                    tok = int(post[0 if cursor == -1 else cursor + 1].item())
                    hit = next((c for c in children.get(cursor, []) if toks[c] == tok), None)
                    if hit is None:
                        bonus = tok
                        break
                    path.append(hit)
                    cursor = hit

                acc_idx = [0] + [i + 1 for i in path]
                acc_t = torch.tensor(acc_idx, dtype=torch.long, device=device)
                emitted = len(acc_idx)
                committed_toks = v_ids.index_select(1, acc_t)
                output_ids[:, start : start + emitted] = committed_toks
                output_ids[:, start + emitted] = bonus
                _compact_dynamic_cache(t_cache, start, acc_idx)
                target_kv_peak = max(target_kv_peak, _dynamic_cache_bytes(t_cache))

                acc_proposals = min(emitted - 1, cap)
                bonus_fits = round_start + acc_proposals + 1 < max_len
                accepted_per_round.append(acc_proposals)
                capacity_per_round.append(cap)
                effective_per_round.append(acc_proposals + int(bonus_fits))
                valid_rounds.append(True)

                emitted_seq = output_ids[0, prompt_len : start + emitted + 1].tolist()
                if any(int(x) in stop_set for x in emitted_seq):
                    draft_s_per_round.append(d_round_s)
                    verify_s_per_round.append(v_round_s)
                    draft_s += d_round_s
                    start += emitted + 1
                    break

                _sync(device)
                dt1 = time.perf_counter()
                cond_commit = v_out.hidden_states[-1].index_select(1, acc_t)
                bonus_t = torch.tensor([[bonus]], dtype=torch.long, device=device)
                next_tok_commit = torch.cat([committed_toks[:, 1:], bonus_t], dim=1)
                commit_fused = self._step_fused_inputs(
                    cond_hidden=cond_commit, next_token_ids=next_tok_commit, target_embed=target_embed
                )
                commit_pos = all_draft_pos[..., draft_cursor : draft_cursor + emitted]
                commit_out = self._layer_forward_cached(
                    commit_fused, position_ids=commit_pos, past_key_values=d_cache
                )
                root_hidden = commit_out[:, -1:, :]
                _sync(device)
                d_commit_s = time.perf_counter() - dt1
                draft_s += d_round_s + d_commit_s
                draft_s_per_round.append(d_round_s + d_commit_s)
                verify_s_per_round.append(v_round_s)
                draft_kv_peak = max(draft_kv_peak, _dynamic_cache_bytes(d_cache))
                start += emitted
                draft_cursor += emitted

        _sync(device)
        total_s = time.perf_counter() - total_t0
        gen_slice = output_ids[:, prompt_len:max_len]
        gen_slice = gen_slice[:, gen_slice[0] != -1]
        out_list = [int(x) for x in gen_slice[0].tolist()]
        for idx_tok, tid in enumerate(out_list):
            if tid in stop_set:
                out_list = out_list[: idx_tok + 1]
                break
        final_tensor = torch.cat(
            [input_ids, torch.tensor([out_list], dtype=torch.long, device=device)], dim=1
        )
        retained_visual_positions = [
            int(p) for p in keep_pos.tolist() if bool(visual_mask[0, p].item())
        ]
        decode_s = max(0.0, total_s - prefill_s)
        self.last_speculative_metrics = {
            "accepted_draft_tokens_per_round": accepted_per_round,
            "full_accepted_draft_tokens_per_round": list(accepted_per_round),
            "proposal_capacity_per_round": capacity_per_round,
            "effective_tokens_per_round": effective_per_round,
            "valid_acceptance_rounds": valid_rounds,
            "round_start_positions": round_start_positions,
            "draft_s_per_round": draft_s_per_round,
            "verify_s_per_round": verify_s_per_round,
            "visual_tokens_retained": kept_vis_cnt,
            "visual_tokens_total": total_vis_cnt,
            "visual_retention_actual": (kept_vis_cnt / total_vis_cnt) if total_vis_cnt > 0 else 1.0,
            "retained_visual_positions": retained_visual_positions,
            "retained_visual_positions_sha256": _sha256_positions(retained_visual_positions),
            "speculative_total_time_s": float(total_s),
            "speculative_decode_time_s": float(decode_s),
            "target_prefill_time_s": float(prefill_s),
            "visual_selection_time_s": float(sel_s),
            "draft_forward_time_s": float(draft_s),
            "target_verifier_time_s": float(verify_s),
            "target_kv_bytes_peak": int(target_kv_peak),
            "draft_kv_bytes_peak": int(draft_kv_peak),
            "draft_kv_len": int(draft_prefix_len),
        }
        return final_tensor

    @torch.inference_mode()
    def capture_attention_case(
        self,
        *,
        target: nn.Module,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        media: Mapping[str, Any],
        prompt_regions: Mapping[str, Sequence[int]],
        target_output_ids: Sequence[int],
        visual_condition: str,
        retention_percentage: float,
        visual_selector: str = "temporal_spatial",
        precomputed_target_hiddens: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None = None,
    ) -> dict[str, Any]:
        """Measure single-layer draft attention mass/density over all regions on target trajectory."""
        device = input_ids.device
        prompt_len = int(input_ids.shape[1])
        visual_ids = [
            int(v)
            for v in (
                getattr(target.config, "image_token_id", None),
                getattr(target.config, "video_token_id", None),
            )
            if v is not None
        ]
        visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for vid in visual_ids:
            visual_mask |= input_ids == vid

        zero_visual = visual_condition == "zero"
        if visual_condition == "full":
            retention_arg: float | None = None
        elif visual_condition in {"cut", "deleted"}:
            retention_arg = 0.0
        elif zero_visual:
            retention_arg = None
        else:
            retention_arg = retention_percentage / 100.0

        keep_mask = _select_keep_mask(
            input_ids,
            position_ids,
            visual_mask,
            visual_ids,
            visual_retention=retention_arg,
            visual_selector=visual_selector,
            zero_visual=zero_visual,
        )
        keep_pos = torch.nonzero(keep_mask[0], as_tuple=False).flatten()
        pos_map = {int(orig_p): new_i for new_i, orig_p in enumerate(keep_pos.tolist())}

        out_ids_list = [int(x) for x in target_output_ids]
        if precomputed_target_hiddens is not None:
            target_last_h, target_first_h, target_mid_h = precomputed_target_hiddens
        else:
            full_ids = torch.cat(
                [input_ids, torch.tensor([out_ids_list], dtype=torch.long, device=device)], dim=1
            )
            starts = position_ids[:, :, -1:] + 1
            gen_offsets = torch.arange(len(out_ids_list), device=device).view(1, 1, -1)
            full_pos = torch.cat([position_ids, starts + gen_offsets], dim=-1) if out_ids_list else position_ids

            with _capture_target_hidden_layers(
                target,
                capture_embed=self.needs_embed_capture,
                capture_mid_layer_idx=self.mid_layer_idx,
            ) as hbuf:
                out = target(
                    input_ids=full_ids,
                    position_ids=full_pos,
                    use_cache=False,
                    logits_to_keep=1,
                    output_hidden_states=("last" not in hbuf),
                    **media,
                )
            target_last_h = hbuf["last"] if "last" in hbuf else out.hidden_states[-1]
            target_first_h = hbuf.get("first")
            target_mid_h = hbuf.get("mid")
            del out

        target_embed = _resolve_target_embed(target)
        anchor = torch.tensor([[out_ids_list[0]]], dtype=torch.long, device=device) if out_ids_list else torch.zeros((1, 1), dtype=torch.long, device=device)
        prefill_fused = self._prefill_fused_inputs(
            target_embed=target_embed,
            input_ids=input_ids,
            keep_pos=keep_pos,
            anchor=anchor,
            target_last_h=target_last_h[:, :prompt_len, :],
            target_first_h=target_first_h[:, :prompt_len, :] if target_first_h is not None else None,
            target_mid_h=target_mid_h[:, :prompt_len, :] if target_mid_h is not None else None,
            visual_mask=visual_mask,
            zero_visual=zero_visual,
        )
        draft_prefix_len = int(keep_pos.numel())
        gen_len = len(out_ids_list)
        starts = position_ids[:, :, -1:] + 1
        gen_offsets = torch.arange(max(gen_len, 1) + 4, device=device).view(1, 1, -1)
        all_pos = torch.cat([position_ids, starts + gen_offsets], dim=-1)
        all_draft_pos, prefill_pos, gen_pos_base = self._draft_position_plan(
            all_pos=all_pos,
            prompt_len=prompt_len,
            keep_pos=keep_pos,
            tail_len=max(gen_len, 1) + 4,
            device=device,
        )
        d_cache = DynamicCache()
        _ = self._layer_forward_cached(
            prefill_fused,
            position_ids=prefill_pos,
            past_key_values=d_cache,
        )

        # Build prompt region index tensors in compacted draft coordinate space
        prompt_region_indices: dict[str, torch.Tensor] = {}
        for rname in ("visual", "question_text", "answer_hint", "other_text", "other_prompt_context"):
            mapped = [pos_map[int(p)] for p in prompt_regions.get(rname, ()) if int(p) in pos_map]
            prompt_region_indices[rname] = torch.tensor(mapped, dtype=torch.long, device=device)

        # Walk generated tokens in chunks of tree_depth to compute exact attention per output third
        third_records: dict[int, list[dict[str, dict[str, float | int | None]]]] = {1: [], 2: [], 3: []}
        band_records: dict[int, list[dict[str, dict[str, float | int | None]]]] = {0: [], 1: [], 2: [], 3: []}
        third_records_by_layer: dict[int, dict[int, list[dict[str, dict[str, float | int | None]]]]] = {}
        band_records_by_layer: dict[int, dict[int, list[dict[str, dict[str, float | int | None]]]]] = {}
        if gen_len > 1:
            gen_cond = target_last_h[:, prompt_len : prompt_len + gen_len - 1, :]
            gen_next = torch.tensor([out_ids_list[1:]], dtype=torch.long, device=device)
            gen_fused = self._step_fused_inputs(
                cond_hidden=gen_cond, next_token_ids=gen_next, target_embed=target_embed
            )
            step = max(1, min(self.tree_depth, 8))
            for g_start in range(0, gen_len - 1, step):
                g_end = min(gen_len - 1, g_start + step)
                q_fused = gen_fused[:, g_start:g_end, :]
                q_pos = all_draft_pos[..., gen_pos_base + g_start : gen_pos_base + g_end]
                q_len = int(q_fused.shape[1])
                past_len = int(d_cache.get_seq_length())
                kv_len = past_len + q_len
                gen_key_idx = torch.arange(draft_prefix_len, past_len, dtype=torch.long, device=device)
                cur_key_idx = torch.arange(past_len, kv_len, dtype=torch.long, device=device)
                region_idx = {
                    **prompt_region_indices,
                    "generated_target_hidden": gen_key_idx,
                    "cached_draft": torch.empty(0, dtype=torch.long, device=device),
                    "current_draft_query": cur_key_idx,
                }
                sub_causal = torch.tril(torch.ones((1, 1, q_len, q_len), dtype=torch.bool, device=device))
                full_mask = torch.cat(
                    [torch.ones((1, 1, q_len, past_len), dtype=torch.bool, device=device), sub_causal],
                    dim=-1,
                )
                third = _output_third(g_start, gen_len)
                band = min(3, g_start // 32)
                layer_stats = self._capture_chunk_all_layers(
                    q_fused,
                    position_ids=q_pos,
                    past_key_values=d_cache,
                    full_mask=full_mask,
                    region_idx=region_idx,
                )
                if layer_stats is not None:
                    for layer_idx, lstat in enumerate(layer_stats):
                        third_records_by_layer.setdefault(layer_idx, {1: [], 2: [], 3: []})[third].append(lstat)
                        band_records_by_layer.setdefault(layer_idx, {0: [], 1: [], 2: [], 3: []})[band].append(lstat)
                    if len(layer_stats) == 1:
                        stats = layer_stats[0]
                    else:
                        stats = {}
                        for rname in layer_stats[0]:
                            ms = [float(ls[rname]["mass"]) for ls in layer_stats if ls[rname]["mass"] is not None]
                            ds = [float(ls[rname]["density"]) for ls in layer_stats if ls[rname]["density"] is not None]
                            stats[rname] = {
                                "key_count": layer_stats[0][rname]["key_count"],
                                "mass": (sum(ms) / len(ms)) if ms else None,
                                "density": (sum(ds) / len(ds)) if ds else None,
                            }
                else:
                    q, k, _v, h_dim = self._compute_layer_qkv(
                        q_fused, position_ids=q_pos, past_key_values=d_cache
                    )
                    stats = _compute_region_attention_stats(
                        q, k, full_mask, region_idx, head_dim=h_dim
                    )
                    third_records_by_layer.setdefault(0, {1: [], 2: [], 3: []})[third].append(stats)
                    band_records_by_layer.setdefault(0, {0: [], 1: [], 2: [], 3: []})[band].append(stats)
                    _ = self._layer_forward_cached(
                        q_fused, position_ids=q_pos, past_key_values=d_cache
                    )
                third_records[third].append(stats)
                band_records[band].append(stats)

        retained_visual_positions = [
            int(p) for p in keep_pos.tolist() if bool(visual_mask[0, p].item())
        ]
        return {
            "actual_visual_tokens": int(visual_mask.sum().item()),
            "draft_context_visual_tokens": len(retained_visual_positions),
            "retained_visual_positions_sha256": _sha256_positions(retained_visual_positions),
            "target_output_sha256": _sha256_tokens(out_ids_list),
            "output_token_count": gen_len,
            "third_records": third_records,
            "band_records": band_records,
            "third_records_by_layer": third_records_by_layer,
            "band_records_by_layer": band_records_by_layer,
        }

    @torch.inference_mode()
    def replay_fixed_trajectory_pair(
        self,
        *,
        target: nn.Module,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        media: Mapping[str, Any],
        target_output_ids: Sequence[int],
        budget: int,
        precomputed_target_hiddens: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None = None,
    ) -> dict[str, Any]:
        """Replay Full vs Cut on identical fixed target tokens and anchors."""
        device = input_ids.device
        prompt_len = int(input_ids.shape[1])
        out_ids_list = [int(x) for x in target_output_ids]
        gen_len = len(out_ids_list)
        if gen_len < 2:
            return {"status": "skipped", "reason": "too_short", "blocks": [], "slots": []}

        visual_ids = [
            int(v)
            for v in (
                getattr(target.config, "image_token_id", None),
                getattr(target.config, "video_token_id", None),
            )
            if v is not None
        ]
        visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for vid in visual_ids:
            visual_mask |= input_ids == vid

        if precomputed_target_hiddens is not None:
            target_last_h, target_first_h, target_mid_h = precomputed_target_hiddens
        else:
            full_ids = torch.cat(
                [input_ids, torch.tensor([out_ids_list], dtype=torch.long, device=device)], dim=1
            )
            starts = position_ids[:, :, -1:] + 1
            gen_offsets = torch.arange(gen_len, device=device).view(1, 1, -1)
            full_pos = torch.cat([position_ids, starts + gen_offsets], dim=-1)

            with _capture_target_hidden_layers(
                target,
                capture_embed=self.needs_embed_capture,
                capture_mid_layer_idx=self.mid_layer_idx,
            ) as hbuf:
                out = target(
                    input_ids=full_ids,
                    position_ids=full_pos,
                    use_cache=False,
                    logits_to_keep=1,
                    output_hidden_states=("last" not in hbuf),
                    **media,
                )
            target_last_h = hbuf["last"] if "last" in hbuf else out.hidden_states[-1]
            target_first_h = hbuf.get("first")
            target_mid_h = hbuf.get("mid")
            del out

        target_embed = _resolve_target_embed(target)
        lm_head = _resolve_target_lm_head(target)
        anchor = torch.tensor([[out_ids_list[0]]], dtype=torch.long, device=device)

        starts = position_ids[:, :, -1:] + 1
        gen_offsets = torch.arange(gen_len + self.tree_depth + 4, device=device).view(1, 1, -1)
        all_pos = torch.cat([position_ids, starts + gen_offsets], dim=-1)

        def run_branch(is_cut: bool) -> tuple[list[list[torch.Tensor]], list[int]]:
            keep_mask = (~visual_mask) if is_cut else torch.ones_like(input_ids, dtype=torch.bool)
            keep_pos = torch.nonzero(keep_mask[0], as_tuple=False).flatten()
            draft_pos, prefill_pos, gen_pos_base = self._draft_position_plan(
                all_pos=all_pos,
                prompt_len=prompt_len,
                keep_pos=keep_pos,
                tail_len=gen_len + self.tree_depth + 4,
                device=device,
            )
            d_cache = DynamicCache()
            prefill_fused = self._prefill_fused_inputs(
                target_embed=target_embed,
                input_ids=input_ids,
                keep_pos=keep_pos,
                anchor=anchor,
                target_last_h=target_last_h[:, :prompt_len, :],
                target_first_h=target_first_h[:, :prompt_len, :] if target_first_h is not None else None,
                target_mid_h=target_mid_h[:, :prompt_len, :] if target_mid_h is not None else None,
                visual_mask=visual_mask,
                zero_visual=False,
            )
            prefill_out = self._layer_forward_cached(
                prefill_fused, position_ids=prefill_pos, past_key_values=d_cache
            )
            logits_by_block: list[list[torch.Tensor]] = []
            block_size = self.tree_depth

            # Block 0 starts at anchor (index 0 in out_ids_list, predicting out_ids_list[1..block_size])
            # Subsequent blocks start at index b = block_size, 2*block_size, ...
            cursor_out = 0
            root_h = prefill_out[:, -1:, :]
            while cursor_out + 1 < gen_len:
                rem = min(block_size, gen_len - 1 - cursor_out)
                block_logits: list[torch.Tensor] = []
                # Slot 1 directly from root_h
                block_logits.append(lm_head(root_h)[0, 0].float().cpu())

                # Unroll slots 2..rem using fixed target tokens (temp cache, cropped after block)
                if rem > 1:
                    entry_len = int(d_cache.get_seq_length())
                    cur_h = root_h
                    for s_idx in range(1, rem):
                        tok = torch.tensor([[out_ids_list[cursor_out + s_idx]]], dtype=torch.long, device=device)
                        step_fused = self._step_fused_inputs(
                            cond_hidden=cur_h, next_token_ids=tok, target_embed=target_embed
                        )
                        s_pos = draft_pos[..., gen_pos_base + cursor_out + s_idx - 1 : gen_pos_base + cursor_out + s_idx]
                        cur_h = self._layer_forward_cached(
                            step_fused, position_ids=s_pos, past_key_values=d_cache
                        )
                        block_logits.append(lm_head(cur_h)[0, 0].float().cpu())
                    _crop_cache(d_cache, entry_len)

                logits_by_block.append(block_logits)

                # Advance committed target hidden states across [cursor_out .. cursor_out + rem - 1]
                next_cursor = cursor_out + rem
                if next_cursor + 1 >= gen_len:
                    break
                cond_adv = target_last_h[:, prompt_len + cursor_out : prompt_len + next_cursor, :]
                tok_adv = torch.tensor([out_ids_list[cursor_out + 1 : next_cursor + 1]], dtype=torch.long, device=device)
                adv_fused = self._step_fused_inputs(
                    cond_hidden=cond_adv, next_token_ids=tok_adv, target_embed=target_embed
                )
                adv_pos = draft_pos[..., gen_pos_base + cursor_out : gen_pos_base + next_cursor]
                adv_out = self._layer_forward_cached(
                    adv_fused, position_ids=adv_pos, past_key_values=d_cache
                )
                root_h = adv_out[:, -1:, :]
                cursor_out = next_cursor

            return logits_by_block, [int(p) for p in keep_pos.tolist() if bool(visual_mask[0, p].item())]

        full_blocks, full_vis = run_branch(is_cut=False)
        cut_blocks, cut_vis = run_branch(is_cut=True)

        slot_rows: list[dict[str, Any]] = []
        cursor_out = 0
        for block_idx, (fb, cb) in enumerate(zip(full_blocks, cut_blocks)):
            full_alive = True
            cut_alive = True
            for s_idx, (fl, cl) in enumerate(zip(fb, cb), 1):
                target_tok = out_ids_list[cursor_out + s_idx]
                f_top = int(fl.argmax().item())
                c_top = int(cl.argmax().item())
                f_hit = f_top == target_tok
                c_hit = c_top == target_tok
                jsd = float(_jsd_bits_from_logits(fl.unsqueeze(0), cl.unsqueeze(0)).item())
                slot_rows.append(
                    {
                        "budget": int(budget),
                        "block_index": block_idx,
                        "slot": s_idx,
                        "target_token_id": target_tok,
                        "jsd_bits_full_vocab": jsd,
                        "top1_changed": float(f_top != c_top),
                        "hit_full": float(f_hit),
                        "hit_cut": float(c_hit),
                        "full_in_risk": full_alive,
                        "full_first_reject": bool(full_alive and not f_hit),
                        "cut_in_risk": cut_alive,
                        "cut_first_reject": bool(cut_alive and not c_hit),
                    }
                )
                full_alive = full_alive and f_hit
                cut_alive = cut_alive and c_hit
            cursor_out += len(fb)

        return {
            "status": "ok",
            "budget": int(budget),
            "target_output_sha256": _sha256_tokens(out_ids_list),
            "full_retained_visual_sha256": _sha256_positions(full_vis),
            "cut_retained_visual_sha256": _sha256_positions(cut_vis),
            "slots": slot_rows,
        }


def _crop_cache(cache: DynamicCache, length: int) -> None:
    if hasattr(cache, "crop"):
        cache.crop(length)
        return
    for i in range(len(cache.key_cache)):
        cache.key_cache[i] = cache.key_cache[i][:, :, :length, :]
        cache.value_cache[i] = cache.value_cache[i][:, :, :length, :]
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = length


def msd_shifted_visual_mask(visual_mask: torch.Tensor) -> torch.Tensor:
    """Return the 1-token left-shifted visual mask aligned to MSD fused prefill inputs."""
    return torch.cat(
        [
            visual_mask[:, 1:],
            torch.zeros((visual_mask.shape[0], 1), dtype=torch.bool, device=visual_mask.device),
        ],
        dim=1,
    )


class MSDSpecAdapter(_BaseTreeDraftAdapter):
    """Adapter for MSD-Qwen2.5VL-3B-Instruct 1/3/5-layer tree drafters."""

    tree_depth = 5
    tree_top_k = 10
    tree_max_nodes = 59
    needs_embed_capture = True
    mid_layer_idx = None

    def __init__(
        self,
        draft: MSDDraftModel,
        checkpoint_path: Path,
        config_path: Path,
        *,
        rope_mode: str = "1d",
    ) -> None:
        super().__init__(checkpoint_path, config_path, rope_mode=rope_mode)
        self.draft = draft

    def _build_1d_positions(self, total_len: int, device: torch.device) -> torch.Tensor:
        return torch.arange(total_len, dtype=torch.long, device=device).view(1, 1, -1).expand(3, 1, -1).contiguous()

    def _prefill_fused_inputs(
        self,
        *,
        target_embed: nn.Module,
        input_ids: torch.Tensor,
        keep_pos: torch.Tensor,
        anchor: torch.Tensor,
        target_last_h: torch.Tensor,
        target_first_h: torch.Tensor | None,
        target_mid_h: torch.Tensor | None,
        visual_mask: torch.Tensor,
        zero_visual: bool,
    ) -> torch.Tensor:
        del target_mid_h
        device = input_ids.device
        if target_first_h is None:
            target_first_h = target_embed(input_ids)
        anchor_emb = target_embed(anchor)
        shifted_embeds = torch.cat([target_first_h[:, 1:, :], anchor_emb], dim=1)
        shifted_vis_mask = msd_shifted_visual_mask(visual_mask)
        draft_dtype = self.draft.fusion_projection.weight.dtype
        keep_cond = target_last_h.index_select(1, keep_pos).to(draft_dtype)
        keep_next = shifted_embeds.index_select(1, keep_pos).to(draft_dtype)
        keep_vmask = shifted_vis_mask.index_select(1, keep_pos)
        keep_vis = torch.zeros_like(keep_next) if zero_visual else keep_next
        return decouple_msd_inputs(
            keep_cond, keep_next, keep_vis, keep_vmask, self.draft.fusion_projection
        )

    def _step_fused_inputs(
        self,
        *,
        cond_hidden: torch.Tensor,
        next_token_ids: torch.Tensor,
        target_embed: nn.Module,
    ) -> torch.Tensor:
        draft_dtype = self.draft.fusion_projection.weight.dtype
        emb = target_embed(next_token_ids).to(draft_dtype)
        zero_vis = torch.zeros(next_token_ids.shape, dtype=torch.bool, device=next_token_ids.device)
        return decouple_msd_inputs(
            cond_hidden.to(draft_dtype), emb, emb, zero_vis, self.draft.fusion_projection
        )

    def _layer_forward_cached(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        past_key_values: DynamicCache,
        sub_mask: torch.Tensor | None = None,
        key_block_mask: torch.Tensor | None = None,
        query_is_visual: torch.Tensor | None = None,
        zero_value_indices: torch.Tensor | None = None,
        visual_logit_bias: tuple[torch.Tensor, float] | None = None,
        dilution_stats_sink: list[dict[str, float]] | None = None,
        dilution_extra_masks: dict[str, torch.Tensor] | None = None,
        chunk_size: int = 2048,
    ) -> torch.Tensor:
        q_len = int(hidden_states.shape[1])
        if sub_mask is None and q_len > chunk_size:
            past_start = int(past_key_values.get_seq_length())
            buf = []
            for start in range(0, q_len, chunk_size):
                end = min(q_len, start + chunk_size)
                c_kbm = (
                    key_block_mask[: past_start + end]
                    if key_block_mask is not None
                    else None
                )
                c_qvis = (
                    query_is_visual[start:end]
                    if query_is_visual is not None
                    else None
                )
                c_vb = (
                    (visual_logit_bias[0][: past_start + end], float(visual_logit_bias[1]))
                    if visual_logit_bias is not None
                    else None
                )
                buf.append(
                    self._layer_forward_cached(
                        hidden_states[:, start:end, :],
                        position_ids=position_ids[..., start:end],
                        past_key_values=past_key_values,
                        sub_mask=None,
                        key_block_mask=c_kbm,
                        query_is_visual=c_qvis,
                        zero_value_indices=zero_value_indices,
                        visual_logit_bias=c_vb,
                        dilution_stats_sink=None,
                        dilution_extra_masks=None,
                        chunk_size=chunk_size,
                    )
                )
            return torch.cat(buf, dim=1)

        out = hidden_states
        for layer_idx, layer in enumerate(self.draft.layers):
            attn = layer.self_attn
            normed = layer.input_layernorm(out)
            q = attn._shape(attn.q_proj(normed), attn.num_heads)
            k = attn._shape(attn.k_proj(normed), attn.num_key_value_heads)
            v = attn._shape(attn.v_proj(normed), attn.num_key_value_heads)
            cos, sin = attn.rotary(normed, position_ids)
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            k, v = past_key_values.update(k, v, layer_idx)
            keep_idx = getattr(self, "context_keep_indices", None)
            if keep_idx is not None and k.shape[2] > q_len:
                prefix_len = int(k.shape[2]) - q_len
                sel = keep_idx.to(device=k.device, dtype=torch.long)
                k = torch.cat((k[:, :, :prefix_len, :].index_select(2, sel), k[:, :, prefix_len:, :]), dim=2)
                v = torch.cat((v[:, :, :prefix_len, :].index_select(2, sel), v[:, :, prefix_len:, :]), dim=2)
            # Non-mutating post-projection V0 intervention (e.g. MSD FV0).
            if zero_value_indices is not None and zero_value_indices.numel() > 0:
                zv = zero_value_indices.to(device=v.device, dtype=torch.long)
                zv = zv[zv < int(v.shape[2])]
                if zv.numel() > 0:
                    v_view = v.clone()
                    v_view[:, :, zv, :] = 0
                else:
                    v_view = v
            else:
                v_view = v
            kv_len = int(k.shape[2])
            g = attn.num_heads // attn.num_key_value_heads
            k_rep = k.repeat_interleave(g, dim=1) if g > 1 else k
            v_rep = v_view.repeat_interleave(g, dim=1) if g > 1 else v_view
            has_block_mask = (
                key_block_mask is not None
                and bool(key_block_mask[:kv_len].any().item())
            )
            vis_k_bias: torch.Tensor | None = None
            bias_val = 0.0
            if visual_logit_bias is not None:
                raw_vk, raw_bv = visual_logit_bias
                bias_val = float(raw_bv)
                raw_vk = raw_vk.to(device=q.device, dtype=torch.bool)
                if int(raw_vk.shape[0]) >= kv_len:
                    vis_k_bias = raw_vk[:kv_len]
                else:
                    pad_len = kv_len - int(raw_vk.shape[0])
                    vis_k_bias = torch.cat(
                        (raw_vk, torch.zeros(pad_len, dtype=torch.bool, device=q.device)), dim=0
                    )
            has_logit_bias = (
                vis_k_bias is not None
                and bias_val != 0.0
                and bool(vis_k_bias.any().item())
            )
            if sub_mask is not None:
                prefix_len = kv_len - sub_mask.shape[-1]
                full_mask = torch.cat(
                    [torch.ones((1, 1, q_len, prefix_len), dtype=torch.bool, device=q.device), sub_mask],
                    dim=-1,
                )
            elif kv_len == q_len and not has_block_mask and not has_logit_bias:
                full_mask = None
            else:
                past_len = kv_len - q_len
                sub_causal = torch.tril(torch.ones((1, 1, q_len, q_len), dtype=torch.bool, device=q.device))
                full_mask = torch.cat(
                    [torch.ones((1, 1, q_len, past_len), dtype=torch.bool, device=q.device), sub_causal],
                    dim=-1,
                )
            if query_is_visual is None:
                q_nonvis = torch.ones(q_len, dtype=torch.bool, device=q.device)
            else:
                q_nonvis = ~query_is_visual[:q_len].to(device=q.device, dtype=torch.bool)
            if has_block_mask:
                kbm = key_block_mask[:kv_len].to(device=q.device, dtype=torch.bool)
                # Block visual keys across BOTH prior prefix and current chunk for non-visual queries only.
                block_2d = q_nonvis.unsqueeze(-1) & kbm.unsqueeze(0)
                full_mask = full_mask & (~block_2d.view(1, 1, q_len, kv_len))
                # Ensure no row is entirely masked (e.g., defensive self-key guard for visual-only rows).
                empty_rows = ~full_mask.any(dim=-1, keepdim=True)
                if bool(empty_rows.any().item()):
                    past_len = kv_len - q_len
                    q_idx = torch.arange(q_len, device=q.device)
                    safe_self = torch.zeros_like(full_mask)
                    safe_self[:, :, q_idx, past_len + q_idx] = True
                    full_mask = full_mask | (empty_rows & safe_self)

            scale = 1.0 / math.sqrt(attn.head_dim)
            if dilution_stats_sink is not None and vis_k_bias is not None:
                vis_pos = torch.nonzero(vis_k_bias, as_tuple=False).flatten()
                nv_pos = torch.nonzero(~vis_k_bias, as_tuple=False).flatten()
                n_vis = int(vis_pos.numel())
                n_nv = int(nv_pos.numel())
                q_nv_idx = torch.nonzero(q_nonvis, as_tuple=False).flatten()
                if q_nv_idx.numel() > 0:
                    q_stat = q[0].index_select(1, q_nv_idx).float()
                    scores = torch.matmul(q_stat, k_rep[0].float().transpose(-2, -1)) * scale
                    if has_logit_bias:
                        scores.index_add_(
                            -1,
                            vis_pos,
                            torch.full(
                                (scores.shape[0], scores.shape[1], n_vis),
                                bias_val,
                                dtype=torch.float32,
                                device=scores.device,
                            ),
                        )
                    if full_mask is not None:
                        m_stat = full_mask[0, 0].index_select(0, q_nv_idx)
                        scores = scores.masked_fill(~m_stat.unsqueeze(0), float("-inf"))
                    elif q_len > 1:
                        c_mask = torch.tril(
                            torch.ones((q_len, kv_len), dtype=torch.bool, device=scores.device)
                        ).index_select(0, q_nv_idx)
                        scores = scores.masked_fill(~c_mask.unsqueeze(0), float("-inf"))
                    h_old_mean = float("nan")
                    k_eff_old_mean = float("nan")
                    extra_rec: dict[str, float] = {}
                    if n_vis > 0 and n_nv > 0:
                        s_vis = scores.index_select(-1, vis_pos)
                        lse_v = torch.logsumexp(s_vis, dim=-1)
                        lse_nv = torch.logsumexp(scores.index_select(-1, nv_pos), dim=-1)
                        d_h = lse_v - lse_nv
                        p_v = torch.sigmoid(d_h)
                        finite_dh = d_h[torch.isfinite(d_h)]
                        d_h_mean = float(finite_dh.mean().item()) if finite_dh.numel() else float("nan")
                        p_v_mean = float(p_v.mean().item())
                        lp_vis = F.log_softmax(s_vis, dim=-1)
                        h_vis = (-(lp_vis.exp() * lp_vis).sum(dim=-1)).clamp_min(0.0)
                        h_old_mean = float(h_vis.mean().item())
                        k_eff_old_mean = float(torch.exp(h_vis).mean().item())
                    elif n_vis > 0:
                        d_h_mean = float("inf")
                        p_v_mean = 1.0
                        lp_vis = F.log_softmax(scores.index_select(-1, vis_pos), dim=-1)
                        h_vis = (-(lp_vis.exp() * lp_vis).sum(dim=-1)).clamp_min(0.0)
                        h_old_mean = float(h_vis.mean().item())
                        k_eff_old_mean = float(torch.exp(h_vis).mean().item())
                    else:
                        d_h_mean = float("-inf")
                        p_v_mean = 0.0
                    if dilution_extra_masks:
                        w_stat = torch.softmax(scores, dim=-1)
                        for m_name, m_tensor in dilution_extra_masks.items():
                            em = m_tensor.to(device=scores.device, dtype=torch.bool)
                            if int(em.shape[0]) >= kv_len:
                                em = em[:kv_len]
                            else:
                                em = torch.cat(
                                    (em, torch.zeros(kv_len - int(em.shape[0]), dtype=torch.bool, device=scores.device)),
                                    dim=0,
                                )
                            m_pos = torch.nonzero(em, as_tuple=False).flatten()
                            nm_pos = torch.nonzero(~em, as_tuple=False).flatten()
                            if m_pos.numel() > 0:
                                extra_rec[f"p_{m_name}_mean"] = float(
                                    w_stat.index_select(-1, m_pos).sum(dim=-1).mean().item()
                                )
                                if nm_pos.numel() > 0:
                                    lse_m = torch.logsumexp(scores.index_select(-1, m_pos), dim=-1)
                                    lse_nm = torch.logsumexp(scores.index_select(-1, nm_pos), dim=-1)
                                    ed = lse_m - lse_nm
                                    fin_ed = ed[torch.isfinite(ed)]
                                    extra_rec[f"d_h_{m_name}_mean"] = (
                                        float(fin_ed.mean().item()) if fin_ed.numel() else float("nan")
                                    )
                                else:
                                    extra_rec[f"d_h_{m_name}_mean"] = float("inf")
                            else:
                                extra_rec[f"p_{m_name}_mean"] = 0.0
                                extra_rec[f"d_h_{m_name}_mean"] = float("-inf")
                else:
                    d_h_mean = float("nan")
                    p_v_mean = float("nan")
                    h_old_mean = float("nan")
                    k_eff_old_mean = float("nan")
                    extra_rec = {}
                rec_msd: dict[str, float] = {
                    "layer_idx": int(layer_idx),
                    "n_vis": n_vis,
                    "n_nonvis": n_nv,
                    "d_h_mean": d_h_mean,
                    "p_v_mean": p_v_mean,
                    "h_old_mean": h_old_mean,
                    "k_eff_old_mean": k_eff_old_mean,
                }
                rec_msd.update(extra_rec)
                dilution_stats_sink.append(rec_msd)

            if has_logit_bias:
                assert full_mask is not None and vis_k_bias is not None
                bias_2d = (q_nonvis.unsqueeze(-1) & vis_k_bias.unsqueeze(0)).view(
                    1, 1, q_len, kv_len
                ).to(dtype=q.dtype) * bias_val
                add_mask = (
                    torch.zeros((1, 1, q_len, kv_len), dtype=q.dtype, device=q.device).masked_fill(
                        ~full_mask, torch.finfo(q.dtype).min
                    )
                    + bias_2d
                )
                att = F.scaled_dot_product_attention(
                    q, k_rep, v_rep, attn_mask=add_mask, scale=scale
                )
            elif full_mask is None:
                att = F.scaled_dot_product_attention(
                    q, k_rep, v_rep, attn_mask=None, is_causal=(q_len > 1), scale=scale
                )
            else:
                att = F.scaled_dot_product_attention(
                    q, k_rep, v_rep, attn_mask=full_mask, scale=scale
                )
            out = out + attn.o_proj(att.transpose(1, 2).contiguous().view(1, q_len, -1))
            out = out + layer.mlp(layer.post_attention_layernorm(out))
        return out

    def _capture_chunk_all_layers(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        past_key_values: DynamicCache,
        full_mask: torch.Tensor,
        region_idx: dict[str, torch.Tensor],
    ) -> list[dict[str, dict[str, float | int | None]]]:
        q_len = int(hidden_states.shape[1])
        out = hidden_states
        layer_stats: list[dict[str, dict[str, float | int | None]]] = []
        for layer_idx, layer in enumerate(self.draft.layers):
            attn = layer.self_attn
            normed = layer.input_layernorm(out)
            q = attn._shape(attn.q_proj(normed), attn.num_heads)
            k = attn._shape(attn.k_proj(normed), attn.num_key_value_heads)
            v = attn._shape(attn.v_proj(normed), attn.num_key_value_heads)
            cos, sin = attn.rotary(normed, position_ids)
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            k, v = past_key_values.update(k, v, layer_idx)
            layer_stats.append(
                _compute_region_attention_stats(
                    q, k, full_mask, region_idx, head_dim=attn.head_dim
                )
            )
            g = attn.num_heads // attn.num_key_value_heads
            k_rep = k.repeat_interleave(g, dim=1) if g > 1 else k
            v_rep = v.repeat_interleave(g, dim=1) if g > 1 else v
            att = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=full_mask, scale=1.0 / math.sqrt(attn.head_dim)
            )
            out = out + attn.o_proj(att.transpose(1, 2).contiguous().view(1, q_len, -1))
            out = out + layer.mlp(layer.post_attention_layernorm(out))
        return layer_stats

    def _compute_layer_qkv(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        past_key_values: DynamicCache,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        layer = self.draft.layers[0]
        attn = layer.self_attn
        normed = layer.input_layernorm(hidden_states)
        q = attn._shape(attn.q_proj(normed), attn.num_heads)
        k = attn._shape(attn.k_proj(normed), attn.num_key_value_heads)
        v = attn._shape(attn.v_proj(normed), attn.num_key_value_heads)
        cos, sin = attn.rotary(normed, position_ids)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        pairs = _iter_cache_layers(past_key_values)
        if pairs:
            k_past, v_past = pairs[0]
            k_full = torch.cat([k_past, k], dim=2)
            v_full = torch.cat([v_past, v], dim=2)
        else:
            k_full, v_full = k, v
        return q, k_full, v_full, attn.head_dim


class SparrowSpecAdapter(_BaseTreeDraftAdapter):
    """Adapter for Sparrow-Qwen2.5-VL-3B-Instruct (IVSB hidden_states[18] + cnets_sparrow)."""

    tree_depth = 3
    tree_top_k = 8
    tree_max_nodes = 30
    needs_embed_capture = False
    mid_layer_idx = 17  # hidden_states[18] == output of decoder layer 17

    def __init__(self, draft: nn.Module, checkpoint_path: Path, config_path: Path) -> None:
        super().__init__(checkpoint_path, config_path)
        self.draft = draft

    def _prefill_fused_inputs(
        self,
        *,
        target_embed: nn.Module,
        input_ids: torch.Tensor,
        keep_pos: torch.Tensor,
        anchor: torch.Tensor,
        target_last_h: torch.Tensor,
        target_first_h: torch.Tensor | None,
        target_mid_h: torch.Tensor | None,
        visual_mask: torch.Tensor,
        zero_visual: bool,
    ) -> torch.Tensor:
        del target_first_h
        device = input_ids.device
        # Next-token sequence aligned across kept positions (final kept row predicts anchor)
        kept_orig_ids = input_ids.index_select(1, keep_pos)
        next_kept_ids = torch.cat([kept_orig_ids[:, 1:], anchor], dim=1)
        next_kept_pos = torch.cat(
            [keep_pos[1:], torch.tensor([input_ids.shape[1]], dtype=torch.long, device=device)], dim=0
        )
        # Visual mask for the next token (anchor is never visual)
        extended_vmask = torch.cat([visual_mask[0], torch.zeros(1, dtype=torch.bool, device=device)], dim=0)
        next_is_vis = extended_vmask.index_select(0, next_kept_pos)

        draft_dtype = self.draft.fc.weight.dtype
        next_emb = self.draft.embed_tokens(next_kept_ids).to(draft_dtype)
        normed_emb = self.draft.input_layernorm(next_emb)
        keep_cond = target_last_h.index_select(1, keep_pos).to(draft_dtype)
        fused = self.draft.fc(torch.cat((normed_emb, keep_cond), dim=-1))

        if next_is_vis.any():
            if zero_visual:
                fused[:, next_is_vis, :] = 0
            elif target_mid_h is not None:
                # next_kept_pos where next_is_vis is True are guaranteed < input_ids.shape[1]
                vis_orig_pos = next_kept_pos[next_is_vis]
                fused[:, next_is_vis, :] = target_mid_h.index_select(1, vis_orig_pos).to(fused.dtype)
        return fused

    def _step_fused_inputs(
        self,
        *,
        cond_hidden: torch.Tensor,
        next_token_ids: torch.Tensor,
        target_embed: nn.Module,
    ) -> torch.Tensor:
        del target_embed
        draft_dtype = self.draft.fc.weight.dtype
        emb = self.draft.embed_tokens(next_token_ids).to(draft_dtype)
        normed_emb = self.draft.input_layernorm(emb)
        return self.draft.fc(torch.cat((normed_emb, cond_hidden.to(draft_dtype)), dim=-1))

    def _layer_forward_cached(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        past_key_values: DynamicCache,
        sub_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from sparrow.model.cnets_sparrow import apply_rotary_pos_emb, repeat_kv

        layer = self.draft.layers[0]
        attn = layer.self_attn
        q_len = int(hidden_states.shape[1])
        # Chunk prefill for long sequences to avoid quadratic mask memory
        if sub_mask is None and q_len > 2048:
            buf = []
            for start in range(0, q_len, 2048):
                end = min(q_len, start + 2048)
                buf.append(
                    self._layer_forward_cached(
                        hidden_states[:, start:end, :],
                        position_ids=position_ids[:, start:end],
                        past_key_values=past_key_values,
                        sub_mask=None,
                    )
                )
            return torch.cat(buf, dim=1)

        residual = hidden_states
        q = attn.q_proj(hidden_states).view(1, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(hidden_states).view(1, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(hidden_states).view(1, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)

        kv_seq_len = int(position_ids.max().item()) + 1
        cos, sin = attn.rotary_emb(v, seq_len=kv_seq_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)
        k, v = past_key_values.update(k, v, 0)
        keep_idx = getattr(self, "context_keep_indices", None)
        if keep_idx is not None and k.shape[2] > q_len:
            prefix_len = int(k.shape[2]) - q_len
            sel = keep_idx.to(device=k.device, dtype=torch.long)
            k = torch.cat((k[:, :, :prefix_len, :].index_select(2, sel), k[:, :, prefix_len:, :]), dim=2)
            v = torch.cat((v[:, :, :prefix_len, :].index_select(2, sel), v[:, :, prefix_len:, :]), dim=2)
        kv_len = k.shape[2]
        k_rep = repeat_kv(k, attn.num_key_value_groups)
        v_rep = repeat_kv(v, attn.num_key_value_groups)
        if sub_mask is not None:
            prefix_len = kv_len - sub_mask.shape[-1]
            full_mask = torch.cat(
                [torch.ones((1, 1, q_len, prefix_len), dtype=torch.bool, device=q.device), sub_mask],
                dim=-1,
            )
        else:
            past_len = kv_len - q_len
            sub_causal = torch.tril(torch.ones((1, 1, q_len, q_len), dtype=torch.bool, device=q.device))
            full_mask = torch.cat(
                [torch.ones((1, 1, q_len, past_len), dtype=torch.bool, device=q.device), sub_causal],
                dim=-1,
            )
        att = F.scaled_dot_product_attention(
            q.contiguous(), k_rep.contiguous(), v_rep.contiguous(), attn_mask=full_mask
        )
        hidden_states = residual + attn.o_proj(att.transpose(1, 2).contiguous().reshape(1, q_len, attn.hidden_size))
        hidden_states = hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states))
        return hidden_states

    def _compute_layer_qkv(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        past_key_values: DynamicCache,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        from sparrow.model.cnets_sparrow import apply_rotary_pos_emb

        layer = self.draft.layers[0]
        attn = layer.self_attn
        q_len = int(hidden_states.shape[1])
        q = attn.q_proj(hidden_states).view(1, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(hidden_states).view(1, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(hidden_states).view(1, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        kv_seq_len = int(position_ids.max().item()) + 1
        cos, sin = attn.rotary_emb(v, seq_len=kv_seq_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)
        pairs = _iter_cache_layers(past_key_values)
        if pairs:
            k_past, v_past = pairs[0]
            k_full = torch.cat([k_past, k], dim=2)
            v_full = torch.cat([v_past, v], dim=2)
        else:
            k_full, v_full = k, v
        return q, k_full, v_full, attn.head_dim


def load_msd_3b_d1_adapter(
    checkpoint_path: str | Path,
    config_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> MSDSpecAdapter:
    ckpt_file = resolve_msd_sparrow_checkpoint_path(Path(checkpoint_path))
    cfg_payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    cfg = MSDConfig(
        vocab_size=int(cfg_payload.get("vocab_size", 151936)),
        hidden_size=int(cfg_payload.get("hidden_size", 2048)),
        intermediate_size=int(cfg_payload.get("intermediate_size", 11008)),
        num_hidden_layers=int(cfg_payload.get("num_hidden_layers", 1)),
        num_attention_heads=int(cfg_payload.get("num_attention_heads", 16)),
        num_key_value_heads=int(cfg_payload.get("num_key_value_heads", 2)),
        head_dim=int(cfg_payload.get("head_dim", 128)),
        max_position_embeddings=int(cfg_payload.get("max_position_embeddings", 32768)),
        rms_norm_eps=float(cfg_payload.get("rms_norm_eps", 1e-6)),
        rope_theta=float(cfg_payload.get("rope_theta", 1_000_000.0)),
        mrope_section=list(cfg_payload.get("mrope_section") or [16, 24, 24]),
        attention_bias=bool(cfg_payload.get("attention_bias", True)),
    )
    draft = MSDDraftModel(cfg)
    if ckpt_file.name == "training_state.pt":
        raw_obj = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    else:
        raw_obj = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    raw_sd = raw_obj["draft_state_dict"] if isinstance(raw_obj, dict) and "draft_state_dict" in raw_obj else raw_obj
    mapped: dict[str, Any] = {}
    for k, v in _strip_state_dict_prefix(raw_sd).items():
        if k.startswith("fc."):
            mapped["fusion_projection." + k[len("fc.") :]] = v
        else:
            mapped[k] = v
    incompatible = draft.load_state_dict(mapped, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing = [k for k in incompatible.missing_keys if k != "embed_tokens.weight"]
    if missing or unexpected:
        raise RuntimeError(f"MSD checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    # MSDSpecAdapter always resolves token embeddings via target_embed; drop duplicate ~622MB table.
    draft.embed_tokens = None  # type: ignore[assignment]
    rope_mode = str(cfg_payload.get("rope_mode", "1d"))
    draft = draft.to(device=device, dtype=dtype).eval()
    return MSDSpecAdapter(draft, ckpt_file, Path(config_path), rope_mode=rope_mode)


load_msd_adapter = load_msd_3b_d1_adapter


def load_sparrow_3b_adapter(
    checkpoint_path: str | Path,
    config_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> SparrowSpecAdapter:
    from sparrow.model.cnets_sparrow import Model as SparrowDraftModel
    from sparrow.model.configs import EConfig

    ckpt_file = resolve_msd_sparrow_checkpoint_path(Path(checkpoint_path))
    econfig = EConfig.from_pretrained(str(config_path))
    if isinstance(getattr(econfig, "rope_scaling", None), dict) and "type" not in econfig.rope_scaling:
        econfig.rope_scaling = None
    draft = SparrowDraftModel(econfig, load_emb=False)
    raw_sd = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    draft.load_state_dict(_strip_state_dict_prefix(raw_sd), strict=True)
    draft = draft.to(device=device, dtype=dtype).eval()
    return SparrowSpecAdapter(draft, ckpt_file, Path(config_path))


def load_diagnostic_draft_adapter(
    checkpoint_path: str | Path,
    config_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> _BaseTreeDraftAdapter:
    cfg_path = Path(config_path)
    if is_msd_export_config(cfg_path):
        return load_msd_3b_d1_adapter(checkpoint_path, cfg_path, device=device, dtype=dtype)
    if is_sparrow_export_config(cfg_path):
        return load_sparrow_3b_adapter(checkpoint_path, cfg_path, device=device, dtype=dtype)
    raise ValueError(f"Unsupported MSD/Sparrow draft config: {cfg_path}")
