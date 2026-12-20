"""Shared Target hook capture, L18 causal prompt attention, E2 KV interventions, and E4 pooling."""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_multimodal_rotary_pos_emb,
)

from specforge.modeling.draft.dflash import extract_context_feature
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    _crop_cache,
    _resolve_target_lm_layers,
)


def _target_layer_indices_for_draft(draft: Any) -> list[int]:
    """Return decoder layer indices corresponding to ``extract_context_feature`` (offset=1)."""
    raw_ids = list(getattr(draft, "target_layer_ids", ()))
    if getattr(draft, "conditioning_type", None) == "modality_specific":
        raw_ids += list(getattr(draft, "visual_target_layer_ids", ()))
        raw_ids += list(getattr(draft, "text_target_layer_ids", ()))
    return sorted({int(lid) for lid in raw_ids})


@contextmanager
def capture_target_layers_no_full_stack(
    target: nn.Module,
    layer_ids: Sequence[int],
    *,
    capture_l18_prompt_q_pos: int | None = None,
    l18_layer_idx: int = 17,
    l18_visual_positions: torch.Tensor | None = None,
) -> Iterator[dict[str, Any]]:
    """Capture only required decoder layer outputs (+ optional L18 prompt-only attention).

    Avoids ``output_hidden_states=True`` and ``output_attentions=True`` at 25K,
    saving ~3.1 GiB VRAM while matching ``hidden_states[lid + 1]`` bit-for-bit.
    """
    lm_layers = _resolve_target_lm_layers(target)
    needed = sorted({int(x) for x in layer_ids})
    buf: dict[str, Any] = {"layers": {}, "l18_vis_scores": None}
    handles = []
    q_store: dict[str, torch.Tensor] = {}

    try:
        for lid in needed:
            if lid < 0 or lid >= len(lm_layers):
                raise ValueError(f"Layer index {lid} out of range [0, {len(lm_layers) - 1}]")

            def _make_out_hook(layer_id: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    buf["layers"][layer_id] = t.detach()
                return _hook

            handles.append(lm_layers[lid].register_forward_hook(_make_out_hook(lid)))

        if capture_l18_prompt_q_pos is not None:
            attn_mod = lm_layers[l18_layer_idx].self_attn
            q_pos = int(capture_l18_prompt_q_pos)

            def _q_hook(_m: Any, _inp: Any, out: Any) -> None:
                q_store["q"] = out[:, q_pos : q_pos + 1, :].detach()

            def _k_hook(_m: Any, _inp: Any, out: Any) -> None:
                # Only keep prefix [0..q_pos+1) so ZERO answer/future leakage can occur.
                q_store["k"] = out[:, : q_pos + 1, :].detach()

            def _attn_hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], _out: Any) -> None:
                q_raw = q_store.pop("q", None)
                k_raw = q_store.pop("k", None)
                if q_raw is None or k_raw is None:
                    raise RuntimeError("L18 Q/K projection hooks did not fire")
                pos_emb = kwargs.get("position_embeddings")
                if pos_emb is None and len(args) > 7:
                    pos_emb = args[7]
                if pos_emb is None:
                    raise RuntimeError("L18 attention missing position_embeddings")
                cos_full, sin_full = pos_emb
                head_dim = int(module.head_dim)
                n_q = int(module.config.num_attention_heads) if hasattr(module, "config") else int(q_raw.shape[-1] // head_dim)
                n_k = int(module.config.num_key_value_heads) if hasattr(module, "config") else int(k_raw.shape[-1] // head_dim)
                q = q_raw.view(1, 1, n_q, head_dim).transpose(1, 2)
                k = k_raw.view(1, q_pos + 1, n_k, head_dim).transpose(1, 2)
                # Slice M-RoPE cos/sin to exact positions (supports [3, 1, S, D] or [3, S, D]).
                cos_q = cos_full[..., q_pos : q_pos + 1, :]
                sin_q = sin_full[..., q_pos : q_pos + 1, :]
                cos_k = cos_full[..., : q_pos + 1, :]
                sin_k = sin_full[..., : q_pos + 1, :]
                mrope_sec = module.rope_scaling["mrope_section"]
                q_rot, _ = apply_multimodal_rotary_pos_emb(q, q, cos_q, sin_q, mrope_sec)
                _, k_rot = apply_multimodal_rotary_pos_emb(k, k, cos_k, sin_k, mrope_sec)
                scores = compute_chunked_causal_attention_probs(
                    q_rot, k_rot, scaling=1.0 / math.sqrt(head_dim), chunk_size=4096
                )  # [q_pos + 1]
                if l18_visual_positions is not None:
                    vp = l18_visual_positions.to(device=scores.device, dtype=torch.long)
                    if vp.numel() > 0 and int(vp.max().item()) > q_pos:
                        raise RuntimeError("L18 visual position exceeds instruction query position (leakage guard)")
                    buf["l18_vis_scores"] = scores.index_select(0, vp).detach().cpu()
                else:
                    buf["l18_vis_scores"] = scores.detach().cpu()

            handles.append(attn_mod.q_proj.register_forward_hook(_q_hook))
            handles.append(attn_mod.k_proj.register_forward_hook(_k_hook))
            handles.append(attn_mod.register_forward_hook(_attn_hook, with_kwargs=True))

        yield buf
    finally:
        for h in handles:
            h.remove()


def compute_chunked_causal_attention_probs(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    *,
    scaling: float,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Compute exact head-mean FP32 softmax probabilities over keys for 1 query token."""
    _, n_q, _, _ = q_rot.shape
    n_k = int(k_rot.shape[1])
    kv_len = int(k_rot.shape[2])
    g = n_q // n_k
    max_s = torch.full((n_q,), float("-inf"), dtype=torch.float32, device=q_rot.device)
    logits_chunks: list[torch.Tensor] = []
    qf = q_rot[0, :, 0, :].float()  # [Hq, D]
    for s in range(0, kv_len, chunk_size):
        e = min(kv_len, s + chunk_size)
        kc = k_rot[0, :, s:e, :].float()  # [Hk, C, D]
        if g > 1:
            kc = kc.repeat_interleave(g, dim=0)
        sc = torch.einsum("hd,hcd->hc", qf, kc) * scaling  # [Hq, C]
        max_s = torch.maximum(max_s, sc.max(dim=-1).values)
        logits_chunks.append(sc)
    denom = torch.zeros((n_q,), dtype=torch.float32, device=q_rot.device)
    for sc in logits_chunks:
        denom += torch.exp(sc - max_s.unsqueeze(-1)).sum(dim=-1)
    probs_parts = [
        (torch.exp(sc - max_s.unsqueeze(-1)) / denom.unsqueeze(-1)).mean(dim=0)
        for sc in logits_chunks
    ]
    return torch.cat(probs_parts, dim=0)


def pack_captured_context_feature(
    captured_layers: dict[int, torch.Tensor],
    layer_ids: Sequence[int],
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Pack ``captured_layers[lid]`` matching ``extract_context_feature`` (offset=1)."""
    parts = []
    for lid in layer_ids:
        t = captured_layers[int(lid)]
        if dtype is not None:
            t = t.to(device=device, dtype=dtype)
        else:
            t = t.to(device=device)
        parts.append(t)
    return torch.cat(parts, dim=-1)


def compute_t1_target_token_logp(
    logits_tail: torch.Tensor,
    target_ids: Sequence[int],
    prompt_len: int,
    gen_len: int,
) -> list[float]:
    """Compute exact per-token ``log p_T(y_t | V, y_<t)`` for ``t in 0..gen_len-1``.

    In teacher-forced forward over ``[prompt, target_ids]`` with
    ``logits_to_keep = gen_len + 1``, row ``0`` is at position ``prompt_len - 1``
    (predicting ``target_ids[0]``), and row ``t`` predicts ``target_ids[t]``.
    """
    n_rows = int(logits_tail.shape[0])
    start = n_rows - (gen_len + 1)
    if start < 0:
        raise ValueError(f"logits_tail has {n_rows} rows, need >= {gen_len + 1}")
    out: list[float] = []
    for t in range(gen_len):
        row = logits_tail[start + t].float()
        lp = F.log_softmax(row, dim=-1)
        out.append(float(lp[int(target_ids[t])].item()))
    return out


def build_a5_media_variant(
    target_kwargs: dict[str, Any],
    *,
    variant: str,
    donor_pixel_values_videos: torch.Tensor | None = None,
    noise_seed: int = 20261219,
) -> dict[str, Any]:
    """Build A5 (G/A/N/S) media dict keeping ``video_grid_thw`` and shapes identical."""
    out = {k: v for k, v in target_kwargs.items() if k != "attention_mask"}
    pv = target_kwargs["pixel_values_videos"]
    if variant == "G":
        return out
    if variant == "A":
        # Spatial/frame-wise average (zero-variance mean color frame)
        mean_val = pv.float().mean(dim=0, keepdim=True).to(dtype=pv.dtype).expand_as(pv).contiguous()
        out["pixel_values_videos"] = mean_val
        return out
    if variant == "N":
        # Gaussian noise matched to per-channel mean/std of real video patches
        gen = torch.Generator(device=pv.device).manual_seed(noise_seed)
        mu = pv.float().mean(dim=0, keepdim=True)
        sd = pv.float().std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        noise = torch.randn(pv.shape, generator=gen, device=pv.device, dtype=torch.float32) * sd + mu
        out["pixel_values_videos"] = noise.to(dtype=pv.dtype).contiguous()
        return out
    if variant == "S":
        if donor_pixel_values_videos is None:
            raise ValueError("A5 variant S requires donor_pixel_values_videos")
        if tuple(donor_pixel_values_videos.shape) != tuple(pv.shape):
            raise ValueError(
                f"Donor pixel_values_videos shape {tuple(donor_pixel_values_videos.shape)} "
                f"!= recipient shape {tuple(pv.shape)}"
            )
        out["pixel_values_videos"] = donor_pixel_values_videos.to(device=pv.device, dtype=pv.dtype)
        return out
    raise ValueError(f"Unknown A5 variant: {variant}")


def build_voronoi_pooled_visual_hidden(
    projected_visual_hidden: torch.Tensor,
    visual_coords: torch.Tensor,
    rep_local_indices: torch.Tensor,
) -> tuple[torch.Tensor, list[int]]:
    """Mean-pool post-``hidden_norm``, pre-``k_proj/v_proj`` visual features onto K reps.

    Assigns every visual token in ``[0..L-1]`` to its nearest representative in
    normalized ``(t, h, w)`` M-RoPE space (exact representative assigned to itself).
    """
    # projected_visual_hidden: [L, H], visual_coords: [3, L], rep_local_indices: [K]
    L = int(projected_visual_hidden.shape[0])
    rep_idx = rep_local_indices.to(device=projected_visual_hidden.device, dtype=torch.long)
    K = int(rep_idx.numel())
    if K == 0:
        return projected_visual_hidden[:0], []
    if K >= L:
        return projected_visual_hidden.clone(), [1] * L

    coords = visual_coords.to(device=projected_visual_hidden.device, dtype=torch.float32).transpose(0, 1)  # [L, 3]
    spans = (coords.max(dim=0).values - coords.min(dim=0).values).clamp_min(1.0)
    coords_n = (coords - coords.min(dim=0).values) / spans
    rep_coords = coords_n.index_select(0, rep_idx)  # [K, 3]

    # Chunked nearest-neighbor assignment avoids [L, K] blowup when L=25K, K=256 (only 25 MB anyway).
    assign = torch.empty((L,), dtype=torch.long, device=projected_visual_hidden.device)
    chunk = 4096
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        d = torch.cdist(coords_n[s:e], rep_coords, p=2.0)
        assign[s:e] = d.argmin(dim=-1)
    # Guarantee every representative anchors its own cluster.
    assign[rep_idx] = torch.arange(K, device=assign.device, dtype=torch.long)

    sums = torch.zeros((K, projected_visual_hidden.shape[1]), dtype=torch.float32, device=projected_visual_hidden.device)
    sums.index_add_(0, assign, projected_visual_hidden.float())
    counts = torch.bincount(assign, minlength=K).clamp_min(1)
    pooled = (sums / counts.unsqueeze(-1).float()).to(dtype=projected_visual_hidden.dtype)
    return pooled, [int(x) for x in counts.tolist()]


def build_pooled_visual_kv_bank(
    draft: Any,
    projected_visual_full: torch.Tensor,
    visual_positions_prompt: torch.Tensor,
    all_positions: torch.Tensor,
    rep_local_indices: torch.Tensor,
    *,
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Project pooled post-``hidden_norm`` visual features with exact representative M-RoPE."""
    from specforge.modeling.draft.dflash import apply_rotary_pos_emb

    vis_pos = visual_positions_prompt.to(device=device, dtype=torch.long)
    vis_coords = all_positions[:, 0, :].index_select(1, vis_pos)  # [3, L]
    pooled_h, cluster_sizes = build_voronoi_pooled_visual_hidden(
        projected_visual_full.to(device=device),
        vis_coords,
        rep_local_indices,
    )
    rep_prompt_pos = vis_pos.index_select(0, rep_local_indices.to(device=device, dtype=torch.long))
    rep_pos_ids = all_positions[..., rep_prompt_pos].to(device=device)
    dummy_in = pooled_h.unsqueeze(0)
    cos, sin = draft.rotary_emb(dummy_in, rep_pos_ids)
    kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for layer_idx, layer in enumerate(draft.layers):
        attn = layer.self_attn
        k_p = attn.k_proj(dummy_in).view(1, -1, attn.config.num_key_value_heads, attn.head_dim)
        v_p = attn.v_proj(dummy_in).view(1, -1, attn.config.num_key_value_heads, attn.head_dim)
        k_p = attn.k_norm(k_p).transpose(1, 2)
        v_p = v_p.transpose(1, 2)
        _, k_rot = apply_rotary_pos_emb(k_p, k_p, cos, sin)
        kv_by_layer[layer_idx] = (k_rot.detach(), v_p.detach())
    return {"kv": kv_by_layer, "cluster_sizes": cluster_sizes}


@torch.inference_mode()
def advance_dflash_cache(
    draft: Any,
    cache: DynamicCache,
    full_target_hidden: torch.Tensor,
    all_positions: torch.Tensor,
    target_embed: nn.Module,
    cur_len: int,
    next_len: int,
    *,
    device: torch.device,
    draft_dtype: torch.dtype,
    full_vis_mask: torch.Tensor | None = None,
) -> None:
    """Append ``[cur_len..next_len)`` to a dense DFlash DynamicCache (no mutation of prior rows)."""
    if next_len <= cur_len:
        return
    chunk_h = full_target_hidden[:, cur_len:next_len, :].to(device=device, dtype=draft_dtype)
    dummy_noise = target_embed(
        torch.full((1, 1), int(draft.mask_token_id), dtype=torch.long, device=device)
    ).to(dtype=draft_dtype)
    pos_ids = torch.cat(
        (all_positions[..., cur_len:next_len], all_positions[..., next_len : next_len + 1]),
        dim=-1,
    ).to(device=device)
    vmask_chunk = (
        full_vis_mask[:, cur_len:next_len].to(device=device)
        if full_vis_mask is not None
        else None
    )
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
