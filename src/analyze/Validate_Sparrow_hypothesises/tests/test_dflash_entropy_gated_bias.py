"""Unit tests for entropy_gated_visual_bias and entropy_stats_sink in Qwen3DFlashAttention."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import torch
from transformers import DynamicCache, Qwen3Config

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from specforge.modeling.draft.dflash import DFlashDraftModel
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import _crop_cache


def _tiny_dflash(num_layers: int = 1) -> DFlashDraftModel:
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=False,
        use_sliding_window=False,
    )
    cfg.num_target_layers = 12
    cfg.block_size = 5
    cfg.dflash_config = {
        "mask_token_id": 63,
        "target_layer_ids": [1, 3, 5, 7, 9],
        "position_encoding": "qwen2_5_vl_mrope",
        "mrope_section": [1, 1, 2],
    }
    cfg._attn_implementation = "sdpa"
    return DFlashDraftModel(cfg).float().eval()


def _make_cache_with_keys(draft: DFlashDraftModel, k_tensor: torch.Tensor, v_tensor: torch.Tensor) -> DynamicCache:
    cache = DynamicCache()
    for li in range(len(draft.layers)):
        cache.update(k_tensor.clone(), v_tensor.clone(), li)
    return cache


def _run_attn_direct(
    draft: DFlashDraftModel,
    *,
    k_ctx: torch.Tensor,
    v_ctx: torch.Tensor,
    hidden: torch.Tensor,
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    vis_pos: torch.Tensor,
    dil_mask: torch.Tensor | None = None,
    visual_logit_bias=None,
    entropy_gated_visual_bias=None,
):
    attn = draft.layers[0].self_attn
    cache = _make_cache_with_keys(draft, k_ctx, v_ctx)
    e_sink: list[dict] = []
    d_sink: list[dict] = []
    attn.visual_logit_bias = visual_logit_bias
    attn.entropy_gated_visual_bias = entropy_gated_visual_bias
    attn.entropy_stats_sink = e_sink if entropy_gated_visual_bias is not None else None
    attn.dilution_stats_sink = d_sink if dil_mask is not None else None
    attn.dilution_vis_mask = dil_mask
    try:
        out, _ = attn(
            hidden_states=hidden,
            target_hidden=hidden[:, :0, :],
            position_embeddings=pos_emb,
            attention_mask=None,
            past_key_values=cache,
        )
    finally:
        attn.visual_logit_bias = None
        attn.entropy_gated_visual_bias = None
        attn.entropy_stats_sink = None
        attn.dilution_stats_sink = None
        attn.dilution_vis_mask = None
    return out, e_sink, d_sink


def test_uniform_visual_logits_match_constant_bias():
    torch.manual_seed(7)
    draft = _tiny_dflash(num_layers=1)
    ctx_len = 24
    q_len = 4
    vis_pos = torch.arange(2, 2 + 16, dtype=torch.long)  # K = 16
    k0 = 4.0
    alpha = 0.75

    # Set identical visual keys so every query sees uniform logits over K=16 visual tokens
    k_ctx = torch.randn(1, 2, ctx_len, 8)
    k_ctx[:, :, vis_pos, :] = 0.5
    v_ctx = torch.randn(1, 2, ctx_len, 8)
    hidden = torch.randn(1, q_len, 32)
    pos = torch.arange(ctx_len, ctx_len + q_len).view(1, 1, -1).expand(3, 1, -1).contiguous()
    pos_emb = draft.rotary_emb(hidden, pos)
    dil_mask = torch.zeros(ctx_len + q_len, dtype=torch.bool)
    dil_mask[vis_pos] = True

    const_b = -alpha * math.log(len(vis_pos) / k0)
    out_const, _, d_const = _run_attn_direct(
        draft,
        k_ctx=k_ctx,
        v_ctx=v_ctx,
        hidden=hidden,
        pos_emb=pos_emb,
        vis_pos=vis_pos,
        dil_mask=dil_mask,
        visual_logit_bias=(vis_pos, const_b),
    )
    out_ent, e_ent, d_ent = _run_attn_direct(
        draft,
        k_ctx=k_ctx,
        v_ctx=v_ctx,
        hidden=hidden,
        pos_emb=pos_emb,
        vis_pos=vis_pos,
        dil_mask=dil_mask,
        entropy_gated_visual_bias=(vis_pos, alpha, k0),
    )

    assert len(e_ent) == 1
    assert math.isclose(e_ent[0]["h_vis_mean"], math.log(len(vis_pos)), abs_tol=1e-4)
    assert math.isclose(e_ent[0]["k_eff_vis_mean"], float(len(vis_pos)), abs_tol=1e-2)
    assert math.isclose(e_ent[0]["delta_b_mean"], const_b, abs_tol=1e-4)
    assert e_ent[0]["frac_gated_zero"] == 0.0
    assert torch.allclose(out_ent, out_const, atol=1e-5, rtol=1e-5)
    assert d_ent[0]["max_abs_err"] < 1e-5
    assert math.isclose(d_ent[0]["d_h_mean"], d_const[0]["d_h_mean"], abs_tol=1e-4)


def test_sharp_needle_limit_zero_penalty_and_bit_identical():
    torch.manual_seed(13)
    draft = _tiny_dflash(num_layers=1)
    ctx_len = 24
    q_len = 3
    vis_pos = torch.arange(2, 2 + 16, dtype=torch.long)  # K = 16
    k0 = 4.0
    alpha = 1.5

    # Disable RoPE rotation variance by using pos=0 and repeat 1 query across q_len
    hidden = torch.randn(1, 1, 32).expand(1, q_len, 32).contiguous()
    pos = torch.zeros(3, 1, q_len, dtype=torch.long)
    pos_emb = draft.rotary_emb(hidden, pos)
    attn = draft.layers[0].self_attn
    with torch.no_grad():
        q_raw = attn.q_norm(attn.q_proj(hidden).view(1, q_len, 4, 8)).transpose(1, 2)
    k_ctx = torch.zeros(1, 2, ctx_len, 8)
    for kv_h in range(2):
        # Sum of two normalized group queries has strictly positive dot product with both (unless antiparallel)
        q0 = q_raw[0, 2 * kv_h, 0]
        q1 = q_raw[0, 2 * kv_h + 1, 0]
        d = q0 / q0.norm().clamp_min(1e-6) + q1 / q1.norm().clamp_min(1e-6)
        d = d / d.norm().clamp_min(1e-6)
        k_ctx[0, kv_h, vis_pos, :] = -d * 100.0
        k_ctx[0, kv_h, vis_pos[5], :] = d * 100.0
    v_ctx = torch.randn(1, 2, ctx_len, 8)

    out_full, _, _ = _run_attn_direct(
        draft, k_ctx=k_ctx, v_ctx=v_ctx, hidden=hidden, pos_emb=pos_emb, vis_pos=vis_pos
    )
    out_ent, e_ent, _ = _run_attn_direct(
        draft,
        k_ctx=k_ctx,
        v_ctx=v_ctx,
        hidden=hidden,
        pos_emb=pos_emb,
        vis_pos=vis_pos,
        entropy_gated_visual_bias=(vis_pos, alpha, k0),
    )

    assert e_ent[0]["frac_gated_zero"] == 1.0
    assert e_ent[0]["delta_b_mean"] == 0.0
    assert e_ent[0]["h_vis_mean"] < math.log(k0)
    assert torch.equal(out_ent, out_full)


def test_mixed_heads_4d_bias_with_dilution_stats_sink():
    torch.manual_seed(29)
    draft = _tiny_dflash(num_layers=2)
    ctx_len = 20
    q_len = 5
    target_hidden = torch.randn(1, ctx_len, 32 * 5)
    noise_emb = torch.randn(1, q_len, 32)
    pos = torch.arange(ctx_len + q_len).view(1, 1, -1).expand(3, 1, -1).contiguous()

    cache = DynamicCache()
    draft(
        target_hidden=target_hidden,
        noise_embedding=torch.zeros(1, 1, 32),
        position_ids=pos[..., : ctx_len + 1],
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    _crop_cache(cache, ctx_len)

    vis_pos = torch.arange(2, 18, dtype=torch.long)  # K = 16
    dil_mask = torch.zeros(ctx_len + q_len, dtype=torch.bool)
    dil_mask[vis_pos] = True
    e_sink: list[dict] = []
    d_sink: list[dict] = []
    for layer in draft.layers:
        layer.self_attn.entropy_gated_visual_bias = (vis_pos, 1.0, 2.0)
        layer.self_attn.entropy_stats_sink = e_sink
        layer.self_attn.dilution_stats_sink = d_sink
        layer.self_attn.dilution_vis_mask = dil_mask
    try:
        out = draft(
            target_hidden=target_hidden[:, :0, :],
            noise_embedding=noise_emb,
            position_ids=pos[..., ctx_len:],
            past_key_values=cache,
            use_cache=True,
            is_causal=False,
        )
    finally:
        for layer in draft.layers:
            layer.self_attn.entropy_gated_visual_bias = None
            layer.self_attn.entropy_stats_sink = None
            layer.self_attn.dilution_stats_sink = None
            layer.self_attn.dilution_vis_mask = None
        _crop_cache(cache, ctx_len)

    assert len(e_sink) == 2 and len(d_sink) == 2
    assert torch.isfinite(out).all()
    for s in d_sink:
        assert s["max_abs_err"] < 1e-4
        assert 0.0 < s["p_v_mean"] < 1.0
    for e in e_sink:
        assert 0.0 <= e["h_vis_mean"] <= math.log(len(vis_pos)) + 1e-4
        assert e["delta_b_mean"] <= 0.0
