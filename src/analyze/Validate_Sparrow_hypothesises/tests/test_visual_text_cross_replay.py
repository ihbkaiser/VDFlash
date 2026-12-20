"""CPU unit tests for multi-model Visual x Text cross replay and cache reuse."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from specforge.modeling.draft.dflash import DFlashDraftModel
from transformers import Qwen3Config

from src.analyze.Validate_Sparrow_hypothesises.analyze_multimodel_visual_text_cross import (
    _eligible_anchor_min,
    analyze_campaign,
    compute_interaction_ci,
)
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    _crop_cache,
)
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    TEXT_LEVELS_FULL,
    build_iso_kv_context_indices,
    build_visual_text_grid,
    partition_prompt_context_indices,
    select_text_context_indices,
)


def _tiny_dflash_model(*, modality_specific: bool = False) -> DFlashDraftModel:
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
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
    cfg.block_size = 4
    cfg.dflash_config = {
        "mask_token_id": 63,
        "target_layer_ids": [5, 6, 7, 8, 9],
        "position_encoding": "qwen2_5_vl_mrope",
        "mrope_section": [1, 1, 2],
    }
    if modality_specific:
        cfg.dflash_config.update(
            {
                "conditioning_type": "modality_specific",
                "projector_type": "fixed_mean",
                "text_target_layer_ids": [5, 6, 7, 8, 9],
                "visual_target_layer_ids": [0, 1, 2, 3, 4],
            }
        )
    model = DFlashDraftModel(cfg).eval()
    return model


@pytest.mark.parametrize("modality_specific", [False, True])
def test_dflash_cached_reuse_matches_uncached_sliced_context(modality_specific: bool):
    torch.manual_seed(42)
    draft = _tiny_dflash_model(modality_specific=modality_specific)
    ctx_len = 12
    q_len = 4
    feat_dim = 32 * 5

    target_hidden = torch.randn(1, ctx_len, feat_dim)
    noise_emb = torch.randn(1, q_len, 32)
    vmask = torch.zeros(1, ctx_len, dtype=torch.bool)
    vmask[0, 2:8] = True

    pos_1d = torch.arange(ctx_len + q_len, dtype=torch.long)
    all_pos = pos_1d.view(1, 1, -1).expand(3, 1, -1).contiguous()

    # Keep only non-visual context [0, 1, 8, 9, 10, 11]
    keep_idx = torch.tensor([0, 1, 8, 9, 10, 11], dtype=torch.long)

    # 1. Uncached reference over sliced context
    ref_pos = torch.cat((all_pos[..., keep_idx], all_pos[..., ctx_len : ctx_len + q_len]), dim=-1)
    ref_out = draft(
        target_hidden=target_hidden[:, keep_idx, :],
        noise_embedding=noise_emb,
        position_ids=ref_pos,
        visual_token_mask=vmask[:, keep_idx] if modality_specific else None,
        use_cache=False,
        is_causal=False,
    )

    # 2. Cached dense prefill + ctx_len=0 reuse with context_keep_indices
    cache = DynamicCache()
    dummy_noise = torch.zeros(1, 1, 32)
    draft(
        target_hidden=target_hidden,
        noise_embedding=dummy_noise,
        position_ids=all_pos[..., : ctx_len + 1],
        visual_token_mask=vmask if modality_specific else None,
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    _crop_cache(cache, ctx_len)
    assert cache.get_seq_length() == ctx_len

    for layer in draft.layers:
        layer.self_attn.context_keep_indices = keep_idx
    try:
        reused_out = draft(
            target_hidden=target_hidden[:, :0, :],
            noise_embedding=noise_emb,
            position_ids=all_pos[..., ctx_len : ctx_len + q_len],
            visual_token_mask=vmask[:, :0] if modality_specific else None,
            past_key_values=cache,
            use_cache=True,
            is_causal=False,
        )
    finally:
        for layer in draft.layers:
            layer.self_attn.context_keep_indices = None
        _crop_cache(cache, ctx_len)

    assert cache.get_seq_length() == ctx_len
    assert torch.allclose(ref_out, reused_out, atol=1e-5, rtol=1e-5)


def test_text_policies_and_iso_kv_constraints():
    vmask = torch.zeros(1, 20, dtype=torch.bool)
    vmask[0, 3:15] = True  # 12 visual, 8 prompt text
    vis_idx, p_txt_idx = partition_prompt_context_indices(vmask)
    assert int(vis_idx.numel()) == 12
    assert int(p_txt_idx.numel()) == 8

    gen_idx = torch.arange(20, 180, dtype=torch.long)  # 160 generated tokens
    for pol in TEXT_LEVELS_FULL:
        kept = select_text_context_indices(
            prompt_text_idx=p_txt_idx, gen_text_idx=gen_idx, policy=pol
        )
        assert kept.numel() >= 1
        assert torch.unique(kept).numel() == kept.numel()
        if pol == "T_R16":
            assert int(kept.numel()) == 8 + 16
        elif pol == "T_R0":
            assert int(kept.numel()) == 8
        elif pol == "T_NOPROMPT_FULLGEN":
            assert int(kept.numel()) == 2 + 160

    pos_3d = torch.arange(200, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1).contiguous()
    for budget in (64, 180, 256):
        for iso_pol in ("TextFirst", "Balanced", "VisualHeavy", "TextOnly"):
            comb, kv_v, kv_t = build_iso_kv_context_indices(
                prompt_len=20,
                visual_idx=vis_idx,
                prompt_text_idx=p_txt_idx,
                gen_text_idx=gen_idx,
                position_ids=pos_3d,
                budget=budget,
                policy=iso_pol,
            )
            assert int(comb.numel()) <= budget
            assert int(comb.numel()) == kv_v + kv_t
            if iso_pol == "TextOnly":
                assert kv_v == 0


def test_grid_builder_and_interaction_analysis(tmp_path: Path):
    assert len(build_visual_text_grid("full")) == 8 * len(TEXT_LEVELS_FULL)
    assert len(build_visual_text_grid("core")) == 7 * 9
    assert _eligible_anchor_min("T_R128") == 128
    assert _eligible_anchor_min("T_P10") == 0

    sample_means = {
        "s1": {("V_100", "T_P100"): 2.0, ("V_100", "T_P10"): 1.5, ("V_00", "T_P100"): 3.2, ("V_00", "T_P10"): 2.1},
        "s2": {("V_100", "T_P100"): 2.2, ("V_100", "T_P10"): 1.7, ("V_00", "T_P100"): 3.4, ("V_00", "T_P10"): 2.3},
    }
    inter = compute_interaction_ci(sample_means, reps=100)
    # (2.1 - 3.2) - (1.5 - 2.0) = -1.1 - (-0.5) = -0.6
    assert pytest.approx(inter["mean"], abs=1e-6) == -0.6

    # Smoke test analyze_campaign on synthetic gzip file
    mdir = tmp_path / "DFlash-Bal"
    mdir.mkdir()
    rows = [
        {"record_type": "meta", "status": "ok", "model": "DFlash-Bal", "sample_id": "s1", "budget": 25000},
        {"record_type": "arm_anchor", "model": "DFlash-Bal", "sample_id": "s1", "budget": 25000, "anchor": 40, "visual_arm": "V_100", "text_arm": "T_P100", "accepted_prefix": 1, "hit_top1": 0.2, "jsd_bits": 0.0},
        {"record_type": "arm_anchor", "model": "DFlash-Bal", "sample_id": "s1", "budget": 25000, "anchor": 40, "visual_arm": "V_00", "text_arm": "T_P100", "accepted_prefix": 3, "hit_top1": 0.5, "jsd_bits": 0.3},
        {"record_type": "arm_anchor", "model": "DFlash-Bal", "sample_id": "s1", "budget": 25000, "anchor": 40, "visual_arm": "V_100", "text_arm": "T_P10", "accepted_prefix": 0, "hit_top1": 0.1, "jsd_bits": 0.4},
        {"record_type": "arm_anchor", "model": "DFlash-Bal", "sample_id": "s1", "budget": 25000, "anchor": 40, "visual_arm": "V_00", "text_arm": "T_P10", "accepted_prefix": 1, "hit_top1": 0.2, "jsd_bits": 0.5},
        {"record_type": "arm_anchor", "model": "DFlash-Bal", "sample_id": "s1", "budget": 25000, "anchor": 40, "visual_arm": "V_100", "text_arm": "T_RANDOM32", "accepted_prefix": 1, "hit_top1": 0.2, "jsd_bits": 0.5},
        {"record_type": "arm_anchor", "model": "DFlash-Bal", "sample_id": "s1", "budget": 25000, "anchor": 40, "visual_arm": "V_100", "text_arm": "T_R16", "accepted_prefix": 1, "hit_top1": 0.2, "jsd_bits": 0.5},
    ]
    with gzip.open(mdir / "s1.v25000.jsonl.gz", "wt", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(r) + "\n")

    # ViSpec schema parity (anchor_position, accepted_prefix_tokens, V_IMGADPT/V_NO_IMG)
    vdir = tmp_path / "ViSpec-3B"
    vdir.mkdir()
    vrows = [
        {"record_type": "arm_anchor", "model": "ViSpec-3B", "sample_id": "s1", "budget": 25000, "anchor_position": 40, "visual_arm": "V_IMGADPT", "text_arm": "T_P100", "accepted_prefix_tokens": 2},
        {"record_type": "arm_anchor", "model": "ViSpec-3B", "sample_id": "s1", "budget": 25000, "anchor_position": 40, "visual_arm": "V_IMGADPT", "text_arm": "T_P10", "accepted_prefix_tokens": 1},
        {"record_type": "arm_anchor", "model": "ViSpec-3B", "sample_id": "s1", "budget": 25000, "anchor_position": 40, "visual_arm": "V_NO_IMG", "text_arm": "T_P100", "accepted_prefix_tokens": 2},
        {"record_type": "arm_anchor", "model": "ViSpec-3B", "sample_id": "s1", "budget": 25000, "anchor_position": 40, "visual_arm": "V_NO_IMG", "text_arm": "T_P10", "accepted_prefix_tokens": 1},
    ]
    with gzip.open(vdir / "s1.v25000.jsonl.gz", "wt", encoding="utf-8") as h:
        for r in vrows:
            h.write(json.dumps(r) + "\n")

    summary = analyze_campaign(run_dir=tmp_path, bootstrap_reps=50, require_complete=True)
    assert summary["matrix_rows"] == 10
    assert summary["interaction_rows"] == 2

    from src.analyze.Validate_Sparrow_hypothesises.plot_multimodel_visual_text_cross import (
        generate_all_plots,
    )

    plot_res = generate_all_plots(tmp_path)
    assert len(plot_res["files"]) == 3
    for fig_p in plot_res["files"]:
        assert Path(fig_p).is_file() and Path(fig_p).stat().st_size > 0
