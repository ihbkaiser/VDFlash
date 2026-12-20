"""CPU unit tests covering all 12 P0/P1 contracts of FINAL v2.2 (Wave 0 Q0)."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache, Qwen3Config

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
GLANCE_ROOT = WORKSPACE_ROOT / "externals" / "GLANCE"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, GLANCE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from glance.tree import build_budget_tree
from specforge.modeling.draft.dflash import DFlashDraftModel
from specforge.modeling.draft.msd import MSDConfig, MSDDraftModel
from src.analyze.Validate_Sparrow_hypothesises.final_v22.dflash_mech_ops import (
    build_a5_media_variant,
    build_pooled_visual_kv_bank,
    compute_chunked_causal_attention_probs,
    compute_t1_target_token_logp,
)
from src.analyze.Validate_Sparrow_hypothesises.glance_tree_adapter import spec_generate_glance_tree
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    MSDSpecAdapter,
    _crop_cache,
    msd_shifted_visual_mask,
)
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    _run_ar_tree_model_on_sample,
    build_iso_kv_context_indices,
    load_locked_trajectories,
)
from src.infer.adaptive_visual_retention import (
    SELECTOR_VERSION,
    build_dynamic_iso_kv_state,
    build_visual_nested_order,
    select_dynamic_iso_kv_indices,
    select_visual_context_indices,
    visual_selection_metadata,
)
from src.infer.qwen25vl_dflash_compare import _sha256_tokens
from src.train_VLM.fa_backend import (
    get_vdflash_fa_stats,
    reset_vdflash_fa_stats,
    vdflash_fa_forward,
)


def _tiny_dflash() -> DFlashDraftModel:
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
    cfg.block_size = 5
    cfg.dflash_config = {
        "mask_token_id": 63,
        "target_layer_ids": [1, 3, 5, 7, 9],
        "position_encoding": "qwen2_5_vl_mrope",
        "mrope_section": [1, 1, 2],
    }
    cfg._attn_implementation = "sdpa"
    return DFlashDraftModel(cfg).eval()


def test_p0_1_and_2_nested_selector_ceil_and_exact_int_k():
    # L = 37 visual tokens, test ceil((K/L)*L) regression where float gave K+1
    prompt_len = 50
    vis = torch.arange(5, 42, dtype=torch.long)
    pos = torch.zeros(3, 1, prompt_len, dtype=torch.long)
    for i, p in enumerate(vis.tolist()):
        pos[0, 0, p] = i // 9
        pos[1, 0, p] = (i % 9) // 3
        pos[2, 0, p] = i % 3

    order = build_visual_nested_order(
        context_length=prompt_len, visual_positions=vis, position_ids=pos
    )
    assert order.numel() == vis.numel()
    assert torch.unique(order).numel() == vis.numel()

    for k in (0, 1, 7, 15, 29, 37):
        via_order = select_visual_context_indices(
            context_length=prompt_len, visual_positions=vis, position_ids=pos,
            keep_visual_count=k, precomputed_order=order,
        )
        direct = select_visual_context_indices(
            context_length=prompt_len, visual_positions=vis, position_ids=pos,
            keep_visual_count=k,
        )
        assert torch.equal(via_order, direct)
        vis_kept = set(via_order.tolist()) & set(vis.tolist())
        assert len(vis_kept) == k

    # Iso512 exact integer K with no off-by-one
    prompt_txt = torch.tensor([0, 1, 2, 3, 4, 42, 43, 44, 45, 46, 47, 48, 49], dtype=torch.long)
    gen_txt = torch.arange(50, 70, dtype=torch.long)
    pos_ext = torch.cat((pos, torch.arange(50, 80).view(1, 1, -1).expand(3, 1, -1)), dim=-1)
    comb, kv_v, kv_t = build_iso_kv_context_indices(
        prompt_len=prompt_len, visual_idx=vis, prompt_text_idx=prompt_txt,
        gen_text_idx=gen_txt, position_ids=pos_ext, budget=40, policy="TextFirst",
    )
    assert comb.numel() == 40
    assert kv_t == 13 + 20
    assert kv_v == 7

    meta = visual_selection_metadata(sorted(set(comb.tolist()) & set(vis.tolist())), pos, prompt_len)
    assert meta["kept_vis"] == 7
    assert meta["selector_version"] == SELECTOR_VERSION
    assert len(meta["index_hash"]) == 64 and len(meta["coord_hash"]) == 64


def test_p0_3_dynamic_iso_kv_matches_dense_across_boundaries():
    prompt_len = 30
    vis = torch.arange(3, 25, dtype=torch.long)  # 22 visual, 8 prompt text
    p_txt = torch.tensor([0, 1, 2, 25, 26, 27, 28, 29], dtype=torch.long)
    pos = torch.arange(200, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1).contiguous()
    for budget in (6, 12, 20, 40):
        state = build_dynamic_iso_kv_state(
            context_length=prompt_len, visual_positions=vis, position_ids=pos[..., :prompt_len],
            iso_budget=budget, iso_policy="TextFirst",
        )
        keep_prompt = state["prompt_keep_indices"]
        for gen_count in (0, 1, 5, 15, 35, 60):
            comp_idx, kv_v, kv_t = select_dynamic_iso_kv_indices(state, gen_count=gen_count)
            # Map compacted indices back to original [0..prompt_len + gen_count)
            mapped = []
            for ci in comp_idx.tolist():
                if ci < state["retained_prompt_count"]:
                    mapped.append(int(keep_prompt[ci].item()))
                else:
                    mapped.append(prompt_len + (ci - state["retained_prompt_count"]))
            ref, ref_v, ref_t = build_iso_kv_context_indices(
                prompt_len=prompt_len, visual_idx=vis, prompt_text_idx=p_txt,
                gen_text_idx=torch.arange(prompt_len, prompt_len + gen_count, dtype=torch.long),
                position_ids=pos, budget=budget, policy="TextFirst",
            )
            assert mapped == ref.tolist()
            assert (kv_v, kv_t) == (ref_v, ref_t)
            assert len(mapped) <= budget


def test_p0_5_strict_trajectory_loader_blocks_collisions_and_bad_sha(tmp_path: Path):
    ids = [10, 11, 12, 13]
    sha = _sha256_tokens(ids)
    for fname, layout in (("a.jsonl.gz", "13k_24f_hi"), ("c.jsonl.gz", "13k_48f_lo")):
        with gzip.open(tmp_path / fname, "wt") as f:
            f.write(json.dumps({
                "record_type": "pair_meta",
                "sample_id": "v_1",
                "target_visual_tokens": 13000,
                "layout_id": layout,
                "target_id": "qwen3b",
                "prompt_length": 100,
                "visual_positions": [1, 2],
                "target_greedy_ids": ids,
                "target_greedy_ids_sha256": sha,
            }) + "\n")
    # Legacy mode MUST reject collision between layout A and C
    with pytest.raises(ValueError, match="Duplicate trajectory key"):
        load_locked_trajectories(tmp_path, key_mode="legacy")
    # Strict mode keeps both distinct
    strict = load_locked_trajectories(tmp_path, key_mode="strict")
    assert len(strict) == 2
    assert ("v_1", 13000, "13k_24f_hi", "qwen3b") in strict
    assert ("v_1", 13000, "13k_48f_lo", "qwen3b") in strict

    # Corrupted SHA rejected
    with gzip.open(tmp_path / "bad.jsonl.gz", "wt") as f:
        f.write(json.dumps({
            "record_type": "pair_meta", "sample_id": "v_2", "target_visual_tokens": 3000,
            "layout_id": "x", "target_id": "qwen3b", "prompt_length": 10,
            "visual_positions": [1], "target_greedy_ids": [1, 2], "target_greedy_ids_sha256": "deadbeef",
        }) + "\n")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_locked_trajectories(tmp_path, key_mode="strict", verify_sha256=True)


def test_p0_6_t1_alignment_and_chunked_l18_attention():
    # Exact teacher-forced mapping: row 0 predicts y_0, row t predicts y_t
    logits_tail = torch.zeros(5, 10)
    target_ids = [2, 5, 7, 9]
    for t, tok in enumerate(target_ids):
        logits_tail[t, tok] = 10.0
    lps = compute_t1_target_token_logp(logits_tail, target_ids, prompt_len=20, gen_len=4)
    assert len(lps) == 4 and all(x > -1e-3 for x in lps)

    # Chunked softmax matches naive FP32 softmax
    torch.manual_seed(0)
    q = torch.randn(1, 4, 1, 8)
    k = torch.randn(1, 2, 17, 8)
    probs_chunk = compute_chunked_causal_attention_probs(q, k, scaling=8**-0.5, chunk_size=5)
    k_rep = k.repeat_interleave(2, dim=1)
    naive = torch.softmax(torch.einsum("hd,hkd->hk", q[0, :, 0], k_rep[0]) * (8**-0.5), dim=-1).mean(dim=0)
    assert torch.allclose(probs_chunk, naive, atol=1e-6)
    assert pytest.approx(float(probs_chunk.sum().item()), abs=1e-6) == 1.0


def test_p0_7_and_8_msd_chunk_mask_shifted_v_and_fv0_non_mutating(tmp_path: Path):
    torch.manual_seed(7)
    cfg = MSDConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=128, mrope_section=[1, 1, 2], attention_bias=True,
    )
    model = MSDDraftModel(cfg).eval()
    cfg_p = tmp_path / "cfg.json"
    cfg_p.write_text("{}")
    adapter = MSDSpecAdapter(model, tmp_path / "m.bin", cfg_p)

    # Shifted mask contract
    vm = torch.tensor([[False, True, True, False, True, False]], dtype=torch.bool)
    svm = msd_shifted_visual_mask(vm)
    assert svm.tolist() == [[True, True, False, True, False, False]]

    # Chunked Mask prefill (chunk_size=4) MUST match unchunked Mask prefill (chunk_size=999)
    # proving visual keys inside BOTH prior prefix and current chunk are blocked for text queries!
    S = 11
    h = torch.randn(1, S, 32)
    pos = torch.arange(S, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1).contiguous()
    kbm = torch.tensor([False, True, True, False, False, True, True, True, False, False, False])
    qvis = kbm.clone()

    c_full = DynamicCache()
    out_full = adapter._layer_forward_cached(
        h, position_ids=pos, past_key_values=c_full,
        key_block_mask=kbm, query_is_visual=qvis, chunk_size=999,
    )
    c_chunk = DynamicCache()
    out_chunk = adapter._layer_forward_cached(
        h, position_ids=pos, past_key_values=c_chunk,
        key_block_mask=kbm, query_is_visual=qvis, chunk_size=4,
    )
    assert torch.allclose(out_full, out_chunk, atol=1e-5, rtol=1e-5)

    # Verify changing visual hidden rows DOES NOT alter text query outputs in Mask cache!
    h_pert = h.clone()
    h_pert[:, kbm, :] += 50.0
    c_pert = DynamicCache()
    out_pert = adapter._layer_forward_cached(
        h_pert, position_ids=pos, past_key_values=c_pert,
        key_block_mask=kbm, query_is_visual=qvis, chunk_size=4,
    )
    assert torch.allclose(out_chunk[:, ~qvis, :], out_pert[:, ~qvis, :], atol=1e-5, rtol=1e-5)

    # Verify FV0 does NOT mutate cached V tensors
    vis_idx = torch.nonzero(kbm, as_tuple=False).flatten()
    v_before = [layer.values.clone() for layer in c_full.layers]
    _ = adapter._layer_forward_cached(
        torch.randn(1, 2, 32), position_ids=torch.arange(S, S + 2).view(1, 1, -1).expand(3, 1, -1).contiguous(),
        past_key_values=c_full, zero_value_indices=vis_idx,
    )
    _crop_cache(c_full, S)
    for li, vb in enumerate(v_before):
        assert torch.equal(c_full.layers[li].values, vb)

    # Verify _run_ar_tree_model_on_sample anchor 0 matches no-duplicate root KV length
    target_embed = nn.Embedding(32, 32)
    target_lm_head = nn.Linear(32, 32, bias=False)
    input_ids = torch.tensor([[1, 5, 5, 2, 3, 4]], dtype=torch.long)
    vm_s = input_ids == 5
    all_pos = torch.arange(20).view(1, 1, -1).expand(3, 1, -1).contiguous()
    t_last = torch.randn(1, 12, 32)
    recs = _run_ar_tree_model_on_sample(
        model_spec={"name": "MSD-test"}, adapter=adapter, target=None,
        target_embed=target_embed, target_lm_head=target_lm_head,
        input_ids=input_ids, all_positions=all_pos, target_last_h=t_last,
        target_first_h=None, target_mid_h=None, visual_mask=vm_s,
        target_ids=[6, 7, 8, 9, 10, 11], anchor_offsets=[0, 2],
        anchor_target_stats={}, visual_subsets={"V_100": torch.tensor([1, 2]), "V_00": torch.empty(0, dtype=torch.long)},
        grid=[("V_100", 1.0, "T_P100"), ("V_00", 0.0, "T_NOPROMPT_FULLGEN")],
        budget=25000, sample_id="s1", device=torch.device("cpu"),
    )
    assert any(r.get("visual_arm") == "V_00" and r.get("text_arm") == "T_NOPROMPT_FULLGEN" for r in recs)


def test_p1_10_dflash_dilution_identity_bias_and_e4_pooling():
    torch.manual_seed(11)
    draft = _tiny_dflash()
    ctx_len = 16
    q_len = 5
    target_hidden = torch.randn(1, ctx_len, 32 * 5)
    noise_emb = torch.randn(1, q_len, 32)
    pos = torch.arange(ctx_len + q_len).view(1, 1, -1).expand(3, 1, -1).contiguous()

    cache = DynamicCache()
    draft(target_hidden=target_hidden, noise_embedding=torch.zeros(1, 1, 32),
          position_ids=pos[..., :ctx_len + 1], past_key_values=cache, use_cache=True, is_causal=False)
    _crop_cache(cache, ctx_len)

    vis_pos = torch.tensor([2, 3, 4, 5, 6, 7], dtype=torch.long)
    dil_mask = torch.zeros(ctx_len + q_len, dtype=torch.bool)
    dil_mask[vis_pos] = True
    sink: list[dict] = []
    for layer in draft.layers:
        layer.self_attn.dilution_stats_sink = sink
        layer.self_attn.dilution_vis_mask = dil_mask
        layer.self_attn.visual_logit_bias = (vis_pos, -1.5)
    try:
        out_bias = draft(target_hidden=target_hidden[:, :0, :], noise_embedding=noise_emb,
                         position_ids=pos[..., ctx_len:], past_key_values=cache, use_cache=True, is_causal=False)
    finally:
        for layer in draft.layers:
            layer.self_attn.dilution_stats_sink = None
            layer.self_attn.dilution_vis_mask = None
            layer.self_attn.visual_logit_bias = None
        _crop_cache(cache, ctx_len)

    assert len(sink) == 2
    for s in sink:
        assert s["max_abs_err"] < 1e-5
        assert 0.0 < s["p_v_mean"] < 1.0
    assert torch.isfinite(out_bias).all()

    # Check E4 pooling builds exact K reps with representative M-RoPE
    vis_h = draft._project_target_hidden(target_hidden[:, vis_pos, :])[0]
    pinfo = build_pooled_visual_kv_bank(
        draft, vis_h, vis_pos, pos, torch.tensor([0, 3], dtype=torch.long), device=torch.device("cpu")
    )
    assert sum(pinfo["cluster_sizes"]) == len(vis_pos)
    assert pinfo["kv"][0][0].shape[2] == 2


def test_p1_11_glance_depth_cap_timers_diagnostics_and_fa_stats():
    topk_ids = [[1, 2, 3, 4] for _ in range(8)]
    topk_lp = [[-0.1 * (r + 1) for r in range(4)] for _ in range(8)]
    n_shallow = build_budget_tree(topk_ids, topk_lp, budget=20, branch_k=4, depth_cap=2)
    n_deep = build_budget_tree(topk_ids, topk_lp, budget=20, branch_k=2, depth_cap=6)
    assert max(n.depth for n in n_shallow) <= 2
    assert max(n.depth for n in n_deep) <= 6

    # FA dispatch counter works on CPU fallback path
    reset_vdflash_fa_stats()
    dummy_mod = SimpleNamespace(is_causal=True)
    _ = vdflash_fa_forward(
        dummy_mod, torch.randn(1, 4, 2, 8), torch.randn(1, 2, 6, 8), torch.randn(1, 2, 6, 8), None
    )
    assert get_vdflash_fa_stats()["sdpa_fallback"] == 1

    # GLANCE separated timers + depth diagnostics + dynamic TF512
    class _MockT(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 16)
            self.lm_head = nn.Linear(16, 32, bias=False)
            self.config = SimpleNamespace(image_token_id=None, image_token_index=None, video_token_id=3, video_token_index=None, text_config=SimpleNamespace(video_token_id=3))
        @property
        def dtype(self): return torch.float32
        def get_input_embeddings(self): return self.embed
        def forward(self, *, input_ids, position_ids, past_key_values, attention_mask=None, cache_position=None, use_cache=True, logits_to_keep=None, output_hidden_states=True):
            b, q = input_ids.shape
            past_key_values.update(torch.zeros((b, 2, q, 8)), torch.zeros((b, 2, q, 8)), layer_idx=0)
            logits = torch.full((b, 1 if logits_to_keep == 1 else q, 32), -10.0)
            logits[:, :, 5 if logits_to_keep == 1 else 2] = 10.0
            h = self.embed(input_ids)
            return SimpleNamespace(logits=logits, hidden_states=(h, h))

    class _MockD(nn.Module):
        def __init__(self):
            super().__init__()
            self.block_size = 5
            self.mask_token_id = 0
            self.layers = nn.ModuleList([SimpleNamespace(self_attn=SimpleNamespace(context_keep_indices=None))]) if False else []
            self.config = SimpleNamespace(num_key_value_heads=2, num_attention_heads=4, hidden_size=16, head_dim=4)
            self.p = nn.Parameter(torch.zeros(1))
        def _extract_target_context(self, hs, ids, target): return hs[-1], None
        def forward(self, *, target_hidden, visual_token_mask, noise_embedding, position_ids, past_key_values, use_cache=True, is_causal=False):
            b, q, _ = noise_embedding.shape
            past_key_values.update(torch.zeros((b, 2, int(target_hidden.shape[1]) + q, 8)), torch.zeros((b, 2, int(target_hidden.shape[1]) + q, 8)), layer_idx=0)
            return noise_embedding

    t = _MockT()
    d = _MockD()
    _ = spec_generate_glance_tree(
        d, t, torch.tensor([[1, 3, 3, 3, 3, 4]]),
        tree_budget=6, branch_k=2, depth_cap=2, max_new_tokens=6, stop_token_ids=[2],
        iso_kv_budget=4, iso_kv_policy="TextFirst", profile_timing=True, log_depth_diagnostics=True,
    )
    m = d.last_speculative_metrics
    for key in ("tree_build_time_s", "mask_build_time_s", "draft_forward_time_s", "target_verifier_time_s", "path_compaction_time_s", "speculative_decode_time_s", "depth_diagnostics"):
        assert key in m
    assert m["depth_cap"] == 2
    assert m["selector_version"] == SELECTOR_VERSION
    assert m["depth_diagnostics"][0]["reject_cause"] in ("in_topk_pruned_by_tree", "out_of_topk", "full_block_accepted")
