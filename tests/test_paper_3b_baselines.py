"""Regression tests for Track 1 (3B) paper comparison baselines."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from specforge.modeling.draft.msd import MSDConfig, MSDDraftModel
from src.analyze.Validate_Sparrow_hypothesises.paper_baselines_lib import (
    _build_msd_eagle2_tree,
    cached_msd_forward,
    glance_tree_mask,
    select_specvlm_keep_mask,
)
from src.train_VLM.fa_backend import vdflash_fa_forward


def test_cached_msd_forward_matches_uncached_sequential_and_chunked() -> None:
    torch.manual_seed(0)
    cfg = MSDConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        mrope_section=(2, 1, 1),
    )
    draft = MSDDraftModel(cfg).eval().float()

    seq_len = 12
    cond = torch.randn(1, seq_len, 32)
    nxt = torch.randn(1, seq_len, 32)
    vis = torch.randn(1, seq_len, 32)
    vmask = torch.zeros(1, seq_len, dtype=torch.bool)
    vmask[:, 2:6] = True
    pos = torch.arange(seq_len).view(1, 1, seq_len).expand(3, 1, seq_len).clone()

    with torch.no_grad():
        ref = draft(cond, nxt, vis, vmask, position_ids=pos)

        cache = DynamicCache()
        p1 = cached_msd_forward(
            draft,
            conditioning_hidden_state=cond[:, :8],
            next_token_embeddings=nxt[:, :8],
            visual_embeddings=vis[:, :8],
            visual_token_mask=vmask[:, :8],
            position_ids=pos[..., :8],
            past_key_values=cache,
        )
        p2 = cached_msd_forward(
            draft,
            conditioning_hidden_state=cond[:, 8:],
            next_token_embeddings=nxt[:, 8:],
            visual_embeddings=vis[:, 8:],
            visual_token_mask=vmask[:, 8:],
            position_ids=pos[..., 8:],
            past_key_values=cache,
        )
        got = torch.cat([p1, p2], dim=1)

    assert cache.get_seq_length() == seq_len
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_msd_eagle2_tree_is_prefix_closed_and_restores_cache() -> None:
    torch.manual_seed(1)
    cfg = MSDConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=64,
        mrope_section=(1, 1, 0),
    )
    draft = MSDDraftModel(cfg).eval().float()
    embed = torch.nn.Embedding(32, 16)
    lm_head = torch.nn.Linear(16, 32, bias=False)

    cache = DynamicCache()
    _ = cached_msd_forward(
        draft,
        conditioning_hidden_state=torch.randn(1, 5, 16),
        next_token_embeddings=torch.randn(1, 5, 16),
        visual_embeddings=torch.randn(1, 5, 16),
        visual_token_mask=torch.zeros(1, 5, dtype=torch.bool),
        position_ids=torch.arange(5).view(1, 1, 5).expand(3, 1, 5),
        past_key_values=cache,
    )
    all_pos = torch.arange(32).view(1, 1, 32).expand(3, 1, 32)
    root_h = torch.randn(1, 1, 16)

    with torch.no_grad():
        toks, depths, parents = _build_msd_eagle2_tree(
            draft=draft,
            target_embed=embed,
            lm_head=lm_head,
            d_cache=cache,
            root_hidden=root_h,
            round_start=5,
            all_pos=all_pos,
            depth=4,
            top_k=4,
            max_nodes=20,
        )

    assert cache.get_seq_length() == 5
    assert 1 <= len(toks) <= 20
    assert len(toks) == len(depths) == len(parents)
    for idx, parent in enumerate(parents):
        assert parent < idx
        if parent == -1:
            assert depths[idx] == 1
        else:
            assert depths[idx] == depths[parent] + 1


def test_select_specvlm_keep_mask_retains_non_visual_and_exact_fraction() -> None:
    # Prompt: [txt, txt, 20 visual, txt, txt, txt] -> keep 10% (2 visual) + 5 text = 7 total
    vis_id = 151656
    input_ids = torch.tensor([[10, 11] + [vis_id] * 20 + [12, 13, 14]], dtype=torch.long)
    # 2 layers of suffix attention [1, 4 heads, 3 suffix q, 25 keys]
    att_l0 = torch.rand(1, 4, 3, 25)
    att_l0[..., 5] += 5.0
    att_l0[..., 12] += 4.0
    att_l1 = torch.rand(1, 4, 3, 25)

    keep_mask = select_specvlm_keep_mask(
        input_ids=input_ids,
        attentions=[att_l0, att_l1],
        visual_token_id=vis_id,
        drop_rate=0.9,
        percentage=0.4,
    )
    assert keep_mask.shape == input_ids.shape
    assert keep_mask[0, :2].all()
    assert keep_mask[0, 22:].all()
    assert int(keep_mask[0, 2:22].sum().item()) == 2
    # High-attention token at pos 5 (visual index 3) must be kept in Stage I
    assert bool(keep_mask[0, 5].item()) is True


def test_glance_tree_mask_compatible_with_vdflash_fa() -> None:
    from glance.tree import TreeNode

    nodes = [
        TreeNode(token=1, depth=1, parent=-1, rank=0),
        TreeNode(token=2, depth=1, parent=-1, rank=1),
        TreeNode(token=3, depth=2, parent=0, rank=0),
    ]
    t_mask = glance_tree_mask(10, nodes, torch.device("cpu"), torch.float32)
    assert t_mask.shape == (1, 1, 4, 14)

    class _DummyMod:
        is_causal = True

    q = torch.randn(1, 4, 4, 8)
    k = torch.randn(1, 2, 14, 8)
    v = torch.randn(1, 2, 14, 8)
    out, attn_w = vdflash_fa_forward(_DummyMod(), q, k, v, t_mask)
    assert attn_w is None
    assert out.shape == (1, 4, 4, 8)
    assert torch.isfinite(out).all()
