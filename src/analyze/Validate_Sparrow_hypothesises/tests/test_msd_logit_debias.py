"""Unit tests for visual_logit_bias and dilution_stats_sink in MSDSpecAdapter."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    MSDSpecAdapter,
)


class _DummyNorm(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _DummyRotary(nn.Module):
    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # [B, Q, D] matching Qwen2/MSD rotary interface used in MSDSpecAdapter
        pos = position_ids[0].float() if position_ids.ndim == 3 else position_ids.float()
        if pos.ndim == 1:
            pos = pos.unsqueeze(0)
        freq = torch.arange(self.head_dim, device=x.device, dtype=torch.float32) / max(1, self.head_dim)
        ang = pos.unsqueeze(-1) * (0.01 * (freq + 1.0))
        return torch.cos(ang).to(x.dtype), torch.sin(ang).to(x.dtype)


class _DummyAttn(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rotary = _DummyRotary(self.head_dim)

    def _shape(self, t: torch.Tensor, n_heads: int) -> torch.Tensor:
        b, s, _ = t.shape
        return t.view(b, s, n_heads, self.head_dim).transpose(1, 2).contiguous()


class _DummyMLP(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DummyLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.input_layernorm = _DummyNorm()
        self.post_attention_layernorm = _DummyNorm()
        self.self_attn = _DummyAttn(hidden_size, num_heads, num_kv_heads)
        self.mlp = _DummyMLP(hidden_size)


class _DummyDraft(nn.Module):
    def __init__(self, n_layers: int, hidden_size: int = 32, num_heads: int = 4, num_kv_heads: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_DummyLayer(hidden_size, num_heads, num_kv_heads) for _ in range(n_layers)]
        )


def _make_adapter(n_layers: int, seed: int = 42) -> MSDSpecAdapter:
    torch.manual_seed(seed)
    draft = _DummyDraft(n_layers).to(dtype=torch.float32)
    return MSDSpecAdapter(
        draft,
        Path("/tmp/dummy_msd.bin"),
        Path("/tmp/dummy_msd.json"),
        rope_mode="1d",
    )


def _make_inputs(seq_len: int = 16, hidden_size: int = 32, seed: int = 7):
    gen = torch.Generator().manual_seed(seed)
    h = torch.randn(1, seq_len, hidden_size, generator=gen, dtype=torch.float32)
    pos = torch.arange(seq_len, dtype=torch.long).view(1, 1, seq_len).expand(3, 1, seq_len).clone()
    # Mark positions [3..9) as visual
    vis_mask = torch.zeros(seq_len, dtype=torch.bool)
    vis_mask[3:9] = True
    return h, pos, vis_mask


def test_zero_bias_matches_none_and_chunking():
    adapter = _make_adapter(n_layers=3)
    h, pos, vis_mask = _make_inputs(seq_len=16)

    c_none = DynamicCache()
    out_none = adapter._layer_forward_cached(h, position_ids=pos, past_key_values=c_none, chunk_size=64)

    c_zero = DynamicCache()
    out_zero = adapter._layer_forward_cached(
        h,
        position_ids=pos,
        past_key_values=c_zero,
        visual_logit_bias=(vis_mask, 0.0),
        chunk_size=64,
    )
    assert torch.equal(out_none, out_zero)

    # Chunked prefill equivalence under nonzero negative visual_logit_bias
    c_full = DynamicCache()
    out_full = adapter._layer_forward_cached(
        h,
        position_ids=pos,
        past_key_values=c_full,
        query_is_visual=vis_mask,
        visual_logit_bias=(vis_mask, -2.5),
        chunk_size=64,
    )
    c_chunk = DynamicCache()
    out_chunk = adapter._layer_forward_cached(
        h,
        position_ids=pos,
        past_key_values=c_chunk,
        query_is_visual=vis_mask,
        visual_logit_bias=(vis_mask, -2.5),
        chunk_size=4,
    )
    assert torch.allclose(out_full, out_chunk, atol=1e-5, rtol=1e-5)


def test_large_negative_bias_matches_fm_and_mm_and_depth_behavior():
    for n_layers in (1, 3):
        adapter = _make_adapter(n_layers=n_layers, seed=100 + n_layers)
        h_prefill, pos_prefill, vis_prefill = _make_inputs(seq_len=12, seed=13)
        h_q = torch.randn(1, 1, 32, generator=torch.Generator().manual_seed(99), dtype=torch.float32)
        pos_q = torch.full((3, 1, 1), 12, dtype=torch.long)
        vis_all = torch.cat((vis_prefill, torch.tensor([False], dtype=torch.bool)), dim=0)
        q_nonvis = torch.tensor([False], dtype=torch.bool)

        # Reference FM: Full cache + masked query
        c_f = DynamicCache()
        adapter._layer_forward_cached(h_prefill, position_ids=pos_prefill, past_key_values=c_f)
        out_fm = adapter._layer_forward_cached(
            h_q,
            position_ids=pos_q,
            past_key_values=c_f,
            key_block_mask=vis_all,
            query_is_visual=q_nonvis,
        )

        # Bias-Q: Full cache + large negative bias at query
        c_bq = DynamicCache()
        adapter._layer_forward_cached(h_prefill, position_ids=pos_prefill, past_key_values=c_bq)
        out_bq = adapter._layer_forward_cached(
            h_q,
            position_ids=pos_q,
            past_key_values=c_bq,
            query_is_visual=q_nonvis,
            visual_logit_bias=(vis_all, -1e4),
        )
        assert torch.allclose(out_bq, out_fm, atol=1e-4, rtol=1e-4)

        # Reference MM: Masked cache + masked query
        c_m = DynamicCache()
        adapter._layer_forward_cached(
            h_prefill,
            position_ids=pos_prefill,
            past_key_values=c_m,
            key_block_mask=vis_prefill,
            query_is_visual=vis_prefill,
        )
        out_mm = adapter._layer_forward_cached(
            h_q,
            position_ids=pos_q,
            past_key_values=c_m,
            key_block_mask=vis_all,
            query_is_visual=q_nonvis,
        )

        # Bias-All: Biased cache + biased query
        c_ba = DynamicCache()
        adapter._layer_forward_cached(
            h_prefill,
            position_ids=pos_prefill,
            past_key_values=c_ba,
            query_is_visual=vis_prefill,
            visual_logit_bias=(vis_prefill, -1e4),
        )
        out_ba = adapter._layer_forward_cached(
            h_q,
            position_ids=pos_q,
            past_key_values=c_ba,
            query_is_visual=q_nonvis,
            visual_logit_bias=(vis_all, -1e4),
        )
        assert torch.allclose(out_ba, out_mm, atol=1e-4, rtol=1e-4)

        if n_layers == 1:
            assert torch.allclose(out_ba, out_bq, atol=1e-5, rtol=1e-5)
        else:
            assert not torch.allclose(out_ba, out_bq, atol=1e-4, rtol=1e-4)


def test_dilution_stats_sink_shift_and_monotonic_pv():
    adapter = _make_adapter(n_layers=3, seed=55)
    h_prefill, pos_prefill, vis_prefill = _make_inputs(seq_len=14, seed=21)
    h_q = torch.randn(1, 1, 32, generator=torch.Generator().manual_seed(77), dtype=torch.float32)
    pos_q = torch.full((3, 1, 1), 14, dtype=torch.long)
    vis_all = torch.cat((vis_prefill, torch.tensor([False], dtype=torch.bool)), dim=0)
    q_nonvis = torch.tensor([False], dtype=torch.bool)

    c_base = DynamicCache()
    adapter._layer_forward_cached(h_prefill, position_ids=pos_prefill, past_key_values=c_base)

    def _run_bias(bval: float):
        # Copy cache via fresh prefill to keep identical KV state
        c = DynamicCache()
        adapter._layer_forward_cached(h_prefill, position_ids=pos_prefill, past_key_values=c)
        sink: list[dict[str, float]] = []
        adapter._layer_forward_cached(
            h_q,
            position_ids=pos_q,
            past_key_values=c,
            query_is_visual=q_nonvis,
            visual_logit_bias=(vis_all, bval),
            dilution_stats_sink=sink,
        )
        return sink

    s0 = _run_bias(0.0)
    s1 = _run_bias(-1.5)
    s2 = _run_bias(-3.5)
    assert len(s0) == 3 and len(s1) == 3 and len(s2) == 3
    assert math.isclose(s1[0]["d_h_mean"], s0[0]["d_h_mean"] - 1.5, abs_tol=1e-4)
    assert math.isclose(s2[0]["d_h_mean"], s0[0]["d_h_mean"] - 3.5, abs_tol=1e-4)
    assert s0[0]["p_v_mean"] > s1[0]["p_v_mean"] > s2[0]["p_v_mean"]
    assert s0[0]["n_vis"] == int(vis_prefill.sum().item())
    assert s0[0]["n_nonvis"] == int(vis_all.numel() - vis_prefill.sum().item())
