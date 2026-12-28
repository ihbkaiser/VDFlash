"""Unit tests for Option 1 Text vs Visual effective collapse threshold package."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from specforge.modeling.draft.dflash import Qwen3DFlashAttention
from specforge.modeling.draft.dflash_kernels import DEFAULT_DFLASH_KERNELS
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    MSDSpecAdapter,
)
from src.analyze.Validate_Sparrow_hypothesises.text_collapse import analyze as tc_analyze
from src.analyze.Validate_Sparrow_hypothesises.text_collapse.common import (
    ALL_MODEL_KEYS,
    FREE_GEN_BINS_MT,
    FREE_MT_MAX_PER_TURN,
    FREE_MT_MAX_TOTAL,
    W_LOCAL,
    build_1d_position_ids,
    build_msd_position_plans,
    build_reset_position_ids,
    estimate_effective_threshold,
    free_bins_for_track,
    gen_bin_label,
    make_keep_subset_indices,
    ngram_repetition_rate,
    sample_eval_anchors,
    windowed_repetition_stats,
)
from src.analyze.Validate_Sparrow_hypothesises.text_collapse.prepare_data import (
    build_2a_mt_pure_manifest,
)
from src.analyze.Validate_Sparrow_hypothesises.text_collapse.prompt_builder import (
    BuiltPrompt,
    encode_mt_user_bridge,
)
from src.analyze.Validate_Sparrow_hypothesises.text_collapse.run_eval import (
    _build_msd_free_cut_inputs,
)
from src.analyze.Validate_Sparrow_hypothesises.text_collapse.run_trajectories import (
    _greedy_multiturn_with_stats,
)


def test_reset_position_ids_pure_1d_contiguous() -> None:
    all_pos = build_1d_position_ids(1000)
    keep_idx, reset_pos = build_reset_position_ids(all_pos, old_start=20, old_end=620, prompt_len=900)
    # Kept prompt: [0..20) + [620..900) = 300 tokens; trailing = 100 tokens -> total 400
    assert int(keep_idx.numel()) == 300
    assert int(keep_idx[0]) == 0 and int(keep_idx[19]) == 19
    assert int(keep_idx[20]) == 620 and int(keep_idx[-1]) == 899
    assert tuple(reset_pos.shape) == (3, 1, 400)
    assert torch.equal(reset_pos[0, 0], torch.arange(400, dtype=torch.long))


def test_reset_position_ids_mm_mrope_preserves_prefix_and_seam() -> None:
    # Simulate 3D M-RoPE: sys=10 (0..9), V_400=40 (temporal/spatial), M_old=200 (starts at 50), T_local=100, gen=50
    all_pos = torch.zeros((3, 1, 400), dtype=torch.long)
    all_pos[:, :, :10] = torch.arange(10)
    all_pos[0, :, 10:50] = 10  # temporal fixed
    all_pos[1, :, 10:50] = torch.arange(10, 50)
    all_pos[2, :, 10:50] = torch.arange(10, 50)
    # After video block, 1D offset resumes at 50
    all_pos[:, :, 50:] = torch.arange(50, 400)

    keep_idx, reset_pos = build_reset_position_ids(all_pos, old_start=50, old_end=250, prompt_len=350)
    assert int(keep_idx.numel()) == 150
    assert int(reset_pos.shape[-1]) == 200
    # Video block unchanged
    assert torch.equal(reset_pos[:, :, 10:50], all_pos[:, :, 10:50])
    # Seam after video block (index 50) jumps cleanly from last video max+1 = 50 on H/W axes
    assert int(reset_pos[1, 0, 50]) == 50
    assert int(reset_pos[2, 0, 50]) == 50
    assert torch.equal(reset_pos[1, 0, 50:150], torch.arange(50, 150))
    assert int(reset_pos[1, 0, 150]) == 150


def test_msd_position_plans_distinguish_keep_vs_reset() -> None:
    keep_pos = torch.cat((torch.arange(0, 20), torch.arange(620, 1020)))
    plans = build_msd_position_plans(prompt_len=1020, keep_pos=keep_pos, tail_len=64)
    d_kp, p_kp, g_kp = plans["keeppos"]
    d_rp, p_rp, g_rp = plans["resetpos"]
    assert g_kp == 1020
    assert g_rp == 420
    assert torch.equal(p_kp[0, 0], keep_pos)
    assert torch.equal(p_rp[0, 0], torch.arange(420))
    assert int(d_kp[0, 0, g_kp]) == 1020
    assert int(d_rp[0, 0, g_rp]) == 420


def test_ngram_repetition_detection() -> None:
    clean = list(range(512))
    assert ngram_repetition_rate(clean, 8) == 0.0
    loop = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 50
    assert ngram_repetition_rate(loop, 8) > 0.90
    stats = windowed_repetition_stats(clean[:256] + loop[:256], window=256)
    assert len(stats) == 2
    assert stats[0]["rep_8"] == 0.0
    assert stats[1]["rep_8"] > 0.90


def test_estimate_effective_threshold() -> None:
    res_flat = estimate_effective_threshold([400, 1500, 3000, 13000, 25000], [1.0, 0.98, 0.95, 0.93, 0.91])
    assert res_flat["k_eff_thresh_any"] is None

    res_drop = estimate_effective_threshold(
        [400, 1000, 4000, 16000],
        [1.0, 0.95, 0.75, 0.50],
        [0.0, 0.02, 0.15, 0.40],
        [0.0, -0.01, 0.08, 0.25],
    )
    assert res_drop["k_eff_thresh_rho"] is not None
    assert 1000.0 < res_drop["k_eff_thresh_rho"] < 4000.0
    assert res_drop["k_eff_thresh_dil"] is not None
    assert 1000.0 < res_drop["k_eff_thresh_dil"] < 4000.0


def test_keep_subset_exact_counts() -> None:
    ko, kp = make_keep_subset_indices(20, 1020, 1420, keep_k=256)
    assert int(ko.numel()) == 256
    assert int(kp.numel()) == 20 + 256 + 400
    ko2, kp2 = make_keep_subset_indices(20, 1020, 1420, keep_frac=0.10)
    assert int(ko2.numel()) == 100
    assert int(kp2.numel()) == 20 + 100 + 400


class _DummyNorm(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _DummyRotary(nn.Module):
    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
    def __init__(self, n_layers: int = 2, hidden_size: int = 32, num_heads: int = 4, num_kv_heads: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_DummyLayer(hidden_size, num_heads, num_kv_heads) for _ in range(n_layers)]
        )


def test_msd_extra_masks_and_entropy_telemetry() -> None:
    torch.manual_seed(0)
    adapter = MSDSpecAdapter(
        _DummyDraft(n_layers=2), Path("/tmp/m.bin"), Path("/tmp/m.json"), rope_mode="1d"
    )
    seq_len = 24
    x = torch.randn(1, seq_len, 32)
    pos = build_1d_position_ids(seq_len)
    old_m = torch.zeros(seq_len, dtype=torch.bool)
    old_m[4:16] = True
    sink_m = torch.zeros(seq_len, dtype=torch.bool)
    sink_m[:4] = True
    vis_m = torch.zeros(seq_len, dtype=torch.bool)
    vis_m[2:4] = True

    c_base = DynamicCache()
    out_base = adapter._layer_forward_cached(x, position_ids=pos, past_key_values=c_base)

    c_tel = DynamicCache()
    sink: list[dict[str, float]] = []
    out_tel = adapter._layer_forward_cached(
        x[:, : seq_len - 1, :], position_ids=pos[..., : seq_len - 1], past_key_values=c_tel
    )
    out_last = adapter._layer_forward_cached(
        x[:, -1:, :],
        position_ids=pos[..., -1:],
        past_key_values=c_tel,
        query_is_visual=torch.zeros(1, dtype=torch.bool),
        visual_logit_bias=(old_m, 0.0),
        dilution_stats_sink=sink,
        dilution_extra_masks={"sink": sink_m, "vis400": vis_m},
    )
    assert len(sink) == 2
    for d in sink:
        assert math.isfinite(d["h_old_mean"]) and d["h_old_mean"] >= 0.0
        assert 1.0 <= d["k_eff_old_mean"] <= 12.01
        assert 0.0 <= d["p_sink_mean"] <= 1.0
        assert 0.0 <= d["p_vis400_mean"] <= 1.0
    assert torch.allclose(out_base[:, -1:, :], out_last, atol=1e-5)
    assert out_tel.shape == (1, seq_len - 1, 32)


def test_dflash_extra_masks_and_entropy_telemetry() -> None:
    class _Cfg:
        hidden_size = 32
        num_attention_heads = 4
        num_key_value_heads = 2
        head_dim = 8
        rms_norm_eps = 1e-6
        attention_bias = False
        attention_dropout = 0.0
        _attn_implementation = "sdpa"
        max_position_embeddings = 1024
        sliding_window = None
        layer_types = ["full_attention"]

    torch.manual_seed(7)
    attn = Qwen3DFlashAttention(_Cfg(), layer_idx=0, kernels=DEFAULT_DFLASH_KERNELS)
    seq_len = 20
    q_len = 4
    ctx_len = seq_len - q_len
    x_ctx = torch.randn(1, ctx_len, 32)
    x_q = torch.randn(1, q_len, 32)
    d_q = 8
    freqs = torch.arange(0, d_q, 2).float() / d_q
    pos = torch.arange(seq_len).float().unsqueeze(-1) * freqs.unsqueeze(0)
    cos = torch.cat((pos.cos(), pos.cos()), dim=-1).unsqueeze(0)
    sin = torch.cat((pos.sin(), pos.sin()), dim=-1).unsqueeze(0)

    out_base = attn(
        hidden_states=x_q,
        target_hidden=x_ctx,
        attention_mask=None,
        position_embeddings=(cos, sin),
        is_causal=False,
    )
    out_b = out_base[0] if isinstance(out_base, tuple) else out_base

    old_m = torch.zeros(seq_len, dtype=torch.bool)
    old_m[4:12] = True
    sink_m = torch.zeros(seq_len, dtype=torch.bool)
    sink_m[:4] = True
    sink: list[dict] = []
    attn.dilution_stats_sink = sink
    attn.dilution_vis_mask = old_m
    attn.dilution_extra_masks = {"sink": sink_m}
    out_tel = attn(
        hidden_states=x_q,
        target_hidden=x_ctx,
        attention_mask=None,
        position_embeddings=(cos, sin),
        is_causal=False,
    )
    out_t = out_tel[0] if isinstance(out_tel, tuple) else out_tel
    assert torch.allclose(out_b, out_t, atol=1e-5)
    assert len(sink) == 1
    d = sink[0]
    assert d["max_abs_err"] < 1e-5
    assert math.isfinite(d["h_old_mean"]) and d["h_old_mean"] >= 0.0
    assert 1.0 <= d["k_eff_old_mean"] <= 8.01
    assert 0.0 <= d["p_sink_mean"] <= 1.0


def test_build_2a_mt_pure_manifest() -> None:
    rows = build_2a_mt_pure_manifest()
    assert len(rows) == 20
    ids = {r["sample_id"] for r in rows}
    assert len(ids) == 20
    for row in rows:
        turns = row["turns"]
        assert len(turns) == 14
        assert len(set(turns)) == 14
        assert row["prompt"] == turns[0]
        assert row["max_total_tokens"] == FREE_MT_MAX_TOTAL
        assert row["max_new_tokens_per_turn"] == FREE_MT_MAX_PER_TURN
        assert "14." in turns[0]
        assert "ONLY Section 1" in turns[0]
        for idx in range(1, 14):
            assert f"Section {idx + 1}" in turns[idx]
            assert f"Section {idx}" in turns[idx]


def test_encode_mt_user_bridge_no_duplicate_im_end() -> None:
    class _StubTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            return [ord(ch) for ch in text]

    tok = _StubTok()
    b_with_end = "".join(chr(x) for x in encode_mt_user_bridge(tok, "Next", prev_hit_im_end=False))
    b_no_end = "".join(chr(x) for x in encode_mt_user_bridge(tok, "Next", prev_hit_im_end=True))
    assert b_with_end.startswith("<|im_end|>\n<|im_start|>user\nNext<|im_end|>")
    assert b_with_end.count("<|im_end|>") == 2
    assert b_no_end.startswith("\n<|im_start|>user\nNext<|im_end|>")
    assert b_no_end.count("<|im_end|>") == 1


def test_sample_eval_anchors_respects_assistant_spans() -> None:
    # Two assistant turns separated by a bridge [10, 18)
    spans = [[0, 10], [18, 30]]
    pairs = sample_eval_anchors(gen_len=32, stride=4, max_draft_len=5, assistant_spans=spans)
    assert len(pairs) > 0
    for a, rem in pairs:
        matching = [sp for sp in spans if sp[0] <= a < sp[1] - 1]
        assert len(matching) == 1
        sp = matching[0]
        assert a + rem <= sp[1] - 1
        assert rem <= 5
    # Verify bridge positions never appear
    anchor_pos = {a for a, _ in pairs}
    assert anchor_pos.isdisjoint(set(range(10, 18)))


def test_free_bins_mt_routing() -> None:
    assert free_bins_for_track("2a_mt_pure") == FREE_GEN_BINS_MT
    assert free_bins_for_track("2a_pure") != FREE_GEN_BINS_MT
    mt_bins = free_bins_for_track("2a_mt_pure")
    assert gen_bin_label(0, mt_bins) == "0-200"
    assert gen_bin_label(1500, mt_bins) == "1500-3000"
    assert gen_bin_label(3500, mt_bins) == "3000-6000"
    assert gen_bin_label(7500, mt_bins) == "6000-9000"
    assert gen_bin_label(10000, mt_bins) == "9000-12288"
    assert gen_bin_label(15000, mt_bins) == "9000-12288"


def test_greedy_multiturn_with_stats_dummy_model() -> None:
    EOS_ID = 99
    BRIDGE_BASE = 200

    class _DummyTok:
        def convert_tokens_to_ids(self, token: str) -> int | None:
            return EOS_ID if token == "<|im_end|>" else None

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            # Emit short deterministic token IDs distinguishing prev_hit_im_end
            if text.startswith("<|im_end|>"):
                return [EOS_ID, BRIDGE_BASE, BRIDGE_BASE + 1]
            return [BRIDGE_BASE, BRIDGE_BASE + 1]

    class _DummyTarget:
        def __init__(self, vocab_size: int = 256) -> None:
            self.vocab_size = vocab_size
            self.seen_ids: list[int] = []
            self.seen_pos: list[int] = []
            self.step_count = 0

        def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, position_ids: torch.Tensor, **kwargs):
            ids_list = [int(x) for x in input_ids[0].tolist()]
            pos_list = [int(x) for x in position_ids[0, 0].tolist()]
            assert int(attention_mask.shape[-1]) == len(self.seen_ids) + len(ids_list)
            self.seen_ids.extend(ids_list)
            self.seen_pos.extend(pos_list)
            logits = torch.full((1, 1, self.vocab_size), -10.0)
            self.step_count += 1
            # Turn 1: emit 3 content tokens then EOS on step 4
            if self.step_count in (1, 2, 3):
                nxt = 10 + self.step_count
            elif self.step_count == 4:
                nxt = EOS_ID
            else:
                # Turn 2: emit non-EOS tokens so it hits max_new_tokens_per_turn=5
                nxt = 20 + (self.step_count - 4)
            logits[0, 0, nxt] = 10.0
            return SimpleNamespace(logits=logits)

    init_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    built = BuiltPrompt(
        input_ids=init_ids,
        position_ids=build_1d_position_ids(4),
        media={},
        mm_token_type_ids=None,
        vis_mask=torch.zeros_like(init_ids, dtype=torch.bool),
        old_start=1,
        old_end=1,
        sys_len=1,
        vis_count=0,
        prompt_len=4,
    )
    target = _DummyTarget()
    res = _greedy_multiturn_with_stats(
        target,
        _DummyTok(),
        built,
        turns=["turn1", "turn2"],
        max_total_tokens=100,
        max_new_tokens_per_turn=5,
        stop_token_ids={EOS_ID},
        device=torch.device("cpu"),
    )
    # Turn 1: [11, 12, 13, 99] (len 4, span [0, 3))
    # Bridge (prev_hit_im_end=True): [200, 201] (len 2, idx [4, 6))
    # Turn 2: [21, 22, 23, 24, 25] (len 5, span [6, 11), no EOS)
    assert res["target_greedy_ids"] == [11, 12, 13, EOS_ID, BRIDGE_BASE, BRIDGE_BASE + 1, 21, 22, 23, 24, 25]
    assert res["assistant_spans"] == [[0, 3], [6, 11]]
    assert res["asst_gen_len"] == 8
    assert res["n_turns_run"] == 2
    assert res["turn_stats"][0]["hit_eos"] is True
    assert res["turn_stats"][1]["hit_eos"] is False
    # Exact contiguous forwarded tokens and positions (last token un-forwarded)
    expected_fwd = [1, 2, 3, 4] + res["target_greedy_ids"][:-1]
    assert target.seen_ids == expected_fwd
    assert target.seen_pos == list(range(len(expected_fwd)))
    # Strict JSON serializable (no NaN/Inf)
    json.dumps(res, allow_nan=False)


def test_msd_free_cut_exact_equivalence_at_zero_cut() -> None:
    torch.manual_seed(123)
    hidden = 32
    dummy_draft = _DummyDraft(n_layers=2, hidden_size=hidden, num_heads=4, num_kv_heads=2)
    dummy_draft.fusion_projection = nn.Linear(hidden * 2, hidden, bias=False)
    adapter = MSDSpecAdapter(
        dummy_draft,
        Path("/tmp/m.bin"),
        Path("/tmp/m.json"),
        rope_mode="1d",
    )
    adapter.tree_depth = 3
    prompt_len = 8
    gen_len = 10
    total_len = prompt_len + gen_len
    anchor_a = 4
    device = torch.device("cpu")

    class _Emb(nn.Module):
        def __init__(self, vocab: int, dim: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(vocab, dim))

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return F.embedding(ids, self.weight)

    embed = _Emb(64, hidden)
    input_ids = torch.randint(0, 64, (1, prompt_len), dtype=torch.long)
    target_ids = torch.randint(0, 64, (gen_len,), dtype=torch.long).tolist()
    t_last = torch.randn(1, total_len, hidden)
    t_first = torch.randn(1, total_len, hidden)
    full_keep = torch.arange(prompt_len, dtype=torch.long)
    p_fused_full = adapter._prefill_fused_inputs(
        target_embed=embed,
        input_ids=input_ids,
        keep_pos=full_keep,
        anchor=torch.tensor([[target_ids[0]]], dtype=torch.long),
        target_last_h=t_last[:, :prompt_len, :],
        target_first_h=t_first[:, :prompt_len, :],
        target_mid_h=None,
        visual_mask=torch.zeros_like(input_ids, dtype=torch.bool),
        zero_visual=False,
    )
    tail_len = gen_len + adapter.tree_depth + 4
    draft_pos_f, prefill_pos_f, gen_base_f = adapter._draft_position_plan(
        all_pos=torch.empty(0), prompt_len=prompt_len, keep_pos=full_keep, tail_len=tail_len, device=device
    )

    # Full cache matching Branch A right before anchor_a
    c_full = DynamicCache()
    adapter._layer_forward_cached(
        p_fused_full[:, : prompt_len - 1, :],
        position_ids=prefill_pos_f[..., : prompt_len - 1],
        past_key_values=c_full,
    )
    adapter._layer_forward_cached(
        p_fused_full[:, prompt_len - 1 : prompt_len, :],
        position_ids=prefill_pos_f[..., prompt_len - 1 : prompt_len],
        past_key_values=c_full,
    )
    cond_adv = t_last[:, prompt_len : prompt_len + anchor_a - 1, :]
    tok_adv = torch.tensor([target_ids[1:anchor_a]], dtype=torch.long)
    adapter._layer_forward_cached(
        adapter._step_fused_inputs(cond_hidden=cond_adv, next_token_ids=tok_adv, target_embed=embed),
        position_ids=draft_pos_f[..., gen_base_f : gen_base_f + anchor_a - 1],
        past_key_values=c_full,
    )
    cond = t_last[:, prompt_len + anchor_a - 1 : prompt_len + anchor_a, :]
    tok = torch.tensor([[target_ids[anchor_a]]], dtype=torch.long)
    h_full = adapter._layer_forward_cached(
        adapter._step_fused_inputs(cond_hidden=cond, next_token_ids=tok, target_embed=embed),
        position_ids=draft_pos_f[..., gen_base_f + anchor_a - 1 : gen_base_f + anchor_a],
        past_key_values=c_full,
    )

    cut_fused, keep_all, plans = _build_msd_free_cut_inputs(
        adapter=adapter,
        p_fused_full=p_fused_full,
        t_last_gpu=t_last,
        target_ids=target_ids,
        target_embed=embed,
        prompt_len=prompt_len,
        anchor_a=anchor_a,
        dyn_old_end=prompt_len,  # k_old == 0
        device=device,
    )
    assert int(keep_all.numel()) == prompt_len + anchor_a - 1
    assert int(cut_fused.shape[1]) == prompt_len + anchor_a - 1

    for pkey in ("keeppos", "resetpos"):
        d_pos_c, p_pos_c, g_base_c = plans[pkey]
        c_cut = DynamicCache()
        adapter._layer_forward_cached(cut_fused, position_ids=p_pos_c, past_key_values=c_cut)
        step_pos = (
            d_pos_c[..., g_base_c : g_base_c + 1]
            if pkey == "resetpos"
            else draft_pos_f[..., gen_base_f + anchor_a - 1 : gen_base_f + anchor_a]
        )
        h_cut = adapter._layer_forward_cached(
            adapter._step_fused_inputs(cond_hidden=cond, next_token_ids=tok, target_embed=embed),
            position_ids=step_pos,
            past_key_values=c_cut,
        )
        assert torch.allclose(h_full, h_cut, atol=1e-5)


def test_analyze_2a_mt_pure_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    bins = [f"{lo}-{hi}" for lo, hi in FREE_GEN_BINS_MT]
    for mk in ALL_MODEL_KEYS:
        rows = []
        for s_idx in range(3):
            for b_idx, bl in enumerate(bins):
                for arm, tau in (("Full", max(0.4, 2.5 - 0.25 * b_idx)), ("CutOld-KeepPos", 2.6), ("CutOld-ResetPos", 2.8)):
                    if b_idx < 2 and arm != "Full":
                        continue
                    rows.append(
                        {
                            "model_key": mk,
                            "track": "2a_mt_pure",
                            "sample_id": f"2a_mt_pure_{s_idx+1:02d}",
                            "length": 0,
                            "gen_bin": bl,
                            "arm": arm,
                            "accepted_prefix": tau,
                            "rep_8": 0.03,
                            "p_old_mean": min(0.9, 0.1 * b_idx),
                            "max_abs_err": 1e-5,
                            "target_sha256": f"sha_{s_idx}",
                        }
                    )
        pd.DataFrame(rows).to_parquet(raw_dir / f"2a_mt_pure_{mk}_core.parquet", index=False)

    rc = tc_analyze.main(
        [
            "--run-dir", str(tmp_path),
            "--stage", "final",
            "--bootstrap-reps", "100",
            "--no-legacy-report",
        ]
    )
    assert rc == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert (tmp_path / "summary.md").is_file()
    fig_e = tmp_path / "figures" / "figE_2a_multiturn_collapse.png"
    assert fig_e.is_file() and fig_e.stat().st_size > 1024
    got_bins = [b["gen_bin"] for b in summary["free_tracks_clean"]["2a_mt_pure"]["dflash_bal"]["bins"]]
    assert got_bins == bins
