"""Focused contract unit tests for FINAL v2.2 Stage 2 (R6) modules."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest
import torch

from src.analyze.Validate_Sparrow_hypothesises.final_v22.analyze_r6_scorecard import (
    _compute_stream1_summary,
    _e1_lobo_eval,
    holm_bonferroni,
)
from src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_f1_f2_streaming import assert_donor_visual_alignment
from src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_videomme_data import (
    build_stream1_mcq_prompt,
    build_stream2_explain_prompt,
    parse_mcq_letter,
)
from specforge.modeling.draft.msd import MSDConfig


def test_dual_protocol_prompt_separation_and_mcq_parser() -> None:
    opts = ["A. Red.", "B. Blue.", "C. Green.", "D. Yellow."]
    s1 = build_stream1_mcq_prompt("What color?", opts)
    s2 = build_stream2_explain_prompt("What color?", opts)
    assert "only the letter" in s1.lower()
    assert "detailed, step-by-step description" in s2.lower()
    assert "Options:" not in s2
    assert s1 != s2

    assert parse_mcq_letter("B") == "B"
    assert parse_mcq_letter("  C. ") == "C"
    assert parse_mcq_letter("Answer: D") == "D"
    assert parse_mcq_letter("Option (a)") == "A"
    assert parse_mcq_letter("unknown") is None


def test_variable_prompt_len_donor_visual_alignment() -> None:
    vis_idx = torch.tensor([15, 16, 17, 18], dtype=torch.long)
    rec_pos = torch.arange(30, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1).clone()
    don_pos = torch.arange(42, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1).clone()

    rec = {"sample_id": "rec", "prompt_len": 25, "vis_idx": vis_idx, "all_positions": rec_pos}
    don = {"sample_id": "don", "prompt_len": 37, "vis_idx": vis_idx.clone(), "all_positions": don_pos}
    assert_donor_visual_alignment(rec, don)

    bad_don = {"sample_id": "bad", "prompt_len": 37, "vis_idx": vis_idx + 1, "all_positions": don_pos}
    with pytest.raises(RuntimeError, match="vis_idx mismatch"):
        assert_donor_visual_alignment(rec, bad_don)

    # Differing temporal axis 0 (different video fps/duration) is explicitly allowed;
    # spatial axes 1 & 2 must match identically.
    diff_t_pos = don_pos.clone()
    diff_t_pos[0, :, :] += 7
    diff_t_don = {"sample_id": "diff_t", "prompt_len": 37, "vis_idx": vis_idx.clone(), "all_positions": diff_t_pos}
    assert_donor_visual_alignment(rec, diff_t_don)

    bad_pos = don_pos.clone()
    bad_pos[1, :, 16] = 999
    bad_rope = {"sample_id": "bad_rope", "prompt_len": 37, "vis_idx": vis_idx.clone(), "all_positions": bad_pos}
    with pytest.raises(RuntimeError, match="spatial H/W M-RoPE mismatch"):
        assert_donor_visual_alignment(rec, bad_rope)


def test_holm_bonferroni_step_down() -> None:
    res = holm_bonferroni({"H1": 0.004, "H2a": 0.012, "H2b": 0.020, "H3a": 0.040, "H3b": 0.150}, alpha=0.05)
    assert res["H1"]["p_holm"] == pytest.approx(0.020)
    assert res["H1"]["reject_h0"] is True
    assert res["H2a"]["p_holm"] == pytest.approx(0.048)
    assert res["H2a"]["reject_h0"] is True
    # H2b has p_raw=0.020 > 0.05/3 = 0.01667 => stops step-down rejection!
    assert res["H2b"]["reject_h0"] is False
    assert res["H3a"]["reject_h0"] is False
    assert res["H3b"]["reject_h0"] is False


def test_msd_7b_config_shape() -> None:
    cfg = MSDConfig(
        vocab_size=152064,
        hidden_size=3584,
        intermediate_size=18944,
        num_hidden_layers=1,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        mrope_section=[16, 24, 24],
        attention_bias=True,
    )
    assert cfg.hidden_size == 3584
    assert cfg.num_attention_heads == 28
    assert cfg.num_key_value_heads == 4
    assert cfg.num_hidden_layers == 1


def test_stream1_unified_prefill_no_nan() -> None:
    df = pd.DataFrame(
        [
            {"arm": "AR", "duration": "medium", "is_correct": 1, "letter_agree_with_ar": 1, "exact_parity": 1, "ms_per_token": 9.0, "prefill_s": 7.5, "target_prefill_time_s": np.nan, "fa_dispatch_stats": None},
            {"arm": "AR", "duration": "long", "is_correct": 0, "letter_agree_with_ar": 1, "exact_parity": 1, "ms_per_token": 9.2, "prefill_s": 7.7, "target_prefill_time_s": np.nan, "fa_dispatch_stats": None},
            {"arm": "K256", "duration": "medium", "is_correct": 1, "letter_agree_with_ar": 1, "exact_parity": 1, "ms_per_token": 19.0, "prefill_s": np.nan, "target_prefill_time_s": 7.6, "fa_dispatch_stats": {"sdpa_fallback": 0}},
            {"arm": "K256", "duration": "long", "is_correct": 0, "letter_agree_with_ar": 1, "exact_parity": 1, "ms_per_token": 19.4, "prefill_s": np.nan, "target_prefill_time_s": 7.8, "fa_dispatch_stats": {"sdpa_fallback": 0}},
        ]
    )
    res = _compute_stream1_summary(df)
    for arm in ("AR", "K256"):
        assert math.isfinite(res[arm]["prefill_s_mean"])
        assert res[arm]["sdpa_fallback_total"] == 0
    assert res["AR"]["prefill_s_mean"] == pytest.approx(7.6)
    assert res["K256"]["prefill_s_mean"] == pytest.approx(7.7)
    assert res["K256"]["accuracy_by_duration"] == {"long": 0.0, "medium": 1.0}


def test_e1_lobo_eval_synthetic_klaw() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for vid_idx in range(30):
        vid_offset = float(rng.normal(0.0, 0.35))
        for budget in (3000, 13000, 25000):
            arm_k = [("Cut", 0), ("K64", 64), ("K256", 256), ("K512", 512), ("K2048", 2048), ("r10%", int(0.10 * budget)), ("r25%", int(0.25 * budget)), ("Full", budget)]
            for arm, kv in arm_k:
                tau = 1.6 - 0.1 * (np.log1p(kv) / 8.0) + vid_offset + float(rng.normal(0.0, 0.005))
                rows.append({"sample_id": f"v{vid_idx}", "budget": budget, "arm": arm, "kept_vis": kv, "L_actual": budget, "accepted_prefix": tau})
    res = _e1_lobo_eval(pd.DataFrame(rows), reps=200, seed=42)
    assert math.isfinite(res["pop_dtau_centered"]["ratio"])
    assert math.isfinite(res["r5_matched_pop_tau"]["ratio"])
    assert res["pop_dtau_centered"]["ratio"] < 0.50
    assert res["r5_matched_pop_tau"]["ratio"] < 0.50
