"""Unit tests for Track 2 (7B) official baseline loaders."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from specforge.modeling.draft.msd import MSDConfig, MSDDraftModel
from src.analyze.Validate_Sparrow_hypothesises.paper_baselines_lib import (
    capture_first_last_hidden,
    load_msd_7b_draft,
)


def test_capture_first_last_hidden_matches_full_output_hidden_states() -> None:
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VLConfig,
        Qwen2_5_VLForConditionalGeneration,
    )

    cfg = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 64,
            "rope_scaling": {"type": "mrope", "mrope_section": [2, 1, 1]},
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
        },
    )
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    ids = torch.randint(0, 64, (1, 10))
    with torch.no_grad():
        ref = model(input_ids=ids, output_hidden_states=True)
        with capture_first_last_hidden(model) as hbuf:
            _ = model(input_ids=ids, output_hidden_states=False)
    assert hbuf is not None
    assert torch.equal(hbuf["first"], ref.hidden_states[0])
    assert torch.equal(hbuf["last"], ref.hidden_states[-1])


def test_load_msd_7b_draft_maps_fc_to_fusion_projection(tmp_path: Path) -> None:
    cfg = MSDConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        mrope_section=[2, 1, 1],
        attention_bias=True,
    )
    ref = MSDDraftModel(cfg)
    raw = {}
    for k, v in ref.state_dict().items():
        if k.startswith("fusion_projection."):
            raw["fc." + k[len("fusion_projection.") :]] = v.clone()
        else:
            raw[k] = v.clone()
    ckpt_file = tmp_path / "pytorch_model.bin"
    torch.save(raw, ckpt_file)

    loaded = load_msd_7b_draft(tmp_path, torch.device("cpu"), torch.float32, config=cfg)
    assert torch.equal(loaded.fusion_projection.weight, ref.fusion_projection.weight)
    assert torch.equal(loaded.embed_tokens.weight, ref.embed_tokens.weight)


def test_generate_figures_emits_five_multi_metric_charts(tmp_path: Path) -> None:
    from src.analyze.Validate_Sparrow_hypothesises.summarize_paper_baselines import generate_figures

    def _entry(tau: float, dec_spd: float, e2e: float, pre: float, dec: float, dkv: float, par: float) -> dict:
        stat = lambda v: {"n": 2, "mean": v, "ci_low": v * 0.95, "ci_high": v * 1.05, "std": 0.1}
        return {
            "source_dir": "dummy",
            "metrics": {
                "n": 2,
                "tau_effective": stat(tau),
                "decode_speedup": stat(dec_spd),
                "e2e_speedup": stat(e2e),
                "prefill_s": stat(pre),
                "decode_s": stat(dec),
                "ar_total_s": stat(pre + dec * dec_spd),
                "draft_kv_len": stat(dkv),
                "greedy_parity_rate": par,
            },
        }

    t1_arms = ["GLANCE_N63_V10", "TF3_ddtree_n12", "Base_16", "F0_Normal", "GLANCE_N63_Full", "ViSpec_3B"]
    t2_arms = ["Sparrow_7B", "MSD_cut_0_7B", "MSD_cut_10_7B", "SpecVLM_prune_MSD_7B", "MSD_7B", "ViSpec_7B"]
    summary = {
        "track1_3b": {
            b: {a: _entry(3.0, 1.5, 1.2, 1.0, 1.5, 500.0, 0.2) for a in t1_arms}
            for b in ("400", "3000", "13000", "25000")
        },
        "track2_7b": {
            b: {a: _entry(3.5, 1.6, 1.3, 1.2, 2.0, 400.0, 0.25) for a in t2_arms}
            for b in ("400", "3000", "13000")
        },
    }
    figs = generate_figures(summary, tmp_path / "figs")
    names = {Path(p).name for p in figs}
    assert names == {
        "track1_3b_scaling_4budgets.png",
        "track1_3b_all_variants_heatmap.png",
        "track1_3b_latency_kv_parity.png",
        "track2_7b_official_baselines.png",
        "track2_7b_latency_kv_parity.png",
    }
    for p in figs:
        assert Path(p).is_file() and Path(p).stat().st_size > 1000
