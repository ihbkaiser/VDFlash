"""CPU regression tests for MSD-d1 & Sparrow-3B diagnostic adapters and reporting pipeline."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from PIL import Image
import pytest
import torch
import torch.nn as nn

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from specforge.modeling.draft.msd import MSDConfig, MSDDraftModel
from sparrow.model.cnets_sparrow import Model as SparrowDraftModel
from sparrow.model.configs import EConfig
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    MSDSpecAdapter,
    SparrowSpecAdapter,
    load_diagnostic_draft_adapter,
)
from src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval import (
    ModelVariant,
    _materialize_variant_draft,
    _resolve_checkpoint_state,
)


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.01 * torch.tanh(self.proj(x))


class _TinyTargetLM(nn.Module):
    def __init__(self, vocab: int, hidden: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyDecoderLayer(hidden) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden)


class _TinyTargetModel(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, num_layers: int = 19) -> None:
        super().__init__()
        self.dtype = torch.float32
        self.config = SimpleNamespace(image_token_id=28, video_token_id=29)
        self.language_model = _TinyTargetLM(vocab, hidden, num_layers)
        self.model = SimpleNamespace(language_model=self.language_model)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del position_ids, kwargs
        h = self.language_model.embed_tokens(input_ids)
        if past_key_values is not None and use_cache:
            # Store dummy KV entries matching length so DynamicCache advances seq_len
            dummy_k = h[:, :, :1].unsqueeze(1).expand(1, 1, input_ids.shape[1], h.shape[-1]).clone()
            past_key_values.update(dummy_k, dummy_k, 0)
        for layer in self.language_model.layers:
            h = layer(h)
        h = self.language_model.norm(h)
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, hidden_states=(h,) if output_hidden_states else None)


def _create_tiny_msd_export(root: Path, vocab: int = 32, hidden: int = 16) -> tuple[Path, Path]:
    cfg_path = root / "config.json"
    cfg_dict = {
        "architectures": ["MSDDraftModel"],
        "model_type": "msd",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "mrope_section": [1, 1, 0],
        "attention_bias": True,
    }
    cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")
    # Build upstream fc.* state dict from MSDDraftModel
    model = MSDDraftModel(MSDConfig(**{k: v for k, v in cfg_dict.items() if k != "model_type"}))
    sd = {}
    for k, v in model.state_dict().items():
        if k.startswith("fusion_projection."):
            sd["fc." + k[len("fusion_projection."):]] = v
        else:
            sd[k] = v
    bin_path = root / "pytorch_model.bin"
    torch.save(sd, bin_path)
    return cfg_path, bin_path


def _create_tiny_sparrow_export(root: Path, vocab: int = 32, hidden: int = 16) -> tuple[Path, Path]:
    cfg_path = root / "config.json"
    cfg_dict = {
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "model_type": "qwen2_5_vl",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "qkv_bias": True,
        "hidden_act": "silu",
        "initializer_range": 0.02,
    }
    cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")
    econfig = EConfig.from_pretrained(str(cfg_path))
    model = SparrowDraftModel(econfig, load_emb=False)
    bin_path = root / "pytorch_model.bin"
    torch.save(model.state_dict(), bin_path)
    return cfg_path, bin_path


def test_adapters_load_and_run_all_diagnostic_groups(tmp_path: Path) -> None:
    torch.manual_seed(0)
    msd_dir = tmp_path / "msd"
    sparrow_dir = tmp_path / "sparrow"
    msd_dir.mkdir()
    sparrow_dir.mkdir()

    msd_cfg, msd_bin = _create_tiny_msd_export(msd_dir)
    sp_cfg, sp_bin = _create_tiny_sparrow_export(sparrow_dir)

    assert _resolve_checkpoint_state(msd_dir) == msd_bin
    assert _resolve_checkpoint_state(sparrow_dir) == sp_bin

    msd_adapter = _materialize_variant_draft(
        ModelVariant("msd_d1", msd_cfg, msd_bin), target_model_path="unused", target_model_revision=None
    ).to(dtype=torch.float32)
    sp_adapter = load_diagnostic_draft_adapter(sp_bin, sp_cfg, device="cpu", dtype=torch.float32)
    assert isinstance(msd_adapter, MSDSpecAdapter)
    assert isinstance(sp_adapter, SparrowSpecAdapter)
    msd_adapter.tree_depth = 3
    msd_adapter.tree_top_k = 4
    msd_adapter.tree_max_nodes = 12
    sp_adapter.tree_depth = 3
    sp_adapter.tree_top_k = 4
    sp_adapter.tree_max_nodes = 12

    target = _TinyTargetModel().eval()
    # Prompt: 2 text + 6 video_pad (29) + 2 text
    input_ids = torch.tensor([[1, 2, 29, 29, 29, 29, 29, 29, 3, 4]], dtype=torch.long)
    pos_ids = torch.arange(10, dtype=torch.long).view(1, 1, 10).expand(3, 1, 10).clone()

    for adapter in (msd_adapter, sp_adapter):
        for ret, zero in ((None, False), (0.5, False), (0.0, False), (None, True)):
            out = adapter.spec_generate(
                target,
                input_ids,
                max_new_tokens=8,
                stop_token_ids=[31],
                position_ids=pos_ids,
                visual_retention=ret,
                visual_selector="temporal_spatial",
                zero_visual=zero,
            )
            assert out.shape[1] > input_ids.shape[1]
            metrics = adapter.last_speculative_metrics
            assert len(metrics["accepted_draft_tokens_per_round"]) == len(metrics["valid_acceptance_rounds"])
            if ret == 0.0:
                assert metrics["visual_tokens_retained"] == 0
            elif ret is None:
                assert metrics["visual_tokens_retained"] == 6

        # Test Group 1B attention capture
        cap = adapter.capture_attention_case(
            target=target,
            input_ids=input_ids,
            position_ids=pos_ids,
            media={},
            prompt_regions={
                "visual": [2, 3, 4, 5, 6, 7],
                "question_text": [0, 1, 8, 9],
                "answer_hint": [],
                "other_text": [],
                "other_prompt_context": [],
            },
            target_output_ids=[5, 6, 7, 8, 9, 10],
            visual_condition="full",
            retention_percentage=100.0,
        )
        assert cap["actual_visual_tokens"] == 6
        assert cap["draft_context_visual_tokens"] == 6
        assert len(cap["third_records"][1]) >= 1

        # Test Group 2 fixed-trajectory replay
        rep = adapter.replay_fixed_trajectory_pair(
            target=target,
            input_ids=input_ids,
            position_ids=pos_ids,
            media={},
            target_output_ids=[5, 6, 7, 8, 9, 10],
            budget=400,
        )
        assert rep["status"] == "ok"
        assert len(rep["slots"]) == 5
        assert all(s["jsd_bits_full_vocab"] >= 0.0 for s in rep["slots"])


def test_report_msd_sparrow_diagnostics_builds_all_figures(tmp_path: Path) -> None:
    res_root = tmp_path / "results"
    rep_dir = tmp_path / "report"
    for b in (400, 3000, 13000, 25000):
        d = res_root / f"vdc50_{b}_sdpa"
        d.mkdir(parents=True)
        row = {
            "id": f"v1_{b}",
            "sample_id": "v1",
            "visual_budget": b,
            "target_output_tokens": 10,
            "target_output_sha256": "abc",
            "target_prediction_text": "a red square",
            "target_generate_time_s": 1.0,
            "arms": {
                arm: {
                    "visual_tokens_retained": 0 if arm == "Cut" else b,
                    "parity": True,
                    "tau_proposal": 1.5,
                    "tau_effective": 2.5 if arm == "Full" else 2.4,
                    "esr": 1.1,
                    "dsr": 1.2,
                    "draft_kv_bytes_peak": 1024 * 1024,
                    "speculative_total_time_s": 0.9,
                    "speculative_decode_time_s": 0.7,
                    "target_prefill_time_s": 0.2,
                    "visual_selection_time_s": 0.01,
                    "draft_forward_time_s": 0.3,
                    "target_verifier_time_s": 0.39,
                    "spec_output_tokens": 10,
                    "accepted_draft_tokens_per_round": [2, 1],
                    "proposal_capacity_per_round": [3, 3],
                    "effective_tokens_per_round": [3, 2],
                    "valid_acceptance_rounds": [True, True],
                }
                for arm in ("Full", "Ret75", "Ret50", "Ret25", "Ret10", "Cut", "Zero")
            },
        }
        (d / "samples.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

        mdir = res_root / f"mechanisms_{b}"
        mdir.mkdir(parents=True)
        (mdir / "attention_cases_progress.jsonl").write_text(
            json.dumps({
                "target_visual_tokens": b,
                "visual_condition": "full",
                "visual_mass": 0.4,
                "visual_density": 0.001,
                "generated_target_mass": 0.3,
                "by_output_third": {"1": {"visual": {"mass": 0.45}}, "2": {"visual": {"mass": 0.40}}, "3": {"visual": {"mass": 0.35}}},
            }) + "\n",
            encoding="utf-8",
        )
        (mdir / "replay_summary.json").write_text(
            json.dumps({"summary": [
                {"budget": b, "metric": "jsd_bits_full_vocab", "n": 1, "mean": 0.1, "ci95_low": 0.1, "ci95_high": 0.1},
                {"budget": b, "metric": "top1_changed", "n": 1, "mean": 0.2, "ci95_low": 0.2, "ci95_high": 0.2},
                {"budget": b, "metric": "delta_hit_cut_minus_full", "n": 1, "mean": 0.05, "ci95_low": 0.05, "ci95_high": 0.05},
            ]}),
            encoding="utf-8",
        )
        (mdir / "replay_slot_summary.csv").write_text(
            "budget,arm,slot,videos,blocks_total,risk_set,first_rejects,survival,hazard,hit_at_1,jsd_mean\n"
            f"{b},Full,1,1,4,4,1,0.75,0.25,0.75,0.1\n"
            f"{b},Cut,1,1,4,4,2,0.50,0.50,0.50,0.1\n",
            encoding="utf-8",
        )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.report_msd_sparrow_diagnostics",
            "--checkpoint-name",
            "sparrow_3b",
            "--title",
            "Sparrow-Qwen2.5-VL-3B-Instruct",
            "--results-root",
            str(res_root),
            "--report-dir",
            str(rep_dir),
            "--tree-depth",
            "3",
            "--tree-desc",
            "depth=3, top_k=8, max_nodes=30",
        ],
        check=True,
    )
    assert (rep_dir / "bao_cao.md").is_file()
    for stem in (
        "F1_campaign",
        "F2_campaign",
        "F3_campaign_attention",
        "F4_campaign",
        "F5_campaign_replay",
        "F6_campaign",
        "S1_campaign_slots",
        "S2_campaign_iterations",
    ):
        assert (rep_dir / "figures" / f"{stem}.pdf").is_file()
        with Image.open(rep_dir / "figures" / f"{stem}.png") as im:
            assert all(abs(d - 300) < 0.2 for d in im.info["dpi"])

    # Also verify --arm-prefix extraction from a shared samples.jsonl
    from scripts.report_msd_sparrow_diagnostics import _strip_arm_prefix
    shared_rows = [{"sample_id": "v1", "arms": {"MSD_Full": {"tau_effective": 2.0}, "Sparrow_Full": {"tau_effective": 3.0}}}]
    assert _strip_arm_prefix(shared_rows, "MSD_") == [{"sample_id": "v1", "arms": {"Full": {"tau_effective": 2.0}}}]
    assert _strip_arm_prefix(shared_rows, "Sparrow_") == [{"sample_id": "v1", "arms": {"Full": {"tau_effective": 3.0}}}]


def test_msd_multilayer_mrope_training_state_equivalence_and_attention(tmp_path: Path) -> None:
    from transformers import DynamicCache

    torch.manual_seed(7)
    vocab, hidden, depth = 32, 16, 3
    cfg_dict = {
        "architectures": ["MSDDraftModel"],
        "model_type": "msd",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": 32,
        "num_hidden_layers": depth,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "mrope_section": [1, 1, 0],
        "attention_bias": True,
        "rope_mode": "mrope",
    }
    cfg_path = tmp_path / "msd_d3.json"
    cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")

    ref_model = MSDDraftModel(
        MSDConfig(**{k: v for k, v in cfg_dict.items() if k not in {"model_type", "rope_mode"}})
    ).eval()
    sd_without_emb = {
        k: v for k, v in ref_model.state_dict().items() if k != "embed_tokens.weight"
    }
    ts_path = tmp_path / "training_state.pt"
    torch.save({"global_step": 80000, "epoch": 37, "draft_state_dict": sd_without_emb}, ts_path)

    adapter_bf16 = _materialize_variant_draft(
        ModelVariant("msd_d3", cfg_path, ts_path),
        target_model_path="unused",
        target_model_revision=None,
    )
    assert isinstance(adapter_bf16, MSDSpecAdapter)
    adapter = load_diagnostic_draft_adapter(ts_path, cfg_path, device="cpu", dtype=torch.float32)
    assert isinstance(adapter, MSDSpecAdapter)
    assert adapter.rope_mode == "mrope"
    assert len(adapter.draft.layers) == depth
    assert adapter.draft.embed_tokens is None

    # Numerical equivalence between chunked _layer_forward_cached (>2048 tokens) and MSDDraftModel.forward
    seq_len = 2060
    cond_h = torch.randn(1, seq_len, hidden)
    next_emb = torch.randn(1, seq_len, hidden)
    vis_mask = torch.zeros(1, seq_len, dtype=torch.bool)
    vis_mask[0, 10:20] = True
    pos_3d = torch.stack(
        [
            torch.arange(seq_len, dtype=torch.long),
            torch.arange(seq_len, dtype=torch.long) * 2,
            torch.arange(seq_len, dtype=torch.long) + 3,
        ],
        dim=0,
    ).unsqueeze(1)
    with torch.no_grad():
        ref_out = ref_model(
            conditioning_hidden_state=cond_h,
            next_token_embeddings=next_emb,
            visual_embeddings=next_emb,
            visual_token_mask=vis_mask,
            position_ids=pos_3d,
        )
        fused = adapter.draft.prepare_inputs(cond_h, next_emb, next_emb, vis_mask)
        cache = DynamicCache()
        cached_out = adapter._layer_forward_cached(
            fused, position_ids=pos_3d, past_key_values=cache
        )
    torch.testing.assert_close(cached_out, ref_out, atol=1e-5, rtol=1e-5)
    assert cache.get_seq_length() == seq_len

    # Verify spec_generate, 3-layer Group 1B attention, and Group 2 replay
    adapter.tree_depth = 3
    adapter.tree_top_k = 4
    adapter.tree_max_nodes = 12
    target = _TinyTargetModel(vocab=vocab, hidden=hidden).eval()
    input_ids = torch.tensor([[1, 2, 29, 29, 29, 29, 29, 29, 3, 4]], dtype=torch.long)
    pos_ids = torch.stack(
        [
            torch.arange(10, dtype=torch.long),
            torch.tensor([0, 1, 2, 2, 3, 3, 4, 4, 5, 6], dtype=torch.long),
            torch.tensor([0, 1, 2, 3, 2, 3, 2, 3, 5, 6], dtype=torch.long),
        ],
        dim=0,
    ).unsqueeze(1)
    for ret, zero in ((None, False), (0.0, False), (None, True)):
        out = adapter.spec_generate(
            target,
            input_ids,
            max_new_tokens=8,
            stop_token_ids=[31],
            position_ids=pos_ids,
            visual_retention=ret,
            visual_selector="temporal_spatial",
            zero_visual=zero,
        )
        assert out.shape[1] > input_ids.shape[1]

    cap = adapter.capture_attention_case(
        target=target,
        input_ids=input_ids,
        position_ids=pos_ids,
        media={},
        prompt_regions={
            "visual": [2, 3, 4, 5, 6, 7],
            "question_text": [0, 1, 8, 9],
            "answer_hint": [],
            "other_text": [],
            "other_prompt_context": [],
        },
        target_output_ids=[5, 6, 7, 8, 9, 10],
        visual_condition="full",
        retention_percentage=100.0,
    )
    assert sorted(cap["third_records_by_layer"].keys()) == [0, 1, 2]

    rep = adapter.replay_fixed_trajectory_pair(
        target=target,
        input_ids=input_ids,
        position_ids=pos_ids,
        media={},
        target_output_ids=[5, 6, 7, 8, 9, 10],
        budget=400,
    )
    assert rep["status"] == "ok"
    assert len(rep["slots"]) == 5


def test_report_multilayer_f3_heatmap(tmp_path: Path) -> None:
    from scripts.report_msd_sparrow_diagnostics import _plot_f3

    attn_rows = []
    for b in (400, 25000):
        for cond in ("full", "zero", "cut"):
            by_layer = {
                str(li): {
                    "overall_regions": {
                        "visual": {"mass": 0.4 - 0.05 * li if cond != "cut" else 0.0, "density": 1e-4},
                        "question_text": {"mass": 0.2},
                        "generated_target_hidden": {"mass": 0.3 + 0.05 * li},
                        "current_draft_query": {"mass": 0.1},
                    }
                }
                for li in range(3)
            }
            attn_rows.append(
                {
                    "target_visual_tokens": b,
                    "visual_condition": cond,
                    "visual_mass": 0.35 if cond != "cut" else 0.0,
                    "visual_density": 1e-4,
                    "generated_target_mass": 0.35,
                    "by_layer": by_layer,
                }
            )
    dest = tmp_path / "F3_campaign_attention"
    _plot_f3("MSD-d3", attn_rows, dest)
    assert dest.with_suffix(".pdf").is_file()
    with Image.open(dest.with_suffix(".png")) as im:
        assert all(abs(d - 300) < 0.2 for d in im.info["dpi"])


def test_build_msd_depth_synthesis(tmp_path: Path) -> None:
    from scripts.build_msd_depth_synthesis import build_synthesis

    d1_root = tmp_path / "d1" / "shared"
    d3d5_root = tmp_path / "d3d5" / "shared"
    rep_dir = tmp_path / "report_synth"

    def _arm_payload(tau_eff: float, dsr: float, vis: int, kv: int) -> dict[str, object]:
        return {
            "visual_tokens_retained": vis,
            "parity": True,
            "tau_proposal": tau_eff - 0.3,
            "tau_effective": tau_eff,
            "esr": dsr * 0.9,
            "dsr": dsr,
            "draft_kv_bytes_peak": kv,
            "speculative_total_time_s": 0.9,
            "speculative_decode_time_s": 0.7,
            "target_prefill_time_s": 0.2,
            "visual_selection_time_s": 0.01,
            "draft_forward_time_s": 0.3,
            "target_verifier_time_s": 0.39,
            "spec_output_tokens": 10,
            "spec_prediction_text": "a cat on a mat",
            "accepted_draft_tokens_per_round": [2, 1],
            "proposal_capacity_per_round": [3, 3],
            "effective_tokens_per_round": [3, 2],
            "valid_acceptance_rounds": [True, True],
        }

    # Build synthetic 1A (400..25000 SDPA) and 1A-FA (13000, 25000 FA)
    for b in (400, 3000, 13000, 25000):
        # d1 root
        d1_vdc = d1_root / f"vdc50_{b}_sdpa"
        d1_vdc.mkdir(parents=True)
        (d1_vdc / "summary.json").write_text(
            json.dumps({"gpu_name": "NVIDIA L4" if b >= 13000 else "NVIDIA RTX A4000", "peak_allocated_memory_gb": 10.0}),
            encoding="utf-8",
        )
        d1_row = {
            "id": f"v1_{b}",
            "sample_id": "v1",
            "visual_budget": b,
            "target_output_tokens": 10,
            "target_output_sha256": "abc",
            "target_prediction_text": "a cat on a mat",
            "target_generate_time_s": 1.0,
            "arms": {
                f"MSD_{arm}": _arm_payload(3.2 if arm != "Cut" else 3.5, 1.4, 0 if arm == "Cut" else b, 512 * 1024)
                for arm in ("Full", "Ret75", "Ret50", "Ret25", "Cut", "Zero")
            },
        }
        (d1_vdc / "samples.jsonl").write_text(json.dumps(d1_row) + "\n", encoding="utf-8")

        # d3d5 shared root
        d35_vdc = d3d5_root / f"vdc50_{b}_sdpa"
        d35_vdc.mkdir(parents=True)
        (d35_vdc / "summary.json").write_text(
            json.dumps({"gpu_name": "NVIDIA GeForce RTX 3090" if b >= 13000 else "NVIDIA RTX A4000", "peak_allocated_memory_gb": 15.0}),
            encoding="utf-8",
        )
        d35_row = {
            "id": f"v1_{b}",
            "sample_id": "v1",
            "visual_budget": b,
            "target_output_tokens": 10,
            "target_output_sha256": "abc",
            "target_prediction_text": "a cat on a mat",
            "target_generate_time_s": 1.0,
            "arms": {
                **{f"D3_{arm}": _arm_payload(1.10, 0.90, 0 if arm == "Cut" else b, 3 * 512 * 1024) for arm in ("Full", "Ret75", "Ret50", "Ret25", "Cut", "Zero")},
                **{f"D5_{arm}": _arm_payload(1.22, 0.96, 0 if arm == "Cut" else b, 5 * 512 * 1024) for arm in ("Full", "Ret75", "Ret50", "Ret25", "Cut", "Zero")},
            },
        }
        (d35_vdc / "samples.jsonl").write_text(json.dumps(d35_row) + "\n", encoding="utf-8")

        if b in (13000, 25000):
            for root_dir, prefixes, gpu in (
                (d1_root, ("MSD_",), "NVIDIA L4"),
                (d3d5_root, ("D3_", "D5_"), "NVIDIA GeForce RTX 3090"),
            ):
                fa_dir = root_dir / f"vdc50_{b}_fa"
                fa_dir.mkdir(parents=True)
                (fa_dir / "summary.json").write_text(json.dumps({"gpu_name": gpu, "peak_allocated_memory_gb": 12.0}), encoding="utf-8")
                fa_arms = {
                    f"{p}{arm}": _arm_payload(3.1 if p == "MSD_" else 1.2, 1.5, 0 if arm == "Cut" else b, 1024 * 1024)
                    for p in prefixes
                    for arm in ("Full", "Cut")
                }
                (fa_dir / "samples.jsonl").write_text(
                    json.dumps({"id": f"v1_{b}", "sample_id": "v1", "visual_budget": b, "target_output_tokens": 10, "target_output_sha256": "abc", "target_generate_time_s": 1.0, "arms": fa_arms}) + "\n",
                    encoding="utf-8",
                )

        # Mechanisms (Group 1B & 2)
        for root_dir, ckpt_name, n_layers in (
            (d1_root, "msd_d1", 1),
            (d3d5_root, "msd_d3", 3),
            (d3d5_root, "msd_d5", 5),
        ):
            mdir = root_dir / f"mechanisms_{b}" / ckpt_name
            mdir.mkdir(parents=True)
            attn_list = []
            for cond in ("full", "cut"):
                for li in range(n_layers):
                    attn_list.append(
                        {
                            "checkpoint_name": ckpt_name,
                            "sample_id": "v1",
                            "target_visual_tokens": b,
                            "visual_condition": cond,
                            "layer_index": li,
                            "axis": "normalized_output_third",
                            "index": 1,
                            "regions": {
                                "visual": {"mass": 0.2 if cond == "full" else 0.0, "density": 1e-4},
                                "question_text": {"mass": 0.05, "density": 2e-4},
                                "other_text": {"mass": 0.45, "density": 2e-2},
                                "generated_target_hidden": {"mass": 0.15, "density": 5e-3},
                                "current_draft_query": {"mass": 0.15, "density": 3e-2},
                            },
                        }
                    )
            with gzip.open(mdir / "mechanism_evidence.json.gz", "wt", encoding="utf-8") as gz:
                json.dump({"schema_version": 2, "checkpoint_name": ckpt_name, "cases": [], "attention": attn_list}, gz)
            (mdir / "replay_summary.json").write_text(
                json.dumps(
                    {
                        "checkpoint_name": ckpt_name,
                        "summary": [
                            {"budget": b, "metric": "jsd_bits_full_vocab", "n": 1, "mean": 0.2, "ci95_low": 0.2, "ci95_high": 0.2},
                            {"budget": b, "metric": "hit_at_1_full", "n": 1, "mean": 0.5, "ci95_low": 0.5, "ci95_high": 0.5},
                            {"budget": b, "metric": "hit_at_1_cut", "n": 1, "mean": 0.55, "ci95_low": 0.55, "ci95_high": 0.55},
                            {"budget": b, "metric": "delta_hit_cut_minus_full", "n": 1, "mean": 0.05, "ci95_low": 0.05, "ci95_high": 0.05},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (mdir / "replay_slot_summary.csv").write_text(
                "budget,arm,slot,videos,blocks_total,risk_set,first_rejects,survival,hazard,hit_at_1,jsd_mean\n"
                f"{b},Full,1,1,4,4,1,0.75,0.25,0.75,0.2\n",
                encoding="utf-8",
            )

    # Held-out datasets (Group 3)
    heldout_meta = {
        "videochair": {"dataset": "videochair", "ground_truth_captions": ["a cat on a mat"], "ground_truth_objects": ["cat", "mat"], "answer": "a cat on a mat"},
        "vidhalluc": {"dataset": "vidhalluc", "task_type": "BinaryQA", "choices": {"A": "Yes", "B": "No"}, "answer": "Yes"},
        "mvbench": {"dataset": "mvbench", "task": "action", "candidates": ["Yes", "No"], "answer": "Yes"},
    }
    heldout_pred = {"videochair": "a cat on a mat", "vidhalluc": "A. Yes", "mvbench": "A"}
    for ds, meta in heldout_meta.items():
        for root_dir, prefixes in ((d1_root, ("MSD_",)), (d3d5_root, ("D3_", "D5_"))):
            hdir = root_dir / f"heldout_{ds}"
            hdir.mkdir(parents=True)
            (hdir / "summary.json").write_text(json.dumps({"gpu_name": "NVIDIA RTX A4000"}), encoding="utf-8")
            arms = {}
            for p in prefixes:
                for arm in ("Full", "Cut", "Zero"):
                    ap = _arm_payload(2.0 if p == "MSD_" else 1.15, 1.1, 400, 512 * 1024)
                    ap["spec_prediction_text"] = heldout_pred[ds]
                    arms[f"{p}{arm}"] = ap
            row = {
                "id": f"{ds}_1",
                "sample_id": f"{ds}_1",
                "target_output_tokens": 5,
                "target_output_sha256": "abc",
                "target_prediction_text": heldout_pred[ds],
                "target_generate_time_s": 0.5,
                "meta": meta,
                "arms": arms,
            }
            (hdir / "samples.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    progress = build_synthesis(d1_root, d3d5_root, rep_dir)
    # 1 mock sample < 50/100/500 expected triggers INCOMPLETE list while proving full pipeline works cleanly
    assert progress["status"] == "INCOMPLETE"
    assert (rep_dir / "bao_cao_tong_hop_msd.md").is_file()
    for csv_name in (
        "depth_sweep_vdc_summary.csv",
        "depth_paired_contrasts.csv",
        "depth_attention_layers.csv",
        "depth_replay_summary.csv",
        "depth_heldout_summary.csv",
    ):
        assert (rep_dir / "tables" / csv_name).is_file()
    attn_csv_text = (rep_dir / "tables" / "depth_attention_layers.csv").read_text(encoding="utf-8")
    assert "0.2" in attn_csv_text
    for stem in (
        "Fig1_depth_tau_speedup_sweep",
        "Fig2_depth_paired_d5_minus_d3",
        "Fig3_depth_attention_mechanisms",
        "Fig4_depth_replay_and_slots",
        "Fig5_depth_heldout_quality",
    ):
        assert (rep_dir / "figures" / f"{stem}.pdf").is_file()
        with Image.open(rep_dir / "figures" / f"{stem}.png") as im:
            assert all(abs(d - 300) < 0.2 for d in im.info["dpi"])
