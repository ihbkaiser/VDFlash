"""CPU regression tests for MSD-d1 & Sparrow-3B diagnostic adapters and reporting pipeline."""

from __future__ import annotations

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
