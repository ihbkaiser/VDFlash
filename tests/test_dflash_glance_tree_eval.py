"""Regression tests for 4-DFlash GLANCE Tree-Matched evaluation & slim export."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
SPECFORGE = ROOT / "src/train_Dflash_SpecForge"
GLANCE = ROOT / "externals/GLANCE"
for p in (ROOT, SPECFORGE, GLANCE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.export_dflash_weights_only import export_weights_only, strip_optimizer_from_state
from src.analyze.Validate_Sparrow_hypothesises.glance_tree_adapter import spec_generate_glance_tree
from src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval import (
    build_arm_specs,
    parse_arm_spec,
)


def test_parse_arm_spec_supports_legacy_and_glance_tree_budget() -> None:
    legacy = parse_arm_spec("F0:balanced:full:temporal_spatial")
    assert legacy.name == "F0"
    assert legacy.model_key == "balanced"
    assert legacy.visual_retention is None
    assert legacy.tree_budget is None

    g30 = parse_arm_spec("Bal_Cut_G30:balanced:0.0:temporal_spatial:glance30")
    assert g30.visual_retention == 0.0
    assert g30.tree_budget == 30

    g63 = parse_arm_spec("Bal_Full_G63:balanced:full:temporal_spatial:glance63")
    assert g63.visual_retention is None
    assert g63.tree_budget == 63

    with pytest.raises(ValueError):
        parse_arm_spec("Bad:balanced:full:temporal_spatial:tree30")

    arms = build_arm_specs(
        ["Bal_Full_G30:balanced:full:temporal_spatial:glance30"],
        variant_names=["balanced"],
    )
    assert len(arms) == 1 and arms[0].tree_budget == 30


class _MockTarget(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, eos_id: int = 2) -> None:
        super().__init__()
        self.vocab = vocab
        self.hidden = hidden
        self.eos_id = eos_id
        self.embed = nn.Embedding(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.config = SimpleNamespace(
            image_token_id=None,
            image_token_index=None,
            video_token_id=3,
            video_token_index=None,
            text_config=SimpleNamespace(video_token_id=3),
        )
        # Predict fixed deterministic sequence 5 -> 6 -> 7 -> eos(2)
        self._step_targets = [6, 7, 8, eos_id, eos_id]

    @property
    def dtype(self) -> torch.dtype:
        return torch.float32

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: DynamicCache,
        attention_mask: torch.Tensor | None = None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool = True,
        logits_to_keep: int | None = None,
        output_hidden_states: bool = True,
    ):
        del position_ids, attention_mask, cache_position, use_cache
        bsz, q_len = input_ids.shape
        # Populate/append dummy KV in DynamicCache so compaction can be tested
        layer_kv_len = int(past_key_values.get_seq_length())
        k_new = torch.zeros((bsz, 2, q_len, 8), dtype=self.dtype)
        v_new = torch.zeros((bsz, 2, q_len, 8), dtype=self.dtype)
        past_key_values.update(k_new, v_new, layer_idx=0)

        h = self.embed(input_ids)
        logits = torch.full((bsz, q_len, self.vocab), -10.0, dtype=self.dtype)
        if logits_to_keep == 1:
            logits = torch.full((bsz, 1, self.vocab), -10.0, dtype=self.dtype)
            logits[0, 0, 5] = 10.0
        else:
            # Map token id -> next predicted token deterministically
            next_map = {5: 6, 6: 7, 7: 8, 8: self.eos_id}
            for qi in range(q_len):
                tid = int(input_ids[0, qi].item())
                nxt = next_map.get(tid, self.eos_id)
                logits[0, qi, nxt] = 10.0
        return SimpleNamespace(logits=logits, hidden_states=(h, h))


class _MockDFlash(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, block_size: int = 6, modality_specific: bool = False) -> None:
        super().__init__()
        self.block_size = block_size
        self.mask_token_id = 0
        self.target_layer_ids = [0]
        self.conditioning_type = "modality_specific" if modality_specific else "standard"
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.last_speculative_metrics: dict[str, object] = {}
        self.seen_visual_masks: list[bool] = []
        self.vocab = vocab
        self.hidden = hidden

    def _extract_target_context(self, hidden_states, input_ids, target):
        del target
        feat = hidden_states[-1]
        if self.conditioning_type == "modality_specific":
            return feat, (input_ids == 3)
        return feat, None

    def forward(
        self,
        *,
        target_hidden: torch.Tensor,
        visual_token_mask: torch.Tensor | None,
        noise_embedding: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: DynamicCache,
        use_cache: bool = True,
        is_causal: bool = False,
    ) -> torch.Tensor:
        del is_causal, use_cache, position_ids
        self.seen_visual_masks.append(visual_token_mask is not None)
        bsz, q_len, _ = noise_embedding.shape
        ctx_len = int(target_hidden.shape[1])
        total_new = ctx_len + q_len
        past_key_values.update(
            torch.zeros((bsz, 2, total_new, 8), dtype=noise_embedding.dtype),
            torch.zeros((bsz, 2, total_new, 8), dtype=noise_embedding.dtype),
            layer_idx=0,
        )
        # Return deterministic vectors; lm_head will be patched in test via target._draft_logits hook
        return noise_embedding


@pytest.mark.parametrize("modality_specific", [False, True])
@pytest.mark.parametrize("tree_budget,retention", [(30, None), (63, 0.0)])
def test_spec_generate_glance_tree_round_contract(
    modality_specific: bool, tree_budget: int, retention: float | None
) -> None:
    target = _MockTarget()
    # Set lm_head rows so position 1 predicts 6, position 2 predicts 7, etc.
    with torch.no_grad():
        target.lm_head.weight.zero_()
        # draft receives mask_token_id=0 embeddings everywhere except slot 0 -> constant output;
        # bias token 6/7/8 slightly via embed weight or test exact metrics flow
        target.lm_head.weight[6] = 1.0

    draft = _MockDFlash(modality_specific=modality_specific)
    input_ids = torch.tensor([[1, 3, 3, 3, 4]], dtype=torch.long)  # 3 visual tokens (id=3)
    out = spec_generate_glance_tree(
        draft,
        target,
        input_ids,
        tree_budget=tree_budget,
        branch_k=4,
        max_new_tokens=16,
        stop_token_ids=[2],
        visual_retention=retention,
        profile_timing=True,
    )
    gen = out[0, input_ids.shape[1] :].tolist()
    assert gen == [5, 6, 7, 8, 2]

    m = draft.last_speculative_metrics
    assert m["tree_budget"] == tree_budget
    assert m["draft_kv_bytes_peak"] > 0
    assert m["target_kv_bytes_peak"] > 0
    assert len(m["accepted_draft_tokens_per_round"]) == m["rounds"]
    assert len(m["valid_acceptance_rounds"]) == m["rounds"]
    if retention == 0.0:
        assert m["visual_tokens_retained"] == 0
        assert m["visual_tokens_total"] == 3
    if modality_specific:
        assert all(draft.seen_visual_masks)


def test_export_dflash_weights_only_preserves_metadata_and_weights(tmp_path: Path) -> None:
    src = tmp_path / "training_state.pt"
    dst = tmp_path / "weights_only.pt"
    payload = {
        "model": {"fc.weight": torch.tensor([[1.25, -0.5]])},
        "dflash_hidden_state_metadata": {"conditioning_type": "modality_specific", "layer_ids": [18]},
        "step": 6372,
        "optimizer": {"state": torch.zeros(1024)},
        "replicated_optimizer_state": {"state": torch.zeros(1024)},
        "lr_scheduler": {"last_epoch": 10},
    }
    torch.save(payload, src)
    stripped = strip_optimizer_from_state(payload)
    assert "optimizer" not in stripped and "replicated_optimizer_state" not in stripped and "lr_scheduler" not in stripped
    assert stripped["dflash_hidden_state_metadata"] == payload["dflash_hidden_state_metadata"]

    info = export_weights_only(src, dst)
    assert info["dst_bytes"] < info["src_bytes"]
    reloaded = torch.load(dst, map_location="cpu", weights_only=False)
    assert torch.equal(reloaded["model"]["fc.weight"], payload["model"]["fc.weight"])
    assert reloaded["dflash_hidden_state_metadata"] == payload["dflash_hidden_state_metadata"]
