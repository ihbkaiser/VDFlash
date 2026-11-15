# coding=utf-8
"""Tests for DFlash 10% Visual Self-Distillation implementation.

Covers:
1. Visual context selection and retention mask (prefix vs temporal_spatial).
2. The 3 supervision signals (Target CE, Teacher KL, Target Gating).
3. All 5 training recipes (dual, target_ce, teacher_kl, gated, gated_mean_scaled).
4. Gradient isolation (student learns, teacher/head/embed stay frozen).
5. Comprehensive telemetry logging and ratio metric conservation.
6. Checkpointed chunk reduce invariance.
"""

import math
import sys
from pathlib import Path
from typing import Optional
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
SPECFORGE_PATH = REPO / "src" / "train_Dflash_SpecForge"
if str(SPECFORGE_PATH) not in sys.path:
    sys.path.insert(0, str(SPECFORGE_PATH))

from specforge.algorithms.common.dflash_self_distill import (
    OnlineDFlashSelfDistillModel,
    build_visual_context_keep_mask,
    _select_temporal_spatial,
)


# --- Helper Stubs for CPU Unit Testing ---

class _LightweightDraftStub(nn.Module):
    """Simple linear projection draft stub for unit testing without full VLM weights."""
    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.hidden_size = hidden_size
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.sliding_window = None

    def forward(self, position_ids, noise_embedding, target_hidden, attention_mask):
        bsz, draft_len, h_dim = noise_embedding.shape
        return self.proj(noise_embedding)


def _build_test_model(
    recipe: str = "dual",
    retention: float = 0.1,
    selector: str = "temporal_spatial",
    kd_weight: float = 0.5,
    kd_temperature: float = 1.0,
    hidden_size: int = 64,
    vocab_size: int = 100,
    block_size: int = 4,
    num_anchors: int = 8,
    objective_chunk_blocks: int = 4,
):
    student_draft = _LightweightDraftStub(hidden_size)
    teacher_draft = _LightweightDraftStub(hidden_size)
    lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
    embed_tokens = nn.Embedding(vocab_size, hidden_size)
    mask_token_id = 99
    visual_token_ids = [50, 51]

    model = OnlineDFlashSelfDistillModel(
        draft_model=student_draft,
        teacher_draft_model=teacher_draft,
        target_lm_head=lm_head,
        target_embed_tokens=embed_tokens,
        mask_token_id=mask_token_id,
        block_size=block_size,
        attention_backend="eager",
        num_anchors=num_anchors,
        objective_chunk_blocks=objective_chunk_blocks,
        loss_decay_gamma=None,
        visual_token_ids=visual_token_ids,
        visual_retention=retention,
        visual_selector=selector,
        recipe=recipe,
        kd_weight=kd_weight,
        kd_temperature=kd_temperature,
    )
    return model


# --- 1. Visual Context Selection Tests ---

def test_keep_mask_exact_retention_prefix():
    # 2 batches, seq_len = 20. 10 visual tokens (id=50) and 10 text tokens (id=10)
    input_ids = torch.tensor([
        [10] * 5 + [50] * 10 + [10] * 5,
        [50] * 12 + [10] * 8,
    ])
    retention = 0.1  # ceil(10 * 0.1) = 1, ceil(12 * 0.1) = 2
    mask = build_visual_context_keep_mask(
        input_ids,
        position_ids=None,
        visual_token_ids=[50],
        retention=retention,
        selector="prefix",
    )

    # Text tokens must always be kept (True)
    assert mask[0, :5].all()
    assert mask[0, 15:].all()
    assert mask[1, 12:].all()

    # Visual tokens retained count
    assert (mask[0] & (input_ids[0] == 50)).sum().item() == 1
    assert (mask[1] & (input_ids[1] == 50)).sum().item() == 2

    # Prefix selector keeps the earliest visual positions
    assert mask[0, 5].item() is True
    assert not mask[0, 6:15].any()


def test_keep_mask_temporal_spatial_selection():
    # 1 sequence with 12 visual tokens across 3 temporal frames (4 tokens per frame: 2x2 grid)
    # Temporal IDs: frame 0, 1, 2
    # Spatial: (H, W) in { (0,0), (0,1), (1,0), (1,1) }
    T = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
    H = [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]
    W = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]

    input_ids = torch.full((1, 12), 50, dtype=torch.long)
    position_ids = torch.stack([
        torch.tensor([T]),
        torch.tensor([H]),
        torch.tensor([W]),
    ], dim=0)  # Shape [3, 1, 12]

    # Retention = 0.25 -> keep ceil(12 * 0.25) = 3 tokens (1 token per frame)
    mask = build_visual_context_keep_mask(
        input_ids,
        position_ids=position_ids,
        visual_token_ids=[50],
        retention=0.25,
        selector="temporal_spatial",
    )
    kept_indices = torch.nonzero(mask[0], as_tuple=False).flatten().tolist()
    assert len(kept_indices) == 3

    # Verify that exactly 1 token is selected from each of the 3 frames
    kept_t = [T[idx] for idx in kept_indices]
    assert sorted(kept_t) == [0, 1, 2]


def test_keep_mask_pure_text_invariance():
    # No visual tokens
    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    mask = build_visual_context_keep_mask(
        input_ids,
        position_ids=None,
        visual_token_ids=[50],
        retention=0.1,
        selector="prefix",
    )
    assert mask.all()


def test_keep_mask_validation_errors():
    input_ids = torch.tensor([[10, 50, 10]])
    with pytest.raises(ValueError, match="visual retention must be in"):
        build_visual_context_keep_mask(input_ids, None, visual_token_ids=[50], retention=0.0, selector="prefix")
    with pytest.raises(ValueError, match="unknown visual selector"):
        build_visual_context_keep_mask(input_ids, None, visual_token_ids=[50], retention=0.1, selector="invalid")
    with pytest.raises(ValueError, match="temporal_spatial selection requires Qwen M-RoPE"):
        build_visual_context_keep_mask(input_ids, None, visual_token_ids=[50], retention=0.1, selector="temporal_spatial")


# --- 2. Model Initialization & Freezing Tests ---

def test_model_freezing():
    model = _build_test_model()
    # Check that teacher, LM head, and embed tokens are strictly frozen
    for p in model.teacher_draft_model.parameters():
        assert not p.requires_grad
    for p in model.lm_head.parameters():
        assert not p.requires_grad
    for p in model.embed_tokens.parameters():
        assert not p.requires_grad

    # Student draft model MUST have trainable parameters
    student_trainable = [p for p in model.draft_model.parameters() if p.requires_grad]
    assert len(student_trainable) > 0


# --- 3. The 3 Supervision Signals & Recipes ---

def _prepare_dummy_batch(seq_len: int = 16, bsz: int = 1, hidden_size: int = 64):
    input_ids = torch.randint(1, 40, (bsz, seq_len))
    # Add visual tokens in the middle
    input_ids[:, 4:10] = 50
    # Loss mask: supervise tokens from pos 8 onwards
    loss_mask = torch.zeros((bsz, seq_len), dtype=torch.float32)
    loss_mask[:, 8:] = 1.0
    hidden_states = torch.randn(bsz, seq_len, hidden_size)
    position_ids = torch.stack([
        torch.arange(seq_len).unsqueeze(0).expand(bsz, -1),
        torch.zeros(bsz, seq_len, dtype=torch.long),
        torch.zeros(bsz, seq_len, dtype=torch.long),
    ], dim=0)
    return input_ids, hidden_states, loss_mask, position_ids


@pytest.mark.parametrize("recipe", ["dual", "teacher_kl", "gated", "gated_mean_scaled"])
def test_cached_teacher_matches_online_loss_and_gradient(recipe):
    model = _build_test_model(recipe=recipe)
    batch = _prepare_dummy_batch()
    torch.manual_seed(42)
    cached = model.cache_teacher_outputs(*batch)
    torch.manual_seed(42)
    online_loss, _, _ = model(*batch)
    online_loss.backward()
    online_grad = model.draft_model.proj.weight.grad.clone()
    model.zero_grad()
    def fail_teacher(*args, **kwargs):
        raise AssertionError("teacher must not run during cached training")
    model.teacher_draft_model.forward = fail_teacher
    offline_loss, _, _ = model(*batch, **cached)
    offline_loss.backward()
    torch.testing.assert_close(offline_loss, online_loss)
    torch.testing.assert_close(model.draft_model.proj.weight.grad, online_grad)


def test_cached_teacher_rejects_anchor_outside_supervised_response():
    model = _build_test_model()
    batch = _prepare_dummy_batch()
    cached = model.cache_teacher_outputs(*batch)
    cached["cached_anchors"][0, 0] = 0
    with pytest.raises(ValueError, match="supervised"):
        model(*batch, **cached)


def test_offline_cache_round_trip_and_stale_source(tmp_path):
    from src.train_VLM.cache_visual10_teacher import cache_split
    from specforge.runtime.data_plane.offline_reader import OfflineManifestReader
    from specforge.runtime.data_plane.feature_store import LocalFeatureStore
    from specforge.algorithms.common.dflash_family_data import (
        build_qwen25vl_collator, normalize_qwen25vl_offline_sample,
    )
    from specforge.runtime.contracts import TrainBatch
    from specforge.training.strategies.base import DFlashTrainStrategy

    source = tmp_path / "source"
    source.mkdir()
    batch = _prepare_dummy_batch()
    raw = {"input_ids": batch[0][0], "hidden_states": batch[1][0],
           "loss_mask": batch[2][0], "position_ids": batch[3][:, 0]}
    feature = source / "sample.ckpt"
    torch.save(raw, feature)
    (source / "hidden_state_metadata.json").write_text("{}")
    model = _build_test_model(recipe="dual")
    output = tmp_path / "cached"
    cache_split(source, output, model, {"identity": "test"}, device="cpu")
    original_teacher = model.cache_teacher_outputs
    def reject_recompute(*args, **kwargs):
        raise AssertionError("completed cache should be reused")
    model.cache_teacher_outputs = reject_recompute
    cache_split(source, output, model, {"identity": "test"}, device="cpu")
    model.cache_teacher_outputs = original_teacher
    with pytest.raises(RuntimeError, match="contract differs"):
        cache_split(source, output, model, {"identity": "changed"}, device="cpu")
    assert (output / "teacher_cache_complete.json").is_file()
    refs = OfflineManifestReader(str(output), strategy="dflash", feature_keys=(
        "input_ids", "loss_mask", "hidden_states", "position_ids"
    )).read()
    assert len(refs) == 1
    store = LocalFeatureStore("test")
    tensors, handle = store.get(refs[0])
    store.release(handle)
    normalized = normalize_qwen25vl_offline_sample(tensors, max_len=16)
    collated = build_qwen25vl_collator()([normalized])
    assert "cached_teacher_output" in collated
    loss, _, _ = model(**collated)
    assert torch.isfinite(loss)
    teacher_model = model.teacher_draft_model
    model.offline_teacher = True
    model.teacher_draft_model = None
    step = DFlashTrainStrategy(model).forward_loss(
        TrainBatch(sample_ids=["sample"], strategy="dflash", tensors=collated)
    )
    torch.testing.assert_close(step.loss, loss)
    step.loss.backward()
    assert model.draft_model.proj.weight.grad is not None
    torch.save({**raw, "input_ids": raw["input_ids"] + 1}, feature)
    with pytest.raises(ValueError, match="source.*changed"):
        store.get(refs[0])
    model.offline_teacher = False
    model.teacher_draft_model = teacher_model
    cache_split(source, output, model, {"identity": "test"}, device="cpu")
    refreshed, handle = store.get(refs[0])
    store.release(handle)
    assert torch.equal(refreshed["input_ids"], raw["input_ids"] + 1)


def test_offline_teacher_mode_requires_cached_tensors():
    model = _build_test_model()
    model.offline_teacher = True
    model.teacher_draft_model = None
    with pytest.raises(ValueError, match="requires cached"):
        model(*_prepare_dummy_batch())


def test_cached_student_mask_is_used_without_reselecting(monkeypatch):
    import specforge.algorithms.common.dflash_self_distill as module
    model = _build_test_model()
    batch = _prepare_dummy_batch()
    cached = model.cache_teacher_outputs(*batch)
    expected, _, _ = model(*batch, **cached)
    def fail_selector(*args, **kwargs):
        raise AssertionError("cached student mask should avoid selecting again")
    monkeypatch.setattr(module, "build_visual_context_keep_mask", fail_selector)
    actual, _, _ = model(*batch, **cached)
    torch.testing.assert_close(actual, expected)


def test_cached_student_mask_rejects_missing_text():
    model = _build_test_model()
    batch = _prepare_dummy_batch()
    cached = model.cache_teacher_outputs(*batch)
    cached["cached_visual_keep_mask"][0, 0] = False
    with pytest.raises(ValueError, match="text"):
        model(*batch, **cached)


def test_teacher_cache_contract_rejects_mismatch(tmp_path):
    from specforge.algorithms.common.dflash_teacher_cache import validate_cache_contract
    import json
    (tmp_path / "teacher_cache_complete.json").write_text('{"count": 1}')
    (tmp_path / "teacher_cache_contract.json").write_text(json.dumps({"teacher_sha256": "old"}))
    with pytest.raises(ValueError, match="teacher_sha256"):
        validate_cache_contract(tmp_path, {"teacher_sha256": "new"})


def test_cached_teacher_collates_samples_with_different_anchor_counts():
    from specforge.algorithms.common.dflash_family_data import (
        build_qwen25vl_collator, normalize_qwen25vl_offline_sample,
    )
    model = _build_test_model()
    items = []
    for length in (12, 16):
        ids, hidden, mask, positions = _prepare_dummy_batch(seq_len=length)
        cached = model.cache_teacher_outputs(ids, hidden, mask, positions)
        raw = {"input_ids": ids[0], "hidden_states": hidden[0],
               "loss_mask": mask[0], "position_ids": positions[:, 0], **cached}
        items.append(normalize_qwen25vl_offline_sample(raw, max_len=16))
    batch = build_qwen25vl_collator()(items)
    assert batch["cached_anchors"].shape == (2, 7)
    assert not batch["cached_block_keep_mask"][0, 3:].any()
    loss, _, _ = model(**batch)
    assert torch.isfinite(loss)


def test_real_dflash_teacher_cache_matches_online_step():
    from transformers import Qwen3Config
    from specforge.modeling.draft.dflash import DFlashDraftModel

    config = Qwen3Config(hidden_size=16, intermediate_size=32, num_attention_heads=2,
                         num_key_value_heads=1, num_hidden_layers=1, head_dim=8,
                         vocab_size=100, max_position_embeddings=128,
                         attention_dropout=0.0, layer_types=["full_attention"])
    config.num_target_layers = 1
    config.block_size = 4
    config.dflash_config = {"target_layer_ids": [0], "mask_token_id": 99,
                            "position_encoding": "qwen2_5_vl_mrope",
                            "mrope_section": [1, 1, 2]}
    config._attn_implementation = "eager"
    draft = DFlashDraftModel(config)
    model = OnlineDFlashSelfDistillModel(
        draft_model=draft, target_lm_head=nn.Linear(16, 100, bias=False),
        target_embed_tokens=nn.Embedding(100, 16), mask_token_id=99,
        block_size=4, attention_backend="eager", num_anchors=4,
        objective_chunk_blocks=2, visual_token_ids=[50], visual_selector="temporal_spatial",
    )
    batch = _prepare_dummy_batch(hidden_size=16)
    torch.manual_seed(51)
    cached = model.cache_teacher_outputs(*batch)
    torch.manual_seed(51)
    online, _, _ = model(*batch)
    online.backward()
    online_gradient = model.draft_model.fc.weight.grad.clone()
    model.zero_grad()
    offline, _, _ = model(*batch, **cached)
    torch.testing.assert_close(offline, online)
    offline.backward()
    torch.testing.assert_close(model.draft_model.fc.weight.grad, online_gradient)


def _distributed_cache_worker(rank, init_path, source, output):
    import torch.distributed as dist
    from src.train_VLM.cache_visual10_teacher import cache_split
    dist.init_process_group("gloo", init_method=f"file://{init_path}", rank=rank, world_size=2)
    try:
        torch.manual_seed(7)
        cache_split(source, output, _build_test_model(), {"identity": "distributed"},
                    device="cpu", rank=rank, world_size=2)
    finally:
        dist.destroy_process_group()


def test_distributed_teacher_cache_shards_and_publishes_after_completion(tmp_path):
    import json
    import socket
    import torch.multiprocessing as mp
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
    except OSError:
        pytest.skip("distributed Gloo test requires local sockets")
    source = tmp_path / "source"
    source.mkdir()
    for index in range(4):
        ids, hidden, mask, positions = _prepare_dummy_batch()
        torch.save({"input_ids": ids[0], "hidden_states": hidden[0],
                    "loss_mask": mask[0], "position_ids": positions[:, 0]},
                   source / f"sample_{index}.ckpt")
    output = tmp_path / "cached"
    mp.spawn(_distributed_cache_worker,
             args=(str(tmp_path / "rendezvous"), str(source), str(output)),
             nprocs=2, join=True)
    assert json.loads((output / "teacher_cache_complete.json").read_text())["count"] == 4
    assert len(list(output.glob("*.ckpt.teacher"))) == 4


def test_recipe_target_ce():
    model = _build_test_model(recipe="target_ce")
    input_ids, hidden_states, loss_mask, position_ids = _prepare_dummy_batch()
    loss, acc, metrics = model(input_ids, hidden_states, loss_mask, position_ids)

    assert loss.item() > 0
    assert "ce_loss" in metrics["ratio_metrics"]
    # In target_ce, teacher is not even run for efficiency, so no kd_loss in ratio_metrics
    assert "kd_loss" not in metrics["ratio_metrics"]


def test_recipe_teacher_kl():
    kd_weight = 0.8
    model = _build_test_model(recipe="teacher_kl", kd_weight=kd_weight)
    input_ids, hidden_states, loss_mask, position_ids = _prepare_dummy_batch()
    loss, acc, metrics = model(input_ids, hidden_states, loss_mask, position_ids)

    kd_num, denom = metrics["ratio_metrics"]["kd_loss"]
    expected_loss = kd_weight * (kd_num / denom)
    assert torch.isclose(loss, expected_loss, atol=1e-5)


def test_recipe_dual():
    kd_weight = 0.5
    model = _build_test_model(recipe="dual", kd_weight=kd_weight)
    input_ids, hidden_states, loss_mask, position_ids = _prepare_dummy_batch()
    loss, acc, metrics = model(input_ids, hidden_states, loss_mask, position_ids)

    ce_num, denom = metrics["ratio_metrics"]["ce_loss"]
    kd_num, _ = metrics["ratio_metrics"]["kd_loss"]
    expected_loss = (ce_num + kd_weight * kd_num) / denom
    assert torch.isclose(loss, expected_loss, atol=1e-5)


def test_recipe_gated():
    kd_weight = 0.6
    model = _build_test_model(recipe="gated", kd_weight=kd_weight)
    input_ids, hidden_states, loss_mask, position_ids = _prepare_dummy_batch()
    loss, acc, metrics = model(input_ids, hidden_states, loss_mask, position_ids)

    ce_num, denom = metrics["ratio_metrics"]["ce_loss"]
    gated_kd_num, _ = metrics["ratio_metrics"]["gated_kd_loss"]
    expected_loss = (ce_num + kd_weight * gated_kd_num) / denom
    assert torch.isclose(loss, expected_loss, atol=1e-5)

    # Verify that gated_kd is less than or equal to un-gated kd
    kd_num, _ = metrics["ratio_metrics"]["kd_loss"]
    assert gated_kd_num.item() <= kd_num.item() + 1e-5


def test_recipe_gated_mean_scaled():
    kd_weight = 0.5
    model = _build_test_model(recipe="gated_mean_scaled", kd_weight=kd_weight)
    input_ids, hidden_states, loss_mask, position_ids = _prepare_dummy_batch()
    loss, acc, metrics = model(input_ids, hidden_states, loss_mask, position_ids)

    ce_num, denom = metrics["ratio_metrics"]["ce_loss"]
    kd_num, _ = metrics["ratio_metrics"]["kd_loss"]
    gate_num, _ = metrics["ratio_metrics"]["gate_coverage"]
    gate_cov = gate_num / denom
    expected_loss = (ce_num + kd_weight * gate_cov * kd_num) / denom
    assert torch.isclose(loss, expected_loss, atol=1e-5)


# --- 4. Gradient Isolation Tests ---

def test_gradient_isolation():
    model = _build_test_model(recipe="dual")
    input_ids, hidden_states, loss_mask, position_ids = _prepare_dummy_batch()
    loss, _, _ = model(input_ids, hidden_states, loss_mask, position_ids)
    loss.backward()

    # Student draft model MUST receive gradients
    for p in model.draft_model.parameters():
        assert p.grad is not None
        assert not torch.isnan(p.grad).any()

    # Teacher draft model, LM head, and embed tokens MUST NOT have gradients
    for p in model.teacher_draft_model.parameters():
        assert p.grad is None
    for p in model.lm_head.parameters():
        assert p.grad is None
    for p in model.embed_tokens.parameters():
        assert p.grad is None


# --- 5. Telemetry, Conservation & Ratio Metrics ---

def test_telemetry_metrics_and_conservation():
    model = _build_test_model(recipe="dual")
    input_ids, hidden_states, loss_mask, position_ids = _prepare_dummy_batch()
    _, _, metrics = model(input_ids, hidden_states, loss_mask, position_ids)

    ratio_metrics = metrics["ratio_metrics"]
    expected_keys = {
        "acc", "student_acc", "teacher_acc",
        "both_correct", "teacher_only_correct", "student_only_correct", "both_wrong",
        "gate_coverage", "ce_loss", "kd_loss", "gated_kd_loss",
    }
    for key in expected_keys:
        assert key in ratio_metrics, f"Missing telemetry key: {key}"

    # Check partition of 4 mutually exclusive proposal states:
    both_correct, denom = ratio_metrics["both_correct"]
    teacher_only, _ = ratio_metrics["teacher_only_correct"]
    student_only, _ = ratio_metrics["student_only_correct"]
    both_wrong, _ = ratio_metrics["both_wrong"]

    # Sum of the 4 mutually exclusive states must equal the total supervised denominator
    state_sum = both_correct + teacher_only + student_only + both_wrong
    assert torch.isclose(state_sum, denom, atol=1e-5)

    # Teacher accuracy conservation
    teacher_correct, _ = ratio_metrics["teacher_acc"]
    assert torch.isclose(both_correct + teacher_only, teacher_correct, atol=1e-5)

    # Student accuracy conservation
    student_correct, _ = ratio_metrics["student_acc"]
    assert torch.isclose(both_correct + student_only, student_correct, atol=1e-5)

    # Gate coverage equals teacher accuracy numerator
    gate_num, _ = ratio_metrics["gate_coverage"]
    assert torch.isclose(gate_num, teacher_correct, atol=1e-5)


# --- 6. Chunking Invariance ---

def test_objective_chunk_reduce_invariance():
    # Comparing objective_chunk_blocks = 1 vs 4
    torch.manual_seed(42)
    model_chunk1 = _build_test_model(recipe="dual", objective_chunk_blocks=1)
    torch.manual_seed(42)
    model_chunk4 = _build_test_model(recipe="dual", objective_chunk_blocks=4)

    # Copy weights
    model_chunk4.load_state_dict(model_chunk1.state_dict())

    torch.manual_seed(123)
    input_ids, hidden_states, loss_mask, position_ids = _prepare_dummy_batch()

    loss1, _, metrics1 = model_chunk1(input_ids, hidden_states, loss_mask, position_ids)
    loss4, _, metrics4 = model_chunk4(input_ids, hidden_states, loss_mask, position_ids)

    assert torch.isclose(loss1, loss4, atol=1e-5)
    for k in metrics1["ratio_metrics"]:
        val1 = metrics1["ratio_metrics"][k][0]
        val4 = metrics4["ratio_metrics"][k][0]
        assert torch.isclose(val1, val4, atol=1e-5)
