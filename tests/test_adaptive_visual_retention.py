import torch
import pytest

from src.infer.adaptive_visual_retention import (
    AdaptiveVisualRetentionClassifier,
    load_router_checkpoint,
    resolve_router_state,
    save_router_checkpoint,
    select_visual_context_indices,
)


def test_classifier_returns_one_logit_per_retention_level():
    model = AdaptiveVisualRetentionClassifier(target_feature_size=12, hidden_size=8)

    logits = model(torch.randn(2, 12), torch.randn(2, 5))

    assert logits.shape == (2, 5)


def test_visual_selection_keeps_all_text_rows_and_exact_visual_quota():
    visual_positions = torch.tensor([1, 2, 3, 4])
    position_ids = torch.tensor(
        [
            [0, 1, 1, 1, 1, 2, 2],
            [0, 0, 0, 1, 1, 0, 0],
            [0, 0, 1, 0, 1, 0, 0],
        ]
    )

    selected = select_visual_context_indices(
        context_length=7,
        visual_positions=visual_positions,
        position_ids=position_ids,
        retention=0.5,
    )

    assert selected.tolist() == sorted(selected.tolist())
    assert {0, 5, 6}.issubset(set(selected.tolist()))
    assert len(set(selected.tolist()) & set(visual_positions.tolist())) == 2


def test_zero_retention_removes_visual_rows_but_keeps_text_context():
    selected = select_visual_context_indices(
        context_length=5,
        visual_positions=torch.tensor([1, 3]),
        position_ids=None,
        retention=0.0,
    )

    assert selected.tolist() == [0, 2, 4]


def test_retention_subsets_are_nested_across_the_five_levels():
    visual = torch.arange(2, 22)
    positions = torch.zeros(3, 1, 24, dtype=torch.long)
    for frame in range(4):
        frame_positions = visual[frame * 5 : (frame + 1) * 5]
        positions[0, 0, frame_positions] = frame
        positions[1, 0, frame_positions] = torch.arange(5)
        positions[2, 0, frame_positions] = torch.tensor([0, 1, 0, 1, 2])

    selected_visual = []
    for retention in (0.0, 0.1, 0.25, 0.5, 1.0):
        indices = select_visual_context_indices(
            context_length=24,
            visual_positions=visual,
            position_ids=positions,
            retention=retention,
        )
        selected_visual.append(set(indices.tolist()) & set(visual.tolist()))
        assert {0, 1, 22, 23}.issubset(set(indices.tolist()))
    assert selected_visual[0] < selected_visual[1]
    assert selected_visual[1].issubset(selected_visual[2])
    assert selected_visual[2].issubset(selected_visual[3])
    assert selected_visual[3].issubset(selected_visual[4])


def test_prefill_router_state_uses_last_nonvisual_row_then_latest_verified_row():
    hidden = torch.arange(20, dtype=torch.float32).view(1, 5, 4)

    prefill_state = resolve_router_state(
        hidden,
        is_prompt_prefill=True,
        visual_positions=[1, 2, 4],
    )
    verified_state = resolve_router_state(
        hidden[:, 2:4],
        is_prompt_prefill=False,
        visual_positions=[1, 2, 4],
    )

    assert torch.equal(prefill_state, hidden[:, 3])
    assert torch.equal(verified_state, hidden[:, 3])


def test_zero_retention_rejects_context_without_any_text_rows():
    with pytest.raises(ValueError, match="cannot remove every"):
        select_visual_context_indices(
            context_length=2,
            visual_positions=[0, 1],
            position_ids=None,
            retention=0.0,
        )


def test_router_checkpoint_round_trip_validates_feature_size(tmp_path):
    path = tmp_path / "router.pt"
    model = AdaptiveVisualRetentionClassifier(target_feature_size=12, hidden_size=8)
    save_router_checkpoint(path, model, metadata={"seed": 17})

    loaded, metadata = load_router_checkpoint(path, expected_feature_size=12)

    assert metadata["seed"] == 17
    assert loaded.target_feature_size == 12
    assert torch.equal(model.classifier[-1].weight, loaded.classifier[-1].weight)
