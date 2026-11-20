"""Small DFlash router for selecting visual-context retention per block."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn


RETENTION_LEVELS = (0.0, 0.1, 0.25, 0.5, 1.0)
ROUTER_FORMAT_VERSION = 1
SIDE_FEATURE_SIZE = 5


class AdaptiveVisualRetentionClassifier(nn.Module):
    """Classify the visual retention level from current target state."""

    def __init__(
        self,
        *,
        target_feature_size: int,
        hidden_size: int = 64,
        num_classes: int = len(RETENTION_LEVELS),
    ) -> None:
        super().__init__()
        if target_feature_size <= 0:
            raise ValueError("target_feature_size must be positive")
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if num_classes != len(RETENTION_LEVELS):
            raise ValueError(
                f"num_classes must match the {len(RETENTION_LEVELS)} retention levels"
            )

        self.target_feature_size = int(target_feature_size)
        self.hidden_size = int(hidden_size)
        self.feature_projection = nn.Sequential(
            nn.LayerNorm(self.target_feature_size),
            nn.Linear(self.target_feature_size, self.hidden_size),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size + SIDE_FEATURE_SIZE, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, num_classes),
        )

    def forward(
        self,
        target_features: torch.Tensor,
        side_features: torch.Tensor,
    ) -> torch.Tensor:
        if target_features.ndim != 2:
            raise ValueError("target_features must have shape [batch, features]")
        if target_features.shape[1] != self.target_feature_size:
            raise ValueError(
                "target feature size mismatch: "
                f"expected {self.target_feature_size}, got {target_features.shape[1]}"
            )
        if side_features.ndim != 2 or side_features.shape[1] != SIDE_FEATURE_SIZE:
            raise ValueError(
                f"side_features must have shape [batch, {SIDE_FEATURE_SIZE}]"
            )
        if side_features.shape[0] != target_features.shape[0]:
            raise ValueError("target_features and side_features batch sizes must match")
        if target_features.device != side_features.device:
            raise ValueError("target_features and side_features must share a device")

        projected = self.feature_projection(target_features)
        return self.classifier(torch.cat((projected, side_features), dim=-1))


def build_router_side_features(
    *,
    visual_token_count: int,
    answer_position: int,
    recent_prefix_lengths: Sequence[int],
    block_size: int = 16,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Encode video size, answer progress, and the three previous prefixes."""
    if visual_token_count < 0 or answer_position < 0:
        raise ValueError("visual_token_count and answer_position must be non-negative")
    if block_size < 2:
        raise ValueError("block_size must be at least two")
    if len(recent_prefix_lengths) != 3:
        raise ValueError("recent_prefix_lengths must contain exactly three values")
    max_prefix = block_size - 1
    history = []
    for value in recent_prefix_lengths:
        if int(value) < -1 or int(value) > max_prefix:
            raise ValueError(f"prefix history values must be in [-1, {max_prefix}]")
        history.append(float(value) / max_prefix)
    values = [
        math.log1p(visual_token_count),
        math.log1p(answer_position),
        *history,
    ]
    return torch.tensor(values, device=device, dtype=dtype).unsqueeze(0)


def resolve_router_state(
    target_hidden: torch.Tensor,
    *,
    is_prompt_prefill: bool,
    visual_positions: torch.Tensor | Sequence[int] = (),
) -> torch.Tensor:
    """Choose the latest target feature, using the last text row at prefill."""
    if target_hidden.ndim != 3 or target_hidden.shape[0] != 1:
        raise ValueError("target_hidden must have shape [1, sequence, features]")
    if target_hidden.shape[1] == 0:
        raise ValueError("target_hidden must contain at least one state")
    if not is_prompt_prefill:
        return target_hidden[:, -1, :]
    visual = torch.as_tensor(visual_positions, dtype=torch.long, device=target_hidden.device)
    if visual.ndim != 1 or torch.unique(visual).numel() != visual.numel():
        raise ValueError("visual_positions must be a unique one-dimensional index list")
    if visual.numel() and (int(visual.min()) < 0 or int(visual.max()) >= target_hidden.shape[1]):
        raise ValueError("visual_positions are outside the prefill context")
    is_text = torch.ones(target_hidden.shape[1], dtype=torch.bool, device=target_hidden.device)
    is_text[visual] = False
    text_positions = torch.nonzero(is_text, as_tuple=False).flatten()
    if not text_positions.numel():
        raise ValueError("prefill must contain at least one nonvisual token state")
    return target_hidden.index_select(1, text_positions[-1:]).squeeze(1)


@torch.inference_mode()
def predict_retention_class(
    model: AdaptiveVisualRetentionClassifier,
    target_features: torch.Tensor,
    side_features: torch.Tensor,
) -> tuple[int, float, torch.Tensor]:
    """Return argmax class, its probability, and all class probabilities."""
    model.eval()
    logits = model(target_features.float(), side_features.float())
    if logits.shape[0] != 1:
        raise ValueError("retention routing currently supports one state at a time")
    probabilities = logits.softmax(dim=-1)[0]
    class_index = int(probabilities.argmax().item())
    return class_index, float(probabilities[class_index].item()), probabilities


def _position_coordinates(
    position_ids: torch.Tensor | None,
    context_length: int,
    visual_positions: torch.Tensor,
) -> torch.Tensor | None:
    if position_ids is None:
        return None
    positions = torch.as_tensor(position_ids).detach().cpu()
    if positions.ndim == 3:
        if positions.shape[0] == 3:
            positions = positions[:, 0, :]
        elif positions.shape[1] == 3:
            positions = positions[0].transpose(0, 1)
        else:
            raise ValueError("position_ids must contain three Qwen M-RoPE axes")
    elif positions.ndim == 2:
        if positions.shape[0] == 1:
            positions = torch.cat(
                (positions, torch.zeros((2, positions.shape[1]), dtype=positions.dtype)),
                dim=0,
            )
        elif positions.shape[0] == 3:
            pass
        elif positions.shape[1] == 3:
            positions = positions.transpose(0, 1)
        else:
            raise ValueError("position_ids must have three Qwen M-RoPE axes")
    else:
        raise ValueError("position_ids must have shape [3, sequence] or [3, 1, sequence]")
    if positions.shape[-1] < context_length:
        raise ValueError("position_ids do not cover the current context")
    return positions[:, :context_length].index_select(1, visual_positions)


def _select_temporal_spatial(
    visual_positions: torch.Tensor,
    coordinates: torch.Tensor | None,
    keep_count: int,
) -> torch.Tensor:
    visual_count = int(visual_positions.numel())
    if keep_count >= visual_count:
        return visual_positions
    if keep_count <= 0:
        return visual_positions[:0]
    if coordinates is None:
        ordered_offsets = _center_out_order(visual_count)
        return visual_positions.index_select(
            0, torch.tensor(ordered_offsets[:keep_count], dtype=torch.long)
        ).sort().values

    temporal_ids, group_ids = torch.unique(
        coordinates[0], sorted=True, return_inverse=True
    )
    group_order = _center_out_order(int(temporal_ids.numel()))
    group_offsets: list[list[int]] = [[] for _ in range(int(temporal_ids.numel()))]
    for group_index in range(len(group_offsets)):
        members = torch.nonzero(group_ids == group_index, as_tuple=False).flatten()
        heights = coordinates[1].index_select(0, members).tolist()
        widths = coordinates[2].index_select(0, members).tolist()
        height_values = sorted(set(int(value) for value in heights))
        width_values = sorted(set(int(value) for value in widths))
        height_order = _center_out_order(len(height_values))
        width_order = _center_out_order(len(width_values))
        height_rank = {
            height_values[index]: rank for rank, index in enumerate(height_order)
        }
        width_rank = {
            width_values[index]: rank for rank, index in enumerate(width_order)
        }
        local_keys = []
        for local_index, (height, width) in enumerate(zip(heights, widths, strict=True)):
            row_rank = height_rank[int(height)]
            column_rank = width_rank[int(width)]
            local_keys.append(
                (
                    max(row_rank, column_rank),
                    row_rank + column_rank,
                    row_rank,
                    column_rank,
                    local_index,
                    int(members[local_index]),
                )
            )
        local_keys.sort()
        group_offsets[group_index] = [item[-1] for item in local_keys]

    ordered_offsets: list[int] = []
    max_group_length = max((len(items) for items in group_offsets), default=0)
    for spatial_rank in range(max_group_length):
        for group_index in group_order:
            if spatial_rank < len(group_offsets[group_index]):
                ordered_offsets.append(group_offsets[group_index][spatial_rank])
    selected = visual_positions.index_select(
        0, torch.tensor(ordered_offsets[:keep_count], dtype=torch.long)
    )
    if selected.numel() != keep_count or torch.unique(selected).numel() != keep_count:
        raise RuntimeError("temporal/spatial selector did not return the exact visual quota")
    return selected.sort().values


def _center_out_order(count: int) -> list[int]:
    """Make a nested, center-first low-discrepancy order in O(n log n)."""
    if count <= 0:
        return []
    bits = max(1, (count - 1).bit_length())

    def reverse_bits(value: int) -> int:
        reversed_value = 0
        for _ in range(bits):
            reversed_value = (reversed_value << 1) | (value & 1)
            value >>= 1
        return reversed_value

    center = (count - 1) // 2
    return sorted(
        range(count),
        key=lambda index: (reverse_bits(index ^ center), index),
    )


def select_visual_context_indices(
    *,
    context_length: int,
    visual_positions: torch.Tensor | Sequence[int],
    position_ids: torch.Tensor | None,
    retention: float,
) -> torch.Tensor:
    """Keep all text context and a temporal/spatial sample of visual rows."""
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    if not 0.0 <= retention <= 1.0:
        raise ValueError("retention must be within [0, 1]")
    visual = torch.as_tensor(visual_positions, dtype=torch.long).detach().cpu()
    if visual.ndim != 1 or torch.unique(visual).numel() != visual.numel():
        raise ValueError("visual_positions must be a unique one-dimensional index list")
    if visual.numel() and (int(visual.min()) < 0 or int(visual.max()) >= context_length):
        raise ValueError("visual_positions are outside the context")
    visual = visual.sort().values
    keep_count = min(int(visual.numel()), math.ceil(retention * int(visual.numel())))
    coordinates = _position_coordinates(position_ids, context_length, visual)
    kept_visual = _select_temporal_spatial(visual, coordinates, keep_count)

    keep_mask = torch.ones(context_length, dtype=torch.bool)
    keep_mask[visual] = False
    keep_mask[kept_visual] = True
    indices = torch.nonzero(keep_mask, as_tuple=False).flatten()
    if not indices.numel():
        raise ValueError("visual retention cannot remove every DFlash context row")
    return indices


def save_router_checkpoint(
    path: str | Path,
    model: AdaptiveVisualRetentionClassifier,
    *,
    metadata: dict[str, Any],
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": ROUTER_FORMAT_VERSION,
            "retention_levels": list(RETENTION_LEVELS),
            "target_feature_size": model.target_feature_size,
            "hidden_size": model.hidden_size,
            "model_state_dict": model.state_dict(),
            "metadata": dict(metadata),
        },
        destination,
    )


def load_router_checkpoint(
    path: str | Path,
    *,
    expected_feature_size: int | None = None,
    map_location: torch.device | str = "cpu",
) -> tuple[AdaptiveVisualRetentionClassifier, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if checkpoint.get("format_version") != ROUTER_FORMAT_VERSION:
        raise ValueError("unsupported adaptive visual retention checkpoint format")
    if tuple(checkpoint.get("retention_levels", ())) != RETENTION_LEVELS:
        raise ValueError("checkpoint retention levels do not match this runtime")
    feature_size = int(checkpoint["target_feature_size"])
    if expected_feature_size is not None and feature_size != int(expected_feature_size):
        raise ValueError(
            "checkpoint target feature size mismatch: "
            f"expected {expected_feature_size}, got {feature_size}"
        )
    model = AdaptiveVisualRetentionClassifier(
        target_feature_size=feature_size,
        hidden_size=int(checkpoint["hidden_size"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model, dict(checkpoint.get("metadata") or {})
