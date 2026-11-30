"""Validation and packing helpers for Sparrow mixed hidden-state caches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch


SPARROW_VARIANTS = {
    "shared_linear": "v1",
    "separate_linear": "v2",
    "direct_middle": "e1",
    "fixed_mean": "e2",
}


@dataclass(frozen=True)
class SparrowFeatureLayout:
    """Resolved target-layer and feature-width contract."""

    visual_target_layer_ids: tuple[int, ...]
    text_target_layer_ids: tuple[int, ...]
    capture_layer_ids: tuple[int, ...]
    hidden_size: int

    @property
    def feature_dim(self) -> int:
        return len(self.text_target_layer_ids) * self.hidden_size

    @property
    def capture_dim(self) -> int:
        return len(self.capture_layer_ids) * self.hidden_size


def _parse_layer_ids(
    values: Any,
    *,
    field_name: str,
    num_target_layers: int | None,
) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{field_name} must be a sequence of five layer IDs")
    if len(values) != 5:
        raise ValueError(f"{field_name} must contain exactly five IDs")
    layer_ids: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{field_name} must contain integer layer IDs")
        layer_ids.append(value)
    if len(set(layer_ids)) != 5:
        raise ValueError(f"{field_name} must contain unique layer IDs")
    if tuple(layer_ids) != tuple(sorted(layer_ids)):
        raise ValueError(f"{field_name} must be ordered by ascending layer ID")
    if layer_ids[0] < 0:
        raise ValueError(f"{field_name} must contain non-negative layer IDs")
    if num_target_layers is not None and any(
        layer_id + 1 >= num_target_layers for layer_id in layer_ids
    ):
        raise ValueError(
            f"{field_name} must leave a following target decoder boundary "
            f"within depth {num_target_layers}"
        )
    return tuple(layer_ids)


def validate_sparrow_v2_config(
    config: Mapping[str, Any], *, hidden_size: int | None = None
) -> SparrowFeatureLayout:
    """Validate the mixed conditioning fields in a draft JSON payload."""

    if not isinstance(config, Mapping):
        raise ValueError("draft config must be an object")
    method = config.get("dflash_config")
    if not isinstance(method, Mapping):
        raise ValueError("draft config dflash_config must be an object")
    if method.get("conditioning_type") != "modality_specific":
        raise ValueError("conditioning_type must be 'modality_specific'")
    projector_type = method.get("projector_type")
    if not isinstance(projector_type, str) or projector_type not in SPARROW_VARIANTS:
        raise ValueError(
            f"Sparrow projector_type must be one of {', '.join(SPARROW_VARIANTS)}"
        )

    num_target_layers = config.get("num_target_layers")
    if num_target_layers is not None and (
        isinstance(num_target_layers, bool)
        or not isinstance(num_target_layers, int)
        or num_target_layers <= 1
    ):
        raise ValueError("num_target_layers must be an integer greater than one")

    visual_ids = _parse_layer_ids(
        method.get("visual_target_layer_ids"),
        field_name="visual_target_layer_ids",
        num_target_layers=num_target_layers,
    )
    text_ids = _parse_layer_ids(
        method.get("text_target_layer_ids"),
        field_name="text_target_layer_ids",
        num_target_layers=num_target_layers,
    )
    legacy_ids = _parse_layer_ids(
        method.get("target_layer_ids"),
        field_name="target_layer_ids",
        num_target_layers=num_target_layers,
    )
    if legacy_ids != text_ids:
        raise ValueError("target_layer_ids must match text_target_layer_ids")
    if set(visual_ids).intersection(text_ids):
        raise ValueError("visual and text target layer IDs must be disjoint")

    resolved_hidden_size = hidden_size if hidden_size is not None else config.get("hidden_size")
    if (
        isinstance(resolved_hidden_size, bool)
        or not isinstance(resolved_hidden_size, int)
        or resolved_hidden_size <= 0
    ):
        raise ValueError("hidden_size must be a positive integer")

    return SparrowFeatureLayout(
        visual_target_layer_ids=visual_ids,
        text_target_layer_ids=text_ids,
        capture_layer_ids=tuple(sorted((*visual_ids, *text_ids))),
        hidden_size=resolved_hidden_size,
    )


def pack_modality_hidden_states(
    hidden_by_layer: Mapping[int, torch.Tensor],
    visual_token_mask: torch.Tensor,
    *,
    visual_target_layer_ids: Sequence[int],
    text_target_layer_ids: Sequence[int],
) -> torch.Tensor:
    """Pack one selected five-layer feature row per token by modality.

    ``hidden_by_layer`` maps zero-based target layer IDs to tensors with shape
    ``[..., sequence, hidden]``. ``visual_token_mask`` must match every
    dimension except the final hidden dimension. Vision boundary tokens remain
    text tokens when the caller's mask marks only image/video patch tokens.
    """

    visual_ids = tuple(visual_target_layer_ids)
    text_ids = tuple(text_target_layer_ids)
    if not visual_ids or not text_ids:
        raise ValueError("visual and text target layer lists must be non-empty")
    if set(visual_ids).intersection(text_ids):
        raise ValueError("visual and text target layer IDs must be disjoint")

    required = tuple(dict.fromkeys((*visual_ids, *text_ids)))
    missing = [layer_id for layer_id in required if layer_id not in hidden_by_layer]
    if missing:
        raise ValueError(f"hidden_by_layer is missing target layers {missing}")

    first = hidden_by_layer[required[0]]
    if first.ndim < 2:
        raise ValueError("captured hidden states must include sequence and hidden axes")
    prefix_shape = tuple(first.shape[:-1])
    if not torch.is_tensor(visual_token_mask) or visual_token_mask.dtype != torch.bool:
        raise ValueError("visual_token_mask must have boolean dtype")
    if tuple(visual_token_mask.shape) != prefix_shape:
        raise ValueError(
            "visual_token_mask shape must match captured token dimensions: "
            f"{tuple(visual_token_mask.shape)} != {prefix_shape}"
        )
    for layer_id in required:
        value = hidden_by_layer[layer_id]
        if not torch.is_tensor(value) or tuple(value.shape) != tuple(first.shape):
            raise ValueError("all captured target layers must have identical shapes")

    visual_features = torch.cat([hidden_by_layer[layer_id] for layer_id in visual_ids], dim=-1)
    text_features = torch.cat([hidden_by_layer[layer_id] for layer_id in text_ids], dim=-1)
    return torch.where(visual_token_mask.unsqueeze(-1), visual_features, text_features)


def split_and_pack_captured_hidden_states(
    captured_hidden_states: torch.Tensor,
    *,
    capture_layer_ids: Sequence[int],
    visual_token_mask: torch.Tensor,
    visual_target_layer_ids: Sequence[int],
    text_target_layer_ids: Sequence[int],
    hidden_size: int,
) -> torch.Tensor:
    """Split SGLang's ordered concatenated capture and pack V2 rows."""

    capture_ids = tuple(capture_layer_ids)
    needed = set(visual_target_layer_ids).union(text_target_layer_ids)
    if len(set(capture_ids)) != len(capture_ids) or not needed.issubset(capture_ids):
        raise ValueError("capture_layer_ids must uniquely contain every V2 target layer")
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ValueError("hidden_size must be a positive integer")
    if captured_hidden_states.ndim < 2:
        raise ValueError("captured_hidden_states must include sequence and channel axes")
    expected_width = len(capture_ids) * hidden_size
    if captured_hidden_states.shape[-1] != expected_width:
        raise ValueError(
            "captured hidden width does not match capture_layer_ids: "
            f"{captured_hidden_states.shape[-1]} != {expected_width}"
        )
    hidden_by_layer = {
        layer_id: captured_hidden_states[
            ..., index * hidden_size : (index + 1) * hidden_size
        ]
        for index, layer_id in enumerate(capture_ids)
    }
    return pack_modality_hidden_states(
        hidden_by_layer,
        visual_token_mask.to(device=captured_hidden_states.device),
        visual_target_layer_ids=visual_target_layer_ids,
        text_target_layer_ids=text_target_layer_ids,
    )


def visual_token_mask_from_input_ids(
    input_ids: torch.Tensor, *, visual_token_ids: Sequence[int]
) -> torch.Tensor:
    """Mark only image/video patch tokens; vision delimiters remain text."""

    if not torch.is_tensor(input_ids) or input_ids.ndim < 1:
        raise ValueError("input_ids must be a tensor with at least one dimension")
    token_ids = tuple(visual_token_ids)
    if not token_ids:
        raise ValueError("visual_token_ids must contain at least one token ID")
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for token_id in token_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError("visual_token_ids must contain integer token IDs")
        mask |= input_ids.eq(token_id)
    return mask


def visual_token_ids_from_config(target_config: Any) -> tuple[int, ...]:
    """Read Qwen2.5-VL image/video patch token IDs from its target config."""

    candidates = (target_config, getattr(target_config, "text_config", None))
    token_ids = []
    for key in ("image_token_id", "video_token_id"):
        value = next(
            (
                getattr(candidate, key)
                for candidate in candidates
                if candidate is not None and getattr(candidate, key, None) is not None
            ),
            None,
        )
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"target config {key} must be an integer")
            token_ids.append(value)
    if not token_ids:
        raise ValueError("target config does not define image_token_id or video_token_id")
    return tuple(dict.fromkeys(token_ids))


__all__ = [
    "SparrowFeatureLayout",
    "pack_modality_hidden_states",
    "split_and_pack_captured_hidden_states",
    "validate_sparrow_v2_config",
    "visual_token_ids_from_config",
    "visual_token_mask_from_input_ids",
]
