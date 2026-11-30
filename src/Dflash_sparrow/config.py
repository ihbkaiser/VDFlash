"""Load and validate a Sparrow mixed-modality draft-model configuration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .feature_layout import SparrowFeatureLayout, validate_sparrow_v2_config


MODEL_SIZES = {"3b": (2048, 36), "7b": (3584, 28)}
SUPPORTED_LAYER_TYPES = {"full_attention", "sliding_attention"}


def load_sparrow_config(
    path: str | Path,
    *,
    model_size: str | None = None,
    target_layer_ids: str | None = None,
    draft_depth: int | None = None,
) -> tuple[dict[str, Any], SparrowFeatureLayout]:
    """Read a Sparrow JSON config and reject model or CLI override mismatches."""

    config_path = Path(path).expanduser()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read Sparrow draft config {config_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("Sparrow draft config must contain a JSON object")
    if config.get("architectures") != ["DFlashDraftModel"]:
        raise ValueError("Sparrow config must declare DFlashDraftModel architecture")

    layout = validate_sparrow_v2_config(config)
    if model_size is not None:
        try:
            expected_hidden_size, expected_target_depth = MODEL_SIZES[model_size.lower()]
        except KeyError as exc:
            raise ValueError("model_size must be 3b or 7b") from exc
        if config.get("hidden_size") != expected_hidden_size:
            raise ValueError(
                f"hidden_size {config.get('hidden_size')!r} does not match "
                f"Qwen2.5-VL-{model_size} ({expected_hidden_size})"
            )
        if config.get("num_target_layers") != expected_target_depth:
            raise ValueError(
                f"num_target_layers {config.get('num_target_layers')!r} does not match "
                f"Qwen2.5-VL-{model_size} ({expected_target_depth})"
            )

    if target_layer_ids is not None:
        requested_ids = tuple(
            int(value.strip()) for value in target_layer_ids.split(",")
        )
        if requested_ids != layout.text_target_layer_ids:
            raise ValueError(
                "explicit --draft-config conflicts with the requested text target layers"
            )
    if draft_depth is not None and draft_depth != config.get("num_hidden_layers"):
        raise ValueError("explicit --draft-config conflicts with the requested DFlash depth")

    num_hidden_layers = config.get("num_hidden_layers")
    if (
        isinstance(num_hidden_layers, bool)
        or not isinstance(num_hidden_layers, int)
        or num_hidden_layers <= 0
    ):
        raise ValueError("num_hidden_layers must be a positive integer")
    layer_types = config.get("layer_types")
    if not isinstance(layer_types, list) or len(layer_types) != num_hidden_layers:
        raise ValueError("layer_types must contain one entry per DFlash layer")
    invalid_layer_types = [
        value
        for value in layer_types
        if not isinstance(value, str) or value not in SUPPORTED_LAYER_TYPES
    ]
    if invalid_layer_types:
        raise ValueError(
            "layer_types supports only full_attention and sliding_attention, got "
            f"{invalid_layer_types!r}"
        )

    block_size = config.get("block_size")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 2:
        raise ValueError("block_size must be an integer of at least 2")
    return config, layout


__all__ = ["MODEL_SIZES", "load_sparrow_config"]
