"""Shared DFlash-family normalization and padding adapters."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import torch

from specforge.algorithms.common.collation import pad_and_concatenate_features
from specforge.data.loss_mask import has_consecutive_supervised_tokens
from specforge.hidden_state import validate_raw10_hidden_state_record

NORMALIZER_ID = "dflash_family_offline_v1"
QWEN25VL_NORMALIZER_ID = "dflash_qwen25vl_offline_v1"
DSPARK_NORMALIZER_ID = "dspark_offline_v1"


def _normalize_hidden_states(
    raw,
    key: str,
    max_len: int,
    *,
    description: str,
):
    hidden_states = raw[key]
    if hidden_states.dim() == 3:
        if hidden_states.shape[0] != 1:
            raise ValueError(
                f"offline {description} must have shape [seq, width] or "
                f"[1, seq, width], got {tuple(hidden_states.shape)}"
            )
        hidden_states = hidden_states.squeeze(0)
    if hidden_states.dim() != 2:
        raise ValueError(
            f"offline {description} must have shape [seq, width] or "
            f"[1, seq, width], got {tuple(hidden_states.shape)}"
        )
    return hidden_states[:max_len].unsqueeze(0)


def _layer_id_tuple(values, *, field_name: str) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{field_name} must be a sequence of five layer IDs")
    if len(values) != 5:
        raise ValueError(f"{field_name} must contain exactly five IDs")
    layer_ids = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{field_name} must contain integer layer IDs")
        layer_ids.append(value)
    if len(set(layer_ids)) != 5 or tuple(sorted(layer_ids)) != tuple(layer_ids):
        raise ValueError(f"{field_name} must contain unique ascending layer IDs")
    if layer_ids[0] < 0:
        raise ValueError(f"{field_name} must contain non-negative layer IDs")
    return tuple(layer_ids)


def normalize_offline_sample(raw, max_len: int):
    """Normalize raw DFlash/Domino capture tensors without target projection."""

    # Token ids are written as int32 by the capture scripts to reduce cache
    # size, but torch embedding/gather/index assignment paths require int64.
    input_ids = raw["input_ids"][:max_len].to(dtype=torch.long).unsqueeze(0)
    loss_mask = raw["loss_mask"][:max_len].unsqueeze(0)
    hidden_states = _normalize_hidden_states(
        raw,
        "hidden_states",
        max_len,
        description="DFlash-family hidden_states",
    )
    lengths = {
        input_ids.shape[1],
        loss_mask.shape[1],
        hidden_states.shape[1],
    }
    if len(lengths) != 1:
        raise ValueError(
            "offline DFlash-family features have mismatched sequence lengths "
            f"after truncation: input_ids={input_ids.shape[1]}, "
            f"loss_mask={loss_mask.shape[1]}, "
            f"hidden_states={hidden_states.shape[1]}"
        )
    if not has_consecutive_supervised_tokens(loss_mask[0]):
        raise ValueError(
            "offline DFlash-family samples require two consecutive supervised tokens"
        )
    return {
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "hidden_states": hidden_states,
    }


def normalize_dspark_offline_sample(raw, max_len: int):
    """Normalize DSpark capture tensors, including target final-layer states."""

    normalized = normalize_offline_sample(raw, max_len)
    target_last_hidden_states = _normalize_hidden_states(
        raw,
        "target_last_hidden_states",
        max_len,
        description="DSpark target_last_hidden_states",
    )
    expected_length = normalized["input_ids"].shape[1]
    if target_last_hidden_states.shape[1] != expected_length:
        raise ValueError(
            "offline DSpark features have mismatched sequence lengths after "
            f"truncation: input_ids={expected_length}, "
            "target_last_hidden_states="
            f"{target_last_hidden_states.shape[1]}"
        )
    return {
        **normalized,
        "target_last_hidden_states": target_last_hidden_states,
    }


def normalize_qwen25vl_offline_sample(
    raw,
    max_len: int,
    *,
    modality_specific: bool = False,
    expected_feature_dim: int | None = None,
    capture_layer_ids: Sequence[int] | None = None,
    visual_target_layer_ids: Sequence[int] | None = None,
    text_target_layer_ids: Sequence[int] | None = None,
    **_topology,
):
    """Normalize DFlash features carrying Qwen2.5-VL 3-axis positions."""

    if capture_layer_ids is not None:
        raw_hidden = raw.get("hidden_states")
        if not torch.is_tensor(raw_hidden) or raw_hidden.ndim != 2:
            raise ValueError("raw10 hidden_states must have shape [sequence, channels]")
        if expected_feature_dim is not None:
            if expected_feature_dim <= 0 or expected_feature_dim % 5:
                raise ValueError("expected_feature_dim must equal five hidden-state layers")
            raw_hidden_size = expected_feature_dim // 5
        else:
            if raw_hidden.shape[-1] % 10:
                raise ValueError("raw10 hidden width is not divisible by ten layers")
            raw_hidden_size = raw_hidden.shape[-1] // 10
        validate_raw10_hidden_state_record(
            raw,
            capture_layer_ids=capture_layer_ids,
            hidden_size=raw_hidden_size,
        )

    normalized = normalize_offline_sample(raw, max_len)
    position_ids = raw.get("position_ids")
    if position_ids is None:
        raise KeyError("offline Qwen2.5-VL features require position_ids")
    if position_ids.dim() == 2:
        if position_ids.shape[0] != 3:
            raise ValueError(
                "Qwen2.5-VL position_ids must have shape [3, seq] or "
                f"[3, 1, seq], got {tuple(position_ids.shape)}"
            )
        position_ids = position_ids.unsqueeze(1)
    elif position_ids.dim() == 3:
        if position_ids.shape[0] != 3 or position_ids.shape[1] != 1:
            raise ValueError(
                "Qwen2.5-VL position_ids must have shape [3, seq] or "
                f"[3, 1, seq], got {tuple(position_ids.shape)}"
            )
    else:
        raise ValueError(
            "Qwen2.5-VL position_ids must have shape [3, seq] or "
            f"[3, 1, seq], got {tuple(position_ids.shape)}"
        )
    position_ids = position_ids[..., :max_len]
    expected_length = normalized["input_ids"].shape[1]
    if position_ids.shape[-1] != expected_length:
        raise ValueError(
            "offline Qwen2.5-VL features have mismatched sequence lengths after "
            f"truncation: input_ids={expected_length}, "
            f"position_ids={position_ids.shape[-1]}"
        )
    result = {**normalized, "position_ids": position_ids}
    if modality_specific:
        visual_token_mask = raw.get("visual_token_mask")
        if visual_token_mask is None:
            raise KeyError("modality-specific features require visual_token_mask")
        if visual_token_mask.dtype != torch.bool:
            raise ValueError("visual_token_mask must have boolean dtype")
        if visual_token_mask.dim() == 2:
            if visual_token_mask.shape[0] != 1:
                raise ValueError(
                    "visual_token_mask must have shape [seq] or [1, seq], "
                    f"got {tuple(visual_token_mask.shape)}"
                )
            visual_token_mask = visual_token_mask.squeeze(0)
        elif visual_token_mask.dim() != 1:
            raise ValueError(
                "visual_token_mask must have shape [seq] or [1, seq], "
                f"got {tuple(visual_token_mask.shape)}"
            )
        visual_token_mask = visual_token_mask[:max_len].unsqueeze(0)
        if visual_token_mask.shape[1] != expected_length:
            raise ValueError(
                "offline Qwen2.5-VL visual_token_mask length does not match "
                f"input_ids: {visual_token_mask.shape[1]} != {expected_length}"
            )
        result["visual_token_mask"] = visual_token_mask
    if capture_layer_ids is not None:
        if not modality_specific:
            raise ValueError("raw10 features require modality_specific conditioning")
        if visual_target_layer_ids is None or text_target_layer_ids is None:
            raise ValueError("raw10 features require visual and text target layer IDs")
        capture_ids = tuple(capture_layer_ids)
        if len(capture_ids) != 10 or any(
            isinstance(layer_id, bool) or not isinstance(layer_id, int)
            for layer_id in capture_ids
        ):
            raise ValueError("capture_layer_ids must contain ten integer layer IDs")
        if (
            len(set(capture_ids)) != 10
            or tuple(sorted(capture_ids)) != capture_ids
            or capture_ids[0] < 0
        ):
            raise ValueError("capture_layer_ids must contain ten unique ascending layer IDs")
        visual_ids = _layer_id_tuple(
            visual_target_layer_ids, field_name="visual_target_layer_ids"
        )
        text_ids = _layer_id_tuple(
            text_target_layer_ids, field_name="text_target_layer_ids"
        )
        if set(visual_ids).intersection(text_ids):
            raise ValueError("visual and text target layer IDs must be disjoint")
        requested_ids = set((*visual_ids, *text_ids))
        if not requested_ids.issubset(capture_ids):
            raise ValueError(
                "capture_layer_ids do not contain all requested visual/text layers"
            )

        raw_hidden = normalized["hidden_states"]
        if expected_feature_dim is not None:
            if expected_feature_dim <= 0 or expected_feature_dim % 5:
                raise ValueError("expected_feature_dim must equal five hidden-state layers")
            hidden_size = expected_feature_dim // 5
        else:
            if raw_hidden.shape[-1] % len(capture_ids):
                raise ValueError("raw10 hidden width is not divisible by capture layer count")
            hidden_size = raw_hidden.shape[-1] // len(capture_ids)
        expected_capture_width = len(capture_ids) * hidden_size
        if raw_hidden.shape[-1] != expected_capture_width:
            raise ValueError(
                "raw10 hidden feature width mismatch: "
                f"saved={raw_hidden.shape[-1]}, requested={expected_capture_width}"
            )

        layer_to_index = {layer_id: index for index, layer_id in enumerate(capture_ids)}
        visual_features = torch.cat(
            [
                raw_hidden[..., layer_to_index[layer_id] * hidden_size : (layer_to_index[layer_id] + 1) * hidden_size]
                for layer_id in visual_ids
            ],
            dim=-1,
        )
        text_features = torch.cat(
            [
                raw_hidden[..., layer_to_index[layer_id] * hidden_size : (layer_to_index[layer_id] + 1) * hidden_size]
                for layer_id in text_ids
            ],
            dim=-1,
        )
        normalized["hidden_states"] = torch.where(
            result["visual_token_mask"].to(device=raw_hidden.device).unsqueeze(-1),
            visual_features,
            text_features,
        )

    if expected_feature_dim is not None and normalized["hidden_states"].shape[-1] != expected_feature_dim:
        raise ValueError(
            "offline Qwen2.5-VL hidden feature width mismatch: "
            f"saved={normalized['hidden_states'].shape[-1]}, "
            f"requested={expected_feature_dim}"
        )
    result["hidden_states"] = normalized["hidden_states"]
    cached_keys = ("cached_anchors", "cached_block_keep_mask", "cached_teacher_output", "cached_visual_keep_mask")
    if any(key in raw for key in cached_keys):
        if not all(key in raw for key in cached_keys):
            raise ValueError("incomplete cached teacher tensors")
        if raw["input_ids"].numel() > max_len:
            raise ValueError("cached teacher features cannot be truncated")
        result.update({key: raw[key] for key in cached_keys})
    return result


def build_offline_reader(
    strategy,
    hidden_states_path,
    *,
    run_id,
    ttt_length,
    max_len,
    feature_keys=("input_ids", "loss_mask", "hidden_states"),
    feature_files=None,
):
    # Transitional runtime import; the composition root will inject this port.
    from specforge.runtime.data_plane.offline_reader import OfflineManifestReader

    return OfflineManifestReader(
        hidden_states_path,
        run_id=run_id,
        strategy=strategy,
        feature_keys=tuple(feature_keys),
        target_repr=None,
        ttt_length=ttt_length,
        max_len=max_len,
        feature_files=feature_files,
    )


def build_dspark_offline_reader(
    strategy,
    hidden_states_path,
    *,
    run_id,
    ttt_length,
    max_len,
):
    # Transitional runtime import; the composition root will inject this port.
    from specforge.runtime.data_plane.offline_reader import OfflineManifestReader

    return OfflineManifestReader(
        hidden_states_path,
        run_id=run_id,
        strategy=strategy,
        feature_keys=(
            "input_ids",
            "loss_mask",
            "hidden_states",
            "target_last_hidden_states",
        ),
        target_repr="hidden_state",
        ttt_length=ttt_length,
        max_len=max_len,
    )


def build_offline_normalizer(max_len, **_topology):
    return partial(normalize_offline_sample, max_len=max_len)


def build_dspark_offline_normalizer(max_len, **_topology):
    return partial(normalize_dspark_offline_sample, max_len=max_len)


def build_qwen25vl_offline_normalizer(
    max_len, *, modality_specific=False, expected_feature_dim=None, **_topology
):
    return partial(
        normalize_qwen25vl_offline_sample,
        max_len=max_len,
        modality_specific=modality_specific,
        expected_feature_dim=expected_feature_dim,
        **_topology,
    )


def build_collator():
    def collate(features):
        return pad_and_concatenate_features(
            features,
            sequence_axes={
                "input_ids": 1,
                "loss_mask": 1,
                "hidden_states": 1,
            },
            required_keys=("input_ids", "loss_mask", "hidden_states"),
        )

    return collate


def build_qwen25vl_collator(*, modality_specific=False):
    """Collate DFlash features with [axes, batch, sequence] positions."""

    def collate(features):
        if not features:
            raise ValueError("cannot collate an empty feature batch")
        import torch

        max_length = max(int(item["input_ids"].shape[-1]) for item in features)

        def pad(tensor, axis):
            length = int(tensor.shape[axis])
            if length == max_length:
                return tensor
            shape = list(tensor.shape)
            shape[axis] = max_length - length
            return torch.cat([tensor, tensor.new_zeros(shape)], dim=axis)

        batch = {
            "input_ids": torch.cat([pad(item["input_ids"], 1) for item in features], dim=0),
            "loss_mask": torch.cat([pad(item["loss_mask"], 1) for item in features], dim=0),
            "hidden_states": torch.cat(
                [pad(item["hidden_states"], 1) for item in features], dim=0
            ),
            "position_ids": torch.cat(
                [pad(item["position_ids"], 2) for item in features], dim=1
            ),
        }
        if modality_specific:
            if not all("visual_token_mask" in item for item in features):
                raise ValueError(
                    "modality-specific batches require visual_token_mask on every sample"
                )
            batch["visual_token_mask"] = torch.cat(
                [pad(item["visual_token_mask"], 1) for item in features], dim=0
            )
        cached_keys = ("cached_anchors", "cached_block_keep_mask", "cached_teacher_output", "cached_visual_keep_mask")
        if any("cached_anchors" in item for item in features):
            if not all(all(key in item for key in cached_keys) for item in features):
                raise ValueError("cannot mix cached and uncached teacher samples")
            max_anchors = max(int(item["cached_anchors"].shape[1]) for item in features)
            block_sizes = {
                int(item["cached_teacher_output"].shape[1]) // int(item["cached_anchors"].shape[1])
                for item in features
            }
            if len(block_sizes) != 1:
                raise ValueError("inconsistent cached teacher block sizes")
            block_size = block_sizes.pop()
            for key in cached_keys:
                padded = []
                for item in features:
                    value = item[key]
                    wanted = (max_anchors * block_size if key == "cached_teacher_output"
                              else max_length if key == "cached_visual_keep_mask" else max_anchors)
                    if value.shape[1] > wanted:
                        raise ValueError("invalid cached teacher shape")
                    shape = list(value.shape)
                    shape[1] = wanted - value.shape[1]
                    padding = (value.new_ones(shape) if key == "cached_visual_keep_mask"
                               else value.new_zeros(shape))
                    padded.append(torch.cat([value, padding], dim=1))
                batch[key] = torch.cat(padded, dim=0)
        return batch

    return collate


def build_dspark_collator():
    def collate(features):
        return pad_and_concatenate_features(
            features,
            sequence_axes={
                "input_ids": 1,
                "loss_mask": 1,
                "hidden_states": 1,
                "target_last_hidden_states": 1,
            },
            required_keys=(
                "input_ids",
                "loss_mask",
                "hidden_states",
                "target_last_hidden_states",
            ),
        )

    return collate


__all__ = [
    "DSPARK_NORMALIZER_ID",
    "NORMALIZER_ID",
    "QWEN25VL_NORMALIZER_ID",
    "build_collator",
    "build_qwen25vl_collator",
    "build_dspark_collator",
    "build_dspark_offline_normalizer",
    "build_qwen25vl_offline_normalizer",
    "build_dspark_offline_reader",
    "build_offline_normalizer",
    "build_offline_reader",
    "normalize_dspark_offline_sample",
    "normalize_offline_sample",
    "normalize_qwen25vl_offline_sample",
]
