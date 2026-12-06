"""Compare two SpecForge Qwen2.5-VL DFlash checkpoints on one VDC sample."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import re
import string
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
from src.Dflash_sparrow.feature_layout import pack_modality_hidden_states
from src.infer.text_metrics import score_pair
from src.infer.qwen25vl_dflash_parallel import (
    build_qwen25vl_model_parallel_map,
    parse_max_memory,
)
from src.infer.verify_attention_selectors import (
    ATTENTION_METHODS,
    causal_mean_attention,
    reduce_attention_scores,
    select_top_context_indices,
)
from src.infer.adaptive_visual_retention import (
    RETENTION_LEVELS,
    AdaptiveVisualRetentionClassifier,
    build_router_side_features,
    load_router_checkpoint,
    predict_retention_class,
    resolve_router_state,
    select_visual_context_indices,
)
from src.workspace import resolve_workspace_path, workspace_path


def _now(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _extract_context_feature(
    hidden_states: Any,
    layer_ids: list[int],
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    if hidden_states is None:
        raise RuntimeError("target forward did not return hidden_states")
    try:
        selected = [hidden_states[layer_id + 1] for layer_id in layer_ids]
    except (IndexError, TypeError) as exc:
        raise RuntimeError(
            "target hidden_states do not contain the configured DFlash layers"
        ) from exc
    if device is not None:
        selected = [value.to(device=device) for value in selected]
    return torch.cat(selected, dim=-1)


def _target_decoder_layers(target: Any) -> Any:
    """Return the target decoder layer collection for Qwen-style models."""

    candidates = (
        getattr(getattr(getattr(target, "model", None), "language_model", None), "layers", None),
        getattr(getattr(target, "language_model", None), "layers", None),
        getattr(getattr(target, "model", None), "layers", None),
        getattr(target, "layers", None),
    )
    for layers in candidates:
        if layers is not None:
            return layers
    raise AttributeError(
        f"target model {type(target).__name__} does not expose decoder layers"
    )


@contextmanager
def _capture_target_hidden_states(
    target: Any,
    layer_ids: list[int] | tuple[int, ...],
    *,
    device: torch.device | str,
) -> Iterator[dict[int, torch.Tensor]]:
    """Capture only selected decoder outputs during one target forward.

    Qwen's ``hidden_states`` output retains every layer activation.  DFlash
    only consumes a fixed ordered subset, so hooks avoid materializing the
    unused activations for long visual prompts.
    """

    layers = _target_decoder_layers(target)
    normalized_ids = [int(layer_id) for layer_id in layer_ids]
    if len(set(normalized_ids)) != len(normalized_ids):
        raise ValueError("target layer IDs must be unique")
    if any(layer_id < 0 or layer_id >= len(layers) for layer_id in normalized_ids):
        raise ValueError(
            f"target layer IDs must be within [0, {len(layers) - 1}], got {normalized_ids}"
        )

    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer_id: int):
        def hook(_module: Any, _inputs: Any, output: Any):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(hidden):
                raise TypeError(
                    f"target decoder layer {layer_id} did not return a hidden-state tensor"
                )
            captured[layer_id] = hidden.detach().to(device=device)

        return hook

    try:
        for layer_id in normalized_ids:
            handles.append(layers[layer_id].register_forward_hook(make_hook(layer_id)))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def _concat_captured_target_hidden(
    captured: dict[int, torch.Tensor],
    layer_ids: list[int] | tuple[int, ...],
) -> torch.Tensor:
    """Concatenate selected target hidden states in DFlash channel order."""

    missing = [int(layer_id) for layer_id in layer_ids if int(layer_id) not in captured]
    if missing:
        raise RuntimeError(f"target forward did not capture hidden states for layers {missing}")
    return torch.cat([captured[int(layer_id)] for layer_id in layer_ids], dim=-1)


def _prepare_distribution_replay_inputs(
    draft_query_ids: torch.Tensor,
    full_proposal_ids: torch.Tensor,
    target_ids: Sequence[int],
    *,
    answer_offset: int,
    mask_token_id: int,
) -> tuple[torch.Tensor, int, int]:
    """Build verifier inputs on the fixed target trajectory and count full matches.

    The DFlash query retains its anchor-plus-mask layout. Only the verifier
    receives the known target-greedy suffix, so speculative block boundaries
    can follow full-condition acceptance without changing the replay prefix.
    """

    if draft_query_ids.ndim != 2 or draft_query_ids.shape[0] != 1:
        raise ValueError("draft_query_ids must have shape [1, block_length]")
    if full_proposal_ids.ndim != 2 or full_proposal_ids.shape[0] != 1:
        raise ValueError("full_proposal_ids must have shape [1, proposal_count]")
    if not target_ids:
        raise ValueError("target_ids must contain at least one greedy token")
    if answer_offset < 0 or answer_offset >= len(target_ids):
        raise ValueError("answer_offset must identify a target greedy token")
    if int(draft_query_ids[0, 0].item()) != int(target_ids[answer_offset]):
        raise ValueError("draft query anchor does not match the fixed target trajectory")
    if draft_query_ids.shape[1] > 1 and not bool(
        (draft_query_ids[0, 1:] == int(mask_token_id)).all()
    ):
        raise ValueError("DFlash proposal queries after the anchor must remain masked")

    verification_ids = draft_query_ids.clone()
    valid_inputs = min(int(draft_query_ids.shape[1]), len(target_ids) - answer_offset)
    target_input = torch.as_tensor(
        target_ids[answer_offset : answer_offset + valid_inputs],
        dtype=verification_ids.dtype,
        device=verification_ids.device,
    )
    verification_ids[0, :valid_inputs] = target_input

    valid_proposals = min(
        int(full_proposal_ids.shape[1]),
        max(0, len(target_ids) - answer_offset - 1),
        max(0, int(draft_query_ids.shape[1]) - 1),
    )
    if valid_proposals == 0:
        return verification_ids, 0, 0
    expected_proposals = torch.as_tensor(
        target_ids[answer_offset + 1 : answer_offset + 1 + valid_proposals],
        dtype=full_proposal_ids.dtype,
        device=full_proposal_ids.device,
    )
    matches = (full_proposal_ids[0, :valid_proposals] == expected_proposals).to(
        dtype=torch.int32
    )
    accepted = int(matches.cumprod(dim=0).sum().item())
    return verification_ids, accepted, valid_proposals


@contextmanager
def _capture_target_verification_queries(
    target: Any,
    layer_ids: list[int] | tuple[int, ...],
    *,
    device: torch.device | str,
) -> Iterator[dict[int, torch.Tensor]]:
    """Capture the target's actual post-M-RoPE query states at selected layers."""

    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        apply_multimodal_rotary_pos_emb,
    )

    layers = _target_decoder_layers(target)
    normalized_ids = [int(layer_id) for layer_id in layer_ids]
    if len(set(normalized_ids)) != len(normalized_ids):
        raise ValueError("target attention layer IDs must be unique")
    if any(layer_id < 0 or layer_id >= len(layers) for layer_id in normalized_ids):
        raise ValueError(
            f"target attention layer IDs must be within [0, {len(layers) - 1}]"
        )

    captured: dict[int, torch.Tensor] = {}
    handles = []
    try:
        for layer_id in normalized_ids:
            attention = getattr(layers[layer_id], "self_attn", None)
            if attention is None or not hasattr(attention, "q_proj"):
                raise AttributeError(
                    f"target layer {layer_id} does not expose a Qwen attention q_proj"
                )
            projected_query: dict[str, torch.Tensor] = {}

            def q_hook(_module: Any, _inputs: Any, output: Any, *, _store=projected_query):
                if not torch.is_tensor(output):
                    raise TypeError("target q_proj did not return a tensor")
                _store["query"] = output.detach()

            def attention_hook(
                module: Any,
                args: tuple[Any, ...],
                kwargs: dict[str, Any],
                _output: Any,
                *,
                _layer_id=layer_id,
                _store=projected_query,
            ):
                query = _store.pop("query", None)
                if query is None:
                    raise RuntimeError(
                        f"target layer {_layer_id} query projection was not captured"
                    )
                hidden_states = kwargs.get("hidden_states")
                if hidden_states is None and args:
                    hidden_states = args[0]
                position_embeddings = kwargs.get("position_embeddings")
                if position_embeddings is None and len(args) > 7:
                    position_embeddings = args[7]
                if hidden_states is None or position_embeddings is None:
                    raise RuntimeError(
                        f"target layer {_layer_id} is missing hidden states or M-RoPE embeddings"
                    )
                batch_size, query_length = hidden_states.shape[:2]
                head_dim = int(module.head_dim)
                query = query.view(batch_size, query_length, -1, head_dim).transpose(1, 2)
                cos, sin = position_embeddings
                query, _ = apply_multimodal_rotary_pos_emb(
                    query,
                    query,
                    cos,
                    sin,
                    module.rope_scaling["mrope_section"],
                )
                captured[_layer_id] = query.detach().to(device=device)

            handles.append(attention.q_proj.register_forward_hook(q_hook))
            handles.append(
                attention.register_forward_hook(attention_hook, with_kwargs=True)
            )
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def _target_cache_key_states(cache: Any, layer_id: int) -> torch.Tensor:
    """Read post-RoPE target keys from a Transformers cache layer."""

    try:
        key_states, _value_states = cache[int(layer_id)]
    except (IndexError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f"target KV cache does not expose keys for layer {layer_id}"
        ) from exc
    if not torch.is_tensor(key_states) or key_states.ndim != 4:
        raise RuntimeError(
            f"target KV keys at layer {layer_id} must have [batch, heads, sequence, dim] shape"
        )
    return key_states


def _module_device(module: Any, fallback: torch.device) -> torch.device:
    """Find a module's first parameter/buffer device, with a safe fallback."""

    for parameter in module.parameters(recurse=True):
        return parameter.device
    for buffer in module.buffers(recurse=True):
        return buffer.device
    return fallback


def _move_tensor_kwargs(kwargs: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move top-level tensor model inputs without touching scalar metadata."""

    return {
        key: value.to(device=device) if torch.is_tensor(value) else value
        for key, value in kwargs.items()
    }


def _verification_attention_mask(
    attention_mask: torch.Tensor | None,
    *,
    prompt_length: int,
    generated_prefix_length: int,
    query_length: int,
    device: torch.device,
) -> torch.Tensor:
    """Build the full 2-D key mask for a cached multi-token verification call."""

    if attention_mask is None:
        prompt_mask = torch.ones((1, prompt_length), dtype=torch.long, device=device)
    else:
        if attention_mask.ndim != 2 or attention_mask.shape[0] != 1:
            raise ValueError("verification attention_mask must have shape [1, prompt_length]")
        if attention_mask.shape[-1] != prompt_length:
            raise ValueError(
                "verification attention_mask length must equal the original prompt length"
            )
        prompt_mask = attention_mask.to(device=device)
    generated_mask = torch.ones(
        (1, generated_prefix_length + query_length),
        dtype=prompt_mask.dtype,
        device=device,
    )
    return torch.cat([prompt_mask, generated_mask], dim=-1)


def _configured_token_ids(target: Any, names: tuple[str, ...]) -> set[int]:
    config = getattr(target, "config", None)
    token_ids: set[int] = set()
    for candidate in (config, getattr(config, "text_config", None)):
        if candidate is None:
            continue
        for name in names:
            value = getattr(candidate, name, None)
            if isinstance(value, (list, tuple, set)):
                token_ids.update(int(item) for item in value)
            elif value is not None:
                token_ids.add(int(value))
    return token_ids


def _visual_token_mask(input_ids: torch.Tensor, target: Any) -> torch.Tensor:
    visual_token_ids = _configured_token_ids(
        target,
        (
            "video_token_id",
            "video_token_index",
            "image_token_id",
            "image_token_index",
        ),
    )
    visual_mask = torch.zeros(
        input_ids.shape[1], dtype=torch.bool, device=input_ids.device
    )
    for token_id in visual_token_ids:
        visual_mask |= input_ids[0].eq(token_id)
    return visual_mask


def _visual_ablation_layer_ids(draft: Any) -> list[int]:
    """Return the hidden-state layer IDs packed for visual positions in ``draft``."""

    layer_source = (
        draft.visual_target_layer_ids
        if getattr(draft, "conditioning_type", None) == "modality_specific"
        else draft.target_layer_ids
    )
    return [int(value) for value in layer_source]


def build_visual_hidden_ablation(
    input_ids: torch.Tensor,
    target: Any,
    *,
    selected_layer_ids: list[int],
    removed_layer_ids: list[int] | tuple[int, ...] | set[int],
    mode: str = "zero",
) -> tuple[Callable[[torch.Tensor], torch.Tensor], dict[str, Any]]:
    """Build a transform that removes visual context from selected layer chunks.

    The DFlash projector concatenates the selected target layers along the
    hidden dimension. ``zero`` keeps sequence positions and tensor shape
    unchanged, while ``cut`` removes visual-token positions from the complete
    concatenated context. A sequence cut necessarily applies to every selected
    layer chunk because all chunks share the same sequence axis.
    """

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("input_ids must have shape [1, sequence_length]")
    if not selected_layer_ids:
        raise ValueError("selected_layer_ids must not be empty")
    if mode not in {"zero", "cut"}:
        raise ValueError("mode must be either 'zero' or 'cut'")

    selected_layer_ids = [int(layer_id) for layer_id in selected_layer_ids]
    removed_set = {int(layer_id) for layer_id in removed_layer_ids}
    unknown_layers = removed_set.difference(selected_layer_ids)
    if unknown_layers:
        raise ValueError(
            "removed_layer_ids must be selected by the DFlash checkpoint: "
            f"{sorted(unknown_layers)}"
        )
    removed_layer_ids = [
        layer_id for layer_id in selected_layer_ids if layer_id in removed_set
    ]
    if mode == "cut" and removed_set != set(selected_layer_ids):
        raise ValueError(
            "cut mode removes sequence positions for all selected layer IDs; "
            "removed_layer_ids must contain all selected layer IDs"
        )

    visual_token_ids = _configured_token_ids(
        target,
        (
            "video_token_id",
            "video_token_index",
            "image_token_id",
            "image_token_index",
        ),
    )
    visual_mask = _visual_token_mask(input_ids, target)

    def transform(hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 3:
            raise ValueError(
                "hidden must have shape [batch, sequence_length, features]"
            )
        if hidden.shape[1] != visual_mask.numel():
            raise ValueError(
                "hidden sequence length does not match the input visual mask"
            )
        if hidden.shape[-1] % len(selected_layer_ids) != 0:
            raise ValueError(
                "hidden feature size must be divisible by the selected layer count"
            )

        hidden_visual_mask = visual_mask.to(device=hidden.device)
        if mode == "cut":
            keep_mask = ~hidden_visual_mask
            if not bool(keep_mask.any()):
                raise ValueError("cut mode cannot remove every target context position")
            return hidden[:, keep_mask, :]

        output = hidden.clone()
        if not removed_layer_ids or not bool(visual_mask.any()):
            return output

        hidden_size = hidden.shape[-1] // len(selected_layer_ids)
        for layer_id in removed_layer_ids:
            layer_index = selected_layer_ids.index(layer_id)
            start = layer_index * hidden_size
            end = start + hidden_size
            output[:, hidden_visual_mask, start:end] = 0
        return output

    metadata = {
        "enabled": bool(removed_layer_ids),
        "mode": mode,
        "selected_layer_ids": selected_layer_ids,
        "removed_layer_ids": removed_layer_ids,
        "visual_token_ids": sorted(visual_token_ids),
        "visual_position_count": int(visual_mask.sum().item()),
        "result_sequence_length": int(
            input_ids.shape[1] - visual_mask.sum().item()
            if mode == "cut"
            else input_ids.shape[1]
        ),
    }
    return transform, metadata


def _cache_length(cache: Any) -> int:
    getter = getattr(cache, "get_seq_length", None)
    if not callable(getter):
        return 0
    return int(getter())


def _crop_cache(cache: Any, length: int) -> None:
    crop = getattr(cache, "crop", None)
    if not callable(crop):
        return
    current_length = _cache_length(cache)
    if current_length > 0:
        tokens_to_remove = current_length - int(length)
        if tokens_to_remove > 0:
            # Negative crop values remove tokens in current Transformers and
            # mean "current length minus abs(value)" in older releases.
            crop(-tokens_to_remove)
        return
    # Compatibility for cache implementations that expose crop() without a
    # queryable sequence length and use the older target-length contract.
    crop(int(length))


def _as_stop_set(stop_token_ids: list[int] | None) -> set[int]:
    return {int(token_id) for token_id in (stop_token_ids or [])}


def summarize_dflash_attention(
    attention_weights: torch.Tensor,
    *,
    context_length: int,
) -> dict[str, Any]:
    """Summarize DFlash attention over target context versus draft noise.

    DFlash concatenates target-hidden context keys before the current draft
    block's noise keys.  This helper preserves that distinction and deliberately
    uses a DFlash-specific attention label rather than the MSD vocabulary.
    """

    if not torch.is_tensor(attention_weights) or attention_weights.ndim != 4:
        raise ValueError("attention_weights must have shape [batch, heads, query, key]")
    if context_length < 0 or context_length > attention_weights.shape[-1]:
        raise ValueError("context_length must be within the attention key length")
    context_mass = attention_weights[..., :context_length].sum(dim=-1).mean()
    noise_mass = attention_weights[..., context_length:].sum(dim=-1).mean()
    return {
        "attention_source": "dflash_context",
        "context_length": int(context_length),
        "query_length": int(attention_weights.shape[-2]),
        "key_length": int(attention_weights.shape[-1]),
        "context_attention_mass": float(context_mass.detach().cpu().item()),
        "noise_attention_mass": float(noise_mass.detach().cpu().item()),
    }


@contextmanager
def capture_dflash_attention(
    draft: Any,
    *,
    first_forward_only: bool = False,
    record_sink: Any | None = None,
    retain_records: bool = True,
):
    """Capture eager DFlash self-attention weights without changing outputs.

    ``first_forward_only`` is useful for context-region probes: the first
    forward of each draft layer is the only call whose key prefix is exactly
    the prompt context. Later decoding calls also contain generated-token
    cache entries and can be much larger than the region under study.
    """

    records: list[dict[str, Any]] = []
    handles = []
    forward_counts: dict[int, int] = {}
    for layer_index, layer in enumerate(getattr(draft, "layers", ())):
        attention = getattr(layer, "self_attn", None)
        if attention is None or not hasattr(attention, "register_forward_hook"):
            continue

        def hook(_module, _inputs, output, *, _layer_index=layer_index, _attention=attention):
            forward_index = forward_counts.get(_layer_index, 0)
            forward_counts[_layer_index] = forward_index + 1
            if first_forward_only and forward_index != 0:
                return
            if not isinstance(output, (tuple, list)) or len(output) < 2:
                return
            weights = output[1]
            if torch.is_tensor(weights):
                metadata = getattr(_attention, "_dflash_capture_metadata", None)
                record = {
                    "layer_index": int(_layer_index),
                    "forward_index": int(forward_index),
                    "context_length": int(weights.shape[-1] - weights.shape[-2]),
                    "query_length": int(weights.shape[-2]),
                    "key_length": int(weights.shape[-1]),
                    "weights": weights.detach().cpu(),
                }
                if metadata is not None:
                    key_map = metadata.get("key_map")
                    if key_map is not None and len(key_map["token_ids"]) != weights.shape[-1]:
                        raise RuntimeError(
                            "DFlash attention key map length does not match captured "
                            f"weights (map={len(key_map['token_ids'])}, "
                            f"weights={weights.shape[-1]}, layer={_layer_index}, "
                            f"forward={forward_index})"
                        )
                    record.update(metadata)
                if record_sink is not None:
                    record_sink(record)
                if retain_records:
                    records.append(record)

        handles.append(attention.register_forward_hook(hook))
    try:
        yield records
    finally:
        for handle in handles:
            handle.remove()
        for layer in getattr(draft, "layers", ()):
            attention = getattr(layer, "self_attn", None)
            if attention is not None and hasattr(attention, "_dflash_capture_metadata"):
                delattr(attention, "_dflash_capture_metadata")


@dataclass
class SpeculativeDecodeResult:
    """Instrumented output from one greedy DFlash decode."""

    output_ids: torch.Tensor
    num_input_tokens: int
    acceptance_rounds: list[dict[str, Any]] = field(default_factory=list)
    target_forward_calls: int = 0
    prefill_s: float = 0.0
    draft_s: float = 0.0
    verify_s: float = 0.0
    selection_s: float = 0.0
    decode_s: float = 0.0
    end_to_end_s: float = 0.0
    peak_memory_bytes: int = 0

    @property
    def num_output_tokens(self) -> int:
        return max(0, int(self.output_ids.shape[1]) - self.num_input_tokens)

    @property
    def matched_proposals(self) -> list[int]:
        return [int(item["matched_proposals"]) for item in self.acceptance_rounds]

    @property
    def effective_emitted_tokens(self) -> list[int]:
        return [int(item["effective_emitted_tokens"]) for item in self.acceptance_rounds]

    @property
    def valid_acceptance_rounds(self) -> list[dict[str, Any]]:
        """Full, non-terminal rounds used for paper-style tau metrics."""

        return [
            item
            for item in self.acceptance_rounds
            if not item.get("is_partial_block", False)
            and not item.get("is_terminal", False)
        ]

    @property
    def tau_proposal(self) -> float | None:
        """Mean number of draft proposals accepted on valid rounds."""

        rounds = self.valid_acceptance_rounds
        if not rounds:
            return None
        return sum(int(item["matched_proposals"]) for item in rounds) / len(rounds)

    @property
    def tau_effective(self) -> float | None:
        """Mean emitted length, including the target's bonus token."""

        rounds = self.valid_acceptance_rounds
        if not rounds:
            return None
        return sum(int(item["effective_emitted_tokens"]) for item in rounds) / len(rounds)

    def as_dict(self) -> dict[str, Any]:
        rounds = self.acceptance_rounds
        return {
            "num_output_tokens": self.num_output_tokens,
            "target_forward_calls": int(self.target_forward_calls),
            "rounds": len(rounds),
            "mean_accepted_proposals": (
                sum(self.matched_proposals) / len(rounds) if rounds else 0.0
            ),
            "mean_effective_emitted_tokens": (
                sum(self.effective_emitted_tokens) / len(rounds) if rounds else 0.0
            ),
            "tau": self.tau_effective,
            "tau_proposal": self.tau_proposal,
            "tau_effective": self.tau_effective,
            "acceptance_rounds": rounds,
            "timing": {
                "prefill_s": float(self.prefill_s),
                "draft_s": float(self.draft_s),
                "verify_s": float(self.verify_s),
                "selection_s": float(self.selection_s),
                "decode_s": float(self.decode_s),
                "end_to_end_s": float(self.end_to_end_s),
                "tokens_per_second": self.num_output_tokens / max(self.end_to_end_s, 1e-12),
            },
            "peak_memory_bytes": int(self.peak_memory_bytes),
        }


class InstrumentedDFlashDecoder:
    """Run SpecForge DFlash while exposing acceptance and timing telemetry."""

    def __init__(
        self,
        target: Any,
        draft: Any,
        *,
        device: torch.device,
        draft_device: torch.device | str | None = None,
        token_decoder: Callable[[list[int]], str] | None = None,
        attention_selector: str | None = None,
        context_budget: int = 512,
        attention_mid_layer: int = 18,
        attention_deep_layer: int = 35,
    ):
        self.target = target
        self.draft = draft
        self.device = torch.device(device)
        self.draft_device = torch.device(draft_device or device)
        self.token_decoder = token_decoder
        self.attention_selector = (
            str(attention_selector).upper() if attention_selector is not None else None
        )
        if self.attention_selector is not None and self.attention_selector not in ATTENTION_METHODS:
            raise ValueError(f"attention_selector must be one of {ATTENTION_METHODS}")
        if context_budget <= 0:
            raise ValueError("context_budget must be positive")
        self.context_budget = int(context_budget)
        self.attention_mid_layer = int(attention_mid_layer)
        self.attention_deep_layer = int(attention_deep_layer)
        self._last_context_visual_mask: torch.Tensor | None = None

    def _decode_token_ids(self, token_ids: list[int]) -> str:
        if self.token_decoder is None:
            return ""
        return str(self.token_decoder(token_ids))

    def _target_forward(self, kwargs: dict[str, Any]) -> Any:
        call_kwargs = dict(kwargs)
        # Keep video_grid_thw on the vision device. Recent Transformers uses it
        # to generate vision rotary positions; CPU placement mismatches CUDA
        # video features during DFlash verification as well as target prefill.
        try:
            return self.target(**call_kwargs)
        except TypeError as exc:
            if "logits_to_keep" not in str(exc):
                raise
            fallback = dict(call_kwargs)
            fallback.pop("logits_to_keep", None)
            return self.target(**fallback)

    def _target_forward_with_context(
        self,
        kwargs: dict[str, Any],
    ) -> tuple[Any, torch.Tensor]:
        """Run target forward while retaining only DFlash's selected layers."""

        modality_specific = (
            getattr(self.draft, "conditioning_type", None) == "modality_specific"
        )
        if modality_specific:
            visual_layer_ids = [
                int(value) for value in self.draft.visual_target_layer_ids
            ]
            text_layer_ids = [int(value) for value in self.draft.text_target_layer_ids]
            layer_ids = list(dict.fromkeys((*visual_layer_ids, *text_layer_ids)))
            input_ids = kwargs.get("input_ids")
            if not torch.is_tensor(input_ids):
                raise ValueError(
                    "modality-specific target capture requires input_ids"
                )
            visual_token_ids = _configured_token_ids(
                self.target,
                (
                    "image_token_id",
                    "image_token_index",
                    "video_token_id",
                    "video_token_index",
                ),
            )
            if not visual_token_ids:
                raise ValueError(
                    "modality-specific target capture requires image/video token IDs"
                )
            if input_ids.shape[0] != 1:
                raise ValueError(
                    "modality-specific target capture supports batch size one"
                )
            visual_mask = _visual_token_mask(input_ids, self.target).unsqueeze(0).to(
                device=self.draft_device
            )
        else:
            visual_layer_ids = []
            text_layer_ids = []
            visual_mask = None
            layer_ids = [int(value) for value in self.draft.target_layer_ids]
        capture_kwargs = dict(kwargs)
        capture_kwargs["output_hidden_states"] = False
        try:
            with _capture_target_hidden_states(
                self.target,
                layer_ids,
                device=self.draft_device,
            ) as captured:
                output = self._target_forward(capture_kwargs)
        except AttributeError:
            # Small test doubles and legacy target wrappers may not expose
            # decoder modules. Preserve their old hidden_states contract while
            # real Qwen models use the memory-bounded hook path above.
            fallback_kwargs = dict(kwargs)
            fallback_kwargs["output_hidden_states"] = True
            output = self._target_forward(fallback_kwargs)
            if modality_specific:
                hidden_by_layer = {
                    layer_id: output.hidden_states[layer_id + 1].to(
                        device=self.draft_device
                    )
                    for layer_id in layer_ids
                }
                context = pack_modality_hidden_states(
                    hidden_by_layer,
                    visual_mask,
                    visual_target_layer_ids=visual_layer_ids,
                    text_target_layer_ids=text_layer_ids,
                )
            else:
                context = _extract_context_feature(
                    output.hidden_states,
                    layer_ids,
                    device=self.draft_device,
                )
            self._last_context_visual_mask = visual_mask
            return output, context
        if modality_specific:
            context = pack_modality_hidden_states(
                captured,
                visual_mask,
                visual_target_layer_ids=visual_layer_ids,
                text_target_layer_ids=text_layer_ids,
            )
        else:
            context = _concat_captured_target_hidden(captured, layer_ids)
        self._last_context_visual_mask = visual_mask
        return output, context

    def _extend_positions(self, position_ids: torch.Tensor, total_length: int) -> torch.Tensor:
        return _extend_position_ids(position_ids, total_length, self.device)

    @torch.inference_mode()
    def decode(
        self,
        *,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        target_kwargs: dict[str, Any] | None,
        max_new_tokens: int,
        stop_token_ids: list[int] | None,
        prefill_target_hidden_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        prefill_target_context_keep_mask: torch.Tensor | None = None,
        distribution_cut_keep_mask: torch.Tensor | None = None,
        distribution_target_ids: Sequence[int] | None = None,
        distribution_sink: Callable[[torch.Tensor, torch.Tensor, list[int], dict[str, Any]], None]
        | None = None,
        distribution_fixed_schedule: Mapping[int, Mapping[str, int]] | None = None,
        distribution_max_rounds: int | None = None,
        distribution_deadline: float | None = None,
        distribution_schedule_sink: Callable[[dict[str, int]], None] | None = None,
        context_feature_transform: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        | None = None,
        context_feature_sink: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
        adaptive_visual_router: AdaptiveVisualRetentionClassifier | None = None,
        adaptive_visual_positions: torch.Tensor | Sequence[int] | None = None,
        static_visual_retention: float | None = None,
        retention_replay_sink: Callable[[torch.Tensor, torch.Tensor, dict[str, Any]], None]
        | None = None,
        retention_replay_metadata: Mapping[str, Any] | None = None,
        sequential_target_verify: bool = False,
    ) -> SpeculativeDecodeResult:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("DFlash inference currently supports batch size one")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if distribution_max_rounds is not None and distribution_max_rounds <= 0:
            raise ValueError("distribution_max_rounds must be positive")
        if sequential_target_verify and self.attention_selector is not None:
            raise ValueError("sequential verification does not support attention selectors")
        if adaptive_visual_router is not None and self.attention_selector is not None:
            raise ValueError(
                "adaptive visual retention and verify-attention selection cannot be combined"
            )
        if static_visual_retention is not None and self.attention_selector is not None:
            raise ValueError(
                "static visual retention and verify-attention selection cannot be combined"
            )
        if static_visual_retention is not None and float(static_visual_retention) not in RETENTION_LEVELS:
            raise ValueError(f"static_visual_retention must be one of {RETENTION_LEVELS}")
        if retention_replay_sink is not None and adaptive_visual_router is not None:
            raise ValueError("retention replay collection cannot run with adaptive routing")
        if retention_replay_sink is not None and distribution_target_ids is None:
            raise ValueError(
                "retention replay requires a fixed target greedy token trajectory"
            )
        if (
            adaptive_visual_router is not None
            or static_visual_retention is not None
            or retention_replay_sink is not None
        ) and adaptive_visual_positions is None:
            raise ValueError("adaptive routing/replay requires original prompt visual positions")

        input_ids = input_ids.to(device=self.device, dtype=torch.long)
        prompt_length = int(input_ids.shape[1])
        distribution_capture = any(
            value is not None
            for value in (
                distribution_cut_keep_mask,
                distribution_target_ids,
                distribution_sink,
            )
        )
        if distribution_capture:
            if any(
                value is None
                for value in (
                    distribution_cut_keep_mask,
                    distribution_target_ids,
                    distribution_sink,
                )
            ):
                raise ValueError(
                    "distribution capture requires a cut keep mask, target IDs, "
                    "and a sink"
                )
            if prefill_target_hidden_transform is not None:
                raise ValueError(
                    "paired distribution capture requires unmodified target hidden states"
                )
            if prefill_target_context_keep_mask is not None:
                raise ValueError(
                    "paired distribution capture starts from the full condition; "
                    "pass the cut mask through distribution_cut_keep_mask"
                )
            if not hasattr(self.draft, "_compute_draft_logits"):
                raise TypeError("draft model does not expose raw DFlash block logits")
            distribution_cut_keep_mask = torch.as_tensor(
                distribution_cut_keep_mask,
                dtype=torch.bool,
                device=self.device,
            )
            if distribution_cut_keep_mask.ndim != 1 or distribution_cut_keep_mask.numel() != prompt_length:
                raise ValueError(
                    "distribution_cut_keep_mask must have shape "
                    f"[{prompt_length}]"
                )
            if not bool(distribution_cut_keep_mask.any()):
                raise ValueError("distribution_cut_keep_mask must keep prompt positions")
            distribution_target_ids = [int(value) for value in distribution_target_ids]
            if not distribution_target_ids:
                raise ValueError("distribution_target_ids must contain target greedy tokens")
            if len(distribution_target_ids) > max_new_tokens:
                raise ValueError(
                    "distribution_target_ids cannot exceed max_new_tokens"
                )
        if prefill_target_context_keep_mask is not None:
            if (
                prefill_target_context_keep_mask.ndim != 1
                or prefill_target_context_keep_mask.numel() != prompt_length
            ):
                raise ValueError(
                    "prefill_target_context_keep_mask must have shape "
                    f"[{prompt_length}]"
                )
            prefill_target_context_keep_mask = (
                prefill_target_context_keep_mask.to(device=self.device, dtype=torch.bool)
            )
            if not bool(prefill_target_context_keep_mask.any()):
                raise ValueError(
                    "prefill_target_context_keep_mask must keep at least one position"
                )
        cut_context = prefill_target_context_keep_mask is not None
        if self.attention_selector is not None and cut_context:
            raise ValueError(
                "verify-attention selectors currently require an uncompressed target context"
            )
        max_length = prompt_length + int(max_new_tokens)
        block_size = int(self.draft.block_size)
        mask_token_id = int(self.draft.mask_token_id)
        all_positions = self._extend_positions(position_ids, max_length + block_size)
        target_cache = _new_cache()
        draft_cache = None if cut_context else _new_cache()
        stop_ids = _as_stop_set(stop_token_ids)
        target_kwargs = _move_tensor_kwargs(dict(target_kwargs or {}), self.device)
        adaptive_visual_tensor: torch.Tensor | None = None
        if (
            adaptive_visual_router is not None
            or static_visual_retention is not None
            or retention_replay_sink is not None
        ):
            adaptive_visual_tensor = torch.as_tensor(
                adaptive_visual_positions,
                dtype=torch.long,
            ).detach().cpu()
            if adaptive_visual_tensor.ndim != 1:
                raise ValueError("adaptive_visual_positions must be one-dimensional")
            if torch.unique(adaptive_visual_tensor).numel() != adaptive_visual_tensor.numel():
                raise ValueError("adaptive_visual_positions must be unique")
            if not adaptive_visual_tensor.numel():
                raise ValueError("adaptive visual routing/replay requires visual tokens")
            if (
                int(adaptive_visual_tensor.min()) < 0
                or int(adaptive_visual_tensor.max()) >= prompt_length
            ):
                raise ValueError("adaptive_visual_positions are outside the original prompt")
        if (adaptive_visual_router is not None or static_visual_retention is not None) and cut_context:
            raise ValueError("adaptive visual routing expects the full target context cache")
        if retention_replay_sink is not None and prefill_target_context_keep_mask is not None:
            raise ValueError("retention replay must start from the full target context")
        if adaptive_visual_router is not None:
            adaptive_visual_router.to(device=self.draft_device, dtype=torch.float32).eval()

        def process_context_features(
            hidden: torch.Tensor,
            forward_kwargs: Mapping[str, Any],
            transform_length: int | None = None,
        ) -> torch.Tensor:
            positions = forward_kwargs.get("cache_position")
            if not torch.is_tensor(positions):
                raise RuntimeError("target context capture requires cache_position")
            positions = positions.reshape(-1).to(device=self.device, dtype=torch.long)
            if positions.numel() != hidden.shape[1]:
                raise RuntimeError(
                    "target context positions do not align with captured features: "
                    f"positions={positions.numel()}, hidden={hidden.shape[1]}"
                )
            if context_feature_sink is not None:
                context_feature_sink(hidden, positions)
            if context_feature_transform is None:
                return hidden
            count = hidden.shape[1] if transform_length is None else int(transform_length)
            if count < 0 or count > hidden.shape[1]:
                raise ValueError("context transform length is outside the captured query")
            transformed = hidden.clone()
            transformed[:, :count, :] = context_feature_transform(
                hidden[:, :count, :], positions[:count]
            )
            if transformed.shape != hidden.shape:
                raise ValueError(
                    "context_feature_transform must preserve the complete hidden shape"
                )
            return transformed

        output_ids = torch.full(
            (1, max_length + block_size),
            mask_token_id,
            dtype=torch.long,
            device=self.device,
        )
        output_ids[:, :prompt_length] = input_ids

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        started = _now(self.device)
        prefill_kwargs = dict(target_kwargs)
        prefill_kwargs.update(
            {
                "input_ids": input_ids,
                "position_ids": all_positions[..., :prompt_length],
                "past_key_values": target_cache,
                "cache_position": torch.arange(prompt_length, device=self.device),
                "use_cache": True,
                "logits_to_keep": 1,
                "return_dict": True,
            }
        )
        prefill_started = _now(self.device)
        target_output, target_hidden = self._target_forward_with_context(prefill_kwargs)
        target_visual_mask = self._last_context_visual_mask
        target_hidden = process_context_features(target_hidden, prefill_kwargs)
        prefill_s = _now(self.device) - prefill_started
        target_calls = 1
        if getattr(target_output, "past_key_values", None) is not None:
            target_cache = target_output.past_key_values
        target_embed = self.target.get_input_embeddings()
        target_embed_device = _module_device(target_embed, self.device)
        target_lm_head = getattr(self.target, "lm_head", None)
        if target_lm_head is None:
            target_lm_head = self.target.get_output_embeddings()
        target_lm_head_device = _module_device(target_lm_head, self.device)
        if prefill_target_hidden_transform is not None:
            transformed_hidden = prefill_target_hidden_transform(target_hidden)
            if (
                not torch.is_tensor(transformed_hidden)
                or transformed_hidden.ndim != 3
                or transformed_hidden.shape[0] != target_hidden.shape[0]
                or transformed_hidden.shape[-1] != target_hidden.shape[-1]
                or transformed_hidden.shape[1] <= 0
                or transformed_hidden.shape[1] > target_hidden.shape[1]
            ):
                raise ValueError(
                    "prefill_target_hidden_transform must return a non-empty tensor "
                    "with the same batch/feature dimensions and no longer sequence "
                    "dimension"
            )
            if target_visual_mask is not None:
                if transformed_hidden.shape[1] == target_visual_mask.shape[1]:
                    pass
                elif (
                    prefill_target_context_keep_mask is not None
                    and transformed_hidden.shape[1]
                    == int(prefill_target_context_keep_mask.sum().item())
                    and target_visual_mask.shape[1] == prompt_length
                ):
                    target_visual_mask = target_visual_mask[
                        :, prefill_target_context_keep_mask.to(target_visual_mask.device)
                    ]
                else:
                    raise ValueError(
                        "prefill transform changed sequence length without a matching "
                        "visual context keep mask"
                    )
            target_hidden = transformed_hidden
        if cut_context:
            keep_count = int(prefill_target_context_keep_mask.sum().item())
            if target_hidden.shape[1] == prompt_length:
                # The target hook returns one hidden vector per original
                # prompt position.  Compact the DFlash context only after any
                # optional value transform has been applied.
                target_hidden = target_hidden[
                    :, prefill_target_context_keep_mask.to(target_hidden.device), :
                ]
                if target_visual_mask is not None:
                    target_visual_mask = target_visual_mask[
                        :, prefill_target_context_keep_mask.to(target_visual_mask.device)
                    ]
            elif target_hidden.shape[1] != keep_count:
                raise ValueError(
                    "cut target hidden length must equal the number of kept "
                    f"context positions (hidden_shape={tuple(target_hidden.shape)}, "
                    f"keep_count={keep_count}, prompt_length={prompt_length})"
                )
            elif target_visual_mask is not None:
                if target_visual_mask.shape[1] == prompt_length:
                    target_visual_mask = target_visual_mask[
                        :, prefill_target_context_keep_mask.to(target_visual_mask.device)
                    ]
                elif target_visual_mask.shape[1] != keep_count:
                    raise ValueError(
                        "cut visual mask length must match the compact target context"
                    )
        cut_prompt_positions = (
            all_positions[..., :prompt_length][..., prefill_target_context_keep_mask].to(
                device=self.draft_device
            )
            if cut_context
            else None
        )
        paired_cut_prompt_hidden = None
        paired_cut_prompt_positions = None
        paired_cut_prompt_visual_mask = None
        paired_cut_generated_hidden: list[torch.Tensor] = []
        paired_cut_generated_visual_masks: list[torch.Tensor] = []
        retention_replay_hidden_history = (
            target_hidden if retention_replay_sink is not None else None
        )
        retention_replay_visual_mask_history = (
            target_visual_mask if retention_replay_sink is not None else None
        )
        retention_prefix_history = [-1, -1, -1]
        if distribution_capture:
            assert distribution_cut_keep_mask is not None
            paired_cut_prompt_hidden = target_hidden[
                :, distribution_cut_keep_mask.to(target_hidden.device), :
            ]
            if target_visual_mask is not None:
                paired_cut_prompt_visual_mask = target_visual_mask[
                    :, distribution_cut_keep_mask.to(target_visual_mask.device)
                ]
            paired_cut_prompt_positions = all_positions[
                ..., :prompt_length
            ][..., distribution_cut_keep_mask].to(device=self.draft_device)
        pending_anchor = (
            torch.tensor(
                [[distribution_target_ids[0]]], dtype=torch.long, device=self.device
            )
            if distribution_capture
            else target_output.logits[:, -1:, :].argmax(dim=-1).to(self.device)
        )
        output_ids[:, prompt_length : prompt_length + 1] = pending_anchor
        decode_started = _now(self.device)

        if max_new_tokens == 0 or int(pending_anchor.item()) in stop_ids:
            end_to_end_s = _now(self.device) - started
            decode_s = _now(self.device) - decode_started
            result = SpeculativeDecodeResult(
                output_ids=output_ids[:, :max_length],
                num_input_tokens=prompt_length,
                target_forward_calls=target_calls,
                prefill_s=prefill_s,
                decode_s=decode_s,
                end_to_end_s=end_to_end_s,
            )
            return self._finish_result(result, stop_ids)

        start = prompt_length
        rounds: list[dict[str, Any]] = []
        capture_base = dict(getattr(self, "attention_capture_base", {}) or {})
        prompt_keep = (
            torch.ones(prompt_length, dtype=torch.bool)
            if prefill_target_context_keep_mask is None
            else prefill_target_context_keep_mask.detach().to(device="cpu", dtype=torch.bool)
        )
        prompt_ids = input_ids[0].detach().cpu().tolist()
        prompt_key_entries = [
            (0, int(position), int(prompt_ids[position]), False)
            for position in torch.nonzero(prompt_keep, as_tuple=False).flatten().tolist()
        ]
        cached_key_entries: list[tuple[int, int, int, bool]] = []
        pending_target_key_entries = prompt_key_entries
        cut_target_key_entries = list(prompt_key_entries)
        draft_s = 0.0
        verify_s = 0.0
        selection_s = 0.0
        active_context_indices: torch.Tensor | None = None
        draft_attention_modules = [
            getattr(layer, "self_attn", None)
            for layer in getattr(self.draft, "layers", ())
        ]
        if (
            self.attention_selector is not None
            or adaptive_visual_router is not None
            or static_visual_retention is not None
        ):
            for attention in draft_attention_modules:
                if attention is not None:
                    attention.context_keep_indices = None
        decode_end = (
            prompt_length + len(distribution_target_ids)
            if distribution_capture
            else max_length
        )
        while start < decode_end:
            if distribution_deadline is not None and time.monotonic() >= distribution_deadline:
                raise TimeoutError("DFlash distribution replay reached its execution deadline")
            if (
                distribution_max_rounds is not None
                and len(rounds) >= distribution_max_rounds
            ):
                break
            block_output_ids = output_ids[:, start : start + block_size].clone()
            block_position_ids = all_positions[..., start : start + block_size]
            draft_started = _now(self.device)
            noise_embedding = target_embed(
                block_output_ids.to(device=target_embed_device)
            ).to(device=self.draft_device)
            if cut_context:
                draft_position_ids = torch.cat(
                    [
                        cut_prompt_positions,
                        all_positions[
                            ..., prompt_length : start + block_size
                        ].to(device=self.draft_device),
                    ],
                    dim=-1,
                )
                draft_past_key_values = None
                draft_use_cache = False
            else:
                draft_position_ids = all_positions[
                    ...,
                    _cache_length(draft_cache) : start + block_size,
                ].to(device=self.draft_device)
                draft_past_key_values = draft_cache
                draft_use_cache = True
            draft_context_length = (
                _cache_length(draft_cache) + int(target_hidden.shape[1])
                if not cut_context
                else int(target_hidden.shape[1])
            )
            adaptive_route: dict[str, Any] | None = None
            adaptive_router_s = 0.0
            block_selection_s = 0.0
            selected_for_draft = active_context_indices
            if adaptive_visual_router is not None:
                assert adaptive_visual_tensor is not None
                router_started = _now(self.draft_device)
                router_state = resolve_router_state(
                    target_hidden,
                    is_prompt_prefill=not rounds,
                    visual_positions=adaptive_visual_tensor,
                )
                side_features = build_router_side_features(
                    visual_token_count=int(adaptive_visual_tensor.numel()),
                    answer_position=start - prompt_length,
                    recent_prefix_lengths=retention_prefix_history,
                    block_size=block_size,
                    device=self.draft_device,
                    dtype=torch.float32,
                )
                retention_class, confidence, probabilities = predict_retention_class(
                    adaptive_visual_router,
                    router_state.to(device=self.draft_device, dtype=torch.float32),
                    side_features,
                )
                retention = RETENTION_LEVELS[retention_class]
                selected_for_draft = select_visual_context_indices(
                    context_length=draft_context_length,
                    visual_positions=adaptive_visual_tensor,
                    position_ids=all_positions[..., :draft_context_length],
                    retention=retention,
                ).to(device=self.draft_device)
                adaptive_router_s = _now(self.draft_device) - router_started
                selection_s += adaptive_router_s
                block_selection_s += adaptive_router_s
                adaptive_route = {
                    "method": "adaptive_visual_retention",
                    "retention_class": int(retention_class),
                    "retention_fraction": float(retention),
                    "visual_tokens_available": int(adaptive_visual_tensor.numel()),
                    "visual_tokens_retained": int(
                        math.ceil(retention * int(adaptive_visual_tensor.numel()))
                    ),
                    "router_confidence": float(confidence),
                    "router_probabilities": probabilities.detach().cpu().tolist(),
                    "router_s": float(adaptive_router_s),
                }
            elif static_visual_retention is not None:
                assert adaptive_visual_tensor is not None
                selection_started = _now(self.draft_device)
                selected_for_draft = select_visual_context_indices(
                    context_length=draft_context_length,
                    visual_positions=adaptive_visual_tensor,
                    position_ids=all_positions[..., :draft_context_length],
                    retention=float(static_visual_retention),
                ).to(device=self.draft_device)
                static_selection_s = _now(self.draft_device) - selection_started
                selection_s += static_selection_s
                block_selection_s += static_selection_s
                retention_class = RETENTION_LEVELS.index(float(static_visual_retention))
                adaptive_route = {
                    "method": "static_visual_retention",
                    "retention_class": int(retention_class),
                    "retention_fraction": float(static_visual_retention),
                    "visual_tokens_available": int(adaptive_visual_tensor.numel()),
                    "visual_tokens_retained": int(
                        math.ceil(
                            float(static_visual_retention)
                            * int(adaptive_visual_tensor.numel())
                        )
                    ),
                    "router_confidence": None,
                    "router_probabilities": None,
                    "router_s": 0.0,
                }
            retention_replay_feature: torch.Tensor | None = None
            retention_replay_side: torch.Tensor | None = None
            if retention_replay_sink is not None:
                assert adaptive_visual_tensor is not None
                assert retention_replay_hidden_history is not None
                if retention_replay_hidden_history.shape[1] != draft_context_length:
                    raise RuntimeError(
                        "retention replay hidden history does not align with the DFlash context: "
                        f"history={retention_replay_hidden_history.shape[1]}, "
                        f"context={draft_context_length}"
                    )
                retention_replay_feature = resolve_router_state(
                    retention_replay_hidden_history,
                    is_prompt_prefill=not rounds,
                    visual_positions=adaptive_visual_tensor,
                )
                retention_replay_side = build_router_side_features(
                    visual_token_count=int(adaptive_visual_tensor.numel()),
                    answer_position=start - prompt_length,
                    recent_prefix_lengths=retention_prefix_history,
                    block_size=block_size,
                    dtype=torch.float32,
                )
            answer_position_start = start - prompt_length
            query_token_ids = block_output_ids[0].detach().cpu().tolist()
            query_key_entries = [
                (3, answer_position_start + index, int(token_id), False)
                for index, token_id in enumerate(query_token_ids)
            ]
            current_target_entries = (
                cut_target_key_entries if cut_context else pending_target_key_entries
            )
            past_key_entries = [
                (2 if kind == 3 else kind, position, token_id, True)
                for kind, position, token_id, _cached in cached_key_entries
            ] if not cut_context else []
            attention_key_entries = (
                past_key_entries + list(current_target_entries) + query_key_entries
            )
            if capture_base:
                attention_metadata = {
                    **capture_base,
                    "round_index": len(rounds),
                    "answer_position_start": int(answer_position_start),
                    "query_answer_positions": torch.arange(
                        answer_position_start,
                        answer_position_start + len(query_token_ids),
                        dtype=torch.int32,
                    ),
                    "query_token_ids": torch.tensor(query_token_ids, dtype=torch.int32),
                    "key_map": {
                        "source_ids": torch.tensor(
                            [entry[0] for entry in attention_key_entries], dtype=torch.uint8
                        ),
                        "positions": torch.tensor(
                            [entry[1] for entry in attention_key_entries], dtype=torch.int32
                        ),
                        "token_ids": torch.tensor(
                            [entry[2] for entry in attention_key_entries], dtype=torch.int32
                        ),
                        "is_cached": torch.tensor(
                            [entry[3] for entry in attention_key_entries], dtype=torch.uint8
                        ),
                    },
                    "past_key_count": len(past_key_entries),
                    "target_hidden_key_count": len(current_target_entries),
                    "draft_query_key_count": len(query_key_entries),
                }
                for attention in draft_attention_modules:
                    if attention is not None:
                        attention._dflash_capture_metadata = attention_metadata
            if (
                self.attention_selector is not None
                or adaptive_visual_router is not None
                or static_visual_retention is not None
            ):
                for attention in draft_attention_modules:
                    if attention is not None:
                        attention.context_keep_indices = selected_for_draft
            try:
                draft_forward_kwargs = dict(
                    target_hidden=target_hidden,
                    noise_embedding=noise_embedding,
                    position_ids=draft_position_ids,
                    past_key_values=draft_past_key_values,
                    use_cache=draft_use_cache,
                    is_causal=False,
                )
                if target_visual_mask is not None:
                    draft_forward_kwargs["visual_token_mask"] = target_visual_mask
                draft_hidden = self.draft(**draft_forward_kwargs)
            finally:
                if (
                    self.attention_selector is not None
                    or adaptive_visual_router is not None
                    or static_visual_retention is not None
                ):
                    for attention in draft_attention_modules:
                        if attention is not None:
                            attention.context_keep_indices = None
                for attention in draft_attention_modules:
                    if attention is not None and hasattr(
                        attention, "_dflash_capture_metadata"
                    ):
                        delattr(attention, "_dflash_capture_metadata")
            if not cut_context:
                _crop_cache(draft_cache, start)
                cached_key_entries = attention_key_entries[:start]
            retention_candidate_predictions: dict[float, torch.Tensor] = {}
            retention_replay_forward_s: dict[str, float] = {}
            if distribution_capture:
                full_logits = self.draft._compute_draft_logits(
                    self.target,
                    draft_hidden.to(device=target_lm_head_device),
                    block_output_ids.to(device=target_lm_head_device),
                )
                del draft_hidden
                if retention_replay_sink is not None:
                    assert adaptive_visual_tensor is not None
                    assert retention_replay_hidden_history is not None
                    assert retention_replay_visual_mask_history is None or target_visual_mask is not None
                    assert retention_replay_feature is not None
                    assert retention_replay_side is not None
                    retention_candidate_predictions[1.0] = (
                        full_logits[0].argmax(dim=-1).detach().cpu()
                    )
                    replay_context_length = int(
                        retention_replay_hidden_history.shape[1]
                    )
                    for retention in RETENTION_LEVELS[:-1]:
                        selected_context = select_visual_context_indices(
                            context_length=replay_context_length,
                            visual_positions=adaptive_visual_tensor,
                            position_ids=all_positions[..., :replay_context_length],
                            retention=retention,
                        )
                        context_indices = selected_context.to(
                            device=self.draft_device, dtype=torch.long
                        )
                        candidate_hidden_context = retention_replay_hidden_history.index_select(
                            1, context_indices
                        )
                        candidate_context_positions = all_positions[
                            ..., :replay_context_length
                        ].to(device=self.draft_device).index_select(-1, context_indices)
                        candidate_context_visual_mask = (
                            retention_replay_visual_mask_history.index_select(
                                1,
                                context_indices.to(
                                    device=retention_replay_visual_mask_history.device
                                ),
                            )
                            if retention_replay_visual_mask_history is not None
                            else None
                        )
                        candidate_positions = torch.cat(
                            (
                                candidate_context_positions,
                                block_position_ids.to(device=self.draft_device),
                            ),
                            dim=-1,
                        )
                        candidate_started = _now(self.draft_device)
                        candidate_kwargs = dict(
                            target_hidden=candidate_hidden_context,
                            noise_embedding=noise_embedding,
                            position_ids=candidate_positions,
                            past_key_values=None,
                            use_cache=False,
                            is_causal=False,
                        )
                        if candidate_context_visual_mask is not None:
                            candidate_kwargs[
                                "visual_token_mask"
                            ] = candidate_context_visual_mask
                        candidate_hidden = self.draft(**candidate_kwargs)
                        candidate_logits = self.draft._compute_draft_logits(
                            self.target,
                            candidate_hidden.to(device=target_lm_head_device),
                            block_output_ids.to(device=target_lm_head_device),
                        )
                        retention_replay_forward_s[str(retention)] = (
                            _now(self.draft_device) - candidate_started
                        )
                        retention_candidate_predictions[retention] = (
                            candidate_logits[0].argmax(dim=-1).detach().cpu()
                        )
                        del candidate_hidden, candidate_logits, candidate_hidden_context
                assert paired_cut_prompt_hidden is not None
                assert paired_cut_prompt_positions is not None
                cut_context_parts = [paired_cut_prompt_hidden, *paired_cut_generated_hidden]
                cut_target_hidden = (
                    torch.cat(cut_context_parts, dim=1)
                    if len(cut_context_parts) > 1
                    else paired_cut_prompt_hidden
                )
                cut_positions = torch.cat(
                    [
                        paired_cut_prompt_positions,
                        all_positions[
                            ..., prompt_length : start + block_size
                        ].to(device=self.draft_device),
                    ],
                    dim=-1,
                )
                cut_visual_parts = [paired_cut_prompt_visual_mask]
                if paired_cut_prompt_visual_mask is not None:
                    cut_visual_parts.extend(paired_cut_generated_visual_masks)
                    cut_visual_mask = (
                        torch.cat(cut_visual_parts, dim=1)
                        if len(cut_visual_parts) > 1
                        else paired_cut_prompt_visual_mask
                    )
                else:
                    cut_visual_mask = None
                cut_draft_kwargs = dict(
                    target_hidden=cut_target_hidden,
                    noise_embedding=noise_embedding,
                    position_ids=cut_positions,
                    past_key_values=None,
                    use_cache=False,
                    is_causal=False,
                )
                if cut_visual_mask is not None:
                    cut_draft_kwargs["visual_token_mask"] = cut_visual_mask
                cut_draft_hidden = self.draft(**cut_draft_kwargs)
                cut_logits = self.draft._compute_draft_logits(
                    self.target,
                    cut_draft_hidden.to(device=target_lm_head_device),
                    block_output_ids.to(device=target_lm_head_device),
                )
                proposals = full_logits.argmax(dim=-1).to(device=self.device)
                proposal_position_start = start - prompt_length + 1
                valid_proposals = min(
                    int(full_logits.shape[1]),
                    max(0, len(distribution_target_ids) - proposal_position_start),
                )
                if valid_proposals:
                    distribution_sink(
                        full_logits[0, :valid_proposals],
                        cut_logits[0, :valid_proposals],
                        distribution_target_ids[
                            proposal_position_start : proposal_position_start + valid_proposals
                        ],
                        {
                            "round_index": len(rounds),
                            "proposal_position_start": proposal_position_start,
                            "anchor_position": start - prompt_length,
                            "anchor_token_id": int(block_output_ids[0, 0].item()),
                            "proposal_count": valid_proposals,
                            "block_size": block_size,
                            "mask_token_id": mask_token_id,
                        },
                    )
                verification_input_ids, accepted, replay_valid_proposals = (
                    _prepare_distribution_replay_inputs(
                        block_output_ids,
                        proposals,
                        distribution_target_ids,
                        answer_offset=start - prompt_length,
                        mask_token_id=mask_token_id,
                    )
                )
                if replay_valid_proposals != valid_proposals:
                    raise RuntimeError(
                        "fixed-trajectory proposal count disagrees with captured logits"
                    )
                if distribution_fixed_schedule is not None:
                    answer_offset = start - prompt_length
                    schedule_entry = distribution_fixed_schedule.get(answer_offset)
                    if schedule_entry is None:
                        raise RuntimeError(
                            "fixed block schedule has no entry for answer offset "
                            f"{answer_offset}"
                        )
                    expected_anchor = int(schedule_entry["anchor_token_id"])
                    actual_anchor = int(block_output_ids[0, 0].item())
                    if actual_anchor != expected_anchor:
                        raise RuntimeError(
                            "fixed block schedule anchor mismatch at answer offset "
                            f"{answer_offset}: expected={expected_anchor}, actual={actual_anchor}"
                        )
                    expected_proposals = int(schedule_entry["proposal_count"])
                    if valid_proposals != expected_proposals:
                        raise RuntimeError(
                            "fixed block schedule proposal count mismatch at answer offset "
                            f"{answer_offset}: expected={expected_proposals}, actual={valid_proposals}"
                        )
                    emitted_tokens = int(schedule_entry["emitted_tokens"])
                    if emitted_tokens < 1 or emitted_tokens > valid_proposals + 1:
                        raise RuntimeError(
                            "fixed block schedule emitted length is invalid at answer offset "
                            f"{answer_offset}: emitted={emitted_tokens}, proposals={valid_proposals}"
                        )
                    accepted = emitted_tokens - 1
                proposal_matches = torch.zeros_like(proposals, dtype=torch.bool)
                if valid_proposals:
                    expected_proposals = torch.as_tensor(
                        distribution_target_ids[
                            proposal_position_start : proposal_position_start
                            + valid_proposals
                        ],
                        dtype=proposals.dtype,
                        device=proposals.device,
                    )
                    proposal_matches[0, :valid_proposals] = (
                        proposals[0, :valid_proposals] == expected_proposals
                    )
                del full_logits, cut_logits, cut_draft_hidden, cut_target_hidden
            else:
                proposals = self.draft._sample_draft_tokens(
                    self.target,
                    draft_hidden.to(device=target_lm_head_device),
                    block_output_ids.to(device=target_lm_head_device),
                ).to(device=self.device)
                verification_input_ids = block_output_ids.clone()
                verification_input_ids[:, 1:] = proposals
            block_draft_s = _now(self.device) - draft_started - block_selection_s
            draft_s += block_draft_s

            verify_past_length = _cache_length(target_cache)
            verification_queries: dict[int, torch.Tensor] = {}
            verify_kwargs = {
                "input_ids": verification_input_ids,
                "position_ids": block_position_ids,
                "attention_mask": _verification_attention_mask(
                    target_kwargs.get("attention_mask"),
                    prompt_length=prompt_length,
                    generated_prefix_length=start - prompt_length,
                    query_length=block_output_ids.shape[1],
                    device=self.device,
                ),
                "past_key_values": target_cache,
                "cache_position": torch.arange(
                    start, start + block_output_ids.shape[1], device=self.device
                ),
                "use_cache": True,
                "return_dict": True,
            }
            verify_started = _now(self.device)
            transform_length = accepted + 1 if distribution_capture else None
            sequential_verify = (
                sequential_target_verify
                or (
                    (distribution_capture or retention_replay_sink is not None)
                    and self.attention_selector is None
                )
            )
            if sequential_verify:
                # Match the single-token target forwards used to construct the
                # greedy trajectory, including their numerical execution shape.
                token_logits = []
                token_hidden = []
                token_visual_masks = []
                for token_index in range(block_output_ids.shape[1]):
                    step_kwargs = dict(verify_kwargs)
                    step_kwargs["input_ids"] = verification_input_ids[:, token_index : token_index + 1]
                    step_kwargs["position_ids"] = block_position_ids[..., token_index : token_index + 1]
                    step_kwargs["cache_position"] = verify_kwargs["cache_position"][token_index : token_index + 1]
                    step_kwargs["attention_mask"] = verify_kwargs["attention_mask"][
                        :, : verify_past_length + token_index + 1
                    ]
                    step_kwargs["past_key_values"] = target_cache
                    self._last_context_visual_mask = None
                    target_output, step_hidden = self._target_forward_with_context(step_kwargs)
                    target_cache = target_output.past_key_values
                    token_logits.append(target_output.logits)
                    token_hidden.append(step_hidden)
                    if self._last_context_visual_mask is not None:
                        token_visual_masks.append(self._last_context_visual_mask)
                    if (
                        sequential_target_verify
                        and not distribution_capture
                        and token_index < proposals.shape[1]
                        and not torch.equal(
                            target_output.logits[:, -1, :].argmax(dim=-1),
                            proposals[:, token_index],
                        )
                    ):
                        break
                target_output.logits = torch.cat(token_logits, dim=1)
                new_target_hidden = torch.cat(token_hidden, dim=1)
                new_target_visual_mask = (
                    torch.cat(token_visual_masks, dim=1) if token_visual_masks else None
                )
            elif self.attention_selector is None:
                self._last_context_visual_mask = None
                target_output, new_target_hidden = self._target_forward_with_context(
                    verify_kwargs
                )
                new_target_visual_mask = self._last_context_visual_mask
            else:
                with _capture_target_verification_queries(
                    self.target,
                    [self.attention_mid_layer, self.attention_deep_layer],
                    device=self.device,
                ) as verification_queries:
                    self._last_context_visual_mask = None
                    target_output, new_target_hidden = self._target_forward_with_context(
                        verify_kwargs
                    )
                    new_target_visual_mask = self._last_context_visual_mask
            context_kwargs = verify_kwargs
            if sequential_verify and new_target_hidden.shape[1] != block_output_ids.shape[1]:
                context_kwargs = dict(verify_kwargs)
                context_kwargs["cache_position"] = verify_kwargs["cache_position"][
                    : new_target_hidden.shape[1]
                ]
            new_target_hidden = process_context_features(
                new_target_hidden,
                context_kwargs,
                transform_length=transform_length,
            )
            verify_s += _now(self.device) - verify_started
            target_calls += (
                len(token_logits)
                if sequential_verify
                else 1
            )
            if getattr(target_output, "past_key_values", None) is not None:
                target_cache = target_output.past_key_values
            posterior = target_output.logits.argmax(dim=-1).to(self.device)
            if not distribution_capture:
                checked_proposals = min(proposals.shape[1], posterior.shape[1])
                proposal_matches = (
                    verification_input_ids[:, 1 : checked_proposals + 1]
                    == posterior[:, :checked_proposals]
                )
                accepted = int(proposal_matches.cumprod(dim=1).sum(dim=1)[0].item())
            verifier_check_count = 0
            verifier_unused_tail_mismatch_count = 0
            verifier_first_unused_tail_mismatch_position = -1
            if distribution_capture and distribution_target_ids:
                answer_offset = start - prompt_length
                target_tokens_after_anchor = max(
                    0, len(distribution_target_ids) - answer_offset - 1
                )
                verifier_available = min(
                    int(posterior.shape[1]), target_tokens_after_anchor
                )
                # Only emitted tokens define the forced trajectory: accepted
                # proposals plus the target bonus. Predictions after the first
                # rejected proposal are speculative and do not advance output.
                verifier_check_count = min(accepted + 1, verifier_available)
                if verifier_available:
                    expected_target = torch.as_tensor(
                        distribution_target_ids[
                            answer_offset + 1 : answer_offset + 1 + verifier_available
                        ],
                        dtype=posterior.dtype,
                        device=posterior.device,
                    )
                    verifier_mismatch = posterior[0, :verifier_available] != expected_target
                    checked_mismatch = verifier_mismatch[:verifier_check_count]
                    if bool(checked_mismatch.any()):
                        mismatch = int(
                            torch.nonzero(checked_mismatch, as_tuple=False)[0, 0].item()
                        )
                        predicted = int(posterior[0, mismatch].item())
                        expected = int(expected_target[mismatch].item())
                        raise RuntimeError(
                            "emitted target trajectory disagrees with target verifier at "
                            f"answer position {answer_offset + 1 + mismatch}: "
                            f"anchor={answer_offset}, emitted_tokens={accepted + 1}, "
                            f"checked_tokens={verifier_check_count}, "
                            f"predicted={predicted}, expected={expected}"
                        )
                    unused_mismatches = verifier_mismatch[verifier_check_count:]
                    verifier_unused_tail_mismatch_count = int(unused_mismatches.sum().item())
                    if verifier_unused_tail_mismatch_count:
                        first_unused = int(
                            torch.nonzero(unused_mismatches, as_tuple=False)[0, 0].item()
                        )
                        verifier_first_unused_tail_mismatch_position = (
                            answer_offset + 1 + verifier_check_count + first_unused
                        )
            emitted = accepted + 1
            if distribution_capture and distribution_schedule_sink is not None:
                distribution_schedule_sink(
                    {
                        "answer_offset": int(start - prompt_length),
                        "anchor_token_id": int(block_output_ids[0, 0].item()),
                        "proposal_count": int(valid_proposals),
                        "emitted_tokens": int(emitted),
                        "verifier_checked_tokens": int(verifier_check_count),
                        "verifier_unused_tail_mismatch_count": int(
                            verifier_unused_tail_mismatch_count
                        ),
                        "verifier_first_unused_tail_mismatch_position": int(
                            verifier_first_unused_tail_mismatch_position
                        ),
                    }
                )
            proposal_position_start = start - prompt_length + 1
            if retention_replay_sink is not None:
                assert distribution_target_ids is not None
                assert adaptive_visual_tensor is not None
                assert retention_replay_feature is not None
                assert retention_replay_side is not None
                expected_ids = distribution_target_ids[
                    proposal_position_start : proposal_position_start + valid_proposals
                ]
                accepted_prefixes: dict[str, int] = {}
                for retention in RETENTION_LEVELS:
                    predictions = retention_candidate_predictions[retention][
                        :valid_proposals
                    ].tolist()
                    prefix = 0
                    for prediction, expected in zip(
                        predictions, expected_ids, strict=True
                    ):
                        if int(prediction) != int(expected):
                            break
                        prefix += 1
                    accepted_prefixes[str(retention)] = prefix
                replay_record = {
                    **dict(retention_replay_metadata or {}),
                    "record_type": "adaptive_visual_retention_block",
                    "visual_token_count": int(adaptive_visual_tensor.numel()),
                    "answer_position": int(start - prompt_length),
                    "recent_prefix_lengths": list(retention_prefix_history),
                    "accepted_prefix_by_retention": accepted_prefixes,
                    "target_proposal_token_ids": [int(value) for value in expected_ids],
                    "proposal_count": int(valid_proposals),
                    "anchor_position": int(start - prompt_length),
                    "anchor_token_id": int(block_output_ids[0, 0].item()),
                    "candidate_replay_forward_s": retention_replay_forward_s,
                }
                if valid_proposals > 0:
                    retention_replay_sink(
                        retention_replay_feature[0].detach().to(
                            device="cpu", dtype=torch.float32
                        ),
                        retention_replay_side[0].detach().to(
                            device="cpu", dtype=torch.float32
                        ),
                        replay_record,
                    )
            proposal_positions = list(
                range(proposal_position_start, proposal_position_start + proposals.shape[1])
            )
            output_ids[:, start : start + emitted] = verification_input_ids[:, :emitted]
            if distribution_capture:
                next_target_position = start - prompt_length + emitted
                if next_target_position < len(distribution_target_ids):
                    output_ids[:, start + emitted] = distribution_target_ids[
                        next_target_position
                    ]
            else:
                output_ids[:, start + emitted] = posterior[:, accepted]
            emitted_key_entries = [
                (
                    1,
                    answer_position_start + index,
                    int(verification_input_ids[0, index].item()),
                    False,
                )
                for index in range(emitted)
            ]
            draft_proposal_token_ids = proposals[0].detach().cpu().tolist()
            block_token_ids = verification_input_ids[0, :emitted].detach().cpu().tolist()
            next_anchor_token_id = (
                int(distribution_target_ids[start - prompt_length + emitted])
                if distribution_capture
                and start - prompt_length + emitted < len(distribution_target_ids)
                else int(posterior[0, accepted].item())
            )
            start += emitted
            _crop_cache(target_cache, start)
            new_target_hidden = new_target_hidden[:, :emitted, :]
            if new_target_visual_mask is not None:
                new_target_visual_mask = new_target_visual_mask[:, :emitted]
            if retention_replay_sink is not None:
                assert retention_replay_hidden_history is not None
                retention_replay_hidden_history = torch.cat(
                    (retention_replay_hidden_history, new_target_hidden), dim=1
                )
                if retention_replay_visual_mask_history is not None:
                    if new_target_visual_mask is None:
                        raise RuntimeError(
                            "modality-specific target capture lost its visual mask"
                        )
                    retention_replay_visual_mask_history = torch.cat(
                        (retention_replay_visual_mask_history, new_target_visual_mask),
                        dim=1,
                    )
            if cut_context:
                target_hidden = torch.cat([target_hidden, new_target_hidden], dim=1)
                if target_visual_mask is not None:
                    if new_target_visual_mask is None:
                        raise RuntimeError(
                            "modality-specific target capture lost its visual mask"
                        )
                    target_visual_mask = torch.cat(
                        [target_visual_mask, new_target_visual_mask], dim=1
                    )
                cut_target_key_entries.extend(emitted_key_entries)
            else:
                target_hidden = new_target_hidden
                target_visual_mask = new_target_visual_mask
                pending_target_key_entries = emitted_key_entries
            if distribution_capture:
                paired_cut_generated_hidden.append(new_target_hidden)
                if paired_cut_prompt_visual_mask is not None:
                    if new_target_visual_mask is None:
                        raise RuntimeError(
                            "modality-specific target capture lost its visual mask"
                        )
                    paired_cut_generated_visual_masks.append(new_target_visual_mask)
            selection_metadata = {
                "method": self.attention_selector
                or (adaptive_route["method"] if adaptive_route is not None else "dense"),
                "context_tokens_available": int(draft_context_length),
                "context_tokens_used": int(
                    selected_for_draft.numel()
                    if selected_for_draft is not None
                    else draft_context_length
                ),
                "dense_bootstrap": bool(
                    self.attention_selector is not None
                    and selected_for_draft is None
                ),
            }
            if adaptive_route is not None:
                selection_metadata.update(adaptive_route)
            if self.attention_selector is not None:
                selection_started = _now(self.device)
                query_count = accepted + 1
                layer18_attention = causal_mean_attention(
                    verification_queries[self.attention_mid_layer],
                    _target_cache_key_states(target_cache, self.attention_mid_layer),
                    past_length=verify_past_length,
                    query_count=query_count,
                )
                layer35_attention = causal_mean_attention(
                    verification_queries[self.attention_deep_layer],
                    _target_cache_key_states(target_cache, self.attention_deep_layer),
                    past_length=verify_past_length,
                    query_count=query_count,
                )
                token_scores = reduce_attention_scores(
                    self.attention_selector,
                    layer18_attention,
                    layer35_attention,
                )[0]
                active_context_indices = select_top_context_indices(
                    token_scores,
                    self.context_budget,
                ).to(device=self.draft_device)
                attention_selection_s = _now(self.device) - selection_started
                selection_s += attention_selection_s
                block_selection_s += attention_selection_s
                selection_metadata["next_context_tokens_selected"] = int(
                    active_context_indices.numel()
                )
                selection_metadata["next_context_budget"] = self.context_budget
            if adaptive_visual_router is not None or retention_replay_sink is not None:
                retention_prefix_history = [
                    *retention_prefix_history[1:], int(accepted)
                ]
            stop_hit = any(
                int(token_id) in stop_ids
                for token_id in output_ids[0, prompt_length : min(start + 1, max_length)].tolist()
            )
            rounds.append(
                {
                    "proposal_count": int(proposals.shape[1]),
                    "matched_proposals": accepted,
                    "effective_emitted_tokens": emitted,
                    # Position 0 is the target-generated anchor already
                    # present before the first speculative block.  Proposal
                    # positions therefore start at answer position 1.
                    "answer_position_start": int(proposal_position_start),
                    "proposal_positions": proposal_positions,
                    "accepted_proposal_positions": proposal_positions[:accepted],
                    "draft_proposal_token_ids": draft_proposal_token_ids,
                    "draft_proposal_text": self._decode_token_ids(
                        draft_proposal_token_ids
                    ),
                    "verification_target_token_ids": posterior[0]
                    .detach()
                    .cpu()
                    .tolist(),
                    "proposal_match_flags": proposal_matches[0]
                    .detach()
                    .cpu()
                    .tolist(),
                    "block_token_ids": block_token_ids,
                    "block_text": self._decode_token_ids(block_token_ids),
                    "next_anchor_token_id": next_anchor_token_id,
                    "next_anchor_text": self._decode_token_ids(
                        [next_anchor_token_id]
                    ),
                    "context_selection": selection_metadata,
                    "draft_s": float(block_draft_s),
                    "selection_s": float(block_selection_s),
                    "is_partial_block": int(proposals.shape[1]) < block_size - 1,
                    "is_terminal": bool(stop_hit or start >= max_length - 1),
                }
            )
            if stop_hit:
                break

        decode_s = _now(self.device) - decode_started
        end_to_end_s = _now(self.device) - started
        result = SpeculativeDecodeResult(
            output_ids=output_ids[:, :max_length],
            num_input_tokens=prompt_length,
            acceptance_rounds=rounds,
            target_forward_calls=target_calls,
            prefill_s=prefill_s,
            draft_s=draft_s,
            verify_s=verify_s,
            selection_s=selection_s,
            decode_s=decode_s,
            end_to_end_s=end_to_end_s,
        )
        return self._finish_result(result, stop_ids)

    def _finish_result(
        self,
        result: SpeculativeDecodeResult,
        stop_token_ids: set[int] | None = None,
    ) -> SpeculativeDecodeResult:
        if self.device.type == "cuda":
            result.peak_memory_bytes = int(torch.cuda.max_memory_allocated(self.device))
        result.output_ids = result.output_ids[
            :, result.output_ids[0] != int(self.draft.mask_token_id)
        ]
        if stop_token_ids:
            generated = result.output_ids[0, result.num_input_tokens :]
            stop_positions = torch.where(
                torch.isin(
                    generated,
                    torch.tensor(sorted(stop_token_ids), device=generated.device),
                )
            )[0]
            if stop_positions.numel() > 0:
                result.output_ids = result.output_ids[
                    :, : result.num_input_tokens + int(stop_positions[0].item()) + 1
                ]
        return result


def _new_cache() -> Any:
    from transformers import DynamicCache

    return DynamicCache()


def load_manifest_records(manifest: str | Path) -> list[dict[str, Any]]:
    """Load all JSONL records and reject malformed non-object entries."""

    path = Path(manifest).expanduser().resolve(strict=True)
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record_index = len(records)
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(
                f"manifest record {record_index} must contain a JSON object"
            )
        records.append(record)
    return records


def load_manifest_sample(manifest: str | Path, sample_index: int) -> dict[str, Any]:
    """Load one JSONL record by zero-based index with a useful bounds error."""

    if sample_index < 0:
        raise IndexError(f"sample-index {sample_index} must be non-negative")
    records = load_manifest_records(manifest)
    try:
        return records[sample_index]
    except IndexError as exc:
        path = Path(manifest).expanduser().resolve()
        raise IndexError(f"sample-index {sample_index} is outside manifest {path}") from exc


def _with_video_suffix(path: Path) -> list[Path]:
    if path.suffix:
        return [path, path.with_suffix(".mp4"), path.with_suffix(".mkv")]
    return [path.with_suffix(suffix) for suffix in (".mp4", ".mkv", ".mov", ".avi")]


def resolve_video_path(record: dict[str, Any], video_root: str | Path) -> Path:
    """Resolve common VideoDetailCaption path/name fields to a local video."""

    root = Path(video_root).expanduser().resolve(strict=True)
    candidates: list[Path] = []
    for key in ("video_path", "path", "video_file", "local_video_path"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            raw = Path(value)
            candidates.extend(_with_video_suffix(raw if raw.is_absolute() else root / raw))

    for key in ("video_name", "video", "video_id", "id"):
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        name = Path(value)
        for base in (root, root / "Test_Videos", root / "test_videos"):
            candidates.extend(_with_video_suffix(base / name))

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    shown = ", ".join(str(path) for path in candidates[:8]) or "<no video field>"
    raise FileNotFoundError(f"Video not found; tried: {shown}")


def score_caption(prediction: str, reference: str) -> dict[str, float]:
    """Return dependency-light caption overlap metrics."""

    return {
        key: float(value) for key, value in score_pair(prediction, reference).items()
    }


def build_mvbench_prompt(record: dict[str, Any]) -> str:
    """Build the canonical local MVBench multiple-choice prompt."""

    question = str(record.get("question") or "").strip()
    candidates = list(record.get("candidates") or [])
    if not question:
        raise ValueError("MVBench record must contain a question")
    if not candidates:
        raise ValueError("MVBench record must contain candidates")
    if len(candidates) > len(string.ascii_uppercase):
        raise ValueError("MVBench record has too many candidates")
    options = "".join(
        f"({string.ascii_uppercase[index]}) {candidate}\n"
        for index, candidate in enumerate(candidates)
    )
    return f"Question:{question}\nOption:\n{options}Only give the best option.\n"


def score_mvbench_prediction(
    record: dict[str, Any], prediction: str
) -> dict[str, Any]:
    """Score an MVBench answer by its option letter."""

    candidates = list(record.get("candidates") or [])
    answer = record.get("answer")
    target_option = next(
        (
            string.ascii_uppercase[index]
            for index, candidate in enumerate(candidates)
            if candidate == answer
        ),
        None,
    )
    text = str(prediction).strip()
    match = re.match(r"^\s*([A-E])\.\s*.+$", text, re.IGNORECASE)
    if match is None:
        match = re.search(r"\b([A-E])\b", text, re.IGNORECASE)
    predicted_option = match.group(1).upper() if match else None
    return {
        "correct": bool(target_option and target_option == predicted_option),
        "target_option": target_option,
        "predicted_option": predicted_option,
    }


def resolve_dataset_format(record: dict[str, Any], requested: str) -> str:
    """Resolve an explicit or manifest-inferred dataset format."""

    if requested not in {"auto", "vdc", "mvbench"}:
        raise ValueError(f"unsupported dataset format: {requested}")
    if requested != "auto":
        return requested
    if isinstance(record.get("candidates"), list) and "answer" in record:
        return "mvbench"
    return "vdc"


_TIMING_KEYS = (
    "prefill_s",
    "draft_s",
    "verify_s",
    "decode_s",
    "end_to_end_s",
    "tokens_per_second",
    "checkpoint_load_s",
    "target_prefill_s",
    "target_decode_s",
    "target_greedy_s",
    "speedup_vs_target",
)
_METRIC_KEYS = (
    "exact_match",
    "bleu1",
    "bleu2",
    "bleu3",
    "bleu4",
    "bleu",
    "rouge_l",
    "coverage",
    "unigram_precision",
    "unigram_recall",
    "unigram_f1",
)


def _bounded_metric(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and 0.0 <= number <= 1.0


def _finite_nonnegative(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value)) and value >= 0


def validate_report_success(report: dict[str, Any]) -> bool:
    """Return whether a comparison report meets the lossless smoke gate."""

    baseline = report.get("target_baseline")
    checkpoints = report.get("checkpoints")
    if not isinstance(baseline, dict) or not str(baseline.get("prediction", "")).strip():
        return False
    if not isinstance(checkpoints, list) or len(checkpoints) != 2:
        return False
    for checkpoint in checkpoints:
        if not isinstance(checkpoint, dict):
            return False
        if checkpoint.get("status") != "ok":
            return False
        if checkpoint.get("outputs_match") is not True:
            return False
        if not str(checkpoint.get("prediction", "")).strip():
            return False
        metrics = checkpoint.get("text_metrics")
        timing = checkpoint.get("timing")
        speedup = checkpoint.get("speedup")
        acceptance = checkpoint.get("acceptance")
        if (
            not isinstance(metrics, dict)
            or not isinstance(timing, dict)
            or not isinstance(speedup, dict)
            or not isinstance(acceptance, dict)
        ):
            return False
        if any(not _bounded_metric(metrics.get(key)) for key in _METRIC_KEYS):
            return False
        if any(not _finite_nonnegative(timing.get(key)) for key in _TIMING_KEYS):
            return False
        if any(
            not _finite_nonnegative(speedup.get(key)) for key in ("esr", "dsr")
        ):
            return False
        for key in ("tau", "tau_proposal", "tau_effective"):
            value = acceptance.get(key)
            if value is not None and not _finite_nonnegative(value):
                return False
    return True


__all__ = [
    "InstrumentedDFlashDecoder",
    "PreparedVideoPrompt",
    "SpeculativeDecodeResult",
    "build_batch_statistics",
    "build_mvbench_prompt",
    "build_mvbench_task_statistics",
    "build_visual_hidden_ablation",
    "capture_dflash_attention",
    "load_manifest_records",
    "load_manifest_sample",
    "resolve_video_path",
    "run_all_comparisons",
    "score_caption",
    "score_mvbench_prediction",
    "resolve_dataset_format",
    "summarize_dflash_attention",
    "validate_report_success",
    "write_vdc50_report",
    "write_mvbench_report",
]


DEFAULT_TARGET_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_DRAFT_CONFIG = (
    workspace_path("src", "train_Dflash_SpecForge", "configs", "qwen2.5-vl-3b-dflash.json")
)
DEFAULT_CHECKPOINTS = (
    workspace_path("dataset", "qwen25vl-3b-dflash-20e-llava68k-latest"),
    workspace_path("dataset", "qwen25vl-3b-dflash-20e-sharegpt68k-latest"),
)
DEFAULT_MANIFEST = workspace_path("dataset", "VideoDetailCaption", "test.jsonl")
DEFAULT_VIDEO_ROOT = workspace_path("dataset", "VideoDetailCaption")
DEFAULT_OUTPUT = workspace_path("results", "infer", "qwen25vl_3b_dflash_vdc_sample0.json")


@dataclass(frozen=True)
class PreparedVideoPrompt:
    record: dict[str, Any]
    video_path: Path
    inputs: dict[str, Any]
    position_ids: torch.Tensor
    target_kwargs: dict[str, Any]
    frame_counts: tuple[int, ...]
    video_grid_thw: tuple[tuple[int, int, int], ...]


def _ensure_specforge_importable() -> None:
    specforge_root = Path(__file__).resolve().parents[1] / "train_Dflash_SpecForge"
    if str(specforge_root) not in sys.path:
        sys.path.insert(0, str(specforge_root))


def _resolve_dtype(value: str, device: torch.device) -> torch.dtype:
    if value == "no":
        return torch.float32
    if value == "fp16":
        return torch.float16
    if value == "bf16":
        return torch.bfloat16
    if value != "auto":
        raise ValueError(f"unsupported dtype: {value}")
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
        return torch.float16
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def _load_target(
    model_path: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    attention: str,
    device_map: str | dict[str, int] = "cuda",
    max_memory: str | dict[int, str] | None = None,
) -> tuple[Any, Any, float]:
    from transformers import AutoProcessor

    started = _now(device)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    resolved_device_map: str | dict[str, int] = device_map
    dispatch_managed = device_map != "cuda"
    if device_map == "model_parallel":
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        text_config = getattr(config, "text_config", config)
        layer_count = getattr(text_config, "num_hidden_layers", None)
        if layer_count is None:
            raise ValueError(
                "Qwen2.5-VL config does not expose text_config.num_hidden_layers"
            )
        resolved_device_map = build_qwen25vl_model_parallel_map(int(layer_count))

    load_kwargs: dict[str, Any] = {
        "low_cpu_mem_usage": True,
        "attn_implementation": attention,
        "trust_remote_code": True,
    }
    if dispatch_managed:
        load_kwargs["device_map"] = resolved_device_map
        parsed_max_memory = parse_max_memory(max_memory)
        if parsed_max_memory is not None:
            load_kwargs["max_memory"] = parsed_max_memory
    try:
        from transformers import AutoModelForImageTextToText

        model_cls = AutoModelForImageTextToText
    except ImportError:
        from transformers import AutoModelForVision2Seq as model_cls
    try:
        target = model_cls.from_pretrained(
            model_path,
            torch_dtype=dtype,
            **load_kwargs,
        )
    except (AttributeError, TypeError, ValueError):
        # A failed constructor may have materialized checkpoint tensors before
        # reporting an API incompatibility. Release those allocations before
        # trying the compatibility class, otherwise the retry can OOM.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            from transformers import AutoModelForVision2Seq as fallback_cls
        except ImportError:
            from transformers import AutoModelForCausalLM as fallback_cls
        target = fallback_cls.from_pretrained(
            model_path,
            torch_dtype=dtype,
            **load_kwargs,
        )
    if not dispatch_managed:
        target.to(device=device, dtype=dtype)
    target.eval()
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    return processor, target, _now(device) - started


def _compute_position_ids(target: Any, inputs: dict[str, Any]) -> torch.Tensor:
    kwargs = {
        key: inputs[key]
        for key in (
            "input_ids",
            "image_grid_thw",
            "video_grid_thw",
            "second_per_grid_ts",
            "attention_mask",
            "mm_token_type_ids",
        )
        if key in inputs
    }
    candidates = [
        target,
        getattr(target, "model", None),
        getattr(getattr(target, "model", None), "language_model", None),
    ]
    failures = []
    for candidate in candidates:
        if candidate is None:
            continue
        method = getattr(candidate, "get_rope_index", None)
        if method is None:
            continue
        try:
            positions = method(**kwargs)
            if isinstance(positions, tuple):
                positions = positions[0]
            if positions.ndim == 2:
                positions = positions.unsqueeze(0).expand(3, -1, -1)
            if positions.ndim == 3 and positions.shape[0] == 3:
                input_ids = inputs.get("input_ids")
                device = input_ids.device if torch.is_tensor(input_ids) else positions.device
                return positions.to(device=device, dtype=torch.long)
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            failures.append(f"{type(candidate).__name__}.get_rope_index: {exc}")
    detail = "; ".join(failures) or "no compatible get_rope_index API"
    raise RuntimeError(f"Unable to compute Qwen2.5-VL 3-axis M-RoPE positions: {detail}")


def prepare_video_prompt(
    processor: Any,
    target: Any,
    record: dict[str, Any],
    *,
    video_root: str | Path,
    device: torch.device,
    num_frames: int,
    video_min_pixels: int,
    video_max_pixels: int,
    video_reader: str,
    dataset_format: str = "auto",
) -> PreparedVideoPrompt:
    from src.train_VLM.video import prepare_qwen_messages

    video_path = resolve_video_path(record, video_root)
    resolved_format = resolve_dataset_format(record, dataset_format)
    if resolved_format == "mvbench":
        question = build_mvbench_prompt(record)
    else:
        question = str(
            record.get("question")
            or (
                "Please provide a detailed description of the video, focusing on the "
                "main subjects, their actions, and the background scenes."
            )
        ).strip()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": video_path.as_uri()},
                {"type": "text", "text": question},
            ],
        }
    ]
    inputs, metadata = prepare_qwen_messages(
        processor,
        messages,
        device=device,
        video_reader=video_reader,
        video_num_frames=num_frames,
        video_min_pixels=video_min_pixels,
        video_max_pixels=video_max_pixels,
    )
    input_ids = inputs.get("input_ids")
    if not torch.is_tensor(input_ids) or input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Qwen processor must return batch-size-one input_ids")
    attention_mask = inputs.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
        inputs["attention_mask"] = attention_mask
    position_ids = _compute_position_ids(target, inputs)
    target_kwargs = {
        key: value
        for key, value in inputs.items()
        if key not in {"input_ids", "position_ids"}
    }
    return PreparedVideoPrompt(
        record=record,
        video_path=video_path,
        inputs=inputs,
        position_ids=position_ids,
        target_kwargs=target_kwargs,
        frame_counts=metadata.frame_counts,
        video_grid_thw=metadata.video_grid_thw,
    )


def _sha256_tokens(token_ids: list[int]) -> str:
    digest = hashlib.sha256()
    for token_id in token_ids:
        digest.update(int(token_id).to_bytes(8, "big", signed=False))
    return digest.hexdigest()


def _decode_text(processor: Any, token_ids: torch.Tensor) -> str:
    return _decode_token_list(processor, token_ids.detach().cpu().tolist())


def _decode_token_list(processor: Any, token_ids: list[int]) -> str:
    tokenizer = getattr(processor, "tokenizer", processor)
    return tokenizer.decode(token_ids, skip_special_tokens=True).strip()


def _extend_position_ids(
    position_ids: torch.Tensor,
    total_length: int,
    device: torch.device,
) -> torch.Tensor:
    """Extend 2-D or Qwen M-RoPE position IDs for cached decoding."""

    position_ids = position_ids.to(device=device, dtype=torch.long)
    if total_length < position_ids.shape[-1]:
        raise ValueError("total_length cannot be shorter than position_ids")
    if position_ids.ndim == 2:
        if position_ids.shape[0] != 1:
            raise ValueError("2-D position_ids must have batch size one")
        starts = position_ids[:, -1:] + 1
        offsets = torch.arange(
            total_length - position_ids.shape[1], device=device
        ).view(1, -1)
        return torch.cat([position_ids, starts + offsets], dim=-1)
    if position_ids.ndim == 3 and position_ids.shape[0] == 3:
        if position_ids.shape[1] != 1:
            raise ValueError("3-D position_ids must have batch size one")
        starts = position_ids[:, :, -1:] + 1
        offsets = torch.arange(
            total_length - position_ids.shape[-1], device=device
        ).view(1, 1, -1)
        return torch.cat([position_ids, starts + offsets], dim=-1)
    raise ValueError(
        "position_ids must have shape [1, sequence] or [3, 1, sequence]"
    )


def _eos_token_ids(processor: Any, target: Any) -> list[int]:
    values = (
        getattr(processor.tokenizer, "eos_token_id", None),
        getattr(processor.tokenizer, "im_end_id", None),
        getattr(getattr(target, "generation_config", None), "eos_token_id", None),
    )
    result: set[int] = set()
    for value in values:
        if isinstance(value, (list, tuple, set)):
            result.update(int(item) for item in value)
        elif value is not None:
            result.add(int(value))
    return sorted(result)


def _target_greedy(
    target: Any,
    prompt: PreparedVideoPrompt,
    *,
    max_new_tokens: int,
    stop_token_ids: list[int] | None,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    input_ids = prompt.inputs["input_ids"].to(device=device, dtype=torch.long)
    prompt_length = int(input_ids.shape[1])
    all_position_ids = _extend_position_ids(
        prompt.position_ids,
        prompt_length + max_new_tokens,
        device,
    )
    stop_ids = _as_stop_set(stop_token_ids)
    target_cache = _new_cache()
    prefill_kwargs = dict(prompt.target_kwargs)
    # Keep video_grid_thw on the vision device: current Transformers derives
    # the vision rotary position IDs from this tensor before running the video
    # encoder. Moving it to CPU produces CPU position IDs for CUDA features.
    prefill_kwargs.update(
        {
            "input_ids": input_ids,
            "position_ids": all_position_ids[..., :prompt_length],
            "past_key_values": target_cache,
            "cache_position": torch.arange(prompt_length, device=device),
            "use_cache": True,
            "logits_to_keep": 1,
            "return_dict": True,
        }
    )

    started = _now(device)
    prefill_started = _now(device)
    with torch.inference_mode():
        try:
            target_output = target(**prefill_kwargs)
        except TypeError as exc:
            if "logits_to_keep" not in str(exc):
                raise
            prefill_kwargs.pop("logits_to_keep", None)
            target_output = target(**prefill_kwargs)
    prefill_s = _now(device) - prefill_started

    target_cache = getattr(target_output, "past_key_values", None)
    if target_cache is None:
        raise RuntimeError("Target model did not return a KV cache during prefill")

    output = input_ids.clone()
    decode_started = _now(device)
    if max_new_tokens > 0:
        next_token = target_output.logits[:, -1:, :].argmax(dim=-1)
        output = torch.cat([output, next_token], dim=1)
        stop_hit = int(next_token[0, 0].item()) in stop_ids
        while output.shape[1] - prompt_length < max_new_tokens and not stop_hit:
            cache_length = _cache_length(target_cache)
            if cache_length >= all_position_ids.shape[-1]:
                raise RuntimeError(
                    "Target KV cache exceeded the prepared position-id sequence"
                )
            step_kwargs = {
                "input_ids": output[:, -1:],
                "position_ids": all_position_ids[..., cache_length : cache_length + 1],
                "past_key_values": target_cache,
                "cache_position": torch.tensor([cache_length], device=device),
                "use_cache": True,
                "logits_to_keep": 1,
                "return_dict": True,
            }
            with torch.inference_mode():
                try:
                    target_output = target(**step_kwargs)
                except TypeError as exc:
                    if "logits_to_keep" not in str(exc):
                        raise
                    step_kwargs.pop("logits_to_keep", None)
                    target_output = target(**step_kwargs)
            target_cache = getattr(target_output, "past_key_values", None)
            if target_cache is None:
                raise RuntimeError("Target model did not return a KV cache during decode")
            next_token = target_output.logits[:, -1:, :].argmax(dim=-1)
            output = torch.cat([output, next_token], dim=1)
            stop_hit = int(next_token[0, 0].item()) in stop_ids
    decode_s = _now(device) - decode_started
    end_to_end_s = _now(device) - started
    new_tokens = output[:, prompt_length:]
    memory = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return output, {
        "num_output_tokens": int(new_tokens.shape[1]),
        "prefill_s": float(prefill_s),
        "decode_s": float(decode_s),
        "end_to_end_s": float(end_to_end_s),
        "tokens_per_second": int(new_tokens.shape[1]) / max(end_to_end_s, 1e-12),
        "peak_memory_bytes": memory,
    }


def _load_draft(
    checkpoint: str | Path,
    config_path: str | Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    return_state: bool = False,
):
    _ensure_specforge_importable()
    from specforge.export.checkpoint_io import materialize_draft, resolve_training_state

    started = _now(device)
    state = resolve_training_state(str(checkpoint))
    draft = materialize_draft(state, str(config_path))
    gc.collect()
    draft.to(device=device, dtype=dtype).eval()
    load_s = _now(device) - started
    if return_state:
        return draft, load_s, state
    del state
    return draft, load_s


def _checkpoint_result(
    *,
    label: str,
    checkpoint: str,
    reference: str,
    target_ids: torch.Tensor,
    speculative: SpeculativeDecodeResult,
    processor: Any,
    target_timing: dict[str, Any],
    load_s: float,
    task_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prompt_length = speculative.num_input_tokens
    target_new = target_ids[:, prompt_length:]
    speculative_new = speculative.output_ids[:, prompt_length:]
    target_tokens = target_new[0].detach().cpu().tolist()
    speculative_tokens = speculative_new[0].detach().cpu().tolist()
    outputs_match = target_tokens == speculative_tokens
    text = _decode_text(processor, speculative_new[0])
    metrics = speculative.as_dict()
    timing = dict(metrics.pop("timing"))
    timing.update(
        {
            "checkpoint_load_s": float(load_s),
            "target_prefill_s": float(target_timing["prefill_s"]),
            "target_decode_s": float(target_timing["decode_s"]),
            "target_greedy_s": float(target_timing["end_to_end_s"]),
            "speedup_vs_target": target_timing["end_to_end_s"]
            / max(timing["end_to_end_s"], 1e-12),
        }
    )
    esr = target_timing["end_to_end_s"] / max(timing["end_to_end_s"], 1e-12)
    dsr = target_timing["decode_s"] / max(timing["decode_s"], 1e-12)
    result = {
        "label": label,
        "checkpoint": checkpoint,
        "status": "ok" if outputs_match and text else "mismatch",
        "prediction": text,
        "outputs_match": outputs_match,
        "target_output_hash": _sha256_tokens(target_tokens),
        "speculative_output_hash": _sha256_tokens(speculative_tokens),
        "target_output_tokens": target_tokens,
        "speculative_output_tokens": speculative_tokens,
        "text_metrics": score_caption(text, reference),
        "timing": timing,
        "acceptance": {
            "rounds": metrics.pop("rounds"),
            "mean_accepted_proposals": metrics.pop("mean_accepted_proposals"),
            "mean_effective_emitted_tokens": metrics.pop("mean_effective_emitted_tokens"),
            "target_forward_calls": metrics.pop("target_forward_calls"),
            "acceptance_rounds": metrics.pop("acceptance_rounds"),
            "tau": metrics.pop("tau"),
            "tau_proposal": metrics.pop("tau_proposal"),
            "tau_effective": metrics.pop("tau_effective"),
        },
        "speedup": {"esr": float(esr), "dsr": float(dsr)},
        "num_output_tokens": metrics.pop("num_output_tokens"),
        "peak_memory_bytes": metrics.pop("peak_memory_bytes"),
    }
    if task_metrics is not None:
        result["task_metrics"] = task_metrics
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-model", default=DEFAULT_TARGET_MODEL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument(
        "--dataset-format",
        choices=("auto", "vdc", "mvbench"),
        default="auto",
        help="prompt/scoring contract; auto detects MVBench candidates",
    )
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="limit --all-samples mode to the first N manifest records (use 1 for smoke)",
    )
    parser.add_argument(
        "--all-samples",
        action="store_true",
        help="run every non-empty manifest record and write one report per sample",
    )
    parser.add_argument("--checkpoint", action="append", type=Path, default=None)
    parser.add_argument("--draft-config", type=Path, default=DEFAULT_DRAFT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace_path("results", "infer", "qwen25vl_3b_dflash_vdc50"),
        help="directory for per-sample reports in --all-samples mode",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip already completed per-sample reports in --all-samples mode",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16", "no"), default="auto")
    parser.add_argument("--target-attention", default="sdpa")
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--video-min-pixels", type=int, default=50176)
    parser.add_argument("--video-max-pixels", type=int, default=50176)
    # torchvision decodes the complete source video before sampling, which
    # can exceed host RAM for long 1080p MVBench clips.  Decord seeks only the
    # requested frames and is the safe default for inference batches.
    parser.add_argument("--video-reader", default="decord")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--visual-ablation-layers",
        nargs="+",
        type=int,
        default=None,
        help=(
            "target layer IDs whose visual-token hidden states are ablated "
            "before DFlash drafting; cut mode requires all selected IDs"
        ),
    )
    parser.add_argument(
        "--visual-ablation-mode",
        choices=("zero", "cut"),
        default="zero",
        help=(
            "visual hidden ablation operation: zero keeps sequence length and "
            "cuts values; cut removes visual positions from DFlash context"
        ),
    )
    parser.add_argument(
        "--adaptive-router-checkpoint",
        type=Path,
        default=None,
        help=(
            "optional five-level visual-retention router checkpoint; routes only "
            "DFlash context while target verification keeps the full video"
        ),
    )
    parser.add_argument(
        "--static-visual-retention",
        type=float,
        choices=RETENTION_LEVELS,
        default=None,
        help="force one retention level; useful for measuring per-level draft cost",
    )
    return parser


def _resolve_path_arguments(args: argparse.Namespace) -> argparse.Namespace:
    """Make all repository-relative inference paths independent of ``cwd``."""

    for name in (
        "manifest",
        "video_root",
        "draft_config",
        "output",
        "output_dir",
        "adaptive_router_checkpoint",
    ):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, resolve_workspace_path(value))
    checkpoints = getattr(args, "checkpoint", None)
    if checkpoints:
        args.checkpoint = [resolve_workspace_path(value) for value in checkpoints]
    return args


def run_comparison(args: argparse.Namespace) -> dict[str, Any]:
    _resolve_path_arguments(args)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this comparison on a GPU host")
    dtype = _resolve_dtype(args.dtype, device)
    checkpoints = tuple(args.checkpoint or DEFAULT_CHECKPOINTS)
    if len(checkpoints) != 2:
        raise ValueError("exactly two --checkpoint values are required")

    record = load_manifest_sample(args.manifest, args.sample_index)
    dataset_format = resolve_dataset_format(record, args.dataset_format)
    processor, target, target_load_s = _load_target(
        args.target_model,
        device=device,
        dtype=dtype,
        attention=args.target_attention,
    )
    prepare_started = _now(device)
    prompt = prepare_video_prompt(
        processor,
        target,
        record,
        video_root=args.video_root,
        device=device,
        num_frames=args.num_frames,
        video_min_pixels=args.video_min_pixels,
        video_max_pixels=args.video_max_pixels,
        video_reader=args.video_reader,
        dataset_format=dataset_format,
    )
    prepare_s = _now(device) - prepare_started
    target_output, target_timing = _target_greedy(
        target,
        prompt,
        max_new_tokens=args.max_new_tokens,
        stop_token_ids=_eos_token_ids(processor, target),
        device=device,
    )
    prompt_length = int(prompt.inputs["input_ids"].shape[1])
    target_prediction = _decode_text(processor, target_output[0, prompt_length:])
    reference = str(record.get("answer") or record.get("reference") or "")
    target_task_metrics = (
        score_mvbench_prediction(record, target_prediction)
        if dataset_format == "mvbench"
        else None
    )
    requested_ablation_layers = [
        int(layer_id)
        for layer_id in (getattr(args, "visual_ablation_layers", None) or [])
    ]
    requested_ablation_mode = str(
        getattr(args, "visual_ablation_mode", "zero")
    )
    adaptive_router_path = getattr(args, "adaptive_router_checkpoint", None)
    static_visual_retention = getattr(args, "static_visual_retention", None)
    if adaptive_router_path is not None and static_visual_retention is not None:
        raise ValueError("adaptive router and static visual retention cannot be combined")
    if (adaptive_router_path is not None or static_visual_retention is not None) and requested_ablation_layers:
        raise ValueError(
            "visual retention routing cannot be combined with visual hidden ablation"
        )
    adaptive_router = None
    adaptive_router_metadata: dict[str, Any] | None = None
    if adaptive_router_path is not None:
        adaptive_router, adaptive_router_metadata = load_router_checkpoint(
            adaptive_router_path,
            map_location="cpu",
        )
        expected_config_hash = (
            adaptive_router_metadata.get("model_provenance") or {}
        ).get("draft_config_sha256")
        actual_config_hash = hashlib.sha256(
            Path(args.draft_config).read_bytes()
        ).hexdigest()
        if expected_config_hash and expected_config_hash != actual_config_hash:
            raise ValueError(
                "router was trained for a different DFlash config than --draft-config"
            )
    report: dict[str, Any] = {
        "target_model": args.target_model,
        "draft_config": str(args.draft_config),
        "device": str(device),
        "dtype": str(dtype),
        "sample_index": args.sample_index,
        "sample_id": str(
            record.get("sample_id")
            or record.get("video_name")
            or record.get("id")
            or args.sample_index
        ),
        "task": str(record.get("task") or ""),
        "dataset_format": dataset_format,
        "video": str(prompt.video_path),
        "question": str(record.get("question") or ""),
        "reference": reference,
        "visual_ablation": {
            "enabled": bool(requested_ablation_layers),
            "mode": requested_ablation_mode,
            "requested_layer_ids": requested_ablation_layers,
        },
        "adaptive_visual_retention": {
            "enabled": adaptive_router is not None,
            "checkpoint": str(adaptive_router_path) if adaptive_router_path else None,
            "metadata": adaptive_router_metadata,
            "policy": "per_verified-prefix argmax over 0, 10, 25, 50, 100 percent",
        },
        "static_visual_retention": static_visual_retention,
        "preprocessing": {
            "num_frames": args.num_frames,
            "video_min_pixels": args.video_min_pixels,
            "video_max_pixels": args.video_max_pixels,
            "video_reader": args.video_reader,
            "frame_counts": list(prompt.frame_counts),
            "video_grid_thw": [list(row) for row in prompt.video_grid_thw],
        },
        "timing": {
            "target_load_s": float(target_load_s),
            "video_prepare_s": float(prepare_s),
        },
        "target_baseline": {
            "prediction": target_prediction,
            "output_tokens": target_output[0, prompt_length:].detach().cpu().tolist(),
            "output_hash": _sha256_tokens(
                target_output[0, prompt_length:].detach().cpu().tolist()
            ),
            "text_metrics": score_caption(target_prediction, reference),
            **target_timing,
        },
        "checkpoints": [],
    }
    if target_task_metrics is not None:
        report["target_baseline"]["task_metrics"] = target_task_metrics

    for checkpoint in checkpoints:
        checkpoint = Path(checkpoint)
        label = checkpoint.name
        try:
            draft, load_s = _load_draft(
                checkpoint,
                args.draft_config,
                device=device,
                dtype=dtype,
            )
            decoder = InstrumentedDFlashDecoder(
                target,
                draft,
                device=device,
                token_decoder=lambda token_ids: _decode_token_list(processor, token_ids),
            )
            visual_ablation = None
            visual_ablation_metadata = None
            visual_context_keep_mask = None
            if requested_ablation_layers:
                (
                    visual_ablation,
                    visual_ablation_metadata,
                ) = build_visual_hidden_ablation(
                    prompt.inputs["input_ids"],
                    target,
                    selected_layer_ids=_visual_ablation_layer_ids(draft),
                    removed_layer_ids=requested_ablation_layers,
                    mode=requested_ablation_mode,
                )
                if requested_ablation_mode == "cut":
                    visual_context_keep_mask = ~_visual_token_mask(
                        prompt.inputs["input_ids"], target
                    )
            speculative = decoder.decode(
                input_ids=prompt.inputs["input_ids"],
                position_ids=prompt.position_ids,
                target_kwargs=prompt.target_kwargs,
                max_new_tokens=args.max_new_tokens,
                stop_token_ids=_eos_token_ids(processor, target),
                prefill_target_hidden_transform=visual_ablation,
                prefill_target_context_keep_mask=visual_context_keep_mask,
                adaptive_visual_router=adaptive_router,
                adaptive_visual_positions=(
                    torch.nonzero(
                        _visual_token_mask(prompt.inputs["input_ids"], target),
                        as_tuple=False,
                    ).flatten()
                    if adaptive_router is not None or static_visual_retention is not None
                    else None
                ),
                static_visual_retention=static_visual_retention,
            )
            result = _checkpoint_result(
                label=label,
                checkpoint=str(checkpoint),
                reference=reference,
                target_ids=target_output,
                speculative=speculative,
                processor=processor,
                target_timing=target_timing,
                load_s=load_s,
                task_metrics=None,
            )
            if dataset_format == "mvbench":
                result["task_metrics"] = score_mvbench_prediction(
                    record, result["prediction"]
                )
            if visual_ablation_metadata is not None:
                result["visual_ablation"] = visual_ablation_metadata
            report["checkpoints"].append(result)
            del decoder, draft, speculative
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            report["checkpoints"].append(
                {
                    "label": label,
                    "checkpoint": str(checkpoint),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    report["success"] = validate_report_success(report)
    return report


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _bootstrap_interval(values: list[float], *, seed: int = 0) -> list[float]:
    if not values:
        return [0.0, 0.0]
    if len(values) == 1:
        return [values[0], values[0]]
    generator = random.Random(seed)
    means = []
    for _ in range(1000):
        sample = [values[generator.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    lower = means[int(0.025 * (len(means) - 1))]
    upper = means[int(0.975 * (len(means) - 1))]
    return [float(lower), float(upper)]


def _numeric_summary(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"n": 0}
    mean = sum(clean) / len(clean)
    variance = (
        sum((value - mean) ** 2 for value in clean) / (len(clean) - 1)
        if len(clean) > 1
        else 0.0
    )
    return {
        "n": len(clean),
        "mean": float(mean),
        "std": float(math.sqrt(variance)),
        "min": float(min(clean)),
        "max": float(max(clean)),
        "spread": float(max(clean) - min(clean)),
        "bootstrap_ci95": _bootstrap_interval(clean),
    }


def _collect_scalar_metrics(
    row: dict[str, Any],
    sections: tuple[str, ...],
    values: dict[str, list[float]],
) -> None:
    for section in sections:
        payload = row.get(section)
        if not isinstance(payload, dict):
            continue
        for key, value in payload.items():
            if isinstance(value, bool):
                numeric = float(value)
            elif isinstance(value, (int, float)) and math.isfinite(float(value)):
                numeric = float(value)
            else:
                continue
            values.setdefault(f"{section}.{key}", []).append(numeric)
    for key in ("num_output_tokens", "peak_memory_bytes"):
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.setdefault(key, []).append(float(value))


def build_batch_statistics(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate saved completed reports without filtering mismatch diagnostics."""

    completed = [
        report
        for report in reports
        if report.get("run_status", "completed") == "completed"
    ]
    groups: dict[str, dict[str, Any]] = {}

    target_values: dict[str, list[float]] = {}
    target_rows = []
    for report in completed:
        target = report.get("target_baseline")
        if isinstance(target, dict):
            target_rows.append(target)
            _collect_scalar_metrics(
                target, ("text_metrics", "timing", "task_metrics"), target_values
            )
    groups["target_baseline"] = {
        "sample_count": len(target_rows),
        "metrics": {
            name: _numeric_summary(target_values[name])
            for name in sorted(target_values)
        },
    }

    checkpoint_rows: dict[str, list[dict[str, Any]]] = {}
    for report in completed:
        for checkpoint in report.get("checkpoints", []):
            if isinstance(checkpoint, dict) and checkpoint.get("label"):
                checkpoint_rows.setdefault(str(checkpoint["label"]), []).append(checkpoint)

    for label, rows in sorted(checkpoint_rows.items()):
        values: dict[str, list[float]] = {}
        for row in rows:
            _collect_scalar_metrics(
                row,
                ("text_metrics", "timing", "acceptance", "speedup", "task_metrics"),
                values,
            )
            if isinstance(row.get("outputs_match"), bool):
                values.setdefault("lossless_match", []).append(
                    float(row["outputs_match"])
                )
        lossless_count = sum(bool(row.get("outputs_match")) for row in rows)
        groups[label] = {
            "sample_count": len(rows),
            "lossless_count": lossless_count,
            "lossless_rate": lossless_count / len(rows) if rows else 0.0,
            "metrics": {
                name: _numeric_summary(values[name]) for name in sorted(values)
            },
        }

    return {
        "source_policy": "completed reports; mismatch rows retained for descriptive metrics",
        "completed_reports": len(completed),
        "groups": groups,
    }


def build_mvbench_task_statistics(
    reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate MVBench accuracy by task for paired reports."""

    by_task: dict[str, dict[str, Any]] = {}
    for report in reports:
        if report.get("dataset_format") != "mvbench":
            continue
        task = str(report.get("task") or "unknown")
        bucket = by_task.setdefault(
            task,
            {
                "target": [],
                "checkpoints": {},
            },
        )
        target_metrics = report.get("target_baseline", {}).get("task_metrics", {})
        if isinstance(target_metrics.get("correct"), bool):
            bucket["target"].append(float(target_metrics["correct"]))
        for checkpoint in report.get("checkpoints", []):
            if not isinstance(checkpoint, dict):
                continue
            label = str(checkpoint.get("label") or "")
            metrics = checkpoint.get("task_metrics", {})
            if label and isinstance(metrics.get("correct"), bool):
                bucket["checkpoints"].setdefault(label, []).append(
                    float(metrics["correct"])
                )

    def summarize(values: list[float]) -> dict[str, Any]:
        summary = _numeric_summary(values)
        summary["correct_count"] = int(sum(values))
        summary["sample_count"] = len(values)
        return summary

    result: dict[str, Any] = {}
    for task, payload in sorted(by_task.items()):
        result[task] = {
            "target": summarize(payload["target"]),
            "checkpoints": {
                label: summarize(values)
                for label, values in sorted(payload["checkpoints"].items())
            },
        }
    return result


def write_batch_statistics(output_dir: Path, statistics: dict[str, Any]) -> None:
    """Write aggregate metric JSON and a flat CSV for spreadsheet use."""

    _write_json_atomic(output_dir / "metrics.json", statistics)
    csv_path = output_dir / "metrics.csv"
    temporary = csv_path.with_suffix(csv_path.suffix + ".tmp")
    fieldnames = [
        "group",
        "metric",
        "n",
        "mean",
        "std",
        "min",
        "max",
        "spread",
        "bootstrap_ci95_low",
        "bootstrap_ci95_high",
    ]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for group, payload in statistics["groups"].items():
            for metric, summary in payload["metrics"].items():
                interval = summary.get("bootstrap_ci95", [None, None])
                writer.writerow(
                    {
                        "group": group,
                        "metric": metric,
                        "n": summary.get("n", 0),
                        "mean": summary.get("mean"),
                        "std": summary.get("std"),
                        "min": summary.get("min"),
                        "max": summary.get("max"),
                        "spread": summary.get("spread"),
                        "bootstrap_ci95_low": interval[0],
                        "bootstrap_ci95_high": interval[1],
                    }
                )
    temporary.replace(csv_path)


def write_vdc50_report(
    output_dir: Path,
    summary: dict[str, Any],
    reports: list[dict[str, Any]],
) -> Path:
    """Write a human-readable report for one complete VDC-50 run."""

    output_dir.mkdir(parents=True, exist_ok=True)
    first = next(
        (
            report
            for report in reports
            if report.get("run_status", "completed") == "completed"
        ),
        {},
    )
    preprocessing = first.get("preprocessing", {})
    statistics = summary.get("statistics", {})
    groups = statistics.get("groups", {})
    checkpoints = [
        str(item.get("label"))
        for item in first.get("checkpoints", [])
        if isinstance(item, dict) and item.get("label")
    ]

    def value(group: dict[str, Any], metric: str) -> str:
        payload = group.get("metrics", {}).get(metric)
        if not isinstance(payload, dict) or payload.get("n", 0) == 0:
            return "n/a"
        return f"{float(payload['mean']):.4f}"

    lines = [
        "# Qwen2.5-VL DFlash VDC-50 report",
        "",
        "This report is generated from the per-sample JSON reports. "
        "Mismatch rows remain in descriptive metric aggregates and are not "
        "silently treated as lossless evidence.",
        "",
        "## Run configuration",
        "",
        f"- Target model: `{first.get('target_model', 'n/a')}`",
        f"- Draft config: `{first.get('draft_config', 'n/a')}`",
        f"- Device/dtype: `{first.get('device', 'n/a')}` / `{first.get('dtype', 'n/a')}`",
        f"- Manifest: `{summary.get('manifest', 'n/a')}`",
        f"- Checkpoints: {', '.join(f'`{item}`' for item in checkpoints) or 'n/a'}",
        f"- num_frames: `{preprocessing.get('num_frames', 'n/a')}`",
        f"- video_min_pixels: `{preprocessing.get('video_min_pixels', 'n/a')}`",
        f"- video_max_pixels: `{preprocessing.get('video_max_pixels', 'n/a')}`",
        "",
        "## Coverage",
        "",
        f"- Total samples: **{summary.get('total_samples', 0)}**",
        f"- Completed: **{summary.get('completed_samples', 0)}**",
        f"- Runtime errors: **{summary.get('runtime_errors', 0)}**",
        f"- Lossless samples: **{summary.get('lossless_samples', 0)}**",
        f"- Mismatch samples: **{summary.get('mismatch_samples', 0)}**",
        "",
        "## Aggregate metrics",
        "",
        "Means are computed over completed rows; bootstrap intervals and "
        "per-metric N are in `metrics.json` and `metrics.csv`.",
        "",
        "| Group | N | Lossless rate | ROUGE-L | BLEU | tau | ESR | DSR | End-to-end s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group_name, group in groups.items():
        lines.append(
            "| "
            + " | ".join(
                [
                    group_name,
                    str(group.get("sample_count", 0)),
                    (
                        f"{float(group['lossless_rate']):.4f}"
                        if "lossless_rate" in group
                        else "n/a"
                    ),
                    value(group, "text_metrics.rouge_l"),
                    value(group, "text_metrics.bleu"),
                    value(group, "acceptance.tau"),
                    value(group, "speedup.esr"),
                    value(group, "speedup.dsr"),
                    value(group, "timing.end_to_end_s"),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Full metric keys:",
            "",
        ]
    )
    for group_name, group in groups.items():
        metric_names = ", ".join(
            f"`{name}`" for name in sorted(group.get("metrics", {}))
        )
        lines.append(f"- `{group_name}`: {metric_names or 'n/a'}")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `summary.json`: run coverage and embedded aggregate statistics.",
            "- `metrics.json`: structured aggregate statistics with bootstrap CI95.",
            "- `metrics.csv`: flat spreadsheet-ready aggregate table.",
            "- `sample_*.json`: detailed target/checkpoint reports.",
            "",
            "## Draft-round text fields",
            "",
            "Each newly generated checkpoint report stores `block_text`, "
            "`draft_proposal_text`, their token IDs, and `next_anchor_text` "
            "inside `acceptance.acceptance_rounds`. Existing reports created "
            "before this field was added cannot be retrofitted because proposal "
            "token IDs were not persisted.",
            "",
        ]
    )
    report_path = output_dir / "VDC50_REPORT.md"
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(report_path)
    return report_path


def write_mvbench_report(
    output_dir: Path,
    summary: dict[str, Any],
    reports: list[dict[str, Any]],
) -> Path:
    """Write a task-level MVBench accuracy and DFlash performance report."""

    first = next(
        (report for report in reports if report.get("run_status") == "completed"),
        {},
    )
    checkpoints = [
        str(item.get("label"))
        for item in first.get("checkpoints", [])
        if isinstance(item, dict) and item.get("label")
    ]
    task_statistics = summary.get("task_statistics", {})
    lines = [
        "# Qwen2.5-VL DFlash MVBench report",
        "",
        "This report uses the canonical MVBench multiple-choice prompt and "
        "scores option-letter accuracy. All metrics are computed over completed "
        "per-sample reports.",
        "",
        "## Run configuration",
        "",
        f"- Target model: `{first.get('target_model', 'n/a')}`",
        f"- Device/dtype: `{first.get('device', 'n/a')}` / `{first.get('dtype', 'n/a')}`",
        f"- Manifest: `{summary.get('manifest', 'n/a')}`",
        f"- Samples: **{summary.get('total_samples', 0)}**",
        f"- Checkpoints: {', '.join(f'`{item}`' for item in checkpoints) or 'n/a'}",
        "- Prompt: `Question + Option (A/B/C/D) + Only give the best option.`",
        "",
        "## Coverage",
        "",
        f"- Completed: **{summary.get('completed_samples', 0)}**",
        f"- Runtime errors: **{summary.get('runtime_errors', 0)}**",
        "",
        "## Accuracy by task",
        "",
        "| Task | N | Target | "
        + " | ".join(checkpoints)
        + " |",
        "|---|---:|---:|"
        + "---:|" * len(checkpoints),
    ]
    for task, payload in sorted(task_statistics.items()):
        row = [
            task,
            str(payload.get("target", {}).get("sample_count", 0)),
            f"{payload.get('target', {}).get('mean', 0.0):.4f}",
        ]
        row.extend(
            f"{payload.get('checkpoints', {}).get(label, {}).get('mean', 0.0):.4f}"
            for label in checkpoints
        )
        lines.append("| " + " | ".join(row) + " |")

    lines.extend(
        [
            "",
            "## Aggregate performance",
            "",
            "| Group | N | Lossless rate | Accuracy | tau | ESR | DSR | Tokens/s | End-to-end s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    groups = summary.get("statistics", {}).get("groups", {})
    for label, group in groups.items():
        metrics = group.get("metrics", {})
        accuracy = metrics.get("task_metrics.correct", {}).get("mean", "n/a")
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    str(group.get("sample_count", 0)),
                    f"{group.get('lossless_rate', 0.0):.4f}"
                    if "lossless_rate" in group
                    else "n/a",
                    f"{accuracy:.4f}" if isinstance(accuracy, (int, float)) else accuracy,
                    f"{metrics.get('acceptance.tau', {}).get('mean', 0.0):.4f}"
                    if "acceptance.tau" in metrics
                    else "n/a",
                    f"{metrics.get('speedup.esr', {}).get('mean', 0.0):.4f}"
                    if "speedup.esr" in metrics
                    else "n/a",
                    f"{metrics.get('speedup.dsr', {}).get('mean', 0.0):.4f}"
                    if "speedup.dsr" in metrics
                    else "n/a",
                    f"{metrics.get('timing.tokens_per_second', {}).get('mean', 0.0):.2f}"
                    if "timing.tokens_per_second" in metrics
                    else "n/a",
                    f"{metrics.get('timing.end_to_end_s', {}).get('mean', 0.0):.3f}"
                    if "timing.end_to_end_s" in metrics
                    else "n/a",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `summary.json`: coverage, task statistics, and aggregate metrics.",
            "- `metrics.json`: aggregate metrics with bootstrap intervals.",
            "- `metrics.csv`: flat metrics table.",
            "- `sample_*.json`: target/checkpoint output and option-level scores.",
            "",
        ]
    )
    report_path = output_dir / "MVBENCH_REPORT.md"
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(report_path)
    return report_path


def run_all_comparisons(args: argparse.Namespace) -> dict[str, Any]:
    """Run and persist every manifest sample, keeping mismatch diagnostics."""

    _resolve_path_arguments(args)
    records = load_manifest_records(args.manifest)
    if getattr(args, "limit", None) is not None:
        if args.limit < 0:
            raise ValueError("--limit must be non-negative")
        records = records[: args.limit]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    completed_reports: list[dict[str, Any]] = []

    for sample_index, record in enumerate(records):
        sample_id = str(
            record.get("sample_id")
            or record.get("video_name")
            or record.get("id")
            or sample_index
        )
        output_path = output_dir / f"sample_{sample_index:03d}.json"
        report: dict[str, Any] = {}
        if getattr(args, "resume", False) and output_path.is_file():
            try:
                candidate = json.loads(output_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                candidate = None
            if (
                isinstance(candidate, dict)
                and candidate.get("run_status") == "completed"
                and int(candidate.get("sample_index", -1)) == sample_index
            ):
                report = candidate
                print(
                    f"[batch] {sample_index + 1}/{len(records)} "
                    f"{sample_id} resumed from {output_path}"
                )

        if not report:
            sample_args = argparse.Namespace(**vars(args))
            sample_args.sample_index = sample_index
            try:
                report = dict(run_comparison(sample_args))
                report["run_status"] = "completed"
                report.setdefault("sample_index", sample_index)
                report.setdefault("sample_id", sample_id)
                print(
                    f"[batch] {sample_index + 1}/{len(records)} "
                    f"{sample_id} completed success={report.get('success')}"
                )
            except Exception as exc:
                report = {
                    "run_status": "error",
                    "sample_index": sample_index,
                    "sample_id": sample_id,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(
                    f"[batch] {sample_index + 1}/{len(records)} "
                    f"{sample_id} runtime_error={report['error']}"
                )
            _write_json_atomic(output_path, report)

        entries.append(
            {
                "sample_index": sample_index,
                "sample_id": sample_id,
                "path": str(output_path),
                "run_status": report.get("run_status", "error"),
                "success": bool(report.get("success", False)),
                "error": report.get("error"),
            }
        )
        if report.get("run_status") == "completed":
            completed_reports.append(report)

        # Each sample loads a fresh target and draft model.  The batch runner
        # must collect cyclic references and release cached CUDA blocks before
        # the next sample, otherwise long MVBench runs can be OOM-killed even
        # though the per-sample inference objects are out of scope.
        gc.collect()
        if str(getattr(args, "device", "")).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    completed = sum(item["run_status"] == "completed" for item in entries)
    lossless = sum(
        item["run_status"] == "completed" and item["success"] for item in entries
    )
    mismatches = sum(
        item["run_status"] == "completed" and not item["success"] for item in entries
    )
    runtime_errors = sum(item["run_status"] == "error" for item in entries)
    statistics = build_batch_statistics(completed_reports)
    task_statistics = build_mvbench_task_statistics(completed_reports)
    write_batch_statistics(output_dir, statistics)
    summary = {
        "manifest": str(Path(args.manifest).expanduser().resolve()),
        "output_dir": str(output_dir.resolve()),
        "total_samples": len(records),
        "completed_samples": completed,
        "lossless_samples": lossless,
        "mismatch_samples": mismatches,
        "runtime_errors": runtime_errors,
        "run_completed": completed == len(records) and runtime_errors == 0,
        "metric_statistics": str(output_dir / "metrics.json"),
        "metric_csv": str(output_dir / "metrics.csv"),
        "statistics": statistics,
        "task_statistics": task_statistics,
        "reports": entries,
    }
    report_path = (
        write_mvbench_report(output_dir, summary, completed_reports)
        if getattr(args, "dataset_format", "auto") == "mvbench"
        else write_vdc50_report(output_dir, summary, completed_reports)
    )
    summary["report_markdown"] = str(report_path)
    _write_json_atomic(output_dir / "summary.json", summary)
    print(
        f"[batch-summary] total={len(records)} completed={completed} "
        f"lossless={lossless} mismatches={mismatches} errors={runtime_errors}"
    )
    return summary


def _print_report(report: dict[str, Any]) -> None:
    print(f"[sample] {report['sample_id']} video={report['video']}")
    target = report["target_baseline"]
    print(f"[target] {target['prediction']}")
    target_metrics = target["text_metrics"]
    print(
        "target metrics: "
        f"exact={target_metrics['exact_match']:.3f} "
        f"rouge_l={target_metrics['rouge_l']:.3f} "
        f"bleu={target_metrics['bleu']:.3f} "
        f"coverage={target_metrics['coverage']:.3f}"
    )
    for result in report["checkpoints"]:
        print(f"\n[{result['label']}] status={result['status']}")
        if result["status"] == "error":
            print(f"error: {result['error']}")
            continue
        print(result["prediction"])
        timing = result["timing"]
        acceptance = result["acceptance"]
        tau = acceptance["tau"]
        tau_text = f"{tau:.2f}" if tau is not None else "n/a"
        print(
            "metrics: "
            f"match={result['outputs_match']} "
            f"rouge_l={result['text_metrics']['rouge_l']:.3f} "
            f"bleu={result['text_metrics']['bleu']:.3f} "
            f"tau={tau_text} "
            f"e2e={timing['end_to_end_s']:.3f}s "
            f"tok/s={timing['tokens_per_second']:.2f} "
            f"ESR={result['speedup']['esr']:.2f}x "
            f"DSR={result['speedup']['dsr']:.2f}x"
        )
    print(f"\n[success] {report['success']}")


def main(argv: list[str] | None = None) -> int:
    args = _resolve_path_arguments(build_parser().parse_args(argv))
    if args.all_samples:
        summary = run_all_comparisons(args)
        return 0 if summary["run_completed"] else 1
    report = run_comparison(args)
    _write_json_atomic(args.output, report)
    _print_report(report)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
