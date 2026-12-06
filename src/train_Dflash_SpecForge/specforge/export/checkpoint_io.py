# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Shared exporter plumbing: resolve a training checkpoint, materialize the draft."""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Any, Dict, Optional

import torch

STATE_FILE = "training_state.pt"
_DISABLE_LEGACY_ROPE_SCALING_ENV = "SPECFORGE_DISABLE_LEGACY_ROPE_SCALING"


def _env_flag_enabled(name: str) -> bool:
    value = os.environ.get(name)
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def apply_legacy_rope_scaling(output_dir: str) -> bool:
    """Keep modern and legacy RoPE scaling fields compatible in an export.

    Transformers 5 writes ``rope_parameters`` while older serving stacks read
    only ``rope_scaling`` and the top-level ``rope_theta``. Mirror non-default
    scaling representations and preserve the modern ``rope_theta`` for legacy
    readers. On by default; set
    ``SPECFORGE_DISABLE_LEGACY_ROPE_SCALING=1`` to skip. Returns whether the
    config was rewritten.
    """
    if _env_flag_enabled(_DISABLE_LEGACY_ROPE_SCALING_ENV):
        return False

    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)

    rope_parameters = config.get("rope_parameters")
    rope_scaling = config.get("rope_scaling")

    def rope_kind(payload):
        return (payload or {}).get("rope_type") or (payload or {}).get("type")

    changed = False
    if rope_parameters and "rope_theta" in rope_parameters:
        rope_theta = rope_parameters["rope_theta"]
        if config.get("rope_theta") != rope_theta:
            config["rope_theta"] = rope_theta
            changed = True

    if (
        rope_parameters
        and not rope_scaling
        and rope_kind(rope_parameters) not in (None, "default")
    ):
        config["rope_scaling"] = {
            key: value for key, value in rope_parameters.items() if key != "rope_theta"
        }
        changed = True
    elif (
        rope_scaling
        and not rope_parameters
        and rope_kind(rope_scaling) not in (None, "default")
    ):
        mirrored = dict(rope_scaling)
        if "rope_theta" in config:
            mirrored.setdefault("rope_theta", config["rope_theta"])
        config["rope_parameters"] = mirrored
        changed = True

    if not changed:
        return False

    temporary = f"{config_path}.{os.getpid()}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, config_path)
    return True


def resolve_training_state_path(checkpoint_path: str) -> str:
    """Resolve any supported checkpoint-shaped path to its state file.

    Accepts a ``training_state.pt`` file, a ``{run_id}-step{N}`` checkpoint
    directory, or a run ``output_dir`` (resolved through its run-scoped
    ``{run_id}-latest`` pointer — the CheckpointManager layout); a ``file://``
    URI of any of these (the ``Checkpoint.checkpoint_uri`` form) also works.
    """
    path = checkpoint_path
    if path.startswith("file://"):
        path = path[len("file://") :]
    if os.path.isfile(path):
        return os.path.realpath(path)
    state_file = os.path.join(path, STATE_FILE)
    if os.path.isfile(state_file):
        return os.path.realpath(state_file)
    latest = [
        link
        for link in sorted(glob.glob(os.path.join(path, "*-latest")))
        if os.path.isfile(os.path.join(os.path.realpath(link), STATE_FILE))
    ]
    if len(latest) > 1:
        raise ValueError(
            f"{checkpoint_path!r} holds several runs "
            f"({[os.path.basename(p) for p in latest]}); pass the "
            f"{{run_id}}-step{{N}} checkpoint directory explicitly"
        )
    if latest:
        return os.path.realpath(os.path.join(os.path.realpath(latest[0]), STATE_FILE))
    # no `{run_id}-latest` pointer (e.g. symlink-free filesystem): fall back to
    # the highest step directory, mirroring CheckpointManager.latest_dir().
    steps = []
    for cand in glob.glob(os.path.join(path, "*-step*")):
        m = re.search(r"-step(\d+)$", os.path.basename(cand))
        if m and os.path.isfile(os.path.join(cand, STATE_FILE)):
            steps.append((int(m.group(1)), cand))
    if steps:
        best = max(steps)[1]
        return os.path.realpath(os.path.join(best, STATE_FILE))
    raise FileNotFoundError(
        f"{checkpoint_path!r} is not a training_state.pt, a checkpoint directory, "
        f"or an output_dir with a '{{run_id}}-latest' pointer / step directories"
    )


def resolve_training_state(checkpoint_path: str) -> Dict[str, Any]:
    """Load runtime state using the same resolution exposed for fingerprints."""

    state_path = resolve_training_state_path(checkpoint_path)
    return torch.load(state_path, map_location="cpu", weights_only=False)


def materialize_draft(
    state: Dict[str, Any],
    draft_config_path: str,
    *,
    vocab_mapping_path: Optional[str] = None,
    target_model_path: Optional[str] = None,
    target_model_revision: Optional[str] = None,
):
    """Build the draft model and load the checkpoint's draft weights into it.

    Validates the state dict against the architecture: unexpected keys fail, and
    the only tolerated missing keys are the embeddings (excluded from draft
    checkpoints by design — serving loads them from the target). Legacy
    ``t2d``/``d2t`` buffers are tolerated only when ``vocab_mapping_path`` is
    supplied to restore them.
    """
    from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig

    draft_config = AutoDraftModelConfig.from_file(draft_config_path)
    method_config = getattr(draft_config, "dflash_config", None) or {}
    if (
        isinstance(method_config, dict)
        and method_config.get("conditioning_type") == "modality_specific"
    ):
        metadata = state.get("dflash_hidden_state_metadata")
        if not isinstance(metadata, dict):
            raise ValueError(
                "Sparrow checkpoint has no modality-specific hidden-state metadata"
            )
        expected_metadata = {
            "conditioning_type": "modality_specific",
            "projector_type": method_config.get("projector_type"),
            "target_layer_ids": list(method_config.get("text_target_layer_ids", ())),
            "text_target_layer_ids": list(method_config.get("text_target_layer_ids", ())),
            "visual_target_layer_ids": list(
                method_config.get("visual_target_layer_ids", ())
            ),
            "feature_layout": "modality_specific_token_packed_v1",
        }
        for key, expected in expected_metadata.items():
            saved = metadata.get(key)
            if isinstance(saved, tuple):
                saved = list(saved)
            if saved != expected:
                raise ValueError(
                    "Sparrow checkpoint hidden-state metadata mismatch for "
                    f"{key}: checkpoint={saved!r}, config={expected!r}"
                )
        expected_block_size = getattr(draft_config, "block_size", None)
        if state.get("dflash_block_size") != expected_block_size:
            raise ValueError(
                "Sparrow checkpoint DFlash block_size mismatch: "
                f"checkpoint={state.get('dflash_block_size')!r}, "
                f"config={expected_block_size!r}"
            )
        if target_model_revision is not None:
            saved_revision = metadata.get("target_model_revision")
            if saved_revision != target_model_revision:
                raise ValueError(
                    "Sparrow checkpoint target_model_revision mismatch: "
                    f"checkpoint={saved_revision!r}, target={target_model_revision!r}"
                )
            try:
                saved_provenance = dict(
                    state.get("specforge_model_provenance") or ()
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Sparrow checkpoint does not record target model provenance"
                ) from exc
            if saved_provenance.get("target_revision") != target_model_revision:
                raise ValueError(
                    "Sparrow checkpoint model provenance target revision mismatch: "
                    f"checkpoint={saved_provenance.get('target_revision')!r}, "
                    f"target={target_model_revision!r}"
                )
        if target_model_path is not None:
            from specforge.training.provenance import (
                model_source_identities_compatible,
                model_source_identity,
            )

            try:
                saved_provenance = dict(
                    state.get("specforge_model_provenance") or ()
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Sparrow checkpoint does not record target model provenance"
                ) from exc
            expected_identity = model_source_identity(target_model_path)
            if not model_source_identities_compatible(
                saved_provenance.get("target_model"), expected_identity
            ):
                raise ValueError(
                    "Sparrow checkpoint target model identity mismatch: "
                    f"checkpoint={saved_provenance.get('target_model')!r}, "
                    f"target={expected_identity!r}"
                )
    model = AutoDraftModel.from_config(draft_config, torch_dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict(state["draft_state_dict"], strict=False)
    if unexpected:
        raise ValueError(
            f"checkpoint carries weights the {type(model).__name__} architecture "
            f"does not have: {sorted(unexpected)}"
        )
    tolerated = {"t2d", "d2t"} if vocab_mapping_path else set()
    non_embed_missing = [
        key for key in missing if "embed" not in key.lower() and key not in tolerated
    ]
    if non_embed_missing:
        raise ValueError(
            f"checkpoint is missing non-embedding draft weights: "
            f"{sorted(non_embed_missing)}"
        )
    if vocab_mapping_path:
        # Refresh current checkpoints and restore legacy checkpoints that predate
        # the mapping buffers.
        model.load_vocab_mapping(vocab_mapping_path)
    return model


__all__ = [
    "apply_legacy_rope_scaling",
    "resolve_training_state",
    "resolve_training_state_path",
    "materialize_draft",
    "STATE_FILE",
]
