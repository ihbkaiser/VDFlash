"""Precompute full-context DFlash teacher outputs for offline student training."""

from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil

import torch
import torch.distributed as dist

from .cache_visual10_selfdistill_features import _atomic_json, _atomic_torch_save, _sha256_file


CONTRACT = "teacher_cache_contract.json"
COMPLETE = "teacher_cache_complete.json"
CACHED_KEYS = ("cached_anchors", "cached_block_keep_mask", "cached_teacher_output",
               "cached_visual_keep_mask")


def source_stamp(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def cache_split(source, output, model, identity, *, device, rank=0, world_size=1):
    """Build one resumable cache shard; all ranks must call together."""
    from specforge.runtime.data_plane.offline_reader import list_feature_files
    from specforge.runtime.data_plane.feature_store import load_feature_file

    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("teacher cache and source must be separate directories")
    files = [Path(p) for p in list_feature_files(str(source))]
    if not files:
        raise ValueError(f"no feature files in {source}")
    relative = [p.relative_to(source).as_posix() for p in files]
    identity = {
        **identity, "schema": 2, "source": str(source), "files": relative,
        "source_contract_sha256": _sha256_file(source / "cache_contract.json")
        if (source / "cache_contract.json").is_file() else None,
        "source_metadata_sha256": _sha256_file(source / "hidden_state_metadata.json")
        if (source / "hidden_state_metadata.json").is_file() else None,
        "anchor_seed_policy": "sha256-relative-path-v1",
    }
    initialized = dist.is_available() and dist.is_initialized()
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("invalid teacher cache rank/world size")
    if world_size > 1 and not initialized:
        raise ValueError("distributed teacher cache requires an initialized process group")
    error = None
    if rank == 0:
        try:
            output.mkdir(parents=True, exist_ok=True)
            contract_path = output / CONTRACT
            if contract_path.exists():
                if json.loads(contract_path.read_text()) != identity:
                    raise ValueError("teacher cache contract differs; use a new output directory")
            else:
                if any(output.iterdir()):
                    raise ValueError("teacher cache directory is not empty")
                _atomic_json(contract_path, identity)
            (output / COMPLETE).unlink(missing_ok=True)
            metadata = source / "hidden_state_metadata.json"
            if metadata.is_file():
                shutil.copyfile(metadata, output / metadata.name)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    if initialized:
        status = [error]
        dist.broadcast_object_list(status, src=0)
        error = status[0]
    if error:
        raise RuntimeError(error)

    local_error = None
    try:
        for index in range(rank, len(files), world_size):
            path, rel = files[index], relative[index]
            target = output / rel
            sidecar = Path(str(target) + ".teacher")
            stamp = source_stamp(path)
            if sidecar.exists() and target.is_symlink() and target.resolve() == path:
                existing = torch.load(sidecar, map_location="cpu", weights_only=True)
                if existing.get("source_stamp") == stamp and all(k in existing for k in CACHED_KEYS):
                    continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                if not target.is_symlink() or target.resolve() != path:
                    raise ValueError(f"unexpected feature link {target}")
            else:
                target.symlink_to(path)
            raw = load_feature_file(str(path))
            # The seed is stable across shards, resumes and process counts.
            seed = int.from_bytes(hashlib.sha256(rel.encode()).digest()[:8], "big") % (2**63)
            torch.manual_seed(seed)
            if str(device).startswith("cuda"):
                torch.cuda.manual_seed(seed)
            ids = raw["input_ids"].reshape(1, -1).to(device=device, dtype=torch.long)
            states = raw["hidden_states"].reshape(1, ids.shape[1], -1).to(device=device)
            mask = raw["loss_mask"].reshape(1, -1).to(device=device)
            positions = raw["position_ids"].reshape(3, 1, -1).to(device=device, dtype=torch.long)
            cached = model.cache_teacher_outputs(ids, states, mask, positions)
            if source_stamp(path) != stamp:
                raise ValueError(f"source feature changed while caching: {path}")
            _atomic_torch_save({**{k: v.detach().cpu() for k, v in cached.items()},
                                "source_stamp": stamp}, sidecar)
    except Exception as exc:
        local_error = f"rank {rank}: {type(exc).__name__}: {exc}"
    errors = [local_error]
    if initialized:
        errors = [None] * world_size
        dist.all_gather_object(errors, local_error)
    errors = [e for e in errors if e]
    if errors:
        raise RuntimeError("teacher cache failed: " + "; ".join(errors))
    if rank == 0:
        _atomic_json(output / COMPLETE, {"count": len(files)})
    if initialized:
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--draft-config", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "validation"])
    parser.add_argument("--num-anchors", type=int, default=128)
    parser.add_argument("--attention-backend", default="flex_attention")
    parser.add_argument("--visual-retention", type=float, default=0.1)
    parser.add_argument("--visual-selector", choices=("prefix", "temporal_spatial"), default="temporal_spatial")
    args = parser.parse_args()
    from specforge.algorithms.common.dflash_self_distill import OnlineDFlashSelfDistillModel
    from specforge.modeling.auto import AutoDraftModel
    from specforge.modeling.target.target_utils import TargetEmbeddingsAndHead
    from specforge.training.model_loading import load_draft_config_source, warm_start_draft_model

    world_size, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("teacher caching requires a CUDA-capable PyTorch environment")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=6))
    config = load_draft_config_source(args.draft_config)
    config._attn_implementation = args.attention_backend
    draft = AutoDraftModel.from_config(config, torch_dtype=torch.bfloat16)
    warm_start_draft_model(draft, args.teacher_checkpoint, draft_config=config,
                           strategy="dflash", warm_start_mode="strict")
    parts = TargetEmbeddingsAndHead.from_pretrained(args.target_model, device=str(device), dtype=torch.bfloat16)
    visual_token_ids = set()
    for candidate in (parts.config, getattr(parts.config, "text_config", None)):
        if candidate is not None:
            for name in ("image_token_id", "image_token_index", "video_token_id", "video_token_index"):
                value = getattr(candidate, name, None)
                if value is not None:
                    visual_token_ids.add(int(value))
    if not visual_token_ids:
        raise ValueError("target config does not expose visual token IDs")
    model = OnlineDFlashSelfDistillModel(
        draft_model=draft, teacher_draft_model=draft, target_lm_head=parts.lm_head,
        target_embed_tokens=parts.embed_tokens, mask_token_id=int(config.dflash_config["mask_token_id"]),
        block_size=int(config.block_size), num_anchors=args.num_anchors,
        attention_backend=args.attention_backend, visual_token_ids=sorted(visual_token_ids),
        visual_retention=args.visual_retention, visual_selector=args.visual_selector,
    ).to(device=device, dtype=torch.bfloat16).eval()
    identity = {"teacher_sha256": _sha256_file(Path(args.teacher_checkpoint)),
                "draft_config_sha256": _sha256_file(Path(args.draft_config)),
                "target_model": args.target_model, "num_anchors": args.num_anchors,
                "mask_token_id": int(config.dflash_config["mask_token_id"]),
                "block_size": int(config.block_size),
                "visual_token_ids": sorted(visual_token_ids),
                "visual_retention": args.visual_retention,
                "visual_selector": args.visual_selector,
                "attention_backend": args.attention_backend, "dtype": "bfloat16"}
    try:
        for split in args.splits:
            cache_split(Path(args.features_dir) / split, Path(args.output_dir) / split,
                        model, identity, device=device, rank=rank, world_size=world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
