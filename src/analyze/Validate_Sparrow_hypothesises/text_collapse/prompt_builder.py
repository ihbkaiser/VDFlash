"""Exact-span prompt builder for Pure Text (K_vis=0) and Short-Visual MM (K_vis~400) tracks."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from typing import Any

import torch

from src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay import (
    _build_prompt_record,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_experiments import _prepare_prompt
from src.analyze.Validate_Sparrow_hypothesises.text_collapse.common import (
    W_LOCAL,
    build_1d_position_ids,
)

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


@dataclass
class BuiltPrompt:
    input_ids: torch.Tensor          # [1, prompt_len] on device
    position_ids: torch.Tensor       # [3, 1, prompt_len] on device
    media: dict[str, Any]            # pixel_values_videos, video_grid_thw (empty for Pure)
    mm_token_type_ids: torch.Tensor | None  # [1, prompt_len] if provided by processor
    vis_mask: torch.Tensor           # [1, prompt_len] bool
    old_start: int                   # inclusive start of M_old inside input_ids
    old_end: int                     # exclusive end of M_old inside input_ids
    sys_len: int                     # length of system + user header prefix
    vis_count: int                   # number of visual pad tokens (0 for Pure)
    prompt_len: int                  # total prompt length


def load_doc_pool(data_dir: Path) -> dict[str, list[int]]:
    pool_path = data_dir / "doc_pool.json.gz"
    with gzip.open(pool_path, "rt", encoding="utf-8") as gz:
        payload = json.load(gz)
    return {str(d["doc_id"]): [int(x) for x in d["token_ids"]] for d in payload["docs"]}


def load_manifest(data_dir: Path, track: str) -> list[dict[str, Any]]:
    path = data_dir / f"{track}_manifest.jsonl"
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _encode(tokenizer: Any, text: str) -> list[int]:
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]


def _chat_template_segments(tokenizer: Any) -> tuple[list[int], list[int], list[int]]:
    """Return exact token IDs for (sys_user_prefix, user_end_asst_start, newline)."""
    sys_user = _encode(
        tokenizer,
        f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n",
    )
    asst_hdr = _encode(tokenizer, "<|im_end|>\n<|im_start|>assistant\n")
    nl = _encode(tokenizer, "\n\n")
    return sys_user, asst_hdr, nl


def encode_mt_user_bridge(
    tokenizer: Any,
    turn_prompt: str,
    *,
    prev_hit_im_end: bool,
) -> list[int]:
    """Encode the chat-template bridge from previous assistant turn into the next user turn."""
    prefix = "" if prev_hit_im_end else "<|im_end|>"
    return _encode(
        tokenizer,
        f"{prefix}\n<|im_start|>user\n{turn_prompt}<|im_end|>\n<|im_start|>assistant\n",
    )


def _compute_mrope_positions(
    target: Any,
    input_ids: torch.Tensor,
    video_grid_thw: torch.Tensor | None,
) -> torch.Tensor:
    """Compute exact Qwen2.5-VL 3D M-RoPE position_ids [3, 1, S]."""
    attn_mask = torch.ones_like(input_ids, dtype=torch.long)
    model_inner = getattr(target, "model", target)
    get_rope = getattr(model_inner, "get_rope_index", None)
    if get_rope is None:
        raise RuntimeError("Target model lacks get_rope_index for 3D M-RoPE")
    kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attn_mask}
    if video_grid_thw is not None:
        kwargs["video_grid_thw"] = video_grid_thw.to(device=input_ids.device)
    pos, _deltas = get_rope(**kwargs)
    return pos.to(device=input_ids.device, dtype=torch.long).contiguous()


def _extract_video_block_and_media(
    *,
    processor: Any,
    target: Any,
    manifest_row: dict[str, Any],
    device: torch.device,
) -> tuple[list[int], dict[str, Any], torch.Tensor | None, int, int]:
    """Load calibrated ~400-token video via official processor and return its exact token block."""
    sample_meta = dict(manifest_row["sample_meta"])
    sample_meta["sample_id"] = str(manifest_row["video_sample_id"])
    sample_meta["video_name"] = str(sample_meta.get("video_name") or manifest_row["video_sample_id"])
    sample_meta["question"] = "PLACEHOLDER"
    raw_cal = sample_meta.get("calibration_by_target") or {}
    cal_int = {int(k): v for k, v in raw_cal.items()}
    if 400 not in cal_int and isinstance(manifest_row.get("candidate_settings"), dict):
        cal_int[400] = {
            "status": "ok",
            "calibration_status": "ok",
            "actual_visual_tokens": int(manifest_row.get("actual_visual_tokens", 400)),
            "candidate_settings": manifest_row["candidate_settings"],
        }
    sample_meta["calibration_by_target"] = cal_int
    prompt_obj, _, _, _ = _prepare_prompt(
        processor=processor,
        target=target,
        sample=_build_prompt_record(sample_meta),
        video_root=str(manifest_row["video_root"]),
        device=device,
        target_visual_tokens=400,
        allow_out_of_tolerance=True,
        video_reader="decord",
    )
    tok_ids = [int(x) for x in prompt_obj.inputs["input_ids"][0].tolist()]
    tokenizer = processor.tokenizer
    v_start_id = int(tokenizer.convert_tokens_to_ids("<|vision_start|>"))
    v_end_id = int(tokenizer.convert_tokens_to_ids("<|vision_end|>"))
    if v_start_id not in tok_ids or v_end_id not in tok_ids:
        raise RuntimeError(f"Could not locate <|vision_start|>...<|vision_end|> in {manifest_row['sample_id']}")
    s_idx = tok_ids.index(v_start_id)
    e_idx = tok_ids.index(v_end_id, s_idx + 1) + 1
    vis_block = tok_ids[s_idx:e_idx]
    media = {
        k: (v.to(device) if torch.is_tensor(v) else v)
        for k, v in prompt_obj.target_kwargs.items()
        if k != "attention_mask"
    }
    video_grid_thw = media.get("video_grid_thw")
    vid_pad_id = int(getattr(target.config, "video_token_id", 151656))
    vis_count = sum(1 for t in vis_block if t == vid_pad_id)
    mm_type = prompt_obj.inputs.get("mm_token_type_ids")
    return vis_block, media, video_grid_thw, vis_count, int(mm_type is not None)


def build_pure_prompt(
    *,
    tokenizer: Any,
    track: str,
    manifest_row: dict[str, Any],
    doc_tokens: list[int] | None,
    length: int | None,
    device: torch.device,
    w_local: int = W_LOCAL,
) -> BuiltPrompt:
    """Build exact-span Pure Text prompt (K_vis = 0) for 1_pure, 2a_pure, or 2b_pure."""
    sys_user, asst_hdr, nl = _chat_template_segments(tokenizer)
    if track == "1_pure":
        assert doc_tokens is not None and length is not None
        L = int(length)
        # Nested-prefix: always end at the exact same fixed anchor offset MIN_DOC_TOKENS
        # so the local W=400 concluding passage and question are IDENTICAL across all L!
        tail = doc_tokens[-L:]
        n_old = max(0, L - w_local)
        q_ids = nl + _encode(tokenizer, str(manifest_row["question"])) + asst_hdr
        prefix = sys_user
        ids = prefix + tail + q_ids
        old_start = len(prefix)
        old_end = old_start + n_old
    elif track in ("2a_pure", "2a_mt_pure"):
        if track == "2a_mt_pure":
            turns = manifest_row.get("turns") or [manifest_row["prompt"]]
            first_prompt = str(turns[0])
        else:
            first_prompt = str(manifest_row["prompt"])
        p_ids = _encode(tokenizer, first_prompt)
        ids = sys_user + p_ids + asst_hdr
        old_start = len(sys_user)
        old_end = old_start  # dynamic M_old grows during generation
    elif track == "2b_pure":
        assert doc_tokens is not None and length is not None
        L = int(length)
        instr_ids = _encode(tokenizer, str(manifest_row["instruction"]))
        prefix = sys_user + instr_ids + asst_hdr
        asst_prefix = doc_tokens[:L]
        n_old = max(0, L - w_local)
        ids = prefix + asst_prefix
        old_start = len(prefix)
        old_end = old_start + n_old
    else:
        raise ValueError(f"build_pure_prompt called with invalid track={track!r}")

    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    prompt_len = int(input_ids.shape[1])
    pos_ids = build_1d_position_ids(prompt_len, device=device)
    vis_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    return BuiltPrompt(
        input_ids=input_ids,
        position_ids=pos_ids,
        media={},
        mm_token_type_ids=None,
        vis_mask=vis_mask,
        old_start=int(old_start),
        old_end=int(old_end),
        sys_len=len(sys_user),
        vis_count=0,
        prompt_len=prompt_len,
    )


def build_mm_prompt(
    *,
    processor: Any,
    target: Any,
    track: str,
    manifest_row: dict[str, Any],
    doc_tokens: list[int] | None,
    length: int | None,
    device: torch.device,
    cached_video: tuple[list[int], dict[str, Any], torch.Tensor | None, int, int] | None = None,
    w_local: int = W_LOCAL,
) -> tuple[BuiltPrompt, tuple[list[int], dict[str, Any], torch.Tensor | None, int, int]]:
    """Build exact-span Short-Visual (K_vis~400) + Long-Text MM prompt for 1_mm, 2a_mm, 2b_mm."""
    if cached_video is None:
        cached_video = _extract_video_block_and_media(
            processor=processor,
            target=target,
            manifest_row=manifest_row,
            device=device,
        )
    vis_block, media, video_grid_thw, vis_count, has_mm_type = cached_video
    tokenizer = processor.tokenizer
    sys_user, asst_hdr, nl = _chat_template_segments(tokenizer)
    sep_after_vid = _encode(tokenizer, "\n")

    if track == "1_mm":
        assert doc_tokens is not None and length is not None
        L = int(length)
        tail = doc_tokens[-L:]
        n_old = max(0, L - w_local)
        q_ids = nl + _encode(tokenizer, str(manifest_row["question"])) + asst_hdr
        prefix = sys_user + vis_block + sep_after_vid
        ids = prefix + tail + q_ids
        old_start = len(prefix)
        old_end = old_start + n_old
    elif track == "2a_mm":
        p_ids = _encode(tokenizer, str(manifest_row["prompt"]))
        prefix = sys_user + vis_block + sep_after_vid
        ids = prefix + p_ids + asst_hdr
        old_start = len(prefix)
        old_end = old_start
    elif track == "2b_mm":
        assert doc_tokens is not None and length is not None
        L = int(length)
        instr_ids = _encode(tokenizer, str(manifest_row["instruction"]))
        prefix = sys_user + vis_block + sep_after_vid + instr_ids + asst_hdr
        asst_prefix = doc_tokens[:L]
        n_old = max(0, L - w_local)
        ids = prefix + asst_prefix
        old_start = len(prefix)
        old_end = old_start + n_old
    else:
        raise ValueError(f"build_mm_prompt called with invalid track={track!r}")

    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    prompt_len = int(input_ids.shape[1])
    pos_ids = _compute_mrope_positions(target, input_ids, video_grid_thw)

    vis_ids = [
        int(v)
        for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None))
        if v is not None
    ]
    vis_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for vid in vis_ids:
        vis_mask |= input_ids == vid

    mm_token_type_ids: torch.Tensor | None = None
    if has_mm_type:
        mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.long)
        vid_id = int(getattr(target.config, "video_token_id", 151656))
        mm_token_type_ids[input_ids == vid_id] = 2

    built = BuiltPrompt(
        input_ids=input_ids,
        position_ids=pos_ids,
        media=media,
        mm_token_type_ids=mm_token_type_ids,
        vis_mask=vis_mask,
        old_start=int(old_start),
        old_end=int(old_end),
        sys_len=len(sys_user),
        vis_count=int(vis_count),
        prompt_len=prompt_len,
    )
    return built, cached_video
