"""Generate and lock Target greedy trajectories with per-step entropy, margin, and rep stats."""

from __future__ import annotations

import argparse
import gc
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
)
from src.analyze.Validate_Sparrow_hypothesises.text_collapse.common import (
    ALL_TRACKS,
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    FREE_GEN_MAX,
    FREE_MT_MAX_PER_TURN,
    FREE_MT_MAX_TOTAL,
    FREE_TRACKS,
    FREE_MT_TRACKS,
    GEN_TOKENS,
    MM_TRACKS,
    ngram_repetition_rate,
    parse_lengths,
    windowed_repetition_stats,
)
from src.analyze.Validate_Sparrow_hypothesises.text_collapse.prompt_builder import (
    BuiltPrompt,
    build_mm_prompt,
    build_pure_prompt,
    encode_mt_user_bridge,
    load_doc_pool,
    load_manifest,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.qwen25vl_dflash_compare import (
    _eos_token_ids,
    _load_target,
    _sha256_tokens,
)


def traj_file_path(output_dir: Path, target_tag: str, track: str) -> Path:
    return output_dir / "trajs" / f"{target_tag}_{track}.jsonl.gz"


def load_trajs(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.is_file():
        return out
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        for line in gz:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = (str(row["sample_id"]), int(row["length"]))
            out[key] = row
    return out


def append_traj(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8") as gz:
        gz.write(json.dumps(row) + "\n")


@torch.inference_mode()
def _greedy_with_stats(
    target: Any,
    built: BuiltPrompt,
    *,
    max_new_tokens: int,
    stop_token_ids: set[int],
    device: torch.device,
) -> dict[str, Any]:
    """Run exact KV-cached greedy decoding, capturing per-step entropy & top1-top2 margin."""
    cache = DynamicCache()
    input_ids = built.input_ids
    prompt_len = int(input_ids.shape[1])
    pos_ids = built.position_ids
    media = {
        k: (v.to(device) if torch.is_tensor(v) else v)
        for k, v in built.media.items()
    }
    attn_mask = torch.ones((1, prompt_len), dtype=torch.long, device=device)
    mm_type = built.mm_token_type_ids.to(device) if built.mm_token_type_ids is not None else None

    prefill_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "position_ids": pos_ids,
        "past_key_values": cache,
        "use_cache": True,
        "logits_to_keep": 1,
        **media,
    }
    if mm_type is not None:
        prefill_kwargs["mm_token_type_ids"] = mm_type

    out = target(**prefill_kwargs)
    next_logits = out.logits[:, -1, :].float()
    del out

    gen_ids: list[int] = []
    entropies: list[float] = []
    margins: list[float] = []
    hit_eos = False

    last_pos = pos_ids[:, :, -1:].clone()
    cur_len = prompt_len

    for step in range(int(max_new_tokens)):
        lp = F.log_softmax(next_logits, dim=-1)
        p = lp.exp()
        ent = float((-(p * lp).sum(dim=-1))[0].item())
        top2 = torch.topk(next_logits[0], k=2).values
        margin = float((top2[0] - top2[1]).item())
        tok_id = int(next_logits[0].argmax().item())

        gen_ids.append(tok_id)
        entropies.append(ent)
        margins.append(margin)

        if tok_id in stop_token_ids:
            hit_eos = True
            break
        if step + 1 >= int(max_new_tokens):
            break

        cur_tok = torch.tensor([[tok_id]], dtype=torch.long, device=device)
        cur_pos = last_pos + (step + 1)
        cur_len += 1
        attn_mask = torch.ones((1, cur_len), dtype=torch.long, device=device)
        step_kwargs: dict[str, Any] = {
            "input_ids": cur_tok,
            "attention_mask": attn_mask,
            "position_ids": cur_pos,
            "past_key_values": cache,
            "use_cache": True,
            "logits_to_keep": 1,
        }
        if mm_type is not None:
            step_kwargs["mm_token_type_ids"] = torch.zeros((1, 1), dtype=torch.long, device=device)
        out = target(**step_kwargs)
        next_logits = out.logits[:, -1, :].float()
        del out

    del cache
    return {
        "target_greedy_ids": gen_ids,
        "target_sha256": _sha256_tokens(gen_ids),
        "gen_len": len(gen_ids),
        "hit_eos": bool(hit_eos),
        "target_entropy_mean": float(np.mean(entropies)) if entropies else float("nan"),
        "target_top1_margin_mean": float(np.mean(margins)) if margins else float("nan"),
        "step_entropies": [round(x, 4) for x in entropies],
        "step_margins": [round(x, 4) for x in margins],
        "rep_4": round(ngram_repetition_rate(gen_ids, 4), 5),
        "rep_8": round(ngram_repetition_rate(gen_ids, 8), 5),
        "windowed_rep": windowed_repetition_stats(gen_ids, window=256),
    }


@torch.inference_mode()
def _greedy_multiturn_with_stats(
    target: Any,
    tokenizer: Any,
    built: BuiltPrompt,
    *,
    turns: list[str],
    max_total_tokens: int,
    max_new_tokens_per_turn: int,
    stop_token_ids: set[int],
    device: torch.device,
) -> dict[str, Any]:
    """Run exact KV-cached coherent multi-turn greedy decoding with contiguous positions."""
    cache = DynamicCache()
    input_ids = built.input_ids
    prompt_len = int(input_ids.shape[1])
    pos_ids = built.position_ids
    media = {
        k: (v.to(device) if torch.is_tensor(v) else v)
        for k, v in built.media.items()
    }
    attn_mask = torch.ones((1, prompt_len), dtype=torch.long, device=device)
    mm_type = built.mm_token_type_ids.to(device) if built.mm_token_type_ids is not None else None

    prefill_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "position_ids": pos_ids,
        "past_key_values": cache,
        "use_cache": True,
        "logits_to_keep": 1,
        **media,
    }
    if mm_type is not None:
        prefill_kwargs["mm_token_type_ids"] = mm_type

    out = target(**prefill_kwargs)
    next_logits = out.logits[:, -1, :].float()
    del out

    last_pos = pos_ids[:, :, -1:].clone()
    next_pos_offset = 0  # post-prompt tokens already forwarded into cache

    raw_im_end = tokenizer.convert_tokens_to_ids("<|im_end|>") if hasattr(tokenizer, "convert_tokens_to_ids") else None
    im_end_id: int | None = int(raw_im_end) if isinstance(raw_im_end, int) and raw_im_end >= 0 else None

    tail_ids: list[int] = []
    step_entropies: list[float | None] = []
    step_margins: list[float | None] = []
    assistant_spans: list[list[int]] = []
    turn_stats: list[dict[str, Any]] = []
    asst_only_ids: list[int] = []

    for turn_idx, turn_prompt in enumerate(turns):
        if len(tail_ids) >= int(max_total_tokens):
            break
        bridge_len = 0
        if turn_idx > 0:
            if not tail_ids:
                break
            prev_last_tok = tail_ids[-1]
            prev_hit_im_end = im_end_id is not None and prev_last_tok == im_end_id
            bridge_ids = encode_mt_user_bridge(
                tokenizer, str(turn_prompt), prev_hit_im_end=prev_hit_im_end
            )
            if len(tail_ids) + len(bridge_ids) + 2 > int(max_total_tokens):
                break
            bridge_len = len(bridge_ids)
            tail_ids.extend(bridge_ids)
            step_entropies.extend([None] * bridge_len)
            step_margins.extend([None] * bridge_len)

            chunk = [prev_last_tok] + bridge_ids
            chunk_t = torch.tensor([chunk], dtype=torch.long, device=device)
            chunk_len = len(chunk)
            chunk_pos = (
                last_pos
                + 1
                + next_pos_offset
                + torch.arange(chunk_len, dtype=torch.long, device=device).view(1, 1, -1)
            )
            attn_mask = torch.ones((1, prompt_len + next_pos_offset + chunk_len), dtype=torch.long, device=device)
            b_kwargs: dict[str, Any] = {
                "input_ids": chunk_t,
                "attention_mask": attn_mask,
                "position_ids": chunk_pos,
                "past_key_values": cache,
                "use_cache": True,
                "logits_to_keep": 1,
            }
            if mm_type is not None:
                b_kwargs["mm_token_type_ids"] = torch.zeros((1, chunk_len), dtype=torch.long, device=device)
            out = target(**b_kwargs)
            next_logits = out.logits[:, -1, :].float()
            next_pos_offset += chunk_len
            del out

        turn_budget = min(int(max_new_tokens_per_turn), int(max_total_tokens) - len(tail_ids))
        if turn_budget <= 0:
            break
        span_start = len(tail_ids)
        turn_hit_eos = False

        for step in range(turn_budget):
            lp = F.log_softmax(next_logits, dim=-1)
            p = lp.exp()
            ent = float((-(p * lp).sum(dim=-1))[0].item())
            top2 = torch.topk(next_logits[0], k=2).values
            margin = float((top2[0] - top2[1]).item())
            tok_id = int(next_logits[0].argmax().item())

            tail_ids.append(tok_id)
            step_entropies.append(round(ent, 4))
            step_margins.append(round(margin, 4))

            if tok_id in stop_token_ids:
                turn_hit_eos = True
                break
            if step + 1 >= turn_budget:
                break

            cur_tok = torch.tensor([[tok_id]], dtype=torch.long, device=device)
            cur_pos = last_pos + 1 + next_pos_offset
            next_pos_offset += 1
            attn_mask = torch.ones((1, prompt_len + next_pos_offset), dtype=torch.long, device=device)
            step_kwargs: dict[str, Any] = {
                "input_ids": cur_tok,
                "attention_mask": attn_mask,
                "position_ids": cur_pos,
                "past_key_values": cache,
                "use_cache": True,
                "logits_to_keep": 1,
            }
            if mm_type is not None:
                step_kwargs["mm_token_type_ids"] = torch.zeros((1, 1), dtype=torch.long, device=device)
            out = target(**step_kwargs)
            next_logits = out.logits[:, -1, :].float()
            del out

        span_end = len(tail_ids) - 1 if turn_hit_eos else len(tail_ids)
        turn_asst_tokens = tail_ids[span_start:span_end]
        if span_end > span_start:
            assistant_spans.append([int(span_start), int(span_end)])
            asst_only_ids.extend(turn_asst_tokens)
        turn_stats.append(
            {
                "turn_idx": int(turn_idx),
                "bridge_len": int(bridge_len),
                "span_start": int(span_start),
                "span_end": int(span_end),
                "asst_len": int(len(turn_asst_tokens)),
                "hit_eos": bool(turn_hit_eos),
                "rep_4": round(ngram_repetition_rate(turn_asst_tokens, 4), 5),
                "rep_8": round(ngram_repetition_rate(turn_asst_tokens, 8), 5),
                "cum_total_len": int(len(tail_ids)),
            }
        )

    del cache
    valid_ent = [x for x in step_entropies if x is not None]
    valid_mar = [x for x in step_margins if x is not None]
    return {
        "target_greedy_ids": tail_ids,
        "target_sha256": _sha256_tokens(tail_ids),
        "gen_len": len(tail_ids),
        "hit_eos": bool(turn_stats[-1]["hit_eos"]) if turn_stats else False,
        "target_entropy_mean": float(np.mean(valid_ent)) if valid_ent else 0.0,
        "target_top1_margin_mean": float(np.mean(valid_mar)) if valid_mar else 0.0,
        "step_entropies": step_entropies,
        "step_margins": step_margins,
        "rep_4": round(ngram_repetition_rate(tail_ids, 4), 5),
        "rep_8": round(ngram_repetition_rate(tail_ids, 8), 5),
        "windowed_rep": windowed_repetition_stats(tail_ids, window=256),
        "assistant_spans": assistant_spans,
        "turn_stats": turn_stats,
        "n_turns_run": len(turn_stats),
        "asst_gen_len": len(asst_only_ids),
        "asst_rep_4": round(ngram_repetition_rate(asst_only_ids, 4), 5),
        "asst_rep_8": round(ngram_repetition_rate(asst_only_ids, 8), 5),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("3b", "7b"), required=True)
    parser.add_argument("--track", choices=ALL_TRACKS, required=True)
    parser.add_argument("--lengths", type=str, default="")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--max-per-turn-tokens", type=int, default=None)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args(argv)

    configure_video_reader("decord")
    data_dir = args.data_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    check_free_disk_gib(out_dir, 8.0)

    track = args.track
    is_mm = track in MM_TRACKS
    is_free = track in FREE_TRACKS
    is_mt = track in FREE_MT_TRACKS
    manifest = load_manifest(data_dir, track)
    if args.limit is not None:
        manifest = manifest[: args.limit]
    doc_pool = {} if is_free else load_doc_pool(data_dir)

    out_path = traj_file_path(out_dir, args.target, track)
    existing = load_trajs(out_path)
    req_lengths = [0] if is_free else parse_lengths(args.lengths)
    if not req_lengths:
        raise ValueError(f"--lengths required for non-free track {track}")

    needed = [
        (row, L)
        for row in manifest
        for L in req_lengths
        if (str(row["sample_id"]), int(L)) not in existing
    ]
    if not needed:
        print(f"[traj:{args.target}:{track}] Already complete ({len(existing)} rows) -> {out_path}", flush=True)
        return 0

    device = torch.device(args.device)
    target_name = "Qwen/Qwen2.5-VL-3B-Instruct" if args.target == "3b" else "Qwen/Qwen2.5-VL-7B-Instruct"
    processor, target, _ = _load_target(
        target_name, device=device, dtype=torch.bfloat16, attention="sdpa", device_map=args.device
    )
    stop_ids = set(_eos_token_ids(processor, target))
    max_new = FREE_GEN_MAX if is_free else GEN_TOKENS

    # Group by sample_id so MM video decoding happens once per sample.
    by_sample: dict[str, tuple[dict[str, Any], list[int]]] = {}
    for row, L in needed:
        sid = str(row["sample_id"])
        if sid not in by_sample:
            by_sample[sid] = (row, [])
        by_sample[sid][1].append(int(L))

    done_count = 0
    total_count = len(needed)
    for sid, (row, lengths_for_s) in by_sample.items():
        cached_vid = None
        doc_tokens = None if is_free else doc_pool[str(row["doc_id"])]
        for L in sorted(lengths_for_s):
            t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            if is_mm:
                built, cached_vid = build_mm_prompt(
                    processor=processor,
                    target=target,
                    track=track,
                    manifest_row=row,
                    doc_tokens=doc_tokens,
                    length=(None if is_free else L),
                    device=device,
                    cached_video=cached_vid,
                )
            else:
                built = build_pure_prompt(
                    tokenizer=processor.tokenizer,
                    track=track,
                    manifest_row=row,
                    doc_tokens=doc_tokens,
                    length=(None if is_free else L),
                    device=device,
                )

            if is_mt:
                turns = [str(t) for t in (row.get("turns") or [row["prompt"]])]
                max_tot = int(
                    args.max_total_tokens
                    if args.max_total_tokens is not None
                    else row.get("max_total_tokens", FREE_MT_MAX_TOTAL)
                )
                max_turn = int(
                    args.max_per_turn_tokens
                    if args.max_per_turn_tokens is not None
                    else row.get("max_new_tokens_per_turn", FREE_MT_MAX_PER_TURN)
                )
                stats = _greedy_multiturn_with_stats(
                    target,
                    processor.tokenizer,
                    built,
                    turns=turns,
                    max_total_tokens=max_tot,
                    max_new_tokens_per_turn=max_turn,
                    stop_token_ids=stop_ids,
                    device=device,
                )
            else:
                stats = _greedy_with_stats(
                    target, built, max_new_tokens=max_new, stop_token_ids=stop_ids, device=device
                )
            peak_g = torch.cuda.max_memory_reserved(device) / (1024**3)
            rec = {
                "record_type": "text_collapse_traj",
                "target": args.target,
                "target_name": target_name,
                "track": track,
                "sample_id": sid,
                "length": int(L),
                "prompt_len": int(built.prompt_len),
                "old_start": int(built.old_start),
                "old_end": int(built.old_end),
                "k_old": int(built.old_end - built.old_start),
                "sys_len": int(built.sys_len),
                "vis_count": int(built.vis_count),
                "peak_vram_gib": round(float(peak_g), 3),
                **stats,
            }
            append_traj(out_path, rec)
            existing[(sid, int(L))] = rec
            done_count += 1
            print(
                f"[traj:{args.target}:{track}] {done_count}/{total_count} {sid} L={L} "
                f"plen={built.prompt_len} k_old={built.old_end - built.old_start} vis={built.vis_count} "
                f"gen={stats['gen_len']} eos={stats['hit_eos']} ent={stats['target_entropy_mean']:.3f} "
                f"rep8={stats['rep_8']:.3f} peak={peak_g:.2f}G dt={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            del built
            torch.cuda.empty_cache()
        cached_vid = None
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[traj:{args.target}:{track}-COMPLETE] saved={len(existing)} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
