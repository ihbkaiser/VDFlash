"""Fixed-trajectory distribution replay comparing F0, S0, C0, and S-Distill (10%).

Reuses the exact target greedy trajectories, calibrated VDC50 prompts, and
block anchor schedule saved in an existing distribution-replay pairs directory,
and evaluates F0 (base 100%), S0 (base 10%), C0 (base 0% cut), and S_distill
(visual10 self-distilled 10%) on identical target_hidden and anchors.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
for _root in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from specforge.algorithms.common.dflash_self_distill import (
    build_visual_context_keep_mask,
)
from specforge.modeling.auto import AutoDraftModel
from specforge.modeling.draft.dflash import extract_context_feature
from specforge.training.model_loading import (
    load_draft_config_source,
    warm_start_draft_model,
)
from src.analyze.Validate_Sparrow_hypothesises.dflash_distribution_metrics import (
    paired_block_metrics,
)
from src.train_VLM.cache_visual10_selfdistill_features import (
    _atomic_json,
    _load_target_config,
)
from src.train_VLM.target import Qwen25VLTargetAdapter


def _load_saved_pair(pair_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta: dict[str, Any] = {}
    blocks_by_idx: dict[int, dict[str, Any]] = {}
    with gzip.open(pair_path, "rt", encoding="utf-8") as reader:
        for line in reader:
            if not line.strip():
                continue
            row = json.loads(line)
            rtype = row.get("record_type")
            if rtype == "pair_meta":
                meta = row
            elif rtype == "position":
                bidx = int(row["block_index"])
                entry = blocks_by_idx.setdefault(
                    bidx,
                    {
                        "block_index": bidx,
                        "anchor_position": int(row["block_anchor_position"]),
                        "anchor_token_id": int(row["block_anchor_token_id"]),
                        "mask_token_id": int(row["mask_token_id"]),
                        "target_ids": [],
                        "slots": [],
                        "saved_f0_top1": [],
                    },
                )
                entry["slots"].append(int(row["draft_slot_in_block"]))
                entry["target_ids"].append(int(row["target_greedy_token_id"]))
                entry["saved_f0_top1"].append(int(row["full_metrics"]["top1_id"]))
    blocks = [blocks_by_idx[k] for k in sorted(blocks_by_idx)]
    for b in blocks:
        order = sorted(range(len(b["slots"])), key=lambda i: b["slots"][i])
        b["slots"] = [b["slots"][i] for i in order]
        b["target_ids"] = [b["target_ids"][i] for i in order]
        b["saved_f0_top1"] = [b["saved_f0_top1"][i] for i in order]
    return meta, blocks


def _consecutive_accepted(top1_ids: list[int], target_ids: list[int]) -> int:
    acc = 0
    for pred, tgt in zip(top1_ids, target_ids):
        if pred == tgt:
            acc += 1
        else:
            break
    return acc


def _replay_arm_block(
    *,
    target: torch.nn.Module,
    draft: torch.nn.Module,
    target_hidden_full: torch.Tensor,
    all_positions: torch.Tensor,
    prompt_keep_indices: torch.Tensor,
    prompt_len: int,
    start: int,
    block_output_ids: torch.Tensor,
    noise_embedding: torch.Tensor,
    block_position_ids: torch.Tensor,
    proposal_len: int,
) -> torch.Tensor:
    if start > prompt_len:
        gen_indices = torch.arange(
            prompt_len, start, device=prompt_keep_indices.device, dtype=torch.long
        )
        ctx_indices = torch.cat([prompt_keep_indices, gen_indices], dim=0)
    else:
        ctx_indices = prompt_keep_indices
    ctx_hidden = target_hidden_full.index_select(1, ctx_indices)
    ctx_pos = all_positions.index_select(-1, ctx_indices)
    draft_pos = torch.cat([ctx_pos, block_position_ids], dim=-1)
    draft_hidden = draft(
        target_hidden=ctx_hidden,
        noise_embedding=noise_embedding,
        position_ids=draft_pos,
        past_key_values=None,
        use_cache=False,
        is_causal=False,
    )
    logits = draft._compute_draft_logits(target, draft_hidden, block_output_ids)
    # logits has shape [1, block_size - 1, vocab]; slice to valid proposal_len
    return logits[0, :proposal_len, :]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-pairs-dir", required=True, type=Path)
    parser.add_argument("--vdc-manifest", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--target-config", required=True, type=Path)
    parser.add_argument("--draft-config", required=True, type=Path)
    parser.add_argument("--base-checkpoint", required=True, type=Path)
    parser.add_argument("--distill-checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--budgets", nargs="+", type=int, default=[3000, 25000])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    vdc_by_id = {
        row["video_name"]: row
        for row in (
            json.loads(line)
            for line in args.vdc_manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    cal_by_pair: dict[tuple[str, int], dict[str, Any]] = {}
    for line in args.calibration.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("calibration_status") == "ok":
            cal_by_pair[(str(r["sample_id"]), int(r["target_visual_tokens"]))] = r

    pair_files = sorted(args.source_pairs_dir.glob("*.jsonl.gz"))
    selected_files: list[Path] = []
    budget_set = set(args.budgets)
    for pf in pair_files:
        for b in budget_set:
            if f".v{b}." in pf.name:
                selected_files.append(pf)
                break
    if args.limit is not None:
        selected_files = selected_files[: args.limit]
    if not selected_files:
        raise ValueError("No matching source .jsonl.gz files found")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs_out = args.output_dir / "pairs"
    pairs_out.mkdir(parents=True, exist_ok=True)

    target_config = _load_target_config(args.target_config)
    device = torch.device(args.device)
    dtype = {
        "no": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[target_config.mixed_precision]

    adapter = Qwen25VLTargetAdapter.from_pretrained(target_config, device=device, dtype=dtype)
    adapter.freeze()
    target = adapter.model
    visual_ids = sorted(set().union(*adapter.visual_token_ids))
    target_embed = (
        target.get_input_embeddings()
        if callable(getattr(target, "get_input_embeddings", None))
        else target.model.embed_tokens
    )

    draft_cfg = load_draft_config_source(str(args.draft_config.resolve()))
    draft_cfg._attn_implementation = "sdpa"
    draft_base = AutoDraftModel.from_config(draft_cfg, torch_dtype=dtype)
    warm_start_draft_model(
        draft_base,
        str(args.base_checkpoint.resolve()),
        draft_config=draft_cfg,
        strategy="dflash",
        warm_start_mode="strict",
    )
    draft_base.to(device=device, dtype=dtype).eval()

    draft_distill = AutoDraftModel.from_config(draft_cfg, torch_dtype=dtype)
    warm_start_draft_model(
        draft_distill,
        str(args.distill_checkpoint.resolve()),
        draft_config=draft_cfg,
        strategy="dflash",
        warm_start_mode="strict",
    )
    draft_distill.to(device=device, dtype=dtype).eval()

    block_size = int(getattr(draft_base, "block_size", 16))
    target_layer_ids = list(draft_base.target_layer_ids)

    print(
        f"[replay] total_pairs={len(selected_files)} device={args.device}",
        flush=True,
    )

    for idx, src_path in enumerate(selected_files, 1):
        out_path = pairs_out / src_path.name
        if out_path.exists():
            continue
        t0 = time.perf_counter()
        meta, blocks = _load_saved_pair(src_path)
        sid = str(meta["sample_id"])
        budget = int(meta["target_visual_tokens"])
        cal = cal_by_pair[(sid, budget)]
        cs = cal["candidate_settings"]
        vrow = vdc_by_id[sid]

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": cal["video_path"],
                        "nframes": int(cs["frames"]),
                        "min_pixels": int(cs["min_pixels"]),
                        "max_pixels": int(cs["max_pixels"]),
                    },
                    {"type": "text", "text": vrow["question"]},
                ],
            }
        ]
        inputs, _ = adapter.prepare_messages(messages)
        prompt_ids = inputs["input_ids"]
        prompt_len = int(prompt_ids.shape[1])
        if prompt_len != int(meta["prompt_length"]):
            raise RuntimeError(
                f"{sid}:{budget} prompt_length mismatch: {prompt_len} != {meta['prompt_length']}"
            )

        target_greedy_ids = [int(x) for x in meta["target_greedy_ids"]]
        greedy_tensor = torch.tensor(
            target_greedy_ids, dtype=prompt_ids.dtype, device=device
        ).unsqueeze(0)
        full_seq_ids = torch.cat([prompt_ids, greedy_tensor], dim=1)
        full_attn = torch.ones_like(full_seq_ids)
        media = {
            k: v
            for k, v in inputs.items()
            if k not in {"input_ids", "attention_mask", "position_ids"}
        }
        full_inputs = {"input_ids": full_seq_ids, "attention_mask": full_attn, **media}
        all_positions = adapter._compute_position_ids(full_inputs).to(device=device)

        # Pad tail positions by block_size for the final draft block
        tail_starts = all_positions[:, :, -1:] + 1
        tail_offsets = torch.arange(block_size, device=device).view(1, 1, -1)
        all_positions_padded = torch.cat([all_positions, tail_starts + tail_offsets], dim=-1)

        with torch.inference_mode():
            out = target(
                input_ids=full_seq_ids,
                attention_mask=full_attn,
                position_ids=all_positions,
                **media,
                use_cache=False,
                output_hidden_states=True,
            )
            target_hidden_full = extract_context_feature(
                out.hidden_states, target_layer_ids
            )
            del out

        prompt_pos = all_positions[..., :prompt_len]
        keep_full = torch.arange(prompt_len, device=device, dtype=torch.long)
        mask_10 = build_visual_context_keep_mask(
            prompt_ids,
            prompt_pos,
            visual_token_ids=visual_ids,
            retention=0.1,
            selector="temporal_spatial",
        )
        keep_10 = torch.nonzero(mask_10[0], as_tuple=False).flatten().to(device=device)
        mask_cut = torch.ones_like(prompt_ids, dtype=torch.bool)
        for tid in visual_ids:
            mask_cut &= prompt_ids != int(tid)
        keep_cut = torch.nonzero(mask_cut[0], as_tuple=False).flatten().to(device=device)

        block_records: list[dict[str, Any]] = []
        position_records: list[dict[str, Any]] = []
        f0_match_saved = 0
        f0_total_pos = 0

        with torch.inference_mode():
            for blk in blocks:
                a = int(blk["anchor_position"])
                anchor_tok = int(blk["anchor_token_id"])
                mask_tok = int(blk["mask_token_id"])
                target_ids_blk = blk["target_ids"]
                proposal_len = len(target_ids_blk)
                start = prompt_len + a
                block_output_ids = torch.full(
                    (1, block_size), mask_tok, dtype=torch.long, device=device
                )
                block_output_ids[0, 0] = anchor_tok
                noise_embedding = target_embed(block_output_ids)
                block_position_ids = all_positions_padded[
                    ..., start : start + block_size
                ]

                f0_logits = _replay_arm_block(
                    target=target,
                    draft=draft_base,
                    target_hidden_full=target_hidden_full,
                    all_positions=all_positions_padded,
                    prompt_keep_indices=keep_full,
                    prompt_len=prompt_len,
                    start=start,
                    block_output_ids=block_output_ids,
                    noise_embedding=noise_embedding,
                    block_position_ids=block_position_ids,
                    proposal_len=proposal_len,
                )
                s0_logits = _replay_arm_block(
                    target=target,
                    draft=draft_base,
                    target_hidden_full=target_hidden_full,
                    all_positions=all_positions_padded,
                    prompt_keep_indices=keep_10,
                    prompt_len=prompt_len,
                    start=start,
                    block_output_ids=block_output_ids,
                    noise_embedding=noise_embedding,
                    block_position_ids=block_position_ids,
                    proposal_len=proposal_len,
                )
                c0_logits = _replay_arm_block(
                    target=target,
                    draft=draft_base,
                    target_hidden_full=target_hidden_full,
                    all_positions=all_positions_padded,
                    prompt_keep_indices=keep_cut,
                    prompt_len=prompt_len,
                    start=start,
                    block_output_ids=block_output_ids,
                    noise_embedding=noise_embedding,
                    block_position_ids=block_position_ids,
                    proposal_len=proposal_len,
                )
                sd_logits = _replay_arm_block(
                    target=target,
                    draft=draft_distill,
                    target_hidden_full=target_hidden_full,
                    all_positions=all_positions_padded,
                    prompt_keep_indices=keep_10,
                    prompt_len=prompt_len,
                    start=start,
                    block_output_ids=block_output_ids,
                    noise_embedding=noise_embedding,
                    block_position_ids=block_position_ids,
                    proposal_len=proposal_len,
                )

                m_s0 = paired_block_metrics(f0_logits, s0_logits, target_ids_blk)
                m_c0 = paired_block_metrics(f0_logits, c0_logits, target_ids_blk)
                m_sd = paired_block_metrics(f0_logits, sd_logits, target_ids_blk)

                f0_top1 = [int(m["full_metrics"]["top1_id"]) for m in m_sd]
                s0_top1 = [int(m["cut_metrics"]["top1_id"]) for m in m_s0]
                c0_top1 = [int(m["cut_metrics"]["top1_id"]) for m in m_c0]
                sd_top1 = [int(m["cut_metrics"]["top1_id"]) for m in m_sd]
                for p1, p_saved in zip(f0_top1, blk["saved_f0_top1"]):
                    f0_total_pos += 1
                    if p1 == p_saved:
                        f0_match_saved += 1

                block_records.append(
                    {
                        "block_index": blk["block_index"],
                        "anchor_position": a,
                        "proposal_len": proposal_len,
                        "prefix_F0": _consecutive_accepted(f0_top1, target_ids_blk),
                        "prefix_S0": _consecutive_accepted(s0_top1, target_ids_blk),
                        "prefix_C0": _consecutive_accepted(c0_top1, target_ids_blk),
                        "prefix_S_distill": _consecutive_accepted(sd_top1, target_ids_blk),
                    }
                )
                for slot_idx, tgt_id in enumerate(target_ids_blk):
                    f0_m = m_sd[slot_idx]["full_metrics"]
                    s0_m = m_s0[slot_idx]["cut_metrics"]
                    c0_m = m_c0[slot_idx]["cut_metrics"]
                    sd_m = m_sd[slot_idx]["cut_metrics"]
                    position_records.append(
                        {
                            "block_index": blk["block_index"],
                            "slot": slot_idx + 1,
                            "target_id": tgt_id,
                            "F0_hit1": bool(f0_m["target_hit_top_1"]),
                            "F0_prob": float(f0_m["target_probability"]),
                            "F0_entropy": float(f0_m["entropy_bits"]),
                            "S0_hit1": bool(s0_m["target_hit_top_1"]),
                            "S0_prob": float(s0_m["target_probability"]),
                            "S0_jsd": float(m_s0[slot_idx]["pair_metrics"]["jsd_bits_full_vocab"]),
                            "S0_top1_agree_F0": not bool(m_s0[slot_idx]["pair_metrics"]["top1_changed"]),
                            "C0_hit1": bool(c0_m["target_hit_top_1"]),
                            "C0_prob": float(c0_m["target_probability"]),
                            "C0_jsd": float(m_c0[slot_idx]["pair_metrics"]["jsd_bits_full_vocab"]),
                            "C0_top1_agree_F0": not bool(m_c0[slot_idx]["pair_metrics"]["top1_changed"]),
                            "SD_hit1": bool(sd_m["target_hit_top_1"]),
                            "SD_prob": float(sd_m["target_probability"]),
                            "SD_jsd": float(m_sd[slot_idx]["pair_metrics"]["jsd_bits_full_vocab"]),
                            "SD_top1_agree_F0": not bool(m_sd[slot_idx]["pair_metrics"]["top1_changed"]),
                        }
                    )

        payload = {
            "sample_id": sid,
            "visual_budget": budget,
            "prompt_length": prompt_len,
            "visual_tokens_total": int(meta["actual_visual_tokens"]),
            "visual_tokens_retained_10": int(keep_10.numel() - keep_cut.numel()),
            "f0_saved_top1_agreement": f0_match_saved / f0_total_pos if f0_total_pos else 0.0,
            "blocks": block_records,
            "positions": position_records,
        }
        tmp_path = out_path.with_suffix(".tmp.gz")
        with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=1) as w:
            json.dump(payload, w, ensure_ascii=False)
        tmp_path.replace(out_path)
        dt = time.perf_counter() - t0
        n_b = len(block_records)
        mean_f0 = sum(b["prefix_F0"] for b in block_records) / n_b if n_b else 0.0
        mean_s0 = sum(b["prefix_S0"] for b in block_records) / n_b if n_b else 0.0
        mean_sd = sum(b["prefix_S_distill"] for b in block_records) / n_b if n_b else 0.0
        mean_jsd_s0 = sum(p["S0_jsd"] for p in position_records) / len(position_records)
        mean_jsd_sd = sum(p["SD_jsd"] for p in position_records) / len(position_records)
        print(
            f"[{idx}/{len(selected_files)}] {sid}:{budget} blocks={n_b} "
            f"F0_saved_match={payload['f0_saved_top1_agreement']:.3f} "
            f"prefix(F0/S0/SD)={mean_f0:.3f}/{mean_s0:.3f}/{mean_sd:.3f} "
            f"JSD(S0/SD)={mean_jsd_s0:.4f}/{mean_jsd_sd:.4f} ({dt:.1f}s)",
            flush=True,
        )

    _atomic_json(
        args.output_dir / "run_summary.json",
        {
            "status": "complete",
            "pairs_expected": len(selected_files),
            "pairs_completed": len(list(pairs_out.glob("*.jsonl.gz"))),
            "budgets": sorted(budget_set),
            "device": args.device,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
