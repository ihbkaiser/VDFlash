"""Wave 1b (RTX 3090): A2-M MSD-d5 25K 2x2 (FF/FM/MF/MM) + FV0 transfer check (N=10, 50 ca)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.build_cohort import CHECKPOINTS
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    _capture_target_hidden_layers,
    _crop_cache,
    load_diagnostic_draft_adapter,
    msd_shifted_visual_mask,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay import _build_prompt_record
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_experiments import _prepare_prompt
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_h21_h31 import _load_records
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
    load_locked_trajectories,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.qwen25vl_dflash_compare import _load_target


@torch.inference_mode()
def _eval_msd_arms_on_shared_cache(
    *,
    adapter: Any,
    base_cache: DynamicCache,
    cache_use_mask: bool,
    cache_kind: str,
    arm_defs: tuple[tuple[str, bool, bool], ...],
    p_fused_last_row: torch.Tensor,
    prefill_pos_last_row: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    target_last_h: torch.Tensor,
    target_embed: Any,
    target_lm_head: Any,
    draft_pos: torch.Tensor,
    gen_pos_base: int,
    target_ids: list[int],
    anchor_offsets: list[int],
    shifted_vis_mask_1d: torch.Tensor,
    shifted_vis_indices: torch.Tensor,
    sample_id: str,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Advance ONE shared cache (Full or Mask) once per anchor and score all arms on it.

    Guarantees exact 2x2 separation:
      - Cache F advances committed prompt + generated text with visual keys visible.
      - Cache M advances committed prompt + generated text with visual keys masked.
      - At each anchor, FF/FM/FV0 read the exact same Cache F; MF/MM read the exact same Cache M.
    """
    rows: list[dict[str, Any]] = []
    tree_depth = int(adapter.tree_depth)
    committed_root_row = False
    cached_gen_committed = 0  # count of generated tokens committed after prompt_len

    def _pad_kbm(total_kv_len: int) -> torch.Tensor:
        pad = max(0, total_kv_len - int(shifted_vis_mask_1d.shape[0]))
        if pad == 0:
            return shifted_vis_mask_1d[:total_kv_len]
        return torch.cat((shifted_vis_mask_1d, torch.zeros(pad, dtype=torch.bool, device=device)), dim=0)

    for a in anchor_offsets:
        rem = min(tree_depth, gen_len - 1 - a)
        if rem <= 0:
            continue

        # Advance shared committed cache up to (but excluding) current anchor root
        if a > 0:
            if not committed_root_row:
                cur_len_c = int(base_cache.get_seq_length())
                r_kbm = _pad_kbm(cur_len_c + 1) if cache_use_mask else None
                r_qvis = torch.zeros(1, dtype=torch.bool, device=device) if cache_use_mask else None
                adapter._layer_forward_cached(
                    p_fused_last_row,
                    position_ids=prefill_pos_last_row,
                    past_key_values=base_cache,
                    key_block_mask=r_kbm,
                    query_is_visual=r_qvis,
                )
                committed_root_row = True
            if a - 1 > cached_gen_committed:
                cond_adv = target_last_h[:, prompt_len + cached_gen_committed : prompt_len + a - 1, :]
                tok_adv = torch.tensor([target_ids[cached_gen_committed + 1 : a]], dtype=torch.long, device=device)
                adv_pos = draft_pos[..., gen_pos_base + cached_gen_committed : gen_pos_base + a - 1]
                adv_q_len = int(tok_adv.shape[1])
                cur_len_c = int(base_cache.get_seq_length())
                adv_kbm = _pad_kbm(cur_len_c + adv_q_len) if cache_use_mask else None
                adv_qvis = torch.zeros(adv_q_len, dtype=torch.bool, device=device) if cache_use_mask else None
                adapter._layer_forward_cached(
                    adapter._step_fused_inputs(cond_hidden=cond_adv, next_token_ids=tok_adv, target_embed=target_embed),
                    position_ids=adv_pos,
                    past_key_values=base_cache,
                    key_block_mask=adv_kbm,
                    query_is_visual=adv_qvis,
                )
                cached_gen_committed = a - 1

        if a == 0:
            cond = target_last_h[:, prompt_len - 1 : prompt_len, :]
            tok = torch.tensor([[target_ids[0]]], dtype=torch.long, device=device)
            step_pos = draft_pos[..., gen_pos_base - 1 : gen_pos_base]
        else:
            cond = target_last_h[:, prompt_len + a - 1 : prompt_len + a, :]
            tok = torch.tensor([[target_ids[a]]], dtype=torch.long, device=device)
            step_pos = draft_pos[..., gen_pos_base + a - 1 : gen_pos_base + a]

        entry_len = int(base_cache.get_seq_length())
        exp = torch.tensor(target_ids[a + 1 : a + 1 + rem], dtype=torch.long, device=device)

        for arm_name, q_block, zero_v in arm_defs:
            zvi = shifted_vis_indices if zero_v else None
            q_qvis = torch.zeros(1, dtype=torch.bool, device=device) if q_block else None
            try:
                block_logits = []
                cur_kbm = _pad_kbm(entry_len + 1) if q_block else None
                cur_h = adapter._layer_forward_cached(
                    adapter._step_fused_inputs(cond_hidden=cond, next_token_ids=tok, target_embed=target_embed),
                    position_ids=step_pos,
                    past_key_values=base_cache,
                    key_block_mask=cur_kbm,
                    query_is_visual=q_qvis,
                    zero_value_indices=zvi,
                )
                block_logits.append(target_lm_head(cur_h)[0, 0].float())
                for s_idx in range(1, rem):
                    tok_s = torch.tensor([[target_ids[a + s_idx]]], dtype=torch.long, device=device)
                    pos_s = draft_pos[..., gen_pos_base + a + s_idx - 1 : gen_pos_base + a + s_idx]
                    s_kbm = _pad_kbm(int(base_cache.get_seq_length()) + 1) if q_block else None
                    cur_h = adapter._layer_forward_cached(
                        adapter._step_fused_inputs(cond_hidden=cur_h, next_token_ids=tok_s, target_embed=target_embed),
                        position_ids=pos_s,
                        past_key_values=base_cache,
                        key_block_mask=s_kbm,
                        query_is_visual=q_qvis,
                        zero_value_indices=zvi,
                    )
                    block_logits.append(target_lm_head(cur_h)[0, 0].float())
                logits_t = torch.stack(block_logits, dim=0)
            finally:
                _crop_cache(base_cache, entry_len)

            lp = F.log_softmax(logits_t, dim=-1)
            top1 = lp.argmax(dim=-1)
            m_t = top1 == exp
            matches = [int(x) for x in m_t.tolist()]
            acc = 0
            for m in matches:
                if m:
                    acc += 1
                else:
                    break
            rows.append(
                {
                    "model": "MSD-d5",
                    "sample_id": sample_id,
                    "budget": 25000,
                    "cache_kind": cache_kind,
                    "arm": arm_name,
                    "anchor": int(a),
                    "rem": int(rem),
                    "accepted_prefix": int(acc),
                    "proposal_matches": matches,
                    "hit_top1": float(m_t.float().mean().item()),
                    "target_logp_mean": float(lp.gather(1, exp[:, None]).squeeze(1).mean().item()),
                }
            )
    return rows


@torch.inference_mode()
def run_a2m_msd(output_dir: Path, device_str: str = "cuda:0", anchor_stride: int = 4) -> None:
    check_free_disk_gib(output_dir, 10.0)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16
    cohort = json.loads((output_dir / "cohort_r5.json").read_text(encoding="utf-8"))
    systems_ids: list[str] = cohort["systems_ids"]

    pairs_dir = WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/replay/pairs"
    trajs = load_locked_trajectories(pairs_dir, key_mode="legacy", verify_sha256=True)
    all_recs = _load_records(
        WORKSPACE_ROOT / "dataset/VideoDetailCaption/test.jsonl",
        WORKSPACE_ROOT / "dataset/VideoDetailCaption",
        WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/calibration/calibration.jsonl",
        "vdc",
    )
    by_id = {str(r["sample_id"]): r for r in all_recs}
    video_root = str(WORKSPACE_ROOT / "dataset/VideoDetailCaption")

    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct", device=device, dtype=dtype, attention="sdpa", device_map=device_str
    )
    target_embed = target.get_input_embeddings()
    target_lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()
    vis_ids = [int(v) for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None)) if v is not None]
    adapter = load_diagnostic_draft_adapter(
        WORKSPACE_ROOT / CHECKPOINTS["MSD-d5"],
        WORKSPACE_ROOT / CHECKPOINTS["MSD-d5-cfg"],
        device=device, dtype=dtype,
    )

    out_path = output_dir / "a2m_msd.parquet"
    all_rows: list[dict[str, Any]] = []
    if out_path.is_file():
        prev = pd.read_parquet(out_path)
        all_rows.extend(prev.to_dict("records"))
    done_sids = {str(r["sample_id"]) for r in all_rows}

    for sid in systems_ids:
        if sid in done_sids:
            continue
        t0 = time.perf_counter()
        check_free_disk_gib(output_dir, 10.0)
        torch.cuda.reset_peak_memory_stats(device)
        prompt_obj, _, _, _ = _prepare_prompt(
            processor=processor, target=target, sample=_build_prompt_record(by_id[sid]),
            video_root=video_root, device=device, target_visual_tokens=25000,
            allow_out_of_tolerance=False, video_reader="decord",
        )
        traj = trajs[(sid, 25000)]
        target_ids = traj["target_greedy_ids"]
        input_ids = prompt_obj.inputs["input_ids"].to(device)
        prompt_len = int(input_ids.shape[1])
        gen_len = len(target_ids)
        pos_ids = prompt_obj.position_ids.to(device)
        starts = pos_ids[:, :, -1:] + 1
        all_pos = torch.cat((pos_ids, starts + torch.arange(gen_len + 32, device=device).view(1, 1, -1)), dim=-1)
        full_ids = torch.cat((input_ids, torch.tensor([target_ids], dtype=torch.long, device=device)), dim=1)
        media = {k: v.to(device) if torch.is_tensor(v) else v for k, v in prompt_obj.target_kwargs.items() if k != "attention_mask"}

        with _capture_target_hidden_layers(target, capture_embed=True) as hbuf:
            _ = target(
                input_ids=full_ids, position_ids=all_pos[..., : prompt_len + gen_len],
                use_cache=False, logits_to_keep=1, **media,
            )
        t_last = hbuf["last"]
        t_first = hbuf["first"]
        del full_ids, media
        torch.cuda.empty_cache()

        vis_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for vid in vis_ids:
            vis_mask |= input_ids == vid
        shifted_vm = msd_shifted_visual_mask(vis_mask)[0]  # [prompt_len]
        shifted_vis_indices = torch.nonzero(shifted_vm, as_tuple=False).flatten()
        full_keep = torch.arange(prompt_len, dtype=torch.long, device=device)
        anchor_tok = torch.tensor([[target_ids[0]]], dtype=torch.long, device=device)
        draft_pos, prefill_pos, gen_pos_base = adapter._draft_position_plan(
            all_pos=all_pos, prompt_len=prompt_len, keep_pos=full_keep,
            tail_len=gen_len + int(adapter.tree_depth) + 4, device=device,
        )
        p_fused = adapter._prefill_fused_inputs(
            target_embed=target_embed, input_ids=input_ids, keep_pos=full_keep,
            anchor=anchor_tok, target_last_h=t_last[:, :prompt_len, :],
            target_first_h=t_first[:, :prompt_len, :], target_mid_h=None,
            visual_mask=vis_mask, zero_visual=False,
        )
        del t_first
        torch.cuda.empty_cache()
        anchors = list(range(0, gen_len - 1, anchor_stride))

        sample_rows: list[dict[str, Any]] = []
        for cache_kind, use_mask, arm_defs in (
            ("Full", False, (("FF", False, False), ("FM", True, False), ("FV0", False, True))),
            ("Mask", True, (("MF", False, False), ("MM", True, False))),
        ):
            base_c = DynamicCache()
            kbm = shifted_vm[: prompt_len - 1] if use_mask else None
            qvis = shifted_vm[: prompt_len - 1] if use_mask else None
            adapter._layer_forward_cached(
                p_fused[:, : prompt_len - 1, :],
                position_ids=prefill_pos[..., : prompt_len - 1],
                past_key_values=base_c,
                key_block_mask=kbm,
                query_is_visual=qvis,
                chunk_size=2048,
            )
            sample_rows.extend(
                _eval_msd_arms_on_shared_cache(
                    adapter=adapter,
                    base_cache=base_c,
                    cache_use_mask=use_mask,
                    cache_kind=cache_kind,
                    arm_defs=arm_defs,
                    p_fused_last_row=p_fused[:, prompt_len - 1 : prompt_len, :],
                    prefill_pos_last_row=prefill_pos[..., prompt_len - 1 : prompt_len],
                    prompt_len=prompt_len,
                    gen_len=gen_len,
                    target_last_h=t_last,
                    target_embed=target_embed,
                    target_lm_head=target_lm_head,
                    draft_pos=draft_pos,
                    gen_pos_base=gen_pos_base,
                    target_ids=target_ids,
                    anchor_offsets=anchors,
                    shifted_vis_mask_1d=shifted_vm,
                    shifted_vis_indices=shifted_vis_indices,
                    sample_id=sid,
                    device=device,
                )
            )
            del base_c
            torch.cuda.empty_cache()

        all_rows.extend(sample_rows)
        pd.DataFrame(all_rows).to_parquet(out_path, index=False)
        peak_g = torch.cuda.max_memory_reserved(device) / (1024**3)
        print(f"[A2-M] DONE {sid} rows={len(sample_rows)} elapsed={time.perf_counter()-t0:.1f}s peak={peak_g:.2f}G", flush=True)
        del t_last, p_fused, prompt_obj
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[A2-M-COMPLETE] total_rows={len(all_rows)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r5"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--anchor-stride", type=int, default=4)
    args = parser.parse_args(argv)
    run_a2m_msd(args.output_dir.resolve(), args.device, args.anchor_stride)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
