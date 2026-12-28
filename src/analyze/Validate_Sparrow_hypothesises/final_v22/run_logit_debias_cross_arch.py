"""Cross-architecture visual logit debiasing (Delta b = -alpha * log(K / K0)) runner.

Models supported:
  - dflash_bal : DFlash-Bal (3L Block-Diffusion, Qwen2.5-VL-3B, VDC 25K, N=25)
  - msd_d1     : MSD-d1 (1L AR, Qwen2.5-VL-3B, VDC 25K, N=10)
  - msd_d3     : MSD-d3 (3L AR, Qwen2.5-VL-3B, VDC 25K, N=10)
  - msd_d5     : MSD-d5 (5L AR, Qwen2.5-VL-3B, VDC 25K, N=10)
  - msd_7b     : MSD-7B (1L AR, Qwen2.5-VL-7B, VDC 13K, N=10)

Writes resumable per-model parquet files under ``--output-dir`` without modifying
``results/final_v22_r5/`` or ``results/final_v22_r6/``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.build_cohort import CHECKPOINTS
from src.analyze.Validate_Sparrow_hypothesises.final_v22.dflash_mech_ops import (
    _target_layer_indices_for_draft,
    advance_dflash_cache,
    capture_target_layers_no_full_stack,
    pack_captured_context_feature,
)
from src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_f3_a4000 import (
    append_r6_traj,
    load_r6_trajs,
)
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
    MSDSpecAdapter,
    _capture_target_hidden_layers,
    _crop_cache,
    load_diagnostic_draft_adapter,
    msd_shifted_visual_mask,
)
from src.analyze.Validate_Sparrow_hypothesises.paper_baselines_lib import load_msd_7b_draft
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay import (
    _build_prompt_record,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_experiments import _prepare_prompt
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_h21_h31 import _load_records
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
    load_locked_trajectories,
    partition_prompt_context_indices,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.qwen25vl_dflash_compare import (
    _eos_token_ids,
    _load_draft,
    _load_target,
    _sha256_tokens,
    _target_greedy,
)

K0 = 400.0
ALPHAS_QUERY = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
ALPHAS_ALL = (0.5, 1.0, 1.5, 2.0)

MSD_CHECKPOINTS: dict[str, tuple[Path, Path, int, str]] = {
    "msd_d1": (
        WORKSPACE_ROOT / "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1",
        WORKSPACE_ROOT / "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1/config.json",
        1,
        "3B",
    ),
    "msd_d3": (
        WORKSPACE_ROOT / "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d3",
        WORKSPACE_ROOT / "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d3/config.json",
        3,
        "3B",
    ),
    "msd_d5": (
        WORKSPACE_ROOT / "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d5",
        WORKSPACE_ROOT / "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d5/config.json",
        5,
        "3B",
    ),
}
MSD_7B_DIR = WORKSPACE_ROOT / "artifacts" / "MSD-Qwen2.5VL-7B-Instruct"

MODEL_LABELS = {
    "dflash_bal": "DFlash-Bal",
    "msd_d1": "MSD-d1",
    "msd_d3": "MSD-d3",
    "msd_d5": "MSD-d5",
    "msd_7b": "MSD-7B",
}


def _summarize_dil_sink(dil_sink: list[dict[str, Any]]) -> dict[str, float]:
    if not dil_sink:
        return {
            "p_v_l0": float("nan"),
            "p_v_mean": float("nan"),
            "p_v_last": float("nan"),
            "d_h_l0": float("nan"),
            "d_h_mean": float("nan"),
        }
    return {
        "p_v_l0": float(dil_sink[0]["p_v_mean"]),
        "p_v_mean": float(np.mean([d["p_v_mean"] for d in dil_sink])),
        "p_v_last": float(dil_sink[-1]["p_v_mean"]),
        "d_h_l0": float(dil_sink[0]["d_h_mean"]),
        "d_h_mean": float(np.nanmean([d["d_h_mean"] for d in dil_sink])),
    }


def _eval_prefix_logits(logits: torch.Tensor, expected_slice: list[int]) -> dict[str, Any]:
    rem = int(logits.shape[0])
    target_t = torch.as_tensor(expected_slice[:rem], dtype=torch.long, device=logits.device)
    lp = F.log_softmax(logits.float(), dim=-1)
    top1 = lp.argmax(dim=-1)
    m_t = top1 == target_t
    matches = [int(x) for x in m_t.tolist()]
    acc = 0
    for m in matches:
        if m:
            acc += 1
        else:
            break
    return {
        "accepted_prefix": int(acc),
        "hit_top1": float(m_t.float().mean().item()),
        "target_logp_mean": float(lp.gather(1, target_t[:, None]).squeeze(1).mean().item()),
    }


def _load_vdc_inputs():
    cohort = json.loads((WORKSPACE_ROOT / "results/final_v22_r5/cohort_r5.json").read_text(encoding="utf-8"))
    all_recs = _load_records(
        WORKSPACE_ROOT / "dataset/VideoDetailCaption/test.jsonl",
        WORKSPACE_ROOT / "dataset/VideoDetailCaption",
        WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/calibration/calibration.jsonl",
        "vdc",
    )
    by_id = {str(r["sample_id"]): r for r in all_recs}
    video_root = str(WORKSPACE_ROOT / "dataset/VideoDetailCaption")
    return cohort, by_id, video_root


def _is_small_gpu(device: torch.device) -> bool:
    return torch.cuda.get_device_properties(device).total_memory < 20 * (1024**3)


def _save_incremental_parquet(out_path: Path, rows: list[dict[str, Any]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_path, index=False)


def _load_existing_parquet(out_path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    if not out_path.is_file():
        return [], set()
    df = pd.read_parquet(out_path)
    rows = df.to_dict("records")
    done_sids = {str(r["sample_id"]) for r in rows}
    return rows, done_sids


@torch.inference_mode()
def run_dflash_bal(
    output_dir: Path,
    device_str: str,
    anchor_stride: int,
    limit: int | None,
) -> None:
    check_free_disk_gib(output_dir, 10.0)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16
    capture_to_cpu = _is_small_gpu(device)

    cohort, by_id, video_root = _load_vdc_inputs()
    sample_ids: list[str] = list(cohort["sample_ids"])
    if limit is not None:
        sample_ids = sample_ids[:limit]

    pairs_dir = WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/replay/pairs"
    trajs = load_locked_trajectories(pairs_dir, key_mode="legacy", verify_sha256=True)

    out_path = output_dir / "dflash_bal.parquet"
    all_rows, done_sids = _load_existing_parquet(out_path)
    if all(sid in done_sids for sid in sample_ids):
        print(f"[dflash_bal] Already complete ({len(done_sids)} videos) -> {out_path}", flush=True)
        return

    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct", device=device, dtype=dtype, attention="sdpa", device_map=device_str
    )
    target_embed = target.get_input_embeddings()
    vis_ids = [
        int(v)
        for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None))
        if v is not None
    ]
    bal, _ = _load_draft(
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Bal"]),
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Bal-cfg"]),
        device=device,
        dtype=dtype,
    )
    bal.config._attn_implementation = "sdpa"
    layer_ids = _target_layer_indices_for_draft(bal)
    bal_layer_ids = list(bal.target_layer_ids)
    attns = [layer.self_attn for layer in bal.layers]
    block_size = int(bal.block_size)
    mask_token_id = int(bal.mask_token_id)

    for idx_v, sid in enumerate(sample_ids, start=1):
        if sid in done_sids:
            continue
        t0 = time.perf_counter()
        check_free_disk_gib(output_dir, 10.0)
        torch.cuda.reset_peak_memory_stats(device)

        prompt_obj, _, _, _ = _prepare_prompt(
            processor=processor,
            target=target,
            sample=_build_prompt_record(by_id[sid]),
            video_root=video_root,
            device=device,
            target_visual_tokens=25000,
            allow_out_of_tolerance=False,
            video_reader="decord",
        )
        traj = trajs[(sid, 25000)]
        target_ids = traj["target_greedy_ids"]
        input_ids = prompt_obj.inputs["input_ids"].to(device)
        prompt_len = int(input_ids.shape[1])
        gen_len = len(target_ids)
        pos_ids = prompt_obj.position_ids.to(device)
        starts = pos_ids[:, :, -1:] + 1
        all_pos = torch.cat(
            (pos_ids, starts + torch.arange(gen_len + 32, device=device).view(1, 1, -1)),
            dim=-1,
        )
        vis_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for vid in vis_ids:
            vis_mask |= input_ids == vid
        vis_idx, prompt_txt_idx = partition_prompt_context_indices(vis_mask)
        vis_count = int(vis_idx.numel())

        full_ids = torch.cat(
            (input_ids, torch.tensor([target_ids], dtype=torch.long, device=device)),
            dim=1,
        )
        media = {
            k: v.to(device) if torch.is_tensor(v) else v
            for k, v in prompt_obj.target_kwargs.items()
            if k != "attention_mask"
        }
        with capture_target_layers_no_full_stack(target, layer_ids) as hbuf:
            _ = target(
                input_ids=full_ids,
                position_ids=all_pos[..., : prompt_len + gen_len],
                use_cache=False,
                logits_to_keep=1,
                **media,
            )
        packed_h = pack_captured_context_feature(
            hbuf["layers"],
            bal_layer_ids,
            device=("cpu" if capture_to_cpu else device),
            dtype=dtype,
        )
        del full_ids, media, prompt_obj, input_ids
        torch.cuda.empty_cache()

        d_cache = DynamicCache()
        advance_dflash_cache(
            bal, d_cache, packed_h, all_pos, target_embed, 0, prompt_len,
            device=device, draft_dtype=dtype,
        )
        cached_end = prompt_len
        anchors = list(range(0, gen_len - 1, anchor_stride))
        log_ratio = math.log(max(1.0, vis_count / K0))
        sample_rows: list[dict[str, Any]] = []

        def _clear_hooks() -> None:
            for a in attns:
                a.context_keep_indices = None
                a.kv_override_fn = None
                a.visual_logit_bias = None
                a.dilution_stats_sink = None
                a.dilution_vis_mask = None

        for a_off in anchors:
            start = prompt_len + a_off
            rem = min(block_size - 1, gen_len - 1 - a_off)
            if rem <= 0:
                continue
            advance_dflash_cache(
                bal, d_cache, packed_h, all_pos, target_embed, cached_end, start,
                device=device, draft_dtype=dtype,
            )
            cached_end = start
            gen_txt_idx = torch.arange(prompt_len, start, dtype=torch.long, device=device)
            all_txt_idx = torch.cat((prompt_txt_idx, gen_txt_idx), dim=0)
            keep_full = torch.arange(start, dtype=torch.long, device=device)
            keep_cut = all_txt_idx
            full_dil_mask = torch.zeros(start + block_size, dtype=torch.bool, device=device)
            full_dil_mask[vis_idx] = True

            block_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device=device)
            block_ids[0, 0] = target_ids[a_off]
            noise_emb = target_embed(block_ids).to(dtype=dtype)
            block_pos = all_pos[..., start : start + block_size]
            empty_ctx = packed_h[:, :0, :].to(device=device, dtype=dtype)
            expected_slice = target_ids[a_off + 1 : a_off + 1 + rem]

            base_row = {
                "model": "DFlash-Bal",
                "layers": 3,
                "target_scale": "3B",
                "sample_id": sid,
                "budget": 25000,
                "L_actual": vis_count,
                "k0": K0,
                "anchor": int(a_off),
                "rem": int(rem),
            }

            arm_specs: list[tuple[str, str, float, float, torch.Tensor, bool]] = [
                ("ref", "Full", 0.0, 0.0, keep_full, True),
            ]
            for alpha in ALPHAS_QUERY:
                arm_specs.append(
                    ("query_only", f"Bias_{alpha:.2f}", float(alpha), -float(alpha) * log_ratio, keep_full, True)
                )
            arm_specs.append(("ref", "Cut", float("nan"), float("nan"), keep_cut, False))

            for scope, arm_name, alpha_val, bval, keep_idx, collect_dil in arm_specs:
                dil_sink: list[dict[str, Any]] = []
                for a_mod in attns:
                    a_mod.context_keep_indices = keep_idx
                    a_mod.visual_logit_bias = (
                        (vis_idx, bval) if (collect_dil and bval != 0.0) else None
                    )
                    if collect_dil:
                        a_mod.dilution_stats_sink = dil_sink
                        a_mod.dilution_vis_mask = full_dil_mask
                try:
                    dh = bal(
                        target_hidden=empty_ctx,
                        noise_embedding=noise_emb,
                        position_ids=block_pos,
                        past_key_values=d_cache,
                        use_cache=True,
                        is_causal=False,
                    )
                finally:
                    _clear_hooks()
                    _crop_cache(d_cache, start)
                logits = bal._compute_draft_logits(target, dh, block_ids)[0, :rem]
                ev = _eval_prefix_logits(logits, expected_slice)
                dil_stats = _summarize_dil_sink(dil_sink)
                sample_rows.append(
                    {
                        **base_row,
                        "scope": scope,
                        "arm": arm_name,
                        "alpha": alpha_val,
                        "bias_value": bval,
                        **ev,
                        **dil_stats,
                    }
                )

        all_rows.extend(sample_rows)
        _save_incremental_parquet(out_path, all_rows)
        done_sids.add(sid)
        peak_g = torch.cuda.max_memory_reserved(device) / (1024**3)
        df_s = pd.DataFrame(sample_rows)
        summary_s = {
            arm: round(float(df_s[df_s["arm"] == arm]["accepted_prefix"].mean()), 3)
            for arm in ("Full", "Bias_1.00", "Bias_1.50", "Bias_2.00", "Cut")
        }
        print(
            f"[dflash_bal] {idx_v}/{len(sample_ids)} DONE {sid} (L={vis_count}) "
            f"elapsed={time.perf_counter()-t0:.1f}s peak={peak_g:.2f}G tau={summary_s}",
            flush=True,
        )
        del d_cache, packed_h, all_pos, vis_mask, vis_idx, prompt_txt_idx
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[dflash_bal-COMPLETE] total_rows={len(all_rows)} out={out_path}", flush=True)


@torch.inference_mode()
def _eval_msd_arms_on_cache(
    *,
    adapter: MSDSpecAdapter,
    base_cache: DynamicCache,
    cache_use_mask: bool,
    cache_bias_val: float | None,
    arm_defs: list[tuple[str, str, float, float, bool, bool, bool]],
    # (scope, arm_name, alpha_val, bias_val, q_block, zero_v, collect_dil)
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
    base_row_meta: dict[str, Any],
    device: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    tree_depth = int(adapter.tree_depth)
    committed_root_row = False
    cached_gen_committed = 0

    def _pad_vm(total_kv_len: int) -> torch.Tensor:
        pad = max(0, total_kv_len - int(shifted_vis_mask_1d.shape[0]))
        if pad == 0:
            return shifted_vis_mask_1d[:total_kv_len]
        return torch.cat((shifted_vis_mask_1d, torch.zeros(pad, dtype=torch.bool, device=device)), dim=0)

    for a in anchor_offsets:
        rem = min(tree_depth, gen_len - 1 - a)
        if rem <= 0:
            continue

        if a > 0:
            if not committed_root_row:
                cur_len_c = int(base_cache.get_seq_length())
                vm_r = _pad_vm(cur_len_c + 1)
                r_kbm = vm_r if cache_use_mask else None
                r_vb = (vm_r, float(cache_bias_val)) if cache_bias_val is not None else None
                r_qvis = torch.zeros(1, dtype=torch.bool, device=device) if (cache_use_mask or cache_bias_val is not None) else None
                adapter._layer_forward_cached(
                    p_fused_last_row,
                    position_ids=prefill_pos_last_row,
                    past_key_values=base_cache,
                    key_block_mask=r_kbm,
                    query_is_visual=r_qvis,
                    visual_logit_bias=r_vb,
                )
                committed_root_row = True
            if a - 1 > cached_gen_committed:
                cond_adv = target_last_h[:, prompt_len + cached_gen_committed : prompt_len + a - 1, :]
                tok_adv = torch.tensor([target_ids[cached_gen_committed + 1 : a]], dtype=torch.long, device=device)
                adv_pos = draft_pos[..., gen_pos_base + cached_gen_committed : gen_pos_base + a - 1]
                adv_q_len = int(tok_adv.shape[1])
                cur_len_c = int(base_cache.get_seq_length())
                vm_adv = _pad_vm(cur_len_c + adv_q_len)
                adv_kbm = vm_adv if cache_use_mask else None
                adv_vb = (vm_adv, float(cache_bias_val)) if cache_bias_val is not None else None
                adv_qvis = torch.zeros(adv_q_len, dtype=torch.bool, device=device) if (cache_use_mask or cache_bias_val is not None) else None
                adapter._layer_forward_cached(
                    adapter._step_fused_inputs(cond_hidden=cond_adv, next_token_ids=tok_adv, target_embed=target_embed),
                    position_ids=adv_pos,
                    past_key_values=base_cache,
                    key_block_mask=adv_kbm,
                    query_is_visual=adv_qvis,
                    visual_logit_bias=adv_vb,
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
        exp = target_ids[a + 1 : a + 1 + rem]

        for scope, arm_name, alpha_val, bval, q_block, zero_v, collect_dil in arm_defs:
            zvi = shifted_vis_indices if zero_v else None
            use_vb = (not q_block) and (not zero_v) and math.isfinite(bval) and (bval != 0.0 or collect_dil)
            q_qvis = torch.zeros(1, dtype=torch.bool, device=device) if (q_block or use_vb) else None
            dil_sink: list[dict[str, Any]] = []
            try:
                block_logits = []
                vm_0 = _pad_vm(entry_len + 1)
                cur_kbm = vm_0 if q_block else None
                cur_vb = (vm_0, float(bval)) if use_vb else None
                cur_h = adapter._layer_forward_cached(
                    adapter._step_fused_inputs(cond_hidden=cond, next_token_ids=tok, target_embed=target_embed),
                    position_ids=step_pos,
                    past_key_values=base_cache,
                    key_block_mask=cur_kbm,
                    query_is_visual=q_qvis,
                    zero_value_indices=zvi,
                    visual_logit_bias=cur_vb,
                    dilution_stats_sink=(dil_sink if (collect_dil and cur_vb is not None) else None),
                )
                block_logits.append(target_lm_head(cur_h)[0, 0].float())
                for s_idx in range(1, rem):
                    tok_s = torch.tensor([[target_ids[a + s_idx]]], dtype=torch.long, device=device)
                    pos_s = draft_pos[..., gen_pos_base + a + s_idx - 1 : gen_pos_base + a + s_idx]
                    vm_s = _pad_vm(int(base_cache.get_seq_length()) + 1)
                    s_kbm = vm_s if q_block else None
                    s_vb = (vm_s, float(bval)) if (use_vb and bval != 0.0) else None
                    cur_h = adapter._layer_forward_cached(
                        adapter._step_fused_inputs(cond_hidden=cur_h, next_token_ids=tok_s, target_embed=target_embed),
                        position_ids=pos_s,
                        past_key_values=base_cache,
                        key_block_mask=s_kbm,
                        query_is_visual=q_qvis,
                        zero_value_indices=zvi,
                        visual_logit_bias=s_vb,
                    )
                    block_logits.append(target_lm_head(cur_h)[0, 0].float())
                logits_t = torch.stack(block_logits, dim=0)
            finally:
                _crop_cache(base_cache, entry_len)

            ev = _eval_prefix_logits(logits_t, exp)
            dil_stats = _summarize_dil_sink(dil_sink)
            rows.append(
                {
                    **base_row_meta,
                    "scope": scope,
                    "arm": arm_name,
                    "alpha": float(alpha_val),
                    "bias_value": float(bval),
                    "anchor": int(a),
                    "rem": int(rem),
                    **ev,
                    **dil_stats,
                }
            )
    return rows


@torch.inference_mode()
def run_msd(
    model_key: str,
    output_dir: Path,
    device_str: str,
    anchor_stride: int,
    limit: int | None,
) -> None:
    check_free_disk_gib(output_dir, 10.0)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16
    is_7b = model_key == "msd_7b"
    capture_to_cpu = is_7b or _is_small_gpu(device)
    budget = 13000 if is_7b else 25000

    cohort, by_id, video_root = _load_vdc_inputs()
    systems_ids: list[str] = list(cohort["systems_ids"])
    if limit is not None:
        systems_ids = systems_ids[:limit]

    out_path = output_dir / f"{model_key}.parquet"
    all_rows, done_sids = _load_existing_parquet(out_path)
    if all(sid in done_sids for sid in systems_ids):
        print(f"[{model_key}] Already complete ({len(done_sids)} videos) -> {out_path}", flush=True)
        return

    if is_7b:
        target_name = "Qwen/Qwen2.5-VL-7B-Instruct"
        n_layers = 1
        target_scale = "7B"
        traj_7b_path = output_dir / "traj_vdc13k_7b.jsonl.gz"
        trajs_7b = load_r6_trajs(traj_7b_path)
        trajs_3b = None
    else:
        target_name = "Qwen/Qwen2.5-VL-3B-Instruct"
        ckpt_dir, ckpt_cfg, n_layers, target_scale = MSD_CHECKPOINTS[model_key]
        trajs_3b = load_locked_trajectories(
            WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/replay/pairs",
            key_mode="legacy",
            verify_sha256=True,
        )
        traj_7b_path = None
        trajs_7b = None

    processor, target, _ = _load_target(
        target_name, device=device, dtype=dtype, attention="sdpa", device_map=device_str
    )
    target_embed = target.get_input_embeddings()
    target_lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()
    stop_ids = _eos_token_ids(processor, target)
    vis_ids = [
        int(v)
        for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None))
        if v is not None
    ]

    if is_7b:
        draft = load_msd_7b_draft(MSD_7B_DIR, device=device, dtype=dtype)
        draft.embed_tokens = None  # type: ignore[assignment]
        torch.cuda.empty_cache()
        adapter = MSDSpecAdapter(
            draft, MSD_7B_DIR / "pytorch_model.bin", MSD_7B_DIR / "config.json", rope_mode="1d"
        )
    else:
        adapter = load_diagnostic_draft_adapter(ckpt_dir, ckpt_cfg, device=device, dtype=dtype)

    model_label = MODEL_LABELS[model_key]
    multi_layer = n_layers > 1

    for idx_v, sid in enumerate(systems_ids, start=1):
        if sid in done_sids:
            continue
        t0 = time.perf_counter()
        check_free_disk_gib(output_dir, 10.0)
        torch.cuda.reset_peak_memory_stats(device)

        prompt_obj, _, _, _ = _prepare_prompt(
            processor=processor,
            target=target,
            sample=_build_prompt_record(by_id[sid]),
            video_root=video_root,
            device=device,
            target_visual_tokens=budget,
            allow_out_of_tolerance=False,
            video_reader="decord",
        )
        input_ids = prompt_obj.inputs["input_ids"].to(device)
        prompt_len = int(input_ids.shape[1])

        if is_7b:
            assert trajs_7b is not None and traj_7b_path is not None
            if sid not in trajs_7b:
                gen_out, _ = _target_greedy(
                    target, prompt_obj, max_new_tokens=256, stop_token_ids=stop_ids, device=device
                )
                g_ids = [int(x) for x in gen_out[0, prompt_len:].tolist()]
                vm_tmp = torch.zeros_like(input_ids, dtype=torch.bool)
                for vid in vis_ids:
                    vm_tmp |= input_ids == vid
                t_rec = {
                    "record_type": "vdc13k_7b_logit_debias",
                    "model": model_label,
                    "sample_id": sid,
                    "budget": int(budget),
                    "prompt_length": prompt_len,
                    "visual_count": int(vm_tmp.sum().item()),
                    "video_grid_thw": prompt_obj.video_grid_thw,
                    "target_greedy_ids": g_ids,
                    "target_greedy_ids_sha256": _sha256_tokens(g_ids),
                }
                append_r6_traj(traj_7b_path, t_rec)
                trajs_7b[sid] = t_rec
                del gen_out
                torch.cuda.empty_cache()
            target_ids = [int(x) for x in trajs_7b[sid]["target_greedy_ids"]]
        else:
            assert trajs_3b is not None
            target_ids = [int(x) for x in trajs_3b[(sid, 25000)]["target_greedy_ids"]]

        gen_len = len(target_ids)
        pos_ids = prompt_obj.position_ids.to(device)
        starts = pos_ids[:, :, -1:] + 1
        all_pos = torch.cat(
            (pos_ids, starts + torch.arange(gen_len + 32, device=device).view(1, 1, -1)),
            dim=-1,
        )
        full_ids = torch.cat(
            (input_ids, torch.tensor([target_ids], dtype=torch.long, device=device)),
            dim=1,
        )
        media = {
            k: v.to(device) if torch.is_tensor(v) else v
            for k, v in prompt_obj.target_kwargs.items()
            if k != "attention_mask"
        }

        with _capture_target_hidden_layers(target, capture_embed=True) as hbuf:
            _ = target(
                input_ids=full_ids,
                position_ids=all_pos[..., : prompt_len + gen_len],
                use_cache=False,
                logits_to_keep=1,
                **media,
            )
        t_last = hbuf["last"].detach().cpu() if capture_to_cpu else hbuf["last"]
        t_first = hbuf["first"].detach().cpu() if capture_to_cpu else hbuf["first"]
        del full_ids, media, prompt_obj
        torch.cuda.empty_cache()

        t_last_gpu = t_last.to(device=device, dtype=dtype)
        t_first_gpu = t_first.to(device=device, dtype=dtype)
        del t_last, t_first

        vis_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for vid in vis_ids:
            vis_mask |= input_ids == vid
        vis_count = int(vis_mask.sum().item())
        shifted_vm = msd_shifted_visual_mask(vis_mask)[0]
        shifted_vis_indices = torch.nonzero(shifted_vm, as_tuple=False).flatten()
        full_keep = torch.arange(prompt_len, dtype=torch.long, device=device)
        anchor_tok = torch.tensor([[target_ids[0]]], dtype=torch.long, device=device)
        draft_pos, prefill_pos, gen_pos_base = adapter._draft_position_plan(
            all_pos=all_pos,
            prompt_len=prompt_len,
            keep_pos=full_keep,
            tail_len=gen_len + int(adapter.tree_depth) + 4,
            device=device,
        )
        p_fused = adapter._prefill_fused_inputs(
            target_embed=target_embed,
            input_ids=input_ids,
            keep_pos=full_keep,
            anchor=anchor_tok,
            target_last_h=t_last_gpu[:, :prompt_len, :],
            target_first_h=t_first_gpu[:, :prompt_len, :],
            target_mid_h=None,
            visual_mask=vis_mask,
            zero_visual=False,
        )
        del t_first_gpu, input_ids, vis_mask
        torch.cuda.empty_cache()

        anchors = list(range(0, gen_len - 1, anchor_stride))
        log_ratio = math.log(max(1.0, vis_count / K0))
        base_meta = {
            "model": model_label,
            "layers": int(n_layers),
            "target_scale": target_scale,
            "sample_id": sid,
            "budget": int(budget),
            "L_actual": vis_count,
            "k0": K0,
        }
        sample_rows: list[dict[str, Any]] = []

        # 1. Shared Cache Full: FF (with dilution stats), FV0, FM, Bias-Q
        full_arms: list[tuple[str, str, float, float, bool, bool, bool]] = [
            ("ref", "FF", 0.0, 0.0, False, False, True),
            ("ref", "FV0", float("nan"), float("nan"), False, True, False),
            ("ref", "FM", float("nan"), float("nan"), True, False, False),
        ]
        for alpha in ALPHAS_QUERY:
            full_arms.append(
                ("query_only", f"BiasQ_{alpha:.2f}", float(alpha), -float(alpha) * log_ratio, False, False, True)
            )
        c_full = DynamicCache()
        adapter._layer_forward_cached(
            p_fused[:, : prompt_len - 1, :],
            position_ids=prefill_pos[..., : prompt_len - 1],
            past_key_values=c_full,
            chunk_size=2048,
        )
        sample_rows.extend(
            _eval_msd_arms_on_cache(
                adapter=adapter,
                base_cache=c_full,
                cache_use_mask=False,
                cache_bias_val=None,
                arm_defs=full_arms,
                p_fused_last_row=p_fused[:, prompt_len - 1 : prompt_len, :],
                prefill_pos_last_row=prefill_pos[..., prompt_len - 1 : prompt_len],
                prompt_len=prompt_len,
                gen_len=gen_len,
                target_last_h=t_last_gpu,
                target_embed=target_embed,
                target_lm_head=target_lm_head,
                draft_pos=draft_pos,
                gen_pos_base=gen_pos_base,
                target_ids=target_ids,
                anchor_offsets=anchors,
                shifted_vis_mask_1d=shifted_vm,
                shifted_vis_indices=shifted_vis_indices,
                base_row_meta=base_meta,
                device=device,
            )
        )
        del c_full
        torch.cuda.empty_cache()

        # 2. Multi-layer only (MSD-d3, MSD-d5): Cache Mask (MF, MM) + Bias-All (cache_and_query)
        bias_all_times: dict[str, float] = {}
        if multi_layer:
            c_mask = DynamicCache()
            adapter._layer_forward_cached(
                p_fused[:, : prompt_len - 1, :],
                position_ids=prefill_pos[..., : prompt_len - 1],
                past_key_values=c_mask,
                key_block_mask=shifted_vm[: prompt_len - 1],
                query_is_visual=shifted_vm[: prompt_len - 1],
                chunk_size=2048,
            )
            sample_rows.extend(
                _eval_msd_arms_on_cache(
                    adapter=adapter,
                    base_cache=c_mask,
                    cache_use_mask=True,
                    cache_bias_val=None,
                    arm_defs=[
                        ("ref", "MF", float("nan"), float("nan"), False, False, False),
                        ("ref", "MM", float("nan"), float("nan"), True, False, False),
                    ],
                    p_fused_last_row=p_fused[:, prompt_len - 1 : prompt_len, :],
                    prefill_pos_last_row=prefill_pos[..., prompt_len - 1 : prompt_len],
                    prompt_len=prompt_len,
                    gen_len=gen_len,
                    target_last_h=t_last_gpu,
                    target_embed=target_embed,
                    target_lm_head=target_lm_head,
                    draft_pos=draft_pos,
                    gen_pos_base=gen_pos_base,
                    target_ids=target_ids,
                    anchor_offsets=anchors,
                    shifted_vis_mask_1d=shifted_vm,
                    shifted_vis_indices=shifted_vis_indices,
                    base_row_meta=base_meta,
                    device=device,
                )
            )
            del c_mask
            torch.cuda.empty_cache()

            for alpha in ALPHAS_ALL:
                tb = time.perf_counter()
                bval = -float(alpha) * log_ratio
                c_ba = DynamicCache()
                adapter._layer_forward_cached(
                    p_fused[:, : prompt_len - 1, :],
                    position_ids=prefill_pos[..., : prompt_len - 1],
                    past_key_values=c_ba,
                    query_is_visual=shifted_vm[: prompt_len - 1],
                    visual_logit_bias=(shifted_vm[: prompt_len - 1], bval),
                    chunk_size=1024,
                )
                sample_rows.extend(
                    _eval_msd_arms_on_cache(
                        adapter=adapter,
                        base_cache=c_ba,
                        cache_use_mask=False,
                        cache_bias_val=bval,
                        arm_defs=[
                            ("cache_and_query", f"BiasAll_{alpha:.2f}", float(alpha), bval, False, False, True),
                        ],
                        p_fused_last_row=p_fused[:, prompt_len - 1 : prompt_len, :],
                        prefill_pos_last_row=prefill_pos[..., prompt_len - 1 : prompt_len],
                        prompt_len=prompt_len,
                        gen_len=gen_len,
                        target_last_h=t_last_gpu,
                        target_embed=target_embed,
                        target_lm_head=target_lm_head,
                        draft_pos=draft_pos,
                        gen_pos_base=gen_pos_base,
                        target_ids=target_ids,
                        anchor_offsets=anchors,
                        shifted_vis_mask_1d=shifted_vm,
                        shifted_vis_indices=shifted_vis_indices,
                        base_row_meta=base_meta,
                        device=device,
                    )
                )
                bias_all_times[f"{alpha:.2f}"] = round(time.perf_counter() - tb, 2)
                del c_ba
                torch.cuda.empty_cache()

        all_rows.extend(sample_rows)
        _save_incremental_parquet(out_path, all_rows)
        done_sids.add(sid)
        peak_g = torch.cuda.max_memory_reserved(device) / (1024**3)
        df_s = pd.DataFrame(sample_rows)
        key_arms = ["FF", "FV0", "FM", "BiasQ_1.50", "BiasQ_2.00"]
        if multi_layer:
            key_arms += ["MF", "MM", "BiasAll_1.50", "BiasAll_2.00"]
        tau_s = {
            a: round(float(df_s[df_s["arm"] == a]["accepted_prefix"].mean()), 3)
            for a in key_arms
            if (df_s["arm"] == a).any()
        }
        ba_str = f" bias_all_s={bias_all_times}" if bias_all_times else ""
        print(
            f"[{model_key}] {idx_v}/{len(systems_ids)} DONE {sid} (L={vis_count}, gen={gen_len}) "
            f"elapsed={time.perf_counter()-t0:.1f}s peak={peak_g:.2f}G{ba_str} tau={tau_s}",
            flush=True,
        )
        del t_last_gpu, p_fused, all_pos, shifted_vm, shifted_vis_indices
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[{model_key}-COMPLETE] total_rows={len(all_rows)} out={out_path}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("dflash_bal", "msd_d1", "msd_d3", "msd_d5", "msd_7b"),
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/logit_debias_cross_arch_20261223"),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--anchor-stride", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.model == "dflash_bal":
        run_dflash_bal(out_dir, args.device, args.anchor_stride, args.limit)
    else:
        run_msd(args.model, out_dir, args.device, args.anchor_stride, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
