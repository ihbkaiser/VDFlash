"""Evaluate Entropy-Gated Visual Logit Debiasing on DFlash-Bal and DFlash-Smatched (VDC 25K, N=25).

Formula:
    Delta b(t, h) = -alpha * max(0, H_V(t, h) - log K0),   K0 = 400.0
where H_V(t, h) is the Shannon entropy of softmax attention restricted to visual keys V.
Records exact per-layer visual entropy telemetry (H_V, K_eff_vis = exp(H_V), delta_b,
frac_gated_zero) alongside dilution diagnostics (p_V, D_h).
"""

from __future__ import annotations

import argparse
import gc
import json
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
from src.analyze.Validate_Sparrow_hypothesises.final_v22.run_logit_debias_cross_arch import (
    _eval_prefix_logits,
    _is_small_gpu,
    _load_existing_parquet,
    _load_vdc_inputs,
    _save_incremental_parquet,
    _summarize_dil_sink,
)
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import _crop_cache
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay import (
    _build_prompt_record,
)
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_experiments import _prepare_prompt
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
    load_locked_trajectories,
    partition_prompt_context_indices,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.qwen25vl_dflash_compare import _load_draft, _load_target

K0 = 400.0
ALPHAS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)

MODEL_SPECS = {
    "dflash_bal": ("DFlash-Bal", "DFlash-Bal", "DFlash-Bal-cfg"),
    "dflash_smatched": ("DFlash-Smatched", "DFlash-Smatched", "DFlash-Smatched-cfg"),
}


def _summarize_ent_sink(ent_sink: list[dict[str, Any]]) -> dict[str, float]:
    if not ent_sink:
        return {
            "h_vis_l0": float("nan"),
            "h_vis_mean": float("nan"),
            "k_eff_vis_l0": float("nan"),
            "k_eff_vis_mean": float("nan"),
            "delta_b_l0": float("nan"),
            "delta_b_mean": float("nan"),
            "frac_gated_zero_l0": float("nan"),
            "frac_gated_zero_mean": float("nan"),
        }
    return {
        "h_vis_l0": float(ent_sink[0]["h_vis_mean"]),
        "h_vis_mean": float(np.mean([e["h_vis_mean"] for e in ent_sink])),
        "k_eff_vis_l0": float(ent_sink[0]["k_eff_vis_mean"]),
        "k_eff_vis_mean": float(np.mean([e["k_eff_vis_mean"] for e in ent_sink])),
        "delta_b_l0": float(ent_sink[0]["delta_b_mean"]),
        "delta_b_mean": float(np.mean([e["delta_b_mean"] for e in ent_sink])),
        "frac_gated_zero_l0": float(ent_sink[0]["frac_gated_zero"]),
        "frac_gated_zero_mean": float(np.mean([e["frac_gated_zero"] for e in ent_sink])),
    }


@torch.inference_mode()
def run_model(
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
    capture_to_cpu = _is_small_gpu(device)

    model_label, ckpt_key, cfg_key = MODEL_SPECS[model_key]
    cohort, by_id, video_root = _load_vdc_inputs()
    sample_ids: list[str] = list(cohort["sample_ids"])
    if limit is not None:
        sample_ids = sample_ids[:limit]

    pairs_dir = WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/replay/pairs"
    trajs = load_locked_trajectories(pairs_dir, key_mode="legacy", verify_sha256=True)

    out_path = output_dir / f"{model_key}.parquet"
    all_rows, done_sids = _load_existing_parquet(out_path)
    if all(sid in done_sids for sid in sample_ids):
        print(f"[{model_key}] Already complete ({len(done_sids)} videos) -> {out_path}", flush=True)
        return

    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        device=device,
        dtype=dtype,
        attention="sdpa",
        device_map=device_str,
    )
    target_embed = target.get_input_embeddings()
    vis_ids = [
        int(v)
        for v in (getattr(target.config, "image_token_id", None), getattr(target.config, "video_token_id", None))
        if v is not None
    ]
    draft, _ = _load_draft(
        str(WORKSPACE_ROOT / CHECKPOINTS[ckpt_key]),
        str(WORKSPACE_ROOT / CHECKPOINTS[cfg_key]),
        device=device,
        dtype=dtype,
    )
    draft.config._attn_implementation = "sdpa"
    layer_ids = _target_layer_indices_for_draft(draft)
    draft_layer_ids = list(draft.target_layer_ids)
    attns = [layer.self_attn for layer in draft.layers]
    block_size = int(draft.block_size)
    mask_token_id = int(draft.mask_token_id)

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
            draft_layer_ids,
            device=("cpu" if capture_to_cpu else device),
            dtype=dtype,
        )
        del full_ids, media, prompt_obj, input_ids
        torch.cuda.empty_cache()

        d_cache = DynamicCache()
        advance_dflash_cache(
            draft, d_cache, packed_h, all_pos, target_embed, 0, prompt_len,
            device=device, draft_dtype=dtype,
        )
        cached_end = prompt_len
        anchors = list(range(0, gen_len - 1, anchor_stride))
        sample_rows: list[dict[str, Any]] = []

        def _clear_hooks() -> None:
            for a_mod in attns:
                a_mod.context_keep_indices = None
                a_mod.kv_override_fn = None
                a_mod.visual_logit_bias = None
                a_mod.entropy_gated_visual_bias = None
                a_mod.entropy_stats_sink = None
                a_mod.dilution_stats_sink = None
                a_mod.dilution_vis_mask = None

        for a_off in anchors:
            start = prompt_len + a_off
            rem = min(block_size - 1, gen_len - 1 - a_off)
            if rem <= 0:
                continue
            advance_dflash_cache(
                draft, d_cache, packed_h, all_pos, target_embed, cached_end, start,
                device=device, draft_dtype=dtype,
            )
            cached_end = start
            full_dil_mask = torch.zeros(start + block_size, dtype=torch.bool, device=device)
            full_dil_mask[vis_idx] = True

            block_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device=device)
            block_ids[0, 0] = target_ids[a_off]
            noise_emb = target_embed(block_ids).to(dtype=dtype)
            block_pos = all_pos[..., start : start + block_size]
            empty_ctx = packed_h[:, :0, :].to(device=device, dtype=dtype)
            expected_slice = target_ids[a_off + 1 : a_off + 1 + rem]

            base_row = {
                "model": model_label,
                "sample_id": sid,
                "budget": 25000,
                "L_actual": vis_count,
                "k0": K0,
                "anchor": int(a_off),
                "rem": int(rem),
            }

            arm_specs = [("Full", 0.0)] + [(f"EntBias_{alpha:.2f}", float(alpha)) for alpha in ALPHAS]
            for arm_name, alpha_val in arm_specs:
                ent_sink: list[dict[str, Any]] = []
                dil_sink: list[dict[str, Any]] = []
                for a_mod in attns:
                    a_mod.entropy_gated_visual_bias = (vis_idx, alpha_val, K0)
                    a_mod.entropy_stats_sink = ent_sink
                    a_mod.dilution_stats_sink = dil_sink
                    a_mod.dilution_vis_mask = full_dil_mask
                try:
                    dh = draft(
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
                logits = draft._compute_draft_logits(target, dh, block_ids)[0, :rem]
                ev = _eval_prefix_logits(logits, expected_slice)
                dil_stats = _summarize_dil_sink(dil_sink)
                ent_stats = _summarize_ent_sink(ent_sink)
                sample_rows.append(
                    {
                        **base_row,
                        "arm": arm_name,
                        "alpha": alpha_val,
                        **ev,
                        **dil_stats,
                        **ent_stats,
                    }
                )

        all_rows.extend(sample_rows)
        _save_incremental_parquet(out_path, all_rows)
        done_sids.add(sid)
        peak_g = torch.cuda.max_memory_reserved(device) / (1024**3)
        df_s = pd.DataFrame(sample_rows)
        tau_s = {
            arm: round(float(df_s[df_s["arm"] == arm]["accepted_prefix"].mean()), 3)
            for arm in ("Full", "EntBias_0.50", "EntBias_1.00", "EntBias_1.50", "EntBias_2.00")
        }
        k_eff_m = float(df_s[df_s["arm"] == "Full"]["k_eff_vis_mean"].mean())
        fgz_m = float(df_s[df_s["arm"] == "Full"]["frac_gated_zero_mean"].mean())
        print(
            f"[{model_key}] {idx_v}/{len(sample_ids)} DONE {sid} (L={vis_count}) "
            f"elapsed={time.perf_counter()-t0:.1f}s peak={peak_g:.2f}G "
            f"Keff_vis={k_eff_m:.0f} fgz={fgz_m:.3f} tau={tau_s}",
            flush=True,
        )
        del d_cache, packed_h, all_pos, vis_mask, vis_idx, prompt_txt_idx
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[{model_key}-COMPLETE] total_rows={len(all_rows)} out={out_path}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("dflash_bal", "dflash_smatched"), required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/entropy_gated_debias_20261223"),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--anchor-stride", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_model(args.model, out_dir, args.device, args.anchor_stride, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
