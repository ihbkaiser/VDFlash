"""Wave R6-3 (RTX 3090 EXCLUSIVE): E6 Stream 2 long-decode profiling on Batch 1 (M=20, 25K).

Runs 6 arms (AR, Full, Cut, Ret1%, K256, TF512_dyn) with ``vdflash_fa`` (sdpa_fallback=0),
max_new_tokens=256, G63. Uses 3 repeats on first 10 videos + 1 repeat on remaining 10
(= 160 runs total) and logs all 6 separated timers, KV read/resident bytes, peak VRAM,
FA dispatch stats, exact parity, and first divergence.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
GLANCE_ROOT = WORKSPACE_ROOT / "externals" / "GLANCE"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, GLANCE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.build_cohort import CHECKPOINTS
from src.analyze.Validate_Sparrow_hypothesises.final_v22.r6_videomme_data import LAYOUT_SPECS
from src.analyze.Validate_Sparrow_hypothesises.final_v22.run_f4_systems import (
    _append_jsonl,
    _check_gpu1_idle,
    _load_done_keys,
    _run_one_arm,
)
from src.analyze.Validate_Sparrow_hypothesises.glance_tree_adapter import spec_generate_glance_tree
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.qwen25vl_dflash_compare import (
    _eos_token_ids,
    _load_draft,
    _load_target,
    _target_greedy,
    prepare_video_prompt,
)
from src.train_VLM.fa_backend import apply_attn_implementation


def run_r6_e6(
    output_dir: Path,
    *,
    batch_idx: int = 1,
    device_str: str = "cuda:0",
    limit: int | None = None,
) -> None:
    check_free_disk_gib(output_dir, 15.0)
    if not _check_gpu1_idle():
        print("[R6-E6 WARN] Waiting for cuda:1 compute processes to exit before exclusive timing...", flush=True)
        for _ in range(60):
            if _check_gpu1_idle():
                break
            time.sleep(5)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16

    manifest = json.loads((output_dir / "batches" / f"batch_{batch_idx}_manifest.json").read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = manifest["items"]
    if limit is not None:
        items = items[:limit]

    out_path = output_dir / "e6_stream2_profile.jsonl"
    done = _load_done_keys(out_path)
    max_new = 256
    spec = LAYOUT_SPECS["25K"]

    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct", device=device, dtype=dtype, attention="sdpa", device_map=device_str
    )
    resolved_attn = apply_attn_implementation(target, "vdflash_fa")
    stop_ids = _eos_token_ids(processor, target)
    smatched, _ = _load_draft(
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched"]),
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched-cfg"]),
        device=device, dtype=dtype,
    )
    smatched.config._attn_implementation = "sdpa"

    # Warmup vdflash_fa kernel once
    w_item = items[0]
    w_mp4 = WORKSPACE_ROOT / w_item["mp4_path"]
    w_p = prepare_video_prompt(
        processor=processor, target=target,
        record={"id": w_item["sample_id"], "video_path": str(w_mp4), "question": w_item["stream2_prompt"]},
        video_root=w_mp4.parent, device=device,
        num_frames=min(LAYOUT_SPECS["3K"]["frames"], int(w_item["num_frames"])),
        video_min_pixels=LAYOUT_SPECS["3K"]["pixels"], video_max_pixels=LAYOUT_SPECS["3K"]["pixels"],
        video_reader="decord",
    )
    with torch.inference_mode():
        _ = spec_generate_glance_tree(
            smatched, target, w_p.inputs["input_ids"].to(device), tree_budget=63, branch_k=12,
            max_new_tokens=32, stop_token_ids=stop_ids, position_ids=w_p.position_ids.to(device),
            target_kwargs=w_p.target_kwargs, profile_timing=True,
        )
    torch.cuda.synchronize(device)
    del w_p

    arms = (
        ("Full", {}),
        ("Cut", {"visual_retention": 0.0}),
        ("Ret1%", {"visual_retention": 0.01}),
        ("K256", {"visual_keep_k": 256}),
        ("TF512_dyn", {"iso_kv_budget": 512, "iso_kv_policy": "TextFirst"}),
    )

    for idx, item in enumerate(items):
        sid = str(item["sample_id"])
        n_reps = 3 if idx < 10 else 1
        if all((sid, a, r) in done for a in ("AR", *(x[0] for x in arms)) for r in range(n_reps)):
            continue
        t0 = time.perf_counter()
        check_free_disk_gib(output_dir, 15.0)
        mp4_path = WORKSPACE_ROOT / item["mp4_path"]
        p_obj = prepare_video_prompt(
            processor=processor, target=target,
            record={"id": sid, "video_path": str(mp4_path), "question": item["stream2_prompt"]},
            video_root=mp4_path.parent, device=device,
            num_frames=min(spec["frames"], int(item["num_frames"])),
            video_min_pixels=spec["pixels"], video_max_pixels=spec["pixels"],
            video_reader="decord",
        )
        pl = int(p_obj.inputs["input_ids"].shape[1])
        ar_ref: list[int] | None = None
        for rep in range(n_reps):
            if (sid, "AR", rep) not in done or ar_ref is None:
                ar_out, ar_m = _target_greedy(target, p_obj, max_new_tokens=max_new, stop_token_ids=stop_ids, device=device)
                ar_new = [int(x) for x in ar_out[0, pl:].tolist()]
                if ar_ref is None:
                    ar_ref = ar_new
                ar_dec_s = float(ar_m.get("decode_s") or ar_m.get("decode_time_s") or ar_m.get("end_to_end_s") or 0.0)
                if (sid, "AR", rep) not in done:
                    _append_jsonl(
                        out_path,
                        {
                            "sample_id": sid, "batch_idx": int(batch_idx), "duration": item["duration"],
                            "protocol": "stream2_explain_nonofficial", "model": "Qwen2.5-VL-3B",
                            "mode": "AR", "arm": "AR", "repeat": rep, "resolved_attn": resolved_attn,
                            "n_tokens": len(ar_new), "exact_parity": ar_new == ar_ref,
                            "speculative_decode_time_s": ar_dec_s,
                            "target_prefill_time_s": float(ar_m.get("prefill_s") or ar_m.get("prefill_time_s") or 0.0),
                            "ms_per_token": (ar_dec_s * 1000.0 / len(ar_new)) if ar_new else 0.0,
                            "tau_effective": 1.0,
                        },
                    )
                    done.add((sid, "AR", rep))

        assert ar_ref is not None
        for arm_name, kw in arms:
            for rep in range(n_reps):
                if (sid, arm_name, rep) in done:
                    continue
                res = _run_one_arm(
                    draft=smatched, target=target, prompt_obj=p_obj, ar_ref=ar_ref,
                    stop_ids=stop_ids, max_new=max_new, mode="G63", kwargs=kw, device=device,
                )
                fa_fb = int(res["fa_dispatch_stats"].get("sdpa_fallback", 0))
                if fa_fb > 0:
                    raise RuntimeError(f"sdpa_fallback={fa_fb} in R6-E6 {sid} {arm_name} rep={rep}")
                _append_jsonl(
                    out_path,
                    {
                        "sample_id": sid, "batch_idx": int(batch_idx), "duration": item["duration"],
                        "protocol": "stream2_explain_nonofficial", "model": "DFlash-Smatched",
                        "mode": "G63", "arm": arm_name, "repeat": rep, "resolved_attn": resolved_attn,
                        **res,
                    },
                )
                done.add((sid, arm_name, rep))

        print(f"[R6-E6] DONE {idx+1}/{len(items)} {sid} reps={n_reps} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        del p_obj
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[R6-E6-COMPLETE] wrote {out_path}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r6"))
    parser.add_argument("--batch-idx", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    run_r6_e6(args.output_dir.resolve(), batch_idx=args.batch_idx, device_str=args.device, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
