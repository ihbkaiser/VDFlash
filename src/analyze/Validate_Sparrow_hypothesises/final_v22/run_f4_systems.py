"""Wave 2 (RTX 3090 EXCLUSIVE): F4-B3 (210 ca) + F4-B2 (100 ca) = 310 systems runs."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pandas as pd
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
GLANCE_ROOT = WORKSPACE_ROOT / "externals" / "GLANCE"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, GLANCE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.build_cohort import CHECKPOINTS
from src.analyze.Validate_Sparrow_hypothesises.glance_tree_adapter import spec_generate_glance_tree
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay import _build_prompt_record
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_experiments import _prepare_prompt
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_h21_h31 import _load_records
from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
)
from src.analyze.Validate_Sparrow_hypothesises.video_compat import configure_video_reader
from src.infer.qwen25vl_dflash_compare import (
    _eos_token_ids,
    _load_draft,
    _load_target,
    _sha256_tokens,
    _target_greedy,
)
from src.train_VLM.fa_backend import (
    apply_attn_implementation,
    get_vdflash_fa_stats,
    reset_vdflash_fa_stats,
)


def _check_gpu1_idle() -> bool:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "1", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return out == ""
    except Exception:
        return True


def _pick_best_fixed_k(output_dir: Path) -> int:
    a1_path = output_dir / "f2_a1_25k.parquet"
    if not a1_path.is_file():
        return 256
    df = pd.read_parquet(a1_path)
    sm = df[(df["model"] == "DFlash-Smatched") & (df["arm"].isin(["K64", "K256", "K512", "K2048"]))]
    if sm.empty:
        return 256
    best_arm = sm.groupby("arm")["accepted_prefix"].mean().idxmax()
    return int(best_arm[1:])


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _load_done_keys(path: Path) -> set[tuple[str, str, int]]:
    keys: set[tuple[str, str, int]] = set()
    if not path.is_file():
        return keys
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            keys.add((str(r["sample_id"]), str(r["arm"]), int(r["repeat"])))
    return keys


def _run_one_arm(
    *,
    draft: Any,
    target: Any,
    prompt_obj: Any,
    ar_ref: list[int],
    stop_ids: list[int],
    max_new: int,
    mode: str,
    kwargs: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    inp = prompt_obj.inputs["input_ids"].to(device)
    pl = int(inp.shape[1])
    pos = prompt_obj.position_ids.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    reset_vdflash_fa_stats()
    if mode == "linear":
        with torch.inference_mode():
            out = draft.spec_generate(
                target, inp, max_new_tokens=max_new, stop_token_ids=stop_ids,
                temperature=0.0, position_ids=pos, target_kwargs=prompt_obj.target_kwargs,
                profile_timing=True, log_depth_diagnostics=True, **kwargs,
            )
    else:
        tree_budget = int(mode[1:])  # "G30" or "G63"
        with torch.inference_mode():
            out = spec_generate_glance_tree(
                draft, target, inp, tree_budget=tree_budget, branch_k=12,
                max_new_tokens=max_new, stop_token_ids=stop_ids, temperature=0.0,
                position_ids=pos, target_kwargs=prompt_obj.target_kwargs,
                profile_timing=True, log_depth_diagnostics=True, **kwargs,
            )
    spec_new = [int(x) for x in out[0, pl:].tolist()]
    m = dict(draft.last_speculative_metrics)
    fa = get_vdflash_fa_stats() if mode == "linear" else m.get("fa_dispatch_stats", get_vdflash_fa_stats())
    first_div = None
    if spec_new != ar_ref:
        for i, (a, b) in enumerate(zip(spec_new, ar_ref)):
            if a != b:
                first_div = {"pos": i, "spec_tok": a, "ar_tok": b}
                break
        if first_div is None:
            first_div = {"pos": min(len(spec_new), len(ar_ref)), "len_spec": len(spec_new), "len_ar": len(ar_ref)}
    n_tok = len(spec_new)
    dec_s = float(m.get("speculative_decode_time_s") or 0.0)
    return {
        "n_tokens": n_tok,
        "exact_parity": spec_new == ar_ref,
        "first_divergence": first_div,
        "ms_per_token": (dec_s * 1000.0 / n_tok) if n_tok > 0 else 0.0,
        "speculative_decode_time_s": dec_s,
        "speculative_total_time_s": float(m.get("speculative_total_time_s") or 0.0),
        "target_prefill_time_s": float(m.get("target_prefill_time_s") or 0.0),
        "visual_selection_time_s": float(m.get("visual_selection_time_s") or 0.0),
        "draft_gather_time_s": float(m.get("draft_gather_time_s") or 0.0),
        "draft_forward_time_s": float(m.get("draft_forward_time_s") or 0.0),
        "tree_build_time_s": float(m.get("tree_build_time_s") or 0.0),
        "mask_build_time_s": float(m.get("mask_build_time_s") or 0.0),
        "target_verifier_time_s": float(m.get("target_verifier_time_s") or 0.0),
        "path_compaction_time_s": float(m.get("path_compaction_time_s") or 0.0),
        "rounds": int(m["rounds"]),
        "tau_effective": float(m["tau_effective"]),
        "tau_proposal": float(m["tau_proposal"]),
        "mean_verify_len": float(m.get("mean_verify_len", 16.0 if mode == "linear" else int(mode[1:]) + 1)),
        "accepted_draft_tokens_per_round": m["accepted_draft_tokens_per_round"],
        "effective_tokens_per_round": m["effective_tokens_per_round"],
        "valid_acceptance_rounds": m["valid_acceptance_rounds"],
        "draft_kv_read_bytes_total": int(m.get("draft_kv_read_bytes_total", 0)),
        "draft_kv_resident_bytes": int(m.get("draft_kv_resident_bytes", 0)),
        "target_kv_bytes_peak": int(m.get("target_kv_bytes_peak", 0)),
        "draft_kv_bytes_peak": int(m.get("draft_kv_bytes_peak", 0)),
        "cuda_peak_allocated_bytes": int(m.get("cuda_peak_allocated_bytes", 0)),
        "cuda_peak_reserved_bytes": int(m.get("cuda_peak_reserved_bytes", 0)),
        "fa_dispatch_stats": fa,
        "index_hash": m.get("index_hash"),
        "coord_hash": m.get("coord_hash"),
        "selector_version": m.get("selector_version"),
        "depth_diagnostics": m.get("depth_diagnostics", []),
    }


def run_f4_systems(output_dir: Path, device_str: str = "cuda:0") -> None:
    check_free_disk_gib(output_dir, 10.0)
    if not _check_gpu1_idle():
        print("[WARN] Waiting for cuda:1 compute processes to exit before exclusive F4...", flush=True)
        for _ in range(60):
            if _check_gpu1_idle():
                break
            time.sleep(5)
    configure_video_reader("decord")
    device = torch.device(device_str)
    dtype = torch.bfloat16
    cohort = json.loads((output_dir / "cohort_r5.json").read_text(encoding="utf-8"))
    systems_ids: list[str] = cohort["systems_ids"]
    best_k = _pick_best_fixed_k(output_dir)
    print(f"[F4] Locked K*={best_k} from F2-A1 Smatched 25K", flush=True)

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
    resolved_attn = apply_attn_implementation(target, "vdflash_fa")
    stop_ids = _eos_token_ids(processor, target)
    smatched, _ = _load_draft(
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched"]),
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched-cfg"]),
        device=device, dtype=dtype,
    )
    bal, _ = _load_draft(
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Bal"]),
        str(WORKSPACE_ROOT / CHECKPOINTS["DFlash-Bal-cfg"]),
        device=device, dtype=dtype,
    )
    smatched.config._attn_implementation = "sdpa"
    bal.config._attn_implementation = "sdpa"

    # Warmup vdflash_fa on short 3K clip
    w_p, _, _, _ = _prepare_prompt(
        processor=processor, target=target, sample=_build_prompt_record(by_id[systems_ids[0]]),
        video_root=video_root, device=device, target_visual_tokens=3000,
        allow_out_of_tolerance=False, video_reader="decord",
    )
    with torch.inference_mode():
        _ = spec_generate_glance_tree(
            smatched, target, w_p.inputs["input_ids"].to(device), tree_budget=63, branch_k=12,
            max_new_tokens=32, stop_token_ids=stop_ids, position_ids=w_p.position_ids.to(device),
            target_kwargs=w_p.target_kwargs, profile_timing=True,
        )
    torch.cuda.synchronize(device)
    del w_p

    b3_path = output_dir / "f4_b3_profile.jsonl"
    b2_path = output_dir / "f4_b2_tree.jsonl"
    done_b3 = _load_done_keys(b3_path)
    done_b2 = _load_done_keys(b2_path)
    max_new = 256

    b3_arms = (
        ("Full", {}),
        ("Cut", {"visual_retention": 0.0}),
        ("Ret1%", {"visual_retention": 0.01}),
        ("Ret10%", {"visual_retention": 0.10}),
        (f"K{best_k}", {"visual_keep_k": best_k}),
        ("TF512_dyn", {"iso_kv_budget": 512, "iso_kv_policy": "TextFirst"}),
    )

    for sid in systems_ids:
        check_free_disk_gib(output_dir, 10.0)
        prompt_obj, _, _, _ = _prepare_prompt(
            processor=processor, target=target, sample=_build_prompt_record(by_id[sid]),
            video_root=video_root, device=device, target_visual_tokens=25000,
            allow_out_of_tolerance=False, video_reader="decord",
        )
        pl = int(prompt_obj.inputs["input_ids"].shape[1])

        # F4-B3: AR x3 + 6 baselines on Smatched G63 x3 = 21 ca/video
        ar_ref: list[int] | None = None
        for rep in range(3):
            if (sid, "AR", rep) in done_b3 and ar_ref is not None:
                continue
            torch.cuda.reset_peak_memory_stats(device)
            reset_vdflash_fa_stats()
            ar_out, ar_t = _target_greedy(target, prompt_obj, max_new_tokens=max_new, stop_token_ids=stop_ids, device=device)
            ar_new = [int(x) for x in ar_out[0, pl:].tolist()]
            if ar_ref is None:
                ar_ref = ar_new
            if (sid, "AR", rep) not in done_b3:
                n_tok = len(ar_new)
                dec_s = float(ar_t.get("decode_s", 0.0))
                rec = {
                    "model": "Target-AR", "sample_id": sid, "arm": "AR", "repeat": rep,
                    "attn_impl": resolved_attn, "n_tokens": n_tok, "ar_repeat_match": ar_new == ar_ref,
                    "decode_s": dec_s, "prefill_s": float(ar_t.get("prefill_s", 0.0)),
                    "ms_per_token": (dec_s * 1000.0 / n_tok) if n_tok > 0 else 0.0,
                    "sha256": _sha256_tokens(ar_new),
                    "fa_dispatch_stats": get_vdflash_fa_stats(),
                    "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                }
                _append_jsonl(b3_path, rec)
                done_b3.add((sid, "AR", rep))

        assert ar_ref is not None
        for arm_name, kw in b3_arms:
            for rep in range(3):
                if (sid, arm_name, rep) in done_b3:
                    continue
                res = _run_one_arm(
                    draft=smatched, target=target, prompt_obj=prompt_obj, ar_ref=ar_ref,
                    stop_ids=stop_ids, max_new=max_new, mode="G63", kwargs=kw, device=device,
                )
                rec = {"model": "DFlash-Smatched", "mode": "G63", "sample_id": sid, "arm": arm_name, "repeat": rep, "attn_impl": resolved_attn, "k_star": best_k, **res}
                _append_jsonl(b3_path, rec)
                done_b3.add((sid, arm_name, rep))
                print(f"[F4-B3] {sid} {arm_name} r={rep} tau={res['tau_effective']:.2f} ms/tok={res['ms_per_token']:.1f} parity={res['exact_parity']}", flush=True)

        # F4-B2: Smatched (Linear16, G30) + Bal (Linear16, G30, G63) x (Full, Cut) x 1 rep = 10 ca/video
        b2_specs = (
            ("DFlash-Smatched", smatched, "linear"),
            ("DFlash-Smatched", smatched, "G30"),
            ("DFlash-Bal", bal, "linear"),
            ("DFlash-Bal", bal, "G30"),
            ("DFlash-Bal", bal, "G63"),
        )
        for m_name, m_obj, mode in b2_specs:
            for vis_name, kw in (("Full", {}), ("Cut", {"visual_retention": 0.0})):
                arm_label = f"{m_name}_{mode}_{vis_name}"
                if (sid, arm_label, 0) in done_b2:
                    continue
                res = _run_one_arm(
                    draft=m_obj, target=target, prompt_obj=prompt_obj, ar_ref=ar_ref,
                    stop_ids=stop_ids, max_new=max_new, mode=mode, kwargs=kw, device=device,
                )
                rec = {"model": m_name, "mode": mode, "vis_cond": vis_name, "sample_id": sid, "arm": arm_label, "repeat": 0, "attn_impl": resolved_attn, **res}
                _append_jsonl(b2_path, rec)
                done_b2.add((sid, arm_label, 0))
                print(f"[F4-B2] {sid} {arm_label} tau={res['tau_effective']:.2f} ms/tok={res['ms_per_token']:.1f} parity={res['exact_parity']}", flush=True)

        del prompt_obj
        gc.collect()
        torch.cuda.empty_cache()

    (output_dir / "f4_summary.json").write_text(
        json.dumps({"k_star": best_k, "b3_rows": len(done_b3), "b2_rows": len(done_b2)}, indent=2),
        encoding="utf-8",
    )
    print(f"[F4-COMPLETE] b3={len(done_b3)} b2={len(done_b2)} k_star={best_k}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r5"))
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args(argv)
    run_f4_systems(args.output_dir.resolve(), args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
