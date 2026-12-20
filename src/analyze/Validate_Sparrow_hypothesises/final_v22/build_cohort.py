"""Build stratified FINAL v2.2 R5 cohort (N=25, N=10 systems, N=2 smoke) and Q0 audit."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
from typing import Any

import decord

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.infer.qwen25vl_dflash_compare import _sha256_tokens


EXCLUDED_SAMPLES = {
    "v_9eniCub7u60",  # portrait 360x270 (transposed video_grid_thw vs landscape 4:3)
    "v_wFVukrQfQhI",  # portrait 1280x720
    "v_ZSdnDVGXU3k",  # L13 outlier (11856 vs 12960)
}

CHECKPOINTS: dict[str, str] = {
    "DFlash-Smatched": "artifacts/outputs-sparrow-dflash-3b/outputs/phase2/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3-step6372/training_state.pt",
    "DFlash-Smatched-cfg": "configs/dflash_configs/balanced.json",
    "DFlash-Bal": "dataset/qwen25vl-3b-depth1-depth3/qwen25vl-3b-dflash-llava68k-h32-depth3-latest/training_state.pt",
    "DFlash-Bal-cfg": "configs/dflash_configs/balanced.json",
    "MSD-d5": "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d5",
    "MSD-d5-cfg": "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d5/config.json",
}


def _file_quick_hash(path: Path) -> str:
    """Hash file metadata + first/last 1 MiB for fast reproducible checkpoint auditing."""
    if path.is_dir():
        for cand in ("pytorch_model.bin", "model.safetensors", "training_state.pt"):
            p = path / cand
            if p.is_file():
                path = p
                break
    h = hashlib.sha256()
    if path.is_file():
        st = path.stat()
        h.update(f"{path.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
        with path.open("rb") as f:
            h.update(f.read(1024 * 1024))
            if st.st_size > 2 * 1024 * 1024:
                f.seek(st.st_size - 1024 * 1024)
                h.update(f.read(1024 * 1024))
        return h.hexdigest()
    return "missing"


def _stratified_sample(rows: list[dict[str, Any]], k: int, rng: random.Random) -> list[dict[str, Any]]:
    """Select k items stratified by duration tertile and traj25k length (>=256 vs <256)."""
    if len(rows) < k:
        raise ValueError(f"Requested {k} items from pool of {len(rows)}")
    ordered = sorted(rows, key=lambda r: (r["duration_s"], r["sample_id"]))
    n = len(ordered)
    buckets: dict[tuple[int, bool], list[dict[str, Any]]] = {}
    for i, r in enumerate(ordered):
        tertile = min(2, (i * 3) // n)
        is_full = r["traj_25k_len"] >= 256
        buckets.setdefault((tertile, is_full), []).append(r)
    for b_rows in buckets.values():
        rng.shuffle(b_rows)

    selected: list[dict[str, Any]] = []
    # Proportional quotas with largest remainder
    raw_q = {key: (len(vals) * k) / n for key, vals in buckets.items()}
    quotas = {key: int(q) for key, q in raw_q.items()}
    rem = k - sum(quotas.values())
    for key in sorted(raw_q, key=lambda x: (-(raw_q[x] - quotas[x]), x)):
        if rem <= 0:
            break
        if quotas[key] < len(buckets[key]):
            quotas[key] += 1
            rem -= 1
    for key in sorted(buckets):
        selected.extend(buckets[key][: quotas[key]])
    return sorted(selected, key=lambda r: (r["duration_s"], r["sample_id"]))


def _make_pair_cycles(group_name: str, items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Partition items into disjoint 2-video pairs and at most one 3-video cycle."""
    n = len(items)
    if n < 2:
        raise ValueError(f"Group {group_name} needs >= 2 videos for non-self donor swaps")
    # Pair by shuffled order (seeded before calling) so donor durations are mixed
    cycles: list[dict[str, Any]] = []
    donor_map: dict[str, str] = {}
    idx = 0
    while idx < n:
        rem = n - idx
        if rem == 3:
            c = [items[idx]["sample_id"], items[idx + 1]["sample_id"], items[idx + 2]["sample_id"]]
            cycles.append({"group": group_name, "type": "cycle3", "members": c})
            donor_map[c[0]] = c[1]
            donor_map[c[1]] = c[2]
            donor_map[c[2]] = c[0]
            idx += 3
        else:
            c = [items[idx]["sample_id"], items[idx + 1]["sample_id"]]
            cycles.append({"group": group_name, "type": "pair2", "members": c})
            donor_map[c[0]] = c[1]
            donor_map[c[1]] = c[0]
            idx += 2
    for sid, donor in donor_map.items():
        if sid == donor:
            raise RuntimeError(f"Self-swap detected for {sid}")
    return cycles, donor_map


def build_cohort_and_audit(
    *,
    output_dir: Path,
    calibration_path: Path,
    cohort_path: Path,
    pairs_dir: Path,
    hist_replay_dir: Path,
    seed: int = 20261219,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    cal_rows = [json.loads(line) for line in calibration_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_sb = {(str(r["sample_id"]), int(r["target_visual_tokens"])): r for r in cal_rows}
    all_cohort_ids = json.loads(cohort_path.read_text(encoding="utf-8"))["sample_ids"]

    # Audit canonical Adaptive pairs (cap 256)
    traj_index: dict[tuple[str, int], dict[str, Any]] = {}
    sha_failures: list[str] = []
    for p in sorted(pairs_dir.glob("*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            meta = json.loads(f.readline())
        if meta.get("record_type") != "pair_meta":
            continue
        sid = str(meta["sample_id"])
        b = int(meta["target_visual_tokens"])
        ids = [int(x) for x in meta["target_greedy_ids"]]
        sha_exp = str(meta["target_greedy_ids_sha256"])
        sha_act = _sha256_tokens(ids)
        if sha_act != sha_exp:
            sha_failures.append(str(p))
        traj_index[(sid, b)] = {
            "path": str(p),
            "len": len(ids),
            "prompt_length": int(meta["prompt_length"]),
            "vis_count": len(meta["visual_positions"]),
            "sha256": sha_exp,
        }
    if sha_failures:
        raise RuntimeError(f"Canonical trajectory SHA256 failures: {sha_failures}")

    # Collect clean 48f landscape pool
    pool_4_3: list[dict[str, Any]] = []
    pool_16_9: list[dict[str, Any]] = []
    excluded_seen: list[str] = []
    for sid in all_cohort_ids:
        if sid in EXCLUDED_SAMPLES:
            excluded_seen.append(sid)
            continue
        r25 = by_sb.get((sid, 25000))
        r13 = by_sb.get((sid, 13000))
        r3 = by_sb.get((sid, 3000))
        if not (r25 and r13 and r3):
            continue
        if r25["candidate_settings"]["frames"] != 48 or r13["candidate_settings"]["frames"] != 48:
            continue
        l25 = int(r25["actual_visual_tokens"])
        l13 = int(r13["actual_visual_tokens"])
        if (l25, l13) not in ((24864, 12960), (24192, 14256)):
            continue
        vp = Path(r25["video_path"])
        vr = decord.VideoReader(str(vp))
        h, w = vr[0].shape[:2]
        dur = len(vr) / max(float(vr.get_avg_fps()), 1e-6)
        if h >= w:
            # Exclude vertical/square videos (landscape only)
            excluded_seen.append(f"{sid}:portrait_{h}x{w}")
            continue
        entry = {
            "sample_id": sid,
            "group": "4:3" if l25 == 24864 else "16:9",
            "video_path": str(vp),
            "height": int(h),
            "width": int(w),
            "duration_s": round(float(dur), 3),
            "L_25k": l25,
            "L_13k_C": l13,
            "L_13k_A_expected": l25 // 2,
            "a_vs_c_rel_diff_pct": round(abs((l25 // 2) - l13) / l13 * 100.0, 2),
            "settings_25k": r25["candidate_settings"],
            "settings_13k_C": r13["candidate_settings"],
            "settings_13k_A": {
                "frames": 24,
                "min_pixels": int(r25["candidate_settings"]["min_pixels"]),
                "max_pixels": int(r25["candidate_settings"]["max_pixels"]),
            },
            "settings_3k": r3["candidate_settings"],
            "traj_25k_len": traj_index[(sid, 25000)]["len"],
            "traj_3k_len": traj_index[(sid, 3000)]["len"],
            "traj_25k_sha256": traj_index[(sid, 25000)]["sha256"],
            "traj_3k_sha256": traj_index[(sid, 3000)]["sha256"],
            "traj_25k_path": traj_index[(sid, 25000)]["path"],
            "traj_3k_path": traj_index[(sid, 3000)]["path"],
        }
        if entry["group"] == "4:3":
            pool_4_3.append(entry)
        else:
            pool_16_9.append(entry)

    # Check exact pool counts expected (18 4:3, 17 16:9; guard robustly if slight variation)
    sel_4_3 = _stratified_sample(pool_4_3, 13, rng)
    sel_16_9 = _stratified_sample(pool_16_9, 12, rng)

    # Shuffle within each group before pairing so donors span durations
    shuf_4_3 = list(sel_4_3)
    shuf_16_9 = list(sel_16_9)
    rng.shuffle(shuf_4_3)
    rng.shuffle(shuf_16_9)
    cycles_4_3, donor_4_3 = _make_pair_cycles("4:3", shuf_4_3)
    cycles_16_9, donor_16_9 = _make_pair_cycles("16:9", shuf_16_9)
    pair_cycles = cycles_4_3 + cycles_16_9
    donor_map = {**donor_4_3, **donor_16_9}

    selected_25 = sel_4_3 + sel_16_9
    sample_ids_25 = [r["sample_id"] for r in selected_25]
    assert len(set(sample_ids_25)) == 25, "Duplicate IDs in N=25 cohort"

    # Stratified N=10 systems subset (5 from 4:3, 5 from 16:9)
    sys_4_3 = _stratified_sample(sel_4_3, 5, rng)
    sys_16_9 = _stratified_sample(sel_16_9, 5, rng)
    systems_ids = [r["sample_id"] for r in (sys_4_3 + sys_16_9)]
    assert len(set(systems_ids)) == 10 and set(systems_ids).issubset(set(sample_ids_25))

    # Smoke N=2 (1 from 4:3 + 1 from 16:9 inside systems_ids, prefer traj_25k >= 256)
    s_4_3_cand = sorted(sys_4_3, key=lambda r: (-(r["traj_25k_len"] >= 256), r["duration_s"]))[0]
    s_16_9_cand = sorted(sys_16_9, key=lambda r: (-(r["traj_25k_len"] >= 256), r["duration_s"]))[0]
    smoke_ids = [s_4_3_cand["sample_id"], s_16_9_cand["sample_id"]]

    # Verify historical replay files exist for all 25 selected videos
    hist_audit: dict[str, dict[str, int]] = {}
    for model_name, budgets in (("DFlash-Smatched", (3000, 25000)), ("DFlash-Bal", (25000,))):
        for b in budgets:
            ok_cnt = 0
            for sid in sample_ids_25:
                fp = hist_replay_dir / model_name / f"{sid}.v{b}.jsonl.gz"
                if fp.is_file():
                    with gzip.open(fp, "rt", encoding="utf-8") as f:
                        first = json.loads(f.readline())
                    if first.get("status") == "ok":
                        ok_cnt += 1
            hist_audit[f"{model_name}_b{b}"] = {"ok": ok_cnt, "total": len(sample_ids_25)}

    ckpt_audit: dict[str, dict[str, Any]] = {}
    missing_ckpts: list[str] = []
    for k, rel in CHECKPOINTS.items():
        p = WORKSPACE_ROOT / rel
        exists = p.exists()
        if not exists:
            missing_ckpts.append(rel)
        ckpt_audit[k] = {
            "path": rel,
            "exists": exists,
            "quick_sha256": _file_quick_hash(p) if exists else "missing",
        }

    disk_free_gib = shutil.disk_usage(str(WORKSPACE_ROOT)).free / (1024**3)

    cohort_payload = {
        "version": "final_v22_r5_cohort_v1",
        "seed": seed,
        "pool_sizes": {"4:3": len(pool_4_3), "16:9": len(pool_16_9)},
        "excluded_samples": excluded_seen,
        "sample_ids": sample_ids_25,
        "systems_ids": systems_ids,
        "smoke_ids": smoke_ids,
        "pair_cycles": pair_cycles,
        "donor_map": donor_map,
        "entries": {r["sample_id"]: r for r in selected_25},
        "a1b_note": "0/25 exact L_A == L_C; 4:3 differs by 4.07% (12432 vs 12960), 16:9 differs by 15.15% (12096 vs 14256). Report A-C as approximate-budget only.",
    }
    (output_dir / "cohort_r5.json").write_text(json.dumps(cohort_payload, indent=2), encoding="utf-8")

    audit_ok = (
        not missing_ckpts
        and not sha_failures
        and disk_free_gib >= 10.0
        and all(v["ok"] == 25 for v in hist_audit.values())
        and len(sample_ids_25) == 25
        and len(systems_ids) == 10
        and len(smoke_ids) == 2
        and all(donor_map[sid] != sid for sid in sample_ids_25)
    )
    audit_payload = {
        "status": "ok" if audit_ok else "fail",
        "disk_free_gib": round(disk_free_gib, 2),
        "canonical_pairs_checked": len(traj_index),
        "canonical_sha256_failures": sha_failures,
        "checkpoints": ckpt_audit,
        "missing_checkpoints": missing_ckpts,
        "historical_replay_audit": hist_audit,
        "cohort_counts": {
            "n_total": len(sample_ids_25),
            "n_4_3": len(sel_4_3),
            "n_16_9": len(sel_16_9),
            "n_systems": len(systems_ids),
            "n_smoke": len(smoke_ids),
            "n_cycles": len(pair_cycles),
        },
        "a1b_rel_diffs_pct": {
            "4:3": sorted({r["a_vs_c_rel_diff_pct"] for r in sel_4_3}),
            "16:9": sorted({r["a_vs_c_rel_diff_pct"] for r in sel_16_9}),
        },
    }
    (output_dir / "audit.json").write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    return audit_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r5"))
    parser.add_argument("--calibration", type=Path, default=Path("results/adaptive_retention_collection_20261120/calibration/calibration.jsonl"))
    parser.add_argument("--cohort-selection", type=Path, default=Path("results/adaptive_retention_collection_20261120/calibration/cohort_selection.json"))
    parser.add_argument("--pairs-dir", type=Path, default=Path("results/adaptive_retention_collection_20261120/replay/pairs"))
    parser.add_argument("--hist-replay-dir", type=Path, default=Path("results/visual_text_cross_replay_full"))
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args(argv)

    res = build_cohort_and_audit(
        output_dir=args.output_dir.resolve(),
        calibration_path=args.calibration.resolve(),
        cohort_path=args.cohort_selection.resolve(),
        pairs_dir=args.pairs_dir.resolve(),
        hist_replay_dir=args.hist_replay_dir.resolve(),
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
