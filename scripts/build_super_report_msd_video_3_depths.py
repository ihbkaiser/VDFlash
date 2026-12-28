"""Build consolidated MSD Video Phase-2 (1L vs 3L vs 5L) diagnostic report, tables, figures, and PDF.

Follows the layout of ``markdown/Sieu_tonghop_danhgia_checkpoints/`` and
``markdown/Sieu_tonghop_MSD_1_3_5_layers/`` for the three Shared-AR 1D-RoPE
video-trained Phase-2 MSD checkpoints on ``Qwen/Qwen2.5-VL-3B-Instruct``:
  - ``msd_d1`` (1L, 1,593 videos, epoch 20)
  - ``msd_d3`` (3L, 1,593 videos, epoch 20)
  - ``msd_d5`` (5L, 1,593 videos, epoch 20)

Also computes a dedicated **Video Phase-2 (ep 20) vs Image Phase-2 (ep 40)** comparison
section against ``markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/`` when present.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.build_super_report_7_checkpoints import (
    COND_MAP,
    _f,
    _fmt,
    _gpu_short,
    _pack_est,
    export_super_report_pdf,
)
from scripts.report_checkpoint_coverage import read_csv, write_csv
from scripts.report_msd_sparrow_diagnostics import (
    BUDGETS,
    SWEEP_ARMS,
    _attn_metric,
    _extract_arm_metrics,
    _load_heldout_quality,
    _paired_arm_contrast,
    _read_jsonl,
    _save_fig,
    _strip_arm_prefix,
)

DEFAULT_RESULTS_ROOT = WORKSPACE_ROOT / "results/checkpoint_diagnostics_msd_video_20261226/shared"
DEFAULT_OUT_PACK = WORKSPACE_ROOT / "markdown/Sieu_tonghop_MSD_video_1_3_5_layers"
DEFAULT_IMAGE_TABLES = WORKSPACE_ROOT / "markdown/Sieu_tonghop_MSD_1_3_5_layers/tables"
DEFAULT_CKPT_BASE = WORKSPACE_ROOT / "artifacts/video-phase2-checkpoints/video-phase2-checkpoints"
HELDOUT_DATASETS = ("videochair", "vidhalluc", "mvbench")
FA_BUDGETS = (13000, 25000)

VIDEO_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "msd_d1",
        "label": "MSD-Qwen2.5VL-3B-d1-video",
        "image_ref_label": "MSD-Qwen2.5VL-3B-d1",
        "short": "MSD-d1-vid (1L)",
        "depth": 1,
        "heads": "16Q / 2KV (GQA)",
        "params_non_emb": "85.47M",
        "params_total": "396.63M",
        "params_non_emb_m": 85.47,
        "params_total_m": 396.63,
        "rope_mode": "1d",
        "epoch": 20,
        "arm_prefix": "D1_",
        "report": "../Baocao_MSD_d1_video_3B_20261226/bao_cao.md",
        "report_dir": "Baocao_MSD_d1_video_3B_20261226",
        "ckpt_dir": DEFAULT_CKPT_BASE / "msd_d1_video",
        "local_ckpt": "artifacts/video-phase2-checkpoints/video-phase2-checkpoints/msd_d1_video",
        "source_hf": "ihbkaiser/qwen25vl-3b-msd-checkpoints (video-phase2-checkpoints.zip)",
        "color": "#d62728",
        "ls": "--",
        "marker": "o",
    },
    {
        "key": "msd_d3",
        "label": "MSD-Qwen2.5VL-3B-d3-video",
        "image_ref_label": "MSD-Qwen2.5VL-3B-d3",
        "short": "MSD-d3-vid (3L)",
        "depth": 3,
        "heads": "16Q / 2KV (GQA)",
        "params_non_emb": "239.62M",
        "params_total": "550.79M",
        "params_non_emb_m": 239.62,
        "params_total_m": 550.79,
        "rope_mode": "1d",
        "epoch": 20,
        "arm_prefix": "D3_",
        "report": "../Baocao_MSD_d3_video_3B_20261226/bao_cao.md",
        "report_dir": "Baocao_MSD_d3_video_3B_20261226",
        "ckpt_dir": DEFAULT_CKPT_BASE / "msd_d3_video",
        "local_ckpt": "artifacts/video-phase2-checkpoints/video-phase2-checkpoints/msd_d3_video",
        "source_hf": "ihbkaiser/qwen25vl-3b-msd-checkpoints (video-phase2-checkpoints.zip)",
        "color": "#1f77b4",
        "ls": "-",
        "marker": "s",
    },
    {
        "key": "msd_d5",
        "label": "MSD-Qwen2.5VL-3B-d5-video",
        "image_ref_label": "MSD-Qwen2.5VL-3B-d5",
        "short": "MSD-d5-vid (5L)",
        "depth": 5,
        "heads": "16Q / 2KV (GQA)",
        "params_non_emb": "393.78M",
        "params_total": "704.94M",
        "params_non_emb_m": 393.78,
        "params_total_m": 704.94,
        "rope_mode": "1d",
        "epoch": 20,
        "arm_prefix": "D5_",
        "report": "../Baocao_MSD_d5_video_3B_20261226/bao_cao.md",
        "report_dir": "Baocao_MSD_d5_video_3B_20261226",
        "ckpt_dir": DEFAULT_CKPT_BASE / "msd_d5_video",
        "local_ckpt": "artifacts/video-phase2-checkpoints/video-phase2-checkpoints/msd_d5_video",
        "source_hf": "ihbkaiser/qwen25vl-3b-msd-checkpoints (video-phase2-checkpoints.zip)",
        "color": "#2ca02c",
        "ls": "-",
        "marker": "^",
    },
)


def _safe_read_csv(path: Path) -> list[dict[str, str]]:
    return read_csv(path) if path.is_file() else []


def _safe_write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    write_csv(path, rows)


def _resolve_contract_sha256(ckpt_dir: Path) -> str:
    cfg_p = ckpt_dir / "config.json"
    if cfg_p.is_file():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        val = cfg.get("contract_sha256")
        if val:
            return str(val)
    rcfg_p = ckpt_dir / "run_config.json"
    if rcfg_p.is_file():
        rcfg = json.loads(rcfg_p.read_text(encoding="utf-8"))
        val = (rcfg.get("init_config") or {}).get("contract_sha256")
        if val:
            return f"{val} (from run_config.init_config)"
    return "N/D"


def _load_vdc_arms(
    sdir: Path,
    prefix: str,
    arms: tuple[str, ...],
    backend: str,
) -> dict[str, dict[str, Any]]:
    if not (sdir / "samples.jsonl").is_file():
        return {}
    summary = json.loads((sdir / "summary.json").read_text(encoding="utf-8"))
    gpu = summary.get("gpu_name", "unknown")
    vram_gb = _f(summary.get("peak_allocated_memory_gb"))
    rows = _strip_arm_prefix(_read_jsonl(sdir / "samples.jsonl"), prefix)
    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        st = _extract_arm_metrics(rows, arm)
        if not st:
            continue
        tp, tp_lo, tp_hi = _pack_est(st["tau_proposal"])
        te, te_lo, te_hi = _pack_est(st["tau_effective"])
        esr, esr_lo, esr_hi = _pack_est(st["esr"])
        dsr, dsr_lo, dsr_hi = _pack_est(st["dsr"])
        out[arm] = {
            "tau_proposal": tp,
            "tau_proposal_lo": tp_lo,
            "tau_proposal_hi": tp_hi,
            "tau_effective": te,
            "tau_effective_lo": te_lo,
            "tau_effective_hi": te_hi,
            "esr": esr,
            "esr_lo": esr_lo,
            "esr_hi": esr_hi,
            "dsr": dsr,
            "dsr_lo": dsr_lo,
            "dsr_hi": dsr_hi,
            "parity": st["parity"],
            "kv_mib": st["kv_mib"],
            "gpu": gpu,
            "backend": backend,
            "n": st["n"],
            "ar_s": st["ar_total_s"],
            "spec_s": st["spec_total_s"],
            "prefill_s": st["prefill_s"],
            "draft_s": st["draft_s"],
            "verify_s": st["verify_s"],
            "peak_vram_gib": vram_gb,
            "kept_visual_tokens": st.get("visual_kept"),
        }
    return out


def _load_train_summary(ckpt_dir: Path) -> dict[str, Any]:
    log_p = ckpt_dir / "train_log.jsonl"
    if not log_p.is_file():
        return {}
    rows = _read_jsonl(log_p)
    eps = [r for r in rows if "epoch_end" in r]
    return eps[-1] if eps else {}


def _load_video_checkpoint(spec: dict[str, Any], shared_root: Path) -> dict[str, Any]:
    prefix: str = spec["arm_prefix"]
    sweep: dict[tuple[int, str], dict[str, Any]] = {}
    fa: dict[tuple[int, str], dict[str, Any]] = {}
    cut_minus_full: dict[int, dict[str, Any]] = {}
    zero_minus_full: dict[int, dict[str, Any]] = {}

    for b in BUDGETS:
        sdir = shared_root / f"vdc50_{b}_sdpa"
        for arm, vals in _load_vdc_arms(sdir, prefix, SWEEP_ARMS, "sdpa").items():
            sweep[(b, arm)] = vals
        rows = _strip_arm_prefix(_read_jsonl(sdir / "samples.jsonl"), prefix)
        ct = _paired_arm_contrast(rows, "Cut", "Full", "tau_effective")
        if ct:
            cut_minus_full[b] = {"mean": ct["mean"], "lo": ct["lo"], "hi": ct["hi"]}
        zt = _paired_arm_contrast(rows, "Zero", "Full", "tau_effective")
        if zt:
            zero_minus_full[b] = {"mean": zt["mean"], "lo": zt["lo"], "hi": zt["hi"]}

        fdir = shared_root / f"vdc50_{b}_fa"
        for arm, vals in _load_vdc_arms(fdir, prefix, ("Full", "Ret10", "Cut"), "vdflash_fa").items():
            fa[(b, arm)] = vals

    replay: dict[int, dict[str, Any]] = {}
    attn: dict[tuple[int, str], dict[str, float | None]] = {}
    attn_layers: list[dict[str, Any]] = []
    attn_case_count = 0
    for b in BUDGETS:
        mdir = shared_root / f"mechanisms_{b}" / spec["key"]
        rsum_p = mdir / "replay_summary.json"
        if rsum_p.is_file():
            rsum = json.loads(rsum_p.read_text(encoding="utf-8")).get("summary", [])
            rmap = {r["metric"]: r for r in rsum}
            if "jsd_bits_full_vocab" in rmap:
                replay[b] = {
                    "jsd": rmap["jsd_bits_full_vocab"]["mean"],
                    "jsd_lo": rmap["jsd_bits_full_vocab"]["ci95_low"],
                    "jsd_hi": rmap["jsd_bits_full_vocab"]["ci95_high"],
                    "top1_changed": rmap["top1_changed"]["mean"],
                    "hit_full": rmap["hit_at_1_full"]["mean"],
                    "hit_cut": rmap["hit_at_1_cut"]["mean"],
                    "delta_hit": rmap["delta_hit_cut_minus_full"]["mean"],
                    "delta_hit_lo": rmap["delta_hit_cut_minus_full"]["ci95_low"],
                    "delta_hit_hi": rmap["delta_hit_cut_minus_full"]["ci95_high"],
                }
        csum_p = mdir / "case_attention_summary.csv"
        if csum_p.is_file():
            by_c: dict[str, list[dict[str, str]]] = defaultdict(list)
            with csum_p.open(encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    by_c[row["visual_condition"]].append(row)
                    attn_case_count += 1
            for raw_c, std_c in COND_MAP.items():
                grp = by_c.get(raw_c, [])
                if not grp:
                    continue
                vd_vals = [_f(x.get("visual_density")) for x in grp if _f(x.get("visual_density")) is not None]
                attn[(b, std_c)] = {
                    "visual_mass": float(np.mean([float(x["visual_mass"]) for x in grp])),
                    "visual_density": float(np.mean(vd_vals)) if vd_vals else None,
                    "question_mass": float(np.mean([float(x["question_mass"]) for x in grp])),
                    "generated_target_mass": float(np.mean([float(x["generated_target_mass"]) for x in grp])),
                    "current_draft_mass": float(np.mean([float(x["current_draft_mass"]) for x in grp])),
                }
        me_path = mdir / "mechanism_evidence.json.gz"
        if me_path.is_file():
            with gzip.open(me_path, "rt", encoding="utf-8") as handle:
                me = json.load(handle)
            by_cl: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
            for r in me.get("attention", []):
                if r.get("axis") == "normalized_output_third":
                    by_cl[(str(r.get("visual_condition", "")), int(r.get("layer_index", 0)))].append(r)
            for (cond, lidx), cl_rows in sorted(by_cl.items()):
                def _reg_mean(reg: str, field: str) -> float | None:
                    vals = []
                    for rr in cl_rows:
                        v = ((rr.get("regions") or {}).get(reg) or {}).get(field)
                        if v in (None, ""):
                            v = _attn_metric(rr, f"{reg}_{field}", reg, field)
                        if v not in (None, ""):
                            vals.append(float(v))
                    return float(np.mean(vals)) if vals else None

                attn_layers.append({
                    "checkpoint": spec["label"],
                    "key": spec["key"],
                    "depth": spec["depth"],
                    "budget": b,
                    "condition": COND_MAP.get(cond, cond),
                    "layer_index": lidx,
                    "n_rows": len(cl_rows),
                    "visual_mass": _reg_mean("visual", "mass"),
                    "visual_density": _reg_mean("visual", "density"),
                    "question_mass": _reg_mean("question_text", "mass"),
                    "generated_target_mass": _reg_mean("generated_target_hidden", "mass"),
                    "current_draft_mass": _reg_mean("current_draft_query", "mass"),
                })

    heldout: dict[tuple[str, str], dict[str, Any]] = {}
    quality: dict[tuple[str, str], dict[str, Any]] = {}
    rouge_l: dict[tuple[str, str], dict[str, Any]] = {}
    for ds in HELDOUT_DATASETS:
        hdir = shared_root / f"heldout_{ds}"
        if not (hdir / "samples.jsonl").is_file():
            continue
        hsum = json.loads((hdir / "summary.json").read_text(encoding="utf-8"))
        hgpu = hsum.get("gpu_name", "unknown")
        hrows = _strip_arm_prefix(_read_jsonl(hdir / "samples.jsonl"), prefix)
        for arm in ("Full", "Ret10", "Cut"):
            st = _extract_arm_metrics(hrows, arm)
            if st:
                te, te_lo, te_hi = _pack_est(st["tau_effective"])
                esr, esr_lo, esr_hi = _pack_est(st["esr"])
                dsr, dsr_lo, dsr_hi = _pack_est(st["dsr"])
                heldout[(ds, arm)] = {
                    "tau_effective": te,
                    "tau_effective_lo": te_lo,
                    "tau_effective_hi": te_hi,
                    "esr": esr,
                    "esr_lo": esr_lo,
                    "esr_hi": esr_hi,
                    "dsr": dsr,
                    "dsr_lo": dsr_lo,
                    "dsr_hi": dsr_hi,
                    "parity": st["parity"],
                    "kv_mib": st["kv_mib"],
                    "gpu": hgpu,
                    "backend": "sdpa",
                    "n": st["n"],
                    "ar_s": st["ar_total_s"],
                    "spec_s": st["spec_total_s"],
                }
            q = _load_heldout_quality(hrows, ds, arm)
            if q:
                quality[(ds, arm)] = {
                    "metric": q["metric"],
                    "ar": q["ar"]["mean"],
                    "spec": q["spec"]["mean"],
                    "delta": q["delta"]["mean"],
                    "delta_lo": q["delta"]["lo"],
                    "delta_hi": q["delta"]["hi"],
                }
                if "rouge_l" in q:
                    rl = q["rouge_l"]
                    rouge_l[(ds, arm)] = {
                        "metric": "rouge_l_max",
                        "ar": rl["ar"]["mean"],
                        "spec": rl["spec"]["mean"],
                        "delta": rl["delta"]["mean"],
                        "delta_lo": rl["delta"]["lo"],
                        "delta_hi": rl["delta"]["hi"],
                    }

    tbl_dir = WORKSPACE_ROOT / "markdown" / spec["report_dir"] / "tables"
    replay_slots_25k: dict[str, list[dict[str, Any]]] = {"Full": [], "Cut": []}
    for r in sorted(_safe_read_csv(tbl_dir / "replay_slot_summary.csv"), key=lambda x: int(x["slot"])):
        if int(r["budget"]) == 25000 and r["arm"] in ("Full", "Cut"):
            replay_slots_25k[r["arm"]].append({
                "slot": int(r["slot"]),
                "survival": _f(r.get("survival")),
                "hazard": _f(r.get("hazard")),
                "hit_at_1": _f(r.get("hit_at_1")),
            })

    free_slots_25k: dict[str, list[dict[str, Any]]] = {"Full": [], "Cut": []}
    for r in sorted(_safe_read_csv(tbl_dir / "free_slot_summary.csv"), key=lambda x: int(x["slot"])):
        if int(r["budget"]) == 25000 and r["arm"] in ("Full", "Cut"):
            free_slots_25k[r["arm"]].append({
                "slot": int(r["slot"]),
                "survival": _f(r.get("survival")),
                "hazard": _f(r.get("hazard")),
                "hit_at_1": None,
            })

    iter_map: dict[tuple[str, str, int], float] = {}
    for r in _safe_read_csv(tbl_dir / "iteration_summary.csv"):
        if int(r["budget"]) == 25000 and r["axis"] in ("third", "empty_third", "full_third"):
            iter_map[(r["arm"], r["axis"], int(r["index"]))] = float(r["mean"])
    thirds_25k: dict[tuple[str, int], dict[str, float | None]] = {}
    for arm in ("Full", "Cut", "Ret10"):
        for idx in (1, 2, 3):
            if (arm, "third", idx) in iter_map:
                thirds_25k[(arm, idx)] = {
                    "tau_effective": iter_map.get((arm, "third", idx)),
                    "empty_frac": iter_map.get((arm, "empty_third", idx)),
                    "full_frac": iter_map.get((arm, "full_third", idx)),
                }

    complete = (
        len(sweep) >= len(BUDGETS) * len(SWEEP_ARMS)
        and len(fa) >= len(FA_BUDGETS) * 3
        and attn_case_count >= 1200
        and len(replay) >= len(BUDGETS)
        and len(heldout) >= len(HELDOUT_DATASETS) * 3
    )

    return {
        "spec": spec,
        "status": "COMPLETE" if complete else "INCOMPLETE",
        "contract_sha256": _resolve_contract_sha256(spec["ckpt_dir"]),
        "train_end": _load_train_summary(spec["ckpt_dir"]),
        "attn_case_count": attn_case_count,
        "sweep": sweep,
        "fa": fa,
        "cut_minus_full": cut_minus_full,
        "zero_minus_full": zero_minus_full,
        "replay": replay,
        "attn": attn,
        "attn_layers": attn_layers,
        "heldout": heldout,
        "quality": quality,
        "rouge_l": rouge_l,
        "replay_slots_25k": replay_slots_25k,
        "free_slots_25k": free_slots_25k,
        "thirds_25k": thirds_25k,
    }


def _collect_paired_contrasts(shared_root: Path) -> list[dict[str, Any]]:
    pairs = (("D3", "D1"), ("D5", "D3"), ("D5", "D1"))
    out: list[dict[str, Any]] = []
    for backend, suffix in (("sdpa", "sdpa"), ("vdflash_fa", "fa")):
        for b in BUDGETS:
            if backend == "vdflash_fa" and b not in FA_BUDGETS:
                continue
            p = shared_root / f"vdc50_{b}_{suffix}" / "samples.jsonl"
            if not p.is_file():
                continue
            rows = _read_jsonl(p)
            gpu = _gpu_short(json.loads((shared_root / f"vdc50_{b}_{suffix}" / "summary.json").read_text()).get("gpu_name"))
            arms = ("Full", "Ret10", "Cut") if backend == "vdflash_fa" else ("Full", "Cut", "Zero")
            for left_p, right_p in pairs:
                for arm in arms:
                    row: dict[str, Any] = {
                        "dataset": f"vdc_{backend}",
                        "budget": str(b),
                        "gpu": gpu,
                        "contrast": f"{left_p}_{arm} - {right_p}_{arm}",
                    }
                    for mkey in ("tau_effective", "dsr", "esr"):
                        est = _paired_arm_contrast(rows, f"{left_p}_{arm}", f"{right_p}_{arm}", mkey)
                        row[mkey] = est["mean"] if est else None
                        row[f"{mkey}_lo"] = est["lo"] if est else None
                        row[f"{mkey}_hi"] = est["hi"] if est else None
                        row["n"] = est["n"] if est else None
                    out.append(row)
    for ds in HELDOUT_DATASETS:
        p = shared_root / f"heldout_{ds}" / "samples.jsonl"
        if not p.is_file():
            continue
        rows = _read_jsonl(p)
        gpu = _gpu_short(json.loads((shared_root / f"heldout_{ds}" / "summary.json").read_text()).get("gpu_name"))
        for left_p, right_p in pairs:
            for arm in ("Full", "Ret10", "Cut"):
                row = {
                    "dataset": ds,
                    "budget": "heldout",
                    "gpu": gpu,
                    "contrast": f"{left_p}_{arm} - {right_p}_{arm}",
                }
                for mkey in ("tau_effective", "dsr", "esr"):
                    est = _paired_arm_contrast(rows, f"{left_p}_{arm}", f"{right_p}_{arm}", mkey)
                    row[mkey] = est["mean"] if est else None
                    row[f"{mkey}_lo"] = est["lo"] if est else None
                    row[f"{mkey}_hi"] = est["hi"] if est else None
                    row["n"] = est["n"] if est else None
                out.append(row)
    return out


def _collect_video_vs_image(models: list[dict[str, Any]], image_tables_dir: Path) -> list[dict[str, Any]]:
    if not image_tables_dir.is_dir():
        return []

    def _idx(fname: str, key_cols: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, str]]:
        p = image_tables_dir / fname
        if not p.is_file():
            return {}
        out: dict[tuple[str, ...], dict[str, str]] = {}
        for r in read_csv(p):
            out[tuple(str(r.get(k, "")) for k in key_cols)] = r
        return out

    img_sweep = _idx("msd_sweep_sdpa.csv", ("checkpoint", "budget", "arm"))
    img_fa = _idx("msd_deployment_fa.csv", ("checkpoint", "budget", "arm"))
    img_ho = _idx("msd_heldout_summary.csv", ("checkpoint", "dataset", "arm"))
    img_rep = _idx("msd_replay_summary.csv", ("checkpoint", "budget"))
    img_attn = _idx("msd_attention_summary.csv", ("checkpoint", "budget", "condition"))

    rows: list[dict[str, Any]] = []
    for m in models:
        sp = m["spec"]
        ref_lbl = sp["image_ref_label"]
        for b in BUDGETS:
            for arm in ("Full", "Ret10", "Cut", "Zero"):
                vr = m["sweep"].get((b, arm))
                ir = img_sweep.get((ref_lbl, str(b), arm))
                if vr and ir:
                    vt = vr["tau_effective"]
                    it = _f(ir.get("tau_effective"))
                    rows.append({
                        "depth": sp["depth"],
                        "group": "1A_sdpa",
                        "setting": f"{b}:{arm}",
                        "metric": "tau_effective",
                        "video_val": vt,
                        "image_val": it,
                        "delta_vid_minus_img": (vt - it) if (vt is not None and it is not None) else None,
                        "pct_change": (100.0 * (vt - it) / it) if (vt is not None and it not in (None, 0.0)) else None,
                        "video_gpu": _gpu_short(vr["gpu"]),
                        "image_gpu": _gpu_short(ir.get("gpu")),
                    })
        for b in FA_BUDGETS:
            for arm in ("Full", "Ret10", "Cut"):
                vr = m["fa"].get((b, arm))
                ir = img_fa.get((ref_lbl, str(b), arm))
                if vr and ir:
                    for metric in ("tau_effective", "esr", "dsr"):
                        vv = vr.get(metric)
                        iv = _f(ir.get(metric))
                        rows.append({
                            "depth": sp["depth"],
                            "group": "1A_fa",
                            "setting": f"{b}:{arm}",
                            "metric": metric,
                            "video_val": vv,
                            "image_val": iv,
                            "delta_vid_minus_img": (vv - iv) if (vv is not None and iv is not None) else None,
                            "pct_change": (100.0 * (vv - iv) / iv) if (vv is not None and iv not in (None, 0.0)) else None,
                            "video_gpu": _gpu_short(vr["gpu"]),
                            "image_gpu": _gpu_short(ir.get("gpu")),
                        })
        for b in BUDGETS:
            vr = m["replay"].get(b)
            ir = img_rep.get((ref_lbl, str(b)))
            if vr and ir:
                for metric in ("jsd", "top1_changed", "hit_full", "hit_cut", "delta_hit"):
                    vv = vr.get(metric)
                    iv = _f(ir.get(metric))
                    rows.append({
                        "depth": sp["depth"],
                        "group": "2_replay",
                        "setting": str(b),
                        "metric": metric,
                        "video_val": vv,
                        "image_val": iv,
                        "delta_vid_minus_img": (vv - iv) if (vv is not None and iv is not None) else None,
                        "pct_change": (100.0 * (vv - iv) / iv) if (vv is not None and iv not in (None, 0.0)) else None,
                        "video_gpu": "",
                        "image_gpu": "",
                    })
            for cond in ("Full", "Zero", "Cut"):
                va = m["attn"].get((b, cond))
                ia = img_attn.get((ref_lbl, str(b), cond))
                if va and ia:
                    vv = va.get("visual_mass")
                    iv = _f(ia.get("visual_mass"))
                    rows.append({
                        "depth": sp["depth"],
                        "group": "1B_attn",
                        "setting": f"{b}:{cond}",
                        "metric": "visual_mass",
                        "video_val": vv,
                        "image_val": iv,
                        "delta_vid_minus_img": (vv - iv) if (vv is not None and iv is not None) else None,
                        "pct_change": (100.0 * (vv - iv) / iv) if (vv is not None and iv not in (None, 0.0)) else None,
                        "video_gpu": "",
                        "image_gpu": "",
                    })
        for ds in HELDOUT_DATASETS:
            for arm in ("Full", "Ret10", "Cut"):
                vh = m["heldout"].get((ds, arm))
                ih = img_ho.get((ref_lbl, ds, arm))
                if vh and ih:
                    vt = vh["tau_effective"]
                    it = _f(ih.get("tau_effective"))
                    rows.append({
                        "depth": sp["depth"],
                        "group": "3_heldout",
                        "setting": f"{ds}:{arm}",
                        "metric": "tau_effective",
                        "video_val": vt,
                        "image_val": it,
                        "delta_vid_minus_img": (vt - it) if (vt is not None and it is not None) else None,
                        "pct_change": (100.0 * (vt - it) / it) if (vt is not None and it not in (None, 0.0)) else None,
                        "video_gpu": _gpu_short(vh["gpu"]),
                        "image_gpu": _gpu_short(ih.get("gpu")),
                    })
    return rows


def _plot_f0_architecture(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.5, 6.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax_l.set_xlim(-0.2, 10.6)
    ax_l.set_ylim(0.2, 9.6)
    ax_l.axis("off")

    boxes = [
        (0.2, 7.6, 10.0, 1.5, "#eef4fa", "#1f4e78", "Target cố định: Qwen/Qwen2.5-VL-3B-Instruct (36L, d=2048, bf16)"),
        (0.2, 5.5, 10.0, 1.6, "#f4f6f0", "#2ca02c", "Phase 1 Init: Text-only MSD epoch_20 (ShareGPT-68K, contract 8fad8800...)"),
        (0.2, 3.2, 10.0, 1.8, "#fff6e8", "#b45309", "Phase 2 Video Fine-tune: 1,593 LLaVA-Video, 20 epochs (1,980 steps)\nlr=5e-5, warmup=100, clip=0.5, gb=16, noise_std=0.2, 4×B200"),
        (0.2, 0.8, 3.1, 1.9, "#fdecea", "#d62728", "MSD-d1-vid\n1L · 85.47M non-emb\ntop1 0.815"),
        (3.65, 0.8, 3.1, 1.9, "#e8f1fa", "#1f77b4", "MSD-d3-vid\n3L · 239.62M non-emb\ntop1 0.876"),
        (7.1, 0.8, 3.1, 1.9, "#eaf6ec", "#2ca02c", "MSD-d5-vid\n5L · 393.78M non-emb\ntop1 0.902"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        ax_l.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax_l.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1a1a1a")
    for x_mid in (1.75, 5.2, 8.65):
        ax_l.annotate("", xy=(x_mid, 2.75), xytext=(x_mid, 3.2), arrowprops=dict(arrowstyle="->", lw=1.4, color="#555"))
    ax_l.annotate("", xy=(5.2, 5.05), xytext=(5.2, 5.5), arrowprops=dict(arrowstyle="->", lw=1.5, color="#555"))
    ax_l.annotate("", xy=(5.2, 7.15), xytext=(5.2, 7.6), arrowprops=dict(arrowstyle="->", lw=1.5, color="#555"))
    ax_l.set_title("F0a · Quy trình huấn luyện Phase-2 Video (Shared-AR, 1D-RoPE)", fontweight="bold", fontsize=11)

    xs = np.arange(len(models))
    labels = [m["spec"]["short"] for m in models]
    non_emb = [m["spec"]["params_non_emb_m"] for m in models]
    kv_full = [m["fa"].get((25000, "Full"), {}).get("kv_mib") or 0.0 for m in models]
    kv_cut = [m["fa"].get((25000, "Cut"), {}).get("kv_mib") or 0.0 for m in models]

    w = 0.28
    ax_r.bar(xs - w, non_emb, w, label="Params non-emb (M)", color="#1f4e78")
    ax_r.set_ylabel("Params non-emb (M)", color="#1f4e78")
    ax_r2 = ax_r.twinx()
    ax_r2.bar(xs, kv_full, w, label="Draft KV 25K Full (MiB)", color="#b45309")
    ax_r2.bar(xs + w, kv_cut, w, label="Draft KV 25K Cut (MiB)", color="#2ca02c")
    ax_r2.set_ylabel("Peak Draft KV 25K (MiB)", color="#b45309")
    ax_r.set_xticks(xs, labels)
    ax_r.set_title("F0b · Quy mô tham số & Draft KV Cache tại 25K", fontweight="bold", fontsize=11)
    ax_r.grid(axis="y", alpha=0.25)
    h1, l1 = ax_r.get_legend_handles_labels()
    h2, l2 = ax_r2.get_legend_handles_labels()
    ax_r.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("MSD Video Phase-2 (1L · 3L · 5L) · F0 Hồ sơ kiến trúc & huấn luyện", fontweight="bold", fontsize=13)
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F0_msd_video_architecture_and_training")


def _plot_f1_cut_sweep(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        yf = [m["sweep"].get((b, "Full"), {}).get("tau_effective") for b in BUDGETS]
        yc = [m["sweep"].get((b, "Cut"), {}).get("tau_effective") for b in BUDGETS]
        ax1.plot(bx, yf, color=sp["color"], ls="--", marker=sp["marker"], alpha=0.65, label=f"{sp['short']} Full")
        ax1.plot(bx, yc, color=sp["color"], ls="-", marker=sp["marker"], lw=2.0, label=f"{sp['short']} Cut")
    ax1.set_xticks(bx, [f"{b:,}" for b in BUDGETS])
    ax1.set_xlabel("Visual token budget")
    ax1.set_ylabel("τ_effective")
    ax1.set_title("F1a · Full vs Cut qua 4 budget (SDPA)")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=8, ncol=2)

    arms_order = ("Cut", "Ret10", "Ret25", "Ret50", "Ret75", "Full")
    ax_x = np.arange(len(arms_order))
    for m in models:
        sp = m["spec"]
        ys = [m["sweep"].get((25000, a), {}).get("tau_effective") for a in arms_order]
        ax2.plot(ax_x, ys, color=sp["color"], ls=sp["ls"], marker=sp["marker"], lw=2.0, label=sp["short"])
        z = m["sweep"].get((25000, "Zero"), {}).get("tau_effective")
        if z is not None:
            ax2.scatter([len(arms_order) - 0.5], [z], color=sp["color"], marker="x", s=70, label=f"{sp['short']} Zero")
    ax2.set_xticks(list(ax_x) + [len(arms_order) - 0.5], list(arms_order) + ["Zero"])
    ax2.set_xlabel("Retention arm @ 25K")
    ax2.set_ylabel("τ_effective")
    ax2.set_title("F1b · Đường cong Retention tại 25K (SDPA)")
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False, fontsize=8)

    fig.suptitle("MSD Video Phase-2 · F1 Visual retention sweep (1A)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F1_msd_video_visual_cut_sweep")


def _plot_f2_long_context(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        base = m["sweep"].get((400, "Full"), {}).get("tau_effective")
        ys = [
            (m["sweep"].get((b, "Full"), {}).get("tau_effective") / base) if (base and m["sweep"].get((b, "Full"), {}).get("tau_effective")) else np.nan
            for b in BUDGETS
        ]
        ax1.plot(bx, ys, color=sp["color"], ls=sp["ls"], marker=sp["marker"], lw=2.0, label=sp["short"])
    ax1.axhline(1.0, color="#666", ls=":", lw=1)
    ax1.set_xticks(bx, [f"{b:,}" for b in BUDGETS])
    ax1.set_ylabel("τ_eff(Full) / τ_eff(400 Full)")
    ax1.set_title("F2a · Độ bền vững context dài (Full)")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=8.5)

    for m in models:
        sp = m["spec"]
        valid = [i for i, b in enumerate(BUDGETS) if b in m["cut_minus_full"] and m["cut_minus_full"][b].get("mean") is not None]
        if valid:
            vx = [bx[i] for i in valid]
            ds = [float(m["cut_minus_full"][BUDGETS[i]]["mean"]) for i in valid]
            lo = [d - float(m["cut_minus_full"][BUDGETS[i]]["lo"]) for i, d in zip(valid, ds)]
            hi = [float(m["cut_minus_full"][BUDGETS[i]]["hi"]) - d for i, d in zip(valid, ds)]
            ax2.errorbar(vx, ds, yerr=[lo, hi], color=sp["color"], ls=sp["ls"], marker=sp["marker"], lw=1.8, capsize=3, label=sp["short"])
    ax2.axhline(0.0, color="#666", ls=":", lw=1)
    ax2.set_xticks(bx, [f"{b:,}" for b in BUDGETS])
    ax2.set_ylabel("Δτ_eff (Cut − Full)")
    ax2.set_title("F2b · Lợi ích VisualCut (95% bootstrap CI)")
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False, fontsize=8.5)

    fig.suptitle("MSD Video Phase-2 · F2 Sụp đổ context dài & hồi phục VisualCut", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F2_msd_video_long_context_collapse")


def _plot_f3_speedup(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), sharey=True)
    for ax, backend, b_list, title in (
        (axes[0], "sdpa", BUDGETS, "SDPA (400 → 25K)"),
        (axes[1], "vdflash_fa", FA_BUDGETS, "vdflash_fa (13K & 25K)"),
    ):
        bx = np.arange(len(b_list))
        for m in models:
            sp = m["spec"]
            src = m["sweep"] if backend == "sdpa" else m["fa"]
            yf = [src.get((b, "Full"), {}).get("esr") for b in b_list]
            yc = [src.get((b, "Cut"), {}).get("esr") for b in b_list]
            ax.plot(bx, yf, color=sp["color"], ls="--", marker=sp["marker"], alpha=0.65, label=f"{sp['short']} Full")
            ax.plot(bx, yc, color=sp["color"], ls="-", marker=sp["marker"], lw=2.0, label=f"{sp['short']} Cut")
        ax.axhline(1.0, color="#444", ls=":", lw=1)
        ax.set_xticks(bx, [f"{b:,}" for b in b_list])
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8, ncol=2)
    axes[0].set_ylabel("ESR (× vs AR)")
    fig.suptitle("MSD Video Phase-2 · F3 End-to-End Speedup (SDPA vs vdflash_fa)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F3_msd_video_speedup_all_budgets")


def _plot_f4_dsr_and_kv(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    xs = np.arange(len(models))
    labels = [m["spec"]["short"] for m in models]
    w = 0.25
    for idx, arm in enumerate(("Full", "Ret10", "Cut")):
        dsr_vals = [m["fa"].get((25000, arm), {}).get("dsr") or 0.0 for m in models]
        kv_vals = [m["fa"].get((25000, arm), {}).get("kv_mib") or 0.0 for m in models]
        axes[0].bar(xs + (idx - 1) * w, dsr_vals, w, label=arm)
        axes[1].bar(xs + (idx - 1) * w, kv_vals, w, label=arm)
    axes[0].axhline(1.0, color="#444", ls=":", lw=1)
    axes[0].set_xticks(xs, labels)
    axes[0].set_ylabel("DSR (×)")
    axes[0].set_title("F4a · DSR @ 25K vdflash_fa")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_xticks(xs, labels)
    axes[1].set_ylabel("Peak Draft KV (MiB)")
    axes[1].set_title("F4b · Draft KV @ 25K")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    prefill = [m["fa"].get((25000, "Cut"), {}).get("prefill_s") or 0.0 for m in models]
    draft = [m["fa"].get((25000, "Cut"), {}).get("draft_s") or 0.0 for m in models]
    verify = [m["fa"].get((25000, "Cut"), {}).get("verify_s") or 0.0 for m in models]
    axes[2].bar(xs, prefill, 0.5, label="Prefill")
    axes[2].bar(xs, draft, 0.5, bottom=prefill, label="Draft")
    axes[2].bar(xs, verify, 0.5, bottom=np.array(prefill) + np.array(draft), label="Verify")
    axes[2].set_xticks(xs, labels)
    axes[2].set_ylabel("Time (s)")
    axes[2].set_title("F4c · Latency breakdown @ 25K FA Cut")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("MSD Video Phase-2 · F4 Decode speedup, Draft KV & Latency (1A-FA)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F4_msd_video_dsr_and_kv")


def _plot_f5_attention(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        vf = [100.0 * (m["attn"].get((b, "Full"), {}).get("visual_mass") or np.nan) for b in BUDGETS]
        vz = [100.0 * (m["attn"].get((b, "Zero"), {}).get("visual_mass") or np.nan) for b in BUDGETS]
        ax1.plot(bx, vf, color=sp["color"], ls="-", marker=sp["marker"], lw=2.0, label=f"{sp['short']} Full")
        ax1.plot(bx, vz, color=sp["color"], ls="--", marker=sp["marker"], alpha=0.7, label=f"{sp['short']} Zero")
    ax1.set_xticks(bx, [f"{b:,}" for b in BUDGETS])
    ax1.set_ylabel("Visual attention mass (%)")
    ax1.set_title("F5a · Visual Mass theo budget (Full vs Zero)")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=8, ncol=2)

    for m in models:
        sp = m["spec"]
        rows = sorted(
            [r for r in m["attn_layers"] if r["budget"] == 25000 and r["condition"] == "Full"],
            key=lambda x: x["layer_index"],
        )
        if rows:
            ax2.plot(
                [r["layer_index"] for r in rows],
                [100.0 * (r["visual_mass"] or 0.0) for r in rows],
                color=sp["color"], ls=sp["ls"], marker=sp["marker"], lw=2.0, label=sp["short"],
            )
    ax2.set_xlabel("Draft layer index")
    ax2.set_ylabel("Visual attention mass (%)")
    ax2.set_title("F5b · Phân bố Visual Mass theo tầng @ 25K Full")
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False, fontsize=8.5)

    fig.suptitle("MSD Video Phase-2 · F5 Attention sink & layer profile (1B)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F5_msd_video_attention_sinks")


def _plot_f6_replay(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.7))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        jsd = [m["replay"].get(b, {}).get("jsd") for b in BUDGETS]
        t1 = [100.0 * m["replay"][b]["top1_changed"] if b in m["replay"] else np.nan for b in BUDGETS]
        dh = [100.0 * m["replay"][b]["delta_hit"] if b in m["replay"] else np.nan for b in BUDGETS]
        axes[0].plot(bx, jsd, color=sp["color"], ls=sp["ls"], marker=sp["marker"], lw=2.0, label=sp["short"])
        axes[1].plot(bx, t1, color=sp["color"], ls=sp["ls"], marker=sp["marker"], lw=2.0, label=sp["short"])
        axes[2].plot(bx, dh, color=sp["color"], ls=sp["ls"], marker=sp["marker"], lw=2.0, label=sp["short"])
    for ax, yl, tt in (
        (axes[0], "JSD (bits)", "F6a · Full-vocab JSD (Full vs Cut)"),
        (axes[1], "Top-1 changed (%)", "F6b · Top-1 flip rate (%)"),
        (axes[2], "ΔHit@1 Cut − Full (pp)", "F6c · ΔHit@1 trên quỹ đạo AR"),
    ):
        ax.set_xticks(bx, [f"{b:,}" for b in BUDGETS])
        ax.set_ylabel(yl)
        ax.set_title(tt)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("MSD Video Phase-2 · F6 Fixed-trajectory replay (2)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F6_msd_video_replay")


def _plot_f7_heldout(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    xs = np.arange(len(HELDOUT_DATASETS))
    labels = ["VideoChair", "VidHalluc", "MVBench"]
    for m in models:
        sp = m["spec"]
        tf = [m["heldout"].get((ds, "Full"), {}).get("tau_effective") for ds in HELDOUT_DATASETS]
        tc = [m["heldout"].get((ds, "Cut"), {}).get("tau_effective") for ds in HELDOUT_DATASETS]
        ef = [m["heldout"].get((ds, "Full"), {}).get("esr") for ds in HELDOUT_DATASETS]
        ec = [m["heldout"].get((ds, "Cut"), {}).get("esr") for ds in HELDOUT_DATASETS]
        axes[0].plot(xs, tf, color=sp["color"], ls="--", marker=sp["marker"], alpha=0.65, label=f"{sp['short']} Full")
        axes[0].plot(xs, tc, color=sp["color"], ls="-", marker=sp["marker"], lw=2.0, label=f"{sp['short']} Cut")
        axes[1].plot(xs, ef, color=sp["color"], ls="--", marker=sp["marker"], alpha=0.65, label=f"{sp['short']} Full")
        axes[1].plot(xs, ec, color=sp["color"], ls="-", marker=sp["marker"], lw=2.0, label=f"{sp['short']} Cut")
    axes[0].set_xticks(xs, labels)
    axes[0].set_ylabel("τ_effective")
    axes[0].set_title("F7a · Held-out τ_effective")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)

    axes[1].axhline(1.0, color="#444", ls=":", lw=1)
    axes[1].set_xticks(xs, labels)
    axes[1].set_ylabel("ESR (×)")
    axes[1].set_title("F7b · Held-out ESR (SDPA)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8, ncol=2)

    fig.suptitle("MSD Video Phase-2 · F7 Held-out benchmarks (3)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F7_msd_video_heldout_speed")


def _plot_f8_quality_parity(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    xs = np.arange(len(HELDOUT_DATASETS))
    labels = ["VideoChair", "VidHalluc", "MVBench"]
    for m in models:
        sp = m["spec"]
        pf = [100.0 * (m["heldout"].get((ds, "Full"), {}).get("parity") or 0.0) for ds in HELDOUT_DATASETS]
        pc = [100.0 * (m["heldout"].get((ds, "Cut"), {}).get("parity") or 0.0) for ds in HELDOUT_DATASETS]
        df = [100.0 * (m["quality"].get((ds, "Full"), {}).get("delta") or 0.0) for ds in HELDOUT_DATASETS]
        dc = [100.0 * (m["quality"].get((ds, "Cut"), {}).get("delta") or 0.0) for ds in HELDOUT_DATASETS]
        axes[0].plot(xs, pf, color=sp["color"], ls="--", marker=sp["marker"], alpha=0.65, label=f"{sp['short']} Full")
        axes[0].plot(xs, pc, color=sp["color"], ls="-", marker=sp["marker"], lw=2.0, label=f"{sp['short']} Cut")
        axes[1].plot(xs, df, color=sp["color"], ls="--", marker=sp["marker"], alpha=0.65, label=f"{sp['short']} Full")
        axes[1].plot(xs, dc, color=sp["color"], ls="-", marker=sp["marker"], lw=2.0, label=f"{sp['short']} Cut")
    axes[0].set_xticks(xs, labels)
    axes[0].set_ylabel("Greedy parity (%)")
    axes[0].set_title("F8a · Held-out greedy parity")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)

    axes[1].axhline(0.0, color="#444", ls=":", lw=1)
    axes[1].set_xticks(xs, labels)
    axes[1].set_ylabel("Δ task score vs AR (pp)")
    axes[1].set_title("F8b · Held-out quality Δ vs AR")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8, ncol=2)

    fig.suptitle("MSD Video Phase-2 · F8 Held-out parity & task quality", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F8_msd_video_heldout_quality_parity")


def _plot_f9_s1_slots(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
    for m in models:
        sp = m["spec"]
        for arm, ls in (("Full", "--"), ("Cut", "-")):
            pts = m["replay_slots_25k"][arm]
            if pts:
                ax1.plot([p["slot"] for p in pts], [100.0 * (p["hazard"] or 0.0) for p in pts], color=sp["color"], ls=ls, marker=sp["marker"], label=f"{sp['short']} {arm}")
                ax2.plot([p["slot"] for p in pts], [100.0 * (p["survival"] or 0.0) for p in pts], color=sp["color"], ls=ls, marker=sp["marker"], label=f"{sp['short']} {arm}")
    ax1.set_xlabel("Draft slot")
    ax1.set_ylabel("First-rejection hazard (%)")
    ax1.set_title("F9a · Replay 25K Slot hazard")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=8, ncol=2)
    ax2.set_xlabel("Draft slot")
    ax2.set_ylabel("Prefix survival (%)")
    ax2.set_title("F9b · Replay 25K Prefix survival")
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("MSD Video Phase-2 · F9 Insight S1 (Slot hazard & survival @ 25K)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F9_msd_video_s1_slot_survival")


def _plot_f10_s2_s3_dynamics(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
    tx = [1, 2, 3]
    for m in models:
        sp = m["spec"]
        yf = [m["thirds_25k"].get(("Full", t), {}).get("tau_effective") for t in tx]
        yc = [m["thirds_25k"].get(("Cut", t), {}).get("tau_effective") for t in tx]
        if any(v is not None for v in yf):
            ax1.plot(tx, yf, color=sp["color"], ls="--", marker=sp["marker"], alpha=0.7, label=f"{sp['short']} Full")
        if any(v is not None for v in yc):
            ax1.plot(tx, yc, color=sp["color"], ls="-", marker=sp["marker"], lw=2.0, label=f"{sp['short']} Cut")
    ax1.set_xticks(tx, ["Đầu", "Giữa", "Cuối"])
    ax1.set_ylabel("τ_effective")
    ax1.set_title("F10a · S2 Tiến trình 3 phần câu @ 25K")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=8, ncol=2)

    xs = np.arange(len(models))
    labels = [m["spec"]["short"] for m in models]
    dzf = [
        (m["sweep"].get((25000, "Zero"), {}).get("tau_effective") or 0.0)
        - (m["sweep"].get((25000, "Full"), {}).get("tau_effective") or 0.0)
        for m in models
    ]
    dcz = [
        (m["sweep"].get((25000, "Cut"), {}).get("tau_effective") or 0.0)
        - (m["sweep"].get((25000, "Zero"), {}).get("tau_effective") or 0.0)
        for m in models
    ]
    ax2.bar(xs - 0.18, dzf, 0.35, label="Zero − Full (feature)", color="#6b5b95")
    ax2.bar(xs + 0.18, dcz, 0.35, label="Cut − Zero (position/RoPE)", color="#b03a2e")
    ax2.axhline(0.0, color="#444", ls=":", lw=1)
    ax2.set_xticks(xs, labels)
    ax2.set_ylabel("Δτ_effective @ 25K")
    ax2.set_title("F10b · S3 Bóc tách Feature vs Position/RoPE @ 25K")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False, fontsize=8.5)

    fig.suptitle("MSD Video Phase-2 · F10 Insights S2 & S3", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F10_msd_video_s2_s3_dynamics")


def _plot_f11_video_vs_image(vvi_rows: list[dict[str, Any]], fig_dir: Path) -> None:
    sub = [r for r in vvi_rows if r["group"] == "1A_sdpa" and r["metric"] == "tau_effective"]
    if not sub:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True)
    for ax, depth in zip(axes, (1, 3, 5)):
        bx = np.arange(len(BUDGETS))
        for arm, color, ls in (("Full", "#1f4e78", "-"), ("Cut", "#b03a2e", "-")):
            vid_y = [next((r["video_val"] for r in sub if r["depth"] == depth and r["setting"] == f"{b}:{arm}"), np.nan) for b in BUDGETS]
            img_y = [next((r["image_val"] for r in sub if r["depth"] == depth and r["setting"] == f"{b}:{arm}"), np.nan) for b in BUDGETS]
            ax.plot(bx, vid_y, color=color, ls="-", marker="o", lw=2.0, label=f"Video ep20 · {arm}")
            ax.plot(bx, img_y, color=color, ls="--", marker="s", alpha=0.7, label=f"Image ep40 · {arm}")
        ax.set_xticks(bx, [f"{b:,}" for b in BUDGETS])
        ax.set_title(f"Depth {depth} ({depth}L)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("τ_effective (SDPA)")
    fig.suptitle("MSD Video Phase-2 (ep20, 1,593 videos) vs Image Phase-2 (ep40) · F11", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F11_msd_video_vs_image_comparison")


def _write_tables_and_report(
    models: list[dict[str, Any]],
    paired_contrasts: list[dict[str, Any]],
    vvi_rows: list[dict[str, Any]],
    out_pack: Path,
    results_root: Path,
    md_name: str = "README.md",
) -> None:
    tables_dir = out_pack / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    score_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    fa_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    attn_rows: list[dict[str, Any]] = []
    attn_layer_rows: list[dict[str, Any]] = []
    held_rows: list[dict[str, Any]] = []
    s1_rows: list[dict[str, Any]] = []
    s2_rows: list[dict[str, Any]] = []
    s3_rows: list[dict[str, Any]] = []

    for m in models:
        sp = m["spec"]
        t400 = m["sweep"].get((400, "Full"), {}).get("tau_effective")
        t13 = m["sweep"].get((13000, "Full"), {}).get("tau_effective")
        t25 = m["sweep"].get((25000, "Full"), {}).get("tau_effective")
        d13 = (t13 / t400) if (t13 and t400) else None
        d25 = (t25 / t400) if (t25 and t400) else None
        best_fa = None
        best_fa_key = None
        if m["fa"]:
            best_fa_key = max(m["fa"].keys(), key=lambda k: m["fa"][k]["esr"] or 0.0)
            best_fa = m["fa"][best_fa_key]
        parities = [m["heldout"][k]["parity"] for k in m["heldout"]]
        q_scored = sum(1 for v in m["quality"].values() if v.get("spec") is not None)
        r25 = m["replay"].get(25000, {})
        score_rows.append({
            "checkpoint": sp["label"],
            "depth": sp["depth"],
            "status": m["status"],
            "delta_tau_cut_full_400": m["cut_minus_full"].get(400, {}).get("mean"),
            "delta_tau_cut_full_3k": m["cut_minus_full"].get(3000, {}).get("mean"),
            "delta_tau_cut_full_13k": m["cut_minus_full"].get(13000, {}).get("mean"),
            "delta_tau_cut_full_25k": m["cut_minus_full"].get(25000, {}).get("mean"),
            "replay_25k_jsd_bit": r25.get("jsd"),
            "replay_25k_top1_changed": r25.get("top1_changed"),
            "replay_25k_delta_hit1_pp": (100 * r25["delta_hit"]) if r25.get("delta_hit") is not None else None,
            "full_13k_vs_400": d13,
            "full_25k_vs_400": d25,
            "best_fa_esr": best_fa["esr"] if best_fa else None,
            "best_fa_dsr": best_fa["dsr"] if best_fa else None,
            "best_fa_gpu": best_fa["gpu"] if best_fa else None,
            "best_fa_cell": f"{best_fa_key[0] // 1000}K {best_fa_key[1]}" if best_fa_key else None,
            "heldout_quality_cells": f"{q_scored}/9",
            "heldout_parity_min": min(parities) if parities else None,
            "heldout_parity_max": max(parities) if parities else None,
        })
        for b in BUDGETS:
            for a in SWEEP_ARMS:
                row = m["sweep"].get((b, a))
                if row:
                    sweep_rows.append({"checkpoint": sp["label"], "depth": sp["depth"], "budget": b, "arm": a, **row})
            for a in ("Full", "Ret10", "Cut"):
                row = m["fa"].get((b, a))
                if row:
                    fa_rows.append({"checkpoint": sp["label"], "depth": sp["depth"], "budget": b, "arm": a, **row})
            if b in m["replay"]:
                replay_rows.append({"checkpoint": sp["label"], "depth": sp["depth"], "budget": b, **m["replay"][b]})
            for cond in ("Full", "Ret75", "Ret50", "Ret25", "Cut", "Zero"):
                ar = m["attn"].get((b, cond))
                if ar:
                    attn_rows.append({"checkpoint": sp["label"], "depth": sp["depth"], "budget": b, "condition": cond, **ar})
            ft = m["sweep"].get((b, "Full"), {}).get("tau_effective")
            zt = m["sweep"].get((b, "Zero"), {}).get("tau_effective")
            ct = m["sweep"].get((b, "Cut"), {}).get("tau_effective")
            if ft is not None and zt is not None and ct is not None:
                s3_rows.append({
                    "checkpoint": sp["label"], "depth": sp["depth"], "budget": b,
                    "tau_full": ft, "tau_zero": zt, "tau_cut": ct,
                    "delta_zero_minus_full": zt - ft,
                    "delta_cut_minus_zero": ct - zt,
                    "delta_cut_minus_full": ct - ft,
                    "visual_mass_full": m["attn"].get((b, "Full"), {}).get("visual_mass"),
                    "visual_mass_zero": m["attn"].get((b, "Zero"), {}).get("visual_mass"),
                })
        attn_layer_rows.extend(m["attn_layers"])
        for (ds, arm), h in sorted(m["heldout"].items()):
            q = m["quality"].get((ds, arm), {})
            rl = m["rouge_l"].get((ds, arm), {})
            held_rows.append({
                "checkpoint": sp["label"], "depth": sp["depth"], "dataset": ds, "arm": arm,
                **h, "quality_metric": q.get("metric"), "quality_ar": q.get("ar"),
                "quality_spec": q.get("spec"), "quality_delta": q.get("delta"),
                "rouge_l_ar": rl.get("ar"), "rouge_l_spec": rl.get("spec"), "rouge_l_delta": rl.get("delta"),
            })
        for track, slot_map in (("replay_25k", m["replay_slots_25k"]), ("free_decode_25k", m["free_slots_25k"])):
            for arm in ("Full", "Cut"):
                for item in slot_map[arm]:
                    s1_rows.append({"checkpoint": sp["label"], "depth": sp["depth"], "track": track, "arm": arm, **item})
        for (arm, idx), vals in sorted(m["thirds_25k"].items()):
            s2_rows.append({"checkpoint": sp["label"], "depth": sp["depth"], "budget": 25000, "arm": arm, "output_third": idx, **vals})

    profile_rows = [
        {
            "checkpoint": m["spec"]["label"],
            "short": m["spec"]["short"],
            "draft_layers": m["spec"]["depth"],
            "attention_heads": m["spec"]["heads"],
            "decode_topology": "AR Tree depth=5, top_k=10, max=59",
            "params_non_emb": m["spec"]["params_non_emb"],
            "params_total": m["spec"]["params_total"],
            "rope_mode": m["spec"]["rope_mode"],
            "epoch": m["spec"]["epoch"],
            "contract_sha256": m["contract_sha256"],
            "train_final_loss": m["train_end"].get("loss"),
            "train_final_top1": m["train_end"].get("top1"),
            "train_final_top3": m["train_end"].get("top3"),
            "local_ckpt": m["spec"]["local_ckpt"],
            "source_hf": m["spec"]["source_hf"],
            "report_md": m["spec"]["report"],
        }
        for m in models
    ]

    _safe_write_csv(tables_dir / "msd_video_profiles.csv", profile_rows)
    _safe_write_csv(tables_dir / "msd_video_scorecard.csv", score_rows)
    _safe_write_csv(tables_dir / "msd_video_sweep_sdpa.csv", sweep_rows)
    _safe_write_csv(tables_dir / "msd_video_deployment_fa.csv", fa_rows)
    _safe_write_csv(tables_dir / "msd_video_paired_contrasts.csv", paired_contrasts)
    _safe_write_csv(tables_dir / "msd_video_attention_summary.csv", attn_rows)
    _safe_write_csv(tables_dir / "msd_video_attention_layers.csv", attn_layer_rows)
    _safe_write_csv(tables_dir / "msd_video_replay_summary.csv", replay_rows)
    _safe_write_csv(tables_dir / "msd_video_heldout_summary.csv", held_rows)
    _safe_write_csv(tables_dir / "msd_video_s1_slots_25k.csv", s1_rows)
    _safe_write_csv(tables_dir / "msd_video_s2_thirds_25k.csv", s2_rows)
    _safe_write_csv(tables_dir / "msd_video_s3_zero_cut_25k.csv", s3_rows)
    _safe_write_csv(tables_dir / "msd_video_vs_image_comparison.csv", vvi_rows)

    n_complete = sum(1 for m in models if m["status"] == "COMPLETE")

    def _safe_est(val: float | None, fmt: str = ".3f", suffix: str = "") -> str:
        return f"{val:{fmt}}{suffix}" if val is not None else "N/D"

    def _vvi_val(depth: int, group: str, setting: str, metric: str) -> dict[str, Any] | None:
        return next(
            (r for r in vvi_rows if r["depth"] == depth and r["group"] == group and r["setting"] == setting and r["metric"] == metric),
            None,
        )

    lines: list[str] = [
        "# Tổng hợp Chẩn đoán Toàn diện 3 Checkpoint MSD Video Phase-2 (Depth 1 · Depth 3 · Depth 5 — Qwen2.5-VL-3B)",
        "",
        f"**Trạng thái tổng thể: `{n_complete}/3 COMPLETE` (`0` ô thiếu).** Tất cả 3 checkpoint được đánh giá **Shared-AR** trên cùng Target **`Qwen/Qwen2.5-VL-3B-Instruct` (`bf16`)** từ `{results_root}`:",
        "- Init từ Phase-1 `epoch_20` (text-only), fine-tune **Phase-2 Video** trên **1,593 video LLaVA-Video**, `20 epochs` (`1,980 steps`, `lr=5e-5`, `gb=16`, `rope_mode=1d`, `4×B200`).",
        "- Nguồn archive: `ihbkaiser/qwen25vl-3b-msd-checkpoints/video-phase2-checkpoints.zip`.",
        "- Tuân thủ cấu trúc template của [Siêu tổng hợp 7 checkpoints](../Sieu_tonghop_danhgia_checkpoints/README.md) và [Siêu tổng hợp MSD 1/3/5 layers](../Sieu_tonghop_MSD_1_3_5_layers/README.md) (Rung 0 đầy đủ; không bao gồm Rung 1 fine retention).",
        "",
        "> **Tóm tắt 4 phát hiện chính:**",
        "> 1. **Chấm dứt sụp đổ `Full` context dài (`13K–25K`):** Tỷ lệ bền vững `25K Full / 400 Full` đạt **`0.953×–0.957×`** (so với **`0.343×–0.474×`** ở bản train trên ảnh `epoch 40`). Tại `25K Full`, `τ_effective` tăng mạnh lên **`3.316` (`d1`, `+113.9%`)**, **`3.760` (`d3`, `+206.8%`)**, và **`3.941` (`d5`, `+210.5%`)**.",
        "> 2. **Triệt tiêu tự nhiên Visual Attention Sink:** Trên `25K Full`, `Visual Mass` giảm từ `75.3%–83%` (bản ảnh) xuống chỉ còn **`3.2%` (`d1`)**, **`4.6%` (`d3`)**, **`5.4%` (`d5`)**; ở `Replay 25K`, `JSD (Full vs Cut)` chỉ **`0.0143–0.0700 bit`** (so với `0.85–0.93 bit` ở bản ảnh).",
        "> 3. **Hiệu ứng vị trí vẫn còn tiềm ẩn dưới `Zero`:** Khi giữ nguyên vị trí token nhưng xóa feature visual (`25K Zero`), `Visual Mass` của `d3/d5` bật mạnh lên **`52.2% / 54.0%`** và `τ_eff` tụt xuống **`2.766 / 2.654`** — cho thấy mô hình video học *cổng hóa theo nội dung visual (content gating)* thay vì bỏ qua vị trí.",
        "> 4. **Cần `Ret10`/`Cut` để tối ưu tốc độ thực tế `25K` dù `τ_eff Full` đã cao:** Do chi phí tính `Draft` + `Draft KV` tỷ lệ với số visual token, tại `25K vdflash_fa (RTX 3090)` nhánh `Full` chậm hơn AR (`0.803×–0.969×`), trong khi **`Cut`/`Ret10`** đạt **`1.011×–1.032×`** (`DSR 1.060×–1.182×`) và trên `13K (A4000)` đạt **`1.058×–1.072×`** (`DSR 1.319×–1.399×`).",
        "",
        "> **Quy ước phần cứng & công bằng:** Toàn bộ 3 checkpoint (`d1`, `d3`, `d5`) chạy **Shared-AR** trên cùng GPU tại mỗi phép đo: **`RTX 3090`** cho `400 SDPA`, `25K SDPA/FA` và cả 3 bộ `Held-out`; **`RTX A4000`** cho `3K SDPA` và `13K SDPA/FA`. Mọi đối chiếu tốc độ (`ESR/DSR`) giữa `13K` và `25K` cần đọc kèm nhãn GPU; các metric `τ_effective`, `Parity`, `Draft KV`, `1B`, `2`, `S1–S3` và `Quality` là **bất biến phần cứng**.",
        "",
        "## Mục lục (Điều hướng nhanh)",
        "",
        '<div class="toc-wrap">',
        "",
        "| Phần | Mục | Nội dung chính | Hình / Bảng trọng tâm |",
        "|---|---|---|---|",
        "| **Phần I · Nền tảng & Hồ sơ** | [1. Thiết lập Thực nghiệm & Độ phủ Dữ liệu](#1-thiết-lập-thực-nghiệm--độ-phủ-dữ-liệu) | `VDC-50`, 3 bộ Held-out, ma trận `15,600` ca | Bảng 1 |",
        "| | [2. Hồ sơ Kiến trúc, Huấn luyện & Nguồn Lưu trữ](#2-hồ-sơ-kiến-trúc-huấn-luyện--nguồn-lưu-trữ) | `MSDDraftModel`, `1D-RoPE`, train log ep20 & Draft KV | **`F0`** · Bảng 2 |",
        "| | [3. Scorecard Tổng hợp C1–C5](#3-scorecard-tổng-hợp-c1c5) | Chấm điểm 5 tiêu chí C1–C5 | Bảng 3 |",
        "| **Phần II · 5 Nhóm Chẩn đoán** | [4. Nhóm 1A · Visual Retention (SDPA, 400 → 25K)](#4-nhóm-1a--visual-retention-sdpa-400--25k) | `Full → Cut`, `Ret75..Zero` & độ bền vững | `F1`, `F2` · Bảng 4 |",
        "| | [5. Nhóm 1A-FA · Triển khai Thực tế (vdflash_fa)](#5-nhóm-1a-fa--triển-khai-thực-tế-vdflash_fa-13k--25k) | `ESR/DSR` 13K/25K & phân rã Latency + VRAM | `F3`, `F4` · Bảng 5.1, 5.2 |",
        "| | [6. Nhóm 1B · VisualCut & Attention theo Tầng](#6-nhóm-1b--visualcut--cơ-chế-attention-theo-tầng-400--25k) | `Full vs Zero` & Visual Mass từng tầng `L0..L4` | `F5` · Bảng 6.1, 6.2 |",
        "| | [7. Nhóm 2 · Fixed-Trajectory Replay](#7-nhóm-2--fixed-trajectory-replay-full-vs-cut-400--25k) | `JSD (bit)`, `Top-1 đổi %`, `Hit@1` | `F6` · Bảng 7 |",
        "| | [8. Nhóm 3 · Khái quát hóa Held-out](#8-nhóm-3--khái-quát-hóa-held-out-videochair-vidhalluc-mvbench) | `VideoChair`, `VidHalluc`, `MVBench`, Parity & Quality | `F7`, `F8` · Bảng 8 |",
        "| **Phần III · Cơ chế & Đối chiếu** | [9. Insight S1 · S2 · S3 & Paired Shared-AR](#9-insight-s1--s2--s3--đối-chứng-ghép-cặp-shared-ar-d3d1-d5d3-d5d1) | Slot hazard/survival, 3 đoạn, `Zero/Cut` & `D3/D5/D1` | `F9`, `F10` · Bảng 9.1, 9.2 |",
        "| | [10. Đối chiếu Video Phase-2 vs Image Phase-2](#10-đối-chiếu-video-phase-2-1593-videos-ep-20-vs-image-phase-2-ep-40) | `1A/1B/2/3`, giới hạn & khuyến nghị triển khai | **`F11`** · Bảng 10.1, 10.2 |",
        "| | [11. Phụ lục Bảng CSV, Hình Vẽ & Nguồn Tái Lập](#11-phụ-lục-bảng-csv-hình-vẽ--nguồn-tái-lập) | 13 CSV, 12 hình 300 dpi & báo cáo đơn lẻ | Links tái lập |",
        "",
        "</div>",
        "",
        '<div style="page-break-after: always;"></div>',
        "",
        "## 1. Thiết lập Thực nghiệm & Độ phủ Dữ liệu",
        "",
        "| Nhóm thực nghiệm | Cấu hình đo | Số ca / checkpoint | Tổng 3 checkpoints |",
        "|---|---|---:|---:|",
        "| `1A` · Visual retention (`SDPA`) | `4` budgets (`400/3K/13K/25K`) × `7` arms (`Full, Ret75..10, Cut, Zero`) × `50` video | `1,400` | `4,200` |",
        "| `1A-FA` · Triển khai (`vdflash_fa`) | `2` budgets (`13K, 25K`) × `3` arms (`Full, Ret10, Cut`) × `50` video | `300` | `900` |",
        "| `1B` · Attention (`Mechanisms`) | `4` budgets × `6` điều kiện (`full, ret75..25, cut, zero`) × `50` video | `1,200` | `3,600` |",
        "| `2` · Fixed-trajectory replay | `4` budgets × `50` cặp `Full/Cut` (`cap=128` tokens) | `200` | `600` |",
        "| `3` · Held-out benchmarks | `3` arms (`Full, Ret10, Cut`) × (`VideoChair 100 + VidHalluc 100 + MVBench 500`) | `2,100` | `6,300` |",
        "| **Tổng cộng** | *(Shared-AR across `d1`, `d3`, `d5`)* | **`5,200`** | **`15,600`** |",
        "",
        "## 2. Hồ sơ Kiến trúc, Huấn luyện & Nguồn Lưu trữ",
        "",
        "![F0 · Kiến trúc và huấn luyện MSD Video Phase-2](figures/F0_msd_video_architecture_and_training.png)",
        "",
        "| Checkpoint | Layers · Heads | Non-Emb / Total | `contract_sha256` | Train ep20 `loss / top1 / top3` | Peak KV 25K (`F → R10 → C`) | Báo cáo lẻ |",
        "|---|---:|---:|---|---|---|---|",
    ]
    for m in models:
        sp = m["spec"]
        te = m["train_end"]
        tr_s = f"{te['loss']:.4f} / {te['top1']:.4f} / {te['top3']:.4f}" if te else "N/D"
        kv_f = m["fa"].get((25000, "Full"), {}).get("kv_mib")
        kv_r = m["fa"].get((25000, "Ret10"), {}).get("kv_mib")
        kv_c = m["fa"].get((25000, "Cut"), {}).get("kv_mib")
        kv_s = f"{kv_f:.2f} → {kv_r:.2f} → {kv_c:.2f} MiB" if (kv_f is not None and kv_r is not None and kv_c is not None) else "N/D"
        csha = m["contract_sha256"][:12] + "…" if len(m["contract_sha256"]) > 12 else m["contract_sha256"]
        lines.append(
            f"| [{sp['label']}]({sp['report']}) | `{sp['depth']}L · {sp['heads']}` | `{sp['params_non_emb']} / {sp['params_total']}` | `{csha}` | `{tr_s}` | `{kv_s}` | [bao_cao.md]({sp['report']}) |"
        )

    lines.extend([
        "",
        "## 3. Scorecard Tổng hợp C1–C5",
        "",
        "| Checkpoint | Trạng thái | C1 · Δτ_eff `Cut − Full` (`400 / 25K`) | C2 · Replay 25K (`JSD / Top-1 đổi / ΔHit@1`) | C3 · Bền vững Full (`13K/400 · 25K/400`) | C4 · ESR FA đỉnh (GPU) | C5 · Held-out (`ô điểm · Parity`) |",
        "|---|---|---|---|---|---|---|",
    ])
    for m, sc in zip(models, score_rows):
        sp = m["spec"]
        c1_400 = _fmt(m["cut_minus_full"][400]["mean"], m["cut_minus_full"][400]["lo"], m["cut_minus_full"][400]["hi"], signed=True) if 400 in m["cut_minus_full"] else "N/D"
        c1_25k = _fmt(m["cut_minus_full"][25000]["mean"], m["cut_minus_full"][25000]["lo"], m["cut_minus_full"][25000]["hi"], signed=True) if 25000 in m["cut_minus_full"] else "N/D"
        c2 = f"{sc['replay_25k_jsd_bit']:.4f} bit / {100*sc['replay_25k_top1_changed']:.1f}% / {sc['replay_25k_delta_hit1_pp']:+.2f} pp" if sc["replay_25k_jsd_bit"] is not None else "N/D"
        c3 = f"{sc['full_13k_vs_400']:.3f}× · {sc['full_25k_vs_400']:.3f}×" if (sc["full_13k_vs_400"] and sc["full_25k_vs_400"]) else "N/D"
        c4 = f"{sc['best_fa_esr']:.3f}× (DSR {sc['best_fa_dsr']:.3f}× · {sc['best_fa_cell']}, {_gpu_short(sc['best_fa_gpu'])})" if sc["best_fa_esr"] is not None else "N/D"
        c5 = f"{sc['heldout_quality_cells']} · {100*sc['heldout_parity_min']:.1f}%–{100*sc['heldout_parity_max']:.1f}%" if sc["heldout_parity_min"] is not None else "N/D"
        lines.append(f"| [{sp['short']}]({sp['report']}) | {sc['status']} | `{c1_400}` / `{c1_25k}` | {c2} | {c3} | {c4} | {c5} |")

    lines.extend([
        "",
        "## 4. Nhóm 1A · Visual Retention (`SDPA`, `400 → 25K`)",
        "",
        "![F1 · Visual Cut & Retention Sweep](figures/F1_msd_video_visual_cut_sweep.png)",
        "",
        "![F2 · Long-context collapse](figures/F2_msd_video_long_context_collapse.png)",
        "",
        "| Checkpoint | `400` Full → Cut (`Δτ`) | `3K` Full → Cut (`Δτ`) | `13K` Full → Cut (`Δτ`) | `25K` Full → Cut (`Δτ`) | `25K` Ret75 / Ret50 / Ret25 | `25K` Ret10 / Zero |",
        "|---|---|---|---|---|---|---|",
    ])
    for m in models:
        sp = m["spec"]
        def _fc(b: int) -> str:
            fv = m["sweep"].get((b, "Full"), {}).get("tau_effective")
            cv = m["sweep"].get((b, "Cut"), {}).get("tau_effective")
            if fv is None or cv is None:
                return "N/D"
            return f"{fv:.3f} → {cv:.3f} ({cv - fv:+.3f})"
        def _t(b: int, a: str) -> str:
            v = m["sweep"].get((b, a), {}).get("tau_effective")
            return f"{v:.3f}" if v is not None else "N/D"
        lines.append(
            f"| [{sp['short']}]({sp['report']}) | {_fc(400)} | {_fc(3000)} | {_fc(13000)} | {_fc(25000)} | "
            f"{_t(25000, 'Ret75')} / {_t(25000, 'Ret50')} / {_t(25000, 'Ret25')} | {_t(25000, 'Ret10')} / {_t(25000, 'Zero')} |"
        )

    lines.extend([
        "",
        "## 5. Nhóm 1A-FA · Triển khai Thực tế (`vdflash_fa`, `13K` & `25K`)",
        "",
        "![F3 · Speedup SDPA vs vdflash_fa](figures/F3_msd_video_speedup_all_budgets.png)",
        "",
        "![F4 · DSR, Draft KV & Latency](figures/F4_msd_video_dsr_and_kv.png)",
        "",
        "### 5.1. Bảng đối chiếu `τ_eff / ESR / DSR` qua `13K` & `25K` (`vdflash_fa`)",
        "",
        "| Checkpoint (`13K / 25K GPU`) | 13K Full (`τ / ESR / DSR`) | 13K Ret10 (`τ / ESR / DSR`) | 13K Cut (`τ / ESR / DSR`) | 25K Full (`τ / ESR / DSR`) | 25K Ret10 (`τ / ESR / DSR`) | 25K Cut (`τ / ESR / DSR`) |",
        "|---|---|---|---|---|---|---|",
    ])
    for m in models:
        sp = m["spec"]
        def _fa_s(b: int, a: str) -> str:
            r = m["fa"].get((b, a))
            if not r:
                return "N/D"
            return f"{r['tau_effective']:.3f} / {r['esr']:.3f}× / {r['dsr']:.3f}×"
        g13 = _gpu_short(m["fa"].get((13000, "Full"), {}).get("gpu", "unknown"))
        g25 = _gpu_short(m["fa"].get((25000, "Full"), {}).get("gpu", "unknown"))
        lines.append(
            f"| [{sp['short']}]({sp['report']}) (`13K: {g13} \\| 25K: {g25}`) | {_fa_s(13000, 'Full')} | {_fa_s(13000, 'Ret10')} | {_fa_s(13000, 'Cut')} | "
            f"{_fa_s(25000, 'Full')} | {_fa_s(25000, 'Ret10')} | {_fa_s(25000, 'Cut')} |"
        )

    lines.extend([
        "",
        "### 5.2. Phân rã Latency `AR vs Spec` (`25K`) & Áp lực VRAM",
        "",
        "| Checkpoint (`25K GPU`) | `25K SDPA` Cut (`ESR / DSR`) | `25K FA` Full: `AR / Spec` (s) [`Prefill + Draft + Verify`] | `25K FA` Cut: `AR / Spec` (s) [`Prefill + Draft + Verify`] | Peak VRAM 25K FA (GiB) |",
        "|---|---|---|---|---:|",
    ])
    for m in models:
        sp = m["spec"]
        sc25 = m["sweep"].get((25000, "Cut"))
        ff25 = m["fa"].get((25000, "Full"))
        fc25 = m["fa"].get((25000, "Cut"))
        g25 = _gpu_short(ff25["gpu"] if ff25 else "unknown")
        sdpa_s = f"{sc25['esr']:.3f}× / {sc25['dsr']:.3f}×" if sc25 else "N/D"
        full_lat = (
            f"{ff25['ar_s']:.2f} / {ff25['spec_s']:.2f} (`{ff25['prefill_s']:.2f} + {ff25['draft_s']:.2f} + {ff25['verify_s']:.2f}`)"
            if ff25 else "N/D"
        )
        cut_lat = (
            f"{fc25['ar_s']:.2f} / {fc25['spec_s']:.2f} (`{fc25['prefill_s']:.2f} + {fc25['draft_s']:.2f} + {fc25['verify_s']:.2f}`)"
            if fc25 else "N/D"
        )
        vram = f"{ff25['peak_vram_gib']:.2f}" if (ff25 and ff25.get("peak_vram_gib") is not None) else "N/D"
        lines.append(f"| [{sp['short']}]({sp['report']}) (`{g25}`) | {sdpa_s} | {full_lat} | {cut_lat} | {vram} |")

    d5_ff = models[2]["fa"].get((25000, "Full"))
    d5_fc = models[2]["fa"].get((25000, "Cut"))
    d5_draft_cmp = (
        f"`d5` tốn `{d5_ff['draft_s']:.2f}s` `Draft` ở `Full` so với `{d5_fc['draft_s']:.2f}s` ở `Cut`"
        if (d5_ff and d5_fc) else "bước `Draft` tăng mạnh theo số token visual"
    )
    lines.extend([
        "",
        f"**Phân tích triển khai 1A-FA:** Fine-tune trên video đã **giải quyết triệt để vấn đề chất lượng đoán nháp (`τ_eff`)** ở `25K Full` (`3.360–3.981` vs `1.226–1.550` ở bản ảnh), nhưng **chưa loại bỏ chi phí tính toán & KV cache của chuỗi 25K token** trong bước `Draft` ({d5_draft_cmp}, khiến `Full` vẫn tốn `Draft + Verify` lớn hơn lợi ích tiết kiệm vòng verify so với `Cut`). Do đó, ở context dài `25K`, **`Cut` hoặc `Ret10` vẫn bắt buộc** để đạt tăng tốc thực tế (`ESR > 1.0×`, `DSR 1.06×–1.18×`) và giảm Draft KV tới `146×`.",
        "",
        "## 6. Nhóm 1B · VisualCut & Cơ chế Attention theo Tầng (`400 → 25K`)",
        "",
        "![F5 · Attention sinks & layer profile](figures/F5_msd_video_attention_sinks.png)",
        "",
        "### 6.1. Tổng hợp `Visual Mass` qua 4 budget (`Full` vs `Zero`) & phân bố vùng tại `25K`",
        "",
        "| Checkpoint | `Visual Mass` `400 → 3K → 13K → 25K Full` (%) | `25K` `Visual Mass` (`Full / Zero`) | `25K` `Gen Target` (`Full → Cut`) | `25K` `Curr Draft` (`Full → Cut`) |",
        "|---|---|---|---|---|",
    ])
    for m in models:
        sp = m["spec"]
        def _vm(b: int, c: str) -> str:
            v = m["attn"].get((b, c), {}).get("visual_mass")
            return f"{100*v:.1f}" if v is not None else "N/D"
        def _rm(c: str, k: str) -> str:
            v = m["attn"].get((25000, c), {}).get(k)
            return f"{100*v:.1f}%" if v is not None else "N/D"
        lines.append(
            f"| [{sp['short']}]({sp['report']}) | {_vm(400, 'Full')} → {_vm(3000, 'Full')} → {_vm(13000, 'Full')} → {_vm(25000, 'Full')} | "
            f"{_vm(25000, 'Full')}% / {_vm(25000, 'Zero')}% | {_rm('Full', 'generated_target_mass')} → {_rm('Cut', 'generated_target_mass')} | "
            f"{_rm('Full', 'current_draft_mass')} → {_rm('Cut', 'current_draft_mass')} |"
        )

    lines.extend([
        "",
        "### 6.2. `Visual Mass` theo từng tầng Draft (`L0..L4`) tại `25K Full` (%)",
        "",
        "| Checkpoint | `L0` | `L1` | `L2` | `L3` | `L4` |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for m in models:
        sp = m["spec"]
        lmap = {
            int(r["layer_index"]): r["visual_mass"]
            for r in m["attn_layers"]
            if r["budget"] == 25000 and r["condition"] == "Full" and r.get("visual_mass") is not None
        }
        cells = [f"{100 * lmap[i]:.2f}%" if i in lmap else "—" for i in range(5)]
        lines.append(f"| [{sp['short']}]({sp['report']}) | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "**Phân tích cơ chế 1B:** Khác hẳn bản train trên ảnh (nơi `Visual Mass 25K Full` phình lên `75.3%–83.0%`), mô hình video **tự học cách triệt tiêu Visual Sink**: ngay cả ở `25K Full`, tổng `Visual Mass` chỉ **`3.2%–5.4%`** (riêng `L0` của `d5` cao nhất là `15.63%`, các tầng sâu `L1–L4` giữ dưới `4.5%`). Tuy nhiên, thí nghiệm **`Zero`** (giữ vị trí nhưng đặt giá trị feature visual = `0`) lộ ra điểm tinh tế: **`Visual Mass` ở `d3` bật từ `4.6% → 52.2%` và ở `d5` bật từ `5.4% → 54.0%`** (kéo `τ_eff` tụt xuống `2.766 / 2.654`), chứng tỏ mô hình video nhận diện và *bỏ qua token visual dựa vào đặc trưng nội dung (content gating)* — mất nội dung visual thật khiến attention quay lại hút vào các vị trí visual rỗng.",
        "",
        "## 7. Nhóm 2 · Fixed-Trajectory Replay (`Full vs Cut`, `400 → 25K`)",
        "",
        "![F6 · Fixed-trajectory replay](figures/F6_msd_video_replay.png)",
        "",
        "| Checkpoint | Budget | JSD (bit) | Top-1 đổi (%) | Hit@1 Full | Hit@1 Cut | ΔHit@1 (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for m in models:
        sp = m["spec"]
        for b in BUDGETS:
            r = m["replay"].get(b)
            if r:
                lines.append(
                    f"| [{sp['short']}]({sp['report']}) | {b:,} | {r['jsd']:.4f} | {100*r['top1_changed']:.1f}% | "
                    f"{100*r['hit_full']:.2f}% | {100*r['hit_cut']:.2f}% | {100*r['delta_hit']:+.2f} |"
                )

    lines.extend([
        "",
        "## 8. Nhóm 3 · Khái quát hóa Held-out (`VideoChair`, `VidHalluc`, `MVBench`)",
        "",
        "> **Lưu ý diễn giải (`WORKFLOW_NOTES.md` §3):** `τ_effective` đo *độ dài token chấp nhận trung bình mỗi vòng xác minh* (căn chỉnh draft–target), **không phải** độ chính xác trả lời (answer accuracy). Chất lượng tác vụ thực tế được báo riêng ở cột `Quality (AR / Spec / Δ vs AR)`.",
        "",
        "![F7 · Held-out speed](figures/F7_msd_video_heldout_speed.png)",
        "",
        "![F8 · Held-out parity & quality](figures/F8_msd_video_heldout_quality_parity.png)",
        "",
        "| Checkpoint (`GPU`) | Dataset | Arm | `τ_effective` | `ESR ×` | `DSR ×` | Parity | Quality metric (`AR / Spec / Δ vs AR`) |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ])
    for m in models:
        sp = m["spec"]
        for ds in HELDOUT_DATASETS:
            for arm in ("Full", "Ret10", "Cut"):
                h = m["heldout"].get((ds, arm))
                if not h:
                    continue
                q = m["quality"].get((ds, arm), {})
                rl = m["rouge_l"].get((ds, arm), {})
                gh = _gpu_short(h.get("gpu", "unknown"))
                if q.get("spec") is not None and q.get("ar") is not None:
                    q_s = f"`{q['metric']}`: {q['ar']:.3f} / {q['spec']:.3f} ({q['delta']:+.3f})"
                    if ds == "videochair" and rl.get("spec") is not None and rl.get("ar") is not None:
                        q_s += f"; `ROUGE-L`: {rl['ar']:.3f} / {rl['spec']:.3f} ({rl['delta']:+.3f})"
                else:
                    q_s = "N/D"
                lines.append(
                    f"| [{sp['short']}]({sp['report']}) (`{gh}`) | `{ds}` | {arm} | "
                    f"{_safe_est(h['tau_effective'])} | {_safe_est(h['esr'], suffix='×')} | {_safe_est(h['dsr'], suffix='×')} | "
                    f"{100 * h['parity']:.1f}% | {q_s} |"
                )

    lines.extend([
        "",
        "## 9. Insight `S1 · S2 · S3` & Đối chứng Ghép cặp Shared-AR (`D3−D1`, `D5−D3`, `D5−D1`)",
        "",
        "![F9 · Insight S1 slot hazard & survival](figures/F9_msd_video_s1_slot_survival.png)",
        "",
        "![F10 · Insights S2 & S3](figures/F10_msd_video_s2_s3_dynamics.png)",
        "",
        "### 9.1. Bảng Insight `S1`, `S2`, `S3` tại `25K`",
        "",
        "| Checkpoint | **S1 · Replay 25K** Slot-1 Hazard (`F → C`) | **S1 · Replay 25K** Survival @Slot-3 (`F → C`) | **S1 · Free 25K** Slot-1 Hazard (`F → C`) | **S2 · 25K Output 3 phần** `τ_eff Full` (`Đầu / Giữa / Cuối`) | **S2 · 25K** `0-accept` (`F → C`) | **S3 · 25K** `Δ(Zero−Full)` / `Δ(Cut−Zero)` |",
        "|---|---|---|---|---|---|---|",
    ])
    for m in models:
        sp = m["spec"]
        rh_f = m["replay_slots_25k"]["Full"][0]["hazard"] if m["replay_slots_25k"]["Full"] else None
        rh_c = m["replay_slots_25k"]["Cut"][0]["hazard"] if m["replay_slots_25k"]["Cut"] else None
        rs3_f = next((r["survival"] for r in m["replay_slots_25k"]["Full"] if r["slot"] == 3), None)
        rs3_c = next((r["survival"] for r in m["replay_slots_25k"]["Cut"] if r["slot"] == 3), None)
        fh_f = m["free_slots_25k"]["Full"][0]["hazard"] if m["free_slots_25k"]["Full"] else None
        fh_c = m["free_slots_25k"]["Cut"][0]["hazard"] if m["free_slots_25k"]["Cut"] else None

        def _pct(v: float | None) -> str:
            return f"{100 * v:.1f}%" if v is not None else "N/D"

        t_parts = [
            f"{m['thirds_25k'][('Full', t)]['tau_effective']:.2f}"
            if ("Full", t) in m["thirds_25k"] and m["thirds_25k"][("Full", t)].get("tau_effective") is not None
            else "N/D"
            for t in (1, 2, 3)
        ]
        ef_vals = [m["thirds_25k"][("Full", t)]["empty_frac"] for t in (1, 2, 3) if ("Full", t) in m["thirds_25k"] and m["thirds_25k"][("Full", t)].get("empty_frac") is not None]
        ec_vals = [m["thirds_25k"][("Cut", t)]["empty_frac"] for t in (1, 2, 3) if ("Cut", t) in m["thirds_25k"] and m["thirds_25k"][("Cut", t)].get("empty_frac") is not None]
        ef_s = f"{100 * float(np.mean(ef_vals)):.1f}%" if ef_vals else "N/D"
        ec_s = f"{100 * float(np.mean(ec_vals)):.1f}%" if ec_vals else "N/D"

        tf = m["sweep"].get((25000, "Full"), {}).get("tau_effective")
        tz = m["sweep"].get((25000, "Zero"), {}).get("tau_effective")
        tc = m["sweep"].get((25000, "Cut"), {}).get("tau_effective")
        dzf_s = f"`{tz - tf:+.3f}`" if (tf is not None and tz is not None) else "N/D"
        dcz_s = f"`{tc - tz:+.3f}`" if (tz is not None and tc is not None) else "N/D"
        lines.append(
            f"| [{sp['short']}]({sp['report']}) | {_pct(rh_f)} → {_pct(rh_c)} | {_pct(rs3_f)} → {_pct(rs3_c)} | "
            f"{_pct(fh_f)} → {_pct(fh_c)} | {' / '.join(t_parts)} | {ef_s} → {ec_s} | {dzf_s} / {dcz_s} |"
        )

    lines.extend([
        "",
        "### 9.2. Đối chứng Ghép cặp Shared-AR (`D3−D1`, `D5−D3`, `D5−D1`)",
        "",
        "| Dataset | Budget | GPU | Contrast | `Δτ_effective` (95% CI) | `ΔDSR` (95% CI) | `ΔESR` (95% CI) |",
        "|---|---:|---|---|---|---|---|",
    ])
    for row in paired_contrasts:
        if row["dataset"] == "vdc_sdpa" and row["budget"] in ("3000", "13000"):
            continue
        dt = _fmt(row["tau_effective"], row["tau_effective_lo"], row["tau_effective_hi"], signed=True)
        dd = _fmt(row["dsr"], row["dsr_lo"], row["dsr_hi"], suffix="x", signed=True)
        de = _fmt(row["esr"], row["esr_lo"], row["esr_hi"], suffix="x", signed=True)
        lines.append(f"| `{row['dataset']}` | {row['budget']} | {row['gpu']} | `{row['contrast']}` | {dt} | {dd} | {de} |")

    lines.extend([
        "",
        "## 10. Đối chiếu Video Phase-2 (1,593 videos, ep 20) vs Image Phase-2 (ep 40)",
        "",
        "Đọc đối chứng từ `markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/`. Chi tiết đầy đủ tại [msd_video_vs_image_comparison.csv](tables/msd_video_vs_image_comparison.csv).",
        "",
    ])
    if vvi_rows:
        lines.extend([
            "![F11 · Video Phase-2 vs Image Phase-2](figures/F11_msd_video_vs_image_comparison.png)",
            "",
            "### 10.1. Đối chiếu Nhóm 1A (`SDPA Full / Cut`, `400 → 25K`)",
            "",
            "| Depth | Budget | Arm | Video ep20 `τ_eff` | Image ep40 `τ_eff` | `Δ(Video − Image)` | `%` |",
            "|---:|---:|---|---:|---:|---:|---:|",
        ])
        for r in vvi_rows:
            if r["group"] == "1A_sdpa" and r["metric"] == "tau_effective" and r["setting"].endswith((":Full", ":Cut")):
                b_s, arm_s = r["setting"].split(":")
                vv = f"{r['video_val']:.3f}" if r["video_val"] is not None else "N/D"
                iv = f"{r['image_val']:.3f}" if r["image_val"] is not None else "N/D"
                dv = f"{r['delta_vid_minus_img']:+.3f}" if r["delta_vid_minus_img"] is not None else "N/D"
                pv = f"{r['pct_change']:+.1f}%" if r["pct_change"] is not None else "N/D"
                lines.append(f"| {r['depth']}L | {int(b_s):,} | {arm_s} | {vv} | {iv} | {dv} | {pv} |")

        lines.extend([
            "",
            "### 10.2. Đối chiếu chéo `1B · 2 · 3` (`25K` & Held-out: Video ep20 vs Image ep40)",
            "",
            "| Depth | `1B` Visual Mass `25K Full` (`Vid / Img`) | `2` Replay `25K JSD` (`Vid / Img` bit) | `2` Top-1 đổi `25K` (`Vid / Img`) | `3` VideoChair `Full` (`Vid / Img` `τ_eff`) | `3` VidHalluc `Full` (`Vid / Img` `τ_eff`) | `3` MVBench `Full` (`Vid / Img` `τ_eff`) |",
            "|---:|---|---|---|---|---|---|",
        ])
        for d in (1, 3, 5):
            vm = _vvi_val(d, "1B_attn", "25000:Full", "visual_mass")
            jsd = _vvi_val(d, "2_replay", "25000", "jsd")
            t1c = _vvi_val(d, "2_replay", "25000", "top1_changed")
            vc = _vvi_val(d, "3_heldout", "videochair:Full", "tau_effective")
            vh = _vvi_val(d, "3_heldout", "vidhalluc:Full", "tau_effective")
            mv = _vvi_val(d, "3_heldout", "mvbench:Full", "tau_effective")

            def _pair(rec: dict[str, Any] | None, scale: float = 1.0, fmt: str = ".3f", suf: str = "") -> str:
                if not rec or rec["video_val"] is None or rec["image_val"] is None:
                    return "N/D"
                return f"{rec['video_val'] * scale:{fmt}}{suf} / {rec['image_val'] * scale:{fmt}}{suf}"

            lines.append(
                f"| {d}L | {_pair(vm, 100.0, '.1f', '%')} | {_pair(jsd, 1.0, '.4f')} | {_pair(t1c, 100.0, '.1f', '%')} | "
                f"{_pair(vc)} | {_pair(vh)} | {_pair(mv)} |"
            )

        lines.extend([
            "",
            "**Giới hạn & Khuyến nghị triển khai:**",
            "- **Giới hạn:** (1) Hai họ checkpoint khác số epoch và dữ liệu Phase-2 (`ep 20` trên `1,593` video vs `ep 40` trên ảnh), nên đây là so sánh chế độ huấn luyện tổng thể chứ chưa cô lập hoàn toàn hiệu ứng số epoch. (2) Ở context rất ngắn **`400 Cut`**, bản video thấp hơn nhẹ bản ảnh (**`-6.5%` đến `-7.8%`**). (3) `13K` (`vdflash_fa`) chạy trên `RTX A4000` còn `25K` chạy trên `RTX 3090`, nên không so trực tiếp `ESR/DSR` tuyệt đối giữa hai budget khác GPU.",
            "- **Khuyến nghị chọn Depth & Chế độ:**",
            "  - **Tối đa tốc độ end-to-end (`ESR/DSR`) trên context dài:** chọn **`MSD-d1-vid (1L)`** kết hợp **`Cut` hoặc `Ret10`** (`13K A4000`: **`1.072× / DSR 1.399×`**; `25K 3090`: **`1.031× / DSR 1.164×`**, Draft KV chỉ `24.27 → 0.16 MiB`).",
            "  - **Tối đa `τ_effective` và giữ `Full` ổn định mọi độ dài:** chọn **`MSD-d5-vid (5L)`** (`400 Full = 4.134`, `25K Full = 3.941`, `25K Cut = 4.006`, `VideoChair Full = 4.312`); khi triển khai `25K` trên `vdflash_fa`, bật **`Cut`** để đạt **`ESR = 1.032× / DSR = 1.182×`**.",
            "  - **Lưu ý riêng cho `MSD-d3-vid (3L)`:** xuất hiện sụt cục bộ ở `13K Cut` (`3.239` vs `3.742` Full; `Replay 13K ΔHit@1 = -10.06 pp`), nên ưu tiên **`Ret10`** thay vì `Cut` nếu dùng `d3` ở `13K`.",
        ])
    else:
        lines.append("*Không tìm thấy bảng tham chiếu `markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/`.*")

    lines.extend([
        "",
        "## 11. Phụ lục Bảng CSV, Hình Vẽ & Nguồn Tái Lập",
        "",
        "- **13 bảng CSV (`tables/`):** "
        "[msd_video_profiles.csv](tables/msd_video_profiles.csv) · [msd_video_scorecard.csv](tables/msd_video_scorecard.csv) · "
        "[msd_video_sweep_sdpa.csv](tables/msd_video_sweep_sdpa.csv) · [msd_video_deployment_fa.csv](tables/msd_video_deployment_fa.csv) · "
        "[msd_video_paired_contrasts.csv](tables/msd_video_paired_contrasts.csv) · [msd_video_attention_summary.csv](tables/msd_video_attention_summary.csv) · "
        "[msd_video_attention_layers.csv](tables/msd_video_attention_layers.csv) · [msd_video_replay_summary.csv](tables/msd_video_replay_summary.csv) · "
        "[msd_video_heldout_summary.csv](tables/msd_video_heldout_summary.csv) · [msd_video_s1_slots_25k.csv](tables/msd_video_s1_slots_25k.csv) · "
        "[msd_video_s2_thirds_25k.csv](tables/msd_video_s2_thirds_25k.csv) · [msd_video_s3_zero_cut_25k.csv](tables/msd_video_s3_zero_cut_25k.csv) · "
        "[msd_video_vs_image_comparison.csv](tables/msd_video_vs_image_comparison.csv).",
        "- **12 bộ hình 300 dpi (PDF + PNG, `figures/`):** `F0`–`F10` và `F11` (Video vs Image).",
        "- **Báo cáo đơn lẻ:** "
        "[MSD-d1-video](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) · "
        "[MSD-d3-video](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) · "
        "[MSD-d5-video](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) · "
        "[MSD 1/3/5 Image Reference](../Sieu_tonghop_MSD_1_3_5_layers/README.md).",
        "",
    ])

    (out_pack / md_name).write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--out-pack", type=Path, default=DEFAULT_OUT_PACK)
    parser.add_argument("--image-tables-dir", type=Path, default=DEFAULT_IMAGE_TABLES)
    parser.add_argument("--md-name", default="README.md")
    parser.add_argument("--pdf-name", default="Bao_cao_tong_hop_MSD_video_1_3_5_layers.pdf")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_pack: Path = args.out_pack
    results_root: Path = args.results_root
    fig_dir = out_pack / "figures"
    tables_dir = out_pack / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    models = [_load_video_checkpoint(sp, results_root) for sp in VIDEO_SPECS]
    paired_contrasts = _collect_paired_contrasts(results_root)
    vvi_rows = _collect_video_vs_image(models, args.image_tables_dir)

    _plot_f0_architecture(models, fig_dir)
    _plot_f1_cut_sweep(models, fig_dir)
    _plot_f2_long_context(models, fig_dir)
    _plot_f3_speedup(models, fig_dir)
    _plot_f4_dsr_and_kv(models, fig_dir)
    _plot_f5_attention(models, fig_dir)
    _plot_f6_replay(models, fig_dir)
    _plot_f7_heldout(models, fig_dir)
    _plot_f8_quality_parity(models, fig_dir)
    _plot_f9_s1_slots(models, fig_dir)
    _plot_f10_s2_s3_dynamics(models, fig_dir)
    _plot_f11_video_vs_image(vvi_rows, fig_dir)

    md_path = out_pack / args.md_name
    _write_tables_and_report(models, paired_contrasts, vvi_rows, out_pack, results_root, md_name=args.md_name)
    pdf_out = out_pack / args.pdf_name
    export_super_report_pdf(md_path, pdf_out)
    print(f"Built MSD video 1/3/5-layer super-report at {md_path} and {pdf_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
