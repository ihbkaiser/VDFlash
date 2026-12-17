"""Build the polished 3-depth MSD (1L vs 3L vs 5L) synthesis dossier, figures, tables, and PDF.

Follows the layout and analytical depth of ``markdown/Sieu_tonghop_danhgia_checkpoints/``
for the three unified 1D-RoPE / epoch-40 MSD checkpoints on ``Qwen/Qwen2.5-VL-3B-Instruct``:
  - ``msd_d1`` (1L) from ``results/checkpoint_diagnostics_20261208/shared``
  - ``msd_d3`` (3L) & ``msd_d5`` (5L) from ``results/checkpoint_diagnostics_msd_d3_d5_20261217/shared``
"""

from __future__ import annotations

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
from matplotlib.lines import Line2D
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

OUT_PACK = WORKSPACE_ROOT / "markdown/Sieu_tonghop_MSD_1_3_5_layers"
D1_SHARED = WORKSPACE_ROOT / "results/checkpoint_diagnostics_20261208/shared"
D3D5_SHARED = WORKSPACE_ROOT / "results/checkpoint_diagnostics_msd_d3_d5_20261217/shared"
RUNG1_SHARED = WORKSPACE_ROOT / "results/checkpoint_diagnostics_msd_rung1_20261217/shared"
RUNG1_ARMS: tuple[str, ...] = ("Ret20", "Ret15", "Ret05", "Ret02", "Ret01")
DENSE_RETENTION_ARMS: tuple[str, ...] = (
    "Full", "Ret75", "Ret50", "Ret25",
    "Ret20", "Ret15", "Ret10", "Ret05", "Ret02", "Ret01",
    "Cut", "Zero",
)

MSD_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "msd_d1",
        "label": "MSD-Qwen2.5VL-3B-d1",
        "short": "MSD-d1 (1L)",
        "depth": 1,
        "heads": "16Q / 2KV (GQA)",
        "params_non_emb": "85.47M",
        "params_total": "396.63M",
        "params_non_emb_m": 85.47,
        "params_total_m": 396.63,
        "rope_mode": "1d",
        "epoch": 40,
        "arm_prefix": "MSD_",
        "rung1_prefix": "D1_",
        "shared_root": D1_SHARED,
        "report": "../Baocao_MSD_d1_3B_20261208/bao_cao.md",
        "report_dir": "Baocao_MSD_d1_3B_20261208",
        "local_ckpt": "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1",
        "source_hf": "Local retrain (msd-3b-retrain)",
        "color": "#d62728",
        "ls": "--",
        "marker": "o",
        "status": "COMPLETE",
    },
    {
        "key": "msd_d3",
        "label": "MSD-Qwen2.5VL-3B-d3",
        "short": "MSD-d3 (3L)",
        "depth": 3,
        "heads": "16Q / 2KV (GQA)",
        "params_non_emb": "239.62M",
        "params_total": "550.79M",
        "params_non_emb_m": 239.62,
        "params_total_m": 550.79,
        "rope_mode": "1d",
        "epoch": 40,
        "arm_prefix": "D3_",
        "rung1_prefix": "D3_",
        "shared_root": D3D5_SHARED,
        "report": "../Baocao_MSD_d3_3B_20261217/bao_cao.md",
        "report_dir": "Baocao_MSD_d3_3B_20261217",
        "local_ckpt": "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d3",
        "source_hf": "ihbkaiser/qwen25vl-3b-msd-checkpoints (MSD-Qwen2.5VL-3B-Instruct-d3-d5.zip)",
        "color": "#1f77b4",
        "ls": "-",
        "marker": "s",
        "status": "COMPLETE",
    },
    {
        "key": "msd_d5",
        "label": "MSD-Qwen2.5VL-3B-d5",
        "short": "MSD-d5 (5L)",
        "depth": 5,
        "heads": "16Q / 2KV (GQA)",
        "params_non_emb": "393.78M",
        "params_total": "704.94M",
        "params_non_emb_m": 393.78,
        "params_total_m": 704.94,
        "rope_mode": "1d",
        "epoch": 40,
        "arm_prefix": "D5_",
        "rung1_prefix": "D5_",
        "shared_root": D3D5_SHARED,
        "report": "../Baocao_MSD_d5_3B_20261217/bao_cao.md",
        "report_dir": "Baocao_MSD_d5_3B_20261217",
        "local_ckpt": "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d5",
        "source_hf": "ihbkaiser/qwen25vl-3b-msd-checkpoints (MSD-Qwen2.5VL-3B-Instruct-d3-d5.zip)",
        "color": "#2ca02c",
        "ls": "-",
        "marker": "^",
        "status": "COMPLETE",
    },
)


def _load_vdc_arms(
    sdir: Path,
    prefix: str,
    arms: tuple[str, ...],
    backend: str,
) -> dict[str, dict[str, Any]]:
    """Load packed arm metrics for a single vdc50_<budget>_<backend> directory."""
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
            "tau_proposal": tp, "tau_proposal_lo": tp_lo, "tau_proposal_hi": tp_hi,
            "tau_effective": te, "tau_effective_lo": te_lo, "tau_effective_hi": te_hi,
            "esr": esr, "esr_lo": esr_lo, "esr_hi": esr_hi,
            "dsr": dsr, "dsr_lo": dsr_lo, "dsr_hi": dsr_hi,
            "parity": st["parity"], "kv_mib": st["kv_mib"],
            "gpu": gpu, "backend": backend, "n": st["n"],
            "ar_s": st["ar_total_s"], "spec_s": st["spec_total_s"],
            "prefill_s": st["prefill_s"], "draft_s": st["draft_s"], "verify_s": st["verify_s"],
            "peak_vram_gib": vram_gb,
            "kept_visual_tokens": st.get("visual_kept"),
        }
    return out


def _load_msd_checkpoint(spec: dict[str, Any]) -> dict[str, Any]:
    """Load all 5 diagnostic groups, Rung 1 fine retention, and S1/S2/layer stats for one MSD checkpoint."""
    shared_root: Path = spec["shared_root"]
    prefix: str = spec["arm_prefix"]
    r1_prefix: str = spec["rung1_prefix"]
    sweep: dict[tuple[int, str], dict[str, Any]] = {}
    rung1: dict[tuple[int, str], dict[str, Any]] = {}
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

        r1_dir = RUNG1_SHARED / f"vdc50_{b}_sdpa"
        for arm, vals in _load_vdc_arms(r1_dir, r1_prefix, RUNG1_ARMS, "sdpa").items():
            rung1[(b, arm)] = vals

        fdir = shared_root / f"vdc50_{b}_fa"
        for arm, vals in _load_vdc_arms(fdir, prefix, ("Full", "Ret10", "Cut"), "vdflash_fa").items():
            fa[(b, arm)] = vals
    sweep_dense = {**sweep, **rung1}

    replay: dict[int, dict[str, Any]] = {}
    attn: dict[tuple[int, str], dict[str, float | None]] = {}
    attn_layers: list[dict[str, Any]] = []
    for b in BUDGETS:
        mdir = shared_root / f"mechanisms_{b}" / spec["key"]
        rsum = json.loads((mdir / "replay_summary.json").read_text(encoding="utf-8"))["summary"]
        rmap = {r["metric"]: r for r in rsum}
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
        by_c: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in csv.DictReader((mdir / "case_attention_summary.csv").open(encoding="utf-8")):
            by_c[row["visual_condition"]].append(row)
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
    for ds in ("videochair", "vidhalluc", "mvbench"):
        hdir = shared_root / f"heldout_{ds}"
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
                    "tau_effective": te, "tau_effective_lo": te_lo, "tau_effective_hi": te_hi,
                    "esr": esr, "esr_lo": esr_lo, "esr_hi": esr_hi,
                    "dsr": dsr, "dsr_lo": dsr_lo, "dsr_hi": dsr_hi,
                    "parity": st["parity"], "kv_mib": st["kv_mib"],
                    "gpu": hgpu, "backend": "sdpa", "n": st["n"],
                    "ar_s": st["ar_total_s"], "spec_s": st["spec_total_s"],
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
    for r in sorted(read_csv(tbl_dir / "replay_slot_summary.csv"), key=lambda x: int(x["slot"])):
        if int(r["budget"]) == 25000 and r["arm"] in ("Full", "Cut"):
            replay_slots_25k[r["arm"]].append({
                "slot": int(r["slot"]),
                "survival": _f(r.get("survival")),
                "hazard": _f(r.get("hazard")),
                "hit_at_1": _f(r.get("hit_at_1")),
            })

    free_slots_25k: dict[str, list[dict[str, Any]]] = {"Full": [], "Cut": []}
    for r in sorted(read_csv(tbl_dir / "free_slot_summary.csv"), key=lambda x: int(x["slot"])):
        if int(r["budget"]) == 25000 and r["arm"] in ("Full", "Cut"):
            free_slots_25k[r["arm"]].append({
                "slot": int(r["slot"]),
                "survival": _f(r.get("survival")),
                "hazard": _f(r.get("hazard")),
                "hit_at_1": None,
            })

    iter_map: dict[tuple[str, str, int], float] = {}
    for r in read_csv(tbl_dir / "iteration_summary.csv"):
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

    return {
        "spec": spec,
        "sweep": sweep,
        "rung1": rung1,
        "sweep_dense": sweep_dense,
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


def _collect_d5_d3_paired() -> list[dict[str, Any]]:
    """Compute paired D5 - D3 bootstrap contrasts from the Shared-AR D3D5_SHARED runs."""
    out: list[dict[str, Any]] = []
    for backend, suffix in (("sdpa", "sdpa"), ("vdflash_fa", "fa")):
        for b in BUDGETS:
            if backend == "vdflash_fa" and b not in (13000, 25000):
                continue
            p = D3D5_SHARED / f"vdc50_{b}_{suffix}" / "samples.jsonl"
            if not p.is_file():
                continue
            rows = _read_jsonl(p)
            gpu = _gpu_short(json.loads((D3D5_SHARED / f"vdc50_{b}_{suffix}" / "summary.json").read_text()).get("gpu_name"))
            arms = ("Full", "Ret10", "Cut") if backend == "vdflash_fa" else ("Full", "Cut", "Zero")
            for arm in arms:
                row: dict[str, Any] = {"dataset": f"vdc_{backend}", "budget": str(b), "gpu": gpu, "contrast": f"D5_{arm} - D3_{arm}"}
                for mkey in ("tau_effective", "dsr", "esr"):
                    est = _paired_arm_contrast(rows, f"D5_{arm}", f"D3_{arm}", mkey)
                    row[mkey] = est["mean"] if est else None
                    row[f"{mkey}_lo"] = est["lo"] if est else None
                    row[f"{mkey}_hi"] = est["hi"] if est else None
                    row["n"] = est["n"] if est else None
                out.append(row)
    for ds in ("videochair", "vidhalluc", "mvbench"):
        p = D3D5_SHARED / f"heldout_{ds}" / "samples.jsonl"
        rows = _read_jsonl(p)
        gpu = _gpu_short(json.loads((D3D5_SHARED / f"heldout_{ds}" / "summary.json").read_text()).get("gpu_name"))
        for arm in ("Full", "Ret10", "Cut"):
            row = {"dataset": ds, "budget": "heldout", "gpu": gpu, "contrast": f"D5_{arm} - D3_{arm}"}
            for mkey in ("tau_effective", "dsr", "esr"):
                est = _paired_arm_contrast(rows, f"D5_{arm}", f"D3_{arm}", mkey)
                row[mkey] = est["mean"] if est else None
                row[f"{mkey}_lo"] = est["lo"] if est else None
                row[f"{mkey}_hi"] = est["hi"] if est else None
                row["n"] = est["n"] if est else None
            out.append(row)
    return out


def _plot_f0_architecture(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.0, 7.6), gridspec_kw={"width_ratios": [1.12, 1.05]})

    ax_l.set_xlim(-0.2, 10.8)
    ax_l.set_ylim(0.1, 10.0)
    ax_l.axis("off")
    ax_l.set_title("F0a · Kiến trúc Thống nhất MSD (1L / 3L / 5L) & Suy luận EAGLE-2 Tree", fontsize=10.6, fontweight="bold", pad=8)

    def _box(ax, x, y, w, h, title, body, fc="#f8fafc", ec="#334e68", title_c="#102a43", lw=1.5, fs_t=7.8, fs_b=6.7, align="left"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.15", facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=fs_t, fontweight="bold", color=title_c, zorder=4)
        bx = x + w / 2 if align == "center" else x + 0.16
        ax.text(bx, y + h - 0.48, body, ha=align, va="top", fontsize=fs_b, color="#243b53", linespacing=1.32, zorder=4)

    _box(
        ax_l, 0.0, 8.20, 10.60, 1.55,
        "TARGET ĐÓNG BĂNG · Qwen/Qwen2.5-VL-3B-Instruct (36L · d=2,048 · 16Q/2KV · vocab=151,936 · bf16)",
        "• Luôn nhận 100% Visual Tokens (400 / 3K / 13K / 25K, 12 frames @ 200,704 px) + Text · Xuất hidden_states[-1] (tầng L35) & embed_tokens.\n"
        "• Điều kiện Can thiệp tại Drafter: Full (100% vis), Ret75..Ret10 (temporal_spatial), Cut (xóa visual KV), Zero (giữ key, val=0).",
        fc="#e6eff8", ec="#1f4e78", lw=1.8, fs_t=7.5, fs_b=6.6, align="center",
    )

    _box(
        ax_l, 0.55, 6.45, 10.05, 1.30,
        "CONDITIONING & FUSION · Hợp đồng Dữ liệu Thống nhất (DATA_CONTRACT 8fad8800, 1D-RoPE, epoch 40)",
        "• decouple_msd_inputs: fc([e(x_{t+1}); h_last[t]]) -> chiếu 4,096 -> 2,048 (căn dịch EAGLE t+2) · bỏ feature visual khi Zero.\n"
        "• Curriculum 40 epochs (batch 16, 4xB200): Epoch 1–20 thuần text (p_vis=0) -> Epoch 21–40 tăng dần tỷ lệ visual (ShareGPT + LLaVA).",
        fc="#f1f5f9", ec="#475569", title_c="#0f172a", lw=1.4, fs_t=7.4, fs_b=6.55,
    )

    for (y0, sp, body, fc, ec, tc) in (
        (
            4.35,
            models[0]["spec"],
            "• 1 Decoder Layer (16Q / 2KV GQA, head_dim=128) · 85.47M non-emb / 396.63M total · Draft KV 25K Full: 24.27 MiB.\n"
            "• Nhẹ nhất & bền vững Full 25K nhất (25K/400 = 0.474×); Tree AR 5 bước (5×10, max=59) + Target Verify song song.",
            "#fef2f2", "#d62728", "#991b1b",
        ),
        (
            2.30,
            models[1]["spec"],
            "• 3 Decoder Layers (16Q / 2KV GQA, head_dim=128) · 239.62M non-emb / 550.79M total · Draft KV 25K Full: 72.80 MiB.\n"
            "• Cân bằng tham số trung gian (3× KV của d1); bứt phá khi Cut (25K Cut = 3.608, MVBench Cut = 5.144).",
            "#eff6ff", "#1f77b4", "#1e40af",
        ),
        (
            0.25,
            models[2]["spec"],
            "• 5 Decoder Layers (16Q / 2KV GQA, head_dim=128) · 393.78M non-emb / 704.94M total · Draft KV 25K Full: 121.33 MiB.\n"
            "• Năng lực dự báo cao nhất ở 400 Full (3.703) và Cut (25K Cut = 3.924), nhưng trả giá độ trễ & KV gấp 5× d1.",
            "#f0fdf4", "#2ca02c", "#166534",
        ),
    ):
        _box(
            ax_l, 0.55, y0, 10.05, 1.65,
            f"{sp['label']} ({sp['depth']}L · {sp['heads']} · rope={sp['rope_mode']})",
            body, fc=fc, ec=ec, title_c=tc, lw=1.6, fs_t=7.5, fs_b=6.5,
        )

    bus_x = 0.18
    ax_l.plot([bus_x, bus_x], [1.05, 8.15], color="#334e68", linewidth=1.6, zorder=1)
    for y_dst, c_dst in ((7.10, "#475569"), (5.15, "#d62728"), (3.10, "#1f77b4"), (1.05, "#2ca02c")):
        ax_l.annotate("", xy=(0.45, y_dst), xytext=(bus_x, y_dst), arrowprops=dict(arrowstyle="-|>", color=c_dst, lw=1.6, mutation_scale=12), zorder=2)

    # Right Panel: Parameter scaling + Draft KV Cache scaling across depths
    ax_r.set_title("F0b · Quy mô Tham số & Tăng trưởng Draft KV Cache theo Depth (1L → 3L → 5L)", fontsize=10.4, fontweight="bold", pad=8)
    x = np.arange(len(models))
    w = 0.34
    non_emb = [m["spec"]["params_non_emb_m"] for m in models]
    emb_part = [m["spec"]["params_total_m"] - m["spec"]["params_non_emb_m"] for m in models]
    kv_25 = [m["sweep"][(25000, "Full")]["kv_mib"] for m in models]

    b1 = ax_r.bar(x - w / 2, non_emb, width=w, color=[m["spec"]["color"] for m in models], alpha=0.90, label="Non-embedding Params (M)")
    b2 = ax_r.bar(x - w / 2, emb_part, bottom=non_emb, width=w, color="#cbd5e1", edgecolor="#64748b", hatch="//", label="Frozen embed_tokens (311.16M)")
    for i, (ne, tot) in enumerate(zip(non_emb, [m["spec"]["params_total_m"] for m in models])):
        ax_r.text(x[i] - w / 2, ne / 2, f"{ne:.1f}M", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        ax_r.text(x[i] - w / 2, tot + 12, f"{tot:.1f}M\ntotal", ha="center", va="bottom", color="#1e293b", fontsize=7.8)

    ax_kv = ax_r.twinx()
    b3 = ax_kv.bar(x + w / 2, kv_25, width=w, color="#f59e0b", edgecolor="#92400e", alpha=0.88, label="Draft KV @25K Full (MiB)")
    for i, kv in enumerate(kv_25):
        ax_kv.text(x[i] + w / 2, kv + 2.5, f"{kv:.2f}\nMiB", ha="center", va="bottom", color="#92400e", fontweight="bold", fontsize=8.2)

    ax_r.set_xticks(x)
    ax_r.set_xticklabels([f"{m['spec']['short']}\n({m['spec']['depth']}× layer)" for m in models], fontsize=9.2, fontweight="bold")
    ax_r.set_ylabel("Số lượng Tham số (Triệu params)", fontsize=9.2, color="#1e293b")
    ax_r.set_ylim(0, 840)
    ax_kv.set_ylabel("Peak Draft KV Cache @25K Full (MiB)", fontsize=9.2, color="#92400e")
    ax_kv.set_ylim(0, 148)
    ax_r.grid(axis="y", alpha=0.25)

    handles1, labels1 = ax_r.get_legend_handles_labels()
    handles2, labels2 = ax_kv.get_legend_handles_labels()
    ax_r.legend(handles1 + handles2, labels1 + labels2, loc="upper left", fontsize=8.2, frameon=True)

    fig.suptitle("Hồ sơ Kiến trúc, Huấn luyện & Quy mô Tài nguyên 3 Checkpoint MSD (1L vs 3L vs 5L)", fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F0_msd3_architecture_and_training")


def _plot_f1_cut_sweep(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        for cond, ls, lw, mfc in (
            ("Cut", "-", 2.3, sp["color"]),
            ("Full", "--", 1.9, "white"),
        ):
            means = [m["sweep"][(b, cond)]["tau_effective"] for b in BUDGETS]
            lo_e = [max(0.0, m["sweep"][(b, cond)]["tau_effective"] - m["sweep"][(b, cond)]["tau_effective_lo"]) for b in BUDGETS]
            hi_e = [max(0.0, m["sweep"][(b, cond)]["tau_effective_hi"] - m["sweep"][(b, cond)]["tau_effective"]) for b in BUDGETS]
            axes[0].errorbar(
                bx,
                means,
                yerr=[lo_e, hi_e],
                label=f"{sp['short']} · {cond}",
                color=sp["color"],
                linestyle=ls,
                marker=sp["marker"],
                markerfacecolor=mfc,
                markeredgewidth=1.7,
                linewidth=lw,
                markersize=6.6,
                capsize=3.2,
            )
    axes[0].set_xticks(bx)
    axes[0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0].set_xlabel("Visual token budget (VDC50 SDPA)")
    axes[0].set_ylabel("τ_effective (tokens/vòng, 95% CI)")
    axes[0].set_title("F1a · τ_effective của Cut (liền) vs Full (đứt) qua 4 ngữ cảnh")
    axes[0].set_ylim(0.9, 4.75)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.9, ncol=2, loc="lower left", frameon=True)

    arms = ["Full", "Ret75", "Ret50", "Ret25", "Ret10", "Cut", "Zero"]
    ax_x = np.arange(len(arms))
    for m in models:
        sp = m["spec"]
        vals = [m["sweep"][(25000, a)]["tau_effective"] for a in arms]
        axes[1].plot(
            ax_x, vals, label=sp["short"], color=sp["color"],
            linestyle=sp["ls"], marker=sp["marker"], linewidth=2.2, markersize=6.8,
        )
    axes[1].set_xticks(ax_x)
    axes[1].set_xticklabels(arms)
    axes[1].set_xlabel("Chế độ giữ visual tokens tại 25K (SDPA)")
    axes[1].set_ylabel("τ_effective (tokens/vòng)")
    axes[1].set_title("F1b · Đường cong Visual Retention 7 chế độ tại 25K")
    axes[1].set_ylim(0.9, 4.4)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.6, loc="upper left", frameon=True)

    fig.suptitle("Nhóm 1A · So sánh τ_effective (Full vs Cut) & Đường cong Retention 25K (MSD 1L vs 3L vs 5L)", fontsize=12.4, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F1_msd3_visual_cut_sweep")


def _plot_f2_long_context(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        vals = [m["sweep"][(b, "Full")]["tau_effective"] for b in BUDGETS]
        lo_e = [max(0.0, m["sweep"][(b, "Full")]["tau_effective"] - m["sweep"][(b, "Full")]["tau_effective_lo"]) for b in BUDGETS]
        hi_e = [max(0.0, m["sweep"][(b, "Full")]["tau_effective_hi"] - m["sweep"][(b, "Full")]["tau_effective"]) for b in BUDGETS]
        axes[0].errorbar(
            bx, vals, yerr=[lo_e, hi_e], label=sp["short"], color=sp["color"],
            linestyle=sp["ls"], marker=sp["marker"], linewidth=2.2, markersize=6.4, capsize=3.2,
        )
    axes[0].set_xticks(bx)
    axes[0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0].set_xlabel("Visual token budget (Full SDPA)")
    axes[0].set_ylabel("τ_effective (Full, 95% CI)")
    axes[0].set_title("F2a · Suy giảm Full-context (400 → 25K)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.4, loc="upper right", frameon=True)

    names = [m["spec"]["short"] for m in models]
    r13 = [m["sweep"][(13000, "Full")]["tau_effective"] / m["sweep"][(400, "Full")]["tau_effective"] for m in models]
    r25 = [m["sweep"][(25000, "Full")]["tau_effective"] / m["sweep"][(400, "Full")]["tau_effective"] for m in models]
    y = np.arange(len(models))
    h = 0.34
    b1 = axes[1].barh(y - h / 2, r13, height=h, label="13K / 400 (Full)", color="#4c78a8")
    b2 = axes[1].barh(y + h / 2, r25, height=h, label="25K / 400 (Full)", color="#e45756")
    axes[1].axvline(1.0, color="#444444", linestyle=":", linewidth=1.1)
    axes[1].set_yticks(y); axes[1].set_yticklabels(names, fontweight="bold")
    axes[1].invert_yaxis(); axes[1].set_xlim(0.0, 1.15)
    axes[1].set_xlabel("Tỷ lệ giữ τ_effective (1.0 = không sụp)")
    axes[1].set_title("F2b · Hệ số bền vững Full (13K & 25K / 400)")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(fontsize=8.2, loc="lower right", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[1].text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.3f}×", va="center", fontsize=8.0)

    arms = ["Full", "Ret75", "Ret50", "Ret25", "Ret10", "Cut", "Zero"]
    mat = np.array([[m["sweep"][(25000, a)]["tau_effective"] for a in arms] for m in models])
    im = axes[2].imshow(mat, cmap="YlGnBu", aspect="auto", vmin=1.15, vmax=4.05)
    axes[2].set_xticks(np.arange(len(arms))); axes[2].set_xticklabels(arms, rotation=22)
    axes[2].set_yticks(y); axes[2].set_yticklabels(names, fontsize=8.4)
    axes[2].set_title("F2c · Ma trận τ_effective tại 25K SDPA (3×7)")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            axes[2].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.3, color="white" if v >= 2.80 else "#111111", fontweight="bold")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, label="τ_effective")

    fig.suptitle("Nhóm 1A · Độ sụp đổ Context Dài ở chế độ Full & Ma trận Retention tại 25K", fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F2_msd3_long_context_collapse")


def _plot_f3_speedup(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.0))
    bx = np.arange(len(BUDGETS))

    for m in models:
        sp = m["spec"]
        axes[0, 0].plot(bx, [m["sweep"][(b, "Full")]["esr"] for b in BUDGETS], label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.2, markersize=6.4)
        axes[0, 1].plot(bx, [m["sweep"][(b, "Cut")]["esr"] for b in BUDGETS], label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.2, markersize=6.4)

    for ax, title in (
        (axes[0, 0], "F3a · Speedup SDPA ở Full (xem GPU từng điểm ở bảng)"),
        (axes[0, 1], "F3b · Speedup SDPA ở Cut (xem GPU từng điểm ở bảng)"),
    ):
        ax.axhline(1.0, color="#333333", linestyle=":", linewidth=1.1)
        ax.set_xticks(bx); ax.set_xticklabels(["400", "3K", "13K", "25K"])
        ax.set_xlabel("Visual token budget (SDPA)")
        ax.set_ylabel("ESR × (vs AR cùng phiên GPU)")
        ax.set_ylim(0.30, 1.72)
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0, 1].legend(fontsize=8.6, loc="upper right", frameon=True)

    y = np.arange(len(models))
    h = 0.25
    for col_idx, budget, title in (
        (0, 13000, "F3c · Speedup triển khai vdflash_fa tại 13K"),
        (1, 25000, "F3d · Speedup triển khai vdflash_fa tại 25K"),
    ):
        ax = axes[1, col_idx]
        labels = [f"{m['spec']['short']} ({_gpu_short(m['fa'][(budget, 'Full')]['gpu'])})" for m in models]
        for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#1f4e78"), ("Ret10", "#b45309"), ("Cut", "#b03a2e"))):
            vals = [m["fa"][(budget, arm)]["esr"] for m in models]
            bars = ax.barh(y + offset, vals, height=h, label=arm, color=col)
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f"{w:.3f}×", va="center", fontsize=7.8)
        ax.axvline(1.0, color="#333333", linestyle="--", linewidth=1.1)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontweight="bold")
        ax.invert_yaxis(); ax.set_xlim(0.42, 1.24)
        ax.set_xlabel("End-to-End Speedup Ratio (ESR × vs AR cùng phiên GPU)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
    axes[1, 0].legend(fontsize=8.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True)
    axes[1, 1].legend(fontsize=8.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True)

    fig.suptitle("Nhóm 1A & 1A-FA · Speedup Thực Đo (ESR ×) qua SDPA (400 → 25K) & vdflash_fa (13K, 25K)", fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    _save_fig(fig, fig_dir / "F3_msd3_speedup_all_budgets")


def _plot_f4_dsr_and_kv(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4))
    y = np.arange(len(models))
    h = 0.25

    ax0 = axes[0]
    labels = [f"{m['spec']['short']}\n({_gpu_short(m['fa'][(25000, 'Full')]['gpu'])})" for m in models]
    for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#1f4e78"), ("Ret10", "#b45309"), ("Cut", "#b03a2e"))):
        vals = [m["fa"][(25000, arm)]["dsr"] for m in models]
        bars = ax0.barh(y + offset, vals, height=h, label=arm, color=col)
        for bar in bars:
            w = bar.get_width()
            ax0.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.3f}×", va="center", fontsize=7.6)
    ax0.axvline(1.0, color="#333333", linestyle="--", linewidth=1.1)
    ax0.set_yticks(y); ax0.set_yticklabels(labels, fontweight="bold")
    ax0.invert_yaxis(); ax0.set_xlim(0.10, 1.56)
    ax0.set_xlabel("DSR × (tốc độ riêng pha decode)")
    ax0.set_title("F4a · Decode Speedup DSR × (25K vdflash_fa)")
    ax0.grid(axis="x", alpha=0.25)
    ax0.legend(fontsize=8.2, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.09), frameon=True)

    ax1 = axes[1]
    for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#2b5c8f"), ("Ret10", "#d97706"), ("Cut", "#dc2626"))):
        kvs = [max(0.05, m["fa"][(25000, arm)]["kv_mib"]) for m in models]
        bars = ax1.barh(y + offset, kvs, height=h, label=arm, color=col)
        for bar in bars:
            w = bar.get_width()
            ax1.text(w * 1.08, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=7.6)
    ax1.set_xscale("log")
    ax1.set_yticks(y); ax1.set_yticklabels([])
    ax1.invert_yaxis(); ax1.set_xlim(0.08, 360)
    ax1.set_xlabel("Peak Draft KV Cache 25K (MiB, trục log)")
    ax1.set_title("F4b · Áp lực bộ nhớ Draft KV Cache 25K")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(fontsize=8.2, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.09), frameon=True)

    ax2 = axes[2]
    b_h = 0.34
    max_lat = 0.0
    for offset, arm in ((-b_h / 2, "Full"), (b_h / 2, "Cut")):
        pref = np.array([m["fa"][(25000, arm)]["prefill_s"] or 0.0 for m in models])
        ver = np.array([m["fa"][(25000, arm)]["verify_s"] or 0.0 for m in models])
        dft = np.array([m["fa"][(25000, arm)]["draft_s"] or 0.0 for m in models])
        ax2.barh(y + offset, pref, height=b_h, color="#64748b", label="Prefill" if arm == "Full" else None)
        ax2.barh(y + offset, ver, left=pref, height=b_h, color="#3b82f6", label="Target Verify" if arm == "Full" else None)
        ax2.barh(y + offset, dft, left=pref + ver, height=b_h, color="#ef4444", label="Draft Forward" if arm == "Full" else None)
        for i in range(len(models)):
            end_x = pref[i] + ver[i] + dft[i]
            max_lat = max(max_lat, end_x)
            ax2.text(end_x + 0.35, y[i] + offset, f"{arm}: {end_x:.2f}s (D={dft[i]:.2f}s)", va="center", fontsize=7.2)
    ax2.set_yticks(y); ax2.set_yticklabels([])
    ax2.invert_yaxis(); ax2.set_xlim(0, max_lat * 1.38)
    ax2.set_xlabel("Thời gian/mẫu (s) ở 25K vdflash_fa (trên: Full, dưới: Cut)")
    ax2.set_title("F4c · Phân rã Latency 25K FA (Prefill / Verify / Draft)")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=7.8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.09), frameon=True)

    fig.suptitle("Nhóm 1A-FA · Decode Speedup (DSR ×), Draft KV Cache & Phân rã Latency 25K", fontsize=12.4, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F4_msd3_dsr_and_kv")


def _plot_f5_attention(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        vals = [100 * (m["attn"].get((b, "Full"), {}).get("visual_mass") or 0.0) for b in BUDGETS]
        axes[0, 0].plot(bx, vals, label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.2, markersize=6.4)
    axes[0, 0].set_xticks(bx); axes[0, 0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0, 0].set_xlabel("Visual token budget (Full)")
    axes[0, 0].set_ylabel("Visual Attention Mass (%)")
    axes[0, 0].set_title("F5a · Tỷ trọng Attention đổ vào Visual Tokens (Full, 400 → 25K)")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8.4, loc="upper left", frameon=True)

    # F5b: Full vs Zero at 25K
    y = np.arange(len(models))
    h = 0.34
    vm_full = [100 * (m["attn"].get((25000, "Full"), {}).get("visual_mass") or 0.0) for m in models]
    vm_zero = [100 * (m["attn"].get((25000, "Zero"), {}).get("visual_mass") or 0.0) for m in models]
    b1 = axes[0, 1].barh(y - h / 2, vm_full, height=h, label="25K Full (có visual)", color="#e45756")
    b2 = axes[0, 1].barh(y + h / 2, vm_zero, height=h, label="25K Zero (key giữ, val=0)", color="#f58518")
    axes[0, 1].set_yticks(y); axes[0, 1].set_yticklabels([m["spec"]["short"] for m in models], fontweight="bold")
    axes[0, 1].set_ylim(len(models) - 0.4, -0.95); axes[0, 1].set_xlim(0, 108)
    axes[0, 1].set_xlabel("Visual Attention Mass (%) tại 25K")
    axes[0, 1].set_title("F5b · Attention Sink vào vị trí Visual kể cả khi Zero=0")
    axes[0, 1].grid(axis="x", alpha=0.25)
    axes[0, 1].legend(fontsize=8.2, loc="upper center", ncol=2, frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[0, 1].text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.0)

    # F5c: Layer-by-layer visual mass at 25K Full (unique depth diagnostic!)
    ax_l = axes[1, 0]
    layer_vals_all: list[float] = []
    for m in models:
        sp = m["spec"]
        lrows = sorted(
            [r for r in m["attn_layers"] if r["budget"] == 25000 and r["condition"] == "Full" and r["visual_mass"] is not None],
            key=lambda r: r["layer_index"],
        )
        if lrows:
            ys_l = [100.0 * r["visual_mass"] for r in lrows]
            layer_vals_all.extend(ys_l)
            ax_l.plot(
                [r["layer_index"] for r in lrows],
                ys_l,
                label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.2, markersize=7.0,
            )
    ax_l.set_xticks([0, 1, 2, 3, 4])
    ax_l.set_xticklabels(["Layer 0", "Layer 1", "Layer 2", "Layer 3", "Layer 4"])
    ax_l.set_xlabel("Chỉ số tầng Draft Decoder (25K Full)")
    ax_l.set_ylabel("Visual Attention Mass theo Tầng (%)")
    ax_l.set_title("F5c · Phân bố Visual Attention theo từng Tầng Draft (25K Full)")
    if layer_vals_all:
        ax_l.set_ylim(max(0.0, min(layer_vals_all) - 8.0), min(100.0, max(layer_vals_all) + 5.0))
    ax_l.grid(alpha=0.25)
    ax_l.legend(fontsize=8.4, loc="lower right", frameon=True)

    # F5d: Stacked region shift Full -> Cut at 25K (paired rows per checkpoint)
    ax_s = axes[1, 1]
    ys = np.arange(len(models))
    bh = 0.34
    for offset, cond in ((-bh / 2, "Full"), (bh / 2, "Cut")):
        vis = np.array([100 * (m["attn"].get((25000, cond), {}).get("visual_mass") or 0.0) for m in models])
        q = np.array([100 * (m["attn"].get((25000, cond), {}).get("question_mass") or 0.0) for m in models])
        gen = np.array([100 * (m["attn"].get((25000, cond), {}).get("generated_target_mass") or 0.0) for m in models])
        cur = np.array([100 * (m["attn"].get((25000, cond), {}).get("current_draft_mass") or 0.0) for m in models])
        rest = np.clip(100.0 - vis - q - gen - cur, 0.0, 100.0)
        lbl = cond == "Full"
        ax_s.barh(ys + offset, vis, height=bh, label="Visual" if lbl else None, color="#e45756")
        ax_s.barh(ys + offset, q, left=vis, height=bh, label="Question" if lbl else None, color="#f58518")
        ax_s.barh(ys + offset, gen, left=vis + q, height=bh, label="Gen Target" if lbl else None, color="#54a24b")
        ax_s.barh(ys + offset, cur, left=vis + q + gen, height=bh, label="Curr Draft" if lbl else None, color="#4c78a8")
        ax_s.barh(ys + offset, rest, left=vis + q + gen + cur, height=bh, label="Sys/Other" if lbl else None, color="#bab0ac")
    ax_s.set_yticks(ys); ax_s.set_yticklabels([f"{m['spec']['short']}\n(Full / Cut)" for m in models], fontweight="bold")
    ax_s.invert_yaxis(); ax_s.set_xlim(0, 100)
    ax_s.set_xlabel("Phân bổ Attention Mass (%) tại 25K (trên: Full, dưới: Cut)")
    ax_s.set_title("F5d · Dịch chuyển vùng Attention khi Cut tại 25K")
    ax_s.grid(axis="x", alpha=0.25)
    ax_s.legend(fontsize=8.0, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True)

    fig.suptitle("Nhóm 1B · VisualCut & Cơ chế Attention Sink (400 → 25K, theo tầng Draft)", fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    _save_fig(fig, fig_dir / "F5_msd3_attention_sinks")


def _plot_f6_replay(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.8))
    bx = np.arange(len(BUDGETS))
    for m in models:
        sp = m["spec"]
        axes[0, 0].plot(bx, [m["replay"][b]["jsd"] for b in BUDGETS], label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.2, markersize=6.4)
        axes[0, 1].plot(bx, [100 * m["replay"][b]["top1_changed"] for b in BUDGETS], label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.2, markersize=6.4)
        axes[1, 0].plot(bx, [100 * m["replay"][b]["delta_hit"] for b in BUDGETS], label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.2, markersize=6.4)

    axes[0, 0].set_xticks(bx); axes[0, 0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0, 0].set_xlabel("Budget"); axes[0, 0].set_ylabel("JSD(Full || Cut) [bits]")
    axes[0, 0].set_title("F6a · Phân kỳ phân phối toàn vocab (JSD bits)")
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].set_xticks(bx); axes[0, 1].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[0, 1].set_xlabel("Budget"); axes[0, 1].set_ylabel("Top-1 Changed (%)")
    axes[0, 1].set_title("F6b · Tỷ lệ đổi Top-1 token khi Cut vs Full")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend(fontsize=8.4, loc="lower right", frameon=True)

    axes[1, 0].axhline(0.0, color="#444444", linestyle=":", linewidth=1.0)
    axes[1, 0].set_xticks(bx); axes[1, 0].set_xticklabels(["400", "3K", "13K", "25K"])
    axes[1, 0].set_xlabel("Budget"); axes[1, 0].set_ylabel("ΔHit@1 (Cut − Full) [điểm %]")
    axes[1, 0].set_title("F6c · Mức cải thiện Hit@1 khi Cut")
    axes[1, 0].grid(alpha=0.25)

    y = np.arange(len(models))
    h = 0.34
    full25 = [100 * m["replay"][25000]["hit_full"] for m in models]
    cut25 = [100 * m["replay"][25000]["hit_cut"] for m in models]
    b1 = axes[1, 1].barh(y - h / 2, full25, height=h, label="25K Full Hit@1", color="#5b9bd5")
    b2 = axes[1, 1].barh(y + h / 2, cut25, height=h, label="25K Cut Hit@1", color="#b03a2e")
    axes[1, 1].set_yticks(y); axes[1, 1].set_yticklabels([m["spec"]["short"] for m in models], fontweight="bold")
    axes[1, 1].set_ylim(len(models) - 0.4, -0.95); axes[1, 1].set_xlim(0, 66)
    axes[1, 1].set_xlabel("Target Hit@1 (%) tại Replay 25K")
    axes[1, 1].set_title("F6d · Hit@1 tuyệt đối Full vs Cut ở 25K")
    axes[1, 1].grid(axis="x", alpha=0.25)
    axes[1, 1].legend(fontsize=8.4, loc="upper center", ncol=2, frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[1, 1].text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.0)
    fig.suptitle("Nhóm 2 · Fixed-Trajectory Replay (Full vs Cut, 400 → 25K)", fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F6_msd3_replay_mechanics")


def _plot_f7_heldout(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.6))
    datasets = (("videochair", "VideoChair (N=100)"), ("vidhalluc", "VidHalluc (N=100)"), ("mvbench", "MVBench (N=500)"))
    y = np.arange(len(models))
    h = 0.25
    max_tau = max(m["heldout"][(ds, a)]["tau_effective"] for m in models for ds, _ in datasets for a in ("Full", "Ret10", "Cut"))
    max_esr = max(m["heldout"][(ds, a)]["esr"] for m in models for ds, _ in datasets for a in ("Full", "Ret10", "Cut"))

    for idx, (ds, title) in enumerate(datasets):
        labels = [f"{m['spec']['short']}\n({_gpu_short(m['heldout'][(ds, 'Full')]['gpu'])})" for m in models]
        ax_t = axes[0, idx]
        for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#1f4e78"), ("Ret10", "#d97706"), ("Cut", "#b03a2e"))):
            vals = [m["heldout"][(ds, arm)]["tau_effective"] for m in models]
            bars = ax_t.barh(y + offset, vals, height=h, label=arm, color=col)
            for bar in bars:
                w = bar.get_width()
                ax_t.text(w + 0.06, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=7.6)
        ax_t.set_yticks(y); ax_t.set_yticklabels([m["spec"]["short"] for m in models] if idx == 0 else [], fontweight="bold")
        ax_t.invert_yaxis(); ax_t.set_xlim(0, max_tau * 1.15)
        ax_t.set_xlabel("τ_effective (SDPA)")
        ax_t.set_title(f"{title} · τ_effective")
        ax_t.grid(axis="x", alpha=0.25)

        ax_s = axes[1, idx]
        for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#1f4e78"), ("Ret10", "#d97706"), ("Cut", "#b03a2e"))):
            vals = [m["heldout"][(ds, arm)]["esr"] for m in models]
            bars = ax_s.barh(y + offset, vals, height=h, label=arm, color=col)
            for bar in bars:
                w = bar.get_width()
                ax_s.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.2f}×", va="center", fontsize=7.6)
        ax_s.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0)
        ax_s.set_yticks(y); ax_s.set_yticklabels(labels if idx == 0 else [], fontweight="bold")
        ax_s.invert_yaxis(); ax_s.set_xlim(0.55, max_esr * 1.14)
        ax_s.set_xlabel("ESR × (vs AR cùng phiên GPU)")
        ax_s.set_title(f"{title} · Speedup ESR ×")
        ax_s.grid(axis="x", alpha=0.25)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, fontsize=9.2, frameon=True)
    fig.suptitle("Nhóm 3 · Held-out: τ_effective & Speedup End-to-End ESR × (SDPA)", fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save_fig(fig, fig_dir / "F7_msd3_heldout_tau_speed")


def _plot_f8_quality_parity(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4))
    y = np.arange(len(models))
    h = 0.25

    max_dsr = max(m["heldout"][(ds, "Cut")]["dsr"] or 0.0 for m in models for ds in ("videochair", "vidhalluc", "mvbench"))
    for offset, (ds, col, lbl) in zip((-h, 0.0, h), (("videochair", "#2b5c8f", "VideoChair Cut"), ("vidhalluc", "#059669", "VidHalluc Cut"), ("mvbench", "#9333ea", "MVBench Cut"))):
        vals = [m["heldout"][(ds, "Cut")]["dsr"] or 0.0 for m in models]
        bars = axes[0].barh(y + offset, vals, height=h, label=lbl, color=col)
        for bar in bars:
            w = bar.get_width()
            axes[0].text(w + 0.02, bar.get_y() + bar.get_height() / 2, f"{w:.2f}×", va="center", fontsize=7.6)
    axes[0].axvline(1.0, color="#333333", linestyle="--", linewidth=1.0)
    axes[0].set_yticks(y); axes[0].set_yticklabels([f"{m['spec']['short']}\n({_gpu_short(m['heldout'][('videochair', 'Cut')]['gpu'])})" for m in models], fontweight="bold")
    axes[0].invert_yaxis(); axes[0].set_xlim(0.4, max_dsr * 1.18)
    axes[0].set_xlabel("DSR × (tốc độ pha decode, arm Cut)")
    axes[0].set_title("F8a · Decode Speedup Held-out (Cut)")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True)

    for offset, (ds, col, lbl) in zip((-h, 0.0, h), (("videochair", "#dc2626", "VideoChair (128 tok)"), ("vidhalluc", "#d97706", "VidHalluc (yes/no)"), ("mvbench", "#1f77b4", "MVBench (MCQ)"))):
        vals = [100 * (m["heldout"][(ds, "Cut")]["parity"] or 0.0) for m in models]
        bars = axes[1].barh(y + offset, vals, height=h, label=lbl, color=col)
        for bar in bars:
            w = bar.get_width()
            axes[1].text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.0f}%", va="center", fontsize=7.6)
    axes[1].set_yticks(y); axes[1].set_yticklabels([])
    axes[1].invert_yaxis(); axes[1].set_xlim(0, 114)
    axes[1].set_xlabel("Greedy Token Parity với AR (%) · arm Cut")
    axes[1].set_title("F8b · Bảo toàn chuỗi Output Parity (%)")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True)

    for offset, (arm, col) in zip((-h, 0.0, h), (("Full", "#1f4e78"), ("Ret10", "#d97706"), ("Cut", "#b03a2e"))):
        vals = [100.0 * (m["quality"].get(("videochair", arm), {}).get("delta") or 0.0) for m in models]
        bars = axes[2].barh(y + offset, vals, height=h, label=arm, color=col)
        for bar in bars:
            w = bar.get_width()
            xp = w + 0.02 if w >= 0 else w - 0.16
            axes[2].text(xp, bar.get_y() + bar.get_height() / 2, f"{w:+.2f}", va="center", fontsize=7.6)
    axes[2].axvline(0.0, color="#333333", linestyle="-", linewidth=1.0)
    axes[2].set_yticks(y); axes[2].set_yticklabels([])
    axes[2].invert_yaxis(); axes[2].set_xlim(-0.70, 0.50)
    axes[2].set_xlabel("Δ gt_object_recall (Spec − AR) [điểm %]")
    axes[2].set_title("F8c · Sai khác Recall trên VideoChair (ΔAcc=0 ở VH/MVB)")
    axes[2].grid(axis="x", alpha=0.25)
    axes[2].legend(fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True)

    fig.suptitle("Nhóm 3 (tiếp) · Decode Speedup, Output Parity & Sai khác Chất lượng Held-out", fontsize=12.4, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    _save_fig(fig, fig_dir / "F8_msd3_heldout_quality_parity")


def _plot_f9_s1_slots(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4))
    y = np.arange(len(models))
    h = 0.34

    h_full = [100 * (m["replay_slots_25k"]["Full"][0]["hazard"] or 0.0) for m in models]
    h_cut = [100 * (m["replay_slots_25k"]["Cut"][0]["hazard"] or 0.0) for m in models]
    b1 = axes[0].barh(y - h / 2, h_full, height=h, label="25K Full", color="#e45756")
    b2 = axes[0].barh(y + h / 2, h_cut, height=h, label="25K Cut", color="#2b5c8f")
    axes[0].set_yticks(y); axes[0].set_yticklabels([m["spec"]["short"] for m in models], fontweight="bold")
    axes[0].invert_yaxis(); axes[0].set_xlim(0, 108)
    axes[0].set_xlabel("Slot-1 First-Rejection Hazard (%) · Replay 25K")
    axes[0].set_title("S1a · Tỷ lệ trượt ngay Slot 1 (Replay 25K)")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].legend(fontsize=8.4, loc="lower right", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[0].text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.0)

    for m in models:
        sp = m["spec"]
        pts_f = [r for r in m["replay_slots_25k"]["Full"] if r["slot"] <= 5 and r["survival"] is not None]
        axes[1].plot([r["slot"] for r in pts_f], [100 * r["survival"] for r in pts_f], label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.1, markersize=6.2)
    axes[1].set_xticks(range(1, 6))
    axes[1].set_xlabel("Vị trí Slot (Replay 25K · Full)")
    axes[1].set_ylabel("Prefix Survival (%)")
    axes[1].set_ylim(-2, 72)
    axes[1].set_title("S1b · Tỷ lệ sống sót prefix ở 25K Full (Replay)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.4, loc="upper right", frameon=True)

    for m in models:
        sp = m["spec"]
        pts_c = [r for r in m["replay_slots_25k"]["Cut"] if r["slot"] <= 5 and r["survival"] is not None]
        axes[2].plot([r["slot"] for r in pts_c], [100 * r["survival"] for r in pts_c], label=sp["short"], color=sp["color"], linestyle=sp["ls"], marker=sp["marker"], linewidth=2.1, markersize=6.2)
    axes[2].set_xticks(range(1, 6))
    axes[2].set_xlabel("Vị trí Slot (Replay 25K · Cut)")
    axes[2].set_ylabel("Prefix Survival (%)")
    axes[2].set_ylim(-2, 72)
    axes[2].set_title("S1c · Tỷ lệ sống sót prefix khi Cut ở 25K (Replay)")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8.4, loc="upper right", frameon=True)

    fig.suptitle("Insight S1 · Rủi ro trượt tại Slot 1 & Đường cong Sống sót Prefix (Replay 25K: Full vs Cut)", fontsize=12.4, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F9_msd3_s1_slot_survival")


def _plot_f10_s2_s3_dynamics(models: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4))
    tx = np.array([1, 2, 3])
    for m in models:
        sp = m["spec"]
        fvals = [m["thirds_25k"].get(("Full", t), {}).get("tau_effective") for t in (1, 2, 3)]
        cvals = [m["thirds_25k"].get(("Cut", t), {}).get("tau_effective") for t in (1, 2, 3)]
        axes[0].plot(tx - 0.04, fvals, color=sp["color"], linestyle=":", marker=sp["marker"], linewidth=1.9, markersize=6.0, label=f"{sp['short']} Full")
        axes[0].plot(tx + 0.04, cvals, color=sp["color"], linestyle="-", marker=sp["marker"], linewidth=2.2, markersize=6.2, label=f"{sp['short']} Cut")
    axes[0].set_xticks(tx); axes[0].set_xticklabels(["Đầu (1/3)", "Giữa (2/3)", "Cuối (3/3)"])
    axes[0].set_ylabel("τ_effective tại 25K SDPA")
    axes[0].set_ylim(0.9, 4.4)
    axes[0].set_title("S2a · τ_effective theo tiến trình câu (chấm: Full, liền: Cut)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.6, ncol=2, loc="center left", bbox_to_anchor=(0.02, 0.56), frameon=True)

    y = np.arange(len(models))
    h = 0.34
    ef_vals = [100 * float(np.mean([m["thirds_25k"][("Full", t)]["empty_frac"] for t in (1, 2, 3)])) for m in models]
    ec_vals = [100 * float(np.mean([m["thirds_25k"][("Cut", t)]["empty_frac"] for t in (1, 2, 3)])) for m in models]
    b1 = axes[1].barh(y - h / 2, ef_vals, height=h, label="25K Full", color="#e45756")
    b2 = axes[1].barh(y + h / 2, ec_vals, height=h, label="25K Cut", color="#2b5c8f")
    axes[1].set_yticks(y); axes[1].set_yticklabels([m["spec"]["short"] for m in models], fontweight="bold")
    axes[1].invert_yaxis(); axes[1].set_xlim(0, 96)
    axes[1].set_xlabel("Tỷ lệ vòng chấp nhận 0 token draft (%)")
    axes[1].set_title("S2b · Vòng 0-accept trung bình 3 đoạn (Free Decode 25K)")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(fontsize=8.2, loc="lower right", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[1].text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.0)

    dzf = [m["sweep"][(25000, "Zero")]["tau_effective"] - m["sweep"][(25000, "Full")]["tau_effective"] for m in models]
    dcz = [m["sweep"][(25000, "Cut")]["tau_effective"] - m["sweep"][(25000, "Zero")]["tau_effective"] for m in models]
    b_zf = axes[2].barh(y - h / 2, dzf, height=h, label="Δ(Zero − Full): triệt feature", color="#f58518")
    b_cz = axes[2].barh(y + h / 2, dcz, height=h, label="Δ(Cut − Zero): xóa vị trí RoPE", color="#54a24b")
    axes[2].axvline(0.0, color="#333333", linestyle="-", linewidth=1.0)
    axes[2].set_yticks(y); axes[2].set_yticklabels([m["spec"]["short"] for m in models], fontweight="bold")
    axes[2].set_ylim(len(models) - 0.4, -0.95)
    min_x = min(dzf + dcz + [-0.1])
    max_x = max(dzf + dcz + [1.0])
    axes[2].set_xlim(min_x - 0.35, max_x * 1.20)
    axes[2].set_xlabel("Độ thay đổi τ_effective tại 25K SDPA")
    axes[2].set_title("S3 · Bóc tách Feature vs Vị trí (Zero−Full & Cut−Zero)")
    axes[2].grid(axis="x", alpha=0.25)
    axes[2].legend(fontsize=7.6, loc="upper center", ncol=2, frameon=True)
    for bars in (b_zf, b_cz):
        for bar in bars:
            w = bar.get_width()
            xp = w + 0.04 if w >= 0 else w - 0.24
            axes[2].text(xp, bar.get_y() + bar.get_height() / 2, f"{w:+.2f}", va="center", fontsize=8.0)

    fig.suptitle("Insight S2 & S3 · Tiến trình đầu ra 3 phần & Bóc tách Feature vs Vị trí Visual (25K)", fontsize=12.4, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, fig_dir / "F10_msd3_s2_s3_dynamics")


def _plot_f11_retention_4contexts(models: list[dict[str, Any]], fig_dir: Path) -> None:
    """Rung 0 + Rung 1: Plot the 12-mode dense Visual Retention curves across all 4 budgets (400..25K)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2), sharey=True)
    arms = DENSE_RETENTION_ARMS
    short_labels = ["Full", "75%", "50%", "25%", "20%", "15%", "10%", "5%", "2%", "1%", "Cut", "Zero"]
    ax_x = np.arange(len(arms))
    panel_specs = (
        (axes[0, 0], 400, "A. Budget = 400 (~399 visual tokens)"),
        (axes[0, 1], 3000, "B. Budget = 3,000 (~3,082 visual tokens)"),
        (axes[1, 0], 13000, "C. Budget = 13,000 (~13,362 visual tokens)"),
        (axes[1, 1], 25000, "D. Budget = 25,000 (~24,679 visual tokens)"),
    )
    for ax, b, title in panel_specs:
        ax.axvspan(3.6, 9.4, color="#fef3c7", alpha=0.55, zorder=0, label="Rung 1 fine grid (20%→1%)" if b == 400 else None)
        for m in models:
            sp = m["spec"]
            dense = m["sweep_dense"]
            vals = [dense[(b, a)]["tau_effective"] for a in arms]
            lo_e = [max(0.0, dense[(b, a)]["tau_effective"] - dense[(b, a)]["tau_effective_lo"]) for a in arms]
            hi_e = [max(0.0, dense[(b, a)]["tau_effective_hi"] - dense[(b, a)]["tau_effective"]) for a in arms]
            ax.errorbar(
                ax_x,
                vals,
                yerr=[lo_e, hi_e],
                label=sp["short"],
                color=sp["color"],
                linestyle=sp["ls"],
                marker=sp["marker"],
                linewidth=2.0,
                markersize=5.6,
                capsize=2.6,
            )
        ax.set_xticks(ax_x)
        ax.set_xticklabels(short_labels, fontsize=8.4)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0.95, 4.75)
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Chế độ giữ visual tokens (Rung 0 + Rung 1, temporal_spatial, SDPA)")
    axes[1, 1].set_xlabel("Chế độ giữ visual tokens (Rung 0 + Rung 1, temporal_spatial, SDPA)")
    axes[0, 0].set_ylabel("τ_effective (tokens/vòng, 95% CI)")
    axes[1, 0].set_ylabel("τ_effective (tokens/vòng, 95% CI)")

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4, fontsize=9.2, frameon=True)
    fig.suptitle("Rung 0 + Rung 1 · Đường cong Visual Retention 12 chế độ qua cả 4 Context Length (400 → 25K, SDPA)", fontsize=12.4, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save_fig(fig, fig_dir / "F11_msd3_retention_4contexts")


def _plot_f12_retention_vs_nvis(models: list[dict[str, Any]], fig_dir: Path) -> None:
    """Plot tau_effective against absolute retained visual tokens (log scale) across 4 budgets per depth."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8), sharey=True)
    budget_styles = (
        (400, "#0284c7", "o", "400 (~399 vis)"),
        (3000, "#16a34a", "s", "3K (~3,082 vis)"),
        (13000, "#d97706", "^", "13K (~13,362 vis)"),
        (25000, "#dc2626", "D", "25K (~24,679 vis)"),
    )
    ret_arms = ("Ret01", "Ret02", "Ret05", "Ret10", "Ret15", "Ret20", "Ret25", "Ret50", "Ret75", "Full")
    for ax, m in zip(axes, models):
        dense = m["sweep_dense"]
        for b, col, mk, lbl in budget_styles:
            xs = [max(1.0, dense[(b, a)].get("kept_visual_tokens") or 1.0) for a in ret_arms]
            ys = [dense[(b, a)]["tau_effective"] for a in ret_arms]
            ax.plot(xs, ys, color=col, marker=mk, linewidth=2.0, markersize=5.2, label=lbl)
            cut_tau = dense[(b, "Cut")]["tau_effective"]
            ax.hlines(cut_tau, 2.2, 4.0, colors=col, linestyles=":", linewidth=1.8)
        ax.axvspan(150, 600, color="#e0f2fe", alpha=0.55, zorder=0, label="Vùng chuyển pha (~150–600 tokens)" if m["spec"]["depth"] == 1 else None)
        ax.set_xscale("log")
        ax.set_xlim(2.0, 32000)
        ax.set_ylim(0.95, 4.75)
        ax.set_title(f"{m['spec']['short']}", fontweight="bold")
        ax.set_xlabel("Số visual tokens giữ lại N_vis (log scale; vạch chấm trái = Cut)")
        ax.grid(alpha=0.25, which="both")
    axes[0].set_ylabel("τ_effective (tokens/vòng)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=5, fontsize=8.8, frameon=True)
    fig.suptitle("Rung 1 · Quy luật sụp đổ theo Số Visual Tokens tuyệt đối N_vis (Rung 0 + Rung 1, SDPA)", fontsize=12.4, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    _save_fig(fig, fig_dir / "F12_msd3_retention_vs_nvis")


def _write_tables_and_report(
    models: list[dict[str, Any]],
    paired_d5_d3: list[dict[str, Any]],
    tables_dir: Path,
) -> None:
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
    dense_rows: list[dict[str, Any]] = []

    for m in models:
        sp = m["spec"]
        d13 = m["sweep"][(13000, "Full")]["tau_effective"] / m["sweep"][(400, "Full")]["tau_effective"]
        d25 = m["sweep"][(25000, "Full")]["tau_effective"] / m["sweep"][(400, "Full")]["tau_effective"]
        best_b, best_a = max(m["fa"].keys(), key=lambda k: m["fa"][k]["esr"] or 0.0)
        best_fa = m["fa"][(best_b, best_a)]
        parities = [m["heldout"][k]["parity"] for k in m["heldout"]]
        q_scored = sum(1 for v in m["quality"].values() if v.get("spec") is not None)
        score_rows.append({
            "checkpoint": sp["label"],
            "depth": sp["depth"],
            "status": sp["status"],
            "delta_tau_cut_full_400": m["cut_minus_full"][400]["mean"],
            "delta_tau_cut_full_3k": m["cut_minus_full"][3000]["mean"],
            "delta_tau_cut_full_13k": m["cut_minus_full"][13000]["mean"],
            "delta_tau_cut_full_25k": m["cut_minus_full"][25000]["mean"],
            "replay_25k_jsd_bit": m["replay"][25000]["jsd"],
            "replay_25k_top1_changed": m["replay"][25000]["top1_changed"],
            "replay_25k_delta_hit1_pp": 100 * m["replay"][25000]["delta_hit"],
            "full_13k_vs_400": d13,
            "full_25k_vs_400": d25,
            "best_fa_esr": best_fa["esr"],
            "best_fa_dsr": best_fa["dsr"],
            "best_fa_gpu": best_fa["gpu"],
            "best_fa_cell": f"{best_b // 1000}K {best_a}",
            "heldout_quality_cells": f"{q_scored}/9",
            "heldout_parity_min": min(parities),
            "heldout_parity_max": max(parities),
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
            replay_rows.append({"checkpoint": sp["label"], "depth": sp["depth"], "budget": b, **m["replay"][b]})
            for cond in ("Full", "Ret75", "Ret50", "Ret25", "Cut", "Zero"):
                ar = m["attn"].get((b, cond))
                if ar:
                    attn_rows.append({"checkpoint": sp["label"], "depth": sp["depth"], "budget": b, "condition": cond, **ar})
            ft = m["sweep"][(b, "Full")]["tau_effective"]
            zt = m["sweep"][(b, "Zero")]["tau_effective"]
            ct = m["sweep"][(b, "Cut")]["tau_effective"]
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
        for b in BUDGETS:
            for arm in DENSE_RETENTION_ARMS:
                row = m["sweep_dense"].get((b, arm))
                if row:
                    dense_rows.append({
                        "checkpoint": sp["label"],
                        "depth": sp["depth"],
                        "budget": b,
                        "arm": arm,
                        "source_rung": "Rung 1" if arm in RUNG1_ARMS else "Rung 0",
                        "visual_tokens_retained_mean": row.get("kept_visual_tokens"),
                        "tau_proposal": row["tau_proposal"],
                        "tau_effective": row["tau_effective"],
                        "tau_effective_lo": row["tau_effective_lo"],
                        "tau_effective_hi": row["tau_effective_hi"],
                        "esr": row["esr"],
                        "dsr": row["dsr"],
                        "parity": row["parity"],
                        "kv_mib": row["kv_mib"],
                        "gpu": row["gpu"],
                    })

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
            "local_ckpt": m["spec"]["local_ckpt"],
            "source_hf": m["spec"]["source_hf"],
            "report_md": m["spec"]["report"],
        }
        for m in models
    ]

    write_csv(tables_dir / "msd_profiles.csv", profile_rows)
    write_csv(tables_dir / "msd_scorecard.csv", score_rows)
    write_csv(tables_dir / "msd_sweep_sdpa.csv", sweep_rows)
    write_csv(tables_dir / "msd_deployment_fa.csv", fa_rows)
    write_csv(tables_dir / "msd_paired_d5_d3.csv", paired_d5_d3)
    write_csv(tables_dir / "msd_attention_summary.csv", attn_rows)
    write_csv(tables_dir / "msd_attention_layers.csv", attn_layer_rows)
    write_csv(tables_dir / "msd_replay_summary.csv", replay_rows)
    write_csv(tables_dir / "msd_heldout_summary.csv", held_rows)
    write_csv(tables_dir / "msd_s1_slots_25k.csv", s1_rows)
    write_csv(tables_dir / "msd_s2_thirds_25k.csv", s2_rows)
    write_csv(tables_dir / "msd_s3_zero_cut_25k.csv", s3_rows)
    write_csv(tables_dir / "msd_retention_dense_rung1.csv", dense_rows)

    d1, d3, d5 = models
    lines: list[str] = [
        "# Tổng hợp Chẩn đoán Toàn diện 3 Checkpoint MSD (Depth 1 · Depth 3 · Depth 5 — Qwen2.5-VL-3B)",
        "",
        "Tài liệu nghiên cứu tổng hợp toàn bộ **hồ sơ kiến trúc & huấn luyện (§2)**, **Scorecard C1–C5 (§3)**, **5 nhóm thực nghiệm chẩn đoán chuẩn (`1A`, `1A-FA`, `1B`, `2`, `3`)**, **3 chiều insight bổ sung (`S1`, `S2`, `S3`)**, **đối chứng ghép cặp `D5 − D3` trên Shared-AR (§9)** và **đối soát lịch sử với các bản checkpoint/eval cũ (§10)** trên cùng Target **`Qwen/Qwen2.5-VL-3B-Instruct` (`bf16`)**:",
        "- **`MSD-Qwen2.5VL-3B-d1` (`1L`, 2026-12-08):** `COMPLETE (0 ô thiếu)`, `5,400` ca/cặp (`results/checkpoint_diagnostics_20261208/shared`).",
        "- **`MSD-Qwen2.5VL-3B-d3` (`3L`, 2026-12-17):** `COMPLETE (0 ô thiếu)`, `5,400` ca/cặp, chạy Shared-AR cùng `d5` (`results/checkpoint_diagnostics_msd_d3_d5_20261217/shared`).",
        "- **`MSD-Qwen2.5VL-3B-d5` (`5L`, 2026-12-17):** `COMPLETE (0 ô thiếu)`, `5,400` ca/cặp, chạy Shared-AR cùng `d3` (`results/checkpoint_diagnostics_msd_d3_d5_20261217/shared`).",
        "- **Tổng quy mô dữ liệu:** **`16,200`** ca/cặp trên `VDC-50` (`400 → 25K`), `1A-FA`, `1B` (đến từng tầng `0..4`), `2` (`Replay`), và `3` (`VideoChair 100`, `VidHalluc 100`, `MVBench 500`).",
        "",
        "> **Quy ước phần cứng & công bằng:** `msd_d3` và `msd_d5` chạy **Shared-AR** trên cùng GPU tại mỗi phép đo (`RTX 3090` cho `400 SDPA`, `25K SDPA/FA` và cả 3 `Held-out`; `RTX A4000` cho `3K SDPA` và `13K SDPA/FA`), nên mọi so sánh `D5 − D3` (cả `τ` lẫn `ESR/DSR`) đều ghép cặp hoàn toàn. `msd_d1` trước đó chạy `400/3K SDPA` trên `RTX A4000` và `13K/25K/Held-out` trên `NVIDIA L4`. Khi đối chiếu tốc độ (`ESR/DSR`) giữa `d1` và `d3/d5`, luôn đọc kèm cột GPU; các metric `τ_proposal`, `τ_effective`, `Parity`, `Draft KV`, `Group 1B`, `Group 2`, `S1–S3` và `Group 3 Quality` là **bất biến phần cứng**.",
        "",
        "## Mục lục (Điều hướng nhanh)",
        "",
        '<div class="toc-wrap">',
        "",
        "| Phần | Mục | Nội dung chính | Hình / Bảng trọng tâm |",
        "|---|---|---|---|",
        "| **Phần I · Nền tảng & Hồ sơ** | [1. Thiết lập Thực nghiệm & Độ phủ](#1-thiết-lập-thực-nghiệm--độ-phủ-dữ-liệu-complete-33) | Hợp đồng dữ liệu `VDC-50`, 3 bộ Held-out, ma trận `19,200` ca | Bảng 1 |",
        "| | [2. Hồ sơ Kiến trúc, Huấn luyện & Quy mô Tài nguyên](#2-hồ-sơ-kiến-trúc-huấn-luyện--quy-mô-tài-nguyên-1l-vs-3l-vs-5l) | `MSDDraftModel` (`16Q/2KV`), `fc([e; h])`, `1D-RoPE`, KV scaling | **`F0`** · Bảng 2 |",
        "| | [3. Scorecard Tổng hợp C1–C5 (3 Checkpoints)](#3-scorecard-tổng-hợp-c1c5-3-checkpoints) | Bảng chấm điểm 5 chiều trên cùng `epoch=40` | Bảng 3 |",
        "| **Phần II · 5 Nhóm Chẩn đoán** | [4. Nhóm 1A · Visual Retention (SDPA, 400 → 25K)](#4-nhóm-1a--visual-retention-sdpa-400--25k--độ-sụp-đổ-context-dài) | Đường cong 12 chế độ (Rung 0 + Rung 1) & chuyển pha theo `N_vis` | `F1`, `F2`, `F11`, `F12` · Bảng 4.1, 4.2 |",
        "| | [5. Nhóm 1A-FA · Triển khai Thực tế (vdflash_fa vs sdpa)](#5-nhóm-1a-fa--triển-khai-thực-tế-vdflash_fa-vs-sdpa-13k--25k-latency--draft-kv) | `ESR ×`, `DSR ×`, phân rã `Prefill + Verify + Draft` & KV | `F3`, `F4` · Bảng 5.1, 5.2 |",
        "| | [6. Nhóm 1B · VisualCut & Cơ chế Attention theo Tầng](#6-nhóm-1b--visualcut--cơ-chế-attention-sink-theo-tầng-400--25k) | `Full vs Zero vs Cut`, `Visual Mass` từng tầng `L0..L4` | `F5` · Bảng 6 |",
        "| | [7. Nhóm 2 · Fixed-Trajectory Replay (Full vs Cut)](#7-nhóm-2--fixed-trajectory-replay-full-vs-cut-400--25k) | `JSD (bit)`, `Top-1 đổi %`, `Hit@1` trên quỹ đạo AR cố định | `F6` · Bảng 7 |",
        "| | [8. Nhóm 3 · Khái quát hóa Held-out](#8-nhóm-3--khái-quát-hóa-held-out-videochair-vidhalluc-mvbench) | `VideoChair (100)`, `VidHalluc (100)`, `MVBench (500)`, Parity & Quality | `F7`, `F8` · Bảng 8 |",
        "| **Phần III · Cơ chế & Tổng kết** | [9. Insight S1 · S2 · S3 & Đối chứng Ghép cặp D5 − D3](#9-insight-s1--s2--s3--đối-chứng-ghép-cặp-d5--d3-trên-shared-ar) | Slot hazard/survival, tiến trình 3 đoạn, `Zero−Full`/`Cut−Zero` & `D5−D3` | `F9`, `F10` · Bảng 9.1, 9.2 |",
        "| | [10. Đối soát Lịch sử & Kết luận Quy luật theo Depth](#10-đối-soát-lịch-sử-quy-luật-theo-depth--khuyến-nghị) | Đối chiếu `6_10_26` & `2026-12-16` và khuyến nghị chọn depth | Bảng 10 |",
        "| | [11. Phụ lục Bảng CSV, Hình Vẽ & Nguồn Tái Lập](#11-phụ-lục-bảng-csv-hình-vẽ--nguồn-tái-lập) | Trọn bộ `13` CSV, `13` bộ hình 300 dpi & báo cáo đơn lẻ | Links tái lập |",
        "",
        "</div>",
        "",
        '<div style="page-break-after: always;"></div>',
        "",
        "## 1. Thiết lập Thực nghiệm & Độ phủ Dữ liệu (`COMPLETE 3/3`)",
        "",
        "Mọi phép đo tuân thủ [Template chẩn đoán](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md) trên `VDC-50` (`50` video × `4` budget `400 / 3,000 / 13,000 / 25,000`, `12` frames @ `200,704` px, `decord`, `max_new_tokens=128`, bootstrap cụm `2,000` lần seed `20261204`) và 3 bộ Held-out (`VideoChair N=100`, `VidHalluc N=100`, `MVBench N=500`, `max_new_tokens=64` cho MVBench).",
        "",
        "| Nhóm thực nghiệm | Cấu hình đo | Số ca / checkpoint | Tổng 3 checkpoints | Trạng thái |",
        "|---|---|---:|---:|---|",
        "| `1A` · Visual retention (`SDPA`) | `4` budgets × `7` arms (`Full, Ret75..10, Cut, Zero`) × `50` video | `1,400` | `4,200` | COMPLETE (`0` thiếu) |",
        "| `1A-FA` · Triển khai (`vdflash_fa`) | `2` budgets (`13K, 25K`) × `3` arms (`Full, Ret10, Cut`) × `50` video | `300` | `900` | COMPLETE (`0` thiếu) |",
        "| `1B` · Attention (`Mechanisms`) | `4` budgets × `6` điều kiện (`full, ret75..25, cut, zero`) × `50` video | `1,200` | `3,600` | COMPLETE (`0` thiếu) |",
        "| `2` · Fixed-trajectory replay | `4` budgets × `50` cặp `Full/Cut` (`cap=128` tokens) | `200` | `600` | COMPLETE (`0` thiếu) |",
        "| `3` · Held-out benchmarks | `3` arms (`Full, Ret10, Cut`) × (`100 + 100 + 500`) mẫu | `2,100` | `6,300` | COMPLETE (`0` thiếu) |",
        "| `1A-Rung1` · Fine retention (`SDPA`) | `4` budgets × `5` arms (`Ret20, Ret15, Ret05, Ret02, Ret01`) × `50` video | `1,000` | `3,000` | COMPLETE (`0` thiếu) |",
        "| **Tổng cộng** | *(Tính thêm `200` AR + kiểm định preflight)* | **`6,400`** | **`19,200`** | **COMPLETE (`3/3`)** |",
        "",
        "## 2. Hồ sơ Kiến trúc, Huấn luyện & Quy mô Tài nguyên (`1L` vs `3L` vs `5L`)",
        "",
        "Cả 3 checkpoint chia sẻ cùng **Target Model** `Qwen/Qwen2.5-VL-3B-Instruct` (`36` tầng, `d=2048`), cùng `DATA_CONTRACT` (`contract_sha256 = 8fad88004af036437e82aa12c4dfec1ad2bf593b6a468b82e75b7a944b645b73`), cùng `rope_mode = 1d`, cùng `epoch = 40` (curriculum `20` ep text + `20` ep visual), cùng đầu chiếu `fc([e_{t+1}; h_last[t]])` và cùng cấu trúc cây suy luận AR **`depth=5, top_k=10, max=59`** — nên mọi khác biệt hành vi phản ánh thuần túy **tác động của chiều sâu drafter (`1L` vs `3L` vs `5L`)**.",
        "",
        "![F0 · Hồ sơ Kiến trúc, Huấn luyện & Quy mô Tài nguyên 3 Checkpoint MSD](figures/F0_msd3_architecture_and_training.png)",
        "",
        "| Checkpoint | Layers · Heads | Non-Emb / Total Params | `embed_tokens` diff vs `d1` | Peak Draft KV `25K` (`Full → Ret10 → Cut`) | Báo cáo đơn lẻ | Nguồn trọng số |",
        "|---|---:|---:|---:|---|---|---|",
    ]

    for m in models:
        sp = m["spec"]
        kv_f = m["fa"][(25000, "Full")]["kv_mib"]
        kv_r = m["fa"][(25000, "Ret10")]["kv_mib"]
        kv_c = m["fa"][(25000, "Cut")]["kv_mib"]
        diff_s = "0.0 (mốc gốc)" if sp["key"] == "msd_d1" else "0.0 (khớp bit-for-bit)"
        lines.append(
            f"| [{sp['label']}]({sp['report']}) | `{sp['depth']}L · {sp['heads']}` | `{sp['params_non_emb']} / {sp['params_total']}` | `{diff_s}` | `{kv_f:.2f} → {kv_r:.2f} → {kv_c:.2f} MiB` | [bao_cao.md]({sp['report']}) | `{sp['local_ckpt']}` |"
        )

    lines.extend([
        "",
        "## 3. Scorecard Tổng hợp C1–C5 (3 Checkpoints)",
        "",
        "| Checkpoint | Trạng thái | C1 · Δτ_eff (`Cut − Full`) ở `400 / 25K` | C2 · Replay 25K (`JSD / Top-1 đổi / ΔHit@1`) | C3 · Bền vững Full (`13K/400 · 25K/400`) | C4 · ESR FA đỉnh (GPU) | C5 · Held-out (`ô điểm · Parity`) |",
        "|---|---|---|---|---|---|---|",
    ])

    for m, sc in zip(models, score_rows):
        sp = m["spec"]
        c1_400 = _fmt(m["cut_minus_full"][400]["mean"], m["cut_minus_full"][400]["lo"], m["cut_minus_full"][400]["hi"], signed=True)
        c1_25k = _fmt(m["cut_minus_full"][25000]["mean"], m["cut_minus_full"][25000]["lo"], m["cut_minus_full"][25000]["hi"], signed=True)
        c2 = f"{sc['replay_25k_jsd_bit']:.4f} bit / {100*sc['replay_25k_top1_changed']:.1f}% / {sc['replay_25k_delta_hit1_pp']:+.2f} pp"
        c3 = f"{sc['full_13k_vs_400']:.3f}× · {sc['full_25k_vs_400']:.3f}×"
        c4 = f"{sc['best_fa_esr']:.3f}× (DSR {sc['best_fa_dsr']:.3f}× · {sc['best_fa_cell']}, {_gpu_short(sc['best_fa_gpu'])})"
        c5 = f"{sc['heldout_quality_cells']} · {sc['heldout_parity_min']:.1%}–{sc['heldout_parity_max']:.1%}"
        lines.append(f"| [{sp['short']}]({sp['report']}) | {sp['status']} | `{c1_400}` / `{c1_25k}` | {c2} | {c3} | {c4} | {c5} |")

    lines.extend([
        "",
        "## 4. Nhóm 1A · Visual Retention (`SDPA`, `400 → 25K`) & Độ sụp đổ Context Dài",
        "",
        "![F1 · So sánh τ_effective (Full vs Cut) qua 4 budget & Đường cong Retention 25K](figures/F1_msd3_visual_cut_sweep.png)",
        "",
        "![F2 · Độ bền vững context dài Full & Ma trận Retention 25K](figures/F2_msd3_long_context_collapse.png)",
        "",
        "![F11 · Đường cong Visual Retention 12 chế độ (Rung 0 + Rung 1) qua cả 4 Context Length (400 → 25K)](figures/F11_msd3_retention_4contexts.png)",
        "",
        "![F12 · Quy luật sụp đổ theo Số Visual Tokens tuyệt đối N_vis (Rung 0 + Rung 1)](figures/F12_msd3_retention_vs_nvis.png)",
        "",
        "### 4.1. Tổng hợp Rung 0 (`Full, Ret75..10, Cut, Zero`) qua 4 Context Length",
        "",
        "| Checkpoint | `400` Full → Cut (`Δτ`) | `3K` Full → Cut (`Δτ`) | `13K` Full → Cut (`Δτ`) | `25K` Full → Cut (`Δτ`) | `25K` Ret75 / Ret50 / Ret25 | `25K` Ret10 / Zero |",
        "|---|---|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        cells = [
            f"{m['sweep'][(b, 'Full')]['tau_effective']:.3f} → {m['sweep'][(b, 'Cut')]['tau_effective']:.3f} ({m['cut_minus_full'][b]['mean']:+.3f})"
            for b in BUDGETS
        ]
        r75 = m["sweep"][(25000, "Ret75")]["tau_effective"]
        r50 = m["sweep"][(25000, "Ret50")]["tau_effective"]
        r25 = m["sweep"][(25000, "Ret25")]["tau_effective"]
        r10 = m["sweep"][(25000, "Ret10")]["tau_effective"]
        zr = m["sweep"][(25000, "Zero")]["tau_effective"]
        lines.append(f"| [{sp['short']}]({sp['report']}) | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {r75:.3f} / {r50:.3f} / {r25:.3f} | {r10:.3f} / {zr:.3f} |")

    lines.extend([
        "",
        "**Phân tích Nhóm 1A (hai chế độ tách biệt giữa `Full` và `Cut` theo chiều sâu):**",
        f"- **Ở context ngắn (`400 Full`) và ở mọi ngưỡng `Cut` (`400 / 3K / 25K`), `MSD-d5` dẫn đầu toàn bảng về $\\tau_{{\\text{{eff}}}}$:** `400 Full` tăng từ `{d1['sweep'][(400, 'Full')]['tau_effective']:.3f}` (`1L`) lên `{d5['sweep'][(400, 'Full')]['tau_effective']:.3f}` (`5L`); `Cut` đạt `{d5['sweep'][(400, 'Cut')]['tau_effective']:.3f}` (`400`), `{d5['sweep'][(3000, 'Cut')]['tau_effective']:.3f}` (`3K`), `{d5['sweep'][(25000, 'Cut')]['tau_effective']:.3f}` (`25K`). Riêng `MSD-d3` có `400 Full` thấp hơn `d1` (`{d3['sweep'][(400, 'Full')]['tau_effective']:.3f}` vs `{d1['sweep'][(400, 'Full')]['tau_effective']:.3f}`) nhưng vượt `d1` khi `Cut` (`4.265` vs `3.746` ở `400`; `3.608` vs `3.353` ở `25K`).",
        f"- **Ở context dài `Full` (`13K` & `25K`), chiều sâu lớn không chống được sụp đổ mà còn sụp sâu hơn:** `25K Full` tụt về `{d1['sweep'][(25000, 'Full')]['tau_effective']:.3f}` (`d1`, `{d1['sweep'][(25000, 'Full')]['tau_effective']/d1['sweep'][(400, 'Full')]['tau_effective']:.3f}×`), `{d3['sweep'][(25000, 'Full')]['tau_effective']:.3f}` (`d3`, `{d3['sweep'][(25000, 'Full')]['tau_effective']/d3['sweep'][(400, 'Full')]['tau_effective']:.3f}×`) và `{d5['sweep'][(25000, 'Full')]['tau_effective']:.3f}` (`d5`, `{d5['sweep'][(25000, 'Full')]['tau_effective']/d5['sweep'][(400, 'Full')]['tau_effective']:.3f}×`). Ngược lại, mức hồi phục `Δτ(Cut − Full)` tại `25K` tăng đơn điệu theo depth: **`+1.803` (`1L`) → `+2.382` (`3L`) → `+2.655` (`5L`)**.",
        "",
        "### 4.2. Khảo sát Mật độ cao Rung 1 (`Ret20, Ret15, Ret05, Ret02, Ret01`) & Điểm chuyển pha theo `N_vis`",
        "",
        "| Budget (`N_vis Full`) | Checkpoint | `Ret20` | `Ret15` | `Ret10` *(Rung 0)* | `Ret05` | `Ret02` | `Ret01` | `Cut` *(Rung 0)* |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for b, nvis_lbl in ((400, "`400` (~399)"), (3000, "`3K` (~3,082)"), (13000, "`13K` (~13,362)"), (25000, "`25K` (~24,679)")):
        for idx_m, m in enumerate(models):
            sp = m["spec"]
            dense = m["sweep_dense"]
            b_cell = nvis_lbl if idx_m == 0 else ""
            vals_str = " | ".join(f"{dense[(b, a)]['tau_effective']:.3f}" for a in ("Ret20", "Ret15", "Ret10", "Ret05", "Ret02", "Ret01", "Cut"))
            lines.append(f"| {b_cell} | [{sp['short']}]({sp['report']}) | {vals_str} |")

    lines.extend([
        "",
        "**Phát hiện chính từ Rung 1 (`15 arms × 4 budgets`, `results/checkpoint_diagnostics_msd_rung1_20261217/shared`):**",
        f"- **Điểm gãy không cố định theo `% retention`, mà dịch sang trái theo chiều tăng context và neo vào số visual tokens tuyệt đối `N_vis ≈ 150–600`:** Tại `400`, `Ret20` chỉ còn `~80` tokens nên `d1` đã bão hòa gần `Cut` (`{d1['sweep_dense'][(400, 'Ret20')]['tau_effective']:.3f}` vs `{d1['sweep_dense'][(400, 'Cut')]['tau_effective']:.3f}`), còn `d3/d5` vẫn tăng đều tới `Ret01` (`4.5` tokens: `{d3['sweep_dense'][(400, 'Ret01')]['tau_effective']:.3f} / {d5['sweep_dense'][(400, 'Ret01')]['tau_effective']:.3f}`). Ngược lại ở `25K`, `Ret10` vẫn còn `~2,468` tokens (chưa đủ cứu); cú nhảy dựng đứng xảy ra từ **`Ret05` (`1,235` tokens) → `Ret02` (`494` tokens) → `Ret01` (`247` tokens)**: `d1` tăng `{d1['sweep_dense'][(25000, 'Ret05')]['tau_effective']:.3f} → {d1['sweep_dense'][(25000, 'Ret02')]['tau_effective']:.3f} → {d1['sweep_dense'][(25000, 'Ret01')]['tau_effective']:.3f}`, `d3` tăng `{d3['sweep_dense'][(25000, 'Ret05')]['tau_effective']:.3f} → {d3['sweep_dense'][(25000, 'Ret02')]['tau_effective']:.3f} → {d3['sweep_dense'][(25000, 'Ret01')]['tau_effective']:.3f}`, và `d5` bứt mạnh nhất **`{d5['sweep_dense'][(25000, 'Ret05')]['tau_effective']:.3f} → {d5['sweep_dense'][(25000, 'Ret02')]['tau_effective']:.3f} → {d5['sweep_dense'][(25000, 'Ret01')]['tau_effective']:.3f}`** (`+0.930` chỉ trong đoạn `5% → 1%`).",
        f"- **Khoảng hở còn lại ngay cả ở `Ret01` (`25K`):** Với `~247` visual tokens còn giữ tại `25K Ret01`, `d1` gần chạm `Cut` (`3.262` vs `3.353`, hụt `0.091`), trong khi `d3` và `d5` vẫn còn khoảng hở lần lượt `0.721` (`2.887` vs `3.608`) và `0.402` (`3.522` vs `3.924`) — khẳng định các tầng sâu `3L/5L` nhạy với ngay cả vài trăm visual tokens cuối cùng.",
        "",
        "## 5. Nhóm 1A-FA · Triển khai Thực tế (`vdflash_fa` vs `sdpa`, `13K` & `25K`), Latency & Draft KV",
        "",
        "![F3 · Speedup ESR qua SDPA và vdflash_fa](figures/F3_msd3_speedup_all_budgets.png)",
        "",
        "![F4 · Decode Speedup DSR, Draft KV Cache và Phân rã Latency 25K FA](figures/F4_msd3_dsr_and_kv.png)",
        "",
        "### 5.1. Bảng so sánh triển khai `vdflash_fa` (`13K` & `25K`) và Draft KV Cache",
        "",
        "| Checkpoint (`GPU 13K / 25K`) | `13K` Full (`τ / ESR / DSR`) | `13K` Ret10 (`τ / ESR / DSR`) | `13K` Cut (`τ / ESR / DSR`) | `25K` Full (`τ / ESR / DSR`) | `25K` Ret10 (`τ / ESR / DSR`) | `25K` Cut (`τ / ESR / DSR`) | Draft KV `25K` (`F → R10 → C` MiB) |",
        "|---|---|---|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        g13 = _gpu_short(m["fa"][(13000, "Full")]["gpu"])
        g25 = _gpu_short(m["fa"][(25000, "Full")]["gpu"])
        gs = g25 if g13 == g25 else f"{g13}/{g25}"
        c = []
        for b in (13000, 25000):
            for a in ("Full", "Ret10", "Cut"):
                x = m["fa"][(b, a)]
                c.append(f"{x['tau_effective']:.3f} / **{x['esr']:.3f}×** / {x['dsr']:.3f}×")
        kv_f = m["fa"][(25000, "Full")]["kv_mib"]
        kv_r = m["fa"][(25000, "Ret10")]["kv_mib"]
        kv_c = m["fa"][(25000, "Cut")]["kv_mib"]
        lines.append(f"| [{sp['short']}]({sp['report']}) (`{gs}`) | {c[0]} | {c[1]} | {c[2]} | {c[3]} | {c[4]} | {c[5]} | `{kv_f:.2f} → {kv_r:.2f} → {kv_c:.2f}` |")

    lines.extend([
        "",
        "### 5.2. Phân rã Latency `AR vs Spec` (`vdflash_fa` vs `sdpa` tại `25K`) & Peak VRAM",
        "",
        "| Checkpoint (`GPU 25K`) | `25K SDPA` Cut (`ESR / DSR`) | `25K FA` Full: `AR / Spec` (`Prefill + Verify + Draft` s) | `25K FA` Cut: `AR / Spec` (`Prefill + Verify + Draft` s) | Peak VRAM `25K FA` (GiB) |",
        "|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        s25 = m["sweep"][(25000, "Cut")]
        ff, fc = m["fa"][(25000, "Full")], m["fa"][(25000, "Cut")]
        vram_s = f"{ff['peak_vram_gib']:.2f}" if ff["peak_vram_gib"] is not None else "N/D"
        lines.append(
            f"| [{sp['short']}]({sp['report']}) (`{_gpu_short(ff['gpu'])}`) | {s25['esr']:.3f}× / {s25['dsr']:.3f}× | "
            f"{ff['ar_s']:.2f} / {ff['spec_s']:.2f} (`{ff['prefill_s']:.2f} + {ff['verify_s']:.2f} + {ff['draft_s']:.2f}`) | "
            f"{fc['ar_s']:.2f} / {fc['spec_s']:.2f} (`{fc['prefill_s']:.2f} + {fc['verify_s']:.2f} + {fc['draft_s']:.2f}`) | {vram_s} |"
        )

    lines.extend([
        "",
        "**Phân tích triển khai 1A-FA:**",
        f"- **Độ trễ `Draft Forward` phình mạnh theo depth, gần như xóa sạch lợi thế $\\tau_{{\\text{{eff}}}}$ của `3L/5L` ở `Full`:** Tại `25K FA Full` trên `RTX 3090`, riêng pha `Draft` của `d3` tốn `{d3['fa'][(25000, 'Full')]['draft_s']:.2f}s` và `d5` tốn `{d5['fa'][(25000, 'Full')]['draft_s']:.2f}s` (gần bằng toàn bộ thời gian AR `{d5['fa'][(25000, 'Full')]['ar_s']:.2f}s`!), kéo `ESR` xuống `{d3['fa'][(25000, 'Full')]['esr']:.3f}×` (`d3`) và `{d5['fa'][(25000, 'Full')]['esr']:.3f}×` (`d5`).",
        f"- **Khi `Cut + vdflash_fa`, `Draft` rút `~7–11×` và cả 3 depth đều vượt ngưỡng `1.0×` tại `25K`:** `d3` giảm `Draft` xuống `{d3['fa'][(25000, 'Cut')]['draft_s']:.2f}s` (`ESR = {d3['fa'][(25000, 'Cut')]['esr']:.3f}×`, `DSR = {d3['fa'][(25000, 'Cut')]['dsr']:.3f}×`); `d5` giảm `Draft` xuống `{d5['fa'][(25000, 'Cut')]['draft_s']:.2f}s` (`ESR = {d5['fa'][(25000, 'Cut')]['esr']:.3f}×`, `DSR = {d5['fa'][(25000, 'Cut')]['dsr']:.3f}×`).",
        "",
        "## 6. Nhóm 1B · VisualCut & Cơ chế Attention Sink theo Tầng (`400 → 25K`)",
        "",
        "![F5 · Attention Sink & Phân bố Visual Attention theo tầng Draft](figures/F5_msd3_attention_sinks.png)",
        "",
        "| Checkpoint | `400` `τ_eff` (`F / Z / C`) | `25K` `τ_eff` (`F / Z / C`) | `Visual Mass` `400 → 3K → 13K → 25K Full` (%) | `25K` `Visual Mass` (`Full vs Zero`) | `25K` `Gen Target` (`Full → Cut`) | `25K` `Curr Draft` (`Full → Cut`) |",
        "|---|---|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        t4 = " / ".join(f"{m['sweep'][(400, a)]['tau_effective']:.3f}" for a in ("Full", "Zero", "Cut"))
        t25 = " / ".join(f"{m['sweep'][(25000, a)]['tau_effective']:.3f}" for a in ("Full", "Zero", "Cut"))
        vms = " → ".join(f"{100*(m['attn'][(b, 'Full')]['visual_mass'] or 0.0):.1f}" for b in BUDGETS)
        vz = f"{100*(m['attn'][(25000, 'Full')]['visual_mass'] or 0.0):.1f}% / {100*(m['attn'][(25000, 'Zero')]['visual_mass'] or 0.0):.1f}%"
        gf = 100 * (m["attn"][(25000, "Full")]["generated_target_mass"] or 0.0)
        gc = 100 * (m["attn"][(25000, "Cut")]["generated_target_mass"] or 0.0)
        cf = 100 * (m["attn"][(25000, "Full")]["current_draft_mass"] or 0.0)
        cc = 100 * (m["attn"][(25000, "Cut")]["current_draft_mass"] or 0.0)
        lines.append(f"| [{sp['short']}]({sp['report']}) | {t4} | {t25} | {vms} | {vz} | {gf:.1f}% → {gc:.1f}% | {cf:.1f}% → {cc:.1f}% |")

    # Layer breakdown summary at 25K Full
    l_lines = []
    for m in models:
        lrows = sorted([r for r in m["attn_layers"] if r["budget"] == 25000 and r["condition"] == "Full"], key=lambda r: r["layer_index"])
        l_str = ", ".join(f"L{r['layer_index']}={100*r['visual_mass']:.1f}%" for r in lrows if r["visual_mass"] is not None)
        l_lines.append(f"`{m['spec']['short']}`: {l_str}")

    lines.extend([
        "",
        "**Bằng chứng cơ chế Group 1B (vì sao `d3`/`d5` bị attention sink nặng hơn `d1` ở `25K`):**",
        f"- **Chiều sâu tăng kéo theo `Visual Mass` ở `25K Full` và `25K Zero` tăng mạnh hơn:** Trong khi `d1` giữ `Visual Mass 25K Full = {100*d1['attn'][(25000, 'Full')]['visual_mass']:.1f}%` và giảm còn `{100*d1['attn'][(25000, 'Zero')]['visual_mass']:.1f}%` ở `Zero`, thì `d3` vọt lên `{100*d3['attn'][(25000, 'Full')]['visual_mass']:.1f}%` (`Zero = {100*d3['attn'][(25000, 'Zero')]['visual_mass']:.1f}%`) và `d5` đạt `{100*d5['attn'][(25000, 'Full')]['visual_mass']:.1f}%` (`Zero = {100*d5['attn'][(25000, 'Zero')]['visual_mass']:.1f}%`). Kết quả là tại `25K Full`, tỷ trọng chú ý còn lại cho `Gen Target` + `Curr Draft` ở `d3` chỉ còn `{(100*(d3['attn'][(25000, 'Full')]['generated_target_mass'] + d3['attn'][(25000, 'Full')]['current_draft_mass'])):.1f}%` và `d5` còn `{(100*(d5['attn'][(25000, 'Full')]['generated_target_mass'] + d5['attn'][(25000, 'Full')]['current_draft_mass'])):.1f}%`.",
        f"- **Phân bố theo từng tầng Draft (`25K Full`, `F5c`):** {'; '.join(l_lines)} — các tầng giữa/sâu không lọc bớt visual sink mà duy trì/khuếch đại attention đổ vào visual keys.",
        "",
        "## 7. Nhóm 2 · Fixed-Trajectory Replay (`Full vs Cut`, `400 → 25K`)",
        "",
        "![F6 · Replay Fixed-Trajectory Full vs Cut](figures/F6_msd3_replay_mechanics.png)",
        "",
        "| Checkpoint | `400` (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ`) | `3K` (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ`) | `13K` (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ`) | `25K` (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ [CI]`) |",
        "|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        c = []
        for b in BUDGETS:
            rp = m["replay"][b]
            base_s = f"{rp['jsd']:.4f} / {100*rp['top1_changed']:.1f}% / {100*rp['hit_full']:.1f}%→{100*rp['hit_cut']:.1f}% ({100*rp['delta_hit']:+.2f} pp)"
            if b == 25000 and rp.get("delta_hit_lo") is not None:
                base_s = f"{rp['jsd']:.4f} / {100*rp['top1_changed']:.1f}% / {100*rp['hit_full']:.1f}%→{100*rp['hit_cut']:.1f}% (**{100*rp['delta_hit']:+.2f}** [{100*rp['delta_hit_lo']:+.2f}, {100*rp['delta_hit_hi']:+.2f}])"
            c.append(base_s)
        lines.append(f"| [{sp['short']}]({sp['report']}) | {c[0]} | {c[1]} | {c[2]} | {c[3]} |")

    lines.extend([
        "",
        "**Phân tích Nhóm 2:**",
        f"- Tại `400`, `MSD-d5` đạt `Replay Hit@1 Full = {100*d5['replay'][400]['hit_full']:.2f}%` (cao hơn `d1` `{100*d1['replay'][400]['hit_full']:.2f}%` và `d3` `{100*d3['replay'][400]['hit_full']:.2f}%`), xác nhận thêm tầng tăng độ chính xác next-token khi context chưa ngập visual.",
        f"- Tại `25K`, sự lệch phân phối (`JSD = 0.852–0.926` bit, `Top-1 đổi 93.1%–97.7%`) đẩy `Hit@1 Full` của `d3/d5` xuống `{100*d3['replay'][25000]['hit_full']:.2f}% / {100*d5['replay'][25000]['hit_full']:.2f}%`, và `Cut` khôi phục thẳng lên **`{100*d3['replay'][25000]['hit_cut']:.2f}% / {100*d5['replay'][25000]['hit_cut']:.2f}%`** (`+{100*d3['replay'][25000]['delta_hit']:.2f}` / **`+{100*d5['replay'][25000]['delta_hit']:.2f} pp`**).",
        "",
        "## 8. Nhóm 3 · Khái quát hóa Held-out (`VideoChair`, `VidHalluc`, `MVBench`)",
        "",
        "![F7 · Held-out τ_effective và Speedup ESR trên 3 checkpoints MSD](figures/F7_msd3_heldout_tau_speed.png)",
        "",
        "![F8 · Held-out DSR, Parity và Sai khác Chất lượng](figures/F8_msd3_heldout_quality_parity.png)",
        "",
        "| Checkpoint (`GPU`) | VideoChair `τ_eff` (F / R10 / C) | VideoChair `ESR · DSR · Parity · ΔRecall / ΔROUGE-L` | VidHalluc `τ_eff` (F / R10 / C) | VidHalluc `ESR · DSR · Parity · ΔAcc` | MVBench `τ_eff` (F / R10 / C) | MVBench `ESR · DSR · Parity · ΔAcc` |",
        "|---|---|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        def _ho_cell(ds: str, show_rouge: bool = False) -> tuple[str, str]:
            t_str = " / ".join(f"{m['heldout'][(ds, a)]['tau_effective']:.3f}" for a in ("Full", "Ret10", "Cut"))
            esrs = [m["heldout"][(ds, a)]["esr"] for a in ("Full", "Ret10", "Cut")]
            dsrs = [m["heldout"][(ds, a)]["dsr"] for a in ("Full", "Ret10", "Cut")]
            pars = [m["heldout"][(ds, a)]["parity"] for a in ("Full", "Ret10", "Cut")]
            qv = [m["quality"].get((ds, a), {}).get("delta") for a in ("Full", "Ret10", "Cut") if m["quality"].get((ds, a), {}).get("delta") is not None]
            qd = f"0.000 ({len(qv)}/3)" if qv and all(abs(x) < 1e-9 for x in qv) else (f"{min(qv):+.3f}..{max(qv):+.3f} ({len(qv)}/3)" if qv else "N/D")
            extra = ""
            if show_rouge:
                rv = [m["rouge_l"].get((ds, a), {}).get("delta") for a in ("Full", "Ret10", "Cut") if m["rouge_l"].get((ds, a), {}).get("delta") is not None]
                extra = f" · RL {min(rv):+.3f}..{max(rv):+.3f}" if rv else ""
            return t_str, f"{min(esrs):.2f}–{max(esrs):.2f}× · {min(dsrs):.2f}–{max(dsrs):.2f}× · {100*min(pars):.0f}–{100*max(pars):.0f}% · {qd}{extra}"

        vc_t, vc_s = _ho_cell("videochair", show_rouge=True)
        vh_t, vh_s = _ho_cell("vidhalluc")
        mv_t, mv_s = _ho_cell("mvbench")
        g_ho = _gpu_short(m["heldout"][("videochair", "Full")]["gpu"])
        lines.append(f"| [{sp['short']}]({sp['report']}) (`{g_ho}`) | {vc_t} | {vc_s} | {vh_t} | {vh_s} | {mv_t} | {mv_s} |")

    lines.extend([
        "",
        "## 9. Insight `S1 · S2 · S3` & Đối chứng Ghép cặp `D5 − D3` trên Shared-AR",
        "",
        "![F9 · Insight S1: Rủi ro trượt tại Slot 1 và Prefix Survival 25K](figures/F9_msd3_s1_slot_survival.png)",
        "",
        "![F10 · Insight S2 & S3: Tiến trình câu 3 phần và Bóc tách Zero vs Cut 25K](figures/F10_msd3_s2_s3_dynamics.png)",
        "",
        "### 9.1. Bảng Insight `S1`, `S2`, `S3` tại `25K`",
        "",
        "| Checkpoint | **S1 · Replay 25K** Slot-1 Hazard (`F → C`) | **S1 · Replay 25K** Survival @Slot-3 (`F → C`) | **S1 · Free 25K** Slot-1 Hazard (`F → C`) | **S2 · 25K Output 3 phần** `τ_eff Full` (`Đầu / Giữa / Cuối`) | **S2 · 25K** `0-accept` (`F → C`) | **S3 · 25K** `Δ(Zero−Full)` / `Δ(Cut−Zero)` |",
        "|---|---|---|---|---|---|---|",
    ])

    for m in models:
        sp = m["spec"]
        rh_f = m["replay_slots_25k"]["Full"][0]["hazard"]
        rh_c = m["replay_slots_25k"]["Cut"][0]["hazard"]
        rs3_f = next((r["survival"] for r in m["replay_slots_25k"]["Full"] if r["slot"] == 3), None)
        rs3_c = next((r["survival"] for r in m["replay_slots_25k"]["Cut"] if r["slot"] == 3), None)
        fh_f = m["free_slots_25k"]["Full"][0]["hazard"] if m["free_slots_25k"]["Full"] else None
        fh_c = m["free_slots_25k"]["Cut"][0]["hazard"] if m["free_slots_25k"]["Cut"] else None
        t_str = " / ".join(f"{m['thirds_25k'][('Full', t)]['tau_effective']:.2f}" for t in (1, 2, 3))
        ef = 100 * float(np.mean([m["thirds_25k"][("Full", t)]["empty_frac"] for t in (1, 2, 3)]))
        ec = 100 * float(np.mean([m["thirds_25k"][("Cut", t)]["empty_frac"] for t in (1, 2, 3)]))
        dzf = m["sweep"][(25000, "Zero")]["tau_effective"] - m["sweep"][(25000, "Full")]["tau_effective"]
        dcz = m["sweep"][(25000, "Cut")]["tau_effective"] - m["sweep"][(25000, "Zero")]["tau_effective"]
        lines.append(
            f"| [{sp['short']}]({sp['report']}) | {100*rh_f:.1f}% → {100*rh_c:.1f}% | {100*rs3_f:.1f}% → {100*rs3_c:.1f}% | "
            f"{100*fh_f:.1f}% → {100*fh_c:.1f}% | {t_str} | {ef:.1f}% → {ec:.1f}% | `{dzf:+.3f}` / `{dcz:+.3f}` |"
        )

    lines.extend([
        "",
        "**Phát hiện cơ chế nổi bật từ `S3`:** Trên `d1`, phần lớn cứu vãn đến từ xóa feature (`Zero − Full = +1.184`, `65.7%`), trong khi trên **`d3` và `d5` tại `25K`**, **`Zero` hầu như không cứu được gì (`Zero − Full = -0.012` và `+0.020`)** — gần như **100% hồi phục đến từ `Cut − Zero` (`+2.394` ở `d3` và `+2.635` ở `d5`)**, khớp hoàn toàn với quan sát `1B` rằng `d3/d5 Zero` vẫn rót `79.6%–83.9%` attention mass vào các visual keys rỗng!",
        "",
        "### 9.2. Đối chứng Ghép cặp Hoàn hảo `D5 − D3` (Shared-AR trên cùng GPU)",
        "",
        "| Dataset | Budget | GPU | Contrast | `Δτ_effective` (95% CI) | `ΔDSR` (95% CI) | `ΔESR` (95% CI) |",
        "|---|---:|---|---|---|---|---|",
    ])

    for row in paired_d5_d3:
        if row["contrast"].endswith("Ret10 - D3_Ret10") and row["dataset"] == "vdc_sdpa":
            continue
        dt = _fmt(row["tau_effective"], row["tau_effective_lo"], row["tau_effective_hi"], signed=True)
        dd = _fmt(row["dsr"], row["dsr_lo"], row["dsr_hi"], suffix="x", signed=True)
        de = _fmt(row["esr"], row["esr_lo"], row["esr_hi"], suffix="x", signed=True)
        lines.append(f"| `{row['dataset']}` | {row['budget']} | {row['gpu']} | `{row['contrast']}` | {dt} | {dd} | {de} |")

    lines.extend([
        "",
        "## 10. Đối soát Lịch sử, Quy luật theo Depth & Khuyến nghị",
        "",
        "| Bộ thực nghiệm | `d1` (`400 / 25K Full / 25K Cut`) | `d3` (`400 / 25K Full / 25K Cut`) | `d5` (`400 / 25K Full / 25K Cut`) | Ghi chú kiểm chứng |",
        "|---|---|---|---|---|",
        "| Báo cáo cũ (`6_10_26`) | Ước lượng `τ ≈ 0.15–0.20` | `τ = 0.000` (bug eval) | `τ = 0.379` | Harness eval cũ bị lỗi 0-shift & không KV cache |",
        "| Bộ `M-RoPE` (`2026-12-16`) | `3.273 / 1.550 / 3.353` | `1.131 / 1.114 / 1.127` | `1.195 / 1.183 / 1.158` | Checkpoint `d3/d5` cũ bị lệch alignment trong lúc train |",
        f"| **Bộ chuẩn hóa (`2026-12-17`, `1D-RoPE, ep40`)** | **`3.273 / 1.550 / 3.353`** | **`{d3['sweep'][(400, 'Full')]['tau_effective']:.3f} / {d3['sweep'][(25000, 'Full')]['tau_effective']:.3f} / {d3['sweep'][(25000, 'Cut')]['tau_effective']:.3f}`** | **`{d5['sweep'][(400, 'Full')]['tau_effective']:.3f} / {d5['sweep'][(25000, 'Full')]['tau_effective']:.3f} / {d5['sweep'][(25000, 'Cut')]['tau_effective']:.3f}`** | **`COMPLETE 3/3` — khôi phục hoàn toàn và cùng `DATA_CONTRACT`** |",
        "",
        "**Kết luận & Khuyến nghị chọn Depth cho MSD-Qwen2.5-VL-3B:**",
        "1. **Không có một depth thắng tuyệt đối mọi chiều:** Tăng depth từ `1L → 3L → 5L` giúp **tăng $\\tau_{\\text{eff}}$ ở short context (`400`) và khi `Cut` visual** (`d5` đạt đỉnh `3.703` Full / `4.451` Cut ở `400` và `3.924` ở `25K Cut`), nhưng đồng thời làm **Visual Sink nặng hơn ở `Full` context dài** và làm **chi phí Draft Forward + Draft KV tăng tuyến tính `1 : 3 : 5`** (`24.27 → 72.80 → 121.33 MiB`).",
        "2. **Khuyến nghị triển khai thực tế:** Nếu mục tiêu là **tối đa speedup end-to-end trên GPU nhỏ / long-context (`13K–25K`)**, chọn **`MSD-d1` (`1L`)** vì `Draft` chỉ mất `1.50s` (`Cut`) và Draft KV nhẹ nhất (`24.27 MiB → 0.17 MiB`). Nếu ưu tiên **độ dài chấp nhận $\\tau_{\\text{eff}}$ tối đa ở video ngắn/trung bình hoặc kết hợp `VisualCut` + `vdflash_fa`**, chọn **`MSD-d5` (`5L`)** (`ESR = 1.019× / DSR = 1.148×` ở `25K FA Cut`, `τ_eff = 4.443` VideoChair Cut, `4.731` VidHalluc Cut).",
        "",
        "## 11. Phụ lục Bảng CSV, Hình Vẽ & Nguồn Tái Lập",
        "",
        "- **13 bảng CSV (`tables/`):** "
        "[msd_profiles.csv](tables/msd_profiles.csv) · [msd_scorecard.csv](tables/msd_scorecard.csv) · [msd_sweep_sdpa.csv](tables/msd_sweep_sdpa.csv) · "
        "[msd_retention_dense_rung1.csv](tables/msd_retention_dense_rung1.csv) · "
        "[msd_deployment_fa.csv](tables/msd_deployment_fa.csv) · [msd_paired_d5_d3.csv](tables/msd_paired_d5_d3.csv) · [msd_attention_summary.csv](tables/msd_attention_summary.csv) · "
        "[msd_attention_layers.csv](tables/msd_attention_layers.csv) · [msd_replay_summary.csv](tables/msd_replay_summary.csv) · [msd_heldout_summary.csv](tables/msd_heldout_summary.csv) · "
        "[msd_s1_slots_25k.csv](tables/msd_s1_slots_25k.csv) · [msd_s2_thirds_25k.csv](tables/msd_s2_thirds_25k.csv) · [msd_s3_zero_cut_25k.csv](tables/msd_s3_zero_cut_25k.csv).",
        "- **13 bộ hình 300 dpi (PDF + PNG, `figures/`):** `F0` (Kiến trúc & Quy mô) · `F1` (Cut vs Full & Sweep 25K) · `F2` (Long-context Collapse) · `F3` (ESR SDPA & FA) · `F4` (DSR, KV & Latency) · `F5` (Attention Sinks & Layer Profile) · `F6` (Replay) · `F7` (Held-out τ & ESR) · `F8` (Held-out DSR, Parity & Quality) · `F9` (S1 Slots) · `F10` (S2 Thirds & S3 Zero/Cut) · **`F11` (Rung 0 + Rung 1 · Đường cong Retention 12 chế độ)** · **`F12` (Rung 1 · Chuyển pha theo N_vis)**.",
        "- **Báo cáo đơn lẻ & đối chứng:** "
        "[MSD-d1 (2026-12-08)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) · [MSD-d3 (2026-12-17)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) · [MSD-d5 (2026-12-17)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) · "
        "[Siêu tổng hợp 7 checkpoints](../Sieu_tonghop_danhgia_checkpoints/README.md) · [Template chẩn đoán](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md).",
        "",
    ])

    (OUT_PACK / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    fig_dir = OUT_PACK / "figures"
    tables_dir = OUT_PACK / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    models = [_load_msd_checkpoint(sp) for sp in MSD_SPECS]
    paired_d5_d3 = _collect_d5_d3_paired()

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
    _plot_f11_retention_4contexts(models, fig_dir)
    _plot_f12_retention_vs_nvis(models, fig_dir)

    _write_tables_and_report(models, paired_d5_d3, tables_dir)
    pdf_out = OUT_PACK / "Bao_cao_tong_hop_MSD_1_3_5_layers.pdf"
    export_super_report_pdf(OUT_PACK / "README.md", pdf_out)
    print(f"Built MSD 1/3/5-layer super-report at {OUT_PACK / 'README.md'} and {pdf_out} with 13 figure pairs and 13 CSV tables.")


if __name__ == "__main__":
    main()
