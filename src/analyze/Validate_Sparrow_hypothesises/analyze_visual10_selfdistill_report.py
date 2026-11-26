"""Aggregate Group 1 & Group 2 Visual-10% Self-Distillation results with 95% bootstrap CIs and plots."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.infer.qwen25vl_dflash_compare import score_mvbench_prediction


SEED = 20261122
N_BOOT = 2000


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def bootstrap_ci(
    values: list[float] | np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None, "std": None}
    mean = float(arr.mean())
    if n == 1:
        return {"n": 1, "mean": mean, "ci_low": mean, "ci_high": mean, "std": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "mean": mean,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "std": float(arr.std(ddof=1)),
    }


def paired_contrast_ci(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return bootstrap_ci(diff, n_boot=n_boot, seed=seed)


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def rouge_l_f1(pred: str, ref: str) -> float:
    p = _tokenize_words(pred)
    r = _tokenize_words(ref)
    if not p or not r:
        return 0.0
    # Space-efficient LCS length
    if len(p) < len(r):
        short, long = p, r
    else:
        short, long = r, p
    dp = [0] * (len(short) + 1)
    for tok in long:
        prev = 0
        for j, st in enumerate(short, 1):
            cur = dp[j]
            if tok == st:
                dp[j] = prev + 1
            else:
                if dp[j - 1] > dp[j]:
                    dp[j] = dp[j - 1]
            prev = cur
    lcs = dp[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(p)
    rec = lcs / len(r)
    return 2.0 * prec * rec / (prec + rec)


def score_vidhalluc_prediction(meta: dict[str, Any], pred: str) -> bool:
    task_type = str(meta.get("task_type") or "")
    answer = str(meta.get("answer") or "").strip()
    text = pred.strip()
    low = text.lower()
    if task_type == "BinaryQA":
        ans_low = answer.lower()
        m = re.match(r"^\s*([AB])\b", text, re.IGNORECASE)
        if m:
            choices = meta.get("choices") or {}
            chosen = str(choices.get(m.group(1).upper(), "")).lower()
            return chosen == ans_low
        if low.startswith("yes") or re.search(r"\byes\b", low[:20]):
            return ans_low == "yes"
        if low.startswith("no") or re.search(r"\bno\b", low[:20]):
            return ans_low == "no"
        return ans_low in low
    if task_type == "MCQ":
        m = re.match(r"^\s*\(?([A-E])\)?[\.\):\s]?", text, re.IGNORECASE)
        if not m:
            m = re.search(r"\b([A-E])\b", text)
        pred_opt = m.group(1).upper() if m else None
        if pred_opt == answer.upper():
            return True
        choices = meta.get("choices") or {}
        ans_text = str(choices.get(answer.upper(), "")).lower()
        return bool(ans_text and ans_text in low)
    if task_type == "Sequence_Ranking":
        ans_clean = answer.upper().strip()
        m = re.search(r"\b(AB|BA)\b", text.upper())
        if m:
            return m.group(1) == ans_clean
        # Find first two distinct Action A / Action B mentions
        found = re.findall(r"ACTION\s*([AB])\b", text.upper())
        dedup = []
        for ch in found:
            if ch not in dedup:
                dedup.append(ch)
        if len(dedup) >= 2:
            return "".join(dedup[:2]) == ans_clean
        return False
    if task_type == "Scene_Transition":
        ans_yes = "yes" in answer.lower()
        # Look for explicit yes/no in first sentence
        first_sent = low.split(".")[0]
        if "no scene change" in low or "does not change" in low or re.match(r"^\s*no\b", first_sent):
            return not ans_yes
        if "scene change: yes" in low or re.match(r"^\s*yes\b", first_sent) or "changes from" in low or "transitions from" in low:
            return ans_yes
        return False
    return answer.lower() in low


def score_videochair_sample(meta: dict[str, Any], pred: str) -> dict[str, float]:
    refs = meta.get("ground_truth_captions") or []
    gt_objs = set(str(o).lower() for o in (meta.get("ground_truth_objects") or []))
    best_rouge = max((rouge_l_f1(pred, r) for r in refs), default=0.0)
    words = set(_tokenize_words(pred))
    # Lexical object proxy: mentioned words that appear in a lightweight noun/object match
    # against manifest's ground_truth_objects (recall & precision proxy)
    matched_gt = words & gt_objs
    gt_recall = len(matched_gt) / len(gt_objs) if gt_objs else 0.0
    # Content words (length >= 4) not in gt_objs as coarse lexical proxy
    content_words = {w for w in words if len(w) >= 4}
    non_gt = content_words - gt_objs
    return {
        "rouge_l_max": float(best_rouge),
        "gt_object_recall": float(gt_recall),
        "matched_gt_objects": float(len(matched_gt)),
        "novel_content_word_ratio": float(len(non_gt) / max(len(content_words), 1)),
    }


def analyze_paired_eval_dir(run_dir: Path, dataset_label: str) -> dict[str, Any]:
    samples_path = run_dir / "samples.jsonl"
    if not samples_path.exists():
        raise FileNotFoundError(f"Missing {samples_path}")
    rows = _read_jsonl(samples_path)
    if not rows:
        raise ValueError(f"Empty {samples_path}")

    arm_names = list(rows[0]["arms"].keys())
    ar_times = np.array([float(r["target_generate_time_s"]) for r in rows], dtype=np.float64)

    arms_summary: dict[str, Any] = {}
    for arm in arm_names:
        tau_eff = [float(r["arms"][arm]["tau_effective"]) for r in rows]
        tau_prop = [float(r["arms"][arm]["tau_proposal"]) for r in rows]
        spec_t = np.array([float(r["arms"][arm]["speculative_generate_time_s"]) for r in rows])
        prefill_t = np.array([float(r["arms"][arm]["target_prefill_time_s"]) for r in rows])
        draft_t = np.array([float(r["arms"][arm]["draft_forward_time_s"]) for r in rows])
        verify_t = np.array([float(r["arms"][arm]["target_verifier_time_s"]) for r in rows])
        sel_t = np.array([float(r["arms"][arm]["visual_selection_time_s"]) for r in rows])
        draft_kv = np.array([float(r["arms"][arm]["draft_kv_bytes_peak"]) for r in rows])
        target_kv = np.array([float(r["arms"][arm]["target_kv_bytes_peak"]) for r in rows])
        parity = [1.0 if r["arms"][arm]["parity"] else 0.0 for r in rows]
        div_positions = [
            int(r["arms"][arm]["first_divergence_pos"])
            for r in rows
            if r["arms"][arm]["first_divergence_pos"] is not None
        ]
        e2e_speedup = ar_times / np.maximum(spec_t, 1e-6)
        ar_dec = np.maximum(ar_times - prefill_t, 1e-4)
        spec_dec = np.maximum(spec_t - prefill_t, 1e-4)
        decode_speedup = ar_dec / spec_dec

        tot_rounds = sum(int(r["arms"][arm]["rounds"]) for r in rows)
        tot_acc = sum(int(r["arms"][arm]["accepted_draft_tokens"]) for r in rows)
        tot_eff = sum(sum(r["arms"][arm]["effective_tokens_per_round"]) for r in rows)

        # Survival by offset k=1..15
        cap_by_k = [0] * 15
        acc_by_k = [0] * 15
        for r in rows:
            for a, cap in zip(
                r["arms"][arm]["accepted_draft_tokens_per_round"],
                r["arms"][arm]["proposal_capacity_per_round"],
            ):
                for k in range(1, min(int(cap), 15) + 1):
                    cap_by_k[k - 1] += 1
                    if int(a) >= k:
                        acc_by_k[k - 1] += 1
        survival = {
            str(k + 1): (acc_by_k[k] / cap_by_k[k] if cap_by_k[k] else None)
            for k in range(15)
        }

        arms_summary[arm] = {
            "n_samples": len(rows),
            "tau_effective": bootstrap_ci(tau_eff),
            "tau_proposal": bootstrap_ci(tau_prop),
            "tau_effective_micro": tot_eff / tot_rounds if tot_rounds else 0.0,
            "tau_proposal_micro": tot_acc / tot_rounds if tot_rounds else 0.0,
            "greedy_parity_rate": float(np.mean(parity)),
            "first_divergence_pos_mean": (
                float(np.mean(div_positions)) if div_positions else None
            ),
            "e2e_speedup": bootstrap_ci(e2e_speedup),
            "decode_speedup": bootstrap_ci(decode_speedup),
            "spec_time_s": bootstrap_ci(spec_t),
            "target_ar_time_s": bootstrap_ci(ar_times),
            "target_prefill_time_s": bootstrap_ci(prefill_t),
            "visual_selection_time_s": bootstrap_ci(sel_t),
            "draft_forward_time_s": bootstrap_ci(draft_t),
            "target_verifier_time_s": bootstrap_ci(verify_t),
            "draft_kv_bytes_peak": bootstrap_ci(draft_kv),
            "target_kv_bytes_peak": bootstrap_ci(target_kv),
            "survival_by_offset": survival,
        }

    # Contrasts
    contrasts: dict[str, Any] = {}
    contrast_pairs = [
        ("S_distill_minus_S0", "S_distill", "S0"),
        ("S_distill_minus_F0", "S_distill", "F0"),
        ("S_distill_minus_C0", "S_distill", "C0"),
        ("S0_minus_F0", "S0", "F0"),
        ("C0_minus_F0", "C0", "F0"),
        ("S_distill_full_minus_F0", "S_distill_full", "F0"),
        ("S_distill_minus_S_distill_prefix", "S_distill", "S_distill_prefix"),
        ("S_distill_minus_S_distill_full", "S_distill", "S_distill_full"),
    ]
    for cname, a_arm, b_arm in contrast_pairs:
        if a_arm in arm_names and b_arm in arm_names:
            tau_a = [float(r["arms"][a_arm]["tau_effective"]) for r in rows]
            tau_b = [float(r["arms"][b_arm]["tau_effective"]) for r in rows]
            sp_a = ar_times / np.maximum([float(r["arms"][a_arm]["speculative_generate_time_s"]) for r in rows], 1e-6)
            sp_b = ar_times / np.maximum([float(r["arms"][b_arm]["speculative_generate_time_s"]) for r in rows], 1e-6)
            df_a = np.array([float(r["arms"][a_arm]["draft_forward_time_s"]) for r in rows])
            df_b = np.array([float(r["arms"][b_arm]["draft_forward_time_s"]) for r in rows])
            contrasts[cname] = {
                "delta_tau_effective": paired_contrast_ci(tau_a, tau_b),
                "delta_e2e_speedup": paired_contrast_ci(sp_a, sp_b),
                "draft_forward_ratio_b_over_a": bootstrap_ci(df_b / np.maximum(df_a, 1e-6)),
            }

    # Task / quality metrics
    quality: dict[str, Any] = {}
    ds_type = str(rows[0].get("meta", {}).get("dataset") or dataset_label)
    if ds_type == "vdc":
        for src_name in ["AR"] + arm_names:
            rouges = []
            for r in rows:
                ref = str(r.get("meta", {}).get("reference_answer") or "")
                pred = r["target_prediction_text"] if src_name == "AR" else r["arms"][src_name]["spec_prediction_text"]
                rouges.append(rouge_l_f1(pred, ref))
            quality[src_name] = {"rouge_l": bootstrap_ci(rouges)}
    elif ds_type == "videochair":
        for src_name in ["AR"] + arm_names:
            rouges, recalls, novel_ratios = [], [], []
            for r in rows:
                pred = r["target_prediction_text"] if src_name == "AR" else r["arms"][src_name]["spec_prediction_text"]
                sc = score_videochair_sample(r.get("meta", {}), pred)
                rouges.append(sc["rouge_l_max"])
                recalls.append(sc["gt_object_recall"])
                novel_ratios.append(sc["novel_content_word_ratio"])
            quality[src_name] = {
                "rouge_l_max": bootstrap_ci(rouges),
                "gt_object_recall": bootstrap_ci(recalls),
                "novel_content_word_ratio": bootstrap_ci(novel_ratios),
            }
    elif ds_type == "vidhalluc":
        for src_name in ["AR"] + arm_names:
            overall = []
            by_dim: dict[str, list[float]] = defaultdict(list)
            by_task: dict[str, list[float]] = defaultdict(list)
            for r in rows:
                meta = r.get("meta", {})
                pred = r["target_prediction_text"] if src_name == "AR" else r["arms"][src_name]["spec_prediction_text"]
                ok = 1.0 if score_vidhalluc_prediction(meta, pred) else 0.0
                overall.append(ok)
                by_dim[str(meta.get("hallucination_dimension"))].append(ok)
                by_task[str(meta.get("task_type"))].append(ok)
            quality[src_name] = {
                "accuracy": bootstrap_ci(overall),
                "by_dimension": {k: float(np.mean(v)) for k, v in sorted(by_dim.items())},
                "by_task_type": {k: float(np.mean(v)) for k, v in sorted(by_task.items())},
            }
    elif ds_type == "mvbench":
        for src_name in ["AR"] + arm_names:
            overall = []
            by_task: dict[str, list[float]] = defaultdict(list)
            for r in rows:
                meta = r.get("meta", {})
                pred = r["target_prediction_text"] if src_name == "AR" else r["arms"][src_name]["spec_prediction_text"]
                rec = {"candidates": meta.get("candidates"), "answer": meta.get("answer")}
                ok = 1.0 if score_mvbench_prediction(rec, pred)["correct"] else 0.0
                overall.append(ok)
                by_task[str(meta.get("task"))].append(ok)
            quality[src_name] = {
                "accuracy": bootstrap_ci(overall),
                "by_task": {k: float(np.mean(v)) for k, v in sorted(by_task.items())},
            }

    summary_meta = {}
    if (run_dir / "summary.json").exists():
        summary_meta = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    return {
        "label": dataset_label,
        "gpu_name": summary_meta.get("gpu_name"),
        "peak_allocated_memory_gb": summary_meta.get("peak_allocated_memory_gb"),
        "arms": arms_summary,
        "contrasts": contrasts,
        "quality": quality,
    }


def analyze_replay_dir(replay_dir: Path) -> dict[str, Any]:
    pairs_dir = replay_dir / "pairs"
    files = sorted(pairs_dir.glob("*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(f"No replay pair files in {pairs_dir}")

    by_budget: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for pf in files:
        with gzip.open(pf, "rt", encoding="utf-8") as reader:
            data = json.load(reader)
        by_budget[int(data["visual_budget"])].append(data)

    results: dict[str, Any] = {}
    for budget, pairs in sorted(by_budget.items()):
        # Video-level aggregations first
        v_prefix = {k: [] for k in ("F0", "S0", "C0", "S_distill")}
        v_jsd = {k: [] for k in ("S0", "C0", "SD")}
        v_agree = {k: [] for k in ("S0", "C0", "SD")}
        v_hit1 = {k: [] for k in ("F0", "S0", "C0", "SD")}
        f0_saved_matches = []
        total_blocks = 0
        total_positions = 0

        # Survival & hazard counts pooled across blocks (plus video-level slot1/2)
        surv_counts = {k: [0] * 15 for k in ("F0", "S0", "C0", "S_distill")}
        cap_counts = [0] * 15
        first_rej_hist = {k: Counter() for k in ("F0", "S0", "C0", "S_distill")}
        four_group_s0 = Counter()
        four_group_sd = Counter()
        slot_hit1 = {k: defaultdict(list) for k in ("F0", "S0", "C0", "SD")}

        for pair in pairs:
            f0_saved_matches.append(float(pair["f0_saved_top1_agreement"]))
            blks = pair["blocks"]
            poss = pair["positions"]
            total_blocks += len(blks)
            total_positions += len(poss)

            for k in ("F0", "S0", "C0", "S_distill"):
                v_prefix[k].append(float(np.mean([b[f"prefix_{k}"] for b in blks])))
            for k in ("S0", "C0", "SD"):
                v_jsd[k].append(float(np.mean([p[f"{k}_jsd"] for p in poss])))
                v_agree[k].append(float(np.mean([1.0 if p[f"{k}_top1_agree_F0"] else 0.0 for p in poss])))
            for k in ("F0", "S0", "C0", "SD"):
                v_hit1[k].append(float(np.mean([1.0 if p[f"{k}_hit1"] else 0.0 for p in poss])))

            for b in blks:
                prop_len = int(b["proposal_len"])
                for slot in range(1, min(prop_len, 15) + 1):
                    cap_counts[slot - 1] += 1
                    for k in ("F0", "S0", "C0", "S_distill"):
                        if int(b[f"prefix_{k}"]) >= slot:
                            surv_counts[k][slot - 1] += 1
                for k in ("F0", "S0", "C0", "S_distill"):
                    p_acc = int(b[f"prefix_{k}"])
                    if p_acc < prop_len:
                        first_rej_hist[k][f"slot_{p_acc + 1}"] += 1
                    else:
                        first_rej_hist[k]["no_reject_in_block"] += 1

            for p in poss:
                f0_h = int(bool(p["F0_hit1"]))
                s0_h = int(bool(p["S0_hit1"]))
                sd_h = int(bool(p["SD_hit1"]))
                four_group_s0[f"F0_{f0_h}_arm_{s0_h}"] += 1
                four_group_sd[f"F0_{f0_h}_arm_{sd_h}"] += 1
                slot = int(p["slot"])
                if slot <= 5:
                    for k in ("F0", "S0", "C0", "SD"):
                        slot_hit1[k][slot].append(1.0 if p[f"{k}_hit1"] else 0.0)

        survival = {
            k: {
                str(s + 1): (surv_counts[k][s] / cap_counts[s] if cap_counts[s] else None)
                for s in range(15)
            }
            for k in ("F0", "S0", "C0", "S_distill")
        }
        # Hazard at slot s = P(prefix == s-1 | prefix >= s-1)
        hazard = {}
        for k in ("F0", "S0", "C0", "S_distill"):
            hz = {}
            for s in range(1, 16):
                at_risk = cap_counts[s - 1] if s == 1 else surv_counts[k][s - 2]
                survived = surv_counts[k][s - 1]
                hz[str(s)] = (1.0 - survived / at_risk) if at_risk else None
            hazard[k] = hz

        results[str(budget)] = {
            "n_videos": len(pairs),
            "total_blocks": total_blocks,
            "total_positions": total_positions,
            "f0_saved_top1_agreement_mean": float(np.mean(f0_saved_matches)),
            "prefix_length": {k: bootstrap_ci(v_prefix[k]) for k in v_prefix},
            "prefix_contrasts": {
                "S_distill_minus_S0": paired_contrast_ci(v_prefix["S_distill"], v_prefix["S0"]),
                "S_distill_minus_F0": paired_contrast_ci(v_prefix["S_distill"], v_prefix["F0"]),
                "S_distill_minus_C0": paired_contrast_ci(v_prefix["S_distill"], v_prefix["C0"]),
                "S0_minus_F0": paired_contrast_ci(v_prefix["S0"], v_prefix["F0"]),
            },
            "jsd_vs_F0_bits": {k: bootstrap_ci(v_jsd[k]) for k in v_jsd},
            "jsd_reduction_SD_minus_S0": paired_contrast_ci(v_jsd["SD"], v_jsd["S0"]),
            "top1_agree_with_F0": {k: bootstrap_ci(v_agree[k]) for k in v_agree},
            "target_hit1": {k: bootstrap_ci(v_hit1[k]) for k in v_hit1},
            "target_hit1_SD_minus_S0": paired_contrast_ci(v_hit1["SD"], v_hit1["S0"]),
            "target_hit1_SD_minus_F0": paired_contrast_ci(v_hit1["SD"], v_hit1["F0"]),
            "slot_1_to_3_hit1": {
                k: {str(s): float(np.mean(slot_hit1[k][s])) for s in (1, 2, 3)}
                for k in ("F0", "S0", "C0", "SD")
            },
            "survival_by_offset": survival,
            "hazard_by_offset": hazard,
            "first_rejection_counts": {k: dict(v) for k, v in first_rej_hist.items()},
            "four_group_vs_F0": {
                "S0": dict(four_group_s0),
                "S_distill": dict(four_group_sd),
            },
        }
    return results


def generate_figures(bundle: dict[str, Any], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    budgets = ["400", "3000", "13000", "25000"]
    budget_labels = ["400", "3K", "13K", "25K"]
    vdc = bundle["group1_vdc50"]

    # Fig 1: VDC50 tau_effective + paired contrasts across 4 budgets
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(budgets))
    width = 0.19
    arm_meta = [
        ("F0", "F0 (Base 100%)", "#1f77b4"),
        ("S0", "S0 (Base 10%)", "#ff7f0e"),
        ("C0", "C0 (Base 0% Cut)", "#7f7f7f"),
        ("S_distill", "S-Distill (Visual-10%)", "#2ca02c"),
    ]
    for i, (arm, label, color) in enumerate(arm_meta):
        means = [vdc[b]["arms"][arm]["tau_effective"]["mean"] for b in budgets]
        lo = [m - vdc[b]["arms"][arm]["tau_effective"]["ci_low"] for m, b in zip(means, budgets)]
        hi = [vdc[b]["arms"][arm]["tau_effective"]["ci_high"] - m for m, b in zip(means, budgets)]
        axes[0].bar(x + (i - 1.5) * width, means, width, yerr=[lo, hi], capsize=3, label=label, color=color, alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(budget_labels)
    axes[0].set_xlabel("Visual Token Budget")
    axes[0].set_ylabel(r"$\tau_{\mathrm{effective}}$ (tokens / round)")
    axes[0].set_ylim(0, 3.05)
    axes[0].set_title("VDC50 Acceptance Across Visual Budgets (95% CI)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    axes[0].grid(axis="y", alpha=0.25)

    # Right panel: Paired delta tau
    for idx_c, (cname, clabel, color, marker) in enumerate([
        ("S_distill_minus_S0", "S-Distill − S0 (Gain over un-tuned 10%)", "#2ca02c", "o"),
        ("S_distill_minus_F0", "S-Distill − F0 (vs Full 100%)", "#1f77b4", "s"),
        ("S0_minus_F0", "S0 − F0 (Un-tuned 10% drop)", "#ff7f0e", "^"),
    ]):
        means = [vdc[b]["contrasts"][cname]["delta_tau_effective"]["mean"] for b in budgets]
        lo = [m - vdc[b]["contrasts"][cname]["delta_tau_effective"]["ci_low"] for m, b in zip(means, budgets)]
        hi = [vdc[b]["contrasts"][cname]["delta_tau_effective"]["ci_high"] - m for m, b in zip(means, budgets)]
        offset = (idx_c - 1) * 0.12
        axes[1].errorbar(x + offset, means, yerr=[lo, hi], fmt=marker + "-", capsize=4, label=clabel, color=color, linewidth=1.8)
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[1].axhline(-0.05, color="red", linestyle=":", linewidth=1.2, alpha=0.8, label="Non-inferiority bound (-0.05)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(budget_labels)
    axes[1].set_ylim(-0.095, 0.165)
    axes[1].set_xlabel("Visual Token Budget")
    axes[1].set_ylabel(r"Paired $\Delta \tau_{\mathrm{effective}}$ (95% CI)")
    axes[1].set_title("Paired Contrasts on VDC50 (N=50)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_vdc50_tau_and_contrasts.png", dpi=300)
    fig.savefig(fig_dir / "fig1_vdc50_tau_and_contrasts.pdf")
    plt.close(fig)

    # Fig 2: VDC50 Speedup & Draft KV Memory
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for i, (arm, label, color) in enumerate([
        ("F0", "F0 (Base 100%)", "#1f77b4"),
        ("S0", "S0 (Base 10%)", "#ff7f0e"),
        ("C0", "C0 (Base 0% Cut)", "#7f7f7f"),
        ("S_distill", "S-Distill (Visual-10%)", "#2ca02c"),
    ]):
        means = [vdc[b]["arms"][arm]["e2e_speedup"]["mean"] for b in budgets]
        lo = [m - vdc[b]["arms"][arm]["e2e_speedup"]["ci_low"] for m, b in zip(means, budgets)]
        hi = [vdc[b]["arms"][arm]["e2e_speedup"]["ci_high"] - m for m, b in zip(means, budgets)]
        axes[0].bar(x + (i - 1.5) * width, means, width, yerr=[lo, hi], capsize=3, label=label, color=color, alpha=0.9)
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["400\n(A4000)", "3K\n(A4000)", "13K\n(3090)", "25K\n(3090)"])
    axes[0].set_ylabel("E2E Speedup vs Target AR (x)")
    axes[0].set_title("End-to-End Speedup Across Visual Budgets")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Draft Forward Time & Draft KV Memory (F0 vs S_distill)
    f0_kv = [vdc[b]["arms"]["F0"]["draft_kv_bytes_peak"]["mean"] / (1024**2) for b in budgets]
    sd_kv = [vdc[b]["arms"]["S_distill"]["draft_kv_bytes_peak"]["mean"] / (1024**2) for b in budgets]
    f0_df = [vdc[b]["arms"]["F0"]["draft_forward_time_s"]["mean"] * 1000.0 for b in budgets]
    sd_df = [vdc[b]["arms"]["S_distill"]["draft_forward_time_s"]["mean"] * 1000.0 for b in budgets]
    w2 = 0.34
    axes[1].bar(x - w2 / 2, f0_kv, w2, label="F0 Draft KV (MB)", color="#1f77b4", alpha=0.85)
    axes[1].bar(x + w2 / 2, sd_kv, w2, label="S-Distill Draft KV (MB)", color="#2ca02c", alpha=0.85)
    for idx_b in range(len(budgets)):
        ratio_kv = f0_kv[idx_b] / max(sd_kv[idx_b], 1e-6)
        axes[1].text(x[idx_b], max(f0_kv[idx_b], sd_kv[idx_b]) + 1.5, f"{ratio_kv:.1f}x KV\n{f0_df[idx_b]:.0f}→{sd_df[idx_b]:.0f}ms", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(budget_labels)
    axes[1].set_ylim(0, 88)
    axes[1].set_xlabel("Visual Token Budget")
    axes[1].set_ylabel("Peak Draft KV Cache (MB)")
    axes[1].set_title("Draft KV Memory & Draft Forward Time Reduction")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_vdc50_speed_and_kv.png", dpi=300)
    fig.savefig(fig_dir / "fig2_vdc50_speed_and_kv.pdf")
    plt.close(fig)

    # Fig 3: Held-out Benchmarks (VideoChair, VidHalluc, MVBench)
    held = bundle["group1_heldout"]
    ds_keys = ["videochair", "vidhalluc", "mvbench"]
    ds_labels = ["VideoChair\n(N=100)", "VidHalluc\n(N=100)", "MVBench\n(N=500)"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    xh = np.arange(len(ds_keys))
    for i, (arm, label, color) in enumerate(arm_meta):
        means = [held[d]["arms"][arm]["tau_effective"]["mean"] for d in ds_keys]
        lo = [m - held[d]["arms"][arm]["tau_effective"]["ci_low"] for m, d in zip(means, ds_keys)]
        hi = [held[d]["arms"][arm]["tau_effective"]["ci_high"] - m for m, d in zip(means, ds_keys)]
        axes[0].bar(xh + (i - 1.5) * width, means, width, yerr=[lo, hi], capsize=3, label=label, color=color, alpha=0.9)
    axes[0].set_xticks(xh)
    axes[0].set_xticklabels(ds_labels)
    axes[0].set_ylabel(r"$\tau_{\mathrm{effective}}$ (tokens / round)")
    axes[0].set_title("Held-out Benchmarks Acceptance (RTX A4000)")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    for i, (arm, label, color) in enumerate(arm_meta):
        means = [held[d]["arms"][arm]["e2e_speedup"]["mean"] for d in ds_keys]
        lo = [m - held[d]["arms"][arm]["e2e_speedup"]["ci_low"] for m, d in zip(means, ds_keys)]
        hi = [held[d]["arms"][arm]["e2e_speedup"]["ci_high"] - m for m, d in zip(means, ds_keys)]
        axes[1].bar(xh + (i - 1.5) * width, means, width, yerr=[lo, hi], capsize=3, label=label, color=color, alpha=0.9)
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_xticks(xh)
    axes[1].set_xticklabels(ds_labels)
    axes[1].set_ylabel("E2E Speedup vs Target AR (x)")
    axes[1].set_title("Held-out Benchmarks E2E Speedup (RTX A4000)")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_heldout_benchmarks.png", dpi=300)
    fig.savefig(fig_dir / "fig3_heldout_benchmarks.pdf")
    plt.close(fig)

    # Fig 4: Group 2 Replay (Survival, Hazard, JSD at 3K & 25K)
    rep = bundle["group2_replay"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    slots = np.arange(1, 10)
    for b_idx, (b, bname) in enumerate([("3000", "3K"), ("25000", "25K")]):
        ax = axes[b_idx]
        for arm, label, color, ls in [
            ("F0", "F0 (100%)", "#1f77b4", "-"),
            ("S_distill", "S-Distill (10%)", "#2ca02c", "-"),
            ("S0", "S0 (10%)", "#ff7f0e", "--"),
            ("C0", "C0 (0% Cut)", "#7f7f7f", ":"),
        ]:
            vals = [rep[b]["survival_by_offset"][arm][str(s)] for s in slots]
            ax.plot(slots, vals, linestyle=ls, marker="o", markersize=4, label=label, color=color, linewidth=1.8)
        ax.set_xlabel("Draft Offset k")
        ax.set_ylabel("Accepted-Prefix Survival P(L >= k)")
        ax.set_title(f"Fixed-Trajectory Survival @ {bname}")
        ax.set_xticks(slots)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)

    # Panel 3: JSD vs F0 (bits)
    xb = np.arange(2)
    w3 = 0.25
    for idx_k, (k, label, color) in enumerate([
        ("S0", "S0 (10% untuned)", "#ff7f0e"),
        ("SD", "S-Distill (10%)", "#2ca02c"),
        ("C0", "C0 (0% Cut)", "#7f7f7f"),
    ]):
        means = [rep[b]["jsd_vs_F0_bits"][k]["mean"] for b in ("3000", "25000")]
        lo = [m - rep[b]["jsd_vs_F0_bits"][k]["ci_low"] for m, b in zip(means, ("3000", "25000"))]
        hi = [rep[b]["jsd_vs_F0_bits"][k]["ci_high"] - m for m, b in zip(means, ("3000", "25000"))]
        axes[2].bar(xb + (idx_k - 1) * w3, means, w3, yerr=[lo, hi], capsize=3, label=label, color=color, alpha=0.9)
    axes[2].set_xticks(xb)
    axes[2].set_xticklabels(["3K Budget", "25K Budget"])
    axes[2].set_ylabel("Full-Vocab JSD vs F0 (bits)")
    axes[2].set_title("Proposal Distribution Alignment to F0")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_replay_survival_hazard_jsd.png", dpi=300)
    fig.savefig(fig_dir / "fig4_replay_survival_hazard_jsd.pdf")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results/visual10_selfdistill_eval_20261122"))
    parser.add_argument("--figures-dir", type=Path, default=Path("markdown/DFlash_Visual10_SelfDistillation_20261103/figures"))
    args = parser.parse_args()

    root = args.results_root
    bundle: dict[str, Any] = {
        "group1_vdc50": {
            "400": analyze_paired_eval_dir(root / "vdc50_400", "vdc50_400"),
            "3000": analyze_paired_eval_dir(root / "vdc50_3000", "vdc50_3000"),
            "13000": analyze_paired_eval_dir(root / "vdc50_13000", "vdc50_13000"),
            "25000": analyze_paired_eval_dir(root / "vdc50_25000", "vdc50_25000"),
        },
        "group1_heldout": {
            "videochair": analyze_paired_eval_dir(root / "videochair", "videochair"),
            "vidhalluc": analyze_paired_eval_dir(root / "vidhalluc", "vidhalluc"),
            "mvbench": analyze_paired_eval_dir(root / "mvbench", "mvbench"),
        },
        "group2_replay": analyze_replay_dir(root / "replay_3k_25k"),
    }
    analysis_dir = root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    out_json = analysis_dir / "analysis_bundle.json"
    out_json.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    generate_figures(bundle, args.figures_dir)
    print(f"Wrote {out_json} and figures in {args.figures_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
