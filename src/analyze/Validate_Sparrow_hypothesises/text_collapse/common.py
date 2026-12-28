"""Shared constants, model registry, span/position utilities, and statistical helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]

# Experiment grids (Option 1)
LENGTH_GRID_PURE: tuple[int, ...] = (200, 400, 800, 1500, 3000, 6000, 13000, 25000)
LENGTH_GRID_MM: tuple[int, ...] = (400, 1500, 3000, 13000, 25000)
W_LOCAL: int = 400
K0: float = 400.0
GEN_TOKENS: int = 256
FREE_GEN_MAX: int = 4096
FREE_MT_MAX_TOTAL: int = 12288
FREE_MT_MAX_PER_TURN: int = 1536
FREE_GEN_BINS: tuple[tuple[int, int], ...] = (
    (0, 200),
    (200, 400),
    (400, 800),
    (800, 1500),
    (1500, 3000),
    (3000, 4096),
)
FREE_GEN_BINS_MT: tuple[tuple[int, int], ...] = (
    (0, 200),
    (200, 400),
    (400, 800),
    (800, 1500),
    (1500, 3000),
    (3000, 6000),
    (6000, 9000),
    (9000, 12288),
)
SINK_TOKENS: int = 4
REP_CLEAN_THRESHOLD: float = 0.15

ALPHAS_QUERY: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
ALPHAS_ALL: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
RET_FIXED_K: tuple[int, ...] = (64, 256, 512, 2048)
RET_FRACS: tuple[float, ...] = (0.05, 0.10, 0.25)

ALL_TRACKS: tuple[str, ...] = (
    "1_pure",
    "1_mm",
    "2a_pure",
    "2a_mt_pure",
    "2a_mm",
    "2b_pure",
    "2b_mm",
)
MM_TRACKS: frozenset[str] = frozenset({"1_mm", "2a_mm", "2b_mm"})
FREE_MT_TRACKS: frozenset[str] = frozenset({"2a_mt_pure"})
FREE_TRACKS: frozenset[str] = frozenset({"2a_pure", "2a_mt_pure", "2a_mm"})

ALL_MODEL_KEYS: tuple[str, ...] = (
    "dflash_bal",
    "dflash_smatched",
    "msd_d1",
    "msd_d3",
    "msd_d5",
    "msd_7b",
)

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "dflash_bal": {
        "label": "DFlash-Bal",
        "family": "dflash",
        "layers": 3,
        "target_scale": "3B",
        "target_name": "Qwen/Qwen2.5-VL-3B-Instruct",
        "checkpoint": str(
            WORKSPACE_ROOT
            / "dataset/qwen25vl-3b-depth1-depth3/qwen25vl-3b-dflash-llava68k-h32-depth3-latest/training_state.pt"
        ),
        "config": str(WORKSPACE_ROOT / "configs/dflash_configs/balanced.json"),
    },
    "dflash_smatched": {
        "label": "DFlash-Smatched",
        "family": "dflash",
        "layers": 3,
        "target_scale": "3B",
        "target_name": "Qwen/Qwen2.5-VL-3B-Instruct",
        "checkpoint": str(
            WORKSPACE_ROOT
            / "artifacts/outputs-sparrow-dflash-3b/outputs/phase2/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3-step6372/training_state.pt"
        ),
        "config": str(WORKSPACE_ROOT / "configs/dflash_configs/balanced.json"),
    },
    "msd_d1": {
        "label": "MSD-d1",
        "family": "msd",
        "layers": 1,
        "target_scale": "3B",
        "target_name": "Qwen/Qwen2.5-VL-3B-Instruct",
        "checkpoint": str(
            WORKSPACE_ROOT
            / "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1"
        ),
        "config": str(
            WORKSPACE_ROOT
            / "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1/config.json"
        ),
    },
    "msd_d3": {
        "label": "MSD-d3",
        "family": "msd",
        "layers": 3,
        "target_scale": "3B",
        "target_name": "Qwen/Qwen2.5-VL-3B-Instruct",
        "checkpoint": str(
            WORKSPACE_ROOT
            / "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d3"
        ),
        "config": str(
            WORKSPACE_ROOT
            / "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d3/config.json"
        ),
    },
    "msd_d5": {
        "label": "MSD-d5",
        "family": "msd",
        "layers": 5,
        "target_scale": "3B",
        "target_name": "Qwen/Qwen2.5-VL-3B-Instruct",
        "checkpoint": str(
            WORKSPACE_ROOT
            / "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d5"
        ),
        "config": str(
            WORKSPACE_ROOT
            / "checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d5/config.json"
        ),
    },
    "msd_7b": {
        "label": "MSD-7B",
        "family": "msd",
        "layers": 1,
        "target_scale": "7B",
        "target_name": "Qwen/Qwen2.5-VL-7B-Instruct",
        "checkpoint": str(WORKSPACE_ROOT / "artifacts/MSD-Qwen2.5VL-7B-Instruct"),
        "config": str(WORKSPACE_ROOT / "artifacts/MSD-Qwen2.5VL-7B-Instruct/config.json"),
    },
}

DEFAULT_DATA_DIR = WORKSPACE_ROOT / "dataset" / "text_collapse_20261224"
DEFAULT_RESULTS_DIR = WORKSPACE_ROOT / "results" / "text_collapse_threshold_20261224"


def parse_lengths(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def free_bins_for_track(track: str) -> tuple[tuple[int, int], ...]:
    """Return generation-position bins for a free-running track."""
    return FREE_GEN_BINS_MT if track in FREE_MT_TRACKS else FREE_GEN_BINS


def gen_bin_label(
    anchor_pos: int,
    bins: Sequence[tuple[int, int]] = FREE_GEN_BINS,
) -> str:
    for lo, hi in bins:
        if lo <= anchor_pos < hi:
            return f"{lo}-{hi}"
    last_lo, last_hi = bins[-1]
    return f"{last_lo}-{last_hi}" if anchor_pos >= last_hi else f"0-{bins[0][1]}"


def sample_eval_anchors(
    gen_len: int,
    stride: int,
    max_draft_len: int,
    assistant_spans: Sequence[Sequence[int]] | None = None,
) -> list[tuple[int, int]]:
    """Sample ``(anchor_offset, rem)`` pairs strictly inside assistant turns when spans are given."""
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if max_draft_len <= 0 or gen_len <= 1:
        return []
    pairs: list[tuple[int, int]] = []
    if assistant_spans is None:
        for a in range(0, gen_len - 1, stride):
            rem = min(max_draft_len, gen_len - 1 - a)
            if rem > 0:
                pairs.append((int(a), int(rem)))
        return pairs
    for raw_span in assistant_spans:
        s = max(0, int(raw_span[0]))
        e = min(int(gen_len), int(raw_span[1]))
        if e - s <= 1:
            continue
        for a in range(s, e - 1, stride):
            rem = min(max_draft_len, e - 1 - a)
            if rem > 0:
                pairs.append((int(a), int(rem)))
    return pairs


def ngram_repetition_rate(token_ids: Sequence[int], n: int) -> float:
    """Return fraction of n-grams that are repeated (1 - unique / total)."""
    total = len(token_ids) - n + 1
    if n <= 0 or total <= 0:
        return 0.0
    seen = {tuple(token_ids[i : i + n]) for i in range(total)}
    return float(1.0 - (len(seen) / total))


def windowed_repetition_stats(
    token_ids: Sequence[int], window: int = 256
) -> list[dict[str, Any]]:
    """Compute rep_4 and rep_8 over non-overlapping token windows."""
    n_tok = len(token_ids)
    out: list[dict[str, Any]] = []
    if n_tok == 0:
        return out
    for start in range(0, n_tok, window):
        end = min(n_tok, start + window)
        seg = token_ids[start:end]
        out.append(
            {
                "start": int(start),
                "end": int(end),
                "len": int(len(seg)),
                "rep_4": ngram_repetition_rate(seg, 4),
                "rep_8": ngram_repetition_rate(seg, 8),
            }
        )
    return out


def window_rep_for_pos(window_stats: Sequence[dict[str, Any]], pos: int, key: str = "rep_8") -> float:
    for w in window_stats:
        if int(w["start"]) <= pos < int(w["end"]):
            return float(w[key])
    return float(window_stats[-1][key]) if window_stats else 0.0


def build_1d_position_ids(seq_len: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Return contiguous 1D RoPE position IDs expanded to [3, 1, seq_len]."""
    return (
        torch.arange(int(seq_len), dtype=torch.long, device=device)
        .view(1, 1, -1)
        .expand(3, 1, -1)
        .contiguous()
    )


def build_reset_position_ids(
    all_pos: torch.Tensor,
    old_start: int,
    old_end: int,
    *,
    prompt_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop ``[old_start, old_end)`` and shift trailing positions left to remove the gap.

    Returns ``(keep_prompt_idx, reset_pos)`` where ``keep_prompt_idx`` indexes the
    retained prompt tokens ``[0..old_start) U [old_end..prompt_len)`` and ``reset_pos``
    contains contiguous shifted positions for all retained prompt + trailing tokens.
    """
    if all_pos.ndim != 3 or int(all_pos.shape[0]) != 3:
        raise ValueError(f"Expected all_pos shape [3, 1, S], got {tuple(all_pos.shape)}")
    total_len = int(all_pos.shape[-1])
    if prompt_len is None:
        prompt_len = total_len
    if not (0 <= old_start <= old_end <= prompt_len <= total_len):
        raise ValueError(
            f"Invalid span old=[{old_start}, {old_end}), prompt_len={prompt_len}, total_len={total_len}"
        )
    device = all_pos.device
    keep_prompt_idx = torch.cat(
        (
            torch.arange(0, old_start, dtype=torch.long, device=device),
            torch.arange(old_end, prompt_len, dtype=torch.long, device=device),
        ),
        dim=0,
    )
    if old_end == old_start:
        return keep_prompt_idx, all_pos.clone()

    keep_all_idx = torch.cat(
        (
            keep_prompt_idx,
            torch.arange(prompt_len, total_len, dtype=torch.long, device=device),
        ),
        dim=0,
    )
    kept_pos = all_pos.index_select(-1, keep_all_idx).clone()
    # Compute exact per-axis shift so position at old_end joins immediately after old_start - 1.
    if old_start > 0:
        prev_pos = all_pos[:, :, old_start - 1 : old_start]
        next_pos = all_pos[:, :, old_end : old_end + 1]
        shift = next_pos - (prev_pos + 1)
    else:
        shift = all_pos[:, :, old_end : old_end + 1]
    kept_pos[:, :, old_start:] = kept_pos[:, :, old_start:] - shift
    return keep_prompt_idx, kept_pos


def build_msd_position_plans(
    prompt_len: int,
    keep_pos: torch.Tensor,
    tail_len: int,
    device: torch.device | str = "cpu",
) -> dict[str, tuple[torch.Tensor, torch.Tensor, int]]:
    """Build exact 1D RoPE plans for MSD ``keeppos`` and ``resetpos`` cuts.

    Returns mapping ``{"keeppos": (draft_pos, prefill_pos, gen_pos_base), "resetpos": ...}``.
    """
    kp = keep_pos.to(device=device, dtype=torch.long)
    full_draft_pos = build_1d_position_ids(int(prompt_len) + int(tail_len), device=device)
    keeppos_prefill = kp.view(1, 1, -1).expand(3, 1, -1).contiguous()
    keep_len = int(kp.numel())
    reset_draft_pos = build_1d_position_ids(keep_len + int(tail_len), device=device)
    reset_prefill = reset_draft_pos[..., :keep_len]
    return {
        "keeppos": (full_draft_pos, keeppos_prefill, int(prompt_len)),
        "resetpos": (reset_draft_pos, reset_prefill, keep_len),
    }


def make_keep_subset_indices(
    old_start: int,
    old_end: int,
    prompt_len: int,
    *,
    keep_k: int | None = None,
    keep_frac: float | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select uniform subset of ``[old_start, old_end)``; returns ``(keep_old_idx, keep_all_prompt_idx)``."""
    old_len = max(0, int(old_end) - int(old_start))
    if old_len == 0:
        keep_old = torch.empty(0, dtype=torch.long, device=device)
    else:
        if keep_k is not None:
            k = max(0, min(old_len, int(keep_k)))
        elif keep_frac is not None:
            k = max(0, min(old_len, int(math.ceil(old_len * float(keep_frac)))))
        else:
            k = old_len
        if k == 0:
            keep_old = torch.empty(0, dtype=torch.long, device=device)
        elif k >= old_len:
            keep_old = torch.arange(old_start, old_end, dtype=torch.long, device=device)
        else:
            rel = torch.linspace(0, old_len - 1, steps=k, device=device).round().long()
            keep_old = int(old_start) + torch.unique_consecutive(rel)
            if int(keep_old.numel()) < k:
                # Guarantee exact k via integer stride fallback
                rel_np = np.linspace(0, old_len - 1, num=k, dtype=np.float64).astype(np.int64)
                used: set[int] = set()
                chosen: list[int] = []
                for v in rel_np:
                    vi = int(v)
                    while vi in used and vi < old_len - 1:
                        vi += 1
                    while vi in used and vi > 0:
                        vi -= 1
                    used.add(vi)
                    chosen.append(int(old_start) + vi)
                keep_old = torch.tensor(sorted(chosen), dtype=torch.long, device=device)
    keep_all = torch.cat(
        (
            torch.arange(0, old_start, dtype=torch.long, device=device),
            keep_old,
            torch.arange(old_end, prompt_len, dtype=torch.long, device=device),
        ),
        dim=0,
    )
    return keep_old, keep_all


def summarize_dilution_sink(dil_sink: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-layer dilution/entropy/extra-mask telemetry into flat row fields."""
    if not dil_sink:
        return {
            "p_old_l0": float("nan"),
            "p_old_mean": float("nan"),
            "p_old_last": float("nan"),
            "d_h_old_l0": float("nan"),
            "d_h_old_mean": float("nan"),
            "h_old_l0": float("nan"),
            "h_old_mean": float("nan"),
            "k_eff_old_l0": float("nan"),
            "k_eff_old_mean": float("nan"),
            "max_abs_err": float("nan"),
            "p_sink_l0": float("nan"),
            "p_sink_mean": float("nan"),
            "p_vis400_l0": float("nan"),
            "p_vis400_mean": float("nan"),
            "d_h_vis400_mean": float("nan"),
        }

    def _mean_key(key: str) -> float:
        vals = [float(d[key]) for d in dil_sink if key in d and math.isfinite(float(d[key]))]
        return float(np.mean(vals)) if vals else float("nan")

    errs = [float(d["max_abs_err"]) for d in dil_sink if "max_abs_err" in d and math.isfinite(float(d["max_abs_err"]))]
    return {
        "p_old_l0": float(dil_sink[0].get("p_v_mean", float("nan"))),
        "p_old_mean": _mean_key("p_v_mean"),
        "p_old_last": float(dil_sink[-1].get("p_v_mean", float("nan"))),
        "d_h_old_l0": float(dil_sink[0].get("d_h_mean", float("nan"))),
        "d_h_old_mean": _mean_key("d_h_mean"),
        "h_old_l0": float(dil_sink[0].get("h_old_mean", float("nan"))),
        "h_old_mean": _mean_key("h_old_mean"),
        "k_eff_old_l0": float(dil_sink[0].get("k_eff_old_mean", float("nan"))),
        "k_eff_old_mean": _mean_key("k_eff_old_mean"),
        "max_abs_err": float(max(errs)) if errs else float("nan"),
        "p_sink_l0": float(dil_sink[0].get("p_sink_mean", float("nan"))),
        "p_sink_mean": _mean_key("p_sink_mean"),
        "p_vis400_l0": float(dil_sink[0].get("p_vis400_mean", float("nan"))),
        "p_vis400_mean": _mean_key("p_vis400_mean"),
        "d_h_vis400_mean": _mean_key("d_h_vis400_mean"),
    }


def estimate_effective_threshold(
    lengths: Sequence[int | float],
    rhos: Sequence[float],
    deltas: Sequence[float] | None = None,
    ci_los: Sequence[float] | None = None,
    *,
    rho_thresh: float = 0.85,
    delta_thresh: float = 0.10,
) -> dict[str, Any]:
    """Estimate smallest L crossing rho <= rho_thresh or (delta >= delta_thresh and ci_lo > 0)."""
    pairs = sorted(
        (
            (
                float(L),
                float(r),
                float(deltas[i]) if deltas is not None else float("nan"),
                float(ci_los[i]) if ci_los is not None else float("nan"),
            )
            for i, (L, r) in enumerate(zip(lengths, rhos))
        ),
        key=lambda x: x[0],
    )
    if not pairs:
        return {"k_eff_thresh_rho": None, "k_eff_thresh_dil": None, "k_eff_thresh_any": None}

    k_rho: float | None = None
    for i, (L, r, _d, _cl) in enumerate(pairs):
        if math.isfinite(r) and r <= rho_thresh:
            if i == 0 or not math.isfinite(pairs[i - 1][1]) or pairs[i - 1][1] <= rho_thresh:
                k_rho = L
            else:
                L0, r0 = pairs[i - 1][0], pairs[i - 1][1]
                frac = (r0 - rho_thresh) / max(1e-12, r0 - r)
                k_rho = math.exp(math.log(max(1.0, L0)) + frac * (math.log(max(1.0, L)) - math.log(max(1.0, L0))))
            break

    k_dil: float | None = None
    if deltas is not None:
        for i, (L, _r, d, cl) in enumerate(pairs):
            cond = math.isfinite(d) and d >= delta_thresh and (math.isnan(cl) or cl > 0.0)
            if cond:
                if i == 0 or not math.isfinite(pairs[i - 1][2]) or pairs[i - 1][2] >= delta_thresh:
                    k_dil = L
                else:
                    L0, d0 = pairs[i - 1][0], pairs[i - 1][2]
                    frac = (delta_thresh - d0) / max(1e-12, d - d0)
                    k_dil = math.exp(
                        math.log(max(1.0, L0)) + frac * (math.log(max(1.0, L)) - math.log(max(1.0, L0)))
                    )
                break

    cands = [x for x in (k_rho, k_dil) if x is not None]
    return {
        "k_eff_thresh_rho": (round(k_rho, 1) if k_rho is not None else None),
        "k_eff_thresh_dil": (round(k_dil, 1) if k_dil is not None else None),
        "k_eff_thresh_any": (round(min(cands), 1) if cands else None),
    }


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    reps: int = 2000,
    seed: int = 20261224,
) -> dict[str, float]:
    """Paired bootstrap mean(a - b), 95% CI, and two-sided sign p-value."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    n = int(diff.size)
    if n == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_two_sided": 1.0, "n": 0}
    mean_obs = float(diff.mean())
    if n == 1:
        return {"mean": mean_obs, "ci_lo": mean_obs, "ci_hi": mean_obs, "p_two_sided": 1.0, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(reps), n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    p_pos = float((np.sum(boot <= 0.0) + 1.0) / (len(boot) + 1.0))
    p_neg = float((np.sum(boot >= 0.0) + 1.0) / (len(boot) + 1.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "mean": mean_obs,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_two_sided": p_two,
        "n": n,
    }


def holm_bonferroni(pvals: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted
