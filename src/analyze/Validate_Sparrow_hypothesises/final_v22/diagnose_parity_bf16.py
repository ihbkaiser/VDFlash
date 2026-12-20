"""Target-only BF16 exact-parity root-cause diagnosis on RTX 3090 (no draft ckpts needed)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
GLANCE_ROOT = WORKSPACE_ROOT / "externals" / "GLANCE"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT, GLANCE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from glance.tree import TreeNode, tree_mask as glance_tree_mask
from src.analyze.Validate_Sparrow_hypothesises.glance_tree_adapter import _build_full_position_ids
from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import _crop_cache
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay import _build_prompt_record
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_experiments import _prepare_prompt
from src.analyze.Validate_Sparrow_hypothesises.run_dflash_h21_h31 import _load_records
from src.infer.qwen25vl_dflash_compare import _eos_token_ids, _load_target
from src.train_VLM.fa_backend import apply_attn_implementation, get_vdflash_fa_stats, reset_vdflash_fa_stats


def _clone_dynamic_cache(src: DynamicCache) -> DynamicCache:
    """Deep-clone a DynamicCache onto the same device (compatible with transformers 4.x)."""
    dst = DynamicCache()
    if hasattr(src, "layers") and src.layers:
        for layer_idx, layer in enumerate(src.layers):
            dst.update(layer.keys.clone(), layer.values.clone(), layer_idx)
    else:
        for layer_idx in range(len(src.key_cache)):
            dst.update(
                src.key_cache[layer_idx].clone(),
                src.value_cache[layer_idx].clone(),
                layer_idx,
            )
    return dst


def _aggregate_jsonl_parity(results_dir: Path) -> dict[str, Any]:
    """Aggregate exact_parity and first_divergence across parity.jsonl, f4_b3, f4_b2."""
    out: dict[str, Any] = {}

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0}
        parity_vals = [bool(r["exact_parity"]) for r in rows]
        divs = [
            int(r["first_divergence"]["pos"])
            for r in rows
            if (not r["exact_parity"]) and isinstance(r.get("first_divergence"), dict) and "pos" in r["first_divergence"]
        ]
        return {
            "n": len(rows),
            "n_exact_parity": int(sum(parity_vals)),
            "exact_parity_rate": float(sum(parity_vals) / len(rows)),
            "n_diverged": len(divs),
            "first_div_pos_min": int(min(divs)) if divs else None,
            "first_div_pos_median": float(np.median(divs)) if divs else None,
            "first_div_pos_max": int(max(divs)) if divs else None,
        }

    # parity.jsonl (Wave 0 Q2)
    p_rows = [json.loads(l) for l in (results_dir / "parity.jsonl").read_text().splitlines() if l.strip()]
    p_spec = [r for r in p_rows if not str(r.get("arm", "")).startswith("AR")]
    out["wave0_q2_parity"] = {
        "overall": _summarize(p_spec),
        "by_budget": {
            str(b): _summarize([r for r in p_spec if int(r["budget"]) == b])
            for b in sorted({int(r["budget"]) for r in p_spec})
        },
        "by_arm": {
            a: _summarize([r for r in p_spec if r["arm"] == a])
            for a in sorted({str(r["arm"]) for r in p_spec})
        },
    }

    # f4_b3_profile.jsonl (180 spec rows)
    b3_rows = [json.loads(l) for l in (results_dir / "f4_b3_profile.jsonl").read_text().splitlines() if l.strip()]
    b3_spec = [r for r in b3_rows if r.get("arm") != "AR"]
    out["f4_b3_g63_25k"] = {
        "overall": _summarize(b3_spec),
        "by_arm": {
            a: _summarize([r for r in b3_spec if r["arm"] == a])
            for a in sorted({str(r["arm"]) for r in b3_spec})
        },
    }

    # f4_b2_tree.jsonl (100 rows: linear, G30, G63)
    b2_rows = [json.loads(l) for l in (results_dir / "f4_b2_tree.jsonl").read_text().splitlines() if l.strip()]
    out["f4_b2_tree_25k"] = {
        "overall": _summarize(b2_rows),
        "by_mode": {
            m: _summarize([r for r in b2_rows if r["mode"] == m])
            for m in sorted({str(r["mode"]) for r in b2_rows})
        },
        "by_model_mode_vis": {
            f"{m}|{md}|{vc}": _summarize(
                [r for r in b2_rows if r["model"] == m and r["mode"] == md and r["vis_cond"] == vc]
            )
            for (m, md, vc) in sorted({(r["model"], r["mode"], r["vis_cond"]) for r in b2_rows})
        },
    }

    # Check shared first-divergence positions across linear vs G30 vs G63 for the same sample_id
    shared_by_sample: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in b2_rows + b3_spec:
        if r.get("exact_parity") or not isinstance(r.get("first_divergence"), dict):
            continue
        if r.get("repeat", 0) != 0:
            continue
        sid = str(r["sample_id"])
        lbl = f"{r.get('model', 'DFlash-Smatched')}_{r.get('mode', 'G63')}_{r.get('vis_cond', r.get('arm'))}"
        fd = r["first_divergence"]
        shared_by_sample.setdefault(sid, {}).setdefault(str(fd.get("pos")), []).append(
            {"label": lbl, "ar_tok": fd.get("ar_tok"), "spec_tok": fd.get("spec_tok")}
        )
    shared_examples = []
    for sid, pos_map in sorted(shared_by_sample.items()):
        for pos_s, items in sorted(pos_map.items(), key=lambda kv: -len(kv[1])):
            if len(items) >= 2:
                shared_examples.append(
                    {
                        "sample_id": sid,
                        "pos": int(pos_s),
                        "n_arms_same_pos": len(items),
                        "ar_tok": items[0]["ar_tok"],
                        "spec_toks": sorted({it["spec_tok"] for it in items}),
                        "arms": [it["label"] for it in items],
                    }
                )
    out["shared_first_div_positions_rep0"] = shared_examples[:20]

    # Check determinism across repeats 0, 1, 2 in f4_b3
    rep_consistent = 0
    rep_total = 0
    groups: dict[tuple[str, str], list[Any]] = {}
    for r in b3_spec:
        groups.setdefault((str(r["sample_id"]), str(r["arm"])), []).append(
            (bool(r["exact_parity"]), r.get("first_divergence"))
        )
    for vals in groups.values():
        rep_total += 1
        if all(v == vals[0] for v in vals):
            rep_consistent += 1
    out["f4_b3_repeat_determinism"] = {
        "consistent_groups": rep_consistent,
        "total_groups": rep_total,
        "rate": float(rep_consistent / max(1, rep_total)),
    }
    return out


def _build_synthetic_tree_nodes(root_next_tok: int, dummy_toks: list[int], budget: int = 63) -> list[TreeNode]:
    """Build a valid 63-node GLANCE tree (depth 1..5, branch up to 12) matching glance_tree_adapter."""
    nodes: list[TreeNode] = []
    # 12 depth-1 nodes; node 0 is root_next_tok so we can also test depth-2 child prediction
    d1_count = 12
    idx_tok = 0
    for i in range(d1_count):
        tok = root_next_tok if i == 0 else dummy_toks[idx_tok % len(dummy_toks)]
        idx_tok += 1
        nodes.append(TreeNode(token=int(tok), depth=1, parent=-1, rank=i))
    # 24 depth-2 nodes attached to first 6 depth-1 nodes (4 each)
    for p in range(6):
        for c in range(4):
            tok = dummy_toks[idx_tok % len(dummy_toks)]
            idx_tok += 1
            nodes.append(TreeNode(token=int(tok), depth=2, parent=p, rank=c))
    # Remaining 27 nodes at depths 3, 4, 5
    parents_d2 = list(range(d1_count, d1_count + 9))
    for i in range(15):
        tok = dummy_toks[idx_tok % len(dummy_toks)]
        idx_tok += 1
        nodes.append(TreeNode(token=int(tok), depth=3, parent=parents_d2[i % len(parents_d2)], rank=i % 4))
    parents_d3 = list(range(len(nodes) - 15, len(nodes) - 7))
    for i in range(8):
        tok = dummy_toks[idx_tok % len(dummy_toks)]
        idx_tok += 1
        nodes.append(TreeNode(token=int(tok), depth=4, parent=parents_d3[i % len(parents_d3)], rank=i % 4))
    parents_d4 = list(range(len(nodes) - 8, len(nodes) - 4))
    for i in range(budget - len(nodes)):
        tok = dummy_toks[idx_tok % len(dummy_toks)]
        idx_tok += 1
        nodes.append(TreeNode(token=int(tok), depth=5, parent=parents_d4[i % len(parents_d4)], rank=i % 4))
    assert len(nodes) == budget
    return nodes


def _set_target_attn(target: Any, name: str) -> None:
    target.config._attn_implementation = name
    for m in target.modules():
        if hasattr(m, "config") and hasattr(m.config, "_attn_implementation"):
            m.config._attn_implementation = name


@torch.inference_mode()
def _run_ar_with_margins(
    target: Any,
    prompt_obj: Any,
    max_new_tokens: int,
    stop_ids: set[int],
    device: torch.device,
) -> tuple[list[int], list[dict[str, Any]], DynamicCache, torch.Tensor]:
    inp = prompt_obj.inputs["input_ids"].to(device)
    pl = int(inp.shape[1])
    pos = prompt_obj.position_ids.to(device)
    full_pos = _build_full_position_ids(pos, pl, pl + max_new_tokens + 80, device)

    t_cache = DynamicCache()
    prefill_kwargs = dict(prompt_obj.target_kwargs or {})
    prefill_kwargs.update(
        {
            "input_ids": inp,
            "position_ids": full_pos[..., :pl],
            "past_key_values": t_cache,
            "use_cache": True,
            "logits_to_keep": 1,
        }
    )
    out = target(**prefill_kwargs)
    ar_toks: list[int] = []
    pos_stats: list[dict[str, Any]] = []

    for step in range(max_new_tokens):
        logits = out.logits[0, -1].float()
        top2_v, top2_i = torch.topk(logits, k=2)
        tok = int(top2_i[0].item())
        ar_toks.append(tok)
        pos_stats.append(
            {
                "pos": step,
                "ar_tok": tok,
                "top1_logit": float(top2_v[0].item()),
                "top2_tok": int(top2_i[1].item()),
                "top2_logit": float(top2_v[1].item()),
                "margin": float((top2_v[0] - top2_v[1]).item()),
            }
        )
        if tok in stop_ids or step + 1 == max_new_tokens:
            break
        cur = pl + step
        out = target(
            input_ids=torch.tensor([[tok]], dtype=torch.long, device=device),
            position_ids=full_pos[..., cur : cur + 1],
            past_key_values=t_cache,
            cache_position=torch.tensor([cur], dtype=torch.long, device=device),
            use_cache=True,
        )
    return ar_toks, pos_stats, t_cache, full_pos


@torch.inference_mode()
def _compare_paths_at_pos(
    *,
    target: Any,
    tokenizer: Any,
    base_cache_at_pos: DynamicCache,
    full_pos: torch.Tensor,
    pl: int,
    ar_toks: list[int],
    pos: int,
    recorded_ar_tok: int,
    recorded_spec_tok: int,
    device: torch.device,
    dtype: torch.dtype,
    test_depth2_child: bool = True,
) -> dict[str, Any]:
    """Compare q=1 vdflash_fa vs tree q=64 vdflash_fa vs tree q=64 sdpa vs linear q=16 vdflash_fa."""
    assert pos >= 1
    start = pl + pos - 1  # cache length before feeding ar_toks[pos - 1]
    assert base_cache_at_pos.get_seq_length() == start
    root_tok = int(ar_toks[pos - 1])
    next_tok = int(ar_toks[pos])

    dummy_toks = [100 + i for i in range(64)]
    nodes = _build_synthetic_tree_nodes(next_tok, dummy_toks, budget=63)
    node_toks = torch.tensor([n.token for n in nodes], dtype=torch.long, device=device)
    node_depths = torch.tensor([n.depth for n in nodes], dtype=torch.long, device=device)
    v_ids_tree = torch.cat([torch.tensor([[root_tok]], dtype=torch.long, device=device), node_toks.unsqueeze(0)], dim=1)
    v_pos_tree = torch.cat([full_pos[..., start : start + 1], full_pos.index_select(-1, start + node_depths)], dim=-1)
    t_mask = glance_tree_mask(start, nodes, device, dtype)

    # 1) AR q=1 vdflash_fa
    _set_target_attn(target, "vdflash_fa")
    reset_vdflash_fa_stats()
    c1 = _clone_dynamic_cache(base_cache_at_pos)
    out_ar = target(
        input_ids=torch.tensor([[root_tok]], dtype=torch.long, device=device),
        position_ids=full_pos[..., start : start + 1],
        past_key_values=c1,
        cache_position=torch.tensor([start], dtype=torch.long, device=device),
        use_cache=True,
    )
    l_ar = out_ar.logits[0, 0].float()
    fa_ar = get_vdflash_fa_stats()
    del c1

    top2_v, top2_i = torch.topk(l_ar, k=2)
    ar_top1 = int(top2_i[0].item())
    ar_top2 = int(top2_i[1].item())
    spec_gap = float((l_ar[ar_top1] - l_ar[recorded_spec_tok]).item())
    spec_rank = int((l_ar > l_ar[recorded_spec_tok]).sum().item())

    def _summarize_cmp(name: str, l_path: torch.Tensor, fa_st: dict[str, int]) -> dict[str, Any]:
        diff = (l_path - l_ar).abs()
        p_top1 = int(l_path.argmax().item())
        return {
            "path": name,
            "path_top1_id": p_top1,
            "path_top1_str": tokenizer.decode([p_top1]),
            "matches_ar": bool(p_top1 == ar_top1),
            "matches_recorded_spec_tok": bool(p_top1 == recorded_spec_tok),
            "max_abs_logit_diff": float(diff.max().item()),
            "mean_abs_logit_diff": float(diff.mean().item()),
            "logit_diff_at_ar_top1": float((l_path[ar_top1] - l_ar[ar_top1]).item()),
            "logit_diff_at_spec_tok": float((l_path[recorded_spec_tok] - l_ar[recorded_spec_tok]).item()),
            "path_margin_ar_minus_spec": float((l_path[ar_top1] - l_path[recorded_spec_tok]).item()),
            "fa_stats": fa_st,
        }

    # 2) Tree q=64 vdflash_fa
    _set_target_attn(target, "vdflash_fa")
    reset_vdflash_fa_stats()
    c2 = _clone_dynamic_cache(base_cache_at_pos)
    out_t_fa = target(
        input_ids=v_ids_tree,
        position_ids=v_pos_tree,
        attention_mask=t_mask,
        past_key_values=c2,
        cache_position=torch.arange(start, start + 64, device=device),
        use_cache=True,
    )
    l_t_fa = out_t_fa.logits[0, 0].float()
    fa_t_fa = get_vdflash_fa_stats()
    del c2

    # 3) Tree q=64 sdpa (no split-KV)
    _set_target_attn(target, "sdpa")
    reset_vdflash_fa_stats()
    c3 = _clone_dynamic_cache(base_cache_at_pos)
    out_t_sdpa = target(
        input_ids=v_ids_tree,
        position_ids=v_pos_tree,
        attention_mask=t_mask,
        past_key_values=c3,
        cache_position=torch.arange(start, start + 64, device=device),
        use_cache=True,
    )
    l_t_sdpa = out_t_sdpa.logits[0, 0].float()
    fa_t_sdpa = get_vdflash_fa_stats()
    del c3

    # 4) Linear q=16 vdflash_fa (split_kv_linear, no 4D tree mask)
    _set_target_attn(target, "vdflash_fa")
    reset_vdflash_fa_stats()
    c4 = _clone_dynamic_cache(base_cache_at_pos)
    lin_ids = torch.cat([torch.tensor([[root_tok]], dtype=torch.long, device=device), node_toks[:15].unsqueeze(0)], dim=1)
    out_lin = target(
        input_ids=lin_ids,
        position_ids=full_pos[..., start : start + 16],
        past_key_values=c4,
        cache_position=torch.arange(start, start + 16, device=device),
        use_cache=True,
    )
    l_lin = out_lin.logits[0, 0].float()
    fa_lin = get_vdflash_fa_stats()
    del c4

    # 5) Check tree_q64_vdflash_fa vs tree_q64_sdpa directly (isolates split-KV kernel vs SDPA)
    diff_fa_vs_sdpa = (l_t_fa - l_t_sdpa).abs()

    res: dict[str, Any] = {
        "pos": pos,
        "cache_len_before_query": start,
        "ar_matches_recorded": bool(ar_top1 == recorded_ar_tok),
        "recorded_ar_tok": recorded_ar_tok,
        "recorded_spec_tok": recorded_spec_tok,
        "recorded_spec_str": tokenizer.decode([recorded_spec_tok]),
        "ar_top1_id": ar_top1,
        "ar_top1_str": tokenizer.decode([ar_top1]),
        "ar_top2_id": ar_top2,
        "ar_top2_str": tokenizer.decode([ar_top2]),
        "ar_margin_top1_top2": float((top2_v[0] - top2_v[1]).item()),
        "spec_tok_rank_in_ar": spec_rank,
        "spec_tok_gap_in_ar": spec_gap,
        "ar_fa_stats": fa_ar,
        "comparisons_vs_ar_q1": {
            "tree_q64_vdflash_fa": _summarize_cmp("tree_q64_vdflash_fa", l_t_fa, fa_t_fa),
            "tree_q64_sdpa": _summarize_cmp("tree_q64_sdpa", l_t_sdpa, fa_t_sdpa),
            "linear_q16_vdflash_fa": _summarize_cmp("linear_q16_vdflash_fa", l_lin, fa_lin),
        },
        "tree_fa_vs_tree_sdpa": {
            "max_abs_logit_diff": float(diff_fa_vs_sdpa.max().item()),
            "mean_abs_logit_diff": float(diff_fa_vs_sdpa.mean().item()),
            "top1_agree": bool(int(l_t_fa.argmax().item()) == int(l_t_sdpa.argmax().item())),
        },
    }

    # Optional: test depth-1 child node (index 1 in v_ids_tree, which has parent=0 root) predicting pos+1
    if test_depth2_child and pos + 1 < len(ar_toks):
        c5 = _clone_dynamic_cache(base_cache_at_pos)
        _set_target_attn(target, "vdflash_fa")
        _ = target(
            input_ids=torch.tensor([[root_tok, next_tok]], dtype=torch.long, device=device),
            position_ids=full_pos[..., start : start + 2],
            past_key_values=c5,
            cache_position=torch.tensor([start, start + 1], dtype=torch.long, device=device),
            use_cache=True,
        )
        del c5
        # Directly compare tree node 1 (which sits at depth=1, parent=-1 -> root) predicting ar_toks[pos+1]
        l_child_fa = out_t_fa.logits[0, 1].float()
        l_child_sdpa = out_t_sdpa.logits[0, 1].float()
        diff_child = (l_child_fa - l_child_sdpa).abs()
        res["depth1_node_fa_vs_sdpa"] = {
            "max_abs_logit_diff": float(diff_child.max().item()),
            "mean_abs_logit_diff": float(diff_child.mean().item()),
            "top1_agree": bool(int(l_child_fa.argmax().item()) == int(l_child_sdpa.argmax().item())),
        }

    _set_target_attn(target, "vdflash_fa")
    return res


def main() -> None:
    results_dir = WORKSPACE_ROOT / "results" / "final_v22_r5"
    out_path = results_dir / "parity_bf16_diagnosis.json"
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    print("[1/3] Aggregating exact_parity across R5 JSONLs...", flush=True)
    agg = _aggregate_jsonl_parity(results_dir)
    print(json.dumps({k: agg[k] for k in ("wave0_q2_parity", "f4_b3_g63_25k", "f4_b2_tree_25k", "f4_b3_repeat_determinism")}, indent=2), flush=True)

    print("[2/3] Loading Qwen/Qwen2.5-VL-3B-Instruct (BF16, vdflash_fa) on cuda:0...", flush=True)
    processor, target, _ = _load_target(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        device=device,
        dtype=dtype,
        attention="sdpa",
        device_map="cuda:0",
    )
    resolved_attn = apply_attn_implementation(target, "vdflash_fa")
    stop_ids = _eos_token_ids(processor, target)
    tokenizer = processor.tokenizer

    all_recs = _load_records(
        WORKSPACE_ROOT / "dataset/VideoDetailCaption/test.jsonl",
        WORKSPACE_ROOT / "dataset/VideoDetailCaption",
        WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/calibration/calibration.jsonl",
        "vdc",
    )
    by_id = {str(r["sample_id"]): r for r in all_recs}

    test_cases = [
        ("v_4KMG6lEDSIM", 25000, [(55, 323, 11), (112, 44855, 48177), (116, 6430, 17716)]),
        ("v_4KMG6lEDSIM", 3000, [(32, 36859, 8741)]),
        ("v_4VdS1eN3dv4", 25000, [(16, 16634, 22570), (29, 16359, 1632)]),
    ]

    print("[3/3] Running path-by-path BF16 logit comparison at recorded divergence positions...", flush=True)
    case_reports: list[dict[str, Any]] = []
    for sid, budget, targets in test_cases:
        prompt_obj, _, _, _ = _prepare_prompt(
            processor=processor,
            target=target,
            sample=_build_prompt_record(by_id[sid]),
            video_root=str(WORKSPACE_ROOT / "dataset/VideoDetailCaption"),
            device=device,
            target_visual_tokens=budget,
            allow_out_of_tolerance=False,
            video_reader="decord",
        )
        pl = int(prompt_obj.inputs["input_ids"].shape[1])
        ar_toks, pos_stats, full_cache, full_pos = _run_ar_with_margins(
            target, prompt_obj, max_new_tokens=256, stop_ids=stop_ids, device=device
        )
        margins = np.array([s["margin"] for s in pos_stats], dtype=np.float64)
        margin_summary = {
            "n_tokens": len(ar_toks),
            "n_margin_lt_0_01": int((margins < 0.01).sum()),
            "n_margin_lt_0_05": int((margins < 0.05).sum()),
            "n_margin_lt_0_10": int((margins < 0.10).sum()),
            "n_margin_lt_0_25": int((margins < 0.25).sum()),
            "margin_min": float(margins.min()),
            "margin_p05": float(np.quantile(margins, 0.05)),
            "margin_median": float(np.median(margins)),
        }
        print(f"  Case {sid} b={budget} pl={pl}: n={len(ar_toks)} margins<0.05={margin_summary['n_margin_lt_0_05']} <0.10={margin_summary['n_margin_lt_0_10']}", flush=True)

        pos_reports = []
        for pos, rec_ar, rec_spec in targets:
            if pos >= len(ar_toks):
                pos_reports.append({"pos": pos, "skipped": "beyond_ar_len"})
                continue
            cache_at_pos = _clone_dynamic_cache(full_cache)
            _crop_cache(cache_at_pos, pl + pos - 1)
            rep = _compare_paths_at_pos(
                target=target,
                tokenizer=tokenizer,
                base_cache_at_pos=cache_at_pos,
                full_pos=full_pos,
                pl=pl,
                ar_toks=ar_toks,
                pos=pos,
                recorded_ar_tok=rec_ar,
                recorded_spec_tok=rec_spec,
                device=device,
                dtype=dtype,
            )
            del cache_at_pos
            pos_reports.append(rep)
            print(
                f"    pos={pos} ar_ok={rep['ar_matches_recorded']} margin={rep['ar_margin_top1_top2']:.4f} "
                f"spec_gap={rep['spec_tok_gap_in_ar']:.4f} spec_rank={rep['spec_tok_rank_in_ar']} "
                f"| tree_fa_diff={rep['comparisons_vs_ar_q1']['tree_q64_vdflash_fa']['max_abs_logit_diff']:.4f} "
                f"tree_sdpa_diff={rep['comparisons_vs_ar_q1']['tree_q64_sdpa']['max_abs_logit_diff']:.4f} "
                f"lin_fa_diff={rep['comparisons_vs_ar_q1']['linear_q16_vdflash_fa']['max_abs_logit_diff']:.4f} "
                f"| fa_vs_sdpa_max={rep['tree_fa_vs_tree_sdpa']['max_abs_logit_diff']:.4f}",
                flush=True,
            )
        del full_cache
        torch.cuda.empty_cache()
        case_reports.append(
            {
                "sample_id": sid,
                "budget": budget,
                "prompt_len": pl,
                "margin_summary": margin_summary,
                "positions": pos_reports,
            }
        )

    # Verdict classification
    all_pos = [p for c in case_reports for p in c["positions"] if "comparisons_vs_ar_q1" in p]
    max_fa_vs_sdpa = max(p["tree_fa_vs_tree_sdpa"]["max_abs_logit_diff"] for p in all_pos)
    max_tree_fa_vs_ar = max(p["comparisons_vs_ar_q1"]["tree_q64_vdflash_fa"]["max_abs_logit_diff"] for p in all_pos)
    max_tree_sdpa_vs_ar = max(p["comparisons_vs_ar_q1"]["tree_q64_sdpa"]["max_abs_logit_diff"] for p in all_pos)
    max_lin_fa_vs_ar = max(p["comparisons_vs_ar_q1"]["linear_q16_vdflash_fa"]["max_abs_logit_diff"] for p in all_pos)
    max_spec_gap = max(p["spec_tok_gap_in_ar"] for p in all_pos)
    n_flipped_to_spec = sum(
        1
        for p in all_pos
        if any(v["matches_recorded_spec_tok"] for v in p["comparisons_vs_ar_q1"].values())
    )
    n_near_tie = sum(1 for p in all_pos if p["ar_margin_top1_top2"] < 0.25)

    verdict = {
        "max_fa_vs_sdpa_logit_diff": max_fa_vs_sdpa,
        "max_tree_fa_vs_ar_logit_diff": max_tree_fa_vs_ar,
        "max_tree_sdpa_vs_ar_logit_diff": max_tree_sdpa_vs_ar,
        "max_linear_fa_vs_ar_logit_diff": max_lin_fa_vs_ar,
        "max_spec_gap_at_recorded_div": max_spec_gap,
        "n_positions_tested": len(all_pos),
        "n_positions_near_tie_lt_0_25": n_near_tie,
        "n_positions_reproduced_recorded_spec_tok": n_flipped_to_spec,
        "likely_mask_or_rope_bug": bool(max_fa_vs_sdpa > 0.5 or max_tree_fa_vs_ar > 0.5),
    }

    payload = {
        "resolved_attn": resolved_attn,
        "dtype": "bfloat16",
        "device": "cuda:0 (RTX 3090)",
        "target_model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "jsonl_aggregation": agg,
        "case_diagnostics": case_reports,
        "verdict": verdict,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")
    print("VERDICT:", json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
