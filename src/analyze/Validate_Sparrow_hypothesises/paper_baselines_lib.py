"""Shared baseline inference helpers for Track 1 (Qwen2.5-VL-3B-Instruct).

Implements faithful paper-comparison runners cleanly on top of the repository's
``vdflash_fa`` Split-KV FlashAttention target runtime and official upstream
codebases/checkpoints:

1. **GLANCE** (`externals/GLANCE/glance/tree.py`): Best-first budget tree
   ``build_budget_tree``, ``tree_mask``, and ``children_of`` over 1-pass DFlash
   block drafts (full-context ``F0`` and Visual-10% distilled checkpoints).
2. **MSD + MSD-Cut + SpecVLM-Pruning**: KV-cached ``MSDDraftModel`` with
   EAGLE-2 best-first tree drafting (`depth=5, top_k=10, total_tokens=60`) and
   exact ``SpecVLM`` two-stage pruning (``drop_visual_tokens_specvlm``,
   ``drop_rate=0.9, percentage=0.4``).
3. **ViSpec-3B** (`externals/ViSpec`): Official ``SpecModel`` wrapped with
   non-semantic runtime patches so it scales up to 25K visual context without
   dense mask OOM or static 4K/8K table limits.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from transformers import DynamicCache

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
GLANCE_ROOT = WORKSPACE_ROOT / "externals" / "GLANCE"
SPECVLM_ROOT = WORKSPACE_ROOT / "externals" / "SpecVLM"
VISPEC_ROOT = WORKSPACE_ROOT / "externals" / "ViSpec"

for _extra in (WORKSPACE_ROOT, SPECFORGE_ROOT, GLANCE_ROOT):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from glance.tree import build_budget_tree, children_of, tree_mask as glance_tree_mask
from specforge.algorithms.common.dflash_self_distill import build_visual_context_keep_mask
from specforge.modeling.draft.dflash import extract_context_feature
from specforge.modeling.draft.msd import MSDConfig, MSDDraftModel, _rotate_half
from src.infer.qwen25vl_ddtree import compact_dynamic_cache
from src.train_VLM.evaluate_visual10_selfdistill import _sync
from src.train_VLM.fa_backend import apply_attn_implementation


def _normalize_text_suffix_attentions(
    attentions: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """Head-average each layer's suffix attention weights on CPU before SpecVLM scoring.

    ``convert_attention_to_score`` averages across heads first, so keeping
    ``[1, 1, q_suffix, kv_len]`` on CPU produces the identical visual scores
    while keeping peak GPU memory minimal at long contexts (13K-25K).
    """

    return tuple(att.mean(dim=1, keepdim=True).detach().cpu() for att in attentions)


def _convert_attention_to_visual_scores(
    attentions: Sequence[torch.Tensor],
    input_ids: torch.Tensor,
    visual_token_id: int,
) -> torch.Tensor:
    """Exact pure-PyTorch equivalent of SpecVLM ``convert_attention_to_score``.

    Averages attention probabilities across layers, heads, and query suffix tokens
    to obtain one importance score per visual placeholder token.
    """

    visual_positions = torch.nonzero(input_ids[0] == int(visual_token_id), as_tuple=False).flatten()
    if int(visual_positions.numel()) == 0 or not attentions:
        return torch.empty(0, dtype=torch.float32)

    seq_len_k = int(attentions[0].shape[-1])
    total = torch.zeros(seq_len_k, dtype=torch.float32)
    for layer_att in attentions:
        # layer_att: [1, H, Q, K] or [1, 1, Q, K]
        per_key = layer_att.detach().float().mean(dim=(0, 1, 2)).cpu()
        total += per_key
    avg_att = total / float(len(attentions))
    return avg_att[visual_positions.cpu()]


def select_specvlm_keep_mask(
    *,
    input_ids: torch.Tensor,
    attentions: Sequence[torch.Tensor],
    visual_token_id: int,
    drop_rate: float = 0.9,
    percentage: float = 0.4,
) -> torch.Tensor:
    """Compute SpecVLM Stage-I + Stage-II retained mask over ``input_ids``.

    Implements the exact algorithm from
    ``externals/SpecVLM/utils/utils.py::drop_visual_tokens_specvlm`` with
    ``percentage=0.4`` and ``drop_rate=0.9`` (cumulative attention mass threshold
    capped by ``floor(n_vis * (1 - drop_rate))``, then uniform fill from the
    remaining visual positions) without importing SpecVLM's conflicting
    ``datasets``/old-transformers model modules.
    """

    visual_mask = input_ids[0] == int(visual_token_id)
    visual_positions = torch.nonzero(visual_mask, as_tuple=False).flatten()
    n_image_tokens = int(visual_positions.numel())
    keep_mask = (~visual_mask).unsqueeze(0).clone()
    if n_image_tokens == 0:
        return keep_mask

    tokens_to_keep = int(n_image_tokens * (1.0 - float(drop_rate)) + 1e-9)
    if tokens_to_keep <= 0:
        return keep_mask

    scores = _convert_attention_to_visual_scores(attentions, input_ids, int(visual_token_id))
    sorted_scores, attention_sorted = torch.sort(scores, descending=True)
    target_sum = scores.sum() * float(percentage)
    cum_scores = torch.cumsum(sorted_scores, dim=0)
    hits = torch.nonzero(cum_scores >= target_sum, as_tuple=False).flatten()
    attention_tokens = int(hits[0].item()) + 1 if int(hits.numel()) > 0 else n_image_tokens
    if attention_tokens > tokens_to_keep:
        attention_tokens = tokens_to_keep
        uniform_tokens = 0
    else:
        uniform_tokens = tokens_to_keep - attention_tokens

    attention_indices = attention_sorted[:attention_tokens]
    if uniform_tokens > 0:
        available_mask = torch.ones(n_image_tokens, dtype=torch.bool)
        available_mask[attention_indices] = False
        available_positions = torch.nonzero(available_mask, as_tuple=False).flatten()
        uniform_pos = torch.linspace(0, len(available_positions) - 1, uniform_tokens, dtype=torch.long)
        uniform_indices = available_positions[uniform_pos]
        keep_indices = torch.cat([attention_indices, uniform_indices], dim=0)
    else:
        keep_indices = attention_indices

    keep_indices, _ = torch.sort(keep_indices)
    kept_vis_pos = visual_positions[keep_indices.to(device=input_ids.device, dtype=torch.long)]
    keep_mask[0, kept_vis_pos] = True
    return keep_mask


from contextlib import contextmanager


@contextmanager
def capture_first_last_hidden(target: torch.nn.Module):
    """Capture only input embeddings (layer-0 input) and final norm output.

    Avoids materializing all 28 intermediate layer hidden states (~2.9 GB at 14K
    tokens on 7B) during prefill when only ``hidden_states[0]`` and
    ``hidden_states[-1]`` are needed by MSD/SpecVLM.
    """

    lm = getattr(getattr(target, "model", None), "language_model", None)
    if lm is None or not hasattr(lm, "layers") or not hasattr(lm, "norm"):
        yield None
        return

    buf: dict[str, torch.Tensor] = {}
    h0 = lm.layers[0].register_forward_pre_hook(
        lambda _mod, args: buf.__setitem__("first", args[0].detach())
    )
    h_last = lm.norm.register_forward_hook(
        lambda _mod, _inp, output: buf.__setitem__("last", output.detach())
    )
    try:
        yield buf
    finally:
        h0.remove()
        h_last.remove()


def run_two_stage_prefill_for_specvlm(
    *,
    target: torch.nn.Module,
    input_ids: torch.Tensor,
    all_pos: torch.Tensor,
    media: dict[str, Any],
    visual_ids: Sequence[int],
    attn_impl: str,
    drop_rate: float = 0.9,
    percentage: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, DynamicCache, float, float]:
    """Run SpecVLM two-stage target prefill (fast FA vision prefix + eager suffix attn).

    Stage 1 processes ``input_ids[:, :last_vis + 1]`` under ``attn_impl``
    (``vdflash_fa``).  Stage 2 processes the short text suffix under
    ``eager`` solely to obtain the exact suffix-to-visual attention weights
    expected by ``drop_visual_tokens_specvlm``, then restores ``attn_impl``.
    """

    prompt_len = int(input_ids.shape[1])
    device = input_ids.device
    visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for vid in visual_ids:
        visual_mask |= input_ids == int(vid)
    vis_pos = torch.nonzero(visual_mask[0], as_tuple=False).flatten()
    if int(vis_pos.numel()) == 0:
        raise ValueError("SpecVLM prefill requires at least one visual token")
    last_vis_idx = int(vis_pos[-1].item())

    t_cache = DynamicCache()
    _sync(device)
    prefill_t0 = time.perf_counter()

    # Pass 1: vision prefix + frames under vdflash_fa (hook avoids storing 28 intermediate layers)
    with capture_first_last_hidden(target) as hbuf1:
        out1 = target(
            input_ids=input_ids[:, : last_vis_idx + 1],
            position_ids=all_pos[..., : last_vis_idx + 1],
            past_key_values=t_cache,
            cache_position=torch.arange(0, last_vis_idx + 1, device=device),
            use_cache=True,
            logits_to_keep=1,
            output_hidden_states=(hbuf1 is None),
            **media,
        )
        h1_first = hbuf1["first"] if hbuf1 is not None else out1.hidden_states[0]
        h1_last = hbuf1["last"] if hbuf1 is not None else out1.hidden_states[-1]
        del out1

    # Pass 2: short text suffix under eager to record suffix attentions
    suffix_ids = input_ids[:, last_vis_idx + 1 :]
    suffix_pos = all_pos[..., last_vis_idx + 1 : prompt_len]
    apply_attn_implementation(target, "eager")
    try:
        out2 = target(
            input_ids=suffix_ids,
            position_ids=suffix_pos,
            past_key_values=t_cache,
            cache_position=torch.arange(last_vis_idx + 1, prompt_len, device=device),
            use_cache=True,
            logits_to_keep=1,
            output_hidden_states=True,
            output_attentions=True,
        )
    finally:
        apply_attn_implementation(target, attn_impl)

    _sync(device)
    prefill_s = time.perf_counter() - prefill_t0

    _sync(device)
    sel_t0 = time.perf_counter()
    vis_token_id = int(getattr(getattr(target, "config", None), "video_token_id", visual_ids[0]))
    keep_mask = select_specvlm_keep_mask(
        input_ids=input_ids,
        attentions=out2.attentions,
        visual_token_id=vis_token_id,
        drop_rate=drop_rate,
        percentage=percentage,
    )
    _sync(device)
    sel_s = time.perf_counter() - sel_t0

    last_hidden = torch.cat([h1_last, out2.hidden_states[-1]], dim=1)
    emb_hidden = torch.cat([h1_first, out2.hidden_states[0]], dim=1)
    anchor = out2.logits[:, -1:, :].argmax(dim=-1)
    del out2
    torch.cuda.empty_cache()
    return anchor, last_hidden, emb_hidden, keep_mask, t_cache, prefill_s, sel_s


def run_glance_tree_variant(
    *,
    target: torch.nn.Module,
    draft: torch.nn.Module,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    media: dict[str, Any],
    visual_ids: Sequence[int],
    stop_ids: Sequence[int],
    max_new_tokens: int,
    device: torch.device,
    tree_budget: int,
    branch_k: int = 12,
    visual_retention: float | None = None,
) -> dict[str, Any]:
    """Run GLANCE best-first budget tree on a DFlash drafter + vdflash_fa target.

    Calls upstream ``externals/GLANCE/glance/tree.py`` (``build_budget_tree``,
    ``tree_mask``, ``children_of``) directly on the draft logits produced by
    ``draft`` at each round.  When ``visual_retention is None``, all visual
    tokens are passed to the draft model (full-context GLANCE baseline).
    """

    prompt_len = int(input_ids.shape[1])
    max_len = prompt_len + max_new_tokens
    block_size = int(draft.block_size)
    starts = position_ids[:, :, -1:] + 1
    offsets = torch.arange(max_new_tokens + block_size + tree_budget + 8, device=device).view(1, 1, -1)
    all_pos = torch.cat([position_ids, starts + offsets], dim=-1)

    t_cache = DynamicCache()
    d_cache = DynamicCache()
    target_embed = target.get_input_embeddings()
    lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()
    stop_set = set(int(x) for x in stop_ids)
    target_dtype = getattr(target, "dtype", torch.bfloat16)

    _sync(device)
    total_t0 = time.perf_counter()

    prefill_t0 = time.perf_counter()
    out = target(
        input_ids=input_ids,
        position_ids=all_pos[..., :prompt_len],
        past_key_values=t_cache,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
        **media,
    )
    _sync(device)
    prefill_s = time.perf_counter() - prefill_t0

    th_full = extract_context_feature(out.hidden_states, draft.target_layer_ids)
    anchor = out.logits[:, -1:, :].argmax(dim=-1)

    _sync(device)
    sel_t0 = time.perf_counter()
    if visual_retention is None or float(visual_retention) >= 1.0:
        keep_pos = torch.arange(prompt_len, device=device, dtype=torch.long)
    else:
        keep_mask = build_visual_context_keep_mask(
            input_ids,
            all_pos[..., :prompt_len],
            visual_token_ids=list(visual_ids),
            retention=float(visual_retention),
            selector="temporal_spatial",
        )
        keep_pos = torch.nonzero(keep_mask[0], as_tuple=False).flatten()
    _sync(device)
    sel_s = time.perf_counter() - sel_t0

    retained_cnt = int(keep_pos.numel())
    th = th_full.index_select(1, keep_pos)
    prompt_keep_pos = all_pos[..., :prompt_len].index_select(-1, keep_pos)

    visual_mask = torch.zeros_like(input_ids[0], dtype=torch.bool)
    for vid in visual_ids:
        visual_mask |= input_ids[0] == int(vid)
    total_vis_cnt = int(visual_mask.sum().item())
    kept_vis_cnt = int(visual_mask[keep_pos].sum().item())

    output_ids = torch.full(
        (1, max_len + tree_budget + block_size + 8),
        draft.mask_token_id,
        dtype=torch.long,
        device=device,
    )
    output_ids[:, :prompt_len] = input_ids
    output_ids[:, prompt_len : prompt_len + 1] = anchor

    start = prompt_len
    th_start: int | None = None
    draft_s = 0.0
    verify_s = 0.0
    acc_list: list[int] = []
    eff_list: list[int] = []
    verify_lens: list[int] = []

    while start < max_len:
        if max_len - start <= 1:
            break
        round_start = start
        cap = min(block_size - 1, max_len - round_start - 1)
        block_ids = output_ids[:, start : start + block_size].clone()
        block_pos = all_pos[..., start : start + block_size]
        noise = target_embed(block_ids)

        if th_start is None:
            ctx_pos = prompt_keep_pos
        else:
            ctx_pos = all_pos[..., th_start:start]
        d_pos = torch.cat([ctx_pos, block_pos], dim=-1)

        _sync(device)
        d_t0 = time.perf_counter()
        dh = draft(
            target_hidden=th,
            noise_embedding=noise,
            position_ids=d_pos,
            past_key_values=d_cache,
            use_cache=True,
            is_causal=False,
        )
        d_cache.crop(retained_cnt + start - prompt_len)
        d_logits = lm_head(dh[:, -(block_size - 1) :, :])[0][:cap]

        eff_k = min(int(branch_k), int(d_logits.shape[-1]))
        top = torch.topk(F.log_softmax(d_logits.float(), dim=-1), eff_k, dim=-1)
        nodes = build_budget_tree(top.indices.cpu(), top.values.cpu(), int(tree_budget), eff_k)

        node_toks = torch.tensor([n.token for n in nodes], dtype=torch.long, device=device)
        node_depths = torch.tensor([n.depth for n in nodes], dtype=torch.long, device=device)
        cur_len = 1 + len(nodes)
        verify_lens.append(cur_len)

        v_ids = torch.cat([block_ids[:, :1], node_toks.unsqueeze(0)], dim=1)
        v_pos = torch.cat(
            [all_pos[..., start : start + 1], all_pos.index_select(-1, start + node_depths)],
            dim=-1,
        )
        t_mask = glance_tree_mask(start, nodes, device, target_dtype)
        _sync(device)
        draft_s += time.perf_counter() - d_t0

        _sync(device)
        v_t0 = time.perf_counter()
        v_out = target(
            input_ids=v_ids,
            position_ids=v_pos,
            attention_mask=t_mask,
            past_key_values=t_cache,
            cache_position=torch.arange(start, start + cur_len, device=device),
            use_cache=True,
            output_hidden_states=True,
        )
        _sync(device)
        verify_s += time.perf_counter() - v_t0

        post = v_out.logits[0].argmax(dim=-1)
        children = children_of(nodes)
        path: list[int] = []
        cursor = -1
        while True:
            tok = int(post[0 if cursor == -1 else cursor + 1].item())
            hit = next((c for c in children.get(cursor, []) if nodes[c].token == tok), None)
            if hit is None:
                bonus = tok
                break
            path.append(hit)
            cursor = hit

        acc_idx = [0] + [i + 1 for i in path]
        acc_t = torch.tensor(acc_idx, dtype=torch.long, device=device)
        emitted = len(acc_idx)
        output_ids[:, start : start + emitted] = v_ids.index_select(1, acc_t)
        output_ids[:, start + emitted] = bonus
        compact_dynamic_cache(t_cache, start, acc_idx)
        th = extract_context_feature(v_out.hidden_states, draft.target_layer_ids).index_select(
            1, acc_t
        )
        th_start = start
        start += emitted

        acc_proposals = min(emitted - 1, cap)
        bonus_fits = round_start + acc_proposals + 1 < max_len
        acc_list.append(acc_proposals)
        eff_list.append(acc_proposals + int(bonus_fits))
        if any(int(x) in stop_set for x in output_ids[0, prompt_len : start + 1].tolist()):
            break

    _sync(device)
    total_s = time.perf_counter() - total_t0
    gen_ids = output_ids[:, prompt_len:max_len]
    gen_ids = gen_ids[:, gen_ids[0] != draft.mask_token_id]
    out_list = [int(x) for x in gen_ids[0].tolist()]
    for i, tid in enumerate(out_list):
        if tid in stop_set:
            out_list = out_list[: i + 1]
            break

    rounds = len(acc_list)
    decode_s = max(0.0, total_s - prefill_s)
    return {
        "output_ids": out_list,
        "rounds": rounds,
        "output_tokens": len(out_list),
        "tau_proposal": (sum(acc_list) / rounds) if rounds else 0.0,
        "tau_effective": (len(out_list) / rounds) if rounds else 0.0,
        "prefill_s": float(prefill_s),
        "select_s": float(sel_s),
        "draft_s": float(draft_s),
        "verify_s": float(verify_s),
        "decode_s": float(decode_s),
        "total_s": float(total_s),
        "kept_visual_tokens": kept_vis_cnt,
        "total_visual_tokens": total_vis_cnt,
        "draft_kv_len": retained_cnt,
        "mean_verify_len": (sum(verify_lens) / len(verify_lens)) if verify_lens else 0.0,
    }


def _strip_state_dict_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            cleaned[k[len("module.") :]] = v
        elif k.startswith("draft_model."):
            cleaned[k[len("draft_model.") :]] = v
        else:
            cleaned[k] = v
    return cleaned


def load_msd_7b_draft(
    checkpoint_dir: str | Path,
    device: torch.device,
    dtype: torch.dtype,
    *,
    config: MSDConfig | None = None,
) -> MSDDraftModel:
    """Load official ``lucylyn/MSD-Qwen2.5VL-7B-Instruct`` into ``MSDDraftModel``.

    Maps ``fc.{weight,bias}`` from upstream EAGLE/MSD checkpoint layout onto
    ``fusion_projection.{weight,bias}`` and builds a 1-layer ``MSDConfig``
    matching ``Qwen2.5-VL-7B-Instruct`` (`hidden_size=3584, heads=28, kv=4`).
    """

    ckpt_path = Path(checkpoint_dir)
    bin_path = ckpt_path / "pytorch_model.bin" if ckpt_path.is_dir() else ckpt_path
    raw_sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    mapped: dict[str, Any] = {}
    for k, v in _strip_state_dict_prefix(raw_sd).items():
        if k.startswith("fc."):
            mapped["fusion_projection." + k[len("fc.") :]] = v
        else:
            mapped[k] = v

    cfg = config or MSDConfig(
        vocab_size=152064,
        hidden_size=3584,
        intermediate_size=18944,
        num_hidden_layers=1,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        mrope_section=[16, 24, 24],
        attention_bias=True,
    )
    draft = MSDDraftModel(cfg)
    draft.load_state_dict(mapped, strict=True)
    draft = draft.to(device=device, dtype=dtype).eval()
    return draft


def load_msd_3b_draft(checkpoint_path: str | Path, device: torch.device, dtype: torch.dtype) -> MSDDraftModel:
    """Load the repo's Qwen2.5-VL-3B MSD depth-3 checkpoint into ``MSDDraftModel``."""

    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    raw_sd = ckpt["draft_state_dict"] if isinstance(ckpt, dict) and "draft_state_dict" in ckpt else ckpt
    cfg = MSDConfig.qwen25vl_3b(num_hidden_layers=3)
    draft = MSDDraftModel(cfg)
    incompatible = draft.load_state_dict(_strip_state_dict_prefix(raw_sd), strict=False)
    unexpected = [k for k in incompatible.unexpected_keys]
    missing = [k for k in incompatible.missing_keys if k != "embed_tokens.weight"]
    if missing or unexpected:
        raise RuntimeError(f"MSD checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    draft = draft.to(device=device, dtype=dtype).eval()
    return draft


def cached_msd_forward(
    draft: MSDDraftModel,
    *,
    conditioning_hidden_state: torch.Tensor,
    next_token_embeddings: torch.Tensor,
    visual_embeddings: torch.Tensor,
    visual_token_mask: torch.Tensor,
    position_ids: torch.Tensor,
    past_key_values: DynamicCache | None = None,
    sub_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """KV-cached forward pass using an ``MSDDraftModel`` without mutating weights.

    Supports both full prefill (``past_key_values`` empty, ``is_causal=True``),
    committed chunk appends (``sub_mask is None`` -> prefix + causal self-tri),
    and explicit tree draft expansion (``sub_mask`` boolean shape
    ``[1, 1, q_len, past_tree + q_len]`` or ``[1, 1, q_len, kv_len]``).
    Matches ``MSDDraftModel.forward`` numerically on sequential causal inputs.
    """

    bsz, q_len, _ = conditioning_hidden_state.shape
    if q_len > 2048:
        chunks = [
            draft.prepare_inputs(
                conditioning_hidden_state[:, s : s + 2048],
                next_token_embeddings[:, s : s + 2048],
                visual_embeddings[:, s : s + 2048],
                visual_token_mask[:, s : s + 2048],
            )
            for s in range(0, q_len, 2048)
        ]
        hidden_states = torch.cat(chunks, dim=1)
    else:
        hidden_states = draft.prepare_inputs(
            conditioning_hidden_state,
            next_token_embeddings,
            visual_embeddings,
            visual_token_mask,
        )

    for layer_idx, layer in enumerate(draft.layers):
        attn = layer.self_attn
        normed = layer.input_layernorm(hidden_states)
        query = attn._shape(attn.q_proj(normed), attn.num_heads)
        key = attn._shape(attn.k_proj(normed), attn.num_key_value_heads)
        value = attn._shape(attn.v_proj(normed), attn.num_key_value_heads)

        cos, sin = attn.rotary(normed, position_ids)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        query = query * cos + _rotate_half(query) * sin
        key = key * cos + _rotate_half(key) * sin

        if past_key_values is not None:
            key, value = past_key_values.update(key, value, layer_idx)
        kv_len = int(key.shape[2])
        k_past = kv_len - q_len

        key_rep = key.repeat_interleave(attn.num_key_value_groups, dim=1)
        value_rep = value.repeat_interleave(attn.num_key_value_groups, dim=1)

        scale = 1.0 / math.sqrt(attn.head_dim)
        if sub_mask is None:
            if k_past == 0:
                attended = F.scaled_dot_product_attention(
                    query,
                    key_rep,
                    value_rep,
                    attn_mask=None,
                    dropout_p=0.0,
                    scale=scale,
                    is_causal=q_len > 1,
                )
            else:
                causal_sub = torch.ones((q_len, q_len), dtype=torch.bool, device=query.device).tril()
                if k_past > 0:
                    prefix_ok = torch.ones((q_len, k_past), dtype=torch.bool, device=query.device)
                    full_mask = torch.cat([prefix_ok, causal_sub], dim=1).view(1, 1, q_len, kv_len)
                else:
                    full_mask = causal_sub.view(1, 1, q_len, kv_len)
                attended = F.scaled_dot_product_attention(
                    query,
                    key_rep,
                    value_rep,
                    attn_mask=full_mask,
                    dropout_p=0.0,
                    scale=scale,
                )
        else:
            if sub_mask.shape[-1] == kv_len:
                full_mask = sub_mask.to(device=query.device, dtype=torch.bool)
            else:
                past_vis = kv_len - int(sub_mask.shape[-1])
                if past_vis < 0:
                    raise ValueError("sub_mask wider than total kv_len")
                prefix_ok = torch.ones((bsz, 1, q_len, past_vis), dtype=torch.bool, device=query.device)
                full_mask = torch.cat([prefix_ok, sub_mask.to(device=query.device, dtype=torch.bool)], dim=-1)
            attended = F.scaled_dot_product_attention(
                query,
                key_rep,
                value_rep,
                attn_mask=full_mask,
                dropout_p=0.0,
                scale=scale,
            )

        attended = attended.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        hidden_states = hidden_states + attn.o_proj(attended)
        normed_post = layer.post_attention_layernorm(hidden_states)
        if q_len > 2048:
            mlp_out = torch.cat(
                [layer.mlp(normed_post[:, s : s + 2048]) for s in range(0, q_len, 2048)],
                dim=1,
            )
        else:
            mlp_out = layer.mlp(normed_post)
        hidden_states = hidden_states + mlp_out

    return hidden_states


def _build_msd_eagle2_tree(
    *,
    draft: MSDDraftModel,
    target_embed: torch.nn.Module,
    lm_head: torch.nn.Module,
    d_cache: DynamicCache,
    root_hidden: torch.Tensor,
    round_start: int,
    all_pos: torch.Tensor,
    depth: int = 5,
    top_k: int = 10,
    max_nodes: int = 59,
    max_depth: int | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Build an EAGLE-2 / MSD best-first candidate tree up to ``depth`` steps.

    Temporarily appends draft frontier KV entries to ``d_cache`` during
    expansion and crops ``d_cache`` back to its entry length before returning.
    Returns ``(tokens, depths, parents)`` packed parent-before-child with total
    length ``<= max_nodes`` (guaranteed prefix-closed).
    """

    eff_depth = int(depth if max_depth is None else min(depth, max_depth))
    if eff_depth <= 0 or max_nodes <= 0:
        return [], [], []

    entry_kv_len = int(d_cache.get_seq_length())
    device = root_hidden.device
    all_candidates: list[dict[str, Any]] = []
    # Keep track of draft cache slot offsets relative to `entry_kv_len`
    past_tree_slots: list[list[bool]] = []  # ancestor row for each appended tree slot

    try:
        # Depth 1 candidates from root_hidden
        root_logits = lm_head(root_hidden)[0, 0].float()
        eff_k = min(int(top_k), int(root_logits.shape[-1]))
        vals, idxs = torch.topk(F.log_softmax(root_logits, dim=-1), eff_k, dim=-1)
        frontier: list[int] = []
        for rank in range(eff_k):
            cand_id = len(all_candidates)
            all_candidates.append(
                {
                    "token": int(idxs[rank].item()),
                    "depth": 1,
                    "parent": -1,
                    "cum_logp": float(vals[rank].item()),
                    "parent_hidden": root_hidden[0, 0],
                    "ancestors": [],  # cache slots relative to entry_kv_len
                }
            )
            frontier.append(cand_id)

        for d in range(1, eff_depth):
            if not frontier:
                break
            m = len(frontier)
            cur_slot_base = len(past_tree_slots)
            tok_tensor = torch.tensor(
                [[all_candidates[c]["token"] for c in frontier]], dtype=torch.long, device=device
            )
            q_embeds = target_embed(tok_tensor)
            q_cond = torch.stack([all_candidates[c]["parent_hidden"] for c in frontier], dim=0).unsqueeze(0)
            q_vis = torch.zeros((1, m), dtype=torch.bool, device=device)
            q_pos = all_pos[..., round_start + d - 1 : round_start + d].expand(3, 1, m)

            # Tree attention over [past_tree_slots + current M]
            sub_mask = torch.zeros((1, 1, m, cur_slot_base + m), dtype=torch.bool, device=device)
            new_slots: list[int] = []
            for row, cid in enumerate(frontier):
                for prev_slot in all_candidates[cid]["ancestors"]:
                    sub_mask[0, 0, row, prev_slot] = True
                sub_mask[0, 0, row, cur_slot_base + row] = True
                new_slot = cur_slot_base + row
                new_slots.append(new_slot)
                past_tree_slots.append([])

            d_out = cached_msd_forward(
                draft,
                conditioning_hidden_state=q_cond,
                next_token_embeddings=q_embeds,
                visual_embeddings=q_embeds,
                visual_token_mask=q_vis,
                position_ids=q_pos,
                past_key_values=d_cache,
                sub_mask=sub_mask,
            )
            logits_m = lm_head(d_out)[0].float()  # [m, vocab]
            logp_m = F.log_softmax(logits_m, dim=-1)
            next_vals, next_idxs = torch.topk(logp_m, eff_k, dim=-1)

            next_pool: list[int] = []
            for row, parent_cid in enumerate(frontier):
                parent_cum = float(all_candidates[parent_cid]["cum_logp"])
                parent_anc = all_candidates[parent_cid]["ancestors"] + [new_slots[row]]
                parent_h = d_out[0, row]
                for rank in range(eff_k):
                    cid = len(all_candidates)
                    all_candidates.append(
                        {
                            "token": int(next_idxs[row, rank].item()),
                            "depth": d + 1,
                            "parent": parent_cid,
                            "cum_logp": parent_cum + float(next_vals[row, rank].item()),
                            "parent_hidden": parent_h,
                            "ancestors": parent_anc,
                        }
                    )
                    next_pool.append(cid)

            next_pool.sort(key=lambda c: (-all_candidates[c]["cum_logp"], c))
            frontier = next_pool[:eff_k]
    finally:
        d_cache.crop(entry_kv_len)

    # Globally select top `max_nodes` by cumulative log-prob; because every step has
    # log_prob <= 0, sorting by (-cum_logp, depth, cand_id) guarantees every chosen
    # node's parent appears strictly earlier in the selected prefix!
    ranked = sorted(
        range(len(all_candidates)),
        key=lambda c: (-all_candidates[c]["cum_logp"], all_candidates[c]["depth"], c),
    )[: int(max_nodes)]
    # Enforce topological parent-before-child order cleanly
    ranked_set = set(ranked)
    ordered = sorted(ranked, key=lambda c: (all_candidates[c]["depth"], c))
    remap: dict[int, int] = {-1: -1}
    tokens: list[int] = []
    depths: list[int] = []
    parents: list[int] = []
    for old_idx in ordered:
        parent_old = all_candidates[old_idx]["parent"]
        if parent_old not in remap:
            continue
        remap[old_idx] = len(tokens)
        tokens.append(all_candidates[old_idx]["token"])
        depths.append(all_candidates[old_idx]["depth"])
        parents.append(remap[parent_old])
    return tokens, depths, parents


def _tree_ancestors_mask(
    *,
    n_prefix: int,
    parents: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build additive ``[1, 1, 1+N, n_prefix+1+N]`` ancestor tree mask."""

    n_nodes = len(parents)
    total = 1 + n_nodes
    neg_inf = torch.finfo(dtype).min
    mask = torch.full((1, 1, total, n_prefix + total), neg_inf, dtype=dtype, device=device)
    mask[..., : n_prefix + 1] = 0
    for i, parent in enumerate(parents):
        row = 1 + i
        if parent >= 0:
            mask[0, 0, row, n_prefix : n_prefix + 1 + parent + 1] = mask[
                0, 0, 1 + parent, n_prefix : n_prefix + 1 + parent + 1
            ]
        mask[0, 0, row, n_prefix + row] = 0
    return mask


def run_msd_tree_variant(
    *,
    target: torch.nn.Module,
    draft: MSDDraftModel,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    media: dict[str, Any],
    visual_ids: Sequence[int],
    stop_ids: Sequence[int],
    max_new_tokens: int,
    device: torch.device,
    attn_impl: str,
    visual_mode: str = "full",
    tree_depth: int = 5,
    tree_top_k: int = 10,
    tree_max_nodes: int = 59,
    specvlm_drop_rate: float = 0.9,
    specvlm_percentage: float = 0.4,
    rope_mode: str = "mrope",
) -> dict[str, Any]:
    """Run KV-cached MSD-3B with configurable visual-token compaction.

    ``visual_mode`` in ``{"full", "cut0", "cut10", "specvlm"}``:
      - ``full``: keep 100% visual tokens in Draft KV (MSD-3B).
      - ``cut0``: drop 100% visual tokens from Draft KV (MSD-cut 0%).
      - ``cut10``: keep 10% via ``temporal_spatial`` (MSD-cut 10%).
      - ``specvlm``: keep 10% via Stage-I + Stage-II ``drop_visual_tokens_specvlm``.
    """

    if visual_mode not in {"full", "cut0", "cut10", "specvlm"}:
        raise ValueError(f"Unsupported MSD visual_mode {visual_mode!r}")

    prompt_len = int(input_ids.shape[1])
    max_len = prompt_len + max_new_tokens
    starts = position_ids[:, :, -1:] + 1
    offsets = torch.arange(max_new_tokens + tree_depth + tree_max_nodes + 8, device=device).view(1, 1, -1)
    if rope_mode == "1d":
        seq_1d = torch.arange(prompt_len + max_new_tokens + tree_depth + tree_max_nodes + 8, device=device)
        all_draft_pos = seq_1d.view(1, 1, -1).expand(3, 1, -1).contiguous()
        all_pos = torch.cat([position_ids, starts + offsets], dim=-1)
    else:
        all_pos = torch.cat([position_ids, starts + offsets], dim=-1)
        all_draft_pos = all_pos

    target_embed = target.get_input_embeddings()
    lm_head = getattr(target, "lm_head", None) or target.get_output_embeddings()
    stop_set = set(int(x) for x in stop_ids)
    target_dtype = getattr(target, "dtype", torch.bfloat16)

    visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for vid in visual_ids:
        visual_mask |= input_ids == int(vid)
    total_vis_cnt = int(visual_mask.sum().item())

    _sync(device)
    total_t0 = time.perf_counter()

    if visual_mode == "specvlm":
        (
            anchor,
            target_last_h,
            target_emb_h,
            keep_mask,
            t_cache,
            prefill_s,
            sel_s,
        ) = run_two_stage_prefill_for_specvlm(
            target=target,
            input_ids=input_ids,
            all_pos=all_pos,
            media=media,
            visual_ids=visual_ids,
            attn_impl=attn_impl,
            drop_rate=specvlm_drop_rate,
            percentage=specvlm_percentage,
        )
    else:
        t_cache = DynamicCache()
        prefill_t0 = time.perf_counter()
        with capture_first_last_hidden(target) as hbuf:
            out = target(
                input_ids=input_ids,
                position_ids=all_pos[..., :prompt_len],
                past_key_values=t_cache,
                use_cache=True,
                logits_to_keep=1,
                output_hidden_states=(hbuf is None),
                **media,
            )
        _sync(device)
        prefill_s = time.perf_counter() - prefill_t0
        target_last_h = hbuf["last"] if hbuf is not None else out.hidden_states[-1]
        target_emb_h = hbuf["first"] if hbuf is not None else out.hidden_states[0]
        anchor = out.logits[:, -1:, :].argmax(dim=-1)
        del out
        torch.cuda.empty_cache()

        sel_t0 = time.perf_counter()
        if visual_mode == "full":
            keep_mask = torch.ones_like(input_ids, dtype=torch.bool)
        elif visual_mode == "cut0":
            keep_mask = ~visual_mask
        else:
            keep_mask = build_visual_context_keep_mask(
                input_ids,
                all_pos[..., :prompt_len],
                visual_token_ids=list(visual_ids),
                retention=0.1,
                selector="temporal_spatial",
            )
        _sync(device)
        sel_s = time.perf_counter() - sel_t0

    keep_pos = torch.nonzero(keep_mask[0], as_tuple=False).flatten()
    kept_vis_cnt = int(visual_mask[0, keep_pos].sum().item())

    # Shifted MSD alignment matching specforge.algorithms.msd.data.normalize_offline_sample
    anchor_emb = target_embed(anchor)
    shifted_embeds = torch.cat([target_emb_h[:, 1:, :], anchor_emb], dim=1)
    shifted_vis_mask = torch.cat(
        [visual_mask[:, 1:], torch.zeros((1, 1), dtype=torch.bool, device=device)], dim=1
    )

    # Compact prompt tokens to keep_pos for Draft KV prefill (all non-visual kept, including last prompt token)
    keep_cond = target_last_h.index_select(1, keep_pos)
    keep_next = shifted_embeds.index_select(1, keep_pos)
    keep_vmask = shifted_vis_mask.index_select(1, keep_pos)
    keep_p_pos = all_draft_pos[..., :prompt_len].index_select(-1, keep_pos)

    d_cache = DynamicCache()
    _sync(device)
    d_prefill_t0 = time.perf_counter()
    d_out_prefill = cached_msd_forward(
        draft,
        conditioning_hidden_state=keep_cond,
        next_token_embeddings=keep_next,
        visual_embeddings=keep_next,
        visual_token_mask=keep_vmask,
        position_ids=keep_p_pos,
        past_key_values=d_cache,
    )
    _sync(device)
    draft_s = time.perf_counter() - d_prefill_t0
    root_hidden = d_out_prefill[:, -1:, :]

    output_ids = torch.full(
        (1, max_len + tree_depth + tree_max_nodes + 8),
        -1,
        dtype=torch.long,
        device=device,
    )
    output_ids[:, :prompt_len] = input_ids
    output_ids[:, prompt_len : prompt_len + 1] = anchor

    start = prompt_len
    verify_s = 0.0
    acc_list: list[int] = []
    eff_list: list[int] = []
    verify_lens: list[int] = []

    while start < max_len:
        if max_len - start <= 1:
            break
        round_start = start
        cap = min(tree_depth, max_len - round_start - 1)

        _sync(device)
        d_t0 = time.perf_counter()
        toks, depths, parents = _build_msd_eagle2_tree(
            draft=draft,
            target_embed=target_embed,
            lm_head=lm_head,
            d_cache=d_cache,
            root_hidden=root_hidden,
            round_start=round_start,
            all_pos=all_draft_pos,
            depth=tree_depth,
            top_k=tree_top_k,
            max_nodes=tree_max_nodes,
            max_depth=cap,
        )
        cur_len = 1 + len(toks)
        verify_lens.append(cur_len)

        if toks:
            node_toks = torch.tensor(toks, dtype=torch.long, device=device)
            node_depths = torch.tensor(depths, dtype=torch.long, device=device)
            v_ids = torch.cat([output_ids[:, start : start + 1], node_toks.unsqueeze(0)], dim=1)
            v_pos = torch.cat(
                [all_pos[..., start : start + 1], all_pos.index_select(-1, start + node_depths)],
                dim=-1,
            )
            t_mask = _tree_ancestors_mask(
                n_prefix=start, parents=parents, device=device, dtype=target_dtype
            )
        else:
            v_ids = output_ids[:, start : start + 1]
            v_pos = all_pos[..., start : start + 1]
            t_mask = None
        _sync(device)
        draft_s += time.perf_counter() - d_t0

        _sync(device)
        v_t0 = time.perf_counter()
        v_out = target(
            input_ids=v_ids,
            position_ids=v_pos,
            attention_mask=t_mask,
            past_key_values=t_cache,
            cache_position=torch.arange(start, start + cur_len, device=device),
            use_cache=True,
            output_hidden_states=True,
        )
        _sync(device)
        verify_s += time.perf_counter() - v_t0

        post = v_out.logits[0].argmax(dim=-1)
        children: dict[int, list[int]] = {i: [] for i in range(-1, len(parents))}
        for idx_n, p in enumerate(parents):
            children[p].append(idx_n)

        path: list[int] = []
        cursor = -1
        while True:
            tok = int(post[0 if cursor == -1 else cursor + 1].item())
            hit = next((c for c in children.get(cursor, []) if toks[c] == tok), None)
            if hit is None:
                bonus = tok
                break
            path.append(hit)
            cursor = hit

        acc_idx = [0] + [i + 1 for i in path]
        acc_t = torch.tensor(acc_idx, dtype=torch.long, device=device)
        emitted = len(acc_idx)
        committed_toks = v_ids.index_select(1, acc_t)
        output_ids[:, start : start + emitted] = committed_toks
        output_ids[:, start + emitted] = bonus
        compact_dynamic_cache(t_cache, start, acc_idx)

        acc_proposals = min(emitted - 1, cap)
        bonus_fits = round_start + acc_proposals + 1 < max_len
        acc_list.append(acc_proposals)
        eff_list.append(acc_proposals + int(bonus_fits))

        if any(int(x) in stop_set for x in output_ids[0, prompt_len : start + emitted + 1].tolist()):
            start += emitted
            break

        # Advance Draft KV over committed positions [start .. start + emitted - 1]
        _sync(device)
        d_c_t0 = time.perf_counter()
        cond_commit = v_out.hidden_states[-1].index_select(1, acc_t)
        bonus_t = torch.tensor([[bonus]], dtype=torch.long, device=device)
        next_tok_commit = torch.cat([committed_toks[:, 1:], bonus_t], dim=1)
        next_emb_commit = target_embed(next_tok_commit)
        zero_vis = torch.zeros((1, emitted), dtype=torch.bool, device=device)
        commit_pos = all_draft_pos[..., start : start + emitted]
        commit_out = cached_msd_forward(
            draft,
            conditioning_hidden_state=cond_commit,
            next_token_embeddings=next_emb_commit,
            visual_embeddings=next_emb_commit,
            visual_token_mask=zero_vis,
            position_ids=commit_pos,
            past_key_values=d_cache,
        )
        root_hidden = commit_out[:, -1:, :]
        _sync(device)
        draft_s += time.perf_counter() - d_c_t0
        start += emitted

    _sync(device)
    total_s = time.perf_counter() - total_t0
    gen_ids = output_ids[:, prompt_len:max_len]
    gen_ids = gen_ids[:, gen_ids[0] != -1]
    out_list = [int(x) for x in gen_ids[0].tolist()]
    for i, tid in enumerate(out_list):
        if tid in stop_set:
            out_list = out_list[: i + 1]
            break

    rounds = len(acc_list)
    decode_s = max(0.0, total_s - prefill_s)
    return {
        "output_ids": out_list,
        "rounds": rounds,
        "output_tokens": len(out_list),
        "tau_proposal": (sum(acc_list) / rounds) if rounds else 0.0,
        "tau_effective": (len(out_list) / rounds) if rounds else 0.0,
        "prefill_s": float(prefill_s),
        "select_s": float(sel_s),
        "draft_s": float(draft_s),
        "verify_s": float(verify_s),
        "decode_s": float(decode_s),
        "total_s": float(total_s),
        "kept_visual_tokens": kept_vis_cnt,
        "total_visual_tokens": total_vis_cnt,
        "draft_kv_len": int(keep_pos.numel()),
        "mean_verify_len": (sum(verify_lens) / len(verify_lens)) if verify_lens else 0.0,
    }


SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"


def _patch_kv_vl_modules(kv_mod: Any, draft_cls: Any) -> None:
    """Apply non-semantic ViT SDPA chunking, CPU grid ts, and >4K mask guard."""

    if getattr(kv_mod, "_vdflash_patched", False):
        return

    def _chunked_vision_sdpa_forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        if position_embeddings is None:
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos = emb.cos().float()
            sin = emb.sin().float()
        else:
            cos, sin = position_embeddings
        q, k = kv_mod.apply_rotary_pos_emb_vision(q, k, cos, sin)

        chunks = []
        for i in range(1, len(cu_seqlens)):
            s, e = int(cu_seqlens[i - 1].item()), int(cu_seqlens[i].item())
            qc = q[s:e].transpose(0, 1).contiguous()
            kc = k[s:e].transpose(0, 1).contiguous()
            vc = v[s:e].transpose(0, 1).contiguous()
            out_c = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=None, dropout_p=0.0)
            chunks.append(out_c.transpose(0, 1))
        attn_output = torch.cat(chunks, dim=0).reshape(seq_length, -1)
        return self.proj(attn_output)

    kv_mod.Qwen2_5_VLVisionSdpaAttention.forward = _chunked_vision_sdpa_forward

    orig_get_rope_index = kv_mod.Qwen2_5_VLForConditionalGeneration.get_rope_index

    def _safe_get_rope_index(
        self,
        input_ids=None,
        image_grid_thw=None,
        video_grid_thw=None,
        second_per_grid_ts=None,
        attention_mask=None,
    ):
        if torch.is_tensor(second_per_grid_ts) and second_per_grid_ts.is_cuda:
            second_per_grid_ts = second_per_grid_ts.detach().cpu()
        return orig_get_rope_index(
            self,
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            attention_mask=attention_mask,
        )

    kv_mod.Qwen2_5_VLForConditionalGeneration.get_rope_index = _safe_get_rope_index

    orig_prepare_mask = draft_cls._prepare_decoder_attention_mask

    def _safe_prepare_mask(self, attention_mask, input_shape, inputs_embeds, past_key_values_length):
        if int(input_shape[-1]) > 4096 and int(past_key_values_length) == 0:
            return None
        return orig_prepare_mask(self, attention_mask, input_shape, inputs_embeds, past_key_values_length)

    draft_cls._prepare_decoder_attention_mask = _safe_prepare_mask
    kv_mod._vdflash_patched = True


def _apply_kv_max_pos_and_rope(model: Any, max_pos: int) -> None:
    model.base_model.config.max_position_embeddings = int(max_pos)
    if hasattr(model.base_model.config, "text_config"):
        model.base_model.config.text_config.max_position_embeddings = int(max_pos)
    spec_layer = getattr(model, "spec_layer", None)
    if spec_layer is not None:
        dev = next(spec_layer.parameters()).device
        dtype = next(spec_layer.parameters()).dtype
        for mod in spec_layer.modules():
            if hasattr(mod, "_set_cos_sin_cache"):
                mod._set_cos_sin_cache(int(max_pos), device=dev, dtype=dtype)


def load_and_patch_vispec_model(
    ckpt_dir: str | Path,
    device_str: str,
    *,
    base_model_path: str | Path = "Qwen/Qwen2.5-VL-3B-Instruct",
    max_pos_embeddings: int = 32768,
) -> Any:
    """Load official ``ViSpec`` with non-semantic runtime patches."""

    if str(VISPEC_ROOT) not in sys.path:
        sys.path.insert(0, str(VISPEC_ROOT))
    from vispec.model import modeling_qwen2_5_vl_kv as kv_mod  # type: ignore[import-not-found]
    from vispec.model.cnets_ours import Model as ViSpecDraft  # type: ignore[import-not-found]
    from vispec.model.spec_model_ours import SpecModel  # type: ignore[import-not-found]

    _patch_kv_vl_modules(kv_mod, ViSpecDraft)
    model = SpecModel.from_pretrained(
        base_model_path=str(base_model_path),
        spec_model_path=str(ckpt_dir),
        total_token=30,
        depth=3,
        top_k=8,
        threshold=1.0,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map=device_str,
    )
    _apply_kv_max_pos_and_rope(model, max_pos_embeddings)
    if device_str == "auto" and hasattr(model, "spec_layer"):
        spec_layer = model.spec_layer
        spec_dev = next(spec_layer.parameters()).device
        orig_topk = spec_layer.topK_genrate

        def _device_aligned_topk(hidden_states, input_ids, head, *fargs, inputs_embeds=None, image_mask=None, **fkwargs):
            src_dev = input_ids.device if torch.is_tensor(input_ids) else hidden_states.device
            if torch.is_tensor(hidden_states):
                hidden_states = hidden_states.to(spec_dev)
            if torch.is_tensor(input_ids):
                input_ids = input_ids.to(spec_dev)
            if torch.is_tensor(inputs_embeds):
                inputs_embeds = inputs_embeds.to(spec_dev)
            if torch.is_tensor(image_mask):
                image_mask = image_mask.to(spec_dev)
            res = orig_topk(
                hidden_states,
                input_ids,
                head,
                *fargs,
                inputs_embeds=inputs_embeds,
                image_mask=image_mask,
                **fkwargs,
            )
            return tuple(t.to(src_dev) if torch.is_tensor(t) else t for t in res)

        spec_layer.topK_genrate = _device_aligned_topk
    model.eval()
    return model


def load_and_patch_sparrow_model(
    ckpt_dir: str | Path,
    device_str: str,
    *,
    base_model_path: str | Path,
    max_pos_embeddings: int = 16384,
) -> Any:
    """Load official ``fourss/Sparrow`` 7B model with non-semantic runtime patches.

    Caps ``max_position_embeddings`` (e.g., ``4096`` at 400/3K budgets or
    ``16384`` at 13K budget) to avoid static 128K KV cache preallocation OOM on
    24GB RTX 3090 while matching Sparrow's tree parameters (`30/3/8`).
    """

    if str(SPARROW_ROOT) not in sys.path:
        sys.path.insert(0, str(SPARROW_ROOT))
    import transformers.utils as _tf_utils
    if not hasattr(_tf_utils, "LossKwargs"):
        from typing import TypedDict

        class _LossKwargs(TypedDict, total=False):
            num_items_in_batch: int | None

        _tf_utils.LossKwargs = _LossKwargs  # type: ignore[attr-defined]
    from sparrow.model import modeling_qwen2_5_vl_kv as kv_mod  # type: ignore[import-not-found]
    from sparrow.model.cnets_sparrow import Model as SparrowDraft  # type: ignore[import-not-found]
    from sparrow.model.spec_model_sparrow import SpecModel as SparrowSpecModel  # type: ignore[import-not-found]

    _patch_kv_vl_modules(kv_mod, SparrowDraft)
    model = SparrowSpecModel.from_pretrained(
        base_model_path=str(base_model_path),
        spec_model_path=str(ckpt_dir),
        total_token=30,
        depth=3,
        top_k=8,
        threshold=1.0,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map=device_str,
    )
    _apply_kv_max_pos_and_rope(model, max_pos_embeddings)
    if device_str == "auto" and hasattr(model, "spec_layer"):
        spec_layer = model.spec_layer
        spec_dev = next(spec_layer.parameters()).device
        orig_topk = spec_layer.topK_genrate

        def _device_aligned_topk(hidden_states, input_ids, head, *fargs, inputs_embeds=None, image_mask=None, **fkwargs):
            src_dev = input_ids.device if torch.is_tensor(input_ids) else hidden_states.device
            if torch.is_tensor(hidden_states):
                hidden_states = hidden_states.to(spec_dev)
            if torch.is_tensor(input_ids):
                input_ids = input_ids.to(spec_dev)
            if torch.is_tensor(inputs_embeds):
                inputs_embeds = inputs_embeds.to(spec_dev)
            if torch.is_tensor(image_mask):
                image_mask = image_mask.to(spec_dev)
            res = orig_topk(
                hidden_states,
                input_ids,
                head,
                *fargs,
                inputs_embeds=inputs_embeds,
                image_mask=image_mask,
                **fkwargs,
            )
            return tuple(t.to(src_dev) if torch.is_tensor(t) else t for t in res)

        spec_layer.topK_genrate = _device_aligned_topk
    model.eval()
    return model


__all__ = [
    "cached_msd_forward",
    "load_and_patch_sparrow_model",
    "load_and_patch_vispec_model",
    "load_msd_3b_draft",
    "load_msd_7b_draft",
    "run_glance_tree_variant",
    "run_msd_tree_variant",
    "run_two_stage_prefill_for_specvlm",
    "select_specvlm_keep_mask",
]
