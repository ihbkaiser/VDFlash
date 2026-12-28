import math
import time
from typing import Any, Callable, Optional

import torch
from torch import nn
from transformers import DynamicCache
from transformers.cache_utils import Cache
try:
    from transformers.integrations.flex_attention import compile_friendly_flex_attention
except ImportError:
    try:
        from transformers.integrations.flex_attention import flex_attention_forward as compile_friendly_flex_attention
    except ImportError:
        compile_friendly_flex_attention = None
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    FlashAttentionKwargs,
    GradientCheckpointingLayer,
    Qwen3Config,
    Qwen3PreTrainedModel,
    Qwen3RotaryEmbedding,
    eager_attention_forward,
    rotate_half,
)
from typing_extensions import Tuple, Unpack

from .dflash_kernels import DEFAULT_DFLASH_KERNELS, DFlashKernels
from .flex_attention_backend import flex_attention_backend
from .registry import register_draft

FULL_ATTENTION = "full_attention"
SLIDING_ATTENTION = "sliding_attention"
_VALID_DFLASH_LAYER_TYPES = {FULL_ATTENTION, SLIDING_ATTENTION}


def sample(logits: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
    if temperature < 1e-5:
        return torch.argmax(logits, dim=-1)
    bsz, seq_len, vocab_size = logits.shape
    logits = logits.view(-1, vocab_size)
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).view(bsz, seq_len)


def _cache_tensor_bytes(cache: Any) -> int:
    """Best-effort resident K/V tensor size for common Transformers cache APIs."""

    seen: set[int] = set()
    total = 0

    def visit(value: Any) -> None:
        nonlocal total
        if torch.is_tensor(value):
            if id(value) not in seen:
                seen.add(id(value))
                total += int(value.numel() * value.element_size())
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for name in ("key_cache", "value_cache"):
        visit(getattr(cache, name, None))
    for layer in getattr(cache, "layers", ()) or ():
        for name in ("keys", "values", "key_cache", "value_cache"):
            visit(getattr(layer, name, None))
    return total


def resolve_dflash_attention_layout(
    config: Qwen3Config,
) -> tuple[tuple[str, ...], Optional[int]]:
    """Validate and return the configured per-layer DFlash attention layout."""

    num_hidden_layers = config.num_hidden_layers
    layer_types = tuple(config.layer_types)

    if len(layer_types) != num_hidden_layers:
        raise ValueError(
            "DFlash config.layer_types must contain exactly "
            f"num_hidden_layers={num_hidden_layers} entries, got "
            f"{len(layer_types)}"
        )
    invalid = set(layer_types) - _VALID_DFLASH_LAYER_TYPES
    if invalid:
        raise ValueError(
            "DFlash config.layer_types supports only full_attention and "
            f"sliding_attention, got {sorted(invalid)}"
        )

    if SLIDING_ATTENTION not in layer_types:
        return layer_types, None

    sliding_window = config.sliding_window
    if sliding_window is None or sliding_window <= 0:
        raise ValueError(
            "DFlash sliding_attention layers require use_sliding_window=true "
            "and a positive config.sliding_window"
        )
    return layer_types, sliding_window


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen25VLMultiModalRotaryEmbedding(nn.Module):
    """Qwen2.5-VL three-axis rotary embedding for the DFlash backbone.

    The DFlash parameter layout remains Qwen3-compatible.  Only the position
    encoding is selected by ``dflash_config.position_encoding`` so Phase 1
    checkpoints can be warm-started without adding or reshaping parameters.
    """

    def __init__(self, config: Qwen3Config, dflash_config: dict):
        super().__init__()
        self.head_dim = int(
            getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        )
        rope_parameters = getattr(config, "rope_parameters", None)
        if rope_parameters is None:
            rope_parameters = getattr(config, "rope_scaling", None) or {}
        if isinstance(rope_parameters, dict) and "default" in rope_parameters:
            rope_parameters = rope_parameters["default"]
        if not isinstance(rope_parameters, dict):
            rope_parameters = {}
        theta = float(
            dflash_config.get(
                "rope_theta",
                rope_parameters.get("rope_theta", getattr(config, "rope_theta", 1_000_000.0)),
            )
        )
        sections = dflash_config.get(
            "mrope_section",
            rope_parameters.get("mrope_section", getattr(config, "mrope_section", None)),
        )
        if sections is None:
            sections = [
                self.head_dim // 2,
                self.head_dim // 4,
                self.head_dim - (self.head_dim // 2 + self.head_dim // 4),
            ]
        sections = [int(value) for value in sections]
        if len(sections) != 3 or sum(sections) * 2 != self.head_dim:
            raise ValueError(
                "Qwen2.5-VL mrope_section must contain three sections whose "
                f"doubled sum equals head_dim={self.head_dim}, got {sections}"
            )
        self.mrope_section = tuple(sections)
        inv_freq = 1.0 / (
            theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor):
        output_dtype = hidden_states.dtype
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        if position_ids.ndim != 3 or position_ids.shape[0] != 3:
            raise ValueError(
                "Qwen2.5-VL position_ids must have shape [3, batch, length], "
                f"got {tuple(position_ids.shape)}"
            )
        positions = position_ids.to(device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.einsum("d,abl->abdl", self.inv_freq, positions).transpose(-1, -2)
        embeddings = torch.cat((freqs, freqs), dim=-1)
        cos, sin = embeddings.cos(), embeddings.sin()
        sections = list(self.mrope_section) * 2
        chunks_cos = cos.split(sections, dim=-1)
        chunks_sin = sin.split(sections, dim=-1)
        mixed_cos = torch.cat(
            [chunk[index % 3] for index, chunk in enumerate(chunks_cos)], dim=-1
        )
        mixed_sin = torch.cat(
            [chunk[index % 3] for index, chunk in enumerate(chunks_sin)], dim=-1
        )
        # Keep RoPE numerics in FP32, then restore the activation dtype.  If
        # FP32 cos/sin escape this module, applying them promotes q/k while v
        # remains BF16 and both SDPA and FlexAttention receive mixed dtypes.
        return mixed_cos.to(dtype=output_dtype), mixed_sin.to(dtype=output_dtype)


def _prepare_dflash_eager_mask(
    attention_mask: Optional[torch.Tensor],
    dtype: torch.dtype,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Convert a boolean allow-mask to eager's additive representation."""

    if attention_mask is None or attention_mask.dtype != torch.bool:
        return attention_mask, None

    valid_queries = attention_mask.any(dim=-1, keepdim=True)
    # A finite minimum keeps eager softmax stable. Fully masked query rows are
    # explicitly zeroed after attention so they cannot average forbidden values.
    additive_mask = torch.zeros_like(attention_mask, dtype=dtype)
    additive_mask.masked_fill_(~attention_mask, torch.finfo(dtype).min)
    return additive_mask, valid_queries


def _prepare_dflash_sdpa_mask(
    attention_mask: Optional[torch.Tensor],
    *,
    query_length: int,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Give fully masked padded queries a harmless self key for SDPA."""

    if attention_mask is None or attention_mask.dtype != torch.bool:
        return attention_mask, None

    valid_queries = attention_mask.any(dim=-1, keepdim=True)
    context_length = attention_mask.shape[-1] - query_length
    query_indices = torch.arange(query_length, device=attention_mask.device)
    key_indices = context_length + query_indices
    safe_self = torch.zeros_like(attention_mask)
    safe_self[..., query_indices, key_indices] = True
    return attention_mask | (~valid_queries & safe_self), valid_queries


class Qwen3DFlashAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(
        self,
        config: Qwen3Config,
        layer_idx: int,
        kernels: DFlashKernels,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        if config._attn_implementation == "flex_attention":
            assert (
                config.attention_dropout == 0.0
            ), "DFlash FlexAttention requires attention_dropout=0.0"
        self.is_causal = False
        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = kernels.make_rms_norm(self.head_dim, config.rms_norm_eps)
        self.k_norm = kernels.make_rms_norm(self.head_dim, config.rms_norm_eps)
        self.sliding_window = (
            config.sliding_window
            if config.layer_types[layer_idx] == SLIDING_ATTENTION
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, q_len = hidden_states.shape[:-1]
        ctx_len = target_hidden.shape[1]
        q = self.q_proj(hidden_states)
        q = q.view(bsz, q_len, -1, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k_noise = self.k_proj(hidden_states)
        v_noise = self.v_proj(hidden_states)
        if ctx_len > 0:
            k_ctx = self.k_proj(target_hidden)
            v_ctx = self.v_proj(target_hidden)
            k = torch.cat([k_ctx, k_noise], dim=1).view(
                bsz, ctx_len + q_len, -1, self.head_dim
            )
            v = torch.cat([v_ctx, v_noise], dim=1).view(
                bsz, ctx_len + q_len, -1, self.head_dim
            )
        else:
            k = k_noise.view(bsz, q_len, -1, self.head_dim)
            v = v_noise.view(bsz, q_len, -1, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)

        # Keep the cache dense and gather only the keys/values used by this
        # attention call. This lets the verifier change its selected context
        # between rounds without rebuilding or losing the full DFlash KV bank.
        context_keep_indices = getattr(self, "context_keep_indices", None)
        if context_keep_indices is not None:
            context_length = int(k.shape[-2]) - int(q_len)
            indices = context_keep_indices.to(device=k.device, dtype=torch.long)
            if indices.ndim != 1 or indices.numel() == 0:
                raise ValueError("context_keep_indices must be a non-empty vector")
            context_keys = k[..., :context_length, :].index_select(-2, indices)
            context_values = v[..., :context_length, :].index_select(-2, indices)
            noise_keys = k[..., context_length:, :]
            noise_values = v[..., context_length:, :]
            k = torch.cat((context_keys, noise_keys), dim=-2)
            v = torch.cat((context_values, noise_values), dim=-2)
            if attention_mask is not None:
                if not torch.is_tensor(attention_mask) or attention_mask.ndim < 3:
                    raise ValueError(
                        "selected context requires a tensor attention mask with a key axis"
                    )
                if attention_mask.shape[-1] != context_length + q_len:
                    raise ValueError(
                        "attention mask key length does not match the cached context and draft block"
                    )
                mask_context = attention_mask[..., :context_length].index_select(
                    -1, indices.to(device=attention_mask.device)
                )
                attention_mask = torch.cat(
                    (mask_context, attention_mask[..., context_length:]), dim=-1
                )

        # Optional non-mutating post-projection KV view override (e.g. V0, SwapV, SwapKV).
        kv_override_fn = getattr(self, "kv_override_fn", None)
        if kv_override_fn is not None:
            k, v = kv_override_fn(self.layer_idx, k, v, int(q_len))

        # Optional visual logit debiasing: (vis_positions_or_bool_mask, bias_value).
        visual_logit_bias = getattr(self, "visual_logit_bias", None)
        entropy_gated_visual_bias = getattr(self, "entropy_gated_visual_bias", None)
        entropy_stats_sink = getattr(self, "entropy_stats_sink", None)
        bias_additive_mask: Optional[torch.Tensor] = None
        if entropy_gated_visual_bias is not None:
            vis_spec, eg_alpha, eg_k0 = entropy_gated_visual_bias
            kv_len_cur = int(k.shape[-2])
            if torch.is_tensor(vis_spec) and vis_spec.dtype == torch.bool:
                vis_idx_t = torch.nonzero(vis_spec.to(device=q.device), as_tuple=False).flatten()
            else:
                vis_idx_t = torch.as_tensor(vis_spec, dtype=torch.long, device=q.device)
            if vis_idx_t.numel() > 0:
                bsz_cur, n_q_cur, q_len_cur, hdim_cur = q.shape
                n_kv_cur = int(k.shape[1])
                g_cur = self.num_key_value_groups
                q_f = q.float().view(bsz_cur, n_kv_cur, g_cur, q_len_cur, hdim_cur)
                k_vis = k.index_select(2, vis_idx_t).float()
                s_vis = (
                    torch.einsum("bngqd,bnvd->bngqv", q_f, k_vis)
                    .reshape(bsz_cur, n_q_cur, q_len_cur, -1)
                    * self.scaling
                )
                log_p_vis = torch.nn.functional.log_softmax(s_vis, dim=-1)
                h_vis = (-(log_p_vis.exp() * log_p_vis).sum(dim=-1)).clamp_min(0.0)
                log_k0 = math.log(float(eg_k0))
                delta_b = -float(eg_alpha) * (h_vis - log_k0).clamp_min(0.0)
                if entropy_stats_sink is not None:
                    k_eff_vis = torch.exp(h_vis)
                    entropy_stats_sink.append(
                        {
                            "layer_idx": int(self.layer_idx),
                            "h_vis_mean": float(h_vis.mean().item()),
                            "h_vis_min": float(h_vis.min().item()),
                            "h_vis_max": float(h_vis.max().item()),
                            "k_eff_vis_mean": float(k_eff_vis.mean().item()),
                            "k_eff_vis_median": float(k_eff_vis.median().item()),
                            "delta_b_mean": float(delta_b.mean().item()),
                            "frac_gated_zero": float((h_vis <= log_k0).float().mean().item()),
                        }
                    )
                if float(eg_alpha) > 0.0 and bool((delta_b != 0).any().item()):
                    bias_vec = torch.zeros(
                        (bsz_cur, n_q_cur, q_len_cur, kv_len_cur),
                        dtype=torch.float32,
                        device=q.device,
                    )
                    bias_vec[..., vis_idx_t] = delta_b.unsqueeze(-1)
                    bias_additive_mask = bias_vec
        elif visual_logit_bias is not None:
            vis_spec, bias_val = visual_logit_bias
            kv_len_cur = int(k.shape[-2])
            bias_vec = torch.zeros((1, 1, 1, kv_len_cur), dtype=torch.float32, device=q.device)
            if torch.is_tensor(vis_spec) and vis_spec.dtype == torch.bool:
                bias_vec[..., vis_spec.to(device=q.device)] = float(bias_val)
            else:
                vis_idx_t = torch.as_tensor(vis_spec, dtype=torch.long, device=q.device)
                if vis_idx_t.numel() > 0:
                    bias_vec[..., vis_idx_t] = float(bias_val)
            bias_additive_mask = bias_vec

        # Optional exact FP32 dilution diagnostics (D_h, p_V, fixed-Q o_V0=(1-p_V)o_Mask).
        dilution_stats_sink = getattr(self, "dilution_stats_sink", None)
        dilution_vis_mask = getattr(self, "dilution_vis_mask", None)
        dilution_extra_masks = getattr(self, "dilution_extra_masks", None)
        if dilution_stats_sink is not None and dilution_vis_mask is not None:
            vm = dilution_vis_mask.to(device=q.device, dtype=torch.bool)
            if vm.ndim != 1 or int(vm.shape[0]) != int(k.shape[-2]):
                raise ValueError(
                    f"dilution_vis_mask shape {tuple(vm.shape)} does not match kv_len={int(k.shape[-2])}"
                )
            vis_pos_d = torch.nonzero(vm, as_tuple=False).flatten()
            nv_pos_d = torch.nonzero(~vm, as_tuple=False).flatten()
            extra_pos_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            if dilution_extra_masks:
                for m_name, m_tensor in dilution_extra_masks.items():
                    em = m_tensor.to(device=q.device, dtype=torch.bool)
                    if em.ndim != 1 or int(em.shape[0]) != int(k.shape[-2]):
                        raise ValueError(
                            f"dilution_extra_masks[{m_name!r}] shape {tuple(em.shape)} "
                            f"does not match kv_len={int(k.shape[-2])}"
                        )
                    extra_pos_map[str(m_name)] = (
                        torch.nonzero(em, as_tuple=False).flatten(),
                        torch.nonzero(~em, as_tuple=False).flatten(),
                    )
            d_h_list: list[float] = []
            p_v_list: list[float] = []
            h_old_list: list[float] = []
            k_eff_old_list: list[float] = []
            extra_p_lists: dict[str, list[float]] = {n: [] for n in extra_pos_map}
            extra_dh_lists: dict[str, list[float]] = {n: [] for n in extra_pos_map}
            max_err = 0.0
            n_heads = int(q.shape[1])
            g = self.num_key_value_groups
            for h_idx in range(n_heads):
                kv_h = h_idx // g
                q_h = q[0, h_idx].float()  # [Q, D]
                k_h = k[0, kv_h].float()  # [K, D]
                v_h = v[0, kv_h].float()  # [K, D]
                scores_h = torch.matmul(q_h, k_h.transpose(-2, -1)) * self.scaling
                if bias_additive_mask is not None:
                    scores_h = scores_h + bias_additive_mask[
                        0, 0 if bias_additive_mask.shape[1] == 1 else h_idx
                    ]
                if attention_mask is not None and torch.is_tensor(attention_mask):
                    am = attention_mask
                    if am.ndim == 4:
                        am_h = am[0, 0 if am.shape[1] == 1 else h_idx]
                    elif am.ndim == 3:
                        am_h = am[0]
                    else:
                        am_h = am
                    am_h = am_h.to(device=scores_h.device)
                    if am_h.dtype == torch.bool:
                        scores_h = scores_h.masked_fill(~am_h, float("-inf"))
                    else:
                        scores_h = scores_h + am_h.float()
                w_full: Optional[torch.Tensor] = None
                if vis_pos_d.numel() > 0 and nv_pos_d.numel() > 0:
                    s_vis_h = scores_h.index_select(-1, vis_pos_d)
                    lse_v = torch.logsumexp(s_vis_h, dim=-1)
                    lse_nv = torch.logsumexp(scores_h.index_select(-1, nv_pos_d), dim=-1)
                    d_h_vec = lse_v - lse_nv
                    p_v_vec = torch.sigmoid(d_h_vec)
                    d_h_list.extend(d_h_vec.tolist())
                    p_v_list.extend(p_v_vec.tolist())
                    lp_vis_h = torch.nn.functional.log_softmax(s_vis_h, dim=-1)
                    h_vis_vec = (-(lp_vis_h.exp() * lp_vis_h).sum(dim=-1)).clamp_min(0.0)
                    h_old_list.extend(h_vis_vec.tolist())
                    k_eff_old_list.extend(torch.exp(h_vis_vec).tolist())
                    w_full = torch.softmax(scores_h, dim=-1)
                    scores_mask = scores_h.clone()
                    scores_mask[:, vis_pos_d] = float("-inf")
                    w_mask = torch.softmax(scores_mask, dim=-1)
                    o_mask = torch.matmul(w_mask, v_h)
                    v_zero = v_h.clone()
                    v_zero[vis_pos_d] = 0.0
                    o_v0 = torch.matmul(w_full, v_zero)
                    err_h = float((o_v0 - (1.0 - p_v_vec.unsqueeze(-1)) * o_mask).abs().max().item())
                    if err_h > max_err:
                        max_err = err_h
                elif vis_pos_d.numel() > 0:
                    d_h_list.extend([float("inf")] * int(q_len))
                    p_v_list.extend([1.0] * int(q_len))
                    lp_vis_h = torch.nn.functional.log_softmax(
                        scores_h.index_select(-1, vis_pos_d), dim=-1
                    )
                    h_vis_vec = (-(lp_vis_h.exp() * lp_vis_h).sum(dim=-1)).clamp_min(0.0)
                    h_old_list.extend(h_vis_vec.tolist())
                    k_eff_old_list.extend(torch.exp(h_vis_vec).tolist())
                else:
                    d_h_list.extend([float("-inf")] * int(q_len))
                    p_v_list.extend([0.0] * int(q_len))
                if extra_pos_map:
                    if w_full is None:
                        w_full = torch.softmax(scores_h, dim=-1)
                    for m_name, (m_pos, nm_pos) in extra_pos_map.items():
                        if m_pos.numel() > 0 and nm_pos.numel() > 0:
                            extra_p_lists[m_name].extend(
                                w_full.index_select(-1, m_pos).sum(dim=-1).tolist()
                            )
                            lse_m = torch.logsumexp(scores_h.index_select(-1, m_pos), dim=-1)
                            lse_nm = torch.logsumexp(scores_h.index_select(-1, nm_pos), dim=-1)
                            extra_dh_lists[m_name].extend((lse_m - lse_nm).tolist())
                        elif m_pos.numel() > 0:
                            extra_p_lists[m_name].extend([1.0] * int(q_len))
                            extra_dh_lists[m_name].extend([float("inf")] * int(q_len))
                        else:
                            extra_p_lists[m_name].extend([0.0] * int(q_len))
                            extra_dh_lists[m_name].extend([float("-inf")] * int(q_len))
            dh_t = torch.tensor(d_h_list, dtype=torch.float32)
            pv_t = torch.tensor(p_v_list, dtype=torch.float32)
            finite_dh = dh_t[torch.isfinite(dh_t)]
            rec: dict[str, Any] = {
                "layer_idx": int(self.layer_idx),
                "n_vis": int(vis_pos_d.numel()),
                "n_nonvis": int(nv_pos_d.numel()),
                "d_h_mean": float(finite_dh.mean().item()) if finite_dh.numel() else float("nan"),
                "d_h_std": float(finite_dh.std(unbiased=False).item()) if finite_dh.numel() else float("nan"),
                "d_h_median": float(finite_dh.median().item()) if finite_dh.numel() else float("nan"),
                "p_v_mean": float(pv_t.mean().item()),
                "p_v_std": float(pv_t.std(unbiased=False).item()),
                "p_v_median": float(pv_t.median().item()),
                "max_abs_err": float(max_err),
            }
            if h_old_list:
                h_t = torch.tensor(h_old_list, dtype=torch.float32)
                ke_t = torch.tensor(k_eff_old_list, dtype=torch.float32)
                rec["h_old_mean"] = float(h_t.mean().item())
                rec["k_eff_old_mean"] = float(ke_t.mean().item())
            else:
                rec["h_old_mean"] = float("nan")
                rec["k_eff_old_mean"] = float("nan")
            for m_name in extra_pos_map:
                ep_t = torch.tensor(extra_p_lists[m_name], dtype=torch.float32)
                ed_t = torch.tensor(extra_dh_lists[m_name], dtype=torch.float32)
                fin_ed = ed_t[torch.isfinite(ed_t)]
                rec[f"p_{m_name}_mean"] = float(ep_t.mean().item())
                rec[f"d_h_{m_name}_mean"] = (
                    float(fin_ed.mean().item()) if fin_ed.numel() else float("nan")
                )
            dilution_stats_sink.append(rec)

        valid_queries = None
        if bias_additive_mask is not None:
            bias_q = bias_additive_mask.to(dtype=q.dtype)
            if attention_mask is None:
                merged_mask = bias_q
            elif torch.is_tensor(attention_mask):
                am = attention_mask.to(device=q.device)
                if am.dtype == torch.bool:
                    add_m = torch.zeros_like(am, dtype=q.dtype).masked_fill(~am, torch.finfo(q.dtype).min)
                    merged_mask = add_m + bias_q
                else:
                    merged_mask = am.to(dtype=q.dtype) + bias_q
            else:
                merged_mask = bias_q
            k_rep = k.repeat_interleave(self.num_key_value_groups, dim=1) if self.num_key_value_groups > 1 else k
            v_rep = v.repeat_interleave(self.num_key_value_groups, dim=1) if self.num_key_value_groups > 1 else v
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                q,
                k_rep,
                v_rep,
                attn_mask=merged_mask,
                dropout_p=0.0 if not self.training else self.attention_dropout,
                scale=self.scaling,
            ).transpose(1, 2)
            attn_weights = None
        elif self.config._attn_implementation == "flex_attention":
            kernel_options = dict(kwargs.pop("kernel_options", None) or {})
            backend = flex_attention_backend()
            if backend is not None:
                kernel_options["BACKEND"] = backend
            if "fwd_BLOCK_M" not in kernel_options and "BLOCK_M" not in kernel_options:
                kernel_options["fwd_BLOCK_M"] = 64
            if "fwd_BLOCK_N" not in kernel_options and "BLOCK_N" not in kernel_options:
                kernel_options["fwd_BLOCK_N"] = 64

            attn_output = compile_friendly_flex_attention(
                q,
                k,
                v,
                block_mask=attention_mask,
                enable_gqa=True,
                scale=self.scaling,
                kernel_options=kernel_options or None,
            ).transpose(1, 2)
            attn_weights = None
        else:
            attn_fn: Callable = eager_attention_forward
            if self.config._attn_implementation == "eager":
                attention_mask, valid_queries = _prepare_dflash_eager_mask(
                    attention_mask,
                    q.dtype,
                )
            else:
                attn_fn = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
                if self.config._attn_implementation == "sdpa":
                    attention_mask, valid_queries = _prepare_dflash_sdpa_mask(
                        attention_mask,
                        query_length=q_len,
                    )
            attn_output, attn_weights = attn_fn(
                self,
                q,
                k,
                v,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
            if valid_queries is not None and attn_weights is not None:
                attn_weights = attn_weights.masked_fill(~valid_queries, 0)
        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        if valid_queries is not None:
            attn_output = attn_output.masked_fill(
                ~valid_queries.any(dim=1),
                0,
            )
        return attn_output, attn_weights


class Qwen3DFlashDecoderLayer(GradientCheckpointingLayer):
    def __init__(
        self,
        config: Qwen3Config,
        layer_idx: int,
        kernels: DFlashKernels,
    ):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3DFlashAttention(
            config=config,
            layer_idx=layer_idx,
            kernels=kernels,
        )
        self.mlp = kernels.make_mlp(config)
        self.input_layernorm = kernels.make_rms_norm(
            config.hidden_size, config.rms_norm_eps
        )
        self.post_attention_layernorm = kernels.make_rms_norm(
            config.hidden_size, config.rms_norm_eps
        )

    def forward(
        self,
        target_hidden: Optional[torch.Tensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[
            Tuple[torch.Tensor, torch.Tensor]
        ] = None,  # necessary, but kept here for BC
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[
        torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]
    ]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            target_hidden=target_hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )[0]
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int):
    if num_draft_layers == 1:
        return [num_target_layers // 2]
    start = 1
    end = num_target_layers - 3
    span = end - start
    target_layer_ids = [
        int(round(start + (i * span) / (num_draft_layers - 1)))
        for i in range(num_draft_layers)
    ]
    return target_layer_ids


def extract_context_feature(
    hidden_states: list[torch.Tensor],
    layer_ids: Optional[list[int]],
) -> torch.Tensor:
    offset = 1
    selected_states = []
    for layer_id in layer_ids:
        selected_states.append(hidden_states[layer_id + offset])
    target_hidden = torch.cat(selected_states, dim=-1)
    return target_hidden


def normalize_draft_head_checkpoint_keys(*args, **kwargs):
    """Map checkpoint-only nested head names onto the direct module layout.

    Early Domino/DSpark checkpoints saved their auxiliary heads beneath a
    ``logit_head`` container. The live architecture no longer owns that wrapper,
    but those tensors remain valid and must not be dropped during warm start or
    full resume.
    """
    if len(args) == 8:
        state_dict, prefix = args[1], args[2]
    elif len(args) >= 2:
        state_dict, prefix = args[0], args[1]
    else:
        state_dict = kwargs.get("state_dict", {})
        prefix = kwargs.get("prefix", "")
    checkpoint_prefixes = (
        ("logit_head.prefix_gru.", "prefix_gru."),
        ("logit_head.embed_proj.", "embed_proj."),
        ("logit_head.markov_head.", "markov_head."),
        ("logit_head.confidence_head.", "confidence_head."),
    )
    for key in list(state_dict):
        if not key.startswith(prefix):
            continue
        local_key = key[len(prefix) :]
        for checkpoint_prefix, model_prefix in checkpoint_prefixes:
            if not local_key.startswith(checkpoint_prefix):
                continue
            normalized_key = prefix + model_prefix + local_key[len(checkpoint_prefix) :]
            if normalized_key not in state_dict:
                state_dict[normalized_key] = state_dict[key]
            state_dict.pop(key)
            break


@register_draft
class DFlashDraftModel(Qwen3PreTrainedModel):
    config_class = Qwen3Config
    _no_split_modules = ["Qwen3DFlashDecoderLayer"]

    def __init__(
        self,
        config,
        dflash_kernels: Optional[DFlashKernels] = None,
    ) -> None:
        super().__init__(config)
        self.config = config
        self.layer_types, self.sliding_window = resolve_dflash_attention_layout(config)
        kernels = dflash_kernels or DEFAULT_DFLASH_KERNELS
        self.layers = nn.ModuleList(
            [
                Qwen3DFlashDecoderLayer(config, layer_idx, kernels)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        dflash_config = getattr(config, "dflash_config", {}) or {}
        self.target_layer_ids = dflash_config.get(
            "target_layer_ids",
            build_target_layer_ids(config.num_target_layers, config.num_hidden_layers),
        )
        self.conditioning_type = dflash_config.get("conditioning_type")
        self.projector_type = dflash_config.get("projector_type", None)
        self.visual_target_layer_ids: tuple[int, ...] = ()
        self.text_target_layer_ids: tuple[int, ...] = tuple(self.target_layer_ids)
        if self.conditioning_type == "modality_specific":
            visual_ids = tuple(dflash_config.get("visual_target_layer_ids", ()))
            text_ids = tuple(dflash_config.get("text_target_layer_ids", ()))
            if len(visual_ids) != 5 or len(text_ids) != 5:
                raise ValueError(
                    "modality-specific DFlash requires five visual and five text target layers"
                )
            if any(not isinstance(value, int) or isinstance(value, bool) for value in (*visual_ids, *text_ids)):
                raise ValueError("modality-specific target layer IDs must be integers")
            if tuple(sorted(visual_ids)) != visual_ids or tuple(sorted(text_ids)) != text_ids:
                raise ValueError("modality-specific target layer IDs must be ascending")
            if set(visual_ids).intersection(text_ids):
                raise ValueError("visual and text target layers must be disjoint")
            if tuple(self.target_layer_ids) != text_ids:
                raise ValueError("target_layer_ids must match text_target_layer_ids")
            if any(
                layer_id < 0 or layer_id + 1 >= int(config.num_target_layers)
                for layer_id in (*visual_ids, *text_ids)
            ):
                raise ValueError("modality-specific target layer IDs exceed target depth")
            if self.projector_type not in (
                "shared_linear", "separate_linear", "direct_middle", "fixed_mean"
            ):
                raise ValueError(
                    "modality-specific DFlash projector_type must be shared_linear, "
                    "separate_linear, direct_middle, or fixed_mean"
                )
            self.visual_target_layer_ids = visual_ids
            self.text_target_layer_ids = text_ids
        self.norm = kernels.make_rms_norm(config.hidden_size, config.rms_norm_eps)
        if dflash_config.get("position_encoding") == "qwen2_5_vl_mrope":
            self.rotary_emb = Qwen25VLMultiModalRotaryEmbedding(config, dflash_config)
        else:
            self.rotary_emb = Qwen3RotaryEmbedding(config)
        feature_dim = len(self.target_layer_ids) * config.hidden_size
        if self.conditioning_type == "modality_specific" and self.projector_type == "separate_linear":
            self.visual_proj = nn.Linear(feature_dim, config.hidden_size, bias=False)
            self.text_proj = nn.Linear(feature_dim, config.hidden_size, bias=False)
        else:
            self.fc = nn.Linear(
                feature_dim,
                config.hidden_size,
                bias=False,
            )
        self.hidden_norm = kernels.make_rms_norm(
            config.hidden_size, config.rms_norm_eps
        )
        self.block_size = config.block_size
        self.mask_token_id = dflash_config.get("mask_token_id", None)
        self.pure_draft_prefix_len = dflash_config.get("pure_draft_prefix_len", 0)
        self.shift_label = dflash_config.get("shift_label", False)
        # Draft families can add checkpointed logits/confidence heads without
        # duplicating the shared DFlash backbone constructor. The base DFlash
        # implementation is a no-op; DSpark overrides this hook.
        self._init_draft_head(config, dflash_config)
        hook_fn = getattr(self, "register_load_state_dict_pre_hook", getattr(self, "_register_load_state_dict_pre_hook", None))
        if hook_fn is not None:
            hook_fn(normalize_draft_head_checkpoint_keys)
        self.post_init()

    def _init_draft_head(self, config, dflash_config: dict) -> None:
        del config, dflash_config

    def _project_target_hidden(
        self,
        target_hidden: torch.Tensor,
        visual_token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if target_hidden.shape[1] == 0:
            return target_hidden.new_empty(
                target_hidden.shape[0],
                0,
                self.config.hidden_size,
            )
        if (
            self.conditioning_type != "modality_specific"
            or self.projector_type == "shared_linear"
        ):
            return self.hidden_norm(self.fc(target_hidden))
        if visual_token_mask is None:
            raise ValueError(f"{self.projector_type} requires visual_token_mask")
        if visual_token_mask.dtype != torch.bool:
            raise ValueError("visual_token_mask must have boolean dtype")
        if tuple(visual_token_mask.shape) != tuple(target_hidden.shape[:-1]):
            raise ValueError(
                "visual_token_mask must match target_hidden token dimensions: "
                f"{tuple(visual_token_mask.shape)} != {tuple(target_hidden.shape[:-1])}"
            )
        hidden_size = self.config.hidden_size
        num_visual_layers = len(self.visual_target_layer_ids)
        feature_dim = num_visual_layers * hidden_size
        if target_hidden.shape[-1] != feature_dim:
            raise ValueError(
                "target_hidden must contain five packed target layers: "
                f"{target_hidden.shape[-1]} != {feature_dim}"
            )

        flat_hidden = target_hidden.reshape(-1, target_hidden.shape[-1])
        flat_visual_mask = visual_token_mask.reshape(-1)
        visual_indices = flat_visual_mask.nonzero(as_tuple=False).squeeze(-1)
        text_indices = (~flat_visual_mask).nonzero(as_tuple=False).squeeze(-1)
        visual_hidden = flat_hidden.index_select(0, visual_indices)
        text_hidden = flat_hidden.index_select(0, text_indices)
        if self.projector_type == "separate_linear":
            visual_rows = self.visual_proj(visual_hidden)
            text_rows = self.text_proj(text_hidden)
        else:
            visual_layers = visual_hidden.unflatten(-1, (num_visual_layers, hidden_size))
            if self.projector_type == "direct_middle":
                visual_rows = visual_layers[:, num_visual_layers // 2, :]
            else:
                visual_rows = visual_layers.mean(dim=1)
            # Keep the Phase 1 FC state key for direct warm-start and fine-tuning.
            text_rows = self.fc(text_hidden)
            visual_rows = visual_rows.to(dtype=text_rows.dtype)
        projected = text_rows.new_zeros(flat_hidden.shape[0], hidden_size)
        projected = projected.index_copy(0, visual_indices, visual_rows)
        projected = projected.index_copy(0, text_indices, text_rows)
        projected = projected.reshape(*target_hidden.shape[:-1], hidden_size)
        return self.hidden_norm(projected)

    def _extract_target_context(
        self,
        hidden_states: list[torch.Tensor],
        input_ids: torch.Tensor,
        target: nn.Module,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.conditioning_type != "modality_specific":
            return extract_context_feature(hidden_states, self.target_layer_ids), None

        visual_token_ids = set()
        for config in (
            getattr(target, "config", None),
            getattr(getattr(target, "config", None), "text_config", None),
        ):
            if config is None:
                continue
            for name in (
                "image_token_id",
                "image_token_index",
                "video_token_id",
                "video_token_index",
            ):
                value = getattr(config, name, None)
                if value is not None:
                    visual_token_ids.add(int(value))
        if not visual_token_ids:
            raise ValueError(
                "modality-specific inference requires image/video token IDs "
                "on the target config"
            )
        visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for token_id in visual_token_ids:
            visual_mask |= input_ids.eq(token_id)
        visual_hidden = extract_context_feature(
            hidden_states,
            list(self.visual_target_layer_ids),
        )
        text_hidden = extract_context_feature(
            hidden_states,
            list(self.text_target_layer_ids),
        )
        if visual_hidden.shape != text_hidden.shape:
            raise ValueError("visual and text target hidden states have different shapes")
        return torch.where(visual_mask.unsqueeze(-1), visual_hidden, text_hidden), visual_mask

    def apply_logits_head(
        self,
        base_logits: torch.Tensor,
        *,
        prev_token_ids: Optional[torch.Tensor] = None,
        prev_token_embeddings: Optional[torch.Tensor] = None,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        del prev_token_ids, prev_token_embeddings, hidden_states
        return base_logits

    def apply_markov_logits(
        self,
        base_logits: torch.Tensor,
        *,
        prev_token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.apply_logits_head(
            base_logits,
            prev_token_ids=prev_token_ids,
            hidden_states=hidden_states,
        )

    def predict_confidence(
        self,
        hidden_states: torch.Tensor,
        *,
        prev_token_ids: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        del hidden_states, prev_token_ids
        return None

    def _sample_draft_tokens(
        self,
        target: nn.Module,
        draft_hidden: torch.Tensor,
        block_output_ids: torch.LongTensor,
    ) -> torch.LongTensor:
        """Sample one speculative block from the draft-model hidden states.

        DFlash predicts the whole suffix in one LM-head call. Draft families
        with an auxiliary logits head can override this boundary without
        duplicating the target-cache and acceptance logic in ``spec_generate``.
        """
        draft_logits = self._compute_draft_logits(
            target,
            draft_hidden,
            block_output_ids,
        )
        return sample(draft_logits)

    def _compute_draft_logits(
        self,
        target: nn.Module,
        draft_hidden: torch.Tensor,
        block_output_ids: torch.LongTensor,
    ) -> torch.Tensor:
        """Return the raw vocabulary logits for one draft block."""
        del block_output_ids
        lm_head = getattr(target, "lm_head", None)
        if lm_head is None:
            lm_head = target.get_output_embeddings()
        return lm_head(draft_hidden[:, -self.block_size + 1 :, :])

    def forward(
        self,
        position_ids: torch.LongTensor,
        attention_mask: Optional[object] = None,
        noise_embedding: Optional[torch.Tensor] = None,
        target_hidden: Optional[torch.Tensor] = None,
        visual_token_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        hidden_states = noise_embedding
        target_hidden = self._project_target_hidden(
            target_hidden,
            visual_token_mask=visual_token_mask,
        )
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer_type, layer in zip(self.layer_types, self.layers):
            layer_attention_mask = (
                attention_mask[layer_type]
                if isinstance(attention_mask, dict)
                else attention_mask
            )
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden=target_hidden,
                attention_mask=layer_attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return self.norm(hidden_states)

    @torch.inference_mode()
    def spec_generate(
        self,
        target: nn.Module,
        input_ids: torch.LongTensor,
        max_new_tokens: int,
        stop_token_ids: list[int],
        temperature: float,
        *,
        position_ids: Optional[torch.LongTensor] = None,
        target_kwargs: Optional[dict] = None,
        visual_retention: Optional[float] = None,
        visual_keep_k: Optional[int] = None,
        iso_kv_budget: Optional[int] = None,
        iso_kv_policy: Optional[str] = None,
        visual_selector: str = "temporal_spatial",
        profile_timing: bool = False,
        zero_visual: bool = False,
        context_keep_callback: Optional[Any] = None,
        log_depth_diagnostics: bool = False,
    ):
        if zero_visual and (visual_retention is not None or visual_keep_k is not None or iso_kv_budget is not None):
            raise ValueError("Zero keeps all visual positions and cannot be combined with retention/keep_k/iso_kv")
        if sum(x is not None for x in (visual_retention, visual_keep_k, iso_kv_budget)) > 1:
            raise ValueError("Specify at most one of visual_retention, visual_keep_k, or iso_kv_budget")
        if iso_kv_budget is not None and iso_kv_policy is None:
            iso_kv_policy = "TextFirst"
        self.eval()
        num_input_tokens = input_ids.shape[1]
        max_length = num_input_tokens + max_new_tokens
        target_device = next(target.parameters()).device
        total_started = time.perf_counter()

        def synchronize_target_device() -> None:
            if profile_timing and target_device.type == "cuda":
                torch.cuda.synchronize(target_device)

        def start_device_timer():
            if profile_timing and target_device.type == "cuda":
                event = torch.cuda.Event(enable_timing=True)
                event.record(torch.cuda.current_stream(target_device))
                return event
            return time.perf_counter()

        def stop_device_timer(started):
            if profile_timing and target_device.type == "cuda":
                ended = torch.cuda.Event(enable_timing=True)
                ended.record(torch.cuda.current_stream(target_device))
                return started, ended
            return time.perf_counter() - started

        def timer_seconds(value):
            if isinstance(value, tuple):
                return value[0].elapsed_time(value[1]) / 1000.0
            return float(value)

        target_prefill_time = None
        visual_selection_time = 0.0
        draft_gather_time = 0.0
        draft_kv_read_bytes_total = 0
        draft_timers = []
        verifier_timers = []
        depth_diagnostics: list[dict[str, Any]] = []

        block_size = self.block_size
        if input_ids.shape[0] != 1:
            raise ValueError("DFlash HF inference currently supports batch size one")
        output_ids = torch.full(
            (1, max_length + block_size),
            self.mask_token_id,
            dtype=torch.long,
            device=target_device,
        )
        if position_ids is None:
            position_ids = torch.arange(
                output_ids.shape[1], device=target_device
            ).unsqueeze(0)
        else:
            position_ids = position_ids.to(device=target_device, dtype=torch.long)
            if position_ids.ndim == 2:
                if position_ids.shape != input_ids.shape:
                    raise ValueError("2-D position_ids must match input_ids")
                continuation = torch.arange(
                    position_ids[:, -1].item() + 1,
                    position_ids[:, -1].item() + 1 + output_ids.shape[1] - num_input_tokens,
                    device=target_device,
                ).view(1, -1)
                position_ids = torch.cat([position_ids, continuation], dim=1)
            elif position_ids.ndim == 3 and position_ids.shape[0] == 3:
                if position_ids.shape[1:] != input_ids.shape:
                    raise ValueError(
                        "3-D position_ids must have shape [3, 1, input_length]"
                    )
                starts = position_ids[:, :, -1:] + 1
                offsets = torch.arange(
                    output_ids.shape[1] - num_input_tokens,
                    device=target_device,
                ).view(1, 1, -1)
                continuation = starts + offsets
                position_ids = torch.cat([position_ids, continuation], dim=-1)
            else:
                raise ValueError(
                    "position_ids must have shape [1, input_length] or "
                    f"[3, 1, input_length], got {tuple(position_ids.shape)}"
                )

        past_key_values_target = DynamicCache()
        past_key_values_draft = DynamicCache()
        target_kv_bytes_peak = 0
        draft_kv_bytes_peak = 0

        target_input_embeddings = getattr(target, "get_input_embeddings", None)
        if callable(target_input_embeddings):
            target_embed_tokens = target_input_embeddings()
        else:
            target_embed_tokens = target.model.embed_tokens

        def forward_target(**kwargs):
            try:
                return target(**kwargs)
            except TypeError as exc:
                if "logits_to_keep" not in str(exc):
                    raise
                kwargs.pop("logits_to_keep", None)
                return target(**kwargs)

        # Prefill stage
        prefill_kwargs = dict(target_kwargs or {})
        prefill_kwargs.update(
            {
                "input_ids": input_ids,
                "position_ids": position_ids[..., :num_input_tokens],
                "past_key_values": past_key_values_target,
                "use_cache": True,
                "logits_to_keep": 1,
                "output_hidden_states": True,
            }
        )
        prefill_started = start_device_timer()
        output = forward_target(**prefill_kwargs)
        target_kv_bytes_peak = max(
            target_kv_bytes_peak, _cache_tensor_bytes(past_key_values_target)
        )

        output_ids[:, :num_input_tokens] = input_ids
        target_hidden, target_hidden_visual_mask = self._extract_target_context(
            output.hidden_states,
            input_ids,
            target,
        )
        target_prefill_timer = stop_device_timer(prefill_started)
        draft_prompt_positions = None
        retained_context_count = num_input_tokens
        visual_context_counts = None
        iso_kv_state = None
        if visual_retention is not None or visual_keep_k is not None or iso_kv_budget is not None or zero_visual:
            synchronize_target_device()
            selection_started = time.perf_counter()
            from src.infer.adaptive_visual_retention import (
                build_dynamic_iso_kv_state,
                select_visual_context_indices,
                visual_selection_metadata,
            )

            visual_token_ids = set()
            for config in (
                getattr(target, "config", None),
                getattr(getattr(target, "config", None), "text_config", None),
            ):
                if config is None:
                    continue
                for name in (
                    "image_token_id",
                    "image_token_index",
                    "video_token_id",
                    "video_token_index",
                ):
                    value = getattr(config, name, None)
                    if value is not None:
                        visual_token_ids.add(int(value))
            prompt_positions = position_ids[..., :num_input_tokens]
            sorted_visual_ids = sorted(visual_token_ids)
            target_visual_mask = target_hidden_visual_mask
            if target_visual_mask is None:
                target_visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
                for token_id in visual_token_ids:
                    target_visual_mask |= input_ids == token_id
            visual_positions_cpu = torch.nonzero(target_visual_mask[0], as_tuple=False).flatten().cpu()
            if zero_visual:
                context_keep_mask = torch.ones_like(input_ids, dtype=torch.bool)
                draft_prompt_positions = torch.nonzero(context_keep_mask[0], as_tuple=False).flatten()
                kept_visual_cpu = visual_positions_cpu
            elif iso_kv_budget is not None:
                iso_kv_state = build_dynamic_iso_kv_state(
                    context_length=num_input_tokens,
                    visual_positions=visual_positions_cpu,
                    position_ids=prompt_positions.cpu(),
                    iso_budget=int(iso_kv_budget),
                    iso_policy=str(iso_kv_policy or "TextFirst"),
                )
                draft_prompt_positions = iso_kv_state["prompt_keep_indices"].to(target_device)
                context_keep_mask = torch.zeros_like(input_ids, dtype=torch.bool)
                context_keep_mask[0, draft_prompt_positions] = True
                kept_visual_cpu = iso_kv_state["kept_vis_max"]
            elif visual_keep_k is not None:
                if visual_selector == "temporal_spatial":
                    draft_prompt_positions = select_visual_context_indices(
                        context_length=num_input_tokens,
                        visual_positions=visual_positions_cpu,
                        position_ids=prompt_positions.cpu(),
                        keep_visual_count=int(visual_keep_k),
                    ).to(target_device)
                    context_keep_mask = torch.zeros_like(input_ids, dtype=torch.bool)
                    context_keep_mask[0, draft_prompt_positions] = True
                    kept_visual_cpu = torch.nonzero(
                        target_visual_mask[0] & context_keep_mask[0], as_tuple=False
                    ).flatten().cpu()
                else:
                    raise ValueError(f"visual_keep_k requires temporal_spatial selector, got {visual_selector}")
            elif visual_retention == 0.0:
                context_keep_mask = torch.ones_like(input_ids, dtype=torch.bool)
                for token_id in sorted_visual_ids:
                    context_keep_mask &= input_ids != int(token_id)
                draft_prompt_positions = torch.nonzero(context_keep_mask[0], as_tuple=False).flatten()
                kept_visual_cpu = visual_positions_cpu[:0]
            elif float(visual_retention) >= 1.0:
                context_keep_mask = torch.ones_like(input_ids, dtype=torch.bool)
                draft_prompt_positions = torch.nonzero(context_keep_mask[0], as_tuple=False).flatten()
                kept_visual_cpu = visual_positions_cpu
            elif visual_selector == "temporal_spatial":
                draft_prompt_positions = select_visual_context_indices(
                    context_length=num_input_tokens,
                    visual_positions=visual_positions_cpu,
                    position_ids=prompt_positions.cpu(),
                    retention=float(visual_retention),
                ).to(target_device)
                context_keep_mask = torch.zeros_like(input_ids, dtype=torch.bool)
                context_keep_mask[0, draft_prompt_positions] = True
                kept_visual_cpu = torch.nonzero(
                    target_visual_mask[0] & context_keep_mask[0], as_tuple=False
                ).flatten().cpu()
            else:
                from specforge.algorithms.common.dflash_self_distill import (
                    build_visual_context_keep_mask,
                )
                context_keep_mask = build_visual_context_keep_mask(
                    input_ids,
                    prompt_positions,
                    visual_token_ids=sorted_visual_ids,
                    retention=visual_retention,
                    selector=visual_selector,
                )
                draft_prompt_positions = torch.nonzero(
                    context_keep_mask[0], as_tuple=False
                ).flatten()
                kept_visual_cpu = torch.nonzero(
                    target_visual_mask[0] & context_keep_mask[0], as_tuple=False
                ).flatten().cpu()
            retained_context_count = int(draft_prompt_positions.numel())
            visual_total = int(target_visual_mask.sum().item())
            visual_retained = int(kept_visual_cpu.numel())
            sel_meta = visual_selection_metadata(
                kept_visual_cpu, prompt_positions.cpu(), num_input_tokens
            )
            visual_context_counts = {
                "visual_tokens_total": visual_total,
                "visual_tokens_retained": visual_retained,
                "visual_retention_actual": (
                    visual_retained / visual_total if visual_total else 1.0
                ),
                **sel_meta,
            }
            if zero_visual:
                if not visual_total:
                    raise ValueError("Zero requires visual tokens in the draft prompt")
                target_hidden = target_hidden.masked_fill(
                    target_visual_mask.to(target_hidden.device).unsqueeze(-1), 0
                )
            else:
                target_hidden = target_hidden.index_select(
                    1, draft_prompt_positions.to(target_hidden.device)
                )
            if target_hidden_visual_mask is not None:
                target_hidden_visual_mask = target_hidden_visual_mask.index_select(
                    1, draft_prompt_positions.to(target_hidden_visual_mask.device)
                )
            draft_prompt_positions = draft_prompt_positions.to(position_ids.device)
            synchronize_target_device()
            visual_selection_time = time.perf_counter() - selection_started

        # Decode stage
        speculative_decode_started = start_device_timer()
        output_ids[:, num_input_tokens : num_input_tokens + 1] = sample(
            output.logits[:, -1:, :], temperature
        )
        prefill_emitted_stop = bool(
            stop_token_ids
            and any(
                bool((output_ids[:, num_input_tokens] == stop_token_id).any().item())
                for stop_token_id in stop_token_ids
            )
        )
        acceptance_lengths = []
        accepted_draft_lengths = []
        full_accepted_draft_lengths = []
        proposal_capacities = []
        valid_acceptance_rounds = []
        target_hidden_position_start = None
        start = input_ids.shape[1]
        while start < max_length and not prefill_emitted_stop:
            if max_length - start <= 1:
                break
            round_start = start
            proposal_capacity = min(block_size - 1, max_length - round_start - 1)
            block_output_ids = output_ids[:, start : start + block_size].clone()
            block_position_ids = position_ids[..., start : start + block_size]
            noise_embedding = target_embed_tokens(block_output_ids)
            if draft_prompt_positions is not None and target_hidden_position_start is None:
                draft_context_positions = position_ids[..., :num_input_tokens].index_select(
                    -1, draft_prompt_positions
                )
                draft_context_hidden = target_hidden
                draft_context_visual_mask = target_hidden_visual_mask
            elif draft_prompt_positions is not None:
                context_start = int(target_hidden_position_start)
                context_end = context_start + target_hidden.shape[1]
                if context_end != start:
                    raise RuntimeError(
                        "verified target features do not end at the next draft anchor: "
                        f"{context_end} != {start}"
                    )
                draft_context_positions = position_ids[..., context_start:context_end]
                draft_context_hidden = target_hidden
                draft_context_visual_mask = target_hidden_visual_mask
            else:
                draft_context_positions = None
                draft_context_hidden = target_hidden
                draft_context_visual_mask = target_hidden_visual_mask
            if draft_context_positions is not None:
                draft_position_ids = torch.cat(
                    (
                        draft_context_positions,
                        position_ids[..., start : start + block_size],
                    ),
                    dim=-1,
                )
            else:
                draft_position_ids = position_ids[
                    ...,
                    past_key_values_draft.get_seq_length() : start + block_size,
                ]
            draft_cache_len_pre = (
                retained_context_count + start - num_input_tokens
                if draft_prompt_positions is not None
                else start
            )
            keep_idx = None
            gather_t0 = time.perf_counter()
            if iso_kv_state is not None:
                from src.infer.adaptive_visual_retention import select_dynamic_iso_kv_indices
                keep_idx, _kv_v, _kv_t = select_dynamic_iso_kv_indices(
                    iso_kv_state,
                    gen_count=start - num_input_tokens,
                    device=target_device,
                )
            elif context_keep_callback is not None:
                keep_idx = context_keep_callback(
                    retained_context_count,
                    start - num_input_tokens,
                    draft_cache_len_pre,
                )
            if keep_idx is not None or iso_kv_state is not None or context_keep_callback is not None:
                draft_gather_time += time.perf_counter() - gather_t0
            active_kv_tokens = int(keep_idx.numel()) if keep_idx is not None else int(draft_cache_len_pre)
            elem_bytes = int(noise_embedding.element_size())
            n_draft_layers = len(self.layers)
            n_kv_heads = int(getattr(self.config, "num_key_value_heads", 0))
            h_dim = int(getattr(self.config, "head_dim", self.config.hidden_size // self.config.num_attention_heads))
            draft_kv_read_bytes_total += active_kv_tokens * n_draft_layers * 2 * n_kv_heads * h_dim * elem_bytes

            draft_started = start_device_timer()
            if keep_idx is not None:
                for layer in self.layers:
                    if getattr(layer, "self_attn", None) is not None:
                        layer.self_attn.context_keep_indices = keep_idx
            try:
                draft_hidden = self(
                    target_hidden=draft_context_hidden,
                    visual_token_mask=draft_context_visual_mask,
                    noise_embedding=noise_embedding,
                    position_ids=draft_position_ids,
                    past_key_values=past_key_values_draft,
                    use_cache=True,
                    is_causal=False,
                )
            finally:
                if keep_idx is not None:
                    for layer in self.layers:
                        if getattr(layer, "self_attn", None) is not None:
                            layer.self_attn.context_keep_indices = None
            draft_kv_bytes_peak = max(
                draft_kv_bytes_peak, _cache_tensor_bytes(past_key_values_draft)
            )
            draft_cache_length = (
                retained_context_count + start - num_input_tokens
                if draft_prompt_positions is not None
                else start
            )
            past_key_values_draft.crop(draft_cache_length)
            draft_logits_round = self._compute_draft_logits(
                target,
                draft_hidden,
                block_output_ids,
            )
            block_output_ids[:, 1:] = sample(draft_logits_round)
            draft_timers.append(stop_device_timer(draft_started))

            verifier_started = start_device_timer()
            output = forward_target(
                input_ids=block_output_ids,
                position_ids=block_position_ids,
                past_key_values=past_key_values_target,
                use_cache=True,
                output_hidden_states=True,
            )
            target_kv_bytes_peak = max(
                target_kv_bytes_peak, _cache_tensor_bytes(past_key_values_target)
            )

            posterior = sample(output.logits, temperature)
            acceptance_length = (
                (block_output_ids[:, 1:] == posterior[:, :-1])
                .cumprod(dim=1)
                .sum(dim=1)[0]
                .item()
            )
            verifier_timers.append(stop_device_timer(verifier_started))
            if log_depth_diagnostics:
                if acceptance_length < proposal_capacity:
                    rej_d = int(acceptance_length) + 1
                    bonus_tok = int(posterior[0, acceptance_length].item())
                    dl_row = draft_logits_round[0, rej_d - 1].float()
                    rej_rank = int((dl_row > dl_row[bonus_tok]).sum().item())
                    vp = output.logits[0, acceptance_length].float().softmax(dim=-1)
                    top2_v = torch.topk(vp, k=2).values
                    v_margin = float((top2_v[0] - top2_v[1]).item())
                    rej_cause = "out_of_topk" if rej_rank >= 1 else "unexpected_match"
                else:
                    rej_d = None
                    rej_rank = None
                    v_margin = None
                    rej_cause = "full_block_accepted"
                depth_diagnostics.append(
                    {
                        "round": len(accepted_draft_lengths),
                        "accepted_depth": int(acceptance_length),
                        "first_reject_depth": rej_d,
                        "verified_nodes": int(block_size),
                        "nodes_per_depth": [1] * int(proposal_capacity),
                        "reject_token_draft_rank": rej_rank,
                        "reject_cause": rej_cause,
                        "verifier_margin_at_reject": v_margin,
                        "active_draft_kv_tokens": active_kv_tokens,
                    }
                )
            output_ids[:, start : start + acceptance_length + 1] = block_output_ids[
                :, : acceptance_length + 1
            ]
            output_ids[:, start + acceptance_length + 1] = posterior[
                :, acceptance_length
            ]
            start += acceptance_length + 1
            past_key_values_target.crop(start)
            target_hidden, target_hidden_visual_mask = self._extract_target_context(
                output.hidden_states,
                block_output_ids,
                target,
            )
            target_hidden = target_hidden[:, : acceptance_length + 1, :]
            if target_hidden_visual_mask is not None:
                target_hidden_visual_mask = target_hidden_visual_mask[
                    :, : acceptance_length + 1
                ]
            accepted_in_output = min(acceptance_length, proposal_capacity)
            bonus_fits = round_start + accepted_in_output + 1 < max_length
            round_output_end = min(round_start + acceptance_length + 2, max_length)
            round_output = output_ids[0, round_start + 1 : round_output_end]
            emitted_count = int(round_output.numel())
            if stop_token_ids:
                for offset, token_id in enumerate(round_output.tolist()):
                    if token_id in stop_token_ids:
                        emitted_count = offset + 1
                        break
            accepted_in_output = min(accepted_in_output, emitted_count)
            effective_in_output = min(
                accepted_in_output + int(bonus_fits), emitted_count
            )
            acceptance_lengths.append(effective_in_output)
            accepted_draft_lengths.append(accepted_in_output)
            full_accepted_draft_lengths.append(
                min(acceptance_length, emitted_count)
            )
            proposal_capacities.append(proposal_capacity)
            emitted_round_tokens = round_output[:emitted_count].tolist()
            round_emitted_stop = bool(stop_token_ids) and any(
                token_id in stop_token_ids for token_id in emitted_round_tokens
            )
            round_reached_generation_limit = (
                round_start + 1 + emitted_count >= max_length
            )
            valid_acceptance_rounds.append(
                proposal_capacity == block_size - 1
                and not round_emitted_stop
                and not round_reached_generation_limit
            )
            target_hidden_position_start = start - (acceptance_length + 1)
            if stop_token_ids is not None and any(
                stop_token_id in output_ids[:, num_input_tokens:]
                for stop_token_id in stop_token_ids
            ):
                break
        speculative_decode_timer = stop_device_timer(speculative_decode_started)
        output_ids = output_ids[:, :max_length]
        output_ids = output_ids[:, output_ids[0] != self.mask_token_id]
        if stop_token_ids is not None:
            stop_token_ids = torch.tensor(stop_token_ids, device=output_ids.device)
            stop_token_indices = torch.isin(
                output_ids[0][num_input_tokens:], stop_token_ids
            ).nonzero(as_tuple=True)[0]
            if stop_token_indices.numel() > 0:
                output_ids = output_ids[
                    :, : num_input_tokens + stop_token_indices[0] + 1
                ]

        mean_accepted = (
            sum(accepted_draft_lengths) / len(accepted_draft_lengths)
            if accepted_draft_lengths
            else 0.0
        )
        mean_effective = (
            sum(acceptance_lengths) / len(acceptance_lengths)
            if acceptance_lengths
            else 0.0
        )
        if profile_timing:
            synchronize_target_device()
            target_prefill_time = timer_seconds(target_prefill_timer)
        draft_forward_time = (
            sum(timer_seconds(timer) for timer in draft_timers)
            if profile_timing
            else None
        )
        target_verifier_time = (
            sum(timer_seconds(timer) for timer in verifier_timers)
            if profile_timing
            else None
        )
        speculative_decode_time = (
            timer_seconds(speculative_decode_timer) if profile_timing else None
        )
        self.last_speculative_metrics = {
            "rounds": len(accepted_draft_lengths),
            "accepted_draft_tokens_per_round": accepted_draft_lengths,
            "full_accepted_draft_tokens_per_round": full_accepted_draft_lengths,
            "proposal_capacity_per_round": proposal_capacities,
            "effective_tokens_per_round": acceptance_lengths,
            "valid_acceptance_rounds": valid_acceptance_rounds,
            "tau_proposal": mean_accepted,
            "tau_effective": mean_effective,
            "target_prefill_time_s": target_prefill_time,
            "visual_selection_time_s": visual_selection_time,
            "draft_gather_time_s": draft_gather_time,
            "draft_forward_time_s": draft_forward_time,
            "target_verifier_time_s": target_verifier_time,
            "speculative_decode_time_s": speculative_decode_time,
            "speculative_total_time_s": (
                time.perf_counter() - total_started if profile_timing else None
            ),
            "target_kv_bytes_peak": target_kv_bytes_peak,
            "draft_kv_bytes_peak": draft_kv_bytes_peak,
            "draft_kv_resident_bytes": _cache_tensor_bytes(past_key_values_draft),
            "draft_kv_read_bytes_total": int(draft_kv_read_bytes_total),
            "cuda_peak_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(target_device))
                if target_device.type == "cuda"
                else 0
            ),
            "cuda_peak_reserved_bytes": (
                int(torch.cuda.max_memory_reserved(target_device))
                if target_device.type == "cuda"
                else 0
            ),
            **(
                {"depth_diagnostics": depth_diagnostics}
                if log_depth_diagnostics
                else {}
            ),
            **(visual_context_counts or {}),
        }

        return output_ids
