"""PyTorch-native FlashAttention-2 + Split-KV FlashDecoding backend for VDFlash.

Supports all speculative decoding attention patterns without requiring an
external ``flash-attn`` wheel or materializing giant ``[1, 1, Q, K_past]``
4D attention masks / ``repeat_kv`` copies:

1. Target ViT & Prefill (``Q == K`` or ``attention_mask is None``): uses
   PyTorch's built-in ``SDPBackend.FLASH_ATTENTION`` with native GQA.
2. Target AR Decode (``Q == 1``): uses ``SDPBackend.FLASH_ATTENTION`` with
   ``enable_gqa=True`` and ``attn_mask=None``.
3. Target Linear Verify (``Q > 1, K_past > 0, is_causal=True``): splits KV into
   fully visible ``K_past`` (FlashAttention with LSE and native GQA) and tiny
   ``Q x Q`` lower-triangular causal self-attention, merged via exact FP32
   log-sum-exp.
4. Target Tree Verify (``Q > 1, K_past > 0`` with explicit 4D ``tree_mask``):
   runs FlashAttention over ``K_past`` (unmasked prefix for ``B=1`` cache) and
   applies only the tiny ``[Q, Q]`` sub-mask on new tokens before exact LSE merge.
5. Draft Forward (``is_causal=False``): uses FlashAttention with native GQA.
"""

from __future__ import annotations

import functools
import math
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

VDFLASH_FA_NAME = "vdflash_fa"
VDFLASH_FA_STATS: dict[str, int] = {
    "split_kv_tree": 0,
    "split_kv_linear": 0,
    "sdpa_flash_unmasked": 0,
    "sdpa_fallback": 0,
}


def reset_vdflash_fa_stats() -> None:
    """Reset module-level ``vdflash_fa`` kernel dispatch counters."""
    for key in VDFLASH_FA_STATS:
        VDFLASH_FA_STATS[key] = 0


def get_vdflash_fa_stats() -> dict[str, int]:
    """Return a snapshot of ``vdflash_fa`` kernel dispatch counters."""
    return dict(VDFLASH_FA_STATS)


@functools.lru_cache(maxsize=64)
def _cached_tril_mask(q_len: int, device_str: str) -> torch.Tensor:
    return torch.tril(
        torch.ones((1, 1, q_len, q_len), dtype=torch.bool, device=torch.device(device_str))
    )


def _split_kv_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sub_mask: Optional[torch.Tensor],
    *,
    dropout: float,
    scaling: float,
) -> tuple[torch.Tensor, None]:
    """Compute exact attention via FlashAttention on K_past + tiny QxQ merge."""

    _bsz, n_heads, q_len, _head_dim = query.shape
    n_kv_heads = key.shape[1]
    kv_len = key.shape[2]
    k_past = kv_len - q_len

    out_p, lse_p, *_ = torch.ops.aten._flash_attention_forward(
        query.transpose(1, 2),
        key[:, :, :k_past, :].transpose(1, 2),
        value[:, :, :k_past, :].transpose(1, 2),
        None,
        None,
        q_len,
        k_past,
        dropout,
        False,
        False,
        scale=scaling,
    )
    out_p = out_p.transpose(1, 2)  # (B, Hq, Q, D)

    g = n_heads // n_kv_heads
    k_new = key[:, :, k_past:, :]
    v_new = value[:, :, k_past:, :]
    if g > 1:
        k_new = k_new.repeat_interleave(g, dim=1)
        v_new = v_new.repeat_interleave(g, dim=1)

    scores = torch.matmul(query.float(), k_new.float().transpose(-2, -1)) * scaling
    if sub_mask is not None:
        scores = scores.masked_fill(~sub_mask, float("-inf"))
    lse_n = torch.logsumexp(scores, dim=-1)  # (B, Hq, Q)
    w_n = torch.softmax(scores, dim=-1)
    out_n = torch.matmul(w_n, v_new.float())

    m = torch.maximum(lse_p, lse_n)
    ep = torch.exp(lse_p - m).unsqueeze(-1)
    en = torch.exp(lse_n - m).unsqueeze(-1)
    out = ((ep * out_p.float() + en * out_n) / (ep + en)).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def vdflash_fa_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Registered attention kernel for ``ALL_ATTENTION_FUNCTIONS['vdflash_fa']``."""

    del kwargs
    bsz, n_heads, q_len, head_dim = query.shape
    n_kv_heads = key.shape[1]
    kv_len = key.shape[2]
    if scaling is None:
        scaling = 1.0 / math.sqrt(head_dim)
    causal_flag = getattr(module, "is_causal", True) if is_causal is None else bool(is_causal)
    k_past = kv_len - q_len

    # Tree or explicit 4D mask during B=1 cached verification:
    # past KV entries [0..k_past) are all valid/visible; apply only sub_mask on [k_past..kv_len).
    if (
        attention_mask is not None
        and attention_mask.ndim == 4
        and k_past > 0
        and bsz == 1
        and query.is_cuda
    ):
        trimmed_mask = attention_mask[:, :, :, :kv_len]
        sub_mask = trimmed_mask[:, :, :, k_past:]
        if sub_mask.dtype != torch.bool:
            sub_mask = sub_mask == 0
        VDFLASH_FA_STATS["split_kv_tree"] += 1
        return _split_kv_flash_attention(
            query, key, value, sub_mask, dropout=dropout, scaling=scaling
        )

    # Unmasked paths (Prefill Q==K, AR Decode Q==1, Linear Verify Q>1, Draft is_causal=False)
    if attention_mask is None and query.is_cuda:
        if q_len == 1 or (not causal_flag) or (k_past == 0):
            VDFLASH_FA_STATS["sdpa_flash_unmasked"] += 1
            with sdpa_kernel(
                [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
            ):
                out = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    dropout_p=dropout,
                    scale=scaling,
                    is_causal=(causal_flag and q_len > 1 and k_past == 0),
                    enable_gqa=(n_heads != n_kv_heads),
                )
            return out.transpose(1, 2).contiguous(), None
        # Linear causal verification (Q > 1, K_past > 0, no 4D mask needed)
        if bsz == 1:
            VDFLASH_FA_STATS["split_kv_linear"] += 1
            sub_mask = _cached_tril_mask(q_len, str(query.device))
            return _split_kv_flash_attention(
                query, key, value, sub_mask, dropout=dropout, scaling=scaling
            )

    # General fallback (CPU, padded 2D/4D batch, or K_past==0 with explicit 4D mask)
    VDFLASH_FA_STATS["sdpa_fallback"] += 1
    sdpa_kwargs: dict[str, Any] = {}
    if n_heads != n_kv_heads:
        if attention_mask is None:
            sdpa_kwargs["enable_gqa"] = True
        else:
            g = n_heads // n_kv_heads
            key = key.repeat_interleave(g, dim=1)
            value = value.repeat_interleave(g, dim=1)
    if attention_mask is not None and attention_mask.ndim == 4:
        attention_mask = attention_mask[:, :, :, :kv_len]
    out = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=dropout,
        scale=scaling,
        is_causal=(causal_flag and q_len > 1 and attention_mask is None and k_past == 0),
        **sdpa_kwargs,
    )
    return out.transpose(1, 2).contiguous(), None


def register_vdflash_fa() -> str:
    """Register ``vdflash_fa`` in Transformers' ``ALL_ATTENTION_FUNCTIONS``."""
    ALL_ATTENTION_FUNCTIONS[VDFLASH_FA_NAME] = vdflash_fa_forward
    return VDFLASH_FA_NAME


def resolve_attn_implementation(requested: str) -> str:
    """Resolve CLI ``--attn-implementation`` to a supported runtime backend."""

    if requested == "flash_attention_2":
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except ImportError:
            register_vdflash_fa()
            return VDFLASH_FA_NAME
    if requested == VDFLASH_FA_NAME:
        register_vdflash_fa()
        return VDFLASH_FA_NAME
    return requested


def apply_attn_implementation(model: Any, attn_implementation: str) -> str:
    """Apply resolved attention backend recursively to a loaded HF/Draft model."""

    resolved = resolve_attn_implementation(attn_implementation)
    if resolved == VDFLASH_FA_NAME:
        register_vdflash_fa()
    for cfg in (
        getattr(model, "config", None),
        getattr(getattr(model, "config", None), "text_config", None),
        getattr(getattr(model, "config", None), "vision_config", None),
    ):
        if cfg is not None and hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = resolved
    for mod in model.modules():
        cfg = getattr(mod, "config", None)
        if cfg is not None and hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = resolved
    return resolved


__all__ = [
    "VDFLASH_FA_NAME",
    "VDFLASH_FA_STATS",
    "apply_attn_implementation",
    "get_vdflash_fa_stats",
    "register_vdflash_fa",
    "reset_vdflash_fa_stats",
    "resolve_attn_implementation",
    "vdflash_fa_forward",
]
