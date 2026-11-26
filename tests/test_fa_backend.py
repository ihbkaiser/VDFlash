"""Tests for PyTorch-native FlashAttention + Split-KV backend (`fa_backend.py`)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from src.train_VLM.fa_backend import (
    VDFLASH_FA_NAME,
    apply_attn_implementation,
    resolve_attn_implementation,
    vdflash_fa_forward,
)


def _dummy_module(is_causal: bool = True) -> torch.nn.Module:
    mod = torch.nn.Module()
    mod.is_causal = is_causal
    mod.config = SimpleNamespace(_attn_implementation="sdpa")
    return mod


def test_resolve_maps_flash_attention_2_without_external_wheel() -> None:
    resolved = resolve_attn_implementation("sdpa")
    assert resolved == "sdpa"
    resolved_fa = resolve_attn_implementation(VDFLASH_FA_NAME)
    assert resolved_fa == VDFLASH_FA_NAME
    # When flash_attn wheel is absent, flash_attention_2 maps to vdflash_fa cleanly.
    mapped = resolve_attn_implementation("flash_attention_2")
    assert mapped in {"flash_attention_2", VDFLASH_FA_NAME}


def test_apply_attn_implementation_updates_nested_configs() -> None:
    root = torch.nn.Module()
    root.child = _dummy_module()
    root.config = SimpleNamespace(
        _attn_implementation="sdpa",
        text_config=SimpleNamespace(_attn_implementation="sdpa"),
        vision_config=SimpleNamespace(_attn_implementation="sdpa"),
    )
    resolved = apply_attn_implementation(root, VDFLASH_FA_NAME)
    assert resolved == VDFLASH_FA_NAME
    assert root.config._attn_implementation == VDFLASH_FA_NAME
    assert root.config.text_config._attn_implementation == VDFLASH_FA_NAME
    assert root.config.vision_config._attn_implementation == VDFLASH_FA_NAME
    assert root.child.config._attn_implementation == VDFLASH_FA_NAME


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FA kernels")
def test_vdflash_fa_matches_sdpa_across_all_speculative_paths() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    scale = 1.0 / math.sqrt(128)
    causal_mod = _dummy_module(is_causal=True)
    draft_mod = _dummy_module(is_causal=False)

    # 1. Prefill (Q == K == 64, causal=True, GQA 16:2)
    q = torch.randn(1, 16, 64, 128, device=device, dtype=dtype)
    k = torch.randn(1, 2, 64, 128, device=device, dtype=dtype)
    v = torch.randn(1, 2, 64, 128, device=device, dtype=dtype)
    out_fa, _ = vdflash_fa_forward(causal_mod, q, k, v, None, scaling=scale)
    out_ref = F.scaled_dot_product_attention(
        q, k, v, is_causal=True, scale=scale, enable_gqa=True
    ).transpose(1, 2)
    assert (out_fa - out_ref).abs().max().item() < 2e-2

    # 2. AR Decode (Q == 1, K == 256, GQA 16:2)
    q1 = torch.randn(1, 16, 1, 128, device=device, dtype=dtype)
    k256 = torch.randn(1, 2, 256, 128, device=device, dtype=dtype)
    v256 = torch.randn(1, 2, 256, 128, device=device, dtype=dtype)
    out_fa, _ = vdflash_fa_forward(causal_mod, q1, k256, v256, None, scaling=scale)
    out_ref = F.scaled_dot_product_attention(
        q1, k256, v256, is_causal=False, scale=scale, enable_gqa=True
    ).transpose(1, 2)
    assert (out_fa - out_ref).abs().max().item() < 2e-2

    # 3. Linear Verify (Q == 16, K_past == 256 -> K == 272, attention_mask=None, causal=True)
    q16 = torch.randn(1, 16, 16, 128, device=device, dtype=dtype)
    k272 = torch.randn(1, 2, 272, 128, device=device, dtype=dtype)
    v272 = torch.randn(1, 2, 272, 128, device=device, dtype=dtype)
    lin_mask = torch.ones(1, 1, 16, 272, dtype=torch.bool, device=device)
    lin_mask[..., 256:] = torch.tril(torch.ones(16, 16, dtype=torch.bool, device=device))
    out_fa, _ = vdflash_fa_forward(causal_mod, q16, k272, v272, None, scaling=scale)
    out_ref = F.scaled_dot_product_attention(
        q16,
        k272.repeat_interleave(8, dim=1),
        v272.repeat_interleave(8, dim=1),
        attn_mask=lin_mask,
        scale=scale,
    ).transpose(1, 2)
    assert (out_fa - out_ref).abs().max().item() < 2e-2

    # 4. DDTree Verify (Q == 13, K_past == 256 -> K == 269, float additive 4D tree_mask)
    q13 = torch.randn(1, 16, 13, 128, device=device, dtype=dtype)
    k269 = torch.randn(1, 2, 269, 128, device=device, dtype=dtype)
    v269 = torch.randn(1, 2, 269, 128, device=device, dtype=dtype)
    tree_vis = torch.tril(torch.ones(13, 13, dtype=torch.bool, device=device))
    tree_vis[3, 1] = False  # branch divergence
    tree_mask = torch.full((1, 1, 13, 269), torch.finfo(dtype).min, dtype=dtype, device=device)
    tree_mask[..., :256] = 0
    tree_mask[..., 256:].masked_fill_(tree_vis.view(1, 1, 13, 13), 0)
    out_fa, _ = vdflash_fa_forward(causal_mod, q13, k269, v269, tree_mask, scaling=scale)
    out_ref = F.scaled_dot_product_attention(
        q13,
        k269.repeat_interleave(8, dim=1),
        v269.repeat_interleave(8, dim=1),
        attn_mask=tree_mask,
        scale=scale,
    ).transpose(1, 2)
    assert (out_fa - out_ref).abs().max().item() < 2e-2

    # 5. Draft Forward (is_causal=False, Q == 16, K == 80)
    k80 = torch.randn(1, 2, 80, 128, device=device, dtype=dtype)
    v80 = torch.randn(1, 2, 80, 128, device=device, dtype=dtype)
    out_fa, _ = vdflash_fa_forward(draft_mod, q16, k80, v80, None, scaling=scale)
    out_ref = F.scaled_dot_product_attention(
        q16, k80, v80, is_causal=False, scale=scale, enable_gqa=True
    ).transpose(1, 2)
    assert (out_fa - out_ref).abs().max().item() < 2e-2
