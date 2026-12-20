"""Runtime-isolated adapter for ViSpec-3B Visual x Text cross replay and free-running."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.nn.functional as F

from src.analyze.Validate_Sparrow_hypothesises.paper_baselines_lib import (
    load_and_patch_vispec_model,
)


def _clone_vispec_kv(past_kv: tuple[tuple[torch.Tensor, ...], ...] | None) -> list[list[torch.Tensor]] | None:
    if past_kv is None:
        return None
    return [[t.clone() if torch.is_tensor(t) else t for t in layer_kv] for layer_kv in past_kv]


def _slice_vispec_kv(
    past_kv: Sequence[Sequence[Any]],
    keep_indices: torch.Tensor,
) -> tuple[tuple[Any, ...], ...]:
    """Select context positions from ViSpec's 1-layer KV tuple without mutating it."""
    sliced_layers = []
    for layer_kv in past_kv:
        k = layer_kv[0]
        v = layer_kv[1]
        sel = keep_indices.to(device=k.device, dtype=torch.long)
        k_sel = k.index_select(2, sel)
        v_sel = v.index_select(2, sel)
        if len(layer_kv) == 3:
            sliced_layers.append((k_sel, v_sel, int(sel.numel())))
        else:
            sliced_layers.append((k_sel, v_sel))
    return tuple(sliced_layers)


@contextmanager
def vispec_text_retention_context(
    spec_layer: Any,
    *,
    prompt_text_count: int,
    policy: str | None,
) -> Iterator[None]:
    """Runtime hook on ViSpec's 1-layer draft decoder to enforce text retention during specgenerate."""
    if not policy:
        yield
        return

    layer0 = spec_layer.layers[0]
    orig_forward = layer0.forward

    def wrapped_forward(
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: tuple[torch.Tensor, ...] | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ):
        if past_key_value is not None and len(past_key_value) >= 2 and torch.is_tensor(past_key_value[0]):
            kv_len = int(past_key_value[0].shape[2])
            if kv_len > prompt_text_count and policy.startswith("recent:"):
                keep_recent = int(policy.split(":", 1)[1])
                # Keep visual/prompt summary prefix + recent generated tokens
                # Note: ViSpec compresses visual blocks to num_q=2 at prefill; we keep
                # the compressed prefill prefix and truncate generated history.
                gen_len = kv_len - prompt_text_count
                if gen_len > keep_recent:
                    drop_count = gen_len - keep_recent
                    keep_idx = torch.cat(
                        [
                            torch.arange(0, prompt_text_count, device=past_key_value[0].device),
                            torch.arange(prompt_text_count + drop_count, kv_len, device=past_key_value[0].device),
                        ]
                    )
                    past_key_value = _slice_vispec_kv((past_key_value,), keep_idx)[0]
                    if attention_mask is not None and attention_mask.shape[-1] == kv_len + hidden_states.shape[1]:
                        q_len = int(hidden_states.shape[1])
                        mask_idx = torch.cat(
                            [
                                keep_idx.to(attention_mask.device),
                                torch.arange(kv_len, kv_len + q_len, device=attention_mask.device),
                            ]
                        )
                        attention_mask = attention_mask.index_select(-1, mask_idx)
        return orig_forward(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )

    layer0.forward = wrapped_forward
    try:
        yield
    finally:
        layer0.forward = orig_forward


class ViSpecCrossAdapter:
    """Wrapper around official ViSpec-3B for paired Visual x Text cross replay."""

    def __init__(self, vispec_model: Any) -> None:
        self.model = vispec_model
        self.spec_layer = vispec_model.spec_layer
        self.base_model = vispec_model.base_model
        self.tree_depth = 3

    @classmethod
    def from_pretrained(
        cls,
        ckpt_dir: str | Path,
        *,
        base_model_path: str | Path = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "cuda:0",
        max_pos_embeddings: int = 32768,
    ) -> "ViSpecCrossAdapter":
        model = load_and_patch_vispec_model(
            ckpt_dir=ckpt_dir,
            device_str=device,
            base_model_path=base_model_path,
            max_pos_embeddings=max_pos_embeddings,
        )
        return cls(model)

    @torch.inference_mode()
    def replay_text_grid_on_trajectory(
        self,
        *,
        input_ids: torch.Tensor,
        target_output_ids: Sequence[int],
        target_last_h: torch.Tensor,
        visual_mask: torch.Tensor,
        text_policies: Sequence[str],
        anchors: Sequence[int] | None = None,
        visual_ablated: bool = False,
        block_horizon: int = 3,
    ) -> list[dict[str, Any]]:
        """Evaluate Text Retention policies on ViSpec's 1L draft head over a locked trajectory."""
        device = input_ids.device
        prompt_len = int(input_ids.shape[1])
        out_ids = [int(x) for x in target_output_ids]
        gen_len = len(out_ids)
        if gen_len < 2:
            return []

        lm_head = getattr(self.base_model, "lm_head", None) or self.base_model.get_output_embeddings()
        embed_fn = self.spec_layer.embed_tokens
        draft_dtype = next(self.spec_layer.parameters()).dtype

        # Build dense prefill + generated KV for ViSpec 1L
        anchor0 = torch.tensor([[out_ids[0]]], dtype=torch.long, device=device)
        if visual_ablated:
            keep_prompt = (~visual_mask[0]).nonzero(as_tuple=False).flatten()
            p_ids = input_ids.index_select(1, keep_prompt)
            p_h = target_last_h[:, :prompt_len, :].index_select(1, keep_prompt)
            p_next = torch.cat([p_ids[:, 1:], anchor0], dim=1)
            img_mask_arg = None
        else:
            p_ids = input_ids
            p_h = target_last_h[:, :prompt_len, :]
            p_next = torch.cat([p_ids[:, 1:], anchor0], dim=1)
            # ViSpec expects image_mask shifted or matching prompt; pass original visual_mask
            img_mask_arg = torch.cat(
                [visual_mask, torch.zeros((1, 1), dtype=torch.bool, device=device)], dim=1
            )

        self.spec_layer.reset_kv()
        self.spec_layer.stable_kv = None
        prefill_out, dense_kv = self.spec_layer(
            p_h.to(dtype=draft_dtype),
            input_ids=p_next,
            use_cache=True,
            image_mask=img_mask_arg,
        )
        # dense_kv is tuple of 1 layer: (k, v[, real_len])
        prefill_kv_len = int(dense_kv[0][0].shape[2])
        # Track which positions in dense_kv belong to visual vs prompt_text vs gen_text
        if visual_ablated:
            vis_kv_indices = torch.empty(0, dtype=torch.long, device=device)
            prompt_txt_kv_indices = torch.arange(prefill_kv_len, dtype=torch.long, device=device)
        else:
            # ImgAdaptor compacts visual spans into num_q=2 tokens; identify non-text slots
            # Since ViSpec outputs compressed tokens interleaved, prompt_txt_count = non-visual tokens
            prompt_txt_count = int((~visual_mask[0]).sum().item())
            vis_kv_count = max(0, prefill_kv_len - prompt_txt_count)
            vis_kv_indices = torch.arange(vis_kv_count, dtype=torch.long, device=device)
            prompt_txt_kv_indices = torch.arange(vis_kv_count, prefill_kv_len, dtype=torch.long, device=device)

        # Advance dense_kv across all generated tokens once
        if gen_len > 1:
            gen_h = target_last_h[:, prompt_len : prompt_len + gen_len - 1, :].to(dtype=draft_dtype)
            gen_next = torch.tensor([out_ids[1:]], dtype=torch.long, device=device)
            gen_out, dense_kv = self.spec_layer(
                gen_h,
                input_ids=gen_next,
                past_key_values=dense_kv,
                use_cache=True,
            )
            all_root_h = torch.cat([prefill_out[:, -1:, :], gen_out], dim=1)
        else:
            all_root_h = prefill_out[:, -1:, :]

        # Evaluate at requested anchors (default stride 4)
        anchor_list = (
            [int(a) for a in anchors if 0 <= int(a) < gen_len - 1]
            if anchors is not None
            else list(range(0, gen_len - 1, 4))
        )
        results: list[dict[str, Any]] = []
        vis_tag = "V_NO_IMG" if visual_ablated else "V_IMGADPT"
        layer0 = self.spec_layer.layers[0]

        for anchor_pos in anchor_list:
            kv_limit = prefill_kv_len + anchor_pos
            gen_kv_indices = torch.arange(prefill_kv_len, kv_limit, dtype=torch.long, device=device)
            rem = min(block_horizon, gen_len - 1 - anchor_pos)
            if rem <= 0:
                continue

            for t_policy in text_policies:
                kept_txt = _resolve_text_indices_for_vispec(
                    prompt_txt_kv_indices=prompt_txt_kv_indices,
                    gen_kv_indices=gen_kv_indices,
                    policy=t_policy,
                    device=device,
                )
                keep_idx = torch.cat([vis_kv_indices, kept_txt], dim=0).sort().values
                sub_kv = _slice_vispec_kv(dense_kv, keep_idx)

                # Slot 1..rem greedy rollout from sliced context
                cur_h = all_root_h[:, anchor_pos : anchor_pos + 1, :]
                cur_kv = sub_kv
                matches = []
                for s in range(rem):
                    if s == 0:
                        # Recompute slot 1 conditioned on sliced KV using anchor token
                        in_tok = torch.tensor([[out_ids[anchor_pos]]], dtype=torch.long, device=device)
                        in_h = target_last_h[:, prompt_len + anchor_pos - 1 : prompt_len + anchor_pos, :] if anchor_pos > 0 else target_last_h[:, prompt_len - 1 : prompt_len, :]
                        step_out, cur_kv = self.spec_layer(
                            in_h.to(dtype=draft_dtype),
                            input_ids=in_tok,
                            past_key_values=cur_kv,
                            use_cache=True,
                        )
                        cur_h = step_out[:, -1:, :]
                    else:
                        in_tok = torch.tensor([[out_ids[anchor_pos + s]]], dtype=torch.long, device=device)
                        step_out, cur_kv = self.spec_layer(
                            cur_h.to(dtype=draft_dtype),
                            input_ids=in_tok,
                            past_key_values=cur_kv,
                            use_cache=True,
                        )
                        cur_h = step_out[:, -1:, :]
                    logits = lm_head(cur_h)[0, 0].float()
                    top1 = int(logits.argmax().item())
                    matches.append(int(top1 == out_ids[anchor_pos + s + 1]))

                accepted = 0
                for m in matches:
                    if m:
                        accepted += 1
                    else:
                        break
                results.append(
                    {
                        "visual_arm": vis_tag,
                        "text_arm": t_policy,
                        "anchor_position": int(anchor_pos),
                        "accepted_prefix_tokens": int(accepted),
                        "proposal_matches": matches,
                        "kept_visual_count": int(vis_kv_indices.numel()),
                        "kept_text_count": int(kept_txt.numel()),
                    }
                )
        return results


def _resolve_text_indices_for_vispec(
    *,
    prompt_txt_kv_indices: torch.Tensor,
    gen_kv_indices: torch.Tensor,
    policy: str,
    device: torch.device,
) -> torch.Tensor:
    all_txt = torch.cat([prompt_txt_kv_indices, gen_kv_indices], dim=0)
    if policy in ("T_P100", "T_FULL"):
        return all_txt
    if policy.startswith("T_P"):
        pct = float(policy[3:]) / 100.0
        n_keep = max(1, round(int(all_txt.numel()) * pct))
        return all_txt[-n_keep:]
    if policy.startswith("T_R"):
        k = int(policy[3:])
        kept_gen = gen_kv_indices[-k:] if k > 0 else gen_kv_indices[:0]
        return torch.cat([prompt_txt_kv_indices, kept_gen], dim=0)
    if policy == "T_NOPROMPT_FULLGEN":
        kept_p = prompt_txt_kv_indices[-2:] if prompt_txt_kv_indices.numel() >= 2 else prompt_txt_kv_indices
        return torch.cat([kept_p, gen_kv_indices], dim=0)
    raise ValueError(f"Unsupported ViSpec text policy: {policy}")
