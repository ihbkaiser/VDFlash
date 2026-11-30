import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn
from transformers import Qwen3Config

from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel
from specforge.modeling.draft.dflash import (
    DFlashDraftModel,
    Qwen25VLMultiModalRotaryEmbedding,
    resolve_dflash_attention_layout,
)


def _draft_config(layer_types, sliding_window=None):
    config = Qwen3Config(
        architectures=["DFlashDraftModel"],
        block_size=2,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=len(layer_types),
        num_target_layers=6,
        head_dim=4,
        max_position_embeddings=64,
        vocab_size=32,
        layer_types=list(layer_types),
        sliding_window=sliding_window,
        use_sliding_window=sliding_window is not None,
    )
    config._attn_implementation = "sdpa"
    return config


class _CaptureLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_mask = None

    def forward(self, *, hidden_states, attention_mask, **_):
        self.attention_mask = attention_mask
        return hidden_states


class _RotaryStub(nn.Module):
    def forward(self, *_):
        return (torch.empty(0), torch.empty(0))


class _ReturnContext(nn.Module):
    def forward(self, *, hidden_states, target_hidden, **_):
        return target_hidden


class _MaskCaptureDraft(nn.Module):
    sliding_window = None

    def __init__(self):
        super().__init__()
        self.visual_token_mask = None

    def forward(self, *, target_hidden, visual_token_mask=None, **_):
        self.visual_token_mask = visual_token_mask
        return target_hidden.new_zeros(target_hidden.shape[0], 1, target_hidden.shape[-1])


class _EosTarget(nn.Module):
    def __init__(self, eos_token_id=7):
        super().__init__()
        self.embedding = nn.Embedding(8, 4)
        self.eos_token_id = eos_token_id
        self.forward_calls = 0

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, *, input_ids, past_key_values, **_):
        self.forward_calls += 1
        key = torch.zeros(1, 1, input_ids.shape[1], 2)
        past_key_values.update(key, key, 0)
        logits = torch.zeros(1, input_ids.shape[1], 8)
        logits[..., self.eos_token_id] = 1.0
        hidden = torch.zeros(1, input_ids.shape[1], 4)
        return SimpleNamespace(logits=logits, hidden_states=(hidden,))


class _EosDraft(nn.Module):
    spec_generate = DFlashDraftModel.spec_generate
    block_size = 4
    mask_token_id = 6

    def _extract_target_context(self, hidden_states, *_):
        return hidden_states[0], None

    def forward(self, *, noise_embedding, **_):
        return noise_embedding

    def _sample_draft_tokens(self, target, hidden, draft_ids):
        del target, hidden
        return torch.zeros_like(draft_ids[:, 1:])


class _GreedyQwenVLTarget(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(image_token_id=4, video_token_id=5)
        self.embedding = nn.Embedding(32, 8)
        self.lm_head = nn.Linear(8, 32)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.bias.zero_()
            self.lm_head.bias[3] = 1.0

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, *, input_ids, past_key_values, **_):
        hidden = self.embedding(input_ids)
        key = hidden.unsqueeze(1)
        past_key_values.update(key, key, 0)
        return SimpleNamespace(
            logits=self.lm_head(hidden),
            hidden_states=tuple(hidden + layer for layer in range(13)),
        )


def _capture_model(layer_types, sliding_window=None):
    model = DFlashDraftModel(_draft_config(layer_types, sliding_window))
    capture_layers = [_CaptureLayer() for _ in layer_types]
    model.layers = nn.ModuleList(capture_layers)
    model.fc = nn.Identity()
    model.hidden_norm = nn.Identity()
    model.norm = nn.Identity()
    model.rotary_emb = _RotaryStub()
    return model, capture_layers


def _forward(model, attention_mask):
    noise_embedding = torch.randn(1, 2, model.config.hidden_size)
    target_hidden = torch.randn(1, 4, model.config.hidden_size)
    position_ids = torch.arange(6).unsqueeze(0)
    return model(
        position_ids=position_ids,
        noise_embedding=noise_embedding,
        target_hidden=target_hidden,
        attention_mask=attention_mask,
    )


class TestDFlashSlidingDispatch(unittest.TestCase):
    def test_spec_generate_stops_when_prefill_emits_stop_token(self):
        target = _EosTarget(eos_token_id=7)
        draft = _EosDraft()

        output = draft.spec_generate(
            target,
            torch.tensor([[1, 2]]),
            max_new_tokens=8,
            stop_token_ids=[7],
            temperature=0.0,
            profile_timing=True,
        )

        self.assertEqual(output.tolist(), [[1, 2, 7]])
        self.assertEqual(target.forward_calls, 1)
        self.assertEqual(draft.last_speculative_metrics["rounds"], 0)
        self.assertEqual(draft.last_speculative_metrics["tau_effective"], 0.0)
        self.assertEqual(draft.last_speculative_metrics["valid_acceptance_rounds"], [])
        self.assertGreaterEqual(
            draft.last_speculative_metrics["speculative_decode_time_s"], 0.0
        )
        self.assertGreaterEqual(
            draft.last_speculative_metrics["speculative_total_time_s"], 0.0
        )

    def test_full_only_model_keeps_single_mask_compatibility(self):
        model, layers = _capture_model(["full_attention", "full_attention"])
        full_mask = torch.tensor([1])

        _forward(model, full_mask)

        self.assertIs(layers[0].attention_mask, full_mask)
        self.assertIs(layers[1].attention_mask, full_mask)

    def test_modality_specific_projection_routes_rows_and_backpropagates_both(self):
        config = _draft_config(["full_attention"])
        config.num_target_layers = 12
        config.dflash_config = {
            "conditioning_type": "modality_specific",
            "projector_type": "separate_linear",
            "target_layer_ids": [5, 6, 7, 8, 9],
            "visual_target_layer_ids": [0, 1, 2, 3, 4],
            "text_target_layer_ids": [5, 6, 7, 8, 9],
        }
        model = DFlashDraftModel(config)
        model.layers = nn.ModuleList([_ReturnContext()])
        model.hidden_norm = nn.Identity()
        model.norm = nn.Identity()
        model.rotary_emb = _RotaryStub()
        with torch.no_grad():
            model.visual_proj.weight.fill_(1.0)
            model.text_proj.weight.fill_(2.0)

        output = model(
            position_ids=torch.arange(2).unsqueeze(0),
            noise_embedding=torch.zeros(1, 2, config.hidden_size),
            target_hidden=torch.ones(1, 2, 5 * config.hidden_size),
            visual_token_mask=torch.tensor([[True, False]]),
        )
        output.sum().backward()

        self.assertFalse(hasattr(model, "fc"))
        self.assertTrue(torch.equal(output[0, :, 0], torch.tensor([40.0, 80.0])))
        self.assertIsNotNone(model.visual_proj.weight.grad)
        self.assertIsNotNone(model.text_proj.weight.grad)
        self.assertGreater(model.visual_proj.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.text_proj.weight.grad.abs().sum().item(), 0)

    def test_fixed_visual_fusion_preserves_text_fc_and_routes_packed_layers(self):
        config = _draft_config(["full_attention"])
        config.num_target_layers = 12
        config.dflash_config = {
            "conditioning_type": "modality_specific",
            "target_layer_ids": [5, 6, 7, 8, 9],
            "visual_target_layer_ids": [0, 1, 2, 3, 4],
            "text_target_layer_ids": [5, 6, 7, 8, 9],
        }
        width = config.hidden_size
        visual = torch.tensor([1.0, 2.0, 4.0, 8.0, 15.0]).repeat_interleave(width)
        text = torch.ones(5 * width)
        packed = torch.stack((text, visual, 2 * text)).unsqueeze(0)
        mask = torch.tensor([[False, True, False]])

        for mode, expected in (("direct_middle", 4.0), ("fixed_mean", 6.0)):
            with self.subTest(mode=mode):
                config.dflash_config["projector_type"] = mode
                model = DFlashDraftModel(config)
                self.assertIn("fc.weight", model.state_dict())
                self.assertFalse(hasattr(model, "visual_proj"))
                self.assertFalse(hasattr(model, "text_proj"))
                model.hidden_norm = nn.Identity()
                with torch.no_grad():
                    model.fc.weight.fill_(2.0)

                actual = model._project_target_hidden(packed, mask)
                expected_rows = (
                    torch.tensor([80.0, expected, 160.0]).view(1, 3, 1)
                    .expand_as(actual)
                )
                torch.testing.assert_close(actual, expected_rows)
                actual.sum().backward()
                self.assertGreater(model.fc.weight.grad.abs().sum().item(), 0)

                text_only = packed[:, [0, 2]]
                no_visual = torch.zeros((1, 2), dtype=torch.bool)
                torch.testing.assert_close(
                    model._project_target_hidden(text_only, no_visual),
                    model.fc(text_only),
                )
                with self.assertRaisesRegex(ValueError, "requires visual_token_mask"):
                    model._project_target_hidden(packed)

    def test_e1_and_e2_full_cut_match_target_and_remove_visual_draft_kv(self):
        for mode in ("direct_middle", "fixed_mean"):
            with self.subTest(mode=mode):
                config = _draft_config(["full_attention"])
                config.hidden_size = 8
                config.head_dim = 8
                config.num_attention_heads = 1
                config.num_key_value_heads = 1
                config.intermediate_size = 16
                config.num_target_layers = 12
                config.dflash_config = {
                    "conditioning_type": "modality_specific",
                    "projector_type": mode,
                    "target_layer_ids": [5, 6, 7, 8, 9],
                    "text_target_layer_ids": [5, 6, 7, 8, 9],
                    "visual_target_layer_ids": [0, 1, 2, 3, 4],
                    "mask_token_id": 31,
                    "position_encoding": "qwen2_5_vl_mrope",
                    "mrope_section": [1, 1, 2],
                }
                model = DFlashDraftModel(config)
                target = _GreedyQwenVLTarget()
                input_ids = torch.tensor([[1, 4, 5, 2]])
                position_ids = torch.tensor(
                    [[[0, 1, 1, 4]], [[0, 1, 2, 4]], [[0, 1, 3, 4]]]
                )
                metrics = {}
                for retention in (1.0, 0.0):
                    output = model.spec_generate(
                        target,
                        input_ids,
                        max_new_tokens=7,
                        stop_token_ids=[],
                        temperature=0.0,
                        position_ids=position_ids,
                        visual_retention=retention,
                    )
                    self.assertEqual(output.tolist(), [[1, 4, 5, 2, 3, 3, 3, 3, 3, 3, 3]])
                    metrics[retention] = model.last_speculative_metrics.copy()

                full = metrics[1.0]
                cut = metrics[0.0]
                self.assertGreater(cut["rounds"], 1)
                self.assertTrue(all(full["valid_acceptance_rounds"][:-1]))
                self.assertFalse(full["valid_acceptance_rounds"][-1])
                self.assertEqual(full["visual_tokens_retained"], 2)
                self.assertEqual(cut["visual_tokens_retained"], 0)
                self.assertLess(cut["draft_kv_bytes_peak"], full["draft_kv_bytes_peak"])
                self.assertEqual(cut["target_kv_bytes_peak"], full["target_kv_bytes_peak"])

    def test_e1_and_e2_stop_metrics_end_at_eos(self):
        for mode in ("direct_middle", "fixed_mean"):
            with self.subTest(mode=mode):
                config = _draft_config(["full_attention"])
                config.hidden_size = 8
                config.head_dim = 8
                config.num_attention_heads = 1
                config.num_key_value_heads = 1
                config.intermediate_size = 16
                config.num_target_layers = 12
                config.dflash_config = {
                    "conditioning_type": "modality_specific",
                    "projector_type": mode,
                    "target_layer_ids": [5, 6, 7, 8, 9],
                    "text_target_layer_ids": [5, 6, 7, 8, 9],
                    "visual_target_layer_ids": [0, 1, 2, 3, 4],
                    "mask_token_id": 31,
                    "position_encoding": "qwen2_5_vl_mrope",
                    "mrope_section": [1, 1, 2],
                }
                model = DFlashDraftModel(config)
                target = _GreedyQwenVLTarget()
                target.forward_calls = 0
                original_forward = target.forward

                def stop_during_verification(*args, **kwargs):
                    output = original_forward(*args, **kwargs)
                    target.forward_calls += 1
                    if target.forward_calls > 1:
                        output.logits[..., 3] = 0.0
                        output.logits[..., 7] = 2.0
                    return output

                target.forward = stop_during_verification
                model._sample_draft_tokens = lambda *_: torch.tensor(
                    [[7]], device=next(model.parameters()).device
                )
                output = model.spec_generate(
                    target,
                    torch.tensor([[1, 4, 2]]),
                    max_new_tokens=8,
                    stop_token_ids=[7],
                    temperature=0.0,
                    visual_retention=0.0,
                )

                metrics = model.last_speculative_metrics
                self.assertEqual(output[0, 3:].tolist(), [3, 7])
                self.assertEqual(sum(metrics["accepted_draft_tokens_per_round"]), 1)
                self.assertEqual(sum(metrics["effective_tokens_per_round"]), 1)
                self.assertEqual(metrics.get("valid_acceptance_rounds"), [False])

    def test_partial_budget_round_is_invalid_before_final_round(self):
        config = _draft_config(["full_attention"])
        config.block_size = 4
        config.hidden_size = 8
        config.head_dim = 8
        config.num_attention_heads = 1
        config.num_key_value_heads = 1
        config.intermediate_size = 16
        config.num_target_layers = 12
        config.dflash_config = {
            "conditioning_type": "modality_specific",
            "projector_type": "direct_middle",
            "target_layer_ids": [5, 6, 7, 8, 9],
            "text_target_layer_ids": [5, 6, 7, 8, 9],
            "visual_target_layer_ids": [0, 1, 2, 3, 4],
            "mask_token_id": 31,
            "position_encoding": "qwen2_5_vl_mrope",
            "mrope_section": [1, 1, 2],
        }
        model = DFlashDraftModel(config)
        model._sample_draft_tokens = lambda _target, _hidden, draft_ids: torch.full_like(
            draft_ids[:, 1:], 7
        )

        model.spec_generate(
            _GreedyQwenVLTarget(),
            torch.tensor([[1, 4, 5, 2]]),
            max_new_tokens=3,
            stop_token_ids=[],
            temperature=0.0,
            position_ids=torch.tensor(
                [[[0, 1, 1, 4]], [[0, 1, 2, 4]], [[0, 1, 3, 4]]]
            ),
        )

        metrics = model.last_speculative_metrics
        self.assertEqual(metrics["proposal_capacity_per_round"], [2, 1])
        self.assertEqual(metrics["valid_acceptance_rounds"], [False, False])

    def test_sdpa_attention_mask_keeps_padded_draft_rows_finite(self):
        from specforge.algorithms.common.dflash_family_model import create_dflash_sdpa_mask
        from specforge.modeling.draft.dflash import _prepare_dflash_sdpa_mask

        mask = create_dflash_sdpa_mask(
            anchor_positions=torch.tensor([[1, 0]]),
            block_keep_mask=torch.tensor([[True, False]]),
            S=3,
            block_size=2,
            device=torch.device("cpu"),
        )
        query = torch.ones(1, 1, 4, 2)
        key_value = torch.ones(1, 1, 7, 2)
        safe_mask, valid_queries = _prepare_dflash_sdpa_mask(
            mask,
            query_length=4,
        )
        output = torch.nn.functional.scaled_dot_product_attention(
            query, key_value, key_value, attn_mask=safe_mask
        )
        output = output.masked_fill(~valid_queries.any(dim=1), 0)

        self.assertTrue(torch.isfinite(output).all())

    def test_asymmetric_variants_warm_start_and_validate_checkpoint_mode(self):
        from specforge.export.checkpoint_io import materialize_draft
        from specforge.training.model_loading import warm_start_draft_model

        config = _draft_config(["full_attention"])
        config.num_target_layers = 12
        text_layers = [5, 6, 7, 8, 9]
        visual_layers = [0, 1, 2, 3, 4]
        config.dflash_config = {"target_layer_ids": text_layers}
        phase1 = DFlashDraftModel(config)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "training_state.pt"
            config_path = Path(directory) / "config.json"
            torch.save(
                {
                    "strategy": "dflash",
                    "draft_state_dict": phase1.state_dict(),
                    "dflash_hidden_state_metadata": {
                        "phase": "phase1",
                        "target_layer_ids": text_layers,
                    },
                },
                checkpoint,
            )

            for mode, other_mode in (
                ("direct_middle", "fixed_mean"),
                ("fixed_mean", "direct_middle"),
            ):
                with self.subTest(mode=mode):
                    config.dflash_config = {
                        "conditioning_type": "modality_specific",
                        "projector_type": mode,
                        "target_layer_ids": text_layers,
                        "text_target_layer_ids": text_layers,
                        "visual_target_layer_ids": visual_layers,
                    }
                    draft = DFlashDraftModel(config)
                    report = warm_start_draft_model(
                        draft,
                        str(checkpoint),
                        draft_config=config,
                        strategy="dflash",
                        expected_source_phase="phase1",
                    )
                    self.assertEqual(report.reset_keys, ())
                    torch.testing.assert_close(draft.fc.weight, phase1.fc.weight)
                    config.to_json_file(config_path)
                    metadata = {
                        **config.dflash_config,
                        "feature_layout": "modality_specific_token_packed_v1",
                    }
                    state = {
                        "draft_state_dict": draft.state_dict(),
                        "dflash_block_size": config.block_size,
                        "dflash_hidden_state_metadata": metadata,
                    }
                    loaded = materialize_draft(state, str(config_path))
                    self.assertEqual(loaded.projector_type, mode)
                    torch.testing.assert_close(
                        loaded.fc.weight, draft.fc.weight.to(loaded.fc.weight)
                    )
                    metadata["projector_type"] = other_mode
                    with self.assertRaisesRegex(ValueError, "projector_type"):
                        materialize_draft(state, str(config_path))

    def test_empty_modality_branch_stays_connected_for_distributed_training(self):
        config = _draft_config(["full_attention"])
        config.num_target_layers = 12
        config.dflash_config = {
            "conditioning_type": "modality_specific",
            "projector_type": "separate_linear",
            "target_layer_ids": [5, 6, 7, 8, 9],
            "visual_target_layer_ids": [0, 1, 2, 3, 4],
            "text_target_layer_ids": [5, 6, 7, 8, 9],
        }
        model = DFlashDraftModel(config)
        model.layers = nn.ModuleList([_ReturnContext()])
        model.hidden_norm = nn.Identity()
        model.norm = nn.Identity()
        model.rotary_emb = _RotaryStub()

        output = model(
            position_ids=torch.arange(2).unsqueeze(0),
            noise_embedding=torch.zeros(1, 2, config.hidden_size),
            target_hidden=torch.ones(1, 2, 5 * config.hidden_size),
            visual_token_mask=torch.zeros(1, 2, dtype=torch.bool),
        )
        output.sum().backward()

        self.assertIsNotNone(model.visual_proj.weight.grad)
        self.assertEqual(model.visual_proj.weight.grad.abs().sum().item(), 0.0)

    def test_online_training_forwards_visual_mask_to_draft_projection(self):
        draft = _MaskCaptureDraft()
        wrapper = OnlineDFlashModel(
            draft_model=draft,
            target_lm_head=nn.Identity(),
            target_embed_tokens=nn.Embedding(32, 8),
            mask_token_id=31,
            block_size=2,
            attention_backend="sdpa",
            num_anchors=1,
        )
        visual_mask = torch.tensor([[False, True, False, False]])

        with (
            mock.patch.object(
                wrapper,
                "_sample_anchor_positions",
                return_value=(torch.tensor([[2]]), torch.tensor([[True]])),
            ),
            mock.patch.object(
                wrapper,
                "_create_noise_embed",
                return_value=torch.zeros(1, 2, 8),
            ),
        ):
            wrapper._forward_draft_blocks(
                input_ids=torch.ones(1, 4, dtype=torch.long),
                hidden_states=torch.zeros(1, 4, 40),
                loss_mask=torch.ones(1, 4),
                visual_token_mask=visual_mask,
            )

        self.assertIs(draft.visual_token_mask, visual_mask)

    def test_target_context_extraction_packs_visual_and_text_layers_by_token(self):
        config = _draft_config(["full_attention"])
        config.num_target_layers = 12
        config.dflash_config = {
            "conditioning_type": "modality_specific",
            "projector_type": "separate_linear",
            "target_layer_ids": [5, 6, 7, 8, 9],
            "visual_target_layer_ids": [0, 1, 2, 3, 4],
            "text_target_layer_ids": [5, 6, 7, 8, 9],
        }
        model = DFlashDraftModel(config)
        target = nn.Module()
        target.config = type(
            "TargetConfig",
            (),
            {"image_token_id": 90, "video_token_id": 91},
        )()
        hidden_states = [
            torch.full((1, 3, config.hidden_size), float(layer_id))
            for layer_id in range(13)
        ]

        packed, visual_mask = model._extract_target_context(
            hidden_states,
            torch.tensor([[1, 90, 91]]),
            target,
        )

        self.assertEqual(tuple(packed.shape), (1, 3, 5 * config.hidden_size))
        self.assertTrue(torch.equal(visual_mask, torch.tensor([[False, True, True]])))
        self.assertEqual(packed[0, 0, 0].item(), 6.0)
        self.assertEqual(packed[0, 1, 0].item(), 1.0)

    def test_online_wrapper_builds_both_masks_for_hybrid_model(self):
        model, layers = _capture_model(
            ["sliding_attention", "full_attention"],
            sliding_window=4,
        )
        wrapper = OnlineDFlashModel(
            draft_model=model,
            target_lm_head=nn.Identity(),
            target_embed_tokens=nn.Embedding(32, model.config.hidden_size),
            mask_token_id=31,
            block_size=2,
            attention_backend="sdpa",
            num_anchors=1,
        )
        anchors = torch.tensor([[2]])
        keep = torch.tensor([[True]])
        noise_embedding = torch.randn(1, 2, model.config.hidden_size)
        full_mask = torch.tensor([1])
        sliding_mask = torch.tensor([2])

        with (
            mock.patch.object(
                wrapper,
                "_sample_anchor_positions",
                return_value=(anchors, keep),
            ),
            mock.patch.object(
                wrapper,
                "_create_noise_embed",
                return_value=noise_embedding,
            ),
            mock.patch(
                "specforge.algorithms.common.dflash_family_model."
                "create_dflash_sdpa_mask",
                side_effect=(full_mask, sliding_mask),
            ) as create_mask,
        ):
            wrapper._forward_draft_blocks(
                input_ids=torch.ones(1, 4, dtype=torch.long),
                hidden_states=torch.randn(1, 4, model.config.hidden_size),
                loss_mask=torch.ones(1, 4),
            )

        self.assertEqual(create_mask.call_count, 2)
        self.assertIs(layers[0].attention_mask, sliding_mask)
        self.assertIs(layers[1].attention_mask, full_mask)


class TestDFlashSlidingConfig(unittest.TestCase):
    def test_checked_in_qwen36_config_preserves_hybrid_layout(self):
        config_path = (
            Path(__file__).resolve().parents[2] / "configs" / "qwen3.6-27b-dflash.json"
        )
        config = Qwen3Config.from_json_file(str(config_path))

        layer_types, sliding_window = resolve_dflash_attention_layout(config)

        self.assertEqual(
            list(layer_types),
            [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
        )
        self.assertEqual(sliding_window, 2048)

    def test_configures_attention_modules_from_layer_types(self):
        model = DFlashDraftModel(
            _draft_config(
                ["sliding_attention", "full_attention", "sliding_attention"],
                sliding_window=7,
            )
        )

        self.assertEqual(
            list(model.layer_types),
            ["sliding_attention", "full_attention", "sliding_attention"],
        )
        self.assertEqual(model.sliding_window, 7)
        self.assertEqual(model.layers[0].self_attn.sliding_window, 7)
        self.assertIsNone(model.layers[1].self_attn.sliding_window)
        self.assertEqual(model.layers[2].self_attn.sliding_window, 7)

    def test_rejects_invalid_attention_layouts(self):
        cases = (
            (["full_attention"], None),
            (["full_attention", "unknown"], None),
            (["sliding_attention", "full_attention"], None),
            (["sliding_attention", "full_attention"], 0),
            (["sliding_attention", "full_attention"], -1),
        )
        for layer_types, sliding_window in cases:
            with self.subTest(
                layer_types=layer_types,
                sliding_window=sliding_window,
            ):
                config = _draft_config(["full_attention", "full_attention"])
                config.layer_types = layer_types
                config.sliding_window = sliding_window
                with self.assertRaises(ValueError):
                    resolve_dflash_attention_layout(config)


class TestQwen25VLMRoPE(unittest.TestCase):
    def test_checked_in_7b_config_enables_multimodal_rope(self):
        config_path = (
            Path(__file__).resolve().parents[2]
            / "configs"
            / "qwen2.5-vl-7b-dflash.json"
        )
        config = Qwen3Config.from_json_file(str(config_path))

        self.assertEqual(
            config.dflash_config["target_layer_ids"],
            [1, 7, 13, 19, 25],
        )
        self.assertEqual(
            config.dflash_config["position_encoding"],
            "qwen2_5_vl_mrope",
        )
        self.assertEqual(config.dflash_config["mrope_section"], [16, 24, 24])

    def test_three_axis_positions_produce_dflash_attention_embeddings(self):
        config = Qwen3Config(
            hidden_size=12,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=6,
        )
        rotary = Qwen25VLMultiModalRotaryEmbedding(
            config,
            {"mrope_section": [1, 1, 1], "rope_theta": 1_000_000},
        )
        positions = torch.tensor(
            [
                [[0, 1, 2, 3]],
                [[0, 1, 5, 3]],
                [[0, 4, 2, 3]],
            ],
            dtype=torch.long,
        )
        cos, sin = rotary(torch.zeros(1, 4, 12), positions)

        self.assertEqual(tuple(cos.shape), (1, 4, 6))
        self.assertEqual(tuple(sin.shape), (1, 4, 6))
        self.assertFalse(torch.equal(cos[:, 1], cos[:, 2]))

    def test_preserves_activation_dtype(self):
        config = Qwen3Config(
            hidden_size=12,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=6,
        )
        rotary = Qwen25VLMultiModalRotaryEmbedding(
            config,
            {"mrope_section": [1, 1, 1]},
        )
        positions = torch.arange(4).view(1, 1, 4).expand(3, -1, -1)

        cos, sin = rotary(torch.zeros(1, 4, 12, dtype=torch.bfloat16), positions)

        self.assertEqual(cos.dtype, torch.bfloat16)
        self.assertEqual(sin.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main(verbosity=2)
