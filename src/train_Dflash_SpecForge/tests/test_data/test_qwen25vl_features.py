from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

import torch

from specforge.algorithms.common.dflash_family_data import (
    build_qwen25vl_collator,
    normalize_qwen25vl_offline_sample,
)
from specforge.qwen25vl import _prepare_prompt_inputs, compute_qwen25vl_position_ids


class Qwen25VLFeatureTest(unittest.TestCase):
    def test_image_only_prompt_omits_empty_video_arguments(self):
        class Processor:
            def __init__(self):
                self.kwargs = None

            def apply_chat_template(self, *args, **kwargs):
                return "rendered prompt"

            def __call__(self, **kwargs):
                self.kwargs = kwargs
                return {"input_ids": torch.ones(1, 2, dtype=torch.long)}

        processor = Processor()
        vision_utils = types.SimpleNamespace(
            process_vision_info=lambda *args, **kwargs: (
                ["image"],
                [],
                {"fps": []},
            )
        )
        with patch.dict(sys.modules, {"qwen_vl_utils": vision_utils}):
            result = _prepare_prompt_inputs(processor, [{"role": "user"}])

        self.assertIn("input_ids", result)
        self.assertEqual(processor.kwargs["images"], ["image"])
        self.assertNotIn("videos", processor.kwargs)
        self.assertNotIn("fps", processor.kwargs)

    def test_normalizer_accepts_topology_and_promotes_int32_token_ids(self):
        raw = {
            "input_ids": torch.arange(5, dtype=torch.int32),
            "loss_mask": torch.tensor([0, 0, 1, 1, 1], dtype=torch.float32),
            "hidden_states": torch.zeros(5, 8),
            "position_ids": torch.arange(15, dtype=torch.int32).reshape(3, 5),
        }
        normalized = normalize_qwen25vl_offline_sample(
            raw,
            max_len=5,
            ttt_length=7,
            use_usp_preprocess=False,
        )
        self.assertEqual(normalized["input_ids"].dtype, torch.long)

    def test_normalizer_requires_and_preserves_three_axis_positions(self):
        raw = {
            "input_ids": torch.arange(5),
            "loss_mask": torch.tensor([0, 0, 1, 1, 1], dtype=torch.float32),
            "hidden_states": torch.zeros(5, 8),
            "position_ids": torch.arange(15).reshape(3, 5),
        }
        normalized = normalize_qwen25vl_offline_sample(raw, max_len=5)
        self.assertEqual(tuple(normalized["position_ids"].shape), (3, 1, 5))
        with self.assertRaises(KeyError):
            normalize_qwen25vl_offline_sample({k: v for k, v in raw.items() if k != "position_ids"}, 5)

    def test_collator_batches_position_axes_on_batch_dimension(self):
        def feature(length):
            return {
                "input_ids": torch.ones(1, length, dtype=torch.long),
                "loss_mask": torch.ones(1, length),
                "hidden_states": torch.ones(1, length, 4),
                "position_ids": torch.ones(3, 1, length, dtype=torch.long),
            }

        batch = build_qwen25vl_collator()([feature(4), feature(2)])
        self.assertEqual(tuple(batch["position_ids"].shape), (3, 2, 4))
        self.assertEqual(tuple(batch["hidden_states"].shape), (2, 4, 4))

    def test_mixed_normalizer_keeps_boolean_mask_aligned_through_truncation(self):
        raw = {
            "input_ids": torch.arange(6, dtype=torch.int32),
            "loss_mask": torch.tensor([0, 0, 1, 1, 1, 1], dtype=torch.float32),
            "hidden_states": torch.zeros(6, 10),
            "position_ids": torch.arange(18, dtype=torch.int32).reshape(3, 6),
            "visual_token_mask": torch.tensor([False, True, True, False, False, True]),
        }

        normalized = normalize_qwen25vl_offline_sample(
            raw,
            max_len=5,
            modality_specific=True,
            expected_feature_dim=10,
        )

        self.assertEqual(tuple(normalized["visual_token_mask"].shape), (1, 5))
        self.assertEqual(normalized["visual_token_mask"].dtype, torch.bool)
        self.assertTrue(torch.equal(normalized["visual_token_mask"], raw["visual_token_mask"][:5].unsqueeze(0)))

    def test_raw10_normalizer_selects_visual_and_text_layers_from_cache(self):
        capture_ids = list(range(10))
        raw_hidden = torch.cat(
            [
                torch.full((4, 2), float(layer_id), dtype=torch.bfloat16)
                for layer_id in capture_ids
            ],
            dim=-1,
        )
        raw = {
            "input_ids": torch.arange(4, dtype=torch.int32),
            "loss_mask": torch.tensor([0, 1, 1, 0], dtype=torch.float32),
            "hidden_states": raw_hidden,
            "position_ids": torch.arange(12, dtype=torch.int32).reshape(3, 4),
            "visual_token_mask": torch.tensor([False, True, False, True]),
        }

        normalized = normalize_qwen25vl_offline_sample(
            raw,
            max_len=4,
            modality_specific=True,
            expected_feature_dim=10,
            capture_layer_ids=capture_ids,
            visual_target_layer_ids=[0, 1, 2, 3, 4],
            text_target_layer_ids=[5, 6, 7, 8, 9],
        )

        expected_visual = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4.0])
        expected_text = torch.tensor([5, 5, 6, 6, 7, 7, 8, 8, 9, 9.0])
        expected = torch.stack(
            [expected_text, expected_visual, expected_text, expected_visual]
        ).unsqueeze(0)
        self.assertTrue(torch.equal(normalized["hidden_states"], expected))
        self.assertEqual(tuple(normalized["hidden_states"].shape), (1, 4, 10))

        with self.assertRaisesRegex(ValueError, "capture_layer_ids"):
            normalize_qwen25vl_offline_sample(
                raw,
                max_len=4,
                modality_specific=True,
                expected_feature_dim=10,
                capture_layer_ids=capture_ids,
                visual_target_layer_ids=[0, 1, 2, 3, 4],
                text_target_layer_ids=[5, 6, 7, 8, 10],
            )

    def test_raw10_normalizer_rejects_wrong_storage_dtype(self):
        raw = {
            "input_ids": torch.arange(3, dtype=torch.int32),
            "loss_mask": torch.tensor([0, 1, 1], dtype=torch.float32),
            "hidden_states": torch.zeros(3, 20, dtype=torch.float32),
            "position_ids": torch.zeros(3, 3, dtype=torch.int32),
            "visual_token_mask": torch.zeros(3, dtype=torch.bool),
        }

        with self.assertRaisesRegex(ValueError, "bfloat16"):
            normalize_qwen25vl_offline_sample(
                raw,
                max_len=3,
                modality_specific=True,
                expected_feature_dim=10,
                capture_layer_ids=list(range(10)),
                visual_target_layer_ids=[0, 1, 2, 3, 4],
                text_target_layer_ids=[5, 6, 7, 8, 9],
            )

    def test_mixed_collator_pads_visual_mask_with_text_false(self):
        def feature(length, mask):
            return {
                "input_ids": torch.ones(1, length, dtype=torch.long),
                "loss_mask": torch.ones(1, length),
                "hidden_states": torch.ones(1, length, 10),
                "position_ids": torch.ones(3, 1, length, dtype=torch.long),
                "visual_token_mask": torch.tensor([mask], dtype=torch.bool),
            }

        batch = build_qwen25vl_collator(modality_specific=True)(
            [feature(3, [True, False, True]), feature(2, [False, True])]
        )

        self.assertEqual(tuple(batch["visual_token_mask"].shape), (2, 3))
        self.assertTrue(torch.equal(batch["visual_token_mask"][1], torch.tensor([False, True, False])))

    def test_position_builder_assigns_visual_and_text_axes(self):
        config = types.SimpleNamespace(
            image_token_id=99,
            vision_start_token_id=98,
            vision_config=types.SimpleNamespace(
                spatial_merge_size=2,
                tokens_per_second=25,
            ),
        )
        ids = torch.tensor([[10, 98, 99, 99, 99, 99, 11, 12]])
        positions = compute_qwen25vl_position_ids(
            ids,
            image_grid_thw=torch.tensor([[1, 4, 4]]),
            config=config,
        )
        self.assertEqual(tuple(positions.shape), (3, 1, 8))
        self.assertEqual(positions[:, 0, 2].tolist(), [2, 2, 2])
        self.assertEqual(positions[:, 0, 5].tolist(), [2, 3, 3])
        self.assertEqual(positions[:, 0, 6].tolist(), [4, 4, 4])


if __name__ == "__main__":
    unittest.main()
