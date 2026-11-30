import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.Dflash_sparrow.feature_layout import (
    pack_modality_hidden_states,
    split_and_pack_captured_hidden_states,
    validate_sparrow_v2_config,
    visual_token_mask_from_input_ids,
)
from src.Dflash_sparrow.config import load_sparrow_config


VISUAL_LAYERS = (9, 11, 13, 15, 17)
TEXT_LAYERS = (18, 20, 22, 24, 26)


class TestSparrowFeatureLayout(unittest.TestCase):
    def test_packs_visual_rows_from_visual_layers_and_text_rows_from_text_layers(self):
        hidden = {
            layer_id: torch.full((1, 4, 2), float(layer_id))
            for layer_id in (*VISUAL_LAYERS, *TEXT_LAYERS)
        }
        visual_mask = torch.tensor([[False, True, False, True]])

        packed = pack_modality_hidden_states(
            hidden,
            visual_mask,
            visual_target_layer_ids=VISUAL_LAYERS,
            text_target_layer_ids=TEXT_LAYERS,
        )

        self.assertEqual(tuple(packed.shape), (1, 4, 10))
        self.assertTrue(torch.equal(packed[0, 0], torch.tensor([18., 18., 20., 20., 22., 22., 24., 24., 26., 26.])))
        self.assertTrue(torch.equal(packed[0, 1], torch.tensor([9., 9., 11., 11., 13., 13., 15., 15., 17., 17.])))

    def test_splits_capture_tensor_using_explicit_layer_order(self):
        capture_layers = (9, 11, 13, 15, 17, 18, 20, 22, 24, 26)
        capture = torch.cat(
            [torch.full((2, 3, 2), float(layer_id)) for layer_id in capture_layers],
            dim=-1,
        )

        packed = split_and_pack_captured_hidden_states(
            capture,
            capture_layer_ids=capture_layers,
            visual_token_mask=torch.tensor([[True, False, True], [False, True, False]]),
            visual_target_layer_ids=VISUAL_LAYERS,
            text_target_layer_ids=TEXT_LAYERS,
            hidden_size=2,
        )

        self.assertEqual(tuple(packed.shape), (2, 3, 10))
        self.assertEqual(packed[0, 0, 0].item(), 9.0)
        self.assertEqual(packed[0, 1, 0].item(), 18.0)
        self.assertEqual(packed[1, 1, 0].item(), 9.0)

    def test_split_moves_cpu_mask_to_capture_device(self):
        capture_layers = (*VISUAL_LAYERS, *TEXT_LAYERS)
        capture = torch.empty((1, 3, 2 * len(capture_layers)), device="meta")
        cpu_mask = torch.tensor([[False, True, False]])

        packed = split_and_pack_captured_hidden_states(
            capture,
            capture_layer_ids=capture_layers,
            visual_token_mask=cpu_mask,
            visual_target_layer_ids=VISUAL_LAYERS,
            text_target_layer_ids=TEXT_LAYERS,
            hidden_size=2,
        )

        self.assertEqual(packed.device.type, "meta")
        self.assertEqual(tuple(packed.shape), (1, 3, 2 * len(VISUAL_LAYERS)))

    def test_rejects_capture_missing_required_layers(self):
        with self.assertRaisesRegex(ValueError, "capture_layer_ids"):
            split_and_pack_captured_hidden_states(
                torch.zeros(1, 2, 18),
                capture_layer_ids=VISUAL_LAYERS + TEXT_LAYERS[:-1],
                visual_token_mask=torch.zeros(1, 2, dtype=torch.bool),
                visual_target_layer_ids=VISUAL_LAYERS,
                text_target_layer_ids=TEXT_LAYERS,
                hidden_size=2,
            )

    def test_rejects_non_boolean_or_misaligned_mask(self):
        hidden = {layer_id: torch.zeros(2, 3, 4) for layer_id in (*VISUAL_LAYERS, *TEXT_LAYERS)}
        with self.assertRaisesRegex(ValueError, "boolean"):
            pack_modality_hidden_states(
                hidden,
                torch.zeros(2, 3),
                visual_target_layer_ids=VISUAL_LAYERS,
                text_target_layer_ids=TEXT_LAYERS,
            )
        with self.assertRaisesRegex(ValueError, "shape"):
            pack_modality_hidden_states(
                hidden,
                torch.zeros(2, 2, dtype=torch.bool),
                visual_target_layer_ids=VISUAL_LAYERS,
                text_target_layer_ids=TEXT_LAYERS,
            )

    def test_v2_config_requires_text_alias_and_separate_projectors(self):
        config = {
            "num_target_layers": 28,
            "dflash_config": {
                "conditioning_type": "modality_specific",
                "projector_type": "separate_linear",
                "target_layer_ids": list(TEXT_LAYERS),
                "visual_target_layer_ids": list(VISUAL_LAYERS),
                "text_target_layer_ids": list(TEXT_LAYERS),
            },
        }

        validated = validate_sparrow_v2_config(config, hidden_size=3584)

        self.assertEqual(validated.capture_layer_ids, VISUAL_LAYERS + TEXT_LAYERS)
        self.assertEqual(validated.feature_dim, 5 * 3584)

    def test_rejects_v2_config_with_inconsistent_legacy_layer_alias(self):
        config = {
            "num_target_layers": 28,
            "dflash_config": {
                "conditioning_type": "modality_specific",
                "projector_type": "separate_linear",
                "target_layer_ids": [1, 7, 13, 19, 25],
                "visual_target_layer_ids": list(VISUAL_LAYERS),
                "text_target_layer_ids": list(TEXT_LAYERS),
            },
        }

        with self.assertRaisesRegex(ValueError, "target_layer_ids.*text"):
            validate_sparrow_v2_config(config, hidden_size=3584)

    def test_visual_mask_marks_only_image_and_video_patch_token_ids(self):
        input_ids = torch.tensor([[1, 100, 100, 2, 200, 3]])

        mask = visual_token_mask_from_input_ids(
            input_ids,
            visual_token_ids=(100, 200),
        )

        self.assertTrue(torch.equal(mask, torch.tensor([[False, True, True, False, True, False]])))

    def test_checked_in_v2_config_resolves_as_qwen_7b_three_layer_model(self):
        config_path = (
            __import__("pathlib").Path(__file__).resolve().parents[1]
            / "configs"
            / "qwen2.5-vl-7b-sparrow-v2.json"
        )

        config, layout = load_sparrow_config(config_path, model_size="7b")

        self.assertEqual(config["num_hidden_layers"], 3)
        self.assertEqual(layout.feature_dim, 17920)
        self.assertEqual(config["dflash_config"]["projector_type"], "separate_linear")

    def test_explicit_v2_config_rejects_conflicting_model_size(self):
        config_path = (
            __import__("pathlib").Path(__file__).resolve().parents[1]
            / "configs"
            / "qwen2.5-vl-7b-sparrow-v2.json"
        )

        with self.assertRaisesRegex(ValueError, "hidden_size"):
            load_sparrow_config(config_path, model_size="3b")

    def test_shared_projection_mixed_config_resolves_as_sparrow_v1(self):
        source_path = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "qwen2.5-vl-7b-sparrow-v2.json"
        )
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        payload["dflash_config"]["projector_type"] = "shared_linear"
        with TemporaryDirectory() as directory:
            config_path = Path(directory) / "sparrow-v1.json"
            config_path.write_text(json.dumps(payload), encoding="utf-8")

            config, layout = load_sparrow_config(config_path, model_size="7b")

        self.assertEqual(config["dflash_config"]["projector_type"], "shared_linear")
        self.assertEqual(layout.feature_dim, 17920)

    def test_e1_and_e2_presets_resolve_with_the_shared_mixed_cache_layout(self):
        config_dir = Path(__file__).resolve().parents[1] / "configs"
        expected = {"e1": "direct_middle", "e2": "fixed_mean"}
        for variant, projector_type in expected.items():
            with self.subTest(variant=variant):
                config, layout = load_sparrow_config(
                    config_dir / f"qwen2.5-vl-7b-sparrow-{variant}.json",
                    model_size="7b",
                )
                self.assertEqual(config["dflash_config"]["projector_type"], projector_type)
                self.assertEqual(layout.feature_dim, 17920)
                self.assertEqual(layout.visual_target_layer_ids, VISUAL_LAYERS)
                self.assertEqual(layout.text_target_layer_ids, TEXT_LAYERS)

    def test_config_rejects_invalid_depth_layer_types_and_block_size(self):
        source_path = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "qwen2.5-vl-7b-sparrow-e1.json"
        )
        source = json.loads(source_path.read_text(encoding="utf-8"))
        invalid_configs = (
            ("non-positive depth", {"num_hidden_layers": 0, "layer_types": []}, "num_hidden_layers"),
            ("unsupported layer type", {"layer_types": ["unknown"] * 3}, "layer_types"),
            ("malformed layer type", {"layer_types": [["bad"]] * 3}, "layer_types"),
            ("block size without draft tokens", {"block_size": 1}, "block_size"),
        )

        with TemporaryDirectory() as directory:
            for name, changes, expected_error in invalid_configs:
                with self.subTest(name=name):
                    payload = json.loads(json.dumps(source))
                    payload.update(changes)
                    config_path = Path(directory) / f"{name.replace(' ', '-')}.json"
                    config_path.write_text(json.dumps(payload), encoding="utf-8")

                    with self.assertRaisesRegex(ValueError, expected_error):
                        load_sparrow_config(config_path, model_size="7b")


if __name__ == "__main__":
    unittest.main()
