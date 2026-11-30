"""Tests for batched LLaVA hidden-state preparation helpers."""

from __future__ import annotations

import unittest
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts import prepare_llava_caption_hidden_states as llava_capture
from specforge.hidden_state import validate_hidden_state_metadata

_collate_prepared = llava_capture._collate_prepared
parse_args = llava_capture.parse_args


def _prepared(length: int, offset: int) -> dict:
    input_ids = torch.arange(offset, offset + length).reshape(1, length)
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "loss_mask": torch.ones_like(input_ids, dtype=torch.float32),
        "position_ids": torch.arange(3 * length).reshape(3, 1, length),
        "multimodal_inputs": {"pixel_values": torch.tensor([offset])},
    }


class CollatePreparedTest(unittest.TestCase):
    def test_right_pads_variable_length_multimodal_samples(self):
        first = _prepared(3, 10)
        second = _prepared(5, 20)

        batch, media, lengths = _collate_prepared(
            [first, second],
            pad_token_id=99,
        )

        self.assertEqual(lengths, [3, 5])
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 5))
        self.assertEqual(tuple(batch["position_ids"].shape), (3, 2, 5))
        self.assertTrue(torch.equal(batch["input_ids"][0, 3:], torch.tensor([99, 99])))
        self.assertTrue(torch.equal(batch["attention_mask"][0, 3:], torch.zeros(2)))
        self.assertTrue(torch.equal(batch["loss_mask"][0, 3:], torch.zeros(2)))
        self.assertIs(media[0], first["multimodal_inputs"])
        self.assertIs(media[1], second["multimodal_inputs"])


class ParseArgsTest(unittest.TestCase):
    def test_accepts_sglang_attention_backend(self):
        argv = [
            "prepare_llava_caption_hidden_states.py",
            "--target-model-path",
            "target",
            "--draft-model-config",
            "draft.json",
            "--manifest",
            "manifest.jsonl",
            "--image-root",
            "images",
            "--output-path",
            "features",
            "--sglang-attention-backend",
            "triton",
        ]
        with patch("sys.argv", argv):
            args = parse_args()

        self.assertEqual(args.sglang_attention_backend, "triton")

    def test_capture_rejects_tensor_parallel_size_above_one(self):
        with patch.object(
            llava_capture,
            "parse_args",
            return_value=SimpleNamespace(tp_size=2),
        ):
            with self.assertRaisesRegex(ValueError, "requires --tp-size 1"):
                llava_capture.main()

    def test_defaults_leave_backend_selection_to_sglang(self):
        argv = [
            "prepare_llava_caption_hidden_states.py",
            "--target-model-path",
            "target",
            "--draft-model-config",
            "draft.json",
            "--manifest",
            "manifest.jsonl",
            "--image-root",
            "images",
            "--output-path",
            "features",
        ]
        with patch("sys.argv", argv):
            args = parse_args()

        self.assertIsNone(args.sglang_attention_backend)
        self.assertIsNone(args.sglang_sampling_backend)
        self.assertIsNone(args.sglang_mm_attention_backend)
        self.assertEqual(
            llava_capture._offline_capture_kwargs(args),
            {
                "mem_fraction_static": 0.4,
            },
        )


class CaptureMetadataTest(unittest.TestCase):
    def test_capture_rejects_compression_mode_change_before_start(self):
        with TemporaryDirectory() as directory:
            output_root = Path(directory)
            existing = llava_capture._output_path(output_root, 0, compress=False)
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"existing plain cache row")

            validate_mode = getattr(
                llava_capture, "_validate_capture_compression_mode", None
            )
            self.assertTrue(
                callable(validate_mode),
                "capture must validate compression mode before distributed/model startup",
            )
            with self.assertRaisesRegex(ValueError, "compression mode"):
                validate_mode(
                    output_root,
                    compress=True,
                    overwrite=False,
                )

            self.assertTrue(existing.is_file())

    def test_main_checks_compression_before_distributed_initialization(self):
        with TemporaryDirectory() as directory:
            workdir = Path(directory)
            output_root = workdir / "cache"
            existing = llava_capture._output_path(output_root, 0, compress=False)
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"existing plain cache row")
            draft_config = workdir / "draft.json"
            draft_config.write_text("{}", encoding="utf-8")
            args = SimpleNamespace(
                tp_size=1,
                sglang_mem_fraction_static=0.4,
                batch_size=1,
                preprocess_queue_size=1,
                num_io_threads=1,
                io_queue_size=1,
                num_preprocess_workers=0,
                manifest=workdir / "manifest.jsonl",
                expected_records=0,
                draft_model_config=draft_config,
                strategy="dflash",
                phase="phase2",
                dist_timeout=10,
                output_path=output_root,
                compress=True,
                overwrite=False,
            )

            with (
                patch.object(llava_capture, "parse_args", return_value=args),
                patch.object(llava_capture, "_load_jsonl", return_value=[]),
                patch.object(
                    llava_capture,
                    "_resolve_capture_layer_ids",
                    return_value=([0], None),
                ),
                patch.object(llava_capture, "_file_sha256", return_value="manifest"),
                patch.object(llava_capture, "init_distributed") as initialize,
            ):
                with self.assertRaisesRegex(ValueError, "compression mode"):
                    llava_capture.main()

            initialize.assert_not_called()

    def test_direct_resume_guard_removes_old_suffix_only_with_overwrite(self):
        with TemporaryDirectory() as directory:
            output_root = Path(directory)
            existing = llava_capture._output_path(output_root, 0, compress=False)
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"existing plain cache row")
            expected = {"input_ids": torch.tensor([1, 2])}

            with patch.object(
                llava_capture,
                "prepare_training_example",
                return_value=expected,
            ) as prepare:
                result = next(
                    llava_capture._iter_prepared_records(
                        indices=range(1),
                        records=[{"id": "sample-0"}],
                        processor=object(),
                        processor_factory=lambda: object(),
                        target_config=SimpleNamespace(),
                        output_root=output_root,
                        compress=True,
                        overwrite=True,
                        image_root="images",
                        max_length=16,
                        image_min_pixels=1,
                        image_max_pixels=1,
                        num_workers=1,
                        queue_size=1,
                    )
                )

            self.assertEqual(result[0], 0)
            self.assertIs(result[2], expected)
            self.assertFalse(existing.exists())
            prepare.assert_called_once()

    def test_direct_resume_rejects_old_suffix_without_overwrite(self):
        with TemporaryDirectory() as directory:
            output_root = Path(directory)
            existing = llava_capture._output_path(output_root, 0, compress=False)
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"existing plain cache row")

            with patch.object(
                llava_capture,
                "prepare_training_example",
                return_value={"input_ids": torch.tensor([1, 2])},
            ) as prepare:
                with self.assertRaisesRegex(ValueError, "compression mode"):
                    next(
                        llava_capture._iter_prepared_records(
                            indices=range(1),
                            records=[{"id": "sample-0"}],
                            processor=object(),
                            processor_factory=lambda: object(),
                            target_config=SimpleNamespace(),
                            output_root=output_root,
                            compress=True,
                            overwrite=False,
                            image_root="images",
                            max_length=16,
                            image_min_pixels=1,
                            image_max_pixels=1,
                            num_workers=1,
                            queue_size=1,
                        )
                    )

            self.assertTrue(existing.is_file())
            prepare.assert_not_called()

    def test_resume_rebuilds_existing_record_with_invalid_archive_envelope(self):
        with TemporaryDirectory() as directory:
            output_root = Path(directory)
            output_file = llava_capture._output_path(output_root, 0, compress=False)
            output_file.parent.mkdir(parents=True)
            output_file.write_bytes(b"")
            expected = {"input_ids": torch.tensor([1, 2])}

            with patch.object(
                llava_capture,
                "prepare_training_example",
                return_value=expected,
            ):
                result = next(
                    llava_capture._iter_prepared_records(
                        indices=range(1),
                        records=[{"id": "sample-0"}],
                        processor=object(),
                        processor_factory=lambda: object(),
                        target_config=SimpleNamespace(),
                        output_root=output_root,
                        compress=False,
                        overwrite=False,
                        image_root="images",
                        max_length=16,
                        image_min_pixels=1,
                        image_max_pixels=1,
                        num_workers=1,
                        queue_size=1,
                    )
                )

        index, record, prepared, error, exists = result
        self.assertEqual(index, 0)
        self.assertEqual(record["id"], "sample-0")
        self.assertIs(prepared, expected)
        self.assertIsNone(error)
        self.assertFalse(exists)

    def test_msd_capture_does_not_write_dflash_layer_metadata(self):
        with self.subTest("MSD stores one last-hidden-state tensor, not five layers"):
            output_root = Path(self._testMethodName)
            result = llava_capture._write_capture_metadata_if_required(
                output_root=output_root,
                strategy="msd",
                layer_ids=[0],
                target_config=SimpleNamespace(hidden_size=2048),
                phase="phase2",
                target_model_path="target",
            )

        self.assertIsNone(result)
        self.assertFalse((output_root / "hidden_state_metadata.json").exists())

    def test_shared_capture_fingerprint_rejects_replaced_target_weights(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            weights = target / "model.safetensors"
            weights.write_bytes(b"original")
            output = root / "features"
            layers = [18, 20, 22, 24, 26]
            args = dict(
                output_root=output,
                strategy="dflash",
                layer_ids=layers,
                target_config=SimpleNamespace(hidden_size=8),
                phase="phase2",
                target_model_path=str(target),
            )
            path = llava_capture._write_capture_metadata_if_required(**args)
            metadata = validate_hidden_state_metadata(
                output, target_layer_ids=layers, expected_target_model=str(target)
            )
            self.assertTrue(metadata["target_model_fingerprint"])

            weights.write_bytes(b"replacement weights")
            with self.assertRaisesRegex(ValueError, "target_model_fingerprint mismatch"):
                validate_hidden_state_metadata(
                    output, target_layer_ids=layers, expected_target_model=str(target)
                )
            with self.assertRaisesRegex(ValueError, "metadata differs"):
                llava_capture._write_capture_metadata_if_required(**args)

            del metadata["target_model_fingerprint"]
            legacy_json = json.dumps(metadata)
            path.write_text(legacy_json, encoding="utf-8")
            llava_capture._write_capture_metadata_if_required(**args)
            self.assertEqual(path.read_text(encoding="utf-8"), legacy_json)

    def test_mixed_capture_resolves_union_in_packed_layer_order(self):
        draft_config = {
            "hidden_size": 3584,
            "num_target_layers": 28,
            "dflash_config": {
                "conditioning_type": "modality_specific",
                "projector_type": "separate_linear",
                "target_layer_ids": [18, 20, 22, 24, 26],
                "text_target_layer_ids": [18, 20, 22, 24, 26],
                "visual_target_layer_ids": [9, 11, 13, 15, 17],
            },
        }

        layer_ids, layout = llava_capture._resolve_capture_layer_ids(
            draft_config,
            strategy="dflash",
        )

        self.assertEqual(layer_ids, [9, 11, 13, 15, 17, 18, 20, 22, 24, 26])
        self.assertEqual(layout.feature_dim, 17920)
        self.assertEqual(layout.capture_dim, 35840)

    def test_mixed_capture_metadata_is_available_before_any_record_write(self):
        with TemporaryDirectory() as directory:
            output_root = Path(directory)
            self._assert_mixed_capture_metadata(output_root)

    def _assert_mixed_capture_metadata(self, output_root: Path) -> None:
        draft_config = {
            "hidden_size": 8,
            "num_target_layers": 28,
            "dflash_config": {
                "conditioning_type": "modality_specific",
                "projector_type": "separate_linear",
                "target_layer_ids": [18, 20, 22, 24, 26],
                "text_target_layer_ids": [18, 20, 22, 24, 26],
                "visual_target_layer_ids": [9, 11, 13, 15, 17],
            },
        }
        target_config = SimpleNamespace(
            hidden_size=8,
            _commit_hash="revision-a",
        )

        path = llava_capture._write_capture_metadata_if_required(
            output_root=output_root,
            strategy="dflash",
            layer_ids=[9, 11, 13, 15, 17, 18, 20, 22, 24, 26],
            target_config=target_config,
            phase="phase2",
            target_model_path="target",
            draft_config=draft_config,
            manifest_sha256="manifest-a",
            preprocessing_fingerprint="processor-a",
            max_length=3072,
        )

        self.assertTrue(path.is_file())
        metadata = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["conditioning_type"], "modality_specific")
        self.assertEqual(metadata["feature_layout"], "raw10_layer_major_v1")
        self.assertEqual(metadata["feature_dim"], 80)
        self.assertEqual(metadata["train_feature_dim"], 40)
        self.assertEqual(metadata["capture_feature_dim"], 80)
        self.assertEqual(
            metadata["capture_layer_ids"],
            [9, 11, 13, 15, 17, 18, 20, 22, 24, 26],
        )
        self.assertNotIn("visual_target_layer_ids", metadata)
        self.assertEqual(metadata["manifest_sha256"], "manifest-a")

    def test_raw10_payload_preserves_all_captured_layer_channels(self):
        draft_config = {
            "hidden_size": 4,
            "num_target_layers": 28,
            "dflash_config": {
                "conditioning_type": "modality_specific",
                "projector_type": "separate_linear",
                "target_layer_ids": [18, 20, 22, 24, 26],
                "text_target_layer_ids": [18, 20, 22, 24, 26],
                "visual_target_layer_ids": [9, 11, 13, 15, 17],
            },
        }
        layer_ids, layout = llava_capture._resolve_capture_layer_ids(
            draft_config,
            strategy="dflash",
        )
        hidden = torch.arange(2 * layout.capture_dim, dtype=torch.bfloat16).reshape(
            2, layout.capture_dim
        )
        visual_mask = torch.tensor([False, True])

        payload = llava_capture._raw10_feature_payload(
            hidden,
            visual_mask,
            capture_layer_ids=layer_ids,
            feature_layout=layout,
        )

        self.assertEqual(tuple(payload["hidden_states"].shape), (2, layout.capture_dim))
        self.assertEqual(payload["hidden_states"].dtype, torch.bfloat16)
        self.assertTrue(torch.equal(payload["hidden_states"], hidden))
        self.assertTrue(torch.equal(payload["visual_token_mask"], visual_mask))

    def test_raw10_payload_rejects_non_bfloat16_capture(self):
        draft_config = {
            "hidden_size": 4,
            "num_target_layers": 28,
            "dflash_config": {
                "conditioning_type": "modality_specific",
                "projector_type": "separate_linear",
                "target_layer_ids": [18, 20, 22, 24, 26],
                "text_target_layer_ids": [18, 20, 22, 24, 26],
                "visual_target_layer_ids": [9, 11, 13, 15, 17],
            },
        }
        layer_ids, layout = llava_capture._resolve_capture_layer_ids(
            draft_config,
            strategy="dflash",
        )

        with self.assertRaisesRegex(ValueError, "bfloat16"):
            llava_capture._raw10_feature_payload(
                torch.zeros(2, layout.capture_dim, dtype=torch.float16),
                torch.zeros(2, dtype=torch.bool),
                capture_layer_ids=layer_ids,
                feature_layout=layout,
            )

    def test_msd_capture_cli_imports_from_outside_repo_with_specforge_path(self):
        repo_root = Path(__file__).resolve().parents[4]
        specforge_root = repo_root / "src" / "train_Dflash_SpecForge"
        script = specforge_root / "scripts" / "prepare_llava_caption_hidden_states.py"
        with TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(script), "--help"],
                cwd=directory,
                env={**os.environ, "PYTHONPATH": str(specforge_root)},
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--strategy {dflash,msd}", result.stdout)

    def test_overwrite_with_new_provenance_removes_rows_from_previous_cache(self):
        with TemporaryDirectory() as directory:
            output_root = Path(directory)
            draft_config = {
                "hidden_size": 8,
                "num_target_layers": 28,
                "dflash_config": {
                    "conditioning_type": "modality_specific",
                    "projector_type": "separate_linear",
                    "target_layer_ids": [18, 20, 22, 24, 26],
                    "text_target_layer_ids": [18, 20, 22, 24, 26],
                    "visual_target_layer_ids": [9, 11, 13, 15, 17],
                },
            }
            target_config = SimpleNamespace(
                hidden_size=8,
                _commit_hash="revision-a",
            )
            layer_ids = [9, 11, 13, 15, 17, 18, 20, 22, 24, 26]
            llava_capture._write_capture_metadata_if_required(
                output_root=output_root,
                strategy="dflash",
                layer_ids=layer_ids,
                target_config=target_config,
                phase="phase2",
                target_model_path="target",
                draft_config=draft_config,
                manifest_sha256="manifest-a",
                preprocessing_fingerprint="processor-a",
                max_length=3072,
            )
            row_path = llava_capture._output_path(output_root, 0, compress=False)
            row_path.parent.mkdir(parents=True)
            torch.save({"hidden_states": torch.ones(2, 80)}, row_path)

            llava_capture._write_capture_metadata_if_required(
                output_root=output_root,
                strategy="dflash",
                layer_ids=layer_ids,
                target_config=target_config,
                phase="phase2",
                target_model_path="target",
                draft_config=draft_config,
                manifest_sha256="manifest-b",
                preprocessing_fingerprint="processor-a",
                max_length=3072,
                overwrite=True,
            )

            self.assertFalse(row_path.exists())

    def test_raw10_resume_rebuilds_record_with_invalid_payload(self):
        with TemporaryDirectory() as directory:
            output_root = Path(directory)
            row_path = llava_capture._output_path(output_root, 0, compress=False)
            row_path.parent.mkdir(parents=True)
            torch.save({"hidden_states": torch.zeros(2, 80)}, row_path)
            expected = {
                "input_ids": torch.tensor([1, 2], dtype=torch.int32),
                "loss_mask": torch.tensor([0, 1], dtype=torch.float32),
                "position_ids": torch.zeros(3, 2, dtype=torch.int32),
                "hidden_states": torch.zeros(2, 80, dtype=torch.bfloat16),
                "visual_token_mask": torch.zeros(2, dtype=torch.bool),
            }
            validator = lambda path: llava_capture._validate_raw10_capture_file(
                path,
                capture_layer_ids=list(range(10)),
                hidden_size=8,
            )

            with patch.object(
                llava_capture,
                "prepare_training_example",
                return_value=expected,
            ):
                result = next(
                    llava_capture._iter_prepared_records(
                        indices=range(1),
                        records=[{"id": "sample-0"}],
                        processor=object(),
                        processor_factory=lambda: object(),
                        target_config=SimpleNamespace(),
                        output_root=output_root,
                        compress=False,
                        overwrite=False,
                        image_root="images",
                        max_length=16,
                        image_min_pixels=1,
                        image_max_pixels=1,
                        num_workers=1,
                        queue_size=1,
                        existing_record_validator=validator,
                    )
                )

        self.assertIs(result[2], expected)
        self.assertIsNone(result[3])
        self.assertFalse(result[4])


class PreprocessingFingerprintTest(unittest.TestCase):
    def test_local_processor_asset_changes_invalidate_fingerprint(self):
        with TemporaryDirectory() as directory:
            model_root = Path(directory)
            processor_config = model_root / "preprocessor_config.json"
            processor_config.write_text('{"size": 224}', encoding="utf-8")
            args = SimpleNamespace(
                target_model_path=str(model_root),
                max_length=3072,
                image_min_pixels=100,
                image_max_pixels=200,
            )
            processor = SimpleNamespace(tokenizer=SimpleNamespace())
            target_config = SimpleNamespace(
                _commit_hash=None,
                image_token_id=1,
                video_token_id=2,
            )
            initial = llava_capture._preprocessing_fingerprint(
                args, processor, target_config
            )
            processor_config.write_text('{"size": 448}', encoding="utf-8")
            changed = llava_capture._preprocessing_fingerprint(
                args, processor, target_config
            )

        self.assertNotEqual(initial, changed)

    def test_image_source_fingerprint_changes_when_image_bytes_change(self):
        with TemporaryDirectory() as directory:
            image_root = Path(directory)
            image = image_root / "nested" / "sample.jpg"
            image.parent.mkdir()
            image.write_bytes(b"image-version-a")
            records = [{"image": "nested/sample.jpg"}]

            initial = llava_capture._image_source_fingerprint(records, image_root)
            image.write_bytes(b"image-version-b")
            changed = llava_capture._image_source_fingerprint(records, image_root)

        self.assertNotEqual(initial, changed)


if __name__ == "__main__":
    unittest.main()
