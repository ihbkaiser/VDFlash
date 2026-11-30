from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.prepare_llava_caption_manifest import (
    prepare_manifest,
    safe_relative_image_path,
)


class LLaVACaptionManifestTest(unittest.TestCase):
    def _write_generated_source(self, root: Path, *, response: str) -> Path:
        source = root / "source.jsonl"
        source.write_text(
            json.dumps(
                {
                    "id": "one",
                    "image": "00001/one.jpg",
                    "prompt": "Describe <image> briefly.",
                    "response": response,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        metadata = {
            "pipeline": "sparrow_phase2_target_responses_v1",
            "phase": "phase2_multimodal",
            "prompt_instruction": "Please answer with at least 1000 words",
            "target_model": "Qwen2.5-VL-7B-Instruct",
            "target_model_revision": None,
            "generation_method": "greedy",
            "min_response_words": 1000,
            "records": 1,
            "output_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
        source.with_suffix(source.suffix + ".meta.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
        return source

    def test_normalizes_flat_records_and_preserves_long_response(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "00001").mkdir()
            (root / "00001" / "one.jpg").write_bytes(b"image")
            response = "word " * 1000
            source = self._write_generated_source(root, response=response)
            output = root / "manifest.jsonl"

            metadata = prepare_manifest(
                source,
                output,
                expected_records=1,
                image_root=root,
                prompt_profile="sparrow_phase2",
            )

            record = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(metadata["records"], 1)
            self.assertEqual(record["response"], response)
            self.assertEqual(record["response_model"], "Qwen2.5-VL-7B-Instruct")
            self.assertIsNone(record["response_target_revision"])
            self.assertEqual(
                record["prompt"],
                "Describe <image> briefly. Please answer with at least 1000 words",
            )
            self.assertEqual(record["messages"][0]["content"][1]["text"],
                             "Describe briefly. Please answer with at least 1000 words")
            self.assertEqual(record["messages"][0]["content"][0], {"type": "image"})
            self.assertNotIn("<image>", record["messages"][0]["content"][1]["text"])

    def test_legacy_profile_keeps_existing_prompt_and_response_behavior(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "00001").mkdir()
            (root / "00001" / "one.jpg").write_bytes(b"image")
            source = root / "source.jsonl"
            source.write_text(
                json.dumps(
                    {
                        "id": "one",
                        "image": "00001/one.jpg",
                        "prompt": "Describe briefly.",
                        "response": "short legacy response",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            output = root / "manifest.jsonl"

            prepare_manifest(
                source,
                output,
                expected_records=1,
                image_root=root,
            )

            record = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(record["prompt"], "Describe briefly.")
            self.assertEqual(record["response"], "short legacy response")

    def test_archive_image_validation_remains_active(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text(
                json.dumps(
                    {
                        "id": "one",
                        "image": "00001/one.jpg",
                        "prompt": "Describe briefly.",
                        "response": "short response",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            archive = root / "images.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr("00001/one.jpg", b"image")

            metadata = prepare_manifest(
                source,
                root / "manifest.jsonl",
                expected_records=1,
                image_archive=archive,
            )

            self.assertEqual(metadata["unique_images"], 1)

    def test_rejects_source_without_target_generation_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text(
                json.dumps(
                    {"id": "one", "image": "one.jpg", "prompt": "Describe.", "response": "word " * 1000}
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "target-generated"):
                prepare_manifest(
                    source,
                    root / "manifest.jsonl",
                    expected_records=0,
                    prompt_profile="sparrow_phase2",
                )

    def test_rejects_phase2_response_shorter_than_1000_words(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "00001").mkdir()
            (root / "00001" / "one.jpg").write_bytes(b"image")
            source = self._write_generated_source(root, response="word " * 999)

            with self.assertRaisesRegex(ValueError, "at least 1000 words"):
                prepare_manifest(
                    source,
                    root / "manifest.jsonl",
                    expected_records=1,
                    image_root=root,
                    prompt_profile="sparrow_phase2",
                )

    def test_partial_jsonl_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text('{"id":"broken"\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                prepare_manifest(source, root / "manifest.jsonl", expected_records=0)

    def test_path_traversal_is_rejected(self):
        for value in ("../escape.jpg", "/absolute.jpg", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                safe_relative_image_path(value)


if __name__ == "__main__":
    unittest.main()
