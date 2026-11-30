from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.Dflash_sparrow.generate_phase2_responses import (
    _iter_source,
    _source_by_id,
    _validate_existing_output,
)
from src.Dflash_sparrow.prompting import augment_sparrow_phase2_prompt


class SparrowPhase2ResponseGenerationTest(unittest.TestCase):
    def test_source_response_is_ignored_and_paper_prompt_is_applied(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            source.write_text(
                json.dumps(
                    {
                        "id": "one",
                        "image": "one.jpg",
                        "prompt": "Describe <image> carefully.",
                        "response": "short source response must not be used",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            records = _iter_source(source)

        self.assertEqual(records[0]["original_prompt"], "Describe <image> carefully.")
        self.assertEqual(
            records[0]["prompt"],
            augment_sparrow_phase2_prompt("Describe <image> carefully."),
        )
        self.assertNotIn("response", records[0])

    def test_resume_rejects_rows_generated_with_a_different_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = {
                "id": "one",
                "image": "one.jpg",
                "original_prompt": "Describe the image.",
                "prompt": augment_sparrow_phase2_prompt("Describe the image."),
            }
            response = "word " * 1000
            output = root / "responses.jsonl"
            output.write_text(
                json.dumps(
                    {
                        **source,
                        "response": response,
                        "response_model": "Qwen2.5-VL-7B-Instruct",
                        "response_target_revision": "revision-a",
                        "response_generation_method": "greedy",
                        "response_max_new_tokens": 2048,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            completed = _validate_existing_output(
                output,
                _source_by_id([source]),
                target_revision="revision-a",
                max_new_tokens=2048,
            )
            self.assertEqual(completed, {"one"})
            with self.assertRaisesRegex(ValueError, "response_max_new_tokens"):
                _validate_existing_output(
                    output,
                    _source_by_id([source]),
                    target_revision="revision-a",
                    max_new_tokens=4096,
                )


if __name__ == "__main__":
    unittest.main()
