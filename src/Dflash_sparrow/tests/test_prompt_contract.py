from __future__ import annotations

import unittest

from src.Dflash_sparrow.prompting import (
    SPARROW_PHASE2_RESPONSE_INSTRUCTION,
    augment_sparrow_phase2_prompt,
    count_words,
    require_untruncated_sparrow_phase2_responses,
    sparrow_phase2_user_content,
    validate_sparrow_phase2_response,
)


class SparrowPromptContractTest(unittest.TestCase):
    def test_phase2_appends_the_paper_instruction_once(self):
        original = "Describe this image."
        expected = f"{original} {SPARROW_PHASE2_RESPONSE_INSTRUCTION}"

        self.assertEqual(augment_sparrow_phase2_prompt(original), expected)
        self.assertEqual(augment_sparrow_phase2_prompt(expected), expected)

    def test_phase2_response_requires_at_least_1000_words(self):
        with self.assertRaisesRegex(ValueError, "1000 words"):
            validate_sparrow_phase2_response("word " * 999)

        response = "word " * 1000
        self.assertEqual(count_words(response), 1000)
        self.assertEqual(validate_sparrow_phase2_response(response), 1000)

    def test_phase2_cache_rejects_truncated_long_responses(self):
        require_untruncated_sparrow_phase2_responses(0)
        with self.assertRaisesRegex(ValueError, "increase max_length"):
            require_untruncated_sparrow_phase2_responses(1)

    def test_image_marker_is_structural_and_instruction_is_in_user_text(self):
        content = sparrow_phase2_user_content(
            "Describe <image> briefly."
        )
        self.assertEqual(content[0], {"type": "image"})
        self.assertEqual(
            content[1],
            {
                "type": "text",
                "text": f"Describe briefly. {SPARROW_PHASE2_RESPONSE_INSTRUCTION}",
            },
        )


if __name__ == "__main__":
    unittest.main()
