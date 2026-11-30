"""Prompt and response rules derived from Sparrow's two-stage recipe."""

from __future__ import annotations

import re

SPARROW_PHASE2_RESPONSE_INSTRUCTION = "Please answer with at least 1000 words"
SPARROW_PHASE2_MIN_RESPONSE_WORDS = 1000
SPARROW_PHASE2_RESPONSE_PIPELINE = "sparrow_phase2_target_responses_v1"


def augment_sparrow_phase2_prompt(prompt: str) -> str:
    """Append the paper's long-answer instruction once to a Phase 2 prompt."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Sparrow Phase 2 prompt must be a non-empty string")
    normalized = prompt.rstrip()
    suffix_with_period = f"{SPARROW_PHASE2_RESPONSE_INSTRUCTION}."
    if normalized.endswith(suffix_with_period):
        return normalized[: -len(suffix_with_period)] + SPARROW_PHASE2_RESPONSE_INSTRUCTION
    if normalized.endswith(SPARROW_PHASE2_RESPONSE_INSTRUCTION):
        return normalized
    return f"{normalized} {SPARROW_PHASE2_RESPONSE_INSTRUCTION}"


def sparrow_phase2_user_content(prompt: str) -> list[dict[str, str]]:
    """Represent the image separately and retain the augmented text prompt."""

    augmented = augment_sparrow_phase2_prompt(prompt)
    without_legacy_image_marker = augmented.replace("<image>", "").replace(
        "<Image>", ""
    )
    cleaned = re.sub(r"\s+", " ", without_legacy_image_marker).strip()
    content: list[dict[str, str]] = [{"type": "image"}]
    if cleaned:
        content.append({"type": "text", "text": cleaned})
    return content


def count_words(text: str) -> int:
    """Count whitespace-delimited words in a generated answer."""

    return len(text.split())


def validate_sparrow_phase2_response(response: str) -> int:
    """Require the Phase 2 target response to contain at least 1,000 words."""

    if not isinstance(response, str) or not response.strip():
        raise ValueError("Sparrow Phase 2 target response must be non-empty")
    words = count_words(response)
    if words < SPARROW_PHASE2_MIN_RESPONSE_WORDS:
        raise ValueError(
            "Sparrow Phase 2 response must contain at least 1000 words; "
            f"found {words}"
        )
    return words


def require_untruncated_sparrow_phase2_responses(truncated_records: int) -> None:
    """Reject a Phase 2 cache preflight that would truncate any long answer."""

    if truncated_records < 0:
        raise ValueError("truncated response count cannot be negative")
    if truncated_records:
        raise ValueError(
            "Sparrow Phase 2 would truncate "
            f"{truncated_records} target responses; increase max_length before capture"
        )
