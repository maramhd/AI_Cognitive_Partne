"""Regression tests for English-only model output.

The product interface and generated answers are intentionally English-only.
Retrieval may still read multilingual source content, but the generation
prompt must never instruct the model to answer in another language.
"""

import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.rag import RAGGenerator  # noqa: E402


def test_system_prompt_requires_english_only():
    prompt = RAGGenerator.SYSTEM_PROMPT
    assert "Always answer in English" in prompt
    assert "Russian" not in prompt
    assert "Arabic" not in prompt


def test_generate_response_has_no_language_directive():
    source = inspect.getsource(RAGGenerator.generate_response)
    assert "language_instruction" not in source
    assert "_detect_query_language" not in source
    assert "Answer in Russian" not in source
    assert "Answer in Arabic" not in source


def test_language_detection_helper_removed():
    assert not hasattr(RAGGenerator, "_detect_query_language")
    assert not hasattr(RAGGenerator, "_contains_arabic")


def test_application_prompts_have_no_other_language_directives():
    """Every generation call site must keep model output in English."""
    root = Path(__file__).resolve().parents[1]
    candidates = [root / "app.py"]
    candidates.extend(sorted((root / "src").rglob("*.py")))
    candidates.extend(sorted((root / "ui").rglob("*.py")))

    forbidden = (
        "answer in arabic",
        "answer in russian",
        "respond in arabic",
        "respond in russian",
        "same language as the question",
    )
    offenders = []
    for path in candidates:
        text = path.read_text(encoding="utf-8-sig").lower()
        for phrase in forbidden:
            if phrase in text:
                offenders.append(f"{path.relative_to(root)}: {phrase}")

    assert not offenders, "Found non-English output directives: " + ", ".join(offenders)
