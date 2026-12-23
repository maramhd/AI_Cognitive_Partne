"""Regression tests for question-language matching in generated answers.

The chat must answer in the language the student asked in: a Russian question
gets a Russian answer, an Arabic question gets an Arabic answer, and English
questions stay English. Retrieval may still read multilingual source content,
but no chat call site may force a single output language.
"""

import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.rag import RAGGenerator  # noqa: E402


def test_system_prompt_matches_the_question_language():
    prompt = RAGGenerator.SYSTEM_PROMPT
    assert "Match the language of the student's question" in prompt
    assert "Always answer in English" not in prompt


def test_system_prompt_covers_russian_and_arabic():
    prompt = RAGGenerator.SYSTEM_PROMPT.lower()
    assert "answer in russian" in prompt
    assert "answer in arabic" in prompt


def test_generate_response_has_no_forced_language_directive():
    source = inspect.getsource(RAGGenerator.generate_response)
    assert "language_instruction" not in source
    assert "_detect_query_language" not in source
    assert "Always answer in English" not in source


def test_language_detection_helper_removed():
    """Language matching is prompt-driven, not code-driven."""
    assert not hasattr(RAGGenerator, "_detect_query_language")
    assert not hasattr(RAGGenerator, "_contains_arabic")


def test_chat_sources_do_not_force_english():
    root = Path(__file__).resolve().parents[1]
    rag_source = (root / "src" / "generation" / "rag.py").read_text(
        encoding="utf-8-sig"
    )
    assert "Always answer in English" not in rag_source

    workspace = (root / "ui" / "pages" / "ai_workspace.py").read_text(
        encoding="utf-8-sig"
    )
    # Image questions must follow the question's language too.
    assert "Respond in the same language as the question" in workspace
    # ...while a bare image description (no question) stays English.
    assert "Respond entirely in English" in workspace


def test_response_language_hint_follows_the_question():
    """The final prompt hint names the answer language deterministically."""
    generator = RAGGenerator.__new__(RAGGenerator)  # skip heavy __init__

    russian = generator._response_language_hint(
        "Какие основные шаги включает процесс анализа?"
    )
    assert "Answer in Russian" in russian

    arabic = generator._response_language_hint(
        "ما هي خطوات عملية التحليل؟"
    )
    assert "Answer in Arabic" in arabic

    assert generator._response_language_hint(
        "What are the main steps of the analysis?"
    ) == ""


def test_language_hint_is_appended_to_the_rag_prompt():
    """generate_response appends the hint after building the RAG prompt."""
    source = inspect.getsource(RAGGenerator.generate_response)
    assert "self._response_language_hint(query)" in source
    assert source.index("_create_rag_prompt(") < source.index(
        "_response_language_hint(query)"
    )
