"""Tests for the student Studio tools, guided learning and quiz persistence.

All content is synthetic. No network, no LLM: parsers, graders and storage
are tested deterministically.
"""

from __future__ import annotations

import sqlite3

import pytest

from src.studio.study_tools import (
    GROUNDING_RULES,
    STUDIO_TOOL_PROMPTS,
    STRUCTURED_TOOLS,
    anonymize_question,
    build_studio_query,
    collect_cohort_questions,
    grade_mcq,
    grade_short,
    parse_flashcards,
    parse_quiz,
)
from src.studio.quiz_service import (
    ensure_quiz_tables,
    get_attempt_responses,
    list_quiz_attempts,
    record_quiz_attempt,
)


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------
def test_build_studio_query_uses_tool_prompt_and_grounding():
    query = build_studio_query("Flashcards")
    assert STUDIO_TOOL_PROMPTS["Flashcards"] in query
    assert GROUNDING_RULES in query


def test_build_studio_query_appends_extra_instructions():
    query = build_studio_query("Cohort FAQs", "Answer these: What is X?")
    assert "What is X?" in query
    assert query.index("What is X?") > query.index(STUDIO_TOOL_PROMPTS["Cohort FAQs"])


def test_structured_tools_are_the_interactive_ones():
    assert STRUCTURED_TOOLS == {"Flashcards", "Practice Quiz", "Cohort FAQs"}


# ---------------------------------------------------------------------------
# Flashcards
# ---------------------------------------------------------------------------
def test_parse_flashcards_qa_pairs():
    text = "Q: What is a value proposition?\nA: A statement of value for a customer.\nQ: Name a canvas block.\nA: Channels."
    cards = parse_flashcards(text)
    assert len(cards) == 2
    assert cards[0]["front"].startswith("What is a value proposition")
    assert "Channels" in cards[1]["back"]


def test_parse_flashcards_multiline_answer():
    text = "Q: Explain segmentation.\nA: Dividing a market into groups.\nWith similar needs."
    cards = parse_flashcards(text)
    assert len(cards) == 1
    assert "similar needs" in cards[0]["back"]


def test_parse_flashcards_falls_back_to_raw_content():
    cards = parse_flashcards("just some prose without any markers")
    assert len(cards) == 1
    assert cards[0]["front"] == "Generated content"
    assert "prose" in cards[0]["back"]


def test_parse_flashcards_empty_text_returns_no_cards():
    assert parse_flashcards("") == []


# ---------------------------------------------------------------------------
# Practice quiz parsing + grading
# ---------------------------------------------------------------------------
QUIZ_TEXT = (
    "Q1 | mcq | concept: Segmentation | Which best describes segmentation?\n"
    "OPT: A) Splitting a market B) Pricing a product C) Hiring staff D) Shipping goods\n"
    "ANSWER: A\n"
    "WHY: Segmentation splits a market into groups [1].\n"
    "Q2 | short | concept: Value | What is a value proposition?\n"
    "ANSWER: a statement of value offered to a customer\n"
    "WHY: It states the value for the customer [2].\n"
)


def test_parse_quiz_structured_blocks():
    questions = parse_quiz(QUIZ_TEXT)
    assert len(questions) == 2
    first, second = questions
    assert first["kind"] == "mcq"
    assert first["concept"] == "Segmentation"
    assert len(first["options"]) == 4
    assert first["options"][0]["letter"] == "A"
    assert first["answer"].upper().startswith("A")
    assert "market" in first["explanation"]
    assert second["kind"] == "short"
    assert "value proposition" in second["question"]


def test_parse_quiz_mcq_without_options_becomes_short():
    text = (
        "Q1 | mcq | concept: X | Pick one\n"
        "ANSWER: A\n"
        "WHY: because\n"
    )
    questions = parse_quiz(text)
    assert questions[0]["kind"] == "short"


def test_parse_quiz_falls_back_to_single_raw_question():
    questions = parse_quiz("no structure at all")
    assert len(questions) == 1
    assert questions[0]["kind"] == "short"
    assert questions[0]["question"] == "no structure at all"


def test_grade_mcq_correct_and_incorrect():
    question = {"answer": "A"}
    assert grade_mcq(question, "A") is True
    assert grade_mcq(question, "a") is True
    assert grade_mcq(question, "B") is False


def test_grade_mcq_without_answer_key_is_not_guessed():
    assert grade_mcq({"answer": ""}, "A") is False


def test_grade_short_overlap_and_none():
    question = {"answer": "a statement of value offered to a customer"}
    assert grade_short(question, "a statement of value for customers") is True
    assert grade_short(question, "unrelated words about shipping") is False
    # No answer key -> never guess correctness.
    assert grade_short({"answer": ""}, "anything") is None
    assert grade_short(question, "") is None


# ---------------------------------------------------------------------------
# Anonymization / cohort aggregation
# ---------------------------------------------------------------------------
def test_anonymize_question_strips_pii():
    raw = "Contact me at anna@example.com or +1 555 123 4567 see https://evil.test/x"
    cleaned = anonymize_question(raw)
    assert "anna@example.com" not in cleaned
    assert "555 123 4567" not in cleaned
    assert "evil.test" not in cleaned
    assert "[email]" in cleaned and "[phone]" in cleaned and "[link]" in cleaned


def test_collect_cohort_questions_is_aggregated_and_anonymous(tmp_path):
    db = str(tmp_path / "cohorts.db")
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE conversations (
            conversation_id TEXT PRIMARY KEY,
            student_id TEXT, course_id TEXT, title TEXT,
            created_at TEXT, updated_at TEXT
        );
        CREATE TABLE conversation_messages (
            message_id TEXT PRIMARY KEY,
            conversation_id TEXT, role TEXT, content TEXT,
            timestamp TEXT, sources_used TEXT, metadata TEXT
        );
        """
    )
    rows = [
        ("c1", "s1", "How do I segment a market?"),
        ("c2", "s2", "How do I segment a market?"),
        ("c3", "s3", "What is a value proposition?"),
        ("c4", "s4", "hi"),  # too short -> skipped
    ]
    for conv_id, student, text in rows:
        conn.execute(
            "INSERT INTO conversations VALUES (?, ?, 'course-1', 't', '1', '1')",
            (conv_id, student),
        )
        conn.execute(
            "INSERT INTO conversation_messages VALUES (?, ?, 'user', ?, '1', '[]', NULL)",
            (f"m-{conv_id}", conv_id, text),
        )
    conn.commit()
    conn.close()

    questions = collect_cohort_questions(db, "course-1")
    texts = [q["question"] for q in questions]
    assert len(questions) == 2
    assert "How do I segment a market?" in texts
    segmented = next(q for q in questions if "segment" in q["question"].lower())
    assert segmented["asked_count"] == 2
    # Never exposed: student ids, conversation ids.
    dumped = str(questions)
    assert "student" not in dumped
    assert "conversation" not in dumped
    assert '"s1"' not in dumped and "'s1'" not in dumped


def test_collect_cohort_questions_missing_db_returns_empty(tmp_path):
    assert collect_cohort_questions("", "course-1") == []
    assert collect_cohort_questions(str(tmp_path / "absent.db"), "course-1") == []


# ---------------------------------------------------------------------------
# Quiz persistence
# ---------------------------------------------------------------------------
@pytest.fixture()
def quiz_db(tmp_path):
    path = str(tmp_path / "quiz.db")
    ensure_quiz_tables(path)
    return path


def test_record_and_list_quiz_attempt(quiz_db):
    responses = [
        {"question": "Q1", "concept": "Seg", "student_answer": "A",
         "is_correct": True, "feedback": "ok", "source_refs": ["doc1"]},
        {"question": "Q2", "concept": "Val", "student_answer": "because...",
         "is_correct": None, "feedback": "", "source_refs": []},
    ]
    attempt_id = record_quiz_attempt(
        quiz_db, "s1", "c1", "Practice Quiz", responses, source_files=["doc1"]
    )
    attempts = list_quiz_attempts(quiz_db, "s1", "c1")
    assert len(attempts) == 1
    attempt = attempts[0]
    assert attempt["attempt_id"] == attempt_id
    assert attempt["question_count"] == 2
    assert attempt["correct_count"] == 1
    assert attempt["graded_count"] == 1  # ungraded stays ungraded, not counted

    stored = get_attempt_responses(quiz_db, attempt_id)
    assert len(stored) == 2
    assert stored[0]["is_correct"] is True
    assert stored[1]["is_correct"] is None  # never guessed


def test_quiz_attempts_are_isolated_per_student_and_course(quiz_db):
    record_quiz_attempt(
        quiz_db, "s1", "c1", "Quiz A",
        [{"question": "q", "student_answer": "a", "is_correct": True}],
    )
    assert list_quiz_attempts(quiz_db, "s2", "c1") == []
    assert list_quiz_attempts(quiz_db, "s1", "c2") == []
    assert len(list_quiz_attempts(quiz_db, "s1", "c1")) == 1


def test_long_answers_are_truncated_not_rejected(quiz_db):
    long_answer = "x" * 5000
    attempt_id = record_quiz_attempt(
        quiz_db, "s1", "c1", "Quiz",
        [{"question": "q", "student_answer": long_answer, "is_correct": None}],
    )
    stored = get_attempt_responses(quiz_db, attempt_id)
    assert len(stored[0]["student_answer"]) <= 1000
