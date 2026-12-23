"""Tests for guided (Socratic) learning support.

Deterministic: no LLM calls. Verifies prompt injection flags, concept
matching, student-message analysis, and the interaction metadata contract
(metadata is activity-only and must never be treated as mastery evidence).
"""

from __future__ import annotations

from src.generation.guided_learning import (
    GUIDED_LEARNING_PROMPT,
    analyze_student_message,
    build_chat_metadata,
    guidance_for_role,
    identify_concept,
)

CONCEPTS = [
    {
        "concept_id": "cv1",
        "concept_name": "Market Segmentation",
        "keywords": ["segmentation", "segments", "target market"],
        "lecture_label": "Lecture 3",
    },
    {
        "concept_id": "cv2",
        "concept_name": "Value Proposition",
        "keywords": ["value proposition", "customer value"],
        "lecture_label": "Lecture 2",
    },
]


def test_prompt_allows_direct_answers_in_named_cases():
    assert "GUIDED LEARNING" in GUIDED_LEARNING_PROMPT
    # Direct answers must stay available (explicitly asked, attempted, example).
    assert "explicitly asks" in GUIDED_LEARNING_PROMPT
    assert "already attempted" in GUIDED_LEARNING_PROMPT
    assert "asks for an example" in GUIDED_LEARNING_PROMPT
    # Teacher guidance must be able to permit direct answers.
    assert "TEACHER GUIDANCE" in GUIDED_LEARNING_PROMPT
    # Not rigidly Socratic: the escape hatch is stated.
    assert "Do NOT be rigidly Socratic" in GUIDED_LEARNING_PROMPT


def test_guidance_for_role_only_for_students():
    assert guidance_for_role("student") == GUIDED_LEARNING_PROMPT
    assert guidance_for_role("teacher") == ""
    assert guidance_for_role("administrator") == ""


def test_identify_concept_matches_on_keyword_overlap():
    matched = identify_concept(
        "How does segmentation help us choose a target market?", CONCEPTS
    )
    assert matched is not None
    assert matched["concept_id"] == "cv1"


def test_identify_concept_never_guesses_below_threshold():
    # "market" alone is not enough overlap (needs >= 2 shared tokens).
    assert identify_concept("Tell me about market forces in general", CONCEPTS) is None
    assert identify_concept("", CONCEPTS) is None
    assert identify_concept("anything", []) is None


def test_analyze_student_message_flags():
    flags = analyze_student_message(
        "I think this works because the segments share needs. Actually wait, "
        "I was wrong - let me revise: for example I would apply it here."
    )
    assert flags["provides_explanation"] is True
    assert flags["demonstrates_application"] is True
    assert flags["revised_answer"] is True
    assert flags["requests_direct_answer"] is False


def test_analyze_student_message_detects_direct_answer_request():
    flags = analyze_student_message("Just tell me the answer please")
    assert flags["requests_direct_answer"] is True


def test_build_chat_metadata_contract():
    sources = [
        {"source_file": "lecture3.pdf", "page_number": 4, "chunk_id": "abc"},
        {"source_file": "slides.pdf"},
    ]
    meta = build_chat_metadata(
        "How does segmentation work in a target market?",
        "Good question - what do you already know about segments?",
        CONCEPTS,
        sources,
        conversation_id="conv-1",
        student_message_flags={"provides_explanation": False},
    )
    # Activity-only: explicitly marked so diagnostics never read it as mastery.
    assert meta["activity_only"] is True
    assert meta["guided_learning"] is True
    assert meta["concept_id"] == "cv1"
    assert meta["concept_name"] == "Market Segmentation"
    assert meta["retrieved_sources"][0]["source_file"] == "lecture3.pdf"
    assert meta["student"] == {"provides_explanation": False}
    # The AI reply ends with a question -> follow-up recorded.
    assert meta["ai_asked_followup"] is True


def test_build_chat_metadata_without_concept_match_stays_empty():
    meta = build_chat_metadata("zzz qqq unrelated", "Answer.", CONCEPTS, [])
    assert meta["concept_id"] is None
    assert meta["concept_name"] is None
    assert meta["retrieved_sources"] == []
