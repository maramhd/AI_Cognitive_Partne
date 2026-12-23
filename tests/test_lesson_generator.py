"""AI Lesson Generator tests.

Generation paths use in-memory fakes for retrieval and the local LLM so no
model download or Ollama call is required. Draft/approval tests exercise the
real ``CourseMaterialService`` + ``FAISSVectorStore`` workflow in an isolated
temporary data directory (never the production database or FAISS index).
"""

import hashlib
import re
import sqlite3

import numpy as np
import pytest

from src.courses.course_material_service import CourseMaterialService
from src.document_processing.unified_processor import UnifiedDocumentProcessor
from src.embeddings.embedding_generator import EmbeddedChunk
from src.generation.lesson_generator import (
    AI_SUGGESTION_MARKER,
    LESSON_SECTIONS,
    SECTION_TITLES,
    LessonGenerator,
    LessonPlan,
    sanitize_citations,
)
from src.generation.rag import RAGGenerator
from src.llm.local_llm import LLMResponse
from src.vector_database.faiss_vector_db import FAISSVectorStore

MODEL = "fake-embedding"
COURSE = "course-lesson-gen"

CHUNK = {
    "id": "chunk-1",
    "doc_id": "doc-1",
    "score": 0.95,
    "content": "Market segmentation groups customers by shared needs.",
    "citation": {
        "source_file": "market-analysis.txt",
        "source_type": "txt",
        "chunk_index": 0,
        "start_char": 0,
        "end_char": 54,
    },
    "metadata": {"course_id": COURSE},
    "embedding_model": MODEL,
}


FULL_LESSON = """# Market segmentation lesson

## Learning objectives
- Define market segmentation [1]

## Introduction
Segmentation splits a market into groups of buyers. (AI suggestion)

## Main theoretical explanation
Firms group customers by shared needs [1].

## Practical examples
- Segment A vs segment B (AI suggestion)

## Step-by-step activities
1. List candidate customer groups (AI suggestion)

## Discussion questions
- Which segment would you serve first? (AI suggestion)

## Practice assignment
Write a one-page segmentation plan (AI suggestion)

## Assessment questions
- What does segmentation achieve? [1]
"""


class FakeEmbeddings:
    def get_model_name(self):
        return MODEL

    def generate_query_embedding(self, _query):
        return [1.0, 0.0]


class FakeVectorStore:
    meta_db_path = "unused-test-db"

    def __init__(self, results=None):
        self.results = [CHUNK] if results is None else list(results)
        self.search_calls = []

    def get_embedding_models(self, course_id=None):
        return [MODEL]

    def search(self, **kwargs):
        self.search_calls.append(kwargs)
        if not self.results:
            return []
        return list(self.results)


class FakeProvider:
    def __init__(self, content="", error=None):
        self.content = content
        self.error = error
        self.calls = 0
        self.call_kwargs = []

    def generate_with_system(self, **kwargs):
        self.calls += 1
        self.call_kwargs.append(kwargs)
        return LLMResponse(
            content=self.content,
            model="fake-model",
            backend="fake",
            error=self.error,
        )


def _generator(provider, store=None, material_service=None):
    vector_store = store or FakeVectorStore()
    rag = RAGGenerator(FakeEmbeddings(), vector_store, llm=provider)
    return LessonGenerator(rag=rag, material_service=material_service), vector_store


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def test_generated_lesson_contains_every_required_section():
    provider = FakeProvider(content=FULL_LESSON)
    generator, store = _generator(provider)

    plan = generator.generate(course_id=COURSE, topic="Market segmentation")

    assert plan.success, plan.error
    assert plan.title == "Market segmentation lesson"
    assert set(plan.sections) == set(LESSON_SECTIONS)
    assert plan.missing_sections == []
    for key, title in SECTION_TITLES.items():
        assert title in plan.to_markdown()
        assert plan.sections[key].strip()


def test_retrieval_is_scoped_to_the_course_and_approved_materials():
    provider = FakeProvider(content=FULL_LESSON)
    generator, store = _generator(provider)

    generator.generate(course_id=COURSE, topic="Market segmentation")

    assert store.search_calls, "generation must retrieve source material"
    call = store.search_calls[0]
    assert call["course_id"] == COURSE
    assert call["approved_only"] is True


def test_lesson_lists_only_retrieved_sources_and_distinguishes_ai_text():
    provider = FakeProvider(content=FULL_LESSON)
    generator, _ = _generator(provider)

    plan = generator.generate(course_id=COURSE, topic="Market segmentation")
    markdown = plan.to_markdown()

    assert plan.source_citations == [1]
    assert plan.ai_suggestion_count == 5
    assert plan.invalid_citations == []
    assert "## References (source materials used)" in markdown
    assert "[1] market-analysis.txt (txt)" in markdown
    # Exactly one reference line: nothing beyond the retrieved source.
    reference_lines = [
        line for line in markdown.splitlines() if line.startswith("[")
    ]
    assert len(reference_lines) == 1
    assert AI_SUGGESTION_MARKER in markdown
    assert "teacher review and approval required" in markdown


def test_invented_citation_numbers_are_removed_before_saving():
    provider = FakeProvider(
        content=FULL_LESSON.replace("achieve? [1]", "achieve? [7]")
    )
    generator, _ = _generator(provider)

    plan = generator.generate(course_id=COURSE, topic="Market segmentation")
    markdown = plan.to_markdown()

    assert plan.invalid_citations == [7]
    assert "[7]" not in markdown
    assert "removed before saving: 7" in markdown
    assert plan.source_citations == [1]


def test_missing_sections_are_reported_instead_of_invented():
    partial = """# Partial lesson

## Learning objectives
- Define segmentation [1]

## Introduction
Short intro. (AI suggestion)
"""
    provider = FakeProvider(content=partial)
    generator, _ = _generator(provider)

    plan = generator.generate(course_id=COURSE, topic="Market segmentation")

    assert plan.success
    assert set(plan.sections) == {"learning_objectives", "introduction"}
    assert "assessment_questions" in plan.missing_sections
    assert len(plan.missing_sections) == len(LESSON_SECTIONS) - 2
    assert "Section(s) the model did not produce" in plan.to_markdown()


def test_unstructured_model_output_is_an_error_not_a_draft():
    provider = FakeProvider(content="Sorry, I cannot write a lesson right now.")
    generator, _ = _generator(provider)

    plan = generator.generate(course_id=COURSE, topic="Market segmentation")

    assert not plan.success
    assert "Lesson generation failed" in plan.error
    assert plan.sections == {}
    assert plan.stage_errors


def test_no_approved_material_stops_generation_without_calling_the_model():
    provider = FakeProvider(content=FULL_LESSON)
    generator, _ = _generator(provider, store=FakeVectorStore(results=[]))

    plan = generator.generate(course_id=COURSE, topic="Market segmentation")

    assert not plan.success
    assert "approved and published" in plan.error
    assert provider.calls == 0
    assert plan.sources == []


def test_missing_topic_or_course_is_rejected():
    provider = FakeProvider(content=FULL_LESSON)
    generator, _ = _generator(provider)

    assert not generator.generate(course_id=COURSE, topic="   ").success
    assert not generator.generate(course_id="", topic="Topic").success
    assert provider.calls == 0


def test_provider_failure_is_reported_without_a_draft():
    provider = FakeProvider(content="", error="Ollama is not running.")
    generator, _ = _generator(provider)

    plan = generator.generate(course_id=COURSE, topic="Market segmentation")

    assert not plan.success
    assert "Ollama is not running." in plan.error


def test_a_failed_stage_is_retried_before_giving_up():
    class FlakyProvider(FakeProvider):
        def generate_with_system(self, **kwargs):
            if self.calls == 0:
                self.calls += 1
                self.call_kwargs.append(kwargs)
                return LLMResponse(
                    content="", model="fake", backend="fake",
                    error="Ollama generation error: timed out",
                )
            return super().generate_with_system(**kwargs)

    provider = FlakyProvider(content=FULL_LESSON)
    generator, _ = _generator(provider)

    plan = generator.generate(course_id=COURSE, topic="Market segmentation")

    assert plan.success, plan.error
    assert set(plan.sections) == set(LESSON_SECTIONS)
    assert provider.calls >= 2
    assert any("timed out" in entry for entry in plan.stage_errors)


def test_stage_errors_survive_in_the_saved_document():
    provider = FakeProvider(content=FULL_LESSON)
    generator, _ = _generator(provider)

    plan = generator.generate(
        course_id=COURSE, topic="Market segmentation", stage_retries=0
    )
    plan.stage_errors.append("Step 99 attempt 1: simulated timeout")
    markdown = plan.to_markdown()

    assert "simulated timeout" in markdown


def test_unsourced_lines_are_marked_even_if_the_model_forgets_the_marker():
    from src.generation.lesson_generator import mark_unsourced_statements

    unmarked = FULL_LESSON.replace(" (AI suggestion)", "")
    provider = FakeProvider(content=unmarked)
    generator, _ = _generator(provider)

    plan = generator.generate(course_id=COURSE, topic="Market segmentation")

    assert plan.success, plan.error
    # Every section line that cites no source now carries the marker...
    for key, text in plan.sections.items():
        for line in text.splitlines():
            if line.strip() and "[1]" not in line:
                assert AI_SUGGESTION_MARKER in line, (key, line)
    # ...while cited lines stay untouched.
    assert AI_SUGGESTION_MARKER not in plan.sections["learning_objectives"]
    assert plan.ai_suggestion_count >= 5
    # The helper itself is idempotent.
    once = mark_unsourced_statements("- unsourced line\n- cited [1]")
    assert once.count(AI_SUGGESTION_MARKER) == 1
    assert mark_unsourced_statements(once) == once


def test_cut_off_sections_are_flagged_for_the_teacher():
    from src.generation.lesson_generator import looks_truncated

    cut = FULL_LESSON.replace(
        "Firms group customers by shared needs [1].",
        "Firms group customers by shared needs [1] и продолжение без конца",
    )
    provider = FakeProvider(content=cut)
    generator, _ = _generator(provider)

    plan = generator.generate(course_id=COURSE, topic="Market segmentation")

    assert plan.success, plan.error
    assert plan.truncated_sections == ["theoretical_explanation"]
    assert "cut off mid-sentence" in plan.to_markdown()

    assert looks_truncated("Обрыв без точки")
    assert not looks_truncated("Обрыв без точки.")
    assert not looks_truncated("- пункт списка без точки")
    assert not looks_truncated("Утверждение [1]")


def test_sanitize_citations_keeps_valid_and_drops_invalid():
    cleaned, invalid = sanitize_citations("Claims [1] and [3] and [0].", 1)
    assert invalid == [0, 3]
    assert cleaned == "Claims [1] and  and ."


# ---------------------------------------------------------------------------
# Draft creation + existing approval/publication workflow
# ---------------------------------------------------------------------------

class DeterministicTestEmbeddings:
    embedding_model = "test-multilingual-hash"

    def get_model_name(self):
        return self.embedding_model

    def get_embedding_dimension(self):
        return 64

    @staticmethod
    def _vector(text):
        vector = np.zeros(64, dtype=np.float32)
        for token in re.findall(r"[\w]+", text.casefold()):
            index = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16) % 64
            vector[index] += 1
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector

    def generate_embeddings(self, chunks):
        return [
            EmbeddedChunk(
                chunk=chunk,
                embedding=self._vector(chunk.content),
                embedding_model=self.embedding_model,
            )
            for chunk in chunks
        ]

    def generate_query_embedding(self, text):
        return self._vector(text)


def _material_workflow(tmp_path):
    embeddings = DeterministicTestEmbeddings()
    store = FAISSVectorStore(
        index_path=str(tmp_path / "faiss_index.bin"),
        meta_db_path=str(tmp_path / "local_memory.db"),
        embedding_dim=embeddings.get_embedding_dimension(),
    )
    service = CourseMaterialService(
        vector_store=store,
        embedding_generator=embeddings,
        data_dir=str(tmp_path),
        document_processor=UnifiedDocumentProcessor(),
    )
    store.ensure_course(COURSE, title="Practical Entrepreneurship")
    return store, service


def _plan() -> LessonPlan:
    return LessonPlan(
        course_id=COURSE,
        topic="Market segmentation",
        title="Market segmentation lesson",
        sections={key: f"{SECTION_TITLES[key]} content [1]" for key in LESSON_SECTIONS},
        sources=[
            {
                "source_file": "market-analysis.txt",
                "source_type": "txt",
                "location": "Document",
            }
        ],
        retrieval_count=1,
        generated_at="2026-12-14T00:00:00+00:00",
    )


def _row(db_path, doc_id):
    connection = sqlite3.connect(str(db_path))
    try:
        return connection.execute(
            "SELECT status, governance_status, publication_status "
            "FROM course_materials WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
    finally:
        connection.close()


def test_save_draft_creates_pending_review_material(tmp_path):
    store, service = _material_workflow(tmp_path)
    generator = LessonGenerator(
        rag=RAGGenerator(
            DeterministicTestEmbeddings(), store, llm=FakeProvider()
        ),
        material_service=service,
    )

    result = generator.save_draft(_plan())

    assert result["status"] == "ready"
    document = result["document"]
    assert document["filename"] == "AI Lesson - Market-segmentation-lesson.md"
    assert document["status"] == "ready"
    assert document["governance_status"] == "pending_review"
    assert document["enabled"] is False
    assert document["chunk_count"] > 0
    assert _row(tmp_path / "local_memory.db", document["doc_id"]) == (
        "ready",
        "pending_review",
        "draft",
    )
    store._db.close()


def test_saved_draft_is_not_retrievable_until_approved_and_published(tmp_path):
    store, service = _material_workflow(tmp_path)
    generator = LessonGenerator(
        rag=RAGGenerator(DeterministicTestEmbeddings(), store, llm=FakeProvider()),
        material_service=service,
    )
    doc_id = generator.save_draft(_plan())["document"]["doc_id"]
    vector = DeterministicTestEmbeddings._vector("market segmentation groups customers")

    # Draft: invisible to retrieval and to students.
    assert store.search(vector, course_id=COURSE, approved_only=True) == []
    assert service.list_student_materials("Student A", COURSE) == []

    # Approved but not published: still invisible.
    service.approve(doc_id)
    assert _row(tmp_path / "local_memory.db", doc_id)[1] == "approved"
    assert store.search(vector, course_id=COURSE, approved_only=True) == []
    assert service.list_student_materials("Student A", COURSE) == []

    # Published: now retrievable and visible to an enrolled student.
    store.enroll_student(COURSE, "Student A")
    service.publish(doc_id)
    assert _row(tmp_path / "local_memory.db", doc_id) == (
        "ready",
        "approved",
        "published",
    )
    assert store.search(vector, course_id=COURSE, approved_only=True)
    visible = service.list_student_materials("Student A", COURSE)
    assert [item["filename"] for item in visible] == [
        "AI Lesson - Market-segmentation-lesson.md"
    ]
    store._db.close()


def test_save_draft_requires_a_valid_lesson(tmp_path):
    store, service = _material_workflow(tmp_path)
    generator = LessonGenerator(
        rag=RAGGenerator(DeterministicTestEmbeddings(), store, llm=FakeProvider()),
        material_service=service,
    )

    with pytest.raises(ValueError, match="Generate a valid lesson"):
        generator.save_draft(
            LessonPlan(course_id=COURSE, topic="t", error="generation failed")
        )
    store._db.close()


def test_duplicate_lesson_content_is_reported_not_reingested(tmp_path):
    store, service = _material_workflow(tmp_path)
    generator = LessonGenerator(
        rag=RAGGenerator(DeterministicTestEmbeddings(), store, llm=FakeProvider()),
        material_service=service,
    )

    generator.save_draft(_plan())
    second = generator.save_draft(_plan())

    assert second["status"] == "duplicate"
    assert len(store.list_documents()) == 1
    store._db.close()


# ---------------------------------------------------------------------------
# Entry point / permissions
# ---------------------------------------------------------------------------

def test_teacher_navigation_exposes_the_lesson_generator_only_for_teachers():
    from ui import navigation

    item = next(
        entry
        for entry in navigation.nav_for_role("teacher")
        if entry["page"] == "lesson_generator"
    )
    assert item["label"] == "AI Lesson Generator"
    assert navigation.page_title_for("lesson_generator") == "AI Lesson Generator"
    assert navigation.page_allowed("teacher", "lesson_generator")
    assert not navigation.page_allowed("student", "lesson_generator")
    assert not navigation.page_allowed("administrator", "lesson_generator")
