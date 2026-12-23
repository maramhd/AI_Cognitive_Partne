"""
Tests for the AI preliminary assessment service.

Uses fake AssignmentService/RAG objects only: no database, network, or model.
"""

import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from src.assignments.ai_feedback_service import (  # noqa: E402
    SUGGESTED_PATHS_HEADER,
    AiFeedbackService,
)


LABELED_RESPONSE = """SUMMARY:
The submission addresses the main topic but relies on unsupported claims [1].
**STRENGTHS:**
- Clear structure
- Uses relevant terminology [2]
## WEAKNESSES
The second requirement is not explained and one claim has no citation.
REQUIREMENTS_COMPARISON:
Requirement 1 is present; requirement 2 is missing [1].
IMPROVEMENTS:
Add evidence for each claim and define the key terms before revising.
RUBRIC_OBSERVATIONS:
Analysis: partial [2]; Evidence: limited [1].
SUGGESTED_PATHS:
1. Review lecture 3 on evidence evaluation [1].
- Revisit the rubric and check requirement 2 before revising.
PRELIMINARY_SCORE:
78/100
"""


@dataclass
class FakeRAGResult:
    """Minimal stand-in for RAGResult."""

    response: str
    sources_used: List[Dict[str, Any]]


class FakeRAG:
    """Records RAG calls and returns a fixed English response."""

    def __init__(self, response: str = LABELED_RESPONSE) -> None:
        self.response = response
        self.calls: List[Dict[str, Any]] = []
        self.sources = [
            {
                "reference": "[1]",
                "source_file": "lecture-03.pdf",
                "source_type": "pdf",
                "page_number": 4,
            },
            {"reference": "[2]", "source_file": "rubric.md", "source_type": "md"},
        ]

    def generate_response(
        self,
        query: str,
        course_id: Optional[str] = None,
        db_path: Optional[str] = None,
        approved_only: bool = True,
        student_id: Optional[str] = None,
        **kwargs: Any,
    ) -> FakeRAGResult:
        self.calls.append(
            {
                "query": query,
                "course_id": course_id,
                "db_path": db_path,
                "approved_only": approved_only,
                "student_id": student_id,
            }
        )
        return FakeRAGResult(response=self.response, sources_used=self.sources)


class FakeAssignmentService:
    """In-memory replacement for AssignmentService with call recording."""

    def __init__(self, file_content: Optional[bytes] = b"My essay argues that X leads to Y.") -> None:
        self.db_path = "from-service.db"
        self.assignments = {
            "assignment-1": {
                "assignment_id": "assignment-1",
                "course_id": "course-1",
                "title": "Evidence and Argument",
                "description": "Write a short critical analysis.",
                "requirements": "Cite two sources and address both rubric criteria.",
            }
        }
        self.submissions = {
            "submission-1": {
                "submission_id": "submission-1",
                "assignment_id": "assignment-1",
                "student_id": "student-1",
                "filename": "essay.txt",
                "status": "submitted",
                "submitted_at": "2026-01-01T10:00:00",
                "metadata": '{"attempt": 1}',
            }
        }
        self.files: Dict[str, tuple] = {}
        if file_content is not None:
            self.files["submission-1"] = ("essay.txt", file_content)
        self.assessment: Optional[Dict[str, Any]] = None
        self.saved: List[Dict[str, Any]] = []
        self.grade_changes: List[Dict[str, Any]] = []

    def get_assignment(self, assignment_id: str) -> Optional[Dict[str, Any]]:
        return dict(self.assignments[assignment_id]) if assignment_id in self.assignments else None

    def get_submission(self, submission_id: str) -> Optional[Dict[str, Any]]:
        return dict(self.submissions[submission_id]) if submission_id in self.submissions else None

    def get_submission_file(self, submission_id: str) -> Optional[tuple]:
        return self.files.get(submission_id)

    def get_ai_preliminary_assessment(self, submission_id: str) -> Optional[Dict[str, Any]]:
        return dict(self.assessment) if self.assessment else None

    def list_rubric_criteria(self, assignment_id: str) -> List[Dict[str, Any]]:
        return [
            {
                "criterion": "Analysis",
                "max_score": 50,
                "description": "Quality of critical analysis",
            },
            {
                "criterion": "Use of evidence",
                "max_score": 50,
                "description": "Grounding in approved sources",
            },
        ]

    def create_ai_preliminary_assessment(
        self,
        submission_id: str,
        ai_summary: str,
        ai_strengths: str,
        ai_weaknesses: str,
        ai_requirements_comparison: str,
        ai_improvements: str,
        ai_rubric_observations: str,
        ai_preliminary_score: Optional[int] = None,
    ) -> str:
        payload = {
            "submission_id": submission_id,
            "ai_summary": ai_summary,
            "ai_strengths": ai_strengths,
            "ai_weaknesses": ai_weaknesses,
            "ai_requirements_comparison": ai_requirements_comparison,
            "ai_improvements": ai_improvements,
            "ai_rubric_observations": ai_rubric_observations,
            "ai_preliminary_score": ai_preliminary_score,
        }
        self.saved.append(payload)
        self.assessment = dict(payload)
        return "assessment-1"

    def create_or_update_final_grade(self, **kwargs: Any) -> str:
        """A final grade write must never happen in this service."""
        self.grade_changes.append(kwargs)
        return "grade-1"


def _run(rag: FakeRAG, assignment_service: Optional[FakeAssignmentService] = None):
    service = FakeAssignmentService() if assignment_service is None else assignment_service
    result = AiFeedbackService(
        service, rag_generator=rag, db_path="explicit.db"
    ).generate_and_store(
        submission_id="submission-1",
        assignment_id="assignment-1",
        course_id="course-1",
        student_id="student-1",
    )
    return service, result


def test_fields_are_saved_and_suggested_paths_prepended_to_improvements():
    """All storage fields are populated and paths are visible in ai_improvements."""
    service, result = _run(FakeRAG())

    assert len(service.saved) == 1
    saved = service.saved[0]
    for field_name in (
        "ai_summary",
        "ai_strengths",
        "ai_weaknesses",
        "ai_requirements_comparison",
        "ai_improvements",
        "ai_rubric_observations",
        "ai_preliminary_score",
    ):
        assert getattr(result, field_name) == saved[field_name]

    assert saved["ai_improvements"].startswith(SUGGESTED_PATHS_HEADER)
    assert "Review lecture 3 on evidence evaluation" in saved["ai_improvements"]
    assert result.suggested_paths == [
        "Review lecture 3 on evidence evaluation [1].",
        "Revisit the rubric and check requirement 2 before revising.",
    ]
    assert result.sources_used[0]["source_file"] == "lecture-03.pdf"
    assert result.assessment_id == "assessment-1"
    assert service.grade_changes == []


def test_prompt_forbids_direct_answer_and_uses_english_only_instructions():
    """The RAG prompt asks for critical feedback, not a ready-made answer."""
    rag = FakeRAG()
    _run(rag)
    raw_prompt = rag.calls[0]["query"]
    prompt = raw_prompt.lower()

    assert "do not provide a direct answer" in prompt
    assert "ready-made solution" in prompt
    assert "approved course sources" in prompt
    assert "do not write the submission for the student" in prompt
    assert "answer in russian" not in prompt
    assert "answer in arabic" not in prompt
    assert "respond entirely in english" in prompt
    for label in (
        "SUMMARY:",
        "STRENGTHS:",
        "WEAKNESSES:",
        "REQUIREMENTS_COMPARISON:",
        "IMPROVEMENTS:",
        "RUBRIC_OBSERVATIONS:",
        "SUGGESTED_PATHS:",
        "PRELIMINARY_SCORE:",
    ):
        assert label in raw_prompt


def test_course_id_db_path_and_grounding_flags_are_passed_to_rag():
    """RAG receives the course scope and the explicit database path."""
    rag = FakeRAG()
    _run(rag)
    call = rag.calls[0]

    assert call["course_id"] == "course-1"
    assert call["db_path"] == "explicit.db"
    assert call["approved_only"] is True
    assert call["student_id"] == "student-1"


def test_labeled_sections_are_parsed_robustly():
    """Plain, bold and Markdown-heading labels all parse with a bounded score."""
    _, result = _run(FakeRAG())

    assert result.ai_summary == (
        "The submission addresses the main topic but relies on unsupported claims [1]."
    )
    assert "Clear structure" in result.ai_strengths
    assert "Uses relevant terminology [2]" in result.ai_strengths
    assert "second requirement is not explained" in result.ai_weaknesses
    assert "requirement 2 is missing" in result.ai_requirements_comparison
    assert "define the key terms" in result.ai_improvements
    assert "Analysis: partial [2]" in result.ai_rubric_observations
    assert result.ai_preliminary_score == 78


def test_unstructured_response_falls_back_to_summary_only():
    """An unlabeled model reply is stored verbatim as a summary, nothing else."""
    service, result = _run(FakeRAG(response="A short review with no labels."))

    assert result.ai_summary == "A short review with no labels."
    assert result.ai_strengths == ""
    assert result.ai_weaknesses == ""
    assert result.ai_requirements_comparison == ""
    assert result.ai_rubric_observations == ""
    assert result.ai_preliminary_score is None
    assert result.suggested_paths == []
    assert service.saved[0]["ai_improvements"].startswith(SUGGESTED_PATHS_HEADER)


def test_default_generator_is_deterministic_and_offline():
    """Without an injected RAG, the built-in offline generator still stores feedback."""
    service = FakeAssignmentService()
    result = AiFeedbackService(service).generate_and_store(
        "submission-1", "assignment-1", "course-1"
    )

    assert result.sources_used == []
    assert "unavailable" in result.ai_summary.lower()
    assert result.ai_preliminary_score is None
    assert len(service.saved) == 1
    assert result.ai_summary == service.saved[0]["ai_summary"]


def test_submission_pdf_is_extracted_through_unified_processor(monkeypatch):
    from src.document_processing import unified_processor
    from src.document_processing.doc_processor import DocumentChunk

    service = FakeAssignmentService(file_content=b"%PDF-1.4 real student file")
    service.files["submission-1"] = ("essay.pdf", b"%PDF-1.4 real student file")

    def fake_process(self, file_path):
        assert str(file_path).lower().endswith(".pdf")
        return [
            DocumentChunk(
                content="The student argues that segmentation improves targeting.",
                source_file="essay.pdf",
                source_type="pdf",
            )
        ]

    monkeypatch.setattr(
        unified_processor.UnifiedDocumentProcessor,
        "process_document",
        fake_process,
    )
    rag = FakeRAG()
    _run(rag, service)

    assert "segmentation improves targeting" in rag.calls[0]["query"]


def test_metadata_is_used_when_no_submission_file_exists():
    """Missing file bytes fall back to a short, English metadata description."""
    service = FakeAssignmentService(file_content=None)
    rag = FakeRAG()
    _run(rag, service)
    prompt = rag.calls[0]["query"]

    assert "Filename: essay.txt" in prompt
    assert 'Metadata: {"attempt": 1}' in prompt
    assert "submission-1" not in prompt  # no raw database record is echoed


def test_non_latin_submission_text_does_not_trigger_translated_model_output():
    """Foreign-script student text is escaped so RAG stays in English."""
    service = FakeAssignmentService(file_content="Студенческий ответ = إجابة الطالب".encode("utf-8"))
    rag = FakeRAG()
    _run(rag, service)
    prompt = rag.calls[0]["query"]

    assert "\\u0441" in prompt  # Cyrillic escaped, not emitted as a directive trigger
    assert "\\u0625" in prompt  # Arabic escaped
    assert "_answer in russian" not in prompt.lower()
    assert "respond entirely in english" in prompt.lower()
