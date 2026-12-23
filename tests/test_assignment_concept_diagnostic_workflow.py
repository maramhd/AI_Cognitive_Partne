"""Isolated integration test for concept-linked assignment evidence and review."""

import sqlite3

from src.assignments.assignment_service import AssignmentService
from src.assessment.concept_map_service import set_concept
from src.assessment.diagnostic_service import (
    DiagnosticService,
    list_reports,
    list_teacher_review_history,
    match_evidence_to_concept,
    set_teacher_review,
)
from src.assessment.evidence_collector import collect_student_evidence


def _database(path):
    with sqlite3.connect(path) as conn:
        conn.executescript("""
        CREATE TABLE users (
            id TEXT PRIMARY KEY, username TEXT, display_name TEXT, role TEXT
        );
        CREATE TABLE courses (
            course_id TEXT PRIMARY KEY, title TEXT, owner_user_id TEXT
        );
        CREATE TABLE course_enrollments (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, course_id TEXT,
            enrolled_at TEXT
        );
        CREATE TABLE assignments (
            assignment_id TEXT PRIMARY KEY, course_id TEXT, title TEXT,
            description TEXT, requirements TEXT, deadline TEXT, status TEXT,
            created_at TEXT
        );
        CREATE TABLE student_submissions (
            submission_id TEXT PRIMARY KEY, assignment_id TEXT, student_id TEXT,
            filename TEXT, file_hash TEXT, file_size INTEGER, submitted_at TEXT,
            status TEXT, metadata TEXT
        );
        CREATE TABLE submission_files (
            file_id TEXT PRIMARY KEY, submission_id TEXT, filename TEXT,
            stored_path TEXT, uploaded_at TEXT
        );
        CREATE TABLE instructor_final_grades (
            grade_id TEXT PRIMARY KEY, submission_id TEXT, instructor_id TEXT,
            final_score INTEGER, final_letter_grade TEXT, written_feedback TEXT,
            status TEXT, reviewed_at TEXT
        );
        CREATE TABLE assessment_rubrics (
            rubric_id TEXT PRIMARY KEY, assignment_id TEXT, criterion TEXT,
            max_score INTEGER, description TEXT
        );
        INSERT INTO users VALUES ('teacher-1','teacher','Teacher One','teacher');
        INSERT INTO users VALUES ('student-1','student','Student One','student');
        INSERT INTO courses VALUES ('course-1','Market Analysis','teacher-1');
        INSERT INTO course_enrollments (user_id,course_id,enrolled_at)
            VALUES ('student-1','course-1','2026-01-01');
        """)


def test_submission_rubric_grade_maps_to_concept_and_review_persists(tmp_path):
    db_path = str(tmp_path / "academic-test.db")
    _database(db_path)
    concept_id = set_concept(
        db_path,
        "course-1",
        lecture_label="Market Research",
        concept_name="Market Segmentation",
        keywords=["customer segment", "target audience"],
        learning_criterion="Justify target segments using evidence.",
        concept_id="concept-segmentation",
    )
    assignments = AssignmentService(db_path, str(tmp_path / "files"))
    assignment_id = assignments.create_assignment(
        "course-1", "Market Segmentation Analysis",
        "Analyze the target market.", "Submit an evidence-based segmentation.",
        status="published",
    )
    assignments.set_assignment_concept(assignment_id, concept_id)
    rubric_id = assignments.create_rubric_criterion(
        assignment_id, "Evidence-based segmentation", 100,
        "Selects and justifies segments with market evidence.",
    )
    assert assignments.list_rubric_criteria(assignment_id)[0]["rubric_id"] == rubric_id

    submission_id = assignments.submit_assignment(
        assignment_id,
        "student-1",
        "market-analysis.txt",
        b"The target audience is early-stage founders, supported by survey evidence.",
    )
    ungraded = collect_student_evidence(db_path, "student-1", "course-1")
    ungraded_item = next(e for e in ungraded["evidence"] if e["type"] == "submission_ungraded")
    assert ungraded_item["score"] is None
    assert ungraded_item["meta"]["concept_id"] == concept_id
    service = DiagnosticService(db_path)
    preliminary = service.generate_report("course-1", "student-1", use_llm=False)
    assert preliminary["concepts"][0]["status"] == "insufficient_evidence"
    assert ungraded_item["id"] in preliminary["concepts"][0]["evidence_ids"]

    assignments.create_or_update_final_grade(
        submission_id, "teacher-1", 86, "B", "Good evidence and clear segment rationale.",
        status="approved",
    )
    graded = collect_student_evidence(db_path, "student-1", "course-1")
    grade_item = next(e for e in graded["evidence"] if e["type"] == "submission_grade")
    assert grade_item["score"] == 86
    assert grade_item["meta"]["concept_id"] == concept_id
    report = service.generate_and_save("course-1", "student-1", use_llm=False)
    concept = report["concepts"][0]
    assert report["diagnostic_rules_version"] == 2
    assert concept["concept_id"] == concept_id
    assert concept["status"] == "insufficient_evidence"
    assert concept["evidence_sufficiency"] == "Limited (1 scored item)"
    assert any(
        item["type"] == "submission_grade" and item["score"] == 86
        for item in report["evidence"]
    )
    assert grade_item["id"] in concept["evidence_ids"]
    assert report["behavior"]["graded_submissions"] == 1

    report_id = list_reports(db_path, "course-1", "student-1")[0]["report_id"]
    set_teacher_review(
        db_path, report_id, status="accepted", notes="Reviewed against rubric.",
        reviewed_by="teacher-1",
    )
    history = list_teacher_review_history(db_path, report_id)
    assert history[-1]["status"] == "accepted"
    assert history[-1]["notes"] == "Reviewed against rubric."


def test_explicit_concept_link_rejects_cross_course_link(tmp_path):
    db_path = str(tmp_path / "scoped-test.db")
    _database(db_path)
    set_concept(db_path, "another-course", "L1", "Private concept")
    service = AssignmentService(db_path, str(tmp_path / "files"))
    assignment = service.create_assignment("course-1", "Task", "Description", "Requirements")
    try:
        service.set_assignment_concept(assignment, "unknown-or-other-course-concept")
    except ValueError as exc:
        assert "assignment's course" in str(exc)
    else:
        raise AssertionError("Cross-course concept links must be rejected")


def test_unlinked_assignment_evidence_does_not_keyword_map_to_concept():
    concept = {
        "concept_id": "concept-market",
        "lecture_label": "Market Analysis",
        "concept_name": "Market Segmentation",
        "keywords": ["market", "segmentation", "customer needs"],
    }
    evidence = [{
        "type": "submission_ungraded",
        "text": "Market Analysis submitted",
        "score": None,
        "meta": {"assignment": "Market Analysis"},
    }]
    assert match_evidence_to_concept(evidence, concept) == []
