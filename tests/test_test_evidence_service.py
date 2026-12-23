import sqlite3

import pytest

from src.assessment.concept_map_service import set_concept
from src.assessment.diagnostic_service import DiagnosticService
from src.assessment.test_evidence_service import (
    add_activity_evidence,
    add_chat_evidence,
    add_submission_grade,
    add_test_score,
    create_demo_student,
)


@pytest.fixture()
def isolated_db(tmp_path):
    path = str(tmp_path / "test-evidence.db")
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE users (
            id TEXT PRIMARY KEY,
            username TEXT UNIQUE,
            password_hash TEXT,
            display_name TEXT,
            role TEXT,
            status TEXT,
            created_at TEXT
        );
        CREATE TABLE courses (
            course_id TEXT PRIMARY KEY,
            institution_id TEXT,
            owner_user_id TEXT,
            title TEXT,
            description TEXT,
            metadata TEXT,
            status TEXT,
            created_at TEXT
        );
        CREATE TABLE course_enrollments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            course_id TEXT,
            enrolled_at TEXT
        );
        INSERT INTO users
            (id, username, password_hash, display_name, role, status, created_at)
        VALUES
            ('teacher-test', 'teacher_test', 'unused', '[TEST] Teacher',
             'teacher', 'active', '2026-01-01');
        INSERT INTO courses
            (course_id, owner_user_id, title, status, created_at)
        VALUES
            ('course-test', 'teacher-test', '[TEST] Course',
             'active', '2026-01-01');
        """
    )
    conn.commit()
    conn.close()
    set_concept(
        path,
        "course-test",
        "Lesson 1",
        "Evidence Linking",
        ["evidence", "citation", "claim"],
        learning_criterion="Support a claim with dated evidence.",
        concept_id="concept-evidence-linking",
    )
    return path


def test_demo_student_and_grade_evidence_feed_diagnostic(isolated_db):
    student = create_demo_student(
        isolated_db,
        "course-test",
        "Strong Student",
    )
    # The documented rule needs at least three consistent mastery-bearing
    # results before a concept may be labelled mastered, so enter a real
    # three-assignment streak instead of a single grade.
    for day, score in ((1, 92), (2, 90), (3, 88)):
        add_submission_grade(
            isolated_db,
            "course-test",
            student["id"],
            "teacher-test",
            "Evidence Linking",
            score,
            "The student cites a specific source and explains the claim.",
            f"test-assignment-{day}.pdf",
            f"2026-12-0{day}T10:00:00",
            concept_id="concept-evidence-linking",
        )

    report = DiagnosticService(isolated_db).generate_report(
        "course-test",
        student["id"],
        use_llm=False,
    )
    row = next(r for r in report["concepts"] if r["concept"] == "Evidence Linking")
    assert row["status"] == "mastered"
    assert row["confidence"] == "high"
    assert len(row["evidence_ids"]) >= 3

    with sqlite3.connect(isolated_db) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM course_enrollments "
            "WHERE user_id=? AND course_id=?",
            (student["id"], "course-test"),
        ).fetchone()[0] == 1


def test_single_grade_stays_provisional_not_mastered(isolated_db):
    """One strong grade alone must never claim mastery (reliability rule)."""
    student = create_demo_student(
        isolated_db,
        "course-test",
        "Single Grade Student",
    )
    add_submission_grade(
        isolated_db,
        "course-test",
        student["id"],
        "teacher-test",
        "Evidence Linking",
        95,
        "Strong citation on one assignment.",
        "only-assignment.pdf",
        "2026-12-01T10:00:00",
        concept_id="concept-evidence-linking",
    )

    report = DiagnosticService(isolated_db).generate_report(
        "course-test",
        student["id"],
        use_llm=False,
    )
    row = next(r for r in report["concepts"] if r["concept"] == "Evidence Linking")
    assert row["status"] == "insufficient_evidence"
    assert row["evidence_ids"]
    assert "at least 3 consistent scored items" in row["evidence_explanation"]


def test_conflicting_grades_and_video_open_remain_visible(isolated_db):
    student = create_demo_student(
        isolated_db,
        "course-test",
        "Mixed Student",
    )
    add_submission_grade(
        isolated_db,
        "course-test",
        student["id"],
        "teacher-test",
        "Evidence Linking",
        95,
        "Strong citation.",
        "submission-1.txt",
        "2026-12-01T10:00:00",
        concept_id="concept-evidence-linking",
    )
    add_submission_grade(
        isolated_db,
        "course-test",
        student["id"],
        "teacher-test",
        "Evidence Linking",
        45,
        "Weak citation.",
        "submission-2.txt",
        "2026-12-02T10:00:00",
        concept_id="concept-evidence-linking",
    )
    add_activity_evidence(
        isolated_db,
        "course-test",
        student["id"],
        "Evidence Linking",
        "video_watch_seconds",
        "lecture-video.mp4",
        "2026-12-03T10:00:00",
    )

    report = DiagnosticService(isolated_db).generate_report(
        "course-test",
        student["id"],
        use_llm=False,
    )
    row = next(r for r in report["concepts"] if r["concept"] == "Evidence Linking")
    assert row["conflicting_evidence"] is True
    assert row["confidence"] == "low"
    assert any(
        item["type"] == "activity"
        for item in report["evidence"]
        if item["id"] in row["evidence_ids"]
    ) is False


def test_test_score_and_chat_are_persisted_without_manual_report_data(isolated_db):
    student = create_demo_student(
        isolated_db,
        "course-test",
        "Chat Student",
    )
    add_test_score(
        isolated_db,
        student["id"],
        "course-test",
        "post",
        72,
        "Evidence Linking",
        "post-test",
        "2026-12-04T10:00:00",
    )
    add_chat_evidence(
        isolated_db,
        "course-test",
        student["id"],
        "Evidence Linking",
        "I used the dated evidence to support my claim.",
        "chat-conversation",
        "2026-12-04T11:00:00",
    )

    report = DiagnosticService(isolated_db).generate_report(
        "course-test",
        student["id"],
        use_llm=False,
    )
    row = next(r for r in report["concepts"] if r["concept"] == "Evidence Linking")
    assert row["status"] in ("insufficient_evidence", "developing")
    assert report["evidence"]
