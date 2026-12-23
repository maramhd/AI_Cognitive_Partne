"""Evidence-integrity, threshold and teacher-review tests.

Guards the invariants that must never drift:

- Thresholds: mastered >= 80, developing 60-79, needs_support < 60,
  otherwise insufficient_evidence.
- Participation is never mastery; practice quizzes can indicate
  developing/needs_support but never confirm mastered alone.
- AI status and instructor status stay distinguishable.
- Student data is isolated per student and course.
"""

from __future__ import annotations

import sqlite3

import pytest

from src.assessment.concept_map_service import (
    ensure_concept_map_tables,
    set_concept,
)
from src.assessment.evidence_collector import (
    CORRECTNESS_TYPES,
    MASTERY_BEARING_TYPES,
    SUPPLEMENTARY_TYPES,
    collect_student_evidence,
)
from src.assessment.diagnostic_service import (
    DiagnosticService,
    _baseline_status,
    evidence_sufficiency,
    ensure_diagnostic_tables,
    list_concept_review_history,
    list_concept_reviews,
    list_reports,
    list_teacher_review_history,
    set_concept_review,
    set_teacher_review,
)
from src.assignments.assignment_service import ensure_assignment_concept_tables

COURSE = "course-x"
TEACHER = "teacher-1"

DDL = """
CREATE TABLE users (
    id TEXT PRIMARY KEY, username TEXT, display_name TEXT, role TEXT
);
CREATE TABLE course_enrollments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT, course_id TEXT, enrolled_at TEXT
);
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
CREATE TABLE assignments (
    assignment_id TEXT PRIMARY KEY,
    course_id TEXT, title TEXT, description TEXT, requirements TEXT,
    deadline TEXT, status TEXT, created_at TEXT
);
CREATE TABLE student_submissions (
    submission_id TEXT PRIMARY KEY,
    assignment_id TEXT, student_id TEXT, filename TEXT,
    file_hash TEXT, file_size INTEGER, submitted_at TEXT,
    status TEXT, metadata TEXT
);
CREATE TABLE instructor_final_grades (
    grade_id TEXT PRIMARY KEY,
    submission_id TEXT, instructor_id TEXT, final_score INTEGER,
    final_letter_grade TEXT, written_feedback TEXT, status TEXT,
    reviewed_at TEXT
);
CREATE TABLE ai_preliminary_assessments (
    assessment_id TEXT PRIMARY KEY,
    submission_id TEXT, ai_summary TEXT, ai_strengths TEXT,
    ai_weaknesses TEXT, ai_requirements_comparison TEXT,
    ai_improvements TEXT, ai_rubric_observations TEXT,
    ai_preliminary_score INTEGER, created_at TEXT
);
CREATE TABLE student_assessment_scores (
    score_id TEXT PRIMARY KEY,
    student_id TEXT, course_id TEXT, assessment_type TEXT,
    score REAL, max_score REAL, recorded_at TEXT, notes TEXT
);
CREATE TABLE student_learning_activity (
    activity_id TEXT PRIMARY KEY,
    student_id TEXT, course_id TEXT, activity_type TEXT,
    activity_data TEXT, recorded_at TEXT
);
"""


@pytest.fixture()
def db(tmp_path):
    path = str(tmp_path / "evidence.db")
    conn = sqlite3.connect(path)
    conn.executescript(DDL)
    conn.commit()
    conn.close()
    ensure_diagnostic_tables(path)
    ensure_concept_map_tables(path)
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO users VALUES ('student-1', 'anna', 'Anna', 'student')"
    )
    conn.execute(
        "INSERT INTO users VALUES ('student-2', 'boris', 'Boris', 'student')"
    )
    conn.execute(
        "INSERT INTO course_enrollments (user_id, course_id, enrolled_at) "
        "VALUES ('student-1', ?, '2026-01-01')", (COURSE,)
    )
    conn.execute(
        "INSERT INTO course_enrollments (user_id, course_id, enrolled_at) "
        "VALUES ('student-2', ?, '2026-01-01')",
        (COURSE,),
    )
    conn.commit()
    conn.close()
    set_concept(path, COURSE, lecture_label="L1",
                concept_name="Segmentation",
                keywords=["segmentation", "segments"], concept_id="cv1")
    return path


def _add_chat(db, student, text, sources="[]", metadata=None, conv=None):
    conn = sqlite3.connect(db)
    cid = conv or f"conv-{student}"
    conn.execute(
        "INSERT OR IGNORE INTO conversations VALUES (?, ?, ?, 't', '1', '1')",
        (cid, student, COURSE),
    )
    conn.execute(
        "INSERT INTO conversation_messages VALUES (?, ?, 'user', ?, '1', ?, ?)",
        (f"m-{cid}-{conn.execute('SELECT COUNT(*) FROM conversation_messages').fetchone()[0]}",
         cid, text, sources, metadata),
    )
    conn.commit()
    conn.close()


def _add_grade(db, student, score, title="Segmentation task"):
    conn = sqlite3.connect(db)
    n = conn.execute("SELECT COUNT(*) FROM student_submissions").fetchone()[0]
    sub = f"sub-{n}"
    conn.execute(
        "INSERT INTO assignments VALUES (?, ?, ?, 'd', 'r', NULL, 'published', '1')",
        (f"asg-{n}", COURSE, title),
    )
    conn.execute(
        "INSERT INTO student_submissions VALUES (?, ?, ?, 'f.pdf', 'h', 1, '1', 'graded', NULL)",
        (sub, f"asg-{n}", student),
    )
    conn.execute(
        "INSERT INTO instructor_final_grades VALUES (?, ?, ?, ?, 'B', 'ok', 'final', '1')",
        (f"gr-{n}", sub, TEACHER, int(score)),
    )
    conn.commit()
    conn.close()
    ensure_assignment_concept_tables(db)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO assignment_concept_links VALUES (?, ?)",
            (f"asg-{n}", "cv1"),
        )


def _add_quiz_attempt(db, student, correct_percent):
    from src.studio.quiz_service import record_quiz_attempt
    record_quiz_attempt(
        db, student, COURSE, "Practice Quiz",
        [{"question": "q", "student_answer": "a",
          "is_correct": correct_percent >= 80}],
    )


# ---------------------------------------------------------------------------
# Evidence type taxonomy
# ---------------------------------------------------------------------------
def test_evidence_type_buckets():
    assert CORRECTNESS_TYPES == {"submission_grade", "test_score", "quiz_score"}
    assert MASTERY_BEARING_TYPES == {"submission_grade", "test_score"}
    # Practice quiz is correctness-bearing but not mastery-bearing.
    assert "quiz_score" in CORRECTNESS_TYPES
    assert "quiz_score" not in MASTERY_BEARING_TYPES
    assert "chat_question" in SUPPLEMENTARY_TYPES
    assert "student_explanation" in SUPPLEMENTARY_TYPES
    assert "audio_explanation" in SUPPLEMENTARY_TYPES


# ---------------------------------------------------------------------------
# Thresholds (must not drift)
# ---------------------------------------------------------------------------
def test_baseline_thresholds_exact():
    def item(score, etype="submission_grade"):
        return {"type": etype, "score": score, "text": "", "meta": {}}

    # One or two results can be reported, but cannot establish mastery/gaps.
    assert _baseline_status([item(100)]) == "insufficient_evidence"
    assert _baseline_status([item(0), item(0)]) == "insufficient_evidence"

    # Three consistent mastery-bearing results establish the corresponding band.
    assert _baseline_status([item(80)] * 3) == "mastered"
    assert _baseline_status([item(100)] * 3) == "mastered"
    assert _baseline_status([item(79)] * 3) == "developing"
    assert _baseline_status([item(60)] * 3) == "developing"
    assert _baseline_status([item(59)] * 3) == "needs_support"
    assert _baseline_status([item(0)] * 3) == "needs_support"
    assert _baseline_status([item(95), item(95), item(55)]) == "insufficient_evidence"

    # No correctness evidence at all -> insufficient, never a guess.
    assert _baseline_status([]) == "insufficient_evidence"
    assert _baseline_status([
        {"type": "chat_question", "score": None, "text": "q", "meta": {}},
        {"type": "activity", "score": None, "text": "", "meta": {}},
    ]) == "insufficient_evidence"


def test_quiz_alone_never_reaches_mastered():
    quiz = {"type": "quiz_score", "score": 100, "text": "", "meta": {}}
    assert _baseline_status([quiz]) == "insufficient_evidence"
    assert _baseline_status([quiz, quiz, quiz]) == "developing"  # practice is capped
    assert _baseline_status([
        {"type": "quiz_score", "score": 50, "text": "", "meta": {}}
    ] * 3) == "needs_support"
    # With mastery-bearing evidence present, mastery is possible again.
    assert _baseline_status([
        quiz,
        {"type": "submission_grade", "score": 95, "text": "", "meta": {}},
    ] * 3) == "mastered"


def test_sufficiency_counts_scored_evidence_not_participation():
    grade = {"type": "submission_grade", "score": 86}
    chat = {"type": "chat_question", "score": None}
    activity = {"type": "activity", "score": None}
    ungraded = {"type": "submission_ungraded", "score": None}

    assert evidence_sufficiency("en", [grade, chat, activity, ungraded]) == (
        "Limited (1 scored item)"
    )
    assert evidence_sufficiency("en", [chat, activity, ungraded]) == (
        "No scored evidence"
    )
    assert evidence_sufficiency("en", [grade, grade, grade]) == (
        "Sufficient (3 scored items)"
    )


def test_participation_alone_is_not_mastery(db):
    _add_chat(db, "student-1",
              "How does segmentation work? Because I think it splits markets.")
    bundle = collect_student_evidence(db, "student-1", COURSE)
    types = {e["type"] for e in bundle["evidence"]}
    assert "chat_question" in types or "student_explanation" in types
    assert not (types & MASTERY_BEARING_TYPES)

    service = DiagnosticService(db, llm=None)
    report = service.generate_report(COURSE, "student-1", use_llm=False)
    for row in report["concepts"]:
        assert row["status"] in {"insufficient_evidence", "needs_support",
                                 "developing"}
        assert row["status"] != "mastered"


def test_video_viewing_alone_never_produces_a_learning_judgement(db):
    conn = sqlite3.connect(db)
    conn.execute(
        """INSERT INTO student_learning_activity
           (activity_id, student_id, course_id, activity_type, activity_data, recorded_at)
           VALUES ('view-1', 'student-1', ?, 'video_view',
                   '{"filename":"lecture.mp4","watch_seconds":900}', '2026-01-02')""",
        (COURSE,),
    )
    conn.commit()
    conn.close()

    report = DiagnosticService(db, llm=None).generate_report(
        COURSE, "student-1", use_llm=False,
    )
    assert report["concepts"][0]["status"] == "insufficient_evidence"
    assert report["concepts"][0]["confidence"] == "none"
    assert "No concept-linked scored evidence" in report["concepts"][0]["evidence_explanation"]


# ---------------------------------------------------------------------------
# Collection is scoped and honest about missing sources
# ---------------------------------------------------------------------------
def test_evidence_is_scoped_to_student_and_course(db):
    _add_grade(db, "student-1", 95)
    _add_grade(db, "student-2", 10)

    mine = collect_student_evidence(db, "student-1", COURSE)
    theirs = collect_student_evidence(db, "student-2", COURSE)
    assert mine["evidence"] and theirs["evidence"]
    # Scoping is done by the query: only the requested student's rows appear.
    assert len(mine["evidence"]) == 1
    assert len(theirs["evidence"]) == 1
    assert mine["evidence"][0]["score"] == 95.0
    assert theirs["evidence"][0]["score"] == 10.0
    # An unenrolled student gets nothing.
    assert collect_student_evidence(db, "student-9", COURSE)["evidence"] == []


def test_chat_message_metadata_is_recorded_as_activity_only(db):
    _add_chat(
        db, "student-1",
        "I think segmentation splits the market because of shared needs.",
        metadata='{"guided_learning": true, "activity_only": true, '
                 '"student": {"provides_explanation": true}, '
                 '"concept_name": "Segmentation"}',
    )
    bundle = collect_student_evidence(db, "student-1", COURSE)
    explanations = [e for e in bundle["evidence"]
                    if e["type"] == "student_explanation"]
    assert explanations, "explanation evidence should be extracted"
    assert explanations[0].get("score") is None  # never a score


def test_missing_sources_reported_not_invented(db):
    bundle = collect_student_evidence(db, "student-1", COURSE)
    assert bundle["evidence"] == []
    assert "quiz_results" in bundle["missing_sources"]


# ---------------------------------------------------------------------------
# Teacher per-concept review (AI vs instructor kept apart)
# ---------------------------------------------------------------------------
def test_concept_review_requires_status_when_changing(db):
    with pytest.raises(ValueError):
        set_concept_review(db, "r1", COURSE, "student-1", "cv1",
                           "Segmentation", decision="modified")
    with pytest.raises(ValueError):
        set_concept_review(db, "r1", COURSE, "student-1", "cv1",
                           "Segmentation", decision="whatever",
                           teacher_status="mastered")


def test_concept_review_roundtrip_and_latest_wins(db):
    report = DiagnosticService(db, llm=None).generate_and_save(
        COURSE, "student-1", use_llm=False,
    )
    report_id = report["report_id"]
    set_concept_review(db, report_id, COURSE, "student-1", "cv1", "Segmentation",
                       decision="accepted", reviewed_by=TEACHER)
    reviews = list_concept_reviews(db, report_id)
    assert reviews["cv1"]["decision"] == "accepted"
    assert reviews["cv1"]["teacher_status"] is None  # AI status untouched

    set_concept_review(db, report_id, COURSE, "student-1", "cv1", "Segmentation",
                       decision="rejected", teacher_status="mastered",
                       teacher_note="Strong assignment work",
                       reviewed_by=TEACHER)
    reviews = list_concept_reviews(db, report_id)
    assert len(reviews) == 1  # compatibility view returns latest per concept
    assert reviews["cv1"]["decision"] == "rejected"
    assert reviews["cv1"]["teacher_status"] == "mastered"
    history = list_concept_review_history(db, report_id, "cv1")
    assert [entry["decision"] for entry in history] == ["accepted", "rejected"]


def test_concept_review_rejects_another_reports_student_or_concept(db):
    report = DiagnosticService(db, llm=None).generate_and_save(
        COURSE, "student-1", use_llm=False,
    )
    with pytest.raises(ValueError, match="does not match"):
        set_concept_review(
            db, report["report_id"], COURSE, "student-2", "cv1",
            "Segmentation", decision="accepted",
        )
    with pytest.raises(ValueError, match="not part"):
        set_concept_review(
            db, report["report_id"], COURSE, "student-1", "other",
            "Other concept", decision="accepted",
        )


def test_concept_reviews_are_scoped_to_report(db):
    report1 = DiagnosticService(db, llm=None).generate_and_save(
        COURSE, "student-1", use_llm=False,
    )
    report2 = DiagnosticService(db, llm=None).generate_and_save(
        COURSE, "student-1", use_llm=False,
    )
    set_concept_review(db, report1["report_id"], COURSE, "student-1", "cv1", "Segmentation",
                       decision="accepted")
    set_concept_review(db, report2["report_id"], COURSE, "student-1", "cv1", "Segmentation",
                       decision="rejected", teacher_status="developing")
    assert list_concept_reviews(db, report1["report_id"])["cv1"]["decision"] == "accepted"
    assert list_concept_reviews(db, report2["report_id"])["cv1"]["decision"] == "rejected"


def test_report_level_review_status_validation(db):
    with pytest.raises(ValueError):
        set_teacher_review(db, "r1", status="looks_good")
    assert set_teacher_review(db, "r1", status="accepted",
                              reviewed_by=TEACHER) in (True, False)


def test_ai_report_and_review_stored_together(db):
    _add_grade(db, "student-1", 95)
    _add_grade(db, "student-1", 92)
    _add_grade(db, "student-1", 90)
    service = DiagnosticService(db, llm=None)
    report = service.generate_and_save(COURSE, "student-1", use_llm=False)
    assert report["method"] == "rules_only"
    stored = list_reports(db, COURSE, "student-1")
    assert stored[0]["report"]["concepts"][0]["status"] == "mastered"
    assert stored[0]["teacher_review_status"] is None  # not yet reviewed
    set_teacher_review(db, report["report_id"], status="accepted",
                       reviewed_by=TEACHER)
    stored = list_reports(db, COURSE, "student-1")
    assert stored[0]["teacher_review_status"] == "accepted"
    assert stored[0]["reviewed_by"] == TEACHER
    set_teacher_review(db, report["report_id"], status="needs_revision",
                       notes="Add an explanation.", reviewed_by=TEACHER)
    history = list_teacher_review_history(db, report["report_id"])
    assert [entry["status"] for entry in history] == ["accepted", "needs_revision"]


def test_one_high_official_grade_is_not_mastery(db):
    _add_grade(db, "student-1", 95)
    report = DiagnosticService(db, llm=None).generate_report(
        COURSE, "student-1", use_llm=False,
    )
    concept = report["concepts"][0]
    assert concept["status"] == "insufficient_evidence"
    assert concept["evidence_sufficiency"] == "Limited (1 scored item)"
    assert "at least 3 consistent scored items" in concept["evidence_explanation"]
