"""Prototype tests: concept map, evidence collection, diagnostic reports.

Simulated profiles (all synthetic - no real student data):

- Student A: strong, independent -> mastered on graded concepts
- Student B: definitions known, application weak -> no mastery from chat alone
- Student C: frequent errors + many questions -> needs support
- Student D: almost no activity -> insufficient evidence everywhere

The LLM is replaced by a fake so tests are deterministic and offline.
"""

from __future__ import annotations

import sqlite3

import pytest

from src.assessment.concept_map_service import (
    delete_concept,
    ensure_concept_map_tables,
    list_concepts,
    set_concept,
)
from src.assessment.evidence_collector import collect_student_evidence
from src.assignments.assignment_service import ensure_assignment_concept_tables
from src.assessment.diagnostic_service import (
    DiagnosticService,
    STATUSES,
    ensure_diagnostic_tables,
    get_report,
    list_reports,
    save_report,
    set_teacher_review,
)

COURSE = "course-entrepreneurship"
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

STUDENTS = {
    "student-a": "Anna Strong",
    "student-b": "Boris Definitions",
    "student-c": "Clara Confused",
    "student-d": "Dana Silent",
}


class FakeLLM:
    """Duck-typed LocalLLM replacement returning a canned response."""

    def __init__(self, content: str):
        self.content = content
        self.calls: list = []

    def generate_with_system(self, system_prompt, user_prompt,
                             max_tokens=None, temperature=None, **kwargs):
        self.calls.append({
            "system": system_prompt,
            "user": user_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        })

        class _Resp:
            pass

        resp = _Resp()
        resp.content = self.content
        resp.error = None
        resp.success = True
        resp.model = "fake-llm"
        return resp


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture()
def db(tmp_path):
    path = str(tmp_path / "diagnostic_test.db")
    conn = sqlite3.connect(path)
    conn.executescript(DDL)
    conn.commit()
    conn.close()
    ensure_diagnostic_tables(path)
    _seed(path)
    return path


def _seed(db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO users (id, username, display_name, role) VALUES (?, ?, ?, ?)",
        (TEACHER, "teacher", "Tina Teacher", "teacher"),
    )
    for sid, name in STUDENTS.items():
        conn.execute(
            "INSERT INTO users (id, username, display_name, role) VALUES (?, ?, ?, 'student')",
            (sid, sid, name),
        )
        conn.execute(
            "INSERT INTO course_enrollments (user_id, course_id, enrolled_at) "
            "VALUES (?, ?, '2026-09-01')",
            (sid, COURSE),
        )
    conn.commit()
    conn.close()

    set_concept(db_path, COURSE, "Lecture 1", "Business Model",
                ["business model", "value proposition"])
    set_concept(db_path, COURSE, "Lecture 2", "Customer Segmentation",
                ["customer segmentation", "market validation"])
    set_concept(db_path, COURSE, "Lecture 3", "Financial Planning",
                ["financial planning", "budget", "cash flow"])


def _add_question(db_path, student_id, text, ts, message_id=None):
    conn = sqlite3.connect(db_path)
    conv = f"conv_{student_id}"
    conn.execute(
        "INSERT OR IGNORE INTO conversations "
        "(conversation_id, student_id, course_id, title, created_at, updated_at) "
        "VALUES (?, ?, ?, 'diag', ?, ?)",
        (conv, student_id, COURSE, ts, ts),
    )
    conn.execute(
        "INSERT INTO conversation_messages "
        "(message_id, conversation_id, role, content, timestamp, sources_used, metadata) "
        "VALUES (?, ?, 'user', ?, ?, '[]', '{}')",
        (message_id or f"msg_{student_id}_{conn.execute('SELECT COUNT(*) FROM conversation_messages').fetchone()[0] + 1}",
         conv, text, ts),
    )
    conn.commit()
    conn.close()


def _add_graded(db_path, student_id, assignment_id, title, score, feedback, ts):
    conn = sqlite3.connect(db_path)
    submission_id = f"sub_{assignment_id}_{student_id}"
    conn.execute(
        "INSERT INTO assignments (assignment_id, course_id, title, status, created_at) "
        "VALUES (?, ?, ?, 'published', ?)",
        (assignment_id, COURSE, title, ts),
    )
    conn.execute(
        "INSERT INTO student_submissions "
        "(submission_id, assignment_id, student_id, filename, file_hash, file_size, "
        "submitted_at, status, metadata) VALUES (?, ?, ?, ?, 'h', 1, ?, 'graded', '{}')",
        (submission_id, assignment_id, student_id, f"{title}.pdf", ts),
    )
    conn.execute(
        "INSERT INTO instructor_final_grades "
        "(grade_id, submission_id, instructor_id, final_score, final_letter_grade, "
        "written_feedback, status, reviewed_at) VALUES (?, ?, ?, ?, 'F', ?, 'approved', ?)",
        (f"grade_{assignment_id}", submission_id, TEACHER, score, feedback, ts),
    )
    conn.commit()
    conn.close()
    # Test assignments must state the intended concept explicitly, just as the
    # teacher UI does; title keyword overlap is not an evidence link.
    title_to_concept = {
        "Business Model Canvas Assignment": "Business Model",
        "Customer Segmentation Analysis": "Customer Segmentation",
        "Financial Planning Practical Task": "Financial Planning",
        "Business Model Draft": "Business Model",
        "Market Validation Report": "Customer Segmentation",
        "Business Model Repeated Errors": "Business Model",
        "Customer Segmentation Task": "Customer Segmentation",
    }
    concept_name = title_to_concept.get(title)
    if concept_name:
        concept_id = next(
            concept["concept_id"] for concept in list_concepts(db_path, COURSE)
            if concept["concept_name"] == concept_name
        )
        ensure_assignment_concept_tables(db_path)
        with sqlite3.connect(db_path) as link_conn:
            link_conn.execute(
                "INSERT OR REPLACE INTO assignment_concept_links VALUES (?, ?)",
                (assignment_id, concept_id),
            )


def _add_activity(db_path, student_id, kind, payload, ts):
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO student_learning_activity "
        "(activity_id, student_id, course_id, activity_type, activity_data, recorded_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (f"act_{student_id}_{ts}_{kind}", student_id, COURSE, kind, payload, ts),
    )
    conn.commit()
    conn.close()


def _add_test_score(db_path, student_id, kind, score, ts):
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO student_assessment_scores "
        "(score_id, student_id, course_id, assessment_type, score, max_score, "
        "recorded_at, notes) VALUES (?, ?, ?, ?, ?, 100, ?, '')",
        (f"score_{student_id}_{kind}", student_id, COURSE, kind, score, ts),
    )
    conn.commit()
    conn.close()


def _concept_ids(db_path):
    return {c["concept_name"]: c["concept_id"] for c in list_concepts(db_path, COURSE)}


def _status_by_name(report, name):
    for row in report["concepts"]:
        if row["concept"] == name:
            return row["status"]
    raise AssertionError(f"concept {name} missing from report")


def _seed_profiles(db_path):
    # Student A: two strong graded submissions + ordinary questions.
    _add_graded(db_path, "student-a", "asg-a1",
                "Business Model Canvas Assignment", 95,
                "Excellent structure and reasoning.", "2026-10-05T10:00:00")
    _add_graded(db_path, "student-a", "asg-a2",
                "Customer Segmentation Analysis", 92,
                "Clear segmentation logic.", "2026-10-12T10:00:00")
    for index, score in enumerate((94, 91), start=3):
        _add_graded(db_path, "student-a", f"asg-a{index}",
                    "Business Model Repeated Errors", score,
                    "Consistent business model reasoning.",
                    f"2026-10-{10 + index:02d}T10:00:00")
    for index, score in enumerate((90, 93), start=1):
        _add_graded(db_path, "student-a", f"asg-a-seg-{index}",
                    "Customer Segmentation Task", score,
                    "Consistent segmentation reasoning.",
                    f"2026-10-{20 + index:02d}T10:00:00")
    _add_question(db_path, "student-a",
                  "How do I connect the value proposition to revenue streams?",
                  "2026-10-01T09:00:00")
    _add_question(db_path, "student-a",
                  "Can you check my reasoning about the customer segments?",
                  "2026-10-02T09:00:00")
    _add_activity(db_path, "student-a", "material_open",
                  '{"doc_id": "d1", "filename": "Lecture 1.pdf"}',
                  "2026-09-28T08:00:00")

    # Student B: definitions in chat, weak practical application in grades.
    _add_question(db_path, "student-b",
                  "What is a business model and what is a value proposition?",
                  "2026-10-01T11:00:00")
    _add_question(db_path, "student-b",
                  "Please define customer segmentation for my notes.",
                  "2026-10-03T11:00:00")
    _add_graded(db_path, "student-b", "asg-b1",
                "Financial Planning Practical Task", 55,
                "Weak assumptions, missing cash-flow reasoning.", "2026-10-14T12:00:00")
    for index, score in enumerate((52, 48), start=2):
        _add_graded(db_path, "student-b", f"asg-b{index}",
                    "Financial Planning Practical Task", score,
                    "Repeated cash-flow reasoning issues.",
                    f"2026-10-{14 + index:02d}T12:00:00")

    # Student C: repeated errors, many questions, pre/post scores.
    for i in range(8):
        _add_question(db_path, "student-c",
                      f"I keep getting this wrong, please give me the answer "
                      f"for budget question {i + 1}",
                      f"2026-10-{10 + i:02d}T10:00:00")
    _add_graded(db_path, "student-c", "asg-c1",
                "Business Model Draft", 40, "Major gaps.", "2026-10-15T10:00:00")
    _add_graded(db_path, "student-c", "asg-c1-repeat-a",
                "Business Model Repeated Errors", 45,
                "Repeated major gaps.", "2026-10-17T10:00:00")
    _add_graded(db_path, "student-c", "asg-c1-repeat-b",
                "Business Model Repeated Errors", 50,
                "Repeated major gaps.", "2026-10-18T10:00:00")
    _add_graded(db_path, "student-c", "asg-c2",
                "Market Validation Report", 45, "Validation logic incorrect.",
                "2026-10-16T10:00:00")
    _add_test_score(db_path, "student-c", "pre", 40, "2026-09-20T10:00:00")
    _add_test_score(db_path, "student-c", "post", 55, "2026-11-01T10:00:00")

    # Student D: a single question, nothing else.
    _add_question(db_path, "student-d", "Hello?", "2026-10-20T10:00:00")


# ---------------------------------------------------------------------------
# Concept map
# ---------------------------------------------------------------------------
def test_concept_map_crud(db):
    concepts = list_concepts(db, COURSE)
    assert len(concepts) == 3
    assert concepts[0]["lecture_label"] == "Lecture 1"
    assert "business model" in concepts[0]["keywords"]

    cid = set_concept(db, COURSE, "Lecture 4", "Scaling", ["scale", "growth"])
    assert len(list_concepts(db, COURSE)) == 4
    assert delete_concept(db, COURSE, cid) is True
    assert len(list_concepts(db, COURSE)) == 3
    assert delete_concept(db, COURSE, "missing") is False

    with pytest.raises(ValueError):
        set_concept(db, COURSE, "  ", "No lecture")


def test_learning_criterion_is_persisted_and_returned(db):
    concept_id = set_concept(
        db, COURSE, "Lecture 4", "Market Validation",
        ["validation"], learning_criterion="Validate assumptions with evidence.",
    )
    saved = next(c for c in list_concepts(db, COURSE) if c["concept_id"] == concept_id)
    assert saved["learning_criterion"] == "Validate assumptions with evidence."


# ---------------------------------------------------------------------------
# Evidence collection
# ---------------------------------------------------------------------------
def test_evidence_collection_ids_and_counts(db):
    _seed_profiles(db)
    bundle = collect_student_evidence(db, "student-a", COURSE)
    ids = [e["id"] for e in bundle["evidence"]]
    assert ids == [f"EV-{i}" for i in range(1, len(ids) + 1)]
    assert bundle["counts"]["submission_grade"] == 6
    assert bundle["counts"]["chat_question"] == 2
    assert bundle["display_name"] == "Anna Strong"
    graded = [e for e in bundle["evidence"] if e["type"] == "submission_grade"]
    assert all(e["correctness"] for e in graded)
    assert graded[0]["score"] in (95.0, 92.0)


def test_missing_tables_are_tolerated(tmp_path):
    path = str(tmp_path / "bare.db")
    ensure_diagnostic_tables(path)
    report = DiagnosticService(path).generate_report(COURSE, "student-x")
    assert report["overview"]["no_evidence"] is True
    assert report["concepts"] == []
    assert report["overview"]["no_concepts"] is True


# ---------------------------------------------------------------------------
# The four simulated student profiles
# ---------------------------------------------------------------------------
def test_student_a_strong_independent(db):
    _seed_profiles(db)
    report = DiagnosticService(db).generate_report(COURSE, "student-a", use_llm=False)
    assert _status_by_name(report, "Business Model") == "mastered"
    assert _status_by_name(report, "Customer Segmentation") == "mastered"
    # No graded evidence for Lecture 3 -> must not be guessed.
    assert _status_by_name(report, "Financial Planning") == "insufficient_evidence"
    assert report["overview"]["status_counts"]["mastered"] == 2
    assert len(report["strengths"]) == 2
    assert report["method"] == "rules_only"
    assert report["overview"]["evidence_total"] == 9


def test_student_b_definitions_but_weak_application(db):
    _seed_profiles(db)
    report = DiagnosticService(db).generate_report(COURSE, "student-b", use_llm=False)
    # Chat questions about definitions must NOT produce mastery.
    assert _status_by_name(report, "Business Model") == "insufficient_evidence"
    assert _status_by_name(report, "Customer Segmentation") == "insufficient_evidence"
    # Three consistently low official grades support a learning-gap status.
    assert _status_by_name(report, "Financial Planning") == "needs_support"
    assert report["strengths"] == []
    assert any(g["concept"] == "Financial Planning" for g in report["gaps"])


def test_student_c_repeated_errors(db):
    _seed_profiles(db)
    report = DiagnosticService(db).generate_report(COURSE, "student-c", use_llm=False)
    assert _status_by_name(report, "Business Model") == "needs_support"
    assert _status_by_name(report, "Customer Segmentation") == "insufficient_evidence"
    assert report["behavior"]["chat_questions"] == 8
    assert report["overview"]["pre_score"] == 40
    assert report["overview"]["post_score"] == 55
    # Hint reliance cannot be judged - the app does not record hints.
    assert report["behavior"]["hint_requests"] is None
    assert "cannot be judged" in report["behavior"]["independence_text"]


def test_student_d_insufficient_evidence(db):
    _seed_profiles(db)
    report = DiagnosticService(db).generate_report(COURSE, "student-d", use_llm=False)
    assert report["overview"]["evidence_total"] == 1
    assert all(row["status"] == "insufficient_evidence" for row in report["concepts"])
    assert report["strengths"] == []
    assert report["gaps"] == []
    assert "graded_submissions" in report["overview"]["missing_sources"]
    # Recommendations still point the teacher at a concrete next step.
    assert any("Financial Planning" in r for r in report["recommendations"])


# ---------------------------------------------------------------------------
# Explainability / no invented evidence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("student", list(STUDENTS))
def test_every_conclusion_traces_to_real_evidence(db, student):
    _seed_profiles(db)
    report = DiagnosticService(db).generate_report(COURSE, student, use_llm=False)
    known = {e["id"] for e in report["evidence"]}
    assert known == {f"EV-{i}" for i in range(1, len(known) + 1)}
    for row in report["concepts"]:
        for eid in row["evidence_ids"]:
            assert eid in known, "report cited evidence that does not exist"
    # No concept may claim mastery without a correctness-bearing citation.
    for row in report["concepts"]:
        if row["status"] == "mastered":
            cited = [e for e in report["evidence"] if e["id"] in row["evidence_ids"]]
            assert any(e["type"] == "submission_grade" for e in cited)


def test_profiles_produce_different_reports(db):
    _seed_profiles(db)
    service = DiagnosticService(db)
    reports = {
        sid: service.generate_report(COURSE, sid, use_llm=False)
        for sid in STUDENTS
    }
    signature = {
        sid: tuple((row["concept"], row["status"]) for row in rep["concepts"])
        for sid, rep in reports.items()
    }
    # All four profiles must differ in their status pattern.
    assert len(set(signature.values())) == 4


# ---------------------------------------------------------------------------
# English / Russian support
# ---------------------------------------------------------------------------
def test_russian_report(db):
    _seed_profiles(db)
    report = DiagnosticService(db).generate_report(
        COURSE, "student-a", language="ru", use_llm=False,
    )
    assert report["language"] == "ru"
    labels = report["labels"]["status"]
    assert labels["mastered"] == "Освоено"
    assert labels["insufficient_evidence"] == "Недостаточно данных"
    assert any("ё" in ch or "а" in ch for ch in report["disclaimer"])  # Cyrillic
    assert any(rec and any("а" <= ch <= "я" for ch in rec)
               for rec in report["recommendations"])
    assert report["behavior"]["independence_text"].startswith("Запросы подсказок")


def test_english_report_labels(db):
    _seed_profiles(db)
    report = DiagnosticService(db).generate_report(
        COURSE, "student-a", language="en", use_llm=False,
    )
    assert report["labels"]["status"]["mastered"] == "Mastered"
    assert report["labels"]["status"]["needs_support"] == "Needs Support"
    assert "not recorded" in report["behavior"]["independence_text"]


# ---------------------------------------------------------------------------
# LLM narrative: guidance injection + guardrails
# ---------------------------------------------------------------------------
def _set_guidance(db_path, text):
    from src.courses.course_ai_prompt_service import (
        ensure_course_ai_prompt_tables,
        set_course_ai_prompt,
    )
    ensure_course_ai_prompt_tables(db_path)
    set_course_ai_prompt(
        db_path=db_path, course_id=COURSE, created_by=TEACHER,
        title="Teaching style", system_prompt=text, lesson_id=None,
    )


def test_llm_narrative_uses_teacher_guidance(db):
    _seed_profiles(db)
    guidance = "Ask guiding questions instead of giving final answers."
    _set_guidance(db, guidance)

    fake = FakeLLM(
        "SUMMARY: Anna shows solid understanding of two concepts.\n"
        "CONCEPT:\n"
        "BUSINESS_MODEL_LINE\n"
        "BEHAVIOR: She works independently with few questions.\n"
    )
    ids = {c["concept_name"]: c["concept_id"] for c in list_concepts(db, COURSE)}
    graded = [e for e in collect_student_evidence(db, "student-a", COURSE)["evidence"]
              if e["type"] == "submission_grade"]
    fake.content = fake.content.replace(
        "BUSINESS_MODEL_LINE",
        f"{ids['Business Model']} | mastered | evidence: {graded[0]['id']}, "
        f"{graded[1]['id']} | difficulty: none",
    )

    service = DiagnosticService(db, llm=fake)
    report = service.generate_report(COURSE, "student-a", use_llm=True)

    assert report["method"] == "rules_llm"
    assert report["teacher_guidance_used"] is True
    assert "solid understanding" in report["model_summary"]
    assert "guiding questions" in fake.calls[0]["user"]
    assert "TEACHER GUIDANCE" in fake.calls[0]["user"]
    assert "PRELIMINARY" in fake.calls[0]["system"]
    assert report["labels"]["status"]["mastered"] == "Mastered"
    assert report["teacher_guidance_prompt_id"]


def test_llm_guardrails_reject_invented_evidence(db):
    _seed_profiles(db)
    ids = {c["concept_name"]: c["concept_id"] for c in list_concepts(db, COURSE)}
    evidence = collect_student_evidence(db, "student-b", COURSE)["evidence"]
    chat_id = next(e["id"] for e in evidence if e["type"] == "chat_question")
    graded_id = next(e["id"] for e in evidence if e["type"] == "submission_grade")

    fake = FakeLLM(
        "SUMMARY: Boris is doing well overall.\n"
        "CONCEPT:\n"
        f"{ids['Business Model']} | mastered | evidence: EV-99, {chat_id} | "
        "difficulty: none\n"
        f"{ids['Financial Planning']} | mastered | evidence: {graded_id} | "
        "difficulty: none\n"
        f"{ids['Customer Segmentation']} | mastered | evidence: none | "
        "difficulty: none\n"
        "BEHAVIOR: Quiet but steady.\n"
    )
    report = DiagnosticService(db, llm=fake).generate_report(
        COURSE, "student-b", use_llm=True,
    )
    rows = {r["concept"]: r for r in report["concepts"]}

    # Invented evidence id is dropped; chat evidence cannot support mastery.
    assert "EV-99" not in rows["Business Model"]["evidence_ids"]
    assert rows["Business Model"]["status"] != "mastered"
    # No cited evidence -> deterministic baseline is kept.
    assert rows["Customer Segmentation"]["status"] == "insufficient_evidence"
    # LLM statuses are suggestions only; deterministic score bands decide.
    assert rows["Financial Planning"]["status"] == "needs_support"
    assert rows["Financial Planning"]["model_suggested_status"] == "mastered"
    assert graded_id in rows["Financial Planning"]["evidence_ids"]
    # Evidence that did not map to the concept is not attributed to it.
    assert graded_id not in rows["Business Model"]["evidence_ids"]


def test_conflicting_scores_are_explicit_and_lower_confidence(db):
    _add_graded(
        db, "student-a", "asg-seg-high", "Customer Segmentation Task",
        95, "Strong application.", "2026-10-25T10:00:00",
    )
    _add_graded(
        db, "student-a", "asg-seg-low", "Customer Segmentation Task",
        45, "Needs a clearer segmentation rationale.", "2026-10-26T10:00:00",
    )

    report = DiagnosticService(db).generate_report(
        COURSE, "student-a", use_llm=False,
    )
    segmentation = next(
        row for row in report["concepts"]
        if row["concept"] == "Customer Segmentation"
    )
    assert segmentation["status"] == "insufficient_evidence"
    assert segmentation["conflicting_evidence"] is True
    assert segmentation["confidence"] == "low"
    assert "Conflicting score bands" in segmentation["evidence_explanation"]


def test_llm_failure_falls_back_to_rules(db):
    _seed_profiles(db)

    class BrokenLLM:
        def generate_with_system(self, **kwargs):
            raise RuntimeError("model offline")

    report = DiagnosticService(db, llm=BrokenLLM()).generate_report(
        COURSE, "student-a", use_llm=True,
    )
    assert report["method"] == "rules_only"
    assert _status_by_name(report, "Business Model") == "mastered"


def test_russian_report_falls_back_when_llm_answers_in_english(db):
    """A 1.7B model may ignore the language instruction - guardrail applies."""
    _seed_profiles(db)
    fake = FakeLLM(
        "SUMMARY: The student did well overall in the course.\n"
        "CONCEPT:\n"
        "BEHAVIOR: Active participant.\n"
    )
    report = DiagnosticService(db, llm=fake).generate_report(
        COURSE, "student-a", language="ru", use_llm=True,
    )
    # English LLM summary must not leak into a Russian report.
    assert "did well overall" not in report["overview"]["summary"]
    assert any(ch and "а" <= ch <= "я" for ch in report["overview"]["summary"])
    assert report["behavior_note"] == ""


def test_russian_llm_prompt_requests_russian(db):
    _seed_profiles(db)
    fake = FakeLLM(
        "SUMMARY: Отличная работа.\n"
        "CONCEPT:\n"
        "BEHAVIOR: Мало вопросов.\n"
    )
    DiagnosticService(db, llm=fake).generate_report(
        COURSE, "student-a", language="ru", use_llm=True,
    )
    assert "Russian" in fake.calls[0]["system"]
    # Section labels stay English for parsing; body text is localized.
    assert "SUMMARY:" in fake.calls[0]["system"]


# ---------------------------------------------------------------------------
# Storage / teacher review
# ---------------------------------------------------------------------------
def test_report_persistence_and_teacher_review(db):
    _seed_profiles(db)
    service = DiagnosticService(db)
    report = service.generate_and_save(COURSE, "student-a", use_llm=False)
    report_id = report["report_id"]
    assert report_id

    stored = get_report(db, report_id)
    assert stored is not None
    assert stored["report"]["student_name"] == "Anna Strong"
    assert stored["teacher_review_status"] is None

    assert set_teacher_review(db, report_id, "accepted",
                              notes="Checked against gradebook",
                              reviewed_by=TEACHER) is True
    stored = get_report(db, report_id)
    assert stored["teacher_review_status"] == "accepted"
    assert stored["reviewed_by"] == TEACHER

    with pytest.raises(ValueError):
        set_teacher_review(db, report_id, "not-a-status")

    history = list_reports(db, COURSE, "student-a")
    assert len(history) == 1
    assert history[0]["report_id"] == report_id


def test_statuses_are_the_four_allowed_values(db):
    assert STATUSES == (
        "mastered", "developing", "needs_support", "insufficient_evidence",
    )
    _seed_profiles(db)
    report = DiagnosticService(db).generate_report(COURSE, "student-c", use_llm=False)
    for row in report["concepts"]:
        assert row["status"] in STATUSES
        assert row["confidence"] in ("high", "medium", "low", "none")
