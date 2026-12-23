"""Student-evaluation test: uploads + approximate grades vs. no evidence.

Two courses, one student, one teacher:

* Business course  - the student uploads three files and the teacher gives
  approximate grades (all >= the 80 mastery band). The diagnostic report must
  conclude ``mastered``.
* Another course   - a concept exists but the student has uploaded nothing
  graded. The report must honestly say ``insufficient_evidence``.

The real ``AssignmentService`` (file upload + grading) and the real
``DiagnosticService`` rule baseline are exercised end to end.
"""

import sqlite3

from src.assignments.assignment_service import AssignmentService
from src.assessment.concept_map_service import set_concept
from src.assessment.diagnostic_service import DiagnosticService

BUSINESS_COURSE = "course-business-tools"
OTHER_COURSE = "course-cours1"
TEACHER = "teacher-eval"
STUDENT = "student-eval"


def _database(path):
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE users (
                id TEXT PRIMARY KEY, username TEXT, display_name TEXT, role TEXT
            );
            CREATE TABLE courses (
                course_id TEXT PRIMARY KEY, title TEXT, owner_user_id TEXT
            );
            CREATE TABLE course_enrollments (
                id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT,
                course_id TEXT, enrolled_at TEXT
            );
            CREATE TABLE assignments (
                assignment_id TEXT PRIMARY KEY, course_id TEXT, title TEXT,
                description TEXT, requirements TEXT, deadline TEXT, status TEXT,
                created_at TEXT
            );
            CREATE TABLE student_submissions (
                submission_id TEXT PRIMARY KEY, assignment_id TEXT,
                student_id TEXT, filename TEXT, file_hash TEXT, file_size INTEGER,
                submitted_at TEXT, status TEXT, metadata TEXT
            );
            CREATE TABLE submission_files (
                file_id TEXT PRIMARY KEY, submission_id TEXT, filename TEXT,
                stored_path TEXT, uploaded_at TEXT
            );
            CREATE TABLE instructor_final_grades (
                grade_id TEXT PRIMARY KEY, submission_id TEXT,
                instructor_id TEXT, final_score INTEGER,
                final_letter_grade TEXT, written_feedback TEXT, status TEXT,
                reviewed_at TEXT
            );
            INSERT INTO users VALUES
                ('teacher-eval', 'eval_teacher', 'Eval Teacher', 'teacher');
            INSERT INTO users VALUES
                ('student-eval', 'eval_student', 'Eval Student', 'student');
            INSERT INTO courses VALUES
                ('course-business-tools', 'Business Analysis Tools',
                 'teacher-eval');
            INSERT INTO courses VALUES
                ('course-cours1', 'cours1', 'teacher-eval');
            INSERT INTO course_enrollments (user_id, course_id, enrolled_at)
                VALUES ('student-eval', 'course-business-tools',
                        '2026-11-01T00:00:00');
            INSERT INTO course_enrollments (user_id, course_id, enrolled_at)
                VALUES ('student-eval', 'course-cours1',
                        '2026-11-01T00:00:00');
            """
        )


def _status(report, concept_name):
    for row in report["concepts"]:
        if row["concept"] == concept_name:
            return row["status"]
    raise AssertionError(f"concept {concept_name!r} missing from report")


def test_uploads_and_approximate_grades_produce_mastered(tmp_path):
    """3 uploaded+graded files (>= 80) in the business course -> mastered."""
    db_path = str(tmp_path / "evaluation.db")
    _database(db_path)
    concept_id = set_concept(
        db_path,
        BUSINESS_COURSE,
        lecture_label="Data Track",
        concept_name="Data analysis",
        keywords=["data analysis", "spreadsheet", "pivot table"],
    )

    service = AssignmentService(db_path, str(tmp_path / "files"))
    grades = [85, 90, 95]  # approximate teacher grades, mastery band
    for index, score in enumerate(grades, start=1):
        assignment_id = service.create_assignment(
            BUSINESS_COURSE,
            f"Data Analysis Task {index}",
            "Analyse the sample dataset and summarise findings.",
            "Submit your spreadsheet and a short write-up.",
            status="published",
        )
        service.set_assignment_concept(assignment_id, concept_id)
        # The student uploads a file.
        submission_id = service.submit_assignment(
            assignment_id,
            STUDENT,
            f"task_{index}_submission.txt",
            (
                f"Task {index}: I used a pivot table to summarise the data "
                "and calculated the average revenue per region."
            ).encode("utf-8"),
        )
        # The teacher records an approximate grade.
        service.create_or_update_final_grade(
            submission_id,
            TEACHER,
            score,
            "A" if score >= 90 else "B",
            f"Approximate grade {score}. Clear analysis.",
            status="approved",
        )

    # Before any grading the uploads alone must not imply mastery.
    report = DiagnosticService(db_path).generate_report(
        BUSINESS_COURSE, STUDENT, use_llm=False
    )
    assert _status(report, "Data analysis") == "mastered"

    # The uploaded files really were stored on disk.
    stored = list((tmp_path / "files" / "submissions").rglob("*.txt"))
    assert len(stored) == 3


def test_course_without_graded_evidence_is_insufficient(tmp_path):
    """A concept with no uploaded/graded work -> insufficient_evidence."""
    db_path = str(tmp_path / "evaluation.db")
    _database(db_path)
    set_concept(
        db_path,
        OTHER_COURSE,
        lecture_label="Lecture 1",
        concept_name="Market Research",
        keywords=["market research", "survey"],
    )

    report = DiagnosticService(db_path).generate_report(
        OTHER_COURSE, STUDENT, use_llm=False
    )
    assert _status(report, "Market Research") == "insufficient_evidence"
    assert report["strengths"] == []


def test_business_mastered_while_other_course_stays_insufficient(tmp_path):
    """Same student: mastered in the business course, no evidence elsewhere."""
    db_path = str(tmp_path / "evaluation.db")
    _database(db_path)
    business_concept = set_concept(
        db_path,
        BUSINESS_COURSE,
        lecture_label="Data Track",
        concept_name="Data analysis",
        keywords=["data analysis", "spreadsheet", "pivot table"],
    )
    set_concept(
        db_path,
        OTHER_COURSE,
        lecture_label="Lecture 1",
        concept_name="Market Research",
        keywords=["market research", "survey"],
    )

    service = AssignmentService(db_path, str(tmp_path / "files"))
    for index, score in enumerate((85, 90, 95), start=1):
        assignment_id = service.create_assignment(
            BUSINESS_COURSE,
            f"Data Analysis Task {index}",
            "Analyse the sample dataset.",
            "Submit your spreadsheet.",
            status="published",
        )
        service.set_assignment_concept(assignment_id, business_concept)
        submission_id = service.submit_assignment(
            assignment_id,
            STUDENT,
            f"task_{index}.txt",
            f"Task {index} write-up with pivot table findings.".encode("utf-8"),
        )
        service.create_or_update_final_grade(
            submission_id, TEACHER, score,
            "A" if score >= 90 else "B",
            f"Approximate grade {score}.",
            status="approved",
        )

    diagnostic = DiagnosticService(db_path)
    business_report = diagnostic.generate_report(
        BUSINESS_COURSE, STUDENT, use_llm=False
    )
    other_report = diagnostic.generate_report(
        OTHER_COURSE, STUDENT, use_llm=False
    )

    assert _status(business_report, "Data analysis") == "mastered"
    assert _status(other_report, "Market Research") == "insufficient_evidence"
    # Mastery must be backed by the three real graded submissions.
    mastery_row = next(
        row for row in business_report["concepts"]
        if row["concept"] == "Data analysis"
    )
    graded = [
        item for item in business_report["evidence"]
        if item["id"] in mastery_row["evidence_ids"]
        and item["type"] == "submission_grade"
    ]
    assert len(graded) == 3
    assert [item["score"] for item in graded] == [85.0, 90.0, 95.0]
