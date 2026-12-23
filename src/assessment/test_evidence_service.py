"""Demo-only helpers for entering traceable student evidence.

The UI gates this module to Demo mode. Every function inserts real rows into
the normal evidence tables; reports collect those rows and never synthesize
student data inside the report engine.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime
from typing import Optional

from src.analytics.assessment_service import record_score
from src.security.user_manager import create_user, enroll_student


def _conn(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def create_demo_student(
    db_path: str,
    course_id: str,
    display_name: str,
) -> dict:
    """Create and enroll one clearly named demo student."""
    name = str(display_name or "").strip()
    if not name:
        raise ValueError("Demo student name is required.")
    suffix = uuid.uuid4().hex[:8]
    username = f"test_{suffix}"
    student_id = create_user(
        db_path,
        username,
        "TestStudent2026!",
        "student",
        f"[TEST] {name}",
    )
    conn = _conn(db_path)
    try:
        course = conn.execute(
            "SELECT course_id FROM courses WHERE course_id = ?",
            (course_id,),
        ).fetchone()
        if not course:
            raise ValueError("Unknown course.")
    finally:
        conn.close()
    enroll_student(db_path, student_id, course_id)
    return {
        "id": student_id,
        "username": username,
        "display_name": f"[TEST] {name}",
    }


def _timestamp(recorded_at: Optional[str]) -> str:
    if recorded_at:
        return str(recorded_at).strip()
    return datetime.now().isoformat(timespec="seconds")


def add_submission_grade(
    db_path: str,
    course_id: str,
    student_id: str,
    instructor_id: str,
    concept_name: str,
    score: float,
    evidence_text: str,
    source: str,
    recorded_at: Optional[str] = None,
    concept_id: Optional[str] = None,
    learning_criterion: Optional[str] = None,
) -> str:
    """Insert a real submission plus final instructor grade."""
    name = str(concept_name or "").strip()
    if not name:
        raise ValueError("Concept is required.")
    if not 0 <= float(score) <= 100:
        raise ValueError("Score must be from 0 to 100.")
    now = _timestamp(recorded_at)
    conn = _conn(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS assignments (
                assignment_id TEXT PRIMARY KEY,
                course_id TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT,
                requirements TEXT,
                deadline TEXT,
                status TEXT NOT NULL DEFAULT 'draft',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS student_submissions (
                submission_id TEXT PRIMARY KEY,
                assignment_id TEXT NOT NULL,
                student_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                file_size INTEGER,
                submitted_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'submitted',
                metadata TEXT
            );
            CREATE TABLE IF NOT EXISTS instructor_final_grades (
                grade_id TEXT PRIMARY KEY,
                submission_id TEXT NOT NULL,
                instructor_id TEXT NOT NULL,
                final_score REAL,
                final_letter_grade TEXT,
                written_feedback TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                reviewed_at TEXT
            );
            """
        )
        instructor = conn.execute(
            "SELECT id, role FROM users WHERE id = ?",
            (instructor_id,),
        ).fetchone()
        if not instructor or instructor["role"] != "teacher":
            raise ValueError("A teacher account is required.")
        course = conn.execute(
            "SELECT course_id, owner_user_id FROM courses WHERE course_id = ?",
            (course_id,),
        ).fetchone()
        if not course:
            raise ValueError("Unknown course.")
        if course["owner_user_id"] != instructor_id:
            raise ValueError("The teacher does not own this course.")
        suffix = uuid.uuid4().hex[:8]
        assignment_id = f"test-assignment-{suffix}"
        import json

        conn.execute(
            """INSERT INTO assignments
               (assignment_id, course_id, title, description, requirements,
                deadline, status, created_at)
               VALUES (?, ?, ?, ?, ?, NULL, 'published', ?)""",
            (
                assignment_id,
                course_id,
                f"[TEST] {name}",
                str(evidence_text or "").strip(),
                f"Support the concept '{name}'. Source: {source or 'test entry'}",
                now,
            ),
        )
        submission_id = f"test-submission-{suffix}"
        submission_metadata = json.dumps(
            {
                "test_only": True,
                "concept_id": concept_id,
                "concept_name": name,
                "learning_criterion": learning_criterion,
                "source": source,
                "source_type": "submission_grade",
            },
            ensure_ascii=False,
        )
        conn.execute(
            """INSERT INTO student_submissions
               (submission_id, assignment_id, student_id, filename, file_hash,
                file_size, submitted_at, status, metadata)
               VALUES (?, ?, ?, ?, ?, 0, ?, 'submitted', ?)""",
            (
                submission_id,
                assignment_id,
                student_id,
                str(source or f"{name}-test.txt").strip(),
                f"test-{suffix}",
                now,
                submission_metadata,
            ),
        )
        grade_id = f"test-grade-{suffix}"
        conn.execute(
            """INSERT INTO instructor_final_grades
               (grade_id, submission_id, instructor_id, final_score,
                final_letter_grade, written_feedback, status, reviewed_at)
               VALUES (?, ?, ?, ?, ?, ?, 'approved', ?)""",
            (
                grade_id,
                submission_id,
                instructor_id,
                float(score),
                "A" if float(score) >= 80 else "B",
                f"{evidence_text or ''} Source: {source or 'test entry'}",
                now,
            ),
        )
        conn.execute(
            "UPDATE student_submissions SET status = 'graded' WHERE submission_id = ?",
            (submission_id,),
        )
        conn.commit()
        return submission_id
    finally:
        conn.close()


def add_test_score(
    db_path: str,
    student_id: str,
    course_id: str,
    assessment_type: str,
    score: float,
    concept_name: str,
    source: str,
    recorded_at: Optional[str] = None,
) -> str:
    return record_score(
        db_path,
        student_id,
        course_id,
        assessment_type,
        float(score),
        notes=f"{concept_name}: {source}",
        max_score=100,
    )


def add_chat_evidence(
    db_path: str,
    course_id: str,
    student_id: str,
    concept_name: str,
    evidence_text: str,
    source: str,
    recorded_at: Optional[str] = None,
) -> str:
    now = _timestamp(recorded_at)
    suffix = uuid.uuid4().hex[:8]
    conn = _conn(db_path)
    try:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS conversations (
               conversation_id TEXT PRIMARY KEY,
               student_id TEXT,
               course_id TEXT,
               title TEXT,
               created_at TEXT,
               updated_at TEXT,
               selected_source_ids TEXT
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS conversation_messages (
               message_id TEXT PRIMARY KEY,
               conversation_id TEXT,
               role TEXT,
               content TEXT,
               timestamp TEXT,
               sources_used TEXT,
               metadata TEXT
            )"""
        )
        conversation_id = f"test-conversation-{suffix}"
        conn.execute(
            """INSERT INTO conversations
               (conversation_id, student_id, course_id, title, created_at,
                updated_at, selected_source_ids)
               VALUES (?, ?, ?, '[TEST] Evidence entry', ?, ?, '[]')""",
            (conversation_id, student_id, course_id, now, now),
        )
        message_id = f"test-message-{suffix}"
        conn.execute(
            """INSERT INTO conversation_messages
               (message_id, conversation_id, role, content, timestamp,
                sources_used, metadata)
               VALUES (?, ?, 'user', ?, ?, ?, ?)""",
            (
                message_id,
                conversation_id,
                f"{concept_name}: {evidence_text}. Source: {source}",
                now,
                "[]",
                '{"concept_name":"' + str(concept_name).replace('"', '\\"') + '"}',
            ),
        )
        conn.commit()
        return message_id
    finally:
        conn.close()


def add_activity_evidence(
    db_path: str,
    course_id: str,
    student_id: str,
    concept_name: str,
    activity_type: str,
    source: str,
    recorded_at: Optional[str] = None,
) -> str:
    """Insert a participation-only test activity; it never proves mastery."""
    allowed = {"material_open", "video_watch_seconds", "chat_query", "source_selected"}
    if activity_type not in allowed:
        raise ValueError("Unsupported test activity type.")
    now = _timestamp(recorded_at)
    suffix = uuid.uuid4().hex[:8]
    conn = _conn(db_path)
    try:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS student_learning_activity (
               activity_id TEXT PRIMARY KEY,
               student_id TEXT NOT NULL,
               course_id TEXT NOT NULL,
               activity_type TEXT NOT NULL,
               activity_data TEXT,
               recorded_at TEXT NOT NULL
            )"""
        )
        activity_id = f"test-activity-{suffix}"
        import json

        data = json.dumps(
            {
                "concept_name": concept_name,
                "source": source,
                "test_only": True,
            },
            ensure_ascii=False,
        )
        conn.execute(
            """INSERT INTO student_learning_activity
               (activity_id, student_id, course_id, activity_type,
                activity_data, recorded_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (activity_id, student_id, course_id, activity_type, data, now),
        )
        conn.commit()
        return activity_id
    finally:
        conn.close()
