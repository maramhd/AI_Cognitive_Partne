"""Practice quiz attempts and responses (student learning evidence).

The practice quiz is a *learning activity*, not an official grade. Answers
are stored so the diagnostic system can use them as correctness-bearing
evidence that is clearly distinguished from instructor grading
(``evidence type = quiz_response``).

Tables (CREATE IF NOT EXISTS only - never alters existing data):

- ``student_quiz_attempts``   - one row per completed quiz run
- ``student_quiz_responses``  - one row per answered question
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MAX_STORED_ANSWER_CHARS = 1000


def ensure_quiz_tables(db_path: str) -> None:
    """Create the quiz tables if missing. Idempotent, additive only."""
    if not db_path:
        return
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS student_quiz_attempts (
                attempt_id   TEXT PRIMARY KEY,
                student_id   TEXT NOT NULL,
                course_id    TEXT NOT NULL,
                quiz_title   TEXT NOT NULL,
                question_count INTEGER NOT NULL DEFAULT 0,
                correct_count  INTEGER NOT NULL DEFAULT 0,
                graded_count   INTEGER NOT NULL DEFAULT 0,
                source_files TEXT,
                created_at   TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS student_quiz_responses (
                response_id  TEXT PRIMARY KEY,
                attempt_id   TEXT NOT NULL,
                student_id   TEXT NOT NULL,
                course_id    TEXT NOT NULL,
                question     TEXT NOT NULL,
                concept      TEXT,
                student_answer TEXT,
                is_correct   INTEGER,
                attempt_number INTEGER NOT NULL DEFAULT 1,
                feedback     TEXT,
                source_refs  TEXT,
                created_at   TEXT NOT NULL,
                FOREIGN KEY (attempt_id) REFERENCES student_quiz_attempts(attempt_id)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_quiz_responses_student "
            "ON student_quiz_responses(student_id, course_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_quiz_attempts_student "
            "ON student_quiz_attempts(student_id, course_id)"
        )
        conn.commit()


def record_quiz_attempt(
    db_path: str,
    student_id: str,
    course_id: str,
    quiz_title: str,
    responses: List[Dict[str, Any]],
    source_files: Optional[List[str]] = None,
) -> str:
    """Persist one completed practice-quiz run and return the attempt id.

    Each item of ``responses``::

        {"question", "concept", "student_answer", "is_correct" (True/False/
         None), "feedback", "source_refs" (list[str])}

    ``is_correct=None`` means the response was submitted but not gradeable
    (e.g. short answer with no key); it is stored as NULL, never guessed.
    """
    ensure_quiz_tables(db_path)
    attempt_id = f"qa_{uuid.uuid4().hex[:12]}"
    now = datetime.now().isoformat(timespec="seconds")

    correct = sum(1 for r in responses if r.get("is_correct") is True)
    graded = sum(1 for r in responses if r.get("is_correct") is not None)

    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.execute(
            """INSERT INTO student_quiz_attempts
               (attempt_id, student_id, course_id, quiz_title,
                question_count, correct_count, graded_count,
                source_files, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                attempt_id,
                student_id,
                course_id,
                (quiz_title or "Practice Quiz")[:200],
                len(responses),
                correct,
                graded,
                json.dumps(list(source_files or []), ensure_ascii=False),
                now,
            ),
        )
        for index, item in enumerate(responses, start=1):
            answer = str(item.get("student_answer") or "")
            if len(answer) > MAX_STORED_ANSWER_CHARS:
                answer = answer[:MAX_STORED_ANSWER_CHARS]
            is_correct = item.get("is_correct")
            conn.execute(
                """INSERT INTO student_quiz_responses
                   (response_id, attempt_id, student_id, course_id,
                    question, concept, student_answer, is_correct,
                    attempt_number, feedback, source_refs, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"qr_{uuid.uuid4().hex[:12]}",
                    attempt_id,
                    student_id,
                    course_id,
                    str(item.get("question") or "")[:2000],
                    str(item.get("concept") or "")[:200] or None,
                    answer,
                    None if is_correct is None else (1 if is_correct else 0),
                    int(item.get("attempt_number") or 1),
                    str(item.get("feedback") or "")[:2000] or None,
                    json.dumps(
                        list(item.get("source_refs") or []), ensure_ascii=False
                    ),
                    now,
                ),
            )
        conn.commit()
    logger.info(
        "Quiz attempt stored: %s student=%s course=%s questions=%s correct=%s",
        attempt_id, student_id, course_id, len(responses), correct,
    )
    return attempt_id


def list_quiz_attempts(
    db_path: str, student_id: str, course_id: str, limit: int = 20
) -> List[Dict[str, Any]]:
    """Completed quiz attempts for one student in one course (newest first)."""
    ensure_quiz_tables(db_path)
    try:
        with sqlite3.connect(db_path, timeout=30) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """SELECT * FROM student_quiz_attempts
                   WHERE student_id = ? AND course_id = ?
                   ORDER BY created_at DESC LIMIT ?""",
                (student_id, course_id, int(limit)),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            try:
                item["source_files"] = json.loads(item.get("source_files") or "[]")
            except Exception:
                item["source_files"] = []
            result.append(item)
        return result
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Quiz attempt listing skipped: %s", exc)
        return []


def get_attempt_responses(db_path: str, attempt_id: str) -> List[Dict[str, Any]]:
    """All stored responses for one attempt (ownership checked by caller)."""
    ensure_quiz_tables(db_path)
    try:
        with sqlite3.connect(db_path, timeout=30) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """SELECT * FROM student_quiz_responses
                   WHERE attempt_id = ? ORDER BY rowid ASC""",
                (attempt_id,),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            try:
                item["source_refs"] = json.loads(item.get("source_refs") or "[]")
            except Exception:
                item["source_refs"] = []
            item["is_correct"] = (
                None if item.get("is_correct") is None
                else bool(item["is_correct"])
            )
            result.append(item)
        return result
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Quiz response listing skipped: %s", exc)
        return []
