"""Pre/post assessment score storage and learning-gain reporting.

Stores one score per (student, course, assessment_type) in
``student_assessment_scores``. Recording a score twice updates the existing
row; no records are ever deleted. Learning gains are computed as post minus
pre, both in raw points and as a percentage of the pre-test score.

``db_path`` may be a database path or an already-open ``sqlite3.Connection``.
Passing a connection is useful for in-memory databases and for callers that
want to share a transaction; the service will not close such a connection.
"""

import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

from src.core.database import connect

ALLOWED_ASSESSMENT_TYPES = frozenset({"pre", "post"})

_CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS student_assessment_scores (
        score_id TEXT PRIMARY KEY,
        student_id TEXT NOT NULL,
        course_id TEXT NOT NULL,
        assessment_type TEXT CHECK (assessment_type IN ('pre', 'post')),
        score REAL NOT NULL,
        max_score REAL NOT NULL DEFAULT 100,
        recorded_at TEXT,
        notes TEXT,
        UNIQUE (student_id, course_id, assessment_type)
    )
"""


def _open_connection(
    db_path: Union[str, sqlite3.Connection],
) -> Tuple[sqlite3.Connection, bool]:
    """Return (connection, owns_connection) for a path or an open connection."""
    if isinstance(db_path, sqlite3.Connection):
        return db_path, False
    return connect(db_path), True


def _close_connection(conn: sqlite3.Connection, owns_connection: bool) -> None:
    """Close a connection only when this module created it."""
    if owns_connection:
        conn.close()


def _compute_gain(
    pre_score: Optional[float], post_score: Optional[float]
) -> Tuple[Optional[float], Optional[float]]:
    """Compute raw and percent gain, or (None, None) if either score is absent."""
    if pre_score is None or post_score is None:
        return None, None
    gain = post_score - pre_score
    gain_percent = (gain / pre_score * 100) if pre_score else None
    return gain, gain_percent


def ensure_assessment_tables(db_path: Union[str, sqlite3.Connection]) -> None:
    """Create the assessment score table if it does not already exist.

    This is idempotent and never alters or drops an existing table.
    """
    conn, owns_connection = _open_connection(db_path)
    try:
        conn.execute(_CREATE_TABLE_SQL)
        conn.commit()
    finally:
        _close_connection(conn, owns_connection)


def record_score(
    db_path: Union[str, sqlite3.Connection],
    student_id: str,
    course_id: str,
    assessment_type: str,
    score: float,
    max_score: float = 100,
    notes: Optional[str] = None,
) -> str:
    """Insert or update one assessment score and return its ``score_id``.

    Raises:
        ValueError: If the assessment type is invalid or scores are not
            numeric / ``max_score`` is not positive.
    """
    if assessment_type not in ALLOWED_ASSESSMENT_TYPES:
        raise ValueError(f"Unsupported assessment type: {assessment_type}")
    try:
        score_value = float(score)
        max_score_value = float(max_score)
    except (TypeError, ValueError) as exc:
        raise ValueError("Score and max_score must be numeric.") from exc
    if max_score_value <= 0:
        raise ValueError("max_score must be greater than zero.")

    conn, owns_connection = _open_connection(db_path)
    try:
        conn.execute(_CREATE_TABLE_SQL)
        existing = conn.execute(
            """SELECT score_id FROM student_assessment_scores
               WHERE student_id = ? AND course_id = ? AND assessment_type = ?""",
            (student_id, course_id, assessment_type),
        ).fetchone()

        recorded_at = datetime.now().isoformat()
        if existing is not None:
            score_id = existing["score_id"]
            conn.execute(
                """UPDATE student_assessment_scores
                   SET score = ?, max_score = ?, recorded_at = ?, notes = ?
                   WHERE score_id = ?""",
                (score_value, max_score_value, recorded_at, notes, score_id),
            )
        else:
            score_id = str(uuid.uuid4())
            conn.execute(
                """INSERT INTO student_assessment_scores
                   (score_id, student_id, course_id, assessment_type, score,
                    max_score, recorded_at, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    score_id,
                    student_id,
                    course_id,
                    assessment_type,
                    score_value,
                    max_score_value,
                    recorded_at,
                    notes,
                ),
            )
        conn.commit()
        return score_id
    finally:
        _close_connection(conn, owns_connection)


def get_learning_gain(
    db_path: Union[str, sqlite3.Connection], student_id: str, course_id: str
) -> Dict[str, Any]:
    """Return pre/post scores and the gain for one student in one course."""
    conn, owns_connection = _open_connection(db_path)
    try:
        conn.execute(_CREATE_TABLE_SQL)
        rows = conn.execute(
            """SELECT assessment_type, score, max_score, recorded_at, notes
               FROM student_assessment_scores
               WHERE student_id = ? AND course_id = ?""",
            (student_id, course_id),
        ).fetchall()
        scores: Dict[str, Dict[str, Any]] = {
            row["assessment_type"]: dict(row) for row in rows
        }
        pre_score = scores.get("pre", {}).get("score")
        post_score = scores.get("post", {}).get("score")
        gain, gain_percent = _compute_gain(pre_score, post_score)
        return {
            "student_id": student_id,
            "course_id": course_id,
            "pre_score": pre_score,
            "post_score": post_score,
            "gain": gain,
            "gain_percent": gain_percent,
            "scores": {"pre": scores.get("pre"), "post": scores.get("post")},
        }
    finally:
        _close_connection(conn, owns_connection)


def list_learning_gains(
    db_path: Union[str, sqlite3.Connection], course_id: str
) -> List[Dict[str, Any]]:
    """Return gains for every student enrolled in a course.

    Students without pre/post scores are included with ``None`` gain values.
    If enrollment tables are not available, students with scores in this
    course are listed instead.
    """
    conn, owns_connection = _open_connection(db_path)
    try:
        conn.execute(_CREATE_TABLE_SQL)
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if {"users", "course_enrollments"}.issubset(tables):
            rows = conn.execute(
                """SELECT u.id AS student_id, u.username, u.display_name,
                          pre.score AS pre_score, post.score AS post_score
                   FROM course_enrollments AS e
                   JOIN users AS u ON u.id = e.user_id
                   LEFT JOIN student_assessment_scores AS pre
                          ON pre.student_id = u.id
                         AND pre.course_id = e.course_id
                         AND pre.assessment_type = 'pre'
                   LEFT JOIN student_assessment_scores AS post
                          ON post.student_id = u.id
                         AND post.course_id = e.course_id
                         AND post.assessment_type = 'post'
                   WHERE e.course_id = ?
                   ORDER BY u.display_name, u.username, u.id""",
                (course_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT student_id, NULL AS username, NULL AS display_name,
                          MAX(CASE WHEN assessment_type = 'pre' THEN score END) AS pre_score,
                          MAX(CASE WHEN assessment_type = 'post' THEN score END) AS post_score
                   FROM student_assessment_scores
                   WHERE course_id = ?
                   GROUP BY student_id
                   ORDER BY student_id""",
                (course_id,),
            ).fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            gain, gain_percent = _compute_gain(row["pre_score"], row["post_score"])
            results.append(
                {
                    "student_id": row["student_id"],
                    "username": row["username"],
                    "display_name": row["display_name"],
                    "pre_score": row["pre_score"],
                    "post_score": row["post_score"],
                    "gain": gain,
                    "gain_percent": gain_percent,
                }
            )
        return results
    finally:
        _close_connection(conn, owns_connection)
