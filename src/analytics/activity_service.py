"""Student learning activity logging and reporting service.

Stores low-impact learning events (material opens, chat queries, quiz attempts,
and so on) in ``student_learning_activity``. All reads are scoped by student
and/or course. The service never deletes or modifies existing events.

``db_path`` may be a database path or an already-open ``sqlite3.Connection``.
Passing a connection is useful for in-memory databases and for callers that
want to share a transaction; the service will not close such a connection.
"""

import json
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from src.core.database import connect

# Allowed event names. Recording any other value is rejected.
ALLOWED_ACTIVITY_TYPES = frozenset(
    {
        "material_open",
        "material_download",
        "video_watch_seconds",
        "chat_query",
        "source_selected",
        "assignment_view",
        "submission",
        "quiz_attempt",
        # Learning-tool activity (participation only - never mastery).
        "flashcard_review",
        "studio_tool",
        "audio_explanation",
    }
)

RECENT_EVENTS_LIMIT = 20
SOURCE_ID_KEYS = ("doc_id", "source_id")

_CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS student_learning_activity (
        activity_id TEXT PRIMARY KEY,
        student_id TEXT NOT NULL,
        course_id TEXT NOT NULL,
        activity_type TEXT NOT NULL,
        activity_data TEXT,
        recorded_at TEXT NOT NULL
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


def _serialize_activity_data(activity_data: Optional[Any]) -> Optional[str]:
    """Serialize structured activity data to a JSON string for storage."""
    if activity_data is None:
        return None
    if isinstance(activity_data, str):
        return activity_data
    try:
        return json.dumps(activity_data, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(activity_data)


def _extract_source_ids(activity_data: Optional[str]) -> Set[str]:
    """Read doc_id/source_id values from a stored JSON payload."""
    if not activity_data:
        return set()
    if isinstance(activity_data, dict):
        payload = activity_data
    elif isinstance(activity_data, str):
        try:
            payload = json.loads(activity_data)
        except (TypeError, ValueError):
            return set()
    else:
        return set()
    if not isinstance(payload, dict):
        return set()
    return {
        str(payload[key]).strip()
        for key in SOURCE_ID_KEYS
        if payload.get(key) not in (None, "")
    }


def ensure_activity_tables(db_path: Union[str, sqlite3.Connection]) -> None:
    """Create the activity table if it does not already exist.

    This is idempotent and never alters or drops an existing table.
    """
    conn, owns_connection = _open_connection(db_path)
    try:
        conn.execute(_CREATE_TABLE_SQL)
        conn.commit()
    finally:
        _close_connection(conn, owns_connection)


def record_activity(
    db_path: Union[str, sqlite3.Connection],
    student_id: str,
    course_id: str,
    activity_type: str,
    activity_data: Optional[Any] = None,
) -> str:
    """Append one learning activity event and return its ``activity_id``.

    Raises:
        ValueError: If ``activity_type`` is not an allowed event name.
    """
    if activity_type not in ALLOWED_ACTIVITY_TYPES:
        raise ValueError(f"Unsupported activity type: {activity_type}")

    conn, owns_connection = _open_connection(db_path)
    try:
        conn.execute(_CREATE_TABLE_SQL)
        activity_id = str(uuid.uuid4())
        conn.execute(
            """INSERT INTO student_learning_activity
               (activity_id, student_id, course_id, activity_type, activity_data, recorded_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                activity_id,
                student_id,
                course_id,
                activity_type,
                _serialize_activity_data(activity_data),
                datetime.now().isoformat(),
            ),
        )
        conn.commit()
        return activity_id
    finally:
        _close_connection(conn, owns_connection)


def get_latest_video_watch_seconds(
    db_path: Union[str, sqlite3.Connection],
    student_id: str,
    course_id: str,
    doc_id: str,
) -> int:
    """Return the most recently saved watch position for one video material.

    The value is read from ``video_watch_seconds`` events and returned in
    seconds. Returns ``0`` when nothing has been saved for this material yet.
    The lookup is scoped to one student and course, so restoring a position
    never leaks another learner's progress.
    """
    if not student_id or not course_id or not doc_id:
        return 0
    conn, owns_connection = _open_connection(db_path)
    try:
        conn.execute(_CREATE_TABLE_SQL)
        rows = conn.execute(
            """SELECT activity_data
               FROM student_learning_activity
               WHERE student_id = ? AND course_id = ?
                 AND activity_type = 'video_watch_seconds'
               ORDER BY recorded_at DESC, rowid DESC
               LIMIT 200""",
            (student_id, course_id),
        ).fetchall()
    finally:
        _close_connection(conn, owns_connection)

    for row in rows:
        try:
            payload = json.loads(row["activity_data"] or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if str(payload.get("doc_id") or payload.get("source_id") or "") != doc_id:
            continue
        try:
            return max(0, int(payload.get("watch_seconds") or 0))
        except (TypeError, ValueError):
            return 0
    return 0


def get_activity_summary(
    db_path: Union[str, sqlite3.Connection], student_id: str, course_id: str
) -> Dict[str, Any]:
    """Build an activity summary for one student in one course.

    ``recent_events`` contains at most 20 events, newest first.
    ``unique_sources`` counts distinct doc_id/source_id values found in the
    JSON payloads of all events for this student and course.
    """
    conn, owns_connection = _open_connection(db_path)
    try:
        conn.execute(_CREATE_TABLE_SQL)
        rows = conn.execute(
            """SELECT activity_type, activity_data
               FROM student_learning_activity
               WHERE student_id = ? AND course_id = ?""",
            (student_id, course_id),
        ).fetchall()

        by_type: Dict[str, int] = {}
        sources: Set[str] = set()
        for row in rows:
            event_type = row["activity_type"]
            by_type[event_type] = by_type.get(event_type, 0) + 1
            sources.update(_extract_source_ids(row["activity_data"]))

        recent_rows = conn.execute(
            """SELECT activity_id, student_id, course_id, activity_type,
                      activity_data, recorded_at
               FROM student_learning_activity
               WHERE student_id = ? AND course_id = ?
               ORDER BY recorded_at DESC, rowid DESC
               LIMIT ?""",
            (student_id, course_id, RECENT_EVENTS_LIMIT),
        ).fetchall()

        return {
            "student_id": student_id,
            "course_id": course_id,
            "total_events": len(rows),
            "by_type": by_type,
            "recent_events": [dict(row) for row in recent_rows],
            "unique_sources": len(sources),
        }
    finally:
        _close_connection(conn, owns_connection)


def list_course_activity(
    db_path: Union[str, sqlite3.Connection], course_id: str, limit: int = 100
) -> List[Dict[str, Any]]:
    """Return recent activity events for a course (teacher report)."""
    conn, owns_connection = _open_connection(db_path)
    try:
        conn.execute(_CREATE_TABLE_SQL)
        rows = conn.execute(
            """SELECT activity_id, student_id, course_id, activity_type,
                      activity_data, recorded_at
               FROM student_learning_activity
               WHERE course_id = ?
               ORDER BY recorded_at DESC, rowid DESC
               LIMIT ?""",
            (course_id, max(1, int(limit))),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        _close_connection(conn, owns_connection)
