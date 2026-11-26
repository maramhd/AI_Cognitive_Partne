"""Student incident logging service.

Provides a secure, append-only log of incidents related to student activity.
Used for audit, debugging, and student support. All entries are immutable
once written (no update/delete operations exposed).

Tables:
  student_incident_logs - one row per incident event.
"""
import logging
import sqlite3
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

# Incident severity levels
SEVERITY_INFO = "info"
SEVERITY_WARNING = "warning"
SEVERITY_ERROR = "error"
SEVERITY_CRITICAL = "critical"

# Incident type categories
INCIDENT_AUTH_FAILURE = "auth_failure"
INCIDENT_UNAUTHORIZED_ACCESS = "unauthorized_access"
INCIDENT_UPLOAD_FAILURE = "upload_failure"
INCIDENT_PROCESSING_ERROR = "processing_error"
INCIDENT_RAG_FAILURE = "rag_failure"
INCIDENT_DATA_INCONSISTENCY = "data_inconsistency"
INCIDENT_OTHER = "other"

VALID_SEVERITIES = {
    SEVERITY_INFO, SEVERITY_WARNING, SEVERITY_ERROR, SEVERITY_CRITICAL,
}
VALID_INCIDENT_TYPES = {
    INCIDENT_AUTH_FAILURE, INCIDENT_UNAUTHORIZED_ACCESS, INCIDENT_UPLOAD_FAILURE,
    INCIDENT_PROCESSING_ERROR, INCIDENT_RAG_FAILURE, INCIDENT_DATA_INCONSISTENCY,
    INCIDENT_OTHER,
}


def _conn(db_path: str) -> sqlite3.Connection:
    c = sqlite3.connect(db_path, timeout=30)
    c.row_factory = sqlite3.Row
    return c


def ensure_incident_tables(db_path: str) -> None:
    """Create the student_incident_logs table if it does not exist.
    Safe: only CREATE TABLE IF NOT EXISTS. No data modification.
    """
    conn = _conn(db_path)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS student_incident_logs (
                incident_id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL,
                course_id TEXT,
                incident_type TEXT NOT NULL,
                severity TEXT NOT NULL DEFAULT 'info',
                description TEXT NOT NULL,
                context TEXT,
                created_at TEXT NOT NULL,
                resolved INTEGER NOT NULL DEFAULT 0,
                resolved_at TEXT,
                resolved_by TEXT
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_incident_student "
            "ON student_incident_logs(student_id, created_at)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_incident_course "
            "ON student_incident_logs(course_id, created_at)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_incident_type "
            "ON student_incident_logs(incident_type)"
        )
        conn.commit()
        logger.info("student_incident_logs table ensured.")
    finally:
        conn.close()


def log_incident(
    db_path: str,
    student_id: str,
    incident_type: str,
    description: str,
    course_id: Optional[str] = None,
    severity: str = SEVERITY_INFO,
    context: Optional[Dict[str, Any]] = None,
) -> str:
    """Record a new student incident.

    Args:
        db_path: Path to the SQLite database.
        student_id: ID of the student involved.
        incident_type: One of the INCIDENT_* constants.
        description: Human-readable description of the incident.
        course_id: Optional course context.
        severity: One of SEVERITY_* constants.
        context: Optional JSON-serializable extra context.

    Returns:
        The new incident_id.

    Raises:
        ValueError: If severity or incident_type is invalid.
    """
    if severity not in VALID_SEVERITIES:
        raise ValueError(f"Invalid severity: {severity}")
    if incident_type not in VALID_INCIDENT_TYPES:
        raise ValueError(f"Invalid incident_type: {incident_type}")
    if not student_id or not str(student_id).strip():
        raise ValueError("student_id is required.")
    if not description or not str(description).strip():
        raise ValueError("description is required.")

    import json
    incident_id = str(uuid.uuid4())
    now = datetime.now().isoformat()
    context_json = json.dumps(context or {}, ensure_ascii=False)

    conn = _conn(db_path)
    try:
        conn.execute(
            """INSERT INTO student_incident_logs
               (incident_id, student_id, course_id, incident_type, severity,
                description, context, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                incident_id,
                student_id,
                course_id,
                incident_type,
                severity,
                description,
                context_json,
                now,
            ),
        )
        conn.commit()
        logger.info(
            "Incident logged: id=%s student=%s type=%s severity=%s",
            incident_id, student_id, incident_type, severity,
        )
        return incident_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_incidents(
    db_path: str,
    student_id: Optional[str] = None,
    course_id: Optional[str] = None,
    incident_type: Optional[str] = None,
    severity: Optional[str] = None,
    unresolved_only: bool = False,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Query incident logs with optional filters.

    Args:
        db_path: Path to the SQLite database.
        student_id: Filter by student.
        course_id: Filter by course.
        incident_type: Filter by type.
        severity: Filter by severity.
        unresolved_only: If True, return only unresolved incidents.
        limit: Maximum rows to return.

    Returns:
        List of incident dicts (newest first).
    """
    conn = _conn(db_path)
    try:
        clauses = []
        params: List[Any] = []
        if student_id:
            clauses.append("student_id = ?")
            params.append(student_id)
        if course_id:
            clauses.append("course_id = ?")
            params.append(course_id)
        if incident_type:
            clauses.append("incident_type = ?")
            params.append(incident_type)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if unresolved_only:
            clauses.append("resolved = 0")

        query = (
            "SELECT * FROM student_incident_logs"
        )
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def resolve_incident(
    db_path: str,
    incident_id: str,
    resolved_by: str,
) -> bool:
    """Mark an incident as resolved. Safe: only sets resolved flag and timestamp."""
    conn = _conn(db_path)
    try:
        now = datetime.now().isoformat()
        cursor = conn.execute(
            """UPDATE student_incident_logs
               SET resolved = 1, resolved_at = ?, resolved_by = ?
               WHERE incident_id = ?""",
            (now, resolved_by, incident_id),
        )
        conn.commit()
        return cursor.rowcount == 1
    finally:
        conn.close()
