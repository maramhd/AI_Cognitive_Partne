"""Knowledge versioning service for additive learning.

Tracks every addition of new knowledge to a course so the AI assistant
incrementally builds knowledge rather than relearning everything from scratch.

Tables:
  knowledge_versions - one row per knowledge version added to a course.
"""
import logging
import sqlite3
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional

from src.security.incident_service import (
    INCIDENT_OTHER,
    SEVERITY_INFO,
    SEVERITY_WARNING,
    log_incident,
)

logger = logging.getLogger(__name__)

LIFECYCLE_STATUSES = {"active", "archived"}


def _conn(db_path: str) -> sqlite3.Connection:
    c = sqlite3.connect(db_path, timeout=30)
    c.row_factory = sqlite3.Row
    return c


def ensure_knowledge_version_tables(db_path: str) -> None:
    """Create the knowledge_versions table if it does not exist.
    Safe: only CREATE TABLE IF NOT EXISTS. No data modification.
    """
    conn = _conn(db_path)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS knowledge_versions (
                version_id TEXT PRIMARY KEY,
                course_id TEXT NOT NULL,
                doc_id TEXT,
                version_number INTEGER NOT NULL,
                change_type TEXT NOT NULL DEFAULT 'addition',
                description TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                added_by TEXT,
                added_at TEXT NOT NULL,
                embedding_model TEXT,
                FOREIGN KEY (course_id) REFERENCES courses(course_id),
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_knowledge_course "
            "ON knowledge_versions(course_id, added_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_knowledge_doc "
            "ON knowledge_versions(doc_id)"
        )

        # Additive lifecycle columns. Older databases created before archive /
        # restore support are upgraded in place; no rows are rewritten.
        columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(knowledge_versions)")
        }
        if "status" not in columns:
            conn.execute(
                "ALTER TABLE knowledge_versions "
                "ADD COLUMN status TEXT NOT NULL DEFAULT 'active'"
            )
        if "archived_at" not in columns:
            conn.execute("ALTER TABLE knowledge_versions ADD COLUMN archived_at TEXT")
        if "archived_by" not in columns:
            conn.execute("ALTER TABLE knowledge_versions ADD COLUMN archived_by TEXT")

        conn.commit()
        logger.info("knowledge_versions table ensured.")
    finally:
        conn.close()


def record_knowledge_version(
    db_path: str,
    course_id: str,
    description: str,
    doc_id: Optional[str] = None,
    chunk_count: int = 0,
    added_by: Optional[str] = None,
    embedding_model: Optional[str] = None,
    change_type: str = "addition",
) -> str:
    """Record a new knowledge version for a course.

    Additive learning: each new document or material added to a course is
    recorded as a new version, building on previous knowledge rather than
    replacing it.

    Args:
        db_path: Path to the SQLite database.
        course_id: Target course ID.
        description: Human-readable description of the knowledge added.
        doc_id: Optional document ID that was added.
        chunk_count: Number of chunks indexed for this addition.
        added_by: Optional user ID who added the knowledge.
        embedding_model: Embedding model used for this version.
        change_type: Type of change (addition, update, removal).

    Returns:
        The new version_id.

    Raises:
        ValueError: If required fields are missing.
    """
    if not course_id or not str(course_id).strip():
        raise ValueError("course_id is required.")
    if not description or not str(description).strip():
        raise ValueError("description is required.")

    # Determine next version number for this course.
    ensure_knowledge_version_tables(db_path)
    conn = _conn(db_path)
    try:
        row = conn.execute(
            """SELECT COALESCE(MAX(version_number), 0) as max_ver
               FROM knowledge_versions WHERE course_id = ?""",
            (course_id,),
        ).fetchone()
        next_version = (row["max_ver"] if row else 0) + 1

        version_id = str(uuid.uuid4())
        now = datetime.now().isoformat()

        conn.execute(
            """INSERT INTO knowledge_versions
               (version_id, course_id, doc_id, version_number, change_type,
                description, chunk_count, added_by, added_at, embedding_model,
                status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active')""",
            (
                version_id,
                course_id,
                doc_id,
                next_version,
                change_type,
                description.strip(),
                chunk_count,
                added_by,
                now,
                embedding_model,
            ),
        )
        conn.commit()
        logger.info(
            "Knowledge version recorded: course=%s version=%s doc_id=%s chunks=%s",
            course_id, next_version, doc_id, chunk_count,
        )
        return version_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_knowledge_versions(
    db_path: str,
    course_id: str,
    limit: int = 50,
    include_archived: bool = False,
) -> List[Dict[str, Any]]:
    """List knowledge versions for a course (newest first).

    Archived versions are hidden by default so the active version history is
    concise; pass ``include_archived=True`` for teacher lifecycle screens.
    """
    ensure_knowledge_version_tables(db_path)
    conn = _conn(db_path)
    try:
        rows = conn.execute(
            """SELECT * FROM knowledge_versions
               WHERE course_id = ? AND (? = 1 OR status = 'active')
               ORDER BY version_number DESC
               LIMIT ?""",
            (course_id, 1 if include_archived else 0, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_latest_knowledge_version(
    db_path: str, course_id: str, include_archived: bool = False
) -> Optional[Dict[str, Any]]:
    """Return the most recent knowledge version for a course."""
    ensure_knowledge_version_tables(db_path)
    conn = _conn(db_path)
    try:
        row = conn.execute(
            """SELECT * FROM knowledge_versions
               WHERE course_id = ? AND (? = 1 OR status = 'active')
               ORDER BY version_number DESC
               LIMIT 1""",
            (course_id, 1 if include_archived else 0),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_knowledge_version(
    db_path: str, version_id: str, course_id: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Return one knowledge version, optionally scoped to a course."""
    ensure_knowledge_version_tables(db_path)
    conn = _conn(db_path)
    try:
        sql = "SELECT * FROM knowledge_versions WHERE version_id = ?"
        params: List[Any] = [version_id]
        if course_id:
            sql += " AND course_id = ?"
            params.append(course_id)
        row = conn.execute(sql, tuple(params)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def _log_lifecycle_event(
    db_path: str,
    student_id: str,
    course_id: str,
    action: str,
    version: Dict[str, Any],
    actor_id: Optional[str],
    reason: Optional[str],
    severity: str = SEVERITY_INFO,
) -> None:
    """Append a non-blocking incident record for a version lifecycle action."""
    try:
        log_incident(
            db_path=db_path,
            student_id=actor_id or student_id or "system",
            incident_type=INCIDENT_OTHER,
            severity=severity,
            description=(
                f"Knowledge version {version.get('version_number')} {action}: "
                f"{reason or version.get('description', '')}"
            ),
            course_id=course_id,
            context={
                "version_id": version.get("version_id"),
                "doc_id": version.get("doc_id"),
                "action": action,
                "actor_id": actor_id,
            },
        )
    except Exception as exc:  # pragma: no cover - audit is non-blocking
        logger.warning("Could not log knowledge lifecycle incident: %s", exc)


def archive_knowledge_version(
    db_path: str,
    version_id: str,
    course_id: str,
    actor_id: Optional[str] = None,
    reason: Optional[str] = None,
) -> str:
    """Mark a knowledge version as archived without deleting its record."""
    ensure_knowledge_version_tables(db_path)
    version = get_knowledge_version(db_path, version_id, course_id)
    if not version:
        raise ValueError("Knowledge version not found in this course.")
    conn = _conn(db_path)
    try:
        conn.execute(
            """UPDATE knowledge_versions
               SET status = 'archived', archived_at = ?, archived_by = ?
               WHERE version_id = ? AND course_id = ?""",
            (datetime.now().isoformat(), actor_id, version_id, course_id),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    _log_lifecycle_event(
        db_path, version.get("added_by") or "", course_id, "archived", version,
        actor_id, reason,
    )
    return version_id


def restore_knowledge_version(
    db_path: str,
    version_id: str,
    course_id: str,
    actor_id: Optional[str] = None,
    reason: Optional[str] = None,
) -> str:
    """Restore an archived knowledge version to the active history."""
    ensure_knowledge_version_tables(db_path)
    version = get_knowledge_version(db_path, version_id, course_id)
    if not version:
        raise ValueError("Knowledge version not found in this course.")
    conn = _conn(db_path)
    try:
        conn.execute(
            """UPDATE knowledge_versions
               SET status = 'active', archived_at = NULL, archived_by = NULL
               WHERE version_id = ? AND course_id = ?""",
            (version_id, course_id),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    _log_lifecycle_event(
        db_path, version.get("added_by") or "", course_id, "restored", version,
        actor_id, reason,
    )
    return version_id


def diff_knowledge_versions(
    db_path: str, course_id: str, from_version_id: str, to_version_id: str
) -> Dict[str, Any]:
    """Summarize the additive changes between two versions of one course."""
    ensure_knowledge_version_tables(db_path)
    from_version = get_knowledge_version(db_path, from_version_id, course_id)
    to_version = get_knowledge_version(db_path, to_version_id, course_id)
    if not from_version or not to_version:
        raise ValueError("Both versions must belong to this course.")

    start = int(from_version["version_number"])
    end = int(to_version["version_number"])
    direction = "forward" if end >= start else "backward"
    low, high = min(start, end), max(start, end)
    rows: List[Any] = []
    conn = _conn(db_path)
    try:
        rows = conn.execute(
            """SELECT * FROM knowledge_versions
               WHERE course_id = ?
                 AND version_number > ? AND version_number <= ?
               ORDER BY version_number ASC""",
            (course_id, low, high),
        ).fetchall()
    finally:
        conn.close()

    changes = [dict(row) for row in (rows or [])]
    if direction == "backward":
        changes.reverse()
    return {
        "course_id": course_id,
        "from_version": from_version,
        "to_version": to_version,
        "direction": direction,
        "change_count": len(changes),
        "changes": changes,
        "doc_ids": sorted(
            {
                str(change["doc_id"])
                for change in changes
                if change.get("doc_id")
            }
        ),
    }


def rollback_course_knowledge(
    db_path: str,
    course_id: str,
    target_version_id: str,
    actor_id: Optional[str] = None,
    reason: Optional[str] = None,
) -> str:
    """Create an additive rollback marker pointing to an earlier version.

    This is non-destructive: material rows and FAISS chunks are never deleted.
    The marker records the intended rollback target so teachers can act on it
    and so the decision remains auditable.
    """
    target = get_knowledge_version(db_path, target_version_id, course_id)
    if not target:
        raise ValueError("Rollback target not found in this course.")
    description = (
        f"Rollback to version {target['version_number']}: "
        f"{target.get('description', '')}"
    )
    if reason:
        description += f" Reason: {reason}"
    new_version_id = record_knowledge_version(
        db_path=db_path,
        course_id=course_id,
        description=description,
        doc_id=target.get("doc_id"),
        chunk_count=int(target.get("chunk_count") or 0),
        added_by=actor_id,
        embedding_model=target.get("embedding_model"),
        change_type="rollback",
    )
    _log_lifecycle_event(
        db_path,
        target.get("added_by") or "",
        course_id,
        "rollback",
        target,
        actor_id,
        reason,
        severity=SEVERITY_WARNING,
    )
    return new_version_id
