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

logger = logging.getLogger(__name__)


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
                description, chunk_count, added_by, added_at, embedding_model)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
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
) -> List[Dict[str, Any]]:
    """List knowledge versions for a course (newest first)."""
    conn = _conn(db_path)
    try:
        rows = conn.execute(
            """SELECT * FROM knowledge_versions
               WHERE course_id = ?
               ORDER BY version_number DESC
               LIMIT ?""",
            (course_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_latest_knowledge_version(db_path: str, course_id: str) -> Optional[Dict[str, Any]]:
    """Return the most recent knowledge version for a course."""
    conn = _conn(db_path)
    try:
        row = conn.execute(
            """SELECT * FROM knowledge_versions
               WHERE course_id = ?
               ORDER BY version_number DESC
               LIMIT 1""",
            (course_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()
