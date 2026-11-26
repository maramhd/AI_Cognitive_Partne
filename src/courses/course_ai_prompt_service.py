"""Teacher-guided AI prompt service.

Allows a teacher to define a custom system prompt (guiding instructions)
for the AI assistant used by students in a specific course or lesson.
The prompt is stored in the database and prepended to the RAG system prompt
when students ask questions in that course.

Tables:
  course_ai_prompts - one row per (course_id, lesson_id) prompt definition.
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


def ensure_course_ai_prompt_tables(db_path: str) -> None:
    """Create the course_ai_prompts table if it does not exist.
    Safe: only CREATE TABLE IF NOT EXISTS. No data modification.
    """
    conn = _conn(db_path)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS course_ai_prompts (
                prompt_id TEXT PRIMARY KEY,
                course_id TEXT NOT NULL,
                lesson_id TEXT,
                title TEXT NOT NULL,
                system_prompt TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_by TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (course_id) REFERENCES courses(course_id)
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_ai_prompts_course "
            "ON course_ai_prompts(course_id, is_active)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_ai_prompts_lesson "
            "ON course_ai_prompts(course_id, lesson_id)"
        )
        conn.commit()
        logger.info("course_ai_prompts table ensured.")
    finally:
        conn.close()


def set_course_ai_prompt(
    db_path: str,
    course_id: str,
    created_by: str,
    title: str,
    system_prompt: str,
    lesson_id: Optional[str] = None,
    is_active: bool = True,
) -> str:
    """Create or update a teacher-guided AI prompt for a course/lesson.

    If an active prompt already exists for the same (course_id, lesson_id),
    it is deactivated (is_active=0) and a new one is created. This keeps
    a history of prompts while only the latest active one is used.

    Args:
        db_path: Path to the SQLite database.
        course_id: Target course ID.
        created_by: User ID of the teacher creating the prompt.
        title: Human-readable title for the prompt.
        system_prompt: The actual prompt instructions for the AI.
        lesson_id: Optional lesson identifier (for per-lesson prompts).
        is_active: Whether this prompt is currently active.

    Returns:
        The new prompt_id.

    Raises:
        ValueError: If required fields are missing.
    """
    if not course_id or not str(course_id).strip():
        raise ValueError("course_id is required.")
    if not title or not str(title).strip():
        raise ValueError("title is required.")
    if not system_prompt or not str(system_prompt).strip():
        raise ValueError("system_prompt is required.")

    prompt_id = str(uuid.uuid4())
    now = datetime.now().isoformat()

    conn = _conn(db_path)
    try:
        # Deactivate any existing active prompt for the same course/lesson
        conn.execute(
            """UPDATE course_ai_prompts
               SET is_active = 0, updated_at = ?
               WHERE course_id = ? AND lesson_id IS NOT DISTINCT FROM ? AND is_active = 1""",
            (now, course_id, lesson_id),
        )

        conn.execute(
            """INSERT INTO course_ai_prompts
               (prompt_id, course_id, lesson_id, title, system_prompt,
                is_active, created_by, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                prompt_id,
                course_id,
                lesson_id,
                title.strip(),
                system_prompt.strip(),
                1 if is_active else 0,
                created_by,
                now,
                now,
            ),
        )
        conn.commit()
        logger.info(
            "Course AI prompt set: course=%s lesson=%s prompt_id=%s active=%s",
            course_id, lesson_id, prompt_id, is_active,
        )
        return prompt_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_active_course_ai_prompt(
    db_path: str,
    course_id: str,
    lesson_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Return the active teacher-guided AI prompt for a course/lesson.

    Priority:
      1. Exact match on (course_id, lesson_id) if lesson_id provided.
      2. Course-level prompt (lesson_id IS NULL) if no lesson-specific match.
      3. None if no active prompt exists.

    Returns:
        Dict with prompt fields, or None.
    """
    conn = _conn(db_path)
    try:
        if lesson_id:
            row = conn.execute(
                """SELECT * FROM course_ai_prompts
                   WHERE course_id = ? AND lesson_id IS NOT DISTINCT FROM ?
                     AND is_active = 1
                   ORDER BY
                     CASE WHEN lesson_id IS NOT NULL THEN 0 ELSE 1 END,
                     created_at DESC
                   LIMIT 1""",
                (course_id, lesson_id),
            ).fetchone()
        else:
            row = conn.execute(
                """SELECT * FROM course_ai_prompts
                   WHERE course_id = ? AND lesson_id IS NULL
                     AND is_active = 1
                   ORDER BY created_at DESC
                   LIMIT 1""",
                (course_id,),
            ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_course_ai_prompts(
    db_path: str,
    course_id: str,
    include_inactive: bool = False,
) -> List[Dict[str, Any]]:
    """List all AI prompts for a course (teacher management view)."""
    conn = _conn(db_path)
    try:
        if include_inactive:
            rows = conn.execute(
                """SELECT * FROM course_ai_prompts
                   WHERE course_id = ?
                   ORDER BY is_active DESC, created_at DESC""",
                (course_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT * FROM course_ai_prompts
                   WHERE course_id = ? AND is_active = 1
                   ORDER BY created_at DESC""",
                (course_id,),
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def deactivate_course_ai_prompt(
    db_path: str,
    prompt_id: str,
) -> bool:
    """Deactivate a course AI prompt (soft delete)."""
    conn = _conn(db_path)
    try:
        now = datetime.now().isoformat()
        cursor = conn.execute(
            """UPDATE course_ai_prompts
               SET is_active = 0, updated_at = ?
               WHERE prompt_id = ?""",
            (now, prompt_id),
        )
        conn.commit()
        return cursor.rowcount == 1
    finally:
        conn.close()
