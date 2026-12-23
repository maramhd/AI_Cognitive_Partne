"""Persistent course units, lessons, and material placement."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.core.database import connect
from src.core.exceptions import AuthorizationError, NotFoundError, ValidationError


def ensure_course_structure_tables(db_path: str) -> None:
    """Create additive course structure tables without altering existing rows."""
    conn = connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS course_units (
                unit_id TEXT PRIMARY KEY,
                course_id TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                sort_order INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_course_units_course
                ON course_units(course_id, sort_order);

            CREATE TABLE IF NOT EXISTS course_lessons (
                lesson_id TEXT PRIMARY KEY,
                course_id TEXT NOT NULL,
                unit_id TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                sort_order INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_course_lessons_unit
                ON course_lessons(course_id, unit_id, sort_order);

            CREATE TABLE IF NOT EXISTS course_material_links (
                doc_id TEXT PRIMARY KEY,
                course_id TEXT NOT NULL,
                unit_id TEXT,
                lesson_id TEXT,
                concept_id TEXT,
                display_name TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_course_material_links_course
                ON course_material_links(course_id);
            """
        )
        conn.commit()
    finally:
        conn.close()


def _assert_manager(conn: sqlite3.Connection, actor_id: str, course_id: str) -> None:
    actor = conn.execute(
        "SELECT role, status FROM users WHERE id = ?", (actor_id,)
    ).fetchone()
    course = conn.execute(
        "SELECT owner_user_id FROM courses WHERE course_id = ?", (course_id,)
    ).fetchone()
    if not course:
        raise NotFoundError(f"Unknown course: {course_id}", code="course_not_found")
    if not actor or actor["status"] != "active":
        raise AuthorizationError("An active account is required.", code="inactive_actor")
    if actor["role"] == "administrator":
        return
    if actor["role"] == "teacher" and course["owner_user_id"] == actor_id:
        return
    raise AuthorizationError(
        "Only the course owner or an administrator can manage course structure.",
        code="course_structure_forbidden",
    )


def assert_course_manager(db_path: str, actor_id: str, course_id: str) -> None:
    """Verify that ``actor_id`` may manage ``course_id``.

    Public wrapper around :func:`_assert_manager` so other course-content
    services (material classification, package inventory) enforce the same
    owner/administrator rule instead of trusting the UI layer alone.
    """
    conn = connect(db_path)
    try:
        _assert_manager(conn, actor_id, course_id)
    finally:
        conn.close()


def _required_title(value: str, field: str) -> str:
    title = (value or "").strip()
    if not title:
        raise ValidationError(f"{field} is required.", code="title_required")
    if len(title) > 200:
        raise ValidationError(f"{field} cannot exceed 200 characters.", code="title_too_long")
    return title


def list_course_structure(
    db_path: str, actor_id: str, course_id: str
) -> List[Dict[str, Any]]:
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        _assert_manager(conn, actor_id, course_id)
        units = conn.execute(
            """SELECT * FROM course_units
               WHERE course_id = ? ORDER BY sort_order, created_at, unit_id""",
            (course_id,),
        ).fetchall()
        result = []
        for unit in units:
            item = dict(unit)
            lessons = conn.execute(
                """SELECT * FROM course_lessons
                   WHERE course_id = ? AND unit_id = ?
                   ORDER BY sort_order, created_at, lesson_id""",
                (course_id, item["unit_id"]),
            ).fetchall()
            item["lessons"] = [dict(lesson) for lesson in lessons]
            result.append(item)
        return result
    finally:
        conn.close()


def list_course_structure_for_student(
    db_path: str, course_id: str
) -> List[Dict[str, Any]]:
    """Read-only course outline for enrolled students (no manager check)."""
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        units = conn.execute(
            """SELECT * FROM course_units
               WHERE course_id = ? ORDER BY sort_order, created_at, unit_id""",
            (course_id,),
        ).fetchall()
        result = []
        for unit in units:
            item = dict(unit)
            lessons = conn.execute(
                """SELECT * FROM course_lessons
                   WHERE course_id = ? AND unit_id = ?
                   ORDER BY sort_order, created_at, lesson_id""",
                (course_id, item["unit_id"]),
            ).fetchall()
            item["lessons"] = [dict(lesson) for lesson in lessons]
            result.append(item)
        return result
    finally:
        conn.close()


def create_unit(
    db_path: str,
    actor_id: str,
    course_id: str,
    title: str,
    description: str = "",
) -> str:
    title = _required_title(title, "Unit title")
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        _assert_manager(conn, actor_id, course_id)
        order = conn.execute(
            "SELECT COALESCE(MAX(sort_order), 0) + 1 FROM course_units WHERE course_id = ?",
            (course_id,),
        ).fetchone()[0]
        unit_id = f"unit-{uuid.uuid4().hex[:12]}"
        conn.execute(
            """INSERT INTO course_units
               (unit_id, course_id, title, description, sort_order, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                unit_id, course_id, title, (description or "").strip()[:2000],
                order, datetime.now().isoformat(timespec="seconds"),
            ),
        )
        conn.commit()
        return unit_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def update_unit(
    db_path: str,
    actor_id: str,
    course_id: str,
    unit_id: str,
    title: str,
    description: str = "",
) -> None:
    title = _required_title(title, "Unit title")
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        _assert_manager(conn, actor_id, course_id)
        cursor = conn.execute(
            """UPDATE course_units SET title = ?, description = ?
               WHERE course_id = ? AND unit_id = ?""",
            (title, (description or "").strip()[:2000], course_id, unit_id),
        )
        if cursor.rowcount != 1:
            raise NotFoundError("The selected unit does not exist.")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def save_lesson(
    db_path: str,
    actor_id: str,
    course_id: str,
    unit_id: str,
    title: str,
    description: str = "",
    lesson_id: Optional[str] = None,
) -> str:
    title = _required_title(title, "Lesson title")
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        _assert_manager(conn, actor_id, course_id)
        unit = conn.execute(
            "SELECT 1 FROM course_units WHERE unit_id = ? AND course_id = ?",
            (unit_id, course_id),
        ).fetchone()
        if not unit:
            raise NotFoundError("The selected unit does not belong to this course.")

        if lesson_id:
            cursor = conn.execute(
                """UPDATE course_lessons
                   SET unit_id = ?, title = ?, description = ?
                   WHERE lesson_id = ? AND course_id = ?""",
                (
                    unit_id, title, (description or "").strip()[:2000],
                    lesson_id, course_id,
                ),
            )
            if cursor.rowcount != 1:
                raise NotFoundError("The selected lesson does not exist.")
            saved_id = lesson_id
        else:
            order = conn.execute(
                """SELECT COALESCE(MAX(sort_order), 0) + 1
                   FROM course_lessons WHERE course_id = ? AND unit_id = ?""",
                (course_id, unit_id),
            ).fetchone()[0]
            saved_id = f"lesson-{uuid.uuid4().hex[:12]}"
            conn.execute(
                """INSERT INTO course_lessons
                   (lesson_id, course_id, unit_id, title, description,
                    sort_order, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    saved_id, course_id, unit_id, title,
                    (description or "").strip()[:2000], order,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )
        conn.commit()
        return saved_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def reorder_units(db_path: str, actor_id: str, course_id: str, ordered_ids: List[str]) -> None:
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        _assert_manager(conn, actor_id, course_id)
        current = [
            row[0] for row in conn.execute(
                "SELECT unit_id FROM course_units WHERE course_id = ?",
                (course_id,),
            ).fetchall()
        ]
        if len(ordered_ids) != len(current) or set(ordered_ids) != set(current):
            raise ValidationError("Unit order must include each course unit exactly once.")
        conn.executemany(
            "UPDATE course_units SET sort_order = ? WHERE course_id = ? AND unit_id = ?",
            [(index, course_id, unit_id) for index, unit_id in enumerate(ordered_ids, 1)],
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def reorder_lessons(
    db_path: str,
    actor_id: str,
    course_id: str,
    unit_id: str,
    ordered_ids: List[str],
) -> None:
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        _assert_manager(conn, actor_id, course_id)
        current = [
            row[0] for row in conn.execute(
                """SELECT lesson_id FROM course_lessons
                   WHERE course_id = ? AND unit_id = ?""",
                (course_id, unit_id),
            ).fetchall()
        ]
        if len(ordered_ids) != len(current) or set(ordered_ids) != set(current):
            raise ValidationError("Lesson order must include each unit lesson exactly once.")
        conn.executemany(
            """UPDATE course_lessons SET sort_order = ?
               WHERE course_id = ? AND unit_id = ? AND lesson_id = ?""",
            [
                (index, course_id, unit_id, lesson_id)
                for index, lesson_id in enumerate(ordered_ids, 1)
            ],
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def delete_unit(db_path: str, actor_id: str, course_id: str, unit_id: str) -> None:
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        _assert_manager(conn, actor_id, course_id)
        used = conn.execute(
            """SELECT 1 FROM course_lessons
               WHERE course_id = ? AND unit_id = ? LIMIT 1""",
            (course_id, unit_id),
        ).fetchone()
        if used:
            raise ValidationError("Move or remove the unit's lessons before deleting it.")
        cursor = conn.execute(
            "DELETE FROM course_units WHERE course_id = ? AND unit_id = ?",
            (course_id, unit_id),
        )
        if cursor.rowcount != 1:
            raise NotFoundError("The selected unit does not exist.")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def delete_lesson(db_path: str, actor_id: str, course_id: str, lesson_id: str) -> None:
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        _assert_manager(conn, actor_id, course_id)
        linked = conn.execute(
            """SELECT 1 FROM course_material_links
               WHERE course_id = ? AND lesson_id = ? LIMIT 1""",
            (course_id, lesson_id),
        ).fetchone()
        if linked:
            raise ValidationError("Remove material placements before deleting the lesson.")
        cursor = conn.execute(
            "DELETE FROM course_lessons WHERE course_id = ? AND lesson_id = ?",
            (course_id, lesson_id),
        )
        if cursor.rowcount != 1:
            raise NotFoundError("The selected lesson does not exist.")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_material_links(
    db_path: str, actor_id: str, course_id: str
) -> Dict[str, Dict[str, Any]]:
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        _assert_manager(conn, actor_id, course_id)
        rows = conn.execute(
            "SELECT * FROM course_material_links WHERE course_id = ?",
            (course_id,),
        ).fetchall()
        return {row["doc_id"]: dict(row) for row in rows}
    finally:
        conn.close()


def list_material_links_for_student(
    db_path: str, course_id: str
) -> Dict[str, Dict[str, Any]]:
    """Read-only material placement lookup (no manager check).

    Placement rows are already visible to enrolled students through the
    course outline, so this read path only needs to be scoped by course.
    """
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM course_material_links WHERE course_id = ?",
            (course_id,),
        ).fetchall()
        return {row["doc_id"]: dict(row) for row in rows}
    finally:
        conn.close()


def save_material_link(
    db_path: str,
    actor_id: str,
    course_id: str,
    doc_id: str,
    unit_id: Optional[str] = None,
    lesson_id: Optional[str] = None,
    concept_id: Optional[str] = None,
    display_name: str = "",
) -> None:
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        _assert_manager(conn, actor_id, course_id)
        document = conn.execute(
            "SELECT 1 FROM documents WHERE doc_id = ? AND course_id = ?",
            (doc_id, course_id),
        ).fetchone()
        if not document:
            raise NotFoundError("The selected material does not belong to this course.")
        if lesson_id:
            lesson = conn.execute(
                """SELECT 1 FROM course_lessons
                   WHERE lesson_id = ? AND course_id = ? AND unit_id IS ?""",
                (lesson_id, course_id, unit_id),
            ).fetchone()
            if not lesson:
                raise ValidationError("The selected lesson and unit do not match.")
        elif unit_id:
            unit = conn.execute(
                "SELECT 1 FROM course_units WHERE unit_id = ? AND course_id = ?",
                (unit_id, course_id),
            ).fetchone()
            if not unit:
                raise ValidationError("The selected unit does not belong to this course.")
        if concept_id:
            concept = conn.execute(
                """SELECT 1 FROM course_concepts
                   WHERE concept_id = ? AND course_id = ?""",
                (concept_id, course_id),
            ).fetchone()
            if not concept:
                raise ValidationError("The selected concept does not belong to this course.")
        conn.execute(
            """INSERT INTO course_material_links
               (doc_id, course_id, unit_id, lesson_id, concept_id,
                display_name, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(doc_id) DO UPDATE SET
                   course_id = excluded.course_id,
                   unit_id = excluded.unit_id,
                   lesson_id = excluded.lesson_id,
                   concept_id = excluded.concept_id,
                   display_name = excluded.display_name,
                   updated_at = excluded.updated_at""",
            (
                doc_id, course_id, unit_id, lesson_id, concept_id,
                (display_name or "").strip()[:200],
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def remove_material_link(
    db_path: str, actor_id: str, course_id: str, doc_id: str
) -> bool:
    ensure_course_structure_tables(db_path)
    conn = connect(db_path)
    try:
        _assert_manager(conn, actor_id, course_id)
        cursor = conn.execute(
            "DELETE FROM course_material_links WHERE course_id = ? AND doc_id = ?",
            (course_id, doc_id),
        )
        conn.commit()
        return cursor.rowcount == 1
    finally:
        conn.close()
