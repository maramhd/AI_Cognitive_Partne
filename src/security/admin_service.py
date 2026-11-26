"""Administrator-only course, enrollment, and activity operations."""

import json
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional


class AdminService:
    def __init__(self, db_path: str):
        self.db_path = db_path

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @staticmethod
    def _ensure_activity_table(conn: sqlite3.Connection) -> None:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS admin_activity_log (
                activity_id TEXT PRIMARY KEY,
                actor_user_id TEXT NOT NULL,
                action TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                details TEXT,
                created_at TEXT NOT NULL
            )"""
        )

    @staticmethod
    def _assert_admin(conn: sqlite3.Connection, actor_user_id: str) -> None:
        row = conn.execute(
            "SELECT role, status FROM users WHERE id = ?", (actor_user_id,)
        ).fetchone()
        if not row or row["role"] != "administrator" or row["status"] != "active":
            raise PermissionError("An active administrator account is required.")

    @classmethod
    def _record(
        cls,
        conn: sqlite3.Connection,
        actor_user_id: str,
        action: str,
        entity_type: str,
        entity_id: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        cls._ensure_activity_table(conn)
        conn.execute(
            """INSERT INTO admin_activity_log
               (activity_id, actor_user_id, action, entity_type, entity_id, details, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                str(uuid.uuid4()),
                actor_user_id,
                action,
                entity_type,
                entity_id,
                json.dumps(details or {}, ensure_ascii=False),
                datetime.now().isoformat(),
            ),
        )

    def create_course(
        self,
        actor_user_id: str,
        title: str,
        description: str = "",
        owner_user_id: Optional[str] = None,
    ) -> str:
        title = (title or "").strip()
        if not title:
            raise ValueError("Course title is required.")
        course_id = f"course-{uuid.uuid4().hex[:12]}"
        conn = self._conn()
        try:
            self._assert_admin(conn, actor_user_id)
            course_columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(courses)")
            }
            if not course_columns:
                raise RuntimeError("The courses table is not initialized.")
            if owner_user_id:
                teacher = conn.execute(
                    """SELECT 1 FROM users
                       WHERE id = ? AND role = 'teacher' AND status = 'active'""",
                    (owner_user_id,),
                ).fetchone()
                if not teacher:
                    raise ValueError("The selected teacher account is not active.")
            values = {
                "course_id": course_id,
                "title": title,
                "description": description.strip(),
                "owner_user_id": owner_user_id,
                "institution_id": None,
                "metadata": "{}",
                "created_at": datetime.now().isoformat(),
                "status": "draft",
            }
            columns = [name for name in values if name in course_columns]
            conn.execute(
                f"INSERT INTO courses ({', '.join(columns)}) "
                f"VALUES ({', '.join('?' for _ in columns)})",
                [values[name] for name in columns],
            )
            self._record(
                conn, actor_user_id, "course.created", "course", course_id,
                {"title": title},
            )
            conn.commit()
            return course_id
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def update_course(
        self,
        actor_user_id: str,
        course_id: str,
        title: str,
        description: str,
        owner_user_id: Optional[str],
        status: str,
    ) -> None:
        title = (title or "").strip()
        if not title:
            raise ValueError("Course title is required.")
        if status not in {"draft", "published", "active", "archived"}:
            raise ValueError(f"Unsupported course status: {status}")
        conn = self._conn()
        try:
            self._assert_admin(conn, actor_user_id)
            if owner_user_id:
                teacher = conn.execute(
                    """SELECT 1 FROM users
                       WHERE id = ? AND role = 'teacher' AND status = 'active'""",
                    (owner_user_id,),
                ).fetchone()
                if not teacher:
                    raise ValueError("The selected teacher account is not active.")
            columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(courses)")
            }
            updates = {
                "title": title,
                "description": description.strip(),
                "owner_user_id": owner_user_id,
                "status": status,
            }
            updates = {key: value for key, value in updates.items() if key in columns}
            if not updates:
                raise RuntimeError("Course fields are not available in the database.")
            cursor = conn.execute(
                f"UPDATE courses SET "
                + ", ".join(f"{key} = ?" for key in updates)
                + " WHERE course_id = ?",
                [*updates.values(), course_id],
            )
            if cursor.rowcount != 1:
                raise ValueError(f"Unknown course: {course_id}")
            self._record(
                conn, actor_user_id, "course.updated", "course", course_id,
                {"title": title, "status": status, "owner_user_id": owner_user_id},
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def enroll_student(
        self, actor_user_id: str, student_id: str, course_id: str
    ) -> bool:
        conn = self._conn()
        try:
            self._assert_admin(conn, actor_user_id)
            student = conn.execute(
                """SELECT 1 FROM users
                   WHERE id = ? AND role = 'student' AND status = 'active'""",
                (student_id,),
            ).fetchone()
            if not student:
                raise ValueError("Select an active student account.")
            course = conn.execute(
                "SELECT 1 FROM courses WHERE course_id = ?", (course_id,)
            ).fetchone()
            if not course:
                raise ValueError(f"Unknown course: {course_id}")
            cursor = conn.execute(
                """INSERT OR IGNORE INTO course_enrollments
                   (user_id, course_id, enrolled_at) VALUES (?, ?, ?)""",
                (student_id, course_id, datetime.now().isoformat()),
            )
            if cursor.rowcount:
                self._record(
                    conn, actor_user_id, "enrollment.added", "course_enrollment",
                    f"{student_id}:{course_id}",
                    {"student_id": student_id, "course_id": course_id},
                )
            conn.commit()
            return cursor.rowcount == 1
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def remove_student(
        self, actor_user_id: str, student_id: str, course_id: str
    ) -> bool:
        conn = self._conn()
        try:
            self._assert_admin(conn, actor_user_id)
            cursor = conn.execute(
                """DELETE FROM course_enrollments
                   WHERE user_id = ? AND course_id = ?""",
                (student_id, course_id),
            )
            if cursor.rowcount:
                self._record(
                    conn, actor_user_id, "enrollment.removed", "course_enrollment",
                    f"{student_id}:{course_id}",
                    {"student_id": student_id, "course_id": course_id},
                )
            conn.commit()
            return cursor.rowcount == 1
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def record_activity(
        self,
        actor_user_id: str,
        action: str,
        entity_type: str,
        entity_id: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        conn = self._conn()
        try:
            self._assert_admin(conn, actor_user_id)
            self._record(
                conn, actor_user_id, action, entity_type, entity_id, details
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def list_recent_activity(self, limit: int = 20) -> List[Dict[str, Any]]:
        conn = self._conn()
        try:
            exists = conn.execute(
                """SELECT 1 FROM sqlite_master
                   WHERE type = 'table' AND name = 'admin_activity_log'"""
            ).fetchone()
            if not exists:
                return []
            rows = conn.execute(
                """SELECT a.action, a.entity_type, a.entity_id, a.details,
                          a.created_at, u.username, u.display_name
                   FROM admin_activity_log a
                   LEFT JOIN users u ON u.id = a.actor_user_id
                   ORDER BY a.created_at DESC LIMIT ?""",
                (max(1, min(int(limit), 100)),),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()
