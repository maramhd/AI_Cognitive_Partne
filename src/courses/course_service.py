"""Centralized course business logic service.

CourseService consolidates course-related operations that were previously
scattered across AdminService, AuthenticationService, FAISSVectorStore,
and UI pages. It reuses existing implementations rather than duplicating
them.

Responsibilities:
  - Course CRUD (create, update, list, get, deactivate/reactivate)
  - Student enrollment and unenrollment
  - Course access checks (student enrollment, teacher ownership, admin)
  - Teacher-owned course filtering

All authorization checks are enforced: students can only access courses
they are enrolled in; teachers can only manage courses they own;
administrators can manage any course.

Args:
    db_path: Path to the SQLite database containing users, courses, and
        course_enrollments tables.
    admin_service: Optional AdminService instance for admin-protected
        operations. If not provided, one is created internally.
    auth_service: Optional AuthenticationService instance for enrollment
        and access checks. If not provided, one is created internally.
"""

import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.core.database import connect
from src.core.exceptions import (
    AuthorizationError,
    DatabaseError,
    NotFoundError,
    ValidationError,
)
from src.security.admin_service import AdminService
from src.users.authentication_service import AuthenticationService

logger = logging.getLogger(__name__)

VALID_COURSE_STATUSES = {"draft", "published", "active", "archived"}


class CourseService:
    """Centralized service for course business logic."""

    def __init__(
        self,
        db_path: str,
        admin_service: Optional[AdminService] = None,
        auth_service: Optional[AuthenticationService] = None,
    ):
        self.db_path = db_path
        self._admin_service = admin_service or AdminService(db_path)
        self._auth_service = auth_service or AuthenticationService(db_path)

    # ------------------------------------------------------------------
    # Course CRUD
    # ------------------------------------------------------------------

    def create_course(
        self,
        actor_user_id: str,
        title: str,
        description: str = "",
        owner_user_id: Optional[str] = None,
    ) -> str:
        """Create a new course.

        Administrators can create courses and assign an active teacher as
        owner. Active teachers can create courses that they own.

        Args:
            actor_user_id: ID of the user creating the course.
            title: Course title.
            description: Optional course description.
            owner_user_id: Optional ID of the teacher who owns the course.

        Returns:
            The new course ID.

        Raises:
            AuthorizationError: If the actor is not authorized to create a course.
            ValidationError: If the title is empty or owner is invalid.
            DatabaseError: If the database operation fails.
        """
        title = (title or "").strip()
        if not title:
            raise ValidationError("Course title is required.", code="validation_failed")

        actor = self._auth_service.get_user_by_id(actor_user_id)
        if actor and actor.get("role") == "teacher":
            if actor.get("status") != "active":
                raise AuthorizationError(
                    "An active teacher account is required.",
                    code="inactive_teacher",
                )
            if owner_user_id and owner_user_id != actor_user_id:
                raise AuthorizationError(
                    "Teachers can only create courses they own.",
                    code="teacher_owner_mismatch",
                )
            return self._create_teacher_course(actor_user_id, title, description)

        try:
            return self._admin_service.create_course(
                actor_user_id=actor_user_id,
                title=title,
                description=description,
                owner_user_id=owner_user_id,
            )
        except PermissionError as exc:
            raise AuthorizationError(str(exc), code="admin_required") from exc
        except ValueError as exc:
            raise ValidationError(str(exc), code="validation_failed") from exc
        except Exception as exc:
            logger.error("Error creating course: %s", exc)
            raise DatabaseError(
                "Could not create course.",
                code="course_create_failed",
            ) from exc

    def _create_teacher_course(
        self,
        teacher_id: str,
        title: str,
        description: str,
    ) -> str:
        """Create an owned course that starts as a draft for an active teacher.

        Mirrors AdminService.create_course: new courses begin as ``draft`` and
        become visible to students only once the teacher publishes them.
        """
        course_id = f"course-{uuid.uuid4().hex[:12]}"
        values = {
            "course_id": course_id,
            "title": title,
            "description": (description or "").strip(),
            "owner_user_id": teacher_id,
            "institution_id": None,
            "metadata": "{}",
            "created_at": datetime.now().isoformat(),
            "status": "draft",
        }
        conn = connect(self.db_path)
        try:
            available = {
                row["name"] for row in conn.execute("PRAGMA table_info(courses)")
            }
            if "owner_user_id" not in available:
                raise DatabaseError(
                    "Course ownership is not available in the database schema.",
                    code="course_schema_incomplete",
                )
            columns = [name for name in values if name in available]
            conn.execute(
                f"INSERT INTO courses ({', '.join(columns)}) "
                f"VALUES ({', '.join('?' for _ in columns)})",
                [values[name] for name in columns],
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
        """Update an existing course.

        Administrators can update any course. Teachers can update only
        courses they own and cannot transfer ownership.

        Args:
            actor_user_id: ID of the user updating the course.
            course_id: ID of the course to update.
            title: New course title.
            description: New course description.
            owner_user_id: Optional new owner teacher ID.
            status: New course status (draft, published, active, archived).

        Raises:
            AuthorizationError: If the actor is not authorized to update the course.
            NotFoundError: If the course does not exist.
            ValidationError: If the status is invalid or fields are missing.
            DatabaseError: If the database operation fails.
        """
        title = (title or "").strip()
        if not title:
            raise ValidationError("Course title is required.", code="validation_failed")
        if status not in VALID_COURSE_STATUSES:
            raise ValidationError(
                f"Unsupported course status: {status}",
                code="invalid_status",
            )

        course = self.get_course(course_id)
        if not course:
            raise NotFoundError(f"Unknown course: {course_id}", code="course_not_found")

        actor = self._auth_service.get_user_by_id(actor_user_id)
        if actor and actor.get("role") == "teacher":
            if actor.get("status") != "active":
                raise AuthorizationError(
                    "An active teacher account is required.",
                    code="inactive_teacher",
                )
            if course.get("owner_user_id") != actor_user_id:
                raise AuthorizationError(
                    "Teachers can only update courses they own.",
                    code="teacher_not_owner",
                )
            if owner_user_id not in (None, actor_user_id):
                raise AuthorizationError(
                    "Teachers cannot transfer course ownership.",
                    code="teacher_owner_mismatch",
                )
            conn = connect(self.db_path)
            try:
                cursor = conn.execute(
                    """UPDATE courses
                       SET title = ?, description = ?, status = ?
                       WHERE course_id = ? AND owner_user_id = ?""",
                    (
                        title,
                        (description or "").strip(),
                        status,
                        course_id,
                        actor_user_id,
                    ),
                )
                if cursor.rowcount != 1:
                    raise NotFoundError(
                        f"Unknown course: {course_id}",
                        code="course_not_found",
                    )
                conn.commit()
                return
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

        try:
            self._admin_service.update_course(
                actor_user_id=actor_user_id,
                course_id=course_id,
                title=title,
                description=description,
                owner_user_id=owner_user_id,
                status=status,
            )
        except PermissionError as exc:
            raise AuthorizationError(str(exc), code="admin_required") from exc
        except ValueError as exc:
            raise ValidationError(str(exc), code="validation_failed") from exc
        except NotFoundError:
            raise
        except Exception as exc:
            logger.error("Error updating course %s: %s", course_id, exc)
            raise DatabaseError(
                "Could not update course.",
                code="course_update_failed",
            ) from exc

    def list_courses(self) -> List[Dict[str, Any]]:
        """Return all courses ordered by title."""
        try:
            return self._admin_service.list_courses() if hasattr(
                self._admin_service, "list_courses"
            ) else self._list_courses_direct()
        except Exception as exc:
            logger.error("Error listing courses: %s", exc)
            raise DatabaseError(
                "Could not list courses.",
                code="course_list_failed",
            ) from exc

    def _list_courses_direct(self) -> List[Dict[str, Any]]:
        """Fallback: list courses directly from the database."""
        with connect(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM courses ORDER BY title").fetchall()
            return [dict(row) for row in rows]

    def get_course(self, course_id: str) -> Optional[Dict[str, Any]]:
        """Return a course by ID, or None if not found."""
        try:
            with connect(self.db_path) as conn:
                row = conn.execute(
                    "SELECT * FROM courses WHERE course_id = ?", (course_id,)
                ).fetchone()
                return dict(row) if row else None
        except Exception as exc:
            logger.error("Error getting course %s: %s", course_id, exc)
            raise DatabaseError(
                "Could not retrieve course.",
                code="course_get_failed",
            ) from exc

    def deactivate_course(
        self,
        actor_user_id: str,
        course_id: str,
    ) -> None:
        """Archive a course for its owner or an administrator."""
        course = self.get_course(course_id)
        if not course:
            raise NotFoundError(f"Unknown course: {course_id}", code="course_not_found")
        self.update_course(
            actor_user_id=actor_user_id,
            course_id=course_id,
            title=course["title"],
            description=course.get("description") or "",
            owner_user_id=course.get("owner_user_id"),
            status="archived",
        )

    def delete_course(
        self,
        actor_user_id: str,
        course_id: str,
    ) -> None:
        """Permanently delete an archived course with no student evidence.

        This is intentionally stricter than archive: submissions, grades,
        conversations, diagnostic reports, and course materials block deletion.
        The operation never falls back to deactivating or deleting production
        data automatically.
        """
        course = self.get_course(course_id)
        if not course:
            raise NotFoundError(f"Unknown course: {course_id}", code="course_not_found")
        if course.get("status") != "archived":
            raise ValidationError(
                "Archive the course before permanent deletion.",
                code="course_delete_requires_archive",
            )

        actor = self._auth_service.get_user_by_id(actor_user_id)
        if not actor:
            raise AuthorizationError("Actor user not found.", code="actor_not_found")
        if actor["role"] == "teacher":
            if course.get("owner_user_id") != actor_user_id:
                raise AuthorizationError(
                    "Teachers can only delete courses they own.",
                    code="teacher_not_owner",
                )
        elif actor["role"] != "administrator":
            raise AuthorizationError(
                "Only administrators and teachers can delete courses.",
                code="unauthorized_role",
            )

        conn = connect(self.db_path)
        try:
            tables = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            blocking_tables = [
                ("student_submissions", "student submissions"),
                ("instructor_final_grades", "final grades"),
                ("student_diagnostic_reports", "diagnostic reports"),
                ("student_concept_reviews", "concept review decisions"),
                ("conversations", "student conversations"),
                ("course_materials", "course materials"),
            ]
            for table_name, label in blocking_tables:
                if table_name not in tables:
                    continue
                if table_name == "instructor_final_grades":
                    count = conn.execute(
                        """SELECT COUNT(*) FROM instructor_final_grades g
                           JOIN student_submissions s
                             ON s.submission_id = g.submission_id
                           JOIN assignments a
                             ON a.assignment_id = s.assignment_id
                           WHERE a.course_id = ?""",
                        (course_id,),
                    ).fetchone()[0]
                elif table_name == "student_submissions":
                    count = conn.execute(
                        """SELECT COUNT(*) FROM student_submissions s
                           JOIN assignments a
                             ON a.assignment_id = s.assignment_id
                           WHERE a.course_id = ?""",
                        (course_id,),
                    ).fetchone()[0]
                elif table_name == "conversations":
                    count = conn.execute(
                        "SELECT COUNT(*) FROM conversations WHERE course_id = ?",
                        (course_id,),
                    ).fetchone()[0]
                elif table_name == "student_diagnostic_reports":
                    count = conn.execute(
                        "SELECT COUNT(*) FROM student_diagnostic_reports WHERE course_id = ?",
                        (course_id,),
                    ).fetchone()[0]
                elif table_name == "student_concept_reviews":
                    count = conn.execute(
                        "SELECT COUNT(*) FROM student_concept_reviews WHERE course_id = ?",
                        (course_id,),
                    ).fetchone()[0]
                else:
                    count = conn.execute(
                        "SELECT COUNT(*) FROM course_materials WHERE course_id = ?",
                        (course_id,),
                    ).fetchone()[0]
                if count:
                    raise ValidationError(
                        f"Cannot delete the course because it contains {label}. "
                        "Keep it archived or remove those records first.",
                        code="course_delete_blocked",
                    )

            conn.execute("BEGIN IMMEDIATE")
            for table_name, column in (
                ("course_ai_prompts", "course_id"),
                ("course_units", "course_id"),
                ("course_lessons", "course_id"),
                ("course_material_links", "course_id"),
                ("course_concepts", "course_id"),
                ("course_concept_criteria", "course_id"),
                ("course_enrollments", "course_id"),
                ("assignments", "course_id"),
            ):
                if table_name in tables:
                    if table_name == "course_concept_criteria":
                        conn.execute(
                            "DELETE FROM course_concept_criteria "
                            "WHERE course_id = ?",
                            (course_id,),
                        )
                    else:
                        conn.execute(
                            f"DELETE FROM {table_name} WHERE {column} = ?",
                            (course_id,),
                        )
            cursor = conn.execute(
                "DELETE FROM courses WHERE course_id = ?",
                (course_id,),
            )
            if cursor.rowcount != 1:
                raise NotFoundError("Unknown course.", code="course_not_found")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def reactivate_course(
        self,
        actor_user_id: str,
        course_id: str,
    ) -> None:
        """Reactivate an archived course for its owner or an administrator."""
        course = self.get_course(course_id)
        if not course:
            raise NotFoundError(f"Unknown course: {course_id}", code="course_not_found")
        self.update_course(
            actor_user_id=actor_user_id,
            course_id=course_id,
            title=course["title"],
            description=course.get("description") or "",
            owner_user_id=course.get("owner_user_id"),
            status="active",
        )

    # ------------------------------------------------------------------
    # Enrollment
    # ------------------------------------------------------------------

    def enroll_student(
        self,
        actor_user_id: str,
        student_id: str,
        course_id: str,
    ) -> bool:
        """Enroll a student in a course.

        Administrators can enroll any active student. Teachers can enroll
        students in courses they own. The student must be active and the
        course must exist. Duplicate enrollments are ignored (idempotent).

        Args:
            actor_user_id: ID of the user performing the enrollment.
            student_id: ID of the student to enroll.
            course_id: ID of the course.

        Returns:
            True if the student was newly enrolled, False if already enrolled.

        Raises:
            AuthorizationError: If the actor is not authorized.
            ValidationError: If the student or course is invalid.
            DatabaseError: If the database operation fails.
        """
        self._verify_course_exists(course_id)
        self._verify_student_active(student_id)

        # Authorization: admin can enroll in any course; teacher only in owned courses
        actor = self._auth_service.get_user_by_id(actor_user_id)
        if not actor:
            raise AuthorizationError(
                "Actor user not found.",
                code="actor_not_found",
            )
        if actor["role"] == "administrator":
            try:
                return self._admin_service.enroll_student(
                    actor_user_id=actor_user_id,
                    student_id=student_id,
                    course_id=course_id,
                )
            except PermissionError as exc:
                raise AuthorizationError(str(exc), code="admin_required") from exc
            except ValueError as exc:
                raise ValidationError(str(exc), code="validation_failed") from exc
            except Exception as exc:
                logger.error(
                    "Error enrolling student %s in course %s: %s",
                    student_id, course_id, exc,
                )
                raise DatabaseError("Enrollment failed.", code="enrollment_failed") from exc
        elif actor["role"] == "teacher":
            if not self.teacher_owns_course(actor_user_id, course_id):
                raise AuthorizationError(
                    "Teachers can only enroll students in courses they own.",
                    code="teacher_not_owner",
                )
            return self._auth_service.enroll_student_in_course(student_id, course_id)
        else:
            raise AuthorizationError(
                "Only administrators and teachers can enroll students.",
                code="unauthorized_role",
            )

    def remove_student(
        self,
        actor_user_id: str,
        student_id: str,
        course_id: str,
    ) -> bool:
        """Remove a student's enrollment from a course.

        Authorization rules match enroll_student.

        Args:
            actor_user_id: ID of the user performing the removal.
            student_id: ID of the student to remove.
            course_id: ID of the course.

        Returns:
            True if the enrollment was removed, False if not enrolled.

        Raises:
            AuthorizationError: If the actor is not authorized.
            DatabaseError: If the database operation fails.
        """
        self._verify_course_exists(course_id)

        actor = self._auth_service.get_user_by_id(actor_user_id)
        if not actor:
            raise AuthorizationError(
                "Actor user not found.",
                code="actor_not_found",
            )
        if actor["role"] == "administrator":
            try:
                return self._admin_service.remove_student(
                    actor_user_id=actor_user_id,
                    student_id=student_id,
                    course_id=course_id,
                )
            except PermissionError as exc:
                raise AuthorizationError(str(exc), code="admin_required") from exc
            except Exception as exc:
                logger.error(
                    "Error removing student %s from course %s: %s",
                    student_id, course_id, exc,
                )
                raise DatabaseError(
                    "Could not remove enrollment.", code="unenrollment_failed"
                ) from exc
        elif actor["role"] == "teacher":
            if not self.teacher_owns_course(actor_user_id, course_id):
                raise AuthorizationError(
                    "Teachers can only remove students from courses they own.",
                    code="teacher_not_owner",
                )
            return self._auth_service.remove_student_from_course(student_id, course_id)
        else:
            raise AuthorizationError(
                "Only administrators and teachers can remove students.",
                code="unauthorized_role",
            )

    # ------------------------------------------------------------------
    # Access checks
    # ------------------------------------------------------------------

    def has_course_access(self, user_id: str, course_id: str) -> bool:
        """Check whether a user has access to a course.

        Students: must be enrolled in an active/published course.
        Teachers: access if they own the course.
        Administrators: access to all courses.

        Args:
            user_id: ID of the user.
            course_id: ID of the course.

        Returns:
            True if the user has access, False otherwise.
        """
        try:
            user = self._auth_service.get_user_by_id(user_id)
            if not user:
                return False
            if user["role"] == "administrator":
                return self.get_course(course_id) is not None
            if user["role"] == "teacher":
                return self.teacher_owns_course(user_id, course_id)
            # Student: must be enrolled and course must be active/published
            return self._auth_service.has_course_access(user_id, course_id)
        except Exception:
            return False

    def teacher_owns_course(self, teacher_id: str, course_id: str) -> bool:
        """Check whether a teacher owns a course."""
        try:
            course = self.get_course(course_id)
            if not course:
                return False
            return course.get("owner_user_id") == teacher_id
        except Exception:
            return False

    def get_student_courses(self, user_id: str) -> List[Dict[str, Any]]:
        """Return courses a student is enrolled in."""
        try:
            return self._auth_service.list_student_courses(user_id) if hasattr(
                self._auth_service, "list_student_courses"
            ) else self._get_student_courses_direct(user_id)
        except Exception as exc:
            logger.error("Error getting student courses for %s: %s", user_id, exc)
            raise DatabaseError(
                "Could not retrieve student courses.",
                code="course_list_failed",
            ) from exc

    def _get_student_courses_direct(self, user_id: str) -> List[Dict[str, Any]]:
        """Fallback: list student courses directly from the database."""
        with connect(self.db_path) as conn:
            user = conn.execute(
                "SELECT role, status FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if not user or user["role"] != "student" or user["status"] != "active":
                return []
            rows = conn.execute(
                """SELECT c.* FROM courses c
                   JOIN course_enrollments e ON e.course_id = c.course_id
                   WHERE e.user_id = ? AND c.status IN ('active', 'published')
                   ORDER BY c.title""",
                (user_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_course_students(self, course_id: str) -> List[Dict[str, Any]]:
        """Return students enrolled in a course."""
        try:
            with connect(self.db_path) as conn:
                rows = conn.execute(
                    """SELECT u.id, u.username, u.display_name, u.status,
                              ce.enrolled_at
                       FROM course_enrollments ce
                       JOIN users u ON u.id = ce.user_id
                       WHERE ce.course_id = ? AND u.role = 'student'
                       ORDER BY u.display_name, u.username""",
                    (course_id,),
                ).fetchall()
                return [dict(row) for row in rows]
        except Exception as exc:
            logger.error("Error getting students for course %s: %s", course_id, exc)
            raise DatabaseError(
                "Could not retrieve course students.",
                code="course_students_failed",
            ) from exc

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _verify_course_exists(self, course_id: str) -> None:
        if not self.get_course(course_id):
            raise NotFoundError(f"Unknown course: {course_id}", code="course_not_found")

    def _verify_student_active(self, student_id: str) -> None:
        user = self._auth_service.get_user_by_id(student_id)
        if not user or user["role"] != "student" or user["status"] != "active":
            raise ValidationError(
                "Only active student accounts can be enrolled.",
                code="invalid_student",
            )
