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

        Only administrators can create courses. The actor must be an
        active administrator. If owner_user_id is provided, it must
        reference an active teacher account.

        Args:
            actor_user_id: ID of the user creating the course (must be admin).
            title: Course title.
            description: Optional course description.
            owner_user_id: Optional ID of the teacher who owns the course.

        Returns:
            The new course ID.

        Raises:
            AuthorizationError: If the actor is not an active administrator.
            ValidationError: If the title is empty or owner is invalid.
            DatabaseError: If the database operation fails.
        """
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

        Only administrators can update courses. Validates that the course
        exists and that the owner (if provided) is an active teacher.

        Args:
            actor_user_id: ID of the user updating the course (must be admin).
            course_id: ID of the course to update.
            title: New course title.
            description: New course description.
            owner_user_id: Optional new owner teacher ID.
            status: New course status (draft, published, active, archived).

        Raises:
            AuthorizationError: If the actor is not an active administrator.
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

        # Verify course exists before delegating
        if not self.get_course(course_id):
            raise NotFoundError(f"Unknown course: {course_id}", code="course_not_found")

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
        """Deactivate (archive) a course. Administrator only."""
        self.update_course(
            actor_user_id=actor_user_id,
            course_id=course_id,
            title=self.get_course(course_id)["title"],
            description=self.get_course(course_id).get("description") or "",
            owner_user_id=self.get_course(course_id).get("owner_user_id"),
            status="archived",
        )

    def reactivate_course(
        self,
        actor_user_id: str,
        course_id: str,
    ) -> None:
        """Reactivate a course. Administrator only."""
        self.update_course(
            actor_user_id=actor_user_id,
            course_id=course_id,
            title=self.get_course(course_id)["title"],
            description=self.get_course(course_id).get("description") or "",
            owner_user_id=self.get_course(course_id).get("owner_user_id"),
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
            pass  # admins can enroll in any course
        elif actor["role"] == "teacher":
            if not self.teacher_owns_course(actor_user_id, course_id):
                raise AuthorizationError(
                    "Teachers can only enroll students in courses they own.",
                    code="teacher_not_owner",
                )
        else:
            raise AuthorizationError(
                "Only administrators and teachers can enroll students.",
                code="unauthorized_role",
            )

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
            raise DatabaseError(
                "Enrollment failed.",
                code="enrollment_failed",
            ) from exc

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
            pass
        elif actor["role"] == "teacher":
            if not self.teacher_owns_course(actor_user_id, course_id):
                raise AuthorizationError(
                    "Teachers can only remove students from courses they own.",
                    code="teacher_not_owner",
                )
        else:
            raise AuthorizationError(
                "Only administrators and teachers can remove students.",
                code="unauthorized_role",
            )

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
                "Could not remove enrollment.",
                code="unenrollment_failed",
            ) from exc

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
