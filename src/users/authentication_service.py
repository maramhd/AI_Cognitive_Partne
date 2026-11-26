"""Authentication service for the AI Cognitive Partner V2.

Wraps the existing function-based user management in
``src.security.user_manager`` with a service-oriented interface.

Responsibilities:
  - User authentication (verify credentials)
  - Student registration (never creates administrators)
  - User lookup by ID or username
  - User listing and status management
  - Student enrollment and course access checks
  - Administrator bootstrap (secure, one-time)

All database operations go through a single connection factory from
``src.core.database`` for consistent connection configuration.
"""

import logging
import sqlite3
from typing import Any, Dict, List, Optional

from src.core.database import connect, demo_db_path, production_db_path
from src.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    DatabaseError,
    NotFoundError,
    ValidationError,
)
from src.security.user_manager import (
    ALLOWED_USER_ROLES,
    authenticate_user,
    bootstrap_administrator,
    create_user,
    deactivate_user,
    get_administrators,
    get_user_by_id,
    get_user_by_username,
    activate_user,
    enroll_student,
    get_student_courses,
    get_course_students,
    has_course_access,
    list_users,
    remove_enrollment,
    reset_password,
    set_user_status,
    update_user,
)

logger = logging.getLogger(__name__)


class AuthenticationService:
    """Service for authentication, authorization, and user management.

    Args:
        db_path: Path to the SQLite database. If not provided, resolves
            based on demo mode (caller must pass the correct path).
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or production_db_path()

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def authenticate(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """Verify username/password and return the user record on success.

        Returns ``None`` if credentials are invalid or the user is inactive.
        Never raises on invalid credentials — returns ``None`` instead.
        """
        try:
            return authenticate_user(self.db_path, username, password)
        except Exception as exc:
            logger.error("Authentication error for user %s: %s", username, exc)
            raise AuthenticationError(
                "Authentication service error.",
                code="auth_service_error",
            ) from exc

    def register_student(
        self,
        username: str,
        password: str,
        display_name: Optional[str] = None,
    ) -> str:
        """Register a new student user.

        Raises:
            ValidationError: If username or password is invalid, or if the
                username already exists.
        """
        try:
            return create_user(
                self.db_path,
                username=username,
                password=password,
                role="student",
                display_name=display_name,
            )
        except (ValueError, sqlite3.IntegrityError) as exc:
            raise ValidationError(str(exc), code="validation_failed") from exc
        except Exception as exc:
            logger.error("Registration error for user %s: %s", username, exc)
            raise DatabaseError(
                "Registration failed.",
                code="registration_failed",
            ) from exc

    # ------------------------------------------------------------------
    # User lookup
    # ------------------------------------------------------------------

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Return a user record by ID, or ``None`` if not found."""
        try:
            return get_user_by_id(self.db_path, user_id)
        except Exception as exc:
            logger.error("Error looking up user %s: %s", user_id, exc)
            raise DatabaseError(
                "Could not retrieve user.",
                code="user_lookup_failed",
            ) from exc

    def get_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        """Return a user record by username, or ``None`` if not found."""
        try:
            return get_user_by_username(self.db_path, username)
        except Exception as exc:
            logger.error("Error looking up user %s: %s", username, exc)
            raise DatabaseError(
                "Could not retrieve user.",
                code="user_lookup_failed",
            ) from exc

    def list_users(
        self,
        include_inactive: bool = True,
        role: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List users, optionally filtered by role and status."""
        try:
            return list_users(
                self.db_path,
                include_inactive=include_inactive,
                role=role,
            )
        except Exception as exc:
            logger.error("Error listing users: %s", exc)
            raise DatabaseError(
                "Could not list users.",
                code="user_list_failed",
            ) from exc

    # ------------------------------------------------------------------
    # User management
    # ------------------------------------------------------------------

    def update_user(self, user_id: str, **fields: Any) -> bool:
        """Update user fields. Raises ValidationError on invalid fields."""
        try:
            return update_user(self.db_path, user_id, **fields)
        except ValueError as exc:
            raise ValidationError(str(exc), code="validation_failed") from exc
        except Exception as exc:
            logger.error("Error updating user %s: %s", user_id, exc)
            raise DatabaseError(
                "Could not update user.",
                code="user_update_failed",
            ) from exc

    def set_user_status(self, user_id: str, status: str) -> bool:
        """Set a user's status to 'active' or 'inactive'."""
        if status not in {"active", "inactive"}:
            raise ValidationError(
                f"Unsupported status: {status}",
                code="invalid_status",
            )
        try:
            return set_user_status(self.db_path, user_id, status)
        except Exception as exc:
            logger.error("Error setting status for user %s: %s", user_id, exc)
            raise DatabaseError(
                "Could not update user status.",
                code="user_status_failed",
            ) from exc

    def activate_user(self, user_id: str) -> bool:
        """Activate a user account."""
        return self.set_user_status(user_id, "active")

    def deactivate_user(self, user_id: str) -> bool:
        """Deactivate a user account."""
        return self.set_user_status(user_id, "inactive")

    def reset_password(self, user_id: str, new_password: str) -> bool:
        """Reset a user's password. Must be at least 8 characters."""
        if not new_password or len(new_password) < 8:
            raise ValidationError(
                "Password must be at least 8 characters long.",
                code="invalid_password",
            )
        try:
            return reset_password(self.db_path, user_id, new_password)
        except Exception as exc:
            logger.error("Error resetting password for user %s: %s", user_id, exc)
            raise DatabaseError(
                "Could not reset password.",
                code="password_reset_failed",
            ) from exc

    # ------------------------------------------------------------------
    # Enrollment and course access
    # ------------------------------------------------------------------

    def enroll_student_in_course(self, user_id: str, course_id: str) -> bool:
        """Enroll a student in a course. Returns True if newly enrolled."""
        try:
            return enroll_student(self.db_path, user_id, course_id)
        except ValueError as exc:
            raise ValidationError(str(exc), code="validation_failed") from exc
        except Exception as exc:
            logger.error(
                "Error enrolling user %s in course %s: %s",
                user_id, course_id, exc,
            )
            raise DatabaseError(
                "Enrollment failed.",
                code="enrollment_failed",
            ) from exc

    def remove_student_from_course(self, user_id: str, course_id: str) -> bool:
        """Remove a student's enrollment from a course."""
        try:
            return remove_enrollment(self.db_path, user_id, course_id)
        except Exception as exc:
            logger.error(
                "Error removing user %s from course %s: %s",
                user_id, course_id, exc,
            )
            raise DatabaseError(
                "Could not remove enrollment.",
                code="unenrollment_failed",
            ) from exc

    def get_student_courses(self, user_id: str) -> List[str]:
        """Return the list of course IDs a student is enrolled in."""
        try:
            return get_student_courses(self.db_path, user_id)
        except Exception as exc:
            logger.error("Error getting courses for user %s: %s", user_id, exc)
            raise DatabaseError(
                "Could not retrieve student courses.",
                code="course_list_failed",
            ) from exc

    def get_course_students(self, course_id: str) -> List[str]:
        """Return the list of student user IDs enrolled in a course."""
        try:
            return get_course_students(self.db_path, course_id)
        except Exception as exc:
            logger.error("Error getting students for course %s: %s", course_id, exc)
            raise DatabaseError(
                "Could not retrieve course students.",
                code="course_students_failed",
            ) from exc

    def has_course_access(self, user_id: str, course_id: str) -> bool:
        """Check whether a user has access to a course."""
        try:
            return has_course_access(self.db_path, user_id, course_id)
        except Exception as exc:
            logger.error(
                "Error checking course access for user %s, course %s: %s",
                user_id, course_id, exc,
            )
            return False

    # ------------------------------------------------------------------
    # Administrator bootstrap
    # ------------------------------------------------------------------

    def bootstrap_administrator(
        self,
        username: str,
        password: str,
        display_name: Optional[str] = None,
    ) -> str:
        """Securely bootstrap the initial administrator.

        Raises:
            RuntimeError: If an administrator already exists.
            ValidationError: If credentials are invalid.
        """
        try:
            return bootstrap_administrator(
                self.db_path,
                username=username,
                password=password,
                display_name=display_name,
            )
        except ValueError as exc:
            raise ValidationError(str(exc), code="validation_failed") from exc
        except RuntimeError as exc:
            raise AuthorizationError(str(exc), code="admin_already_exists") from exc
        except Exception as exc:
            logger.error("Administrator bootstrap error: %s", exc)
            raise DatabaseError(
                "Administrator bootstrap failed.",
                code="admin_bootstrap_failed",
            ) from exc

    def list_administrators(self) -> List[Dict[str, Any]]:
        """Return all active administrator users."""
        try:
            return get_administrators(self.db_path)
        except Exception as exc:
            logger.error("Error listing administrators: %s", exc)
            raise DatabaseError(
                "Could not list administrators.",
                code="admin_list_failed",
            ) from exc

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def is_valid_role(self, role: str) -> bool:
        """Return True if the role is a supported user role."""
        return role in ALLOWED_USER_ROLES
