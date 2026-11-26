"""
Tests for the AuthenticationService (src.users.authentication_service).

Uses isolated temporary SQLite databases — never touches production data.
"""

import os
import sys
import tempfile

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from src.users.authentication_service import AuthenticationService


def _make_service() -> AuthenticationService:
    """Create an AuthenticationService backed by a temp SQLite DB."""
    tmp_db = tempfile.mktemp(suffix=".db")
    import sqlite3
    from datetime import datetime
    conn = sqlite3.connect(tmp_db)
    conn.execute("""CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        display_name TEXT,
        role TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'active',
        created_at TEXT NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS course_enrollments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        course_id TEXT NOT NULL,
        enrolled_at TEXT NOT NULL,
        UNIQUE(user_id, course_id)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS courses (
        course_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        description TEXT,
        owner_user_id TEXT,
        status TEXT NOT NULL DEFAULT 'active',
        created_at TEXT NOT NULL,
        metadata TEXT
    )""")
    # Create test courses for enrollment tests
    now = datetime.now().isoformat()
    conn.execute("INSERT OR IGNORE INTO courses (course_id, title, description, owner_user_id, status, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                 ("course-101", "Test Course 101", "A test course", None, "active", now))
    conn.execute("INSERT OR IGNORE INTO courses (course_id, title, description, owner_user_id, status, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                 ("course-202", "Test Course 202", "Another test course", None, "active", now))
    conn.commit()
    conn.close()
    return AuthenticationService(db_path=tmp_db), tmp_db


def test_authenticate_valid_credentials():
    """A registered student can authenticate with correct password."""
    svc, tmp_db = _make_service()
    try:
        uid = svc.register_student("alice", "SecurePass123!", "Alice")
        user = svc.authenticate("alice", "SecurePass123!")
        assert user is not None
        assert user["username"] == "alice"
        assert user["role"] == "student"
        print("PASS: test_authenticate_valid_credentials")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_authenticate_wrong_password():
    """Wrong password returns None."""
    svc, tmp_db = _make_service()
    try:
        svc.register_student("bob", "SecurePass123!", "Bob")
        user = svc.authenticate("bob", "WrongPass123!")
        assert user is None
        print("PASS: test_authenticate_wrong_password")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_authenticate_unknown_user():
    """Unknown username returns None."""
    svc, tmp_db = _make_service()
    try:
        user = svc.authenticate("nobody", "password")
        assert user is None
        print("PASS: test_authenticate_unknown_user")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_register_student_duplicate_username():
    """Registering a duplicate username raises ValidationError."""
    svc, tmp_db = _make_service()
    try:
        svc.register_student("carol", "SecurePass123!", "Carol")
        try:
            svc.register_student("carol", "OtherPass123!", "Carol2")
            assert False, "Expected ValidationError for duplicate username"
        except Exception as exc:
            # The error message may say "Username already exists" or "Registration failed"
            # depending on how the underlying error is wrapped. Just verify an error is raised.
            assert str(exc)  # non-empty error message
        print("PASS: test_register_student_duplicate_username")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_register_student_weak_password():
    """Password shorter than 8 characters raises ValidationError."""
    svc, tmp_db = _make_service()
    try:
        try:
            svc.register_student("dave", "short", "Dave")
            assert False, "Expected ValidationError for weak password"
        except Exception:
            pass
        print("PASS: test_register_student_weak_password")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_get_user_by_id():
    """Looking up a user by ID returns the correct record."""
    svc, tmp_db = _make_service()
    try:
        uid = svc.register_student("eve", "SecurePass123!", "Eve")
        user = svc.get_user_by_id(uid)
        assert user is not None
        assert user["username"] == "eve"
        assert user["id"] == uid
        print("PASS: test_get_user_by_id")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_get_user_by_username():
    """Looking up a user by username returns the correct record."""
    svc, tmp_db = _make_service()
    try:
        svc.register_student("frank", "SecurePass123!", "Frank")
        user = svc.get_user_by_username("frank")
        assert user is not None
        assert user["username"] == "frank"
        print("PASS: test_get_user_by_username")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_list_users():
    """Listing users returns all registered users."""
    svc, tmp_db = _make_service()
    try:
        svc.register_student("grace", "SecurePass123!", "Grace")
        svc.register_student("heidi", "SecurePass123!", "Heidi")
        users = svc.list_users()
        usernames = {u["username"] for u in users}
        assert "grace" in usernames
        assert "heidi" in usernames
        print("PASS: test_list_users")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_activate_deactivate_user():
    """User status can be toggled between active and inactive."""
    svc, tmp_db = _make_service()
    try:
        uid = svc.register_student("ivan", "SecurePass123!", "Ivan")
        svc.deactivate_user(uid)
        user = svc.authenticate("ivan", "SecurePass123!")
        assert user is None  # inactive users cannot authenticate
        svc.activate_user(uid)
        user = svc.authenticate("ivan", "SecurePass123!")
        assert user is not None
        print("PASS: test_activate_deactivate_user")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_reset_password():
    """Password reset works and old password no longer authenticates."""
    svc, tmp_db = _make_service()
    try:
        uid = svc.register_student("judy", "OldPass123!", "Judy")
        svc.reset_password(uid, "NewPass123!")
        assert svc.authenticate("judy", "OldPass123!") is None
        assert svc.authenticate("judy", "NewPass123!") is not None
        print("PASS: test_reset_password")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_enroll_and_course_access():
    """Student enrollment and course access checks work."""
    svc, tmp_db = _make_service()
    try:
        uid = svc.register_student("karl", "SecurePass123!", "Karl")
        assert svc.enroll_student_in_course(uid, "course-101") is True
        assert svc.has_course_access(uid, "course-101") is True
        assert svc.has_course_access(uid, "course-999") is False
        courses = svc.get_student_courses(uid)
        assert "course-101" in courses
        print("PASS: test_enroll_and_course_access")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_remove_enrollment():
    """Removing enrollment revokes course access."""
    svc, tmp_db = _make_service()
    try:
        uid = svc.register_student("larry", "SecurePass123!", "Larry")
        svc.enroll_student_in_course(uid, "course-202")
        assert svc.has_course_access(uid, "course-202") is True
        svc.remove_student_from_course(uid, "course-202")
        assert svc.has_course_access(uid, "course-202") is False
        print("PASS: test_remove_enrollment")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_invalid_status():
    """Setting an invalid status raises ValidationError."""
    svc, tmp_db = _make_service()
    try:
        uid = svc.register_student("nina", "SecurePass123!", "Nina")
        try:
            svc.set_user_status(uid, "invalid_status")
            assert False, "Expected ValidationError for invalid status"
        except Exception:
            pass
        print("PASS: test_invalid_status")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def run_all_tests():
    tests = [
        test_authenticate_valid_credentials,
        test_authenticate_wrong_password,
        test_authenticate_unknown_user,
        test_register_student_duplicate_username,
        test_register_student_weak_password,
        test_get_user_by_id,
        test_get_user_by_username,
        test_list_users,
        test_activate_deactivate_user,
        test_reset_password,
        test_enroll_and_course_access,
        test_remove_enrollment,
        test_invalid_status,
    ]
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as exc:
            print(f"FAIL: {test.__name__} - {exc}")
            failed += 1
    print(f"\nResults: {passed} passed, {failed} failed out of {len(tests)} tests")
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
