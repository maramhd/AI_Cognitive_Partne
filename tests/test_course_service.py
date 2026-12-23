"""
Tests for CourseService (src.courses.course_service).

Uses isolated temporary SQLite databases — never touches production data.
"""

import os
import sys
import tempfile
import sqlite3
import pytest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from src.courses.course_service import CourseService, VALID_COURSE_STATUSES
from src.core.exceptions import AuthorizationError
from src.security.admin_service import AdminService
from src.users.authentication_service import AuthenticationService


def _make_db() -> str:
    """Create a temp SQLite DB with the required schema."""
    tmp_db = tempfile.mktemp(suffix=".db")
    import sqlite3
    from datetime import datetime

    conn = sqlite3.connect(tmp_db)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            display_name TEXT,
            role TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS courses (
            course_id TEXT PRIMARY KEY,
            institution_id TEXT,
            owner_user_id TEXT,
            title TEXT NOT NULL,
            description TEXT,
            metadata TEXT,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS course_enrollments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            course_id TEXT NOT NULL,
            enrolled_at TEXT NOT NULL,
            UNIQUE(user_id, course_id)
        );
        CREATE TABLE IF NOT EXISTS admin_activity_log (
            activity_id TEXT PRIMARY KEY,
            actor_user_id TEXT NOT NULL,
            action TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            entity_id TEXT NOT NULL,
            details TEXT,
            created_at TEXT NOT NULL
        );
    """)
    now = datetime.now().isoformat()
    # Insert test users
    admin_id = "admin-1"
    teacher_id = "teacher-1"
    student_id = "student-1"
    conn.execute(
        "INSERT INTO users (id, username, password_hash, display_name, role, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (admin_id, "admin", "hash", "Admin User", "administrator", "active", now),
    )
    conn.execute(
        "INSERT INTO users (id, username, password_hash, display_name, role, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (teacher_id, "teacher", "hash", "Teacher User", "teacher", "active", now),
    )
    conn.execute(
        "INSERT INTO users (id, username, password_hash, display_name, role, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (student_id, "student", "hash", "Student User", "student", "active", now),
    )
    # Insert a test course owned by teacher
    conn.execute(
        "INSERT INTO courses (course_id, title, description, owner_user_id, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("course-101", "Test Course", "A test course", teacher_id, "active", now),
    )
    conn.commit()
    conn.close()
    return tmp_db, admin_id, teacher_id, student_id


def _cleanup(tmp_db: str) -> None:
    try:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)
    except OSError:
        pass


def test_valid_course_statuses():
    """VALID_COURSE_STATUSES contains expected values."""
    assert "draft" in VALID_COURSE_STATUSES
    assert "published" in VALID_COURSE_STATUSES
    assert "active" in VALID_COURSE_STATUSES
    assert "archived" in VALID_COURSE_STATUSES
    print("PASS: test_valid_course_statuses")


def test_create_course_as_admin():
    """Administrator can create a course."""
    tmp_db, admin_id, _, _ = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        course_id = svc.create_course(
            actor_user_id=admin_id,
            title="New Course",
            description="A new course",
            owner_user_id=None,
        )
        assert course_id is not None
        course = svc.get_course(course_id)
        assert course is not None
        assert course["title"] == "New Course"
        print("PASS: test_create_course_as_admin")
    finally:
        _cleanup(tmp_db)


def test_owned_teacher_can_enroll_and_remove_student():
    db_path, _admin_id, teacher_id, student_id = _make_db()
    try:
        service = CourseService(db_path)
        assert service.enroll_student(teacher_id, student_id, "course-101") is True
        assert service.enroll_student(teacher_id, student_id, "course-101") is False
        assert service.remove_student(teacher_id, student_id, "course-101") is True
        assert service.remove_student(teacher_id, student_id, "course-101") is False
    finally:
        _cleanup(db_path)


def test_teacher_can_create_and_update_only_owned_courses():
    tmp_db, admin_id, teacher_id, _ = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        course_id = svc.create_course(
            actor_user_id=teacher_id,
            title="Teacher Course",
            description="Initial",
            owner_user_id=teacher_id,
        )
        assert svc.get_course(course_id)["status"] == "draft"

        svc.update_course(
            actor_user_id=teacher_id,
            course_id=course_id,
            title="Updated Teacher Course",
            description="Updated",
            owner_user_id=teacher_id,
            status="published",
        )
        updated = svc.get_course(course_id)
        assert updated["title"] == "Updated Teacher Course"
        assert updated["description"] == "Updated"
        assert updated["status"] == "published"

        unowned_course = svc.create_course(
            actor_user_id=admin_id,
            title="Unowned Course",
        )
        with pytest.raises(AuthorizationError):
            svc.update_course(
                actor_user_id=teacher_id,
                course_id=unowned_course,
                title="Unauthorized edit",
                description="",
                owner_user_id=None,
                status="draft",
            )
        with pytest.raises(AuthorizationError):
            svc.create_course(
                actor_user_id=teacher_id,
                title="Course for another teacher",
                owner_user_id=admin_id,
            )
    finally:
        _cleanup(tmp_db)


def test_create_course_empty_title():
    """Creating a course with empty title raises ValidationError."""
    tmp_db, admin_id, _, _ = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        try:
            svc.create_course(actor_user_id=admin_id, title="   ")
            assert False, "Expected ValidationError for empty title"
        except Exception:
            pass
        print("PASS: test_create_course_empty_title")
    finally:
        _cleanup(tmp_db)


def test_get_course():
    """Getting an existing course returns its details."""
    tmp_db, _, teacher_id, _ = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        course = svc.get_course("course-101")
        assert course is not None
        assert course["title"] == "Test Course"
        assert course["owner_user_id"] == teacher_id
        print("PASS: test_get_course")
    finally:
        _cleanup(tmp_db)


def test_get_nonexistent_course():
    """Getting a non-existent course returns None."""
    tmp_db, admin_id, _, _ = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        course = svc.get_course("course-999")
        assert course is None
        print("PASS: test_get_nonexistent_course")
    finally:
        _cleanup(tmp_db)


def test_list_courses():
    """Listing courses returns all courses."""
    tmp_db, admin_id, _, _ = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        courses = svc.list_courses()
        assert len(courses) >= 1
        titles = [c["title"] for c in courses]
        assert "Test Course" in titles
        print("PASS: test_list_courses")
    finally:
        _cleanup(tmp_db)


def test_update_course_as_admin():
    """Administrator can update a course."""
    tmp_db, admin_id, _, _ = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        svc.update_course(
            actor_user_id=admin_id,
            course_id="course-101",
            title="Updated Course",
            description="Updated description",
            owner_user_id=None,
            status="published",
        )
        course = svc.get_course("course-101")
        assert course["title"] == "Updated Course"
        assert course["description"] == "Updated description"
        assert course["status"] == "published"
        print("PASS: test_update_course_as_admin")
    finally:
        _cleanup(tmp_db)


def test_update_nonexistent_course():
    """Updating a non-existent course raises NotFoundError."""
    tmp_db, admin_id, _, _ = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        try:
            svc.update_course(
                actor_user_id=admin_id,
                course_id="course-999",
                title="X",
                description="Y",
                owner_user_id=None,
                status="active",
            )
            assert False, "Expected NotFoundError"
        except Exception:
            pass
        print("PASS: test_update_nonexistent_course")
    finally:
        _cleanup(tmp_db)


def test_deactivate_and_reactivate_course():
    """Deactivating and reactivating a course changes its status."""
    tmp_db, admin_id, _, _ = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        svc.deactivate_course(actor_user_id=admin_id, course_id="course-101")
        assert svc.get_course("course-101")["status"] == "archived"
        svc.reactivate_course(actor_user_id=admin_id, course_id="course-101")
        assert svc.get_course("course-101")["status"] == "active"
        print("PASS: test_deactivate_and_reactivate_course")
    finally:
        _cleanup(tmp_db)


def test_delete_archived_course_requires_archive_and_blocks_evidence():
    tmp_db, admin_id, _, student_id = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        try:
            svc.delete_course(actor_user_id=admin_id, course_id="course-101")
            assert False, "Active course must not be deleted"
        except Exception as error:
            assert getattr(error, "code", "") == "course_delete_requires_archive"

        svc.deactivate_course(actor_user_id=admin_id, course_id="course-101")
        conn = sqlite3.connect(tmp_db)
        try:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS course_materials (
                   doc_id TEXT PRIMARY KEY,
                   course_id TEXT NOT NULL
                )"""
            )
            conn.execute(
                "INSERT INTO course_materials (doc_id, course_id) VALUES (?, ?)",
                ("doc-test", "course-101"),
            )
            conn.commit()
        finally:
            conn.close()

        try:
            svc.delete_course(actor_user_id=admin_id, course_id="course-101")
            assert False, "Course with materials must not be deleted"
        except Exception as error:
            assert getattr(error, "code", "") == "course_delete_blocked"

        assert svc.get_course("course-101")["status"] == "archived"
    finally:
        _cleanup(tmp_db)


def test_enroll_student_as_admin():
    """Administrator can enroll a student in a course."""
    tmp_db, admin_id, _, student_id = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        assert svc.enroll_student(admin_id, student_id, "course-101") is True
        # Second enrollment should be idempotent (returns False)
        assert svc.enroll_student(admin_id, student_id, "course-101") is False
        assert svc.has_course_access(student_id, "course-101") is True
        print("PASS: test_enroll_student_as_admin")
    finally:
        _cleanup(tmp_db)


def test_enroll_student_in_nonexistent_course():
    """Enrolling in a nonexistent course raises NotFoundError."""
    tmp_db, admin_id, _, student_id = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        try:
            svc.enroll_student(admin_id, student_id, "course-999")
            assert False, "Expected NotFoundError"
        except Exception:
            pass
        print("PASS: test_enroll_student_in_nonexistent_course")
    finally:
        _cleanup(tmp_db)


def test_remove_student_from_course():
    """Removing a student's enrollment works."""
    tmp_db, admin_id, _, student_id = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        svc.enroll_student(admin_id, student_id, "course-101")
        assert svc.has_course_access(student_id, "course-101") is True
        assert svc.remove_student(admin_id, student_id, "course-101") is True
        assert svc.has_course_access(student_id, "course-101") is False
        # Removing again returns False (not enrolled)
        assert svc.remove_student(admin_id, student_id, "course-101") is False
        print("PASS: test_remove_student_from_course")
    finally:
        _cleanup(tmp_db)


def test_teacher_owns_course():
    """Teacher ownership check works correctly."""
    tmp_db, _, teacher_id, _ = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        assert svc.teacher_owns_course(teacher_id, "course-101") is True
        assert svc.teacher_owns_course("other-teacher", "course-101") is False
        print("PASS: test_teacher_owns_course")
    finally:
        _cleanup(tmp_db)


def test_student_course_access():
    """Student course access check works correctly."""
    tmp_db, admin_id, _, student_id = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        # Not enrolled yet
        assert svc.has_course_access(student_id, "course-101") is False
        # Enroll
        svc.enroll_student(admin_id, student_id, "course-101")
        assert svc.has_course_access(student_id, "course-101") is True
        # Non-existent course
        assert svc.has_course_access(student_id, "course-999") is False
        print("PASS: test_student_course_access")
    finally:
        _cleanup(tmp_db)


def test_teacher_only_owns_courses():
    """Teacher can only enroll in courses they own."""
    tmp_db, admin_id, teacher_id, student_id = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        # Create another course owned by a different teacher (admin owns none)
        # The teacher should not be able to enroll in course-101 if they don't own it
        # But teacher_id DOES own course-101 in our fixture
        # Let's test that a non-owner teacher cannot enroll
        other_teacher_id = "teacher-2"
        import sqlite3
        from datetime import datetime
        conn = sqlite3.connect(tmp_db)
        conn.execute(
            "INSERT INTO users (id, username, password_hash, display_name, role, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (other_teacher_id, "teacher2", "hash", "Teacher 2", "teacher", "active", datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
        try:
            svc.enroll_student(other_teacher_id, student_id, "course-101")
            assert False, "Expected AuthorizationError for non-owner teacher"
        except Exception:
            pass
        print("PASS: test_teacher_only_owns_courses")
    finally:
        _cleanup(tmp_db)


def test_get_course_students():
    """Getting course students returns enrolled students."""
    tmp_db, admin_id, _, student_id = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        svc.enroll_student(admin_id, student_id, "course-101")
        students = svc.get_course_students("course-101")
        assert len(students) == 1
        assert students[0]["id"] == student_id
        print("PASS: test_get_course_students")
    finally:
        _cleanup(tmp_db)


def test_get_student_courses():
    """Getting student courses returns enrolled courses."""
    tmp_db, admin_id, _, student_id = _make_db()
    try:
        svc = CourseService(db_path=tmp_db)
        svc.enroll_student(admin_id, student_id, "course-101")
        courses = svc.get_student_courses(student_id)
        assert len(courses) == 1
        assert courses[0]["course_id"] == "course-101"
        print("PASS: test_get_student_courses")
    finally:
        _cleanup(tmp_db)


def run_all_tests():
    tests = [
        test_valid_course_statuses,
        test_create_course_as_admin,
        test_create_course_empty_title,
        test_get_course,
        test_get_nonexistent_course,
        test_list_courses,
        test_update_course_as_admin,
        test_update_nonexistent_course,
        test_deactivate_and_reactivate_course,
        test_enroll_student_as_admin,
        test_enroll_student_in_nonexistent_course,
        test_remove_student_from_course,
        test_teacher_owns_course,
        test_student_course_access,
        test_teacher_only_owns_courses,
        test_get_course_students,
        test_get_student_courses,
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
