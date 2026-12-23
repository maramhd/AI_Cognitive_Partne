"""
Functional tests for the AI Cognitive Partner Platform.
Tests demo initialization, authentication, and assignment service.
"""

import sys
import os
import hashlib
import pytest
import demo_db_manager

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(_PROJECT_ROOT))

from demo_db_manager import (
    initialize_demo_data,
    reset_demo_data,
    get_demo_credentials,
    verify_demo_isolation,
    DEMO_DB_PATH,
)
from src.security.user_manager import authenticate_user, create_user, get_user_by_username
from src.assignments.assignment_service import AssignmentService


@pytest.fixture(autouse=True)
def isolate_legacy_demo_tests(tmp_path, monkeypatch):
    """Never let legacy demo tests touch the project's retained data/demo."""
    demo_dir = tmp_path / "legacy-demo-test"
    monkeypatch.setattr(demo_db_manager, "DEMO_DATA_DIR", demo_dir)
    monkeypatch.setattr(demo_db_manager, "DEMO_DB_PATH", demo_dir / "local_memory_demo.db")
    monkeypatch.setattr(demo_db_manager, "DEMO_FAISS_PATH", demo_dir / "faiss_index_demo.bin")
    monkeypatch.setattr(sys.modules[__name__], "DEMO_DB_PATH", demo_dir / "local_memory_demo.db")
    result = demo_db_manager.initialize_demo_data()
    assert result["status"] == "success", result["errors"]


def test_demo_initialization():
    """Test that demo initialization is idempotent."""
    print("Test 1: Demo initialization...")
    print(f"  Demo DB path: {DEMO_DB_PATH}")
    result = initialize_demo_data()
    print(f"  Result status: {result['status']}")
    if result["errors"]:
        print(f"  Errors: {result['errors']}")
    assert result["status"] == "success", f"Init failed: {result['errors']}"
    print(f"  Users created: {result['users_created']}")
    print(f"  Courses created: {result['courses_created']}")
    print(f"  Assignments created: {result['assignments_created']}")
    assert "demo_teacher" in result["users_created"], f"demo_teacher not in {result['users_created']}"
    assert "demo_student1" in result["users_created"]
    assert "demo_student2" in result["users_created"]
    print("  PASS: Demo users created")

    # Verify data exists in database (idempotent check)
    import sqlite3
    conn = sqlite3.connect(str(DEMO_DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        # Check users exist
        users = conn.execute("SELECT username FROM users").fetchall()
        usernames = [u["username"] for u in users]
        assert "demo_teacher" in usernames
        assert "demo_student1" in usernames
        assert "demo_student2" in usernames
        print("  PASS: Users verified in database")

        # Check course exists
        courses = conn.execute("SELECT title FROM courses").fetchall()
        course_titles = [c["title"] for c in courses]
        assert "Practical Entrepreneurship" in course_titles
        print("  PASS: Course verified in database")

        # Check assignments exist
        assignments = conn.execute("SELECT title FROM assignments").fetchall()
        asg_titles = [a["title"] for a in assignments]
        assert "Market Analysis" in asg_titles
        assert "Business Model Development" in asg_titles
        print("  PASS: Assignments verified in database")

        # Check enrollments exist
        enrollments = conn.execute("SELECT COUNT(*) as c FROM course_enrollments").fetchone()
        assert enrollments["c"] >= 2  # 2 students enrolled
        print("  PASS: Enrollments verified in database")
    finally:
        conn.close()

    # Test idempotency - running again should not create duplicates
    result2 = initialize_demo_data()
    assert result2["status"] == "success"
    # Verify no duplicate users
    conn = sqlite3.connect(str(DEMO_DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        count = conn.execute("SELECT COUNT(*) as c FROM users WHERE username = 'demo_teacher'").fetchone()
        assert count["c"] == 1, f"Expected 1 demo_teacher, got {count['c']}"
        count2 = conn.execute("SELECT COUNT(*) as c FROM users WHERE username = 'demo_student1'").fetchone()
        assert count2["c"] == 1, f"Expected 1 demo_student1, got {count2['c']}"
    finally:
        conn.close()
    print("  PASS: Demo initialization is idempotent (no duplicates)")


def test_demo_isolation():
    """Test that demo storage is isolated from production."""
    print("Test 2: Demo isolation...")
    isolation = verify_demo_isolation()
    assert isolation["paths_are_different"], "Demo and production paths must be different"
    assert isolation["demo_db_exists"], "Demo DB should exist"
    assert isolation["demo_faiss_exists"], "Demo FAISS should exist"
    print("  PASS: Demo isolation verified")


def test_authentication():
    """Test authentication with demo database."""
    print("Test 3: Authentication...")
    db_path = str(DEMO_DB_PATH)

    # Test teacher login
    user = authenticate_user(db_path, "demo_teacher", "TeacherDemo2026!")
    assert user is not None, "Teacher login failed"
    assert user["role"] == "teacher"
    assert user["username"] == "demo_teacher"
    print("  PASS: Teacher login works")

    # Test student login
    user = authenticate_user(db_path, "demo_student1", "StudentDemo2026!")
    assert user is not None, "Student login failed"
    assert user["role"] == "student"
    print("  PASS: Student login works")

    # Test invalid password
    user = authenticate_user(db_path, "demo_teacher", "wrongpassword")
    assert user is None, "Invalid password should return None"
    print("  PASS: Invalid password rejected")

    # Test password hashing (not plaintext)
    user = get_user_by_username(db_path, "demo_teacher")
    assert user["password_hash"] != "TeacherDemo2026!", "Password should be hashed"
    assert ":" in user["password_hash"], "Password hash should contain salt"
    print("  PASS: Passwords are hashed (not plaintext)")


def test_assignment_service():
    """Test the assignment service."""
    print("Test 4: Assignment service...")
    db_path = str(DEMO_DB_PATH)
    from demo_db_manager import DEMO_DATA_DIR
    service = AssignmentService(db_path, str(DEMO_DATA_DIR))

    # Get teacher id
    from src.security.user_manager import get_user_by_username
    teacher = get_user_by_username(db_path, "demo_teacher")
    student = get_user_by_username(db_path, "demo_student1")
    from demo_db_manager import DEMO_COURSE_ID

    # Create assignment
    aid = service.create_assignment(
        course_id=DEMO_COURSE_ID,
        title="Test Assignment",
        description="A test assignment",
        requirements="Submit a PDF",
        deadline="2026-12-31",
    )
    assert aid is not None
    print("  PASS: Assignment created")

    # List assignments
    assignments = service.list_assignments_for_course(DEMO_COURSE_ID)
    assert len(assignments) >= 3  # 2 demo + 1 test
    print("  PASS: Assignments listed")

    # Get assignment
    asg = service.get_assignment(aid)
    assert asg["title"] == "Test Assignment"
    print("  PASS: Assignment retrieved")

    # Create submission
    test_content = b"%PDF-1.4 test content"
    sid = service.create_submission(
        assignment_id=aid,
        student_id=student["id"],
        filename="test_submission.pdf",
        content=test_content,
    )
    assert sid is not None
    print("  PASS: Submission created")

    # Get submission
    sub = service.get_submission(sid)
    assert sub["filename"] == "test_submission.pdf"
    assert sub["status"] == "submitted"
    print("  PASS: Submission retrieved")

    # List submissions for assignment
    subs = service.list_submissions_for_assignment(aid)
    assert len(subs) >= 1
    print("  PASS: Submissions listed for assignment")

    # Create AI preliminary assessment
    assess_id = service.create_ai_preliminary_assessment(
        submission_id=sid,
        ai_summary="The submission addresses the main requirements.",
        ai_strengths="Good use of sources.",
        ai_weaknesses="Missing citations.",
        ai_requirements_comparison="Meets most requirements.",
        ai_improvements="Add more citations.",
        ai_rubric_observations="Rubric criteria partially met.",
        ai_preliminary_score=85,
    )
    assert assess_id is not None
    print("  PASS: AI preliminary assessment created")

    # Get AI assessment
    assess = service.get_ai_preliminary_assessment(sid)
    assert assess["ai_preliminary_score"] == 85
    print("  PASS: AI assessment retrieved")

    # Create final grade
    gid = service.create_or_update_final_grade(
        submission_id=sid,
        instructor_id=teacher["id"],
        final_score=90,
        final_letter_grade="A",
        written_feedback="Good work overall.",
        status="approved",
    )
    assert gid is not None
    print("  PASS: Final grade created")

    # Get final grade
    grade = service.get_final_grade(sid)
    assert grade["final_score"] == 90
    assert grade["final_letter_grade"] == "A"
    print("  PASS: Final grade retrieved")

    # Check submission status updated to graded
    sub2 = service.get_submission(sid)
    assert sub2["status"] == "graded"
    print("  PASS: Submission status updated to graded")

    # Test access control
    assert service.student_can_access_assignment(student["id"], aid) is True
    assert service.teacher_owns_assignment(teacher["id"], aid) is True
    print("  PASS: Access control works")


def test_password_hashing():
    """Test that passwords are hashed with pbkdf2_hmac."""
    print("Test 5: Password hashing...")
    import tempfile
    import sqlite3
    tmp_db = tempfile.mktemp(suffix=".db")
    try:
        # Initialize schema first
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
        conn.commit()
        conn.close()
        
        create_user(tmp_db, "testuser", "SecurePass123!", "student", "Test User")
        user = authenticate_user(tmp_db, "testuser", "SecurePass123!")
        assert user is not None
        assert user["username"] == "testuser"

        # Wrong password should fail
        user = authenticate_user(tmp_db, "testuser", "WrongPass123!")
        assert user is None
        print("  PASS: Password hashing and verification works")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def run_all_tests():
    print("=" * 60)
    print("AI Cognitive Partner - Functional Tests")
    print("=" * 60)

    tests = [
        test_demo_initialization,
        test_demo_isolation,
        test_authentication,
        test_assignment_service,
        test_password_hashing,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  FAIL: {test.__name__} - {e}")
            failed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
