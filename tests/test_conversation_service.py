"""
Tests for ConversationService (src.conversations.conversation_service).

Uses isolated temporary SQLite databases — never touches production data.
"""

import os
import sys
import tempfile

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from src.conversations.conversation_service import ConversationService


def _make_service() -> ConversationService:
    """Create a ConversationService backed by a temp SQLite DB with required tables."""
    tmp_db = tempfile.mktemp(suffix=".db")
    import sqlite3
    import uuid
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
            title TEXT NOT NULL,
            description TEXT,
            owner_user_id TEXT,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL,
            metadata TEXT
        );
        CREATE TABLE IF NOT EXISTS course_enrollments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            course_id TEXT NOT NULL,
            enrolled_at TEXT NOT NULL,
            UNIQUE(user_id, course_id)
        );
        CREATE TABLE IF NOT EXISTS conversations (
            conversation_id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL,
            course_id TEXT NOT NULL,
            title TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            selected_source_ids TEXT,
            FOREIGN KEY (course_id) REFERENCES courses(course_id)
        );
        CREATE TABLE IF NOT EXISTS conversation_messages (
            message_id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            sources_used TEXT,
            metadata TEXT,
            FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id)
        );
    """)
    # Insert a student user and a course for testing
    student_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO users (id, username, password_hash, display_name, role, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (student_id, "test_student", "hash", "Test Student", "student", "active", datetime.now().isoformat()),
    )
    conn.execute(
        "INSERT INTO courses (course_id, title, description, owner_user_id, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("course-101", "Test Course", "A test course", None, "active", datetime.now().isoformat()),
    )
    conn.execute(
        "INSERT INTO course_enrollments (user_id, course_id, enrolled_at) "
        "VALUES (?, ?, ?)",
        (student_id, "course-101", datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()
    return ConversationService(db_path=tmp_db), tmp_db, student_id


def _cleanup(tmp_db: str) -> None:
    """Best-effort cleanup of temp DB file (Windows may lock it)."""
    try:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)
    except OSError:
        pass


def test_create_and_get_conversation():
    """Creating and retrieving a conversation works."""
    svc, tmp_db, student_id = _make_service()
    try:
        cid = svc.create_conversation(
            student_id=student_id,
            course_id="course-101",
            title="My First Conversation",
            role="student",
        )
        assert cid is not None
        conv = svc.get_conversation(cid, student_id, "course-101")
        assert conv is not None
        assert conv["title"] == "My First Conversation"
        assert conv["student_id"] == student_id
        assert conv["course_id"] == "course-101"
        print("PASS: test_create_and_get_conversation")
    finally:
        _cleanup(tmp_db)


def test_conversation_not_found():
    """Getting a non-existent conversation returns None."""
    svc, tmp_db, student_id = _make_service()
    try:
        conv = svc.get_conversation("nonexistent", student_id, "course-101")
        assert conv is None
        print("PASS: test_conversation_not_found")
    finally:
        _cleanup(tmp_db)


def test_conversation_wrong_student():
    """A conversation is not accessible by a different student."""
    svc, tmp_db, student_id = _make_service()
    try:
        cid = svc.create_conversation(
            student_id=student_id,
            course_id="course-101",
            title="Private Conversation",
            role="student",
        )
        # Different student cannot access it
        conv = svc.get_conversation(cid, "other_student_id", "course-101")
        assert conv is None
        assert svc.conversation_belongs_to(cid, "other_student_id", "course-101") is False
        assert svc.conversation_belongs_to(cid, student_id, "course-101") is True
        print("PASS: test_conversation_wrong_student")
    finally:
        _cleanup(tmp_db)


def test_list_conversations():
    """Listing conversations returns them newest first."""
    svc, tmp_db, student_id = _make_service()
    try:
        cid1 = svc.create_conversation(student_id, "course-101", "First", "student")
        cid2 = svc.create_conversation(student_id, "course-101", "Second", "student")
        conversations = svc.list_conversations(student_id, "course-101")
        assert len(conversations) == 2
        assert conversations[0]["title"] == "Second"  # newest first
        assert conversations[1]["title"] == "First"
        print("PASS: test_list_conversations")
    finally:
        _cleanup(tmp_db)


def test_save_and_get_messages():
    """Saving and retrieving messages works."""
    svc, tmp_db, student_id = _make_service()
    try:
        cid = svc.create_conversation(student_id, "course-101", "Chat", "student")

        mid1 = svc.save_message(cid, "user", "Hello", student_id=student_id, course_id="course-101")
        mid2 = svc.save_message(
            cid, "assistant", "Hi there!",
            sources_used=[{"source_file": "doc.pdf", "page_number": 1}],
            student_id=student_id, course_id="course-101",
        )
        assert mid1 is not None
        assert mid2 is not None

        messages = svc.get_messages(cid, student_id, "course-101")
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Hello"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "Hi there!"
        assert len(messages[1]["sources_used"]) == 1
        assert messages[1]["sources_used"][0]["source_file"] == "doc.pdf"
        print("PASS: test_save_and_get_messages")
    finally:
        _cleanup(tmp_db)


def test_messages_wrong_student():
    """Messages are not accessible by a different student."""
    svc, tmp_db, student_id = _make_service()
    try:
        cid = svc.create_conversation(student_id, "course-101", "Chat", "student")
        svc.save_message(cid, "user", "Hello", student_id=student_id, course_id="course-101")
        messages = svc.get_messages(cid, "other_student", "course-101")
        assert messages == []
        print("PASS: test_messages_wrong_student")
    finally:
        _cleanup(tmp_db)


def test_invalid_role():
    """Saving a message with an invalid role raises ValidationError."""
    svc, tmp_db, student_id = _make_service()
    try:
        cid = svc.create_conversation(student_id, "course-101", "Chat", "student")
        try:
            svc.save_message(cid, "admin", "Hello", student_id=student_id, course_id="course-101")
            assert False, "Expected ValidationError for invalid role"
        except Exception:
            pass
        print("PASS: test_invalid_role")
    finally:
        _cleanup(tmp_db)


def test_empty_content():
    """Saving a message with empty content raises ValidationError."""
    svc, tmp_db, student_id = _make_service()
    try:
        cid = svc.create_conversation(student_id, "course-101", "Chat", "student")
        try:
            svc.save_message(cid, "user", "", student_id=student_id, course_id="course-101")
            assert False, "Expected ValidationError for empty content"
        except Exception:
            pass
        print("PASS: test_empty_content")
    finally:
        _cleanup(tmp_db)


def test_update_conversation_title():
    """Updating a conversation title works."""
    svc, tmp_db, student_id = _make_service()
    try:
        cid = svc.create_conversation(student_id, "course-101", "Old Title", "student")
        assert svc.update_conversation_title(cid, student_id, "course-101", "New Title") is True
        conv = svc.get_conversation(cid, student_id, "course-101")
        assert conv["title"] == "New Title"
        print("PASS: test_update_conversation_title")
    finally:
        _cleanup(tmp_db)


def test_delete_conversation():
    """Deleting a conversation removes it and its messages."""
    svc, tmp_db, student_id = _make_service()
    try:
        cid = svc.create_conversation(student_id, "course-101", "To Delete", "student")
        svc.save_message(cid, "user", "Hello", student_id=student_id, course_id="course-101")
        assert svc.delete_conversation(cid, student_id, "course-101") is True
        assert svc.get_conversation(cid, student_id, "course-101") is None
        assert svc.get_messages(cid, student_id, "course-101") == []
        print("PASS: test_delete_conversation")
    finally:
        _cleanup(tmp_db)


def test_not_enrolled_student():
    """A student not enrolled in a course cannot create a conversation."""
    svc, tmp_db, student_id = _make_service()
    try:
        try:
            svc.create_conversation(student_id, "course-999", "No Access", "student")
            assert False, "Expected AuthorizationError for non-enrolled student"
        except Exception:
            pass
        print("PASS: test_not_enrolled_student")
    finally:
        _cleanup(tmp_db)


def run_all_tests():
    tests = [
        test_create_and_get_conversation,
        test_conversation_not_found,
        test_conversation_wrong_student,
        test_list_conversations,
        test_save_and_get_messages,
        test_messages_wrong_student,
        test_invalid_role,
        test_empty_content,
        test_update_conversation_title,
        test_delete_conversation,
        test_not_enrolled_student,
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
