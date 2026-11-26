"""Tests for SQLiteMemoryBackend.get_relevant_memory() (isolated temp DB)."""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.memory.sqlite_memory import SQLiteMemoryBackend


def _make_backend():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    db = SQLiteMemoryBackend(db_path=path)
    return db, path


def _cleanup(db, path):
    try:
        db._get_connection().close()
    except Exception:
        pass
    try:
        os.unlink(path)
    except PermissionError:
        pass


def _seed_turns(db, turns):
    """Seed conversation_turns directly."""
    for t in turns:
        db.save_conversation_turn(
            user_query=t["query"],
            assistant_response=t["response"],
            user_id=t["user_id"],
            session_id=t["session_id"],
        )


# ---------------------------------------------------------------
# Normal retrieval
# ---------------------------------------------------------------

def test_get_relevant_memory_normal_retrieval():
    db, path = _make_backend()
    try:
        _seed_turns(db, [
            {"query": "The capital of France is Paris", "response": "Paris is the capital.",
             "user_id": "u1", "session_id": "s1"},
            {"query": "The capital of Germany is Berlin", "response": "Berlin is the capital.",
             "user_id": "u1", "session_id": "s1"},
        ])
        results = db.get_relevant_memory("capital of France", user_id="u1", session_id="s1")
        assert len(results) >= 1
        assert any("Paris" in r["content"] for r in results)
    finally:
        _cleanup(db, path)


def test_get_relevant_memory_empty_results():
    db, path = _make_backend()
    try:
        results = db.get_relevant_memory("nonexistent topic xyz", user_id="u1", session_id="s1")
        assert results == []
    finally:
        _cleanup(db, path)


# ---------------------------------------------------------------
# Course isolation
# ---------------------------------------------------------------

def test_get_relevant_memory_course_isolation():
    db, path = _make_backend()
    try:
        _seed_turns(db, [
            {"query": "Course A physics lesson", "response": "Physics content A",
             "user_id": "u1", "session_id": "s1"},
            {"query": "Course B chemistry lesson", "response": "Chemistry content B",
             "user_id": "u1", "session_id": "s2"},
        ])
        results_a = db.get_relevant_memory("physics", user_id="u1", session_id="s1")
        results_b = db.get_relevant_memory("chemistry", user_id="u1", session_id="s2")
        assert any("Physics" in r["content"] for r in results_a)
        assert any("Chemistry" in r["content"] for r in results_b)
        assert not any("Chemistry" in r["content"] for r in results_a)
    finally:
        _cleanup(db, path)


# ---------------------------------------------------------------
# Student isolation
# ---------------------------------------------------------------

def test_get_relevant_memory_student_isolation():
    db, path = _make_backend()
    try:
        _seed_turns(db, [
            {"query": "Student Alice homework", "response": "Alice's homework",
             "user_id": "alice", "session_id": "s1"},
            {"query": "Student Bob homework", "response": "Bob's homework",
             "user_id": "bob", "session_id": "s1"},
        ])
        results_alice = db.get_relevant_memory("homework", user_id="alice", session_id="s1")
        results_bob = db.get_relevant_memory("homework", user_id="bob", session_id="s1")
        assert any("Alice" in r["content"] for r in results_alice)
        assert any("Bob" in r["content"] for r in results_bob)
        assert not any("Bob" in r["content"] for r in results_alice)
        assert not any("Alice" in r["content"] for r in results_bob)
    finally:
        _cleanup(db, path)


# ---------------------------------------------------------------
# Invalid filters
# ---------------------------------------------------------------

def test_get_relevant_memory_invalid_user_returns_empty():
    db, path = _make_backend()
    try:
        _seed_turns(db, [
            {"query": "Some content", "response": "Response",
             "user_id": "u1", "session_id": "s1"},
        ])
        results = db.get_relevant_memory("content", user_id="nonexistent_user", session_id="s1")
        assert results == []
    finally:
        _cleanup(db, path)


def test_get_relevant_memory_invalid_session_returns_empty():
    db, path = _make_backend()
    try:
        _seed_turns(db, [
            {"query": "Some content", "response": "Response",
             "user_id": "u1", "session_id": "s1"},
        ])
        results = db.get_relevant_memory("content", user_id="u1", session_id="nonexistent_session")
        assert results == []
    finally:
        _cleanup(db, path)


def test_get_relevant_memory_empty_query():
    db, path = _make_backend()
    try:
        _seed_turns(db, [
            {"query": "Some content", "response": "Response",
             "user_id": "u1", "session_id": "s1"},
        ])
        results = db.get_relevant_memory("", user_id="u1", session_id="s1")
        assert isinstance(results, list)
    finally:
        _cleanup(db, path)


if __name__ == "__main__":
    test_get_relevant_memory_normal_retrieval()
    test_get_relevant_memory_empty_results()
    test_get_relevant_memory_course_isolation()
    test_get_relevant_memory_student_isolation()
    test_get_relevant_memory_invalid_user_returns_empty()
    test_get_relevant_memory_invalid_session_returns_empty()
    test_get_relevant_memory_empty_query()
    print("All get_relevant_memory tests: PASS")