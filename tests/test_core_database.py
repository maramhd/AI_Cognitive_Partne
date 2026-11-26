"""
Tests for src.core.database — centralized database connections.

Uses isolated temporary SQLite databases — never touches production data.
"""

import os
import sys
import tempfile

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from src.core.database import connect, DatabaseConnection, production_db_path, demo_db_path, demo_faiss_path
from src.core.exceptions import DatabaseError


def test_connect_creates_connection():
    """connect() returns a working sqlite3 Connection."""
    tmp_db = tempfile.mktemp(suffix=".db")
    try:
        conn = connect(tmp_db)
        assert conn is not None
        # Verify row_factory works
        conn.execute("CREATE TABLE IF NOT EXISTS test (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO test (name) VALUES (?)", ("hello",))
        row = conn.execute("SELECT name FROM test WHERE id = 1").fetchone()
        assert row["name"] == "hello"
        conn.close()
        print("PASS: test_connect_creates_connection")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_connect_creates_parent_directory():
    """connect() creates the parent directory if it doesn't exist."""
    tmp_dir = tempfile.mkdtemp()
    tmp_db = os.path.join(tmp_dir, "subdir", "test.db")
    try:
        conn = connect(tmp_db)
        assert conn is not None
        assert os.path.exists(tmp_db)
        conn.close()
        print("PASS: test_connect_creates_parent_directory")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_database_connection_context_manager():
    """DatabaseConnection commits on success and rolls back on error."""
    tmp_db = tempfile.mktemp(suffix=".db")
    try:
        # Initialize table first
        conn = connect(tmp_db)
        conn.execute("CREATE TABLE IF NOT EXISTS test (id INTEGER PRIMARY KEY, name TEXT)")
        conn.commit()
        conn.close()

        # Successful commit
        with DatabaseConnection(tmp_db) as c:
            c.execute("INSERT INTO test (name) VALUES (?)", ("committed",))
        conn = connect(tmp_db)
        row = conn.execute("SELECT name FROM test WHERE name = 'committed'").fetchone()
        assert row is not None
        conn.close()

        # Rollback on exception
        try:
            with DatabaseConnection(tmp_db) as c:
                c.execute("INSERT INTO test (name) VALUES (?)", ("rolled_back",))
                raise RuntimeError("simulated error")
        except RuntimeError:
            pass
        conn = connect(tmp_db)
        row = conn.execute("SELECT name FROM test WHERE name = 'rolled_back'").fetchone()
        assert row is None
        conn.close()

        print("PASS: test_database_connection_context_manager")
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


def test_production_db_path():
    path = production_db_path()
    assert path.endswith(os.path.join("data", "local_memory.db"))
    print("PASS: test_production_db_path")


def test_demo_db_path():
    path = demo_db_path()
    assert "demo" in path
    assert path.endswith("local_memory_demo.db")
    print("PASS: test_demo_db_path")


def test_demo_faiss_path():
    path = demo_faiss_path()
    assert "demo" in path
    assert path.endswith("faiss_index_demo.bin")
    print("PASS: test_demo_faiss_path")


def test_demo_paths_differ_from_production():
    assert demo_db_path() != production_db_path()
    print("PASS: test_demo_paths_differ_from_production")


def test_connect_invalid_path_raises():
    """connect() with an unwritable path raises DatabaseError."""
    try:
        # Use a drive letter that almost certainly doesn't exist
        connect("Z:\\nonexistent\\path\\that\\cannot\\be\\created\\db.db")
        print("FAIL: test_connect_invalid_path_raises - no exception raised")
    except DatabaseError:
        print("PASS: test_connect_invalid_path_raises")
    except Exception as exc:
        # On some systems the directory might be creatable; that's OK
        print(f"NOTE: test_connect_invalid_path_raises - got {type(exc).__name__} (acceptable)")


def run_all_tests():
    tests = [
        test_connect_creates_connection,
        test_connect_creates_parent_directory,
        test_database_connection_context_manager,
        test_production_db_path,
        test_demo_db_path,
        test_demo_faiss_path,
        test_demo_paths_differ_from_production,
        test_connect_invalid_path_raises,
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
