"""
Tests for the migration mechanism (src.core.migration).

Uses isolated temporary SQLite databases — never touches production data.
"""

import os
import sys
import tempfile
from pathlib import Path

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from src.core.migration import Migration, MigrationManager
from src.core.database import connect
from src.core.exceptions import DatabaseError


def _make_db() -> str:
    """Create a temp SQLite DB with a users table."""
    tmp_db = tempfile.mktemp(suffix=".db")
    conn = connect(tmp_db)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL
        )"""
    )
    conn.commit()
    conn.close()
    return tmp_db


def _cleanup(tmp_db: str) -> None:
    try:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)
    except OSError:
        pass


def _column_exists(conn, table, column):
    return any(row[1] == column for row in conn.execute(f"PRAGMA table_info({table})").fetchall())


def test_migration_no_pending():
    """No pending migrations when all are applied."""
    tmp_db = _make_db()
    try:
        migrations = [
            Migration(
                version="001",
                description="Add test column",
                up_sql="ALTER TABLE users ADD COLUMN test_col TEXT",
                down_sql=None,
            ),
        ]
        manager = MigrationManager(tmp_db, migrations)
        applied = manager.migrate()
        assert applied == ["001"], f"Expected ['001'], got {applied}"
        # Second run: no pending
        applied2 = manager.migrate()
        assert applied2 == [], f"Expected [], got {applied2}"
        print("PASS: test_migration_no_pending")
    finally:
        _cleanup(tmp_db)


def test_migration_applies_and_tracks():
    """Migration applies SQL and records in schema_migrations."""
    tmp_db = _make_db()
    try:
        migrations = [
            Migration(
                version="001",
                description="Add test column",
                up_sql="ALTER TABLE users ADD COLUMN migration_test_col TEXT",
                down_sql=None,
            ),
        ]
        manager = MigrationManager(tmp_db, migrations)
        manager.migrate()
        conn = connect(tmp_db)
        assert _column_exists(conn, "users", "migration_test_col")
        # Check migration history
        rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
        assert len(rows) == 1
        assert rows[0]["version"] == "001"
        conn.close()
        print("PASS: test_migration_applies_and_tracks")
    finally:
        _cleanup(tmp_db)


def test_migration_ordering():
    """Migrations are applied in version order."""
    tmp_db = _make_db()
    try:
        order = []
        migrations = [
            Migration(
                version="003",
                description="Third",
                up_sql="ALTER TABLE users ADD COLUMN col3 TEXT",
                down_sql=None,
            ),
            Migration(
                version="001",
                description="First",
                up_sql="ALTER TABLE users ADD COLUMN col1 TEXT",
                down_sql=None,
            ),
            Migration(
                version="002",
                description="Second",
                up_sql="ALTER TABLE users ADD COLUMN col2 TEXT",
                down_sql=None,
            ),
        ]
        manager = MigrationManager(tmp_db, migrations)
        # Verify sorted order
        versions = [m.version for m in manager.migrations]
        assert versions == ["001", "002", "003"], f"Expected sorted, got {versions}"
        print("PASS: test_migration_ordering")
    finally:
        _cleanup(tmp_db)


def test_get_current_version():
    """get_current_version returns highest applied version."""
    tmp_db = _make_db()
    try:
        migrations = [
            Migration(version="001", description="First", up_sql="ALTER TABLE users ADD COLUMN c1 TEXT"),
            Migration(version="002", description="Second", up_sql="ALTER TABLE users ADD COLUMN c2 TEXT"),
        ]
        manager = MigrationManager(tmp_db, migrations)
        assert manager.get_current_version() is None
        manager.migrate()
        assert manager.get_current_version() == "002"
        print("PASS: test_get_current_version")
    finally:
        _cleanup(tmp_db)


def test_get_pending_migrations():
    """get_pending_migrations returns unapplied migrations."""
    tmp_db = _make_db()
    try:
        migrations = [
            Migration(version="001", description="First", up_sql="ALTER TABLE users ADD COLUMN c1 TEXT"),
            Migration(version="002", description="Second", up_sql="ALTER TABLE users ADD COLUMN c2 TEXT"),
        ]
        manager = MigrationManager(tmp_db, migrations)
        pending = manager.get_pending_migrations()
        assert len(pending) == 2
        manager.migrate()
        pending = manager.get_pending_migrations()
        assert len(pending) == 0
        print("PASS: test_get_pending_migrations")
    finally:
        _cleanup(tmp_db)


def test_rollback():
    """Rollback removes migration record and reverts SQL."""
    tmp_db = _make_db()
    try:
        migrations = [
            Migration(
                version="001",
                description="Add column",
                up_sql="ALTER TABLE users ADD COLUMN rollback_test_col TEXT",
                down_sql=None,  # SQLite can't easily drop a column in older versions
            ),
        ]
        # Use a migration with a reversible operation instead
        migrations2 = [
            Migration(
                version="001",
                description="Create table",
                up_sql="CREATE TABLE IF NOT EXISTS rollback_test (id INTEGER PRIMARY KEY, name TEXT)",
                down_sql="DROP TABLE IF EXISTS rollback_test",
            ),
        ]
        manager = MigrationManager(tmp_db, migrations2)
        manager.migrate()
        conn = connect(tmp_db)
        assert _column_exists(conn, "rollback_test", "name")
        conn.close()
        # Rollback
        rolled = manager.rollback()
        assert rolled == ["001"]
        conn = connect(tmp_db)
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='rollback_test'"
        ).fetchall()
        assert len(tables) == 0
        conn.close()
        print("PASS: test_rollback")
    finally:
        _cleanup(tmp_db)


def test_validate_schema():
    """validate_schema returns warnings for inconsistent state."""
    tmp_db = _make_db()
    try:
        migrations = [
            Migration(version="001", description="First", up_sql="ALTER TABLE users ADD COLUMN v1 TEXT"),
        ]
        manager = MigrationManager(tmp_db, migrations)
        warnings = manager.validate_schema()
        # Migration defined but not applied -> warning
        assert any("001" in w for w in warnings)
        manager.migrate()
        warnings = manager.validate_schema()
        assert warnings == [], f"Expected no warnings, got {warnings}"
        print("PASS: test_validate_schema")
    finally:
        _cleanup(tmp_db)


def test_unknown_target_version():
    """Migrating to unknown version raises DatabaseError."""
    tmp_db = _make_db()
    try:
        migrations = [
            Migration(version="001", description="First", up_sql="ALTER TABLE users ADD COLUMN v1 TEXT"),
        ]
        manager = MigrationManager(tmp_db, migrations)
        try:
            manager.migrate(target_version="999")
            assert False, "Expected DatabaseError"
        except DatabaseError:
            pass
        print("PASS: test_unknown_target_version")
    finally:
        _cleanup(tmp_db)


def test_backup_before_migration():
    """Migration with backup_before creates a backup file."""
    tmp_db = _make_db()
    try:
        migrations = [
            Migration(
                version="001",
                description="With backup",
                up_sql="ALTER TABLE users ADD COLUMN backup_col TEXT",
                backup_before=True,
            ),
        ]
        manager = MigrationManager(tmp_db, migrations)
        manager.migrate()
        # Check that a backup file was created
        backup_dir = Path(tmp_db).parent / "backups"
        assert backup_dir.exists(), "Backup directory should exist"
        backups = list(backup_dir.iterdir())
        assert len(backups) >= 1, "At least one backup should exist"
        # Clean up backups
        for b in backups:
            try:
                b.unlink()
            except OSError:
                pass
        try:
            backup_dir.rmdir()
        except OSError:
            pass
        print("PASS: test_backup_before_migration")
    finally:
        _cleanup(tmp_db)


def run_all_tests():
    tests = [
        test_migration_no_pending,
        test_migration_applies_and_tracks,
        test_migration_ordering,
        test_get_current_version,
        test_get_pending_migrations,
        test_rollback,
        test_validate_schema,
        test_unknown_target_version,
        test_backup_before_migration,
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
