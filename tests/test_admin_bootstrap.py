"""Tests for Administrator bootstrap mechanism (isolated temp SQLite DB)."""

import os
import sys
import tempfile
import sqlite3
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.security.user_manager import (
    create_user,
    authenticate_user,
    bootstrap_administrator,
    get_administrators,
)


def _make_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    conn = sqlite3.connect(path)
    conn.execute(
        """CREATE TABLE users (
            id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            display_name TEXT,
            role TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL
        )"""
    )
    conn.commit()
    conn.close()
    return path


def _make_db_with_admin():
    path = _make_db()
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO users (id, username, password_hash, display_name, role, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("admin-id-1", "existing_admin", "somerandomhash", "Existing Admin",
         "administrator", "active", "2026-01-01T00:00:00"),
    )
    conn.commit()
    conn.close()
    return path


def _make_db_with_inactive_admin():
    path = _make_db()
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO users (id, username, password_hash, display_name, role, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("admin-id-1", "inactive_admin", "somerandomhash", "Inactive Admin",
         "administrator", "inactive", "2026-01-01T00:00:00"),
    )
    conn.commit()
    conn.close()
    return path


def test_bootstrap_creates_administrator_when_none_exists():
    db_path = _make_db()
    try:
        uid = bootstrap_administrator(db_path, "first_admin", "SecurePass123!", "First Admin")
        assert uid is not None

        admins = get_administrators(db_path)
        assert len(admins) == 1
        assert admins[0]["username"] == "first_admin"
        assert admins[0]["role"] == "administrator"
        assert admins[0]["status"] == "active"
        assert admins[0]["id"] == uid

        user = authenticate_user(db_path, "first_admin", "SecurePass123!")
        assert user is not None
        assert user["role"] == "administrator"
    finally:
        os.unlink(db_path)


def test_bootstrap_without_display_name():
    db_path = _make_db()
    try:
        uid = bootstrap_administrator(db_path, "admin_no_display", "SecurePass123!")
        admins = get_administrators(db_path)
        assert len(admins) == 1
        assert admins[0]["display_name"] == "admin_no_display"
    finally:
        os.unlink(db_path)


def test_bootstrap_rejected_when_administrator_exists():
    db_path = _make_db_with_admin()
    try:
        try:
            bootstrap_administrator(db_path, "second_admin", "SecurePass123!")
            assert False, "Expected RuntimeError for duplicate bootstrap"
        except RuntimeError as e:
            assert "already exist" in str(e)
    finally:
        os.unlink(db_path)


def test_bootstrap_allowed_when_only_inactive_administrator():
    db_path = _make_db_with_inactive_admin()
    try:
        uid = bootstrap_administrator(db_path, "new_admin", "SecurePass123!")
        admins = get_administrators(db_path)
        active_admins = [a for a in admins if a["status"] == "active"]
        assert len(active_admins) == 1
        assert active_admins[0]["username"] == "new_admin"
    finally:
        os.unlink(db_path)


def test_create_user_rejects_administrator_role():
    db_path = _make_db()
    try:
        try:
            create_user(db_path, "evil_admin", "password123", role="administrator")
            assert False, "Expected ValueError for administrator role via create_user"
        except ValueError as e:
            assert "administrator" in str(e).lower()
    finally:
        os.unlink(db_path)


def test_create_user_allows_student_and_teacher():
    db_path = _make_db()
    try:
        uid_s = create_user(db_path, "student1", "pass1", role="student")
        uid_t = create_user(db_path, "teacher1", "pass2", role="teacher")
        assert uid_s is not None
        assert uid_t is not None

        admins = get_administrators(db_path)
        assert len(admins) == 0
    finally:
        os.unlink(db_path)


def test_bootstrap_does_not_store_plaintext_password():
    db_path = _make_db()
    try:
        bootstrap_administrator(db_path, "admin_plaintext_test", "VerySecretPass!")
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT password_hash FROM users WHERE username = ?",
            ("admin_plaintext_test",),
        ).fetchone()
        conn.close()
        assert row is not None
        assert row["password_hash"] != "VerySecretPass!"
        assert ":" in row["password_hash"]
    finally:
        os.unlink(db_path)


if __name__ == "__main__":
    test_bootstrap_creates_administrator_when_none_exists()
    test_bootstrap_without_display_name()
    test_bootstrap_rejected_when_administrator_exists()
    test_bootstrap_allowed_when_only_inactive_administrator()
    test_create_user_rejects_administrator_role()
    test_create_user_allows_student_and_teacher()
    test_bootstrap_does_not_store_plaintext_password()
    print("All admin bootstrap tests: PASS")