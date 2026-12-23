import sqlite3

import pytest

from src.security.user_manager import (
    _hash,
    authenticate_user,
    change_own_password,
    create_user,
    get_user_by_id,
    update_own_profile,
)


@pytest.fixture
def profile_db(tmp_path):
    path = tmp_path / "profile.db"
    conn = sqlite3.connect(path)
    conn.execute(
        """CREATE TABLE users (
        id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,
        display_name TEXT, role TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active',
        created_at TEXT NOT NULL)"""
    )
    conn.commit()
    conn.close()
    uid = create_user(str(path), "owner", "CurrentPass1", "student", "Old Name")
    create_user(str(path), "other", "OtherPass1", "student", "Other")
    return str(path), uid


def test_profile_name_is_saved_only_for_selected_account(profile_db):
    path, uid = profile_db
    update_own_profile(path, uid, "New Name")
    assert get_user_by_id(path, uid)["display_name"] == "New Name"
    assert get_user_by_id(path, "missing") is None
    with pytest.raises(ValueError):
        update_own_profile(path, uid, "  ")


def test_password_change_requires_current_and_hashes_new_password(profile_db):
    path, uid = profile_db
    with pytest.raises(ValueError, match="incorrect"):
        change_own_password(path, uid, "wrong", "NewPass2")
    with pytest.raises(ValueError, match="uppercase"):
        change_own_password(path, uid, "CurrentPass1", "weakpassword")
    change_own_password(path, uid, "CurrentPass1", "NewPass2")
    assert authenticate_user(path, "owner", "CurrentPass1") is None
    assert authenticate_user(path, "owner", "NewPass2") is not None
    conn = sqlite3.connect(path)
    stored = conn.execute("SELECT password_hash FROM users WHERE id=?", (uid,)).fetchone()[0]
    conn.close()
    assert stored != "NewPass2"
    assert ":" in stored
