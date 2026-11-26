import sqlite3

from src.vector_database.faiss_vector_db import FAISSVectorStore


def _create_legacy_database(path):
    with sqlite3.connect(path) as conn:
        conn.execute(
            """CREATE TABLE courses (
                course_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                description TEXT,
                owner_user_id TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL
            )"""
        )
        conn.execute(
            """INSERT INTO courses
               (course_id, title, description, owner_user_id, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                "existing-course",
                "Existing Course",
                "Keep this course",
                "teacher-1",
                "published",
                "2026-01-01T00:00:00",
            ),
        )


def _open_store(tmp_path):
    return FAISSVectorStore(
        index_path=str(tmp_path / "legacy-faiss.index"),
        meta_db_path=str(tmp_path / "legacy.sqlite"),
        embedding_dim=8,
    )


def test_legacy_course_schema_migrates_idempotently_and_preserves_rows(tmp_path):
    db_path = tmp_path / "legacy.sqlite"
    _create_legacy_database(db_path)

    store = _open_store(tmp_path)
    try:
        columns = {
            row["name"]
            for row in store._get_db().execute("PRAGMA table_info(courses)")
        }
        assert {"institution_id", "owner_user_id", "metadata", "status"} <= columns
        assert store.get_course("existing-course")["title"] == "Existing Course"
        assert store.get_course("existing-course")["owner_user_id"] == "teacher-1"
        assert store.get_course("existing-course")["status"] == "published"
        assert store.get_course("legacy-default")["title"] == "Legacy Default Course"
    finally:
        store._get_db().close()

    reopened = _open_store(tmp_path)
    try:
        conn = reopened._get_db()
        assert conn.execute(
            "SELECT COUNT(*) FROM courses WHERE course_id = 'legacy-default'"
        ).fetchone()[0] == 1
        row = conn.execute(
            "SELECT title, owner_user_id, status FROM courses "
            "WHERE course_id = 'existing-course'"
        ).fetchone()
        assert tuple(row) == ("Existing Course", "teacher-1", "published")
    finally:
        reopened._get_db().close()
