"""Tests for the safe, read-only reindex planner."""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import reindex_course  # noqa: E402


def _make_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """CREATE TABLE chunks (
                   row_id INTEGER PRIMARY KEY,
                   chunk_id TEXT NOT NULL,
                   doc_id TEXT NOT NULL,
                   content TEXT NOT NULL,
                   source_file TEXT NOT NULL,
                   source_type TEXT NOT NULL,
                   page_number INTEGER,
                   chunk_index INTEGER,
                   start_char INTEGER,
                   end_char INTEGER,
                   metadata TEXT,
                   course_id TEXT,
                   embedding_model TEXT
               )"""
        )
        rows = [
            (1, "c1", "d1", "Alpha fact", "a.txt", "txt", None, 0, 0, 10,
             "{}", "course-a", "BAAI/bge-small-en-v1.5"),
            (2, "c2", "d2", "Beta fact", "b.txt", "txt", None, 0, 0, 10,
             "{}", "course-b", "BAAI/bge-small-en-v1.5"),
        ]
        conn.executemany(
            """INSERT INTO chunks
               (row_id, chunk_id, doc_id, content, source_file, source_type,
                page_number, chunk_index, start_char, end_char, metadata,
                course_id, embedding_model)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def test_all_courses_dry_run_reads_every_course_without_writing(tmp_path, capsys):
    db_path = tmp_path / "meta.db"
    index_path = tmp_path / "index.bin"
    _make_db(db_path)

    result = reindex_course.main(
        [
            "--db-path", str(db_path),
            "--index-path", str(index_path),
            "--all-courses",
            "--dry-run",
        ]
    )

    assert result == 0
    assert not index_path.exists()
    output = capsys.readouterr().out
    summary = json.loads(output[output.index("{") :])
    assert summary["status"] == "dry_run"
    assert summary["course_id"] == "<all-courses>"
    assert summary["course_chunks"] == 2
    assert summary["eligible"] == 2


def test_selector_is_required(tmp_path):
    db_path = tmp_path / "meta.db"
    index_path = tmp_path / "index.bin"
    _make_db(db_path)

    with pytest.raises(ValueError, match="--course-id or --all-courses"):
        reindex_course.main(
            ["--db-path", str(db_path), "--index-path", str(index_path), "--dry-run"]
        )


def test_model_sidecar_overrides_legacy_chunk_metadata(tmp_path):
    """A rebuilt index sidecar must win over old chunk metadata."""
    from src.vector_database.faiss_vector_db import FAISSVectorStore

    db_path = tmp_path / "meta.db"
    index_path = tmp_path / "index.bin"
    _make_db(db_path)
    sidecar = Path(str(index_path) + ".meta.json")
    sidecar.write_text(
        json.dumps({"embedding_model": "intfloat/multilingual-e5-small"}),
        encoding="utf-8",
    )

    store = FAISSVectorStore.__new__(FAISSVectorStore)
    store.index_path = index_path
    store.meta_db_path = db_path
    store._db = None
    try:
        assert store.get_embedding_models("course-a") == [
            "intfloat/multilingual-e5-small"
        ]
        sidecar.unlink()
        assert store.get_embedding_models("course-a") == [
            "BAAI/bge-small-en-v1.5"
        ]
    finally:
        if store._db is not None:
            store._db.close()
