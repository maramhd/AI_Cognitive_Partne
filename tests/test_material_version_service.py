"""Tests for per-material version history (material_versions).

Covers the gap where the ``material_versions`` table existed but nothing
wrote to it: importing a material records v1, replacing it appends v2 to the
same lineage, and version reads are course-scoped. Also verifies the table
upgrade is additive and idempotent for databases created by older schemas.
"""

import sqlite3

from pathlib import Path

import numpy as np
import pytest

from src.core.exceptions import AuthorizationError, NotFoundError
from src.courses.course_material_service import CourseMaterialService
from src.courses.material_version_service import (
    current_version_number,
    ensure_material_version_tables,
    list_material_versions,
    record_material_version,
    resolve_lineage_id,
)
from src.document_processing.doc_processor import DocumentChunk
from src.embeddings.embedding_generator import EmbeddedChunk
from src.vector_database.faiss_vector_db import FAISSVectorStore


class _TextProcessor:
    def process_document(self, file_path):
        content = Path(file_path).read_text(encoding="utf-8")
        return [
            DocumentChunk(
                content=content,
                source_file=Path(file_path).name,
                source_type="txt",
                chunk_index=0,
            )
        ]


class _Embeddings:
    embedding_model = "test-embedding"

    def get_model_name(self):
        return self.embedding_model

    def get_embedding_dimension(self):
        return 16

    def generate_embeddings(self, chunks):
        return [
            EmbeddedChunk(
                chunk=chunk,
                embedding=np.ones(16, dtype=np.float32),
                embedding_model=self.embedding_model,
            )
            for chunk in chunks
        ]


def _service(data_dir):
    embeddings = _Embeddings()
    store = FAISSVectorStore(
        index_path=str(data_dir / "faiss.index"),
        meta_db_path=str(data_dir / "memory.db"),
        embedding_dim=embeddings.get_embedding_dimension(),
    )
    service = CourseMaterialService(
        vector_store=store,
        embedding_generator=embeddings,
        data_dir=str(data_dir),
        document_processor=_TextProcessor(),
    )
    return store, service


@pytest.fixture()
def version_db(tmp_path):
    path = str(tmp_path / "versions.db")
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY, course_id TEXT NOT NULL
        );
        INSERT INTO documents VALUES ('doc-a', 'course-1');
        INSERT INTO documents VALUES ('doc-b', 'course-1');
        INSERT INTO documents VALUES ('doc-x', 'course-2');
        """
    )
    conn.commit()
    conn.close()
    ensure_material_version_tables(path)
    return path


def test_record_and_list_versions_numbers_sequentially(version_db):
    first = record_material_version(
        version_db, "doc-a", "notes.txt", "hash-1", "Initial upload",
        course_id="course-1",
    )
    second = record_material_version(
        version_db, "doc-a", "notes.txt", "hash-2", "Replaced content",
        course_id="course-1",
    )
    assert first["version_number"] == 1
    assert second["version_number"] == 2

    versions = list_material_versions(version_db, "doc-a")
    assert [item["version_number"] for item in versions] == [1, 2]
    assert [item["file_hash"] for item in versions] == ["hash-1", "hash-2"]
    assert versions[1]["changelog"] == "Replaced content"
    assert current_version_number(version_db, "doc-a") == 2
    assert current_version_number(version_db, "doc-b") == 0


def test_lineage_continues_across_replacement_documents(version_db):
    record_material_version(
        version_db, "doc-a", "v1.txt", "hash-1", "Initial upload",
        course_id="course-1",
    )
    lineage = resolve_lineage_id(version_db, "doc-a")
    assert lineage == "doc-a"

    # The replacement file joins the same lineage under a new doc_id.
    record_material_version(
        version_db, "doc-b", "v2.txt", "hash-2", "Replaced doc-a",
        course_id="course-1", lineage_id=lineage,
    )

    # Both documents report the same two-version history.
    for doc_id in ("doc-a", "doc-b"):
        versions = list_material_versions(version_db, doc_id)
        assert [item["version_number"] for item in versions] == [1, 2]
        assert {item["doc_id"] for item in versions} == {"doc-a", "doc-b"}
    assert resolve_lineage_id(version_db, "doc-b") == "doc-a"
    assert current_version_number(version_db, "doc-b") == 2


def test_version_reads_are_course_scoped(version_db):
    record_material_version(
        version_db, "doc-x", "other.txt", "hash-x", "Upload",
        course_id="course-2",
    )
    # A material from another course cannot be read through course-1.
    with pytest.raises(AuthorizationError, match="does not belong"):
        list_material_versions(version_db, "doc-x", course_id="course-1")
    # The owning course reads it fine.
    assert len(list_material_versions(version_db, "doc-x", course_id="course-2")) == 1
    # Unknown material raises NotFoundError.
    with pytest.raises(NotFoundError):
        list_material_versions(version_db, "missing", course_id="course-1")


def test_ensure_tables_is_additive_and_idempotent(version_db):
    # Existing rows survive repeated ensure calls (guarded ALTERs only).
    record_material_version(
        version_db, "doc-a", "notes.txt", "hash-1", "Initial upload",
    )
    ensure_material_version_tables(version_db)
    ensure_material_version_tables(version_db)
    versions = list_material_versions(version_db, "doc-a")
    assert len(versions) == 1
    # The upgraded schema exposes the lineage/course columns.
    with sqlite3.connect(version_db) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(material_versions)")}
    assert {"lineage_id", "course_id"} <= columns


def test_legacy_schema_without_lineage_columns_is_upgraded(tmp_path):
    path = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE material_versions (
            version_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            version_number INTEGER NOT NULL,
            filename TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            changelog TEXT
        );
        """
    )
    conn.commit()
    conn.close()

    ensure_material_version_tables(path)
    row = record_material_version(
        path, "doc-a", "old.txt", "hash-old", "Backfilled", course_id="course-1",
    )
    assert row["version_number"] == 1
    assert row["lineage_id"] == "doc-a"
    assert len(list_material_versions(path, "doc-a")) == 1


# ---------------------------------------------------------------------------
# Integration: import + replace write version history
# ---------------------------------------------------------------------------

def test_import_and_replace_record_version_history(tmp_path):
    store, service = _service(tmp_path)
    store.ensure_course("course-a", title="Course A")

    imported = service.import_document("original.txt", b"first version", "course-a")
    old_id = imported["document"]["doc_id"]

    # Import records v1 (even for materials imported before this feature
    # existed, replace backfills — verified separately below).
    versions = list_material_versions(str(store.meta_db_path), old_id)
    assert len(versions) == 1
    assert versions[0]["version_number"] == 1
    assert versions[0]["changelog"] == "Initial upload"
    assert versions[0]["filename"] == "original.txt"

    replaced = service.replace_material(
        old_id, "course-a", "replacement.txt", b"second version"
    )
    new_id = replaced["document"]["doc_id"]

    # One lineage, two versions: v1 = original file, v2 = replacement file.
    for doc_id in (old_id, new_id):
        history = list_material_versions(str(store.meta_db_path), doc_id)
        assert [item["version_number"] for item in history] == [1, 2]
        assert history[0]["filename"] == "original.txt"
        assert history[1]["filename"] == "replacement.txt"
        assert "Replaced original.txt" in history[1]["changelog"]

    # Version history survives a store restart.
    store._db.close()
    reopened_store, reopened_service = _service(tmp_path)
    history = list_material_versions(str(reopened_store.meta_db_path), new_id)
    assert [item["version_number"] for item in history] == [1, 2]
    reopened_store._db.close()


def test_replace_backfills_version_for_pre_feature_material(tmp_path):
    store, service = _service(tmp_path)
    store.ensure_course("course-a", title="Course A")

    imported = service.import_document("legacy.txt", b"old content", "course-a")
    old_id = imported["document"]["doc_id"]
    # Simulate a material imported before version recording existed.
    with sqlite3.connect(store.meta_db_path) as conn:
        conn.execute(
            "DELETE FROM material_versions WHERE doc_id = ?", (old_id,)
        )
        conn.commit()
    assert list_material_versions(str(store.meta_db_path), old_id) == []

    replaced = service.replace_material(
        old_id, "course-a", "new.txt", b"new content"
    )
    new_id = replaced["document"]["doc_id"]
    history = list_material_versions(str(store.meta_db_path), new_id)
    assert [item["version_number"] for item in history] == [1, 2]
    assert "recorded when a replacement" in history[0]["changelog"]
    store._db.close()


def test_failed_replacement_does_not_append_a_version(tmp_path):
    store, service = _service(tmp_path)
    store.ensure_course("course-a", title="Course A")
    imported = service.import_document("original.txt", b"first version", "course-a")
    old_id = imported["document"]["doc_id"]
    before = list_material_versions(str(store.meta_db_path), old_id)

    class _FailProcessor(_TextProcessor):
        def process_document(self, file_path):
            raise ValueError("synthetic failure")

    service.document_processor = _FailProcessor()
    with pytest.raises(RuntimeError):
        service.replace_material(old_id, "course-a", "broken.txt", b"whatever")

    after = list_material_versions(str(store.meta_db_path), old_id)
    # The seed row may have been written before processing, but no row for
    # the failed replacement document may exist.
    assert all(item["filename"] == "original.txt" for item in after)
    assert len(after) <= len(before) + 1
    original = service._get_document(old_id)
    assert original["governance_status"] != "archived"
    store._db.close()
