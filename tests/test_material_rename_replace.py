import sqlite3
from pathlib import Path

import numpy as np

from src.courses.course_material_service import CourseMaterialService
from src.courses.course_structure_service import ensure_course_structure_tables
from src.document_processing.doc_processor import DocumentChunk
from src.embeddings.embedding_generator import EmbeddedChunk
from src.vector_database.faiss_vector_db import FAISSVectorStore


class _TextProcessor:
    def process_document(self, file_path):
        content = Path(file_path).read_text(encoding="utf-8")
        if content == "PROCESSING-FAIL":
            raise ValueError("synthetic extraction failure")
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


def test_rename_updates_file_citations_and_persists(tmp_path):
    store, service = _service(tmp_path)
    store.ensure_course("course-a", title="Course A")
    imported = service.import_document("original.txt", b"lesson content", "course-a")
    doc_id = imported["document"]["doc_id"]
    old_path = service._resolve_file_path(imported["document"])

    ensure_course_structure_tables(str(store.meta_db_path))
    with sqlite3.connect(store.meta_db_path) as conn:
        conn.execute(
            """INSERT INTO course_material_links
               (doc_id, course_id, display_name, updated_at)
               VALUES (?, ?, ?, 'now')""",
            (doc_id, "course-a", "original.txt"),
        )

    renamed = service.rename_material(doc_id, "course-a", "renamed.txt")
    new_path = service._resolve_file_path(renamed)
    assert renamed["filename"] == "renamed.txt"
    assert not old_path.exists()
    assert new_path and new_path.read_text(encoding="utf-8") == "lesson content"

    with sqlite3.connect(store.meta_db_path) as conn:
        assert conn.execute(
            "SELECT source_file FROM chunks WHERE doc_id = ?", (doc_id,)
        ).fetchone()[0] == "renamed.txt"
        assert conn.execute(
            "SELECT filename FROM document_hashes WHERE doc_id = ?", (doc_id,)
        ).fetchone()[0] == "renamed.txt"
        assert conn.execute(
            "SELECT display_name FROM course_material_links WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()[0] == "renamed.txt"

    store._db.close()
    reopened_store, reopened_service = _service(tmp_path)
    persisted = reopened_service._get_document(doc_id)
    assert persisted["filename"] == "renamed.txt"
    assert reopened_service._resolve_file_path(persisted) == new_path
    assert reopened_store.consistency_check()["consistent"]
    reopened_store._db.close()


def test_replace_archives_old_version_only_after_success_and_keeps_files(tmp_path):
    store, service = _service(tmp_path)
    store.ensure_course("course-a", title="Course A")
    imported = service.import_document("original.txt", b"first version", "course-a")
    old_id = imported["document"]["doc_id"]
    service.approve(old_id)
    service.publish(old_id)

    ensure_course_structure_tables(str(store.meta_db_path))
    with sqlite3.connect(store.meta_db_path) as conn:
        conn.execute(
            """INSERT INTO course_material_links
               (doc_id, course_id, unit_id, lesson_id, concept_id,
                display_name, updated_at)
               VALUES (?, ?, 'unit-a', 'lesson-a', 'concept-a', 'Original', 'now')""",
            (old_id, "course-a"),
        )

    replaced = service.replace_material(
        old_id, "course-a", "replacement.txt", b"second version"
    )
    new_document = replaced["document"]
    old_document = replaced["archived_document"]
    assert new_document["status"] == "ready"
    assert new_document["governance_status"] == "pending_review"
    assert not new_document["enabled"]
    assert old_document["governance_status"] == "archived"
    assert not old_document["enabled"]
    assert old_document["metadata"]["superseded_by"] == new_document["doc_id"]
    assert service._resolve_file_path(old_document).read_text(encoding="utf-8") == "first version"
    assert service._resolve_file_path(new_document).read_text(encoding="utf-8") == "second version"

    with sqlite3.connect(store.meta_db_path) as conn:
        placement = conn.execute(
            """SELECT unit_id, lesson_id, concept_id, display_name
               FROM course_material_links WHERE doc_id = ?""",
            (new_document["doc_id"],),
        ).fetchone()
    assert placement == ("unit-a", "lesson-a", "concept-a", "Original")

    store._db.close()
    reopened_store, reopened_service = _service(tmp_path)
    persisted_old = reopened_service._get_document(old_id)
    persisted_new = reopened_service._get_document(new_document["doc_id"])
    assert persisted_old["governance_status"] == "archived"
    assert persisted_old["metadata"]["superseded_by"] == new_document["doc_id"]
    assert reopened_service._resolve_file_path(persisted_old).is_file()
    assert reopened_service._resolve_file_path(persisted_new).is_file()
    assert reopened_store.consistency_check()["consistent"]
    reopened_store._db.close()


def test_invalid_replacement_leaves_original_published_and_unchanged(tmp_path):
    store, service = _service(tmp_path)
    store.ensure_course("course-a", title="Course A")
    imported = service.import_document("original.txt", b"first version", "course-a")
    original_id = imported["document"]["doc_id"]
    service.approve(original_id)
    service.publish(original_id)
    original_path = service._resolve_file_path(imported["document"])

    try:
        service.replace_material(
            original_id, "course-a", "broken.txt", b"PROCESSING-FAIL"
        )
    except RuntimeError as error:
        assert "Could not process broken.txt" in str(error)
    else:
        raise AssertionError("An unprocessed replacement must not archive the original")

    original = service._get_document(original_id)
    assert original["governance_status"] == "approved"
    assert original["enabled"]
    assert original_path and original_path.exists()
    store._db.close()
