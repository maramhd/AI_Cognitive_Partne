"""Tests for moving an ingested material between courses."""

import sqlite3

import pytest

from src.courses.course_material_service import CourseMaterialService


def _make_store(tmp_path, monkeypatch):
    from src.vector_database.faiss_vector_db import FAISSVectorStore

    monkeypatch.setattr(
        "src.courses.course_material_service.FAISSVectorStore", FAISSVectorStore
    )
    store = FAISSVectorStore(
        index_path=tmp_path / "faiss_index.bin",
        meta_db_path=tmp_path / "local_memory.db",
        embedding_dim=384,
    )
    return store


def test_move_material_preserves_chunks_and_updates_course(tmp_path, monkeypatch):
    store = _make_store(tmp_path, monkeypatch)
    for course_id in ("course-a", "course-b"):
        store.ensure_course(course_id, f"Course {course_id}")
    service = CourseMaterialService(
        vector_store=store,
        embedding_generator=object(),
        data_dir=str(tmp_path),
        document_processor=object(),
    )
    doc_id = store.register_document(
        filename="lecture.m4v",
        file_hash="hash-1",
        file_size=1024,
        source_type="video",
        total_pages=0,
        course_id="course-a",
        governance_status="pending_review",
        metadata={"processing_status": "ready", "embedding_model": "intfloat/multilingual-e5-small"},
        status="ready",
        enabled=False,
    )
    store.insert_embeddings(
        [
            type(
                "Embedded",
                (),
                {
                    "chunk": type(
                        "Chunk",
                        (),
                        {
                            "chunk_id": "chunk-1",
                            "content": "lecture text",
                            "source_file": "lecture.m4v",
                            "source_type": "video",
                            "page_number": None,
                            "chunk_index": 0,
                            "start_char": 0,
                            "end_char": 12,
                            "metadata": {"course_id": "course-a"},
                        },
                    )(),
                    "embedding": [0.1] * 384,
                    "embedding_model": "intfloat/multilingual-e5-small",
                    "to_vector_db_format": lambda self: {},
                },
            )()
        ],
        doc_id=doc_id,
        source_file="lecture.m4v",
        source_type="video",
        embedding_model="intfloat/multilingual-e5-small",
        course_id="course-a",
    )
    service._upsert_course_material_row(
        doc_id=doc_id,
        course_id="course-a",
        filename="lecture.m4v",
        file_hash="hash-1",
        file_size=1024,
        source_type="video",
        status="ready",
        chunk_count=1,
    )

    moved = service.move_material(doc_id, "course-a", "course-b")

    assert moved["course_id"] == "course-b"
    chunks = store.get_chunks_for_document(doc_id)
    assert len(chunks) == 1
    assert chunks[0]["content"] == "lecture text"
    assert chunks[0]["metadata"]["course_id"] == "course-b"
    assert moved["metadata"]["moved_from_course"] == "course-a"
    assert moved["status"] == "ready"

    conn = sqlite3.connect(str(store.meta_db_path))
    try:
        row = conn.execute(
            "SELECT course_id, governance_status FROM course_materials WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
        assert row == ("course-b", "pending_review")
    finally:
        conn.close()


def test_move_material_rejects_unknown_target(tmp_path, monkeypatch):
    store = _make_store(tmp_path, monkeypatch)
    store.ensure_course("course-a", "Course A")
    service = CourseMaterialService(
        vector_store=store,
        embedding_generator=object(),
        data_dir=str(tmp_path),
        document_processor=object(),
    )
    doc_id = store.register_document(
        filename="lecture.m4v",
        file_hash="hash-2",
        file_size=1024,
        source_type="video",
        total_pages=0,
        course_id="course-a",
        governance_status="pending_review",
        metadata={"processing_status": "ready"},
        status="ready",
        enabled=False,
    )
    with pytest.raises(ValueError, match="Unknown target course"):
        service.move_material(doc_id, "course-a", "missing-course")
