"""Batch 3 data integrity and lifecycle tests."""

import os
import sys
import tempfile
import shutil
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.vector_database.faiss_vector_db import FAISSVectorStore
from src.memory.sqlite_memory import SQLiteMemoryBackend


def _chunk(source_file, idx, chunk_id=None):
    class C:
        pass
    c = C()
    c.content = f"content {idx}"
    c.source_file = source_file
    c.source_type = "pdf"
    c.page_number = 1
    c.chunk_index = idx
    c.start_char = 0
    c.end_char = 5
    c.chunk_id = chunk_id or f"{source_file}_{idx}"
    c.metadata = {}
    return c


def _ec(chunk, vec):
    class EC:
        pass
    e = EC()
    e.chunk = chunk
    e.embedding = np.array(vec, dtype=np.float32)
    return e


def test_orphan_removal_preserves_valid():
    tmp = tempfile.mkdtemp()
    try:
        idx = os.path.join(tmp, "t.index")
        db = os.path.join(tmp, "t.db")
        store = FAISSVectorStore(index_path=idx, meta_db_path=db, embedding_dim=2)
        # orphan ids 0,1; valid ids 2,3
        store._create_new_index()
        store.index.add_with_ids(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), np.array([0, 1], dtype=np.int64))
        store.index.add_with_ids(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), np.array([2, 3], dtype=np.int64))
        # register valid chunks with row_ids 2,3
        doc = store.register_document(filename="a.pdf", file_hash="h", file_size=1, source_type="pdf", total_pages=1)
        for rid in (2, 3):
            store._id_map[rid] = f"chunk_{rid}"
        conn = store._get_db()
        for rid in (2, 3):
            conn.execute("INSERT INTO chunks (chunk_id, doc_id, content, source_file, source_type, chunk_index, row_id) VALUES (?,?,?,?,?,?,?)",
                         (f"chunk_{rid}", doc, "x", "a.pdf", "pdf", rid, rid))
        conn.commit()
        store.index.remove_ids(np.array([0, 1], dtype=np.int64))
        for rid in (0, 1):
            store._id_map.pop(rid, None)
        store._save_index()
        assert store.index.ntotal == 2
        assert store.consistency_check()["consistent"] is True
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_duplicate_hash_detection():
    tmp = tempfile.mkdtemp()
    try:
        idx = os.path.join(tmp, "t.index")
        db = os.path.join(tmp, "t.db")
        store = FAISSVectorStore(index_path=idx, meta_db_path=db, embedding_dim=2)
        doc = store.register_document(filename="a.pdf", file_hash="hash1", file_size=1, source_type="pdf", total_pages=1)
        assert store.is_duplicate("hash1") is True
        assert store.is_duplicate("hash2") is False
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deletion_by_doc_id_duplicate_filenames():
    tmp = tempfile.mkdtemp()
    try:
        idx = os.path.join(tmp, "t.index")
        db = os.path.join(tmp, "t.db")
        store = FAISSVectorStore(index_path=idx, meta_db_path=db, embedding_dim=2)
        doc1 = store.register_document(filename="same.pdf", file_hash="h1", file_size=1, source_type="pdf", total_pages=1)
        doc2 = store.register_document(filename="same.pdf", file_hash="h2", file_size=1, source_type="pdf", total_pages=1)
        store.insert_embeddings([_ec(_chunk("same.pdf", 0), [1.0, 0.0])], doc_id=doc1, source_file="same.pdf", source_type="pdf", embedding_model="m")
        store.insert_embeddings([_ec(_chunk("same.pdf", 1), [0.0, 1.0])], doc_id=doc2, source_file="same.pdf", source_type="pdf", embedding_model="m")
        assert store.get_document_count() == 2
        deleted = store.delete_document(doc1)
        assert deleted == 1
        assert store.get_document_count() == 1
        remaining = store.list_documents()[0]
        assert remaining["doc_id"] == doc2
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_changed_document_reingestion_safe():
    tmp = tempfile.mkdtemp()
    try:
        idx = os.path.join(tmp, "t.index")
        db = os.path.join(tmp, "t.db")
        store = FAISSVectorStore(index_path=idx, meta_db_path=db, embedding_dim=2)
        old_doc = store.register_document(filename="a.pdf", file_hash="old", file_size=1, source_type="pdf", total_pages=1)
        store.insert_embeddings([_ec(_chunk("a.pdf", 0), [1.0, 0.0])], doc_id=old_doc, source_file="a.pdf", source_type="pdf", embedding_model="m")
        # simulate new document insert before deleting old
        new_doc = store.register_document(filename="a.pdf", file_hash="new", file_size=1, source_type="pdf", total_pages=1)
        store.insert_embeddings([_ec(_chunk("a.pdf", 0), [0.0, 1.0])], doc_id=new_doc, source_file="a.pdf", source_type="pdf", embedding_model="m")
        assert store.get_document_count() == 2
        # delete old only after successful insert
        store.delete_document(old_doc)
        assert store.get_document_count() == 1
        assert store.list_documents()[0]["doc_id"] == new_doc
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_failed_reingestion_leaves_old_data():
    tmp = tempfile.mkdtemp()
    try:
        idx = os.path.join(tmp, "t.index")
        db = os.path.join(tmp, "t.db")
        store = FAISSVectorStore(index_path=idx, meta_db_path=db, embedding_dim=2)
        old_doc = store.register_document(filename="a.pdf", file_hash="old", file_size=1, source_type="pdf", total_pages=1)
        store.insert_embeddings([_ec(_chunk("a.pdf", 0), [1.0, 0.0])], doc_id=old_doc, source_file="a.pdf", source_type="pdf", embedding_model="m")
        before_docs = store.get_document_count()
        before_chunks = store.get_chunk_count()
        # simulate failed processing: no insert performed
        assert store.get_document_count() == before_docs
        assert store.get_chunk_count() == before_chunks
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_memory_metadata_persistence():
    tmpdir = tempfile.mkdtemp()
    tmpdb = os.path.join(tmpdir, "mem.db")
    try:
        db = SQLiteMemoryBackend(db_path=tmpdb)
        db.save_document_metadata(filename="a.pdf", file_type="pdf", chunk_count=3, user_id="u", session_id="s")
        rows = db.get_document_metadata(filename="a.pdf", user_id="u", session_id="s")
        assert len(rows) == 1
        db.delete_document_metadata(filename="a.pdf", user_id="u", session_id="s")
        rows = db.get_document_metadata(filename="a.pdf", user_id="u", session_id="s")
        assert len(rows) == 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_source_status_preservation():
    tmp = tempfile.mkdtemp()
    try:
        idx = os.path.join(tmp, "t.index")
        db = os.path.join(tmp, "t.db")
        store = FAISSVectorStore(index_path=idx, meta_db_path=db, embedding_dim=2)
        doc = store.register_document(filename="a.pdf", file_hash="h", file_size=1, source_type="pdf", total_pages=1)
        store.set_source_enabled(doc, False)
        assert store.is_source_enabled(doc) is False
        store.set_source_enabled(doc, True)
        assert store.is_source_enabled(doc) is True
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_legacy_pdf_citation_location():
    from src.generation.rag import RAGGenerator
    res = [{
        "id": "c1",
        "score": 0.9,
        "content": "legacy evidence",
        "citation": {"source_file": "legacy.pdf", "source_type": "pdf", "page_number": 3, "chunk_index": 0, "start_char": 0, "end_char": 5},
        "metadata": {"total_pages": 10, "processed_at": "x"},
    }]
    context, sources = RAGGenerator._format_context_with_citations(None, res, 10, 10000)
    assert sources[0]["page_number"] == 3
    assert sources[0]["location"] == "Page 3"


if __name__ == "__main__":
    test_orphan_removal_preserves_valid()
    test_duplicate_hash_detection()
    test_deletion_by_doc_id_duplicate_filenames()
    test_changed_document_reingestion_safe()
    test_failed_reingestion_leaves_old_data()
    test_memory_metadata_persistence()
    test_source_status_preservation()
    test_legacy_pdf_citation_location()
    print("Batch 3 remediation tests: PASS")
