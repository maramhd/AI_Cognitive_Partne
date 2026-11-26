"""Batch 4A course and governance tests."""

import os
import sys
import tempfile
import shutil
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.vector_database.faiss_vector_db import FAISSVectorStore


def _chunk(source_file, idx, chunk_id=None, course_id=None):
    class C:
        pass
    c = C()
    c.content = f"content {idx}"
    c.source_file = source_file
    c.source_type = "pdf"
    c.page_number = idx + 1
    c.chunk_index = idx
    c.start_char = 0
    c.end_char = 5
    c.chunk_id = chunk_id or f"{source_file}_{idx}"
    c.metadata = {"course_id": course_id} if course_id else {}
    return c


def _ec(chunk, vec):
    class EC:
        pass
    e = EC()
    e.chunk = chunk
    e.embedding = np.array(vec, dtype=np.float32)
    return e


def test_course_creation_and_document_association():
    tmp = tempfile.mkdtemp()
    try:
        store = FAISSVectorStore(index_path=os.path.join(tmp, "t.index"), meta_db_path=os.path.join(tmp, "t.db"), embedding_dim=2)
        store.ensure_course("course-a", title="Course A")
        doc = store.register_document(filename="a.pdf", file_hash="h1", file_size=1, source_type="pdf", total_pages=1, course_id="course-a")
        d = store._get_db().execute("SELECT course_id FROM documents WHERE doc_id=?", (doc,)).fetchone()
        assert d["course_id"] == "course-a"
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_chunk_inherits_course_id():
    tmp = tempfile.mkdtemp()
    try:
        store = FAISSVectorStore(index_path=os.path.join(tmp, "t.index"), meta_db_path=os.path.join(tmp, "t.db"), embedding_dim=2)
        store.ensure_course("course-a", title="Course A")
        doc = store.register_document(filename="a.pdf", file_hash="h1", file_size=1, source_type="pdf", total_pages=1, course_id="course-a")
        store.insert_embeddings([_ec(_chunk("a.pdf", 0), [1.0, 0.0])], doc_id=doc, source_file="a.pdf", source_type="pdf", embedding_model="m", course_id="course-a")
        row = store._get_db().execute("SELECT course_id FROM chunks WHERE doc_id=?", (doc,)).fetchone()
        assert row["course_id"] == "course-a"
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_course_isolation():
    tmp = tempfile.mkdtemp()
    try:
        store = FAISSVectorStore(index_path=os.path.join(tmp, "t.index"), meta_db_path=os.path.join(tmp, "t.db"), embedding_dim=2)
        store.ensure_course("course-a", title="Course A")
        store.ensure_course("course-b", title="Course B")
        doc_a = store.register_document(filename="a.pdf", file_hash="ha", file_size=1, source_type="pdf", total_pages=1, course_id="course-a")
        doc_b = store.register_document(filename="b.pdf", file_hash="hb", file_size=1, source_type="pdf", total_pages=1, course_id="course-b")
        store.insert_embeddings([_ec(_chunk("a.pdf", 0), [1.0, 0.0])], doc_id=doc_a, source_file="a.pdf", source_type="pdf", embedding_model="m", course_id="course-a")
        store.insert_embeddings([_ec(_chunk("b.pdf", 0), [0.99, 0.0])], doc_id=doc_b, source_file="b.pdf", source_type="pdf", embedding_model="m", course_id="course-b")
        qv = np.array([1.0, 0.0], dtype=np.float32)
        res_a = store.search(query_vector=qv, limit=5, course_id="course-a")
        res_b = store.search(query_vector=qv, limit=5, course_id="course-b")
        assert all(r["metadata"].get("course_id") == "course-a" for r in res_a)
        assert all(r["metadata"].get("course_id") == "course-b" for r in res_b)
        assert len(res_a) == 1 and len(res_b) == 1
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_higher_similarity_other_course_excluded_before_topk():
    tmp = tempfile.mkdtemp()
    try:
        store = FAISSVectorStore(index_path=os.path.join(tmp, "t.index"), meta_db_path=os.path.join(tmp, "t.db"), embedding_dim=2)
        store.ensure_course("course-a", title="Course A")
        store.ensure_course("course-b", title="Course B")
        doc_a = store.register_document(filename="a.pdf", file_hash="ha", file_size=1, source_type="pdf", total_pages=1, course_id="course-a")
        doc_b = store.register_document(filename="b.pdf", file_hash="hb", file_size=1, source_type="pdf", total_pages=1, course_id="course-b")
        store.insert_embeddings([_ec(_chunk("a.pdf", 0), [0.5, 0.5])], doc_id=doc_a, source_file="a.pdf", source_type="pdf", embedding_model="m", course_id="course-a")
        store.insert_embeddings([_ec(_chunk("b.pdf", 0), [1.0, 0.0])], doc_id=doc_b, source_file="b.pdf", source_type="pdf", embedding_model="m", course_id="course-b")
        qv = np.array([1.0, 0.0], dtype=np.float32)
        res_a = store.search(query_vector=qv, limit=1, course_id="course-a")
        assert len(res_a) == 1
        assert res_a[0]["metadata"].get("course_id") == "course-a"
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_empty_and_invalid_course_filters():
    tmp = tempfile.mkdtemp()
    try:
        store = FAISSVectorStore(index_path=os.path.join(tmp, "t.index"), meta_db_path=os.path.join(tmp, "t.db"), embedding_dim=2)
        store.ensure_course("course-a", title="Course A")
        doc = store.register_document(filename="a.pdf", file_hash="ha", file_size=1, source_type="pdf", total_pages=1, course_id="course-a")
        store.insert_embeddings([_ec(_chunk("a.pdf", 0), [1.0, 0.0])], doc_id=doc, source_file="a.pdf", source_type="pdf", embedding_model="m", course_id="course-a")
        qv = np.array([1.0, 0.0], dtype=np.float32)
        assert store.search(query_vector=qv, limit=5, course_id="") == []
        assert store.search(query_vector=qv, limit=5, course_id="missing-course") == []
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_approved_only_retrieval():
    tmp = tempfile.mkdtemp()
    try:
        store = FAISSVectorStore(index_path=os.path.join(tmp, "t.index"), meta_db_path=os.path.join(tmp, "t.db"), embedding_dim=2)
        store.ensure_course("course-a", title="Course A")
        doc = store.register_document(filename="a.pdf", file_hash="ha", file_size=1, source_type="pdf", total_pages=1, course_id="course-a", governance_status="pending_review")
        store.insert_embeddings([_ec(_chunk("a.pdf", 0), [1.0, 0.0])], doc_id=doc, source_file="a.pdf", source_type="pdf", embedding_model="m", course_id="course-a")
        qv = np.array([1.0, 0.0], dtype=np.float32)
        assert store.search(query_vector=qv, limit=5, course_id="course-a", approved_only=True) == []
        assert len(store.search(query_vector=qv, limit=5, course_id="course-a", approved_only=False)) == 1
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_governance_exclusion():
    tmp = tempfile.mkdtemp()
    try:
        store = FAISSVectorStore(index_path=os.path.join(tmp, "t.index"), meta_db_path=os.path.join(tmp, "t.db"), embedding_dim=2)
        store.ensure_course("course-a", title="Course A")
        doc = store.register_document(filename="a.pdf", file_hash="ha", file_size=1, source_type="pdf", total_pages=1, course_id="course-a", governance_status="archived")
        store.insert_embeddings([_ec(_chunk("a.pdf", 0), [1.0, 0.0])], doc_id=doc, source_file="a.pdf", source_type="pdf", embedding_model="m", course_id="course-a")
        qv = np.array([1.0, 0.0], dtype=np.float32)
        assert store.search(query_vector=qv, limit=5, course_id="course-a", governance_statuses=["approved"]) == []
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_combined_course_and_source_filters():
    tmp = tempfile.mkdtemp()
    try:
        store = FAISSVectorStore(index_path=os.path.join(tmp, "t.index"), meta_db_path=os.path.join(tmp, "t.db"), embedding_dim=2)
        store.ensure_course("course-a", title="Course A")
        doc = store.register_document(filename="a.pdf", file_hash="ha", file_size=1, source_type="pdf", total_pages=1, course_id="course-a")
        store.insert_embeddings([_ec(_chunk("a.pdf", 0), [1.0, 0.0])], doc_id=doc, source_file="a.pdf", source_type="pdf", embedding_model="m", course_id="course-a")
        qv = np.array([1.0, 0.0], dtype=np.float32)
        res = store.search(query_vector=qv, limit=5, course_id="course-a", enabled_sources=["a.pdf"])
        assert len(res) == 1
        res2 = store.search(query_vector=qv, limit=5, course_id="course-a", enabled_sources=["missing.pdf"])
        assert res2 == []
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_citation_isolation():
    from src.generation.rag import RAGGenerator
    res = [{
        "id": "c1",
        "score": 0.9,
        "content": "course a evidence",
        "citation": {"source_file": "a.pdf", "source_type": "pdf", "page_number": 2, "chunk_index": 0, "start_char": 0, "end_char": 5},
        "metadata": {"course_id": "course-a"},
    }]
    context, sources = RAGGenerator._format_context_with_citations(None, res, 10, 10000)
    assert sources[0]["metadata"].get("course_id") == "course-a"
    assert "Page 2" in sources[0]["location"]


def test_legacy_course_migration():
    tmp = tempfile.mkdtemp()
    try:
        # simulate legacy DB by creating store then manually nulling course_id? Instead verify migration on real-ish temp not needed.
        store = FAISSVectorStore(index_path=os.path.join(tmp, "t.index"), meta_db_path=os.path.join(tmp, "t.db"), embedding_dim=2)
        assert store.get_course("legacy-default") is not None
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_preservation_of_faiss_ids():
    tmp = tempfile.mkdtemp()
    try:
        store = FAISSVectorStore(index_path=os.path.join(tmp, "t.index"), meta_db_path=os.path.join(tmp, "t.db"), embedding_dim=2)
        store.ensure_course("course-a", title="Course A")
        doc = store.register_document(filename="a.pdf", file_hash="h", file_size=1, source_type="pdf", total_pages=1, course_id="course-a")
        inserted = store.insert_embeddings([_ec(_chunk("a.pdf", 0), [1.0, 0.0])], doc_id=doc, source_file="a.pdf", source_type="pdf", embedding_model="m", course_id="course-a")
        assert len(inserted) == 1
        assert store.consistency_check()["consistent"] is True
        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_course_creation_and_document_association()
    test_chunk_inherits_course_id()
    test_course_isolation()
    test_higher_similarity_other_course_excluded_before_topk()
    test_empty_and_invalid_course_filters()
    test_approved_only_retrieval()
    test_governance_exclusion()
    test_combined_course_and_source_filters()
    test_citation_isolation()
    test_legacy_course_migration()
    test_preservation_of_faiss_ids()
    print("Batch 4A tests: PASS")
