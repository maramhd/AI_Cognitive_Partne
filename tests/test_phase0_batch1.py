"""Phase 0 Batch 1 regression tests (isolated temp storage)."""

import os
import sys
import tempfile
import shutil
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.vector_database.faiss_vector_db import FAISSVectorStore


def _make_chunk(source_file, idx, chunk_id=None):
    class C:
        pass
    c = C()
    c.content = f"content {idx} from {source_file}"
    c.source_file = source_file
    c.source_type = "pdf"
    c.page_number = 1
    c.chunk_index = idx
    c.start_char = 0
    c.end_char = 10
    c.chunk_id = chunk_id or f"{source_file}_{idx}"
    c.metadata = {}
    return c


def _make_ec(chunk, vec):
    class EC:
        pass
    ec = EC()
    ec.chunk = chunk
    ec.embedding = np.array(vec, dtype=np.float32)
    return ec


def test_source_scoped_retrieval_not_in_global_topk():
    tmp = tempfile.mkdtemp()
    try:
        idx = os.path.join(tmp, "t.index")
        db = os.path.join(tmp, "t.db")
        store = FAISSVectorStore(index_path=idx, meta_db_path=db, embedding_dim=4)

        doc_a = store.register_document(filename="A.pdf", file_hash="ha", file_size=1, source_type="pdf", total_pages=1)
        doc_b = store.register_document(filename="B.pdf", file_hash="hb", file_size=1, source_type="pdf", total_pages=1)

        # A dominates global top-k
        ecs_a = []
        for i in range(15):
            ecs_a.append(_make_ec(_make_chunk("A.pdf", i), [0.99, 0.01, 0.0, 0.0]))
        store.insert_embeddings(ecs_a, doc_id=doc_a, source_file="A.pdf", source_type="pdf", embedding_model="m")

        # B is relevant but not in global top-10
        ecs_b = [_make_ec(_make_chunk("B.pdf", 0), [0.5, 0.5, 0.0, 0.0])]
        store.insert_embeddings(ecs_b, doc_id=doc_b, source_file="B.pdf", source_type="pdf", embedding_model="m")

        qv = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        global_res = store.search(query_vector=qv, limit=10, enabled_sources=None)
        assert all(r["citation"]["source_file"] == "A.pdf" for r in global_res)
        assert not any(r["citation"]["source_file"] == "B.pdf" for r in global_res)

        scoped_res = store.search(query_vector=qv, limit=10, enabled_sources=["B.pdf"])
        assert len(scoped_res) == 1
        assert scoped_res[0]["citation"]["source_file"] == "B.pdf"

        # Empty filter must not fall back to global
        empty_res = store.search(query_vector=qv, limit=10, enabled_sources=[])
        assert empty_res == []

        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_delete_one_source_does_not_affect_other():
    tmp = tempfile.mkdtemp()
    try:
        idx = os.path.join(tmp, "t.index")
        db = os.path.join(tmp, "t.db")
        store = FAISSVectorStore(index_path=idx, meta_db_path=db, embedding_dim=4)

        doc_a = store.register_document(filename="A.pdf", file_hash="ha", file_size=1, source_type="pdf", total_pages=1)
        doc_b = store.register_document(filename="B.pdf", file_hash="hb", file_size=1, source_type="pdf", total_pages=1)

        store.insert_embeddings([_make_ec(_make_chunk("A.pdf", 0), [1.0, 0.0, 0.0, 0.0])],
                                doc_id=doc_a, source_file="A.pdf", source_type="pdf", embedding_model="m")
        store.insert_embeddings([_make_ec(_make_chunk("B.pdf", 0), [0.0, 1.0, 0.0, 0.0])],
                                doc_id=doc_b, source_file="B.pdf", source_type="pdf", embedding_model="m")

        assert store.get_document_count() == 2
        assert store.get_chunk_count() == 2

        deleted = store.delete_document(doc_a)
        assert deleted == 1
        assert store.get_document_count() == 1
        assert store.get_chunk_count() == 1

        docs = store.list_documents()
        assert len(docs) == 1 and docs[0]["filename"] == "B.pdf"

        qv = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        res = store.search(query_vector=qv, limit=5, enabled_sources=None)
        assert all(r["citation"]["source_file"] == "B.pdf" for r in res) or res == []
        # B still retrievable by its own vector
        qv2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        res2 = store.search(query_vector=qv2, limit=5, enabled_sources=None)
        assert len(res2) == 1 and res2[0]["citation"]["source_file"] == "B.pdf"

        store._db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_session_isolation():
    import os as _os
    tmpdir = tempfile.mkdtemp()
    tmpdb = _os.path.join(tmpdir, "mem.db")
    try:
        from src.memory.sqlite_memory import SQLiteMemoryBackend
        import src.memory.memory_layer as ml
        orig = ml.SQLiteMemoryBackend
        ml.SQLiteMemoryBackend = lambda *a, **k: SQLiteMemoryBackend(db_path=tmpdb)

        m1 = ml.NotebookMemoryLayer(user_id="u1", session_id="session-1", create_new_session=False)
        m2 = ml.NotebookMemoryLayer(user_id="u2", session_id="session-2", create_new_session=False)

        assert m1.session_id == "session-1"
        assert m2.session_id == "session-2"
        assert m1.session_id != m2.session_id

        from src.generation.rag import RAGResult
        r1 = RAGResult(query="Q1", response="A1", sources_used=[], retrieval_count=1)
        m1.save_conversation_turn(r1)

        h1 = m1.sqlite_memory.get_conversation_history(user_id="u1", session_id="session-1")
        h2 = m2.sqlite_memory.get_conversation_history(user_id="u2", session_id="session-2")
        assert any(t.get("content") == "Q1" for t in h1)
        assert not any(t.get("content") == "Q1" for t in h2)

        ml.SQLiteMemoryBackend = orig
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    test_source_scoped_retrieval_not_in_global_topk()
    test_delete_one_source_does_not_affect_other()
    test_session_isolation()
    print("Phase 0 Batch 1 regression tests: PASS")
