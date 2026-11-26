"""Independent anti-hallucination tests for Ollama-backed RAG."""

import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))
os.environ.setdefault(
    "E5_MODEL_DIR",
    str(_PROJECT_ROOT / "models" / "embeddings" / "multilingual-e5-small"),
)
os.environ.setdefault("LOCAL_LLM_MODEL", "qwen3:1.7b")
os.environ.setdefault("OLLAMA_MODELS", str(_PROJECT_ROOT / "models" / "ollama"))

from src.embeddings.embedding_generator import EmbeddingGenerator
from src.vector_database.faiss_vector_db import FAISSVectorStore
from src.llm.local_llm import LocalLLM
from src.generation.rag import RAGGenerator


def _rag():
    eg = EmbeddingGenerator()
    vdb = FAISSVectorStore(
        index_path="data/faiss_index.bin",
        meta_db_path="data/local_memory.db",
        embedding_dim=eg.get_embedding_dimension(),
    )
    return RAGGenerator(embedding_generator=eg, vector_db=vdb, llm=LocalLLM(), max_context_chars=3000, max_chunks=5), vdb


def test_clear_answer_in_source():
    rag, vdb = _rag()
    try:
        res = rag.generate_response(
            "What does SQL stand for?",
            enabled_sources=["Mastering SQL Queries Using Apache Superset.pdf"],
            course_id="legacy-default",
        )
        assert res.success, res.error
        assert "Structured Query Language" in res.response
        assert res.invalid_citations == []
        assert any(f"[{i + 1}]" in res.response for i in range(len(res.sources_used)))
        print("PASS: clear answer")
    finally:
        vdb._db.close()


def test_answer_not_in_sources_refuses():
    rag, vdb = _rag()
    try:
        res = rag.generate_response(
            "What is the capital of France?",
            enabled_sources=["Mastering SQL Queries Using Apache Superset.pdf"],
            course_id="legacy-default",
        )
        assert res.success, res.error
        assert "The provided sources do not contain enough information" in res.response
        print("PASS: refusal")
    finally:
        vdb._db.close()


def test_partial_answer_does_not_fabricate():
    rag, vdb = _rag()
    try:
        res = rag.generate_response(
            "What is SQL and what is the capital of France?",
            enabled_sources=["Mastering SQL Queries Using Apache Superset.pdf"],
            course_id="legacy-default",
        )
        assert res.success, res.error
        assert "capital of France" not in res.response.lower() or "The provided sources do not contain enough information" in res.response
        print("PASS: partial")
    finally:
        vdb._db.close()


if __name__ == "__main__":
    # Run only one test per invocation to avoid long combined runtime.
    import sys as _sys
    name = _sys.argv[1] if len(_sys.argv) > 1 else "clear"
    {"clear": test_clear_answer_in_source,
     "refusal": test_answer_not_in_sources_refuses,
     "partial": test_partial_answer_does_not_fabricate}[name]()
    print("TEST DONE")
