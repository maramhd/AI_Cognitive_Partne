import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.embeddings.embedding_generator import EmbeddingGenerator


def test_deterministic_hash_model_option_never_attempts_e5(monkeypatch):
    monkeypatch.setenv(
        "EMBEDDING_MODEL",
        "deterministic-hash-fallback",
    )

    embeddings = EmbeddingGenerator()

    assert embeddings.get_model_name() == "deterministic-hash-fallback"
    assert embeddings.get_embedding_dimension() == 384


def test_explicit_multilingual_fastembed_uses_h_project_cache(monkeypatch):
    cache_path = (
        Path(__file__).resolve().parents[1]
        / ".test-runtime"
        / "full-ui-20261206-01"
        / "temp"
        / "fastembed-unit-cache"
    )
    received = {}

    class FakeTextEmbedding:
        def __init__(self, *, model_name, cache_dir):
            received["model_name"] = model_name
            received["cache_dir"] = cache_dir

        def embed(self, texts):
            for _ in texts:
                yield np.ones(384, dtype=np.float32)

    monkeypatch.setitem(
        sys.modules,
        "fastembed",
        SimpleNamespace(TextEmbedding=FakeTextEmbedding),
    )
    monkeypatch.setenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(cache_path))

    embeddings = EmbeddingGenerator()

    assert embeddings.get_backend() == "fastembed"
    assert embeddings.get_model_name() == (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    assert embeddings.generate_query_embedding("تحليل السوق").shape == (384,)
    assert received == {
        "model_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "cache_dir": str(cache_path),
    }


def test_explicit_fastembed_failure_does_not_silently_use_hash(monkeypatch):
    class FailingTextEmbedding:
        def __init__(self, **_kwargs):
            raise OSError("model files unavailable")

    monkeypatch.setitem(
        sys.modules,
        "fastembed",
        SimpleNamespace(TextEmbedding=FailingTextEmbedding),
    )
    monkeypatch.setenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )

    with pytest.raises(RuntimeError, match="Could not load embedding model"):
        EmbeddingGenerator()
