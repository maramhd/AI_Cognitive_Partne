from src.generation.rag import RAGGenerator


class StubEmbeddingGenerator:
    def __init__(self, model_name):
        self.model_name = model_name
        self.embedded_queries = []

    def get_model_name(self):
        return self.model_name

    def generate_query_embedding(self, query):
        self.embedded_queries.append(query)
        return [1.0, 0.0]


class StubVectorStore:
    def __init__(self, models):
        self.models = models
        self.model_course = None
        self.search_calls = []

    def get_embedding_models(self, course_id=None):
        self.model_course = course_id
        return self.models

    def search(self, **kwargs):
        self.search_calls.append(kwargs)
        return []


def test_incompatible_embedding_model_blocks_retrieval():
    embeddings = StubEmbeddingGenerator("deterministic-hash-fallback")
    vector_store = StubVectorStore(["intfloat/multilingual-e5-small"])
    rag = RAGGenerator(embeddings, vector_store)

    result = rag.generate_response("What does SQL stand for?", course_id="course-a")

    assert not result.success
    assert "Embedding backend unavailable" in result.response
    assert "intfloat/multilingual-e5-small" in result.response
    assert embeddings.embedded_queries == []
    assert vector_store.search_calls == []


def test_unknown_stored_embedding_model_blocks_retrieval():
    embeddings = StubEmbeddingGenerator("intfloat/multilingual-e5-small")
    vector_store = StubVectorStore([None])
    rag = RAGGenerator(embeddings, vector_store)

    result = rag.generate_response("What does SQL stand for?", course_id="course-a")

    assert not result.success
    assert "<unknown>" in result.response
    assert embeddings.embedded_queries == []
    assert vector_store.search_calls == []


def test_compatible_embedding_check_is_scoped_to_selected_course():
    embeddings = StubEmbeddingGenerator("intfloat/multilingual-e5-small")
    vector_store = StubVectorStore(["intfloat/multilingual-e5-small"])
    rag = RAGGenerator(embeddings, vector_store)

    result = rag.generate_response("What does SQL stand for?", course_id="course-a")

    assert result.success
    assert vector_store.model_course == "course-a"
    assert embeddings.embedded_queries == ["What does SQL stand for?"]
    assert vector_store.search_calls[0]["course_id"] == "course-a"
