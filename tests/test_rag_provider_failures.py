"""RAG error handling tests; all collaborators are isolated in-memory fakes."""

from src.generation.rag import RAGGenerator
from src.llm.local_llm import LLMResponse


MODEL = "fake-embedding"
COURSE = "course-test"
CHUNK = {
    "id": "chunk-1",
    "doc_id": "doc-1",
    "score": 0.95,
    "content": "Market segmentation groups customers by shared needs.",
    "citation": {
        "source_file": "market-analysis.txt",
        "source_type": "txt",
        "chunk_index": 0,
        "start_char": 0,
        "end_char": 54,
    },
    "metadata": {"course_id": COURSE},
    "embedding_model": MODEL,
}


class Embeddings:
    def get_model_name(self):
        return MODEL

    def generate_query_embedding(self, _query):
        return [1.0, 0.0]


class VectorStore:
    meta_db_path = "unused-test-db"

    def get_embedding_models(self, course_id=None):
        return [MODEL]

    def search(self, **_kwargs):
        return [CHUNK]


class Provider:
    def __init__(self, *, response=None, raises=None):
        self.response = response
        self.raises = raises
        self.calls = 0
        self.call_kwargs = []

    def generate_with_system(self, **kwargs):
        self.calls += 1
        self.call_kwargs.append(kwargs)
        if self.raises:
            raise self.raises
        return self.response


def _rag(provider):
    return RAGGenerator(Embeddings(), VectorStore(), llm=provider)


def test_successful_response_is_visible_and_cites_retrieved_material():
    provider = Provider(response=LLMResponse(
        content="Market segmentation groups customers by shared needs [1].",
        model="fake-model",
        backend="fake",
    ))
    result = _rag(provider).generate_response(
        "What is market segmentation?", course_id=COURSE,
        enabled_sources=["market-analysis.txt"],
    )
    assert result.success
    assert "Market segmentation" in result.response
    assert result.sources_used[0]["source_file"] == "market-analysis.txt"
    assert result.invalid_citations == []


def test_empty_provider_response_is_an_error_not_an_answer():
    provider = Provider(response=LLMResponse(
        content="", model="fake-model", backend="fake"
    ))
    result = _rag(provider).generate_response(
        "What is market segmentation?", course_id=COURSE,
        enabled_sources=["market-analysis.txt"],
    )
    assert not result.success
    assert result.error
    assert "empty response" in result.error.lower()


def test_unavailable_provider_error_is_returned_to_the_ui():
    provider = Provider(response=LLMResponse(
        content="", model="qwen3:1.7b",
        error="Ollama model 'qwen3:1.7b' is not available. Run ollama pull qwen3:1.7b.",
        backend="ollama",
    ))
    result = _rag(provider).generate_response(
        "What is market segmentation?", course_id=COURSE,
        enabled_sources=["market-analysis.txt"],
    )
    assert not result.success
    assert "ollama model" in result.response.lower()
    assert "ollama pull" in result.error.lower()


def test_provider_timeout_returns_actionable_error_without_retrying():
    provider = Provider(raises=TimeoutError("request timed out"))
    result = _rag(provider).generate_response(
        "What is market segmentation?", course_id=COURSE,
        enabled_sources=["market-analysis.txt"],
    )
    assert not result.success
    assert "timed out" in result.response.lower()
    assert "ollama" in result.response.lower()
    assert provider.calls == 1


def test_saved_teacher_guidance_reaches_generation_system_prompt(tmp_path):
    import sqlite3

    from src.courses.course_ai_prompt_service import (
        ensure_course_ai_prompt_tables,
        set_course_ai_prompt,
    )

    db_path = str(tmp_path / "teacher-guidance.db")
    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE courses (course_id TEXT PRIMARY KEY)")
        connection.execute("INSERT INTO courses VALUES (?)", (COURSE,))
    ensure_course_ai_prompt_tables(db_path)
    set_course_ai_prompt(
        db_path=db_path,
        course_id=COURSE,
        created_by="teacher-test",
        title="Test guidance",
        system_prompt="Use the source text and cite each factual answer.",
    )
    provider = Provider(response=LLMResponse(
        content="Market segmentation groups customers by shared needs [1].",
        model="fake-model",
        backend="fake",
    ))

    result = _rag(provider).generate_response(
        "What is market segmentation?",
        course_id=COURSE,
        enabled_sources=["market-analysis.txt"],
        db_path=db_path,
    )

    assert result.success
    system_prompt = provider.call_kwargs[0]["system_prompt"]
    assert "Use the source text and cite each factual answer." in system_prompt
    assert "NON-OVERRIDABLE RULES" in system_prompt
