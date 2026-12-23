"""
Lightweight, reproducible RAG quality evaluation harness.

All collaborators are in-memory fakes: no Ollama server, no embedding model,
no network access and no model downloads. The production RAGGenerator is
exercised unchanged, including its citation validation and grounding logic.

Dimensions covered:
  - correctness: the answer contains a grounded fact from retrieved context
  - citation accuracy: citations are present, valid and traceable to sources
  - relevance: retrieval receives the query vector and the requested course id
  - abstention: empty retrieval triggers refusal without calling the LLM

Extend GOLDEN_CASES with new query/context/answer triples to grow the suite.
"""

from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from src.generation.rag import RAGGenerator, ensure_response_has_citations
from src.llm.local_llm import LLMResponse

ACTIVE_MODEL = "intfloat/multilingual-e5-small"
COURSE_ID = "course-eval-001"
TOP_K = 10

GOLDEN_CASES: List[Dict[str, str]] = [
    {
        "id": "passing_grade",
        "query": "What is the passing grade for the course?",
        "context": "The passing grade for the course is 70 percent.",
        "grounded_fact": "70 percent",
        "answer": "The passing grade for the course is 70 percent [1].",
        "source_file": "syllabus.pdf",
    },
    {
        "id": "final_exam_date",
        "query": "When is the final exam scheduled?",
        "context": "The final exam is scheduled for June 15.",
        "grounded_fact": "June 15",
        "answer": "The final exam is scheduled for June 15 [1].",
        "source_file": "calendar.pdf",
    },
    {
        "id": "statistics_instructor",
        "query": "Who teaches the statistics course?",
        "context": "Dr. Elena Petrov teaches the statistics course.",
        "grounded_fact": "Dr. Elena Petrov",
        "answer": "Dr. Elena Petrov teaches the statistics course [1].",
        "source_file": "staff_notes.docx",
    },
    {
        "id": "late_policy",
        "query": "What is the late policy for assignments?",
        "context": "Late assignments lose 10 percent per day.",
        "grounded_fact": "10 percent per day",
        "answer": "Late assignments lose 10 percent per day [1].",
        "source_file": "syllabus.pdf",
    },
]


class FakeEmbeddingGenerator:
    """Duck-typed EmbeddingGenerator that records query calls."""

    def __init__(self, model_name: str = ACTIVE_MODEL) -> None:
        self.model_name = model_name
        self.query_calls: List[str] = []
        self.query_vectors: List[List[float]] = []

    def get_model_name(self) -> str:
        return self.model_name

    def generate_query_embedding(self, query: str) -> List[float]:
        self.query_calls.append(query)
        vector = [1.0, 0.0, 0.0]
        self.query_vectors.append(vector)
        return vector


class FakeFAISSVectorStore:
    """Duck-typed FAISSVectorStore returning a fixed list of results."""

    def __init__(self, results: Optional[List[Dict[str, Any]]] = None) -> None:
        self.results = list(results or [])
        self.models = [ACTIVE_MODEL]
        self.meta_db_path = "unused-evaluation.db"
        self.model_course_id: Optional[str] = None
        self.search_calls: List[Dict[str, Any]] = []

    def get_embedding_models(self, course_id: Optional[str] = None) -> List[str]:
        self.model_course_id = course_id
        return list(self.models)

    def search(self, **kwargs: Any) -> List[Dict[str, Any]]:
        self.search_calls.append(kwargs)
        return list(self.results)


class FakeLocalLLM:
    """Duck-typed LocalLLM with a deterministic canned answer."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: List[Dict[str, Any]] = []

    def generate_with_system(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        self.calls.append({
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        })
        return LLMResponse(
            content=self.content,
            model="fake-local-llm",
            completion_tokens=8,
            latency_seconds=0.0,
            backend="fake",
        )


def _retrieved_chunk(case: Dict[str, str]) -> Dict[str, Any]:
    return {
        "id": f"chunk-{case['id']}",
        "doc_id": f"doc-{case['id']}",
        "score": 0.91,
        "content": case["context"],
        "citation": {
            "source_file": case["source_file"],
            "source_type": "pdf",
            "page_number": 1,
            "chunk_index": 0,
            "start_char": 0,
            "end_char": len(case["context"]),
        },
        "metadata": {"course_id": COURSE_ID},
        "embedding_model": ACTIVE_MODEL,
    }


def _run_case(
    case: Dict[str, str],
    *,
    answer: Optional[str] = None,
    retrieved: bool = True,
) -> Any:
    """Run the real RAGGenerator with fakes and return result plus collaborators."""
    embeddings = FakeEmbeddingGenerator()
    store = FakeFAISSVectorStore([_retrieved_chunk(case)] if retrieved else [])
    llm = FakeLocalLLM(answer if answer is not None else case["answer"])
    rag = RAGGenerator(embeddings, store, llm=llm)

    # Prevent any real DB lookup for teacher guidance during the evaluation.
    with patch("src.generation.rag.get_active_course_ai_prompt", return_value=None):
        result = rag.generate_response(case["query"], course_id=COURSE_ID, top_k=TOP_K)
    return result, embeddings, store, llm


@pytest.mark.parametrize("case", GOLDEN_CASES, ids=[c["id"] for c in GOLDEN_CASES])
def test_correctness_answer_contains_grounded_fact(case: Dict[str, str]) -> None:
    """Correctness: the answer reproduces a fact present in the retrieved context."""
    result, _embeddings, _store, llm = _run_case(case)

    assert result.success
    assert result.error is None
    assert case["grounded_fact"] in result.response
    assert result.response == case["answer"]
    assert len(llm.calls) == 1


def test_citation_accuracy_uses_a_valid_source_reference() -> None:
    """Citation accuracy: the answer cites [1] and it maps to the retrieved source."""
    case = GOLDEN_CASES[0]
    result, _embeddings, _store, _llm = _run_case(case)

    assert "[1]" in result.response
    assert result.invalid_citations == []
    assert len(result.sources_used) == 1
    assert result.sources_used[0]["reference"] == "[1]"
    assert result.sources_used[0]["source_file"] == case["source_file"]
    assert result.sources_used[0]["content"] == case["context"]


def test_citation_accuracy_detects_an_invalid_reference() -> None:
    """Citation accuracy: references outside the retrieved source list are flagged."""
    case = GOLDEN_CASES[0]
    result, _embeddings, _store, _llm = _run_case(
        case, answer="Unsupported detail [7]."
    )

    assert "[7]" in result.response
    assert result.invalid_citations == [7]


def test_missing_inline_citation_gets_retrieved_source_references() -> None:
    case = GOLDEN_CASES[0]
    result, _embeddings, _store, _llm = _run_case(
        case, answer="The passing grade is 70 percent."
    )

    assert result.response.endswith("Sources: [1]")
    assert result.invalid_citations == []


def test_valid_inline_citation_does_not_get_a_duplicate_source_footer() -> None:
    sources = [{"reference": "[1]"}, {"reference": "[2]"}]

    assert ensure_response_has_citations(
        "The answer is supported [2].", sources
    ) == "The answer is supported [2]."


def test_missing_citation_footer_uses_the_student_query_language() -> None:
    sources = [{"reference": "[1]"}]

    assert ensure_response_has_citations(
        "الإجابة موجودة في المادة.", sources, "ما الإجابة؟"
    ).endswith("المصادر: [1]")


def test_relevance_retrieval_uses_query_and_course_id() -> None:
    """Relevance: the query is embedded and retrieval is scoped to the course."""
    case = GOLDEN_CASES[1]
    result, embeddings, store, _llm = _run_case(case)

    assert result.success
    assert embeddings.query_calls == [case["query"]]
    assert store.model_course_id == COURSE_ID
    assert len(store.search_calls) == 1
    search_call = store.search_calls[0]
    assert search_call["query_vector"] == embeddings.query_vectors[0]
    assert search_call["course_id"] == COURSE_ID
    assert search_call["limit"] == TOP_K
    assert search_call["approved_only"] is True


def test_abstention_on_empty_retrieval_skips_llm() -> None:
    """Abstention: no retrieved evidence means refusal and no LLM generation."""
    case = GOLDEN_CASES[2]
    result, _embeddings, store, llm = _run_case(case, retrieved=False)

    assert "couldn't find any relevant information" in result.response.lower()
    assert result.sources_used == []
    assert result.retrieval_count == 0
    assert len(store.search_calls) == 1
    assert llm.calls == []
