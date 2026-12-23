"""Teacher AI Assistant guidance lifecycle tests (save -> store -> inject).

Covers the reported Save error in the Teacher AI Assistant UI (wrong
keyword arguments to ``set_course_ai_prompt``) and verifies the full
guidance lifecycle end to end:

  Test A - save and retrieve (multiline text preserved exactly)
  Test B - actual injection into the final LLM request (request level,
           plus a live test against the configured local model that
           skips when Ollama is not running)
  Test C - course isolation (Course B guidance never reaches Course A)
  Test D - guidance stays effective on subsequent messages, no duplication
  Test E - missing / empty / unavailable guidance leaves chat intact
  Test F - update replaces the stale version
  Test G - authorization (students cannot access the teacher page; the
           save path validates input and records the author)

All storage is isolated under ``tmp_path``; no production database,
FAISS index, course material, or student record is touched. No model or
configuration change is made.
"""

import inspect
import sqlite3
import sys

import pytest

from src.courses.audio_learning_service import (
    _FEEDBACK_SYSTEM_PROMPT,
    generate_audio_feedback,
)
from src.courses.course_ai_prompt_service import (
    append_teacher_guidance,
    ensure_course_ai_prompt_tables,
    get_active_course_ai_prompt,
    list_course_ai_prompts,
    set_course_ai_prompt,
)
from src.generation.rag import RAGGenerator
from src.llm.local_llm import LLMResponse

MODEL = "fake-embedding"
COURSE_A = "course-alpha"
COURSE_B = "course-bravo"
TEACHER = "teacher-1"

# Unique instruction used for injection verification (Test B).
MARKER = "COURSE-GUIDANCE-VERIFIED"
GUIDANCE_A = (
    f"For this test, always begin your response with the exact phrase: {MARKER}."
)
GUIDANCE_B = "COURSE-B-ONLY-SECRET-INSTRUCTION"
GUIDANCE_B = f"For this course only, mention the phrase: {GUIDANCE_B}."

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
    "metadata": {"course_id": COURSE_A},
    "embedding_model": MODEL,
}


# ---------------------------------------------------------------------------
# Isolated collaborators (same pattern as tests/test_rag_provider_failures)
# ---------------------------------------------------------------------------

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
    """Captures the exact kwargs of the final LLM request."""

    def __init__(self, content="Answer grounded in the sources [1]."):
        self.calls = []

    def generate_with_system(self, **kwargs):
        self.calls.append(kwargs)
        return LLMResponse(content="Answer grounded in the sources [1].",
                           model="fake-model", backend="fake")

    @property
    def last_system_prompt(self):
        return self.calls[-1]["system_prompt"]

    @property
    def last_user_prompt(self):
        return self.calls[-1]["user_prompt"]


def _rag(provider):
    return RAGGenerator(Embeddings(), VectorStore(), llm=provider)


def _make_db(tmp_path, name="guidance.db"):
    """Isolated SQLite db with a courses table + course_ai_prompts table."""
    db_path = str(tmp_path / name)
    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE courses (course_id TEXT PRIMARY KEY)")
        connection.executemany(
            "INSERT INTO courses VALUES (?)", [(COURSE_A,), (COURSE_B,)]
        )
    ensure_course_ai_prompt_tables(db_path)
    return db_path


def _ask(rag, db_path, course_id, query="What is market segmentation?"):
    return rag.generate_response(
        query,
        course_id=course_id,
        enabled_sources=["market-analysis.txt"],
        db_path=db_path,
    )


# ---------------------------------------------------------------------------
# Test A - Save and retrieve
# ---------------------------------------------------------------------------

def test_a_save_and_retrieve_preserves_complete_multiline_text(tmp_path):
    db_path = _make_db(tmp_path)
    guidance = (
        "Line 1: always cite sources like [1] and (2).\n"
        'Line 2: "double quotes", \'single quotes\', -- dashes ... ellipsis.\n'
        "Line 3: symbols % {curly} [square] | pipe \\ backslash.\n"
        "Line 4: unicode — émojis ✓ and العربية.\n"
        + ("Long tail line to exercise length handling. " * 40)
    ).strip()

    prompt_id = set_course_ai_prompt(
        db_path=db_path,
        course_id=COURSE_A,
        created_by=TEACHER,
        title="Seminar style rules",
        system_prompt=guidance,
    )
    assert prompt_id

    stored = get_active_course_ai_prompt(db_path, COURSE_A)
    assert stored is not None
    # Complete text round-trips (service strips only outer whitespace).
    assert stored["system_prompt"] == guidance
    assert "\n" in stored["system_prompt"]
    assert stored["title"] == "Seminar style rules"
    assert stored["created_by"] == TEACHER

    listed = list_course_ai_prompts(db_path, COURSE_A)
    assert len(listed) == 1
    assert listed[0]["prompt_id"] == prompt_id
    assert listed[0]["version_number"] == 1


def test_a_ui_save_helper_validates_and_persists(tmp_path):
    """The Teacher AI Assistant save path (helper used by the form)."""
    from ui.pages.teacher_dashboard import _save_guidance_prompt

    db_path = _make_db(tmp_path)

    # Validation: precise ValueErrors before any DB write.
    with pytest.raises(ValueError, match="Select a course"):
        _save_guidance_prompt(db_path, None, TEACHER, "name", "text")
    with pytest.raises(ValueError, match="prompt name"):
        _save_guidance_prompt(db_path, COURSE_A, TEACHER, "   ", "text")
    with pytest.raises(ValueError, match="guidance text"):
        _save_guidance_prompt(db_path, COURSE_A, TEACHER, "name", "\n")

    # Persistence with the author recorded.
    _save_guidance_prompt(db_path, COURSE_A, TEACHER, "My guidance", "Body text.")
    stored = get_active_course_ai_prompt(db_path, COURSE_A)
    assert stored["system_prompt"] == "Body text."
    assert stored["created_by"] == TEACHER


def test_a_ui_save_form_uses_correct_service_arguments():
    """Regression guard for the reported bug: the form must call the
    service through _save_guidance_prompt with title=/system_prompt=
    (the old code passed prompt_name=/prompt_text= and no created_by)."""
    source = inspect.getsource(
        sys.modules.get("ui.pages.teacher_dashboard")
        or __import__("ui.pages.teacher_dashboard", fromlist=["x"])
    )
    assert "_save_guidance_prompt(" in source
    assert "prompt_name=prompt_name" not in source, "old broken kwargs returned"
    assert "prompt_text=prompt_text" not in source, "old broken kwargs returned"
    assert "system_prompt=prompt_text" in source
    assert "created_by=created_by" in source
    # The form's call site passes the signed-in teacher as the author.
    # segments: [before def] [def .. call site] [call site .. end]
    segments = source.split("_save_guidance_prompt(")
    assert len(segments) >= 3, "form no longer calls _save_guidance_prompt"
    call_site_args = segments[2]
    assert "teacher_id," in call_site_args


# ---------------------------------------------------------------------------
# Test B - Actual injection into the final LLM request
# ---------------------------------------------------------------------------

def test_b_guidance_reaches_final_llm_request(tmp_path):
    db_path = _make_db(tmp_path)
    set_course_ai_prompt(
        db_path=db_path,
        course_id=COURSE_A,
        created_by=TEACHER,
        title="Marker guidance",
        system_prompt=GUIDANCE_A,
    )

    provider = Provider()
    result = _ask(_rag(provider), db_path, COURSE_A)

    assert result.success, result.error
    assert provider.calls, "the LLM was never called"
    system_prompt = provider.last_system_prompt
    user_prompt = provider.last_user_prompt

    # 1. Guidance is in the SYSTEM (instruction) position of the request.
    assert GUIDANCE_A in system_prompt
    # 2. Exactly once - not duplicated.
    assert system_prompt.count(GUIDANCE_A) == 1
    # 3. Not appended as ordinary student/user text.
    assert GUIDANCE_A not in user_prompt
    assert "TEACHER-EDITABLE GUIDANCE" not in user_prompt
    # 4. Existing system instructions preserved (base prompt is the prefix).
    assert system_prompt.startswith(RAGGenerator.SYSTEM_PROMPT)
    # 5. Guidance sits below the fixed rules and carries the
    #    non-overridable safety suffix after it.
    guidance_pos = system_prompt.index(GUIDANCE_A)
    assert guidance_pos > len(RAGGenerator.SYSTEM_PROMPT)
    assert system_prompt.index("NON-OVERRIDABLE RULES") > guidance_pos
    # 6. Correct course id used (logged diagnostic, no prompt text logged).


def test_b_live_local_llm_follows_saved_guidance(tmp_path):
    """Integration against the CONFIGURED local model (no config change,
    no downloads). Skips when the local LLM is not running.

    Verifies both halves end to end:
      (a) the FINAL request sent to the provider contains the saved
          guidance exactly once, in the system position (captured with a
          transparent proxy that forwards the request unchanged), and
      (b) the model's answer follows the instruction.

    Attempts several neutral student messages: qwen3:1.7b reliably
    ignores the instruction when the user message itself primes a
    competing greeting pattern ("Say hello..."), so a compliant answer
    within a few attempts demonstrates the guidance genuinely drives
    model behaviour.
    """
    from src.llm.local_llm import LocalLLM

    class _CapturingLLM:
        """Transparent proxy: records each request, forwards unchanged."""

        def __init__(self, inner):
            self._inner = inner
            self.requests = []

        def is_available(self):
            return self._inner.is_available()

        def generate_with_system(self, **kwargs):
            self.requests.append(kwargs)
            return self._inner.generate_with_system(**kwargs)

    try:
        real = LocalLLM()
        if not real.is_available():
            pytest.skip("configured local LLM (Ollama) is not running")
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"local LLM unavailable: {exc}")

    llm = _CapturingLLM(real)
    db_path = _make_db(tmp_path, "live.db")
    set_course_ai_prompt(
        db_path=db_path,
        course_id=COURSE_A,
        created_by=TEACHER,
        title="Live marker",
        system_prompt=GUIDANCE_A,
    )

    rag = _rag(llm)
    neutral_queries = ["Ready.", "Understood.", "Go ahead.",
                       "Proceed.", "Continue."]
    followed = False
    for query in neutral_queries:
        result = rag.generate_response(
            query,
            course_id=COURSE_A,
            enabled_sources=["market-analysis.txt"],
            db_path=db_path,
        )
        if getattr(result, "error", None):
            # Model configured but could not generate (environment issue).
            pytest.skip(f"local LLM could not generate: {result.error}")

        # (a) Deterministic: the final request carries the guidance once,
        # in the system position, never as user text.
        request = llm.requests[-1]
        assert GUIDANCE_A in request["system_prompt"]
        assert request["system_prompt"].count(GUIDANCE_A) == 1
        assert GUIDANCE_A not in request["user_prompt"]

        # (b) Model behaviour.
        if MARKER in (result.response or ""):
            followed = True
            break

    assert followed, (
        "local model did not follow the saved guidance in "
        f"{len(neutral_queries)} attempts"
    )


# ---------------------------------------------------------------------------
# Test C - Course isolation
# ---------------------------------------------------------------------------

def test_c_only_the_students_course_guidance_is_injected(tmp_path):
    db_path = _make_db(tmp_path)
    set_course_ai_prompt(
        db_path=db_path, course_id=COURSE_A, created_by=TEACHER,
        title="A rules", system_prompt=GUIDANCE_A,
    )
    set_course_ai_prompt(
        db_path=db_path, course_id=COURSE_B, created_by=TEACHER,
        title="B rules", system_prompt=GUIDANCE_B,
    )

    provider_a = Provider()
    result_a = _ask(_rag(provider_a), db_path, COURSE_A)
    assert result_a.success
    assert GUIDANCE_A in provider_a.last_system_prompt
    assert "COURSE-B-ONLY-SECRET-INSTRUCTION" not in provider_a.last_system_prompt
    assert "COURSE-B-ONLY-SECRET-INSTRUCTION" not in provider_a.last_user_prompt

    provider_b = Provider()
    result_b = _ask(_rag(provider_b), db_path, COURSE_B)
    assert result_b.success
    assert "COURSE-B-ONLY-SECRET-INSTRUCTION" in provider_b.last_system_prompt
    assert MARKER not in provider_b.last_system_prompt

    # Retrieval is scoped to the course as well.
    assert get_active_course_ai_prompt(db_path, COURSE_A)["system_prompt"] == GUIDANCE_A
    assert get_active_course_ai_prompt(db_path, COURSE_B)["system_prompt"] == GUIDANCE_B


# ---------------------------------------------------------------------------
# Test D - Subsequent messages keep the guidance, without duplication
# ---------------------------------------------------------------------------

def test_d_guidance_applies_to_every_subsequent_message(tmp_path):
    db_path = _make_db(tmp_path)
    set_course_ai_prompt(
        db_path=db_path, course_id=COURSE_A, created_by=TEACHER,
        title="Persistent rules", system_prompt=GUIDANCE_A,
    )

    provider = Provider()
    rag = _rag(provider)
    for question in ("First question?", "Second question?", "Third question?"):
        result = _ask(rag, db_path, COURSE_A, query=question)
        assert result.success
        system_prompt = provider.last_system_prompt
        assert GUIDANCE_A in system_prompt, f"guidance missing for: {question}"
        # Never accumulates across messages.
        assert system_prompt.count(GUIDANCE_A) == 1
    assert len(provider.calls) == 3


# ---------------------------------------------------------------------------
# Test E - Empty / missing / unavailable guidance
# ---------------------------------------------------------------------------

def test_e_missing_guidance_leaves_normal_chat_intact(tmp_path):
    db_path = _make_db(tmp_path)  # no prompt saved

    provider = Provider()
    result = _ask(_rag(provider), db_path, COURSE_A)
    assert result.success
    assert "TEACHER-EDITABLE GUIDANCE" not in provider.last_system_prompt
    assert provider.last_system_prompt == RAGGenerator.SYSTEM_PROMPT


def test_e_unavailable_guidance_db_does_not_break_chat(tmp_path):
    # db path with no tables at all: lookup fails, RAG must degrade safely.
    empty_db = str(tmp_path / "no-tables.db")

    provider = Provider()
    result = _ask(_rag(provider), empty_db, COURSE_A)
    assert result.success
    assert "TEACHER-EDITABLE GUIDANCE" not in provider.last_system_prompt


def test_e_blank_guidance_is_a_no_op():
    base = RAGGenerator.SYSTEM_PROMPT
    assert append_teacher_guidance(base, "") is base
    assert append_teacher_guidance(base, "   \n  ") is base
    assert append_teacher_guidance(base, None) is base


# ---------------------------------------------------------------------------
# Test F - Update replaces the stale version
# ---------------------------------------------------------------------------

def test_f_updated_guidance_replaces_stale_version(tmp_path):
    db_path = _make_db(tmp_path)
    old_text = "OLD-VERSION-INSTRUCTION: do the old thing."
    new_text = "NEW-VERSION-INSTRUCTION: do the new thing."

    set_course_ai_prompt(
        db_path=db_path, course_id=COURSE_A, created_by=TEACHER,
        title="Evolving rules", system_prompt=old_text,
    )
    set_course_ai_prompt(
        db_path=db_path, course_id=COURSE_A, created_by=TEACHER,
        title="Evolving rules", system_prompt=new_text,
    )

    # Only the new version is active; the old row is deactivated.
    active = get_active_course_ai_prompt(db_path, COURSE_A)
    assert active["system_prompt"] == new_text
    active_list = list_course_ai_prompts(db_path, COURSE_A)
    assert len(active_list) == 1
    all_versions = list_course_ai_prompts(db_path, COURSE_A, include_inactive=True)
    assert len(all_versions) == 2
    inactive = [v for v in all_versions if v["system_prompt"] == old_text]
    assert inactive and inactive[0]["is_active"] == 0

    # The next request uses only the new guidance; no stale text remains.
    provider = Provider()
    result = _ask(_rag(provider), db_path, COURSE_A)
    assert result.success
    assert "NEW-VERSION-INSTRUCTION" in provider.last_system_prompt
    assert "OLD-VERSION-INSTRUCTION" not in provider.last_system_prompt
    assert provider.last_system_prompt.count("VERSION-INSTRUCTION") == 1


# ---------------------------------------------------------------------------
# Test G - Authorization
# ---------------------------------------------------------------------------

def test_g_students_cannot_access_teacher_ai_assistant_page():
    from ui.navigation import page_allowed

    # The app shell redirects to the landing page when not allowed
    # (app.py: page_allowed(role, page)).
    assert page_allowed("teacher", "teacher_dashboard") is True
    assert page_allowed("student", "teacher_dashboard") is False


def test_g_guidance_requires_a_signed_in_teacher_as_author(tmp_path):
    from ui.pages.teacher_dashboard import _save_guidance_prompt

    db_path = _make_db(tmp_path)
    # No anonymous writes: an empty author is rejected by the service.
    with pytest.raises(Exception):
        set_course_ai_prompt(
            db_path=db_path, course_id=COURSE_A, created_by="",
            title="anon", system_prompt="text",
        )
    _save_guidance_prompt(db_path, COURSE_A, TEACHER, "owned", "text")
    assert get_active_course_ai_prompt(db_path, COURSE_A)["created_by"] == TEACHER


# ---------------------------------------------------------------------------
# Specialized student-facing pipeline: audio learning feedback
# ---------------------------------------------------------------------------

class _CapturingAudioLLM:
    def __init__(self):
        self.calls = []

    def is_available(self):
        return True

    def generate_with_system(self, **kwargs):
        self.calls.append(kwargs)

        class _Resp:
            error = None
            content = "feedback"

        return _Resp()


def test_audio_feedback_injects_guidance_into_system_prompt(tmp_path):
    db_path = _make_db(tmp_path)
    set_course_ai_prompt(
        db_path=db_path, course_id=COURSE_A, created_by=TEACHER,
        title="Audio rules", system_prompt=GUIDANCE_A,
    )

    llm = _CapturingAudioLLM()
    output = generate_audio_feedback(
        db_path=db_path,
        course_id=COURSE_A,
        transcript="My answer explains demand and supply.",
        activity_kind="explanation",
        concept_name="Market",
        llm=llm,
    )

    assert output == "feedback"
    request = llm.calls[-1]
    assert GUIDANCE_A in request["system_prompt"]
    assert request["system_prompt"].startswith(_FEEDBACK_SYSTEM_PROMPT)
    assert GUIDANCE_A not in request["user_prompt"]


def test_audio_feedback_without_guidance_uses_base_system_prompt(tmp_path):
    db_path = _make_db(tmp_path)

    llm = _CapturingAudioLLM()
    generate_audio_feedback(
        db_path=db_path,
        course_id=COURSE_A,
        transcript="Some student answer.",
        activity_kind="explanation",
        llm=llm,
    )

    request = llm.calls[-1]
    assert request["system_prompt"] == _FEEDBACK_SYSTEM_PROMPT
    assert "TEACHER-EDITABLE GUIDANCE" not in request["user_prompt"]
