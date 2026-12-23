"""Tests for the student audio-recording learning-evidence pipeline.

Covers: table creation (additive), ownership checks, transcript honesty
(no fabrication), concept mapping, and activity-kind validation.
"""

from __future__ import annotations

import sqlite3

import pytest

from src.courses.audio_recording_service import (
    delete_audio_recording,
    ensure_audio_tables,
    get_audio_recording,
    list_audio_recordings,
    read_audio_file,
    store_audio_recording,
    update_audio_learning_metadata,
    update_audio_transcript,
    set_audio_status,
)
from src.courses.audio_learning_service import (
    ACTIVITY_KINDS,
    map_recording_to_concept,
    process_student_recording,
    transcribe_recording,
)

COURSE = "course-audio"
STUDENT = "student-1"
OTHER_STUDENT = "student-2"


@pytest.fixture()
def db(tmp_path):
    path = str(tmp_path / "audio.db")
    ensure_audio_tables(path)
    return path


def _columns(db_path, table):
    conn = sqlite3.connect(db_path)
    try:
        return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    finally:
        conn.close()


def _store(db, content=b"fake-audio-bytes", course=COURSE, student=STUDENT):
    return store_audio_recording(
        db, course, student, "note.webm", content, mime_type="audio/webm"
    )


# ---------------------------------------------------------------------------
# Schema (additive only)
# ---------------------------------------------------------------------------
def test_ensure_audio_tables_creates_base_and_learning_columns(db):
    cols = _columns(db, "audio_recordings")
    assert {
        "recording_id", "course_id", "student_id", "filename", "transcript",
        "status", "duration_seconds",
    } <= cols
    # Learning-activity columns added for the structured flow.
    assert {"concept_id", "concept_name", "activity_kind", "feedback",
            "transcript_status"} <= cols


def test_ensure_audio_tables_is_idempotent(db):
    before = _columns(db, "audio_recordings")
    ensure_audio_tables(db)
    assert _columns(db, "audio_recordings") == before


# ---------------------------------------------------------------------------
# Storage + ownership
# ---------------------------------------------------------------------------
def test_store_and_read_roundtrip_is_owner_scoped(db):
    rid = _store(db)
    assert get_audio_recording(db, rid)["student_id"] == STUDENT

    assert read_audio_file(db, rid, STUDENT, COURSE) == b"fake-audio-bytes"
    # Wrong student or wrong course -> no bytes.
    assert read_audio_file(db, rid, OTHER_STUDENT, COURSE) is None
    assert read_audio_file(db, rid, STUDENT, "course-b") is None


def test_list_audio_recordings_filters_by_student(db):
    _store(db, student=STUDENT)
    _store(db, student=OTHER_STUDENT)
    mine = list_audio_recordings(db, COURSE, STUDENT)
    assert len(mine) == 1
    assert mine[0]["student_id"] == STUDENT
    # Without a student filter the teacher-side list still works.
    assert len(list_audio_recordings(db, COURSE)) == 2


def test_delete_requires_ownership(db):
    rid = _store(db)
    assert delete_audio_recording(db, rid, OTHER_STUDENT, COURSE) is False
    assert get_audio_recording(db, rid) is not None
    assert delete_audio_recording(db, rid, STUDENT, COURSE) is True
    assert get_audio_recording(db, rid) is None


def test_update_learning_metadata_requires_ownership(db):
    rid = _store(db)
    assert update_audio_learning_metadata(
        db, rid, OTHER_STUDENT, COURSE, activity_kind="explain_concept"
    ) is False
    row = get_audio_recording(db, rid)
    assert row["activity_kind"] is None

    assert update_audio_learning_metadata(
        db, rid, STUDENT, COURSE, activity_kind="explain_concept",
        concept_name="Segmentation",
    ) is True
    row = get_audio_recording(db, rid)
    assert row["activity_kind"] == "explain_concept"
    assert row["concept_name"] == "Segmentation"


def test_update_learning_metadata_rejects_unknown_activity_kind(db):
    rid = _store(db)
    with pytest.raises(ValueError):
        update_audio_learning_metadata(
            db, rid, STUDENT, COURSE, activity_kind="make_me_mastered"
        )


def test_set_audio_status_rejects_unknown_status(db):
    rid = _store(db)
    with pytest.raises(ValueError):
        set_audio_status(db, rid, "definitely_mastered")
    assert set_audio_status(db, rid, "completed") is True


def test_activity_kinds_are_the_documented_four():
    assert set(ACTIVITY_KINDS) == {
        "explain_concept", "oral_answer", "application", "reflection"
    }
    assert all(not any("\u0600" <= char <= "\u06ff" for char in label)
               for label in ACTIVITY_KINDS.values())


def _break_stored_path(db, rid, path="missing/audio.webm") -> None:
    """Point a recording at a non-existent file (simulates lost bytes)."""
    conn = sqlite3.connect(db)
    conn.execute(
        "UPDATE audio_recordings SET stored_path = ? WHERE recording_id = ?",
        (path, rid),
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Transcript honesty
# ---------------------------------------------------------------------------
def test_update_transcript_stores_real_text_only(db):
    rid = _store(db)
    assert update_audio_transcript(db, rid, "Segmentation divides a market.")
    row = get_audio_recording(db, rid)
    assert row["transcript"] == "Segmentation divides a market."
    assert row["transcript_status"] == "transcribed"
    assert row["status"] == "completed"


def test_update_transcript_with_none_marks_failed_not_fabricated(db):
    rid = _store(db)
    assert update_audio_transcript(db, rid, None, transcript_status="failed")
    row = get_audio_recording(db, rid)
    assert row["transcript"] is None
    assert row["transcript_status"] == "failed"
    assert row["status"] == "failed"


def test_transcribe_recording_without_stored_file_fails_honestly(db):
    """No stored file -> failed status, empty transcript, never invented."""
    rid = _store(db)
    # Remove the stored bytes so transcription cannot succeed.
    _break_stored_path(db, rid)

    result = transcribe_recording(db, rid)
    assert result["status"] in {"failed", "unavailable"}
    assert result["transcript"] == ""
    row = get_audio_recording(db, rid)
    assert row["transcript"] is None
    assert row["transcript_status"] == "failed"
    assert row["status"] == "failed"


def test_transcribe_recording_forces_selected_language(db, monkeypatch):
    rid = _store(db)
    captured = {}

    class FakeProcessor:
        def __init__(self, language=None):
            captured["language"] = language

        def is_transcription_available(self):
            return True

        def transcribe(self, file_path):
            return [{"start": 0.0, "end": 1.0, "text": "hello"}]

    monkeypatch.setattr(
        "src.audio_processing.audio_processor.AudioProcessor", FakeProcessor
    )
    result = transcribe_recording(db, rid, language="en")
    assert result["status"] == "transcribed"
    assert captured["language"] == "en"
    assert result["transcript"] == "hello"


def test_transcribe_unknown_recording_returns_error_not_exception(db):
    result = transcribe_recording(db, "no-such-recording")
    assert result["status"] == "failed"
    assert result["transcript"] == ""


# ---------------------------------------------------------------------------
# Concept mapping (never guesses)
# ---------------------------------------------------------------------------
def test_map_recording_to_concept_without_concept_map_returns_empty(db):
    assert map_recording_to_concept(db, COURSE, "any text") == {
        "concept_id": "", "concept_name": ""
    }


def test_map_recording_to_concept_uses_explicit_selection(db):
    from src.assessment.concept_map_service import ensure_concept_map_tables, set_concept
    ensure_concept_map_tables(db)
    set_concept(db, COURSE, lecture_label="L3", concept_name="Segmentation",
                keywords=["segmentation"], concept_id="cv1")

    chosen = map_recording_to_concept(db, COURSE, "", selected_concept_id="cv1")
    assert chosen["concept_id"] == "cv1"

    # Unrelated text and no selection -> no guess.
    assert map_recording_to_concept(db, COURSE, "zzz qqq")["concept_id"] == ""


# ---------------------------------------------------------------------------
# Full pipeline: authorization + honest results
# ---------------------------------------------------------------------------
def test_process_recording_rejects_non_owner(db):
    rid = _store(db)
    result = process_student_recording(
        db, rid, COURSE, OTHER_STUDENT, "explain_concept"
    )
    assert result["transcript_status"] == "failed"
    assert "Not authorized" in result["error"]


def test_process_recording_never_raises_and_never_fabricates(db):
    rid = _store(db)
    _break_stored_path(db, rid, "missing/a.webm")

    result = process_student_recording(
        db, rid, COURSE, STUDENT, "explain_concept",
        use_llm_feedback=False,
    )
    assert result["transcript"] == ""
    assert result["feedback"] == ""
    assert result["concept"] == {"concept_id": "", "concept_name": ""}
    assert result["error"]  # honest reason is reported


def test_process_recording_records_participation_activity(db):
    from src.analytics.activity_service import ensure_activity_tables, list_course_activity
    ensure_activity_tables(db)
    rid = _store(db)
    _break_stored_path(db, rid, "missing/a.webm")

    process_student_recording(
        db, rid, COURSE, STUDENT, "oral_answer", use_llm_feedback=False
    )
    events = list_course_activity(db, COURSE)
    mine = [e for e in events if e["student_id"] == STUDENT]
    assert any(e["activity_type"] == "audio_explanation" for e in mine)
    # Participation only: no mastery claim anywhere in the payload.
    for event in mine:
        assert "mastered" not in str(event.get("activity_data", "")).lower()
