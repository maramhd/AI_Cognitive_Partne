"""Tests for student activity logging and pre/post-test learning gains.

Uses a shared in-memory SQLite database (":memory:") per test. No production
or demo database files are created or modified.
"""

import json
import os
import sqlite3
import sys

import pytest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.analytics.activity_service import (
    ALLOWED_ACTIVITY_TYPES,
    ensure_activity_tables,
    get_activity_summary,
    get_latest_video_watch_seconds,
    list_course_activity,
    record_activity,
)
from src.analytics.assessment_service import (
    ensure_assessment_tables,
    get_learning_gain,
    list_learning_gains,
    record_score,
)

COURSE_A = "course-alpha"
COURSE_B = "course-beta"
STUDENT_A = "student-a"
STUDENT_B = "student-b"


@pytest.fixture()
def db():
    """Shared in-memory connection with minimal enrollment schema."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE users (
               id TEXT PRIMARY KEY,
               username TEXT,
               display_name TEXT
           )"""
    )
    conn.execute(
        """CREATE TABLE course_enrollments (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               user_id TEXT NOT NULL,
               course_id TEXT NOT NULL,
               UNIQUE (user_id, course_id)
           )"""
    )
    conn.commit()
    yield conn
    conn.close()


def _columns(conn, table_name):
    return [row["name"] for row in conn.execute(f"PRAGMA table_info({table_name})")]


# ---------------------------------------------------------------------------
# Activity service
# ---------------------------------------------------------------------------


def test_ensure_activity_tables_is_idempotent_and_non_destructive(db):
    ensure_activity_tables(db)
    ensure_activity_tables(db)

    assert _columns(db, "student_learning_activity") == [
        "activity_id",
        "student_id",
        "course_id",
        "activity_type",
        "activity_data",
        "recorded_at",
    ]

    activity_id = record_activity(db, STUDENT_A, COURSE_A, "material_open")
    ensure_activity_tables(db)
    row = db.execute(
        "SELECT activity_id FROM student_learning_activity WHERE activity_id = ?",
        (activity_id,),
    ).fetchone()
    assert row is not None


def test_record_activity_validates_type(db):
    ensure_activity_tables(db)
    with pytest.raises(ValueError):
        record_activity(db, STUDENT_A, COURSE_A, "unknown_event")
    assert db.execute("SELECT COUNT(*) AS c FROM student_learning_activity").fetchone()["c"] == 0
    assert "quiz_attempt" in ALLOWED_ACTIVITY_TYPES


def test_activity_summary_counts_sources_and_scopes_by_student_and_course(db):
    record_activity(db, STUDENT_A, COURSE_A, "material_open", {"doc_id": "doc-1"})
    record_activity(db, STUDENT_A, COURSE_A, "material_open", {"doc_id": "doc-2"})
    record_activity(db, STUDENT_A, COURSE_A, "source_selected", {"source_id": "doc-1"})
    record_activity(db, STUDENT_A, COURSE_A, "chat_query", {"question": "pricing"})
    # Other course and other student must not leak into the summary.
    record_activity(db, STUDENT_A, COURSE_B, "quiz_attempt", {"doc_id": "doc-9"})
    record_activity(db, STUDENT_B, COURSE_A, "material_open", {"doc_id": "doc-9"})

    summary = get_activity_summary(db, STUDENT_A, COURSE_A)
    assert summary["student_id"] == STUDENT_A
    assert summary["course_id"] == COURSE_A
    assert summary["total_events"] == 4
    assert summary["by_type"] == {"material_open": 2, "source_selected": 1, "chat_query": 1}
    assert summary["unique_sources"] == 2
    assert len(summary["recent_events"]) == 4
    assert all(
        event["student_id"] == STUDENT_A and event["course_id"] == COURSE_A
        for event in summary["recent_events"]
    )
    assert json.loads(summary["recent_events"][0]["activity_data"])["question"] == "pricing"

    other_course = get_activity_summary(db, STUDENT_A, COURSE_B)
    assert other_course["total_events"] == 1
    assert other_course["by_type"] == {"quiz_attempt": 1}


def test_recent_events_are_limited_to_twenty(db):
    for index in range(25):
        record_activity(db, STUDENT_A, COURSE_A, "material_open", {"doc_id": f"doc-{index}"})
    summary = get_activity_summary(db, STUDENT_A, COURSE_A)
    assert summary["total_events"] == 25
    assert len(summary["recent_events"]) == 20


def test_latest_video_watch_seconds_restores_saved_position(db):
    assert get_latest_video_watch_seconds(db, STUDENT_A, COURSE_A, "doc-video") == 0

    record_activity(
        db, STUDENT_A, COURSE_A, "video_watch_seconds",
        {"doc_id": "doc-video", "filename": "lecture.mp4", "watch_seconds": 300},
    )
    record_activity(
        db, STUDENT_A, COURSE_A, "video_watch_seconds",
        {"doc_id": "doc-other", "filename": "other.mp4", "watch_seconds": 999},
    )
    # A newer event for the same video wins.
    record_activity(
        db, STUDENT_A, COURSE_A, "video_watch_seconds",
        {"doc_id": "doc-video", "filename": "lecture.mp4", "watch_seconds": 720},
    )
    # Other student/course must never leak into the restored position.
    record_activity(
        db, STUDENT_B, COURSE_A, "video_watch_seconds",
        {"doc_id": "doc-video", "watch_seconds": 6000},
    )

    assert get_latest_video_watch_seconds(db, STUDENT_A, COURSE_A, "doc-video") == 720
    assert get_latest_video_watch_seconds(db, STUDENT_A, COURSE_A, "doc-missing") == 0


def test_list_course_activity_is_scoped_and_limited(db):
    for index in range(5):
        record_activity(db, STUDENT_A, COURSE_A, "chat_query", {"index": index})
    record_activity(db, STUDENT_B, COURSE_A, "submission", {"assignment": "a1"})
    record_activity(db, STUDENT_A, COURSE_B, "quiz_attempt", {"score": 1})

    course_rows = list_course_activity(db, COURSE_A)
    assert len(course_rows) == 6
    assert all(row["course_id"] == COURSE_A for row in course_rows)

    limited = list_course_activity(db, COURSE_A, limit=2)
    assert len(limited) == 2
    assert all(row["course_id"] == COURSE_A for row in limited)
    assert list_course_activity(db, COURSE_B)[0]["student_id"] == STUDENT_A


# ---------------------------------------------------------------------------
# Assessment service
# ---------------------------------------------------------------------------


def test_ensure_assessment_tables_is_idempotent_and_enforces_type(db):
    ensure_assessment_tables(db)
    ensure_assessment_tables(db)

    assert _columns(db, "student_assessment_scores") == [
        "score_id",
        "student_id",
        "course_id",
        "assessment_type",
        "score",
        "max_score",
        "recorded_at",
        "notes",
    ]
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            """INSERT INTO student_assessment_scores
               (score_id, student_id, course_id, assessment_type, score)
               VALUES ('bad', 's', 'c', 'midterm', 10)"""
        )
    db.rollback()


def test_record_score_upserts_by_student_course_and_type(db):
    first_id = record_score(db, STUDENT_A, COURSE_A, "pre", 40, notes="baseline")
    updated_id = record_score(db, STUDENT_A, COURSE_A, "pre", 55, notes="updated")
    record_score(db, STUDENT_A, COURSE_A, "post", 70)
    # Same student and type in another course is a separate record.
    record_score(db, STUDENT_A, COURSE_B, "pre", 30)

    rows = db.execute(
        """SELECT assessment_type, score, notes FROM student_assessment_scores
           WHERE student_id = ? AND course_id = ?
           ORDER BY CASE assessment_type WHEN 'pre' THEN 0 ELSE 1 END""",
        (STUDENT_A, COURSE_A),
    ).fetchall()
    assert len(rows) == 2
    assert rows[0]["score"] == 55
    assert rows[0]["notes"] == "updated"
    assert first_id == updated_id

    with pytest.raises(ValueError):
        record_score(db, STUDENT_A, COURSE_A, "midterm", 80)
    with pytest.raises(ValueError):
        record_score(db, STUDENT_A, COURSE_A, "pre", "not-a-number")
    with pytest.raises(ValueError):
        record_score(db, STUDENT_A, COURSE_A, "pre", 50, max_score=0)


def test_get_learning_gain_returns_gain_and_percent(db):
    gain_before = get_learning_gain(db, STUDENT_A, COURSE_A)
    assert gain_before["pre_score"] is None
    assert gain_before["post_score"] is None
    assert gain_before["gain"] is None
    assert gain_before["gain_percent"] is None
    assert gain_before["scores"] == {"pre": None, "post": None}

    record_score(db, STUDENT_A, COURSE_A, "pre", 40)
    record_score(db, STUDENT_A, COURSE_A, "post", 50)
    record_score(db, STUDENT_A, COURSE_B, "post", 90)

    gain = get_learning_gain(db, STUDENT_A, COURSE_A)
    assert gain["pre_score"] == 40
    assert gain["post_score"] == 50
    assert gain["gain"] == 10
    assert gain["gain_percent"] == 25.0
    assert gain["scores"]["pre"]["assessment_type"] == "pre"
    assert gain["scores"]["post"]["assessment_type"] == "post"

    record_score(db, STUDENT_B, COURSE_A, "pre", 0)
    record_score(db, STUDENT_B, COURSE_A, "post", 20)
    zero_base = get_learning_gain(db, STUDENT_B, COURSE_A)
    assert zero_base["gain"] == 20
    assert zero_base["gain_percent"] is None


def test_list_learning_gains_joins_enrolled_students_and_scopes_course(db):
    db.execute(
        "INSERT INTO users (id, username, display_name) VALUES (?, ?, ?)",
        (STUDENT_A, "alpha", "Student Alpha"),
    )
    db.execute(
        "INSERT INTO users (id, username, display_name) VALUES (?, ?, ?)",
        (STUDENT_B, "beta", "Student Beta"),
    )
    db.execute(
        "INSERT INTO course_enrollments (user_id, course_id) VALUES (?, ?)",
        (STUDENT_A, COURSE_A),
    )
    db.execute(
        "INSERT INTO course_enrollments (user_id, course_id) VALUES (?, ?)",
        (STUDENT_B, COURSE_A),
    )
    db.execute(
        "INSERT INTO course_enrollments (user_id, course_id) VALUES (?, ?)",
        (STUDENT_A, COURSE_B),
    )

    record_score(db, STUDENT_A, COURSE_A, "pre", 40)
    record_score(db, STUDENT_A, COURSE_A, "post", 60)
    record_score(db, STUDENT_B, COURSE_A, "pre", 80)
    record_score(db, STUDENT_A, COURSE_B, "pre", 10)
    record_score(db, STUDENT_A, COURSE_B, "post", 95)

    gains = list_learning_gains(db, COURSE_A)
    assert len(gains) == 2
    by_student = {item["student_id"]: item for item in gains}
    assert by_student[STUDENT_A]["gain"] == 20
    assert by_student[STUDENT_A]["gain_percent"] == 50.0
    assert by_student[STUDENT_A]["username"] == "alpha"
    assert by_student[STUDENT_B]["gain"] is None
    assert by_student[STUDENT_B]["pre_score"] == 80
    assert by_student[STUDENT_B]["post_score"] is None
    assert list_learning_gains(db, COURSE_B)[0]["gain"] == 85
