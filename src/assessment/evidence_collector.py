"""Collects existing student learning evidence for diagnostic reporting.

Nothing here creates new student data. It only reads tables the application
already writes:

- ``conversation_messages``  - student questions (role='user') + cited sources
- ``student_learning_activity`` - 8 event types (material open, chat query, ...)
- ``student_submissions`` + ``instructor_final_grades`` - graded work
- ``ai_preliminary_assessments`` - advisory AI critique of submissions
- ``student_assessment_scores`` - pre/post aggregate scores
- ``course_enrollments`` / ``users`` - participant identity

Every collected item gets a stable id (``EV-1``, ``EV-2``, ...) so a report
conclusion can always be traced back to the exact rows it came from.

Each source is read defensively: in production some analytics tables do not
exist until the pipeline initializes, so a missing table simply yields no
evidence instead of raising.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Evidence types that carry correctness information (score / pass-fail).
# ``quiz_score`` is practice-level correctness (auto-graded practice quiz);
# it is clearly typed in the evidence ledger so it is never confused with
# an instructor grade. ``submission_grade`` and ``test_score`` remain the
# graded signals.
CORRECTNESS_TYPES = {"submission_grade", "test_score", "quiz_score"}

# Evidence types that can *confirm* mastery. Practice quizzes are retriable
# and self-paced, so they may indicate developing/needs_support but never
# confirm ``mastered`` on their own (unequal evidential weight by design).
MASTERY_BEARING_TYPES = {"submission_grade", "test_score"}

# Evidence types that are supplementary (interpreted, never graded).
SUPPLEMENTARY_TYPES = {
    "chat_question", "student_explanation", "audio_explanation",
    "submission_ungraded", "ai_preliminary", "activity",
}

_MAX_CHAT_QUESTIONS = 200
_MAX_SUBMISSIONS = 50
_MAX_ACTIVITY_EVENTS = 100
_MAX_QUIZ_ATTEMPTS = 50
_MAX_AUDIO_RECORDINGS = 50
_EXCERPT_CHARS = 400


def _excerpt(text: Optional[str], limit: int = _EXCERPT_CHARS) -> str:
    if not text:
        return ""
    flat = " ".join(str(text).split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1] + "…"


def _safe_rows(db_path: str, sql: str, params: tuple) -> List[Dict[str, Any]]:
    """Run a read-only query; a missing table/column yields an empty list."""
    try:
        conn = sqlite3.connect(db_path)
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
    except Exception as exc:  # pragma: no cover - defensive by design
        logger.debug("Evidence query skipped: %s", exc)
        return []


def _collect_chat_questions(db_path: str, student_id: str, course_id: str) -> List[Dict[str, Any]]:
    rows = _safe_rows(
        db_path,
        """SELECT m.message_id, m.content, m.timestamp, m.sources_used, m.metadata
           FROM conversation_messages m
           JOIN conversations c ON c.conversation_id = m.conversation_id
           WHERE c.student_id = ? AND c.course_id = ? AND m.role = 'user'
           ORDER BY m.timestamp ASC
           LIMIT ?""",
        (student_id, course_id, _MAX_CHAT_QUESTIONS),
    )
    items: List[Dict[str, Any]] = []
    for row in rows:
        sources: List[str] = []
        raw = row.get("sources_used")
        if raw:
            try:
                parsed = json.loads(raw) if isinstance(raw, str) else raw
                if isinstance(parsed, list):
                    for entry in parsed:
                        if isinstance(entry, dict):
                            name = entry.get("source_file") or entry.get("filename")
                            if name:
                                sources.append(str(name))
                        elif entry:
                            sources.append(str(entry))
            except Exception:
                pass
        # Interaction metadata written by guided learning (concept match,
        # behaviour flags). Optional: older rows simply have no metadata.
        interaction: Dict[str, Any] = {}
        meta_raw = row.get("metadata")
        if meta_raw:
            try:
                parsed_meta = json.loads(meta_raw) if isinstance(meta_raw, str) else meta_raw
                if isinstance(parsed_meta, dict):
                    student_flags = parsed_meta.get("student") or {}
                    interaction = {
                        k: student_flags.get(k)
                        for k in ("provides_explanation", "demonstrates_application",
                                  "revised_answer")
                        if student_flags.get(k)
                    }
                    if parsed_meta.get("concept_name"):
                        interaction["concept_name"] = parsed_meta["concept_name"]
            except Exception:
                pass
        meta: Dict[str, Any] = {"sources": sources}
        meta.update(interaction)
        items.append({
            "type": "chat_question",
            "timestamp": row.get("timestamp") or "",
            "text": _excerpt(row.get("content")),
            "score": None,
            "correctness": False,
            "meta": meta,
        })
        # A student message that demonstrates an explanation is recorded as
        # a separate supplementary evidence item (never graded).
        if interaction.get("provides_explanation"):
            items.append({
                "type": "student_explanation",
                "timestamp": row.get("timestamp") or "",
                "text": _excerpt(row.get("content")),
                "score": None,
                "correctness": False,
                "meta": {"sources": sources,
                         "concept_name": interaction.get("concept_name", "")},
            })
    return items


def _collect_activity(db_path: str, student_id: str, course_id: str) -> List[Dict[str, Any]]:
    rows = _safe_rows(
        db_path,
        """SELECT activity_type, activity_data, recorded_at
           FROM student_learning_activity
           WHERE student_id = ? AND course_id = ?
           ORDER BY recorded_at DESC
           LIMIT ?""",
        (student_id, course_id, _MAX_ACTIVITY_EVENTS),
    )
    if not rows:
        return []
    # Aggregate into one evidence item per event type (counts are reliable,
    # individual payloads are not rich enough to be worth one item each).
    buckets: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        kind = str(row.get("activity_type") or "unknown")
        bucket = buckets.setdefault(
            kind, {"type": "activity", "activity_type": kind, "count": 0,
                   "timestamp": "", "text": "", "score": None,
                   "correctness": False, "meta": {}},
        )
        bucket["count"] += 1
        ts = row.get("recorded_at") or ""
        if ts > bucket["timestamp"]:
            bucket["timestamp"] = ts
        # Keep one sample payload for keyword matching (e.g. source names).
        if not bucket["text"]:
            try:
                data = json.loads(row.get("activity_data") or "{}")
            except Exception:
                data = {}
            if isinstance(data, dict):
                interesting = {
                    k: data.get(k)
                    for k in ("filename", "sources", "studio_tool", "query_length",
                              "source_count", "assignment_id", "watch_seconds")
                    if data.get(k) not in (None, "", [], {})
                }
                bucket["meta"] = interesting
                bucket["text"] = _excerpt(json.dumps(interesting, ensure_ascii=False))
    return list(buckets.values())


def _collect_submissions(db_path: str, student_id: str, course_id: str) -> List[Dict[str, Any]]:
    from src.assignments.assignment_service import ensure_assignment_concept_tables
    ensure_assignment_concept_tables(db_path)
    rows = _safe_rows(
        db_path,
        """SELECT s.submission_id, s.filename, s.submitted_at, s.status, s.metadata,
                  a.title AS assignment_title,
                  g.final_score, g.written_feedback, g.reviewed_at,
                  l.concept_id AS linked_concept_id,
                  c.concept_name AS linked_concept_name,
                  COALESCE(cc.learning_criterion, '') AS linked_learning_criterion
           FROM student_submissions s
           JOIN assignments a ON a.assignment_id = s.assignment_id
           LEFT JOIN instructor_final_grades g ON g.submission_id = s.submission_id
           LEFT JOIN assignment_concept_links l ON l.assignment_id = a.assignment_id
           LEFT JOIN course_concepts c
             ON c.concept_id = l.concept_id AND c.course_id = a.course_id
           LEFT JOIN course_concept_criteria cc
             ON cc.concept_id = c.concept_id AND cc.course_id = c.course_id
           WHERE s.student_id = ? AND a.course_id = ?
           ORDER BY s.submitted_at ASC
           LIMIT ?""",
        (student_id, course_id, _MAX_SUBMISSIONS),
    )
    items: List[Dict[str, Any]] = []
    for row in rows:
        graded = row.get("final_score") is not None
        title = row.get("assignment_title") or row.get("filename") or "assignment"
        submission_meta: Dict[str, Any] = {}
        raw_meta = row.get("metadata")
        if raw_meta:
            try:
                parsed_meta = json.loads(raw_meta) if isinstance(raw_meta, str) else raw_meta
                if isinstance(parsed_meta, dict):
                    submission_meta = parsed_meta
            except Exception:
                submission_meta = {}
        if graded:
            items.append({
                "type": "submission_grade",
                "timestamp": row.get("reviewed_at") or row.get("submitted_at") or "",
                "text": _excerpt(
                    f"{title}: graded {row.get('final_score')}. "
                    f"{row.get('written_feedback') or ''}"
                ),
                "score": float(row.get("final_score")),
                "correctness": True,
                "meta": {
                    "assignment": title,
                    "filename": row.get("filename") or "",
                    "concept_id": submission_meta.get("concept_id") or row.get("linked_concept_id"),
                    "concept_name": submission_meta.get("concept_name") or row.get("linked_concept_name"),
                    "learning_criterion": submission_meta.get("learning_criterion") or row.get("linked_learning_criterion"),
                    "source": submission_meta.get("source"),
                },
            })
        else:
            items.append({
                "type": "submission_ungraded",
                "timestamp": row.get("submitted_at") or "",
                "text": _excerpt(f"{title} submitted ({row.get('status') or 'submitted'})"),
                "score": None,
                "correctness": False,
                "meta": {
                    "assignment": title,
                    "filename": row.get("filename") or "",
                    "concept_id": submission_meta.get("concept_id") or row.get("linked_concept_id"),
                    "concept_name": submission_meta.get("concept_name") or row.get("linked_concept_name"),
                    "learning_criterion": submission_meta.get("learning_criterion") or row.get("linked_learning_criterion"),
                    "source": submission_meta.get("source"),
                },
            })
    return items


def _collect_ai_preliminary(db_path: str, student_id: str, course_id: str) -> List[Dict[str, Any]]:
    rows = _safe_rows(
        db_path,
        """SELECT p.ai_preliminary_score, p.ai_summary, p.created_at,
                  a.title AS assignment_title
           FROM ai_preliminary_assessments p
           JOIN student_submissions s ON s.submission_id = p.submission_id
           JOIN assignments a ON a.assignment_id = s.assignment_id
           WHERE s.student_id = ? AND a.course_id = ?
           ORDER BY p.created_at ASC
           LIMIT ?""",
        (student_id, course_id, _MAX_SUBMISSIONS),
    )
    items: List[Dict[str, Any]] = []
    for row in rows:
        score = row.get("ai_preliminary_score")
        items.append({
            "type": "ai_preliminary",
            "timestamp": row.get("created_at") or "",
            "text": _excerpt(
                f"{row.get('assignment_title') or 'assignment'}: AI critique "
                f"score {score}. {row.get('ai_summary') or ''}"
            ),
            "score": float(score) if score is not None else None,
            "correctness": False,  # advisory only - never a teacher grade
            "meta": {"assignment": row.get("assignment_title") or ""},
        })
    return items


def _collect_test_scores(db_path: str, student_id: str, course_id: str) -> List[Dict[str, Any]]:
    rows = _safe_rows(
        db_path,
        """SELECT assessment_type, score, max_score, recorded_at, notes
           FROM student_assessment_scores
           WHERE student_id = ? AND course_id = ?
           ORDER BY recorded_at ASC""",
        (student_id, course_id),
    )
    items: List[Dict[str, Any]] = []
    for row in rows:
        score = row.get("score")
        max_score = row.get("max_score") or 100
        percent = (
            round(float(score) / float(max_score) * 100.0, 1)
            if score is not None and max_score else None
        )
        kind = row.get("assessment_type") or "test"
        items.append({
            "type": "test_score",
            "timestamp": row.get("recorded_at") or "",
            "text": _excerpt(f"{kind}-test score {score}/{max_score}. {row.get('notes') or ''}"),
            "score": percent,
            "correctness": True,
            "meta": {"assessment_type": kind},
        })
    return items


def _collect_quiz_attempts(db_path: str, student_id: str, course_id: str) -> List[Dict[str, Any]]:
    """Practice-quiz attempts as correctness-bearing (but practice-level) evidence.

    One evidence item per attempt: score = percent of auto-graded questions
    correct. Attempts with zero gradeable questions are recorded without a
    score (submitted, not graded - never guessed).
    """
    rows = _safe_rows(
        db_path,
        """SELECT attempt_id, quiz_title, question_count, correct_count,
                  graded_count, created_at
           FROM student_quiz_attempts
           WHERE student_id = ? AND course_id = ?
           ORDER BY created_at ASC
           LIMIT ?""",
        (student_id, course_id, _MAX_QUIZ_ATTEMPTS),
    )
    items: List[Dict[str, Any]] = []
    for row in rows:
        graded = int(row.get("graded_count") or 0)
        title = row.get("quiz_title") or "practice quiz"
        if graded > 0:
            percent = round(
                int(row.get("correct_count") or 0) / graded * 100.0, 1
            )
            items.append({
                "type": "quiz_score",
                "timestamp": row.get("created_at") or "",
                "text": _excerpt(
                    f"Practice quiz \"{title}\": {int(row.get('correct_count') or 0)}"
                    f"/{graded} correct ({percent}%). Practice activity, "
                    "not an instructor grade."
                ),
                "score": percent,
                "correctness": True,
                "meta": {"quiz_title": title,
                         "attempt_id": row.get("attempt_id"),
                         "practice": True},
            })
        else:
            items.append({
                "type": "quiz_response",
                "timestamp": row.get("created_at") or "",
                "text": _excerpt(
                    f"Practice quiz \"{title}\" submitted "
                    f"({int(row.get('question_count') or 0)} questions, "
                    "no auto-gradable items)."
                ),
                "score": None,
                "correctness": False,
                "meta": {"quiz_title": title,
                         "attempt_id": row.get("attempt_id"),
                         "practice": True},
            })
    return items


def _collect_audio_explanations(db_path: str, student_id: str, course_id: str) -> List[Dict[str, Any]]:
    """Student audio recordings that have a transcript.

    Oral explanations are supplementary evidence: the transcript text is
    available for concept keyword matching, but no score is assigned -
    pronunciation and fluency are never assessed as knowledge.
    """
    rows = _safe_rows(
        db_path,
        """SELECT recording_id, filename, transcript, created_at
           FROM audio_recordings
           WHERE student_id = ? AND course_id = ?
             AND transcript IS NOT NULL AND TRIM(transcript) != ''
           ORDER BY created_at ASC
           LIMIT ?""",
        (student_id, course_id, _MAX_AUDIO_RECORDINGS),
    )
    items: List[Dict[str, Any]] = []
    for row in rows:
        items.append({
            "type": "audio_explanation",
            "timestamp": row.get("created_at") or "",
            "text": _excerpt(
                f"Oral explanation \"{row.get('filename') or 'recording'}\": "
                f"{row.get('transcript') or ''}"
            ),
            "score": None,
            "correctness": False,
            "meta": {"recording_id": row.get("recording_id"),
                     "filename": row.get("filename") or "",
                     "supplementary": True},
        })
    return items


def _sort_key(item: Dict[str, Any]) -> tuple:
    ts = str(item.get("timestamp") or "9999-12-31T23:59:59")
    return (ts, str(item.get("type")), str(item.get("text")))


def collect_student_evidence(db_path: str, student_id: str, course_id: str) -> Dict[str, Any]:
    """Collect all available evidence for one student in one course.

    Returns a dict::

        {
          "student_id": ..., "course_id": ...,
          "display_name": ...,
          "evidence": [ {id, type, timestamp, text, score, correctness, meta}, ... ],
          "counts": {type: count},
          "missing_sources": ["table-or-feature names with no data"],
        }
    """
    evidence: List[Dict[str, Any]] = []
    evidence.extend(_collect_chat_questions(db_path, student_id, course_id))
    evidence.extend(_collect_submissions(db_path, student_id, course_id))
    evidence.extend(_collect_ai_preliminary(db_path, student_id, course_id))
    evidence.extend(_collect_test_scores(db_path, student_id, course_id))
    evidence.extend(_collect_quiz_attempts(db_path, student_id, course_id))
    evidence.extend(_collect_audio_explanations(db_path, student_id, course_id))
    evidence.extend(_collect_activity(db_path, student_id, course_id))

    evidence.sort(key=_sort_key)
    for index, item in enumerate(evidence, start=1):
        item["id"] = f"EV-{index}"

    counts: Dict[str, int] = {}
    for item in evidence:
        kind = item.get("type") or "unknown"
        counts[kind] = counts.get(kind, 0) + 1

    name_rows = _safe_rows(
        db_path, "SELECT display_name FROM users WHERE id = ?", (student_id,),
    )
    display_name = name_rows[0].get("display_name") if name_rows else ""

    # Feature areas that produced nothing - reported honestly in the overview.
    missing: List[str] = []
    if counts.get("chat_question", 0) == 0:
        missing.append("chat_questions")
    if counts.get("submission_grade", 0) == 0:
        missing.append("graded_submissions")
    if counts.get("test_score", 0) == 0:
        missing.append("pre_post_scores")
    if not any(k.startswith("activity") or k == "activity" for k in counts):
        missing.append("activity_log")
    if counts.get("quiz_score", 0) == 0 and counts.get("quiz_response", 0) == 0:
        missing.append("quiz_results")
    missing.append("hint_requests")       # not implemented in the app yet

    return {
        "student_id": student_id,
        "course_id": course_id,
        "display_name": display_name or student_id,
        "evidence": evidence,
        "counts": counts,
        "missing_sources": missing,
        "collected_at": datetime.now().isoformat(timespec="seconds"),
    }
