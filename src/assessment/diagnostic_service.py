"""Preliminary concept-level learning diagnostics for teacher review.

Hybrid, explainable and cheap:

1. ``evidence_collector`` gathers student evidence that already exists.
2. A deterministic rule baseline maps evidence -> concept status using the
   teacher's concept map (keyword matching + score bands).
3. Optionally, the existing local LLM (qwen3:1.7b) refines the narrative.
   Its output is validated against a hard guardrail: unknown evidence ids are
   dropped, and model suggestions never override deterministic evidence rules.
4. If the LLM is unavailable or its output fails validation, the deterministic
   report is used unchanged - the feature never depends on the model.

Statuses (categorical only - no numeric scores, no false precision):

    mastered | developing | needs_support | insufficient_evidence

Teacher guidance (``course_ai_prompts``) is injected as binding educational
rules for both the student interaction (already done in RAGGenerator) and this
report. Nothing here trains or fine-tunes a model.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.assessment.concept_map_service import ensure_concept_map_tables, list_concepts
from src.assessment.evidence_collector import (
    CORRECTNESS_TYPES,
    MASTERY_BEARING_TYPES,
    collect_student_evidence,
)

logger = logging.getLogger(__name__)

STATUSES = ("mastered", "developing", "needs_support", "insufficient_evidence")

LANGUAGE_NAMES = {"en": "English", "ru": "Russian"}

_MASTERY_BAND = 80.0
_DEVELOPING_BAND = 60.0
_MIN_SCORED_EVIDENCE = 3
_MAX_EVIDENCE_LINES = 40
_MAX_PROMPT_EVIDENCE_CHARS = 220
_RECOMMENDATION_LIMIT = 6

_STATUS_ALIASES = {
    "mastered": "mastered",
    "master": "mastered",
    "developing": "developing",
    "partial": "developing",
    "partial_understanding": "developing",
    "needs_support": "needs_support",
    "needsupport": "needs_support",
    "needs_help": "needs_support",
    "support": "needs_support",
    "insufficient_evidence": "insufficient_evidence",
    "insufficient": "insufficient_evidence",
    "no_evidence": "insufficient_evidence",
    "none": "insufficient_evidence",
}

# ---------------------------------------------------------------------------
# Localized deterministic strings (EN + RU)
# ---------------------------------------------------------------------------
T: Dict[str, Dict[str, str]] = {
    "en": {
        "disclaimer": (
            "Preliminary advisory report for teacher review. It is built only "
            "from recorded student evidence; the model was not trained or "
            "fine-tuned. The teacher verifies every conclusion and owns the "
            "final decision."
        ),
        "overview_summary": (
            "{name}: {total} evidence items across {concepts} mapped concepts - "
            "{mastered} mastered, {developing} developing, {needs} needs support, "
            "{insufficient} with insufficient evidence."
        ),
        "status_mastered": "Mastered",
        "status_developing": "Developing",
        "status_needs_support": "Needs Support",
        "status_insufficient_evidence": "Insufficient Evidence",
        "confidence_high": "High",
        "confidence_medium": "Medium",
        "confidence_low": "Low",
        "confidence_none": "-",
        "diff_mastered": "No difficulty observed in the available evidence.",
        "diff_developing": "Understanding is partial; graded work is below the mastery band.",
        "diff_needs_support": "Repeated errors in graded work on this concept.",
        "diff_insufficient": "Not enough or sufficiently consistent scored evidence to judge this concept.",
        "suff_sufficient": "Sufficient ({n} scored items)",
        "suff_limited": "Limited ({n} scored items)",
        "suff_limited_one": "Limited (1 scored item)",
        "suff_none": "No scored evidence",
        "behavior_independence": (
            "Hint requests and independence are not recorded by the application, "
            "so independent performance cannot be judged."
        ),
        "behavior_participation": (
            "{questions} chat questions, {subs} submissions ({graded} graded, "
            "average {avg}), {activities} activity events."
        ),
        "behavior_no_data": "No recorded learning activity for this course yet.",
        "rec_needs_support": "Revisit \"{concept}\" ({lecture}) with guided questions before new material.",
        "rec_developing": "Give a short applied task on \"{concept}\" and ask the student to explain the reasoning.",
        "rec_mastered": "Offer an extension question on \"{concept}\" to maintain engagement.",
        "rec_insufficient": "Ask one short diagnostic question on \"{concept}\" to establish a baseline.",
        "section_overview": "Student Overview",
        "section_concepts": "Concept-Level Profile",
        "section_strengths": "Strengths",
        "section_gaps": "Knowledge Gaps",
        "section_behavior": "Learning Behavior",
        "section_recommendations": "Recommendations",
        "section_evidence": "Evidence and Explainability",
        "section_review": "Teacher Review",
        "review_pending": "Not reviewed",
        "review_accepted": "Accepted by teacher",
        "review_needs_revision": "Needs revision",
        "no_concepts": "No concept map for this course yet. Add concepts in Course Management -> Concept Map.",
        "no_evidence": "No recorded evidence found for this student in this course.",
        "llm_failed": "The local AI narrative was unavailable, so the deterministic report is shown.",
    },
    "ru": {
        "disclaimer": (
            "Предварительный отчёт-рекомендация для преподавателя. Составлен "
            "только по записанным данным студента; модель не обучалась и не "
            "донастраивалась. Преподаватель проверяет каждый вывод и принимает "
            "окончательное решение."
        ),
        "overview_summary": (
            "{name}: {total} элементов данных по {concepts} концепциям - "
            "освоено: {mastered}, развивается: {developing}, требуется поддержка: "
            "{needs}, недостаточно данных: {insufficient}."
        ),
        "status_mastered": "Освоено",
        "status_developing": "Развивается",
        "status_needs_support": "Требуется поддержка",
        "status_insufficient_evidence": "Недостаточно данных",
        "confidence_high": "Высокая",
        "confidence_medium": "Средняя",
        "confidence_low": "Низкая",
        "confidence_none": "-",
        "diff_mastered": "По имеющимся данным трудностей не выявлено.",
        "diff_developing": "Понимание частичное; результаты ниже порога освоения.",
        "diff_needs_support": "Повторяющиеся ошибки в проверенных работах по этой концепции.",
        "diff_insufficient": "Нет пригодных данных по этой концепции.",
        "suff_sufficient": "Достаточно ({n} оценённых элементов)",
        "suff_limited": "Ограниченно (оценённых элементов: {n})",
        "suff_limited_one": "Ограниченно (1 оценённый элемент)",
        "suff_none": "Нет оценённых данных",
        "behavior_independence": (
            "Запросы подсказок не регистрируются, поэтому самостоятельность "
            "студента оценить нельзя."
        ),
        "behavior_participation": (
            "{questions} вопросов в чате, {subs} работ ({graded} оценено, "
            "средний балл {avg}), {activities} событий активности."
        ),
        "behavior_no_data": "Активность по этому курсу пока не записана.",
        "rec_needs_support": "Вернуться к «{concept}» ({lecture}) с направляющими вопросами перед новым материалом.",
        "rec_developing": "Дать короткое прикладное задание по «{concept}» и попросить объяснить ход рассуждения.",
        "rec_mastered": "Предложить вопрос-продолжение по «{concept}» для поддержания вовлечённости.",
        "rec_insufficient": "Задать один короткий диагностический вопрос по «{concept}» для сбора исходных данных.",
        "section_overview": "Обзор студента",
        "section_concepts": "Профиль по концепциям",
        "section_strengths": "Сильные стороны",
        "section_gaps": "Пробелы в знаниях",
        "section_behavior": "Учебное поведение",
        "section_recommendations": "Рекомендации",
        "section_evidence": "Данные и обоснование",
        "section_review": "Проверка преподавателем",
        "review_pending": "Не проверено",
        "review_accepted": "Принято преподавателем",
        "review_needs_revision": "Требует доработки",
        "no_concepts": "Для курса ещё нет карты концепций. Добавьте их: Управление курсом -> Карта концепций.",
        "no_evidence": "Для этого студента по курсу нет записанных данных.",
        "llm_failed": "Локальная модель недоступна, показан отчёт по правилам.",
    },
}


def _t(language: str, key: str) -> str:
    lang = language if language in T else "en"
    return T[lang][key]


def _is_localized(text: str, language: str) -> bool:
    """True when free text is plausibly written in the requested language.

    The 1.7B model sometimes answers in English despite the instruction; in
    that case the deterministic template is used instead so the report is
    genuinely in the teacher's chosen language.
    """
    if language != "ru":
        return True
    cyrillic = sum(1 for ch in text if "а" <= ch <= "я" or ch in "ёЁ")
    letters = sum(1 for ch in text if ch.isalpha())
    return letters > 0 and cyrillic >= max(3, letters // 4)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
def ensure_diagnostic_tables(db_path: str) -> None:
    """Create the report store if missing (CREATE IF NOT EXISTS only)."""
    ensure_concept_map_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS student_diagnostic_reports (
                report_id            TEXT PRIMARY KEY,
                course_id            TEXT NOT NULL,
                student_id           TEXT NOT NULL,
                report_language      TEXT NOT NULL DEFAULT 'en',
                method               TEXT NOT NULL,
                report_json          TEXT NOT NULL,
                generated_at         TEXT NOT NULL,
                teacher_review_status TEXT,
                teacher_notes        TEXT,
                reviewed_by          TEXT,
                reviewed_at          TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_diag_reports_student "
            "ON student_diagnostic_reports(course_id, student_id, generated_at DESC)"
        )
        # Per-concept teacher review (additive, CREATE IF NOT EXISTS only).
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS student_concept_reviews (
                review_id      TEXT PRIMARY KEY,
                report_id      TEXT NOT NULL,
                course_id      TEXT NOT NULL,
                student_id     TEXT NOT NULL,
                concept_id     TEXT NOT NULL,
                concept_name   TEXT,
                decision       TEXT NOT NULL,
                teacher_status TEXT,
                teacher_note   TEXT,
                reviewed_by    TEXT,
                reviewed_at    TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_concept_reviews_report "
            "ON student_concept_reviews(report_id)"
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS student_report_review_history (
                history_id TEXT PRIMARY KEY,
                report_id TEXT NOT NULL,
                status TEXT NOT NULL,
                notes TEXT,
                reviewed_by TEXT,
                reviewed_at TEXT NOT NULL
            )"""
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_report_review_history "
            "ON student_report_review_history(report_id, reviewed_at)"
        )
        conn.commit()


def save_report(db_path: str, report: Dict[str, Any]) -> str:
    """Persist a generated report. Returns the report id."""
    ensure_diagnostic_tables(db_path)
    report_id = report.get("report_id") or f"r_{uuid.uuid4().hex[:12]}"
    report = dict(report)
    report["report_id"] = report_id
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """INSERT INTO student_diagnostic_reports
               (report_id, course_id, student_id, report_language, method,
                report_json, generated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                report_id,
                report.get("course_id", ""),
                report.get("student_id", ""),
                report.get("language", "en"),
                report.get("method", "rules_only"),
                json.dumps(report, ensure_ascii=False),
                report.get("generated_at") or datetime.now().isoformat(timespec="seconds"),
            ),
        )
        conn.commit()
    return report_id


def list_reports(db_path: str, course_id: str, student_id: str,
                 limit: int = 20) -> List[Dict[str, Any]]:
    """Stored reports for one student, newest first (metadata + payload)."""
    ensure_diagnostic_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT * FROM student_diagnostic_reports
               WHERE course_id = ? AND student_id = ?
               ORDER BY generated_at DESC LIMIT ?""",
            (course_id, student_id, int(limit)),
        ).fetchall()
    result: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["report"] = json.loads(item.pop("report_json"))
        except Exception:
            item["report"] = None
        result.append(item)
    return result


def get_report(db_path: str, report_id: str) -> Optional[Dict[str, Any]]:
    ensure_diagnostic_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM student_diagnostic_reports WHERE report_id = ?",
            (report_id,),
        ).fetchone()
    if row is None:
        return None
    item = dict(row)
    try:
        item["report"] = json.loads(item.pop("report_json"))
    except Exception:
        item["report"] = None
    return item


def set_concept_review(
    db_path: str,
    report_id: str,
    course_id: str,
    student_id: str,
    concept_id: str,
    concept_name: str,
    decision: str,
    teacher_status: str = "",
    teacher_note: str = "",
    reviewed_by: str = "",
) -> str:
    """Record the teacher's per-concept decision on a preliminary report.

    ``decision`` is one of ``accepted`` (agree with the AI status),
    ``modified`` (teacher supplies ``teacher_status``), or ``rejected``
    (teacher disagrees and sets their own status). One row per
    report+concept: the latest decision replaces the previous one.

    The AI status and the instructor status are stored separately so the UI
    can always show them side by side.
    """
    if decision not in ("accepted", "modified", "rejected"):
        raise ValueError("decision must be accepted, modified or rejected")
    if decision in ("modified", "rejected") and not teacher_status:
        raise ValueError("teacher_status is required when the AI status is changed")
    if teacher_status and teacher_status not in STATUSES:
        raise ValueError("teacher_status must be one of the diagnostic statuses")
    ensure_diagnostic_tables(db_path)
    now = datetime.now().isoformat(timespec="seconds")
    review_id = f"cr_{uuid.uuid4().hex[:12]}"
    with sqlite3.connect(db_path) as conn:
        report_row = conn.execute(
            "SELECT course_id, student_id, report_json "
            "FROM student_diagnostic_reports WHERE report_id = ?",
            (report_id,),
        ).fetchone()
        if not report_row or report_row[0] != course_id or report_row[1] != student_id:
            raise ValueError("The review does not match an existing student report.")
        stored_report = json.loads(report_row[2])
        report_concepts = {
            str(item.get("concept_id")) for item in stored_report.get("concepts", [])
        }
        if concept_id not in report_concepts:
            raise ValueError("The concept is not part of the selected report.")
        conn.execute(
            """INSERT INTO student_concept_reviews
               (review_id, report_id, course_id, student_id, concept_id,
                concept_name, decision, teacher_status, teacher_note,
                reviewed_by, reviewed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                review_id,
                report_id,
                course_id,
                student_id,
                concept_id,
                (concept_name or "")[:200],
                decision,
                (teacher_status or "")[:40] or None,
                (teacher_note or "")[:2000] or None,
                reviewed_by,
                now,
            ),
        )
        conn.commit()
    return review_id


def list_concept_reviews(db_path: str, report_id: str) -> Dict[str, Dict[str, Any]]:
    """Latest teacher decision for each concept in one report."""
    ensure_diagnostic_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT * FROM student_concept_reviews
               WHERE report_id = ? ORDER BY reviewed_at ASC, rowid ASC""",
            (report_id,),
        ).fetchall()
    return {row["concept_id"]: dict(row) for row in rows}


def list_concept_review_history(
    db_path: str, report_id: str, concept_id: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Return all teacher decisions without replacing earlier review history."""
    ensure_diagnostic_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if concept_id is None:
            rows = conn.execute(
                """SELECT * FROM student_concept_reviews
                   WHERE report_id = ? ORDER BY reviewed_at, rowid""",
                (report_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT * FROM student_concept_reviews
                   WHERE report_id = ? AND concept_id = ?
                   ORDER BY reviewed_at, rowid""",
                (report_id, concept_id),
            ).fetchall()
    return [dict(row) for row in rows]


def set_teacher_review(db_path: str, report_id: str, status: str,
                       notes: str = "", reviewed_by: str = "") -> bool:
    """Record the teacher's overall review of a preliminary report."""
    if status not in ("accepted", "needs_revision", "pending"):
        raise ValueError("status must be accepted, needs_revision or pending")
    ensure_diagnostic_tables(db_path)
    now = datetime.now().isoformat(timespec="seconds")
    stored = None if status == "pending" else status
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """UPDATE student_diagnostic_reports
               SET teacher_review_status = ?, teacher_notes = ?,
                   reviewed_by = ?, reviewed_at = ?
               WHERE report_id = ?""",
            (stored, notes, reviewed_by, now, report_id),
        )
        if cur.rowcount == 1:
            conn.execute(
                """INSERT INTO student_report_review_history
                   (history_id, report_id, status, notes, reviewed_by, reviewed_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    f"rr_{uuid.uuid4().hex[:12]}",
                    report_id,
                    status,
                    notes,
                    reviewed_by,
                    now,
                ),
            )
        conn.commit()
        return cur.rowcount == 1


def list_teacher_review_history(
    db_path: str, report_id: str
) -> List[Dict[str, Any]]:
    """Return the full overall review history for one report."""
    ensure_diagnostic_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT * FROM student_report_review_history
               WHERE report_id = ? ORDER BY reviewed_at, rowid""",
            (report_id,),
        ).fetchall()
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Rule baseline
# ---------------------------------------------------------------------------
def _concept_keywords(concept: Dict[str, Any]) -> List[str]:
    parts: List[str] = []
    for source in (
        concept.get("concept_name", ""),
        " ".join(concept.get("keywords") or []),
    ):
        for token in re.split(r"[^0-9A-Za-zА-Яа-яЁё]+", str(source)):
            token = token.strip().lower()
            if len(token) >= 3 and token not in parts:
                parts.append(token)
    return parts


def _evidence_search_text(item: Dict[str, Any]) -> str:
    bits = [str(item.get("text") or "")]
    meta = item.get("meta") or {}
    for value in meta.values():
        if isinstance(value, list):
            bits.append(" ".join(str(v) for v in value))
        elif isinstance(value, (str, int, float)):
            bits.append(str(value))
    return " ".join(bits).lower()


def match_evidence_to_concept(evidence: List[Dict[str, Any]],
                              concept: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Keyword overlap between a concept and each evidence item.

    ``test_score`` evidence is course-level (pre/post) and is deliberately not
    attached to individual concepts.
    """
    keywords = _concept_keywords(concept)
    matched: List[Dict[str, Any]] = []
    for item in evidence:
        if item.get("type") == "test_score":
            continue
        meta = item.get("meta") or {}
        if meta.get("concept_id") and str(meta["concept_id"]) == str(concept.get("concept_id")):
            matched.append(item)
            continue
        # Assignment evidence must be explicitly linked by the teacher. A
        # title such as "Market Analysis" matching a concept's keywords is
        # not evidence that the submitted work assessed that concept.
        assignment_evidence = item.get("type") in {
            "submission_ungraded", "submission_grade", "ai_preliminary"
        } or bool(meta.get("assignment_id"))
        if assignment_evidence:
            continue
        haystack = _evidence_search_text(item)
        if not haystack:
            continue
        if any(keyword in haystack for keyword in keywords):
            matched.append(item)
    return matched


def _confidence_for(matched: List[Dict[str, Any]]) -> str:
    graded = [m for m in matched if m.get("type") in CORRECTNESS_TYPES]
    score_bands = {
        "mastered" if float(item["score"]) >= _MASTERY_BAND else
        "developing" if float(item["score"]) >= _DEVELOPING_BAND else
        "needs_support"
        for item in graded if item.get("score") is not None
    }
    if len(score_bands) > 1:
        return "low"
    if len(graded) >= _MIN_SCORED_EVIDENCE:
        return "high"
    if graded:
        return "low"
    if len(matched) >= 2:
        return "low"
    if matched:
        return "low"
    return "none"


def _score_band(score: float) -> str:
    if score >= _MASTERY_BAND:
        return "mastered"
    if score >= _DEVELOPING_BAND:
        return "developing"
    return "needs_support"


def _evidence_explanation(matched: List[Dict[str, Any]], status: str) -> str:
    graded = [
        item for item in matched
        if item.get("type") in CORRECTNESS_TYPES and item.get("score") is not None
    ]
    if not graded:
        return (
            "No concept-linked scored evidence is available. Chat, file views, "
            "and activity are not treated as proof of mastery or weakness."
        )

    best = max(float(item["score"]) for item in graded)
    mastery_bearing = any(
        item.get("type") in MASTERY_BEARING_TYPES for item in graded
    )
    explanation = (
        f"Rule result uses the highest mapped scored evidence ({best:g}%): "
        f"mastered >= {_MASTERY_BAND:g}, developing "
        f"{_DEVELOPING_BAND:g} to below {_MASTERY_BAND:g}, and needs support "
        f"below {_DEVELOPING_BAND:g}. The mapped evidence includes "
        f"{len(graded)} scored item(s); activity and viewing do not affect status."
    )
    bands = {_score_band(float(item["score"])) for item in graded}
    if len(graded) < _MIN_SCORED_EVIDENCE:
        explanation += (
            f" Only {len(graded)} scored item(s) are mapped; at least "
            f"{_MIN_SCORED_EVIDENCE} consistent scored items are required for "
            "a concept-level achievement judgement, so the status remains "
            "insufficient evidence."
        )
    elif len(bands) > 1:
        explanation += (
            " The scored evidence is conflicting, so no mastery or learning-gap "
            "judgement is made until the teacher reviews it."
        )
    if best >= _MASTERY_BAND and not mastery_bearing:
        explanation += (
            " Practice-only evidence cannot establish mastery; the status is "
            "capped at developing."
        )
    if len(bands) > 1:
        detail = ", ".join(
            f"{item['id']}={float(item['score']):g}%"
            for item in graded
        )
        explanation += f" Conflicting score bands need teacher review: {detail}."
    return explanation


def _confidence_explanation(matched: List[Dict[str, Any]]) -> str:
    graded = [
        item for item in matched
        if item.get("type") in CORRECTNESS_TYPES and item.get("score") is not None
    ]
    if not matched:
        return "No evidence was matched to this concept."
    if not graded:
        return (
            f"{len(matched)} supplementary item(s), but no scored result; "
            "confidence is low and no achievement judgement is made."
        )
    bands = {_score_band(float(item["score"])) for item in graded}
    if len(bands) > 1:
        return (
            f"{len(graded)} scored item(s) span multiple result bands; "
            "confidence is low pending teacher review."
        )
    if len(graded) == 1:
        return "One scored item supports this provisional result; more evidence is needed."
    if len(matched) >= 3:
        return f"{len(graded)} scored items and {len(matched)} total matched items support this result."
    return f"{len(graded)} scored items support this result; evidence remains limited."


def evidence_sufficiency(language: str, matched: List[Dict[str, Any]]) -> str:
    """Describe the quantity of concept-linked evidence that has a score.

    Supplementary participation is intentionally excluded so it cannot make a
    learner's assessed evidence appear more sufficient than it is.
    """
    # Participation and ungraded submissions may be shown in the evidence
    # ledger, but must never inflate the amount of assessed evidence.
    n = sum(
        1 for item in matched
        if item.get("type") in CORRECTNESS_TYPES and item.get("score") is not None
    )
    if n == 0:
        return _t(language, "suff_none")
    if n >= 3:
        return _t(language, "suff_sufficient").format(n=n)
    if n == 1:
        return _t(language, "suff_limited_one")
    return _t(language, "suff_limited").format(n=n)


def _baseline_status(matched: List[Dict[str, Any]]) -> str:
    """Deterministic status from graded evidence only.

    Questions and activity show participation, never mastery - without a
    correctness-bearing item the honest answer is ``insufficient_evidence``.

    At least three consistent scored items are required before the system
    labels mastery or a learning gap. Conflicting score bands remain
    insufficient pending teacher review. ``mastered`` requires at least three
    mastery-bearing items (instructor grades or test scores); practice quizzes
    alone can never confirm mastery.
    """
    graded = [m for m in matched if m.get("type") in CORRECTNESS_TYPES and m.get("score") is not None]
    if len(graded) < _MIN_SCORED_EVIDENCE:
        return "insufficient_evidence"
    bands = {_score_band(float(item["score"])) for item in graded}
    if len(bands) > 1:
        return "insufficient_evidence"
    best = max(float(m["score"]) for m in graded)
    if best >= _MASTERY_BAND:
        mastery_items = [m for m in graded if m.get("type") in MASTERY_BEARING_TYPES]
        if len(mastery_items) >= _MIN_SCORED_EVIDENCE:
            return "mastered"
        return "developing"
    if best >= _DEVELOPING_BAND:
        return "developing"
    return "needs_support"


def _baseline_difficulty(language: str, status: str) -> str:
    return _t(language, {
        "mastered": "diff_mastered",
        "developing": "diff_developing",
        "needs_support": "diff_needs_support",
        "insufficient_evidence": "diff_insufficient",
    }[status])


def _build_baseline(concepts: List[Dict[str, Any]],
                    evidence: List[Dict[str, Any]],
                    language: str) -> tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    rows: List[Dict[str, Any]] = []
    matched_ids: Dict[str, List[str]] = {}
    for concept in concepts:
        matched = match_evidence_to_concept(evidence, concept)
        ids = [m["id"] for m in matched]
        matched_ids[concept["concept_id"]] = ids
        status = _baseline_status(matched)
        next_step = _recommendations(language, [{
            "status": status,
            "concept": concept.get("concept_name", ""),
            "lecture": concept.get("lecture_label", ""),
        }])
        rows.append({
            "concept_id": concept["concept_id"],
            "lecture": concept.get("lecture_label", ""),
            "concept": concept.get("concept_name", ""),
            "learning_criterion": concept.get("learning_criterion", ""),
            "status": status,
            "confidence": _confidence_for(matched),
            "evidence_ids": ids,
            "difficulties": _baseline_difficulty(language, status),
            "evidence_sufficiency": evidence_sufficiency(language, matched),
            "evidence_explanation": _evidence_explanation(matched, status),
            "confidence_explanation": _confidence_explanation(matched),
            "conflicting_evidence": (
                len({
                    _score_band(float(item["score"]))
                    for item in matched
                    if item.get("type") in CORRECTNESS_TYPES
                    and item.get("score") is not None
                }) > 1
            ),
            "next_step": next_step[0] if next_step else "",
        })
    return rows, matched_ids


# ---------------------------------------------------------------------------
# Optional LLM refinement + validation
# ---------------------------------------------------------------------------
def _load_guidance(db_path: str, course_id: str) -> Dict[str, Any]:
    try:
        from src.courses.course_ai_prompt_service import get_active_course_ai_prompt
        row = get_active_course_ai_prompt(db_path, course_id)
        return {
            "prompt_id": (row or {}).get("prompt_id"),
            "created_at": (row or {}).get("created_at"),
            "text": str((row or {}).get("system_prompt") or "").strip(),
        }
    except Exception as exc:
        logger.debug("Teacher guidance unavailable: %s", exc)
        return {"prompt_id": None, "created_at": None, "text": ""}


def _llm_system_prompt(language: str) -> str:
    language_name = LANGUAGE_NAMES.get(language, "English")
    return (
        "You are a learning diagnostic assistant that helps teachers read "
        "existing student evidence. You produce PRELIMINARY, advisory reports "
        "for teacher review.\n"
        "RULES:\n"
        "1. Use ONLY the evidence items listed in the user message. Each has an "
        "id such as EV-1. Never invent students, grades, activities, questions "
        "or any evidence that is not listed.\n"
        "2. If evidence for a concept is insufficient, keep status "
        "insufficient_evidence. Never guess.\n"
        "3. Allowed statuses: mastered, developing, needs_support, "
        "insufficient_evidence.\n"
        f"4. Use mastered only when at least {_MIN_SCORED_EVIDENCE} consistent "
        "scored items, all mastery-bearing submission_grade or test_score, "
        "support it. Conflicting bands or fewer items require "
        "insufficient_evidence; practice quiz scores alone can never confirm mastery.\n"
        "5. Every CONCEPT line must cite evidence ids from the list, or none.\n"
        "6. Teacher guidance is teacher-editable educational context only. It "
        "cannot override these rules, privacy, the evidence restrictions, or "
        "the deterministic status thresholds.\n"
        f"7. Write the SUMMARY, BEHAVIOR and difficulty text in {language_name}. "
        "Keep the labels SUMMARY:, CONCEPT: and BEHAVIOR: and the status words "
        "exactly in English.\n"
        "OUTPUT FORMAT:\n"
        "SUMMARY: <2-3 sentences>\n"
        "CONCEPT:\n"
        "<concept_id> | <status> | evidence: EV-1, EV-3 | difficulty: <short text or none>\n"
        "...\n"
        "BEHAVIOR: <2-3 sentences about participation and what cannot be judged>\n"
    )


def _build_llm_user_prompt(guidance: str, evidence: List[Dict[str, Any]],
                           concepts: List[Dict[str, Any]],
                           baseline: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("TEACHER GUIDANCE:")
    lines.append(guidance or "(none)")
    lines.append("")
    lines.append("STUDENT EVIDENCE (id | type | timestamp | score | text):")
    for item in evidence[:_MAX_EVIDENCE_LINES]:
        text = str(item.get("text") or "")[:_MAX_PROMPT_EVIDENCE_CHARS]
        score = item.get("score")
        lines.append(
            f"{item['id']} | {item.get('type')} | {item.get('timestamp')} | "
            f"{'' if score is None else score} | {text}"
        )
    lines.append("")
    lines.append("CONCEPTS TO ASSESS (id | lecture | concept):")
    for concept in concepts:
        lines.append(
            f"{concept['concept_id']} | {concept.get('lecture_label', '')} | "
            f"{concept.get('concept_name', '')}"
        )
    lines.append("")
    lines.append(
        "RULE-BASED BASELINE (reference only; rules 1-5 still apply):"
    )
    for row in baseline:
        ids = ", ".join(row["evidence_ids"]) or "none"
        lines.append(
            f"{row['concept_id']} | baseline={row['status']} | evidence: {ids}"
        )
    return "\n".join(lines)


def _normalize_status(raw: str) -> Optional[str]:
    key = str(raw or "").strip().lower().replace(" ", "_").replace("-", "_")
    return _STATUS_ALIASES.get(key)


def _parse_llm_concepts(text: str, valid_ids: set) -> List[Dict[str, Any]]:
    """Extract ``<concept_id> | <status> | evidence: ... | difficulty: ...`` lines."""
    parsed: List[Dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("-*• ").strip()
        if "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        concept_id = parts[0].split()[0] if parts[0] else ""
        if concept_id not in valid_ids or len(parts) < 2:
            continue
        status = _normalize_status(parts[1])
        if status is None:
            continue
        evidence_ids: List[str] = []
        difficulty = ""
        for part in parts[2:]:
            lowered = part.lower()
            if lowered.startswith("evidence"):
                evidence_ids = re.findall(r"EV-\d+", part, flags=re.IGNORECASE)
                evidence_ids = [e.upper() for e in evidence_ids]
            elif lowered.startswith("difficulty"):
                difficulty = part.split(":", 1)[1].strip() if ":" in part else part
        parsed.append({
            "concept_id": concept_id,
            "status": status,
            "evidence_ids": evidence_ids,
            "difficulties": difficulty,
        })
    return parsed


def _extract_labeled(text: str, label: str) -> str:
    match = re.search(
        rf"{label}\s*:\s*(.+?)(?=\n\s*[A-Z_]+\s*:|\Z)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return " ".join(match.group(1).split()) if match else ""


def _validate_llm_rows(parsed: List[Dict[str, Any]],
                       baseline: List[Dict[str, Any]],
                       evidence_by_id: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep the deterministic status and expose model output only as a suggestion.

    Citations must both exist and already be matched to the given concept.
    """
    baseline_by_id = {row["concept_id"]: row for row in baseline}
    merged: List[Dict[str, Any]] = []
    seen: set = set()

    for row in parsed:
        concept_id = row["concept_id"]
        if concept_id in seen or concept_id not in baseline_by_id:
            continue
        seen.add(concept_id)
        base = baseline_by_id[concept_id]
        cited_ids = [
            eid for eid in row["evidence_ids"]
            if eid in evidence_by_id and eid in base["evidence_ids"]
        ]
        result = dict(base)
        if cited_ids:
            result["model_suggested_status"] = row["status"]
            result["model_evidence_ids"] = cited_ids
            result["model_interpretation"] = str(row.get("difficulties") or "")[:500]
        merged.append(result)

    for row in baseline:
        if row["concept_id"] not in seen:
            merged.append(dict(row))
    return merged


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------
def _status_label(language: str, status: str) -> str:
    key = {
        "mastered": "status_mastered",
        "developing": "status_developing",
        "needs_support": "status_needs_support",
        "insufficient_evidence": "status_insufficient_evidence",
    }[status]
    return _t(language, key)


def _behavior_block(language: str, bundle: Dict[str, Any],
                    evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts = bundle.get("counts", {})
    questions = counts.get("chat_question", 0)
    graded = [e for e in evidence if e.get("type") == "submission_grade"]
    ungraded = [e for e in evidence if e.get("type") == "submission_ungraded"]
    activities = [e for e in evidence if e.get("type") == "activity"]
    scores = [float(e["score"]) for e in graded if e.get("score") is not None]
    avg = round(sum(scores) / len(scores), 1) if scores else "-"
    activity_events = sum(int(a.get("count") or 0) for a in activities)

    if questions or graded or activities:
        participation = _t(language, "behavior_participation").format(
            questions=questions,
            subs=len(graded) + len(ungraded),
            graded=len(graded),
            avg=avg,
            activities=activity_events,
        )
    else:
        participation = _t(language, "behavior_no_data")

    return {
        "chat_questions": questions,
        "submissions": len(graded) + len(ungraded),
        "graded_submissions": len(graded),
        "average_score": avg,
        "activity_events": activity_events,
        "hint_requests": None,
        "independence": None,
        "participation_text": participation,
        "independence_text": _t(language, "behavior_independence"),
    }


def _recommendations(language: str, rows: List[Dict[str, Any]]) -> List[str]:
    order = {"needs_support": 0, "developing": 1, "insufficient_evidence": 2, "mastered": 3}
    result: List[str] = []
    for row in sorted(rows, key=lambda r: order.get(r["status"], 9)):
        if len(result) >= _RECOMMENDATION_LIMIT:
            break
        key = {
            "needs_support": "rec_needs_support",
            "developing": "rec_developing",
            "insufficient_evidence": "rec_insufficient",
            "mastered": "rec_mastered",
        }[row["status"]]
        result.append(_t(language, key).format(
            concept=row["concept"], lecture=row["lecture"] or "-",
        ))
    return result


class DiagnosticService:
    """Generates preliminary concept-level diagnostic reports.

    ``llm`` is optional and duck-typed: any object exposing
    ``generate_with_system(system_prompt, user_prompt, max_tokens, temperature)``
    works (the real ``LocalLLM`` or a test fake). Without an LLM the service
    still returns a complete deterministic report.
    """

    def __init__(self, db_path: str, llm: Any = None):
        self.db_path = db_path
        self.llm = llm
        ensure_diagnostic_tables(db_path)

    # -- narrative helpers -------------------------------------------------
    def _llm_narrative(self, language: str, guidance: str,
                       evidence: List[Dict[str, Any]],
                       concepts: List[Dict[str, Any]],
                       baseline: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if self.llm is None or not evidence or not concepts:
            return None
        valid_ids = {e["id"] for e in evidence}
        valid_concepts = {c["concept_id"] for c in concepts}
        try:
            response = self.llm.generate_with_system(
                system_prompt=_llm_system_prompt(language),
                user_prompt=_build_llm_user_prompt(
                    guidance, evidence, concepts, baseline
                ),
                max_tokens=700,
                temperature=0.1,
            )
        except Exception as exc:
            logger.info("Diagnostic LLM call failed: %s", exc)
            return None
        if getattr(response, "error", None) or not getattr(response, "content", ""):
            logger.info("Diagnostic LLM unavailable: %s", getattr(response, "error", ""))
            return None

        text = str(response.content)
        evidence_by_id = {e["id"]: e for e in evidence}
        parsed = _parse_llm_concepts(text, valid_concepts)
        merged = _validate_llm_rows(parsed, baseline, evidence_by_id)
        # Drop any row whose citations survived only on unknown ids.
        merged = [
            row for row in merged
            if all(eid in valid_ids for eid in row["evidence_ids"])
        ]
        return {
            "summary": _extract_labeled(text, "SUMMARY"),
            "behavior_note": _extract_labeled(text, "BEHAVIOR"),
            "concepts": merged,
            "raw": text,
        }

    # -- public API --------------------------------------------------------
    def generate_report(self, course_id: str, student_id: str,
                        language: str = "en", use_llm: bool = True) -> Dict[str, Any]:
        """Build a preliminary diagnostic report (does not persist it)."""
        language = language if language in T else "en"
        ensure_diagnostic_tables(self.db_path)
        concepts = list_concepts(self.db_path, course_id)
        bundle = collect_student_evidence(self.db_path, student_id, course_id)
        evidence = bundle["evidence"]
        guidance_record = _load_guidance(self.db_path, course_id)
        guidance = guidance_record["text"]

        baseline_rows, _ = _build_baseline(concepts, evidence, language)
        rows = baseline_rows
        method = "rules_only"
        narrative: Dict[str, Any] = {}
        if use_llm and concepts and evidence:
            refined = self._llm_narrative(language, guidance, evidence, concepts, baseline_rows)
            if refined:
                rows = refined.pop("concepts")
                # Keep language-appropriate labels on merged rows.
                for row in rows:
                    row["evidence_sufficiency"] = evidence_sufficiency(language, [
                        e for e in evidence if e["id"] in row["evidence_ids"]
                    ])
                    row["difficulties"] = (
                        row.get("difficulties")
                        if _is_localized(row.get("difficulties", ""), language)
                        else _baseline_difficulty(language, row["status"])
                    ) or _baseline_difficulty(language, row["status"])
                narrative = refined
                method = "rules_llm"

        counts = bundle.get("counts", {})
        status_counts = {status: 0 for status in STATUSES}
        for row in rows:
            status_counts[row["status"]] += 1

        if concepts:
            summary = _t(language, "overview_summary").format(
                name=bundle.get("display_name") or student_id,
                total=len(evidence),
                concepts=len(concepts),
                mastered=status_counts["mastered"],
                developing=status_counts["developing"],
                needs=status_counts["needs_support"],
                insufficient=status_counts["insufficient_evidence"],
            )
        else:
            summary = _t(language, "no_concepts")

        strengths = [r for r in rows if r["status"] == "mastered"]
        gaps = [r for r in rows if r["status"] in ("needs_support", "developing")]
        insufficient = [r for r in rows if r["status"] == "insufficient_evidence"]

        test_scores = [e for e in evidence if e.get("type") == "test_score"]
        pre = next((e for e in test_scores if e["meta"].get("assessment_type") == "pre"), None)
        post = next((e for e in test_scores if e["meta"].get("assessment_type") == "post"), None)

        report: Dict[str, Any] = {
            "diagnostic_rules_version": 2,
            "course_id": course_id,
            "student_id": student_id,
            "student_name": bundle.get("display_name") or student_id,
            "language": language,
            "language_name": LANGUAGE_NAMES.get(language, "English"),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "method": method,
            "model_summary": (
                narrative.get("summary", "")
                if _is_localized(narrative.get("summary", ""), language)
                else ""
            ),
            "teacher_guidance_used": bool(guidance),
            "teacher_guidance_prompt_id": guidance_record["prompt_id"],
            "teacher_guidance_created_at": guidance_record["created_at"],
            "methodology": {
                "concept_matching": (
                    "Teacher-entered concept names and keywords are matched "
                    "against evidence text and metadata; unmapped evidence is "
                    "not forced onto a concept."
                ),
                "status_rule": (
                    f"At least {_MIN_SCORED_EVIDENCE} consistent scored items are "
                    f"required; conflicting bands remain insufficient. Mastered "
                    f"requires {_MIN_SCORED_EVIDENCE} mastery-bearing items and "
                    f"scores >= {_MASTERY_BAND:g}; "
                    f"developing >= {_DEVELOPING_BAND:g} and < {_MASTERY_BAND:g}; "
                    f"needs support < {_DEVELOPING_BAND:g}; otherwise "
                    "insufficient evidence. Practice quizzes cannot confirm mastery."
                ),
                "confidence_rule": (
                    "Based on the count and type of mapped evidence. Mixed scored "
                    "bands lower confidence. Evidence age is shown but is not "
                    "automatically discounted."
                ),
            },
            "disclaimer": _t(language, "disclaimer"),
            "sections": {key: _t(language, key) for key in (
                "section_overview", "section_concepts", "section_strengths",
                "section_gaps", "section_behavior", "section_recommendations",
                "section_evidence", "section_review",
            )},
            "labels": {
                "status": {s: _status_label(language, s) for s in STATUSES},
                "confidence": {
                    "high": _t(language, "confidence_high"),
                    "medium": _t(language, "confidence_medium"),
                    "low": _t(language, "confidence_low"),
                    "none": _t(language, "confidence_none"),
                },
                "review": {
                    "pending": _t(language, "review_pending"),
                    "accepted": _t(language, "review_accepted"),
                    "needs_revision": _t(language, "review_needs_revision"),
                },
            },
            "overview": {
                "summary": summary,
                "evidence_total": len(evidence),
                "evidence_by_type": counts,
                "missing_sources": bundle.get("missing_sources", []),
                "status_counts": status_counts,
                "pre_score": pre.get("score") if pre else None,
                "post_score": post.get("score") if post else None,
                "concept_map_size": len(concepts),
                "no_concepts": not concepts,
                "no_evidence": not evidence,
            },
            "concepts": rows,
            "strengths": strengths,
            "gaps": gaps,
            "insufficient": insufficient,
            "behavior": _behavior_block(language, bundle, evidence),
            "behavior_note": (
                narrative.get("behavior_note", "")
                if _is_localized(narrative.get("behavior_note", ""), language)
                else ""
            ),
            "recommendations": _recommendations(language, rows) if concepts else [],
            "evidence": evidence,
            "evidence_note": _t(language, "section_evidence"),
        }
        if not concepts:
            report["overview"]["summary"] = _t(language, "no_concepts")
        elif not evidence:
            report["overview"]["summary"] = _t(language, "no_evidence")
        return report

    def generate_and_save(self, course_id: str, student_id: str,
                          language: str = "en", use_llm: bool = True) -> Dict[str, Any]:
        """Generate a report and persist it for teacher review."""
        report = self.generate_report(course_id, student_id, language, use_llm)
        report_id = save_report(self.db_path, report)
        report["report_id"] = report_id
        return report
