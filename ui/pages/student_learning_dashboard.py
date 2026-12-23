"""Student Learning Dashboard.

Shows the student their own learning evidence for one enrolled course:

- Concept-level status (preliminary AI view vs. instructor-confirmed view,
  always shown side by side and clearly labelled).
- Evidence available per concept (ids and types only).
- Participation activity, kept strictly separate from demonstrated learning.
- Own practice-quiz attempts and own audio recordings.

Privacy rules enforced here:

- Only the signed-in student's own rows are read (ownership checks are also
  applied in the services).
- Teacher private notes are never loaded or displayed.
- Cohort data is not shown.
- Nothing on this page is a grade: statuses are preliminary until the
  instructor confirms them.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, List

import streamlit as st

from ui.components import (
    badge_markup,
    button,
    caption,
    inject_design_system,
    notice,
    page_close,
    page_container,
    subheading,
    table,
    toast,
)
from ui.navigation import current_auth_user, is_demo_mode, require_role
from src.assessment.diagnostic_service import evidence_sufficiency
from src.assessment.concept_map_service import list_concepts
from src.courses.audio_learning_service import transcribe_recording
from src.courses.course_structure_service import list_course_structure_for_student

_STATUS_VARIANT = {
    "mastered": "success",
    "developing": "primary",
    "needs_support": "warning",
    "insufficient_evidence": "secondary",
}

_STATUS_DISPLAY = {
    "mastered": "Mastered",
    "developing": "Developing",
    "needs_support": "Needs Support",
    "insufficient_evidence": "Insufficient Evidence",
}


def _get_db_path() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DB_PATH
        return str(DEMO_DB_PATH)
    from src.core.config import production_db_path
    return production_db_path()


def _display_evidence_sufficiency(concept_row: dict, evidence_by_id: dict) -> str:
    """Use scored evidence only, even if a cached report predates that rule."""
    matched = [
        evidence_by_id[str(evidence_id)]
        for evidence_id in concept_row.get("evidence_ids", [])
        if str(evidence_id) in evidence_by_id
    ]
    return evidence_sufficiency("en", matched)


def _query(db_path: str, sql: str, params=()) -> list:
    import sqlite3
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def _enrolled_courses(db_path: str, student_id: str) -> list:
    return _query(
        db_path,
        """SELECT c.course_id, c.title
           FROM courses c
           JOIN course_enrollments ce ON ce.course_id = c.course_id
           WHERE ce.user_id = ? AND c.status IN ('active', 'published')
           ORDER BY c.title""",
        (student_id,),
    )


def _activity_breakdown(db_path: str, student_id: str, course_id: str) -> list:
    return _query(
        db_path,
        """SELECT activity_type, COUNT(*) AS events, MAX(recorded_at) AS last_at
           FROM student_learning_activity
           WHERE student_id = ? AND course_id = ?
           GROUP BY activity_type
           ORDER BY events DESC""",
        (student_id, course_id),
    )


def _quiz_attempts(db_path: str, student_id: str, course_id: str) -> list:
    try:
        from src.studio.quiz_service import list_quiz_attempts
        return list_quiz_attempts(db_path, student_id, course_id, limit=10)
    except Exception:
        return []


def _recordings(db_path: str, student_id: str, course_id: str) -> list:
    try:
        from src.courses.audio_recording_service import list_audio_recordings
        return list_audio_recordings(db_path, course_id, student_id) or []
    except Exception:
        return []


def _build_concept_rows(db_path: str, course_id: str, student_id: str):
    """Deterministic (rules-only) concept statuses for this student.

    Uses the same thresholds as the teacher report. Never calls the LLM here:
    the student view must be reproducible and must not invent anything.
    """
    try:
        from src.assessment.diagnostic_service import DiagnosticService
        service = DiagnosticService(db_path, llm=None)
        report = service.generate_report(
            course_id, student_id, language="en", use_llm=False
        )
        return report
    except Exception as error:
        return {"error": str(error)}


def _instructor_decisions(db_path: str, course_id: str, student_id: str) -> dict:
    """Latest instructor concept decisions for this student's newest report.

    Only ``decision`` and ``teacher_status`` are read. Teacher notes are
    deliberately never selected.
    """
    try:
        rows = _query(
            db_path,
            """SELECT r.concept_id, r.decision, r.teacher_status, r.reviewed_at
               FROM student_concept_reviews r
               JOIN student_diagnostic_reports d ON d.report_id = r.report_id
               WHERE r.student_id = ? AND r.course_id = ?
               ORDER BY r.reviewed_at DESC""",
            (student_id, course_id),
        )
    except Exception:
        return {}
    decisions: dict = {}
    for row in rows:  # newest first; first write per concept wins
        decisions.setdefault(row["concept_id"], row)
    return decisions


def render() -> None:
    if not require_role(["student"]):
        return

    inject_design_system()
    page_container()

    db_path = _get_db_path()
    auth_user = current_auth_user()
    student_id = auth_user.get("id", "")
    student_name = auth_user.get("display_name") or auth_user.get("username", "Student")

    st.markdown(
        f"""
        <div class="acp-page-header">
            <div>
                <div style="font-size:0.875rem;color:var(--acp-text-secondary);">LEARNING DASHBOARD</div>
                <h1 style="font-weight:700;font-size:1.5rem;color:var(--acp-text);margin:0.25rem 0 0.125rem 0;">{student_name}</h1>
                <div style="font-size:0.875rem;color:var(--acp-text-secondary);">
                    Your own learning evidence. Statuses are preliminary until your teacher confirms them.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not student_id:
        notice("Student identity is unavailable. Sign in again.", variant="warning")
        page_close()
        return

    courses = _enrolled_courses(db_path, student_id)
    if not courses:
        notice("You are not enrolled in any courses yet.", variant="info")
        page_close()
        return

    course_id = st.selectbox(
        "Course",
        options=[c["course_id"] for c in courses],
        format_func=lambda cid: next(
            c["title"] for c in courses if c["course_id"] == cid
        ),
        key="sld_course",
    )

    notice(
        "Participation (questions, activity, practice attempts) is shown "
        "separately from demonstrated learning. Practice results are not grades.",
        variant="info",
    )

    # ------------------------------------------------------------------
    # Course outline as defined by the teacher (units, lessons, concepts)
    # ------------------------------------------------------------------
    subheading("Course outline")
    try:
        units = list_course_structure_for_student(db_path, course_id)
        concepts = list_concepts(db_path, course_id)
    except Exception as error:
        caption(f"Course outline is unavailable right now: {error}")
        units, concepts = [], []
    if not units and not concepts:
        caption("Your teacher has not published an outline for this course yet.")
    else:
        with st.expander("Units, lessons, and concepts", expanded=False):
            for unit in units:
                st.markdown(
                    f"**{html.escape(str(unit.get('title') or 'Unit'))}**"
                )
                if unit.get("description"):
                    caption(html.escape(str(unit["description"])))
                for lesson in unit.get("lessons") or []:
                    st.markdown(
                        f"- {html.escape(str(lesson.get('title') or 'Lesson'))}"
                    )
            if concepts:
                st.markdown("**Concepts**")
                by_lecture: Dict[str, List[str]] = {}
                for concept in concepts:
                    by_lecture.setdefault(
                        str(concept.get("lecture_label") or "General"), []
                    ).append(str(concept.get("concept_name") or ""))
                for lecture, names in by_lecture.items():
                    st.markdown(
                        f"- {html.escape(lecture)}: "
                        + ", ".join(html.escape(name) for name in names if name)
                    )

    # ------------------------------------------------------------------
    # Participation (never mastery)
    # ------------------------------------------------------------------
    subheading("Participation")
    activity = _activity_breakdown(db_path, student_id, course_id)
    attempts = _quiz_attempts(db_path, student_id, course_id)
    recordings = _recordings(db_path, student_id, course_id)

    c1, c2, c3 = st.columns(3)
    c1.metric("Activity events", sum(int(a["events"]) for a in activity))
    c2.metric("Practice quiz attempts", len(attempts))
    c3.metric("Audio recordings", len(recordings))

    if activity:
        rows = [
            [
                html.escape(str(a["activity_type"]).replace("_", " ").title()),
                str(a["events"]),
                html.escape(str(a["last_at"] or "")[:19]),
            ]
            for a in activity
        ]
        table(["Activity", "Events", "Last time"], rows, key_prefix="sld_activity")
    else:
        caption("No participation events recorded yet in this course.")

    caption(
        "Counts above measure how much you engaged. They are not evidence of "
        "mastery and do not affect your grades."
    )

    # ------------------------------------------------------------------
    # Concept-level status: preliminary AI view vs instructor view
    # ------------------------------------------------------------------
    subheading("Concept progress")
    if st.button("Refresh concept progress", key="sld_refresh", type="secondary"):
        st.session_state.pop(f"sld_report_{course_id}", None)
        st.rerun()

    cached = st.session_state.get(f"sld_report_{course_id}")
    if cached is None:
        with st.spinner("Reading your recorded evidence..."):
            cached = _build_concept_rows(db_path, course_id, student_id)
            st.session_state[f"sld_report_{course_id}"] = cached

    if isinstance(cached, dict) and cached.get("error"):
        notice(
            f"Concept progress is unavailable right now: {cached['error']}",
            variant="warning",
        )
        page_close()
        return

    overview = cached.get("overview", {})
    if overview.get("no_concepts"):
        notice(
            "Your teacher has not defined a concept map for this course yet, "
            "so concept-level progress cannot be shown.",
            variant="info",
        )
    elif overview.get("no_evidence"):
        notice(
            "No learning evidence has been recorded for you in this course yet. "
            "This means evidence is missing - it does not mean you failed.",
            variant="info",
        )

    concepts = cached.get("concepts") or []
    if concepts:
        evidence_by_id = {
            str(e.get("id")): e for e in (cached.get("evidence") or [])
        }
        instructor = _instructor_decisions(db_path, course_id, student_id)
        caption(
            "AI status is a preliminary, evidence-based reading of your work. "
            "Instructor status is your teacher's own judgement once recorded."
        )
        rows = []
        for row in concepts:
            concept_id = str(row.get("concept_id") or "")
            ai_status = row.get("status", "")
            decision = instructor.get(concept_id) or {}
            teacher_status = decision.get("teacher_status") or ""
            if decision.get("decision") == "accepted" and not teacher_status:
                teacher_cell = "Confirmed by instructor"
            elif teacher_status:
                teacher_cell = _STATUS_DISPLAY.get(teacher_status, teacher_status)
            else:
                teacher_cell = "Not reviewed yet"
            rows.append([
                html.escape(str(row.get("lecture") or "")),
                html.escape(str(row.get("concept") or "")),
                badge_markup(
                    _STATUS_DISPLAY.get(ai_status, ai_status),
                    _STATUS_VARIANT.get(ai_status, "outline"),
                ),
                html.escape(teacher_cell),
                str(len(row.get("evidence_ids") or [])),
                html.escape(_display_evidence_sufficiency(row, evidence_by_id)),
            ])
        table(
            ["Lecture", "Concept", "AI status (preliminary)",
             "Instructor status", "Evidence items", "Evidence sufficiency"],
            rows, key_prefix="sld_concepts",
        )

        # Evidence detail (ids/types only - no teacher commentary).
        with st.expander("Evidence behind these statuses"):
            for row in concepts:
                ids = row.get("evidence_ids") or []
                st.markdown(
                    f"**{html.escape(str(row.get('concept') or ''))}** — "
                    + (
                        ", ".join(html.escape(str(i)) for i in ids)
                        if ids
                        else "no matched evidence yet"
                    )
                )
                for eid in ids:
                    item = evidence_by_id.get(str(eid))
                    if not item:
                        continue
                    st.caption(
                        f"{eid} · {item.get('type')} · "
                        f"{str(item.get('timestamp') or '')[:19]}"
                        + (
                            f" · score {item.get('score')}"
                            if item.get("score") is not None
                            else ""
                        )
                    )

    # ------------------------------------------------------------------
    # Own practice attempts
    # ------------------------------------------------------------------
    subheading("Practice quiz attempts")
    if attempts:
        rows = [
            [
                html.escape(str(a.get("quiz_title") or "")),
                str(a.get("question_count", 0)),
                str(a.get("correct_count", 0)),
                str(a.get("graded_count", 0)),
                html.escape(str(a.get("created_at") or "")[:19]),
            ]
            for a in attempts
        ]
        table(
            ["Quiz", "Questions", "Correct", "Auto-graded", "When"],
            rows, key_prefix="sld_attempts",
        )
        caption(
            "Practice only. These results are self-paced and retriable, so they "
            "can never confirm mastery on their own."
        )
    else:
        caption("No practice quiz attempts yet.")

    # ------------------------------------------------------------------
    # Own audio recordings
    # ------------------------------------------------------------------
    subheading("My audio explanations")
    if recordings:
        for rec in recordings[:8]:
            transcript = (rec.get("transcript") or "").strip()
            feedback = (rec.get("feedback") or "").strip()
            with st.container(border=True):
                st.markdown(f"**{html.escape(str(rec.get('filename') or 'Recording'))}**")
                bits = [str(rec.get("status") or "uploaded")]
                if rec.get("concept_name"):
                    bits.append(f"Concept: {rec['concept_name']}")
                st.caption(" · ".join(bits))
                if transcript:
                    with st.expander("Transcript"):
                        st.write(transcript)
                else:
                    st.caption("No transcript available for this recording.")
                language_options = {
                    "Auto (may misdetect short clips)": "",
                    "English": "en",
                    "Russian": "ru",
                    "Arabic": "ar",
                    "French": "fr",
                    "German": "de",
                }
                selected_language = st.selectbox(
                    "Spoken language",
                    list(language_options),
                    key=f"sld_audio_lang_{rec.get('recording_id')}",
                )
                if st.button(
                    "Retranscribe",
                    key=f"sld_retranscribe_{rec.get('recording_id')}",
                ):
                    with st.spinner("Transcribing..."):
                        result = transcribe_recording(
                            db_path,
                            str(rec.get("recording_id") or ""),
                            language_options[selected_language] or None,
                        )
                    if result.get("status") == "transcribed":
                        toast("Transcript updated.", variant="success")
                        st.rerun()
                    else:
                        caption(result.get("error") or "Transcription failed.")
                if feedback:
                    with st.expander("Preliminary feedback (not a grade)"):
                        st.write(feedback)
    else:
        caption("No audio explanations recorded yet.")

    page_close()
