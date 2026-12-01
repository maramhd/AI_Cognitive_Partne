"""Teacher page: preliminary student learning diagnostic report.

Generates a concept-level, evidence-traced diagnostic report for one student
in one course, in English or Russian, using the hybrid service in
``src/assessment``. The report is advisory: the teacher reviews it and owns
the final judgement.

Only teachers and administrators can access this page.
"""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from ui.components import (
    badge,
    caption,
    empty_state,
    heading,
    inject_design_system,
    metric_card,
    notice,
    page_close,
    page_container,
    subheading,
    table,
    toast,
)
from ui.navigation import (
    current_auth_user,
    is_demo_mode,
    require_role,
)
from ui.concept_map_panel import render_concept_map_panel
from src.assessment.diagnostic_service import (
    DiagnosticService,
    ensure_diagnostic_tables,
    list_reports,
    set_teacher_review,
)

_STATUS_VARIANT = {
    "mastered": "success",
    "developing": "primary",
    "needs_support": "warning",
    "insufficient_evidence": "secondary",
}


def _get_db_path() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DB_PATH
        return str(DEMO_DB_PATH)
    return str(Path(__file__).resolve().parents[2] / "data" / "local_memory.db")


def _query(db_path: str, sql: str, params=()) -> list:
    import sqlite3
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def _courses_for(db_path: str, user_id: str, role: str) -> list:
    if role == "administrator":
        return _query(
            db_path,
            """SELECT course_id, title FROM courses
               WHERE status IN ('active', 'published') ORDER BY title""",
        )
    return _query(
        db_path,
        """SELECT course_id, title FROM courses
           WHERE owner_user_id = ? AND status IN ('active', 'published')
           ORDER BY title""",
        (user_id,),
    )


def _course_students(db_path: str, course_id: str) -> list:
    return _query(
        db_path,
        """SELECT u.id, u.display_name, u.username
           FROM users u
           JOIN course_enrollments ce ON ce.user_id = u.id
           WHERE ce.course_id = ? AND u.role = 'student'
           ORDER BY u.display_name""",
        (course_id,),
    )


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------
def _render_report(report: dict, report_id: str, db_path: str,
                   teacher_id: str) -> None:
    labels = report.get("labels", {})
    status_labels = labels.get("status", {})
    conf_labels = labels.get("confidence", {})
    sections = report.get("sections", {})
    overview = report.get("overview", {})

    notice(report.get("disclaimer", ""), variant="warning")

    cols = st.columns(4)
    counts = overview.get("status_counts", {})
    cols[0].markdown(
        f"<div class='acp-card'><div class='acp-text-xs acp-text-muted'>"
        f"EVIDENCE ITEMS</div><div style='font-size:1.8rem;font-weight:700;'>"
        f"{overview.get('evidence_total', 0)}</div></div>",
        unsafe_allow_html=True,
    )
    cols[1].markdown(
        f"<div class='acp-card'><div class='acp-text-xs acp-text-muted'>"
        f"MAPPED CONCEPTS</div><div style='font-size:1.8rem;font-weight:700;'>"
        f"{overview.get('concept_map_size', 0)}</div></div>",
        unsafe_allow_html=True,
    )
    cols[2].markdown(
        f"<div class='acp-card'><div class='acp-text-xs acp-text-muted'>"
        f"MASTERED</div><div style='font-size:1.8rem;font-weight:700;color:"
        f"var(--acp-success);'>{counts.get('mastered', 0)}</div></div>",
        unsafe_allow_html=True,
    )
    cols[3].markdown(
        f"<div class='acp-card'><div class='acp-text-xs acp-text-muted'>"
        f"NEEDS SUPPORT</div><div style='font-size:1.8rem;font-weight:700;color:"
        f"var(--acp-attention);'>{counts.get('needs_support', 0)}</div></div>",
        unsafe_allow_html=True,
    )

    subheading(sections.get("section_overview", "Student Overview"))
    st.info(overview.get("summary", ""))
    if overview.get("no_concepts"):
        notice("Add a concept map to enable concept-level diagnostics.", variant="warning")
        return
    if overview.get("no_evidence"):
        notice("No recorded evidence found for this student in this course.", variant="info")

    pre = overview.get("pre_score")
    post = overview.get("post_score")
    if pre is not None or post is not None:
        caption(f"Pre-test: {pre if pre is not None else 'n/a'} | Post-test: {post if post is not None else 'n/a'}")

    missing = overview.get("missing_sources") or []
    if missing:
        caption("Evidence not available yet: " + ", ".join(missing))

    # Concept-level profile
    subheading(sections.get("section_concepts", "Concept-Level Profile"))
    rows = []
    for row in report.get("concepts", []):
        status = row.get("status", "")
        rows.append([
            html.escape(str(row.get("lecture") or "")),
            html.escape(str(row.get("concept") or "")),
            badge(status_labels.get(status, status), _STATUS_VARIANT.get(status, "outline")),
            html.escape(str(conf_labels.get(row.get("confidence"), row.get("confidence")))),
            html.escape(", ".join(row.get("evidence_ids") or []) or "-"),
            html.escape(str(row.get("evidence_sufficiency") or "")),
            html.escape(str(row.get("difficulties") or "")),
        ])
    table(
        ["Lecture", "Concept", "Status", "Confidence", "Evidence", "Sufficiency", "Difficulties"],
        rows, key_prefix="diag_concepts",
    )

    # Strengths / gaps
    c1, c2 = st.columns(2)
    with c1:
        subheading(sections.get("section_strengths", "Strengths"))
        strengths = report.get("strengths") or []
        if strengths:
            for row in strengths:
                st.markdown(
                    f"- **{html.escape(row.get('concept', ''))}** "
                    f"({html.escape(row.get('lecture', ''))}) - "
                    f"{', '.join(row.get('evidence_ids') or [])}"
                )
        else:
            caption("No concept reaches the mastery band with the current evidence.")
    with c2:
        subheading(sections.get("section_gaps", "Knowledge Gaps"))
        gaps = report.get("gaps") or []
        if gaps:
            for row in gaps:
                label = status_labels.get(row.get("status"), row.get("status"))
                st.markdown(
                    f"- **{html.escape(row.get('concept', ''))}** "
                    f"({html.escape(row.get('lecture', ''))}) - {label}: "
                    f"{', '.join(row.get('evidence_ids') or [])}"
                )
        else:
            caption("No gaps identified from the available evidence.")
    insufficient = report.get("insufficient") or []
    if insufficient:
        caption(
            "Insufficient evidence for: "
            + ", ".join(html.escape(r.get("concept", "")) for r in insufficient)
        )

    # Learning behavior
    subheading(sections.get("section_behavior", "Learning Behavior"))
    behavior = report.get("behavior", {})
    brows = [
        ["Chat questions", str(behavior.get("chat_questions", 0))],
        ["Submissions (graded)", f"{behavior.get('graded_submissions', 0)} / {behavior.get('submissions', 0)}"],
        ["Average graded score", str(behavior.get("average_score", "-"))],
        ["Activity events", str(behavior.get("activity_events", 0))],
        ["Hint requests", "not recorded"],
        ["Independent performance", "cannot be judged"],
    ]
    table(["Indicator", "Value"], brows, key_prefix="diag_behavior")
    if report.get("behavior_note"):
        st.caption(report["behavior_note"])
    caption(behavior.get("independence_text", ""))

    # Recommendations
    subheading(sections.get("section_recommendations", "Recommendations"))
    recommendations = report.get("recommendations") or []
    if recommendations:
        for item in recommendations:
            st.markdown(f"- {html.escape(item)}")
    else:
        caption("Define a concept map to receive recommendations.")

    # Evidence ledger
    subheading(sections.get("section_evidence", "Evidence and Explainability"))
    evidence = report.get("evidence") or []
    if evidence:
        erows = [
            [
                html.escape(str(e.get("id"))),
                html.escape(str(e.get("type"))),
                html.escape(str(e.get("timestamp") or "")[:19]),
                html.escape(str(e.get("score") if e.get("score") is not None else "-")),
                html.escape(str(e.get("text") or ""))[:180],
            ]
            for e in evidence
        ]
        table(["ID", "Type", "When", "Score", "Excerpt"], erows, key_prefix="diag_evidence")
    else:
        caption("No evidence rows for this student in this course.")

    # Method + teacher review
    caption(
        f"Method: {report.get('method')} | Language: {report.get('language_name')} | "
        f"Teacher guidance applied: {'yes' if report.get('teacher_guidance_used') else 'no'} | "
        f"Report id: {report_id}"
    )
    subheading(sections.get("section_review", "Teacher Review"))
    review_labels = labels.get("review", {})
    choice = st.radio(
        "Your review of this preliminary assessment",
        options=["pending", "accepted", "needs_revision"],
        format_func=lambda v: review_labels.get(v, v),
        horizontal=True,
        key=f"diag_review_{report_id}",
    )
    notes = st.text_area(
        "Notes for the record",
        key=f"diag_notes_{report_id}",
        placeholder="Optional: corrections, context, or follow-up decisions",
    )
    if st.button("Save review", key=f"diag_save_review_{report_id}"):
        set_teacher_review(
            db_path, report_id, status=choice, notes=notes, reviewed_by=teacher_id,
        )
        toast("Review saved")
        st.rerun()


# ---------------------------------------------------------------------------
# Page entry point
# ---------------------------------------------------------------------------
def render() -> None:
    if not require_role(["teacher", "administrator"]):
        return

    inject_design_system()
    page_container()

    db_path = _get_db_path()
    ensure_diagnostic_tables(db_path)

    auth_user = current_auth_user()
    user_id = auth_user.get("id", "")
    user_role = auth_user.get("role", "")

    st.markdown(
        "<div class='acp-page-header'>"
        "<div><h1 class='acp-page-title'>Student Diagnostic Report</h1>"
        "<p class='acp-page-subtitle'>Preliminary, evidence-traced learning "
        "diagnostics for teacher review</p></div></div>",
        unsafe_allow_html=True,
    )
    notice(
        "Advisory only: every conclusion cites recorded evidence. The AI does "
        "not grade students and was not trained or fine-tuned for this task.",
        variant="info",
    )

    courses = _courses_for(db_path, user_id, user_role)
    if not courses:
        empty_state("No courses", "Create or publish a course first.")
        page_close()
        return

    col_a, col_b, col_c = st.columns([3, 3, 2])
    course_id = col_a.selectbox(
        "Course",
        options=[c["course_id"] for c in courses],
        format_func=lambda cid: next(c["title"] for c in courses if c["course_id"] == cid),
        key="diag_course",
    )
    students = _course_students(db_path, course_id)
    if not students:
        empty_state("No students", "Enroll students in this course first.")
        page_close()
        return

    student_id = col_b.selectbox(
        "Student",
        options=[s["id"] for s in students],
        format_func=lambda sid: next(
            f"{s['display_name']} ({s['username']})" for s in students if s["id"] == sid
        ),
        key="diag_student",
    )
    language_label = col_c.radio(
        "Report language", options=["English", "Russian"], horizontal=True,
        key="diag_lang",
    )
    language = "ru" if language_label == "Russian" else "en"

    with st.expander("Concept map for this course", expanded=False):
        render_concept_map_panel(course_id, db_path)

    use_llm = st.checkbox(
        "Include a local AI narrative summary (qwen3:1.7b). The deterministic "
        "concept analysis is always produced, even if the model is offline.",
        value=True,
        key="diag_use_llm",
    )

    if st.button("Generate diagnostic report", type="primary", key="diag_generate"):
        llm = None
        if use_llm:
            try:
                from src.llm.local_llm import LocalLLM
                llm = LocalLLM()
            except Exception:
                llm = None
        service = DiagnosticService(db_path, llm=llm)
        with st.spinner("Collecting evidence and building the report..."):
            report = service.generate_and_save(
                course_id, student_id, language=language, use_llm=use_llm,
            )
        st.session_state["diag_report_id"] = report["report_id"]
        st.session_state["diag_report"] = report
        toast("Report generated")

    report_id = st.session_state.get("diag_report_id")
    report = st.session_state.get("diag_report")
    if report and report.get("student_id") == student_id and report.get("course_id") == course_id:
        _render_report(report, report_id, db_path, user_id)
    elif not report:
        caption("Select a student and generate a report.")

    # History
    history = list_reports(db_path, course_id, student_id, limit=10)
    if history:
        subheading("Previously generated reports")
        rows = [
            [
                html.escape(str(h.get("generated_at", "")[:19])),
                html.escape(str(h.get("report_language", ""))),
                html.escape(str(h.get("method", ""))),
                html.escape(str(h.get("teacher_review_status") or "pending")),
            ]
            for h in history
        ]
        table(["Generated", "Language", "Method", "Review"], rows, key_prefix="diag_hist")

    page_close()
