"""Teacher page: preliminary student learning diagnostic report.

Generates a concept-level, evidence-traced diagnostic report for one student
in one course, in English or Russian, using the hybrid service in
``src/assessment``. The report is advisory: the teacher reviews it and owns
the final judgement.

Only teachers and administrators can access this page.
"""

from __future__ import annotations

import html
from datetime import datetime

import streamlit as st

from ui.components import (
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
    evidence_sufficiency,
    ensure_diagnostic_tables,
    list_concept_reviews,
    list_concept_review_history,
    list_reports,
    list_teacher_review_history,
    set_concept_review,
    set_teacher_review,
)
from src.core.config import production_db_path
from src.core.database import demo_db_path
from src.assessment.concept_map_service import list_concepts
from src.assessment.test_evidence_service import (
    add_activity_evidence,
    add_chat_evidence,
    add_submission_grade,
    add_test_score,
    create_demo_student,
)

_STATUS_VARIANT = {
    "mastered": "success",
    "developing": "primary",
    "needs_support": "warning",
    "insufficient_evidence": "secondary",
}

# Statuses a teacher may assign as their own judgement.
_TEACHER_STATUSES = ["mastered", "developing", "needs_support", "insufficient_evidence"]

_STATUS_DISPLAY = {
    "mastered": "Mastered",
    "developing": "Developing",
    "needs_support": "Needs Support",
    "insufficient_evidence": "Insufficient Evidence",
}


def _status_badge_markup(status: str, labels: dict) -> str:
    """Return table-safe badge markup (``badge`` itself renders and returns None)."""
    variant = _STATUS_VARIANT.get(status, "outline")
    label = html.escape(str(labels.get(status, status or "Unknown")))
    return f"<span class='acp-badge acp-badge--{variant}'>{label}</span>"


def _get_db_path() -> str:
    if is_demo_mode():
        return demo_db_path()
    return production_db_path()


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
               ORDER BY title""",
        )
    return _query(
        db_path,
        """SELECT course_id, title FROM courses
           WHERE owner_user_id = ?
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


def _saved_report_label(item: dict) -> str:
    """Readable label for selecting a persisted report in the teacher UI."""
    generated = str(item.get("generated_at") or "")[:19]
    method = str(item.get("method") or "unknown")
    review = str(item.get("teacher_review_status") or "pending")
    return f"{generated} · {method} · {review}"


def _is_current_diagnostic_report(report: dict) -> bool:
    """Historical snapshots stay readable but cannot be reviewed as current."""
    return report.get("diagnostic_rules_version") == 2


def _display_evidence_sufficiency(concept_row: dict, evidence_by_id: dict,
                                  language: str = "en") -> str:
    """Recompute the evidence count when opening old as well as new reports."""
    matched = [
        evidence_by_id[str(evidence_id)]
        for evidence_id in concept_row.get("evidence_ids", [])
        if str(evidence_id) in evidence_by_id
    ]
    return evidence_sufficiency(language, matched)


def _restore_teacher_review_form_state(report_id: str, saved_report: dict) -> None:
    """Initialize review widgets from persisted data when opening a report."""
    if not report_id:
        return
    loaded_key = "_diag_review_form_loaded_report"
    if st.session_state.get(loaded_key) == report_id:
        return
    st.session_state[f"diag_review_{report_id}"] = (
        saved_report.get("teacher_review_status") or "pending"
    )
    st.session_state[f"diag_notes_{report_id}"] = (
        saved_report.get("teacher_notes") or ""
    )
    st.session_state[loaded_key] = report_id


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------
def _render_report(report: dict, report_id: str, db_path: str,
                   teacher_id: str) -> None:
    current_rules = _is_current_diagnostic_report(report)
    if not current_rules:
        notice(
            "This saved report predates the current evidence-sufficiency rules. "
            "Its statuses are historical only; generate a new report before "
            "making or saving a current instructional decision. Existing review "
            "history is retained and shown read-only.",
            variant="warning",
        )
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
    if overview.get("no_evidence"):
        notice("No recorded evidence found for this student in this course.", variant="info")

    methodology = report.get("methodology") or {}
    with st.expander("How this diagnostic is calculated", expanded=False):
        st.markdown(f"- **Concept matching:** {methodology.get('concept_matching', '')}")
        st.markdown(f"- **Status rule:** {methodology.get('status_rule', '')}")
        st.markdown(f"- **Confidence:** {methodology.get('confidence_rule', '')}")

    pre = overview.get("pre_score")
    post = overview.get("post_score")
    if pre is not None or post is not None:
        caption(f"Pre-test: {pre if pre is not None else 'n/a'} | Post-test: {post if post is not None else 'n/a'}")

    missing = overview.get("missing_sources") or []
    if missing:
        caption("Evidence not available yet: " + ", ".join(missing))

    # Concept-level profile
    subheading(sections.get("section_concepts", "Concept-Level Profile"))
    evidence_by_id = {str(e.get("id")): e for e in (report.get("evidence") or [])}
    concept_reviews = list_concept_reviews(db_path, report_id) if report_id else {}
    rows = []
    for row in report.get("concepts", []):
        status = row.get("status", "")
        concept_id = str(row.get("concept_id") or "")
        review = concept_reviews.get(concept_id, {})
        teacher_status = review.get("teacher_status") or ""
        if review.get("decision") == "accepted" and not teacher_status:
            instructor_cell = "Accepted AI status"
        elif teacher_status:
            instructor_cell = _STATUS_DISPLAY.get(teacher_status, teacher_status)
        else:
            instructor_cell = "Not reviewed"
        rows.append([
            html.escape(str(row.get("lecture") or "")),
            html.escape(str(row.get("concept") or "")),
            html.escape(str(row.get("learning_criterion") or "-")),
            _status_badge_markup(status, status_labels),
            html.escape(instructor_cell),
            html.escape(str(conf_labels.get(row.get("confidence"), row.get("confidence")))),
            html.escape(", ".join(row.get("evidence_ids") or []) or "-"),
            html.escape(_display_evidence_sufficiency(
                row, evidence_by_id, report.get("language", "en")
            )),
            "Yes" if row.get("conflicting_evidence") else "No",
        ])
    table(
        ["Lecture", "Concept", "Learning criterion",
         "Rule status" if current_rules else "Historical rule status (read-only)", "Instructor",
         "Confidence", "Evidence IDs", "Sufficiency", "Conflicting results"],
        rows, key_prefix="diag_concepts",
    )

    # Evidence detail per concept + teacher decision (AI vs instructor).
    subheading("Evidence detail and teacher decision")
    caption(
        "The AI status is preliminary. Record your own judgement per concept; "
        "both statuses stay visible side by side."
        if current_rules else
        "This is a historical report. Its status and evidence are read-only; "
        "generate a new report to review under current rules."
    )
    for row in report.get("concepts", []):
        concept_id = str(row.get("concept_id") or "")
        concept_name = str(row.get("concept") or "")
        status = row.get("status", "")
        review = concept_reviews.get(concept_id, {})
        decision = review.get("decision") or ""

        with st.expander(
            f"{concept_name or 'Unnamed concept'} — AI: "
            f"{_STATUS_DISPLAY.get(status, status)}"
            + (
                f" | Instructor: {_STATUS_DISPLAY.get(review.get('teacher_status'), review.get('teacher_status'))}"
                if review.get("teacher_status")
                else ""
            ),
            expanded=False,
        ):
            if row.get("learning_criterion"):
                st.markdown(f"**Learning criterion:** {html.escape(row['learning_criterion'])}")
            st.markdown(f"**Why this status:** {html.escape(str(row.get('evidence_explanation') or ''))}")
            st.markdown(
                f"**Confidence rationale:** "
                f"{html.escape(str(row.get('confidence_explanation') or ''))}"
            )
            if row.get("conflicting_evidence"):
                st.warning(
                    "Mapped scored evidence falls into different result bands. "
                    "Review each dated item before adopting this status."
                )
            if row.get("model_suggested_status"):
                st.caption(
                    "Non-authoritative model suggestion: "
                    f"{_STATUS_DISPLAY.get(row['model_suggested_status'], row['model_suggested_status'])}. "
                    "The rule-based status above remains the diagnostic result."
                )
                if row.get("model_interpretation"):
                    st.caption(f"Model interpretation: {html.escape(row['model_interpretation'])}")
            if row.get("next_step"):
                st.markdown(f"**Suggested next step:** {html.escape(row['next_step'])}")
            ids = row.get("evidence_ids") or []
            if ids:
                for eid in ids:
                    item = evidence_by_id.get(str(eid))
                    if not item:
                        st.markdown(f"- **{eid}** — evidence row unavailable")
                        continue
                    meta = item.get("meta") or {}
                    sources = meta.get("sources") or []
                    score = item.get("score")
                    score_text = f"score {score}" if score is not None else "no score"
                    source_text = (
                        ", ".join(str(s) for s in sources) if sources else "no source file"
                    )
                    st.markdown(
                        f"- **{eid}** · {item.get('type')} · {score_text} · "
                        f"{html.escape(str(item.get('timestamp') or '')[:19])} · "
                        f"sources: {html.escape(source_text)}"
                    )
                    if item.get("text"):
                        st.caption(str(item["text"])[:300])
            else:
                caption("No evidence rows are matched to this concept.")

            st.caption(
                "AI difficulties: "
                + str(row.get("difficulties") or "-")
                + " | AI sufficiency: "
                + str(row.get("evidence_sufficiency") or "-")
            )

            # Per-concept recommendations from the report (if any).
            concept_recs = [
                rec for rec in (report.get("recommendations") or [])
                if concept_name and concept_name.lower() in str(rec).lower()
            ]
            if concept_recs:
                st.caption("Recommendation: " + " ".join(concept_recs))

            existing_decision = decision or "accepted"
            col_a, col_b = st.columns([2, 3])
            with col_a:
                new_decision = st.radio(
                    "Your decision",
                    options=["accepted", "modified", "rejected"],
                    index=["accepted", "modified", "rejected"].index(existing_decision),
                    format_func=lambda d: {
                        "accepted": "Accept AI status",
                        "modified": "Modify status",
                        "rejected": "Reject AI status",
                    }[d],
                    key=f"cr_decision_{report_id}_{concept_id}",
                    disabled=not current_rules,
                )
            with col_b:
                current_teacher_status = review.get("teacher_status") or status
                new_teacher_status = st.selectbox(
                    "Instructor status",
                    options=_TEACHER_STATUSES,
                    index=_TEACHER_STATUSES.index(
                        current_teacher_status
                        if current_teacher_status in _TEACHER_STATUSES
                        else "insufficient_evidence"
                    ),
                    format_func=lambda s: _STATUS_DISPLAY[s],
                    key=f"cr_status_{report_id}_{concept_id}",
                    disabled=(new_decision == "accepted" or not current_rules),
                    help="Your own judgement; used when you modify or reject the AI status.",
                )
            note = st.text_area(
                "Note",
                value=review.get("teacher_note") or "",
                key=f"cr_note_{report_id}_{concept_id}",
                placeholder="Optional justification or follow-up",
                label_visibility="collapsed",
                disabled=not current_rules,
            )
            if st.button(
                "Save concept decision",
                key=f"cr_save_{report_id}_{concept_id}",
                type="primary",
                disabled=not current_rules,
            ):
                try:
                    set_concept_review(
                        db_path,
                        report_id,
                        report.get("course_id", ""),
                        report.get("student_id", ""),
                        concept_id,
                        concept_name,
                        decision=new_decision,
                        teacher_status=(
                            "" if new_decision == "accepted" else new_teacher_status
                        ),
                        teacher_note=note,
                        reviewed_by=teacher_id,
                    )
                    toast("Concept decision saved")
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not save the decision: {error}")

            if decision:
                st.caption(
                    f"Saved decision: {decision}"
                    + (
                        f" · instructor status: "
                        f"{_STATUS_DISPLAY.get(review.get('teacher_status'), review.get('teacher_status'))}"
                        if review.get("teacher_status")
                        else ""
                    )
                    + f" · recorded {str(review.get('reviewed_at') or '')[:19]}"
                )
            history = list_concept_review_history(db_path, report_id, concept_id)
            if history:
                with st.expander("Decision history"):
                    for entry in history:
                        teacher_result = (
                            _STATUS_DISPLAY.get(
                                entry.get("teacher_status"),
                                entry.get("teacher_status"),
                            )
                            if entry.get("teacher_status")
                            else "AI status accepted"
                        )
                        st.markdown(
                            f"- {entry.get('reviewed_at', '')[:19]} — "
                            f"{entry.get('decision')} — {teacher_result}"
                        )
                        if entry.get("teacher_note"):
                            st.caption(entry["teacher_note"])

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
        f"Prompt version: {report.get('teacher_guidance_prompt_id') or 'none'} | "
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
        disabled=not current_rules,
    )
    notes = st.text_area(
        "Notes for the record",
        key=f"diag_notes_{report_id}",
        placeholder="Optional: corrections, context, or follow-up decisions",
        disabled=not current_rules,
    )
    if st.button("Save review", key=f"diag_save_review_{report_id}", disabled=not current_rules):
        try:
            set_teacher_review(
                db_path, report_id, status=choice, notes=notes, reviewed_by=teacher_id,
            )
            toast("Review saved")
            st.rerun()
        except Exception as error:
            st.error(f"Could not save teacher review: {error}")
    review_history = list_teacher_review_history(db_path, report_id)
    if review_history:
        with st.expander("Overall review history"):
            for entry in review_history:
                st.markdown(
                    f"- {entry.get('reviewed_at', '')[:19]} — "
                    f"{entry.get('status')} — {entry.get('reviewed_by') or 'teacher'}"
                )
                if entry.get("notes"):
                    st.caption(entry["notes"])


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

    if is_demo_mode():
        with st.expander("TEST ONLY — Add isolated student evidence", expanded=False):
            notice(
                "This panel writes demonstration evidence only to the active Demo "
                "database. It is not available as a production student-evidence "
                "entry tool.",
                variant="warning",
            )
            with st.form("diag_create_test_student", clear_on_submit=True):
                test_student_name = st.text_input(
                    "Test student display name",
                    placeholder="Strong Evidence Student",
                )
                create_student = st.form_submit_button("Create and enroll test student")
            if create_student:
                try:
                    created = create_demo_student(
                        db_path,
                        course_id,
                        test_student_name,
                    )
                    toast(
                        f"Created [TEST] student: {created['display_name']}",
                        variant="success",
                    )
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not create test student: {error}")

            concepts = list_concepts(db_path, course_id)
            if not concepts:
                notice(
                    "Add at least one concept below before entering concept-linked "
                    "test evidence.",
                    variant="info",
                )
            else:
                with st.form("diag_add_test_evidence", clear_on_submit=True):
                    evidence_type = st.selectbox(
                        "Evidence type",
                        options=[
                            "submission_grade",
                            "test_score",
                            "chat_explanation",
                            "material_open",
                            "video_watch",
                        ],
                        format_func=lambda value: {
                            "submission_grade": "Official submission grade",
                            "test_score": "Pre/post test score",
                            "chat_explanation": "Student explanation in chat",
                            "material_open": "Material open (no mastery)",
                            "video_watch": "Video watch (no mastery)",
                        }[value],
                    )
                    concept_id = st.selectbox(
                        "Concept",
                        options=[c["concept_id"] for c in concepts],
                        format_func=lambda cid: next(
                            c["concept_name"] for c in concepts
                            if c["concept_id"] == cid
                        ),
                    )
                    concept = next(
                        c for c in concepts if c["concept_id"] == concept_id
                    )
                    score = st.number_input(
                        "Score (0-100)",
                        min_value=0.0,
                        max_value=100.0,
                        value=80.0,
                        disabled=evidence_type not in {
                            "submission_grade",
                            "test_score",
                        },
                    )
                    assessment_type = st.selectbox(
                        "Test type",
                        options=["pre", "post"],
                        disabled=evidence_type != "test_score",
                    )
                    evidence_text = st.text_area(
                        "Evidence text / feedback",
                        placeholder="The student explains and cites the concept.",
                    )
                    source = st.text_input(
                        "Source",
                        placeholder="assignment title, chat, or material filename",
                    )
                    date_value = st.date_input("Evidence date")
                    time_value = st.time_input("Evidence time")
                    submitted = st.form_submit_button("Save TEST evidence")

                if submitted:
                    try:
                        recorded_at = datetime.combine(
                            date_value,
                            time_value,
                        ).isoformat(timespec="seconds")
                        if evidence_type == "submission_grade":
                            add_submission_grade(
                                db_path,
                                course_id,
                                student_id,
                                user_id,
                                concept["concept_name"],
                                float(score),
                                evidence_text,
                                source,
                                recorded_at,
                                concept_id=concept["concept_id"],
                                learning_criterion=concept.get("learning_criterion"),
                            )
                        elif evidence_type == "test_score":
                            add_test_score(
                                db_path,
                                student_id,
                                course_id,
                                assessment_type,
                                float(score),
                                concept["concept_name"],
                                source,
                                recorded_at,
                            )
                        elif evidence_type == "chat_explanation":
                            add_chat_evidence(
                                db_path,
                                course_id,
                                student_id,
                                concept["concept_name"],
                                evidence_text,
                                source,
                                recorded_at,
                            )
                        elif evidence_type == "material_open":
                            add_activity_evidence(
                                db_path,
                                course_id,
                                student_id,
                                concept["concept_name"],
                                "material_open",
                                source,
                                recorded_at,
                            )
                        else:
                            add_activity_evidence(
                                db_path,
                                course_id,
                                student_id,
                                concept["concept_name"],
                                "video_watch_seconds",
                                source,
                                recorded_at,
                            )
                        toast("Test evidence saved to the Demo database")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Could not save test evidence: {error}")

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
        st.session_state[f"diag_saved_report_{course_id}_{student_id}"] = report["report_id"]
        toast("Report generated")

    history = list_reports(db_path, course_id, student_id, limit=10)
    if history:
        history_ids = [str(item["report_id"]) for item in history]
        selection_key = f"diag_saved_report_{course_id}_{student_id}"
        if st.session_state.get(selection_key) not in history_ids:
            st.session_state[selection_key] = history_ids[0]
        selected_report_id = st.selectbox(
            "Open a saved report",
            options=history_ids,
            format_func=lambda report_id: _saved_report_label(
                next(item for item in history if str(item["report_id"]) == report_id)
            ),
            key=selection_key,
            help="Reports are scoped to the selected course and student.",
        )
        selected_report = next(
            item for item in history
            if str(item["report_id"]) == selected_report_id
        )
        st.session_state["diag_report_id"] = selected_report_id
        st.session_state["diag_report"] = selected_report.get("report") or {}
        _restore_teacher_review_form_state(selected_report_id, selected_report)

    report_id = st.session_state.get("diag_report_id")
    report = st.session_state.get("diag_report")
    if report and report.get("student_id") == student_id and report.get("course_id") == course_id:
        _render_report(report, report_id, db_path, user_id)
    elif not report:
        caption("Select a student and generate a report.")

    # History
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
