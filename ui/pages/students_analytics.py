"""Students & Analytics screen.

Displays real data from the active database:
- Enrolled students in teacher's courses
- Student activity
- Assignment completion
- Submission status
- Assessment results

Only teachers and administrators can access this page.
"""

import streamlit as st
from pathlib import Path

from ui.components import (
    badge,
    button,
    caption,
    card,
    heading,
    inject_design_system,
    metric_card,
    notice,
    page_container,
    page_close,
    subheading,
    table,
    divider,
    toast,
)
from ui.navigation import (
    is_demo_mode,
    require_role,
    current_auth_user,
)
from src.analytics.activity_service import get_activity_summary, list_course_activity
from src.analytics.assessment_service import (
    get_learning_gain,
    list_learning_gains,
    record_score,
)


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
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _teacher_courses(db_path: str, teacher_id: str) -> list:
    return _query(
        db_path,
        """SELECT course_id, title FROM courses
           WHERE owner_user_id = ? AND status IN ('active', 'published')
           ORDER BY title""",
        (teacher_id,),
    )


def _course_students(db_path: str, course_id: str) -> list:
    return _query(
        db_path,
        """SELECT u.id, u.username, u.display_name, u.role, u.status, u.created_at,
                  ce.enrolled_at
           FROM users u
           JOIN course_enrollments ce ON ce.user_id = u.id
           WHERE ce.course_id = ? AND u.role = 'student'
           ORDER BY u.display_name""",
        (course_id,),
    )


def _student_submission_summary(db_path: str, student_id: str, course_id: str) -> dict:
    rows = _query(
        db_path,
        """SELECT ss.status, COUNT(*) as cnt,
                  AVG(ifg.final_score) as avg_score
           FROM student_submissions ss
           JOIN assignments a ON ss.assignment_id = a.assignment_id
           LEFT JOIN instructor_final_grades ifg ON ifg.submission_id = ss.submission_id
           WHERE ss.student_id = ? AND a.course_id = ?
           GROUP BY ss.status""",
        (student_id, course_id),
    )
    total = sum(r["cnt"] for r in rows)
    submitted = sum(r["cnt"] for r in rows if r["status"] == "submitted")
    graded = sum(r["cnt"] for r in rows if r["status"] == "graded")
    avg_score = None
    for r in rows:
        if r["avg_score"] is not None:
            avg_score = r["avg_score"]
            break
    return {
        "total": total,
        "submitted": submitted,
        "graded": graded,
        "avg_score": round(avg_score, 1) if avg_score else None,
    }


def render() -> None:
    """Render the students & analytics page with real database data."""
    if not require_role(["teacher", "administrator"]):
        return

    inject_design_system()
    page_container()

    db_path = _get_db_path()
    demo = is_demo_mode()
    auth_user = current_auth_user()
    user_id = auth_user.get("id", "")
    user_role = auth_user.get("role", "")

    # Page header
    st.markdown(
        "<div class='acp-page-header'>"
        "<div>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>STUDENTS & ANALYTICS</div>"
        "<h1 style='font-weight:700;font-size:1.5rem;color:var(--acp-text);margin:0.25rem 0 0.125rem 0;'>Student Directory</h1>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>View enrolled students, activity, and assessment results.</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    if demo:
        notice(
            "Running in DEMO mode. Data shown is from the isolated demo database.",
            variant="info",
        )

    # Load courses for this teacher
    courses = _teacher_courses(db_path, user_id)

    if not courses:
        notice("You have no active courses with enrolled students.", variant="info")
        page_close()
        return

    # Course selector
    course_ids = [c["course_id"] for c in courses]
    course_titles = {c["course_id"]: c["title"] for c in courses}
    selected_course_id = st.selectbox(
        "Select course",
        options=course_ids,
        format_func=lambda cid: course_titles.get(cid, cid),
        key="analytics_course_selector",
    )

    # Load students for selected course
    students = _course_students(db_path, selected_course_id)

    # Summary metrics
    total_students = len(students)
    total_submissions = 0
    total_graded = 0
    for s in students:
        summary = _student_submission_summary(db_path, s["id"], selected_course_id)
        total_submissions += summary["submitted"]
        total_graded += summary["graded"]

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Enrolled Students", str(total_students), "Students in this course", variant="primary")
    with c2:
        metric_card("Submissions", str(total_submissions), "Total submission records", variant="secondary")
    with c3:
        metric_card("Graded", str(total_graded), "Submissions with final grades", variant="success")

    st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)

    # Student directory
    subheading("Enrolled Students")

    if students:
        headers = ["Student Name", "Username", "Role", "Status", "Submissions", "Graded", "Avg Score", "Action"]
        rows = []
        for s in students:
            summary = _student_submission_summary(db_path, s["id"], selected_course_id)
            status_variant = "success" if s["status"] == "active" else "critical"
            avg = f"{summary['avg_score']}" if summary["avg_score"] is not None else "-"
            rows.append([
                s["display_name"] or s["username"],
                s["username"],
                s["role"].title(),
                s["status"].title(),
                str(summary["submitted"]),
                str(summary["graded"]),
                avg,
                s["id"],
            ])
        table(headers, rows)

        st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

        # Student detail
        subheading("Student Detail")
        selected_student_id = st.selectbox(
            "Select student to view details",
            options=[s["id"] for s in students],
            format_func=lambda sid: next(
                (s["display_name"] or s["username"]) for s in students if s["id"] == sid
            ),
            key="analytics_student_selector",
        )

        if selected_student_id:
            student = next(s for s in students if s["id"] == selected_student_id)
            summary = _student_submission_summary(db_path, selected_student_id, selected_course_id)

            detail_cols = st.columns(3)
            with detail_cols[0]:
                metric_card("Total Submissions", str(summary["total"]), "All submission records", variant="secondary")
            with detail_cols[1]:
                metric_card("Graded", str(summary["graded"]), "Submissions with final grades", variant="success")
            with detail_cols[2]:
                metric_card("Average Score", str(summary["avg_score"] or "-"), "Across graded submissions", variant="info")

            # Learning activity (real events recorded by student screens).
            st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)
            subheading("Learning Activity")
            activity = get_activity_summary(db_path, selected_student_id, selected_course_id)
            activity_cols = st.columns(3)
            with activity_cols[0]:
                metric_card("Activity Events", str(activity["total_events"]), "Recorded learning actions", variant="primary")
            with activity_cols[1]:
                metric_card("Sources Used", str(activity["unique_sources"]), "Distinct materials opened or selected", variant="secondary")
            with activity_cols[2]:
                metric_card("Chat Queries", str(activity["by_type"].get("chat_query", 0)), "Questions asked to the AI partner", variant="info")
            if activity["recent_events"]:
                table(
                    ["When", "Event", "Details"],
                    [
                        [
                            str(event.get("recorded_at") or "")[:16],
                            str(event.get("activity_type") or "").replace("_", " ").title(),
                            str(event.get("activity_data") or "")[:80],
                        ]
                        for event in activity["recent_events"][:10]
                    ],
                )
            else:
                caption("No activity events recorded for this student yet.")

            # Pre-test / post-test and learning gain.
            st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)
            subheading("Pre-test / Post-test")
            gain = get_learning_gain(db_path, selected_student_id, selected_course_id)
            score_cols = st.columns(2)
            with score_cols[0]:
                pre_value = st.number_input(
                    "Pre-test score",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(gain["pre_score"] or 0.0),
                    key=f"analytics_pre_{selected_course_id}_{selected_student_id}",
                )
            with score_cols[1]:
                post_value = st.number_input(
                    "Post-test score",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(gain["post_score"] or 0.0),
                    key=f"analytics_post_{selected_course_id}_{selected_student_id}",
                )
            if button(
                "Save assessment scores",
                key=f"analytics_save_scores_{selected_course_id}_{selected_student_id}",
                variant="secondary",
            ):
                try:
                    record_score(db_path, selected_student_id, selected_course_id, "pre", pre_value)
                    record_score(db_path, selected_student_id, selected_course_id, "post", post_value)
                    toast("Assessment scores saved.")
                    st.rerun()
                except Exception as error:
                    notice(f"Could not save scores: {error}", variant="critical")
            if gain["gain"] is not None:
                caption(
                    f"Learning gain: {gain['gain']:+.1f} points "
                    f"({gain['gain_percent']:+.1f}% of pre-test)"
                    if gain["gain_percent"] is not None
                    else f"Learning gain: {gain['gain']:+.1f} points"
                )
            else:
                caption("Enter both pre-test and post-test scores to calculate learning gain.")

            st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)
            subheading("Course Learning Gains")
            course_gains = list_learning_gains(db_path, selected_course_id)
            table(
                ["Student", "Pre", "Post", "Gain", "Gain %"],
                [
                    [
                        item.get("display_name") or item.get("username") or item["student_id"],
                        "-" if item["pre_score"] is None else f"{item['pre_score']:.1f}",
                        "-" if item["post_score"] is None else f"{item['post_score']:.1f}",
                        "-" if item["gain"] is None else f"{item['gain']:+.1f}",
                        "-" if item["gain_percent"] is None else f"{item['gain_percent']:+.1f}%",
                    ]
                    for item in course_gains
                ],
            )

            st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)
            subheading("Recent Course Activity")
            course_events = list_course_activity(db_path, selected_course_id, limit=20)
            if course_events:
                table(
                    ["When", "Student", "Event", "Details"],
                    [
                        [
                            str(event.get("recorded_at") or "")[:16],
                            event.get("student_id", ""),
                            str(event.get("activity_type") or "").replace("_", " ").title(),
                            str(event.get("activity_data") or "")[:60],
                        ]
                        for event in course_events
                    ],
                )
            else:
                caption("No course activity recorded yet.")
    else:
        notice("No students enrolled in this course.", variant="info")

    page_close()