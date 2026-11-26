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
)
from ui.navigation import (
    is_demo_mode,
    require_role,
    current_auth_user,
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
    else:
        notice("No students enrolled in this course.", variant="info")

    page_close()