"""Student Dashboard (My Courses) screen.

Displays real data from the active database:
- Enrolled courses
- Recent learning activity
- Pending assignments
- Upcoming deadlines
- Recently accessed materials
- Learning progress

Students only see their own data and authorized courses.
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
    toast,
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
    from src.core.config import production_db_path
    return production_db_path()


def _query(db_path: str, sql: str, params=()) -> list:
    import sqlite3
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _student_courses(db_path: str, student_id: str) -> list:
    return _query(
        db_path,
        """SELECT c.course_id, c.title, c.description, c.created_at
           FROM courses c
           JOIN course_enrollments ce ON ce.course_id = c.course_id
           WHERE ce.user_id = ? AND c.status IN ('active', 'published')
           ORDER BY c.created_at DESC""",
        (student_id,),
    )


def _course_material_count(db_path: str, course_id: str) -> int:
    rows = _query(
        db_path,
        """SELECT COUNT(*) as c FROM course_materials
           WHERE course_id = ? AND governance_status = 'approved'
           AND publication_status = 'published'""",
        (course_id,),
    )
    return rows[0]["c"] if rows else 0


def _course_assignment_count(db_path: str, course_id: str) -> int:
    rows = _query(
        db_path,
        "SELECT COUNT(*) as c FROM assignments WHERE course_id = ? AND status = 'published'",
        (course_id,),
    )
    return rows[0]["c"] if rows else 0


def _student_submissions(db_path: str, student_id: str) -> list:
    return _query(
        db_path,
        """SELECT ss.submission_id, ss.filename, ss.submitted_at, ss.status,
                  a.title as assignment_title, c.title as course_title,
                  ifg.final_score, ifg.final_letter_grade
           FROM student_submissions ss
           JOIN assignments a ON ss.assignment_id = a.assignment_id
           JOIN courses c ON a.course_id = c.course_id
           LEFT JOIN instructor_final_grades ifg ON ifg.submission_id = ss.submission_id
           WHERE ss.student_id = ?
           ORDER BY ss.submitted_at DESC
           LIMIT 10""",
        (student_id,),
    )


def _upcoming_deadlines(db_path: str, student_id: str) -> list:
    return _query(
        db_path,
        """SELECT a.title as assignment_title, a.deadline, c.title as course_title,
                  ss.status as submission_status
           FROM assignments a
           JOIN courses c ON a.course_id = c.course_id
           JOIN course_enrollments ce ON ce.course_id = c.course_id
           LEFT JOIN student_submissions ss ON ss.assignment_id = a.assignment_id
              AND ss.student_id = ?
           WHERE ce.user_id = ? AND a.status = 'published'
             AND a.deadline IS NOT NULL
           ORDER BY a.deadline ASC
           LIMIT 5""",
        (student_id, student_id),
    )


def render() -> None:
    """Render the student dashboard with real database data."""
    if not require_role(["student"]):
        return

    inject_design_system()
    page_container()

    db_path = _get_db_path()
    demo = is_demo_mode()
    auth_user = current_auth_user()
    student_id = auth_user.get("id", "")
    student_name = auth_user.get("display_name") or auth_user.get("username", "Student")

    # Page header
    st.markdown(
        f"""
        <div class="acp-page-header">
            <div>
                <div style="font-size:0.875rem;color:var(--acp-text-secondary);">STUDENT DASHBOARD</div>
                <h1 style="font-weight:700;font-size:1.5rem;color:var(--acp-text);margin:0.25rem 0 0.125rem 0;">Welcome back, {student_name}</h1>
                <div style="font-size:0.875rem;color:var(--acp-text-secondary);">View your enrolled courses, assignments, and learning progress.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if demo:
        notice(
            "Running in DEMO mode. Data shown is from the isolated demo database.",
            variant="info",
        )

    # Load data
    courses = _student_courses(db_path, student_id)
    submissions = _student_submissions(db_path, student_id)
    upcoming = _upcoming_deadlines(db_path, student_id)

    # Quick action button
    col_btn = st.columns([4, 1])
    with col_btn[1]:
        if button("Open AI Cognitive Partner", key="open_ai_partner", variant="primary", full_width=False) and courses:
            st.session_state["selected_course"] = courses[0]["course_id"]
            from ui.navigation import navigate
            navigate("ai_workspace")
            st.rerun()

    st.markdown('<div style="height:1.5rem;"></div>', unsafe_allow_html=True)

    # My Courses
    subheading("My Courses")
    if courses:
        for course in courses:
            material_count = _course_material_count(db_path, course["course_id"])
            assignment_count = _course_assignment_count(db_path, course["course_id"])
            with card():
                top = st.columns([4, 1])
                with top[0]:
                    badge(course["course_id"][:12], variant="secondary")
                    st.markdown(
                        f"<div style='font-weight:600;font-size:1rem;color:var(--acp-text);'>{course['title']}</div>",
                        unsafe_allow_html=True,
                    )
                    caption(f"{material_count} materials &bull; {assignment_count} assignments")
                    if course["description"]:
                        caption(course["description"][:120] + ("..." if len(course["description"]) > 120 else ""))
                with top[1]:
                    if button("Open Course", key=f"open_student_course_{course['course_id']}", variant="primary", full_width=False):
                        st.session_state["selected_course"] = course["course_id"]
                        from ui.navigation import navigate
                        navigate("my_learning")
                        st.rerun()
                st.markdown('<hr style="border:none;border-top:1px solid var(--acp-border-light);margin:0.5rem 0;">', unsafe_allow_html=True)
    else:
        notice("You are not enrolled in any courses yet.", variant="info")

    st.markdown('<div style="height:1.5rem;"></div>', unsafe_allow_html=True)

    # Upcoming deadlines
    subheading("Upcoming Deadlines")
    if upcoming:
        headers = ["Assignment", "Course", "Deadline", "Submission Status"]
        rows = []
        for u in upcoming:
            status = u["submission_status"] or "Not Submitted"
            rows.append([
                u["assignment_title"],
                u["course_title"],
                u["deadline"][:10] if u["deadline"] else "",
                status.replace("_", " ").title(),
            ])
        table(headers, rows)
    else:
        notice("No upcoming deadlines found.", variant="info")

    st.markdown('<div style="height:1.5rem;"></div>', unsafe_allow_html=True)

    # Recent submissions
    subheading("Recent Submissions")
    if submissions:
        headers = ["Assignment", "Course", "Submitted", "Status", "Grade"]
        rows = []
        for s in submissions:
            grade = f"{s['final_score']} ({s['final_letter_grade']})" if s["final_score"] is not None else "Pending"
            rows.append([
                s["assignment_title"],
                s["course_title"],
                s["submitted_at"][:16] if s["submitted_at"] else "",
                s["status"].replace("_", " ").title(),
                grade,
            ])
        table(headers, rows)
    else:
        notice("No submissions found.", variant="info")

    page_close()