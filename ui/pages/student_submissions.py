"""Student assignment submission screen.

Provides a complete assignment submission experience for enrolled students:

* Browse published assignments for enrolled courses.
* View assignment details (title, description, instructions, course,
  publication status, deadline, submission status, previous submission date,
  teacher feedback, final grade).
* Submit a file for an assignment with validation (extension, size, safe
  filename, path traversal protection).
* View/download the student's own submitted file and any teacher feedback.

Students only ever see their own submissions. Production data and FAISS are
never touched - submissions are stored in a dedicated, isolated directory.
"""

import html

import streamlit as st
from pathlib import Path
from typing import Optional

from ui.components import (
    badge,
    button,
    caption,
    card,
    divider,
    heading,
    inject_design_system,
    notice,
    page_container,
    page_close,
    section,
    subheading,
    table,
    text_input,
)
from ui.navigation import (
    current_auth_user,
    is_demo_mode,
    require_role,
)
from src.assignments.assignment_service import AssignmentService
from src.security.security import validate_upload
from src.analytics.activity_service import record_activity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_db_path() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DB_PATH
        return str(DEMO_DB_PATH)
    from src.core.config import production_db_path
    return production_db_path()


def _get_data_dir() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DATA_DIR
        return str(DEMO_DATA_DIR)
    from src.core.config import data_dir
    return str(data_dir())


def _get_service() -> AssignmentService:
    if "student_submission_service" not in st.session_state:
        st.session_state["student_submission_service"] = AssignmentService(
            _get_db_path(), _get_data_dir()
        )
    return st.session_state["student_submission_service"]


def _record_activity(student_id: str, course_id: str, activity_type: str,
                     activity_data: Optional[dict] = None) -> None:
    """Record assignment activity best-effort; never block submission."""
    if not student_id or not course_id:
        return
    try:
        record_activity(_get_db_path(), student_id, course_id, activity_type, activity_data)
    except Exception:
        pass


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
           ORDER BY c.title""",
        (student_id,),
    )


def _status_label(status: str) -> str:
    return (status or "not_submitted").replace("_", " ").title()
# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def render() -> None:
    """Render the student assignment submission page."""
    if not require_role(["student"]):
        return

    inject_design_system()
    page_container()

    service = _get_service()
    auth_user = current_auth_user()
    student_id = auth_user.get("id", "")
    student_name = auth_user.get("display_name", "Student")
    db_path = _get_db_path()

    # Page header
    st.markdown(
        "<div style='margin-bottom:1.5rem;'>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>ASSIGNMENTS</div>"
        f"<h1 style='font-weight:700;font-size:1.75rem;color:var(--acp-text);margin:0.25rem 0 0.125rem 0;'>My Assignments</h1>"
        f"<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>Submissions for {student_name}</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    if is_demo_mode():
        notice(
            "Running in DEMO mode. Data is isolated in the demo database.",
            variant="info",
        )

    # Navigation state: which assignment to view (details / submit)
    if "ss_view_assignment" not in st.session_state:
        st.session_state["ss_view_assignment"] = None

    view_id = st.session_state["ss_view_assignment"]

    # ------------------------------------------------------------------
    # Assignment details view
    # ------------------------------------------------------------------
    if view_id:
        _render_assignment_details(service, student_id, db_path, view_id)
        page_close()
        return

    # ------------------------------------------------------------------
    # Assignment list
    # ------------------------------------------------------------------
    courses = _student_courses(db_path, student_id)

    if not courses:
        st.info("You are not enrolled in any courses yet.")
        page_close()
        return

    for course in courses:
        course_id = course["course_id"]
        assignments = service.list_assignments_for_course(course_id)
        published = [a for a in assignments if a.get("status") == "published"]

        with card():
            st.markdown(
                f"<div style='font-weight:700;font-size:1.1rem;color:var(--acp-text);'>"
                f"{course['title']}</div>",
                unsafe_allow_html=True,
            )
            if course.get("description"):
                caption(course["description"][:160] + ("..." if len(course["description"]) > 160 else ""))

            if not published:
                st.info("No published assignments for this course.")
                divider()
                continue

            for asg in published:
                aid = asg["assignment_id"]
                # Determine submission status for this student
                submissions = service.list_submissions_for_student_with_details(
                    student_id
                )
                my_sub = [s for s in submissions if s["assignment_id"] == aid]
                latest = my_sub[0] if my_sub else None
                status = latest["status"] if latest else "not_submitted"

                with card(borderless=True, padded_lg=False):
                    # One consistent card layout: title, status, then a single
                    # line of metadata and a single row of aligned actions.
                    title_col, status_col = st.columns([4, 1])
                    with title_col:
                        st.markdown(
                            f"<div style='font-weight:600;font-size:1rem;color:var(--acp-text);'>{html.escape(str(asg['title']))}</div>",
                            unsafe_allow_html=True,
                        )
                    with status_col:
                        status_variant = (
                            "success" if status == "submitted" else "outline"
                        )
                        badge(_status_label(status), variant=status_variant)

                    caption(f"Course: {course['title']}")
                    deadline = (
                        str(asg["deadline"])[:10]
                        if asg.get("deadline") else "None"
                    )
                    caption(f"Deadline: {deadline}")
                    if asg.get("description"):
                        description = str(asg["description"])
                        caption(
                            description[:200] + ("..." if len(description) > 200 else "")
                        )

                    st.markdown(
                        "<div style='height:0.35rem;'></div>", unsafe_allow_html=True
                    )
                    view_col, download_col, submit_col = st.columns([1, 1, 1])
                    with view_col:
                        if button(
                            "View Details",
                            key=f"ss_view_{aid}",
                            variant="secondary",
                            full_width=True,
                        ):
                            _record_activity(
                                student_id, course["course_id"], "assignment_view",
                                {"assignment_id": aid},
                            )
                            st.session_state["ss_view_assignment"] = aid
                            st.rerun()
                    with download_col:
                        if latest and latest.get("filename"):
                            file_result = service.get_submission_file(
                                latest["submission_id"]
                            )
                            if file_result:
                                fname, content = file_result
                                st.download_button(
                                    "Download",
                                    data=content,
                                    file_name=fname,
                                    key=f"ss_dl_{latest['submission_id']}",
                                    type="secondary",
                                    use_container_width=True,
                                )
                    with submit_col:
                        if not latest and button(
                            "Submit",
                            key=f"ss_submit_{aid}",
                            variant="primary",
                            full_width=True,
                        ):
                            st.session_state["ss_view_assignment"] = aid
                            st.rerun()
                divider()

    page_close()
def _render_assignment_details(
    service: AssignmentService,
    student_id: str,
    db_path: str,
    assignment_id: str,
) -> None:
    """Render the assignment details + submission view for one assignment."""
    assignment = service.get_assignment(assignment_id)
    if not assignment:
        st.error("Assignment not found.")
        if st.button("Back to assignments", key="ss_back_notfound", type="secondary"):
            st.session_state["ss_view_assignment"] = None
            st.rerun()
        return

    # Course info
    course = _query(
        db_path,
        "SELECT title, description FROM courses WHERE course_id = ?",
        (assignment["course_id"],),
    )
    course_title = course[0]["title"] if course else assignment["course_id"]

    # Enrollment & publication checks (defense in depth)
    enrolled = service.student_can_access_assignment(student_id, assignment_id)
    is_published = assignment.get("status") == "published"
    can_submit = enrolled and is_published

    # Back button
    if button("&larr; Back to assignments", key="ss_back", variant="secondary"):
        st.session_state["ss_view_assignment"] = None
        st.rerun()

    heading(assignment["title"], level=1)
    caption(f"Course: {course_title}")

    # Meta row
    meta = st.columns(4)
    with meta[0]:
        badge("Published" if is_published else "Unpublished", variant="secondary")
    with meta[1]:
        badge("Enrolled" if enrolled else "Not enrolled", variant="secondary")
    with meta[2]:
        cap_text = f"Deadline: {assignment['deadline'][:10]}" if assignment.get("deadline") else "No deadline"
        caption(cap_text)
    with meta[3]:
        deadline_passed = False
        if assignment.get("deadline"):
            from datetime import datetime
            try:
                deadline_passed = datetime.now() > datetime.fromisoformat(assignment["deadline"])
            except ValueError:
                deadline_passed = False
        badge("Deadline passed" if deadline_passed else "Open", variant="attention" if deadline_passed else "secondary")

    divider()

    # Description / instructions
    subheading("Instructions")
    if assignment.get("description"):
        st.markdown(
            f"<div style='font-size:0.95rem;line-height:1.75;color:var(--acp-text);'>{assignment['description']}</div>",
            unsafe_allow_html=True,
        )
    if assignment.get("requirements"):
        subheading("Requirements")
        st.markdown(
            f"<div style='font-size:0.95rem;line-height:1.75;color:var(--acp-text);'>{assignment['requirements']}</div>",
            unsafe_allow_html=True,
        )

    divider()

    # My submission
    subheading("My Submission")
    submissions = service.list_submissions_for_student_with_details(student_id)
    my_subs = [s for s in submissions if s["assignment_id"] == assignment_id]
    latest = my_subs[0] if my_subs else None

    if not latest:
        st.info("You have not submitted this assignment yet.")
        if can_submit and not deadline_passed:
            _render_submission_form(service, student_id, assignment)
        elif deadline_passed:
            notice("The submission deadline has passed. Late submissions are not accepted.", variant="critical")
        else:
            notice("You cannot submit to this assignment at this time.", variant="info")
    else:
        # Show existing submission details
        file_result = service.get_submission_file(latest["submission_id"])
        fname = latest["filename"]
        submitted_at = latest.get("submitted_at")

        info = st.columns(3)
        with info[0]:
            st.markdown("**File**")
            caption(fname)
        with info[1]:
            st.markdown("**Submitted**")
            caption(submitted_at[:16] if submitted_at else "-")
        with info[2]:
            st.markdown("**Status**")
            badge(_status_label(latest.get("status")), variant="secondary")

        if file_result:
            stored_name, content = file_result
            st.download_button(
                "Download my submission",
                data=content,
                file_name=fname,
                key=f"ss_my_dl_{latest['submission_id']}",
                type="secondary",
            )

        # Teacher feedback / grade
        final_score = latest.get("final_score")
        final_letter = latest.get("final_letter_grade")
        feedback = latest.get("written_feedback")
        grade_status = latest.get("grade_status")

        if final_score is not None or feedback:
            subheading("Teacher Feedback & Grade")
            if feedback:
                st.markdown(
                    f"<div style='font-size:0.95rem;line-height:1.6;color:var(--acp-text);'>{feedback}</div>",
                    unsafe_allow_html=True,
                )
            grade_cols = st.columns(2)
            with grade_cols[0]:
                if final_score is not None:
                    st.markdown(f"**Final Score:** {final_score}")
            with grade_cols[1]:
                if final_letter:
                    st.markdown(f"**Final Grade:** {final_letter}")
            if grade_status:
                caption(f"Evaluation status: {grade_status.replace('_', ' ').title()}")

        notice("Your final submission is locked. Contact your teacher if you need help.", variant="info")
def _render_submission_form(
    service: AssignmentService,
    student_id: str,
    assignment: dict,
) -> None:
    """Render the file upload submission form for an assignment."""
    subheading("Submit File")
    caption(
        "Supported file types: PDF, Word, PowerPoint, Excel, CSV, TXT, MD, "
        "images, and media. Maximum file size: 50 MB."
    )

    uploaded = st.file_uploader(
        "Choose a file",
        type=[
            "pdf", "txt", "md", "docx", "pptx", "xlsx", "csv",
            "png", "jpg", "jpeg", "webp", "bmp", "tiff",
            "mp4", "m4v", "mov", "avi", "mkv", "mpeg", "mpg",
            "mp3", "wav", "m4a", "ogg", "aac", "webm", "flac", "opus", "wma",
        ],
        key=f"ss_uploader_{assignment['assignment_id']}",
        help="Upload your assignment file. The file will be validated before submission.",
    )

    if uploaded is not None:
        file_name = uploaded.name
        file_bytes = uploaded.read()
        file_size = len(file_bytes)

        # Client-side validation feedback before submitting
        ok, msg = validate_upload(file_name, file_size)
        if not ok:
            notice(msg, variant="critical")
            return

        if button("Submit Assignment", key=f"ss_confirm_{assignment['assignment_id']}", variant="primary", full_width=True):
            try:
                service.submit_assignment(
                    assignment_id=assignment["assignment_id"],
                    student_id=student_id,
                    filename=file_name,
                    content=file_bytes,
                )
                _record_activity(
                    student_id, assignment.get("course_id", ""), "submission",
                    {
                        "assignment_id": assignment["assignment_id"],
                        "filename": file_name,
                    },
                )
                st.success("Your assignment was submitted successfully.")
                st.session_state["ss_view_assignment"] = None
                st.rerun()
            except ValueError as e:
                notice(str(e), variant="critical")
            except Exception as e:
                notice(f"Submission failed: {e}", variant="critical")
