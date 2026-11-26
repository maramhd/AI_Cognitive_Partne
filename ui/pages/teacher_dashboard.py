"""Teacher Dashboard screen.

Displays real metrics from the active database (demo or production):
- Number of courses
- Number of enrolled students
- Number of published materials
- Pending assignments
- Recently submitted student work
- Recent course activity
"""

import streamlit as st
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Optional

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
    status_pill,
    subheading,
    table,
    toast,
)
from ui.navigation import (
    is_demo_mode,
    require_role,
    current_auth_user,
)
from src.courses.course_ai_prompt_service import (
    ensure_course_ai_prompt_tables,
    set_course_ai_prompt,
)
from src.courses.knowledge_version_service import (
    archive_knowledge_version,
    diff_knowledge_versions,
    ensure_knowledge_version_tables,
    list_knowledge_versions,
    record_knowledge_version,
    restore_knowledge_version,
    rollback_course_knowledge,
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
        """SELECT c.course_id, c.title, c.status, c.created_at
           FROM courses c
           WHERE c.owner_user_id = ?
           ORDER BY c.created_at DESC""",
        (teacher_id,),
    )


def _course_enrollment_count(db_path: str, course_id: str) -> int:
    rows = _query(
        db_path,
        "SELECT COUNT(*) as c FROM course_enrollments WHERE course_id = ?",
        (course_id,),
    )
    return rows[0]["c"] if rows else 0


def _published_materials_count(db_path: str, course_id: str) -> int:
    rows = _query(
        db_path,
        """SELECT COUNT(*) as c FROM course_materials
           WHERE course_id = ? AND governance_status = 'approved'
           AND publication_status = 'published'""",
        (course_id,),
    )
    return rows[0]["c"] if rows else 0


def _pending_assignments(db_path: str, course_id: str) -> int:
    rows = _query(
        db_path,
        """SELECT COUNT(*) as c FROM student_submissions ss
           JOIN assignments a ON ss.assignment_id = a.assignment_id
           WHERE a.course_id = ? AND ss.status IN ('submitted', 'under_review')""",
        (course_id,),
    )
    return rows[0]["c"] if rows else 0


def _recent_submissions(db_path: str, teacher_id: str, limit: int = 5) -> list:
    return _query(
        db_path,
        """SELECT ss.submission_id, ss.filename, ss.submitted_at, ss.status,
                  a.title as assignment_title, c.title as course_title,
                  u.display_name as student_name
           FROM student_submissions ss
           JOIN assignments a ON ss.assignment_id = a.assignment_id
           JOIN courses c ON a.course_id = c.course_id
           JOIN users u ON ss.student_id = u.id
           WHERE c.owner_user_id = ?
           ORDER BY ss.submitted_at DESC
           LIMIT ?""",
        (teacher_id, limit),
    )


def _render_teacher_chatbot(
    db_path: str,
    teacher_id: str,
    pipeline: Optional[Dict[str, Any]],
    selected_course: Optional[str],
) -> None:
    """Teacher AI Assistant: guidance configuration and AI interaction.

    The teacher can define custom AI guidance for a course. The guidance is
    persisted as a course-level AI prompt and applied when students ask
    questions in that course.
    """
    import uuid as _uuid

    st.markdown('<div style="height:1.5rem;"></div>', unsafe_allow_html=True)
    heading("Teacher AI Assistant", level=2)
    caption(
        "Configure how the AI Cognitive Partner behaves for your students. "
        "Guidance is persisted per course and applied to all student conversations."
    )

    try:
        ensure_course_ai_prompt_tables(db_path)
        ensure_knowledge_version_tables(db_path)
    except Exception as error:
        notice(f"Could not initialize guidance tables: {error}", variant="critical")
        return

    messages = st.session_state.setdefault("teacher_chat_messages", [])
    instruction = st.session_state.get("teacher_chat_pending_instruction")

    # Render conversation history
    for message in messages[-20:]:
        role_class = "acp-message--user" if message["role"] == "user" else "acp-message--assistant"
        st.markdown(
            f"""
            <div class="acp-message {role_class}">
                <div class="acp-message__content">
                    {message["content"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Teacher submits an instruction through the chat input box.
    # Streamlit forbids writing to a widget's key after it is instantiated,
    # so a versioned key is used to reset the field after a successful send.
    input_version = st.session_state.get("teacher_chat_input_version", 0)
    instruction_text = st.text_input(
        "Teacher instruction",
        key=f"teacher_chat_input_{input_version}",
        placeholder="e.g., Always require students to cite sources before answering.",
        label_visibility="collapsed",
    )
    if button("Save Guidance", key="teacher_chat_send", variant="primary", full_width=False):
        text = (instruction_text or "").strip()
        if text:
            st.session_state["teacher_chat_pending_instruction"] = text
            st.session_state["teacher_chat_input_version"] = input_version + 1
            st.rerun()

    # Process the pending instruction (executed once per submission).
    if instruction:
        course_id = selected_course or "legacy-default"
        messages.append({"role": "user", "content": instruction})
        messages.append({"role": "assistant", "content": ""})
        st.session_state["teacher_chat_messages"] = messages

        response_text = "Guidance saved successfully."
        rag = None
        if pipeline is not None and pipeline.get("rag_generator") is not None:
            rag = pipeline["rag_generator"]
            try:
                result = rag.generate_response(
                    query=instruction,
                    course_id=course_id,
                    db_path=db_path,
                )
                if result is not None and result.response:
                    response_text = result.response
            except Exception:
                pass

        # Execute the instruction: persist it as an active teacher guidance prompt.
        guidance_saved = False
        guidance_error = None
        try:
            set_course_ai_prompt(
                db_path=db_path,
                course_id=course_id,
                created_by=teacher_id,
                title=f"Guidance {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                system_prompt=instruction,
                lesson_id=None,
                is_active=True,
            )
            guidance_saved = True
            try:
                record_knowledge_version(
                    db_path=db_path,
                    course_id=course_id,
                    description=f"Teacher guidance updated: {instruction[:80]}",
                    added_by=teacher_id,
                    change_type="addition",
                )
            except Exception:
                pass
        except Exception as error:
            guidance_error = str(error)

        messages = st.session_state.get("teacher_chat_messages", [])
        assistant_message = messages[-1] if messages else None
        if assistant_message is not None and not assistant_message.get("content"):
            if guidance_error:
                assistant_message["content"] = f"{response_text}\n\nGuidance could not be saved: {guidance_error}"
            elif not guidance_saved:
                assistant_message["content"] = f"{response_text}\n\nThe instruction was not saved as teacher guidance."
            else:
                assistant_message["content"] = response_text

        st.markdown(
            f"""
            <div class="acp-message acp-message--assistant">
                <div class="acp-message__content">
                    {messages[-1]["content"] if messages else response_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.session_state.pop("teacher_chat_pending_instruction", None)


def _version_label(version: dict) -> str:
    """Short label for a knowledge version selector."""
    status = version.get("status") or "active"
    return (
        f"v{version.get('version_number')} - {version.get('change_type')} - "
        f"{status} - {str(version.get('description', ''))[:60]}"
    )


def _render_knowledge_version_panel(db_path: str, teacher_id: str, courses: list) -> None:
    """Show safe archive/restore/diff/rollback actions for course knowledge versions."""
    if not courses:
        return

    with st.expander("Knowledge version history", expanded=False):
        course_ids = [course["course_id"] for course in courses]
        titles = {course["course_id"]: course["title"] for course in courses}
        course_id = st.selectbox(
            "Course for version history",
            options=course_ids,
            format_func=lambda cid: titles.get(cid, cid),
            key="kv_history_course",
        )
        try:
            versions = list_knowledge_versions(
                db_path, course_id, limit=100, include_archived=True
            )
        except Exception as error:
            notice(f"Could not load knowledge versions: {error}", variant="warning")
            return

        if not versions:
            st.info("No knowledge versions have been recorded for this course yet.")
            return

        rows = [
            [
                f"v{item.get('version_number')}",
                item.get("change_type") or "addition",
                item.get("status") or "active",
                item.get("description") or "",
                str(item.get("added_at") or "")[:16],
            ]
            for item in versions
        ]
        table(
            ["Version", "Change", "Status", "Description", "Recorded"],
            rows,
        )

        active_versions = [
            item for item in versions if (item.get("status") or "active") != "archived"
        ]
        archived_versions = [
            item for item in versions if (item.get("status") or "active") == "archived"
        ]

        action_cols = st.columns(3)
        with action_cols[0]:
            if active_versions:
                archive_id = st.selectbox(
                    "Archive version",
                    options=[item["version_id"] for item in active_versions],
                    format_func=lambda vid: _version_label(
                        next(item for item in active_versions if item["version_id"] == vid)
                    ),
                    key="kv_archive_select",
                )
                if button("Archive", key="kv_archive_btn", variant="secondary", full_width=True):
                    try:
                        archive_knowledge_version(
                            db_path, archive_id, course_id,
                            actor_id=teacher_id, reason="Teacher archive action",
                        )
                        toast("Knowledge version archived.")
                        st.rerun()
                    except Exception as error:
                        notice(f"Archive failed: {error}", variant="critical")
            else:
                st.caption("No active versions to archive.")

        with action_cols[1]:
            if archived_versions:
                restore_id = st.selectbox(
                    "Restore version",
                    options=[item["version_id"] for item in archived_versions],
                    format_func=lambda vid: _version_label(
                        next(item for item in archived_versions if item["version_id"] == vid)
                    ),
                    key="kv_restore_select",
                )
                if button("Restore", key="kv_restore_btn", variant="secondary", full_width=True):
                    try:
                        restore_knowledge_version(
                            db_path, restore_id, course_id,
                            actor_id=teacher_id, reason="Teacher restore action",
                        )
                        toast("Knowledge version restored.")
                        st.rerun()
                    except Exception as error:
                        notice(f"Restore failed: {error}", variant="critical")
            else:
                st.caption("No archived versions to restore.")

        with action_cols[2]:
            rollback_id = st.selectbox(
                "Rollback target",
                options=[item["version_id"] for item in versions],
                format_func=lambda vid: _version_label(
                    next(item for item in versions if item["version_id"] == vid)
                ),
                key="kv_rollback_select",
            )
            if button("Record rollback", key="kv_rollback_btn", variant="secondary", full_width=True):
                try:
                    rollback_course_knowledge(
                        db_path, course_id, rollback_id,
                        actor_id=teacher_id, reason="Teacher rollback action",
                    )
                    toast("Rollback marker recorded. Review materials separately.")
                    st.rerun()
                except Exception as error:
                    notice(f"Rollback failed: {error}", variant="critical")

        st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)
        st.markdown("**Compare versions**")
        diff_cols = st.columns(2)
        with diff_cols[0]:
            from_id = st.selectbox(
                "From version",
                options=[item["version_id"] for item in versions],
                format_func=lambda vid: _version_label(
                    next(item for item in versions if item["version_id"] == vid)
                ),
                key="kv_diff_from",
            )
        with diff_cols[1]:
            to_id = st.selectbox(
                "To version",
                options=[item["version_id"] for item in versions],
                format_func=lambda vid: _version_label(
                    next(item for item in versions if item["version_id"] == vid)
                ),
                key="kv_diff_to",
            )
        if button("Show diff", key="kv_diff_btn", variant="secondary", full_width=False):
            try:
                diff = diff_knowledge_versions(db_path, course_id, from_id, to_id)
                caption(
                    f"{diff['direction']} change(s): {diff['change_count']} | "
                    f"documents: {', '.join(diff['doc_ids']) or 'none'}"
                )
                for change in diff["changes"]:
                    st.markdown(
                        f"- v{change.get('version_number')} "
                        f"{change.get('change_type')}: {change.get('description')}"
                    )
            except Exception as error:
                notice(f"Diff failed: {error}", variant="critical")


def render() -> None:
    """Render the teacher dashboard with real database metrics."""
    if not require_role(["teacher"]):
        return

    inject_design_system()
    page_container()

    db_path = _get_db_path()
    demo = is_demo_mode()
    auth_user = current_auth_user()
    teacher_id = auth_user.get("id", "")
    teacher_name = auth_user.get("display_name") or auth_user.get("username", "Teacher")

    # Page header
    st.markdown(
        f"""
        <div class="acp-page-header">
            <div>
                <div style="font-size:0.875rem;color:var(--acp-text-secondary);">TEACHER DASHBOARD</div>
                <h1 style="font-weight:700;font-size:1.5rem;color:var(--acp-text);margin:0.25rem 0 0.125rem 0;">Welcome back, {teacher_name}</h1>
                <div style="font-size:0.875rem;color:var(--acp-text-secondary);">Manage your courses, materials, and student assessments.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if demo:
        notice(
            "Running in DEMO mode. Metrics shown are from the isolated demo database.",
            variant="info",
        )

    # Load data
    courses = _teacher_courses(db_path, teacher_id)
    total_courses = len(courses)
    total_students = sum(_course_enrollment_count(db_path, c["course_id"]) for c in courses)
    total_published = sum(_published_materials_count(db_path, c["course_id"]) for c in courses)
    total_pending = sum(_pending_assignments(db_path, c["course_id"]) for c in courses)
    recent_submissions = _recent_submissions(db_path, teacher_id)

    # Top metrics - compact, consistent cards
    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)

    metric_data = [
        ("Courses", str(total_courses), "Manage your courses", "primary"),
        ("Enrolled Students", str(total_students), "Students across your courses", "secondary"),
        ("Published Materials", str(total_published), "Approved and published", "success"),
        ("Pending Submissions", str(total_pending), "Awaiting your review", "attention"),
    ]

    for idx, (title, value, subtitle, variant) in enumerate(metric_data):
        with [c1, c2, c3, c4][idx]:
            metric_card(title, value, subtitle, variant=variant)

    st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)

    # Recently submitted student work
    subheading("Recently Submitted Work")
    if recent_submissions:
        headers = ["Student", "Course", "Assignment", "Submitted", "Status"]
        rows = []
        for s in recent_submissions:
            rows.append([
                s["student_name"] or "Unknown",
                s["course_title"],
                s["assignment_title"],
                s["submitted_at"][:16] if s["submitted_at"] else "",
                s["status"].replace("_", " ").title(),
            ])
        table(headers, rows)
    else:
        notice("No recent submissions found.", variant="info")

    st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)

    # My courses
    subheading("My Courses")
    if courses:
        for course in courses:
            enroll_count = _course_enrollment_count(db_path, course["course_id"])
            published_count = _published_materials_count(db_path, course["course_id"])
            pending_count = _pending_assignments(db_path, course["course_id"])
            with card():
                top = st.columns([4, 1])
                with top[0]:
                    badge(course["course_id"][:12], variant="secondary")
                    st.markdown(
                        f"<div style='font-weight:600;font-size:1rem;color:var(--acp-text);'>{course['title']}</div>",
                        unsafe_allow_html=True,
                    )
                    caption(f"{enroll_count} students &bull; {published_count} published materials &bull; {pending_count} pending")
                with top[1]:
                    if button("Open Course", key=f"open_course_{course['course_id']}", variant="primary", full_width=False):
                        st.session_state["selected_course"] = course["course_id"]
                        from ui.navigation import navigate
                        navigate("course_management")
                        st.rerun()
                st.markdown('<hr style="border:none;border-top:1px solid var(--acp-border-light);margin:0.5rem 0;">', unsafe_allow_html=True)
    else:
        notice("You have not created any courses yet. Go to Course Management to create one.", variant="info")

    st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)

    # Knowledge lifecycle: archive/restore/diff/rollback with incident logging.
    _render_knowledge_version_panel(db_path, teacher_id, courses)

    st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)

    # Teacher AI assistant chatbot (instruction -> AI execution)
    _render_teacher_chatbot(
        db_path=db_path,
        teacher_id=teacher_id,
        pipeline=st.session_state.get("pipeline"),
        selected_course=st.session_state.get("selected_course") or (
            courses[0]["course_id"] if courses else None
        ),
    )

    page_close()