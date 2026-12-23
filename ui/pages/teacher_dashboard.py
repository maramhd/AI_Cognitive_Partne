#!/usr/bin/env python3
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
import sqlite3
import html
import json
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
from src.core.config import production_db_path
from src.core.database import demo_db_path
from src.analytics.activity_service import _extract_source_ids, list_course_activity


def _get_db_path() -> str:
    if is_demo_mode():
        return demo_db_path()
    return production_db_path()


def _query(db_path: str, sql: str, params=()) -> list:
    conn, owns_connection = _open_connection(db_path)
    try:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(sql, params)
        conn.commit()
        rows = [dict(r) for r in cur.fetchall()]
        return rows
    finally:
        _close_connection(conn, owns_connection)


def _open_connection(db_path: str):
    import sqlite3
    return sqlite3.connect(db_path), True


def _close_connection(conn, owns_connection):
    if owns_connection:
        conn.close()


def _teacher_courses(db_path: str, teacher_id: str) -> list:
    from src.courses.course_material_service import _MATERIAL_UPLOAD_TYPES
    return _query(
        db_path,
        """SELECT c.course_id, c.title, c.description, c.owner_user_id,
                  c.created_at, c.status
           FROM courses c
           WHERE c.owner_user_id = ?
           ORDER BY c.title""",
        (teacher_id,),
    )


def _course_enrollment_count(db_path: str, course_id: str) -> int:
    rows = _query(
        db_path,
        """SELECT COUNT(*) as c FROM course_enrollments e JOIN users u ON e.user_id = u.id
           WHERE e.course_id = ? AND u.status = 'active'""",
        (course_id,),
    )
    return rows[0]["c"] if rows else 0


def _published_materials_count(db_path: str, course_id: str) -> int:
    return _query(
        db_path,
        """SELECT COUNT(*) as c FROM course_materials WHERE course_id = ? AND status = 'approved'""",
        (course_id,),
    )[0]["c"] if _query(db_path, "SELECT 1") else 0


def _pending_assignments(db_path: str, course_id: str) -> int:
    return _query(
        db_path,
        """SELECT COUNT(*) as c FROM assignments WHERE course_id = ? AND status = 'pending'""",
        (course_id,),
    )[0]["c"] if _query(db_path, "SELECT 1") else 0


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


# Human-readable labels for the raw activity event names stored in the DB.
_ACTIVITY_LABELS = {
    "material_open": "Opened a material",
    "material_download": "Downloaded a material",
    "video_watch_seconds": "Watched a video",
    "chat_query": "Asked the AI a question",
    "source_selected": "Selected a source",
    "assignment_view": "Viewed an assignment",
    "submission": "Submitted work",
    "quiz_attempt": "Attempted a quiz",
    "flashcard_review": "Reviewed flashcards",
    "studio_tool": "Used a learning tool",
    "audio_explanation": "Recorded an explanation",
}


def _load_display_names(db_path: str, table: str, key: str) -> Dict[str, str]:
    """Map an id column to a human name (``display_name`` / ``filename``)."""
    if table not in {"users", "documents"}:
        return {}
    column = "display_name" if table == "users" else "filename"
    try:
        rows = _query(db_path, f"SELECT {key}, {column} FROM {table}")
    except sqlite3.Error:
        return {}
    return {
        str(row[key]): str(row[column] or "").strip()
        for row in rows
        if row.get(key) and row.get(column)
    }


def _parse_activity_payload(raw: Any) -> Dict[str, Any]:
    """Best-effort JSON decode of the stored ``activity_data`` column."""
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _activity_detail(payload: Dict[str, Any], doc_names: Dict[str, str]) -> str:
    """Turn a raw activity payload into a sentence a teacher can read."""
    if not payload:
        return ""

    parts: list = []

    # Direct human names recorded at the time of the event.
    direct = payload.get("source_name") or payload.get("filename")
    if direct:
        parts.append(str(direct))

    # chat_query stores the list of sources the answer drew on.
    sources = payload.get("sources")
    if isinstance(sources, list) and sources:
        names = [str(s) for s in sources if s]
        if names:
            shown = ", ".join(names[:2])
            if len(names) > 2:
                shown += f" +{len(names) - 2} more"
            parts.append(shown)

    if payload.get("assignment"):
        parts.append(str(payload["assignment"]))

    question = payload.get("question") or payload.get("query")
    if question:
        text = " ".join(str(question).split())
        parts.append(text if len(text) <= 60 else text[:59] + "…")

    # Only fall back to the raw doc id when nothing readable was recorded.
    if not parts:
        doc_id = payload.get("doc_id") or payload.get("source_id")
        resolved = doc_names.get(str(doc_id)) if doc_id else None
        if resolved:
            parts.append(resolved)

    if not parts and payload.get("source_count"):
        parts.append(f"{payload['source_count']} sources used")

    if not parts and payload.get("score") is not None:
        parts.append(f"Score {payload['score']}")

    return "; ".join(parts)


def _friendly_when(recorded_at: Any) -> str:
    """Absolute date plus a relative hint, e.g. ``14 Dec, 00:31 (2 h ago)``."""
    if not recorded_at:
        return ""
    try:
        moment = datetime.fromisoformat(str(recorded_at))
    except ValueError:
        return str(recorded_at)[:16].replace("T", " ")

    absolute = moment.strftime("%d %b, %H:%M")
    seconds = (datetime.now() - moment).total_seconds()
    if seconds < 0:
        return moment.strftime("%d %b %Y, %H:%M")
    if seconds < 60:
        relative = "just now"
    elif seconds < 3600:
        relative = f"{int(seconds // 60)} min ago"
    elif seconds < 86400:
        relative = f"{int(seconds // 3600)} h ago"
    elif seconds < 86400 * 7:
        relative = f"{int(seconds // 86400)} d ago"
    else:
        return moment.strftime("%d %b %Y, %H:%M")
    return f"{absolute} ({relative})"


def _recent_source_activity(db_path: str, course_id: str, limit: int = 20) -> list:
    """Return recent student activity for a course, ready to display.

    Each row carries the student's name, a plain-language activity label, a
    readable source/detail string and a friendly timestamp, so the teacher
    never has to interpret raw ids or hashes.
    """
    rows = list_course_activity(db_path, course_id, limit=limit)
    student_names = _load_display_names(db_path, "users", "id")
    doc_names = _load_display_names(db_path, "documents", "doc_id")

    activity_rows = []
    for row in rows:
        raw_payload = row.get("activity_data")
        try:
            payload = _parse_activity_payload(raw_payload)
        except Exception:
            payload = {}
        activity_type = str(row.get("activity_type") or "")
        student_id = str(row.get("student_id") or "")
        activity_rows.append({
            "student_id": student_id,
            "student_name": student_names.get(student_id) or "Unknown student",
            "activity_type": activity_type,
            "activity_label": _ACTIVITY_LABELS.get(
                activity_type, activity_type.replace("_", " ").title()
            ),
            "detail": _activity_detail(payload, doc_names),
            "recorded_at": row.get("recorded_at", ""),
            "when": _friendly_when(row.get("recorded_at", "")),
            # Kept for any caller that still wants the raw doc ids.
            "source_ids": _extract_source_ids(raw_payload),
        })
    return activity_rows


def _save_guidance_prompt(
    db_path: str,
    course_id: Optional[str],
    created_by: str,
    prompt_name: str,
    prompt_text: str,
) -> str:
    """Persist one teacher guidance prompt for a course.

    Thin, testable wrapper around ``set_course_ai_prompt`` used by the
    Teacher AI Assistant save form. Validates input before touching the
    database so the UI can show a precise message instead of a traceback.
    """
    if not course_id or not str(course_id).strip():
        raise ValueError("Select a course before saving guidance.")
    if not prompt_name or not str(prompt_name).strip():
        raise ValueError("Enter a prompt name.")
    if not prompt_text or not str(prompt_text).strip():
        raise ValueError("Enter guidance text.")
    return set_course_ai_prompt(
        db_path=db_path,
        course_id=str(course_id).strip(),
        created_by=created_by,
        title=prompt_name,
        system_prompt=prompt_text,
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

        from src.courses.course_ai_prompt_service import (
            list_course_ai_prompts,
            delete_course_ai_prompt,
        )

        prompts = list_course_ai_prompts(db_path, selected_course) if selected_course else []
        if st.session_state.pop("guidance_delete_success", False):
            toast("Prompt deleted.", variant="success")
        if prompts:
            st.markdown("**Current prompts**")
            for prompt in prompts:
                with card():
                    # list_course_ai_prompts returns table rows: the name
                    # column is `title` (there is no `prompt_name` column).
                    st.markdown(f"**{prompt.get('title') or 'Untitled prompt'}**")
                    st.caption(f"Course: {prompt['course_id']}")
                    if st.button("Delete", key=f"delete_prompt_{prompt['prompt_id']}", type="secondary"):
                        delete_course_ai_prompt(db_path, prompt["prompt_id"])
                        st.session_state["guidance_delete_success"] = True
                        st.rerun()
        else:
            st.caption("No prompts configured yet.")

        # Success feedback survives the rerun triggered by the save.
        if st.session_state.pop("guidance_save_success", False):
            toast("Guidance saved for this course.", variant="success")

        st.markdown('')
        with st.form(key="new_prompt_form", clear_on_submit=True):
            st.markdown("**Add new guidance prompt**")
            prompt_name = st.text_input("Prompt name", key="new_prompt_name")
            prompt_text = st.text_area("Prompt guidance", height=150, key="new_prompt_text")
            submit = st.form_submit_button("Save")
            if submit:
                try:
                    _save_guidance_prompt(
                        db_path,
                        selected_course,
                        teacher_id,
                        prompt_name,
                        prompt_text,
                    )
                    st.session_state["guidance_save_success"] = True
                    st.rerun()
                except ValueError as validation_error:
                    st.warning(str(validation_error))
                except Exception as save_error:
                    st.error(f"Could not save guidance: {save_error}")

    except Exception as error:
        notice(f"Teacher AI Assistant could not load: {error}", variant="critical")


def _version_label(version: dict) -> str:
    v = version.get("version_id", "unknown")
    t = version.get("timestamp", "")
    return f"{v} ({t[:10] if t else ''})"


def _render_knowledge_version_panel(db_path: str, teacher_id: str, courses: list) -> None:
    """Knowledge lifecycle: archive/restore/diff/rollback with incident logging."""
    import uuid as _uuid

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    heading("Knowledge Lifecycle", level=2)

    # Archive/rollback panel
    with st.expander("Archive / Restore Knowledge Version", expanded=False):
        course_ids = [c["course_id"] for c in courses] if courses else []
        course_titles = {c["course_id"]: c["title"] for c in courses}
        selected_course = st.selectbox(
            "Select course",
            options=course_ids or ["No courses available"],
            format_func=lambda cid: course_titles.get(cid, cid) if cid != "No courses available" else cid,
            key="kv_course_selector",
        )

        if selected_course:
            versions = list_knowledge_versions(db_path, selected_course)
            if versions:
                version_ids = [item["version_id"] for item in versions]
                with st.form(key="archive_form"):
                    version_id = st.selectbox(
                        "Version to archive",
                        options=version_ids,
                        format_func=lambda vid: _version_label(
                            next(item for item in versions if item["version_id"] == vid)
                        ),
                        key="kv_version_select",
                    )
                    archive_reason = st.text_area("Archive reason", key="kv_reason")
                    archive_submit = st.form_submit_button("Archive Version")
                    if archive_submit:
                        archive_knowledge_version(
                            db_path=db_path,
                            course_id=selected_course,
                            version_id=version_id,
                            actor_id=teacher_id,
                            reason=archive_reason or "No reason provided",
                        )
                        toast("Version archived.", variant="success")
                        st.rerun()

                with st.expander("Compare versions", expanded=False):
                    diff_cols = st.columns(2)
                    with diff_cols[0]:
                        from_id = st.selectbox(
                            "From version",
                            options=version_ids,
                            format_func=lambda vid: _version_label(
                                next(item for item in versions if item["version_id"] == vid)
                            ),
                            key="kv_diff_from",
                        )
                    with diff_cols[1]:
                        to_id = st.selectbox(
                            "To version",
                            options=version_ids,
                            format_func=lambda vid: _version_label(
                                next(item for item in versions if item["version_id"] == vid)
                            ),
                            key="kv_diff_to",
                        )
                    if st.button("Generate diff"):
                        diff = diff_knowledge_versions(
                            db_path=db_path,
                            course_id=selected_course,
                            from_version_id=from_id,
                            to_version_id=to_id,
                        )
                        st.code(diff[:2000] if diff else "No diff", language="diff")

            else:
                st.caption("No versions archived for this course.")

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    st.markdown("**Compare versions**")
    course_ids = [c["course_id"] for c in courses] if courses else []
    course_titles = {c["course_id"]: c["title"] for c in courses}
    selected_c2 = st.selectbox(
        "Select course for version comparison",
        options=course_ids or ["No courses available"],
        format_func=lambda cid: course_titles.get(cid, cid) if cid != "No courses available" else cid,
        key="kv_compare_course",
    )
    if selected_c2:
        versions = list_knowledge_versions(db_path, selected_c2)
        if versions and len(versions) >= 2:
            diff_cols = st.columns(2)
            with diff_cols[0]:
                from_id = st.selectbox(
                    "From version",
                    options=[item["version_id"] for item in versions],
                    format_func=lambda vid: _version_label(
                        next(item for item in versions if item["version_id"] == vid)
                    ),
                    key="kv_compare_from",
                )
            with diff_cols[1]:
                to_id = st.selectbox(
                    "To version",
                    options=[item["version_id"] for item in versions],
                    format_func=lambda vid: _version_label(
                        next(item for item in versions if item["version_id"] == vid)
                    ),
                    key="kv_compare_to",
                )
            if st.button("Show diff"):
                diff = diff_knowledge_versions(
                    db_path=db_path,
                    course_id=selected_c2,
                    from_version_id=from_id,
                    to_version_id=to_id,
                )
                import json as _json
                diff = diff_knowledge_versions(
                    db_path=db_path,
                    course_id=selected_c2,
                    from_version_id=from_id,
                    to_version_id=to_id,
                )
                diff_text = _json.dumps(diff, ensure_ascii=False, indent=2) if diff else "No diff"
                st.code(diff_text[:3000], language="json")
        elif versions:
            notice(f"Only 1 version exists for {selected_c2}. Comparison requires 2+ versions.", variant="info")
        else:
            notice(f"No versions found for {selected_c2}.", variant="info")


def render() -> None:
    """Render the teacher dashboard with metrics, recent work, and source activity."""

    db_path = _get_db_path()
    _auth_user = current_auth_user() or {}
    teacher_id = _auth_user.get("id") or "demo_teacher"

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

    # Recent student activity with readable names, actions and timestamps
    # (like Google NotebookLM's source timeline).
    subheading("Recent Student Activity")
    caption(
        "What your students have been opening, watching and asking about, "
        "newest first."
    )
    if "selected_course" in st.session_state and st.session_state["selected_course"]:
        activity_course_id = st.session_state["selected_course"]
    else:
        activity_course_id = courses[0]["course_id"] if courses else None
    if activity_course_id:
        activity = _recent_source_activity(db_path, activity_course_id)
        if activity:
            activity_headers = ["Student", "Activity", "Source / Details", "When"]
            activity_rows = []
            for act in activity:
                activity_rows.append([
                    html.escape(str(act.get("student_name") or "Unknown student")),
                    html.escape(str(act.get("activity_label") or "")),
                    html.escape(str(act.get("detail") or "—")),
                    html.escape(str(act.get("when") or "")),
                ])
            table(activity_headers, activity_rows, key_prefix="src_activity")
        else:
            notice(
                "No student activity recorded yet. Activity appears here once "
                "students open materials or ask the AI questions.",
                variant="info",
            )
    else:
        notice("Select a course to view student activity.", variant="info")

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