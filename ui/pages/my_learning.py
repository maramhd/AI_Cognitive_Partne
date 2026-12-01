"""Student learning materials for enrolled courses.

Stage 6: collapsible course/lecture interface.

- Enrolled courses are presented as collapsible sections (collapsed by default).
- Each lecture/material lists: title, filename, file type, size, description,
  with [Open] and [Download] actions positioned beside it.
- No automatic download or rendering of attachments on initial load.
- Students only see their own enrolled courses and authorized materials.
- Access is enforced in the backend service (course_material_service), not
  only hidden in the UI.
- Video and audio materials are shown with media players and timestamp info.
"""

from typing import Any, Dict, Optional

import streamlit as st

from ui.components import (
    badge,
    button,
    caption,
    card,
    heading,
    inject_design_system,
    notice,
    page_container,
    page_close,
    subheading,
    audio_player_component,
)
from ui.navigation import (
    current_auth_user,
    is_demo_mode,
    require_role,
)
from src.analytics.activity_service import record_activity
from src.security.security import VIDEO_EXTENSIONS


def _get_db_path() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DB_PATH
        return str(DEMO_DB_PATH)
    from pathlib import Path
    return str(Path(__file__).resolve().parents[2] / "data" / "local_memory.db")


def _record_activity(student_id: str, course_id: str, activity_type: str,
                     activity_data: Optional[Dict[str, Any]] = None) -> None:
    """Append a learning event without letting analytics break the page."""
    if not student_id or not course_id:
        return
    try:
        record_activity(
            _get_db_path(), student_id, course_id, activity_type, activity_data
        )
    except Exception:
        # Activity logging is best-effort and never blocks learning.
        pass


def _on_download_clicked(db_path: str, student_id: str, course_id: str,
                         doc_id: str, filename: str) -> None:
    """Streamlit download-button callback that records a real download event."""
    try:
        record_activity(
            db_path, student_id, course_id, "material_download",
            {"doc_id": doc_id, "filename": filename},
        )
    except Exception:
        pass


def _material_topic(material: Dict[str, Any]) -> str:
    metadata = material.get("metadata", {}) or {}
    return str(
        metadata.get("topic") or material.get("topic") or "General"
    )


def _format_size(size: int) -> str:
    try:
        size = int(size)
    except (TypeError, ValueError):
        return ""
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} B"


def _format_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "N/A"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _file_type_label(source_type: str) -> str:
    return (source_type or "document").upper()


def _media_type_badge(source_type: str) -> str:
    """Return a badge variant and label for a media type."""
    if (
        str(source_type).lower() == "video"
        or f".{str(source_type).lower().lstrip('.')}" in VIDEO_EXTENSIONS
    ):
        return "secondary", "Video"
    if source_type == "audio":
        return "attention", "Audio"
    return "outline", "Document"


def _render_material_search(pipeline: Optional[Dict[str, Any]], service,
                            student_id: str, course_id: str) -> None:
    """Search and topic-navigate approved materials in one course."""
    search_key = f"ml_search_{course_id}"
    st.text_input(
        "Search this course by title, topic, or meaning",
        key=search_key,
        placeholder="e.g. value proposition, market segmentation, business model canvas",
    )

    materials = service.list_student_materials(student_id, course_id)
    topics = sorted({_material_topic(item) for item in materials if _material_topic(item) != "General"})
    if topics:
        st.caption("Topic shortcuts: " + " | ".join(topics[:12]))
        topic_cols = st.columns(min(4, len(topics[:8])))
        for index, topic in enumerate(topics[:8]):
            with topic_cols[index % len(topic_cols)]:
                if button(topic, key=f"ml_topic_{course_id}_{index}", variant="secondary", full_width=True):
                    st.session_state[search_key] = topic
                    st.rerun()

    query = str(st.session_state.get(search_key, "") or "").strip()
    if len(query) < 3:
        return

    needle = query.lower()
    matches: Dict[str, str] = {}
    for material in materials:
        haystack = " ".join(
            str(value or "")
            for value in (
                material.get("filename"),
                material.get("description"),
                material.get("topic"),
                _material_topic(material),
                (material.get("metadata") or {}).get("description"),
            )
        ).lower()
        if needle in haystack:
            matches[str(material.get("doc_id"))] = "text match"

    # Semantic retrieval uses the same course/approval/publication filters as
    # the AI assistant. Compatibility is checked first so an old index cannot
    # silently return unrelated results.
    if pipeline:
        try:
            embedding_generator = pipeline.get("embedding_generator")
            vector_db = pipeline.get("vector_db")
            active_model = embedding_generator.get_model_name()
            stored_models = vector_db.get_embedding_models(course_id=course_id)
            incompatible = {
                model or "<unknown>" for model in stored_models if model != active_model
            }
            if incompatible:
                st.caption(
                    "Semantic search is paused until this course index is rebuilt "
                    "with the active embedding model."
                )
            else:
                query_vector = embedding_generator.generate_query_embedding(query)
                semantic = vector_db.search(
                    query_vector=query_vector,
                    limit=10,
                    course_id=course_id,
                    governance_statuses=["approved"],
                    approved_only=True,
                )
                for result in semantic:
                    doc_id = str(result.get("doc_id") or "")
                    if doc_id:
                        matches.setdefault(doc_id, "semantic match")
        except Exception as error:
            st.caption(f"Semantic search unavailable: {error}")

    st.markdown("**Search results**")
    if not matches:
        st.info("No approved materials matched this query.")
        return
    by_id = {str(item.get("doc_id")): item for item in materials}
    for doc_id, reason in matches.items():
        material = by_id.get(doc_id)
        if not material:
            continue
        st.markdown(
            f"- **{material.get('filename', 'Untitled')}** "
            f"({reason}; topic: {_material_topic(material)})"
        )


def _render_materials(service, student_id: str, course_id: str,
                      course_title: str) -> None:
    """Render the collapsible lecture list for a single course."""
    materials = service.list_student_materials(student_id, course_id)
    if not materials:
        st.info(
            "No approved and published materials are available in this course yet."
        )
        return

    st.markdown(
        f"<div style='font-weight:600;font-size:0.95rem;color:var(--acp-text);"
        f"margin:0.5rem 0 0.75rem 0;'>{len(materials)} material(s)</div>",
        unsafe_allow_html=True,
    )

    for material in materials:
        metadata = material.get("metadata", {}) or {}
        filename = material.get("filename", "Untitled")
        source_type = material.get("source_type", "document")
        file_size = material.get("file_size", 0)
        description = metadata.get("description") or metadata.get("topic") or ""
        doc_id = material.get("doc_id", "")
        total_pages = material.get("total_pages")
        duration = metadata.get("video_duration") or metadata.get("audio_duration")

        # Stable widget keys keyed off the document id.
        open_key = f"open_material_{doc_id}"
        download_key = f"download_material_{doc_id}"
        preview_key = f"preview_open_{doc_id}"

        variant, label = _media_type_badge(source_type)
        type_class = f"acp-source-item--{source_type}"

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="acp-source-item {type_class}">
                    <div style="flex:1;">
                        <div style="font-weight:600;color:var(--acp-text);">{filename}</div>
                        <div style="font-size:0.75rem;color:var(--acp-text-secondary);margin-top:2px;">
                            {label} &bull; {_format_size(file_size)}
                            {f" &bull; {total_pages} pages" if total_pages else ""}
                            {f" &bull; {_format_duration(duration)}" if duration else ""}
                        </div>
                        {f"<div style='font-size:0.75rem;color:var(--acp-text-secondary);margin-top:4px;'>{description}</div>" if description else ""}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            cols = st.columns([3, 1, 1, 1])
            with cols[0]:
                if button("Open", key=open_key, variant="secondary", full_width=True):
                    _record_activity(
                        student_id, course_id, "material_open",
                        {"doc_id": doc_id, "filename": filename},
                    )
                    st.session_state["preview_doc_id"] = doc_id
                    st.session_state["preview_course_id"] = course_id
                    st.session_state["preview_course_title"] = course_title
                    st.session_state["preview_filename"] = filename
                    st.session_state["preview_doc_filename"] = filename
                    st.rerun()
            with cols[1]:
                try:
                    file_bytes = service.read_student_file(student_id, doc_id)
                    st.download_button(
                        "Download",
                        data=file_bytes,
                        file_name=filename,
                        key=download_key,
                        help=f"Download {filename}",
                        use_container_width=True,
                        on_click=_on_download_clicked,
                        args=(_get_db_path(), student_id, course_id, doc_id, filename),
                    )
                except Exception as error:
                    st.button(
                        "Download",
                        key=download_key,
                        disabled=True,
                        help=f"File unavailable: {error}",
                        use_container_width=True,
                    )
            with cols[2]:
                # Audio player for audio materials
                if source_type == "audio":
                    try:
                        file_bytes = service.read_student_file(student_id, doc_id)
                        st.audio(file_bytes, format="audio/mpeg", key=f"audio_preview_{doc_id}")
                    except Exception:
                        st.caption("Audio unavailable")
            with cols[3]:
                st.write("")  # spacer

            st.markdown("<div style='height:0.25rem;'></div>", unsafe_allow_html=True)


def render(pipeline: Optional[Dict[str, Any]] = None) -> None:
    """Render the student learning page with collapsible course sections."""
    if not require_role(["student"]):
        return

    inject_design_system()
    page_container()

    # Handle preview (PDF viewer / file info) opened from the lecture list.
    if st.session_state.get("preview_doc_id"):
        _render_preview(pipeline)
        return

    auth_user = current_auth_user()
    student_id = auth_user.get("id", "")
    student_name = auth_user.get("display_name") or auth_user.get("username", "Student")

    if not student_id:
        notice("Student identity is unavailable. Sign in again to continue.", variant="warning")
        page_close()
        return

    if not pipeline:
        notice("Student materials backend is unavailable.", variant="critical")
        page_close()
        return

    service = pipeline["course_material_service"]
    courses = service.list_student_courses(student_id)
    if not courses:
        st.info("You are not enrolled in any courses.")
        st.caption(
            "A teacher must enroll you in a course before its materials are visible."
        )
        page_close()
        return

    # Page header
    st.markdown(
        f"""
        <div class="acp-page-header">
            <div>
                <div style="font-size:0.875rem;color:var(--acp-text-secondary);">MY LEARNING</div>
                <h1 style="font-weight:700;font-size:1.75rem;color:var(--acp-text);margin:0.25rem 0 0.125rem 0;">{student_name}</h1>
                <div style="font-size:0.875rem;color:var(--acp-text-secondary);">Your enrolled courses and learning materials.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # AI Cognitive Partner entry point
    c_ai = st.columns([4, 1])
    with c_ai[1]:
        if button("AI Cognitive Partner", key="open_ai_partner_my_learning", variant="primary", full_width=True) and courses:
            st.session_state["selected_course"] = courses[0]["course_id"]
            from ui.navigation import navigate
            navigate("ai_workspace")
            st.rerun()

    st.markdown('<div style="height:1.5rem;"></div>', unsafe_allow_html=True)

    # My Courses - collapsible sections
    st.markdown(
        "<div style='display:flex;align-items:center;gap:6px;margin-bottom:1rem;'>"
        "<span style='font-size:1rem;'>&bull;</span>"
        "<span style='font-weight:600;font-size:1.125rem;color:var(--acp-text);'>My Courses</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption("Courses you are enrolled in. Click a course to expand its lectures.")

    course_by_id = {course["course_id"]: course for course in courses}

    for course in courses:
        course_id = course["course_id"]
        course_title = course.get("title") or course_id
        # Track expansion state per course in session state.
        expanded_key = f"my_learning_course_expanded_{course_id}"
        st.session_state.setdefault(expanded_key, False)

        with st.expander(course_title, expanded=st.session_state[expanded_key]):
            # Update the expansion state when the user toggles.
            st.session_state[expanded_key] = True
            _render_material_search(pipeline, service, student_id, course_id)
            materials = service.list_student_materials(student_id, course_id)
            if not materials:
                st.info("No approved and published materials in this course yet.")
            else:
                _render_materials(service, student_id, course_id, course_title)

    page_close()


def _render_preview(pipeline: Optional[Dict[str, Any]]) -> None:
    """Render the file preview / download for a selected material.

    PDFs open in a dedicated in-app viewer. Other formats offer an explicit
    Download action with a clear explanation when no in-app viewer exists.
    """
    from ui.components import card
    doc_id = st.session_state.get("preview_doc_id")
    course_id = st.session_state.get("preview_course_id")
    course_title = st.session_state.get("preview_course_title", "Course")
    filename = st.session_state.get("preview_doc_filename", "File")
    student_id = current_auth_user().get("id", "")

    service = pipeline["course_material_service"] if pipeline else None
    if not service or not doc_id:
        notice("Preview unavailable.", variant="critical")
        if button("Back to My Learning", key="preview_back", variant="secondary"):
            for k in ("preview_doc_id", "preview_course_id", "preview_course_title",
                      "preview_doc_filename"):
                st.session_state.pop(k, None)
            st.rerun()
        page_close()
        return

    # Re-fetch the document to confirm enrollment/authorization.
    document = None
    try:
        for m in service.list_student_materials(student_id, course_id or ""):
            if m.get("doc_id") == doc_id:
                document = m
                break
    except Exception:
        document = None
    if not document:
        notice("This material is not available to you.", variant="critical")
        if button("Back to My Learning", key="preview_back2", variant="secondary"):
            for k in ("preview_doc_id", "preview_course_id", "preview_course_title",
                      "preview_doc_filename"):
                st.session_state.pop(k, None)
            st.rerun()
        page_close()
        return

    source_type = document.get("source_type", "document")
    file_size = document.get("file_size", 0)

    # Header + back
    st.markdown(
        f"""
        <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:1rem;'>
        <div>
        <h1 style='font-weight:700;font-size:1.5rem;color:var(--acp-text);margin:0;'>{filename}</h1>
        <div style='font-size:0.875rem;color:var(--acp-text-secondary);'>{course_title}</div>
        </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if button("Back to My Learning", key="preview_back_header", variant="secondary"):
        for k in ("preview_doc_id", "preview_course_id", "preview_course_title",
                  "preview_doc_filename"):
            st.session_state.pop(k, None)
        st.rerun()

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        badge(_file_type_label(source_type), variant="secondary")
    with c2:
        caption(f"Size: {_format_size(file_size)}")
    with c3:
        caption(f"Course: {course_title}")

    # Download (explicit student action — never automatic)
    try:
        file_bytes = service.read_student_file(student_id, doc_id)
        st.download_button(
            "Download Original File",
            data=file_bytes,
            file_name=filename,
            key="preview_download",
            type="primary",
            on_click=_on_download_clicked,
            args=(_get_db_path(), student_id, course_id or "", doc_id, filename),
        )
    except Exception as error:
        st.error(f"Could not prepare the file for download: {error}")

    st.markdown('<div style="height:1.5rem;"></div>', unsafe_allow_html=True)

    # PDF: dedicated in-app viewer
    if source_type == "pdf":
        st.markdown("### In-app viewer")
        try:
            total_pages = document.get("total_pages") or 0
            page_number = st.number_input(
                "Page", min_value=1, max_value=max(1, int(total_pages)),
                value=1, step=1, key="preview_pdf_page",
            )
            page_image = service.render_student_pdf_page(
                student_id, doc_id, int(page_number)
            )
            st.image(
                page_image,
                caption=f"{filename} · Page {int(page_number)} of {max(1,int(total_pages))}",
                use_container_width=True,
            )
        except Exception as error:
            st.error(f"Could not render PDF preview: {error}")
    elif source_type == "audio":
        st.markdown("### Audio Player")
        try:
            file_bytes = service.read_student_file(student_id, doc_id)
            st.audio(file_bytes, format="audio/mpeg", key="preview_audio_player")
        except Exception as error:
            st.error(f"Could not play audio: {error}")
    elif (
        str(source_type).lower() == "video"
        or f".{str(source_type).lower().lstrip('.')}" in VIDEO_EXTENSIONS
    ):
        st.markdown("### Video Player")
        try:
            file_bytes = service.read_student_file(student_id, doc_id)
            st.video(file_bytes, key="preview_video_player")
        except Exception as error:
            st.error(f"Could not play video: {error}")
        watched_minutes = st.number_input(
            "Minutes watched (self-reported)",
            min_value=0, max_value=600, value=0, step=1,
            key=f"video_minutes_{doc_id}",
        )
        if button("Save watch time", key=f"video_watch_save_{doc_id}", variant="secondary"):
            _record_activity(
                student_id, course_id or "", "video_watch_seconds",
                {
                    "doc_id": doc_id,
                    "filename": filename,
                    "watch_seconds": int(watched_minutes) * 60,
                },
            )
            caption("Watch time saved.")
    else:
        # Non-PDF: explicit download only, clear explanation.
        st.info(
            "This file type does not have a reliable in-app viewer. "
            "Use the Download button above to open it in your preferred application. "
            "The original file is preserved and is not converted."
        )

    page_close()