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

import html
from typing import Any, Dict, List, Optional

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
from src.analytics.activity_service import (
    get_latest_video_watch_seconds,
    record_activity,
)
from src.courses.material_catalog import (
    category_label,
    category_of,
    session_type_label,
    session_type_of,
)
from src.security.security import VIDEO_EXTENSIONS


def _escape_html_text(value: Any) -> str:
    """Escape persisted/user-provided text before embedding it in HTML."""
    return html.escape(str(value or ""), quote=True)


def _get_db_path() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DB_PATH
        return str(DEMO_DB_PATH)
    from pathlib import Path
    from src.core.config import production_db_path
    return production_db_path()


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


def _save_video_watch_from_state(
    student_id: str,
    course_id: str,
    doc_id: str,
    filename: str,
    widget_key: str,
) -> None:
    """Persist the video watch position automatically when the student edits it."""
    try:
        minutes = int(st.session_state.get(widget_key, 0) or 0)
    except (TypeError, ValueError):
        minutes = 0
    _record_activity(
        student_id, course_id, "video_watch_seconds",
        {
            "doc_id": doc_id,
            "filename": filename,
            "watch_seconds": max(0, minutes) * 60,
        },
    )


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


def _material_matches(material: Dict[str, Any], needle: str) -> bool:
    """Ctrl+F-style match over a material's visible labels and topics."""
    metadata = material.get("metadata") or {}
    category = category_of(metadata)
    haystack = " ".join(
        str(value or "")
        for value in (
            material.get("filename"),
            material.get("description"),
            material.get("topic"),
            _material_topic(material),
            metadata.get("description"),
            metadata.get("topic"),
            category,
            category_label(category) if category else "",
            session_type_label(session_type_of(metadata)),
        )
    ).lower()
    return needle in haystack


def _session_order(material: Dict[str, Any]) -> int:
    """Sort lecture materials before practical ones, then general."""
    session = session_type_of((material.get("metadata") or {}))
    return {"lecture": 0, "practical": 1}.get(session, 2)


def _group_materials(
    db_path: str, course_id: str, materials: List[Dict[str, Any]]
) -> List[Any]:
    """Group student-visible materials by module (unit) and topic (lesson).

    Uses the teacher's published outline and placements. Materials without a
    valid placement stay available in their own group instead of disappearing.
    """
    from src.courses.course_structure_service import (
        list_course_structure_for_student,
        list_material_links_for_student,
    )

    try:
        structure = list_course_structure_for_student(db_path, course_id)
        links = list_material_links_for_student(db_path, course_id)
    except Exception:
        structure, links = [], {}

    by_doc = {
        str(material.get("doc_id")): material for material in materials
    }
    lesson_buckets: Dict[str, List[str]] = {}
    unit_buckets: Dict[str, List[str]] = {}
    for doc_id, link in links.items():
        if doc_id not in by_doc:
            continue
        if link.get("lesson_id"):
            lesson_buckets.setdefault(str(link["lesson_id"]), []).append(doc_id)
        elif link.get("unit_id"):
            unit_buckets.setdefault(str(link["unit_id"]), []).append(doc_id)

    groups: List[Any] = []
    covered: set = set()

    def _sorted(doc_ids: List[str]) -> List[Dict[str, Any]]:
        entries = [by_doc[doc_id] for doc_id in doc_ids]
        return sorted(
            entries,
            key=lambda item: (
                _session_order(item),
                str(item.get("filename") or "").casefold(),
            ),
        )

    for unit in structure:
        unit_label = str(unit.get("title") or "Unit")
        for lesson in unit.get("lessons") or []:
            doc_ids = lesson_buckets.get(str(lesson["lesson_id"]), [])
            if not doc_ids:
                continue
            label = f"{unit_label} › {str(lesson.get('title') or 'Lesson')}"
            groups.append((label, _sorted(doc_ids)))
            covered.update(doc_ids)
        unit_ids = unit_buckets.get(str(unit["unit_id"]), [])
        if unit_ids:
            groups.append((unit_label, _sorted(unit_ids)))
            covered.update(unit_ids)

    leftovers = [
        str(doc_id)
        for doc_id in by_doc
        if doc_id not in covered and doc_id in links
    ]
    if leftovers:
        groups.append(("Other module placements", _sorted(leftovers)))
        covered.update(leftovers)

    unplaced = [
        str(doc_id) for doc_id in by_doc if doc_id not in covered
    ]
    if unplaced:
        groups.append(("Not placed in the outline yet", _sorted(unplaced)))

    return groups


def _render_course_outline(db_path: str, course_id: str) -> None:
    """Show the teacher-defined outline inside the course section."""
    from src.assessment.concept_map_service import list_concepts
    from src.courses.course_structure_service import list_course_structure_for_student

    try:
        units = list_course_structure_for_student(db_path, course_id)
        concepts = list_concepts(db_path, course_id)
    except Exception:
        return
    if not units and not concepts:
        return
    with st.expander("Course outline (units, lessons, concepts)"):
        for unit in units:
            st.markdown(
                f"**{html.escape(str(unit.get('title') or 'Unit'))}**"
            )
            for lesson in unit.get("lessons") or []:
                st.markdown(f"- {html.escape(str(lesson.get('title') or 'Lesson'))}")
        if concepts:
            st.markdown("**Concepts**")
            for concept in concepts:
                st.markdown(
                    f"- {html.escape(str(concept.get('lecture_label') or 'General'))}: "
                    f"{html.escape(str(concept.get('concept_name') or ''))}"
                )


def _render_materials(service, student_id: str, course_id: str,
                      course_title: str,
                      materials: Optional[List[Dict[str, Any]]] = None) -> None:
    """Render the collapsible lecture list for a single course."""
    if materials is None:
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

    groups = _group_materials(_get_db_path(), course_id, materials)
    for group_label, entries in groups:
        if len(groups) > 1:
            st.markdown(
                "<div style='font-weight:600;font-size:0.9rem;"
                "color:var(--acp-text);margin:0.75rem 0 0.35rem 0;'>"
                f"{_escape_html_text(group_label)}</div>",
                unsafe_allow_html=True,
            )
        for material in entries:
            _render_material_card(
                service, student_id, course_id, course_title, material
            )


def _render_material_card(
    service,
    student_id: str,
    course_id: str,
    course_title: str,
    material: Dict[str, Any],
) -> None:
    """Render one student-visible material (open/download actions)."""
    metadata = material.get("metadata", {}) or {}
    filename = material.get("filename", "Untitled")
    source_type = material.get("source_type", "document")
    file_size = material.get("file_size", 0)
    description = metadata.get("description") or metadata.get("topic") or ""
    safe_filename = _escape_html_text(filename)
    safe_description = _escape_html_text(description)
    doc_id = material.get("doc_id", "")
    total_pages = material.get("total_pages")
    duration = metadata.get("video_duration") or metadata.get("audio_duration")
    category = category_of(metadata)
    session_type = session_type_of(metadata)

    # Stable widget keys keyed off the document id.
    open_key = f"open_material_{doc_id}"
    download_key = f"download_material_{doc_id}"

    variant, label = _media_type_badge(source_type)

    with st.container(border=True):
        # Material header row: title + meta info
        top_cols = st.columns([4, 1])
        with top_cols[0]:
            st.markdown(
                f"<div style='font-weight:600;color:var(--acp-text);font-size:0.95rem;'>{safe_filename}</div>",
                unsafe_allow_html=True,
            )
            meta_parts = [f"{label} &bull; {_format_size(file_size)}"]
            if category:
                meta_parts.append(category_label(category))
            if session_type in {"lecture", "practical"}:
                meta_parts.append(session_type_label(session_type))
            if total_pages:
                meta_parts.append(f"{total_pages} pages")
            if duration:
                meta_parts.append(_format_duration(duration))
            st.caption(" &bull; ".join(meta_parts))
            if description:
                st.caption(safe_description)
        with top_cols[1]:
            st.markdown(
                f"<div style='text-align:right;font-size:0.75rem;color:var(--acp-text-secondary);'>"
                f"<span style='background:var(--acp-surface);padding:2px 6px;border-radius:4px;border:1px solid var(--acp-border);'>{variant}</span>"
                f"</div>",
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
                    type="secondary",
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

    # One search box for the whole page (Ctrl+F behaviour): it filters the
    # course sections and their materials by course/material name or topic.
    st.text_input(
        "Find a course, lecture, or topic on this page",
        key="ml_page_search",
        placeholder="Type a course, lecture name, or topic to filter this page",
    )
    page_query = str(st.session_state.get("ml_page_search", "") or "").strip()
    needle = page_query.casefold()
    if needle:
        st.caption(f"Showing matches for “{page_query}”.")

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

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

    visible_courses = []
    materials_by_course: Dict[str, List[Dict[str, Any]]] = {}
    for course in courses:
        course_id = course["course_id"]
        course_title = course.get("title") or course_id
        course_materials = service.list_student_materials(student_id, course_id)
        if needle:
            matched = [
                material for material in course_materials
                if _material_matches(material, needle)
            ]
            if needle in course_title.casefold():
                matched = course_materials
            if not matched:
                continue
            materials_by_course[course_id] = matched
        visible_courses.append(course)

    if needle and not visible_courses:
        st.info("No course or material matched this search.")

    for course in visible_courses:
        course_id = course["course_id"]
        course_title = course.get("title") or course_id
        # Track expansion state per course in session state.
        expanded_key = f"my_learning_course_expanded_{course_id}"
        st.session_state.setdefault(expanded_key, False)

        with st.expander(course_title, expanded=st.session_state[expanded_key] or bool(needle)):
            # Update the expansion state when the user toggles.
            st.session_state[expanded_key] = True
            _render_course_outline(_get_db_path(), course_id)
            materials = materials_by_course.get(course_id)
            if materials is None:
                materials = service.list_student_materials(student_id, course_id)
            if not materials:
                st.info("No approved and published materials in this course yet.")
            else:
                _render_materials(
                    service, student_id, course_id, course_title, materials=materials
                )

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
        <h1 style='font-weight:700;font-size:1.5rem;color:var(--acp-text);margin:0;'>{_escape_html_text(filename)}</h1>
        <div style='font-size:0.875rem;color:var(--acp-text-secondary);'>{_escape_html_text(course_title)}</div>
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
            st.video(file_bytes)
        except Exception as error:
            st.error(f"Could not play video: {error}")
        watched_minutes_key = f"video_minutes_{doc_id}"
        saved_seconds = 0
        try:
            saved_seconds = get_latest_video_watch_seconds(
                _get_db_path(), student_id, course_id or "", doc_id
            )
        except Exception:
            saved_seconds = 0
        saved_minutes = max(0, min(600, int(saved_seconds) // 60))
        if watched_minutes_key not in st.session_state:
            st.session_state[watched_minutes_key] = saved_minutes
        watched_minutes = st.number_input(
            "Minutes watched (self-reported)",
            min_value=0, max_value=600,
            value=saved_minutes, step=1,
            key=watched_minutes_key,
            on_change=_save_video_watch_from_state,
            args=(student_id, course_id or "", doc_id, filename, watched_minutes_key),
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
            caption("Watch time saved. It will be restored when you reopen this video.")
    else:
        # Non-PDF: explicit download only, clear explanation.
        st.info(
            "This file type does not have a reliable in-app viewer. "
            "Use the Download button above to open it in your preferred application. "
            "The original file is preserved and is not converted."
        )

    page_close()
