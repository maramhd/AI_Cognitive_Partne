"""Teacher course and material management.

All course business logic is delegated to CourseService
(src.courses.course_service). UI responsibilities are limited to
collecting input, calling services, and displaying results.
"""

from pathlib import Path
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
    page_close,
    page_container,
    section,
    section_close,
    subheading,
    table,
    toast,
)
from ui.navigation import current_auth_user, current_role, require_role
from ui.concept_map_panel import render_concept_map_panel
from src.courses.course_service import CourseService
from src.security.security import VIDEO_EXTENSIONS
from src.courses.course_ai_prompt_service import (
    ensure_course_ai_prompt_tables,
    set_course_ai_prompt,
    get_active_course_ai_prompt,
    list_course_ai_prompts,
    deactivate_course_ai_prompt,
)
from src.video_processing.video_processor import VideoProcessor


def _show_import_result(result: Dict[str, Any], filename: str) -> None:
    status = result["status"]
    if status == "ready":
        toast(f"{filename} processed and indexed successfully.", variant="success")
    elif status == "duplicate":
        toast(f"{filename} is already registered in this course.", variant="info")
    else:
        document = result["document"]
        st.warning(
            f"{filename} is already registered in course "
            f"{document['course_id']}. Assign the existing record to this course "
            "to avoid creating duplicate vectors."
        )
        st.session_state["course_pending_duplicate"] = {
            "doc_id": document["doc_id"],
            "filename": filename,
            "content": result["document"].get("_content", b""),
            "course_id": st.session_state.get("course_management_selected_course", ""),
        }


def _get_course_service(pipeline: Dict[str, Any]) -> CourseService:
    """Build a CourseService from the pipeline's database path."""
    vector_store = pipeline["vector_db"]
    db_path = str(vector_store.meta_db_path)
    return CourseService(db_path=db_path)


def _create_course(course_service: CourseService) -> None:
    with st.expander("Create course", expanded=False):
        with st.form("course_create_form"):
            title = st.text_input("Course title", placeholder="Practical Entrepreneurship")
            description = st.text_area("Description")
            submit = st.form_submit_button("Create course")
        if submit:
            if not title.strip():
                st.error("Enter a course title.")
                return
            actor_id = current_auth_user().get("id", "")
            try:
                course_id = course_service.create_course(
                    actor_user_id=actor_id,
                    title=title.strip(),
                    description=description.strip(),
                    owner_user_id=actor_id,
                )
                st.session_state["course_management_selected_course"] = course_id
                toast(f"Course '{title.strip()}' created successfully.", variant="success")
                st.rerun()
            except Exception as error:
                st.error(f"Could not create the course: {error}")


def _render_enrollment(course_service: CourseService, course_id: str) -> None:
    actor_id = current_auth_user().get("id", "")

    # List active students for enrollment dropdown
    try:
        students = course_service._auth_service.list_users(
            include_inactive=False, role="student"
        )
    except Exception as error:
        st.error(f"Could not load student list: {error}")
        return

    enrolled_students = course_service.get_course_students(course_id)
    enrolled_ids = {s["id"] for s in enrolled_students}
    available = [s for s in students if s["id"] not in enrolled_ids]
    labels = {
        student["id"]: (
            f"{student.get('display_name') or student['username']} "
            f"({student['username']})"
        )
        for student in students
    }

    if available:
        with st.form(f"enroll_student_{course_id}"):
            selected_ids = st.multiselect(
                "Choose active student accounts",
                [student["id"] for student in available],
                format_func=lambda user_id: labels[user_id],
            )
            submitted = st.form_submit_button("Enroll selected students")
        if submitted:
            try:
                added = 0
                for student_id in selected_ids:
                    if course_service.enroll_student(actor_id, student_id, course_id):
                        added += 1
                toast(f"Enrolled {added} student(s).", variant="success")
                st.rerun()
            except Exception as error:
                st.error(f"Could not enroll students: {error}")
    else:
        st.info("There are no active student accounts available to enroll.")

    if enrolled_ids:
        enrolled = [s for s in students if s["id"] in enrolled_ids]
        st.caption(f"Enrolled students: {len(enrolled_ids)}")
        st.table(
            [
                {
                    "Student": s.get("display_name") or s["username"],
                    "Username": s["username"],
                }
                for s in enrolled
            ]
        )
        student_to_remove = st.selectbox(
            "Student to remove",
            sorted(enrolled_ids),
            format_func=lambda user_id: labels.get(user_id, user_id),
            key=f"remove_student_select_{course_id}",
        )
        if st.button("Remove student", key=f"remove_student_{course_id}"):
            try:
                if course_service.remove_student(actor_id, student_to_remove, course_id):
                    toast("Student removed from the course.", variant="success")
                else:
                    st.info("That student was not enrolled in this course.")
                st.rerun()
            except Exception as error:
                st.error(f"Could not remove student: {error}")


def _render_materials(service, course_id: str) -> None:
    heading("Upload Course Materials", level=2)
    caption(
        "Upload documents, videos, or audio files. Each file is validated, "
        "extracted, chunked, embedded, and indexed before it becomes available to students."
    )

    # Video support notice: FFmpeg required for transcription.
    try:
        _vp = VideoProcessor()
        _ffmpeg_ok = _vp.is_ffmpeg_available()
        _whisper_ok = _vp.is_whisper_available()
    except Exception:
        _ffmpeg_ok = False
        _whisper_ok = False

    if not _ffmpeg_ok or not _whisper_ok:
        notice(
            "Video upload is enabled (up to 100 MB), but FFmpeg and/or "
            "faster-whisper are not installed on this server. Videos will be "
            "registered with metadata only and cannot be transcribed for AI "
            "retrieval until FFmpeg and faster-whisper are installed.",
            variant="warning",
        )

    supported = ", ".join(
        sorted(
            {
                ".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".md", ".csv",
                ".png", ".jpg", ".jpeg", ".webp",
                ".mp4", ".m4v", ".mov", ".avi", ".mkv",
                ".mp3", ".wav", ".m4a", ".ogg", ".aac", ".webm",
            }
        )
    )
    uploads = st.file_uploader(
        "Select course materials",
        type=["pdf", "docx", "pptx", "xlsx", "txt", "md", "csv", "png", "jpg", "jpeg", "webp",
              "mp4", "m4v", "mov", "avi", "mkv", "mp3", "wav", "m4a", "ogg", "aac", "webm"],
        accept_multiple_files=True,
        key=f"course_upload_{course_id}",
    )
    st.caption(f"Supported formats: {supported}.")
    if st.button("Process selected files", key=f"process_uploads_{course_id}", type="primary"):
        if not uploads:
            st.info("Select one or more files first.")
        else:
            with st.spinner("Extracting, embedding, and indexing course materials..."):
                for uploaded in uploads:
                    content = uploaded.getvalue()
                    try:
                        result = service.import_document(uploaded.name, content, course_id)
                        _show_import_result(result, uploaded.name)
                    except Exception as error:
                        st.error(f"Processing failed for {uploaded.name}: {error}")

    source_dir = Path(__file__).resolve().parents[2] / "sourses"
    local_files = sorted(source_dir.iterdir()) if source_dir.is_dir() else []
    supported_exts = {
        ".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".md", ".csv",
        ".png", ".jpg", ".jpeg", ".webp",
    }
    local_supported = [p for p in local_files if p.suffix.lower() in supported_exts]
    if local_supported:
        with st.expander("Import files from the project sourses folder"):
            st.caption("This imports the original files through the same teacher workflow.")
            selected_paths = st.multiselect(
                "Project files",
                local_supported,
                format_func=lambda path: path.name,
                key=f"source_folder_selection_{course_id}",
            )
            if st.button("Import selected project files", key=f"import_sourses_{course_id}"):
                for path in selected_paths:
                    try:
                        content = path.read_bytes()
                        result = service.import_document(path.name, content, course_id)
                        _show_import_result(result, path.name)
                    except Exception as error:
                        st.error(f"Processing failed for {path.name}: {error}")

    pending = st.session_state.get("course_pending_duplicate")
    if pending and pending.get("course_id") == course_id:
        if st.button(
            f"Assign existing {pending['filename']} record to this course",
            key=f"assign_duplicate_{pending['doc_id']}_{course_id}",
        ):
            try:
                service.assign_existing_document(
                    pending["doc_id"],
                    course_id,
                    pending["filename"],
                    pending.get("content", b""),
                )
                st.session_state.pop("course_pending_duplicate", None)
                toast("Existing document assigned without re-embedding.", variant="success")
                st.rerun()
            except Exception as error:
                st.error(f"Could not assign the existing material: {error}")

    documents = service.list_course_materials(course_id)
    if not documents:
        st.info("No materials have been registered in this course.")
        return

    heading(f"Course Materials ({len(documents)})", level=2)
    for document in documents:
        metadata = document.get("metadata", {})
        approval = document.get("governance_status", "unknown").replace("_", " ").title()
        publication = "Published" if document.get("enabled") else "Unpublished"
        source_type = document.get("source_type", "document")
        is_video = (
            str(source_type).lower() == "video"
            or f".{str(source_type).lower().lstrip('.')}" in VIDEO_EXTENSIONS
        )
        variant, label = (
            ("secondary", "Video") if is_video
            else ("attention", "Audio") if source_type == "audio"
            else ("outline", "Document")
        )
        type_class = f"acp-source-item--{source_type}"

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="acp-source-item {type_class}">
                    <div style="flex:1;">
                        <div style="font-weight:600;color:var(--acp-text);">{document['filename']}</div>
                        <div style="font-size:0.75rem;color:var(--acp-text-secondary);margin-top:2px;">
                            {label} &bull; {document.get('total_pages', 0)} pages &bull;
                            {document.get('chunk_count', 0)} chunks &bull;
                            {document.get('file_size', 0) / 1024:.1f} KB
                        </div>
                        <div style="font-size:0.75rem;color:var(--acp-text-secondary);margin-top:4px;">
                            Processing: {document['status']} &bull; Approval: {approval} &bull;
                            Publication: {publication}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if metadata.get("processing_error"):
                st.error(metadata["processing_error"])

            document_chunks = service.vector_store.get_chunks_for_document(
                document["doc_id"]
            )
            needs_video_transcription = is_video and any(
                (chunk.get("metadata") or {}).get("evidence_origin") == "metadata_only"
                for chunk in document_chunks
            )
            if needs_video_transcription and st.button(
                "Retry video transcription",
                key=f"retry_video_{document['doc_id']}",
            ):
                try:
                    result = service.reprocess_video(
                        document["doc_id"], course_id
                    )
                    if result["status"] == "ready":
                        toast(
                            "Video reprocessed. Review and approve the extracted transcript.",
                            variant="success",
                        )
                    else:
                        st.warning(result.get("message", "Video was not reprocessed."))
                    st.rerun()
                except Exception as error:
                    st.error(f"Video transcription retry failed: {error}")

            with st.expander("Review extracted content"):
                chunks = document_chunks
                if chunks:
                    for chunk in chunks[:5]:
                        location = (
                            f"Page {chunk['page_number']}"
                            if chunk.get("page_number")
                            else "Document"
                        )
                        st.markdown(f"**{location}**")
                        st.write(chunk["content"])
                elif metadata.get("text_preview"):
                    st.write(metadata["text_preview"])
                else:
                    st.info("No extracted text is available for review.")

            actions = st.columns(4)
            if document["status"] == "ready" and document["governance_status"] in {
                "pending_review", "rejected",
            }:
                if actions[0].button("Approve", key=f"approve_{document['doc_id']}"):
                    try:
                        service.approve(document["doc_id"])
                        toast("Material approved. Publish it to grant student access.", variant="success")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Approval failed: {error}")
                if actions[1].button("Reject", key=f"reject_{document['doc_id']}"):
                    try:
                        service.reject(document["doc_id"])
                        toast("Material rejected.", variant="info")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Rejection failed: {error}")
            elif document["governance_status"] == "approved" and not document["enabled"]:
                if actions[0].button("Publish", key=f"publish_{document['doc_id']}"):
                    try:
                        service.publish(document["doc_id"])
                        toast("Material published to enrolled students.", variant="success")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Publication failed: {error}")
            if document["enabled"]:
                if actions[0].button("Unpublish", key=f"unpublish_{document['doc_id']}"):
                    try:
                        service.unpublish(document["doc_id"])
                        toast("Material unpublished.", variant="info")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Unpublish failed: {error}")


def _render_ai_guidance(
    course_service: CourseService,
    selected_course: str,
    db_path: str,
) -> None:
    """Teacher-guided AI prompt management for a course.

    Allows the teacher to define custom instructions that the AI assistant
    will follow when answering student questions in this course.
    """
    st.divider()
    heading("AI Teacher Guidance", level=2)
    caption(
        "Define custom instructions for the AI assistant used by students in "
        "this course. The guidance is prepended to the assistant's system "
        "prompt and applies to all student conversations in this course, and "
        "it is also applied when the system builds preliminary student "
        "diagnostic reports. These instructions directly influence how the AI "
        "responds; they are stored as configuration, not as model training."
    )

    # Ensure tables exist (safe: CREATE IF NOT EXISTS only)
    try:
        ensure_course_ai_prompt_tables(db_path)
    except Exception as e:
        st.error(f"Could not initialize AI guidance tables: {e}")
        return

    actor_id = current_auth_user().get("id", "")

    # --- Create / update prompt form ---
    with st.expander("Create or update AI guidance", expanded=False):
        with st.form("ai_prompt_form"):
            title = st.text_input(
                "Guidance title",
                placeholder="e.g., Entrepreneurship Course Teaching Style",
            )
            lesson_id = st.text_input(
                "Lesson ID (optional)",
                placeholder="e.g., lesson-1-market-analysis",
                help="Leave empty for a course-level prompt applied to all lessons.",
            )
            system_prompt = st.text_area(
                "System prompt (instructions for the AI)",
                height=200,
                placeholder=(
                    "You are a supportive entrepreneurship tutor. "
                    "Encourage students to think critically about business models. "
                    "Always cite sources from the course materials."
                ),
            )
            is_active = st.checkbox("Active", value=True)
            submit = st.form_submit_button("Save AI guidance")
        if submit:
            if not title.strip():
                st.error("Enter a guidance title.")
            elif not system_prompt.strip():
                st.error("Enter the system prompt instructions.")
            else:
                try:
                    set_course_ai_prompt(
                        db_path=db_path,
                        course_id=selected_course,
                        created_by=actor_id,
                        title=title.strip(),
                        system_prompt=system_prompt.strip(),
                        lesson_id=lesson_id.strip() or None,
                        is_active=is_active,
                    )
                    toast("AI guidance saved successfully.", variant="success")
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not save AI guidance: {error}")

    # --- List existing prompts ---
    st.markdown("### Existing guidance")
    try:
        prompts = list_course_ai_prompts(db_path, selected_course, include_inactive=True)
    except Exception as error:
        st.error(f"Could not load AI guidance: {error}")
        return

    if not prompts:
        st.info("No AI guidance defined for this course yet.")
    else:
        for p in prompts:
            status_badge = "Active" if p["is_active"] else "Inactive"
            scope = p["lesson_id"] or "Course-level"
            with st.container(border=True):
                col1, col2, col3 = st.columns([3, 2, 1])
                with col1:
                    st.markdown(f"**{p['title']}**")
                    st.caption(f"Scope: {scope}  |  Status: {status_badge}")
                    st.caption(f"Created by: {p.get('created_by', '')} at {p.get('created_at', '')}")
                    with st.expander("View prompt text"):
                        st.write(p["system_prompt"])
                with col2:
                    if p["is_active"]:
                        if st.button(
                            "Deactivate",
                            key=f"deactivate_prompt_{p['prompt_id']}",
                            type="secondary",
                        ):
                            try:
                                deactivate_course_ai_prompt(db_path, p["prompt_id"])
                                toast("Guidance deactivated.", variant="info")
                                st.rerun()
                            except Exception as error:
                                st.error(f"Could not deactivate: {error}")
                    else:
                        if st.button(
                            "Reactivate",
                            key=f"reactivate_prompt_{p['prompt_id']}",
                            type="secondary",
                        ):
                            try:
                                set_course_ai_prompt(
                                    db_path=db_path,
                                    course_id=selected_course,
                                    created_by=actor_id,
                                    title=p["title"],
                                    system_prompt=p["system_prompt"],
                                    lesson_id=p["lesson_id"],
                                    is_active=True,
                                )
                                toast("Guidance reactivated.", variant="success")
                                st.rerun()
                            except Exception as error:
                                st.error(f"Could not reactivate: {error}")
                with col3:
                    st.write("")  # spacing


def render(pipeline: Optional[Dict[str, Any]] = None) -> None:
    if not require_role(["teacher", "administrator"]):
        return
    inject_design_system()
    page_container()
    heading("Course Management", level=1)
    caption("Manage course materials, review extracted evidence, and control publication.")
    if not pipeline:
        notice("Course management backend is unavailable.", variant="critical")
        page_close()
        return

    vector_store = pipeline["vector_db"]
    service = pipeline["course_material_service"]
    course_service = _get_course_service(pipeline)
    _create_course(course_service)
    courses = vector_store.list_courses()
    if current_role() == "teacher":
        teacher_id = current_auth_user().get("id")
        courses = [
            course for course in courses
            if course.get("owner_user_id") == teacher_id
        ]
    if not courses:
        st.info("Create a course before adding learning materials.")
        page_close()
        return

    course_ids = [course["course_id"] for course in courses]
    saved_course = st.session_state.get("course_management_selected_course")
    if saved_course not in course_ids:
        saved_course = course_ids[0]
    selected_course = st.selectbox(
        "Manage course",
        course_ids,
        index=course_ids.index(saved_course),
        format_func=lambda course_id: next(
            course["title"] for course in courses if course["course_id"] == course_id
        ),
        key="course_management_selector",
    )
    st.session_state["course_management_selected_course"] = selected_course

    db_path = str(vector_store.meta_db_path)

    materials_tab, students_tab, ai_tab, concept_tab = st.tabs(
        ["Sources & Materials", "Students", "AI Guidance", "Concept Map"]
    )
    with materials_tab:
        _render_materials(service, selected_course)
    with students_tab:
        _render_enrollment(course_service, selected_course)
    with ai_tab:
        _render_ai_guidance(course_service, selected_course, db_path)
    with concept_tab:
        heading("Course Concept Map", level=2)
        caption(
            "Define the concepts of this course (grouped by lecture) so the "
            "diagnostic service can map student evidence to individual concepts."
        )
        render_concept_map_panel(selected_course, db_path)
    page_close()